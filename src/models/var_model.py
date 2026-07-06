"""
VAR (Vector Autoregression) model for multi-variate time-series.

Used for exchange rate prediction, leveraging the relationship between
USD/IDR and CPI (IHK), and for inflation model comparison against Random Forest.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

from src.models.evaluate import regression_metrics

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=FutureWarning)

# Default variables for inflation VAR comparison
_VAR_INFLATION_COLS = ["inflasi", "likuiditas_m2", "bi_rate", "kurs_usd_idr"]


def train_var(
    df: pd.DataFrame,
    columns: list[str],
    lags: int = 1,
) -> VAR:
    """Fit a VAR model on selected columns.

    Parameters
    ----------
    df : DataFrame
        Must be sorted by ``year_month`` ascending.
    columns : list of str
        Column names to include in the VAR (e.g., ``["kurs_usd_idr", "ihk"]``).
    lags : int
        Number of lags (default 1 for small datasets).

    Returns
    -------
    Fitted VARResults object.
    """
    data = df[columns].dropna()
    if len(data) < 5:
        raise ValueError(f"Need at least 5 observations for VAR, got {len(data)}")

    model = VAR(data.values)
    fitted = model.fit(lags)
    logger.info("VAR(%d) trained on %d obs for %s", lags, len(data), columns)
    return fitted


def forecast_var(model: VAR, steps: int = 1) -> np.ndarray:
    """Forecast *steps* ahead from a fitted VAR model.

    Returns
    -------
    np.ndarray of shape (steps, n_variables).
    """
    forecast = model.forecast(model.endog[-model.k_ar:], steps=steps)
    return np.atleast_2d(forecast)


# ---------------------------------------------------------------------------
#  Inflation VAR — for model comparison against Random Forest
# ---------------------------------------------------------------------------


def train_var_inflation(
    df: pd.DataFrame,
    var_cols: list[str] | None = None,
    max_lags: int = 2,
) -> tuple[object, pd.DataFrame]:
    """Train a VAR model on inflation + key macro variables.

    Uses AIC to select optimal lag order (1..max_lags) for the given columns,
    fitting on the raw-scale feature matrix.

    Parameters
    ----------
    df : DataFrame
        Raw-scale feature matrix with ``year_month`` and columns in *var_cols*.
    var_cols : list of str or None
        Columns to include (default: ``["inflasi", "likuiditas_m2",
        "bi_rate", "kurs_usd_idr"]``).
    max_lags : int
        Maximum lag order to consider for AIC selection (default 2).

    Returns
    -------
    tuple of (VARResults, DataFrame)
        Fitted VAR results object, and the training data subset (sorted,
        with ``year_month`` preserved).
    """
    if var_cols is None:
        var_cols = _VAR_INFLATION_COLS

    train_df = df[["year_month"] + var_cols].dropna().sort_values("year_month")
    if len(train_df) < 5:
        raise ValueError(f"Need at least 5 observations for VAR, got {len(train_df)}")
    logger.info("VAR inflation: training on %d obs, cols=%s", len(train_df), var_cols)

    data = train_df[var_cols].values
    model = VAR(data)

    # Select lag order by AIC
    try:
        sel = model.select_order(maxlags=max_lags, trend="c")
        best_lag = sel.aic if sel.aic > 0 else 1
    except Exception:
        best_lag = 1

    fitted = model.fit(int(best_lag), trend="c")
    logger.info(
        "VAR(%d) inflation: AIC=%.2f, trained on %d obs",
        fitted.k_ar, fitted.aic, len(train_df),
    )
    return fitted, train_df


def compute_var_fitted(
    var_result: object,
    train_df: pd.DataFrame,
    var_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute in-sample fitted (predicted) values from a trained VAR model.

    For each row *t* in *train_df* (starting from lag + 1), the VAR uses
    the actual lagged values at *t-1* to predict the values at *t*.

    Parameters
    ----------
    var_result : VARResults
        Fitted VAR from ``train_var_inflation``.
    train_df : DataFrame
        Training data with ``year_month`` and *var_cols* columns.
    var_cols : list of str or None
        Variable columns (default: ``_VAR_INFLATION_COLS``).

    Returns
    ----
    DataFrame with ``year_month``, ``inflasi_actual``, ``inflasi_fitted_var``.
    """
    if var_cols is None:
        var_cols = _VAR_INFLATION_COLS
    k_ar = var_result.k_ar
    data = train_df[var_cols].values
    fitted = var_result.fittedvalues  # shape (n_obs - k_ar, n_vars)
    inflasi_idx = var_cols.index("inflasi")

    out_months = train_df["year_month"].iloc[k_ar:].reset_index(drop=True)
    out_actual = data[k_ar:, inflasi_idx]
    out_fitted = fitted[:, inflasi_idx]

    return pd.DataFrame({
        "year_month": out_months,
        "inflasi_actual": out_actual,
        "inflasi_fitted_var": out_fitted,
    })


def predict_var_inflation(
    var_result: object,
    train_df: pd.DataFrame,
    var_cols: list[str] | None = None,
    steps: int = 3,
) -> pd.DataFrame:
    """Multi-step VAR forecast for inflation.

    Forecasts ALL variables jointly for *steps* months ahead, returning
    only the inflation column with a schema compatible with RF predictions.

    Parameters
    ----------
    var_result : VARResults
        Fitted VAR from ``train_var_inflation``.
    train_df : DataFrame
        Training data with ``year_month`` (used only for last-month reference).
    var_cols : list of str or None
        Variable columns (default: ``_VAR_INFLATION_COLS``).
    steps : int
        Number of months to forecast (default 3).

    Returns
    -------
    DataFrame with columns ``target_month``, ``predicted_inflasi_pct``,
    ``actual_inflasi_pct`` (NaN), ``is_var`` (True).
    """
    if var_cols is None:
        var_cols = _VAR_INFLATION_COLS
    inflasi_idx = var_cols.index("inflasi")

    fc = forecast_var(var_result, steps=steps)  # (steps, n_vars)
    last_month = train_df["year_month"].max()

    months = []
    for i in range(1, steps + 1):
        months.append(last_month + i)

    return pd.DataFrame({
        "target_month": months,
        "predicted_inflasi_pct": fc[:, inflasi_idx],
        "is_var": True,
    })


def evaluate_var_vs_rf(
    var_preds: pd.DataFrame,
    rf_preds: pd.DataFrame,
    actuals: dict[str, float],
) -> dict:
    """Compare VAR vs RF prediction accuracy for the test period.

    Parameters
    ----------
    var_preds : DataFrame
        VAR predictions with ``target_month``, ``predicted_inflasi_pct``.
    rf_preds : DataFrame
        RF predictions with ``target_month``, ``predicted_inflasi_pct``.
    actuals : dict
        Map of ``"YYYY-MM"`` → actual inflation % (e.g., ``{"2024-03": 3.05}``).

    Returns
    -------
    dict with keys ``rf_mae``, ``var_mae``, ``rf_rmse``, ``var_rmse``,
    ``details`` (list of per-month comparisons).
    """
    details = []
    for month_str, actual in actuals.items():
        var_val = var_preds.loc[
            var_preds["target_month"].astype(str) == month_str,
            "predicted_inflasi_pct",
        ]
        rf_val = rf_preds.loc[
            rf_preds["target_month"].astype(str) == month_str,
            "predicted_inflasi_pct",
        ]
        details.append({
            "month": month_str,
            "actual": actual,
            "rf_pred": float(rf_val.iloc[0]) if len(rf_val) > 0 else None,
            "var_pred": float(var_val.iloc[0]) if len(var_val) > 0 else None,
        })

    rf_actuals = [d["actual"] for d in details if d["rf_pred"] is not None]
    rf_preds_list = [d["rf_pred"] for d in details if d["rf_pred"] is not None]
    var_actuals = [d["actual"] for d in details if d["var_pred"] is not None]
    var_preds_list = [d["var_pred"] for d in details if d["var_pred"] is not None]

    result = {"details": details}
    if len(rf_actuals) > 0:
        rf_m = regression_metrics(np.array(rf_actuals), np.array(rf_preds_list))
        result.update({f"rf_{k}": v for k, v in rf_m.items()})
    if len(var_actuals) > 0:
        var_m = regression_metrics(np.array(var_actuals), np.array(var_preds_list))
        result.update({f"var_{k}": v for k, v in var_m.items()})
    return result
