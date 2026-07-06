"""
ARIMA model for univariate time-series forecasting.

Used to fill missing values for predictor variables (liquidity, BI rate,
CPI, exchange rate) when data for the target prediction month is not yet
available.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.config import settings

logger = logging.getLogger(__name__)

# Suppress convergence warnings for small datasets
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=FutureWarning)


def train_arima(
    series: pd.Series,
    order: tuple[int, int, int] | None = None,
) -> Any:
    """Fit an ARIMA model to a univariate time series.

    Parameters
    ----------
    series : pd.Series
        Time series indexed by a datetime-like index or sorted chronologically.
    order : tuple, optional
        (p, d, q) order. Defaults to ``settings.ARIMA_ORDER``.

    Returns
    -------
    Fitted ARIMA results object.
    """
    order = order or settings.ARIMA_ORDER
    series = series.dropna()

    if len(series) < 5:
        raise ValueError(f"Need at least 5 observations for ARIMA, got {len(series)}")

    model = ARIMA(series.values, order=order)
    fitted = model.fit()
    logger.info(
        "ARIMA%s trained on %d obs, AIC=%.2f",
        order,
        len(series),
        fitted.aic,
    )
    return fitted


def forecast_arima(model: Any, steps: int = 1) -> np.ndarray:
    """Forecast *steps* periods ahead.

    Returns
    -------
    np.ndarray of predicted values.
    """
    forecast_result = model.forecast(steps=steps)
    # statsmodels may return a list or ndarray; normalise
    if hasattr(forecast_result, "values"):
        return forecast_result.values
    return np.atleast_1d(np.asarray(forecast_result, dtype=float))


def train_arima_on_column(
    df: pd.DataFrame,
    col: str,
    order: tuple[int, int, int] | None = None,
) -> Any:
    """Convenience: train ARIMA on a sorted DataFrame column.

    The DataFrame must have a ``year_month`` column and be sorted ascending.
    """
    series = df.set_index("year_month")[col].dropna().sort_index()
    return train_arima(series, order)


def predict_next_value(
    model: Any,
    df: pd.DataFrame,
    col: str,
    target_period: pd.Period,
) -> float:
    """Use ARIMA to predict the next value of a column for a target period."""
    steps = _count_steps_needed(df, target_period)
    if steps <= 0:
        # We already have the value
        row = df[df["year_month"] == target_period]
        if not row.empty and not pd.isna(row[col].iloc[0]):
            return row[col].iloc[0]
        steps = 1

    forecast = forecast_arima(model, steps=steps)
    return float(forecast[-1])


def _count_steps_needed(df: pd.DataFrame, target_period: pd.Period) -> int:
    """How many forecast steps needed from the last observed month."""
    max_month = df["year_month"].max()
    # Convert Period difference to integer months
    return (target_period.year - max_month.year) * 12 + (target_period.month - max_month.month)
