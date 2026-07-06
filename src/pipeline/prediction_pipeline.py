"""
Prediction pipeline: ARIMA-forecast variables (raw scale), normalize,
feed through Random Forest, back-transform inflation prediction to real %.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src.config import settings
from src.etl.loader import read_parquet
from src.models.random_forest import _get_feature_columns, predict_with_confidence
from src.models.registry import load_model

logger = logging.getLogger(__name__)

# Columns forecast with ARIMA (all variables — sentiment uses ARIMA with clipping)
_ARIMA_COLS = [
    "likuiditas_m2",
    "bi_rate",
    "kurs_usd_idr",
    "sentimen_socmed_It",
    "sentimen_socmed_Is",
    "sentimen_socmed_normalized",
    "sentimen_news_It",
    "sentimen_news_Is",
    "sentimen_news_normalized",
]

# Columns that must stay in [0, 1]
_CLIP_01 = {"sentimen_socmed_normalized", "sentimen_news_normalized", "sentimen_socmed_It", "sentimen_news_It"}

# Columns where outlier capping should be applied before ARIMA (raw scale)
# Cap at 95th percentile to prevent the Feb 2024 spike from exploding forecasts
_OUTLIER_CAP_COLS = {"sentimen_socmed_Is", "sentimen_news_Is"}

_ALL_FORECAST_COLS = _ARIMA_COLS


class PredictionPipeline:
    """Load models, forecast variables, predict inflation in real %."""

    def __init__(self):
        self.feature_matrix: pd.DataFrame | None = None       # normalized (for ML)
        self.feature_matrix_raw: pd.DataFrame | None = None   # original scale (for charts)
        self.rf_model = None
        self.feature_names: list[str] = []
        self.metadata = None
        self.l2_norms: dict[str, float] = {}
        self.arima_models: dict[str, object] = {}

    # ------------------------------------------------------------------
    #  Load
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load feature matrices, RF model, norms, and train ARIMA on RAW scale."""
        logger.info("Loading trained pipeline…")

        self.feature_matrix = read_parquet("monthly_features")
        self.feature_names = _get_feature_columns(self.feature_matrix)

        # Load raw-scale matrix for charts + ARIMA training
        try:
            self.feature_matrix_raw = read_parquet("monthly_features_raw")
        except FileNotFoundError:
            logger.warning("monthly_features_raw.parquet not found — using normalized")
            self.feature_matrix_raw = self.feature_matrix

        self.rf_model, self.metadata = load_model("random_forest_inflation")
        self.l2_norms = self.metadata.extra.get("l2_norms", {})

        # Also try loading from JSON file
        norms_path = settings.PROCESSED_DATA_DIR / "l2_norms.json"
        if not self.l2_norms and norms_path.exists():
            self.l2_norms = json.loads(norms_path.read_text())

        # Train ARIMA on RAW-scale data
        self._train_arima_models()

        logger.info(
            "Pipeline loaded: %d features, %d ARIMA models, %d L2 norms",
            len(self.feature_names), len(self.arima_models), len(self.l2_norms),
        )

    # ------------------------------------------------------------------
    #  ARIMA on RAW scale
    # ------------------------------------------------------------------

    def _train_arima_models(self) -> None:
        """Fit ARIMA on RAW-scale data for ALL forecastable columns.

        Sentiment columns with outliers are capped at the 95th percentile
        before fitting to prevent ARIMA from extrapolating spikes.
        """
        logger.info("Training ARIMA models on raw-scale data…")
        df = self.feature_matrix_raw.sort_values("year_month")

        for col in _ARIMA_COLS:
            if col not in df.columns:
                continue
            series = df.set_index("year_month")[col].dropna()
            if len(series) < 5:
                logger.warning("  ARIMA skip %s: too few obs (%d)", col, len(series))
                continue

            # Cap outliers for sentiment Is columns
            if col in _OUTLIER_CAP_COLS:
                cap = series.quantile(0.95)
                original_max = series.max()
                series = series.clip(upper=cap)
                logger.info("  ARIMA %s: capped at %.0f (was %.0f)", col, cap, original_max)

            try:
                from statsmodels.tsa.arima.model import ARIMA
                model = ARIMA(series.values, order=(1, 1, 1))
                self.arima_models[col] = model.fit()
                logger.info("  ARIMA %s: AIC=%.2f", col, self.arima_models[col].aic)
            except Exception as e:
                logger.warning("  ARIMA %s failed: %s — falling back to last value", col, e)

    # ------------------------------------------------------------------
    #  Predict inflation in real %
    # ------------------------------------------------------------------

    def predict(self, target_month: str | pd.Period) -> dict:
        """Predict inflation for a single month.

        Returns dict with real-scale predictions + normalized values.
        """
        if self.rf_model is None:
            self.load()

        target = (
            pd.Period(target_month, freq="M")
            if isinstance(target_month, str)
            else target_month
        )

        # Check if we already have actual data for this month
        existing_raw = self.feature_matrix_raw[
            self.feature_matrix_raw["year_month"] == target
        ]
        if not existing_raw.empty and not pd.isna(existing_raw["inflasi"].iloc[0]):
            val = float(existing_raw["inflasi"].iloc[0])
            return {
                "target_month": str(target),
                "predicted_inflasi_pct": val,
                "predicted_inflasi_normalized": 0.0,
                "ci_lower_pct": val,
                "ci_upper_pct": val,
                "ci_lower": 0.0, "ci_upper": 0.0,
                "std_dev": 0.0,
                "is_actual": True,
            }

        # ---- Forecast each variable on RAW scale ----
        raw_forecasts = self._forecast_variables_raw(target)

        # ---- Normalize the forecasts using L2 norms ----
        norm_row = {}
        for col, val in raw_forecasts.items():
            norm = self.l2_norms.get(col, 1.0)
            norm_row[col] = val / norm if norm > 0 else val

        # ---- Assemble normalized feature row ----
        row = self._assemble_norm_row(target, norm_row)

        # ---- Predict with RF (normalized space) ----
        X = row[self.feature_names].values.astype(float).reshape(1, -1)
        pred_norm, std_norm = predict_with_confidence(self.rf_model, X)
        ci_norm = 1.96 * std_norm[0]

        # ---- Back-transform to REAL inflation % ----
        inflasi_norm = self.l2_norms.get("inflasi", 1.0)
        pred_pct = float(pred_norm[0] * inflasi_norm)
        ci_lower_pct = float((pred_norm[0] - ci_norm) * inflasi_norm)
        ci_upper_pct = float((pred_norm[0] + ci_norm) * inflasi_norm)

        return {
            "target_month": str(target),
            "predicted_inflasi_pct": pred_pct,
            "ci_lower_pct": ci_lower_pct,
            "ci_upper_pct": ci_upper_pct,
            "predicted_inflasi_normalized": float(pred_norm[0]),
            "ci_lower": float(pred_norm[0] - ci_norm),
            "ci_upper": float(pred_norm[0] + ci_norm),
            "std_dev": float(std_norm[0]),
            "is_actual": False,
            "variable_forecasts_raw": raw_forecasts,
        }

    def predict_range(
        self,
        start_month: str | pd.Period,
        end_month: str | pd.Period,
    ) -> pd.DataFrame:
        """Predict for a range of months, returning real-scale values."""
        start = pd.Period(start_month, freq="M") if isinstance(start_month, str) else start_month
        end = pd.Period(end_month, freq="M") if isinstance(end_month, str) else end_month

        results: list[dict] = []
        current = start
        while current <= end:
            pred = self.predict(current)
            actual = self._get_actual_inflasi_raw(current)
            results.append({**pred, "actual_inflasi_pct": actual})
            current += 1

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    #  Variable forecasting (RAW scale)
    # ------------------------------------------------------------------

    def _forecast_variables_raw(self, target: pd.Period) -> dict[str, float]:
        """Forecast each variable on RAW scale using ARIMA.

        Sentiment [0,1] columns are clipped; outlier-prone columns are capped.
        """
        last_month = self.feature_matrix_raw["year_month"].max()
        steps = _months_between(last_month, target)
        df = self.feature_matrix_raw.sort_values("year_month")

        forecasts: dict[str, float] = {}

        for col in _ARIMA_COLS:
            if col not in df.columns:
                continue
            if col not in self.arima_models:
                # Fallback: use last value
                forecasts[col] = float(df[col].dropna().iloc[-1])
                continue

            try:
                from src.models.arima_model import forecast_arima
                fc = forecast_arima(self.arima_models[col], steps=steps)
                val = float(fc[-1])
            except Exception as e:
                logger.warning("  ARIMA forecast %s failed: %s — using last value", col, e)
                val = float(df[col].dropna().iloc[-1])

            # Clip [0,1] columns to valid range
            if col in _CLIP_01:
                val = max(0.0, min(1.0, val))

            # Cap outlier-prone columns
            if col in _OUTLIER_CAP_COLS:
                cap = df[col].quantile(0.95)
                val = min(val, cap * 1.2)  # allow slight increase but not explosion

            forecasts[col] = val

        return forecasts

    def _assemble_norm_row(
        self, target: pd.Period, norm_forecasts: dict[str, float],
    ) -> pd.DataFrame:
        """Build normalized feature row from normalized forecasts."""
        row = self.feature_matrix.iloc[[-1]].copy()
        row["year_month"] = target

        for col, val in norm_forecasts.items():
            if col in row.columns:
                row[col] = val

        # Lag features: use previous month's normalized value
        for col in self.feature_names:
            if col.endswith("_lag1"):
                base_col = col.replace("_lag1", "")
                if base_col in norm_forecasts:
                    # Use the previous month's normalized value from the feature matrix
                    row[col] = self.feature_matrix[base_col].dropna().iloc[-1]

        return row

    # ------------------------------------------------------------------
    #  Forecast data for dashboard charts (RAW scale)
    # ------------------------------------------------------------------

    def get_var_forecasts_df(
        self, start_month: str | pd.Period, end_month: str | pd.Period,
    ) -> pd.DataFrame:
        """Return DataFrame of RAW-scale variable forecasts for chart display."""
        start = pd.Period(start_month, freq="M") if isinstance(start_month, str) else start_month
        end = pd.Period(end_month, freq="M") if isinstance(end_month, str) else end_month

        rows: list[dict] = []
        current = start
        while current <= end:
            forecasts = self._forecast_variables_raw(current)
            forecasts["year_month"] = str(current)
            rows.append(forecasts)
            current += 1

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    def _get_actual_inflasi_raw(self, month: pd.Period) -> float | None:
        row = self.feature_matrix_raw[self.feature_matrix_raw["year_month"] == month]
        if row.empty or pd.isna(row["inflasi"].iloc[0]):
            return None
        return float(row["inflasi"].iloc[0])

    def get_historical_data_raw(self) -> pd.DataFrame:
        """Return raw-scale feature matrix for dashboard charts."""
        if self.feature_matrix_raw is None:
            self.load()
        return self.feature_matrix_raw

    def get_feature_importance(self) -> pd.DataFrame:
        path = settings.PROCESSED_DATA_DIR / "feature_importance.csv"
        if path.exists():
            return pd.read_csv(path)
        return pd.DataFrame()

    def get_model_metrics(self) -> dict:
        if self.metadata:
            real = self.metadata.extra.get("metrics_real", {})
            if real:
                return real
            return self.metadata.metrics
        return {}

    def get_l2_norms(self) -> dict[str, float]:
        return self.l2_norms


def _months_between(a: pd.Period, b: pd.Period) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)
