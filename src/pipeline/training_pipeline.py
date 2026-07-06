"""
Training pipeline: orchestrates the full model training workflow.

ETL → features (raw + normalized) → train RF → evaluate → save.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src.config import settings
from src.etl.extractors import (
    load_bi_rates,
    load_forex,
    load_inflasi,
    load_liquidity,
    load_news_sentiment,
    load_socmed_sentiment,
)
from src.etl.features import build_feature_matrix, compute_sentiment_index
from src.etl.loader import write_parquet
from src.etl.transformers import aggregate_monthly_sentiment, standardize_sentiment
from src.models.arima_model import train_arima_on_column
from src.models.evaluate import regression_metrics
from src.models.random_forest import (
    cross_validate_rf,
    get_feature_importance,
    train_random_forest,
    _get_feature_columns,
)
from src.models.registry import save_model

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """Orchestrate ETL → features → train → evaluate → save."""

    def __init__(self, train_start: str | None = None, train_end: str | None = None):
        self.train_start = train_start or settings.TRAIN_START
        self.train_end = train_end or settings.TRAIN_END
        self.feature_matrix: pd.DataFrame | None = None      # normalized (for ML)
        self.feature_matrix_raw: pd.DataFrame | None = None  # original scale (for display)
        self.l2_norms: dict[str, float] = {}
        self.rf_model = None
        self.feature_names: list[str] = []
        self.metrics: dict = {}

    def run(self) -> dict:
        """Execute the full training pipeline. Returns metrics dict."""
        logger.info("=" * 50)
        logger.info("TRAINING PIPELINE START")
        logger.info("=" * 50)

        self._etl()
        self._train_rf()
        self._evaluate()
        self._save()
        self._report()

        logger.info("TRAINING PIPELINE COMPLETE")
        return self.metrics

    # ------------------------------------------------------------------
    #  Step 1: ETL
    # ------------------------------------------------------------------

    def _etl(self) -> None:
        logger.info("Step 1/3: Running ETL pipeline…")

        raw_dir = settings.RAW_DATA_DIR if settings.RAW_DATA_DIR.exists() else settings.DATA_DIR / "count_data"

        socmed = load_socmed_sentiment(raw_dir / "data_socmed_sentiment_all.jsonl")
        news = load_news_sentiment(raw_dir / "data_news_sentiment.jsonl")
        liq = load_liquidity(raw_dir / "data_liquidity.jsonl")
        bi = load_bi_rates(raw_dir / "bi_rates.jsonl")
        fx = load_forex(raw_dir / "kurs_rate.jsonl")
        inf = load_inflasi(raw_dir / "data_inflasi.jsonl")

        socmed_clean = standardize_sentiment(socmed)
        news_clean = standardize_sentiment(news)

        socmed_monthly = aggregate_monthly_sentiment(socmed_clean)
        news_monthly = aggregate_monthly_sentiment(news_clean)

        socmed_idx = compute_sentiment_index(socmed_monthly, prefix="sentimen_socmed")
        news_idx = compute_sentiment_index(news_monthly, prefix="sentimen_news")

        result = build_feature_matrix(
            socmed_idx, news_idx, liq, bi, fx, inf,
            lags=(1,),
            normalize=True,
        )

        self.l2_norms = result["l2_norms"]
        norm_mat = result["normalized"]
        raw_mat = result["raw"]

        # Filter to training date range
        start = pd.Period(self.train_start, freq="M")
        end = pd.Period(self.train_end, freq="M")

        self.feature_matrix = norm_mat[
            (norm_mat["year_month"] >= start) & (norm_mat["year_month"] <= end)
        ].dropna()

        self.feature_matrix_raw = raw_mat[
            (raw_mat["year_month"] >= start) & (raw_mat["year_month"] <= end)
        ].dropna()

        self.feature_names = _get_feature_columns(self.feature_matrix)
        logger.info(
            "Training range: %s → %s (%d months, %d features)",
            start, end, len(self.feature_matrix), len(self.feature_names),
        )

    # ------------------------------------------------------------------
    #  Step 2: Train Random Forest
    # ------------------------------------------------------------------

    def _train_rf(self) -> None:
        logger.info("Step 2/3: Training Random Forest…")

        df = self.feature_matrix.dropna()
        X = df[self.feature_names].values
        y = df["inflasi"].values

        self.rf_model = train_random_forest(X, y)

        cv_results = cross_validate_rf(X, y, n_splits=3)
        self.cv_results = cv_results
        self.importance_df = get_feature_importance(self.rf_model, self.feature_names)

    # ------------------------------------------------------------------
    #  Step 3: Evaluate (on normalized + back-transform for reporting)
    # ------------------------------------------------------------------

    def _evaluate(self) -> None:
        logger.info("Step 3/3: Evaluating model…")

        df = self.feature_matrix.dropna()
        X = df[self.feature_names].values
        y = df["inflasi"].values

        y_pred_norm = self.rf_model.predict(X)
        self.metrics = regression_metrics(y, y_pred_norm)

        # Back-transform to real inflation scale
        inflasi_norm = self.l2_norms.get("inflasi", 1.0)
        y_real = y * inflasi_norm
        y_pred_real = y_pred_norm * inflasi_norm

        self.metrics_real = regression_metrics(y_real, y_pred_real)
        self.y_real = y_real
        self.y_pred_real = y_pred_real
        self.months = df["year_month"].astype(str).tolist()

        logger.info("Metrics (normalized): MAE=%.4f, RMSE=%.4f, R²=%.4f",
                     self.metrics["mae"], self.metrics["rmse"], self.metrics["r2"])
        logger.info("Metrics (real %%):      MAE=%.4f%%, RMSE=%.4f%%, R²=%.4f",
                     self.metrics_real["mae"], self.metrics_real["rmse"], self.metrics_real["r2"])

    # ------------------------------------------------------------------
    #  Save
    # ------------------------------------------------------------------

    def _save(self) -> None:
        # Save RF model with norms included
        save_model(
            self.rf_model,
            "random_forest_inflation",
            metadata={
                "feature_names": self.feature_names,
                "metrics": self.metrics,
                "metrics_real": self.metrics_real,
                "cv_results": self.cv_results,
                "params": self.rf_model.get_params(),
                "l2_norms": self.l2_norms,
                "description": "Random Forest for Indonesian inflation prediction",
            },
        )

        # Save normalized matrix (for ML)
        write_parquet(self.feature_matrix, "monthly_features")

        # Save raw-scale matrix (for dashboard charts)
        write_parquet(self.feature_matrix_raw, "monthly_features_raw")

        # Save L2 norms separately (easy lookup)
        norms_path = settings.PROCESSED_DATA_DIR / "l2_norms.json"
        norms_path.write_text(json.dumps(self.l2_norms, indent=2, ensure_ascii=False))
        logger.info("Saved L2 norms to %s", norms_path)

        # Save feature importance
        self.importance_df.to_csv(
            settings.PROCESSED_DATA_DIR / "feature_importance.csv",
            index=False,
        )

    # ------------------------------------------------------------------
    #  Report
    # ------------------------------------------------------------------

    def _report(self) -> None:
        print("\n" + "=" * 60)
        print("  TRAINING RESULTS")
        print("=" * 60)
        print(f"  Training period : {self.train_start} → {self.train_end}")
        print(f"  Observations    : {len(self.feature_matrix)} months")
        print(f"  Features        : {len(self.feature_names)}")
        print()
        print("  Metrics (REAL scale — inflasi %):")
        print(f"    MAE  : {self.metrics_real['mae']:.4f}%")
        print(f"    RMSE : {self.metrics_real['rmse']:.4f}%")
        print(f"    R²   : {self.metrics_real['r2']:.4f}")
        print()
        print("  Actual vs Predicted (real %):")
        for i, (m, a, p) in enumerate(zip(self.months, self.y_real, self.y_pred_real)):
            marker = " ← predicted" if i >= len(self.y_real) - 3 else ""
            print(f"    {m}: actual={a:.2f}%  predicted={p:.2f}%{marker}")
        print()
        print("  Top 5 Feature Importance:")
        for _, row in self.importance_df.head(5).iterrows():
            print(f"    {row['feature_id']:<35s} {row['importance']:.4f}")
        print("=" * 60)
