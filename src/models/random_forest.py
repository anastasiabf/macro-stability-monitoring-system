"""
Random Forest model for inflation prediction.

Uses scikit-learn's RandomForestRegressor with TimeSeriesSplit for
cross-validation (critical: never shuffle time-series data).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit

from src.config import settings

logger = logging.getLogger(__name__)

# Indonesian feature labels for model interpretation
FEATURE_LABELS_ID: dict[str, str] = {
    "likuiditas_m2": "Likuiditas (M2)",
    "bi_rate": "BI Rate",
    "kurs_usd_idr": "Nilai Tukar USD/IDR",
    "sentimen_socmed_It": "Sentimen Socmed (It)",
    "sentimen_socmed_Is": "Sentimen Socmed (Is)",
    "sentimen_socmed_normalized": "Sentimen Socmed (Normalized)",
    "sentimen_news_It": "Sentimen Berita (It)",
    "sentimen_news_Is": "Sentimen Berita (Is)",
    "sentimen_news_normalized": "Sentimen Berita (Normalized)",
}


def _get_feature_columns(feature_matrix: pd.DataFrame) -> list[str]:
    """Return feature columns (exclude year_month and target)."""
    exclude = {"year_month", "inflasi"}
    return [c for c in feature_matrix.columns if c not in exclude]


def train_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any] | None = None,
) -> RandomForestRegressor:
    """Train a Random Forest regressor.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Target vector (inflasi).
    params : dict, optional
        Override default hyperparameters.

    Returns
    -------
    Fitted RandomForestRegressor.
    """
    defaults = {
        "n_estimators": settings.RF_N_ESTIMATORS,
        "max_depth": settings.RF_MAX_DEPTH,
        "min_samples_split": settings.RF_MIN_SAMPLES_SPLIT,
        "random_state": settings.RF_RANDOM_STATE,
        "n_jobs": -1,
    }
    if params:
        defaults.update(params)

    model = RandomForestRegressor(**defaults)
    model.fit(X, y)
    logger.info(
        "Trained Random Forest: %d trees, OOB score=%.4f",
        model.n_estimators,
        model.score(X, y),
    )
    return model


def predict_rf(model: RandomForestRegressor, X: np.ndarray) -> np.ndarray:
    """Return predictions from a trained Random Forest."""
    return model.predict(X)


def predict_with_confidence(
    model: RandomForestRegressor,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions and confidence intervals (std across trees).

    Parameters
    ----------
    model : RandomForestRegressor
    X : np.ndarray

    Returns
    -------
    (predictions, std_dev) — use ``pred ± 1.96 * std`` for 95% CI.
    """
    tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
    mean_pred = tree_preds.mean(axis=0)
    std_pred = tree_preds.std(axis=0)
    return mean_pred, std_pred


def get_feature_importance(
    model: RandomForestRegressor,
    feature_names: list[str],
) -> pd.DataFrame:
    """Return feature importances with Indonesian labels, sorted descending.

    Parameters
    ----------
    model : RandomForestRegressor
    feature_names : list of str
        English feature column names.

    Returns
    -------
    DataFrame with columns: feature, feature_id, importance.
    """
    importances = model.feature_importances_
    labels = [FEATURE_LABELS_ID.get(f, f) for f in feature_names]

    df = pd.DataFrame({
        "feature": feature_names,
        "feature_id": labels,
        "importance": importances,
    })
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def cross_validate_rf(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
) -> list[dict[str, float]]:
    """TimeSeriesSplit cross-validation.

    Returns a list of dicts with keys: train_r2, test_r2, test_rmse, test_mae.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    results: list[dict[str, float]] = []

    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = RandomForestRegressor(
            n_estimators=settings.RF_N_ESTIMATORS,
            random_state=settings.RF_RANDOM_STATE,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        results.append({
            "fold": fold,
            "train_r2": r2_score(y_train, model.predict(X_train)),
            "test_r2": r2_score(y_test, y_pred),
            "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "test_mae": mean_absolute_error(y_test, y_pred),
        })
        logger.info("Fold %d: R²=%.4f, RMSE=%.4f", fold, results[-1]["test_r2"], results[-1]["test_rmse"])

    return results
