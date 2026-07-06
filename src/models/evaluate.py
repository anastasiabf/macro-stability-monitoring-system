"""
Model evaluation metrics and backtesting.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return a dict of regression metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def backtest(
    X: np.ndarray,
    y: np.ndarray,
    train_fn: Any,
    window: int = 3,
) -> pd.DataFrame:
    """Simple walk-forward backtest.

    For each step, train on all data up to *t-1*, predict *t*.

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray
    train_fn : callable
        Function that takes (X_train, y_train) and returns a model with
        a ``.predict(X)`` method.
    window : int
        Minimum initial training window size.

    Returns
    -------
    DataFrame with columns: actual, predicted, error.
    """
    results: list[dict] = []

    for t in range(window, len(y)):
        X_train, y_train = X[:t], y[:t]
        X_test, y_test = X[t : t + 1], y[t : t + 1]

        model = train_fn(X_train, y_train)
        pred = model.predict(X_test)[0]

        results.append({
            "step": t,
            "actual": float(y_test[0]),
            "predicted": float(pred),
            "error": float(pred - y_test[0]),
        })

    df = pd.DataFrame(results)
    logger.info(
        "Backtest (%d steps): MAE=%.4f, RMSE=%.4f",
        len(df),
        mean_absolute_error(df["actual"], df["predicted"]),
        np.sqrt(mean_squared_error(df["actual"], df["predicted"])),
    )
    return df
