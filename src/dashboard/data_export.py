"""Export model outputs as JSON-serializable dicts for the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np


class NpEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types and pandas Periods."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Period):
            return str(obj)
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        return super().default(obj)


def export_dashboard_data(
    feature_matrix: pd.DataFrame,
    predictions: pd.DataFrame,
    feature_importance: pd.DataFrame,
    model_metrics: dict,
    latest_prediction: dict | None = None,
) -> dict:
    """Bundle all dashboard data into a single JSON-serializable dict."""

    # Convert Period columns to strings for JSON
    fm = feature_matrix.copy()
    if "year_month" in fm.columns:
        fm["year_month"] = fm["year_month"].astype(str)

    preds = predictions.copy() if predictions is not None else pd.DataFrame()
    if not preds.empty and "target_month" in preds.columns:
        preds["target_month"] = preds["target_month"].astype(str)

    result: dict[str, Any] = {
        "metadata": {
            "generated_at": pd.Timestamp.now().isoformat(),
            "training_period": f"{fm['year_month'].min()} → {fm['year_month'].max()}",
            "n_months": len(fm),
            "n_features": len(fm.columns) - 2,  # exclude year_month + inflasi
        },
        "historical": fm.to_dict(orient="records"),
        "predictions": preds.to_dict(orient="records") if not preds.empty else [],
        "feature_importance": feature_importance.to_dict(orient="records"),
        "model_metrics": model_metrics,
        "latest_prediction": latest_prediction or {},
    }

    return result


def write_dashboard_json(data: dict, output_dir: Path) -> Path:
    """Write the dashboard data bundle as JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "dashboard_data.json"
    path.write_text(
        json.dumps(data, cls=NpEncoder, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path
