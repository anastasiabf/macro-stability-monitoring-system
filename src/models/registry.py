"""
Model registry: save/load trained models with metadata.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Metadata for a serialized model.

    Extra keyword arguments are accepted and stored in ``extra``.
    """

    name: str
    version: str = "1.0.0"
    train_date: str = field(default_factory=lambda: datetime.now().isoformat())
    feature_names: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def save_model(
    model: Any,
    name: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a model and its metadata.

    Parameters
    ----------
    model : any object
        The fitted model to serialize.
    name : str
        Base filename without extension (e.g., ``"random_forest_inflation"``).
    metadata : dict, optional
        Extra metadata fields merged into ModelMetadata.

    Returns
    -------
    Path of the saved model file.
    """
    settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = settings.MODEL_DIR / f"{name}.joblib"
    meta_path = settings.MODEL_DIR / f"{name}.json"

    meta_dict = metadata or {}
    # Separate known fields from extras
    known = {f.name for f in ModelMetadata.__dataclass_fields__.values()}
    meta_kwargs = {k: v for k, v in meta_dict.items() if k in known}
    extra_fields = {k: v for k, v in meta_dict.items() if k not in known}
    meta_kwargs.setdefault("name", name)
    meta = ModelMetadata(**meta_kwargs)
    if extra_fields:
        meta.extra = {**meta.extra, **extra_fields}
    model_data = {"model": model, "metadata": meta}

    joblib.dump(model_data, model_path)
    meta_path.write_text(json.dumps(meta.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved model: %s", model_path)
    return model_path


def load_model(name: str) -> tuple[Any, ModelMetadata]:
    """Load a model and its metadata.

    Returns
    -------
    (model_object, ModelMetadata)
    """
    model_path = settings.MODEL_DIR / f"{name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    data = joblib.load(model_path)
    model = data["model"]

    # Handle both dict and dataclass metadata
    raw_meta = data.get("metadata", {})
    if isinstance(raw_meta, ModelMetadata):
        metadata = raw_meta
    else:
        metadata = ModelMetadata(**raw_meta)

    logger.info("Loaded model: %s (trained %s)", name, metadata.train_date)
    return model, metadata
