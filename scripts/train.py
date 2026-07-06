#!/usr/bin/env python3
"""CLI: Train the inflation prediction model.

Usage:
    python scripts/train.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.pipeline.training_pipeline import TrainingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

if __name__ == "__main__":
    # Point to the actual data directory
    raw_dir = settings.DATA_DIR / "count_data"
    if raw_dir.exists():
        settings.RAW_DATA_DIR = raw_dir

    pipeline = TrainingPipeline()
    metrics = pipeline.run()

    print(f"\nDone! Model saved to {settings.MODEL_DIR / 'random_forest_inflation.joblib'}")
    print(f"Features saved to {settings.PROCESSED_DATA_DIR / 'monthly_features.parquet'}")
