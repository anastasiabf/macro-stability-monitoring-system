"""Loader: read/write processed DataFrames as Parquet files."""

import logging
from pathlib import Path

import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)


def write_parquet(df: pd.DataFrame, name: str) -> Path:
    """Save a DataFrame as Parquet in the processed data directory.

    Parameters
    ----------
    df : DataFrame
    name : str
        File name without extension (e.g. ``"monthly_features"``).

    Returns
    -------
    Path of the written file.
    """
    settings.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.PROCESSED_DATA_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    logger.info("Wrote %s (%d rows × %d cols)", path, len(df), df.shape[1])
    return path


def read_parquet(name: str) -> pd.DataFrame:
    """Read a Parquet file from the processed data directory."""
    path = settings.PROCESSED_DATA_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed file not found: {path}")
    df = pd.read_parquet(path)
    # Restore PeriodIndex if year_month column exists
    if "year_month" in df.columns:
        df["year_month"] = pd.PeriodIndex(df["year_month"], freq="M")
    logger.info("Read %s (%d rows × %d cols)", path, len(df), df.shape[1])
    return df
