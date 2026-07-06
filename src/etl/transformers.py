"""
Transformers: clean, standardize, and aggregate raw DataFrames.

Each function accepts a raw DataFrame (from an extractor) and returns a
clean DataFrame indexed by ``year_month``, ready for feature engineering.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def standardize_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Clean social-media sentiment DataFrame.

    - Drops duplicates
    - Ensures sentiment is lowercase (positive / negative / neutral)
    """
    df = df.drop_duplicates(subset=["id"])
    df["sentiment"] = df["sentiment"].str.strip().str.lower()
    logger.info("Standardized sentiment: %d unique records", len(df))
    return df


def aggregate_monthly_sentiment(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment",
) -> pd.DataFrame:
    """Aggregate daily sentiment records to monthly counts per sentiment label.

    Returns a DataFrame with columns:
        year_month, negative, neutral, positive, total
    """
    counts = (
        df.groupby(["year_month", sentiment_col])
        .size()
        .unstack(fill_value=0)
    )

    # Ensure all three sentiment columns exist
    for s in ("negative", "neutral", "positive"):
        if s not in counts.columns:
            counts[s] = 0

    counts = counts[["negative", "neutral", "positive"]]
    counts["total"] = counts.sum(axis=1)
    counts = counts.reset_index()
    logger.info("Aggregated sentiment monthly: %d months", len(counts))
    return counts


# ---------------------------------------------------------------------------
#  Numeric cleaners
# ---------------------------------------------------------------------------


def clean_numeric(series: pd.Series) -> pd.Series:
    """Strip '%', 'Rp', commas from a numeric string Series and convert to float."""
    return (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("Rp", "", regex=False)
        .str.strip()
        .pipe(pd.to_numeric, errors="coerce")
    )
