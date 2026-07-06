"""
Feature engineering: compute sentiment indexes, lag features, and build the
final feature matrix used for model training and prediction.

Returns BOTH normalized (for ML) and raw-scale (for display) matrices.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Feature-column name constants
COL_SENTIMEN_SOCMED = "sentimen_socmed"
COL_SENTIMEN_NEWS = "sentimen_news"
COL_LIKUIDITAS = "likuiditas_m2"
COL_BI_RATE = "bi_rate"
COL_KURS = "kurs_usd_idr"
COL_IHK = "ihk"
COL_INFLASI = "inflasi"


def compute_sentiment_index(
    monthly_counts: pd.DataFrame,
    prefix: str = COL_SENTIMEN_SOCMED,
) -> pd.DataFrame:
    """Compute sentiment indexes from monthly aggregated counts.

    Returns DataFrame with columns: year_month, {prefix}_It, {prefix}_Is, {prefix}_normalized.
    """
    df = monthly_counts.copy()

    df[f"{prefix}_It"] = df["negative"] / df["total"].replace(0, np.nan)
    df[f"{prefix}_Is"] = df["negative"] - df["positive"]

    max_abs = df[f"{prefix}_Is"].abs().max()
    if max_abs > 0:
        df[f"{prefix}_normalized"] = df[f"{prefix}_Is"].abs() / max_abs
    else:
        df[f"{prefix}_normalized"] = 0.0

    logger.info(
        "Sentiment index %s: It range [%.3f, %.3f], normalized Is max=%.0f",
        prefix,
        df[f"{prefix}_It"].min(),
        df[f"{prefix}_It"].max(),
        max_abs,
    )
    return df[["year_month", f"{prefix}_It", f"{prefix}_Is", f"{prefix}_normalized"]]


def add_lag_features(
    df: pd.DataFrame,
    col: str,
    lags: tuple[int, ...] = (1,),
) -> pd.DataFrame:
    """Add lagged versions of a column."""
    df = df.copy()
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def l2_normalize(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply L2 normalization to *columns*, return (normalized_df, norms_dict)."""
    df = df.copy()
    norms: dict[str, float] = {}
    for col in columns:
        norm = float(np.sqrt((df[col] ** 2).sum()))
        norms[col] = norm
        if norm > 0:
            df[col] = df[col] / norm
        else:
            df[col] = 0.0
    return df, norms


def denormalize(df: pd.DataFrame, norms: dict[str, float]) -> pd.DataFrame:
    """Reverse L2 normalization using saved norms."""
    df = df.copy()
    for col, norm in norms.items():
        if col in df.columns and norm > 0:
            df[col] = df[col] * norm
    return df


# ---------------------------------------------------------------------------
#  Feature matrix builder — returns BOTH raw + normalized
# ---------------------------------------------------------------------------


def build_feature_matrix(
    socmed_index: pd.DataFrame,
    news_index: pd.DataFrame,
    liquidity: pd.DataFrame,
    bi_rates: pd.DataFrame,
    forex: pd.DataFrame,
    inflasi: pd.DataFrame,
    *,
    ihk_data: pd.DataFrame | None = None,
    lags: tuple[int, ...] = (1,),
    normalize: bool = True,
) -> dict:
    """Join all data sources into feature matrices.

    Returns
    -------
    dict with keys:
        - ``normalized`` : DataFrame — L2-normalized matrix for ML training
        - ``raw`` : DataFrame — original-scale matrix for display/charts
        - ``l2_norms`` : dict — column → L2 norm (for back-transformation)
    """
    # ---- Build the raw (original-scale) matrix first ----
    mat = liquidity.rename(columns={"m2": COL_LIKUIDITAS})
    mat = mat.merge(bi_rates, on="year_month", how="outer")
    mat = mat.merge(forex, on="year_month", how="outer")

    if ihk_data is not None:
        mat = mat.merge(ihk_data[["year_month", COL_IHK]], on="year_month", how="outer")

    mat = mat.merge(socmed_index, on="year_month", how="outer")
    mat = mat.merge(news_index, on="year_month", how="outer")
    mat = mat.merge(inflasi, on="year_month", how="outer")

    mat = mat.sort_values("year_month").reset_index(drop=True)
    mat = mat.dropna(subset=[COL_INFLASI])

    # Save raw before any normalization
    mat_raw = mat.copy()

    # ---- Normalize ----
    # Determine columns to normalize (all numeric except year_month and inflasi)
    skip = {"year_month", COL_INFLASI}
    norm_cols = [c for c in mat.columns if c not in skip and mat[c].dtype in ("float64", "int64", "float32")]
    l2_norms: dict[str, float] = {}

    if normalize and norm_cols:
        mat, l2_norms = l2_normalize(mat, norm_cols)

    # ---- Lag features on normalized matrix ----
    for col in norm_cols:
        mat = add_lag_features(mat, col, lags=lags)

    # ---- Also add lag features to raw matrix (on original scale) ----
    for col in norm_cols:
        mat_raw = add_lag_features(mat_raw, col, lags=lags)

    logger.info(
        "Feature matrix: %d months × %d features (normalized), %d columns (raw)",
        len(mat), mat.shape[1], mat_raw.shape[1],
    )

    return {
        "normalized": mat,
        "raw": mat_raw,
        "l2_norms": l2_norms,
    }


def save_norms(norms: dict[str, float], path) -> None:
    """Save L2 normalization parameters as JSON."""
    path = pd.io.common.get_handle(path, "w").handle if hasattr(path, "write") else open(str(path), "w")
    if hasattr(path, "write"):
        json.dump(norms, path, indent=2)
        path.close()
    else:
        with open(str(path), "w") as f:
            json.dump(norms, f, indent=2)


def load_norms(path) -> dict[str, float]:
    """Load L2 normalization parameters from JSON."""
    with open(str(path)) as f:
        return json.load(f)
