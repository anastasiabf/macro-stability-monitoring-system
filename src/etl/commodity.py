"""
Commodity price data: historical (from output.jsonl) + ARIMA predictions
(from commodity_prediction.xlsx). Used for IHK derivation and dashboard charts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)

# The 10 key Bank Indonesia commodities
_KEY_COMMODITIES = [
    "Beras", "Cabai Rawit", "Telur Ayam", "Bawang Putih",
    "Daging Sapi", "Bawang Merah", "Daging Ayam", "Gula",
    "Cabai Merah", "Minyak Goreng",
]

# Approximate weights for IHK calculation (normalized to sum=1)
# Based on typical Indonesian CPI basket weights for food items
_COMMODITY_WEIGHTS: dict[str, float] = {
    "Beras": 0.20, "Cabai Rawit": 0.08, "Telur Ayam": 0.10,
    "Bawang Putih": 0.07, "Daging Sapi": 0.12, "Bawang Merah": 0.07,
    "Daging Ayam": 0.12, "Gula": 0.08, "Cabai Merah": 0.08,
    "Minyak Goreng": 0.08,
}

# Month name map (English → number) for parsing
_EN_MONTHS: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


def load_historical_prices(path: Path | None = None) -> pd.DataFrame:
    """Load historical commodity prices from output_ihk.jsonl.

    Returns DataFrame with columns: year_month, commodity, price.
    Data is aggregated as national monthly average across all locations.
    """
    path = path or settings.DATA_DIR / "output_ihk.jsonl"
    if not path.exists():
        # Fallback to output.jsonl
        path = settings.DATA_DIR / "output.jsonl"
    if not path.exists():
        logger.warning("No commodity price data found")
        return pd.DataFrame(columns=["year_month", "commodity", "price"])

    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line.strip())
            records.append(obj)

    df = pd.DataFrame(records)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price", "date"])

    # Handle both 'category' and 'commodity_category' column names
    cat_col = "category" if "category" in df.columns else "commodity_category"
    df = df.rename(columns={cat_col: "commodity"})

    # Parse date → Period[M]
    df["year_month"] = df["date"].apply(_parse_date_en)

    # Filter to key commodities
    df = df[df["commodity"].isin(_KEY_COMMODITIES)]

    # National monthly average
    monthly = df.groupby(["year_month", "commodity"])["price"].mean().reset_index()
    monthly = monthly.sort_values(["commodity", "year_month"]).reset_index(drop=True)

    logger.info("Loaded %d monthly price records for %d commodities (%d raw rows)",
                 len(monthly), monthly["commodity"].nunique(), len(df))
    return monthly


def load_predictions(path: Path | None = None) -> pd.DataFrame:
    """Load ARIMA commodity predictions from Excel.

    Returns DataFrame with columns: year_month, commodity, price, is_predicted.
    """
    path = path or settings.DATA_DIR / "static" / "commodity_prediction.xlsx"
    if not path.exists():
        logger.warning("commodity_prediction.xlsx not found at %s", path)
        return pd.DataFrame(columns=["year_month", "commodity", "price", "is_predicted"])

    df = pd.read_excel(path)

    # Build year_month
    month_map = {
        "june": 6, "july": 7, "august": 8, "september": 9,
        "october": 10, "november": 11, "december": 12,
    }
    df["month_num"] = df["Month"].str.lower().map(month_map)
    df["year_month"] = df.apply(
        lambda r: pd.Period(year=int(r["Year"]), month=int(r["month_num"]), freq="M"),
        axis=1,
    )

    result = pd.DataFrame({
        "year_month": df["year_month"],
        "commodity": df["Komoditas"],
        "price": df["Prediction"],
        "is_predicted": True,
    })

    result = result.sort_values(["commodity", "year_month"]).reset_index(drop=True)
    logger.info("Loaded %d prediction records for %d commodities",
                 len(result), result["commodity"].nunique())
    return result


def build_commodity_timeline(
    historical: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Combine historical and predicted prices into a single timeline.

    Returns DataFrame with columns:
        year_month, commodity, price, is_predicted
    """
    hist = historical.copy()
    hist["is_predicted"] = False
    preds = predictions.copy()

    combined = pd.concat([hist, preds], ignore_index=True)
    combined = combined.sort_values(["commodity", "year_month"]).reset_index(drop=True)

    logger.info("Combined timeline: %d rows, %d commodities",
                 len(combined), combined["commodity"].nunique())
    return combined


def compute_ihk_from_commodities(
    commodity_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    base_period: pd.Period | None = None,
) -> pd.DataFrame:
    """Derive IHK index from commodity prices using weighted average.

    IHK = Σ (weight_i × price_i) / Σ (weight_i × base_price_i) × 100

    Parameters
    ----------
    commodity_df : DataFrame
        Must have columns: year_month, commodity, price.
    weights : dict, optional
        Commodity → weight mapping.
    base_period : Period, optional
        Base period for IHK calculation (default: first available month).

    Returns
    -------
    DataFrame with columns: year_month, ihk.
    """
    weights = weights or _COMMODITY_WEIGHTS
    df = commodity_df.copy()

    if base_period is None:
        base_period = df["year_month"].min()

    # Get base prices
    base = df[df["year_month"] == base_period].set_index("commodity")["price"]

    # Calculate weighted index for each month
    rows: list[dict] = []
    for month in sorted(df["year_month"].unique()):
        month_data = df[df["year_month"] == month].set_index("commodity")["price"]

        weighted_sum = 0.0
        weight_total = 0.0
        for comm, w in weights.items():
            if comm in month_data.index and comm in base.index:
                price_ratio = month_data[comm] / base[comm]
                weighted_sum += w * price_ratio
                weight_total += w

        ihk = (weighted_sum / weight_total * 100) if weight_total > 0 else 100.0
        rows.append({"year_month": month, "ihk": ihk})

    result = pd.DataFrame(rows).sort_values("year_month").reset_index(drop=True)
    logger.info("IHK computed: %d months, base=%s", len(result), base_period)
    return result


def predict_sentiment_from_commodities(
    commodity_df: pd.DataFrame,
    actual_sentiment: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Predict sentiment from commodity prices using linear regression.

    Methodology (PPT Slide 22):
    1. Compute weighted commodity price index per month
    2. Regress actual sentiment ~ commodity index on historical overlapping months
    3. Predict future sentiment from future commodity index

    Parameters
    ----------
    commodity_df : DataFrame
        Columns: year_month, commodity, price, is_predicted.
    actual_sentiment : DataFrame or None
        Optional historical sentiment with columns: year_month,
        sentimen_socmed_normalized, sentimen_news_normalized.
    weights : dict, optional

    Returns
    -------
    DataFrame: year_month, sentimen_socmed_normalized, sentimen_news_normalized, is_predicted.
    """
    weights = weights or _COMMODITY_WEIGHTS
    df = commodity_df.copy()

    # ---- Step 1: Compute TWO commodity price indices ----
    # Socmed: driven by daily food prices (beras, cabai, telur, bawang, daging ayam, gula, minyak)
    # News: driven by structural prices (daging sapi, broader index)
    socmed_weights = {
        "Beras": 0.25, "Cabai Rawit": 0.15, "Cabai Merah": 0.10,
        "Telur Ayam": 0.12, "Bawang Merah": 0.10, "Bawang Putih": 0.08,
        "Daging Ayam": 0.10, "Gula": 0.05, "Minyak Goreng": 0.05,
    }
    news_weights = {
        "Beras": 0.15, "Daging Sapi": 0.25, "Cabai Rawit": 0.08,
        "Cabai Merah": 0.08, "Telur Ayam": 0.10, "Bawang Merah": 0.06,
        "Bawang Putih": 0.06, "Daging Ayam": 0.08, "Gula": 0.07, "Minyak Goreng": 0.07,
    }

    def _compute_index(wts: dict[str, float]) -> dict[pd.Period, float]:
        result: dict[pd.Period, float] = {}
        for month in sorted(df["year_month"].unique()):
            month_data = df[df["year_month"] == month].set_index("commodity")["price"]
            norm_sum = 0.0; weight_total = 0.0
            for comm, w in wts.items():
                if comm in month_data.index:
                    all_prices = df[df["commodity"] == comm]["price"]
                    c_min, c_max = all_prices.min(), all_prices.max()
                    c_range = c_max - c_min if c_max > c_min else 1
                    norm_price = (month_data[comm] - c_min) / c_range
                    norm_sum += w * max(0.0, min(1.0, norm_price))
                    weight_total += w
            result[month] = norm_sum / weight_total if weight_total > 0 else 0.5
        return result

    socmed_idx = _compute_index(socmed_weights)
    news_idx = _compute_index(news_weights)

    # ---- Step 2: Linear regression with DIFFERENT indices ----
    from sklearn.linear_model import LinearRegression

    def _fit_predict(target_col: str, idx_map: dict, default_slope: float = 0.7, default_intercept: float = 0.15) -> list[float]:
        if actual_sentiment is not None and target_col in actual_sentiment.columns:
            merged = actual_sentiment.merge(
                pd.DataFrame({"year_month": list(idx_map.keys()), "comm_idx": list(idx_map.values())}),
                on="year_month", how="inner",
            )
            if len(merged) >= 3:
                X = merged[["comm_idx"]].values
                y = merged[target_col].values
                model = LinearRegression().fit(X, y)
                slope, intercept = model.coef_[0], model.intercept_
                logger.info("  %s: slope=%.3f intercept=%.3f (R²=%.3f)",
                             target_col, slope, intercept, model.score(X, y))
            else:
                slope, intercept = default_slope, default_intercept
        else:
            slope, intercept = default_slope, default_intercept

        result = []
        for month in sorted(df["year_month"].unique()):
            idx = idx_map[month]
            pred = slope * idx + intercept
            result.append(max(0.0, min(1.0, pred)))
        return result

    socmed_vals = _fit_predict("sentimen_socmed_normalized", socmed_idx)
    news_vals = _fit_predict("sentimen_news_normalized", news_idx)

    # ---- Step 3: Build result ----
    sorted_months = sorted(df["year_month"].unique())
    rows: list[dict] = []
    for i, month in enumerate(sorted_months):
        is_pred = bool(df[df["year_month"] == month]["is_predicted"].iloc[0])
        rows.append({
            "year_month": month,
            "sentimen_socmed_normalized": socmed_vals[i],
            "sentimen_news_normalized": news_vals[i],
            "is_predicted": is_pred,
        })

    result = pd.DataFrame(rows).sort_values("year_month").reset_index(drop=True)
    logger.info("Sentiment from commodities (linear regression): %d months", len(result))
    return result


def _parse_date_en(raw: str) -> pd.Period:
    """Parse 'December 2023' → Period('2023-12', 'M')."""
    parts = raw.strip().split()
    month_name = parts[0].lower()
    year = int(parts[1])
    month = _EN_MONTHS[month_name]
    return pd.Period(year=year, month=month, freq="M")
