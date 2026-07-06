"""
Extractors: read raw data from JSONL/JSON/Excel sources.

Each loader returns a pandas DataFrame with standardized columns and a
consistent ``year_month`` column (Period[M]) for downstream joining.
"""

import json
import logging
from pathlib import Path

import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Social media sentiment
# ---------------------------------------------------------------------------


def load_socmed_sentiment(path: Path | None = None) -> pd.DataFrame:
    """Load social-media sentiment JSONL (1.3M+ rows).

    Returns a DataFrame with columns:
        id, username, full_name, content, url, created_at, content_type,
        sentiment, year_month
    """
    path = path or settings.RAW_DATA_DIR / "data_socmed_sentiment_all.jsonl"
    logger.info("Loading social media sentiment from %s", path)

    df = pd.read_json(path, lines=True)

    # Keep only needed columns
    cols = ["id", "username", "full_name", "content", "url", "created_at", "content_type", "sentiment"]
    df = df[[c for c in cols if c in df.columns]]

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["year_month"] = df["created_at"].dt.to_period("M")
    df = df.sort_values("year_month").reset_index(drop=True)
    logger.info("Loaded %d social media records", len(df))
    return df


# ---------------------------------------------------------------------------
#  Online news sentiment
# ---------------------------------------------------------------------------


def load_news_sentiment(path: Path | None = None) -> pd.DataFrame:
    """Load online-news sentiment JSONL.

    Content fields contain HTML which may include unescaped quotes, so we
    parse line-by-line rather than using pd.read_json directly.

    Returns a DataFrame with columns:
        id, title, content, created_at, url, source, sentiment, year_month
    """
    path = path or settings.RAW_DATA_DIR / "data_news_sentiment.jsonl"
    logger.info("Loading news sentiment from %s", path)

    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append({
                    "id": obj.get("id"),
                    "title": obj.get("title"),
                    "created_at": obj.get("created_at"),
                    "source": obj.get("source"),
                    "sentiment": obj.get("sentiment"),
                })
            except json.JSONDecodeError:
                continue

    df = pd.DataFrame(records)

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["year_month"] = df["created_at"].dt.to_period("M")
    df = df.sort_values("year_month").reset_index(drop=True)
    logger.info("Loaded %d news records", len(df))
    return df


# ---------------------------------------------------------------------------
#  Economic liquidity (M2) — array-format JSONL
# ---------------------------------------------------------------------------

# Components that sum to M2
_M2_COMPONENTS = {"Uang Kartal", "Uang Giral", "Uang Kuasi"}

# Month-name mapping (Indonesian → number)
_ID_MONTH_MAP: dict[str, int] = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4,
    "mei": 5, "juni": 6, "juli": 7, "agustus": 8,
    "september": 9, "oktober": 10, "november": 11, "desember": 12,
}


def load_liquidity(path: Path | None = None) -> pd.DataFrame:
    """Load economic liquidity (M2) from array-format JSONL.

    Each line is a JSON array: [hash, component_name, year, month_name, value].

    Returns a DataFrame with columns: year_month, m2 (in billions of IDR).
    Uses the pre-computed 'Jumlah (M2)' when available, otherwise sums
    Uang Kartal + Uang Giral + Uang Kuasi.
    """
    path = path or settings.RAW_DATA_DIR / "data_liquidity.jsonl"
    logger.info("Loading liquidity from %s", path)

    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            arr = json.loads(line)
            if not isinstance(arr, list) or len(arr) < 5:
                continue
            _, component, year_str, month_name, value = arr
            if month_name is None:  # skip annual aggregates
                continue
            month_num = _ID_MONTH_MAP.get(month_name.strip().lower())
            if month_num is None:
                continue
            year = int(year_str)
            records.append({
                "component": component.strip(),
                "year": year,
                "month": month_num,
                "value": float(value),
            })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError(f"No valid liquidity records found in {path}")

    df["year_month"] = pd.PeriodIndex(
        df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2),
        freq="M",
    )

    # Try pre-computed M2 first; fall back to summing components
    m2_direct = df[df["component"] == "Jumlah (M2)"].set_index("year_month")["value"]
    if not m2_direct.empty:
        result = m2_direct.rename("m2").reset_index()
    else:
        components = df[df["component"].isin(_M2_COMPONENTS)]
        result = components.groupby("year_month")["value"].sum().rename("m2").reset_index()

    result = result.sort_values("year_month").reset_index(drop=True)
    logger.info("Loaded M2 liquidity: %d months", len(result))
    return result


# ---------------------------------------------------------------------------
#  BI rates
# ---------------------------------------------------------------------------


def load_bi_rates(path: Path | None = None) -> pd.DataFrame:
    """Load BI interest rate JSONL.

    Each line: {"month_year": "Februari 2024", "bi_rate": "6.00 %", "link": "..."}.

    Returns a DataFrame with columns: year_month, bi_rate (float, percent).
    """
    path = path or settings.RAW_DATA_DIR / "bi_rates.jsonl"
    logger.info("Loading BI rates from %s", path)

    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(obj)

    df = pd.DataFrame(records)
    df["year_month"] = df["month_year"].apply(_parse_month_year_id)
    # "6.00 %" → 6.0
    df["bi_rate"] = df["bi_rate"].str.replace("%", "").str.strip().astype(float)
    df = df[["year_month", "bi_rate"]].sort_values("year_month").reset_index(drop=True)
    logger.info("Loaded BI rates: %d months", len(df))
    return df


# ---------------------------------------------------------------------------
#  Exchange rate (USD/IDR) — daily → monthly aggregate
# ---------------------------------------------------------------------------


def load_forex(path: Path | None = None) -> pd.DataFrame:
    """Load USD/IDR exchange rate from multiple sources:
    1. ``kurs_rate.csv`` — monthly data 1996-2024 (long history)
    2. ``kurs_rate.jsonl`` — daily data 2023-2024 (recent, granular)

    Daily data takes precedence where both sources overlap.
    Returns a DataFrame with columns: year_month, kurs_usd_idr.
    """
    monthly_frames = []

    # ---- Source 1: Historical CSV (1996-2024) ----
    csv_path = settings.DATA_DIR / "static" / "kurs_rate.csv"
    if csv_path.exists():
        logger.info("Loading historical forex from %s", csv_path)
        df_csv = pd.read_csv(csv_path, sep=";")
        df_csv["USD"] = df_csv["USD"].astype(str).str.replace(",", "").astype(float)
        # Parse Indonesian month names
        df_csv["month_num"] = df_csv["Bulan"].str.strip().str.lower().map(_ID_MONTH_MAP)
        df_csv = df_csv.dropna(subset=["month_num"])
        df_csv["month_num"] = df_csv["month_num"].astype(int)
        df_csv["Tahun"] = df_csv["Tahun"].astype(int)
        periods = []
        for _, row in df_csv.iterrows():
            periods.append(pd.Period(year=row["Tahun"], month=row["month_num"], freq="M"))
        df_csv["year_month"] = periods
        monthly_csv = df_csv.groupby("year_month")["USD"].mean().rename("kurs_usd_idr").reset_index()
        monthly_frames.append(monthly_csv)
        logger.info("  CSV: %d monthly records", len(monthly_csv))

    # ---- Source 2: Daily JSONL (2023-2024) ----
    jsonl_path = path or settings.RAW_DATA_DIR / "kurs_rate.jsonl"
    if jsonl_path.exists():
        logger.info("Loading daily forex from %s", jsonl_path)
        df_jsonl = pd.read_json(jsonl_path, lines=True)
        df_jsonl["kurs_jual"] = df_jsonl["Kurs Jual"].astype(str).str.replace(",", "").astype(float)
        df_jsonl["year_month"] = df_jsonl["Tanggal"].apply(_parse_month_year_en)
        monthly_jsonl = df_jsonl.groupby("year_month")["kurs_jual"].mean().rename("kurs_usd_idr").reset_index()
        monthly_frames.append(monthly_jsonl)
        logger.info("  JSONL: %d monthly records", len(monthly_jsonl))

    # ---- Merge: daily data wins for overlapping months ----
    if not monthly_frames:
        raise FileNotFoundError("No forex data found")
    combined = pd.concat(monthly_frames, ignore_index=True)
    # Keep the LAST occurrence (JSONL comes after CSV, so it wins)
    combined = combined.drop_duplicates(subset=["year_month"], keep="last")
    combined = combined.sort_values("year_month").reset_index(drop=True)
    logger.info("Loaded forex total: %d months (%s → %s)",
                 len(combined), combined["year_month"].min(), combined["year_month"].max())
    return combined


# ---------------------------------------------------------------------------
#  Inflation (target variable)
# ---------------------------------------------------------------------------


def load_inflasi(path: Path | None = None) -> pd.DataFrame:
    """Load inflation data JSONL.

    Each line: {"Inflasi": "2.75", "Bulan": "Februari 2024"}.

    Returns a DataFrame with columns: year_month, inflasi (float, percent).
    """
    path = path or settings.RAW_DATA_DIR / "data_inflasi.jsonl"
    logger.info("Loading inflation from %s", path)

    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line.strip())
            records.append(obj)

    df = pd.DataFrame(records)
    df["year_month"] = df["Bulan"].apply(_parse_month_year_id)
    df["inflasi"] = df["Inflasi"].astype(float)
    df = df[["year_month", "inflasi"]].sort_values("year_month").reset_index(drop=True)
    logger.info("Loaded inflation: %d months", len(df))
    return df


# ---------------------------------------------------------------------------
#  Helper: month-name parsers
# ---------------------------------------------------------------------------

_EN_MONTH_MAP: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


def _parse_month_year_id(raw: str) -> pd.Period:
    """Parse Indonesian month-year strings like 'Februari 2024', 'Maret 2024'."""
    raw = raw.strip()
    parts = raw.split()
    month_name = parts[0].lower()
    year = int(parts[1])
    month = _ID_MONTH_MAP[month_name]
    return pd.Period(year=year, month=month, freq="M")


def _parse_month_year_en(raw: str) -> pd.Period:
    """Parse English month-year strings like 'March 2024'."""
    raw = raw.strip()
    parts = raw.split()
    month_name = parts[0].lower()
    year = int(parts[1])
    month = _EN_MONTH_MAP[month_name]
    return pd.Period(year=year, month=month, freq="M")
