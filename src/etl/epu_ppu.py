"""
EPU (Economic Policy Uncertainty) & PPU (Political Policy Uncertainty) indices.

Methodology:
- EPU = articles matching economy+policy+uncertainty keywords / total articles per source
- PPU = articles matching political+policy+uncertainty keywords / total articles per source
- Averaged across all news sources, aggregated to daily/monthly.

Data source: Elasticsearch (ima-online-news-*), stored in dedicated indices.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ES connection config
ES_HOST = "10.12.1.50"
ES_PORT = 5200
ES_USER = "ingest_ai"
ES_PASS = "1ngest4i2o23"

# Index patterns
EPU_INDEX = "economy-policy-uncertainty-index*"
PPU_INDEX = "political-policy-uncertainty-index*"


def _get_es():
    """Lazy-init Elasticsearch client."""
    from elasticsearch import Elasticsearch
    return Elasticsearch(
        hosts=[f"http://{ES_USER}:{ES_PASS}@{ES_HOST}:{ES_PORT}"],
        request_timeout=30,
        verify_certs=False,
    )


def load_epu_data() -> pd.DataFrame:
    """Load EPU daily data from Elasticsearch, aggregate to monthly.

    Returns DataFrame with columns: year_month, epu_index.
    """
    logger.info("Loading EPU data from ES…")
    es = _get_es()

    # Scroll through all EPU data
    records: list[dict] = []
    result = es.search(index=EPU_INDEX, body={
        "size": 1000,
        "query": {"match_all": {}},
        "sort": [{"date": "asc"}],
    })

    for hit in result["hits"]["hits"]:
        src = hit["_source"]
        records.append({"date": src["date"], "epu_index": float(src["epu_index"])})

    logger.info("  Fetched %d EPU records", len(records))

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M")

    # Monthly average
    monthly = df.groupby("year_month")["epu_index"].mean().reset_index()
    monthly = monthly.sort_values("year_month").reset_index(drop=True)
    logger.info("  EPU monthly: %d months (%.3f – %.3f)",
                 len(monthly), monthly["epu_index"].min(), monthly["epu_index"].max())
    return monthly


def load_ppu_data() -> pd.DataFrame:
    """Load PPU daily data from Elasticsearch, aggregate to monthly.

    Returns DataFrame with columns: year_month, ppu_index.
    """
    logger.info("Loading PPU data from ES…")
    es = _get_es()

    records: list[dict] = []
    result = es.search(index=PPU_INDEX, body={
        "size": 1000,
        "query": {"match_all": {}},
        "sort": [{"date": "asc"}],
    })

    for hit in result["hits"]["hits"]:
        src = hit["_source"]
        records.append({"date": src["date"], "ppu_index": float(src["ppu_index"])})

    logger.info("  Fetched %d PPU records", len(records))

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M")

    monthly = df.groupby("year_month")["ppu_index"].mean().reset_index()
    monthly = monthly.sort_values("year_month").reset_index(drop=True)
    logger.info("  PPU monthly: %d months (%.3f – %.3f)",
                 len(monthly), monthly["ppu_index"].min(), monthly["ppu_index"].max())
    return monthly


def load_combined() -> pd.DataFrame:
    """Load both EPU & PPU, merge on year_month."""
    epu = load_epu_data()
    ppu = load_ppu_data()
    combined = epu.merge(ppu, on="year_month", how="outer").sort_values("year_month")
    logger.info("Combined EPU+PPU: %d months", len(combined))
    return combined
