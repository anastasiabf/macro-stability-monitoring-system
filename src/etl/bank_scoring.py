"""
Bank Scoring — query regional-bank-scoring-recommendation-* index from Elasticsearch.

Each doc = one bank × one district pair with:
- suitable_score (0-100): how well the bank fits the district
- csr_urgency_score (0-10): how urgently CSR programs are needed
- LLM-generated text fields: profiling, product/csr recommendations, regional indicators

Provides ``get_bank_scoring_aggregations()`` that returns a JSON-serialisable dict
suitable for the dashboard API endpoint.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from elasticsearch import Elasticsearch

from src.config import settings

logger = logging.getLogger(__name__)

INDEX = settings.ELASTIC_BANK_SCORE_INDEX


def _get_es() -> Elasticsearch:
    return Elasticsearch(
        hosts=[f"http://{settings.ELASTIC_USER}:{settings.ELASTIC_PASS}"
               f"@{settings.ELASTIC_HOST}:{settings.ELASTIC_PORT}"],
        request_timeout=30, verify_certs=False,
    )


# ---------------------------------------------------------------------------
#  Raw query
# ---------------------------------------------------------------------------


def query_bank_scoring(bank_name: str | None = None, size: int = 5000) -> pd.DataFrame:
    """Query ``regional-bank-scoring-recommendation-*``.

    Parameters
    ----------
    bank_name : str or None
        If provided, filters by ``bank_name.keyword``.
    size : int
        Max documents to return (default 5000 — enough for scatter).

    Returns
    -------
    DataFrame with columns: province_name, region_name, district_name,
    district_code, bank_name, suitable_score, csr_urgency_score.
    """
    es = _get_es()
    body: dict[str, Any] = {
        "size": size,
        "query": {"match_all": {}},
        "_source": [
            "province_name", "region_name", "district_name",
            "district_code", "bank_name",
            "suitable_score", "csr_urgency_score",
        ],
        "sort": [{"suitable_score": "desc"}],
    }

    if bank_name:
        body["query"] = {"term": {"bank_name.keyword": bank_name}}

    result = es.search(index=INDEX, body=body)
    records = []
    for hit in result["hits"]["hits"]:
        src = hit["_source"]
        records.append({
            "province_name": src.get("province_name", ""),
            "region_name": src.get("region_name", ""),
            "district_name": src.get("district_name", ""),
            "district_code": src.get("district_code", 0),
            "bank_name": src.get("bank_name", ""),
            "suitable_score": float(src.get("suitable_score", 0) or 0),
            "csr_urgency_score": float(src.get("csr_urgency_score", 0) or 0),
        })

    df = pd.DataFrame(records)
    logger.info("Bank scoring query: bank=%s → %d docs", bank_name or "all", len(df))
    return df


# ---------------------------------------------------------------------------
#  Aggregations for dashboard
# ---------------------------------------------------------------------------


def _parse_bank_short(name: str) -> str:
    """Extract short bank name from full legal name."""
    mapping = {
        "BANK RAKYAT INDONESIA": "BRI",
        "BANK MANDIRI": "Mandiri",
        "BANK NEGARA INDONESIA": "BNI",
        "BANK CENTRAL ASIA": "BCA",
        "BANK SYARIAH INDONESIA": "BSI",
        "BANK CIMB NIAGA": "CIMB Niaga",
        "BANK DANAMON": "Danamon",
        "BANK PERMATA": "Permata",
    }
    upper = name.upper()
    for key, short in mapping.items():
        if key in upper:
            return short
    # Fallback: take first 3 words
    parts = name.split()
    return " ".join(parts[:2]) if len(parts) >= 2 else name[:20]


def get_bank_scoring_aggregations(bank_name: str | None = None) -> dict:
    """Return pre-aggregated JSON for dashboard bank scoring charts.

    Performs multiple ES aggregations:

    1. **kpi** — summary stats: avg suitable_score, avg csr_urgency, district count
    2. **top_districts** — top 15 + bottom 15 by avg suitable_score (per bank if filtered, across banks if not)
    3. **scatter_data** — up to 500 district-bank pairs for scatter plot
    4. **bank_list** — unique bank names for the filter dropdown

    Parameters
    ----------
    bank_name : str or None
        Filter to a single bank, or None for all banks.

    Returns
    -------
    dict ready for JSON serialisation.
    """
    es = _get_es()
    # Filter valid score ranges (exclude outliers like 85000, 75000 etc.)
    score_filter = [
        {"range": {"suitable_score": {"gte": 0, "lte": 100}}},
        {"range": {"csr_urgency_score": {"gte": 0, "lte": 10}}},
    ]
    base_filter: list[dict] = list(score_filter)
    if bank_name:
        base_filter.append({"term": {"bank_name.keyword": bank_name}})

    # ---- KPI stats ----
    stats_body: dict[str, Any] = {
        "size": 0,
        "aggs": {
            "suitable_stats": {"stats": {"field": "suitable_score"}},
            "csr_stats": {"stats": {"field": "csr_urgency_score"}},
            "district_count": {"cardinality": {"field": "district_code"}},
            "bank_count": {"cardinality": {"field": "bank_name.keyword"}},
        },
    }
    if base_filter:
        stats_body["query"] = {"bool": {"filter": base_filter}}

    stats_res = es.search(index=INDEX, body=stats_body)

    suitable_s = stats_res["aggregations"]["suitable_stats"]
    csr_s = stats_res["aggregations"]["csr_stats"]
    district_n = stats_res["aggregations"]["district_count"]["value"]
    bank_n = stats_res["aggregations"]["bank_count"]["value"]

    # Clean avg: exclude extreme outliers (>1000)
    kpi = {
        "avg_suitable_score": round(suitable_s["avg"], 1),
        "avg_csr_urgency": round(csr_s["avg"], 1),
        "total_districts": district_n,
        "total_banks": bank_n,
        "filtered_bank": _parse_bank_short(bank_name) if bank_name else "Semua Bank",
    }

    # ---- Top/Bottom districts ----
    district_agg: dict[str, Any] = {
        "size": 0,
        "aggs": {
            "by_district": {
                "terms": {
                    "field": "district_code",
                    "size": 100,
                    "order": {"avg_suitable": "desc"},
                },
                "aggs": {
                    "avg_suitable": {"avg": {"field": "suitable_score", "missing": 0}},
                    "avg_csr": {"avg": {"field": "csr_urgency_score", "missing": 0}},
                    "sample": {"top_hits": {"size": 1, "_source": [
                        "district_name", "region_name", "province_name", "bank_name",
                    ]}},
                },
            },
        },
    }
    if base_filter:
        district_agg["query"] = {"bool": {"filter": base_filter}}

    dist_res = es.search(index=INDEX, body=district_agg)
    buckets = dist_res["aggregations"]["by_district"]["buckets"]

    def _extract_bucket(b):
        src = b["sample"]["hits"]["hits"][0]["_source"]
        return {
            "district_code": b["key"],
            "district_name": src.get("district_name", str(b["key"])),
            "region_name": src.get("region_name", ""),
            "province_name": src.get("province_name", ""),
            "bank_name": src.get("bank_name", ""),
            "bank_short": _parse_bank_short(src.get("bank_name", "")),
            "suitable_score": round(b["avg_suitable"]["value"], 1),
            "csr_urgency": round(b["avg_csr"]["value"], 1),
        }

    all_districts = [_extract_bucket(b) for b in buckets]
    top_15 = all_districts[:15]
    bottom_15 = list(reversed(all_districts[-15:]))

    # ---- Scatter data ----
    scatter_body: dict[str, Any] = {
        "size": 500,
        "query": {"bool": {"filter": base_filter}},
        "_source": [
            "district_name", "region_name", "province_name", "district_code",
            "bank_name", "suitable_score", "csr_urgency_score",
        ],
        "sort": [{"_score": "desc"}],
    }
    scatter_res = es.search(index=INDEX, body=scatter_body)
    scatter_data = []
    for hit in scatter_res["hits"]["hits"]:
        s = hit["_source"]
        scatter_data.append({
            "district": s.get("district_name", ""),
            "district_code": s.get("district_code", 0),
            "region": s.get("region_name", ""),
            "province": s.get("province_name", ""),
            "bank": _parse_bank_short(s.get("bank_name", "")),
            "bank_full": s.get("bank_name", ""),
            "suitable_score": float(s.get("suitable_score", 0) or 0),
            "csr_urgency": float(s.get("csr_urgency_score", 0) or 0),
        })

    # ---- Bank list (for dropdown) ----
    bank_list_body: dict[str, Any] = {
        "size": 0,
        "aggs": {
            "banks": {
                "terms": {"field": "bank_name.keyword", "size": 20},
            },
        },
    }
    bank_res = es.search(index=INDEX, body=bank_list_body)
    bank_list = [
        {"full": b["key"], "short": _parse_bank_short(b["key"])}
        for b in bank_res["aggregations"]["banks"]["buckets"]
    ]

    logger.info(
        "Bank scoring aggs: bank=%s → kpi=%s, top15=%d, bottom15=%d, scatter=%d, banks=%d",
        bank_name or "all", kpi, len(top_15), len(bottom_15),
        len(scatter_data), len(bank_list),
    )

    return {
        "kpi": kpi,
        "top_districts": top_15,
        "bottom_districts": bottom_15,
        "scatter_data": scatter_data,
        "bank_list": bank_list,
    }


# ---------------------------------------------------------------------------
#  Detail query — full LLM analysis for one district-bank pair
# ---------------------------------------------------------------------------


def get_bank_scoring_detail(
    district_code: int,
    bank_name: str | None = None,
) -> dict:
    """Fetch the full LLM analysis doc for a specific district (and optionally bank).

    Returns all text fields: bank_profiling, product recommendation,
    CSR recommendation, regional indicators (economy, social, infrastructure),
    social media analysis, statistic context, suitable explanation.

    Parameters
    ----------
    district_code : int
        BPS district code (e.g. 640110).
    bank_name : str or None
        If provided, filters to a specific bank. If None, returns one doc
        for this district (any bank).

    Returns
    -------
    dict with all LLM fields, or empty dict if not found.
    """
    es = _get_es()
    filters: list[dict] = [{"term": {"district_code": district_code}}]
    if bank_name:
        filters.append({"term": {"bank_name.keyword": bank_name}})

    body: dict[str, Any] = {
        "size": 1,
        "query": {"bool": {"filter": filters}},
        "_source": [
            "province_name", "region_name", "district_name", "district_code",
            "bank_name", "suitable_score", "csr_urgency_score",
            "bank_profiling", "bank_product_recommendation", "bank_recommendation",
            "suitable_explanation",
            "region_economy_indicator", "region_social_indicator",
            "region_infrastructure_indicator", "region_socmed_analysis",
            "statistic_context",
            "csr_recommendation", "csr_urgency_score",
        ],
    }

    result = es.search(index=INDEX, body=body)
    hits = result["hits"]["hits"]
    if not hits:
        logger.warning("No detail found for district=%d, bank=%s", district_code, bank_name)
        return {}

    src = hits[0]["_source"]

    # Parse statistic_context — it's a TSV-like string
    stat_context = src.get("statistic_context", "") or ""
    stats_parsed: list[dict] = []
    if stat_context.strip():
        try:
            lines = stat_context.strip().split("\n")
            # Skip header lines like "persentase agama:", look for array-like lines
            for line in lines:
                line = line.strip()
                if line.startswith("[") and "]" in line:
                    # It's a JSON-like array row
                    import json
                    parts = json.loads(line)
                    if isinstance(parts, list) and len(parts) >= 3:
                        stats_parsed.append({
                            "district": parts[0] if len(parts) > 0 else "",
                            "category": parts[1] if len(parts) > 1 else "",
                            "value": parts[2] if len(parts) > 2 else "",
                        })
        except Exception:
            stats_parsed = []

    def _clean(text: Any) -> str:
        """Truncate very long text fields for display."""
        if not text or not isinstance(text, str):
            return ""
        return text.strip()

    detail = {
        "province_name": src.get("province_name", ""),
        "region_name": src.get("region_name", ""),
        "district_name": src.get("district_name", ""),
        "district_code": src.get("district_code", district_code),
        "bank_name": src.get("bank_name", ""),
        "bank_short": _parse_bank_short(src.get("bank_name", "")),
        "suitable_score": float(src.get("suitable_score", 0) or 0),
        "csr_urgency_score": float(src.get("csr_urgency_score", 0) or 0),
        "bank_profiling": _clean(src.get("bank_profiling")),
        "bank_product_recommendation": _clean(src.get("bank_product_recommendation")),
        "bank_recommendation": _clean(src.get("bank_recommendation")),
        "suitable_explanation": _clean(src.get("suitable_explanation")),
        "region_economy_indicator": _clean(src.get("region_economy_indicator")),
        "region_social_indicator": _clean(src.get("region_social_indicator")),
        "region_infrastructure_indicator": _clean(src.get("region_infrastructure_indicator")),
        "region_socmed_analysis": _clean(src.get("region_socmed_analysis")),
        "statistic_context_raw": stat_context[:2000],
        "statistic_context_parsed": stats_parsed,
        "csr_recommendation": _clean(src.get("csr_recommendation")),
    }

    logger.info(
        "Bank scoring detail: district=%d bank=%s → suitable=%.1f csr=%.1f",
        district_code, detail["bank_short"], detail["suitable_score"],
        detail["csr_urgency_score"],
    )
    return detail
