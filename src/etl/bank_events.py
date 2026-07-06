"""
Bank Event Analysis — load & aggregate bank-related news from Elasticsearch.

Index: bank-event-calendar-*
Each doc has: title, source, date, sentiment, actor_analysis, score, 5w1h.
"""

from __future__ import annotations

import logging
from collections import Counter

import pandas as pd

logger = logging.getLogger(__name__)

ES_HOST = "10.12.1.50"
ES_PORT = 5200
ES_USER = "ingest_ai"
ES_PASS = "1ngest4i2o23"
INDEX = "bank-event-calendar-*"


def _get_es():
    from elasticsearch import Elasticsearch
    return Elasticsearch(
        hosts=[f"http://{ES_USER}:{ES_PASS}@{ES_HOST}:{ES_PORT}"],
        request_timeout=30, verify_certs=False,
    )


def load_bank_events(size: int = 500) -> pd.DataFrame:
    """Load bank events with LLM analysis_result. Only docs with analysis_result.

    Returns DataFrame with: bank_name, event_name, summary, main_issue, issue_score,
    scope_category, impact_for_bank, source, date, analysis_result.
    """
    logger.info("Loading bank events with LLM analysis from ES…")
    es = _get_es()

    records = []
    result = es.search(index=INDEX, body={
        "size": size,
        "query": {"exists": {"field": "analysis_result"}},
        "_source": ["title", "source", "created_time", "analysis_result"],
        "sort": [{"created_time": "desc"}],
    })

    for hit in result["hits"]["hits"]:
        src = hit["_source"]
        ar = src.get("analysis_result") or {}
        if not isinstance(ar, dict):
            ar = {}

        bank_names = ar.get("bank_name") or []
        if isinstance(bank_names, str):
            bank_names = [bank_names]

        impact = ar.get("impact_for_bank") or []
        if isinstance(impact, str):
            impact = [impact]

        # Parse 5w1h sub-object
        w5 = ar.get("analysis_5w1h") or ar.get("5w1h") or {}
        if not isinstance(w5, dict):
            w5 = {}

        impact_bank = ar.get("impact_for_bank") or []
        if isinstance(impact_bank, str):
            impact_bank = [impact_bank]
        impact_aud = ar.get("impact_for_audience") or []
        if isinstance(impact_aud, str):
            impact_aud = [impact_aud]
        solution = ar.get("solution") or []
        if isinstance(solution, str):
            solution = [solution]

        records.append({
            "title": src.get("title", ""),
            "source": src.get("source", ""),
            "created_time": src.get("created_time"),
            "bank_name": ", ".join(bank_names[:3]) if bank_names else "Umum",
            "bank_list": bank_names,
            "event_name": ar.get("event_name") or (ar.get("summary") or "")[:80],
            "summary": ar.get("summary", ""),
            "main_issue": ar.get("main_issue", ""),
            "issue_score": int(ar.get("issue_score", 0) or 0),
            "scope_category": ", ".join(ar.get("scope_category") or []) if isinstance(ar.get("scope_category"), list) else str(ar.get("scope_category", "")),
            "program_category": ", ".join(ar.get("program_category") or []) if isinstance(ar.get("program_category"), list) else str(ar.get("program_category", "")),
            "impact_for_bank": impact_bank,
            "impact_for_audience": impact_aud,
            "solution": solution,
            "what": w5.get("what", ""),
            "where": ", ".join(w5.get("where", [])) if isinstance(w5.get("where"), list) else str(w5.get("where", "")),
            "when": w5.get("when", ""),
            "who": ", ".join(w5.get("who", [])) if isinstance(w5.get("who"), list) else str(w5.get("who", "")),
            "why": w5.get("why", ""),
            "how": w5.get("how", ""),
            "event_type": ar.get("event_type", ""),
            "target_audience": ", ".join(ar.get("target_audience") or []) if isinstance(ar.get("target_audience"), list) else "",
            "potential_problems": ", ".join(ar.get("potential_future_problems") or []) if isinstance(ar.get("potential_future_problems"), list) else "",
            "score_reasoning": ar.get("score_reasoning", ""),
            "scope_reasoning": ar.get("scope_reasoning", ""),
            "category_reasoning": ar.get("category_reasoning", ""),
            "name_reasoning": ar.get("name_reasoning", ""),
            "type_reasoning": ar.get("type_reasoning", ""),
        })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["created_time"], unit="ms", errors="coerce")
    df["date_str"] = df["date"].apply(lambda x: x.isoformat() if pd.notna(x) else "")
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df = df.dropna(subset=["date"])
    df = df.drop(columns=["created_time"])
    logger.info("Loaded %d bank events with LLM analysis, %d unique banks",
                 len(df), df["bank_name"].nunique())
    return df


def get_bank_mention_counts(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Count mentions per bank actor."""
    counter = Counter()
    for actors in df["main_actors"]:
        for a in actors:
            if a and len(a) > 2:
                counter[a] += 1
    top = counter.most_common(top_n)
    return pd.DataFrame(top, columns=["bank", "count"])


def get_sentiment_by_bank(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Sentiment distribution per bank."""
    counter = Counter()
    for actors in df["main_actors"]:
        for a in actors:
            if a and len(a) > 2:
                counter[a] += 1
    top_banks = {b for b, _ in counter.most_common(top_n)}

    rows = []
    for _, row in df.iterrows():
        sent = row["sentiment"]
        seen = set()
        for a in row["main_actors"]:
            if a in top_banks and a not in seen:
                rows.append({"bank": a, "sentiment": sent})
                seen.add(a)

    sent_df = pd.DataFrame(rows)
    pivot = sent_df.groupby(["bank", "sentiment"]).size().unstack(fill_value=0)
    for s in ["positive", "negative", "neutral"]:
        if s not in pivot.columns:
            pivot[s] = 0
    return pivot[["positive", "negative", "neutral"]].reset_index()


def get_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly bank news volume."""
    return df.groupby("year_month").size().reset_index(name="count")


def _normalize_bank_name(name: str) -> str | None:
    """Normalize bank name, returning None for non-banks or excluded entities."""
    clean = name.strip().lower()
    # Remove parenthetical suffixes
    base = clean.split("(")[0].strip() if "(" in clean else clean

    # Exclude patterns
    for pat in ["asuransi", "insurance", "ojk", "otoritas jasa keuangan",
                 "bank indonesia", "bank nasional", "lembaga penjamin", "lps", "buyback", "saham"]:
        if pat in base or pat in clean:
            return None

    # Known bank mappings
    known = {
        "bank rakyat indonesia": "BRI", "bri": "BRI",
        "pt bank rakyat indonesia": "BRI",
        "bank central asia": "BCA", "bca": "BCA",
        "pt bank central asia": "BCA",
        "bank mandiri": "Mandiri", "mandiri": "Mandiri",
        "pt bank mandiri": "Mandiri",
        "bank negara indonesia": "BNI", "bni": "BNI",
        "pt bank negara indonesia": "BNI",
        "bank tabungan negara": "BTN", "btn": "BTN",
        "bank cimb niaga": "CIMB Niaga", "cimb niaga": "CIMB Niaga",
        "bank ocbc nisp": "OCBC NISP", "bank ocbc": "OCBC",
        "bank syariah indonesia": "BSI", "bsi": "BSI",
        "bank muamalat": "Muamalat",
        "bank danamon": "Danamon",
        "bank permata": "Permata", "permata": "Permata",
        "bank mega": "Mega",
        "bank bjb": "BJB", "bjb": "BJB",
        "bank btpn": "BTPN",
        "bank jago": "Jago",
        "bank jatim": "BPD Jatim",
        "bank dki": "BPD DKI",
        "bank panin": "Panin",
        "bank nasional indonesia": "BANK NASIONAL",
    }
    for k, v in known.items():
        if k in base or k in clean:
            return v

    # Heuristic: if contains "bank" and is reasonably short
    if ("bank" in base or "bpr" in base or "bpd" in base) and len(base) < 40:
        return name.strip().title()

    return None  # Skip non-bank


def get_category_summary(df: pd.DataFrame) -> dict:
    """Aggregate program_category and scope_category per bank for charts.

    Returns dict with keys: banks, program_cats (nested dict), scope_cats (nested dict).
    """
    banks_data = {}
    for _, row in df.iterrows():
        # Use bank_list (already split into individual bank names)
        bank_names = row.get("bank_list", [])
        if not bank_names:
            continue

        for raw_name in bank_names:
            # Normalize and exclude
            normalized = _normalize_bank_name(str(raw_name))
            if normalized is None:
                continue

            bank = normalized
            if bank not in banks_data:
                banks_data[bank] = {"total": 0, "program": {}, "scope": {}, "events": []}

            banks_data[bank]["total"] += 1

            # Program category
            prog = row.get("program_category", "") or "Uncategorized"
            for cat in str(prog).split(", "):
                cat = cat.strip()
                if cat:
                    banks_data[bank]["program"][cat] = banks_data[bank]["program"].get(cat, 0) + 1

            # Scope category
            scope = row.get("scope_category", "") or "Uncategorized"
            for cat in str(scope).split(", "):
                cat = cat.strip()
                if cat:
                    banks_data[bank]["scope"][cat] = banks_data[bank]["scope"].get(cat, 0) + 1

            # Store event reference (deduplicate)
            event_key = row.get("title", "")
            if not any(e.get("title") == event_key for e in banks_data[bank]["events"]):
                banks_data[bank]["events"].append({
                    "title": row.get("title", ""),
                    "event_name": row.get("event_name", ""),
                    "summary": row.get("summary", ""),
                    "issue_score": row.get("issue_score", 0),
                    "impact": row.get("impact_for_bank", ""),
                })

    # Filter to top banks (min 3 events, exclude central bank)
    top = [(b, d) for b, d in banks_data.items() if d["total"] >= 3 and b != "Bank Indonesia"]
    top = sorted(top, key=lambda x: x[1]["total"], reverse=True)[:10]
    return {
        "banks": [b[0] for b in top],
        "totals": [b[1]["total"] for b in top],
        "program_cats": {b[0]: b[1]["program"] for b in top},
        "scope_cats": {b[0]: b[1]["scope"] for b in top},
        "events": {b[0]: b[1]["events"] for b in top},
    }
