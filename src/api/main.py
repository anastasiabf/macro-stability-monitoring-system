"""
FastAPI application serving dashboard + prediction API + LLM analysis.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    PredictRequest,
    PredictResponse,
    PredictionResult,
    VariableInfo,
)
from src.pipeline.prediction_pipeline import PredictionPipeline
from src.etl.loader import read_parquet

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Macro Stability Monitoring API",
    description="Inflation prediction & LLM analysis for Bank Indonesia",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded pipeline
_pipeline: PredictionPipeline | None = None


def _get_pipeline() -> PredictionPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = PredictionPipeline()
        _pipeline.load()
    return _pipeline


# ---------------------------------------------------------------------------
#  /api/predict
# ---------------------------------------------------------------------------


@app.post("/api/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    """Predict inflation for a target month, optionally overriding variables."""
    pipeline = _get_pipeline()

    # Validate target month
    try:
        from pandas import Period
        target = Period(req.target_month, freq="M")
        last_data = pipeline.feature_matrix_raw["year_month"].max()
        if target <= last_data:
            # Month already in historical data
            pass
        if target > Period("2024-12", freq="M"):
            raise HTTPException(400, "Target month must be ≤ 2024-12")
    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(400, f"Invalid target_month: {e}")

    # Get base forecasts
    base_pred = pipeline.predict(req.target_month)
    var_forecasts = base_pred.get("variable_forecasts_raw", {})

    # ---- Override with user-provided values ----
    overrides: dict[str, float] = {}
    if req.bi_rate is not None:
        overrides["bi_rate"] = req.bi_rate
    if req.economic_liquidity is not None:
        overrides["likuiditas_m2"] = req.economic_liquidity
    if req.exchange_rate is not None:
        overrides["kurs_usd_idr"] = req.exchange_rate

    # Re-run prediction with overrides
    if overrides:
        # Build normalized row with overrides
        l2_norms = pipeline.l2_norms
        norm_overrides = {}
        for col, val in overrides.items():
            norm = l2_norms.get(col, 1.0)
            norm_overrides[col] = val / norm if norm > 0 else val

        # Assemble feature row and predict
        row = pipeline.feature_matrix.iloc[[-1]].copy()
        row["year_month"] = target
        for col, val in norm_overrides.items():
            if col in row.columns:
                row[col] = val

        feat_names = pipeline.feature_names
        import numpy as np
        X = row[feat_names].values.astype(float).reshape(1, -1)
        from src.models.random_forest import predict_with_confidence
        pred_norm, std_norm = predict_with_confidence(pipeline.rf_model, X)
        ci_norm = 1.96 * std_norm[0]

        inflasi_norm = l2_norms.get("inflasi", 1.0)
        pred_pct = float(pred_norm[0] * inflasi_norm)
        ci_lo = float((pred_norm[0] - ci_norm) * inflasi_norm)
        ci_hi = float((pred_norm[0] + ci_norm) * inflasi_norm)
    else:
        pred_pct = base_pred.get("predicted_inflasi_pct", 0)
        ci_lo = base_pred.get("ci_lower_pct", 0)
        ci_hi = base_pred.get("ci_upper_pct", 0)

    # Get previous month's inflasi
    prev_month = target - 1
    prev_inflasi = pipeline._get_actual_inflasi_raw(prev_month)
    if prev_inflasi is None:
        prev_inflasi = pipeline.feature_matrix_raw["inflasi"].dropna().iloc[-1]

    # Build variable info list
    var_meta = [
        ("likuiditas_m2", "Economic Liquidity (M2)", "Miliar Rp"),
        ("bi_rate", "BI Rate", "%"),
        ("kurs_usd_idr", "Exchange Rate (USD/IDR)", "Rp"),
        ("sentimen_socmed_normalized", "Sentimen Socmed", "index"),
        ("sentimen_news_normalized", "Sentimen Berita", "index"),
    ]

    variables: list[VariableInfo] = []
    for col, label, unit in var_meta:
        val = overrides.get(col, var_forecasts.get(col, 0))
        is_override = col in overrides
        method = "user_override" if is_override else "arima"
        variables.append(VariableInfo(
            name=col, label=f"{label} ({unit})",
            value=float(val),
            is_user_override=is_override,
            forecast_method=method,
        ))

    prediction = PredictionResult(
        target_month=str(target),
        predicted_inflasi_pct=pred_pct,
        ci_lower_pct=ci_lo,
        ci_upper_pct=ci_hi,
        inflasi_previous_pct=float(prev_inflasi),
        variables=variables,
    )

    # ---- LLM Analysis (if requested) ----
    analysis = None
    if req.analyze:
        try:
            from src.llm.analyzer import analyze_inflation

            user_params = {
                "bi_rate": req.bi_rate,
                "likuiditas_m2": req.economic_liquidity,
                "kurs_usd_idr": req.exchange_rate,
            }
            analysis = analyze_inflation(
                target_month=str(target),
                predicted_inflasi=pred_pct,
                inflasi_previous=float(prev_inflasi),
                user_params=user_params,
                var_forecasts={**var_forecasts, **overrides,
                               "bi_rate_prev": pipeline.feature_matrix_raw["bi_rate"].iloc[-1],
                               "likuiditas_m2_prev": pipeline.feature_matrix_raw["likuiditas_m2"].iloc[-1],
                               "kurs_usd_idr_prev": pipeline.feature_matrix_raw["kurs_usd_idr"].iloc[-1]},
                l2_norms=pipeline.l2_norms,
            )
        except Exception as e:
            logger.error("LLM analysis failed: %s", e)
            analysis = {"summary": "", "impact": "", "explanation": "",
                        "solution": "", "implementation": "", "public_opinion": "",
                        "raw": f"Gagal menghasilkan analisis: {e}"}

    return PredictResponse(prediction=prediction, analysis=analysis)


# ---------------------------------------------------------------------------
#  /api/health
# ---------------------------------------------------------------------------


@app.get("/api/health")
async def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
#  /api/bank-scoring
# ---------------------------------------------------------------------------


@app.get("/api/bank-scoring")
async def bank_scoring(bank_name: str | None = None):
    """Get regional bank scoring aggregations. Filter by bank_name (optional).

    Returns KPI stats, top/bottom districts, scatter data, and bank list
    for the dropdown filter. Queries Elasticsearch directly on each call.
    """
    from src.etl.bank_scoring import get_bank_scoring_aggregations

    try:
        return get_bank_scoring_aggregations(bank_name)
    except Exception as e:
        raise HTTPException(500, f"Bank scoring query failed: {e}")


@app.get("/api/bank-scoring/detail")
async def bank_scoring_detail(district_code: int, bank_name: str | None = None):
    """Get full LLM analysis detail for one district-bank pair.

    Returns all text fields: bank profiling, product/CSR recommendations,
    regional indicators, social media analysis, statistic context.
    """
    from src.etl.bank_scoring import get_bank_scoring_detail

    try:
        detail = get_bank_scoring_detail(district_code, bank_name)
        if not detail:
            raise HTTPException(404, "Detail not found for this district/bank")
        return detail
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Bank scoring detail query failed: {e}")


# ---------------------------------------------------------------------------
#  Static dashboard — always served if dashboard/ exists
# ---------------------------------------------------------------------------

_dashboard_dir = PROJECT_ROOT / "dashboard"
if _dashboard_dir.exists():
    app.mount("/", StaticFiles(directory=str(_dashboard_dir), html=True), name="static")
