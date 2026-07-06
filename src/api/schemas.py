"""Pydantic schemas for API request/response."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    target_month: str = Field(..., description="Target month (YYYY-MM), e.g. '2024-08'")
    bi_rate: float | None = Field(None, description="BI Rate in % (optional override)")
    economic_liquidity: float | None = Field(None, description="M2 money supply in Miliar Rp (optional override)")
    exchange_rate: float | None = Field(None, description="USD/IDR kurs (optional override)")
    analyze: bool = Field(False, description="If true, also run LLM analysis")


class VariableInfo(BaseModel):
    name: str
    label: str
    value: float
    is_user_override: bool
    forecast_method: str  # "arima", "robust_median", "user_override"


class PredictionResult(BaseModel):
    target_month: str
    predicted_inflasi_pct: float
    ci_lower_pct: float
    ci_upper_pct: float
    inflasi_previous_pct: float
    variables: list[VariableInfo]


class LLMAnalysis(BaseModel):
    summary: str
    impact: str
    explanation: str
    solution: str
    implementation: str
    public_opinion: str
    raw: str


class PredictResponse(BaseModel):
    prediction: PredictionResult
    analysis: LLMAnalysis | None = None
