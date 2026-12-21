"""
Technical Agent V2 Output Schemas — Compatible with V1 Contract for Future
Independent Risk Agent & Decision Agent Integration.

Preserves binary UP/DOWN prediction, calibrated probability, confidence tier,
cross-sectional rank, indicators, SUP:/CONF: evidence, heuristic technical risk
score & dimensions, data quality/finality provenance, model version & reliability
limitations, and validated EN/AR interpretation.
NO BUY/HOLD/SELL decisions are produced here.
"""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


ProcessingStatus = Literal[
    "PREDICTED",
    "EXCLUDED_NON_FINAL",
    "EXCLUDED_STALE",
    "EXCLUDED_MISSING_LATEST",
    "EXCLUDED_INSUFFICIENT_HISTORY",
    "EXCLUDED_DATA_ERROR",
    "EXCLUDED_RIGHTS_OR_NON_EQUITY",
    "EXCLUDED_UNKNOWN_SYMBOL",
    "EXCLUDED_API_ERROR",
]


class EvidenceItem(BaseModel):
    ref_id: str
    polarity: Literal["SUPPORTING", "CONFLICTING"]
    factor: str
    value: Optional[float] = None
    summary: str


class RiskDimension(BaseModel):
    name: str
    raw_score: float = Field(ge=0.0, le=100.0)
    weight: float = Field(ge=0.0, le=1.0)
    weighted_contribution: float = Field(ge=0.0, le=100.0)
    note: str = ""


class TechnicalRiskAssessment(BaseModel):
    total_score: float = Field(ge=0.0, le=100.0)
    category: Literal["LOW", "MODERATE", "ELEVATED", "HIGH"]
    is_heuristic: bool = True
    disclaimer: str = "Domain-specific heuristic technical risk score, NOT a calibrated probability of financial loss."
    currency: str = "EGP"
    dimensions: list[RiskDimension] = Field(default_factory=list)


class InterpretationOutput(BaseModel):
    source: Literal["llm", "deterministic_fallback"] = "deterministic_fallback"
    provider: str = "none"
    model: str = "none"
    summary_en: str = ""
    summary_ar: str = ""
    grounding_passed: bool = True
    grounding_errors: list[str] = Field(default_factory=list)
    fallback_reason: Optional[str] = None
    latency_ms: Optional[float] = None


class DataQualityMetadata(BaseModel):
    source: str = "unknown"
    is_final: Optional[bool] = None
    finality_basis: str = "unverified"
    finality_temporal_status: Optional[str] = None
    holiday_source: str = "unverified"
    feed_complete: Optional[bool] = None
    ohlc_violation_type: str = "CLEAN"
    currency: str = "UNKNOWN"
    history_bars: int = 0
    latest_bar_date: Optional[str] = None
    days_stale: Optional[int] = None
    missed_egx_sessions: Optional[int] = None


class TechnicalAgentV2Output(BaseModel):
    agent_version: str = "v2.0"
    engine_mode: Literal["v2", "v1_rollback"] = "v2"
    symbol: str
    as_of_date: str
    processing_status: ProcessingStatus
    exclusion_reason: Optional[str] = None

    # Core directional output (binary UP/DOWN compatible with V1 contract; conditional on non-flat!)
    prediction: Optional[Literal["UP", "DOWN"]] = None
    probability_semantics: str = "P(UP | non-flat)"
    calibration_passes: int = 1
    abstain_recommended: bool = False
    prob_raw: Optional[float] = None
    prob_up_calibrated: Optional[float] = None
    prob_down_calibrated: Optional[float] = None
    confidence_tier: Optional[Literal["LOW", "MEDIUM", "HIGH"]] = None
    cross_sectional_rank: Optional[int] = None
    cross_sectional_cohort_size: Optional[int] = None

    # Technical indicators, evidence, heuristic risk
    indicators: dict[str, Optional[float]] = Field(default_factory=dict)
    supporting_evidence: list[EvidenceItem] = Field(default_factory=list)
    conflicting_evidence: list[EvidenceItem] = Field(default_factory=list)
    risk: Optional[TechnicalRiskAssessment] = None

    # Provenance & reliability
    data_quality: DataQualityMetadata = Field(default_factory=DataQualityMetadata)
    model_version: str = "v2.0"
    reliability_limitations: list[str] = Field(default_factory=lambda: [
        "Short-horizon daily EGX directional predictability is modest (AUC typically 0.51-0.55).",
        "Corporate-action adjustment factors are unverified externally (Variant D unavailable).",
        "Raw cross-vendor volume mismatch handled by excluding raw volume levels.",
        "Technical risk score is heuristic, not a calibrated probability of loss.",
    ])

    interpretation: InterpretationOutput = Field(default_factory=InterpretationOutput)
    extra: dict[str, Any] = Field(default_factory=dict)
