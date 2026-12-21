"""
Technical Agent V2.1 Output Schemas.

Reconciles V1 Revision 2.3's authoritative risk categories (`LOW/MEDIUM/HIGH/CRITICAL`
at 30/55/75) with an explicit `v20_legacy_category_mapping` (`LOW/MODERATE/ELEVATED/HIGH`
at 30/50/70). Clearly separates raw uncalibrated `P(FLAT)` diagnostics from calibrated
conditional `P(UP | non-flat)` predictions.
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

RiskCategoryV1Compat = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
RiskCategoryV20Legacy = Literal["LOW", "MODERATE", "ELEVATED", "HIGH"]


class EvidenceItemV21(BaseModel):
    ref_id: str
    polarity: Literal["SUPPORTING", "CONFLICTING"]
    factor: str
    value: Optional[float] = None
    summary: str


class RiskDimensionV21(BaseModel):
    name: str
    raw_score: float = Field(ge=0.0, le=100.0)
    weight: float = Field(ge=0.0, le=1.0)
    weighted_contribution: float = Field(ge=0.0, le=100.0)
    missing_components: list[str] = Field(default_factory=list)
    note: str = ""


class TechnicalRiskAssessmentV21(BaseModel):
    risk_engine_version: str = "v2.1"
    total_score: float = Field(ge=0.0, le=100.0)
    category: RiskCategoryV1Compat
    v20_legacy_category_mapping: RiskCategoryV20Legacy
    is_heuristic: bool = True
    is_probability_of_loss: Literal[False] = False
    disclaimer: str = (
        "Heuristic 6-dimensional technical risk score (0-100, Decimal ROUND_HALF_EVEN). "
        "NOT a calibrated probability of financial loss or directional forecast."
    )
    currency: str = "UNKNOWN"
    fx_equivalence_verified: bool = False
    missing_inputs: list[str] = Field(default_factory=list)
    heuristic_assumptions: list[str] = Field(default_factory=list)
    prob_flat_raw_diag: Optional[float] = None
    prob_flat_is_calibrated: Literal[False] = False
    member_disagreement_abs: Optional[float] = None
    dimensions: list[RiskDimensionV21] = Field(default_factory=list)


class InterpretationOutputV21(BaseModel):
    source: Literal["llm", "deterministic_fallback"] = "deterministic_fallback"
    provider: str = "none"
    model: str = "none"
    summary_en: str = ""
    summary_ar: str = ""
    grounding_passed: bool = True
    grounding_errors: list[str] = Field(default_factory=list)
    fallback_reason: Optional[str] = None
    latency_ms: Optional[float] = None
    sdk_timeout_ms: Optional[int] = None
    sdk_retry_attempts: Optional[int] = None


class DataQualityMetadataV21(BaseModel):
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


class TechnicalAgentV21Output(BaseModel):
    agent_version: str = "v2.1"
    engine_mode: Literal["v21", "v20_rollback", "v1_rollback"] = "v21"
    symbol: str
    as_of_date: str
    processing_status: ProcessingStatus
    exclusion_reason: Optional[str] = None

    # Frozen V2.0 predictive outputs (unchanged!)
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

    # Diagnostic member & flat outputs (explicitly uncalibrated!)
    prob_lgb_member_raw: Optional[float] = None
    prob_t3_cond_member_raw: Optional[float] = None
    member_disagreement_abs: Optional[float] = None
    prob_flat_raw_diag: Optional[float] = None
    prob_flat_is_calibrated: Literal[False] = False

    # Indicators, evidence, corrected 6-dim risk
    indicators: dict[str, Optional[float]] = Field(default_factory=dict)
    supporting_evidence: list[EvidenceItemV21] = Field(default_factory=list)
    conflicting_evidence: list[EvidenceItemV21] = Field(default_factory=list)
    risk: Optional[TechnicalRiskAssessmentV21] = None

    data_quality: DataQualityMetadataV21 = Field(default_factory=DataQualityMetadataV21)
    model_version: str = "v2.0"
    reliability_limitations: list[str] = Field(default_factory=lambda: [
        "Predictions are conditional P(UP | non-flat), not unconditional next-session UP probabilities.",
        "Raw P(FLAT) is an uncalibrated diagnostic output from lightgbm_t3_v2.txt (prob_flat_is_calibrated=False).",
        "Technical risk score (v2.1) is a heuristic 6-dim composite, NOT a calibrated probability of loss.",
        "USD liquidity thresholds ($100k-$500k) are indicative assumptions without verified FX equivalence.",
        "Short-horizon daily EGX directional predictability is modest (AUC typically 0.51-0.55).",
    ])
    interpretation: InterpretationOutputV21 = Field(default_factory=InterpretationOutputV21)
    extra: dict[str, Any] = Field(default_factory=dict)
