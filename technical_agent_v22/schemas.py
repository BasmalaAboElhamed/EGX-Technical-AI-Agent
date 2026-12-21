"""Technical Agent V2.2 Versioned Output Schemas (backward-compatible extensions over V2.1)."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from technical_agent_v21.schemas import (
    EvidenceItemV21,
    InterpretationOutputV21,
    RiskCategoryV1Compat,
    RiskCategoryV20Legacy,
    RiskDimensionV21,
)

ProcessingStatusV22 = Literal[
    "PREDICTED",
    "EXCLUDED_NON_FINAL",
    "EXCLUDED_SUSPECT_STALE_CLOSE",
    "EXCLUDED_UNKNOWN_FINALITY",
    "EXCLUDED_CONFLICTING_FINALITY",
    "EXCLUDED_STALE",
    "EXCLUDED_MISSING_LATEST",
    "EXCLUDED_INSUFFICIENT_HISTORY",
    "EXCLUDED_DATA_ERROR",
    "EXCLUDED_RIGHTS_OR_NON_EQUITY",
    "EXCLUDED_UNKNOWN_SYMBOL",
    "EXCLUDED_API_ERROR",
]


class PriceProvenanceMetadataV22(BaseModel):
    price_quality_state: str = "MISSING_OR_INVALID_FIELDS"
    raw_close: Optional[float] = None
    raw_last_price: Optional[float] = None
    raw_previous_close: Optional[float] = None
    raw_high: Optional[float] = None
    raw_low: Optional[float] = None
    raw_open: Optional[float] = None
    raw_volume: Optional[float] = None
    raw_traded_value: Optional[float] = None
    raw_number_of_trades: Optional[int] = None
    raw_currency: str = "UNKNOWN"
    raw_trade_date: Optional[str] = None
    raw_source_timestamp: Optional[str] = None
    tolerance: float = 1e-6
    official_close_semantics_verified: bool = False
    close_eq_prev_close: Optional[bool] = None
    last_ne_prev_close: Optional[bool] = None
    close_eq_last_price: Optional[bool] = None
    close_in_hl: Optional[bool] = None
    last_in_hl: Optional[bool] = None
    suspect_stale_close: bool = False
    excluded_from_eligibility: bool = False
    reason: str = ""


class FinalityProvenanceMetadataV22(BaseModel):
    finality_state: Literal["FINAL", "NON_FINAL", "UNKNOWN"] = "UNKNOWN"
    finality_source: Literal["EXCHANGE_VERIFIED", "PROVIDER_REPORTED", "REPO_TEMPORAL_RULE", "UNKNOWN"] = "UNKNOWN"
    freshness_state: Literal["CURRENT_SESSION", "STALE_OR_MISMATCHED", "MISSING_SESSION"] = "MISSING_SESSION"
    eligibility_tier: Literal["EXCHANGE_VERIFIED_ELIGIBLE", "PROVISIONAL_DEV_ONLY", "EXCLUDED"] = "EXCLUDED"
    session_date_matches: bool = False
    legacy_is_final: Optional[bool] = None
    temporal_status: Optional[str] = None
    conflicting_finality_observed: bool = False
    official_finality_verified: bool = False
    production_decision_eligible: bool = False
    limitations: list[str] = Field(default_factory=list)
    reason: str = ""


class FeedCompletenessMetadataV22(BaseModel):
    feed_complete: Optional[bool] = None  # Never inferred from API dataset_complete!
    api_dataset_complete: Optional[bool] = None
    pagination_complete: Optional[bool] = None
    expected_registry_count: int = 0
    returned_unique_count: int = 0
    missing_symbols_count: int = 0
    missing_symbols: list[str] = Field(default_factory=list)
    source_timestamp_max: Optional[str] = None
    captured_at_utc: Optional[str] = None
    source_delay_minutes: Optional[float] = None
    currency_counts: dict[str, int] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=lambda: [
        "Independent exchange-feed completeness is UNVERIFIED (feed_complete=None).",
        "API dataset_complete=True reflects local collection completion, not official exchange completeness.",
    ])


class TechnicalRiskAssessmentV22(BaseModel):
    risk_engine_version: str = "v2.2"
    risk_policy_version: str = "v2.2_conservative_temporal_dq10"
    total_score: float = Field(ge=0.0, le=100.0)
    category: RiskCategoryV1Compat
    v20_legacy_category_mapping: RiskCategoryV20Legacy
    is_heuristic: bool = True
    is_probability_of_loss: Literal[False] = False
    disclaimer: str = (
        "Heuristic 6-dimensional technical risk score (0-100, Decimal ROUND_HALF_EVEN). "
        "NOT a calibrated probability of financial loss, default probability, or investment risk."
    )
    currency: str = "UNKNOWN"
    fx_equivalence_verified: bool = False
    finality_source_used: str = "UNKNOWN"
    finality_penalty_applied: float = 0.0
    finality_penalty_reason: str = ""
    missing_inputs: list[str] = Field(default_factory=list)
    heuristic_assumptions: list[str] = Field(default_factory=list)
    prob_flat_raw_diag: Optional[float] = None
    prob_flat_is_calibrated: Literal[False] = False
    member_disagreement_abs: Optional[float] = None
    dimensions: list[RiskDimensionV21] = Field(default_factory=list)


class DataQualityMetadataV22(BaseModel):
    source: str = "unknown"
    is_final: Optional[bool] = None
    finality_state: str = "UNKNOWN"
    finality_source: str = "UNKNOWN"
    finality_temporal_status: Optional[str] = None
    holiday_source: str = "unverified"
    feed_complete: Optional[bool] = None
    ohlc_violation_type: str = "CLEAN"
    currency: str = "UNKNOWN"
    history_bars: int = 0
    latest_bar_date: Optional[str] = None
    days_stale: Optional[int] = None
    missed_egx_sessions: Optional[int] = None


class TechnicalAgentV22Output(BaseModel):
    agent_version: str = "v2.2"
    risk_policy_version: str = "v2.2_conservative_temporal_dq10"
    engine_mode: Literal["v22", "v21_rollback", "v20_rollback", "v1_rollback"] = "v22"
    symbol: str
    as_of_date: str
    processing_status: ProcessingStatusV22
    exclusion_reason: Optional[str] = None
    secondary_exclusion_reasons: list[str] = Field(default_factory=list)

    # Eligibility flags (R2 / Section 9)
    prediction_eligibility: Literal["EXCHANGE_VERIFIED_ELIGIBLE", "PROVISIONAL_DEV_ONLY", "EXCLUDED"] = "EXCLUDED"
    production_decision_eligible: bool = False

    # Frozen V2.0/V2.1 predictive outputs (unchanged model recipe!)
    prediction: Optional[Literal["UP", "DOWN"]] = None
    probability_semantics: str = "P(UP | non-flat)"
    # Actual Platt calibration execution count: 1 for PREDICTED symbols, 0 for excluded symbols.
    calibration_passes: int = 0
    abstain_recommended: bool = False
    prob_raw: Optional[float] = None
    prob_up_calibrated: Optional[float] = None
    prob_down_calibrated: Optional[float] = None
    confidence_tier: Optional[Literal["LOW", "MEDIUM", "HIGH"]] = None
    cross_sectional_rank: Optional[int] = None
    cross_sectional_cohort_size: Optional[int] = None

    # Diagnostics (uncalibrated!)
    prob_lgb_member_raw: Optional[float] = None
    prob_t3_cond_member_raw: Optional[float] = None
    member_disagreement_abs: Optional[float] = None
    prob_flat_raw_diag: Optional[float] = None
    prob_flat_is_calibrated: Literal[False] = False

    # Indicators, evidence, provenance-aware 6-dim risk
    indicators: dict[str, Optional[float]] = Field(default_factory=dict)
    supporting_evidence: list[EvidenceItemV21] = Field(default_factory=list)
    conflicting_evidence: list[EvidenceItemV21] = Field(default_factory=list)
    risk: Optional[TechnicalRiskAssessmentV22] = None

    # Explicit V2.2 provenance contracts
    price_provenance: PriceProvenanceMetadataV22 = Field(default_factory=PriceProvenanceMetadataV22)
    finality_provenance: FinalityProvenanceMetadataV22 = Field(default_factory=FinalityProvenanceMetadataV22)
    feed_completeness: Optional[FeedCompletenessMetadataV22] = None
    data_quality: DataQualityMetadataV22 = Field(default_factory=DataQualityMetadataV22)
    model_version: str = "v2.0"
    reliability_limitations: list[str] = Field(default_factory=lambda: [
        "Predictions are conditional P(UP | non-flat), not unconditional next-session UP probabilities.",
        "Raw P(FLAT) is an uncalibrated diagnostic output (prob_flat_is_calibrated=False).",
        "Technical risk score (v2.2) is a heuristic 6-dim composite, NOT a calibrated probability of loss.",
        "Official EGX Beta closePrice semantics and exchange finality are NOT independently verified.",
        "Independent exchange-feed completeness is unverified (feed_complete=None).",
        "Official EGX holiday calendar is unverified (configured_egx_holidays).",
        "USD liquidity thresholds ($100k-$500k) are indicative assumptions without verified FX equivalence.",
    ])
    interpretation: InterpretationOutputV21 = Field(default_factory=InterpretationOutputV21)
    extra: dict[str, Any] = Field(default_factory=dict)
