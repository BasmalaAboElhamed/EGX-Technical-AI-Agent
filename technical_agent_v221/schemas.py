"""Technical Agent V2.2.1 Versioned Schemas.

Adds strict `StructuredExplanationPlanV221` (`extra="forbid"`) so unrestricted LLM prose
can never reach final bilingual `summary_en`/`summary_ar`. Extends `TechnicalAgentV22Output`
with `explanation_policy_version` while keeping `model_version` and `risk_policy_version` unchanged.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from technical_agent_v22.schemas import TechnicalAgentV22Output

from . import AGENT_VERSION, EXPLANATION_POLICY_VERSION

CautionPatternV221 = Literal[
    "temporal_finality_caution",
    "unverified_close_caution",
    "feed_completeness_caution",
    "heuristic_risk_caution",
    "conditional_prob_caution",
    "uncalibrated_flat_caution",
    "low_confidence_caution",
    "high_risk_caution",
]

ExplanationPatternV221 = Literal[
    "standard_analytical",
    "conflict_focused",
    "high_caution_focused",
    "abstain_caution_focused",
]

EvidenceOrderV221 = Literal[
    "supporting_first",
    "conflicting_first",
    "balanced",
]


class StructuredExplanationPlanV221(BaseModel):
    """Strict constrained plan emitted by the LLM. Zero free-text fields permitted."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    direction_acknowledged: Literal["UP", "DOWN"]
    selected_supporting_refs: list[str] = Field(default_factory=list)
    selected_conflicting_refs: list[str] = Field(default_factory=list)
    evidence_order: EvidenceOrderV221 = "supporting_first"
    explanation_pattern: ExplanationPatternV221 = "standard_analytical"
    caution_patterns: list[CautionPatternV221] = Field(default_factory=list)


class TechnicalAgentV221Output(TechnicalAgentV22Output):
    """Backward-compatible extension of V2.2 output contract with separate explanation policy version."""

    agent_version: str = AGENT_VERSION
    explanation_policy_version: str = EXPLANATION_POLICY_VERSION
    engine_mode: Literal[
        "v221", "v22_rollback", "v21_rollback", "v20_rollback", "v1_rollback"
    ] = "v221"
