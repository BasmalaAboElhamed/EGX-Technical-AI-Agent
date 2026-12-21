"""Technical Agent V2.2.1 — Constrained Structured Grounding & Deterministic Bilingual Rendering Patch.

Reuses frozen V2.2 provenance, risk policy (`v2.2_conservative_temporal_dq10`), live client,
and frozen V2.1/V2.0 predictive artifacts (`E1b_optuna_t3_equal`, `model_version="v2.0"`) read-only.
Zero retraining, zero recalibration, zero mutation of frozen V1/V2.0/V2.1/V2.2 packages.
"""
from __future__ import annotations

from technical_agent_v22 import RISK_POLICY_VERSION

AGENT_VERSION = "v2.2.1"
EXPLANATION_POLICY_VERSION = "v2.2.1_constrained_structured_grounding"

__all__ = ["AGENT_VERSION", "EXPLANATION_POLICY_VERSION", "RISK_POLICY_VERSION"]
