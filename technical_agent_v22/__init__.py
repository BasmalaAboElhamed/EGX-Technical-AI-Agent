"""Technical Agent V2.2 — Data Semantics, Finality & Risk Provenance Remediation Release.

Reuses Frozen V2.1/V2.0 predictive artifacts (`E1b_optuna_t3_equal`) read-only.
Zero retraining, zero recalibration, zero mutation of frozen V1/V2.0/V2.1 modules.
"""
from __future__ import annotations

AGENT_VERSION = "v2.2"
RISK_POLICY_VERSION = "v2.2_conservative_temporal_dq10"

__all__ = ["AGENT_VERSION", "RISK_POLICY_VERSION"]
