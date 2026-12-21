"""Technical Agent V2.1 — Separately versioned package with corrected 6-dim risk engine.

Preserves frozen V1 (`technical_agent_pack/`), hardened V2.0 (`technical_agent_v2/`),
and frozen `v2_0` predictive model bundle (`E1b_optuna_t3_equal`) intact.
"""
from .agent import TechnicalAgentV21

__all__ = ["TechnicalAgentV21"]
__version__ = "2.1.0"
