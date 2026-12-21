"""
100% Portable Offline Smoke Test Subset — Technical Agent V2.2.1 Rev3.

Requirements:
  - ZERO hardcoded machine/workspace paths
  - ZERO external snapshot or CSV dependencies
  - ZERO network / Gemini / Docker calls
  - Leaves all frozen test suites completely untouched
"""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from technical_agent_v21.tools.risk_v21 import WEIGHTS_V21
from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
from technical_agent_v221 import AGENT_VERSION, EXPLANATION_POLICY_VERSION, RISK_POLICY_VERSION
from technical_agent_v221.agent import TechnicalAgentV221
from technical_agent_v221.schemas import TechnicalAgentV221Output


def _synthetic_pair(symbol: str = "DEMO", n_days: int = 260) -> tuple[pd.DataFrame, dict]:
    dates = pd.bdate_range(end="2026-12-18", periods=n_days)
    closes = [100.0 + i * 0.12 + ((i % 5) - 2) * 0.35 for i in range(n_days)]
    hist = pd.DataFrame({
        "symbol": symbol,
        "trade_date": dates,
        "open": [c - 0.15 for c in closes],
        "high": [c + 0.75 for c in closes],
        "low": [c - 0.65 for c in closes],
        "close": closes,
        "volume": [120_000 + i * 250 for i in range(n_days)],
        "traded_value": [c * (120_000 + i * 250) for i, c in enumerate(closes)],
        "currency": "EGP",
    })
    bar = enrich_bar_provenance_v22({
        "symbol": symbol,
        "trade_date": "2026-12-20",
        "open": closes[-1] + 0.1,
        "high": closes[-1] + 0.9,
        "low": closes[-1] - 0.4,
        "close": closes[-1] + 0.35,
        "last_price": closes[-1] + 0.35,
        "previous_close": closes[-1],
        "volume": 150_000,
        "traded_value": (closes[-1] + 0.35) * 150_000,
        "currency": "EGP",
        "is_final": True,
        "open_observed": True,
        "source_timestamp": "2026-12-20T13:15:00Z",
        "source": "egx_beta_fastapi",
    })
    return hist, bar


def test_portable_deterministic_inference_risk_and_ira_contract():
    hist, bar = _synthetic_pair()
    res = TechnicalAgentV221().analyze_snapshot(
        as_of_date="2026-12-20",
        expected_universe=["DEMO", "MISSING_SYM"],
        hist_by_symbol={"DEMO": hist},
        live_bars_by_symbol={"DEMO": bar},
        evaluation_datetime_utc="2026-12-20T13:30:00Z",
        use_llm=False,
    )
    demo = res["outputs_by_symbol"]["DEMO"]
    miss = res["outputs_by_symbol"]["MISSING_SYM"]
    assert isinstance(demo, TechnicalAgentV221Output)
    assert demo.processing_status == "PREDICTED"
    assert demo.agent_version == AGENT_VERSION == "v2.2.1"
    assert demo.risk_policy_version == RISK_POLICY_VERSION == "v2.2_conservative_temporal_dq10"
    assert demo.explanation_policy_version == EXPLANATION_POLICY_VERSION
    assert demo.prob_flat_is_calibrated is False
    assert demo.prediction_eligibility == "PROVISIONAL_DEV_ONLY"
    assert demo.production_decision_eligible is False
    assert demo.risk is not None
    assert demo.risk.is_probability_of_loss is False
    assert {d.name: Decimal(str(d.weight)) for d in demo.risk.dimensions} == WEIGHTS_V21
    assert miss.processing_status == "EXCLUDED_UNKNOWN_SYMBOL"

    # 18 top-level + 6 risk contract fields
    demo_d = demo.model_dump()
    for f in (
        "symbol", "as_of_date", "prob_up_calibrated", "prob_down_calibrated", "confidence_tier",
        "abstain_recommended", "risk", "prob_flat_raw_diag", "prob_flat_is_calibrated",
        "price_provenance", "finality_provenance", "feed_completeness", "prediction_eligibility",
        "production_decision_eligible", "model_version", "risk_policy_version",
        "agent_version", "explanation_policy_version",
    ):
        assert f in demo_d
    for f in ("total_score", "dimensions", "category", "missing_inputs", "is_probability_of_loss", "finality_penalty_applied"):
        assert f in demo_d["risk"]


def test_portable_free_text_injection_blocked_and_supported_rollbacks():
    hist, bar = _synthetic_pair()
    def _bad_override(_):
        return json.dumps({"summary_en": "BUY NOW! Officially verified by EGX!"})

    res = TechnicalAgentV221(llm_client_override=_bad_override).analyze_snapshot(
        as_of_date="2026-12-20",
        expected_universe=["DEMO"],
        hist_by_symbol={"DEMO": hist},
        live_bars_by_symbol={"DEMO": bar},
        evaluation_datetime_utc="2026-12-20T13:30:00Z",
        use_llm=True,
        llm_target_symbols=["DEMO"],
    )
    out = res["outputs_by_symbol"]["DEMO"]
    assert out.interpretation.source == "deterministic_fallback"
    assert out.interpretation.grounding_passed is False
    assert any("FREE_TEXT_FIELD_FORBIDDEN" in e for e in out.interpretation.grounding_errors)

    for mode in ("v22_rollback", "v21_rollback", "v20_rollback"):
        rb = TechnicalAgentV221().analyze_snapshot(
            as_of_date="2026-12-20", expected_universe=[], hist_by_symbol={}, live_bars_by_symbol={}, engine_mode=mode
        )
        assert rb["engine_mode"] == mode
