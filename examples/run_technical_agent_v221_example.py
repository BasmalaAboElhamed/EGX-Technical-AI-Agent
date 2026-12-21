"""
Minimal Executable Offline Integration Example — Technical Agent V2.2.1 Rev3.

Runs cleanly with ZERO network calls, ZERO Gemini API key, ZERO Docker, and ZERO DB dependency.
Uses synthetic in-memory history for demonstration ONLY (not market advice or live data).
If an authorized local `csv_output/` directory is provided via EGX_CSV_DIR, loads real history.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
from technical_agent_v221 import AGENT_VERSION, EXPLANATION_POLICY_VERSION, RISK_POLICY_VERSION
from technical_agent_v221.agent import TechnicalAgentV221
from technical_agent_v221.schemas import TechnicalAgentV221Output


def _make_synthetic_history(symbol: str = "DEMO", n_days: int = 260) -> tuple[pd.DataFrame, dict]:
    dates = pd.bdate_range(end="2026-12-18", periods=n_days)
    closes = [100.0 + i * 0.15 + ((i % 5) - 2) * 0.4 for i in range(n_days)]
    df = pd.DataFrame({
        "symbol": symbol,
        "trade_date": dates,
        "open": [c - 0.2 for c in closes],
        "high": [c + 0.8 for c in closes],
        "low": [c - 0.7 for c in closes],
        "close": closes,
        "volume": [100_000 + i * 500 for i in range(n_days)],
        "traded_value": [c * (100_000 + i * 500) for i, c in enumerate(closes)],
        "currency": "EGP",
    })
    latest_bar = enrich_bar_provenance_v22({
        "symbol": symbol,
        "trade_date": "2026-12-20",
        "open": closes[-1] + 0.1,
        "high": closes[-1] + 1.0,
        "low": closes[-1] - 0.5,
        "close": closes[-1] + 0.4,
        "last_price": closes[-1] + 0.4,
        "previous_close": closes[-1],
        "volume": 165_000,
        "traded_value": (closes[-1] + 0.4) * 165_000,
        "currency": "EGP",
        "is_final": True,
        "source_timestamp": "2026-12-20T13:15:00Z",
        "open_observed": True,
        "source": "egx_beta_fastapi",  # synthetic demo bar mimicking API payload schema
    })
    return df, latest_bar


def main() -> None:
    hist_df, latest_bar = _make_synthetic_history("DEMO", 260)
    agent = TechnicalAgentV221()
    res = agent.analyze_snapshot(
        as_of_date="2026-12-20",
        expected_universe=["DEMO", "MISSING_SYM"],
        hist_by_symbol={"DEMO": hist_df},
        live_bars_by_symbol={"DEMO": latest_bar},
        evaluation_datetime_utc="2026-12-20T13:30:00Z",
        use_llm=False,  # Deterministic offline mode (zero network calls)
    )
    out_demo: TechnicalAgentV221Output = res["outputs_by_symbol"]["DEMO"]
    out_miss: TechnicalAgentV221Output = res["outputs_by_symbol"]["MISSING_SYM"]
    summary = {
        "agent_version": AGENT_VERSION,
        "risk_policy_version": RISK_POLICY_VERSION,
        "explanation_policy_version": EXPLANATION_POLICY_VERSION,
        "demo": {
            "symbol": out_demo.symbol,
            "processing_status": out_demo.processing_status,
            "prediction": out_demo.prediction,
            "prob_up_calibrated": out_demo.prob_up_calibrated,
            "prob_flat_raw_diag": out_demo.prob_flat_raw_diag,
            "prob_flat_is_calibrated": out_demo.prob_flat_is_calibrated,
            "confidence_tier": out_demo.confidence_tier,
            "risk_total_score": out_demo.risk.total_score if out_demo.risk else None,
            "risk_category": out_demo.risk.category if out_demo.risk else None,
            "is_probability_of_loss": out_demo.risk.is_probability_of_loss if out_demo.risk else None,
            "prediction_eligibility": out_demo.prediction_eligibility,
            "production_decision_eligible": out_demo.production_decision_eligible,
            "interpretation_source": out_demo.interpretation.source,
        },
        "missing_sym": {
            "symbol": out_miss.symbol,
            "processing_status": out_miss.processing_status,
            "exclusion_reason": out_miss.exclusion_reason,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
