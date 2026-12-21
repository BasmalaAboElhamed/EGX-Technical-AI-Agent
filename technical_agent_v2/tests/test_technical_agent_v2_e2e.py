"""
Stage 13 — Comprehensive End-to-End Verification Suite for Technical Agent V2.

Covers all 14 acceptance scenarios:
1. Eligible finalized symbol (`COMI` on `2026-12-08`)
2. Valid mocked Gemini LLM interpretation (`source="llm"`, grounding passed)
3. Fail-closed grounding fallback (`source="deterministic_fallback"`, invariance!)
4. Incomplete current-session bar (`is_final=False` on archived `2026-11-09` snapshot)
5. Stale market data (`EXCLUDED_STALE`)
6. Missing latest-session data (`EXCLUDED_MISSING_LATEST`)
7. Insufficient historical data (`EXCLUDED_INSUFFICIENT_HISTORY`)
8. Unknown symbol (`EXCLUDED_UNKNOWN_SYMBOL`)
9. Invalid market-data records (`CFGH`, `GTEX`, `NEDA`, `SAIB`, `TRTO` on `2026-12-08`)
10. Unverified feed completeness (`feed_complete=None`)
11. Live API unavailable / error (`EXCLUDED_API_ERROR`) + FastAPI `TestClient`
12. Full EGX universe analysis on archived `2026-12-08` snapshot (every symbol -> 1 status!)
13. Historical replay on fixed date (`2026-11-29`)
14. Repeated-run bit-for-bit determinism + zero `InconsistentVersionWarning` + V1 rollback hook
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest
from sklearn.exceptions import InconsistentVersionWarning

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from technical_agent_v2.agent import TechnicalAgentV2  # noqa: E402
from technical_agent_v2.adapters.unified_loader import load_csv_history_context, load_sqlite_universe_snapshot  # noqa: E402

VERIFY_SQLITE = Path(
    r"C:\Users\bisoi\.gemini\antigravity\brain\c5eb4524-f3ec-4fd8-9a76-6dbe6b594f5e\scratch\egx_remediation_verify.sqlite3"
)


@pytest.fixture(scope="module")
def agent_v2() -> TechnicalAgentV2:
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        ag = TechnicalAgentV2()
    incons = [w for w in wlist if issubclass(w.category, InconsistentVersionWarning)]
    assert not incons, f"Unexpected sklearn InconsistentVersionWarning in V2: {incons}"
    return ag


def test_full_universe_finalized_2026_12_08_and_data_errors(agent_v2: TechnicalAgentV2):
    res = agent_v2.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-12-08", use_llm=False)
    stats = res["summary_stats"]
    outs = res["outputs_by_symbol"]
    assert stats["expected_count"] == stats["output_count"]
    assert stats["expected_count"] >= 230
    assert stats["predicted_count"] >= 80

    # Scenario 1: Eligible finalized symbol COMI
    comi = outs["COMI"]
    assert comi.processing_status == "PREDICTED"
    assert comi.prediction in ("UP", "DOWN")
    assert 0.0 <= comi.prob_up_calibrated <= 1.0
    assert comi.confidence_tier in ("LOW", "MEDIUM", "HIGH")
    assert comi.cross_sectional_rank is not None and comi.cross_sectional_rank >= 1
    assert comi.risk is not None and comi.risk.is_heuristic is True
    assert comi.data_quality.feed_complete is None  # Scenario 10

    # Scenario 9: Live envelope violations explicitly rejected as EXCLUDED_DATA_ERROR!
    for bad_sym in ("CFGH", "GTEX", "NEDA", "SAIB", "TRTO"):
        assert bad_sym in outs
        assert outs[bad_sym].processing_status == "EXCLUDED_DATA_ERROR", f"{bad_sym}: {outs[bad_sym].processing_status}"

    # Rights issues excluded cleanly
    for r_sym in ("GTWL_R1", "KORA_R1"):
        if r_sym in outs:
            assert outs[r_sym].processing_status == "EXCLUDED_RIGHTS_OR_NON_EQUITY"


def test_intraday_non_final_2026_11_09_rejected_cleanly(agent_v2: TechnicalAgentV2):
    res = agent_v2.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-11-09", use_llm=False)
    assert res["summary_stats"]["predicted_count"] == 0
    assert res["outputs_by_symbol"]["COMI"].processing_status == "EXCLUDED_NON_FINAL"
    assert res["outputs_by_symbol"]["COMI"].data_quality.is_final is False


def test_edge_cases_stale_missing_unknown_insufficient_api_error(agent_v2: TechnicalAgentV2):
    hist = load_csv_history_context(symbols=["COMI", "ABUK"], max_trade_date="2026-11-29", tail_bars=160)
    short_hist = hist["ABUK"].tail(10).copy()
    hist["SHORTX"] = short_hist

    live_bars = {
        "COMI": {
            "symbol": "COMI", "trade_date": "2026-11-29",
            "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0,
            "volume": 100000, "currency": "EGP", "is_final": True, "source": "fixture",
        },
        "STALEX": {
            "symbol": "STALEX", "trade_date": "2026-11-20",
            "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5,
            "volume": 1000, "currency": "EGP", "is_final": True, "source": "fixture",
        },
        "SHORTX": {
            "symbol": "SHORTX", "trade_date": "2026-11-29",
            "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5,
            "volume": 1000, "currency": "EGP", "is_final": True, "source": "fixture",
        },
    }
    res = agent_v2.analyze_snapshot(
        as_of_date="2026-11-29",
        expected_universe=["COMI", "ABUK", "STALEX", "SHORTX", "UNKNOWNZ"],
        hist_by_symbol=hist,
        live_bars_by_symbol=live_bars,
        feed_complete=None,
    )
    outs = res["outputs_by_symbol"]
    assert outs["COMI"].processing_status == "PREDICTED"
    assert outs["ABUK"].processing_status == "EXCLUDED_MISSING_LATEST"
    assert outs["STALEX"].processing_status == "EXCLUDED_STALE"
    assert outs["SHORTX"].processing_status == "EXCLUDED_INSUFFICIENT_HISTORY"
    assert outs["UNKNOWNZ"].processing_status == "EXCLUDED_UNKNOWN_SYMBOL"

    # Mixed finality isolation: finalized COMI must NOT finalize non-final ABUK!
    live_mixed = dict(live_bars)
    live_mixed["ABUK"] = {
        "symbol": "ABUK", "trade_date": "2026-11-29",
        "open": 50.0, "high": 52.0, "low": 49.0, "close": 51.0,
        "volume": 10000, "currency": "EGP", "is_final": False, "source": "fixture",
    }
    res_mix = agent_v2.analyze_snapshot(
        as_of_date="2026-11-29",
        expected_universe=["COMI", "ABUK"],
        hist_by_symbol=hist,
        live_bars_by_symbol=live_mixed,
    )
    assert res_mix["outputs_by_symbol"]["COMI"].processing_status == "PREDICTED"
    assert res_mix["outputs_by_symbol"]["ABUK"].processing_status == "EXCLUDED_NON_FINAL"

    # Scenario 11: API error propagates cleanly
    res_err = agent_v2.analyze_snapshot(
        as_of_date="2026-11-29",
        expected_universe=["COMI"],
        hist_by_symbol=hist,
        live_bars_by_symbol={},
        api_error="STATUS_HTTP_503",
    )
    assert res_err["outputs_by_symbol"]["COMI"].processing_status == "EXCLUDED_API_ERROR"


def test_llm_grounding_pass_fail_closed_and_deterministic_invariance(agent_v2: TechnicalAgentV2):
    _, live_bars, _ = load_sqlite_universe_snapshot(VERIFY_SQLITE, "2026-12-08")
    hist = load_csv_history_context(symbols=["COMI"], max_trade_date="2026-12-08", tail_bars=160)
    bar = {"COMI": live_bars["COMI"]}
    det = agent_v2.analyze_snapshot(
        as_of_date="2026-12-08", expected_universe=["COMI"],
        hist_by_symbol=hist, live_bars_by_symbol=bar, use_llm=False,
    )["outputs_by_symbol"]["COMI"]
    assert det.processing_status == "PREDICTED"

    # Valid mocked Gemini output
    def _good_llm(prompt: str) -> str:
        ctx = json.loads(prompt.split("\n", 1)[1])
        sup_refs = [x["ref_id"] for x in ctx["supporting"][:1]]
        pct = ctx["prob_up_calibrated_pct"]
        rs = ctx["heuristic_risk_score"]
        ref_str = sup_refs[0] if sup_refs else ""
        return json.dumps({
            "summary_en": f"COMI shows {ctx['prediction']} with {pct:.2f}% UP probability and risk {rs:.2f}/100 ({ref_str}).",
            "summary_ar": f"سهم COMI يظهر اتجاه {ctx['prediction']} باحتمال {pct:.2f}% ومخاطر {rs:.2f}/100 ({ref_str}).",
            "cited_refs": sup_refs,
        })

    ag_good = TechnicalAgentV2(llm_client_override=_good_llm)
    out_good = ag_good.analyze_snapshot(
        as_of_date="2026-12-08", expected_universe=["COMI"],
        hist_by_symbol=hist, live_bars_by_symbol=bar, use_llm=True,
    )["outputs_by_symbol"]["COMI"]
    assert out_good.processing_status == "PREDICTED"
    assert out_good.interpretation.source == "llm"
    assert out_good.interpretation.grounding_passed is True
    # Exact deterministic invariance
    assert out_good.prediction == det.prediction
    assert out_good.prob_up_calibrated == det.prob_up_calibrated
    assert out_good.risk.total_score == det.risk.total_score

    # Bad mocked LLM output (fabricated percentage + BUY advice + fake ref) -> fail-closed fallback!
    def _bad_llm(prompt: str) -> str:
        return json.dumps({
            "summary_en": "Strong BUY! Guaranteed 99.99% return (SUP:FAKE_FACTOR).",
            "summary_ar": "شراء فوري بعائد 99.99%.",
            "cited_refs": ["SUP:FAKE_FACTOR"],
        })

    ag_bad = TechnicalAgentV2(llm_client_override=_bad_llm)
    out_bad = ag_bad.analyze_snapshot(
        as_of_date="2026-12-08", expected_universe=["COMI"],
        hist_by_symbol=hist, live_bars_by_symbol=bar, use_llm=True,
    )["outputs_by_symbol"]["COMI"]
    assert out_bad.interpretation.source == "deterministic_fallback"
    assert out_bad.interpretation.fallback_reason == "GROUNDING_VALIDATION_FAILED"
    assert "FORBIDDEN_INVESTMENT_ADVICE" in out_bad.interpretation.grounding_errors
    assert out_bad.prob_up_calibrated == det.prob_up_calibrated


def test_repeated_run_determinism_and_v1_rollback(agent_v2: TechnicalAgentV2):
    r1 = agent_v2.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-11-29", use_llm=False)
    r2 = agent_v2.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-11-29", use_llm=False)
    assert r1["summary_stats"] == r2["summary_stats"]
    assert r1["outputs_by_symbol"]["COMI"].prob_up_calibrated == r2["outputs_by_symbol"]["COMI"].prob_up_calibrated

    rb = agent_v2.analyze_snapshot(
        as_of_date="2026-11-29", expected_universe=[], hist_by_symbol={}, live_bars_by_symbol={},
        engine_mode="v1_rollback",
    )
    assert rb["engine_mode"] == "v1_rollback"


def test_controlled_fastapi_testclient_live_integration(agent_v2: TechnicalAgentV2, tmp_path: Path):
    """Test existing FastAPI app endpoints non-mutatingly against an isolated temp DB copy."""
    import shutil
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.main import create_app

    tmp_db = tmp_path / "egx_v2_testclient_copy.sqlite3"
    shutil.copy2(VERIFY_SQLITE, tmp_db)
    settings = Settings(database_path=tmp_db, polling_enabled=False, api_keys=())
    app = create_app(settings=settings)

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        res = agent_v2.analyze_live_api(
            as_of_date="2026-12-08",
            expected_universe=["COMI", "ABUK", "CFGH", "UNKNOWNZ"],
            client=client,
            use_llm=False,
        )
    outs = res["outputs_by_symbol"]
    assert outs["COMI"].processing_status == "PREDICTED"
    assert outs["COMI"].data_quality.source == "egx_beta_fastapi"
    assert outs["COMI"].data_quality.feed_complete is None
    assert outs["CFGH"].processing_status == "EXCLUDED_DATA_ERROR"
    assert outs["UNKNOWNZ"].processing_status == "EXCLUDED_UNKNOWN_SYMBOL"
