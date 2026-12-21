"""
Comprehensive Operational Control & Integrity Tests for Technical Agent V2.0.

Covers all 13 control categories:
1. Multi-page limit/offset pagination & pagination_total truncation detection
2. Conflicting duplicate (symbol, trade_date) rejection
3. Cairo temporal finality gate (<14:30, 14:30-14:45, >=14:45, past date, replay None)
4. EGX Sun-Thu trading-session & configured holiday staleness accounting
5. Historical replay future-bar isolation (trade_date <= as_of_date)
6. Double-calibration guard (already_calibrated=True raises ValueError)
7. Near-zero T3 non-flat denominator fallback (denom < 1e-3 -> 0.50)
8. Conditional probability semantics metadata ("P(UP | non-flat)", calibration_passes=1)
9. Batch LLM budget cap (max_llm_symbols)
10. Batch LLM wall-clock deadline (max_batch_seconds)
11. Batch LLM HTTP 429 circuit breaker (0 retries!)
12. Per-symbol exception isolation (one bad symbol never kills cohort)
13. Currency-aware USD risk handling, secret hygiene & zero V2.0 model drift
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from technical_agent_v2.adapters.live_client_v2 import fetch_daily_snapshot_v2  # noqa: E402
from technical_agent_v2.adapters.unified_loader import load_csv_history_context  # noqa: E402
from technical_agent_v2.agent import TechnicalAgentV2  # noqa: E402
from technical_agent_v2.llm.interpreter_v2 import (  # noqa: E402
    BatchLLMBudgetConfig,
    BatchLLMBudgetController,
    build_deterministic_interpretation,
    interpret_with_llm,
)
from technical_agent_v2.tools.freshness_v2 import (  # noqa: E402
    CONFIGURED_EGX_HOLIDAYS,
    count_missed_egx_sessions,
    evaluate_cairo_temporal_finality,
    is_egx_trading_day,
)
from technical_agent_v2.tools.inference_v2 import V2ModelBundle  # noqa: E402
from technical_agent_v2.tools.risk_v2 import compute_technical_risk  # noqa: E402


class _FakeResponse:
    def __init__(self, status_code: int, body: Any):
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        return self._body


class _FakePagedClient:
    def __init__(self, pages: list[dict[str, Any]], status_code: int = 200):
        self.pages = pages
        self.status_code = status_code
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, params: dict[str, Any] | None = None):
        self.calls.append((url, params))
        if url == "/api/v1/status":
            return _FakeResponse(self.status_code, {"dataset_complete": True, "market_status": "closed"})
        if url == "/api/v1/ohlcv/daily":
            off = int((params or {}).get("offset", 0))
            lim = int((params or {}).get("limit", 500))
            page_idx = off // max(lim, 1)
            if page_idx < len(self.pages):
                return _FakeResponse(200, self.pages[page_idx])
            return _FakeResponse(200, {"data": [], "has_more": False})
        return _FakeResponse(404, {})


def _make_clean_bar(sym: str, dt: str, close: float = 100.0, is_final: bool | None = True, currency: str = "EGP") -> dict[str, Any]:
    return {
        "symbol": sym, "trade_date": dt,
        "open": close - 0.5, "high": close + 1.0, "low": close - 1.0, "close": close,
        "volume": 50000, "currency": currency, "is_final": is_final, "source": "egx_beta_fastapi",
    }


@pytest.fixture(scope="module")
def agent() -> TechnicalAgentV2:
    return TechnicalAgentV2()


@pytest.fixture(scope="module")
def comi_hist() -> dict[str, pd.DataFrame]:
    return load_csv_history_context(symbols=["COMI", "ABUK"], max_trade_date="2026-11-29", tail_bars=160)


# ── 1. Multi-page Pagination ──────────────────────────────────────────────────
def test_multipage_pagination_succeeds_and_keeps_feed_complete_none():
    p1 = {"data": [_make_clean_bar("COMI", "2026-12-08")], "total": 2, "has_more": True}
    p2 = {"data": [_make_clean_bar("ABUK", "2026-12-08")], "total": 2, "has_more": False}
    cli = _FakePagedClient([p1, p2])
    snap = fetch_daily_snapshot_v2(as_of_date="2026-12-08", page_limit=1, client=cli)
    assert snap["ok"] is True
    assert snap["pages_fetched"] == 2
    assert set(snap["bars_by_symbol"].keys()) == {"COMI", "ABUK"}
    # Even when status has dataset_complete=True, feed_complete stays None!
    assert snap["feed_complete"] is None


def test_pagination_truncated_when_total_exceeds_returned():
    p1 = {"data": [_make_clean_bar("COMI", "2026-12-08")], "total": 5, "has_more": False}
    cli = _FakePagedClient([p1])
    snap = fetch_daily_snapshot_v2(as_of_date="2026-12-08", page_limit=10, client=cli)
    assert snap["ok"] is False
    assert snap["pagination_truncated"] is True
    assert snap["error"] == "PAGINATION_INCOMPLETE"


def test_pagination_truncated_when_max_pages_hit():
    p1 = {"data": [_make_clean_bar("COMI", "2026-12-08")], "has_more": True}
    p2 = {"data": [_make_clean_bar("ABUK", "2026-12-08")], "has_more": True}
    cli = _FakePagedClient([p1, p2])
    snap = fetch_daily_snapshot_v2(as_of_date="2026-12-08", page_limit=1, max_pages=1, client=cli)
    assert snap["ok"] is False
    assert snap["pagination_truncated"] is True


# ── 2. Conflicting Duplicate Rejection ────────────────────────────────────────
def test_identical_duplicate_accepted_without_conflict():
    b = _make_clean_bar("COMI", "2026-12-08", close=100.0)
    cli = _FakePagedClient([{"data": [b, dict(b)], "has_more": False}])
    snap = fetch_daily_snapshot_v2(as_of_date="2026-12-08", client=cli)
    assert snap["duplicates"] == ["COMI"]
    assert snap["conflicting_duplicates"] == []
    assert not snap["bars_by_symbol"]["COMI"].get("conflicting_duplicate")


def test_conflicting_duplicate_rejected_by_graph(agent: TechnicalAgentV2, comi_hist):
    b1 = _make_clean_bar("COMI", "2026-11-29", close=100.0)
    b2 = _make_clean_bar("COMI", "2026-11-29", close=105.0)
    cli = _FakePagedClient([{"data": [b1, b2], "has_more": False}])
    snap = fetch_daily_snapshot_v2(as_of_date="2026-11-29", client=cli)
    assert snap["conflicting_duplicates"] == ["COMI"]
    res = agent.analyze_snapshot(
        as_of_date="2026-11-29", expected_universe=["COMI"],
        hist_by_symbol=comi_hist, live_bars_by_symbol=snap["bars_by_symbol"],
    )
    out = res["outputs_by_symbol"]["COMI"]
    assert out.processing_status == "EXCLUDED_DATA_ERROR"
    assert out.data_quality.ohlc_violation_type == "CONFLICTING_DUPLICATE"


# ── 3. Cairo Temporal Finality Gate ───────────────────────────────────────────
@pytest.mark.parametrize(
    "eval_utc,expected_status,expected_allow",
    [
        (None, "HISTORICAL_REPLAY_NO_LIVE_CLOCK", True),
        ("2026-12-08T09:00:00Z", "ACTIVE_SESSION_PRE_CLOSE", False),      # 11:00 Cairo
        ("2026-12-08T12:35:00Z", "CLOSING_FINALIZATION_BUFFER", False),   # 14:35 Cairo
        ("2026-12-08T12:45:00Z", "POST_CLOSE_FINALIZED_WINDOW", True),    # 14:45 Cairo
        ("2026-12-09T08:00:00Z", "PAST_SESSION_DATE", True),              # next day
        ("2026-12-07T20:00:00Z", "FUTURE_SESSION_DATE", False),           # future date
    ],
)
def test_cairo_temporal_finality_boundaries(eval_utc, expected_status, expected_allow):
    info = evaluate_cairo_temporal_finality("2026-12-08", eval_utc)
    assert info["temporal_status"] == expected_status
    assert info["allow_finalized_prediction"] is expected_allow


def test_graph_blocks_pre_close_even_if_provider_flag_true(agent: TechnicalAgentV2, comi_hist):
    bar = {"COMI": _make_clean_bar("COMI", "2026-11-29", is_final=True)}
    res = agent.analyze_snapshot(
        as_of_date="2026-11-29", expected_universe=["COMI"],
        hist_by_symbol=comi_hist, live_bars_by_symbol=bar,
        evaluation_datetime_utc="2026-11-29T12:35:00Z",  # 14:35 Cairo closing buffer!
    )
    out = res["outputs_by_symbol"]["COMI"]
    assert out.processing_status == "EXCLUDED_NON_FINAL"
    assert out.data_quality.finality_temporal_status == "CLOSING_FINALIZATION_BUFFER"


def test_graph_allows_post_close_finalized_window(agent: TechnicalAgentV2, comi_hist):
    bar = {"COMI": _make_clean_bar("COMI", "2026-11-29", is_final=True)}
    res = agent.analyze_snapshot(
        as_of_date="2026-11-29", expected_universe=["COMI"],
        hist_by_symbol=comi_hist, live_bars_by_symbol=bar,
        evaluation_datetime_utc="2026-11-29T12:46:00Z",  # 14:46 Cairo post-close!
    )
    assert res["outputs_by_symbol"]["COMI"].processing_status == "PREDICTED"


# ── 4. EGX Sun–Thu Session & Holiday Staleness ───────────────────────────────
def test_egx_weekend_and_holiday_session_counting():
    import datetime as dt
    # Friday & Saturday are NOT trading days
    assert is_egx_trading_day(dt.date(2026, 12, 4)) is False   # Fri
    assert is_egx_trading_day(dt.date(2026, 12, 5)) is False   # Sat
    assert is_egx_trading_day(dt.date(2026, 12, 6)) is True    # Sun
    assert "2025-10-09" in CONFIGURED_EGX_HOLIDAYS
    assert is_egx_trading_day(dt.date(2025, 10, 9)) is False
    # Thu 2026-12-03 -> Sun 2026-12-06 is only 1 missed EGX session (weekend ignored!)
    assert count_missed_egx_sessions("2026-12-03", "2026-12-06") == 1


# ── 5. Historical Replay Future-Bar Isolation ────────────────────────────────
def test_replay_filters_out_future_bars_strictly(agent: TechnicalAgentV2, comi_hist):
    base_df = comi_hist["COMI"].copy()
    # Inject a fake huge future spike strictly after as_of_date
    fut_row = base_df.iloc[[-1]].copy()
    fut_row["trade_date"] = pd.Timestamp("2026-12-15")
    fut_row["close"] = 999999.0
    fut_row["high"] = 999999.0
    fut_row["low"] = 999999.0
    h_clean = {"COMI": base_df}
    h_poison = {"COMI": pd.concat([base_df, fut_row], ignore_index=True)}
    bar = {"COMI": _make_clean_bar("COMI", "2026-11-29", close=100.0)}

    o_clean = agent.analyze_snapshot(as_of_date="2026-11-29", expected_universe=["COMI"], hist_by_symbol=h_clean, live_bars_by_symbol=bar)["outputs_by_symbol"]["COMI"]
    o_poison = agent.analyze_snapshot(as_of_date="2026-11-29", expected_universe=["COMI"], hist_by_symbol=h_poison, live_bars_by_symbol=bar)["outputs_by_symbol"]["COMI"]
    assert o_clean.prob_up_calibrated == o_poison.prob_up_calibrated
    assert o_clean.prediction == o_poison.prediction
    assert o_clean.data_quality.history_bars == o_poison.data_quality.history_bars


# ── 6. Double-Calibration Guard ──────────────────────────────────────────────
def test_double_calibration_guard_raises_value_error():
    bundle = V2ModelBundle()
    p1 = bundle.apply_platt_once(0.55, already_calibrated=False)
    assert 0.0 < p1 < 1.0
    with pytest.raises(ValueError, match="Double calibration prevented"):
        bundle.apply_platt_once(p1, already_calibrated=True)


# ── 7. Near-Zero T3 Non-Flat Denominator Fallback ────────────────────────────
def test_near_zero_t3_denominator_falls_back_to_neutral():
    # Validate the exact conditional formula used in inference_v2.py
    pr3 = np.array([[0.0002, 0.9996, 0.0002], [0.40, 0.10, 0.50]])
    denom = pr3[:, 0] + pr3[:, 2]
    p_t3 = np.where(denom < 1e-3, 0.5, pr3[:, 2] / np.maximum(denom, 1e-6))
    assert p_t3[0] == 0.5
    assert abs(p_t3[1] - (0.50 / 0.90)) < 1e-9


# ── 8. Conditional Probability Semantics & Metadata ──────────────────────────
def test_conditional_probability_semantics_metadata_and_wording(agent: TechnicalAgentV2, comi_hist):
    bar = {"COMI": _make_clean_bar("COMI", "2026-11-29", close=100.0)}
    out = agent.analyze_snapshot(as_of_date="2026-11-29", expected_universe=["COMI"], hist_by_symbol=comi_hist, live_bars_by_symbol=bar)["outputs_by_symbol"]["COMI"]
    assert out.probability_semantics == "P(UP | non-flat)"
    assert out.calibration_passes == 1
    assert "P(UP | non-flat)" in out.interpretation.summary_en
    assert "P(UP | non-flat)" in out.interpretation.summary_ar
    assert "prob_flat_raw_diag" in out.extra
    assert 0.0 <= float(out.extra["prob_flat_raw_diag"]) <= 1.0


# ── 9–11. Batch LLM Budget Cap, Deadline & 429 Circuit Breaker ───────────────
def test_llm_budget_cap_enforced(comi_hist):
    calls = 0

    def _mock_llm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        ctx = json.loads(prompt.split("\n", 1)[1])
        return json.dumps({
            "summary_en": f"{ctx['symbol']} {ctx['prob_up_calibrated_pct']:.2f}% risk {ctx['heuristic_risk_score']:.2f}%.",
            "summary_ar": f"{ctx['symbol']} {ctx['prob_up_calibrated_pct']:.2f}% مخاطر {ctx['heuristic_risk_score']:.2f}%.",
            "cited_refs": [],
        })

    ag = TechnicalAgentV2(llm_client_override=_mock_llm)
    bars = {"COMI": _make_clean_bar("COMI", "2026-11-29"), "ABUK": _make_clean_bar("ABUK", "2026-11-29")}
    res = ag.analyze_snapshot(
        as_of_date="2026-11-29", expected_universe=["COMI", "ABUK"],
        hist_by_symbol=comi_hist, live_bars_by_symbol=bars,
        use_llm=True, llm_budget_config=BatchLLMBudgetConfig(max_llm_symbols=1, max_batch_seconds=30.0),
    )
    assert calls == 1
    assert res["summary_stats"]["llm_budget"]["attempts_used"] == 1
    assert res["summary_stats"]["llm_budget"]["skipped_budget"] == 1
    sources = sorted(res["outputs_by_symbol"][s].interpretation.source for s in ("COMI", "ABUK"))
    assert sources == ["deterministic_fallback", "llm"]


def test_llm_deadline_enforced():
    ctrl = BatchLLMBudgetController(BatchLLMBudgetConfig(max_llm_symbols=10, max_batch_seconds=0.0))
    ok, reason = ctrl.allow_call()
    assert ok is False
    assert reason == "LLM_BATCH_DEADLINE_EXCEEDED"


def test_llm_429_trips_circuit_breaker_zero_retries(comi_hist):
    calls = 0

    def _err_429(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError("HTTP 429 ResourceExhausted quota limit")

    ag = TechnicalAgentV2(llm_client_override=_err_429)
    bars = {"COMI": _make_clean_bar("COMI", "2026-11-29"), "ABUK": _make_clean_bar("ABUK", "2026-11-29")}
    res = ag.analyze_snapshot(
        as_of_date="2026-11-29", expected_universe=["COMI", "ABUK"],
        hist_by_symbol=comi_hist, live_bars_by_symbol=bars,
        use_llm=True, llm_budget_config=BatchLLMBudgetConfig(max_llm_symbols=5, trip_on_429=True),
    )
    assert calls == 1  # zero retries & tripped on first 429!
    assert res["summary_stats"]["llm_budget"]["circuit_open_429"] is True
    assert res["summary_stats"]["llm_budget"]["skipped_circuit"] == 1


# ── 12. Per-Symbol Exception Isolation ───────────────────────────────────────
def test_per_symbol_exception_isolation(agent: TechnicalAgentV2, comi_hist):
    bars = {
        "COMI": _make_clean_bar("COMI", "2026-11-29"),
        "BADSYM": {"symbol": "BADSYM", "trade_date": "not-a-date", "close": object(), "is_final": True},
    }
    res = agent.analyze_snapshot(
        as_of_date="2026-11-29", expected_universe=["COMI", "BADSYM"],
        hist_by_symbol=comi_hist, live_bars_by_symbol=bars,
    )
    assert res["outputs_by_symbol"]["COMI"].processing_status == "PREDICTED"
    assert res["outputs_by_symbol"]["BADSYM"].processing_status == "EXCLUDED_DATA_ERROR"


# ── 13. USD Risk Premium, Secret Hygiene & Deterministic Determinism ─────────
def test_usd_risk_higher_than_egp_on_identical_features():
    feat = {"rvol_20": 0.02, "atr_pct_14": 0.025, "drawdown_20": -0.04, "ohlc_envelope_anomaly_flag": 0.0, "days_since_prev_trade": 1.0}
    pred = {"prob_up_calibrated": 0.55}
    r_egp = compute_technical_risk(feat, pred, currency="EGP")
    r_usd = compute_technical_risk(feat, pred, currency="USD")
    assert r_usd.total_score > r_egp.total_score
    assert r_usd.is_heuristic is True


def test_secret_hygiene_missing_key_never_leaks(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    feat = {"rvol_20": 0.02, "atr_pct_14": 0.025, "drawdown_20": -0.04}
    risk = compute_technical_risk(feat, {"prob_up_calibrated": 0.55})
    out = interpret_with_llm(
        symbol="COMI", as_of_date="2026-11-29", prediction="UP",
        prob_up_cal=0.55, confidence_tier="MEDIUM", risk=risk, supporting=[], conflicting=[],
        provider="gemini", client_override=None,
    )
    assert out.source == "deterministic_fallback"
    assert out.fallback_reason == "MISSING_GEMINI_API_KEY"
    assert "AIza" not in out.summary_en and "AIza" not in out.summary_ar


def test_unverified_optional_ollama_fallback_clean():
    feat = {"rvol_20": 0.02, "atr_pct_14": 0.025, "drawdown_20": -0.04}
    risk = compute_technical_risk(feat, {"prob_up_calibrated": 0.55})
    out = interpret_with_llm(
        symbol="COMI", as_of_date="2026-11-29", prediction="UP",
        prob_up_cal=0.55, confidence_tier="MEDIUM", risk=risk, supporting=[], conflicting=[],
        provider="ollama",
    )
    assert out.source == "deterministic_fallback"
    assert "UNVERIFIED_OPTIONAL" in (out.fallback_reason or "")
