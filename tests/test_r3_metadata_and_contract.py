"""
Stage R3 — Metadata Propagation, Pagination/Feed Completeness Semantics,
Calibration Execution Semantics, and Live-Adapter vs Snapshot Parity Tests.

Note: HTTP adapter tests use `httpx.MockTransport` (explicitly labeled as
mocked-HTTP adapter tests, NOT live external network calls).
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from technical_agent_v2.adapters.live_client_v2 import fetch_daily_snapshot_v2
from technical_agent_v2.adapters.unified_loader import load_csv_history_context
from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
from technical_agent_v221.agent import TechnicalAgentV221
from tests.fixture_paths import get_repo_root

ROOT = get_repo_root()
FRESH_DIR = ROOT / "ml_research" / "live_verification" / "v221_fresh_2026-12-21"


def _make_mock_client(status_payload: dict, daily_rows: list[dict], trade_date: str) -> httpx.Client:
    """Build an httpx.Client backed by MockTransport serving status + paginated daily rows."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/status":
            return httpx.Response(200, json=status_payload)
        if request.url.path == "/api/v1/ohlcv/daily":
            limit = int(request.url.params.get("limit", "500"))
            offset = int(request.url.params.get("offset", "0"))
            page = daily_rows[offset : offset + limit]
            return httpx.Response(
                200,
                json={
                    "trade_date": trade_date,
                    "data": page,
                    "pagination": {
                        "total": len(daily_rows),
                        "limit": limit,
                        "offset": offset,
                        "returned": len(page),
                        "has_more": (offset + len(page)) < len(daily_rows),
                    },
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    return httpx.Client(base_url="http://mock.egx.local", transport=httpx.MockTransport(handler))


def test_fetch_daily_snapshot_v2_preserves_trades_and_source_timestamp_verbatim():
    rows = [
        {
            "symbol": "COMI",
            "trade_date": "2026-12-21",
            "open": None,
            "high": 100.0,
            "low": 98.0,
            "close": 99.5,
            "last_price": 99.5,
            "previous_close": 99.0,
            "volume": 100000,
            "traded_value": 9950000.0,
            "number_of_trades": 412,
            "currency": "EGP",
            "is_final": True,
            "source_timestamp": "2026-12-21T13:02:00Z",
        },
        {
            "symbol": "ZERO",
            "trade_date": "2026-12-21",
            "open": None,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "last_price": 10.0,
            "previous_close": 10.0,
            "volume": 0,
            "traded_value": 0.0,
            "number_of_trades": 0,
            "currency": "EGP",
            "is_final": True,
            "source_timestamp": None,
        },
        {
            "symbol": "MISS",
            "trade_date": "2026-12-21",
            "open": None,
            "high": 12.0,
            "low": 11.0,
            "close": 11.5,
            "last_price": 11.5,
            "previous_close": 11.0,
            "volume": 500,
            "traded_value": 5750.0,
            "number_of_trades": None,
            "currency": "EGP",
            "is_final": False,
        },
    ]
    client = _make_mock_client({"dataset_complete": True}, rows, "2026-12-21")
    snap = fetch_daily_snapshot_v2(base_url="http://mock.egx.local", as_of_date="2026-12-21", client=client)
    assert snap["ok"] is True
    assert snap["feed_complete"] is None
    b = snap["bars_by_symbol"]
    assert b["COMI"]["number_of_trades"] == 412
    assert b["COMI"]["source_timestamp"] == "2026-12-21T13:02:00Z"
    assert b["ZERO"]["number_of_trades"] == 0
    assert b["ZERO"]["source_timestamp"] is None
    assert b["MISS"]["number_of_trades"] is None
    assert b["MISS"]["source_timestamp"] is None


def test_r3_dec21_phase_c_calibration_semantics_and_live_adapter_parity():
    meta = json.loads((FRESH_DIR / "phaseC_snapshot_meta.json").read_text(encoding="utf-8"))
    snap = json.loads((FRESH_DIR / "snapshots" / meta["snapshot_file"]).read_text(encoding="utf-8"))
    expected_universe = snap["universe"]["expected_registry_symbols"]
    as_of = snap["latest_trade_date"]
    captured = snap["captured_at_utc"]

    bars = {}
    for r in snap["latest_rows"]:
        sym = str(r.get("symbol", "")).upper().strip()
        if not sym:
            continue
        bars[sym] = enrich_bar_provenance_v22({
            "symbol": sym,
            "trade_date": str(r.get("trade_date") or "")[:10],
            "open": r.get("open"),
            "open_observed": r.get("open_observed"),
            "high": r.get("high"),
            "low": r.get("low"),
            "close": r.get("close"),
            "last_price": r.get("last_price"),
            "previous_close": r.get("previous_close"),
            "volume": r.get("volume"),
            "traded_value": r.get("traded_value"),
            "number_of_trades": r.get("number_of_trades"),
            "currency": str(r.get("currency") or "UNKNOWN").upper(),
            "is_final": r.get("is_final"),
            "source_timestamp": r.get("source_timestamp"),
            "source": "egx_beta_fastapi",
        })

    hist = load_csv_history_context(max_trade_date=as_of)
    agent = TechnicalAgentV221(llm_client_override=None)

    res_snap = agent.analyze_snapshot(
        as_of_date=as_of,
        expected_universe=expected_universe,
        hist_by_symbol=hist,
        live_bars_by_symbol=bars,
        status_meta=snap["status"],
        captured_at_utc=captured,
        evaluation_datetime_utc=captured,
        use_llm=False,
        llm_provider="deterministic",
    )

    mock_client = _make_mock_client(snap["status"], snap["latest_rows"], as_of)
    res_live = agent.analyze_live_api(
        as_of_date=as_of,
        expected_universe=expected_universe,
        base_url="http://mock.egx.local",
        client=mock_client,
        use_llm=False,
        evaluation_datetime_utc=captured,
        captured_at_utc=captured,
    )

    outs_snap = res_snap["outputs_by_symbol"]
    outs_live = res_live["outputs_by_symbol"]
    assert set(outs_snap.keys()) == set(outs_live.keys()) == set(expected_universe)
    assert len(outs_snap) == 235

    pred_count = 0
    excl_count = 0
    seen_statuses = set()
    ira_keys = {
        "symbol", "as_of_date", "processing_status", "exclusion_reason",
        "prediction_eligibility", "production_decision_eligible",
        "prediction", "prob_raw", "prob_up_calibrated", "prob_down_calibrated",
        "confidence_tier", "abstain_recommended", "cross_sectional_rank",
        "cross_sectional_cohort_size", "risk", "finality_provenance",
        "price_provenance", "feed_completeness", "data_quality", "interpretation",
        "calibration_passes",
    }

    for sym in sorted(expected_universe):
        osn = outs_snap[sym]
        olv = outs_live[sym]
        seen_statuses.add(osn.processing_status)
        assert ira_keys.issubset(osn.model_dump().keys())
        assert ira_keys.issubset(olv.model_dump().keys())

        # Preserved raw metadata parity (0 diffs!)
        assert osn.price_provenance.raw_number_of_trades == olv.price_provenance.raw_number_of_trades
        assert osn.price_provenance.raw_source_timestamp == olv.price_provenance.raw_source_timestamp

        # Path-specific pagination_complete semantics; feed_complete remains None on BOTH paths
        assert osn.feed_completeness.pagination_complete is None
        assert olv.feed_completeness.pagination_complete is True
        assert osn.feed_completeness.feed_complete is None
        assert olv.feed_completeness.feed_complete is None

        # Exact status, eligibility & calibration execution semantics
        assert osn.processing_status == olv.processing_status
        assert osn.production_decision_eligible is False
        assert olv.production_decision_eligible is False
        if osn.processing_status == "PREDICTED":
            pred_count += 1
            assert osn.calibration_passes == 1
            assert olv.calibration_passes == 1
            assert osn.prediction_eligibility == "PROVISIONAL_DEV_ONLY"
            assert osn.prob_up_calibrated == olv.prob_up_calibrated
            assert osn.prob_down_calibrated == olv.prob_down_calibrated
            assert osn.cross_sectional_rank == olv.cross_sectional_rank
            assert osn.risk.total_score == olv.risk.total_score
        else:
            excl_count += 1
            assert osn.calibration_passes == 0
            assert olv.calibration_passes == 0
            assert osn.prediction is None
            assert osn.prob_raw is None
            assert osn.prob_up_calibrated is None
            assert osn.prob_down_calibrated is None
            assert osn.cross_sectional_rank is None
            assert osn.risk is None
            assert (osn.exclusion_reason or "").strip() != ""

    assert pred_count == 92
    assert excl_count == 143
    assert {
        "PREDICTED",
        "EXCLUDED_INSUFFICIENT_HISTORY",
        "EXCLUDED_DATA_ERROR",
        "EXCLUDED_SUSPECT_STALE_CLOSE",
        "EXCLUDED_UNKNOWN_SYMBOL",
        "EXCLUDED_RIGHTS_OR_NON_EQUITY",
        "EXCLUDED_STALE",
    }.issubset(seen_statuses)
