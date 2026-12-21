"""
Gate 3D.2 Local Implementation-Level Test Suite (32 Required Scenarios).
Strictly offline (zero network requests, zero Docker, zero LLM API calls, zero DB writes).
Synthetic verified-finality fixtures are explicitly labeled synthetic!
"""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from technical_agent_v22.adapters.live_client_v22 import build_feed_completeness_meta, enrich_bar_provenance_v22
from technical_agent_v22.agent import TechnicalAgentV22
from technical_agent_v22.llm.grounding_v22 import validate_interpretation_grounding_v22
from technical_agent_v22.llm.interpreter_v22 import build_deterministic_interpretation_v22, interpret_with_mocked_llm_v22
from technical_agent_v22.prospective import build_prospective_review_record
from technical_agent_v22.provenance import classify_finality_provenance, classify_price_provenance
from technical_agent_v22.schemas import FinalityProvenanceMetadataV22, PriceProvenanceMetadataV22, TechnicalAgentV22Output
from technical_agent_v22.tools.risk_v22 import compute_technical_risk_v22

ROOT = Path(__file__).resolve().parents[2]
SNAP_DIR = ROOT / "ml_research" / "live_verification" / "snapshots"


def _base_bar(**kw):
    b = {
        "symbol": "TEST", "trade_date": "2026-12-20", "source": "egx_beta_fastapi",
        "open": None, "high": 11.0, "low": 9.5, "close": 10.5, "last_price": 10.5,
        "previous_close": 10.0, "volume": 10000, "traded_value": 105000.0,
        "number_of_trades": 50, "currency": "EGP", "is_final": True,
        "source_timestamp": "2026-12-20T13:09:00Z",
    }
    b.update(kw)
    return b


def _base_feat():
    return {
        "rvol_20": 0.02, "atr_pct_14": 0.03, "zero_vol_share_20": 0.0, "days_since_prev_trade": 1.0,
        "drawdown_20": -0.05, "downside_semivol_20": 0.01, "ret_5": 0.01,
        "sma10_sma20_diff": 0.01, "sma20_sma50_diff": 0.02, "macd_hist_norm": 0.005,
        "adx_14": 25.0, "rsi_14": 50.0, "ohlc_envelope_anomaly_flag": 0.0, "open_missing_flag": 1.0,
    }


def test_01_source_field_lineage():
    pp = classify_price_provenance(_base_bar())
    assert pp["raw_close"] == 10.5 and pp["raw_last_price"] == 10.5 and pp["raw_previous_close"] == 10.0
    assert pp["raw_source_timestamp"] == "2026-12-20T13:09:00Z" and pp["raw_number_of_trades"] == 50


def test_02_original_price_preservation():
    b = _base_bar(close=10.2, last_price=10.6, open=None)
    pp = classify_price_provenance(b)
    assert pp["raw_close"] == 10.2 and pp["raw_last_price"] == 10.6 and pp["raw_open"] is None
    assert b["close"] == 10.2  # never mutated


def test_03_unchanged_price_not_flagged_stale():
    pp = classify_price_provenance(_base_bar(close=10.0, last_price=10.0, previous_close=10.0, low=9.8, high=10.2))
    assert pp["price_quality_state"] == "LEGIT_UNCHANGED_PRICE"
    assert not pp["suspect_stale_close"] and not pp["excluded_from_eligibility"]


def test_04_suspect_stale_close_flagged_and_excluded():
    pp = classify_price_provenance(_base_bar(close=10.0, previous_close=10.0, last_price=10.8, low=9.9, high=10.9, volume=500))
    assert pp["price_quality_state"] == "SUSPECT_STALE_CLOSE"
    assert pp["suspect_stale_close"] and pp["excluded_from_eligibility"]


def test_05_invalid_ohlc_envelope_rejected():
    pp = classify_price_provenance(_base_bar(close=9.0, previous_close=9.0, last_price=10.5, low=10.0, high=11.0))
    assert pp["price_quality_state"] == "CONFIRMED_OHLC_ENVELOPE_VIOLATION"
    assert pp["excluded_from_eligibility"]


def test_06_missing_and_invalid_numeric_fields():
    pp = classify_price_provenance(_base_bar(close=None))
    assert pp["price_quality_state"] == "MISSING_OR_INVALID_FIELDS" and pp["excluded_from_eligibility"]
    pp2 = classify_price_provenance(_base_bar(volume=-5))
    assert pp2["price_quality_state"] == "MISSING_OR_INVALID_FIELDS" and pp2["excluded_from_eligibility"]


def test_07_explicit_non_final_always_rejected_even_post_close():
    fin = classify_finality_provenance(_base_bar(is_final=False), "2026-12-20", "2026-12-20T15:00:00Z")
    assert fin["finality_state"] == "NON_FINAL" and fin["eligibility_tier"] == "EXCLUDED"


def test_08_repository_temporal_finality_never_mislabeled():
    fin = classify_finality_provenance(_base_bar(is_final=True), "2026-12-20", "2026-12-20T13:25:18Z")
    assert fin["finality_source"] == "REPO_TEMPORAL_RULE"
    assert fin["eligibility_tier"] == "PROVISIONAL_DEV_ONLY"
    assert fin["official_finality_verified"] is False
    assert fin["production_decision_eligible"] is False


def test_09_unknown_finality_excluded():
    fin = classify_finality_provenance(_base_bar(is_final=None), "2026-12-20", "2026-12-20T13:25:18Z")
    assert fin["finality_state"] == "UNKNOWN" and fin["eligibility_tier"] == "EXCLUDED"
    fin2 = classify_finality_provenance(_base_bar(source="mystery_feed", is_final=True), "2026-12-20", "2026-12-20T13:25:18Z")
    assert fin2["finality_source"] == "UNKNOWN" and fin2["eligibility_tier"] == "EXCLUDED"


def test_10_synthetic_exchange_verified_finality():
    syn = _base_bar(finality_source="EXCHANGE_VERIFIED", exchange_finality_evidence="SYNTHETIC_TEST_ONLY")
    fin = classify_finality_provenance(syn, "2026-12-20", "2026-12-20T13:25:18Z")
    assert fin["finality_source"] == "EXCHANGE_VERIFIED" and fin["official_finality_verified"] is True
    assert fin["eligibility_tier"] == "EXCHANGE_VERIFIED_ELIGIBLE"


def test_11_conflicting_finality_observations_detected():
    prior = [{"is_final": True, "source_timestamp": "2026-12-20T12:40:00Z"}]
    newer = _base_bar(is_final=False, source_timestamp="2026-12-20T12:50:00Z")
    fin = classify_finality_provenance(newer, "2026-12-20", "2026-12-20T13:25:18Z", prior_observations=prior)
    assert fin["conflicting_finality_observed"] is True and fin["eligibility_tier"] == "EXCLUDED"


def test_12_monotonic_legacy_finality_reverse_order():
    prior = [{"is_final": False, "source_timestamp": "2026-12-20T13:05:00Z"}]
    older = _base_bar(is_final=True, source_timestamp="2026-12-20T12:50:00Z")
    fin = classify_finality_provenance(older, "2026-12-20", "2026-12-20T13:25:18Z", prior_observations=prior)
    assert fin["conflicting_finality_observed"] is True and fin["eligibility_tier"] == "EXCLUDED"


def test_13_session_date_mismatch_rejected():
    fin = classify_finality_provenance(_base_bar(trade_date="2026-12-17"), "2026-12-20", "2026-12-20T13:25:18Z")
    assert fin["freshness_state"] == "STALE_OR_MISMATCHED" and fin["eligibility_tier"] == "EXCLUDED"


def test_14_stale_source_timestamp_missing_bar():
    fin = classify_finality_provenance(None, "2026-12-20", "2026-12-20T13:25:18Z")
    assert fin["freshness_state"] == "MISSING_SESSION" and fin["eligibility_tier"] == "EXCLUDED"


def test_15_active_session_rejection():
    fin = classify_finality_provenance(_base_bar(is_final=True), "2026-12-20", "2026-12-20T10:00:00Z")
    assert fin["temporal_status"] == "ACTIVE_SESSION_PRE_CLOSE" and fin["eligibility_tier"] == "EXCLUDED"


def test_16_closing_buffer_safety():
    fin = classify_finality_provenance(_base_bar(is_final=True), "2026-12-20", "2026-12-20T12:35:00Z")
    assert fin["temporal_status"] == "CLOSING_FINALIZATION_BUFFER" and fin["eligibility_tier"] == "EXCLUDED"


def test_17_post_close_provisional_eligibility():
    fin = classify_finality_provenance(_base_bar(is_final=True), "2026-12-20", "2026-12-20T13:25:18Z")
    assert fin["temporal_status"] == "POST_CLOSE_FINALIZED_WINDOW"
    assert fin["eligibility_tier"] == "PROVISIONAL_DEV_ONLY"


def test_18_missing_registry_symbols_preserved():
    fc = build_feed_completeness_meta(expected_universe=["A", "B", "C"], bars_by_symbol={"A": _base_bar(symbol="A")})
    assert fc.expected_registry_count == 3 and fc.returned_unique_count == 1
    assert fc.missing_symbols == ["B", "C"]


def test_19_feed_completeness_never_inferred_from_dataset_complete():
    fc = build_feed_completeness_meta(
        expected_universe=["A"], bars_by_symbol={"A": _base_bar(symbol="A")},
        status_meta={"dataset_complete": True, "latest_source_timestamp": "2026-12-20T13:09:00Z"},
        captured_at_utc="2026-12-20T13:25:18Z",
    )
    assert fc.api_dataset_complete is True and fc.feed_complete is None and fc.source_delay_minutes == 16.3


def test_20_risk_penalty_applied_exactly_once():
    r_ex = compute_technical_risk_v22(_base_feat(), p_cal=0.55, currency="EGP", median_traded_value_20d=3e7, finality_state="FINAL", finality_source="EXCHANGE_VERIFIED")
    r_tp = compute_technical_risk_v22(_base_feat(), p_cal=0.55, currency="EGP", median_traded_value_20d=3e7, finality_state="FINAL", finality_source="REPO_TEMPORAL_RULE")
    r_un = compute_technical_risk_v22(_base_feat(), p_cal=0.55, currency="EGP", median_traded_value_20d=3e7, finality_state="UNKNOWN", finality_source="UNKNOWN")
    assert r_tp.finality_penalty_applied == 10.0 and r_un.finality_penalty_applied == 10.0 and r_ex.finality_penalty_applied == 0.0
    assert abs((r_tp.total_score - r_ex.total_score) - 1.0) <= 0.01
    assert r_tp.total_score == r_un.total_score


def test_21_risk_clipping_and_decimal_rounding():
    f = _base_feat(); f["ohlc_envelope_anomaly_flag"] = 1.0; f["open_missing_flag"] = 1.0
    r = compute_technical_risk_v22(f, p_cal=0.5, currency="UNKNOWN", median_traded_value_20d=None, is_stale=True, finality_state="NON_FINAL", finality_source="REPO_TEMPORAL_RULE", holiday_source="unverified", settlement_limitation=True)
    dq = next(d for d in r.dimensions if d.name == "data_quality_risk")
    assert dq.raw_score == 100.0 and r.is_probability_of_loss is False
    tot_d = sum(Decimal(str(d.weighted_contribution)) for d in r.dimensions)
    assert abs(float(tot_d) - r.total_score) <= 0.01


def test_22_risk_category_boundaries():
    from technical_agent_v21.tools.risk_v21 import risk_category_v1_compat
    assert risk_category_v1_compat(29.99) == "LOW" and risk_category_v1_compat(30.0) == "MEDIUM"
    assert risk_category_v1_compat(54.99) == "MEDIUM" and risk_category_v1_compat(55.0) == "HIGH"
    assert risk_category_v1_compat(74.99) == "HIGH" and risk_category_v1_compat(75.0) == "CRITICAL"


def test_23_prediction_timestamp_ordering_enforced():
    out_d = {"processing_status": "PREDICTED", "prediction_eligibility": "PROVISIONAL_DEV_ONLY", "production_decision_eligible": False}
    rec = build_prospective_review_record(
        record_mode="LIVE_PROSPECTIVE", symbol="COMI", as_of_session="2026-12-20",
        source_observation_utc="2026-12-20T13:09:00Z", snapshot_captured_at_utc="2026-12-20T13:25:18Z",
        evaluation_as_of_utc="2026-12-20T13:25:18Z", inference_started_at_utc="2026-12-20T13:25:50Z",
        inference_completed_at_utc="2026-12-20T13:26:00Z", prediction_frozen_at_utc="2026-12-20T13:26:02Z",
        snapshot_sha256="abc", model_version="v2.0", model_artifact_hashes={}, output_dict=out_d,
    )
    assert rec["timestamps_utc"]["prediction_frozen_at_utc"] > rec["timestamps_utc"]["snapshot_captured_at_utc"]
    with pytest.raises(ValueError):
        build_prospective_review_record(
            record_mode="LIVE_PROSPECTIVE", symbol="COMI", as_of_session="2026-12-20",
            source_observation_utc="2026-12-20T13:09:00Z", snapshot_captured_at_utc="2026-12-20T13:25:18Z",
            evaluation_as_of_utc="2026-12-20T13:25:18Z", inference_started_at_utc="2026-12-20T13:25:50Z",
            inference_completed_at_utc="2026-12-20T13:26:00Z", prediction_frozen_at_utc="2026-12-20T13:25:18Z",
            snapshot_sha256="abc", model_version="v2.0", model_artifact_hashes={}, output_dict=out_d,
        )


def test_24_replay_vs_prospective_distinction():
    out_d = {"processing_status": "PREDICTED"}
    r = build_prospective_review_record(
        record_mode="HISTORICAL_REPLAY_REVIEW_ONLY", symbol="COMI", as_of_session="2026-12-20",
        source_observation_utc="2026-12-20T13:09:00Z", snapshot_captured_at_utc="2026-12-20T13:25:18Z",
        evaluation_as_of_utc="2026-12-20T13:25:18Z", inference_started_at_utc="2026-12-20T17:15:00Z",
        inference_completed_at_utc="2026-12-20T17:15:10Z", prediction_frozen_at_utc=None,
        snapshot_sha256="abc", model_version="v2.0", model_artifact_hashes={}, output_dict=out_d,
    )
    assert r["is_prospective_eligible_mode"] is False and r["is_official_prospective_prediction"] is False
    assert r["timestamps_utc"]["prediction_frozen_at_utc"] is None


def test_25_schema_compatibility():
    o = TechnicalAgentV22Output(symbol="COMI", as_of_date="2026-12-20", processing_status="EXCLUDED_SUSPECT_STALE_CLOSE")
    assert o.agent_version == "v2.2" and o.prob_flat_is_calibrated is False and o.production_decision_eligible is False


def test_26_27_cross_sectional_exclusion_before_features():
    agent = TechnicalAgentV22()
    # One suspect bar, zero history -> excluded BEFORE feature aggregation
    bars = {"NAHO": _base_bar(symbol="NAHO", close=10.0, previous_close=10.0, last_price=10.5, low=9.9, high=10.6, volume=100)}
    res = agent.analyze_snapshot(
        as_of_date="2026-12-20", expected_universe=["NAHO"], hist_by_symbol={}, live_bars_by_symbol=bars,
        evaluation_datetime_utc="2026-12-20T13:25:18Z",
    )
    assert res["eligible_symbols"] == []
    assert res["outputs_by_symbol"]["NAHO"].processing_status == "EXCLUDED_SUSPECT_STALE_CLOSE"
    assert any("EXCLUDED_INSUFFICIENT_HISTORY" in s for s in res["outputs_by_symbol"]["NAHO"].secondary_exclusion_reasons)


def test_28_currency_specific_cohort_consistency():
    fc = build_feed_completeness_meta(expected_universe=["A", "B"], bars_by_symbol={"A": _base_bar(symbol="A", currency="EGP"), "B": _base_bar(symbol="B", currency="USD")})
    assert fc.currency_counts == {"EGP": 1, "USD": 1}


def test_29_explanation_grounding_blocks_false_verified_claim():
    r = compute_technical_risk_v22(_base_feat(), p_cal=0.55, currency="EGP", median_traded_value_20d=3e7, finality_state="FINAL", finality_source="REPO_TEMPORAL_RULE")
    pp = PriceProvenanceMetadataV22(**classify_price_provenance(_base_bar()))
    fp = FinalityProvenanceMetadataV22(**classify_finality_provenance(_base_bar(), "2026-12-20", "2026-12-20T13:25:18Z"))
    det = build_deterministic_interpretation_v22("COMI", "2026-12-20", "UP", 0.55, "MEDIUM", r, [], [], price_prov=pp, finality_prov=fp)
    assert "REPO_TEMPORAL_RULE" in det.summary_en and "NOT verified" in det.summary_en
    ok, errs = validate_interpretation_grounding_v22(
        "This has exchange-verified finality.", "ملخص عربي", [], 0.55, r, [], [], finality_source="REPO_TEMPORAL_RULE"
    )
    assert not ok and any("FALSE_EXCHANGE_VERIFIED_CLAIM" in e for e in errs)
    mocked = interpret_with_mocked_llm_v22(
        symbol="COMI", as_of_date="2026-12-20", prediction="UP", prob_up_cal=0.55, confidence_tier="MEDIUM",
        risk=r, supporting=[], conflicting=[], price_prov=pp, finality_prov=fp,
        client_override=lambda _p: json.dumps({"summary_en": "Exchange-verified finality 55.00%.", "summary_ar": "نهائي رسمي مؤكد من البورصة", "cited_refs": []}),
    )
    assert mocked.source == "deterministic_fallback" and mocked.fallback_reason == "GROUNDING_VALIDATION_FAILED"


def test_30_per_symbol_failure_isolation():
    agent = TechnicalAgentV22()
    bars = {"BAD": {"symbol": "BAD", "trade_date": "2026-12-20", "source": "egx_beta_fastapi", "close": "not_a_num", "is_final": True}}
    res = agent.analyze_snapshot(
        as_of_date="2026-12-20", expected_universe=["BAD", "MISS"], hist_by_symbol={}, live_bars_by_symbol=bars,
        evaluation_datetime_utc="2026-12-20T13:25:18Z",
    )
    assert res["outputs_by_symbol"]["BAD"].processing_status == "EXCLUDED_DATA_ERROR"
    assert res["outputs_by_symbol"]["MISS"].processing_status == "EXCLUDED_UNKNOWN_SYMBOL"


def test_31_frozen_manifest_intact():
    import os
    from tests.revision_integrity import (
        get_hardened_container_unmounted_allowlist,
        verify_revision_aware_integrity,
    )

    hist_p = ROOT / "ml_research" / "v1_optimization" / "manifests" / "approved_current_state_manifest.json"
    ledger_p = ROOT / "ml_research" / "live_verification" / "manifests" / "authorized_revision_ledger.json"
    allow_unmounted = (
        get_hardened_container_unmounted_allowlist(hist_p)
        if os.environ.get("EGX_MINIMAL_CONTAINER_MOUNTS") == "1"
        else None
    )
    res = verify_revision_aware_integrity(
        ROOT,
        hist_p,
        ledger_p,
        allowed_unmounted_paths=allow_unmounted,
    )
    assert res["ok"] is True
    assert res["total_historical_entries"] == 361


def test_32_enrich_bar_no_mutation_and_no_network():
    orig = _base_bar()
    enr = enrich_bar_provenance_v22(orig)
    assert "finality_source" not in orig and enr["finality_source"] == "REPO_TEMPORAL_RULE"
    agent = TechnicalAgentV22()
    assert agent.analyze_snapshot(as_of_date="2026-12-20", expected_universe=[], hist_by_symbol={}, live_bars_by_symbol={}, engine_mode="v21_rollback")["engine_mode"] == "v21_rollback"
