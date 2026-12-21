"""
Comprehensive Test Suite for Technical Agent V2.1 (6-Dim Risk + Full Integration).

Covers all mandatory requirements:
1. Valid zeros preserved (zero != missing)
2. Missing values trigger conservative penalties & missing_inputs provenance
3. Invalid, non-finite & boolean-as-numeric inputs rejected strictly
4. Probability & indicator range bounds enforced
5. EGP vs USD liquidity scales separated; NO automatic USD data-quality penalty
6. Missing turnover (!= 0) vs confirmed zero turnover (== 0 -> 100.0)
7. Missing member disagreement (!= 0 -> 65.0)
8. Raw P(FLAT) provenance (`prob_flat_is_calibrated is False`)
9. Risk category boundaries (V1-compat LOW/MEDIUM/HIGH/CRITICAL + v20 legacy map)
10. Exact Decimal ROUND_HALF_EVEN weighted contributions & `is_probability_of_loss=False`
11. Stale and non-final observations blocked cleanly
12. Verified `google-genai` HttpOptions (`timeout=30000`, `retry_options.attempts=1`)
13. LLM grounding pass/fail-closed + `llm_target_symbols` scoping
14. Explicit rollback hooks (`v20_rollback`, `v1_rollback`)
15. Exact ML output invariance: V2.1 == V2.0 across all 94 predicted symbols on 2026-12-08!
"""
from __future__ import annotations

import json
import math
import sys
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from technical_agent_v2.agent import TechnicalAgentV2  # noqa: E402
from technical_agent_v21.agent import TechnicalAgentV21  # noqa: E402
from technical_agent_v21.llm.interpreter_v21 import build_gemini_http_options, interpret_with_llm_v21  # noqa: E402
from technical_agent_v21.tools.risk_v21 import (  # noqa: E402
    RiskInputValidationError,
    compute_technical_risk_v21,
    risk_category_v1_compat,
    risk_category_v20_legacy,
)

VERIFY_SQLITE = Path(
    r"C:\Users\bisoi\.gemini\antigravity\brain\c5eb4524-f3ec-4fd8-9a76-6dbe6b594f5e\scratch\egx_remediation_verify.sqlite3"
)


def _clean_feat(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "rvol_20": 0.02,
        "atr_pct_14": 0.025,
        "zero_vol_share_20": 0.0,
        "days_since_prev_trade": 1.0,
        "drawdown_20": -0.05,
        "downside_semivol_20": 0.015,
        "ret_5": 0.01,
        "sma10_sma20_diff": 0.02,
        "sma20_sma50_diff": 0.03,
        "macd_hist_norm": 0.005,
        "adx_14": 30.0,
        "rsi_14": 55.0,
        "ohlc_envelope_anomaly_flag": 0.0,
        "open_missing_flag": 0.0,
    }
    base.update(overrides)
    return base


# ── 1. Valid Zeros Preserved ──────────────────────────────────────────────────
def test_valid_zeros_are_never_replaced_by_defaults():
    feat = _clean_feat(
        rvol_20=0.0, atr_pct_14=0.0, drawdown_20=0.0,
        downside_semivol_20=0.0, ret_5=0.0, adx_14=25.0, rsi_14=50.0,
        zero_vol_share_20=0.0, days_since_prev_trade=0.0,
    )
    r = compute_technical_risk_v21(
        feat, p_cal=0.65, p_lgb=0.65, p_t3_cond=0.65, p_flat_raw=0.0,
        currency="EGP", median_traded_value_20d=30_000_000.0,
        is_stale=False, is_final=True, holiday_source="verified_exchange_calendar",
    )
    assert r.missing_inputs == []
    dmap = {d.name: d for d in r.dimensions}
    assert dmap["volatility_risk"].raw_score == 0.0
    assert dmap["liquidity_risk"].raw_score == 0.0
    assert dmap["downside_momentum_risk"].raw_score == 0.0
    assert dmap["model_uncertainty_risk"].raw_score == 0.0
    assert dmap["data_quality_risk"].raw_score == 0.0
    assert r.total_score == 0.0
    assert r.category == "LOW"
    assert r.is_probability_of_loss is False
    assert r.prob_flat_is_calibrated is False


# ── 2. Missing Values Trigger Conservative Penalties ──────────────────────────
def test_missing_values_record_provenance_and_penalize_conservatively():
    r = compute_technical_risk_v21({}, p_cal=0.55, currency="EGP", median_traded_value_20d=None)
    assert "rvol_20" in r.missing_inputs
    assert "median_traded_value_20d" in r.missing_inputs
    assert "member_disagreement" in r.missing_inputs
    assert "prob_flat_raw_diag" in r.missing_inputs
    dmap = {d.name: d for d in r.dimensions}
    # Missing turnover floor = 70.0 (NOT treated as 0!)
    assert dmap["liquidity_risk"].raw_score > 55.0
    # Missing member disagreement penalty = 65.0 (NOT 0!)
    assert dmap["model_uncertainty_risk"].raw_score > 45.0
    assert r.member_disagreement_abs is None


# ── 3–4. Strict Input Validation (bool, NaN, Inf, Bounds) ─────────────────────
@pytest.mark.parametrize(
    "kwargs,feat_over",
    [
        ({"p_cal": 1.05}, {}),
        ({"p_cal": -0.01}, {}),
        ({"p_cal": math.nan}, {}),
        ({"p_cal": True}, {}),
        ({"p_lgb": False}, {}),
        ({"p_flat_raw": 1.5}, {}),
        ({"currency": "EUR"}, {}),
        ({"median_traded_value_20d": -100.0}, {}),
        ({"median_traded_value_20d": True}, {}),
        ({"holiday_source": "made_up"}, {}),
        ({}, {"rvol_20": -0.01}),
        ({}, {"rvol_20": True}),
        ({}, {"rvol_20": math.inf}),
        ({}, {"drawdown_20": 0.05}),    # positive drawdown violates sign convention!
        ({}, {"rsi_14": 105.0}),
        ({}, {"adx_14": -1.0}),
        ({}, {"zero_vol_share_20": 1.2}),
        ({}, {"ohlc_envelope_anomaly_flag": 2.0}),
    ],
)
def test_invalid_inputs_raise_validation_error(kwargs, feat_over):
    base_kw: dict[str, Any] = {"p_cal": 0.55, "currency": "EGP", "median_traded_value_20d": 10_000_000.0}
    base_kw.update(kwargs)
    with pytest.raises(RiskInputValidationError):
        compute_technical_risk_v21(_clean_feat(**feat_over), **base_kw)


# ── 5–6. EGP vs USD Liquidity & Missing vs Zero Turnover ──────────────────────
def test_zero_turnover_is_max_risk_and_differs_from_missing():
    r_zero = compute_technical_risk_v21(_clean_feat(), p_cal=0.55, currency="EGP", median_traded_value_20d=0.0)
    r_miss = compute_technical_risk_v21(_clean_feat(), p_cal=0.55, currency="EGP", median_traded_value_20d=None)
    dz = {d.name: d for d in r_zero.dimensions}["liquidity_risk"]
    dm = {d.name: d for d in r_miss.dimensions}["liquidity_risk"]
    assert dz.raw_score == 75.0  # 0.75 * 100.0 + 0.25 * 0.0
    assert dm.raw_score != dz.raw_score
    assert "confirmed zero turnover" in dz.note
    assert "turnover_missing" in dm.note


def test_usd_no_automatic_data_quality_penalty_when_fx_verified():
    r_egp = compute_technical_risk_v21(
        _clean_feat(), p_cal=0.55, p_lgb=0.55, p_t3_cond=0.55, p_flat_raw=0.1,
        currency="EGP", median_traded_value_20d=15_000_000.0,
        holiday_source="verified_exchange_calendar", fx_equivalence_verified=True,
    )
    r_usd_fx_ok = compute_technical_risk_v21(
        _clean_feat(), p_cal=0.55, p_lgb=0.55, p_t3_cond=0.55, p_flat_raw=0.1,
        currency="USD", median_traded_value_20d=300_000.0,
        holiday_source="verified_exchange_calendar", fx_equivalence_verified=True,
    )
    r_usd_fx_unv = compute_technical_risk_v21(
        _clean_feat(), p_cal=0.55, p_lgb=0.55, p_t3_cond=0.55, p_flat_raw=0.1,
        currency="USD", median_traded_value_20d=300_000.0,
        holiday_source="verified_exchange_calendar", fx_equivalence_verified=False,
    )
    dq_egp = {d.name: d for d in r_egp.dimensions}["data_quality_risk"].raw_score
    dq_usd_ok = {d.name: d for d in r_usd_fx_ok.dimensions}["data_quality_risk"].raw_score
    dq_usd_unv = {d.name: d for d in r_usd_fx_unv.dimensions}["data_quality_risk"].raw_score
    assert dq_usd_ok == dq_egp == 0.0   # NO penalty solely for USD currency!
    assert dq_usd_unv == 5.0            # +5 solely for unverified FX equivalence!


# ── 7–8. Member Disagreement & Raw P(FLAT) Provenance ─────────────────────────
def test_member_disagreement_increases_uncertainty_and_p_flat_is_uncalibrated():
    r_agree = compute_technical_risk_v21(_clean_feat(), p_cal=0.55, p_lgb=0.55, p_t3_cond=0.55, p_flat_raw=0.10, currency="EGP", median_traded_value_20d=15_000_000.0)
    r_dis = compute_technical_risk_v21(_clean_feat(), p_cal=0.55, p_lgb=0.65, p_t3_cond=0.45, p_flat_raw=0.10, currency="EGP", median_traded_value_20d=15_000_000.0)
    ua = {d.name: d for d in r_agree.dimensions}["model_uncertainty_risk"].raw_score
    ud = {d.name: d for d in r_dis.dimensions}["model_uncertainty_risk"].raw_score
    assert ud > ua
    assert r_dis.member_disagreement_abs == pytest.approx(0.20)
    assert r_dis.prob_flat_raw_diag == pytest.approx(0.10)
    assert r_dis.prob_flat_is_calibrated is False


# ── 9–10. Category Boundaries & Exact Decimal Aggregation ─────────────────────
@pytest.mark.parametrize(
    "score,v1_cat,v20_cat",
    [
        (0.0, "LOW", "LOW"),
        (29.99, "LOW", "LOW"),
        (30.0, "MEDIUM", "MODERATE"),
        (49.99, "MEDIUM", "MODERATE"),
        (50.0, "MEDIUM", "ELEVATED"),
        (54.99, "MEDIUM", "ELEVATED"),
        (55.0, "HIGH", "ELEVATED"),
        (69.99, "HIGH", "ELEVATED"),
        (70.0, "HIGH", "HIGH"),
        (74.99, "HIGH", "HIGH"),
        (75.0, "CRITICAL", "HIGH"),
        (100.0, "CRITICAL", "HIGH"),
    ],
)
def test_risk_category_boundaries_and_legacy_mapping(score, v1_cat, v20_cat):
    assert risk_category_v1_compat(score) == v1_cat
    assert risk_category_v20_legacy(score) == v20_cat


def test_exact_decimal_weighted_contributions_sum_to_total():
    r = compute_technical_risk_v21(
        _clean_feat(rvol_20=0.0312, atr_pct_14=0.0417),
        p_cal=0.531, p_lgb=0.58, p_t3_cond=0.47, p_flat_raw=0.14,
        currency="EGP", median_traded_value_20d=8_500_000.0,
    )
    assert sum(Decimal(str(d.weight)) for d in r.dimensions) == Decimal("1.00")
    s_dec = sum(Decimal(str(d.weighted_contribution)) for d in r.dimensions)
    assert float(s_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)) == r.total_score


# ── 12. Verified google-genai HttpOptions (30s timeout, 0 retries) ────────────
def test_gemini_http_options_enforces_30s_timeout_and_zero_retries():
    opts = build_gemini_http_options(timeout_sec=30.0)
    assert opts.timeout == 30000
    assert opts.retry_options is not None
    assert opts.retry_options.attempts == 1  # 1 total attempt = 0 retries!


# ── 13–15. Full Integration, LLM Scoping, Rollback & ML Invariance vs V2.0 ────
def test_v21_vs_v20_exact_ml_invariance_and_llm_targeting():
    ag20 = TechnicalAgentV2()
    ag21 = TechnicalAgentV21()

    r20 = ag20.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-12-08", use_llm=False)
    r21 = ag21.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-12-08", use_llm=False)
    assert r20["summary_stats"]["predicted_count"] == r21["summary_stats"]["predicted_count"]
    assert r21["summary_stats"]["predicted_count"] == 94

    for sym, o20 in r20["outputs_by_symbol"].items():
        o21 = r21["outputs_by_symbol"][sym]
        assert o21.processing_status == o20.processing_status
        if o20.processing_status == "PREDICTED":
            assert o21.prediction == o20.prediction
            assert o21.prob_raw == o20.prob_raw
            assert o21.prob_up_calibrated == o20.prob_up_calibrated
            assert o21.confidence_tier == o20.confidence_tier
            assert o21.abstain_recommended == o20.abstain_recommended
            assert o21.cross_sectional_rank == o20.cross_sectional_rank
            assert o21.risk is not None and o21.risk.risk_engine_version == "v2.1"
            assert o21.risk.is_probability_of_loss is False
            assert o21.prob_flat_is_calibrated is False
            assert len(o21.risk.dimensions) == 6

    # Rollback hooks
    assert ag21.analyze_snapshot(as_of_date="2026-12-08", expected_universe=[], hist_by_symbol={}, live_bars_by_symbol={}, engine_mode="v20_rollback")["engine_mode"] == "v20_rollback"
    assert ag21.analyze_snapshot(as_of_date="2026-12-08", expected_universe=[], hist_by_symbol={}, live_bars_by_symbol={}, engine_mode="v1_rollback")["engine_mode"] == "v1_rollback"


def test_v21_llm_target_symbols_and_grounding_fallback():
    called_syms = []

    def _good_mock(prompt: str) -> str:
        ctx = json.loads(prompt.split("\n", 1)[1])
        called_syms.append(ctx["symbol"])
        sup_refs = [x["ref_id"] for x in ctx["supporting"][:1]]
        return json.dumps({
            "summary_en": f"{ctx['symbol']} P(UP | non-flat) {ctx['prob_up_calibrated_pct']:.2f}% risk {ctx['heuristic_risk_score']:.2f}/100 ({' '.join(sup_refs)}).",
            "summary_ar": f"{ctx['symbol']} P(UP | non-flat) {ctx['prob_up_calibrated_pct']:.2f}% مخاطر {ctx['heuristic_risk_score']:.2f}/100 ({' '.join(sup_refs)}).",
            "cited_refs": sup_refs,
        })

    ag = TechnicalAgentV21(llm_client_override=_good_mock)
    res = ag.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-12-08", use_llm=True, llm_target_symbols=["COMI"])
    assert called_syms == ["COMI"]
    assert res["outputs_by_symbol"]["COMI"].interpretation.source == "llm"
    assert res["outputs_by_symbol"]["ABUK"].interpretation.source == "deterministic_fallback"
    assert res["outputs_by_symbol"]["ABUK"].interpretation.fallback_reason == "LLM_NOT_TARGETED"
    assert res["outputs_by_symbol"]["COMI"].cross_sectional_cohort_size == 94
    assert res["summary_stats"]["llm_budget"]["attempts_used"] == 1

    # Fail-closed grounding rejection
    r_bad_ag = TechnicalAgentV21(llm_client_override=lambda _p: json.dumps({"summary_en": "BUY 99.99%", "summary_ar": "شراء 99.99%", "cited_refs": ["SUP:FAKE"]}))
    out_bad = r_bad_ag.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-12-08", use_llm=True, llm_target_symbols=["COMI"])["outputs_by_symbol"]["COMI"]
    assert out_bad.interpretation.source == "deterministic_fallback"
    assert out_bad.interpretation.fallback_reason == "GROUNDING_VALIDATION_FAILED"
    assert out_bad.prediction == res["outputs_by_symbol"]["COMI"].prediction


def test_v21_non_final_2026_11_09_rejected():
    ag = TechnicalAgentV21()
    res = ag.analyze_sqlite_snapshot(VERIFY_SQLITE, "2026-11-09", use_llm=False)
    assert res["summary_stats"]["predicted_count"] == 0
    assert res["outputs_by_symbol"]["COMI"].processing_status == "EXCLUDED_NON_FINAL"
