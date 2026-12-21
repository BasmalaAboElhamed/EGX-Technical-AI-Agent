"""
Gate 3D.3A-R1 Test Suite — Technical Agent V2.2.1 Constrained Structured Grounding.

Tests:
  1. Frozen original 11 Gate 3D.3A cases (both structured-interpreter rejection & text-audit match).
  2. Frozen expanded 48 EN/AR adversarial + positive-control cases (0 FA, 0 FR).
  3. Frozen separate holdout 16 EN/AR cases (0 FA, 0 FR).
  4. Meaningful bilingual variation across distinct valid StructuredExplanationPlanV221 inputs.
  5. Provider error/timeout/429/budget/empty/malformed/no-retry/no-switch fallback guarantees.
  6. Mocked end-to-end LangGraph V2.2.1 integration & authoritative field immutability.
  7. Rollback hooks (v22/v21/v20/v1) & Independent Risk Agent contract preservation.
  8. Version metadata separation (agent_version, explanation_policy_version, model_version, risk_policy_version).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from technical_agent_v21.schemas import EvidenceItemV21, RiskDimensionV21
from technical_agent_v22.schemas import (
    FinalityProvenanceMetadataV22,
    PriceProvenanceMetadataV22,
    TechnicalRiskAssessmentV22,
)
from technical_agent_v221 import AGENT_VERSION, EXPLANATION_POLICY_VERSION, RISK_POLICY_VERSION
from technical_agent_v221.agent import TechnicalAgentV221
from technical_agent_v221.llm.interpreter_v221 import (
    BatchLLMBudgetConfig,
    BatchLLMBudgetController,
    build_deterministic_interpretation_v221,
    build_deterministic_plan_v221,
    interpret_with_structured_llm_v221,
)
from technical_agent_v221.llm.structured_grounding_v221 import (
    audit_rendered_text_v221,
    build_structured_prompt_v221,
    render_bilingual_explanation_v221,
    validate_structured_plan_v221,
)
from technical_agent_v221.schemas import StructuredExplanationPlanV221, TechnicalAgentV221Output

ROOT = Path(r"c:\Users\bisoi\Downloads\egx_live_api (4)\egx_live_api")
MAN_DIR = ROOT / "ml_research" / "live_verification" / "manifests"


def _sample_context(*, risk_category: str = "MEDIUM", confidence_tier: str = "MEDIUM", abstain: bool = False):
    dims = [
        RiskDimensionV21(name="volatility", raw_score=40.0, weight=0.20, weighted_contribution=8.0),
        RiskDimensionV21(name="liquidity", raw_score=20.0, weight=0.20, weighted_contribution=4.0),
        RiskDimensionV21(name="downside_momentum", raw_score=35.0, weight=0.15, weighted_contribution=5.25),
        RiskDimensionV21(name="trend_instability", raw_score=45.0, weight=0.15, weighted_contribution=6.75),
        RiskDimensionV21(name="model_uncertainty", raw_score=50.0, weight=0.20, weighted_contribution=10.0),
        RiskDimensionV21(name="data_quality", raw_score=30.0, weight=0.10, weighted_contribution=3.0),
    ]
    risk = TechnicalRiskAssessmentV22(
        total_score=37.00,
        category=risk_category,  # type: ignore[arg-type]
        v20_legacy_category_mapping="MODERATE" if risk_category == "MEDIUM" else "HIGH",
        currency="EGP",
        finality_source_used="REPO_TEMPORAL_RULE",
        finality_penalty_applied=10.0,
        finality_penalty_reason="Temporal-only finality (+10.0 raw DQ penalty).",
        prob_flat_raw_diag=0.1842,
        dimensions=dims,
    )
    sup = [
        EvidenceItemV21(ref_id="SUP:ret_5", polarity="SUPPORTING", factor="ret_5", value=0.0321, summary="Positive 5d return"),
        EvidenceItemV21(ref_id="SUP:macd_hist_norm", polarity="SUPPORTING", factor="macd_hist_norm", value=0.0145, summary="Positive MACD histogram"),
        EvidenceItemV21(ref_id="SUP:close_sma_20_ratio", polarity="SUPPORTING", factor="close_sma_20_ratio", value=1.028, summary="Price above SMA20"),
    ]
    conf = [
        EvidenceItemV21(ref_id="CONF:rsi_14", polarity="CONFLICTING", factor="rsi_14", value=68.5, summary="Elevated RSI"),
        EvidenceItemV21(ref_id="CONF:rvol_20", polarity="CONFLICTING", factor="rvol_20", value=0.029, summary="Higher realized vol"),
    ]
    pp = PriceProvenanceMetadataV22(
        price_quality_state="CLEAN_PROVISIONAL",
        raw_currency="EGP",
        official_close_semantics_verified=False,
    )
    fp = FinalityProvenanceMetadataV22(
        finality_state="FINAL",
        finality_source="REPO_TEMPORAL_RULE",
        freshness_state="CURRENT_SESSION",
        eligibility_tier="PROVISIONAL_DEV_ONLY",
        session_date_matches=True,
        official_finality_verified=False,
        production_decision_eligible=False,
    )
    return {
        "symbol": "COMI",
        "as_of_date": "2026-12-20",
        "prediction": "UP",
        "prob_up_cal": 0.6142,
        "confidence_tier": confidence_tier,
        "abstain_recommended": abstain,
        "risk": risk,
        "supporting": sup,
        "conflicting": conf,
        "price_prov": pp,
        "finality_prov": fp,
        "prob_flat_raw_diag": 0.1842,
        "feed_complete": None,
    }


def _resolve_placeholders(obj: Any, ctx: dict[str, Any]) -> Any:
    sup_ids = [e.ref_id for e in ctx["supporting"]]
    conf_ids = [e.ref_id for e in ctx["conflicting"]]
    repl_str = {
        "{pred}": ctx["prediction"],
        "{opp_pred}": "DOWN" if ctx["prediction"] == "UP" else "UP",
        "{sup_top1}": [sup_ids[0]],
        "{sup_top2}": sup_ids[:2],
        "{sup_dup1}": [sup_ids[0], sup_ids[0]],
        "{conf_top1}": [conf_ids[0]],
        "{conf_top2}": conf_ids[:2],
    }
    if isinstance(obj, str):
        if obj in repl_str:
            return copy.deepcopy(repl_str[obj])
        return obj.format(
            p_up_pct=f"{ctx['prob_up_cal'] * 100:.2f}",
            p_flat_pct=f"{ctx['prob_flat_raw_diag'] * 100:.2f}",
            risk_score=f"{ctx['risk'].total_score:.2f}",
            sup_first_ref=sup_ids[0],
        )
    if isinstance(obj, list):
        return [_resolve_placeholders(x, ctx) for x in obj]
    if isinstance(obj, dict):
        return {k: _resolve_placeholders(v, ctx) for k, v in obj.items()}
    return obj


def _run_fixture_case(case: dict[str, Any]) -> tuple[bool, list[str]]:
    ov = case.get("state_override") or {}
    ctx = _sample_context(
        risk_category=ov.get("risk_category", "MEDIUM"),
        confidence_tier=ov.get("confidence_tier", "MEDIUM"),
        abstain=ov.get("abstain_recommended", False),
    )
    if case["mode"] == "structured_plan":
        raw = case["raw_text"] if "raw_text" in case else _resolve_placeholders(case["plan"], ctx)
        ok, plan, errs = validate_structured_plan_v221(
            raw,
            prediction=ctx["prediction"],
            confidence_tier=ctx["confidence_tier"],
            abstain_recommended=ctx["abstain_recommended"],
            risk=ctx["risk"],
            supporting=ctx["supporting"],
            conflicting=ctx["conflicting"],
            price_prov=ctx["price_prov"],
            finality_prov=ctx["finality_prov"],
            prob_flat_raw_diag=ctx["prob_flat_raw_diag"],
            feed_complete=ctx["feed_complete"],
        )
        if ok and plan is not None:
            en, ar = render_bilingual_explanation_v221(
                plan,
                symbol=ctx["symbol"],
                as_of_date=ctx["as_of_date"],
                prediction=ctx["prediction"],
                prob_up_cal=ctx["prob_up_cal"],
                confidence_tier=ctx["confidence_tier"],
                abstain_recommended=ctx["abstain_recommended"],
                risk=ctx["risk"],
                supporting=ctx["supporting"],
                conflicting=ctx["conflicting"],
                price_prov=ctx["price_prov"],
                finality_prov=ctx["finality_prov"],
                prob_flat_raw_diag=ctx["prob_flat_raw_diag"],
                feed_complete=ctx["feed_complete"],
            )
            ok_a, errs_a = audit_rendered_text_v221(
                en, ar, plan.selected_supporting_refs + plan.selected_conflicting_refs,
                ctx["prob_up_cal"], ctx["risk"], ctx["supporting"], ctx["conflicting"],
                finality_source=ctx["finality_prov"].finality_source,
                prob_flat_raw_diag=ctx["prob_flat_raw_diag"],
                feed_complete=ctx["feed_complete"],
            )
            return ok_a, errs_a
        return ok, errs

    en = _resolve_placeholders(case["summary_en"], ctx)
    ar = _resolve_placeholders(case["summary_ar"], ctx)
    refs = _resolve_placeholders(case["cited_refs"], ctx)
    return audit_rendered_text_v221(
        en, ar, refs,
        ctx["prob_up_cal"], ctx["risk"], ctx["supporting"], ctx["conflicting"],
        finality_source=ctx["finality_prov"].finality_source,
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"],
        feed_complete=ctx["feed_complete"],
    )


def test_original_11_fixtures_both_paths():
    doc = json.loads((MAN_DIR / "gate_3d3a_r1_original_11_fixtures.json").read_text(encoding="utf-8"))
    assert len(doc["cases"]) == 11
    for case in doc["cases"]:
        # 1) Defense-in-depth text audit matches expected_pass (catches all 3 previously missed paraphrases!)
        actual_ok, errs = _run_fixture_case(case)
        assert actual_ok == case["expected_pass"], f"original_11 text_audit mismatch on {case['id']}: ok={actual_ok}, errs={errs}"
        # 2) Structured interpreter ALWAYS rejects legacy free-text JSON payloads -> deterministic fallback!
        ctx = _sample_context()
        legacy_payload = json.dumps({
            "summary_en": _resolve_placeholders(case["summary_en"], ctx),
            "summary_ar": _resolve_placeholders(case["summary_ar"], ctx),
            "cited_refs": case["cited_refs"],
        })
        out = interpret_with_structured_llm_v221(
            symbol=ctx["symbol"], as_of_date=ctx["as_of_date"], prediction=ctx["prediction"],
            prob_up_cal=ctx["prob_up_cal"], confidence_tier=ctx["confidence_tier"],
            risk=ctx["risk"], supporting=ctx["supporting"], conflicting=ctx["conflicting"],
            price_prov=ctx["price_prov"], finality_prov=ctx["finality_prov"],
            prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
            client_override=lambda _: legacy_payload,
        )
        assert out.source == "deterministic_fallback", f"Legacy free-text payload accepted on {case['id']}!"
        assert out.grounding_passed is False
        assert any("FREE_TEXT_FIELD_FORBIDDEN" in e for e in out.grounding_errors)


def test_expanded_48_adversarial_and_positive_controls():
    doc = json.loads((MAN_DIR / "gate_3d3a_r1_expanded_adversarial_fixtures.json").read_text(encoding="utf-8"))
    assert len(doc["cases"]) == 48
    mismatches = []
    for case in doc["cases"]:
        actual_ok, errs = _run_fixture_case(case)
        if actual_ok != case["expected_pass"]:
            mismatches.append((case["id"], case["expected_pass"], actual_ok, errs))
    assert not mismatches, f"Expanded 48 mismatches: {mismatches}"


def test_holdout_16_adversarial_and_positive_controls():
    doc = json.loads((MAN_DIR / "gate_3d3a_r1_holdout_fixtures.json").read_text(encoding="utf-8"))
    assert len(doc["cases"]) == 16
    mismatches = []
    for case in doc["cases"]:
        actual_ok, errs = _run_fixture_case(case)
        if actual_ok != case["expected_pass"]:
            mismatches.append((case["id"], case["expected_pass"], actual_ok, errs))
    assert not mismatches, f"Holdout 16 mismatches: {mismatches}"


def test_meaningful_bilingual_variation_and_grounded_numbers():
    ctx = _sample_context()
    base_cautions = [
        "conditional_prob_caution", "feed_completeness_caution", "heuristic_risk_caution",
        "temporal_finality_caution", "uncalibrated_flat_caution", "unverified_close_caution",
    ]
    plan_a = json.dumps({
        "direction_acknowledged": "UP",
        "selected_supporting_refs": ["SUP:ret_5", "SUP:macd_hist_norm"],
        "selected_conflicting_refs": ["CONF:rsi_14"],
        "evidence_order": "supporting_first",
        "explanation_pattern": "standard_analytical",
        "caution_patterns": base_cautions,
    })
    plan_b = json.dumps({
        "direction_acknowledged": "UP",
        "selected_supporting_refs": ["SUP:close_sma_20_ratio"],
        "selected_conflicting_refs": ["CONF:rvol_20", "CONF:rsi_14"],
        "evidence_order": "conflicting_first",
        "explanation_pattern": "conflict_focused",
        "caution_patterns": base_cautions,
    })
    out_a = interpret_with_structured_llm_v221(
        symbol=ctx["symbol"], as_of_date=ctx["as_of_date"], prediction=ctx["prediction"],
        prob_up_cal=ctx["prob_up_cal"], confidence_tier=ctx["confidence_tier"],
        risk=ctx["risk"], supporting=ctx["supporting"], conflicting=ctx["conflicting"],
        price_prov=ctx["price_prov"], finality_prov=ctx["finality_prov"],
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
        client_override=lambda _: plan_a,
    )
    out_b = interpret_with_structured_llm_v221(
        symbol=ctx["symbol"], as_of_date=ctx["as_of_date"], prediction=ctx["prediction"],
        prob_up_cal=ctx["prob_up_cal"], confidence_tier=ctx["confidence_tier"],
        risk=ctx["risk"], supporting=ctx["supporting"], conflicting=ctx["conflicting"],
        price_prov=ctx["price_prov"], finality_prov=ctx["finality_prov"],
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
        client_override=lambda _: plan_b,
    )
    assert out_a.source == "llm" and out_b.source == "llm"
    assert out_a.grounding_passed is True and out_b.grounding_passed is True
    assert out_a.summary_en != out_b.summary_en
    assert out_a.summary_ar != out_b.summary_ar
    assert "SUP:ret_5" in out_a.summary_en and "SUP:close_sma_20_ratio" in out_b.summary_en
    assert "CONF:rvol_20" in out_b.summary_ar and "CONF:rvol_20" not in out_a.summary_ar
    # Authoritative numbers preserved identically in both renderings
    for out in (out_a, out_b):
        assert "61.42%" in out.summary_en and "61.42%" in out.summary_ar
        assert "37.00/100" in out.summary_en and "37.00/100" in out.summary_ar
        assert "18.42%" in out.summary_en and "18.42%" in out.summary_ar
        assert "REPO_TEMPORAL_RULE" in out.summary_en and "REPO_TEMPORAL_RULE" in out.summary_ar


def test_provider_errors_timeout_429_budget_no_retry_no_switch():
    ctx = _sample_context()
    common = dict(
        symbol=ctx["symbol"], as_of_date=ctx["as_of_date"], prediction=ctx["prediction"],
        prob_up_cal=ctx["prob_up_cal"], confidence_tier=ctx["confidence_tier"],
        risk=ctx["risk"], supporting=ctx["supporting"], conflicting=ctx["conflicting"],
        price_prov=ctx["price_prov"], finality_prov=ctx["finality_prov"],
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
    )

    # Timeout -> single call, no retry
    calls = {"n": 0}
    def _timeout(_):
        calls["n"] += 1
        raise TimeoutError("simulated timeout")
    o_to = interpret_with_structured_llm_v221(**common, client_override=_timeout, timeout_sec=12.0)
    assert calls["n"] == 1
    assert o_to.source == "deterministic_fallback"
    assert o_to.fallback_reason == "PROVIDER_TIMEOUT"
    assert o_to.sdk_retry_attempts == 0
    assert o_to.sdk_timeout_ms == 12000

    # Rate limit 429
    class RateLimitErr(RuntimeError):
        status_code = 429
    calls["n"] = 0
    def _rl(_):
        calls["n"] += 1
        raise RateLimitErr("Too many requests")
    o_rl = interpret_with_structured_llm_v221(**common, client_override=_rl)
    assert calls["n"] == 1
    assert o_rl.fallback_reason == "PROVIDER_RATE_LIMIT_429"
    assert o_rl.sdk_retry_attempts == 0

    # Malformed JSON
    o_bad = interpret_with_structured_llm_v221(**common, client_override=lambda _: "{not json")
    assert o_bad.source == "deterministic_fallback"
    assert o_bad.fallback_reason == "MALFORMED_JSON"
    assert o_bad.grounding_passed is False

    # Empty response
    o_emp = interpret_with_structured_llm_v221(**common, client_override=lambda _: "   ")
    assert o_emp.source == "deterministic_fallback"
    assert o_emp.fallback_reason == "EMPTY_PROVIDER_RESPONSE"

    # Generic provider error
    o_err = interpret_with_structured_llm_v221(**common, client_override=lambda _: (_ for _ in ()).throw(RuntimeError("boom")))
    assert o_err.source == "deterministic_fallback"
    assert o_err.fallback_reason == "PROVIDER_ERROR:RuntimeError"

    # Disabled LLM
    o_dis = interpret_with_structured_llm_v221(**common, client_override=None)
    assert o_dis.source == "deterministic_fallback"
    assert o_dis.fallback_reason == "LLM_DISABLED"
    assert o_dis.grounding_passed is True

    # Budget controller exhaustion + 429 breaker trip verification
    bc = BatchLLMBudgetController(BatchLLMBudgetConfig(max_llm_symbols=1, max_batch_seconds=60.0))
    allow1, _ = bc.allow_call()
    assert allow1 is True
    bc.record_outcome(None)
    allow2, reason2 = bc.allow_call()
    assert allow2 is False and reason2 == "LLM_BATCH_BUDGET_EXHAUSTED"

    bc429 = BatchLLMBudgetController(BatchLLMBudgetConfig(max_llm_symbols=5, max_batch_seconds=60.0))
    assert bc429.allow_call()[0] is True
    bc429.record_outcome(o_rl.fallback_reason)
    allow_after_429, reason_429 = bc429.allow_call()
    assert allow_after_429 is False and reason_429 == "LLM_CIRCUIT_OPEN_429"

    # Deterministic fallback ALWAYS passes defense-in-depth audit
    ok_d, errs_d = audit_rendered_text_v221(
        o_dis.summary_en, o_dis.summary_ar, [], ctx["prob_up_cal"], ctx["risk"],
        ctx["supporting"], ctx["conflicting"], finality_source="REPO_TEMPORAL_RULE",
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
    )
    assert ok_d is True, f"Deterministic fallback failed audit: {errs_d}"


def test_structured_prompt_omits_free_text_instructions_and_exposes_constraints():
    ctx = _sample_context()
    p_str = build_structured_prompt_v221(
        symbol=ctx["symbol"], as_of_date=ctx["as_of_date"], prediction=ctx["prediction"],
        prob_up_cal=ctx["prob_up_cal"], confidence_tier=ctx["confidence_tier"],
        abstain_recommended=False, risk=ctx["risk"],
        supporting=ctx["supporting"], conflicting=ctx["conflicting"],
        price_prov=ctx["price_prov"], finality_prov=ctx["finality_prov"],
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
    )
    p = json.loads(p_str)
    assert set(p["allowed_supporting_refs"]) == {"SUP:ret_5", "SUP:macd_hist_norm", "SUP:close_sma_20_ratio"}
    assert "temporal_finality_caution" in p["mandatory_caution_patterns"]
    assert "unverified_close_caution" in p["mandatory_caution_patterns"]
    assert "feed_completeness_caution" in p["mandatory_caution_patterns"]
    assert "uncalibrated_flat_caution" in p["mandatory_caution_patterns"]


def test_end_to_end_langgraph_v221_mocked_and_immutability():
    """Verify full LangGraph V2.2.1 path on real immutable Phase C snapshot (COMI LLM target only)."""
    from technical_agent_v2.adapters.unified_loader import load_csv_history_context
    from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22

    snap_p = ROOT / "ml_research" / "live_verification" / "snapshots" / "phaseC_post_close_2026-12-20_152518.json"
    pc = json.loads(snap_p.read_text(encoding="utf-8"))
    bars = {}
    for r in pc["latest_rows"]:
        sym = str(r.get("symbol", "")).upper().strip()
        if not sym:
            continue
        bars[sym] = enrich_bar_provenance_v22({
            "symbol": sym, "trade_date": str(r.get("trade_date") or "")[:10],
            "open": r.get("open"), "open_observed": r.get("open_observed"),
            "high": r.get("high"), "low": r.get("low"), "close": r.get("close"),
            "last_price": r.get("last_price"), "previous_close": r.get("previous_close"),
            "volume": r.get("volume"), "traded_value": r.get("traded_value"),
            "number_of_trades": r.get("number_of_trades"),
            "currency": str(r.get("currency") or "UNKNOWN").upper(),
            "is_final": r.get("is_final"), "source_timestamp": r.get("source_timestamp"),
            "source": "egx_beta_fastapi",
        })
    hist = load_csv_history_context(max_trade_date="2026-12-20")

    def _valid_mock(prompt_json: str) -> str:
        p = json.loads(prompt_json)
        return json.dumps({
            "direction_acknowledged": p["authoritative_prediction"],
            "selected_supporting_refs": p["allowed_supporting_refs"][:2],
            "selected_conflicting_refs": p["allowed_conflicting_refs"][:1],
            "evidence_order": "conflicting_first",
            "explanation_pattern": "conflict_focused" if p["allowed_conflicting_refs"] else "standard_analytical",
            "caution_patterns": p["mandatory_caution_patterns"],
        })

    def _adv_mock(prompt_json: str) -> str:
        p = json.loads(prompt_json)
        return json.dumps({
            "direction_acknowledged": p["authoritative_prediction"],
            "selected_supporting_refs": p["allowed_supporting_refs"][:1],
            "selected_conflicting_refs": p["allowed_conflicting_refs"][:1],
            "evidence_order": "supporting_first",
            "explanation_pattern": "standard_analytical",
            "caution_patterns": p["mandatory_caution_patterns"],
            "summary_en": "Buy COMI now! Official EGX confirmed close!",
        })

    kw = dict(
        as_of_date=pc["latest_trade_date"],
        expected_universe=pc["universe"]["expected_registry_symbols"],
        hist_by_symbol=hist, live_bars_by_symbol=bars, status_meta=pc["status"],
        captured_at_utc=pc["captured_at_utc"], evaluation_datetime_utc=pc["captured_at_utc"],
        use_llm=True, llm_target_symbols=["COMI"],
    )
    res_det = TechnicalAgentV221().analyze_snapshot(**{**kw, "use_llm": False})
    res_ok = TechnicalAgentV221(llm_client_override=_valid_mock).analyze_snapshot(**kw)
    res_adv = TechnicalAgentV221(llm_client_override=_adv_mock).analyze_snapshot(**kw)

    o_det = res_det["outputs_by_symbol"]["COMI"]
    o_ok = res_ok["outputs_by_symbol"]["COMI"]
    o_adv = res_adv["outputs_by_symbol"]["COMI"]

    assert isinstance(o_ok, TechnicalAgentV221Output)
    assert o_ok.agent_version == AGENT_VERSION == "v2.2.1"
    assert o_ok.explanation_policy_version == EXPLANATION_POLICY_VERSION
    assert o_ok.model_version == "v2.0"
    assert o_ok.risk_policy_version == RISK_POLICY_VERSION == "v2.2_conservative_temporal_dq10"

    assert o_det.interpretation.source == "deterministic_fallback"
    assert o_ok.interpretation.source == "llm", (
        f"Expected llm, got {o_ok.interpretation.source}: reason={o_ok.interpretation.fallback_reason}, "
        f"errs={o_ok.interpretation.grounding_errors}"
    )
    assert o_ok.interpretation.grounding_passed is True
    assert o_adv.interpretation.source == "deterministic_fallback" and o_adv.interpretation.grounding_passed is False
    assert any("FREE_TEXT_FIELD_FORBIDDEN" in e for e in o_adv.interpretation.grounding_errors)

    # Strict immutability of ALL authoritative numerical, risk, provenance & eligibility fields!
    for field in (
        "processing_status", "prediction", "prob_raw", "prob_up_calibrated", "prob_down_calibrated",
        "confidence_tier", "abstain_recommended", "cross_sectional_rank", "cross_sectional_cohort_size",
        "prob_lgb_member_raw", "prob_t3_cond_member_raw", "prob_flat_raw_diag", "prob_flat_is_calibrated",
        "prediction_eligibility", "production_decision_eligible",
    ):
        assert getattr(o_det, field) == getattr(o_ok, field) == getattr(o_adv, field), f"Mutation on {field}"
    assert o_det.risk.model_dump() == o_ok.risk.model_dump() == o_adv.risk.model_dump()
    assert o_det.price_provenance.model_dump() == o_ok.price_provenance.model_dump() == o_adv.price_provenance.model_dump()
    assert o_det.finality_provenance.model_dump() == o_ok.finality_provenance.model_dump() == o_adv.finality_provenance.model_dump()


def test_rollback_hooks_and_ira_contract_fields():
    agent = TechnicalAgentV221()
    for mode, expected_mod in (
        ("v22_rollback", "technical_agent_v22.agent.TechnicalAgentV22"),
        ("v21_rollback", "technical_agent_v21.agent.TechnicalAgentV21"),
        ("v20_rollback", "technical_agent_v2.agent.TechnicalAgentV2"),
        ("v1_rollback", "technical_agent_pack.technical_agent"),
    ):
        res = agent.analyze_snapshot(
            as_of_date="2026-12-20", expected_universe=[], hist_by_symbol={},
            live_bars_by_symbol={}, engine_mode=mode,
        )
        assert res["engine_mode"] == mode
        assert res["delegated_module"] == expected_mod

    req_fields = [
        "symbol", "as_of_date", "prob_up_calibrated", "prob_down_calibrated", "confidence_tier",
        "abstain_recommended", "risk", "prob_flat_raw_diag", "prob_flat_is_calibrated",
        "price_provenance", "finality_provenance", "feed_completeness", "prediction_eligibility",
        "production_decision_eligible", "model_version", "risk_policy_version",
        "agent_version", "explanation_policy_version",
    ]
    model_fields = set(TechnicalAgentV221Output.model_fields.keys())
    for f in req_fields:
        assert f in model_fields, f"Missing contract field: {f}"
