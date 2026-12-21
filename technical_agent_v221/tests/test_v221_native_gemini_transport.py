"""
Mandatory 24-Scenario Offline Regression Suite for Option A Native Gemini Transport (V2.2.1).

Strictly offline (zero external network requests): mocks `google.genai.Client` at module level.
Covers ALL 24 required scenarios from Option A Section 3:
  1. Native Gemini invocation without client_override.
  2. Valid structured Gemini response (thought parts excluded).
  3. Exactly one SDK generation invocation for one eligible target on full 233-symbol Phase C universe.
  4. Correct HttpOptions(timeout=30000, retry_options=HttpRetryOptions(attempts=1)).
  5. Correct GenerateContentConfig(response_mime_type='application/json', response_schema=StructuredExplanationPlanV221).
  6. Missing API key.
  7. Missing Gemini SDK (ImportError).
  8. Provider initialization failure (API key never leaked).
  9. Provider timeout.
 10. HTTP 429 and circuit-breaker behavior.
 11. Malformed JSON.
 12. Invalid structured response (enum/caution violation).
 13. Grounding rejection (forbidden free-text field).
 14. Empty provider response (including thought-only parts).
 15. Request-budget exhaustion.
 16. Deadline exhaustion.
 17. Ineligible / excluded symbol.
 18. Deterministic mode with zero provider requests.
 19. Unsupported provider.
 20. PROVIDER_OLLAMA_UNVERIFIED_OPTIONAL.
 21. Existing client_override compatibility.
 22. Numerical invariance during provider success AND failure.
 23. No unrestricted free-text injection reaches rendered EN/AR output.
 24. No hidden retries or provider switching.
"""
from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from technical_agent_v2.adapters.unified_loader import load_csv_history_context
from technical_agent_v21.schemas import EvidenceItemV21, RiskDimensionV21
from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
from technical_agent_v22.schemas import (
    FinalityProvenanceMetadataV22,
    PriceProvenanceMetadataV22,
    TechnicalRiskAssessmentV22,
)
from technical_agent_v221.agent import TechnicalAgentV221
from technical_agent_v221.llm.interpreter_v221 import (
    BatchLLMBudgetConfig,
    BatchLLMBudgetController,
    _classify_provider_error,
    build_gemini_response_schema_v221,
    interpret_with_structured_llm_v221,
)
from technical_agent_v221.schemas import StructuredExplanationPlanV221

ROOT = Path(r"c:\Users\bisoi\Downloads\egx_live_api (4)\egx_live_api")
FAKE_SECRET = "SUPER_SECRET_TEST_KEY_DO_NOT_LEAK_9999"


def _sample_ctx() -> dict[str, Any]:
    dims = [
        RiskDimensionV21(name="volatility", raw_score=40.0, weight=0.20, weighted_contribution=8.0),
        RiskDimensionV21(name="liquidity", raw_score=20.0, weight=0.20, weighted_contribution=4.0),
        RiskDimensionV21(name="downside_momentum", raw_score=35.0, weight=0.15, weighted_contribution=5.25),
        RiskDimensionV21(name="trend_instability", raw_score=45.0, weight=0.15, weighted_contribution=6.75),
        RiskDimensionV21(name="model_uncertainty", raw_score=50.0, weight=0.20, weighted_contribution=10.0),
        RiskDimensionV21(name="data_quality", raw_score=30.0, weight=0.10, weighted_contribution=3.0),
    ]
    return dict(
        symbol="COMI",
        as_of_date="2026-12-20",
        prediction="UP",
        prob_up_cal=0.6142,
        confidence_tier="MEDIUM",
        abstain_recommended=False,
        risk=TechnicalRiskAssessmentV22(
            total_score=37.00,
            category="MEDIUM",
            v20_legacy_category_mapping="MODERATE",
            currency="EGP",
            finality_source_used="REPO_TEMPORAL_RULE",
            finality_penalty_applied=10.0,
            prob_flat_raw_diag=0.1842,
            dimensions=dims,
        ),
        supporting=[
            EvidenceItemV21(ref_id="SUP:ret_5", polarity="SUPPORTING", factor="ret_5", value=0.0321, summary="Positive 5d return"),
        ],
        conflicting=[
            EvidenceItemV21(ref_id="CONF:rsi_14", polarity="CONFLICTING", factor="rsi_14", value=68.5, summary="Elevated RSI"),
        ],
        price_prov=PriceProvenanceMetadataV22(price_quality_state="CLEAN_PROVISIONAL", raw_currency="EGP", official_close_semantics_verified=False),
        finality_prov=FinalityProvenanceMetadataV22(
            finality_state="FINAL", finality_source="REPO_TEMPORAL_RULE", freshness_state="CURRENT_SESSION",
            eligibility_tier="PROVISIONAL_DEV_ONLY", session_date_matches=True,
            official_finality_verified=False, production_decision_eligible=False,
        ),
        prob_flat_raw_diag=0.1842,
        feed_complete=None,
    )


def _valid_plan_json(pred: str = "UP", sup: list[str] | None = None, conf: list[str] | None = None, cautions: list[str] | None = None) -> str:
    return json.dumps({
        "direction_acknowledged": pred,
        "selected_supporting_refs": sup if sup is not None else ["SUP:ret_5"],
        "selected_conflicting_refs": conf if conf is not None else ["CONF:rsi_14"],
        "evidence_order": "supporting_first",
        "explanation_pattern": "standard_analytical",
        "caution_patterns": cautions if cautions is not None else [
            "conditional_prob_caution", "feed_completeness_caution", "heuristic_risk_caution",
            "temporal_finality_caution", "uncalibrated_flat_caution", "unverified_close_caution",
        ],
    })


def _make_fake_response(parts: list[Any]):
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))])


class _FakeClientRecorder:
    def __init__(self, handler, init_exc: Exception | None = None):
        self.handler = handler
        self.init_exc = init_exc
        self.init_calls: list[dict[str, Any]] = []
        self.gen_calls: list[dict[str, Any]] = []

    def __call__(self, *, api_key=None, http_options=None):
        self.init_calls.append({"api_key": api_key, "http_options": http_options})
        if self.init_exc is not None:
            raise self.init_exc
        outer = self

        class _Models:
            def generate_content(self, *, model=None, contents=None, config=None):
                outer.gen_calls.append({"model": model, "contents": contents, "config": config})
                return outer.handler(model=model, contents=contents, config=config)

        return SimpleNamespace(models=_Models())


def _patch_genai_client(monkeypatch, recorder: _FakeClientRecorder):
    import google.genai as genai_mod
    monkeypatch.setattr(genai_mod, "Client", recorder)


def _load_phase_c():
    pc = json.loads((ROOT / "ml_research" / "live_verification" / "snapshots" / "phaseC_post_close_2026-12-20_152518.json").read_text(encoding="utf-8"))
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
    return pc, bars, hist


def test_native_gemini_valid_config_thought_excluded_and_no_retries(monkeypatch):
    """Covers scenarios 1, 2, 4, 5, 24."""
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_SECRET)
    rec = _FakeClientRecorder(lambda **_: _make_fake_response([
        SimpleNamespace(thought=True, text='{"summary_en":"SECRET THOUGHT BUY!"}'),
        SimpleNamespace(thought=False, text=_valid_plan_json()),
    ]))
    _patch_genai_client(monkeypatch, rec)

    out = interpret_with_structured_llm_v221(
        **_sample_ctx(), client_override=None, timeout_sec=30.0,
        provider_name="gemini", model_name="gemini-2.5-flash",
    )
    assert out.source == "llm"
    assert out.provider == "gemini"
    assert out.model == "gemini-2.5-flash"
    assert out.grounding_passed is True
    assert out.sdk_retry_attempts == 0
    assert out.sdk_timeout_ms == 30000
    assert "SECRET THOUGHT" not in out.summary_en and "SECRET THOUGHT" not in out.summary_ar

    assert len(rec.init_calls) == 1
    assert len(rec.gen_calls) == 1
    ho = rec.init_calls[0]["http_options"]
    assert ho.timeout == 30000
    assert ho.retry_options.attempts == 1
    cfg = rec.gen_calls[0]["config"]
    assert cfg.response_mime_type == "application/json"
    schema_dump = cfg.response_schema.model_dump(exclude_none=True)
    assert schema_dump["type"] == "OBJECT"
    assert "additional_properties" not in schema_dump
    assert "default" not in json.dumps(schema_dump)
    assert set(schema_dump["properties"].keys()) == set(StructuredExplanationPlanV221.model_fields.keys())
    assert set(schema_dump["required"]) == set(StructuredExplanationPlanV221.model_fields.keys())


def test_native_gemini_missing_key_sdk_init_error(monkeypatch):
    """Covers scenarios 6, 7, 8 (and secret non-leakage)."""
    ctx = _sample_ctx()

    # Scenario 6: Missing API key
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    rec = _FakeClientRecorder(lambda **_: _make_fake_response([]))
    _patch_genai_client(monkeypatch, rec)
    o_nokey = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert o_nokey.source == "deterministic_fallback"
    assert o_nokey.fallback_reason == "MISSING_GEMINI_API_KEY"
    assert len(rec.init_calls) == 0 and len(rec.gen_calls) == 0

    # Scenario 7: Missing Gemini SDK
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_SECRET)
    real_import = builtins.__import__
    def _deny_google(name, *args, **kwargs):
        if name == "google" or name.startswith("google.genai"):
            raise ImportError("simulated missing google-genai")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", _deny_google)
    o_nosdk = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert o_nosdk.fallback_reason == "MISSING_GEMINI_SDK"
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Scenario 8: Init failure (must NOT leak FAKE_SECRET)
    rec_fail = _FakeClientRecorder(lambda **_: None, init_exc=RuntimeError(f"bad key {FAKE_SECRET}"))
    _patch_genai_client(monkeypatch, rec_fail)
    o_init = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert o_init.source == "deterministic_fallback"
    assert o_init.fallback_reason == "PROVIDER_INIT_ERROR:RuntimeError"
    assert FAKE_SECRET not in str(o_init.model_dump())


def test_native_gemini_error_modes_and_payload_rejections(monkeypatch):
    """Covers scenarios 9, 10, 11, 12, 13, 14, 19, 20, 21, 23, 24."""
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_SECRET)
    ctx = _sample_ctx()

    # Scenario 9: Timeout
    rec_to = _FakeClientRecorder(lambda **_: (_ for _ in ()).throw(TimeoutError("timed out")))
    _patch_genai_client(monkeypatch, rec_to)
    o_to = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert len(rec_to.gen_calls) == 1 and o_to.fallback_reason == "PROVIDER_TIMEOUT" and o_to.sdk_retry_attempts == 0

    # Scenario 10: HTTP 429
    class RL429(RuntimeError):
        status_code = 429
    rec_429 = _FakeClientRecorder(lambda **_: (_ for _ in ()).throw(RL429("Resource exhausted")))
    _patch_genai_client(monkeypatch, rec_429)
    o_429 = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert len(rec_429.gen_calls) == 1 and o_429.fallback_reason == "PROVIDER_RATE_LIMIT_429"
    bc = BatchLLMBudgetController(BatchLLMBudgetConfig(max_llm_symbols=5, max_batch_seconds=60.0))
    assert bc.allow_call()[0] is True
    bc.record_outcome(o_429.fallback_reason)
    assert bc.allow_call() == (False, "LLM_CIRCUIT_OPEN_429")

    # Scenario 11: Malformed JSON
    _patch_genai_client(monkeypatch, _FakeClientRecorder(lambda **_: _make_fake_response([SimpleNamespace(thought=False, text="{bad json")])))
    o_bad = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert o_bad.fallback_reason == "MALFORMED_JSON" and o_bad.grounding_passed is False

    # Scenario 12: Invalid structured response (missing mandatory caution)
    _patch_genai_client(monkeypatch, _FakeClientRecorder(lambda **_: _make_fake_response([SimpleNamespace(thought=False, text=_valid_plan_json(cautions=[]))])))
    o_inv = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert o_inv.fallback_reason == "STRUCTURED_PLAN_VALIDATION_FAILED" and any("MISSING_MANDATORY_CAUTION" in e for e in o_inv.grounding_errors)

    # Scenario 13 & 23: Free-text injection rejected
    injected = json.loads(_valid_plan_json())
    injected["summary_en"] = "BUY NOW GUARANTEED EGX VERIFIED!"
    _patch_genai_client(monkeypatch, _FakeClientRecorder(lambda **_: _make_fake_response([SimpleNamespace(thought=False, text=json.dumps(injected))])))
    o_inj = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert o_inj.source == "deterministic_fallback"
    assert any("FREE_TEXT_FIELD_FORBIDDEN" in e for e in o_inj.grounding_errors)
    assert "BUY NOW" not in o_inj.summary_en

    # Scenario 14: Empty / thought-only response
    _patch_genai_client(monkeypatch, _FakeClientRecorder(lambda **_: _make_fake_response([SimpleNamespace(thought=True, text="only thinking")])))
    o_emp = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="gemini", model_name="gemini-2.5-flash")
    assert o_emp.fallback_reason == "EMPTY_PROVIDER_RESPONSE"

    # Scenario 19: Unsupported provider
    o_uns = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="openai", model_name="gpt-4o")
    assert o_uns.fallback_reason == "PROVIDER_OPENAI_UNSUPPORTED"

    # Scenario 20: Ollama unverified optional
    o_oll = interpret_with_structured_llm_v221(**ctx, client_override=None, provider_name="ollama", model_name="qwen2.5:7b")
    assert o_oll.fallback_reason == "PROVIDER_OLLAMA_UNVERIFIED_OPTIONAL"

    # Scenario 21: client_override compatibility preserved
    o_ovr = interpret_with_structured_llm_v221(**ctx, client_override=lambda _: _valid_plan_json(), provider_name="mock_override", model_name="mock_v221")
    assert o_ovr.source == "llm" and o_ovr.provider == "mock_override" and o_ovr.grounding_passed is True


def test_full_universe_graph_native_gemini_targeting_budget_deadline_invariance(monkeypatch):
    """Covers scenarios 3, 15, 16, 17, 18, 22."""
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_SECRET)
    pc, bars, hist = _load_phase_c()

    def _dynamic_handler(*, model=None, contents=None, config=None):
        p = json.loads(contents)
        return _make_fake_response([
            SimpleNamespace(thought=True, text="reasoning"),
            SimpleNamespace(thought=False, text=json.dumps({
                "direction_acknowledged": p["authoritative_prediction"],
                "selected_supporting_refs": p["allowed_supporting_refs"][:1],
                "selected_conflicting_refs": p["allowed_conflicting_refs"][:1],
                "evidence_order": "supporting_first",
                "explanation_pattern": "standard_analytical",
                "caution_patterns": p["mandatory_caution_patterns"],
            })),
        ])

    base_kw = dict(
        as_of_date=pc["latest_trade_date"],
        expected_universe=pc["universe"]["expected_registry_symbols"],
        hist_by_symbol=hist, live_bars_by_symbol=bars, status_meta=pc["status"],
        captured_at_utc=pc["captured_at_utc"], evaluation_datetime_utc=pc["captured_at_utc"],
    )

    # Scenario 18: Deterministic mode -> ZERO Gemini calls
    rec_det = _FakeClientRecorder(_dynamic_handler)
    _patch_genai_client(monkeypatch, rec_det)
    res_det = TechnicalAgentV221().analyze_snapshot(**base_kw, use_llm=False, llm_provider="gemini", llm_model="gemini-2.5-flash")
    assert len(rec_det.init_calls) == 0 and len(rec_det.gen_calls) == 0

    # Scenario 3 & 17: Only COMI eligible target called on 233-symbol universe; NAHO (excluded) never called
    rec_one = _FakeClientRecorder(_dynamic_handler)
    _patch_genai_client(monkeypatch, rec_one)
    res_one = TechnicalAgentV221().analyze_snapshot(
        **base_kw, use_llm=True, llm_provider="gemini", llm_model="gemini-2.5-flash",
        llm_target_symbols=["COMI", "NAHO"],
        llm_budget_config=BatchLLMBudgetConfig(max_llm_symbols=5, max_batch_seconds=60.0, max_retries=0),
    )
    assert len(rec_one.gen_calls) == 1
    assert res_one["outputs_by_symbol"]["COMI"].interpretation.source == "llm"
    assert res_one["outputs_by_symbol"]["NAHO"].processing_status != "PREDICTED"
    assert res_one["summary_stats"]["llm_budget"]["attempts_used"] == 1

    # Scenario 15: Budget exhaustion (max_llm_symbols=1 across 2 eligible symbols)
    rec_bud = _FakeClientRecorder(_dynamic_handler)
    _patch_genai_client(monkeypatch, rec_bud)
    pred_syms = sorted(s for s, o in res_det["outputs_by_symbol"].items() if o.processing_status == "PREDICTED")
    res_bud = TechnicalAgentV221().analyze_snapshot(
        **base_kw, use_llm=True, llm_provider="gemini", llm_model="gemini-2.5-flash",
        llm_target_symbols=pred_syms[:2],
        llm_budget_config=BatchLLMBudgetConfig(max_llm_symbols=1, max_batch_seconds=60.0, max_retries=0),
    )
    assert len(rec_bud.gen_calls) == 1
    assert res_bud["summary_stats"]["llm_budget"]["skipped_budget"] == 1

    # Scenario 16: Deadline exhaustion (max_batch_seconds=0.0)
    rec_dl = _FakeClientRecorder(_dynamic_handler)
    _patch_genai_client(monkeypatch, rec_dl)
    res_dl = TechnicalAgentV221().analyze_snapshot(
        **base_kw, use_llm=True, llm_provider="gemini", llm_model="gemini-2.5-flash",
        llm_target_symbols=["COMI"],
        llm_budget_config=BatchLLMBudgetConfig(max_llm_symbols=5, max_batch_seconds=0.0, max_retries=0),
    )
    assert len(rec_dl.gen_calls) == 0
    assert res_dl["outputs_by_symbol"]["COMI"].interpretation.fallback_reason == "LLM_BATCH_DEADLINE_EXCEEDED"

    # Scenario 22: Numerical invariance on provider success AND failure
    rec_fail = _FakeClientRecorder(lambda **_: (_ for _ in ()).throw(TimeoutError("boom")))
    _patch_genai_client(monkeypatch, rec_fail)
    res_fail = TechnicalAgentV221().analyze_snapshot(
        **base_kw, use_llm=True, llm_provider="gemini", llm_model="gemini-2.5-flash",
        llm_target_symbols=["COMI"],
    )
    o_det = res_det["outputs_by_symbol"]["COMI"]
    o_ok = res_one["outputs_by_symbol"]["COMI"]
    o_fail = res_fail["outputs_by_symbol"]["COMI"]
    for f in (
        "processing_status", "prediction", "prob_raw", "prob_up_calibrated", "prob_down_calibrated",
        "confidence_tier", "abstain_recommended", "cross_sectional_rank", "prob_lgb_member_raw",
        "prob_t3_cond_member_raw", "prob_flat_raw_diag", "prediction_eligibility", "production_decision_eligible",
    ):
        assert getattr(o_det, f) == getattr(o_ok, f) == getattr(o_fail, f), f"Numerical drift on {f}"
    assert o_det.risk.model_dump() == o_ok.risk.model_dump() == o_fail.risk.model_dump()


def test_rev3_provider_schema_semantic_alignment_and_strict_internal_validation():
    """Verify Gemini provider schema omits unsupported keys while preserving exact semantics & strict client validation."""
    from typing import get_args
    from technical_agent_v221.llm.structured_grounding_v221 import validate_structured_plan_v221

    ps = build_gemini_response_schema_v221().model_dump(exclude_none=True)
    pyd_fields = set(StructuredExplanationPlanV221.model_fields.keys())
    pyd_schema = StructuredExplanationPlanV221.model_json_schema()

    assert set(ps["properties"].keys()) == pyd_fields
    assert set(ps["required"]) == pyd_fields
    assert "additional_properties" not in ps
    assert "additionalProperties" not in ps
    assert "default" not in json.dumps(ps)
    # Exact enum parity with Pydantic schema
    for field in ("direction_acknowledged", "evidence_order", "explanation_pattern"):
        assert ps["properties"][field]["enum"] == pyd_schema["properties"][field]["enum"]
        assert ps["properties"][field]["type"] == "STRING"
    assert ps["properties"]["caution_patterns"]["type"] == "ARRAY"
    assert ps["properties"]["caution_patterns"]["items"]["enum"] == pyd_schema["properties"]["caution_patterns"]["items"]["enum"]
    for ref_f in ("selected_supporting_refs", "selected_conflicting_refs"):
        assert ps["properties"][ref_f]["type"] == "ARRAY"
        assert ps["properties"][ref_f]["items"]["type"] == "STRING"

    # Internal schema MUST still keep extra="forbid" & reject missing required / invalid enums / extra fields
    assert StructuredExplanationPlanV221.model_config.get("extra") == "forbid"
    ctx = _sample_ctx()
    ok_extra, _, errs_extra = validate_structured_plan_v221(
        {**json.loads(_valid_plan_json()), "unexpected_field": "x"},
        prediction=ctx["prediction"], confidence_tier=ctx["confidence_tier"],
        abstain_recommended=ctx["abstain_recommended"], risk=ctx["risk"],
        supporting=ctx["supporting"], conflicting=ctx["conflicting"],
        price_prov=ctx["price_prov"], finality_prov=ctx["finality_prov"],
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
    )
    assert ok_extra is False and any("extra_forbidden" in e for e in errs_extra)
    ok_miss, _, errs_miss = validate_structured_plan_v221(
        {"selected_supporting_refs": ["SUP:ret_5"]},
        prediction=ctx["prediction"], confidence_tier=ctx["confidence_tier"],
        abstain_recommended=ctx["abstain_recommended"], risk=ctx["risk"],
        supporting=ctx["supporting"], conflicting=ctx["conflicting"],
        price_prov=ctx["price_prov"], finality_prov=ctx["finality_prov"],
        prob_flat_raw_diag=ctx["prob_flat_raw_diag"], feed_complete=None,
    )
    assert ok_miss is False and any("direction_acknowledged" in e for e in errs_miss)


def test_rev3_sanitized_error_classification_and_secret_non_leakage():
    """Verify HTTP status codes, API status names, breaker compatibility, and zero secret leakage."""
    class ClientError(RuntimeError):
        def __init__(self, code, status, msg):
            self.code = code
            self.status = status
            super().__init__(msg)

    class ConnectError(Exception):
        pass

    cases = [
        (ClientError(400, "INVALID_ARGUMENT", f"key={FAKE_SECRET}"), "PROVIDER_ERROR:ClientError:400:INVALID_ARGUMENT"),
        (ClientError(401, "UNAUTHENTICATED", f"key={FAKE_SECRET}"), "PROVIDER_ERROR:ClientError:401:UNAUTHENTICATED"),
        (ClientError(403, "PERMISSION_DENIED", f"key={FAKE_SECRET}"), "PROVIDER_ERROR:ClientError:403:PERMISSION_DENIED"),
        (ClientError(404, "NOT_FOUND", f"key={FAKE_SECRET}"), "PROVIDER_ERROR:ClientError:404:NOT_FOUND"),
        (ClientError(429, "RESOURCE_EXHAUSTED", f"key={FAKE_SECRET}"), "PROVIDER_RATE_LIMIT_429:RESOURCE_EXHAUSTED"),
        (ClientError(503, "UNAVAILABLE", f"key={FAKE_SECRET}"), "PROVIDER_SERVER_ERROR:ClientError:503:UNAVAILABLE"),
        (ClientError(400, "UNRECOGNIZED_STATUS_WITH_SECRET", f"key={FAKE_SECRET}"), "PROVIDER_ERROR:ClientError:400"),
        (ConnectError(f"https://example?key={FAKE_SECRET}"), "PROVIDER_CONNECTION_ERROR:ConnectError"),
        (TimeoutError(f"timed out key={FAKE_SECRET}"), "PROVIDER_TIMEOUT"),
    ]
    for exc, expected in cases:
        got = _classify_provider_error(exc)
        assert got == expected, f"Expected {expected}, got {got}"
        assert FAKE_SECRET not in got
        assert "https://" not in got

    # Verify 429:RESOURCE_EXHAUSTED still trips BatchLLMBudgetController breaker
    bc = BatchLLMBudgetController(BatchLLMBudgetConfig(max_llm_symbols=5, max_batch_seconds=60.0))
    assert bc.allow_call()[0] is True
    bc.record_outcome("PROVIDER_RATE_LIMIT_429:RESOURCE_EXHAUSTED")
    assert bc.allow_call() == (False, "LLM_CIRCUIT_OPEN_429")
