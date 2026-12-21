"""
V2.2.1 Structured-Plan Interpreter & Deterministic Bilingual Fallback.

Zero real Gemini/Ollama calls during Gate 3D.3A-R1.
Single-attempt invocation only (`sdk_retry_attempts=0`), zero automatic retries,
zero automatic provider switching, and strict fail-closed fallback on ANY defect.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from technical_agent_v2.llm.interpreter_v2 import (  # noqa: F401
    BatchLLMBudgetConfig,
    BatchLLMBudgetController,
)
from technical_agent_v21.llm.interpreter_v21 import build_gemini_http_options
from technical_agent_v21.schemas import EvidenceItemV21, InterpretationOutputV21
from technical_agent_v22.schemas import (
    FinalityProvenanceMetadataV22,
    PriceProvenanceMetadataV22,
    TechnicalRiskAssessmentV22,
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_RETRY_ATTEMPTS = 1  # 1 total transport attempt = 0 automatic retries

from .structured_grounding_v221 import (
    MAX_REFS_PER_BUCKET,
    audit_rendered_text_v221,
    build_structured_prompt_v221,
    compute_caution_policy_v221,
    render_bilingual_explanation_v221,
    validate_structured_plan_v221,
)
from ..schemas import StructuredExplanationPlanV221


def build_deterministic_plan_v221(
    *,
    prediction: str,
    confidence_tier: str,
    abstain_recommended: bool,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    price_prov: Optional[PriceProvenanceMetadataV22],
    finality_prov: Optional[FinalityProvenanceMetadataV22],
    prob_flat_raw_diag: Optional[float] = None,
    feed_complete: Optional[bool] = None,
) -> StructuredExplanationPlanV221:
    mandatory, _ = compute_caution_policy_v221(
        risk=risk,
        price_prov=price_prov,
        finality_prov=finality_prov,
        confidence_tier=confidence_tier,
        abstain_recommended=abstain_recommended,
        prob_flat_raw_diag=prob_flat_raw_diag,
        feed_complete=feed_complete,
    )
    cautions = sorted(mandatory)
    if (confidence_tier == "LOW" or abstain_recommended) and "low_confidence_caution" not in cautions:
        cautions.append("low_confidence_caution")
    if risk.category in ("HIGH", "CRITICAL") and "high_risk_caution" not in cautions:
        cautions.append("high_risk_caution")

    if abstain_recommended:
        pattern = "abstain_caution_focused"
    elif risk.category in ("HIGH", "CRITICAL"):
        pattern = "high_caution_focused"
    else:
        pattern = "standard_analytical"

    return StructuredExplanationPlanV221(
        direction_acknowledged="UP" if prediction == "UP" else "DOWN",
        selected_supporting_refs=[e.ref_id for e in supporting[: min(2, MAX_REFS_PER_BUCKET)]],
        selected_conflicting_refs=[e.ref_id for e in conflicting[: min(2, MAX_REFS_PER_BUCKET)]],
        evidence_order="supporting_first",
        explanation_pattern=pattern,
        caution_patterns=cautions,
    )


def build_deterministic_interpretation_v221(
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    *,
    abstain_recommended: bool = False,
    price_prov: Optional[PriceProvenanceMetadataV22] = None,
    finality_prov: Optional[FinalityProvenanceMetadataV22] = None,
    prob_flat_raw_diag: Optional[float] = None,
    feed_complete: Optional[bool] = None,
    fallback_reason: Optional[str] = None,
    grounding_errors: Optional[list[str]] = None,
    latency_ms: float = 0.0,
    sdk_timeout_ms: Optional[int] = None,
) -> InterpretationOutputV21:
    plan = build_deterministic_plan_v221(
        prediction=prediction,
        confidence_tier=confidence_tier,
        abstain_recommended=abstain_recommended,
        risk=risk,
        supporting=supporting,
        conflicting=conflicting,
        price_prov=price_prov,
        finality_prov=finality_prov,
        prob_flat_raw_diag=prob_flat_raw_diag,
        feed_complete=feed_complete,
    )
    en, ar = render_bilingual_explanation_v221(
        plan,
        symbol=symbol,
        as_of_date=as_of_date,
        prediction=prediction,
        prob_up_cal=prob_up_cal,
        confidence_tier=confidence_tier,
        abstain_recommended=abstain_recommended,
        risk=risk,
        supporting=supporting,
        conflicting=conflicting,
        price_prov=price_prov,
        finality_prov=finality_prov,
        prob_flat_raw_diag=prob_flat_raw_diag,
        feed_complete=feed_complete,
    )
    return InterpretationOutputV21(
        source="deterministic_fallback",
        provider="deterministic",
        model="template_v221",
        summary_en=en,
        summary_ar=ar,
        grounding_passed=True if not grounding_errors else False,
        grounding_errors=list(grounding_errors or []),
        fallback_reason=fallback_reason,
        latency_ms=latency_ms,
        sdk_timeout_ms=sdk_timeout_ms,
        sdk_retry_attempts=0,
    )


_RECOGNIZED_API_STATUSES = frozenset({
    "INVALID_ARGUMENT",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "NOT_FOUND",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
    "UNAVAILABLE",
    "CANCELLED",
    "ABORTED",
})


def build_gemini_response_schema_v221():
    """Build an explicit Gemini Developer API-compatible `types.Schema` for `StructuredExplanationPlanV221`.

    Preserves the exact 6 semantic fields, types, array item types, enums, and required fields
    while omitting provider-unsupported keys (`additional_properties`, `default`).
    Strict `ConfigDict(extra="forbid")` validation remains enforced client-side by
    `StructuredExplanationPlanV221` inside `validate_structured_plan_v221()`.
    """
    from google.genai import types

    return types.Schema(
        type="OBJECT",
        properties={
            "direction_acknowledged": types.Schema(type="STRING", enum=["UP", "DOWN"]),
            "selected_supporting_refs": types.Schema(
                type="ARRAY", items=types.Schema(type="STRING")
            ),
            "selected_conflicting_refs": types.Schema(
                type="ARRAY", items=types.Schema(type="STRING")
            ),
            "evidence_order": types.Schema(
                type="STRING", enum=["supporting_first", "conflicting_first", "balanced"]
            ),
            "explanation_pattern": types.Schema(
                type="STRING",
                enum=[
                    "standard_analytical",
                    "conflict_focused",
                    "high_caution_focused",
                    "abstain_caution_focused",
                ],
            ),
            "caution_patterns": types.Schema(
                type="ARRAY",
                items=types.Schema(
                    type="STRING",
                    enum=[
                        "temporal_finality_caution",
                        "unverified_close_caution",
                        "feed_completeness_caution",
                        "heuristic_risk_caution",
                        "conditional_prob_caution",
                        "uncalibrated_flat_caution",
                        "low_confidence_caution",
                        "high_risk_caution",
                    ],
                ),
            ),
        },
        required=[
            "direction_acknowledged",
            "selected_supporting_refs",
            "selected_conflicting_refs",
            "evidence_order",
            "explanation_pattern",
            "caution_patterns",
        ],
    )


def _extract_sanitized_code_and_status(exc: Exception) -> tuple[Optional[int], Optional[str]]:
    raw_code = getattr(exc, "code", None)
    if raw_code is None:
        raw_code = getattr(exc, "status_code", None)
    code: Optional[int] = None
    if isinstance(raw_code, int) and not isinstance(raw_code, bool) and 100 <= raw_code <= 599:
        code = raw_code
    raw_status = getattr(exc, "status", None)
    status: Optional[str] = None
    if isinstance(raw_status, str):
        up = raw_status.strip().upper()
        if up in _RECOGNIZED_API_STATUSES:
            status = up
    return code, status


def _classify_provider_error(exc: Exception) -> str:
    """Classify provider exceptions into sanitized codes WITHOUT exposing messages or credentials."""
    if isinstance(exc, TimeoutError):
        return "PROVIDER_TIMEOUT"
    if isinstance(exc, json.JSONDecodeError):
        return "MALFORMED_JSON"

    exc_type = type(exc).__name__
    code, status = _extract_sanitized_code_and_status(exc)
    msg_low = str(exc).lower()

    if code == 429 or status == "RESOURCE_EXHAUSTED" or "429" in msg_low or "rate limit" in msg_low or "resource_exhausted" in msg_low:
        return "PROVIDER_RATE_LIMIT_429:RESOURCE_EXHAUSTED" if status == "RESOURCE_EXHAUSTED" else "PROVIDER_RATE_LIMIT_429"

    if status == "DEADLINE_EXCEEDED" or "timeout" in msg_low or "timed out" in msg_low:
        return "PROVIDER_TIMEOUT"

    if isinstance(exc, ConnectionError) or exc_type in ("ConnectError", "ConnectionError", "ConnectTimeout", "ReadError"):
        return f"PROVIDER_CONNECTION_ERROR:{exc_type}"

    if code is not None and 500 <= code <= 599:
        return f"PROVIDER_SERVER_ERROR:{exc_type}:{code}:{status}" if status else f"PROVIDER_SERVER_ERROR:{exc_type}:{code}"

    if code is not None:
        return f"PROVIDER_ERROR:{exc_type}:{code}:{status}" if status else f"PROVIDER_ERROR:{exc_type}:{code}"

    if status is not None:
        return f"PROVIDER_ERROR:{exc_type}:{status}"

    return f"PROVIDER_ERROR:{exc_type}"


def _extract_non_thought_text(resp: Any) -> str:
    """Extract concatenated text from non-thought candidate parts only."""
    candidates = getattr(resp, "candidates", None)
    if candidates is not None:
        parts_text: list[str] = []
        for cand in candidates:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                if not getattr(part, "thought", False):
                    txt = getattr(part, "text", None)
                    if txt:
                        parts_text.append(str(txt))
        return "".join(parts_text)
    fallback_txt = getattr(resp, "text", None)
    return str(fallback_txt) if fallback_txt else ""


def interpret_with_structured_llm_v221(
    *,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    abstain_recommended: bool = False,
    price_prov: Optional[PriceProvenanceMetadataV22] = None,
    finality_prov: Optional[FinalityProvenanceMetadataV22] = None,
    prob_flat_raw_diag: Optional[float] = None,
    feed_complete: Optional[bool] = None,
    client_override: Any = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    provider_name: str = "mock_override",
    model_name: Optional[str] = "mock_v221",
) -> InterpretationOutputV21:
    """Invoke structured-plan LLM (native Gemini or injected override) ONCE with 0 retries."""
    timeout_ms = int(round(timeout_sec * 1000))
    eff_provider = str(provider_name or "").strip().lower()

    if client_override is None:
        if eff_provider in ("deterministic", "none", "mock_override", ""):
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason="LLM_DISABLED", sdk_timeout_ms=timeout_ms,
            )
        if eff_provider == "ollama":
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason="PROVIDER_OLLAMA_UNVERIFIED_OPTIONAL", sdk_timeout_ms=timeout_ms,
            )
        if eff_provider != "gemini":
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason=f"PROVIDER_{eff_provider.upper()}_UNSUPPORTED", sdk_timeout_ms=timeout_ms,
            )

        eff_model = (
            model_name
            if (model_name and model_name != "mock_v221")
            else (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL)
        )
        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason="MISSING_GEMINI_API_KEY", sdk_timeout_ms=timeout_ms,
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason="MISSING_GEMINI_SDK", sdk_timeout_ms=timeout_ms,
            )
    else:
        eff_model = model_name or "mock_v221"

    f_src = finality_prov.finality_source if finality_prov else "UNKNOWN"
    prompt = build_structured_prompt_v221(
        symbol=symbol, as_of_date=as_of_date, prediction=prediction, prob_up_cal=prob_up_cal,
        confidence_tier=confidence_tier, abstain_recommended=abstain_recommended,
        risk=risk, supporting=supporting, conflicting=conflicting,
        price_prov=price_prov, finality_prov=finality_prov,
        prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
    )

    if client_override is None:
        try:
            http_opts = build_gemini_http_options(timeout_sec=timeout_sec)
            client = genai.Client(api_key=api_key, http_options=http_opts)
        except Exception as exc:
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason=f"PROVIDER_INIT_ERROR:{type(exc).__name__}",
                latency_ms=0.0, sdk_timeout_ms=timeout_ms,
            )

        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=eff_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=build_gemini_response_schema_v221(),
                ),
            )
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            raw = _extract_non_thought_text(resp)
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason=_classify_provider_error(exc),
                latency_ms=latency, sdk_timeout_ms=timeout_ms,
            )
        out_provider = "gemini"
    else:
        t0 = time.perf_counter()
        try:
            raw = client_override(prompt)
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            return build_deterministic_interpretation_v221(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
                fallback_reason=_classify_provider_error(exc),
                latency_ms=latency, sdk_timeout_ms=timeout_ms,
            )
        out_provider = provider_name

    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return build_deterministic_interpretation_v221(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
            prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
            fallback_reason="EMPTY_PROVIDER_RESPONSE",
            grounding_errors=["EMPTY_PROVIDER_RESPONSE"],
            latency_ms=latency, sdk_timeout_ms=timeout_ms,
        )

    ok_plan, plan, plan_errs = validate_structured_plan_v221(
        raw,
        prediction=prediction,
        confidence_tier=confidence_tier,
        abstain_recommended=abstain_recommended,
        risk=risk,
        supporting=supporting,
        conflicting=conflicting,
        price_prov=price_prov,
        finality_prov=finality_prov,
        prob_flat_raw_diag=prob_flat_raw_diag,
        feed_complete=feed_complete,
    )
    if not ok_plan or plan is None:
        is_bad_json = any(e.startswith("INVALID_JSON:") for e in plan_errs)
        return build_deterministic_interpretation_v221(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
            prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
            fallback_reason="MALFORMED_JSON" if is_bad_json else "STRUCTURED_PLAN_VALIDATION_FAILED",
            grounding_errors=plan_errs,
            latency_ms=latency, sdk_timeout_ms=timeout_ms,
        )

    en, ar = render_bilingual_explanation_v221(
        plan,
        symbol=symbol,
        as_of_date=as_of_date,
        prediction=prediction,
        prob_up_cal=prob_up_cal,
        confidence_tier=confidence_tier,
        abstain_recommended=abstain_recommended,
        risk=risk,
        supporting=supporting,
        conflicting=conflicting,
        price_prov=price_prov,
        finality_prov=finality_prov,
        prob_flat_raw_diag=prob_flat_raw_diag,
        feed_complete=feed_complete,
    )
    cited_refs = list(plan.selected_supporting_refs) + list(plan.selected_conflicting_refs)
    ok_audit, audit_errs = audit_rendered_text_v221(
        en, ar, cited_refs, prob_up_cal, risk, supporting, conflicting,
        finality_source=f_src, prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
    )
    if not ok_audit:
        return build_deterministic_interpretation_v221(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            abstain_recommended=abstain_recommended, price_prov=price_prov, finality_prov=finality_prov,
            prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
            fallback_reason="POST_RENDER_AUDIT_FAILED",
            grounding_errors=audit_errs,
            latency_ms=latency, sdk_timeout_ms=timeout_ms,
        )

    return InterpretationOutputV21(
        source="llm",
        provider=out_provider,
        model=eff_model,
        summary_en=en,
        summary_ar=ar,
        grounding_passed=True,
        grounding_errors=[],
        fallback_reason=None,
        latency_ms=latency,
        sdk_timeout_ms=timeout_ms,
        sdk_retry_attempts=0,
    )
