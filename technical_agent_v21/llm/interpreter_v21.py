"""
Technical Agent V2.1 LLM Interpreter (Gemini Primary via `google-genai==1.75.0`).

Verified transport-level safeguards:
  - `types.HttpOptions(timeout=int(timeout_sec * 1000), retry_options=types.HttpRetryOptions(attempts=1))`
  - Exactly 1 attempt (0 automatic retries), 30s default timeout.
  - Excludes thought parts from structured JSON extraction.
  - Zero secret exposure, zero silent provider/model switching.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from technical_agent_v2.llm.interpreter_v2 import BatchLLMBudgetConfig, BatchLLMBudgetController  # noqa: F401
from ..schemas import EvidenceItemV21, InterpretationOutputV21, TechnicalRiskAssessmentV21
from .grounding_v21 import validate_interpretation_grounding_v21

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_RETRY_ATTEMPTS = 1  # 1 total attempt = 0 retries!


def build_gemini_http_options(timeout_sec: float = DEFAULT_TIMEOUT_SEC):
    """Build verified `google.genai.types.HttpOptions` with explicit timeout & 0 retries."""
    from google.genai import types
    timeout_ms = int(timeout_sec * 1000)
    return types.HttpOptions(
        timeout=timeout_ms,
        retry_options=types.HttpRetryOptions(attempts=DEFAULT_RETRY_ATTEMPTS),
    )


def build_deterministic_interpretation_v21(
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessmentV21,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    *,
    prob_flat_raw_diag: Optional[float] = None,
    fallback_reason: Optional[str] = None,
    grounding_errors: Optional[list[str]] = None,
    sdk_timeout_ms: Optional[int] = None,
    sdk_retry_attempts: Optional[int] = None,
) -> InterpretationOutputV21:
    p_dir = prob_up_cal if prediction == "UP" else (1.0 - prob_up_cal)
    sup_ids = ", ".join(e.ref_id for e in supporting[:2]) or "none"
    conf_ids = ", ".join(e.ref_id for e in conflicting[:2]) or "none"
    flat_note_en = (
        f" Raw uncalibrated P(FLAT) diagnostic is {prob_flat_raw_diag*100:.2f}% (not calibrated)."
        if prob_flat_raw_diag is not None else ""
    )
    flat_note_ar = (
        f" تشخيص احتمال الثبات الخام غير المعاير {prob_flat_raw_diag*100:.2f}% (غير معاير)."
        if prob_flat_raw_diag is not None else ""
    )
    en = (
        f"For {symbol} on {as_of_date}, Technical Agent v2.1 predicts {prediction} "
        f"(conditional P(UP | non-flat) {prob_up_cal*100:.2f}%, direction probability {p_dir*100:.2f}%, "
        f"confidence tier {confidence_tier}). Heuristic 6-dim technical risk is {risk.total_score:.2f}/100 ({risk.category}, "
        f"v2.0 legacy={risk.v20_legacy_category_mapping}), not a probability of loss.{flat_note_en} "
        f"Supporting evidence: {sup_ids}. Conflicting evidence: {conf_ids}."
    )
    ar = (
        f"لسهم {symbol} بتاريخ {as_of_date}، يتوقع الوكيل الفني v2.1 اتجاه {prediction} "
        f"(احتمال الصعود الشرطي P(UP | non-flat) المعاير {prob_up_cal*100:.2f}%، ومستوى الثقة {confidence_tier}). "
        f"درجة المخاطر الفنية الاسترشادية السداسية {risk.total_score:.2f}/100 ({risk.category}) وليست احتمال خسارة.{flat_note_ar} "
        f"الأدلة الداعمة: {sup_ids}. الأدلة المعارضة: {conf_ids}."
    )
    return InterpretationOutputV21(
        source="deterministic_fallback",
        provider="deterministic",
        model="template_v21",
        summary_en=en,
        summary_ar=ar,
        grounding_passed=True if not grounding_errors else False,
        grounding_errors=list(grounding_errors or []),
        fallback_reason=fallback_reason,
        latency_ms=0.0,
        sdk_timeout_ms=sdk_timeout_ms,
        sdk_retry_attempts=sdk_retry_attempts,
    )


def interpret_with_llm_v21(
    *,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessmentV21,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    prob_flat_raw_diag: Optional[float] = None,
    provider: str = "gemini",
    model: Optional[str] = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    client_override: Any = None,
) -> InterpretationOutputV21:
    """Single-attempt grounded EN/AR interpretation with verified timeout & 0 retries."""
    timeout_ms = int(timeout_sec * 1000)
    if provider != "gemini":
        return build_deterministic_interpretation_v21(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            prob_flat_raw_diag=prob_flat_raw_diag,
            fallback_reason=f"PROVIDER_{provider.upper()}_UNVERIFIED_OPTIONAL",
            sdk_timeout_ms=timeout_ms, sdk_retry_attempts=DEFAULT_RETRY_ATTEMPTS,
        )

    eff_model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    api_key = os.environ.get("GEMINI_API_KEY")
    if client_override is None and not api_key:
        return build_deterministic_interpretation_v21(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            prob_flat_raw_diag=prob_flat_raw_diag,
            fallback_reason="MISSING_GEMINI_API_KEY",
            sdk_timeout_ms=timeout_ms, sdk_retry_attempts=DEFAULT_RETRY_ATTEMPTS,
        )

    prompt = (
        "Explain this EGX Technical Agent v2.1 result strictly in JSON with keys: "
        '{"summary_en":"...","summary_ar":"...","cited_refs":["SUP:..."]}. '
        "Rules: (1) Do NOT give BUY/HOLD/SELL advice. "
        "(2) Describe prob_up_calibrated_pct explicitly as conditional P(UP | non-flat). "
        "(3) Describe heuristic_risk_score as heuristic technical risk, NOT probability of loss. "
        "(4) Describe prob_flat_raw_diag_pct (if present) as raw/uncalibrated diagnostic. "
        "(5) Use ONLY the provided numbers and exact ref_ids.\n"
        + json.dumps({
            "symbol": symbol,
            "as_of_date": as_of_date,
            "prediction": prediction,
            "probability_semantics": "P(UP | non-flat)",
            "prob_up_calibrated_pct": round(prob_up_cal * 100.0, 2),
            "confidence_tier": confidence_tier,
            "prob_flat_raw_diag_pct": None if prob_flat_raw_diag is None else round(prob_flat_raw_diag * 100.0, 2),
            "prob_flat_is_calibrated": False,
            "heuristic_risk_score": risk.total_score,
            "risk_category": risk.category,
            "risk_dimensions": [d.model_dump() for d in risk.dimensions],
            "supporting": [e.model_dump() for e in supporting],
            "conflicting": [e.model_dump() for e in conflicting],
        })
    )
    t0 = time.perf_counter()
    try:
        if client_override is not None:
            raw_text = client_override(prompt)
        else:
            from google import genai
            from google.genai import types
            http_opts = build_gemini_http_options(timeout_sec=timeout_sec)
            client = genai.Client(api_key=api_key, http_options=http_opts)
            resp = client.models.generate_content(
                model=eff_model,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            parts = []
            for cand in getattr(resp, "candidates", []) or []:
                for part in getattr(getattr(cand, "content", None), "parts", []) or []:
                    if not getattr(part, "thought", False) and getattr(part, "text", None):
                        parts.append(part.text)
            raw_text = "".join(parts)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        payload = json.loads(raw_text)
        en = str(payload.get("summary_en", ""))
        ar = str(payload.get("summary_ar", ""))
        refs = [str(r) for r in (payload.get("cited_refs") or [])]

        ok, errs = validate_interpretation_grounding_v21(
            en, ar, refs, prob_up_cal, risk, supporting, conflicting,
            prob_flat_raw_diag=prob_flat_raw_diag,
        )
        if not ok:
            return build_deterministic_interpretation_v21(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                prob_flat_raw_diag=prob_flat_raw_diag,
                fallback_reason="GROUNDING_VALIDATION_FAILED", grounding_errors=errs,
                sdk_timeout_ms=timeout_ms, sdk_retry_attempts=DEFAULT_RETRY_ATTEMPTS,
            )
        return InterpretationOutputV21(
            source="llm", provider="gemini", model=eff_model,
            summary_en=en, summary_ar=ar, grounding_passed=True,
            grounding_errors=[], fallback_reason=None, latency_ms=latency,
            sdk_timeout_ms=timeout_ms, sdk_retry_attempts=DEFAULT_RETRY_ATTEMPTS,
        )
    except Exception as exc:
        msg = f"{type(exc).__name__}:{str(exc)[:80]}"
        code = "HTTP_429_RATE_LIMIT" if ("429" in msg or "rate" in msg.lower() or "quota" in msg.lower() or "resourceexhausted" in msg.lower()) else f"PROVIDER_ERROR:{type(exc).__name__}"
        return build_deterministic_interpretation_v21(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            prob_flat_raw_diag=prob_flat_raw_diag,
            fallback_reason=code,
            sdk_timeout_ms=timeout_ms, sdk_retry_attempts=DEFAULT_RETRY_ATTEMPTS,
        )
