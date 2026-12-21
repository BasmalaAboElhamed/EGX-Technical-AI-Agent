"""
Technical Agent V2 LLM Interpreter (Gemini Primary via `google-genai==1.75.0`).
- Zero automatic retries, zero silent provider/model switching, zero secret exposure.
- Ollama marked UNVERIFIED_OPTIONAL (used only when explicitly requested).
- Fail-closed grounding validator falls back deterministically without mutating outputs.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from ..schemas import EvidenceItem, InterpretationOutput, TechnicalRiskAssessment
from .grounding_v2 import validate_interpretation_grounding

from dataclasses import dataclass

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


@dataclass
class BatchLLMBudgetConfig:
    """Bounded LLM execution policy matching V1 operational safeguards."""
    max_concurrency: int = 1
    max_llm_symbols: int = 25
    max_batch_seconds: float = 120.0
    max_retries: int = 0
    trip_on_429: bool = True


class BatchLLMBudgetController:
    """Tracks per-batch LLM symbol budget, elapsed wall-clock deadline, and 429 breaker."""
    def __init__(self, config: Optional[BatchLLMBudgetConfig] = None):
        self.config = config or BatchLLMBudgetConfig()
        self.start_ts = time.monotonic()
        self.attempts_used = 0
        self.circuit_open_429 = False
        self.skipped_budget = 0
        self.skipped_deadline = 0
        self.skipped_circuit = 0

    def allow_call(self) -> tuple[bool, Optional[str]]:
        if self.circuit_open_429:
            self.skipped_circuit += 1
            return False, "LLM_CIRCUIT_OPEN_429"
        if self.attempts_used >= self.config.max_llm_symbols:
            self.skipped_budget += 1
            return False, "LLM_BATCH_BUDGET_EXHAUSTED"
        if (time.monotonic() - self.start_ts) >= self.config.max_batch_seconds:
            self.skipped_deadline += 1
            return False, "LLM_BATCH_DEADLINE_EXCEEDED"
        self.attempts_used += 1
        return True, None

    def record_outcome(self, fallback_reason: Optional[str]) -> None:
        if not self.config.trip_on_429 or not fallback_reason:
            return
        low = fallback_reason.lower()
        if "429" in low or "ratelimit" in low or "resourceexhausted" in low or "quota" in low:
            self.circuit_open_429 = True

    def stats(self) -> dict[str, Any]:
        return {
            "attempts_used": self.attempts_used,
            "max_llm_symbols": self.config.max_llm_symbols,
            "max_batch_seconds": self.config.max_batch_seconds,
            "max_concurrency": self.config.max_concurrency,
            "max_retries": self.config.max_retries,
            "circuit_open_429": self.circuit_open_429,
            "skipped_budget": self.skipped_budget,
            "skipped_deadline": self.skipped_deadline,
            "skipped_circuit": self.skipped_circuit,
        }


def build_deterministic_interpretation(
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessment,
    supporting: list[EvidenceItem],
    conflicting: list[EvidenceItem],
    fallback_reason: Optional[str] = None,
    grounding_errors: Optional[list[str]] = None,
) -> InterpretationOutput:
    p_dir = prob_up_cal if prediction == "UP" else (1.0 - prob_up_cal)
    sup_ids = ", ".join(e.ref_id for e in supporting[:2]) or "none"
    conf_ids = ", ".join(e.ref_id for e in conflicting[:2]) or "none"

    en = (
        f"For {symbol} on {as_of_date}, Technical Agent v2.0 predicts {prediction} "
        f"(conditional P(UP | non-flat) {prob_up_cal*100:.2f}%, direction probability {p_dir*100:.2f}%, "
        f"confidence tier {confidence_tier}). Heuristic technical risk is {risk.total_score:.2f}/100 ({risk.category}), "
        f"not a probability of loss. Supporting evidence: {sup_ids}. Conflicting evidence: {conf_ids}."
    )
    ar = (
        f"لسهم {symbol} بتاريخ {as_of_date}، يتوقع الوكيل الفني v2.0 اتجاه {prediction} "
        f"(احتمال الصعود الشرطي P(UP | non-flat) المعاير {prob_up_cal*100:.2f}%، ومستوى الثقة {confidence_tier}). "
        f"درجة المخاطر الفنية الاسترشادية {risk.total_score:.2f}/100 ({risk.category}) وليست احتمال خسارة. "
        f"الأدلة الداعمة: {sup_ids}. الأدلة المعارضة: {conf_ids}."
    )
    return InterpretationOutput(
        source="deterministic_fallback",
        provider="deterministic",
        model="template_v2",
        summary_en=en,
        summary_ar=ar,
        grounding_passed=True if not grounding_errors else False,
        grounding_errors=list(grounding_errors or []),
        fallback_reason=fallback_reason,
        latency_ms=0.0,
    )


def interpret_with_llm(
    *,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessment,
    supporting: list[EvidenceItem],
    conflicting: list[EvidenceItem],
    provider: str = "gemini",
    model: Optional[str] = None,
    timeout_sec: float = 30.0,
    client_override: Any = None,
) -> InterpretationOutput:
    """Single-attempt grounded EN/AR interpretation; falls back cleanly on any error."""
    if provider != "gemini":
        return build_deterministic_interpretation(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            fallback_reason=f"PROVIDER_{provider.upper()}_UNVERIFIED_OPTIONAL",
        )

    eff_model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    api_key = os.environ.get("GEMINI_API_KEY")
    if client_override is None and not api_key:
        return build_deterministic_interpretation(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            fallback_reason="MISSING_GEMINI_API_KEY",
        )

    prompt = (
        "Explain this EGX Technical Agent v2.0 result in JSON with keys: "
        '{"summary_en":"...","summary_ar":"...","cited_refs":["SUP:..."]}. '
        "Do NOT give BUY/HOLD/SELL advice. Use ONLY the provided numbers and exact ref_ids.\n"
        + json.dumps({
            "symbol": symbol, "as_of_date": as_of_date, "prediction": prediction,
            "prob_up_calibrated_pct": round(prob_up_cal * 100.0, 2),
            "confidence_tier": confidence_tier,
            "heuristic_risk_score": risk.total_score,
            "risk_category": risk.category,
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
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_sec * 1000)))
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

        ok, errs = validate_interpretation_grounding(en, ar, refs, prob_up_cal, risk.total_score, supporting, conflicting)
        if not ok:
            return build_deterministic_interpretation(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                fallback_reason="GROUNDING_VALIDATION_FAILED", grounding_errors=errs,
            )
        return InterpretationOutput(
            source="llm", provider="gemini", model=eff_model,
            summary_en=en, summary_ar=ar, grounding_passed=True,
            grounding_errors=[], fallback_reason=None, latency_ms=latency,
        )
    except Exception as exc:
        msg = f"{type(exc).__name__}:{str(exc)[:80]}"
        code = "HTTP_429_RATE_LIMIT" if ("429" in msg or "rate" in msg.lower() or "quota" in msg.lower() or "resourceexhausted" in msg.lower()) else f"PROVIDER_ERROR:{type(exc).__name__}"
        return build_deterministic_interpretation(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            fallback_reason=code,
        )
