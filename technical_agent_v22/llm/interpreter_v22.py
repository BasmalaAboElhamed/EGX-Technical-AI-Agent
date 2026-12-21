"""
V2.2 Deterministic Bilingual Interpreter & Mockable Grounded LLM Wrapper.
Zero real Gemini/Ollama calls during Gate 3D.2; preserves frozen Gemini provider path untouched.
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from technical_agent_v2.llm.interpreter_v2 import BatchLLMBudgetConfig, BatchLLMBudgetController  # noqa: F401
from technical_agent_v21.schemas import EvidenceItemV21, InterpretationOutputV21

from ..schemas import FinalityProvenanceMetadataV22, PriceProvenanceMetadataV22, TechnicalRiskAssessmentV22
from .grounding_v22 import validate_interpretation_grounding_v22


def build_deterministic_interpretation_v22(
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    *,
    price_prov: Optional[PriceProvenanceMetadataV22] = None,
    finality_prov: Optional[FinalityProvenanceMetadataV22] = None,
    prob_flat_raw_diag: Optional[float] = None,
    fallback_reason: Optional[str] = None,
    grounding_errors: Optional[list[str]] = None,
) -> InterpretationOutputV21:
    p_dir = prob_up_cal if prediction == "UP" else (1.0 - prob_up_cal)
    sup_ids = ", ".join(e.ref_id for e in supporting[:2]) or "none"
    conf_ids = ", ".join(e.ref_id for e in conflicting[:2]) or "none"
    f_src = finality_prov.finality_source if finality_prov else "UNKNOWN"
    elig = finality_prov.eligibility_tier if finality_prov else "EXCLUDED"
    pq = price_prov.price_quality_state if price_prov else "UNVERIFIED"

    fin_en = (
        f"Finality source is {f_src} (eligibility={elig}; official exchange finality NOT verified)."
        if f_src != "EXCHANGE_VERIFIED"
        else f"Finality source is {f_src} (eligibility={elig})."
    )
    fin_ar = (
        f"مصدر النهائية هو {f_src} (الأهلية={elig}؛ النهائية الرسمية للبورصة غير موثقة)."
        if f_src != "EXCHANGE_VERIFIED"
        else f"مصدر النهائية هو {f_src} (الأهلية={elig})."
    )
    flat_en = (
        f" Raw uncalibrated P(FLAT) diagnostic is {prob_flat_raw_diag*100:.2f}% (not calibrated)."
        if prob_flat_raw_diag is not None else ""
    )
    flat_ar = (
        f" تشخيص احتمال الثبات الخام غير المعاير {prob_flat_raw_diag*100:.2f}% (غير معاير)."
        if prob_flat_raw_diag is not None else ""
    )
    en = (
        f"For {symbol} on {as_of_date}, Technical Agent v2.2 predicts {prediction} "
        f"(conditional P(UP | non-flat) {prob_up_cal*100:.2f}%, direction probability {p_dir*100:.2f}%, "
        f"confidence tier {confidence_tier}). Heuristic 6-dim technical risk is {risk.total_score:.2f}/100 "
        f"({risk.category}, policy={risk.risk_policy_version}, finality_penalty=+{risk.finality_penalty_applied:.1f}), "
        f"NOT a probability of loss. Price quality: {pq} (official close semantics unverified). "
        f"{fin_en} Independent exchange-feed completeness is unverified (feed_complete=None).{flat_en} "
        f"Supporting: {sup_ids}. Conflicting: {conf_ids}."
    )
    ar = (
        f"لسهم {symbol} بتاريخ {as_of_date}، يتوقع الوكيل الفني v2.2 اتجاه {prediction} "
        f"(احتمال الصعود الشرطي P(UP | non-flat) المعاير {prob_up_cal*100:.2f}%، ومستوى الثقة {confidence_tier}). "
        f"درجة المخاطر الفنية الاسترشادية السداسية {risk.total_score:.2f}/100 ({risk.category}) وليست احتمال خسارة. "
        f"جودة السعر: {pq} (دلالة سعر الإغلاق الرسمي غير موثقة). {fin_ar} "
        f"اكتمال التغذية المستقلة للبورصة غير موثق.{flat_ar} "
        f"الداعمة: {sup_ids}. المعارضة: {conf_ids}."
    )
    return InterpretationOutputV21(
        source="deterministic_fallback",
        provider="deterministic",
        model="template_v22",
        summary_en=en,
        summary_ar=ar,
        grounding_passed=True if not grounding_errors else False,
        grounding_errors=list(grounding_errors or []),
        fallback_reason=fallback_reason,
        latency_ms=0.0,
    )


def interpret_with_mocked_llm_v22(
    *,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    price_prov: Optional[PriceProvenanceMetadataV22] = None,
    finality_prov: Optional[FinalityProvenanceMetadataV22] = None,
    prob_flat_raw_diag: Optional[float] = None,
    client_override: Any = None,
) -> InterpretationOutputV21:
    """Grounded explanation runner supporting local mock `client_override` ONLY (zero external calls)."""
    f_src = finality_prov.finality_source if finality_prov else "UNKNOWN"
    if client_override is None:
        return build_deterministic_interpretation_v22(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            price_prov=price_prov, finality_prov=finality_prov,
            prob_flat_raw_diag=prob_flat_raw_diag, fallback_reason="LLM_DISABLED",
        )
    t0 = time.perf_counter()
    try:
        prompt = json.dumps({
            "symbol": symbol, "as_of_date": as_of_date, "prediction": prediction,
            "prob_up_calibrated_pct": round(prob_up_cal * 100.0, 2),
            "risk_score": risk.total_score, "finality_source": f_src,
            "price_quality": price_prov.price_quality_state if price_prov else "UNKNOWN",
            "supporting": [e.model_dump() for e in supporting],
            "conflicting": [e.model_dump() for e in conflicting],
        })
        raw = client_override(prompt)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        payload = json.loads(raw)
        en = str(payload.get("summary_en", ""))
        ar = str(payload.get("summary_ar", ""))
        refs = [str(r) for r in (payload.get("cited_refs") or [])]
        ok, errs = validate_interpretation_grounding_v22(
            en, ar, refs, prob_up_cal, risk, supporting, conflicting,
            finality_source=f_src, prob_flat_raw_diag=prob_flat_raw_diag,
        )
        if not ok:
            return build_deterministic_interpretation_v22(
                symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
                price_prov=price_prov, finality_prov=finality_prov,
                prob_flat_raw_diag=prob_flat_raw_diag,
                fallback_reason="GROUNDING_VALIDATION_FAILED", grounding_errors=errs,
            )
        return InterpretationOutputV21(
            source="llm", provider="mock_override", model="mock_v22",
            summary_en=en, summary_ar=ar, grounding_passed=True,
            grounding_errors=[], fallback_reason=None, latency_ms=latency,
        )
    except Exception as exc:
        return build_deterministic_interpretation_v22(
            symbol, as_of_date, prediction, prob_up_cal, confidence_tier, risk, supporting, conflicting,
            price_prov=price_prov, finality_prov=finality_prov,
            prob_flat_raw_diag=prob_flat_raw_diag,
            fallback_reason=f"PROVIDER_ERROR:{type(exc).__name__}",
        )
