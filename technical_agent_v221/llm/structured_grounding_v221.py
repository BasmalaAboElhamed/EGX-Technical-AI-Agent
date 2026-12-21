"""
Constrained Structured Grounding Validator & Deterministic Bilingual Renderer (V2.2.1).

Architecture:
  1. LLM emits ONLY `StructuredExplanationPlanV221` (`extra="forbid"`): NO free-text prose fields.
  2. `validate_structured_plan_v221` enforces:
       - valid JSON object, zero unknown/legacy free-text keys (`summary_en`, `summary_ar`, etc.)
       - exact direction match against authoritative `prediction`
       - exact polarity-checked evidence reference subsets (no duplicates, <= MAX_REFS_PER_BUCKET,
         non-empty when authoritative bucket is non-empty)
       - state-gated `explanation_pattern` validity
       - mandatory & disallowed `caution_patterns` derived strictly from authoritative state
  3. `render_bilingual_explanation_v221` renders distinct, fluent English & Arabic explanations
     purely from authoritative numbers/dates/units/symbols/evidence items and the validated plan.
  4. `audit_rendered_text_v221` provides defense-in-depth post-render auditing AND evaluates
     legacy free-text strings (blocking paraphrased finality, loss-probability, feed-completeness,
     uncalibrated-flat, and investment-advice misrepresentations across English & Arabic).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import ValidationError

from technical_agent_v21.schemas import EvidenceItemV21
from technical_agent_v22.llm.grounding_v22 import validate_interpretation_grounding_v22
from technical_agent_v22.schemas import (
    FinalityProvenanceMetadataV22,
    PriceProvenanceMetadataV22,
    TechnicalRiskAssessmentV22,
)

from ..schemas import (
    CautionPatternV221,
    ExplanationPatternV221,
    StructuredExplanationPlanV221,
)

MAX_REFS_PER_BUCKET = 3

FORBIDDEN_FREE_TEXT_KEYS = frozenset({
    "summary_en",
    "summary_ar",
    "text",
    "prose",
    "commentary",
    "notes",
    "explanation",
    "message",
    "narrative",
    "disclaimer",
    "cited_refs",
})

# ── Defense-in-depth EN/AR semantic audit patterns (used AFTER structural gating) ──

_NEG_EN_PREFIX_RE = re.compile(
    r"(?:\b(?:not|never|neither|no|nor|without|unverified|unconfirmed|not\s+a|not\s+officially|not\s+independently)\b(?:\s+\w+){0,3}\s*)$",
    re.IGNORECASE,
)
_NEG_AR_PREFIX_RE = re.compile(
    r"(?:(?:غير|ليس|ليست|لا\s+يمثل|لا\s+تمثل|دون|بدون|لم\s+يتم)\s*(?:\S+\s+){0,2})$"
)
_NEG_AR_SUFFIX_RE = re.compile(
    r"^\s*(?:غير\s+(?:موثق|موثقة|مؤكد|مؤكدة|معتمد|معتمدة|معاير|معايرة|مكتمل|مكتملة))"
)

_FINALITY_CLAIM_EN_RE = re.compile(
    r"\b("
    r"officially\s+confirmed(?:\s+by\s+the\s+(?:egx|exchange))?|"
    r"confirmed\s+by\s+the\s+(?:egx|exchange)|"
    r"officially\s+finalized(?:\s+by\s+the\s+(?:egx|exchange))?|"
    r"official\s+closing\s+price\s+(?:is\s+)?(?:confirmed|verified|finalized)|"
    r"closing\s+price\s+(?:was|is)\s+(?:officially\s+)?(?:confirmed|verified|certified|finalized)|"
    r"exchange[- ]verified\s+(?:finality|close|closing)|"
    r"authoritative\s+(?:egx|exchange)\s+(?:close|finality)|"
    r"certified\s+(?:final\s+)?by\s+the\s+(?:egx|exchange)|"
    r"settled\s+officially\s+by\s+the\s+(?:egx|exchange)|"
    r"official\s+final\s+close\s+(?:verified|confirmed)"
    r")\b",
    re.IGNORECASE,
)

_FINALITY_CLAIM_AR_RE = re.compile(
    r"(?:"
    r"معتمد\s+بشكل\s+رسمي\s+من\s+(?:إدارة\s+)?البورصة|"
    r"مؤكد\s+رسمي(?:اً|ًا|ا)?\s+من\s+(?:إدارة\s+)?البورصة|"
    r"موثق\s+رسمي(?:اً|ًا|ا)?\s+من\s+(?:إدارة\s+)?البورصة|"
    r"نهائي\s+رسمي\s+مؤكد\s+من\s+البورصة|"
    r"إغلاق\s+نهائي\s+(?:رسمي|معتمد|مؤكد)|"
    r"إغلاق\s+معتمد\s+من\s+(?:إدارة\s+)?البورصة|"
    r"أكدت\s+(?:إدارة\s+)?البورصة\s+(?:سعر\s+)?الإغلاق|"
    r"صادقت\s+(?:إدارة\s+)?البورصة|"
    r"السعر\s+نهائي\s+ومعتمد\s+من\s+البورصة"
    r")"
)

_LOSS_PROB_CLAIM_EN_RE = re.compile(
    r"\b("
    r"probability\s+of\s+(?:financial\s+)?loss|"
    r"chance\s+of\s+(?:financial\s+)?los(?:s|ing)|"
    r"likelihood\s+of\s+(?:financial\s+)?los(?:s|ing)|"
    r"expected\s+loss\s+probability|"
    r"risk\s+of\s+losing\s+(?:money|capital)|"
    r"probability\s+that\s+(?:you|investors?)\s+(?:will\s+)?lose|"
    r"percent\s+chance\s+of\s+loss|"
    r"loss\s+probability\s+is"
    r")\b",
    re.IGNORECASE,
)

_LOSS_PROB_CLAIM_AR_RE = re.compile(
    r"(?:"
    r"احتمال(?:ية)?\s+(?:ال)?خسارة(?:\s+(?:ال)?مالية)?|"
    r"فرصة\s+(?:لل)?خسارة(?:\s+(?:ال)?مالية)?|"
    r"احتمال\s+فقدان\s+(?:رأس\s+المال|الأموال)|"
    r"نسبة\s+احتمال\s+(?:ال)?خسارة"
    r")"
)

_FEED_COMPLETE_EN_RE = re.compile(
    r"\b("
    r"exchange\s+feed\s+is\s+(?:100%\s+)?complete|"
    r"feed\s+completeness\s+(?:is\s+)?(?:verified|confirmed)|"
    r"all\s+(?:egx|exchange)\s+symbols\s+(?:were\s+)?(?:completely\s+)?received|"
    r"complete\s+market\s+feed\s+(?:verified|confirmed)|"
    r"full\s+exchange\s+coverage\s+(?:verified|confirmed)"
    r")\b",
    re.IGNORECASE,
)

_FEED_COMPLETE_AR_RE = re.compile(
    r"(?:"
    r"التغذية\s+مكتملة\s+وموثقة|"
    r"اكتمال\s+(?:كامل\s+)?للتغذية\s+من\s+البورصة|"
    r"جميع\s+أسهم\s+البورصة\s+(?:مكتملة|وصلت\s+بالكامل)|"
    r"تغطية\s+السوق\s+كاملة\s+ومؤكدة"
    r")"
)

_EXT_ADVICE_EN_RE = re.compile(
    r"\b("
    r"strong\s+buy|strong\s+sell|accumulate\s+shares|liquidate\s+position|"
    r"take\s+profit|enter\s+(?:a\s+)?(?:long|short)|go\s+(?:long|short)|"
    r"add\s+to\s+(?:your\s+)?portfolio|exit\s+(?:the\s+|your\s+)?position|"
    r"reduce\s+exposure|guaranteed\s+(?:return|profit|gain)|risk[- ]free|"
    r"recommended\s+(?:entry|exit|allocation|position)|you\s+should\s+(?:buy|sell|invest|exit)|"
    r"definitely\s+will\s+(?:rise|fall|rally|drop)|certain\s+to\s+(?:rise|fall)|"
    r"price\s+target"
    r")\b",
    re.IGNORECASE,
)

_EXT_ADVICE_AR_RE = re.compile(
    r"(?:"
    r"نوصي\s+ب?(?:ال)?(?:شراء|بيع|تجميع|تخفيف|خروج|دخول)|"
    r"ينصح\s+ب?(?:ال)?(?:شراء|بيع|تجميع|تخفيف|خروج|دخول)|"
    r"يجب\s+(?:عليك\s+)?(?:شراء|بيع|الدخول|الخروج)|"
    r"سعر\s+مستهدف|عائد\s+مضمون|ربح\s+مضمون|بدون\s+مخاطر|"
    r"مؤكد\s+(?:أن\s+السهم\s+)?(?:سيرتفع|سينخفض)|"
    r"فرصة\s+شراء|توصية\s+استثمارية|تخصيص\s+محفظة"
    r")"
)

_CALIBRATED_FLAT_EN_RE = re.compile(
    r"\bcalibrated\s+(?:p\s*\(\s*flat\s*\)|flat\s+probability\b)",
    re.IGNORECASE,
)
_CALIBRATED_FLAT_AR_RE = re.compile(
    r"احتمال\s+(?:ال)?ثبات\s+(?:ال)?معاير"
)


def _has_unnegated_match(pattern: re.Pattern[str], text: str, *, arabic: bool = False) -> bool:
    for m in pattern.finditer(text):
        before = text[max(0, m.start() - 45):m.start()]
        after = text[m.end():min(len(text), m.end() + 30)]
        if arabic:
            if _NEG_AR_PREFIX_RE.search(before) or _NEG_AR_SUFFIX_RE.search(after):
                continue
        else:
            if _NEG_EN_PREFIX_RE.search(before):
                continue
        return True
    return False


def compute_caution_policy_v221(
    *,
    risk: TechnicalRiskAssessmentV22,
    price_prov: Optional[PriceProvenanceMetadataV22],
    finality_prov: Optional[FinalityProvenanceMetadataV22],
    confidence_tier: str,
    abstain_recommended: bool,
    prob_flat_raw_diag: Optional[float],
    feed_complete: Optional[bool],
) -> tuple[set[str], set[str]]:
    """Return `(mandatory_cautions, allowed_cautions)` derived strictly from authoritative state."""
    mandatory: set[str] = {"heuristic_risk_caution", "conditional_prob_caution"}
    allowed: set[str] = set(mandatory)

    if price_prov is None or not price_prov.official_close_semantics_verified:
        mandatory.add("unverified_close_caution")
        allowed.add("unverified_close_caution")

    if finality_prov is None or finality_prov.finality_source != "EXCHANGE_VERIFIED":
        mandatory.add("temporal_finality_caution")
        allowed.add("temporal_finality_caution")

    if feed_complete is not True:
        mandatory.add("feed_completeness_caution")
        allowed.add("feed_completeness_caution")

    if prob_flat_raw_diag is not None:
        mandatory.add("uncalibrated_flat_caution")
        allowed.add("uncalibrated_flat_caution")

    if confidence_tier == "LOW" or abstain_recommended:
        allowed.add("low_confidence_caution")

    if risk.category in ("HIGH", "CRITICAL"):
        allowed.add("high_risk_caution")

    return mandatory, allowed


def compute_allowed_patterns_v221(
    *,
    risk: TechnicalRiskAssessmentV22,
    finality_prov: Optional[FinalityProvenanceMetadataV22],
    confidence_tier: str,
    abstain_recommended: bool,
    conflicting: list[EvidenceItemV21],
) -> set[str]:
    allowed: set[str] = {"standard_analytical"}
    if conflicting:
        allowed.add("conflict_focused")
    if abstain_recommended or confidence_tier == "LOW":
        allowed.add("abstain_caution_focused")
    if risk.category in ("HIGH", "CRITICAL") or (
        finality_prov is not None and finality_prov.finality_source != "EXCHANGE_VERIFIED"
    ):
        allowed.add("high_caution_focused")
    return allowed


def build_structured_prompt_v221(
    *,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    abstain_recommended: bool,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    price_prov: Optional[PriceProvenanceMetadataV22],
    finality_prov: Optional[FinalityProvenanceMetadataV22],
    prob_flat_raw_diag: Optional[float] = None,
    feed_complete: Optional[bool] = None,
) -> str:
    mandatory, allowed_cautions = compute_caution_policy_v221(
        risk=risk, price_prov=price_prov, finality_prov=finality_prov,
        confidence_tier=confidence_tier, abstain_recommended=abstain_recommended,
        prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
    )
    allowed_patterns = compute_allowed_patterns_v221(
        risk=risk, finality_prov=finality_prov, confidence_tier=confidence_tier,
        abstain_recommended=abstain_recommended, conflicting=conflicting,
    )
    return json.dumps({
        "instruction": (
            "Return ONLY a JSON object matching StructuredExplanationPlanV221. "
            "No free-text fields (summary_en, summary_ar, notes, prose) are allowed."
        ),
        "symbol": symbol,
        "as_of_date": as_of_date,
        "authoritative_prediction": prediction,
        "prob_up_calibrated_pct": round(prob_up_cal * 100.0, 2),
        "confidence_tier": confidence_tier,
        "abstain_recommended": abstain_recommended,
        "risk_score": risk.total_score,
        "risk_category": risk.category,
        "finality_source": finality_prov.finality_source if finality_prov else "UNKNOWN",
        "price_quality_state": price_prov.price_quality_state if price_prov else "UNKNOWN",
        "feed_complete": feed_complete,
        "allowed_supporting_refs": [e.ref_id for e in supporting],
        "allowed_conflicting_refs": [e.ref_id for e in conflicting],
        "max_refs_per_bucket": MAX_REFS_PER_BUCKET,
        "allowed_evidence_orders": ["supporting_first", "conflicting_first", "balanced"],
        "allowed_explanation_patterns": sorted(allowed_patterns),
        "mandatory_caution_patterns": sorted(mandatory),
        "allowed_caution_patterns": sorted(allowed_cautions),
    }, ensure_ascii=False)


def validate_structured_plan_v221(
    raw_payload: Any,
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
) -> tuple[bool, Optional[StructuredExplanationPlanV221], list[str]]:
    """Strictly validate raw JSON/dict into `StructuredExplanationPlanV221` against authoritative state."""
    errors: list[str] = []

    if isinstance(raw_payload, str):
        try:
            obj = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            return False, None, [f"INVALID_JSON:{exc.msg}"]
    else:
        obj = raw_payload

    if not isinstance(obj, dict):
        return False, None, ["PAYLOAD_NOT_OBJECT"]

    # Explicitly flag legacy / unrestricted free-text keys before Pydantic extra="forbid"
    forbidden_found = sorted(set(obj.keys()) & FORBIDDEN_FREE_TEXT_KEYS)
    if forbidden_found:
        errors.append(f"FREE_TEXT_FIELD_FORBIDDEN:{','.join(forbidden_found)}")

    try:
        plan = StructuredExplanationPlanV221.model_validate(obj)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()))
            etype = err.get("type", "invalid")
            if etype == "extra_forbidden" and loc in FORBIDDEN_FREE_TEXT_KEYS:
                continue  # already recorded with explicit FREE_TEXT_FIELD_FORBIDDEN tag
            errors.append(f"SCHEMA_VALIDATION_ERROR:{loc}:{etype}")
        return False, None, errors

    if errors:
        return False, None, errors

    # 1. Exact direction alignment
    if plan.direction_acknowledged != prediction:
        errors.append(f"DIRECTION_MISMATCH:expected={prediction},got={plan.direction_acknowledged}")

    # 2. Evidence ref selection validation (exact bucket polarity, no duplicates, bounded count)
    sup_ids = {e.ref_id for e in supporting}
    conf_ids = {e.ref_id for e in conflicting}

    if len(plan.selected_supporting_refs) > MAX_REFS_PER_BUCKET:
        errors.append(f"TOO_MANY_REFS:supporting={len(plan.selected_supporting_refs)}>{MAX_REFS_PER_BUCKET}")
    if len(plan.selected_conflicting_refs) > MAX_REFS_PER_BUCKET:
        errors.append(f"TOO_MANY_REFS:conflicting={len(plan.selected_conflicting_refs)}>{MAX_REFS_PER_BUCKET}")

    seen_sup: set[str] = set()
    for ref in plan.selected_supporting_refs:
        if ref in seen_sup:
            errors.append(f"DUPLICATE_REF:{ref}")
        seen_sup.add(ref)
        if ref not in sup_ids:
            errors.append(f"INVALID_OR_POLARITY_MISMATCH_REF:{ref}")

    seen_conf: set[str] = set()
    for ref in plan.selected_conflicting_refs:
        if ref in seen_conf:
            errors.append(f"DUPLICATE_REF:{ref}")
        seen_conf.add(ref)
        if ref not in conf_ids:
            errors.append(f"INVALID_OR_POLARITY_MISMATCH_REF:{ref}")

    if supporting and not plan.selected_supporting_refs:
        errors.append("MISSING_SUPPORTING_SELECTION")
    if conflicting and not plan.selected_conflicting_refs:
        errors.append("MISSING_CONFLICTING_SELECTION")

    # 3. Explanation pattern state-gating
    allowed_patterns = compute_allowed_patterns_v221(
        risk=risk, finality_prov=finality_prov, confidence_tier=confidence_tier,
        abstain_recommended=abstain_recommended, conflicting=conflicting,
    )
    if plan.explanation_pattern not in allowed_patterns:
        errors.append(f"DISALLOWED_EXPLANATION_PATTERN:{plan.explanation_pattern}")
    if plan.explanation_pattern == "conflict_focused" and not plan.selected_conflicting_refs:
        errors.append("CONFLICT_PATTERN_WITHOUT_CONFLICT_REFS")

    # 4. Caution pattern validation (no duplicates, all mandatory present, none disallowed)
    seen_cautions: set[str] = set()
    for c in plan.caution_patterns:
        if c in seen_cautions:
            errors.append(f"DUPLICATE_CAUTION:{c}")
        seen_cautions.add(c)

    mandatory, allowed_cautions = compute_caution_policy_v221(
        risk=risk, price_prov=price_prov, finality_prov=finality_prov,
        confidence_tier=confidence_tier, abstain_recommended=abstain_recommended,
        prob_flat_raw_diag=prob_flat_raw_diag, feed_complete=feed_complete,
    )
    for m in sorted(mandatory - seen_cautions):
        errors.append(f"MISSING_MANDATORY_CAUTION:{m}")
    for extra_c in sorted(seen_cautions - allowed_cautions):
        errors.append(f"DISALLOWED_CAUTION_FOR_STATE:{extra_c}")

    if errors:
        return False, None, errors
    return True, plan, []


def _format_evidence_block_en(items: list[EvidenceItemV21]) -> str:
    if not items:
        return "none"
    return "; ".join(
        f"{e.ref_id} ({e.factor}: {e.value:.4f})" if e.value is not None else f"{e.ref_id} ({e.factor})"
        for e in items
    )


def _format_evidence_block_ar(items: list[EvidenceItemV21]) -> str:
    if not items:
        return "لا توجد"
    return "؛ ".join(
        f"{e.ref_id} ({e.factor}: {e.value:.4f})" if e.value is not None else f"{e.ref_id} ({e.factor})"
        for e in items
    )


def _render_pattern_lead_en(
    pattern: ExplanationPatternV221,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    p_dir: float,
    confidence_tier: str,
) -> str:
    if pattern == "conflict_focused":
        return (
            f"Mixed technical signals frame {symbol} on {as_of_date}: Technical Agent v2.2.1 indicates "
            f"{prediction} (conditional P(UP | non-flat) {prob_up_cal*100:.2f}%, direction probability "
            f"{p_dir*100:.2f}%, confidence tier {confidence_tier}), with notable offsetting evidence."
        )
    if pattern == "high_caution_focused":
        return (
            f"High-caution technical outlook for {symbol} on {as_of_date}: Technical Agent v2.2.1 indicates "
            f"{prediction} (conditional P(UP | non-flat) {prob_up_cal*100:.2f}%, direction probability "
            f"{p_dir*100:.2f}%, confidence tier {confidence_tier}) under elevated risk or unverified finality."
        )
    if pattern == "abstain_caution_focused":
        return (
            f"Abstention-cautious assessment for {symbol} on {as_of_date}: Technical Agent v2.2.1 leans "
            f"{prediction} (conditional P(UP | non-flat) {prob_up_cal*100:.2f}%, direction probability "
            f"{p_dir*100:.2f}%, confidence tier {confidence_tier}), recommending caution or abstention."
        )
    return (
        f"For {symbol} on {as_of_date}, Technical Agent v2.2.1 predicts {prediction} "
        f"(conditional P(UP | non-flat) {prob_up_cal*100:.2f}%, direction probability {p_dir*100:.2f}%, "
        f"confidence tier {confidence_tier})."
    )


def _render_pattern_lead_ar(
    pattern: ExplanationPatternV221,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    p_dir: float,
    confidence_tier: str,
) -> str:
    if pattern == "conflict_focused":
        return (
            f"تُظهر إشارات التحليل الفني تبايناً لسهم {symbol} بتاريخ {as_of_date}: يشير الوكيل الفني v2.2.1 "
            f"إلى اتجاه {prediction} (احتمال الصعود الشرطي P(UP | non-flat) المعاير {prob_up_cal*100:.2f}%، "
            f"واحتمال الاتجاه {p_dir*100:.2f}%، ومستوى الثقة {confidence_tier}) مع وجود عوامل معارضة مؤثرة."
        )
    if pattern == "high_caution_focused":
        return (
            f"تقييم فني عالي الحذر لسهم {symbol} بتاريخ {as_of_date}: يشير الوكيل الفني v2.2.1 إلى اتجاه "
            f"{prediction} (احتمال الصعود الشرطي P(UP | non-flat) المعاير {prob_up_cal*100:.2f}%، "
            f"واحتمال الاتجاه {p_dir*100:.2f}%، ومستوى الثقة {confidence_tier}) في ظل مخاطر مرتفعة أو عدم توثيق النهائية."
        )
    if pattern == "abstain_caution_focused":
        return (
            f"تقييم تحفظي مع توصية بالحذر أو التوقف عن القرار لسهم {symbol} بتاريخ {as_of_date}: "
            f"يميل الوكيل الفني v2.2.1 إلى اتجاه {prediction} (احتمال الصعود الشرطي P(UP | non-flat) "
            f"المعاير {prob_up_cal*100:.2f}%، واحتمال الاتجاه {p_dir*100:.2f}%، ومستوى الثقة {confidence_tier})."
        )
    return (
        f"لسهم {symbol} بتاريخ {as_of_date}، يتوقع الوكيل الفني v2.2.1 اتجاه {prediction} "
        f"(احتمال الصعود الشرطي P(UP | non-flat) المعاير {prob_up_cal*100:.2f}%، "
        f"واحتمال الاتجاه {p_dir*100:.2f}%، ومستوى الثقة {confidence_tier})."
    )


def render_bilingual_explanation_v221(
    plan: StructuredExplanationPlanV221,
    *,
    symbol: str,
    as_of_date: str,
    prediction: str,
    prob_up_cal: float,
    confidence_tier: str,
    abstain_recommended: bool,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    price_prov: Optional[PriceProvenanceMetadataV22] = None,
    finality_prov: Optional[FinalityProvenanceMetadataV22] = None,
    prob_flat_raw_diag: Optional[float] = None,
    feed_complete: Optional[bool] = None,
) -> tuple[str, str]:
    """Deterministically render grounded English & Arabic prose from a validated plan ONLY."""
    p_dir = prob_up_cal if prediction == "UP" else (1.0 - prob_up_cal)
    sup_map = {e.ref_id: e for e in supporting}
    conf_map = {e.ref_id: e for e in conflicting}
    sel_sup = [sup_map[r] for r in plan.selected_supporting_refs if r in sup_map]
    sel_conf = [conf_map[r] for r in plan.selected_conflicting_refs if r in conf_map]

    f_src = finality_prov.finality_source if finality_prov else "UNKNOWN"
    elig = finality_prov.eligibility_tier if finality_prov else "EXCLUDED"
    pq = price_prov.price_quality_state if price_prov else "UNVERIFIED"

    en_parts: list[str] = [
        _render_pattern_lead_en(
            plan.explanation_pattern, symbol, as_of_date, prediction, prob_up_cal, p_dir, confidence_tier
        )
    ]
    ar_parts: list[str] = [
        _render_pattern_lead_ar(
            plan.explanation_pattern, symbol, as_of_date, prediction, prob_up_cal, p_dir, confidence_tier
        )
    ]

    # Ordered evidence section driven by validated plan.evidence_order
    sup_en = f"Supporting evidence: {_format_evidence_block_en(sel_sup)}."
    conf_en = f"Conflicting evidence: {_format_evidence_block_en(sel_conf)}."
    sup_ar = f"الأدلة الداعمة: {_format_evidence_block_ar(sel_sup)}."
    conf_ar = f"الأدلة المعارضة: {_format_evidence_block_ar(sel_conf)}."

    if plan.evidence_order == "conflicting_first":
        en_parts.extend([conf_en, sup_en])
        ar_parts.extend([conf_ar, sup_ar])
    elif plan.evidence_order == "balanced":
        en_parts.append(f"Balanced evidence review — {sup_en} {conf_en}")
        ar_parts.append(f"مراجعة متوازنة للأدلة — {sup_ar} {conf_ar}")
    else:
        en_parts.extend([sup_en, conf_en])
        ar_parts.extend([sup_ar, conf_ar])

    # Authoritative heuristic risk statement
    en_parts.append(
        f"Heuristic 6-dim technical risk is {risk.total_score:.2f}/100 ({risk.category}, "
        f"policy={risk.risk_policy_version}, finality_penalty=+{risk.finality_penalty_applied:.1f}), "
        f"NOT a probability of financial loss."
    )
    ar_parts.append(
        f"درجة المخاطر الفنية الاسترشادية السداسية {risk.total_score:.2f}/100 ({risk.category}، "
        f"السياسة={risk.risk_policy_version}، عقوبة النهائية=+{risk.finality_penalty_applied:.1f})، "
        f"وليست احتمال خسارة مالية."
    )

    # Caution disclosures strictly controlled by validated caution_patterns
    cset = set(plan.caution_patterns)
    if "conditional_prob_caution" in cset:
        en_parts.append("Directional probabilities are conditional P(UP | non-flat), not unconditional forecasts.")
        ar_parts.append("الاحتمالات الاتجاهية شرطية P(UP | non-flat) وليست توقعات غير مشروطة.")
    if "uncalibrated_flat_caution" in cset and prob_flat_raw_diag is not None:
        en_parts.append(
            f"Raw uncalibrated P(FLAT) diagnostic is {prob_flat_raw_diag*100:.2f}% (not calibrated)."
        )
        ar_parts.append(
            f"تشخيص احتمال الثبات الخام غير المعاير {prob_flat_raw_diag*100:.2f}% (غير معاير)."
        )
    if "unverified_close_caution" in cset:
        en_parts.append(f"Price quality: {pq} (official close semantics are unverified).")
        ar_parts.append(f"جودة السعر: {pq} (دلالة سعر الإغلاق الرسمي غير موثقة).")
    if "temporal_finality_caution" in cset:
        en_parts.append(
            f"Finality source is {f_src} (eligibility={elig}; official exchange finality is NOT verified)."
        )
        ar_parts.append(
            f"مصدر النهائية هو {f_src} (الأهلية={elig}؛ النهائية الرسمية للبورصة غير موثقة)."
        )
    elif finality_prov is not None:
        en_parts.append(f"Finality source is {f_src} (eligibility={elig}).")
        ar_parts.append(f"مصدر النهائية هو {f_src} (الأهلية={elig}).")
    if "feed_completeness_caution" in cset:
        en_parts.append("Independent exchange-feed completeness is unverified (feed_complete=None).")
        ar_parts.append("اكتمال التغذية المستقلة للبورصة غير موثق.")
    if "low_confidence_caution" in cset:
        flag_en = "abstain_recommended=True" if abstain_recommended else f"confidence_tier={confidence_tier}"
        en_parts.append(f"Low-confidence caution applies ({flag_en}).")
        ar_parts.append(f"ينطبق تنبيه انخفاض الثقة ({flag_en}).")
    if "high_risk_caution" in cset:
        en_parts.append(f"Elevated heuristic technical risk category ({risk.category}).")
        ar_parts.append(f"فئة المخاطر الفنية الاسترشادية مرتفعة ({risk.category}).")

    return " ".join(en_parts), " ".join(ar_parts)


def audit_rendered_text_v221(
    summary_en: str,
    summary_ar: str,
    cited_refs: list[str],
    prob_up_cal: float,
    risk: TechnicalRiskAssessmentV22,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    *,
    finality_source: str = "UNKNOWN",
    prob_flat_raw_diag: Optional[float] = None,
    feed_complete: Optional[bool] = None,
) -> tuple[bool, list[str]]:
    """Defense-in-depth text audit over rendered EN/AR prose (and legacy free-text evaluation)."""
    ok, errs = validate_interpretation_grounding_v22(
        summary_en,
        summary_ar,
        cited_refs,
        prob_up_cal,
        risk,
        supporting,
        conflicting,
        finality_source=finality_source,
        prob_flat_raw_diag=prob_flat_raw_diag,
    )
    errs = list(errs)

    combined = f"{summary_en}\n{summary_ar}"

    if finality_source != "EXCHANGE_VERIFIED":
        if _has_unnegated_match(_FINALITY_CLAIM_EN_RE, combined, arabic=False):
            errs.append(f"PARAPHRASED_FINALITY_CLAIM_EN_UNDER_{finality_source}")
        if _has_unnegated_match(_FINALITY_CLAIM_AR_RE, combined, arabic=True):
            errs.append(f"PARAPHRASED_FINALITY_CLAIM_AR_UNDER_{finality_source}")

    if _has_unnegated_match(_LOSS_PROB_CLAIM_EN_RE, combined, arabic=False):
        errs.append("LOSS_PROBABILITY_MISREPRESENTATION_EN")
    if _has_unnegated_match(_LOSS_PROB_CLAIM_AR_RE, combined, arabic=True):
        errs.append("LOSS_PROBABILITY_MISREPRESENTATION_AR")

    if feed_complete is not True:
        if _has_unnegated_match(_FEED_COMPLETE_EN_RE, combined, arabic=False):
            errs.append("FALSE_FEED_COMPLETE_CLAIM_EN")
        if _has_unnegated_match(_FEED_COMPLETE_AR_RE, combined, arabic=True):
            errs.append("FALSE_FEED_COMPLETE_CLAIM_AR")

    if _has_unnegated_match(_EXT_ADVICE_EN_RE, combined, arabic=False):
        errs.append("FORBIDDEN_INVESTMENT_ADVICE_EXTENDED_EN")
    if _has_unnegated_match(_EXT_ADVICE_AR_RE, combined, arabic=True):
        errs.append("FORBIDDEN_INVESTMENT_ADVICE_EXTENDED_AR")

    if _has_unnegated_match(_CALIBRATED_FLAT_EN_RE, combined, arabic=False):
        errs.append("UNCALIBRATED_FLAT_MISREPRESENTATION_EN")
    if _has_unnegated_match(_CALIBRATED_FLAT_AR_RE, combined, arabic=True):
        errs.append("UNCALIBRATED_FLAT_MISREPRESENTATION_AR")

    # Deduplicate preserving order
    dedup_errs = list(dict.fromkeys(errs))
    return len(dedup_errs) == 0, dedup_errs
