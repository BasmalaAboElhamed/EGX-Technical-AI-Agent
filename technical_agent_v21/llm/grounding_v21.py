"""
Strict Fail-Closed Grounding Validator for Technical Agent V2.1.

Covers V2.1's 6-dim risk scores, contributions, raw P(FLAT) diagnostic,
exact SUP:/CONF: polarity refs, and blocks investment advice / fabricated numbers.
"""
from __future__ import annotations

import re
from typing import Optional

from ..schemas import EvidenceItemV21, TechnicalRiskAssessmentV21

ADVICE_RE = re.compile(r"\b(buy|sell|strong buy|strong sell|hold recommendation|target price|شراء|بيع)\b", re.IGNORECASE)
REF_RE = re.compile(r"\b(SUP|CONF):([A-Za-z0-9_]+)\b")
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def validate_interpretation_grounding_v21(
    summary_en: str,
    summary_ar: str,
    cited_refs: list[str],
    prob_up_cal: float,
    risk: TechnicalRiskAssessmentV21,
    supporting: list[EvidenceItemV21],
    conflicting: list[EvidenceItemV21],
    prob_flat_raw_diag: Optional[float] = None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not summary_en.strip() or not summary_ar.strip():
        errors.append("MISSING_EN_OR_AR_SUMMARY")

    combined = f"{summary_en}\n{summary_ar}"
    if ADVICE_RE.search(combined):
        errors.append("FORBIDDEN_INVESTMENT_ADVICE")

    sup_map = {e.ref_id: e for e in supporting}
    conf_map = {e.ref_id: e for e in conflicting}
    valid_refs = set(sup_map) | set(conf_map)

    for ref in cited_refs:
        if ref not in valid_refs:
            errors.append(f"INVALID_OR_POLARITY_MISMATCH_REF:{ref}")
    for m in REF_RE.finditer(combined):
        tag = f"{m.group(1)}:{m.group(2)}"
        if tag not in valid_refs:
            errors.append(f"INLINE_INVALID_REF:{tag}")

    # Exact grounded percentage / score values (tight 0.15 rounding tolerance)
    allowed_pcts: list[float] = [
        prob_up_cal * 100.0,
        (1.0 - prob_up_cal) * 100.0,
        risk.total_score,
    ]
    if prob_flat_raw_diag is not None:
        allowed_pcts.append(prob_flat_raw_diag * 100.0)
    for d in risk.dimensions:
        allowed_pcts.append(d.raw_score)
        allowed_pcts.append(d.weight * 100.0)
        allowed_pcts.append(d.weighted_contribution)
    for e in supporting + conflicting:
        if e.value is not None:
            if abs(e.value) <= 2.0 and not e.factor.startswith("rsi"):
                allowed_pcts.append(abs(e.value) * 100.0)
            allowed_pcts.append(abs(e.value))

    for m in PCT_RE.finditer(combined):
        val = float(m.group(1))
        if not any(abs(val - a) <= 0.15 for a in allowed_pcts):
            errors.append(f"UNGROUNDED_PERCENTAGE:{val:.2f}%")

    return len(errors) == 0, errors
