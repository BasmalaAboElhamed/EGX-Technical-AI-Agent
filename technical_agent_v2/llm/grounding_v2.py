"""
Strict Fail-Closed Grounding Validator for Technical Agent V2.

Enforces:
- Exact SUP:/CONF: evidence polarity & factor identity matching.
- Authoritative numeric attribution checks (blocks fabricated percentages / BUY-SELL advice).
- Deterministic fallback preserves all ML/risk/evidence values bit-for-bit.
"""
from __future__ import annotations

import re
from typing import Any

from ..schemas import EvidenceItem

ADVICE_RE = re.compile(r"\b(buy|sell|strong buy|strong sell|hold recommendation|target price|شراء|بيع)\b", re.IGNORECASE)
REF_RE = re.compile(r"\b(SUP|CONF):([A-Za-z0-9_]+)\b")
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def validate_interpretation_grounding(
    summary_en: str,
    summary_ar: str,
    cited_refs: list[str],
    prob_up_cal: float,
    risk_score: float,
    supporting: list[EvidenceItem],
    conflicting: list[EvidenceItem],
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

    # Allowed numeric percentages within tight 0.15% rounding tolerance
    allowed_pcts: list[float] = [
        prob_up_cal * 100.0,
        (1.0 - prob_up_cal) * 100.0,
        risk_score,
    ]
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
