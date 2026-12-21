"""
V2.2 Grounding Validator — extends V2.1 fail-closed checks to block false claims of
verified exchange finality when finality_source != 'EXCHANGE_VERIFIED'.
"""
from __future__ import annotations

import re
from typing import Optional

from technical_agent_v21.llm.grounding_v21 import validate_interpretation_grounding_v21
from technical_agent_v21.schemas import EvidenceItemV21

from ..schemas import TechnicalRiskAssessmentV22

FALSE_VERIFIED_CLAIM_RE = re.compile(
    r"\b(exchange[- ]verified finality|officially finalized by the exchange|verified exchange close|نهائي رسمي مؤكد من البورصة)\b",
    re.IGNORECASE,
)


def validate_interpretation_grounding_v22(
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
) -> tuple[bool, list[str]]:
    # Delegate core advice/ref/percentage checks verbatim to frozen V2.1 validator
    ok, errs = validate_interpretation_grounding_v21(
        summary_en, summary_ar, cited_refs, prob_up_cal, risk, supporting, conflicting,
        prob_flat_raw_diag=prob_flat_raw_diag,
    )
    errs = list(errs)
    combined = f"{summary_en}\n{summary_ar}"
    if finality_source != "EXCHANGE_VERIFIED" and FALSE_VERIFIED_CLAIM_RE.search(combined):
        errs.append(f"FALSE_EXCHANGE_VERIFIED_CLAIM_UNDER_{finality_source}")
    return len(errs) == 0, errs
