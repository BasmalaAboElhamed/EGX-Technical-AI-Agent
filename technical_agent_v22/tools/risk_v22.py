"""
V2.2 Provenance-Aware Six-Dimensional Heuristic Technical Risk Engine (R3).

Reuses V2.1's exact approved weights (20/20/15/15/20/10), thresholds (30/55/75),
Decimal ROUND_HALF_EVEN quantization, and dimensions 1-5 verbatim!
Only updates the Data Quality finality penalty rule so that:
  - EXCHANGE_VERIFIED / PROVIDER_REPORTED FINAL -> +0.0 raw DQ
  - REPO_TEMPORAL_RULE FINAL (provisional)     -> +10.0 raw DQ (applied ONCE, never double-counted!)
  - UNKNOWN finality                           -> +10.0 raw DQ (applied ONCE!)
  - NON_FINAL                                  -> +20.0 raw DQ
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
from typing import Any, Optional

from technical_agent_v21.schemas import RiskDimensionV21
from technical_agent_v21.tools.risk_v21 import (
    WEIGHTS_V21,
    compute_technical_risk_v21,
    risk_category_v1_compat,
    risk_category_v20_legacy,
)

from .. import RISK_POLICY_VERSION
from ..schemas import TechnicalRiskAssessmentV22

_Q4 = Decimal("0.0001")
_Q2 = Decimal("0.01")


def compute_technical_risk_v22(
    feat: dict[str, Any],
    *,
    p_cal: float,
    p_lgb: Optional[float] = None,
    p_t3_cond: Optional[float] = None,
    p_flat_raw: Optional[float] = None,
    currency: str = "UNKNOWN",
    median_traded_value_20d: Optional[float] = None,
    is_stale: bool = False,
    finality_state: str = "UNKNOWN",
    finality_source: str = "UNKNOWN",
    holiday_source: str = "configured_egx_holidays",
    fx_equivalence_verified: bool = False,
    settlement_limitation: bool = False,
) -> TechnicalRiskAssessmentV22:
    """
    Compute V2.2 heuristic technical risk by delegating dims 1-5 verbatim to V2.1
    and applying the frozen single-pass finality provenance rule to `data_quality_risk`.
    """
    # Pass is_final=True to V2.1 so V2.1 does NOT apply its own finality penalty,
    # guaranteeing our V2.2 finality penalty is applied EXACTLY ONCE (never double-counted!).
    base = compute_technical_risk_v21(
        feat,
        p_cal=p_cal,
        p_lgb=p_lgb,
        p_t3_cond=p_t3_cond,
        p_flat_raw=p_flat_raw,
        currency=currency,
        median_traded_value_20d=median_traded_value_20d,
        is_stale=is_stale,
        is_final=True,
        holiday_source=holiday_source,
        fx_equivalence_verified=fx_equivalence_verified,
        settlement_limitation=settlement_limitation,
    )

    # Compute exact single finality penalty under frozen V2.2 conservative policy
    if finality_state == "NON_FINAL":
        fin_pen = Decimal("20")
        fin_reason = "Explicitly NON_FINAL bar (+20.0 raw DQ penalty)."
    elif finality_state == "UNKNOWN" or finality_source == "UNKNOWN":
        fin_pen = Decimal("10")
        fin_reason = "UNKNOWN finality provenance (+10.0 raw DQ penalty, applied once)."
    elif finality_source == "REPO_TEMPORAL_RULE":
        fin_pen = Decimal("10")
        fin_reason = "REPO_TEMPORAL_RULE provisional finality (+10.0 raw DQ penalty, unknown-equivalent heuristic, applied once)."
    elif finality_source in ("EXCHANGE_VERIFIED", "PROVIDER_REPORTED") and finality_state == "FINAL":
        fin_pen = Decimal("0")
        fin_reason = f"No temporal-finality penalty under {finality_source}."
    else:
        fin_pen = Decimal("10")
        fin_reason = f"Unrecognized finality combination ({finality_state}/{finality_source}); conservative +10.0 raw DQ penalty."

    dims_out: list[RiskDimensionV21] = []
    missing_all = list(base.missing_inputs)
    assumptions = list(base.heuristic_assumptions)
    total_dec = Decimal("0")

    for d in base.dimensions:
        wt_dec = WEIGHTS_V21[d.name]
        if d.name == "data_quality_risk":
            new_raw = min(Decimal("100"), Decimal(str(d.raw_score)) + fin_pen)
            r_q = new_raw.quantize(_Q4, rounding=ROUND_HALF_EVEN)
            c_q = (r_q * wt_dec).quantize(_Q4, rounding=ROUND_HALF_EVEN)
            mc = list(d.missing_components)
            if finality_source in ("REPO_TEMPORAL_RULE", "UNKNOWN") and "verified_exchange_finality" not in mc:
                mc.append("verified_exchange_finality")
                if "verified_exchange_finality" not in missing_all:
                    missing_all.append("verified_exchange_finality")
            note = f"{d.note}; fin_state={finality_state}, fin_src={finality_source}, fin_pen={float(fin_pen)}"
            dims_out.append(RiskDimensionV21(
                name=d.name,
                raw_score=float(r_q),
                weight=float(wt_dec),
                weighted_contribution=float(c_q),
                missing_components=mc,
                note=note,
            ))
            total_dec += c_q
        else:
            r_q = Decimal(str(d.raw_score)).quantize(_Q4, rounding=ROUND_HALF_EVEN)
            c_q = Decimal(str(d.weighted_contribution)).quantize(_Q4, rounding=ROUND_HALF_EVEN)
            dims_out.append(d)
            total_dec += c_q

    if finality_source == "REPO_TEMPORAL_RULE":
        assumptions.append("Repository temporal finality rule carries a conservative heuristic +10.0 raw DQ penalty (+1.00 composite max).")

    total = float(total_dec.quantize(_Q2, rounding=ROUND_HALF_EVEN))
    return TechnicalRiskAssessmentV22(
        risk_engine_version="v2.2",
        risk_policy_version=RISK_POLICY_VERSION,
        total_score=total,
        category=risk_category_v1_compat(total),
        v20_legacy_category_mapping=risk_category_v20_legacy(total),
        is_heuristic=True,
        is_probability_of_loss=False,
        currency=base.currency,
        fx_equivalence_verified=base.fx_equivalence_verified,
        finality_source_used=finality_source,
        finality_penalty_applied=float(fin_pen),
        finality_penalty_reason=fin_reason,
        missing_inputs=missing_all,
        heuristic_assumptions=assumptions,
        prob_flat_raw_diag=base.prob_flat_raw_diag,
        prob_flat_is_calibrated=False,
        member_disagreement_abs=base.member_disagreement_abs,
        dimensions=dims_out,
    )
