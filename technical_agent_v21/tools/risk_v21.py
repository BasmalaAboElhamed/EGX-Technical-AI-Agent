"""
Corrected Six-Dimensional Heuristic Technical Risk Engine (V2.1).

Restores V1 Revision 2.3's 6 dimensions and weights:
  - volatility_risk:        20%
  - liquidity_risk:         20%
  - downside_momentum_risk: 15%
  - trend_instability_risk: 15%
  - model_uncertainty_risk: 20%
  - data_quality_risk:      10%

Mandatory V2.1 corrections vs risk_6dim_v2_prototype.py:
  A. Zero vs missing: ZERO numeric truthiness (`x or default`). Valid 0.0 stays 0.0!
  B. Strict validation: rejects bool-as-numeric, NaN/Inf, out-of-range probabilities,
     negative vol/semivol/volume/traded_value, invalid drawdown sign (>0),
     RSI/ADX outside [0, 100], and invalid currency/finality metadata.
  C. Conservative missing-input policy: missing member disagreement != 0.0 (penalty 65.0);
     missing turnover != 0.0 (penalty 70.0); true 0.0 turnover -> 100.0 (illiquid!).
  D. Separate EGP (5M..25M EGP, V1 Rev 2.3) vs indicative USD ($100k..$500k, unverified FX)
     liquidity scales. NO automatic data-quality penalty solely for currency == "USD"!
  E. Model uncertainty blends margin (55%), verified |p_lgb - p_t3_cond| (30%), and
     raw uncalibrated P(FLAT) heuristic diagnostic (15%, prob_flat_is_calibrated=False).
  F. Authoritative V1-compatible categories: LOW (<30), MEDIUM (<55), HIGH (<75), CRITICAL (>=75),
     plus explicit `v20_legacy_category_mapping` (LOW/MODERATE/ELEVATED/HIGH at 30/50/70).
  G. Exact Decimal ROUND_HALF_EVEN aggregation & `is_probability_of_loss = False`.
"""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Any, Optional

from ..schemas import (
    RiskCategoryV1Compat,
    RiskCategoryV20Legacy,
    RiskDimensionV21,
    TechnicalRiskAssessmentV21,
)

WEIGHTS_V21: dict[str, Decimal] = {
    "volatility_risk": Decimal("0.20"),
    "liquidity_risk": Decimal("0.20"),
    "downside_momentum_risk": Decimal("0.15"),
    "trend_instability_risk": Decimal("0.15"),
    "model_uncertainty_risk": Decimal("0.20"),
    "data_quality_risk": Decimal("0.10"),
}

ALLOWED_CURRENCIES = frozenset({"EGP", "USD", "UNKNOWN"})
ALLOWED_HOLIDAY_SOURCES = frozenset({"verified_exchange_calendar", "configured_egx_holidays", "unverified"})

_Q4 = Decimal("0.0001")
_Q2 = Decimal("0.01")


class RiskInputValidationError(ValueError):
    """Raised when a risk input is malformed, boolean, non-finite, or out of domain."""


def _clamp100(x: float) -> float:
    return max(0.0, min(100.0, float(x)))


def _strict_float(
    val: Any,
    name: str,
    *,
    required: bool = False,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Optional[float]:
    """Extract a strict finite float, keeping valid 0.0 intact and rejecting booleans/NaN/Inf."""
    if val is None:
        if required:
            raise RiskInputValidationError(f"Required numeric input '{name}' is missing (None).")
        return None
    if isinstance(val, bool):
        raise RiskInputValidationError(f"Input '{name}' cannot be a boolean ({val!r}).")
    if isinstance(val, (dict, list, tuple, set, bytes)):
        raise RiskInputValidationError(f"Input '{name}' has invalid container type {type(val).__name__}.")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise RiskInputValidationError(f"Input '{name}' is not numeric: {val!r}") from exc
    if not math.isfinite(fv):
        raise RiskInputValidationError(f"Input '{name}' must be finite, got {val!r}.")
    if min_val is not None and fv < min_val:
        raise RiskInputValidationError(f"Input '{name}'={fv} violates minimum bound {min_val}.")
    if max_val is not None and fv > max_val:
        raise RiskInputValidationError(f"Input '{name}'={fv} violates maximum bound {max_val}.")
    return fv


def _strict_flag(val: Any, name: str) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if not math.isfinite(fv):
            raise RiskInputValidationError(f"Flag '{name}' must be finite, got {val!r}.")
        if fv in (0.0, 1.0):
            return bool(int(fv))
    raise RiskInputValidationError(f"Flag '{name}' must be bool or 0/1, got {val!r}.")


def risk_category_v1_compat(score: float) -> RiskCategoryV1Compat:
    """Exact V1 Revision 2.3 category scale: LOW < 30 <= MEDIUM < 55 <= HIGH < 75 <= CRITICAL."""
    if not math.isfinite(score) or score < 0.0 or score > 100.0:
        raise RiskInputValidationError(f"Composite risk score must be in [0, 100], got {score}")
    if score < 30.0:
        return "LOW"
    if score < 55.0:
        return "MEDIUM"
    if score < 75.0:
        return "HIGH"
    return "CRITICAL"


def risk_category_v20_legacy(score: float) -> RiskCategoryV20Legacy:
    """Legacy V2.0 category scale: LOW < 30 <= MODERATE < 50 <= ELEVATED < 70 <= HIGH."""
    if score < 30.0:
        return "LOW"
    if score < 50.0:
        return "MODERATE"
    if score < 70.0:
        return "ELEVATED"
    return "HIGH"


def compute_technical_risk_v21(
    feat: dict[str, Any],
    *,
    p_cal: float,
    p_lgb: Optional[float] = None,
    p_t3_cond: Optional[float] = None,
    p_flat_raw: Optional[float] = None,
    currency: str = "UNKNOWN",
    median_traded_value_20d: Optional[float] = None,
    is_stale: bool = False,
    is_final: Optional[bool] = True,
    holiday_source: str = "configured_egx_holidays",
    fx_equivalence_verified: bool = False,
    settlement_limitation: bool = False,
) -> TechnicalRiskAssessmentV21:
    """Compute strict, validated, Decimal-quantized 6-dim V2.1 heuristic technical risk."""
    if not isinstance(feat, dict):
        raise RiskInputValidationError(f"feat must be a dict, got {type(feat).__name__}.")
    if not isinstance(currency, str):
        raise RiskInputValidationError(f"currency must be str, got {type(currency).__name__}.")
    cur = currency.strip().upper()
    if cur not in ALLOWED_CURRENCIES:
        raise RiskInputValidationError(f"Unsupported currency '{currency}'; expected one of {sorted(ALLOWED_CURRENCIES)}.")
    if is_final is not None and not isinstance(is_final, bool):
        raise RiskInputValidationError(f"is_final must be bool or None, got {type(is_final).__name__}.")
    if not isinstance(is_stale, bool):
        raise RiskInputValidationError(f"is_stale must be bool, got {type(is_stale).__name__}.")
    if not isinstance(fx_equivalence_verified, bool):
        raise RiskInputValidationError("fx_equivalence_verified must be bool.")
    if holiday_source not in ALLOWED_HOLIDAY_SOURCES:
        raise RiskInputValidationError(f"Invalid holiday_source '{holiday_source}'.")

    # Validate probabilities strictly in [0, 1]
    p_cal_v = _strict_float(p_cal, "p_cal", required=True, min_val=0.0, max_val=1.0)
    assert p_cal_v is not None
    p_lgb_v = _strict_float(p_lgb, "p_lgb", min_val=0.0, max_val=1.0)
    p_t3_v = _strict_float(p_t3_cond, "p_t3_cond", min_val=0.0, max_val=1.0)
    p_flat_v = _strict_float(p_flat_raw, "p_flat_raw", min_val=0.0, max_val=1.0)

    # Validate market/feature inputs (valid 0.0 is PRESERVED!)
    rvol_20 = _strict_float(feat.get("rvol_20"), "rvol_20", min_val=0.0)
    atr_14 = _strict_float(feat.get("atr_pct_14"), "atr_pct_14", min_val=0.0)
    med_val = _strict_float(median_traded_value_20d, "median_traded_value_20d", min_val=0.0)
    zero_vol_share = _strict_float(feat.get("zero_vol_share_20"), "zero_vol_share_20", min_val=0.0, max_val=1.0)
    gap_days = _strict_float(feat.get("days_since_prev_trade"), "days_since_prev_trade", min_val=0.0)
    dd_20_raw = _strict_float(feat.get("drawdown_20"), "drawdown_20", max_val=0.0)  # sign convention: <= 0.0!
    dsemi_20 = _strict_float(feat.get("downside_semivol_20"), "downside_semivol_20", min_val=0.0)
    ret_5 = _strict_float(feat.get("ret_5"), "ret_5")
    s10_20 = _strict_float(feat.get("sma10_sma20_diff"), "sma10_sma20_diff")
    s20_50 = _strict_float(feat.get("sma20_sma50_diff"), "sma20_sma50_diff")
    macd_h = _strict_float(feat.get("macd_hist_norm"), "macd_hist_norm")
    adx_14 = _strict_float(feat.get("adx_14"), "adx_14", min_val=0.0, max_val=100.0)
    rsi_14 = _strict_float(feat.get("rsi_14"), "rsi_14", min_val=0.0, max_val=100.0)
    anomaly_flag = _strict_flag(feat.get("ohlc_envelope_anomaly_flag"), "ohlc_envelope_anomaly_flag")
    open_miss_flag = _strict_flag(feat.get("open_missing_flag"), "open_missing_flag")

    all_missing: list[str] = []
    assumptions: list[str] = []

    # ── 1. Volatility risk (20%) ─────────────────────────────────────────────
    m1: list[str] = []
    rvol_comp = _clamp100((rvol_20 / 0.05) * 100.0) if rvol_20 is not None else 60.0
    if rvol_20 is None:
        m1.append("rvol_20")
    atr_comp = _clamp100((atr_14 / 0.07) * 100.0) if atr_14 is not None else 60.0
    if atr_14 is None:
        m1.append("atr_pct_14")
    vol_raw = _clamp100(0.65 * rvol_comp + 0.35 * atr_comp)
    all_missing.extend(m1)

    # ── 2. Liquidity risk (20%) — separate EGP & indicative USD scales ───────
    m2: list[str] = []
    if med_val is not None:
        if med_val == 0.0:
            # Confirmed valid zero turnover -> maximum illiquidity!
            turn_risk = 100.0
            liq_note = f"{cur}_20d_med_val=0 (confirmed zero turnover)"
        elif cur == "EGP":
            lv = math.log10(max(med_val, 1.0))
            lo, hi = math.log10(5_000_000.0), math.log10(25_000_000.0)
            turn_risk = _clamp100((1.0 - (lv - lo) / (hi - lo)) * 100.0)
            liq_note = f"EGP_20d_med_val={med_val:,.0f} (V1 Rev2.3 5M-25M EGP ramp)"
        elif cur == "USD":
            lv = math.log10(max(med_val, 1.0))
            lo, hi = math.log10(100_000.0), math.log10(500_000.0)
            turn_risk = _clamp100((1.0 - (lv - lo) / (hi - lo)) * 100.0)
            liq_note = f"USD_20d_med_val={med_val:,.0f} (INDICATIVE $100k-$500k scale, FX unverified)"
            assumptions.append("USD liquidity scale ($100k-$500k) is indicative, not empirically validated FX equivalence.")
        else:
            # Currency UNKNOWN -> cannot apply EGP or USD scale safely!
            turn_risk = 75.0
            m2.append("currency_for_turnover")
            liq_note = "currency_UNKNOWN; conservative turnover risk=75.0"
    else:
        # Missing turnover != confirmed zero turnover -> conservative 70.0 floor!
        turn_risk = 70.0
        m2.append("median_traded_value_20d")
        liq_note = "turnover_missing (conservative floor=70.0, NOT treated as 0)"

    zvs_pen = _clamp100(zero_vol_share * 200.0) if zero_vol_share is not None else 45.0
    if zero_vol_share is None:
        m2.append("zero_vol_share_20")
    gap_pen = 40.0 if (gap_days is not None and gap_days > 5.0) else (20.0 if gap_days is None else 0.0)
    if gap_days is None:
        m2.append("days_since_prev_trade")
    liq_raw = _clamp100(0.75 * turn_risk + 0.25 * _clamp100(zvs_pen + gap_pen))
    all_missing.extend(m2)

    # ── 3. Downside momentum risk (15%) ──────────────────────────────────────
    m3: list[str] = []
    if dd_20_raw is not None:
        dd_comp = _clamp100((abs(dd_20_raw) / 0.25) * 100.0)
    else:
        dd_comp = 55.0
        m3.append("drawdown_20")
    if dsemi_20 is not None:
        dsemi_comp = _clamp100((dsemi_20 / 0.04) * 100.0)
    else:
        dsemi_comp = 55.0
        m3.append("downside_semivol_20")
    if ret_5 is not None:
        neg_r5_comp = _clamp100(max(0.0, -ret_5) / 0.12 * 100.0)
    else:
        neg_r5_comp = 50.0
        m3.append("ret_5")
    down_raw = _clamp100(0.45 * dd_comp + 0.35 * dsemi_comp + 0.20 * neg_r5_comp)
    all_missing.extend(m3)

    # ── 4. Trend instability risk (15%) ──────────────────────────────────────
    m4: list[str] = []
    if s10_20 is not None and s20_50 is not None:
        ma_conflict = 35.0 if (s10_20 * s20_50 < 0.0) else 0.0
    else:
        ma_conflict = 17.5
        if s10_20 is None:
            m4.append("sma10_sma20_diff")
        if s20_50 is None:
            m4.append("sma20_sma50_diff")
    if macd_h is not None and s10_20 is not None:
        macd_conflict = 25.0 if (macd_h * s10_20 < 0.0) else 0.0
    else:
        macd_conflict = 12.5
        if macd_h is None:
            m4.append("macd_hist_norm")
    if adx_14 is not None:
        weak_adx = _clamp100(((25.0 - adx_14) / 25.0) * 30.0)
    else:
        weak_adx = 15.0
        m4.append("adx_14")
    if rsi_14 is not None:
        rsi_ext = 20.0 if (rsi_14 >= 75.0 or rsi_14 <= 25.0) else (10.0 if (rsi_14 >= 70.0 or rsi_14 <= 30.0) else 0.0)
    else:
        rsi_ext = 10.0
        m4.append("rsi_14")
    trend_raw = _clamp100(ma_conflict + macd_conflict + weak_adx + rsi_ext)
    all_missing.extend(m4)

    # ── 5. Model uncertainty risk (20%) ──────────────────────────────────────
    # Margin (55%) + verified disagreement (30%) + raw P(FLAT) diagnostic (15%)
    m5: list[str] = []
    dist = abs(p_cal_v - 0.5)
    margin_risk = _clamp100((1.0 - min(dist / 0.15, 1.0)) * 100.0)

    disagree_abs: Optional[float] = None
    if p_lgb_v is not None and p_t3_v is not None:
        disagree_abs = abs(p_lgb_v - p_t3_v)
        disagree_risk = _clamp100((disagree_abs / 0.20) * 100.0)
    else:
        # Conservative penalty: missing member probability MUST NOT imply 0 disagreement!
        disagree_risk = 65.0
        m5.append("member_disagreement")

    if p_flat_v is not None:
        flat_diag_risk = _clamp100((p_flat_v / 0.40) * 100.0)
        assumptions.append("prob_flat_raw_diag contributes 15% of model_uncertainty (3% of total) as uncalibrated heuristic diagnostic.")
    else:
        flat_diag_risk = 50.0
        m5.append("prob_flat_raw_diag")

    unc_raw = _clamp100(0.55 * margin_risk + 0.30 * disagree_risk + 0.15 * flat_diag_risk)
    all_missing.extend(m5)

    # ── 6. Data quality & provenance risk (10%) ──────────────────────────────
    # Note: USD currency itself is NOT penalized as poor data quality!
    # Only actual FX-equivalence uncertainty, missing currency, or settlement limitations.
    m6: list[str] = []
    dq_pen = 0.0
    if anomaly_flag is True:
        dq_pen += 25.0
    elif anomaly_flag is None:
        dq_pen += 10.0
        m6.append("ohlc_envelope_anomaly_flag")
    if open_miss_flag is True:
        dq_pen += 10.0
    elif open_miss_flag is None:
        dq_pen += 5.0
        m6.append("open_missing_flag")
    if is_stale:
        dq_pen += 20.0
    if is_final is False:
        dq_pen += 20.0
    elif is_final is None:
        dq_pen += 10.0
        m6.append("is_final")
    if cur == "UNKNOWN":
        dq_pen += 20.0
        m6.append("currency")
    elif cur == "USD" and not fx_equivalence_verified:
        dq_pen += 5.0
        assumptions.append("FX equivalence unverified for USD instrument (+5 data_quality provenance note, not a USD penalty).")
    if settlement_limitation:
        dq_pen += 10.0
    if holiday_source == "unverified":
        dq_pen += 10.0
    elif holiday_source == "configured_egx_holidays":
        dq_pen += 5.0
    dq_raw = _clamp100(dq_pen)
    all_missing.extend(m6)

    specs = [
        ("volatility_risk", vol_raw, m1, f"rvol_20={rvol_20}, atr_pct_14={atr_14}"),
        ("liquidity_risk", liq_raw, m2, liq_note),
        ("downside_momentum_risk", down_raw, m3, f"dd_20={dd_20_raw}, dsemi_20={dsemi_20}, ret_5={ret_5}"),
        ("trend_instability_risk", trend_raw, m4, f"adx_14={adx_14}, rsi_14={rsi_14}, ma_conflict={ma_conflict}"),
        ("model_uncertainty_risk", unc_raw, m5, f"|p_cal-0.5|={dist:.4f}, disagree={disagree_abs}, p_flat_raw={p_flat_v} (uncalibrated)"),
        ("data_quality_risk", dq_raw, m6, f"cur={cur}, is_final={is_final}, stale={is_stale}, fx_ok={fx_equivalence_verified}, hol={holiday_source}"),
    ]

    dims: list[RiskDimensionV21] = []
    total_dec = Decimal("0")
    for name, raw, missing_c, note in specs:
        wt_dec = WEIGHTS_V21[name]
        r_q = Decimal(str(raw)).quantize(_Q4, rounding=ROUND_HALF_EVEN)
        c_q = (r_q * wt_dec).quantize(_Q4, rounding=ROUND_HALF_EVEN)
        total_dec += c_q
        dims.append(RiskDimensionV21(
            name=name,
            raw_score=float(r_q),
            weight=float(wt_dec),
            weighted_contribution=float(c_q),
            missing_components=missing_c,
            note=note,
        ))

    total = float(total_dec.quantize(_Q2, rounding=ROUND_HALF_EVEN))
    return TechnicalRiskAssessmentV21(
        risk_engine_version="v2.1",
        total_score=total,
        category=risk_category_v1_compat(total),
        v20_legacy_category_mapping=risk_category_v20_legacy(total),
        is_heuristic=True,
        is_probability_of_loss=False,
        currency=cur,
        fx_equivalence_verified=fx_equivalence_verified,
        missing_inputs=all_missing,
        heuristic_assumptions=assumptions,
        prob_flat_raw_diag=None if p_flat_v is None else round(p_flat_v, 6),
        prob_flat_is_calibrated=False,
        member_disagreement_abs=None if disagree_abs is None else round(disagree_abs, 6),
        dimensions=dims,
    )
