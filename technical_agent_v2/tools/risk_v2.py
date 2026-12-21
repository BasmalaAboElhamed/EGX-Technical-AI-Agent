"""
Currency-Aware Heuristic Technical Risk Engine & Structured Evidence Builder (V2).

Produces domain-specific heuristic technical risk (0-100), explicitly NOT a
calibrated probability of financial loss, plus exact SUP:/CONF: evidence items.
"""
from __future__ import annotations

from typing import Any, Literal, Optional
import numpy as np

from ..schemas import EvidenceItem, RiskDimension, TechnicalRiskAssessment


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, v)))


def compute_technical_risk(feat: dict[str, Any], pred: dict[str, Any], currency: str = "EGP") -> TechnicalRiskAssessment:
    def _g(k: str, default: float = 0.0) -> float:
        v = feat.get(k)
        try:
            f = float(v)
            return f if np.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    rvol_20 = _g("rvol_20", 0.025)
    atr_14 = _g("atr_pct_14", 0.03)
    dd_20 = abs(min(0.0, _g("drawdown_20", -0.05)))
    p_cal = float(pred["prob_up_calibrated"])
    dist = abs(p_cal - 0.5)
    anomaly = _g("ohlc_envelope_anomaly_flag", 0.0) > 0.5
    gap_days = _g("days_since_prev_trade", 1.0)

    # 1. Volatility risk (35%)
    vol_raw = _clamp((rvol_20 / 0.05) * 65.0 + (atr_14 / 0.07) * 35.0)
    # 2. Drawdown / tail risk (25%)
    dd_raw = _clamp((dd_20 / 0.25) * 100.0)
    # 3. Model uncertainty risk (25%)
    unc_raw = _clamp((1.0 - min(dist / 0.15, 1.0)) * 100.0)
    # 4. Data / liquidity / gap risk (15%) — currency-aware note (USD carries wider spread premium!)
    dq_raw = _clamp(20.0 + (25.0 if anomaly else 0.0) + (20.0 if gap_days > 5 else 0.0) + (15.0 if currency == "USD" else 0.0))

    dims = [
        RiskDimension(name="volatility", raw_score=round(vol_raw, 2), weight=0.35, weighted_contribution=round(vol_raw * 0.35, 2), note=f"rvol_20={rvol_20:.4f}"),
        RiskDimension(name="drawdown", raw_score=round(dd_raw, 2), weight=0.25, weighted_contribution=round(dd_raw * 0.25, 2), note=f"dd_20={dd_20:.4f}"),
        RiskDimension(name="model_uncertainty", raw_score=round(unc_raw, 2), weight=0.25, weighted_contribution=round(unc_raw * 0.25, 2), note=f"|p_cal-0.5|={dist:.4f}"),
        RiskDimension(name="data_gap_currency", raw_score=round(dq_raw, 2), weight=0.15, weighted_contribution=round(dq_raw * 0.15, 2), note=f"currency={currency}, anomaly={anomaly}"),
    ]
    total = round(sum(d.weighted_contribution for d in dims), 2)
    cat: Literal["LOW", "MODERATE", "ELEVATED", "HIGH"] = (
        "HIGH" if total >= 70 else ("ELEVATED" if total >= 50 else ("MODERATE" if total >= 30 else "LOW"))
    )
    return TechnicalRiskAssessment(total_score=total, category=cat, currency=currency, dimensions=dims)


def build_evidence_items(feat: dict[str, Any], prediction: str) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
    sup: list[EvidenceItem] = []
    conf: list[EvidenceItem] = []

    def _add(factor: str, val: Optional[float], bullish: bool, msg: str) -> None:
        is_sup = (bullish and prediction == "UP") or ((not bullish) and prediction == "DOWN")
        bucket = sup if is_sup else conf
        prefix = "SUP" if is_sup else "CONF"
        pol: Literal["SUPPORTING", "CONFLICTING"] = "SUPPORTING" if is_sup else "CONFLICTING"
        bucket.append(EvidenceItem(ref_id=f"{prefix}:{factor}", polarity=pol, factor=factor, value=None if val is None else round(float(val), 5), summary=msg))

    for factor, label in (("ret_1", "1-day return"), ("ret_5", "5-day return"), ("close_sma_20_ratio", "Close vs SMA20")):
        v = feat.get(factor)
        if v is not None and np.isfinite(float(v)):
            fv = float(v)
            _add(factor, fv, fv >= 0.0, f"{label} is {fv*100:.2f}%.")

    rsi = feat.get("rsi_14")
    if rsi is not None and np.isfinite(float(rsi)):
        rv = float(rsi)
        if rv >= 70:
            _add("rsi_14_overbought", rv, False, f"RSI(14) is elevated at {rv:.1f}.")
        elif rv <= 30:
            _add("rsi_14_oversold", rv, True, f"RSI(14) is oversold at {rv:.1f}.")

    return sup, conf
