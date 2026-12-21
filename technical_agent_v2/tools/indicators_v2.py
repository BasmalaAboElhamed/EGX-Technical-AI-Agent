"""
Strict Train-Serving Parity Indicators & Raw OHLC Validator for Technical Agent V2.

Reuses the exact causal feature logic from `ml_research/src/features/engineer.py`
so live serving features match Stage 4/10 training features identically.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR / "ml_research" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "ml_research" / "src"))

from preprocessing.canonical import classify_ohlc_violation  # noqa: E402
from preprocessing.cleaner import build_variant  # noqa: E402
from features.engineer import compute_v2_features  # noqa: E402


def validate_latest_bar_strict(bar: dict[str, Any]) -> tuple[bool, str, str]:
    """
    Validate a live latest bar WITHOUT silent `last_price -> close` substitution
    or `[low, high]` stretching.
    Returns (is_valid, ohlc_violation_type, error_detail).
    """
    def _f(v: Any) -> Optional[float]:
        try:
            x = float(v)
            return x if np.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    o = _f(bar.get("open"))
    h = _f(bar.get("high"))
    l = _f(bar.get("low"))
    c = _f(bar.get("close"))

    if o is not None and o <= 0:
        o = None  # unobserved open normalized honestly

    vtype, vmag = classify_ohlc_violation(o, h, l, c)
    if vtype != "CLEAN":
        return False, vtype, f"Raw OHLC violation: {vtype} (rel_mag={vmag:.5f})"
    return True, "CLEAN", ""


def build_features_for_universe(
    hist_by_sym: dict[str, pd.DataFrame],
    live_bar_by_sym: dict[str, dict[str, Any]],
    as_of_date: str,
    dataset_variant: str = "C",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Merge historical context + live bar strictly in memory and compute causal V2 features.
    Returns (latest_date_features_df, all_feature_cols).
    """
    target_ts = pd.Timestamp(as_of_date)
    frames: list[pd.DataFrame] = []
    for sym, hdf in hist_by_sym.items():
        if hdf.empty:
            continue
        d = hdf[hdf["trade_date"] < target_ts].copy()
        cur_default = str(d["currency"].iloc[-1]) if "currency" in d.columns and len(d) else "EGP"
        if sym in live_bar_by_sym:
            lb = live_bar_by_sym[sym]
            l_row = pd.DataFrame([{
                "symbol": sym,
                "trade_date": pd.Timestamp(lb["trade_date"]),
                "open": pd.to_numeric(lb.get("open"), errors="coerce"),
                "open_observed": bool(lb.get("open_observed")) if lb.get("open_observed") is not None else False,
                "high": pd.to_numeric(lb.get("high"), errors="coerce"),
                "low": pd.to_numeric(lb.get("low"), errors="coerce"),
                "close": pd.to_numeric(lb.get("close"), errors="coerce"),
                "volume": pd.to_numeric(lb.get("volume"), errors="coerce"),
                "currency": str(lb.get("currency") or cur_default).upper(),
                "is_final": lb.get("is_final"),
                "source": str(lb.get("source") or "live"),
            }])
            d = pd.concat([d, l_row], ignore_index=True)
        if d.empty:
            continue
        d["open"] = pd.to_numeric(d["open"], errors="coerce")
        d.loc[d["open"].notna() & (d["open"] <= 0), "open"] = np.nan
        d["open_missing_flag"] = (~(d["open"].notna() & (d["open"] > 0))).astype(np.int8)
        d["instrument_class"] = "RIGHTS_ISSUE" if sym.endswith(("_R1", "_R2", "_R3")) else "ORDINARY_EQUITY"

        vtypes = []
        vmags = []
        for o, h, l, c in zip(d["open"], d["high"], d["low"], d["close"]):
            vt, vm = classify_ohlc_violation(
                None if pd.isna(o) else float(o),
                None if pd.isna(h) else float(h),
                None if pd.isna(l) else float(l),
                None if pd.isna(c) else float(c),
            )
            vtypes.append(vt)
            vmags.append(vm)
        d["ohlc_violation_type"] = vtypes
        d["ohlc_violation_magnitude"] = vmags
        d["envelope_repaired_flag"] = np.int8(0)
        bad_hlc = d["ohlc_violation_type"].isin(["MISSING_HLC", "NON_POSITIVE_PRICE", "HIGH_LT_LOW"])
        d["price_validity_status"] = np.where(
            bad_hlc, "INVALID_HLC", np.where(d["ohlc_violation_type"] == "CLEAN", "CLEAN", "ENVELOPE_ANOMALY")
        )
        d["cal_days_since_prev_bar"] = d["trade_date"].diff().dt.days.fillna(1.0)
        frames.append(d)

    if not frames:
        return pd.DataFrame(), []
    panel = pd.concat(frames, ignore_index=True)
    var_df, _ = build_variant(panel, dataset_variant, exclude_rights=True, exclude_zero_volume=False)
    feat_df, feat_cols = compute_v2_features(var_df)
    latest = feat_df[feat_df["trade_date"] == target_ts].copy()
    return latest, feat_cols
