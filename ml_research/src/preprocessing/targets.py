"""
Stage 3 — Target Construction (T1..T4) with Strict Next-EGX-Session Alignment.

Eliminates V1's jump-censoring lookahead:
- We do NOT drop day `t` retroactively just because `|r_{t+1}| > 35%` unless analyzing
  extreme-move sensitivity explicitly. Instead we record `extreme_next_ret_flag` as an
  evaluation diagnostic only (NEVER as a feature!).
- Strict horizon alignment checks `elapsed_egx_sessions == 1`.
- Point-in-time `sym_cum_rows` enables fold-internal `MIN_ROWS` eligibility (zero future
  row-count lookahead like V1's TAQA issue).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EXACT_FLAT_TOL = 1e-9
TICK_FLAT_TOL = 1e-4
EXTREME_RET_DIAG_THRESH = 0.35


def build_targets_and_eligibility(df_with_sessions: pd.DataFrame) -> pd.DataFrame:
    """Add T1, T1_any_next_bar, T2, T3, T4, and point-in-time eligibility columns."""
    out = df_with_sessions.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    # Strictly causal cumulative row count up to and including day t (for point-in-time MIN_ROWS)
    out["sym_cum_rows"] = (out.groupby("symbol", sort=False).cumcount() + 1).astype(np.int32)

    # Also compute causal contiguous count reset ONLY by a long trading halt (> 45 calendar days)
    # Note: this uses ONLY past gap info `cal_days_since_prev_bar`, strictly causal!
    long_gap = out["cal_days_since_prev_bar"].fillna(0) > 45
    out["causal_seg_id"] = long_gap.groupby(out["symbol"], sort=False).cumsum().astype(np.int32)
    out["causal_seg_cum_rows"] = (
        out.groupby(["symbol", "causal_seg_id"], sort=False).cumcount() + 1
    ).astype(np.int32)

    # Raw next return (to next available bar)
    next_ret = (out["next_close"] / out["close"]) - 1.0
    out["next_ret_any_bar"] = next_ret.astype("float64")
    out["is_strict_next_session"] = (out["elapsed_egx_sessions"] == 1.0)
    out["extreme_next_ret_flag"] = (next_ret.abs() > EXTREME_RET_DIAG_THRESH).fillna(False).astype(np.int8)

    # Strict next-EGX-session return (T4)
    strict_ret = np.where(out["is_strict_next_session"] & np.isfinite(next_ret), next_ret, np.nan)
    out["target_T4_next_ret"] = strict_ret
    out["target_T4_log_ret"] = np.where(
        out["is_strict_next_session"] & (out["next_close"] > 0) & (out["close"] > 0),
        np.log(out["next_close"] / out["close"]),
        np.nan,
    )

    # T1: strict next-EGX-session UP(1)/DOWN(0), excluding exact flats (|ret| <= 1e-9)
    t1 = np.full(len(out), np.nan, dtype=np.float64)
    valid_t1 = out["is_strict_next_session"] & np.isfinite(strict_ret) & (np.abs(strict_ret) > EXACT_FLAT_TOL)
    t1[valid_t1] = (strict_ret[valid_t1] > 0.0).astype(np.float64)
    out["target_T1_up_down"] = t1

    # T1_any_next_bar (diagnostic parity against V1's "next available row" convention)
    t1_any = np.full(len(out), np.nan, dtype=np.float64)
    valid_any = np.isfinite(next_ret) & (np.abs(next_ret) > EXACT_FLAT_TOL)
    t1_any[valid_any] = (next_ret[valid_any] > 0.0).astype(np.float64)
    out["target_T1_any_next_bar"] = t1_any

    # T2: strict next-EGX-session UP(1) vs NOT_UP(0) (flats included as 0)
    t2 = np.full(len(out), np.nan, dtype=np.float64)
    valid_t2 = out["is_strict_next_session"] & np.isfinite(strict_ret)
    t2[valid_t2] = (strict_ret[valid_t2] > EXACT_FLAT_TOL).astype(np.float64)
    out["target_T2_up_not_up"] = t2

    # T3: strict next-EGX-session 3-class: DOWN(0), FLAT(1), UP(2) using tick-aware tolerance
    t3 = np.full(len(out), np.nan, dtype=np.float64)
    t3[valid_t2 & (strict_ret < -TICK_FLAT_TOL)] = 0.0
    t3[valid_t2 & (np.abs(strict_ret) <= TICK_FLAT_TOL)] = 1.0
    t3[valid_t2 & (strict_ret > TICK_FLAT_TOL)] = 2.0
    out["target_T3_3class"] = t3

    out["is_exact_flat_next"] = (valid_t2 & (np.abs(strict_ret) <= EXACT_FLAT_TOL)).astype(np.int8)
    out["is_tick_flat_next"] = (valid_t2 & (np.abs(strict_ret) <= TICK_FLAT_TOL)).astype(np.int8)

    # Quarantine flag: strictly sealed >= 2025-07-01 by EITHER trade_date OR target_obs_date!
    cutoff = pd.Timestamp("2025-07-01")
    out["is_quarantined_test"] = (
        (out["trade_date"] >= cutoff)
        | (out["target_obs_date"].notna() & (out["target_obs_date"] >= cutoff))
    )
    return out
