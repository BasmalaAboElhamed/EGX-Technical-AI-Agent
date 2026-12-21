"""
Stage 3 — Observed EGX Trading Calendar & Elapsed-Session Calculator.

Provenance honesty:
- Derives `INFERRED_EXCHANGE_SESSION` dates from the cross-section of active
  ordinary equities trading on the EGX (default >= min_active_symbols per day
  or >= 10% of the active universe on that year).
- Never fabricates official exchange-holiday verification.
- Tags weekends (EGX Fri–Sat) and observed multi-day gaps explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_egx_session_calendar(
    df: pd.DataFrame,
    *,
    min_active_symbols_floor: int = 5,
    min_active_frac_of_year_max: float = 0.15,
) -> pd.DataFrame:
    """
    Build ordered observed EGX trading session index from panel OHLCV data.
    Returns DataFrame with columns:
      trade_date, session_idx, day_of_week, is_egx_weekend, active_symbols, calendar_provenance
    """
    daily_counts = (
        df.groupby("trade_date")["symbol"]
        .nunique()
        .reset_index(name="active_symbols")
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    daily_counts["year"] = daily_counts["trade_date"].dt.year
    year_max = daily_counts.groupby("year")["active_symbols"].transform("max")
    threshold = np.maximum(min_active_symbols_floor, np.floor(year_max * min_active_frac_of_year_max))
    # Remove anomalous weekend/sparse glitch dates if any
    sessions = daily_counts.loc[daily_counts["active_symbols"] >= threshold].copy()
    sessions = sessions.sort_values("trade_date").reset_index(drop=True)
    sessions["session_idx"] = np.arange(len(sessions), dtype=np.int32)
    sessions["day_of_week"] = sessions["trade_date"].dt.dayofweek.astype(np.int8)
    sessions["is_egx_weekend"] = sessions["day_of_week"].isin([4, 5])  # Fri=4, Sat=5
    sessions["calendar_provenance"] = "INFERRED_EXCHANGE_SESSION"
    return sessions


def attach_session_indices(
    df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    *,
    exclude_off_calendar: bool = True,
) -> pd.DataFrame:
    """Attach `session_idx`, `elapsed_egx_sessions`, and `elapsed_calendar_days` to next bar."""
    out = df.merge(calendar_df[["trade_date", "session_idx"]], on="trade_date", how="left")
    if exclude_off_calendar:
        out = out.loc[out["session_idx"].notna()].copy()
    out = out.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    grp = out.groupby("symbol", sort=False)
    out["prev_session_idx"] = grp["session_idx"].shift(1)
    out["sessions_since_prev_bar"] = (out["session_idx"] - out["prev_session_idx"]).astype("float32")
    out["prev_trade_date"] = grp["trade_date"].shift(1)
    out["cal_days_since_prev_bar"] = (out["trade_date"] - out["prev_trade_date"]).dt.days.astype("float32")

    out["target_obs_date"] = grp["trade_date"].shift(-1)
    out["next_session_idx"] = grp["session_idx"].shift(-1)
    out["next_close"] = grp["close"].shift(-1)
    out["elapsed_egx_sessions"] = (out["next_session_idx"] - out["session_idx"]).astype("float32")
    out["elapsed_calendar_days"] = (out["target_obs_date"] - out["trade_date"]).dt.days.astype("float32")
    return out
