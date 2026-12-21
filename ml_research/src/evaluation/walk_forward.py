"""
Stage 5 — Preregistered Nested Walk-Forward Protocol & Hard Quarantine Enforcement.

NON-NEGOTIABLE SAFEGUARDS:
1. Any row with `trade_date >= 2025-07-01` OR `target_obs_date >= 2025-07-01` is sealed
   inside QUARANTINED_TEST and raises `QuarantineViolationError` if passed into any
   training / HPO / feature-selection / calibration / model-selection slice.
2. Every split boundary purges strictly by ACTUAL `target_obs_date < next_split_start`
   (never relying on an arbitrary calendar gap).
3. Fold-internal eligibility (`sym_cum_rows >= min_rows` strictly up to fold cutoff).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

QUARANTINE_DATE = pd.Timestamp("2025-07-01")


class QuarantineViolationError(RuntimeError):
    """Raised if quarantined test data (>= 2025-07-01) leaks into development slices."""


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: str
    inner_val_start: str
    inner_val_end: str
    cal_val_start: str
    cal_val_end: str
    test_start: str
    test_end: str


PREREGISTERED_FOLDS: tuple[WalkForwardFold, ...] = (
    WalkForwardFold(
        fold_id="WF-1",
        inner_val_start="2020-01-01", inner_val_end="2020-06-30",
        cal_val_start="2020-07-01",   cal_val_end="2020-12-31",
        test_start="2021-01-01",      test_end="2021-12-31",
    ),
    WalkForwardFold(
        fold_id="WF-2",
        inner_val_start="2021-01-01", inner_val_end="2021-06-30",
        cal_val_start="2021-07-01",   cal_val_end="2021-12-31",
        test_start="2022-01-01",      test_end="2022-12-31",
    ),
    WalkForwardFold(
        fold_id="WF-3",
        inner_val_start="2022-01-01", inner_val_end="2022-06-30",
        cal_val_start="2022-07-01",   cal_val_end="2022-12-31",
        test_start="2023-01-01",      test_end="2023-12-31",
    ),
    WalkForwardFold(
        fold_id="WF-4",
        inner_val_start="2023-01-01", inner_val_end="2023-06-30",
        cal_val_start="2023-07-01",   cal_val_end="2023-12-31",
        test_start="2024-01-01",      test_end="2024-09-30",
    ),
    WalkForwardFold(
        fold_id="WF-5",
        inner_val_start="2024-01-01", inner_val_end="2024-05-31",
        cal_val_start="2024-06-01",   cal_val_end="2024-09-30",
        test_start="2024-10-01",      test_end="2025-06-30",
    ),
)


def assert_not_quarantined(df: pd.DataFrame, context: str = "dev") -> None:
    """Fail-closed quarantine assertion protecting >= 2025-07-01."""
    if df.empty:
        return
    td = pd.to_datetime(df["trade_date"])
    if (td >= QUARANTINE_DATE).any():
        bad = td[td >= QUARANTINE_DATE].min().strftime("%Y-%m-%d")
        raise QuarantineViolationError(f"[{context}] trade_date >= 2025-07-01 detected (min={bad})")
    if "target_obs_date" in df.columns:
        tod = pd.to_datetime(df["target_obs_date"])
        if (tod.notna() & (tod >= QUARANTINE_DATE)).any():
            bad = tod[tod >= QUARANTINE_DATE].min().strftime("%Y-%m-%d")
            raise QuarantineViolationError(f"[{context}] target_obs_date >= 2025-07-01 detected (min={bad})")


def split_dev_and_quarantine(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically partition panel into development (<= 2025-06-30) and quarantined test."""
    td = pd.to_datetime(df["trade_date"])
    tod = pd.to_datetime(df["target_obs_date"]) if "target_obs_date" in df.columns else pd.Series(pd.NaT, index=df.index)
    is_q = (td >= QUARANTINE_DATE) | (tod.notna() & (tod >= QUARANTINE_DATE))
    dev = df.loc[~is_q].copy()
    quar = df.loc[is_q].copy()
    assert_not_quarantined(dev, context="split_dev")
    return dev, quar


def eligible_symbols_as_of(df: pd.DataFrame, as_of_date: pd.Timestamp, min_rows: int) -> set[str]:
    """
    Point-in-time eligible symbol cohort strictly using observations with trade_date <= as_of_date.
    Zero future row-count lookahead!
    """
    hist = df.loc[pd.to_datetime(df["trade_date"]) <= as_of_date]
    counts = hist.groupby("symbol").size()
    return set(counts[counts >= min_rows].index.astype(str))


def get_fold_indices(
    df: pd.DataFrame,
    fold: WalkForwardFold,
    *,
    target_col: str = "target_T1_up_down",
    min_rows: int = 120,
    train_window_years: Optional[int] = None,
    allow_quarantine_for_final_only: bool = False,
) -> dict[str, np.ndarray]:
    """
    Return exact purged integer positional indices for train, inner_val, cal_val, test.
    Enforces:
    - Exact label-date purging (`target_obs_date < next_split_start`) at EVERY boundary.
    - Hard quarantine assertion unless `allow_quarantine_for_final_only=True`.
    - Fold-internal symbol eligibility (`MIN_ROWS` evaluated strictly at inner_val_start - 1d).
    """
    if not allow_quarantine_for_final_only:
        assert_not_quarantined(df, context=f"fold_{fold.fold_id}")

    td = pd.to_datetime(df["trade_date"])
    tod = pd.to_datetime(df["target_obs_date"])
    has_y = df[target_col].notna() if target_col in df.columns else pd.Series(True, index=df.index)

    iv_s = pd.Timestamp(fold.inner_val_start)
    iv_e = pd.Timestamp(fold.inner_val_end)
    cv_s = pd.Timestamp(fold.cal_val_start)
    cv_e = pd.Timestamp(fold.cal_val_end)
    te_s = pd.Timestamp(fold.test_start)
    te_e = pd.Timestamp(fold.test_end)

    # Purged masks (actual label observation date strictly before next split starts!)
    tr_mask = (td < iv_s) & tod.notna() & (tod < iv_s) & has_y
    if train_window_years is not None:
        tr_start = iv_s - pd.DateOffset(years=train_window_years)
        tr_mask &= (td >= tr_start)

    iv_mask = (td >= iv_s) & (td <= iv_e) & tod.notna() & (tod < cv_s) & has_y
    cv_mask = (td >= cv_s) & (td <= cv_e) & tod.notna() & (tod < te_s) & has_y
    # Outer test purged at te_e + 1 day (so WF-5 never leaks target_obs_date >= 2025-07-01)
    te_mask = (td >= te_s) & (td <= te_e) & tod.notna() & (tod <= te_e) & has_y

    # Point-in-time eligibility for training universe (strictly as of iv_s - 1 day)
    # Note: test evaluation keeps rows meeting causal `sym_cum_rows >= min_rows` at prediction time
    train_elig = eligible_symbols_as_of(df, iv_s - pd.Timedelta(days=1), min_rows=min_rows)
    tr_mask &= df["symbol"].astype(str).isin(train_elig)

    if "sym_cum_rows" in df.columns:
        iv_mask &= (df["sym_cum_rows"] >= min_rows)
        cv_mask &= (df["sym_cum_rows"] >= min_rows)
        te_mask &= (df["sym_cum_rows"] >= min_rows)

    return {
        "train": np.flatnonzero(tr_mask.to_numpy()),
        "inner_val": np.flatnonzero(iv_mask.to_numpy()),
        "cal_val": np.flatnonzero(cv_mask.to_numpy()),
        "test": np.flatnonzero(te_mask.to_numpy()),
    }
