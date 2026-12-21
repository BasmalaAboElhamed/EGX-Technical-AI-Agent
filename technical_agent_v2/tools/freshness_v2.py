"""
EGX Session Freshness, Cairo Temporal Finality Guard, and Holiday Helper (V2).

Preserves the approved EGX Sun-Thu session schedule and Africa/Cairo cutoffs:
- Active trading session: < 14:30 Cairo
- Closing / finalization buffer: 14:30 - 14:45 Cairo
- Post-close finalized boundary: >= 14:45 Cairo

Always preserves provenance honesty (`configured_egx_holidays` vs `unverified`
vs `verified_exchange_calendar`); never fabricates official EGX calendar data.
"""
from __future__ import annotations

import datetime as dt
from typing import Optional
from zoneinfo import ZoneInfo

CAIRO_TZ = ZoneInfo("Africa/Cairo")
# EGX trading weekdays in Python datetime.weekday(): Sun=6, Mon=0, Tue=1, Wed=2, Thu=3
EGX_TRADING_WEEKDAYS = frozenset({6, 0, 1, 2, 3})

# Configured (NOT officially exchange-verified) known Egyptian public holidays
# for staleness session counting (2025-2026 subset matching V1 reference policy).
CONFIGURED_EGX_HOLIDAYS: frozenset[str] = frozenset({
    "2025-01-07", "2025-01-25", "2025-03-30", "2025-03-31", "2025-04-01",
    "2025-04-20", "2025-04-21", "2025-04-25", "2025-05-01", "2025-06-05",
    "2025-06-06", "2025-06-07", "2025-06-08", "2025-06-26", "2025-07-23",
    "2025-09-04", "2025-10-09",
    "2026-01-07", "2026-01-25", "2026-03-20", "2026-03-21", "2026-03-22",
    "2026-04-12", "2026-04-13", "2026-04-25", "2026-05-01", "2026-05-26",
    "2026-05-27", "2026-05-28", "2026-06-16", "2026-07-23", "2026-08-26",
    "2026-10-06",
})

MARKET_CLOSE_TIME = dt.time(14, 30)
FINALIZATION_CUTOFF_TIME = dt.time(14, 45)


def is_egx_trading_day(d: dt.date, holidays: Optional[frozenset[str]] = CONFIGURED_EGX_HOLIDAYS) -> bool:
    if d.weekday() not in EGX_TRADING_WEEKDAYS:
        return False
    if holidays and d.strftime("%Y-%m-%d") in holidays:
        return False
    return True


def count_missed_egx_sessions(
    last_bar_date: str,
    as_of_date: str,
    *,
    holidays: Optional[frozenset[str]] = CONFIGURED_EGX_HOLIDAYS,
) -> int:
    """Count EGX trading sessions strictly after last_bar_date up to and including as_of_date."""
    d_last = dt.date.fromisoformat(last_bar_date[:10])
    d_asof = dt.date.fromisoformat(as_of_date[:10])
    if d_asof <= d_last:
        return 0
    missed = 0
    cur = d_last + dt.timedelta(days=1)
    while cur <= d_asof:
        if is_egx_trading_day(cur, holidays=holidays):
            missed += 1
        cur += dt.timedelta(days=1)
    return missed


def evaluate_cairo_temporal_finality(
    as_of_date: str,
    evaluation_datetime_utc: Optional[str | dt.datetime],
) -> dict[str, Optional[str | bool]]:
    """
    When `evaluation_datetime_utc` is supplied (live operational mode), enforce
    Africa/Cairo market-close & finalization buffer rules on `as_of_date`.
    When `None` (historical replay), return neutral `replay_unbounded` status so
    historical dates never inherit unrelated live-clock state.
    """
    if evaluation_datetime_utc is None:
        return {
            "temporal_status": "HISTORICAL_REPLAY_NO_LIVE_CLOCK",
            "allow_finalized_prediction": True,
            "cairo_local_iso": None,
        }
    if isinstance(evaluation_datetime_utc, str):
        s = evaluation_datetime_utc.strip().replace("Z", "+00:00")
        ev_utc = dt.datetime.fromisoformat(s)
        if ev_utc.tzinfo is None:
            ev_utc = ev_utc.replace(tzinfo=dt.timezone.utc)
    else:
        ev_utc = evaluation_datetime_utc
        if ev_utc.tzinfo is None:
            ev_utc = ev_utc.replace(tzinfo=dt.timezone.utc)

    cairo_dt = ev_utc.astimezone(CAIRO_TZ)
    d_asof = dt.date.fromisoformat(as_of_date[:10])
    d_cairo = cairo_dt.date()

    if d_asof > d_cairo:
        return {
            "temporal_status": "FUTURE_SESSION_DATE",
            "allow_finalized_prediction": False,
            "cairo_local_iso": cairo_dt.isoformat(),
        }
    if d_asof < d_cairo:
        return {
            "temporal_status": "PAST_SESSION_DATE",
            "allow_finalized_prediction": True,
            "cairo_local_iso": cairo_dt.isoformat(),
        }
    # Same calendar date in Cairo
    t_local = cairo_dt.time()
    if t_local < MARKET_CLOSE_TIME:
        return {
            "temporal_status": "ACTIVE_SESSION_PRE_CLOSE",
            "allow_finalized_prediction": False,
            "cairo_local_iso": cairo_dt.isoformat(),
        }
    if t_local < FINALIZATION_CUTOFF_TIME:
        return {
            "temporal_status": "CLOSING_FINALIZATION_BUFFER",
            "allow_finalized_prediction": False,
            "cairo_local_iso": cairo_dt.isoformat(),
        }
    return {
        "temporal_status": "POST_CLOSE_FINALIZED_WINDOW",
        "allow_finalized_prediction": True,
        "cairo_local_iso": cairo_dt.isoformat(),
    }
