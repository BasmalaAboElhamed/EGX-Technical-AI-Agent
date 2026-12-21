"""
V2.2 Versioned Live-Data Adapter Overlay (R1 + R2 + R5).

Wraps frozen `fetch_daily_snapshot_v2` read-only without modifying `technical_agent_v2`.
Preserves `feed_complete=None` unless independently verified (never promotes API
`dataset_complete=True`!), carries `source_timestamp` and explicit `finality_source`,
and builds `FeedCompletenessMetadataV22`.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from technical_agent_v2.adapters.live_client_v2 import fetch_daily_snapshot_v2
from ..schemas import FeedCompletenessMetadataV22


def build_feed_completeness_meta(
    *,
    expected_universe: list[str],
    bars_by_symbol: dict[str, dict[str, Any]],
    status_meta: Optional[dict[str, Any]] = None,
    captured_at_utc: Optional[str] = None,
    pagination_complete: Optional[bool] = None,
    independently_verified_feed_complete: Optional[bool] = None,
) -> FeedCompletenessMetadataV22:
    sm = status_meta or {}
    exp_set = set(s.upper() for s in expected_universe)
    ret_set = set(s.upper() for s in bars_by_symbol.keys())
    missing = sorted(exp_set - ret_set)

    cur_counts: dict[str, int] = {}
    for b in bars_by_symbol.values():
        c = str(b.get("currency") or "UNKNOWN").upper()
        cur_counts[c] = cur_counts.get(c, 0) + 1

    src_ts_str = sm.get("latest_source_timestamp")
    delay_min: Optional[float] = None
    if src_ts_str and captured_at_utc:
        try:
            s_dt = datetime.fromisoformat(str(src_ts_str).replace("Z", "+00:00"))
            c_dt = datetime.fromisoformat(str(captured_at_utc).replace("Z", "+00:00"))
            delay_min = round((c_dt - s_dt).total_seconds() / 60.0, 2)
        except ValueError:
            pass

    limits = [
        "Independent exchange-feed completeness is UNVERIFIED (feed_complete=None)."
        if independently_verified_feed_complete is None
        else f"Feed completeness explicitly provided: {independently_verified_feed_complete}.",
        "API dataset_complete=True reflects local collection completion, not official exchange completeness.",
        "Observed ~16-minute source delay is NOT a verified provider SLA.",
    ]
    if missing:
        limits.append(f"{len(missing)} expected registry symbols absent from latest snapshot.")

    return FeedCompletenessMetadataV22(
        feed_complete=independently_verified_feed_complete,
        api_dataset_complete=sm.get("dataset_complete"),
        pagination_complete=pagination_complete,
        expected_registry_count=len(exp_set),
        returned_unique_count=len(ret_set),
        missing_symbols_count=len(missing),
        missing_symbols=missing,
        source_timestamp_max=str(src_ts_str) if src_ts_str is not None else None,
        captured_at_utc=captured_at_utc,
        source_delay_minutes=delay_min,
        currency_counts=cur_counts,
        limitations=limits,
    )


def enrich_bar_provenance_v22(bar: dict[str, Any]) -> dict[str, Any]:
    """Attach explicit non-mutating V2.2 finality_source hint on legacy EGX Beta bars."""
    out = dict(bar)
    src = str(out.get("source") or "").strip().lower()
    if "finality_source" not in out or out.get("finality_source") is None:
        if src in ("egx_beta_fastapi", "egx_beta_sqlite", "egx_beta_market_watch"):
            if out.get("is_final") is None:
                out["finality_source"] = "UNKNOWN"
            else:
                out["finality_source"] = "REPO_TEMPORAL_RULE"
        else:
            out["finality_source"] = "UNKNOWN"
    return out


def fetch_daily_snapshot_v22(
    base_url: str = "http://127.0.0.1:8000",
    *,
    as_of_date: Optional[str] = None,
    expected_universe: Optional[list[str]] = None,
    symbols: Optional[list[str]] = None,
    timeout_sec: float = 15.0,
    page_limit: int = 500,
    max_pages: int = 20,
    client: Any = None,
    captured_at_utc: Optional[str] = None,
) -> dict[str, Any]:
    """Non-mutating V2.2 wrapper around `fetch_daily_snapshot_v2` preserving provenance & feed_complete=None."""
    snap = fetch_daily_snapshot_v2(
        base_url=base_url,
        as_of_date=as_of_date,
        symbols=symbols,
        timeout_sec=timeout_sec,
        page_limit=page_limit,
        max_pages=max_pages,
        client=client,
    )
    raw_bars = snap.get("bars_by_symbol") or {}
    enriched = {s: enrich_bar_provenance_v22(b) for s, b in raw_bars.items()}
    exp_list = list(expected_universe) if expected_universe is not None else sorted(enriched.keys())
    fc_meta = build_feed_completeness_meta(
        expected_universe=exp_list,
        bars_by_symbol=enriched,
        status_meta=snap.get("status_meta"),
        captured_at_utc=captured_at_utc,
        pagination_complete=(not bool(snap.get("pagination_truncated"))) if snap.get("ok") else False,
        independently_verified_feed_complete=None,
    )
    return {
        **snap,
        "bars_by_symbol": enriched,
        "feed_complete": None,
        "feed_completeness_meta": fc_meta,
    }
