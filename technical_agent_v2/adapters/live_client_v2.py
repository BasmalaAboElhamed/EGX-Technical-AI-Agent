"""
Non-Mutating Live FastAPI Client Adapter for Technical Agent V2.

Preserves existing EGX Beta FastAPI endpoints verbatim:
- `/health`
- `/api/v1/status`
- `/api/v1/ohlcv/daily`

Enforces:
- Zero database or frozen-artifact mutation.
- Symbol- and date-scoped `is_final` propagation (a final bar for COMI never finalizes ABUK).
- Explicit preservation of `feed_complete=None` when date-scoped completeness is unverified.
- Zero silent `last_price -> close` substitution or `[low, high]` stretching.
"""
from __future__ import annotations

from typing import Any, Optional
import httpx


def _bars_conflict(a: dict[str, Any], b: dict[str, Any]) -> bool:
    for k in ("open", "high", "low", "close", "volume", "is_final", "currency"):
        va, vb = a.get(k), b.get(k)
        if va is None and vb is None:
            continue
        if va != vb:
            try:
                if va is not None and vb is not None and abs(float(va) - float(vb)) <= 1e-6:
                    continue
            except (TypeError, ValueError):
                pass
            return True
    return False


def fetch_daily_snapshot_v2(
    base_url: str = "http://127.0.0.1:8000",
    *,
    as_of_date: Optional[str] = None,
    symbols: Optional[list[str]] = None,
    timeout_sec: float = 15.0,
    page_limit: int = 500,
    max_pages: int = 20,
    client: Any = None,
) -> dict[str, Any]:
    """
    Fetch non-mutating daily OHLCV snapshot via existing FastAPI endpoints.
    Supports multi-page limit/offset pagination, pagination_total checks, and
    explicit conflicting-duplicate rejection. Accepts optional `httpx`/FastAPI `TestClient`.
    """
    owns_client = client is None
    sess = client if client is not None else httpx.Client(base_url=base_url, timeout=timeout_sec)
    try:
        r_status = sess.get("/api/v1/status")
        if r_status.status_code != 200:
            return {"ok": False, "error": f"STATUS_HTTP_{r_status.status_code}", "bars_by_symbol": {}, "feed_complete": None}
        status_json = r_status.json()

        raw_items: list[dict[str, Any]] = []
        offset = 0
        pages_fetched = 0
        pagination_total: Optional[int] = None
        pagination_truncated = False

        while pages_fetched < max_pages:
            params: dict[str, Any] = {"limit": page_limit, "offset": offset}
            if as_of_date:
                params["trade_date"] = as_of_date
                params["date"] = as_of_date
            r_bars = sess.get("/api/v1/ohlcv/daily", params=params)
            if r_bars.status_code != 200:
                return {"ok": False, "error": f"OHLCV_HTTP_{r_bars.status_code}", "bars_by_symbol": {}, "feed_complete": None}
            payload = r_bars.json()
            pages_fetched += 1

            if isinstance(payload, list):
                page_items = payload
                has_more = False
            else:
                page_items = payload.get("data") or payload.get("items") or payload.get("bars") or []
                meta = payload.get("pagination") or payload
                tot = meta.get("total")
                if tot is not None and pagination_total is None:
                    try:
                        pagination_total = int(tot)
                    except (TypeError, ValueError):
                        pass
                hm = meta.get("has_more")
                if hm is not None:
                    has_more = bool(hm)
                else:
                    has_more = len(page_items) >= page_limit

            if not page_items:
                break
            raw_items.extend(page_items)
            offset += len(page_items)
            if not has_more:
                break
            if pages_fetched >= max_pages:
                pagination_truncated = True

        if pagination_total is not None and len(raw_items) < pagination_total:
            pagination_truncated = True

        allow = {s.upper() for s in symbols} if symbols else None
        bars_by_sym: dict[str, dict[str, Any]] = {}
        duplicates: list[str] = []
        conflicting_duplicates: list[str] = []
        for item in raw_items:
            sym = str(item.get("symbol", "")).strip().upper()
            if not sym:
                continue
            if allow is not None and sym not in allow:
                continue
            tdate = str(item.get("trade_date") or item.get("date") or "")[:10]
            if as_of_date and tdate and tdate != as_of_date:
                continue
            is_final_raw = item.get("is_final")
            norm_bar = {
                "symbol": sym,
                "trade_date": tdate,
                "open": item.get("open"),
                "open_observed": item.get("open_observed"),
                "high": item.get("high"),
                "low": item.get("low"),
                "close": item.get("close"),
                "last_price": item.get("last_price"),
                "previous_close": item.get("previous_close"),
                "volume": item.get("volume"),
                "traded_value": item.get("traded_value"),
                "number_of_trades": item.get("number_of_trades"),
                "currency": str(item.get("currency") or "UNKNOWN").upper(),
                "is_final": None if is_final_raw is None else bool(is_final_raw),
                "source_timestamp": item.get("source_timestamp"),
                "source": "egx_beta_fastapi",
            }
            if sym in bars_by_sym:
                duplicates.append(sym)
                if _bars_conflict(bars_by_sym[sym], norm_bar):
                    conflicting_duplicates.append(sym)
                    bars_by_sym[sym]["conflicting_duplicate"] = True
                continue
            bars_by_sym[sym] = norm_bar

        # Never infer date-scoped historical completeness from status flags, row count, or pagination success!
        return {
            "ok": not pagination_truncated,
            "error": "PAGINATION_INCOMPLETE" if pagination_truncated else None,
            "as_of_date": as_of_date,
            "status_meta": status_json,
            "bars_by_symbol": bars_by_sym,
            "duplicates": duplicates,
            "conflicting_duplicates": sorted(set(conflicting_duplicates)),
            "pages_fetched": pages_fetched,
            "pagination_total": pagination_total,
            "raw_items_count": len(raw_items),
            "pagination_truncated": pagination_truncated,
            "feed_complete": None,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}", "bars_by_symbol": {}, "feed_complete": None}
    finally:
        if owns_client:
            sess.close()
