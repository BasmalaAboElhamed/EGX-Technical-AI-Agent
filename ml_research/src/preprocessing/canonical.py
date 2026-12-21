"""Canonical V2 OHLCV schema and validation helpers."""
from __future__ import annotations

CANONICAL_COLUMNS = [
    "symbol",
    "trade_date",
    "open",
    "open_observed",
    "high",
    "low",
    "close",
    "last_price",
    "previous_close",
    "volume",
    "traded_value",
    "number_of_trades",
    "currency",
    "instrument_class",
    "source",
    "is_final",
    "open_missing_flag",
    "ohlc_violation_type",
    "ohlc_violation_magnitude",
    "envelope_repaired_flag",
    "price_validity_status",
]

# Known USD-denominated EGX instruments identified in Phase 1 + investpy registry
# Always overridden by authoritative row-level currency metadata when present.
KNOWN_USD_SYMBOLS = {
    "CFGH", "EGBE", "EGSA", "EKHO", "FAITA", "GTEX", "MOIL", "NAHO",
    "PHTV", "SAIB", "TRTO", "VLMR", "NDRL", "MILS",
}

OHLC_TOL = 1e-6


def classify_ohlc_violation(
    o: float | None,
    h: float | None,
    l: float | None,
    c: float | None,
) -> tuple[str, float]:
    """
    Classify raw OHLC bar violations WITHOUT mutating any price.
    Returns (violation_type, relative_magnitude).
    """
    if c is None or h is None or l is None:
        return "MISSING_HLC", float("nan")
    if not (c > 0 and h > 0 and l > 0):
        return "NON_POSITIVE_PRICE", float("nan")
    if h + OHLC_TOL < l:
        mag = abs(l - h) / max(c, 1e-9)
        return "HIGH_LT_LOW", float(mag)

    types: list[str] = []
    mag = 0.0
    if c > h + OHLC_TOL:
        types.append("CLOSE_GT_HIGH")
        mag = max(mag, (c - h) / max(h, 1e-9))
    elif c < l - OHLC_TOL:
        types.append("CLOSE_LT_LOW")
        mag = max(mag, (l - c) / max(l, 1e-9))

    if o is not None and o > 0:
        if o > h + OHLC_TOL:
            types.append("OPEN_GT_HIGH")
            mag = max(mag, (o - h) / max(h, 1e-9))
        elif o < l - OHLC_TOL:
            types.append("OPEN_LT_LOW")
            mag = max(mag, (l - o) / max(l, 1e-9))
    elif o is not None and o <= 0:
        types.append("NON_POSITIVE_OPEN")

    if not types:
        return "CLEAN", 0.0
    return "|".join(types), float(mag)
