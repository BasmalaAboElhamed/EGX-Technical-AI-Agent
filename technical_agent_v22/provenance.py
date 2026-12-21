"""
R1 (Price Provenance & Suspected Stale-Close) + R2 (Structured Finality Provenance)
for Technical Agent V2.2.

Strictly non-mutating: preserves original source values, NEVER substitutes last_price
for close, NEVER fabricates open prices, NEVER stretches [low, high] envelopes, and
NEVER labels repository temporal rules as provider/exchange-verified finality.
"""
from __future__ import annotations

import math
from typing import Any, Literal, Optional

from technical_agent_v2.tools.freshness_v2 import evaluate_cairo_temporal_finality

PriceQualityState = Literal[
    "VALID_UNVERIFIED_SEMANTICS",
    "CONFIRMED_OHLC_ENVELOPE_VIOLATION",
    "SUSPECT_STALE_CLOSE",
    "LEGIT_UNCHANGED_PRICE",
    "MISSING_OR_INVALID_FIELDS",
    "VERIFIED_OFFICIAL_CLOSE",
]

FinalityState = Literal["FINAL", "NON_FINAL", "UNKNOWN"]
FinalitySource = Literal["EXCHANGE_VERIFIED", "PROVIDER_REPORTED", "REPO_TEMPORAL_RULE", "UNKNOWN"]
FreshnessState = Literal["CURRENT_SESSION", "STALE_OR_MISMATCHED", "MISSING_SESSION"]
EligibilityTier = Literal["EXCHANGE_VERIFIED_ELIGIBLE", "PROVISIONAL_DEV_ONLY", "EXCLUDED"]

DEFAULT_PRICE_TOL = 1e-6
REPO_TEMPORAL_SOURCES = frozenset({"egx_beta_fastapi", "egx_beta_sqlite", "egx_beta_market_watch"})


def _opt_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _near_eq(a: float, b: float, tol: float = DEFAULT_PRICE_TOL) -> bool:
    return abs(a - b) <= tol


def classify_price_provenance(bar: dict[str, Any], *, tol: float = DEFAULT_PRICE_TOL) -> dict[str, Any]:
    """
    Classify raw bar price provenance without altering ANY raw field value.
    Returns a dict matching `PriceProvenanceMetadataV22`.
    """
    o = _opt_float(bar.get("open"))
    h = _opt_float(bar.get("high"))
    l = _opt_float(bar.get("low"))
    c = _opt_float(bar.get("close"))
    lp = _opt_float(bar.get("last_price"))
    prv = _opt_float(bar.get("previous_close"))
    vol = _opt_float(bar.get("volume"))
    tv = _opt_float(bar.get("traded_value"))
    trades = bar.get("number_of_trades")
    official_verified = bar.get("official_close_verified") is True and bool(bar.get("official_close_evidence"))

    base = {
        "raw_close": c,
        "raw_last_price": lp,
        "raw_previous_close": prv,
        "raw_high": h,
        "raw_low": l,
        "raw_open": o,
        "raw_volume": vol,
        "raw_traded_value": tv,
        "raw_number_of_trades": trades if isinstance(trades, int) and not isinstance(trades, bool) else None,
        "raw_currency": str(bar.get("currency") or "UNKNOWN").upper(),
        "raw_trade_date": str(bar.get("trade_date") or "")[:10] or None,
        "raw_source_timestamp": str(bar.get("source_timestamp")) if bar.get("source_timestamp") is not None else None,
        "tolerance": tol,
        "official_close_semantics_verified": official_verified,
        "close_eq_prev_close": (_near_eq(c, prv, tol) if (c is not None and prv is not None) else None),
        "last_ne_prev_close": ((not _near_eq(lp, prv, tol)) if (lp is not None and prv is not None) else None),
        "close_eq_last_price": (_near_eq(c, lp, tol) if (c is not None and lp is not None) else None),
        "close_in_hl": None,
        "last_in_hl": None,
        "suspect_stale_close": False,
        "excluded_from_eligibility": False,
        "reason": "",
    }

    # Check missing/invalid mandatory HLC fields first
    if c is None or h is None or l is None or c <= 0.0 or h <= 0.0 or l <= 0.0:
        base.update({
            "price_quality_state": "MISSING_OR_INVALID_FIELDS",
            "excluded_from_eligibility": True,
            "reason": "Missing or non-positive mandatory H/L/C price field.",
        })
        return base

    if h < l - tol:
        base.update({
            "price_quality_state": "CONFIRMED_OHLC_ENVELOPE_VIOLATION",
            "close_in_hl": False,
            "excluded_from_eligibility": True,
            "reason": f"Confirmed OHLC envelope violation: high ({h}) < low ({l}).",
        })
        return base

    if vol is not None and vol < 0.0:
        base.update({
            "price_quality_state": "MISSING_OR_INVALID_FIELDS",
            "excluded_from_eligibility": True,
            "reason": f"Invalid negative volume ({vol}).",
        })
        return base

    c_in_hl = (l - tol) <= c <= (h + tol)
    l_in_hl = ((l - tol) <= lp <= (h + tol)) if lp is not None else None
    base["close_in_hl"] = c_in_hl
    base["last_in_hl"] = l_in_hl

    if not c_in_hl:
        base.update({
            "price_quality_state": "CONFIRMED_OHLC_ENVELOPE_VIOLATION",
            "excluded_from_eligibility": True,
            "reason": f"Confirmed OHLC envelope violation: close ({c}) outside [low={l}, high={h}].",
        })
        return base

    if o is not None and o > 0.0 and not ((l - tol) <= o <= (h + tol)):
        base.update({
            "price_quality_state": "CONFIRMED_OHLC_ENVELOPE_VIOLATION",
            "excluded_from_eligibility": True,
            "reason": f"Confirmed OHLC envelope violation: open ({o}) outside [low={l}, high={h}].",
        })
        return base

    # Check conservative SUSPECT_STALE_CLOSE rule:
    # close == previous_close AND last_price != previous_close AND volume > 0 AND close in [low, high]
    if (
        c is not None and prv is not None and lp is not None and vol is not None
        and _near_eq(c, prv, tol)
        and (not _near_eq(lp, prv, tol))
        and vol > 0.0
        and c_in_hl
    ):
        base.update({
            "price_quality_state": "SUSPECT_STALE_CLOSE",
            "suspect_stale_close": True,
            "excluded_from_eligibility": True,
            "reason": (
                f"SUSPECT_STALE_CLOSE: close ({c}) == previous_close ({prv}) while "
                f"last_price ({lp}) != previous_close and volume ({vol}) > 0 within [low={l}, high={h}]. "
                "Suspicion only; official EGX closing-price semantics unverified."
            ),
        })
        return base

    # Legitimate unchanged pattern: close == previous_close == last_price
    if prv is not None and lp is not None and _near_eq(c, prv, tol) and _near_eq(lp, prv, tol):
        base.update({
            "price_quality_state": "LEGIT_UNCHANGED_PRICE",
            "reason": "Unchanged price pattern (close == previous_close == last_price); official semantics unverified.",
        })
        return base

    if official_verified:
        base.update({
            "price_quality_state": "VERIFIED_OFFICIAL_CLOSE",
            "reason": f"Official exchange closing price verified via: {bar.get('official_close_evidence')}.",
        })
        return base

    base.update({
        "price_quality_state": "VALID_UNVERIFIED_SEMANTICS",
        "reason": "Structurally valid source-reported closePrice within [low, high]; official exchange semantics unverified.",
    })
    return base


def _detect_conflicting_finality(bar: dict[str, Any], prior_observations: Optional[list[dict[str, Any]]]) -> tuple[bool, Optional[str]]:
    """
    Downstream safeguard against repository `max(is_final)` masking:
    If an earlier observation had `is_final=True` and a newer (or equal-timestamp)
    observation explicitly reports `is_final=False`, flag a finality conflict!
    """
    if not prior_observations:
        return False, None
    cur_final = bar.get("is_final")
    cur_ts = str(bar.get("source_timestamp") or "")
    for prev in prior_observations:
        prev_final = prev.get("is_final")
        prev_ts = str(prev.get("source_timestamp") or "")
        if prev_final is True and cur_final is False and cur_ts >= prev_ts:
            return True, f"Conflicting finality: prior observation ({prev_ts}) was is_final=True, newer/equal ({cur_ts}) is is_final=False."
        if prev_final is False and cur_final is True and prev_ts > cur_ts and cur_ts:
            return True, f"Conflicting finality: older observation ({cur_ts}) is is_final=True while newer ({prev_ts}) is is_final=False."
    return False, None


def classify_finality_provenance(
    bar: Optional[dict[str, Any]],
    as_of_date: str,
    evaluation_datetime_utc: Optional[str],
    *,
    prior_observations: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Structured finality contract separating finality_state, finality_source, freshness_state,
    session consistency, eligibility_tier, and production_decision_eligible.
    """
    temp_info = evaluate_cairo_temporal_finality(as_of_date, evaluation_datetime_utc)
    temp_status = str(temp_info["temporal_status"])
    allow_temporal = bool(temp_info["allow_finalized_prediction"])

    if bar is None:
        return {
            "finality_state": "UNKNOWN",
            "finality_source": "UNKNOWN",
            "freshness_state": "MISSING_SESSION",
            "eligibility_tier": "EXCLUDED",
            "session_date_matches": False,
            "legacy_is_final": None,
            "temporal_status": temp_status,
            "conflicting_finality_observed": False,
            "official_finality_verified": False,
            "production_decision_eligible": False,
            "limitations": ["No live bar available for requested session date."],
            "reason": "Missing latest-session bar.",
        }

    b_date = str(bar.get("trade_date") or "")[:10]
    session_match = (b_date == as_of_date)
    legacy_is_final = bar.get("is_final")
    explicit_src = bar.get("finality_source")
    bar_origin = str(bar.get("source") or "").strip().lower()
    limits: list[str] = []

    conflict, conflict_msg = _detect_conflicting_finality(bar, prior_observations)
    if conflict:
        return {
            "finality_state": "UNKNOWN",
            "finality_source": "UNKNOWN",
            "freshness_state": "CURRENT_SESSION" if session_match else "STALE_OR_MISMATCHED",
            "eligibility_tier": "EXCLUDED",
            "session_date_matches": session_match,
            "legacy_is_final": legacy_is_final,
            "temporal_status": temp_status,
            "conflicting_finality_observed": True,
            "official_finality_verified": False,
            "production_decision_eligible": False,
            "limitations": [conflict_msg or "Conflicting finality observations detected."],
            "reason": conflict_msg or "Conflicting finality observations detected.",
        }

    if not session_match:
        return {
            "finality_state": "UNKNOWN" if legacy_is_final is None else ("FINAL" if legacy_is_final is True else "NON_FINAL"),
            "finality_source": "UNKNOWN" if explicit_src is None else str(explicit_src),
            "freshness_state": "STALE_OR_MISMATCHED",
            "eligibility_tier": "EXCLUDED",
            "session_date_matches": False,
            "legacy_is_final": legacy_is_final,
            "temporal_status": temp_status,
            "conflicting_finality_observed": False,
            "official_finality_verified": False,
            "production_decision_eligible": False,
            "limitations": [f"Bar trade_date ({b_date}) != requested as_of_date ({as_of_date})."],
            "reason": f"Session date mismatch: {b_date} != {as_of_date}.",
        }

    # Explicit non-final ALWAYS rejects regardless of wall-clock time!
    if legacy_is_final is False or explicit_src == "NON_FINAL":
        fsrc: FinalitySource = "UNKNOWN"
        if explicit_src in ("EXCHANGE_VERIFIED", "PROVIDER_REPORTED", "REPO_TEMPORAL_RULE"):
            fsrc = explicit_src
        elif bar_origin in REPO_TEMPORAL_SOURCES:
            fsrc = "REPO_TEMPORAL_RULE"
        return {
            "finality_state": "NON_FINAL",
            "finality_source": fsrc,
            "freshness_state": "CURRENT_SESSION",
            "eligibility_tier": "EXCLUDED",
            "session_date_matches": True,
            "legacy_is_final": False,
            "temporal_status": temp_status,
            "conflicting_finality_observed": False,
            "official_finality_verified": False,
            "production_decision_eligible": False,
            "limitations": ["Explicitly non-final bar; predictions require finalized session data."],
            "reason": "Explicit is_final=False bar rejected regardless of wall-clock time.",
        }

    # Determine finality_source honestly (NEVER emit legacy 'provider_symbol_date_flag' for repo rule!)
    if legacy_is_final is None:
        return {
            "finality_state": "UNKNOWN",
            "finality_source": "UNKNOWN",
            "freshness_state": "CURRENT_SESSION",
            "eligibility_tier": "EXCLUDED",
            "session_date_matches": True,
            "legacy_is_final": None,
            "temporal_status": temp_status,
            "conflicting_finality_observed": False,
            "official_finality_verified": False,
            "production_decision_eligible": False,
            "limitations": ["Missing finality metadata; conservatively excluded."],
            "reason": "Unknown finality (is_final is None).",
        }

    # legacy_is_final is True
    if explicit_src == "EXCHANGE_VERIFIED" and bar.get("exchange_finality_evidence"):
        resolved_src: FinalitySource = "EXCHANGE_VERIFIED"
        official_ok = True
    elif explicit_src == "PROVIDER_REPORTED" and bar.get("provider_finality_evidence"):
        resolved_src = "PROVIDER_REPORTED"
        official_ok = False
        limits.append("Provider-reported finality; independent exchange confirmation not attached.")
    elif explicit_src == "REPO_TEMPORAL_RULE" or bar_origin in REPO_TEMPORAL_SOURCES:
        resolved_src = "REPO_TEMPORAL_RULE"
        official_ok = False
        limits.append("Official exchange finality NOT verified; is_final derived from repository temporal rule (source_timestamp >= 14:30 Cairo).")
    else:
        resolved_src = "UNKNOWN"
        official_ok = False
        limits.append("Legacy is_final=True without verified finality provenance; treated as UNKNOWN.")

    # Enforce Cairo session window gates
    if not allow_temporal:
        return {
            "finality_state": "FINAL",
            "finality_source": resolved_src,
            "freshness_state": "CURRENT_SESSION",
            "eligibility_tier": "EXCLUDED",
            "session_date_matches": True,
            "legacy_is_final": True,
            "temporal_status": temp_status,
            "conflicting_finality_observed": False,
            "official_finality_verified": official_ok,
            "production_decision_eligible": False,
            "limitations": limits + [f"Cairo temporal gate blocked current-session prediction ({temp_status})."],
            "reason": f"Cairo temporal gate blocked prediction ({temp_status}).",
        }

    if resolved_src == "UNKNOWN":
        return {
            "finality_state": "UNKNOWN",
            "finality_source": "UNKNOWN",
            "freshness_state": "CURRENT_SESSION",
            "eligibility_tier": "EXCLUDED",
            "session_date_matches": True,
            "legacy_is_final": True,
            "temporal_status": temp_status,
            "conflicting_finality_observed": False,
            "official_finality_verified": False,
            "production_decision_eligible": False,
            "limitations": limits,
            "reason": "Finality provenance UNKNOWN; conservatively excluded.",
        }

    if resolved_src == "EXCHANGE_VERIFIED":
        return {
            "finality_state": "FINAL",
            "finality_source": "EXCHANGE_VERIFIED",
            "freshness_state": "CURRENT_SESSION",
            "eligibility_tier": "EXCHANGE_VERIFIED_ELIGIBLE",
            "session_date_matches": True,
            "legacy_is_final": True,
            "temporal_status": temp_status,
            "conflicting_finality_observed": False,
            "official_finality_verified": True,
            "production_decision_eligible": True,
            "limitations": [],
            "reason": "Exchange-verified finality confirmed.",
        }

    # REPO_TEMPORAL_RULE or PROVIDER_REPORTED post-close -> PROVISIONAL_DEV_ONLY
    limits.append("Provisional development eligibility only; production decision eligibility NOT established.")
    return {
        "finality_state": "FINAL",
        "finality_source": resolved_src,
        "freshness_state": "CURRENT_SESSION",
        "eligibility_tier": "PROVISIONAL_DEV_ONLY",
        "session_date_matches": True,
        "legacy_is_final": True,
        "temporal_status": temp_status,
        "conflicting_finality_observed": False,
        "official_finality_verified": False,
        "production_decision_eligible": False,
        "limitations": limits,
        "reason": f"Post-close provisional development eligibility under {resolved_src}.",
    }
