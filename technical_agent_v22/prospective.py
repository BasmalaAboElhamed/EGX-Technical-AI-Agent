"""
R4 — Versioned Prospective & Replay Record Preparation Component (V2.2).

Keeps six distinct timezone-aware UTC timestamps:
  1. source_observation_utc
  2. snapshot_captured_at_utc
  3. evaluation_as_of_utc
  4. inference_started_at_utc
  5. inference_completed_at_utc
  6. prediction_frozen_at_utc (None unless actually frozen!)

Explicitly separates LIVE_PROSPECTIVE from HISTORICAL_REPLAY_REVIEW_ONLY.
NEVER backdates predictions or appends to any official prospective log.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from . import AGENT_VERSION, RISK_POLICY_VERSION

RecordMode = Literal["LIVE_PROSPECTIVE", "HISTORICAL_REPLAY_REVIEW_ONLY"]


def _parse_utc(ts: Optional[str], field_name: str) -> Optional[datetime]:
    if ts is None:
        return None
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp '{field_name}' must be timezone-aware UTC ISO string, got {ts!r}.")
    return dt.astimezone(timezone.utc)


def build_prospective_review_record(
    *,
    record_mode: RecordMode,
    symbol: str,
    as_of_session: str,
    source_observation_utc: Optional[str],
    snapshot_captured_at_utc: Optional[str],
    evaluation_as_of_utc: Optional[str],
    inference_started_at_utc: str,
    inference_completed_at_utc: str,
    prediction_frozen_at_utc: Optional[str],
    snapshot_sha256: str,
    model_version: str,
    model_artifact_hashes: dict[str, str],
    output_dict: dict[str, Any],
) -> dict[str, Any]:
    """Validate chronological timestamp contract and construct a review-only structured record."""
    t_src = _parse_utc(source_observation_utc, "source_observation_utc")
    t_cap = _parse_utc(snapshot_captured_at_utc, "snapshot_captured_at_utc")
    t_eval = _parse_utc(evaluation_as_of_utc, "evaluation_as_of_utc")
    t_istart = _parse_utc(inference_started_at_utc, "inference_started_at_utc")
    t_iend = _parse_utc(inference_completed_at_utc, "inference_completed_at_utc")
    t_frz = _parse_utc(prediction_frozen_at_utc, "prediction_frozen_at_utc")

    assert t_istart is not None and t_iend is not None
    if t_istart > t_iend:
        raise ValueError(f"inference_started_at_utc ({t_istart}) > inference_completed_at_utc ({t_iend}).")
    if t_frz is not None and t_iend > t_frz:
        raise ValueError(f"inference_completed_at_utc ({t_iend}) > prediction_frozen_at_utc ({t_frz}).")

    if record_mode == "LIVE_PROSPECTIVE":
        if t_src is not None and t_cap is not None and t_src > t_cap:
            raise ValueError(f"Live ordering violated: source ({t_src}) > capture ({t_cap}).")
        if t_cap is not None and t_cap > t_istart:
            raise ValueError(f"Live ordering violated: capture ({t_cap}) > inference_start ({t_istart}).")
        is_prospective = True
    else:
        is_prospective = False

    return {
        "record_mode": record_mode,
        "is_official_prospective_prediction": False,  # Always review-only in Gate 3D.2!
        "is_prospective_eligible_mode": is_prospective,
        "agent_version": AGENT_VERSION,
        "risk_policy_version": RISK_POLICY_VERSION,
        "model_version": model_version,
        "model_artifact_hashes": dict(model_artifact_hashes),
        "snapshot_sha256": snapshot_sha256,
        "symbol": symbol,
        "as_of_session": as_of_session,
        "timestamps_utc": {
            "source_observation_utc": t_src.isoformat() if t_src else None,
            "snapshot_captured_at_utc": t_cap.isoformat() if t_cap else None,
            "evaluation_as_of_utc": t_eval.isoformat() if t_eval else None,
            "inference_started_at_utc": t_istart.isoformat(),
            "inference_completed_at_utc": t_iend.isoformat(),
            "prediction_frozen_at_utc": t_frz.isoformat() if t_frz else None,
        },
        "processing_status": output_dict.get("processing_status"),
        "prediction_eligibility": output_dict.get("prediction_eligibility"),
        "production_decision_eligible": output_dict.get("production_decision_eligible"),
        "secondary_exclusion_reasons": output_dict.get("secondary_exclusion_reasons", []),
        "prediction": output_dict.get("prediction"),
        "probability_semantics": output_dict.get("probability_semantics"),
        "prob_raw": output_dict.get("prob_raw"),
        "prob_up_calibrated": output_dict.get("prob_up_calibrated"),
        "prob_down_calibrated": output_dict.get("prob_down_calibrated"),
        "confidence_tier": output_dict.get("confidence_tier"),
        "abstain_recommended": output_dict.get("abstain_recommended"),
        "cross_sectional_rank": output_dict.get("cross_sectional_rank"),
        "risk_score": (output_dict.get("risk") or {}).get("total_score"),
        "risk_category": (output_dict.get("risk") or {}).get("category"),
        "price_provenance": output_dict.get("price_provenance"),
        "finality_provenance": output_dict.get("finality_provenance"),
        "feed_completeness": output_dict.get("feed_completeness"),
    }
