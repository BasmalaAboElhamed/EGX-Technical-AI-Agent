# Independent Risk Agent Integration Contract

Consume **only** authoritative machine-readable fields of `TechnicalAgentV221Output` (`technical_agent_v221/schemas.py`). Never parse LLM prose.

## Required Top-Level Fields (18)
1. `symbol` (`str`)
2. `as_of_date` (`str`, `YYYY-MM-DD`)
3. `prob_up_calibrated` (`Optional[float]`, conditional `P(UP | non-flat)`)
4. `prob_down_calibrated` (`Optional[float]`, `1 - prob_up_calibrated`)
5. `confidence_tier` (`Optional[Literal["LOW", "MEDIUM", "HIGH"]]`)
6. `abstain_recommended` (`bool`)
7. `risk` (`Optional[TechnicalRiskAssessmentV22]`)
8. `prob_flat_raw_diag` (`Optional[float]`, uncalibrated)
9. `prob_flat_is_calibrated` (`Literal[False]`)
10. `price_provenance` (`PriceProvenanceMetadataV22`)
11. `finality_provenance` (`FinalityProvenanceMetadataV22`)
12. `feed_completeness` (`Optional[FeedCompletenessMetadataV22]`)
13. `prediction_eligibility` (`Literal["EXCHANGE_VERIFIED_ELIGIBLE", "PROVISIONAL_DEV_ONLY", "EXCLUDED"]`)
14. `production_decision_eligible` (`bool`)
15. `model_version` (`"v2.0"`)
16. `risk_policy_version` (`"v2.2_conservative_temporal_dq10"`)
17. `agent_version` (`"v2.2.1"`)
18. `explanation_policy_version` (`"v2.2.1_constrained_structured_grounding"`)
19. `calibration_passes` (`int`: **actual Platt calibration execution count** — `1` on `PREDICTED` symbols, `0` on all excluded symbols; corrected in R3.4)
20. `processing_status` (`ProcessingStatusV22`) and `exclusion_reason` (`Optional[str]`, populated on every excluded output)

## Provenance & Completeness Semantics (Updated in R3)
- `price_provenance.raw_number_of_trades`: preserved verbatim from API/snapshot (`int | None`, legitimate `0` preserved).
- `price_provenance.raw_source_timestamp`: preserved verbatim from API/snapshot (`str | None`, ISO-8601 timezone preserved; never replaced by capture time).
- `feed_completeness.pagination_complete`: path-specific (`True` after complete paginated HTTP live-adapter fetch; `None` on offline snapshot replay).
- `feed_completeness.feed_complete`: remains `None` unless independently verified against official exchange data. Never infer official completeness from `pagination_complete` or API `dataset_complete`.

## Required `risk` Subfields (6)
1. `total_score` (`float`, `[0.0, 100.0]`, heuristic — **NOT** a calibrated probability of financial loss)
2. `dimensions` (`list[RiskDimensionV21]`, weights `0.20 / 0.20 / 0.15 / 0.15 / 0.20 / 0.10`, Decimal `ROUND_HALF_EVEN`)
3. `category` (`Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]`, thresholds `30 / 55 / 75`)
4. `missing_inputs` (`list[str]`)
5. `is_probability_of_loss` (`Literal[False]`)
6. `finality_penalty_applied` (`float`, `+10.0` single penalty for repo-temporal/unknown finality)

## Consumer Rules
- **Python Entry Points:** `TechnicalAgentV221.analyze_snapshot(...)` and `TechnicalAgentV221.analyze_live_api(...)`. No dedicated Technical Agent inference REST endpoint exists yet.
- Conditional `prob_up_calibrated` / `prob_down_calibrated` represent `P(UP | non-flat)` / `P(DOWN | non-flat)`, **not** unconditional market probabilities.
- Raw `prob_flat_raw_diag` is **uncalibrated** (`prob_flat_is_calibrated=False`).
- The future **Independent Risk Agent** aggregates domain-specific risk evidence; the future **Decision Agent** makes investment decisions.
