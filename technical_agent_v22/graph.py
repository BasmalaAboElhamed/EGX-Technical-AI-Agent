"""
Two-Pass LangGraph Orchestration for Technical Agent V2.2.

Reuses frozen V2.1/V2.0 read-only helpers:
  - `V21InferenceAdapter` (exact `E1b_optuna_t3_equal` model recipe)
  - `build_features_for_universe` (Variant B, 71 causal features)
  - `build_evidence_items` (SUP:/CONF: evidence)
  - `_compute_20d_median_turnover` (causal 20d liquidity)

Key V2.2 safeguards (R1-R5):
  - Classifies price provenance (`classify_price_provenance`) & finality provenance
    (`classify_finality_provenance`) per symbol BEFORE feature engineering!
  - Deterministic primary-status precedence while recording ALL `secondary_exclusion_reasons`.
  - Excludes `CONFIRMED_OHLC_ENVELOPE_VIOLATION` and `SUSPECT_STALE_CLOSE` strictly
    BEFORE cross-sectional feature aggregation and ML inference.
  - Passes structured `finality_state` & `finality_source` into `compute_technical_risk_v22`
    so the +10.0 raw DQ penalty is applied EXACTLY ONCE on temporal-only/unknown finality.
  - Never calls real Gemini/Ollama in Gate 3D.2 (supports deterministic + mocked override).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from technical_agent_v2.tools.freshness_v2 import CONFIGURED_EGX_HOLIDAYS, count_missed_egx_sessions
from technical_agent_v2.tools.indicators_v2 import build_features_for_universe
from technical_agent_v2.tools.risk_v2 import build_evidence_items
from technical_agent_v21.graph import _compute_20d_median_turnover
from technical_agent_v21.schemas import EvidenceItemV21
from technical_agent_v21.tools.inference_v21 import V21InferenceAdapter

from . import AGENT_VERSION, RISK_POLICY_VERSION
from .llm.interpreter_v22 import (
    BatchLLMBudgetConfig,
    BatchLLMBudgetController,
    build_deterministic_interpretation_v22,
    interpret_with_mocked_llm_v22,
)
from .provenance import classify_finality_provenance, classify_price_provenance
from .schemas import (
    DataQualityMetadataV22,
    FinalityProvenanceMetadataV22,
    PriceProvenanceMetadataV22,
    TechnicalAgentV22Output,
)
from .state import AgentV22State
from .tools.risk_v22 import compute_technical_risk_v22


def build_technical_agent_v22_graph(adapter: V21InferenceAdapter, llm_client_override: Any = None):
    def pass1_validate(state: AgentV22State) -> dict[str, Any]:
        as_of = state["as_of_date"]
        expected = list(state.get("expected_universe") or [])
        hist_map = state.get("raw_bars_by_symbol") or {}
        live_meta = state.get("latest_meta_by_symbol") or {}
        prior_map = state.get("prior_observations_by_symbol") or {}
        fc_meta = state.get("feed_completeness_meta")
        feed_complete = state.get("feed_complete")  # None unless independently verified!
        api_err = state.get("api_error")
        holiday_source = str(state.get("holiday_source") or "configured_egx_holidays")
        hol_set = CONFIGURED_EGX_HOLIDAYS if holiday_source != "unverified" else None
        eval_utc = state.get("evaluation_datetime_utc")

        outputs: dict[str, TechnicalAgentV22Output] = {}
        price_provs: dict[str, dict[str, Any]] = {}
        finality_provs: dict[str, dict[str, Any]] = {}

        if api_err:
            for sym in expected:
                fp_m = FinalityProvenanceMetadataV22(
                    finality_state="UNKNOWN", finality_source="UNKNOWN",
                    freshness_state="MISSING_SESSION", eligibility_tier="EXCLUDED",
                    limitations=[api_err], reason=api_err,
                )
                outputs[sym] = TechnicalAgentV22Output(
                    symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_API_ERROR",
                    exclusion_reason=api_err, finality_provenance=fp_m,
                    feed_completeness=fc_meta,
                    data_quality=DataQualityMetadataV22(feed_complete=feed_complete, holiday_source=holiday_source),
                )
            return {"outputs_by_symbol": outputs, "eligible_symbols": [], "feature_rows": {},
                    "price_prov_by_symbol": price_provs, "finality_prov_by_symbol": finality_provs}

        eligible_syms: list[str] = []
        valid_live_bars: dict[str, dict[str, Any]] = {}
        safe_hist_map: dict[str, Any] = {}
        as_of_ts = pd.Timestamp(as_of)

        for sym in expected:
            try:
                bar = live_meta.get(sym)
                hist_df = hist_map.get(sym, pd.DataFrame())
                if isinstance(hist_df, pd.DataFrame) and not hist_df.empty and "trade_date" in hist_df.columns:
                    hist_df = hist_df[pd.to_datetime(hist_df["trade_date"]) <= as_of_ts].copy()
                n_hist = int(len(hist_df))

                # Always compute structured finality & price provenance (even for excluded symbols!)
                fin = classify_finality_provenance(
                    bar, as_of, eval_utc, prior_observations=prior_map.get(sym)
                )
                finality_provs[sym] = fin
                fin_meta = FinalityProvenanceMetadataV22(**fin)

                if bar is not None:
                    pp = classify_price_provenance(bar)
                else:
                    pp = {
                        "price_quality_state": "MISSING_OR_INVALID_FIELDS",
                        "raw_currency": "UNKNOWN",
                        "excluded_from_eligibility": True,
                        "reason": "Missing latest-session bar.",
                    }
                price_provs[sym] = pp
                pp_meta = PriceProvenanceMetadataV22(**pp)

                # Collect ALL applicable exclusion findings deterministically
                reasons: list[tuple[str, str]] = []
                if sym.endswith(("_R1", "_R2", "_R3")):
                    reasons.append(("EXCLUDED_RIGHTS_OR_NON_EQUITY", "Rights issue excluded from ordinary-equity modeling cohort."))

                if bar is None:
                    if n_hist == 0:
                        reasons.append(("EXCLUDED_UNKNOWN_SYMBOL", "Symbol absent from both live snapshot and historical archive."))
                        last_d_str = None; days_stale = None; missed_sess = None
                    else:
                        last_d = pd.to_datetime(hist_df["trade_date"]).max()
                        last_d_str = last_d.strftime("%Y-%m-%d")
                        days_stale = int((as_of_ts - last_d).days)
                        missed_sess = count_missed_egx_sessions(last_d_str, as_of, holidays=hol_set)
                        st_miss = "EXCLUDED_STALE" if days_stale > 3 else "EXCLUDED_MISSING_LATEST"
                        reasons.append((st_miss, f"No bar on {as_of}; latest historical bar {last_d_str} ({days_stale}d / {missed_sess} EGX sessions stale)."))
                else:
                    last_d_str = str(bar.get("trade_date") or "")[:10]
                    days_stale = (int((as_of_ts - pd.Timestamp(last_d_str)).days) if last_d_str else None)
                    missed_sess = (count_missed_egx_sessions(last_d_str, as_of, holidays=hol_set) if (last_d_str and days_stale and days_stale > 0) else 0)

                    if bar.get("conflicting_duplicate"):
                        reasons.append(("EXCLUDED_DATA_ERROR", "Conflicting duplicate records received for same (symbol, trade_date)."))
                    if fin["conflicting_finality_observed"]:
                        reasons.append(("EXCLUDED_CONFLICTING_FINALITY", fin["reason"]))
                    elif not fin["session_date_matches"]:
                        reasons.append(("EXCLUDED_STALE", fin["reason"]))
                    elif fin["finality_state"] == "NON_FINAL":
                        reasons.append(("EXCLUDED_NON_FINAL", fin["reason"]))
                    elif fin["finality_state"] == "UNKNOWN":
                        reasons.append(("EXCLUDED_UNKNOWN_FINALITY", fin["reason"]))
                    elif fin["eligibility_tier"] == "EXCLUDED":
                        reasons.append(("EXCLUDED_NON_FINAL", fin["reason"]))

                    # Price provenance checks (evaluated even if finality/history also failed -> preserves secondary reasons!)
                    pq_st = pp["price_quality_state"]
                    if pq_st in ("CONFIRMED_OHLC_ENVELOPE_VIOLATION", "MISSING_OR_INVALID_FIELDS"):
                        reasons.append(("EXCLUDED_DATA_ERROR", pp["reason"]))
                    elif pq_st == "SUSPECT_STALE_CLOSE":
                        reasons.append(("EXCLUDED_SUSPECT_STALE_CLOSE", pp["reason"]))

                    if n_hist + 1 < adapter.min_rows:
                        reasons.append(("EXCLUDED_INSUFFICIENT_HISTORY", f"Available bars {n_hist + 1} < required min_rows {adapter.min_rows}."))

                if reasons:
                    # Deterministic primary precedence (rights -> conflict/dup -> missing/stale -> finality -> data_error -> suspect -> history)
                    prio = {
                        "EXCLUDED_RIGHTS_OR_NON_EQUITY": 0,
                        "EXCLUDED_UNKNOWN_SYMBOL": 1,
                        "EXCLUDED_CONFLICTING_FINALITY": 2,
                        "EXCLUDED_STALE": 3,
                        "EXCLUDED_MISSING_LATEST": 4,
                        "EXCLUDED_NON_FINAL": 5,
                        "EXCLUDED_UNKNOWN_FINALITY": 6,
                        "EXCLUDED_DATA_ERROR": 7,
                        "EXCLUDED_SUSPECT_STALE_CLOSE": 8,
                        "EXCLUDED_INSUFFICIENT_HISTORY": 9,
                    }
                    reasons.sort(key=lambda pair: prio.get(pair[0], 99))
                    primary_status, primary_msg = reasons[0]
                    sec = [f"{s}: {m}" for s, m in reasons[1:]]
                    outputs[sym] = TechnicalAgentV22Output(
                        symbol=sym, as_of_date=as_of,
                        processing_status=primary_status,
                        exclusion_reason=primary_msg,
                        secondary_exclusion_reasons=sec,
                        prediction_eligibility="EXCLUDED",
                        production_decision_eligible=False,
                        price_provenance=pp_meta,
                        finality_provenance=fin_meta,
                        feed_completeness=fc_meta,
                        data_quality=DataQualityMetadataV22(
                            source=str(bar.get("source", "missing")) if bar else "missing",
                            is_final=fin["legacy_is_final"],
                            finality_state=fin["finality_state"],
                            finality_source=fin["finality_source"],
                            finality_temporal_status=fin["temporal_status"],
                            holiday_source=holiday_source,
                            feed_complete=feed_complete,
                            ohlc_violation_type=pp["price_quality_state"],
                            currency=pp["raw_currency"],
                            history_bars=n_hist + (1 if bar is not None else 0),
                            latest_bar_date=last_d_str,
                            days_stale=days_stale,
                            missed_egx_sessions=missed_sess,
                        ),
                    )
                    continue

                # Eligible! Added strictly BEFORE feature engineering so excluded/suspect bars NEVER contaminate cohort!
                eligible_syms.append(sym)
                valid_live_bars[sym] = bar
                safe_hist_map[sym] = hist_df
            except Exception as exc:
                outputs[sym] = TechnicalAgentV22Output(
                    symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                    exclusion_reason=f"Per-symbol validation error: {type(exc).__name__}: {str(exc)[:120]}",
                    prediction_eligibility="EXCLUDED", production_decision_eligible=False,
                    feed_completeness=fc_meta,
                    data_quality=DataQualityMetadataV22(feed_complete=feed_complete, holiday_source=holiday_source),
                )

        if not eligible_syms:
            return {"outputs_by_symbol": outputs, "eligible_symbols": [], "feature_rows": {},
                    "price_prov_by_symbol": price_provs, "finality_prov_by_symbol": finality_provs}

        # Cross-sectional feature engineering runs ONLY on clean, eligible bars!
        feat_df, _ = build_features_for_universe(safe_hist_map, valid_live_bars, as_of, dataset_variant=adapter.dataset_variant)
        feat_by_sym = {str(r["symbol"]).upper(): r.to_dict() for _, r in feat_df.iterrows()}
        return {"outputs_by_symbol": outputs, "eligible_symbols": eligible_syms, "feature_rows": feat_by_sym,
                "price_prov_by_symbol": price_provs, "finality_prov_by_symbol": finality_provs}

    def pass2_predict_rank_risk_interpret(state: AgentV22State) -> dict[str, Any]:
        as_of = state["as_of_date"]
        outputs = dict(state.get("outputs_by_symbol") or {})
        elig = list(state.get("eligible_symbols") or [])
        feat_map = state.get("feature_rows") or {}
        live_meta = state.get("latest_meta_by_symbol") or {}
        raw_hist_all = state.get("raw_bars_by_symbol") or {}
        price_provs = state.get("price_prov_by_symbol") or {}
        finality_provs = state.get("finality_prov_by_symbol") or {}
        fc_meta = state.get("feed_completeness_meta")
        feed_complete = state.get("feed_complete")
        holiday_source = str(state.get("holiday_source") or "configured_egx_holidays")
        use_llm = bool(state.get("use_llm", False))
        target_syms_raw = state.get("llm_target_symbols")
        target_syms = {s.upper() for s in target_syms_raw} if target_syms_raw else None
        budget_cfg = state.get("llm_budget_config")
        budget = BatchLLMBudgetController(budget_cfg if isinstance(budget_cfg, BatchLLMBudgetConfig) else None)

        rows_for_ml = [feat_map[s] for s in elig if s in feat_map]
        elig_scored = [s for s in elig if s in feat_map]
        for s in elig:
            if s not in feat_map:
                outputs[s] = TechnicalAgentV22Output(
                    symbol=s, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                    exclusion_reason="Feature row unavailable post-cleaning.",
                    prediction_eligibility="EXCLUDED", production_decision_eligible=False,
                    price_provenance=PriceProvenanceMetadataV22(**price_provs.get(s, {})),
                    finality_provenance=FinalityProvenanceMetadataV22(**finality_provs.get(s, {})),
                    feed_completeness=fc_meta,
                    data_quality=DataQualityMetadataV22(feed_complete=feed_complete, holiday_source=holiday_source),
                )

        if elig_scored:
            preds = adapter.predict_batch(rows_for_ml)
            order = np.argsort([-p["prob_up_calibrated"] for p in preds])
            ranks = np.empty(len(preds), dtype=int)
            ranks[order] = np.arange(1, len(preds) + 1)
            cohort_sz = len(elig_scored)

            for i, sym in enumerate(elig_scored):
                try:
                    f = feat_map[sym]
                    p = preds[i]
                    bar = live_meta[sym]
                    pp_meta = PriceProvenanceMetadataV22(**price_provs[sym])
                    fin = finality_provs[sym]
                    fin_meta = FinalityProvenanceMetadataV22(**fin)
                    cur = str(bar.get("currency") or "UNKNOWN").upper()
                    raw_h = raw_hist_all.get(sym, pd.DataFrame())
                    if isinstance(raw_h, pd.DataFrame) and not raw_h.empty and "trade_date" in raw_h.columns:
                        raw_h_causal = raw_h[pd.to_datetime(raw_h["trade_date"]) <= pd.Timestamp(as_of)]
                        h_cnt = int(len(raw_h_causal)) + 1
                    else:
                        raw_h_causal = pd.DataFrame()
                        h_cnt = int(len(raw_h)) + 1

                    med_tv = _compute_20d_median_turnover(raw_h_causal, bar)
                    risk_feat = {}
                    for rk in (
                        "rvol_20", "atr_pct_14", "zero_vol_share_20", "days_since_prev_trade",
                        "drawdown_20", "downside_semivol_20", "ret_5",
                        "sma10_sma20_diff", "sma20_sma50_diff", "macd_hist_norm",
                        "adx_14", "rsi_14", "ohlc_envelope_anomaly_flag", "open_missing_flag",
                    ):
                        val = f.get(rk)
                        if val is not None and not isinstance(val, bool):
                            try:
                                fv = float(val)
                                risk_feat[rk] = fv if np.isfinite(fv) else None
                            except (TypeError, ValueError):
                                risk_feat[rk] = None
                        else:
                            risk_feat[rk] = None

                    risk = compute_technical_risk_v22(
                        risk_feat,
                        p_cal=p["prob_up_calibrated"],
                        p_lgb=p.get("prob_lgb_member_raw"),
                        p_t3_cond=p.get("prob_t3_cond_member_raw"),
                        p_flat_raw=p.get("prob_flat_raw_diag"),
                        currency=cur,
                        median_traded_value_20d=med_tv,
                        is_stale=False,
                        finality_state=fin["finality_state"],
                        finality_source=fin["finality_source"],
                        holiday_source=holiday_source,
                        fx_equivalence_verified=False,
                    )

                    sup_v20, conf_v20 = build_evidence_items(f, p["prediction"])
                    sup = [EvidenceItemV21(**e.model_dump()) for e in sup_v20]
                    conf = [EvidenceItemV21(**e.model_dump()) for e in conf_v20]

                    should_call_llm = use_llm and (target_syms is None or sym in target_syms)
                    if should_call_llm and llm_client_override is not None:
                        allow_llm, skip_reason = budget.allow_call()
                        if allow_llm:
                            interp = interpret_with_mocked_llm_v22(
                                symbol=sym, as_of_date=as_of, prediction=p["prediction"],
                                prob_up_cal=p["prob_up_calibrated"], confidence_tier=p["confidence_tier"],
                                risk=risk, supporting=sup, conflicting=conf,
                                price_prov=pp_meta, finality_prov=fin_meta,
                                prob_flat_raw_diag=p.get("prob_flat_raw_diag"),
                                client_override=llm_client_override,
                            )
                            budget.record_outcome(interp.fallback_reason)
                        else:
                            interp = build_deterministic_interpretation_v22(
                                sym, as_of, p["prediction"], p["prob_up_calibrated"],
                                p["confidence_tier"], risk, sup, conf,
                                price_prov=pp_meta, finality_prov=fin_meta,
                                prob_flat_raw_diag=p.get("prob_flat_raw_diag"),
                                fallback_reason=skip_reason,
                            )
                    else:
                        interp = build_deterministic_interpretation_v22(
                            sym, as_of, p["prediction"], p["prob_up_calibrated"],
                            p["confidence_tier"], risk, sup, conf,
                            price_prov=pp_meta, finality_prov=fin_meta,
                            prob_flat_raw_diag=p.get("prob_flat_raw_diag"),
                            fallback_reason="LLM_NOT_TARGETED" if use_llm else "LLM_DISABLED",
                        )

                    ind_keys = ("ret_1", "ret_5", "ret_20", "rsi_14", "close_sma_20_ratio", "rvol_20", "atr_pct_14", "close_pos")
                    indicators = {
                        k: (round(float(f[k]), 5) if f.get(k) is not None and np.isfinite(float(f[k])) else None)
                        for k in ind_keys
                    }
                    outputs[sym] = TechnicalAgentV22Output(
                        agent_version=AGENT_VERSION,
                        risk_policy_version=RISK_POLICY_VERSION,
                        engine_mode="v22",
                        symbol=sym,
                        as_of_date=as_of,
                        processing_status="PREDICTED",
                        prediction_eligibility=fin["eligibility_tier"],
                        production_decision_eligible=bool(fin["production_decision_eligible"]),
                        prediction=p["prediction"],
                        probability_semantics=p["probability_semantics"],
                        calibration_passes=p["calibration_passes"],
                        abstain_recommended=p["abstain_recommended"],
                        prob_raw=p["prob_raw"],
                        prob_up_calibrated=p["prob_up_calibrated"],
                        prob_down_calibrated=p["prob_down_calibrated"],
                        confidence_tier=p["confidence_tier"],
                        cross_sectional_rank=int(ranks[i]),
                        cross_sectional_cohort_size=cohort_sz,
                        prob_lgb_member_raw=p.get("prob_lgb_member_raw"),
                        prob_t3_cond_member_raw=p.get("prob_t3_cond_member_raw"),
                        member_disagreement_abs=p.get("member_disagreement_abs"),
                        prob_flat_raw_diag=p.get("prob_flat_raw_diag"),
                        prob_flat_is_calibrated=False,
                        indicators=indicators,
                        supporting_evidence=sup,
                        conflicting_evidence=conf,
                        risk=risk,
                        price_provenance=pp_meta,
                        finality_provenance=fin_meta,
                        feed_completeness=fc_meta,
                        data_quality=DataQualityMetadataV22(
                            source=str(bar.get("source", "live")),
                            is_final=fin["legacy_is_final"],
                            finality_state=fin["finality_state"],
                            finality_source=fin["finality_source"],
                            finality_temporal_status=fin["temporal_status"],
                            holiday_source=holiday_source,
                            feed_complete=feed_complete,
                            ohlc_violation_type=pp_meta.price_quality_state,
                            currency=cur,
                            history_bars=h_cnt,
                            latest_bar_date=as_of,
                            days_stale=0,
                            missed_egx_sessions=0,
                        ),
                        model_version=adapter.version,
                        interpretation=interp,
                    )
                except Exception as exc:
                    outputs[sym] = TechnicalAgentV22Output(
                        symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                        exclusion_reason=f"Per-symbol scoring error: {type(exc).__name__}: {str(exc)[:120]}",
                        prediction_eligibility="EXCLUDED", production_decision_eligible=False,
                        price_provenance=PriceProvenanceMetadataV22(**price_provs.get(sym, {})),
                        finality_provenance=FinalityProvenanceMetadataV22(**finality_provs.get(sym, {})),
                        feed_completeness=fc_meta,
                        data_quality=DataQualityMetadataV22(feed_complete=feed_complete, holiday_source=holiday_source),
                    )

        counts: dict[str, int] = {}
        for out in outputs.values():
            counts[out.processing_status] = counts.get(out.processing_status, 0) + 1
        summary = {
            "expected_count": len(state.get("expected_universe") or []),
            "output_count": len(outputs),
            "predicted_count": counts.get("PREDICTED", 0),
            "status_counts": counts,
            "risk_policy_version": RISK_POLICY_VERSION,
            "llm_budget": budget.stats(),
        }
        return {"outputs_by_symbol": outputs, "summary_stats": summary}

    sg = StateGraph(AgentV22State)
    sg.add_node("pass1", pass1_validate)
    sg.add_node("pass2", pass2_predict_rank_risk_interpret)
    sg.add_edge(START, "pass1")
    sg.add_edge("pass1", "pass2")
    sg.add_edge("pass2", END)
    return sg.compile()
