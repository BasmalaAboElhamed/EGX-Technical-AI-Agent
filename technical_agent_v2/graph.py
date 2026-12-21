"""
Two-Pass LangGraph Orchestration for Technical Agent V2.

Pass 1: Data quality, finality, OHLC validity, causal feature computation,
        V2 calibrated ML inference across eligible ordinary equities.
Pass 2: Cross-sectional ranking over eligible cohort, heuristic technical risk,
        SUP:/CONF: evidence, LLM interpretation or deterministic fallback,
        and complete universe status accounting (every expected symbol -> exactly 1 status).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from .schemas import DataQualityMetadata, TechnicalAgentV2Output
from .state import AgentV2State
from .tools.freshness_v2 import (
    CONFIGURED_EGX_HOLIDAYS,
    count_missed_egx_sessions,
    evaluate_cairo_temporal_finality,
)
from .tools.indicators_v2 import build_features_for_universe, validate_latest_bar_strict
from .tools.inference_v2 import V2ModelBundle
from .tools.risk_v2 import build_evidence_items, compute_technical_risk
from .llm.interpreter_v2 import (
    BatchLLMBudgetConfig,
    BatchLLMBudgetController,
    build_deterministic_interpretation,
    interpret_with_llm,
)


def build_technical_agent_v2_graph(bundle: V2ModelBundle, llm_client_override: Any = None):
    def pass1_validate_and_predict(state: AgentV2State) -> dict[str, Any]:
        as_of = state["as_of_date"]
        expected = list(state.get("expected_universe") or [])
        hist_map = state.get("raw_bars_by_symbol") or {}
        live_meta = state.get("latest_meta_by_symbol") or {}
        feed_complete = state.get("feed_complete")
        api_err = state.get("api_error")
        holiday_source = str(state.get("holiday_source") or "configured_egx_holidays")
        hol_set = CONFIGURED_EGX_HOLIDAYS if holiday_source != "unverified" else None
        temp_info = evaluate_cairo_temporal_finality(as_of, state.get("evaluation_datetime_utc"))
        temp_status = str(temp_info["temporal_status"])
        allow_final = bool(temp_info["allow_finalized_prediction"])

        outputs: dict[str, TechnicalAgentV2Output] = {}
        if api_err:
            for sym in expected:
                outputs[sym] = TechnicalAgentV2Output(
                    symbol=sym, as_of_date=as_of,
                    processing_status="EXCLUDED_API_ERROR",
                    exclusion_reason=api_err,
                    data_quality=DataQualityMetadata(
                        feed_complete=feed_complete,
                        holiday_source=holiday_source,
                        finality_temporal_status=temp_status,
                    ),
                )
            return {"outputs_by_symbol": outputs, "eligible_symbols": [], "feature_rows": {}}

        eligible_syms: list[str] = []
        valid_live_bars: dict[str, dict[str, Any]] = {}
        safe_hist_map: dict[str, Any] = {}
        as_of_ts = pd.Timestamp(as_of)

        for sym in expected:
            try:
                if sym.endswith(("_R1", "_R2", "_R3")):
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of,
                        processing_status="EXCLUDED_RIGHTS_OR_NON_EQUITY",
                        exclusion_reason="Rights issue excluded from ordinary-equity modeling cohort.",
                        data_quality=DataQualityMetadata(
                            feed_complete=feed_complete,
                            holiday_source=holiday_source,
                            finality_temporal_status=temp_status,
                        ),
                    )
                    continue

                bar = live_meta.get(sym)
                hist_df = hist_map.get(sym, pd.DataFrame())
                if isinstance(hist_df, pd.DataFrame) and not hist_df.empty and "trade_date" in hist_df.columns:
                    # Strict historical replay filter: never expose bars strictly after as_of_date!
                    hist_df = hist_df[pd.to_datetime(hist_df["trade_date"]) <= as_of_ts].copy()
                n_hist = int(len(hist_df))
                if bar is None:
                    if n_hist == 0:
                        status = "EXCLUDED_UNKNOWN_SYMBOL"
                        reason = "Symbol absent from both live snapshot and historical archive."
                        last_d_str = None
                        days_stale = None
                        missed_sess = None
                    else:
                        last_d = pd.to_datetime(hist_df["trade_date"]).max()
                        last_d_str = last_d.strftime("%Y-%m-%d")
                        days_stale = int((as_of_ts - last_d).days)
                        missed_sess = count_missed_egx_sessions(last_d_str, as_of, holidays=hol_set)
                        status = "EXCLUDED_STALE" if days_stale > 3 else "EXCLUDED_MISSING_LATEST"
                        reason = f"No bar on {as_of}; latest available historical bar is {last_d_str} ({days_stale}d calendar / {missed_sess} EGX sessions stale)."
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of, processing_status=status, exclusion_reason=reason,
                        data_quality=DataQualityMetadata(
                            history_bars=n_hist, latest_bar_date=last_d_str,
                            days_stale=days_stale, missed_egx_sessions=missed_sess,
                            feed_complete=feed_complete, finality_basis="missing",
                            finality_temporal_status=temp_status, holiday_source=holiday_source,
                        ),
                    )
                    continue

                # Conflicting duplicate rejection from live API pagination
                if bar.get("conflicting_duplicate"):
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                        exclusion_reason="Conflicting duplicate records received for same (symbol, trade_date).",
                        data_quality=DataQualityMetadata(
                            source=str(bar.get("source", "live")),
                            feed_complete=feed_complete, ohlc_violation_type="CONFLICTING_DUPLICATE",
                            latest_bar_date=str(bar.get("trade_date") or "")[:10], history_bars=n_hist,
                            currency=str(bar.get("currency", "UNKNOWN")),
                            finality_temporal_status=temp_status, holiday_source=holiday_source,
                        ),
                    )
                    continue

                # Exact symbol-date finality check!
                b_date = str(bar.get("trade_date") or "")[:10]
                if b_date != as_of:
                    days_stale = int((as_of_ts - pd.Timestamp(b_date)).days) if b_date else None
                    missed_sess = count_missed_egx_sessions(b_date, as_of, holidays=hol_set) if b_date else None
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_STALE",
                        exclusion_reason=f"Bar date {b_date} != requested as_of_date {as_of}.",
                        data_quality=DataQualityMetadata(
                            latest_bar_date=b_date, days_stale=days_stale, missed_egx_sessions=missed_sess,
                            history_bars=n_hist, feed_complete=feed_complete,
                            currency=str(bar.get("currency", "UNKNOWN")),
                            finality_temporal_status=temp_status, holiday_source=holiday_source,
                        ),
                    )
                    continue

                # Explicit provider is_final=False OR Cairo pre-close / closing-buffer window!
                if bar.get("is_final") is False or not allow_final:
                    why = (
                        "Active/incomplete trading session (is_final=False); predictions require finalized daily bar."
                        if bar.get("is_final") is False
                        else f"Cairo temporal finality gate blocked prediction ({temp_status}); requires >= 14:45 Africa/Cairo."
                    )
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_NON_FINAL",
                        exclusion_reason=why,
                        data_quality=DataQualityMetadata(
                            source=str(bar.get("source", "live")),
                            is_final=False if bar.get("is_final") is False else bar.get("is_final"),
                            finality_basis="provider_symbol_date_flag" if bar.get("is_final") is False else "cairo_temporal_cutoff",
                            finality_temporal_status=temp_status, holiday_source=holiday_source,
                            feed_complete=feed_complete, latest_bar_date=b_date,
                            history_bars=n_hist, currency=str(bar.get("currency", "UNKNOWN")),
                        ),
                    )
                    continue

                ok_ohlc, vtype, err_msg = validate_latest_bar_strict(bar)
                if not ok_ohlc:
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                        exclusion_reason=err_msg,
                        data_quality=DataQualityMetadata(
                            source=str(bar.get("source", "live")), is_final=bar.get("is_final"),
                            finality_basis="provider_symbol_date_flag" if bar.get("is_final") is True else "unverified",
                            finality_temporal_status=temp_status, holiday_source=holiday_source,
                            feed_complete=feed_complete, ohlc_violation_type=vtype,
                            latest_bar_date=b_date, history_bars=n_hist, currency=str(bar.get("currency", "UNKNOWN")),
                        ),
                    )
                    continue

                if n_hist + 1 < bundle.min_rows:
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_INSUFFICIENT_HISTORY",
                        exclusion_reason=f"Available bars {n_hist + 1} < required min_rows {bundle.min_rows}.",
                        data_quality=DataQualityMetadata(
                            source=str(bar.get("source", "live")), is_final=bar.get("is_final"),
                            finality_basis="provider_symbol_date_flag" if bar.get("is_final") is True else "unverified",
                            finality_temporal_status=temp_status, holiday_source=holiday_source,
                            feed_complete=feed_complete, latest_bar_date=b_date, history_bars=n_hist + 1,
                            currency=str(bar.get("currency", "UNKNOWN")),
                        ),
                    )
                    continue

                eligible_syms.append(sym)
                valid_live_bars[sym] = bar
                safe_hist_map[sym] = hist_df
            except Exception as exc:
                outputs[sym] = TechnicalAgentV2Output(
                    symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                    exclusion_reason=f"Per-symbol validation error: {type(exc).__name__}: {str(exc)[:120]}",
                    data_quality=DataQualityMetadata(
                        feed_complete=feed_complete,
                        finality_temporal_status=temp_status,
                        holiday_source=holiday_source,
                    ),
                )

        if not eligible_syms:
            return {"outputs_by_symbol": outputs, "eligible_symbols": [], "feature_rows": {}}

        feat_df, _ = build_features_for_universe(safe_hist_map, valid_live_bars, as_of, dataset_variant=bundle.dataset_variant)
        feat_by_sym = {}
        for _, r in feat_df.iterrows():
            feat_by_sym[str(r["symbol"]).upper()] = r.to_dict()

        return {"outputs_by_symbol": outputs, "eligible_symbols": eligible_syms, "feature_rows": feat_by_sym}

    def pass2_rank_risk_interpret(state: AgentV2State) -> dict[str, Any]:
        as_of = state["as_of_date"]
        outputs = dict(state.get("outputs_by_symbol") or {})
        elig = list(state.get("eligible_symbols") or [])
        feat_map = state.get("feature_rows") or {}
        live_meta = state.get("latest_meta_by_symbol") or {}
        feed_complete = state.get("feed_complete")
        holiday_source = str(state.get("holiday_source") or "configured_egx_holidays")
        temp_info = evaluate_cairo_temporal_finality(as_of, state.get("evaluation_datetime_utc"))
        temp_status = str(temp_info["temporal_status"])
        use_llm = bool(state.get("use_llm", False))
        llm_prov = str(state.get("llm_provider") or "gemini")
        llm_model = state.get("llm_model")
        budget_cfg = state.get("llm_budget_config")
        budget = BatchLLMBudgetController(budget_cfg if isinstance(budget_cfg, BatchLLMBudgetConfig) else None)

        rows_for_ml = [feat_map[s] for s in elig if s in feat_map]
        elig_scored = [s for s in elig if s in feat_map]
        for s in elig:
            if s not in feat_map:
                outputs[s] = TechnicalAgentV2Output(
                    symbol=s, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                    exclusion_reason="Feature row unavailable post-cleaning.",
                    data_quality=DataQualityMetadata(
                        feed_complete=feed_complete,
                        finality_temporal_status=temp_status,
                        holiday_source=holiday_source,
                    ),
                )

        if elig_scored:
            preds = bundle.predict_batch(rows_for_ml)
            # Cross-sectional rank (1 = highest calibrated conditional P(UP | non-flat))
            order = np.argsort([-p["prob_up_calibrated"] for p in preds])
            ranks = np.empty(len(preds), dtype=int)
            ranks[order] = np.arange(1, len(preds) + 1)
            cohort_sz = len(elig_scored)

            for i, sym in enumerate(elig_scored):
                try:
                    f = feat_map[sym]
                    p = preds[i]
                    bar = live_meta[sym]
                    cur = str(bar.get("currency") or "EGP").upper()
                    risk = compute_technical_risk(f, p, currency=cur)
                    sup, conf = build_evidence_items(f, p["prediction"])

                    if use_llm:
                        allow_llm, skip_reason = budget.allow_call()
                        if allow_llm:
                            interp = interpret_with_llm(
                                symbol=sym, as_of_date=as_of, prediction=p["prediction"],
                                prob_up_cal=p["prob_up_calibrated"], confidence_tier=p["confidence_tier"],
                                risk=risk, supporting=sup, conflicting=conf,
                                provider=llm_prov, model=llm_model, client_override=llm_client_override,
                            )
                            budget.record_outcome(interp.fallback_reason)
                        else:
                            interp = build_deterministic_interpretation(
                                sym, as_of, p["prediction"], p["prob_up_calibrated"],
                                p["confidence_tier"], risk, sup, conf, fallback_reason=skip_reason,
                            )
                    else:
                        interp = build_deterministic_interpretation(
                            sym, as_of, p["prediction"], p["prob_up_calibrated"],
                            p["confidence_tier"], risk, sup, conf, fallback_reason="LLM_DISABLED",
                        )

                    ind_keys = ("ret_1", "ret_5", "ret_20", "rsi_14", "close_sma_20_ratio", "rvol_20", "atr_pct_14", "close_pos")
                    indicators = {
                        k: (round(float(f[k]), 5) if f.get(k) is not None and np.isfinite(float(f[k])) else None)
                        for k in ind_keys
                    }
                    raw_h = (state.get("raw_bars_by_symbol") or {}).get(sym, [])
                    if isinstance(raw_h, pd.DataFrame) and not raw_h.empty and "trade_date" in raw_h.columns:
                        h_cnt = int((pd.to_datetime(raw_h["trade_date"]) <= pd.Timestamp(as_of)).sum()) + 1
                    else:
                        h_cnt = int(len(raw_h)) + 1

                    outputs[sym] = TechnicalAgentV2Output(
                        agent_version="v2.0",
                        engine_mode="v2",
                        symbol=sym,
                        as_of_date=as_of,
                        processing_status="PREDICTED",
                        prediction=p["prediction"],
                        probability_semantics=p.get("probability_semantics", "P(UP | non-flat)"),
                        calibration_passes=int(p.get("calibration_passes", 1)),
                        abstain_recommended=p["abstain_recommended"],
                        prob_raw=p["prob_raw"],
                        prob_up_calibrated=p["prob_up_calibrated"],
                        prob_down_calibrated=p["prob_down_calibrated"],
                        confidence_tier=p["confidence_tier"],
                        cross_sectional_rank=int(ranks[i]),
                        cross_sectional_cohort_size=cohort_sz,
                        indicators=indicators,
                        supporting_evidence=sup,
                        conflicting_evidence=conf,
                        risk=risk,
                        data_quality=DataQualityMetadata(
                            source=str(bar.get("source", "live")),
                            is_final=bar.get("is_final"),
                            finality_basis="provider_symbol_date_flag" if bar.get("is_final") is True else "unverified",
                            finality_temporal_status=temp_status,
                            holiday_source=holiday_source,
                            feed_complete=feed_complete,
                            ohlc_violation_type="CLEAN",
                            currency=cur,
                            history_bars=h_cnt,
                            latest_bar_date=as_of,
                            days_stale=0,
                            missed_egx_sessions=0,
                        ),
                        model_version=bundle.version,
                        interpretation=interp,
                        extra={"prob_flat_raw_diag": p.get("prob_flat_raw_diag")},
                    )
                except Exception as exc:
                    outputs[sym] = TechnicalAgentV2Output(
                        symbol=sym, as_of_date=as_of, processing_status="EXCLUDED_DATA_ERROR",
                        exclusion_reason=f"Per-symbol scoring error: {type(exc).__name__}: {str(exc)[:120]}",
                        data_quality=DataQualityMetadata(
                            feed_complete=feed_complete,
                            finality_temporal_status=temp_status,
                            holiday_source=holiday_source,
                        ),
                    )

        # Complete universe summary accounting
        counts: dict[str, int] = {}
        for out in outputs.values():
            counts[out.processing_status] = counts.get(out.processing_status, 0) + 1
        summary = {
            "expected_count": len(state.get("expected_universe") or []),
            "output_count": len(outputs),
            "predicted_count": counts.get("PREDICTED", 0),
            "status_counts": counts,
            "llm_budget": budget.stats(),
        }
        return {"outputs_by_symbol": outputs, "summary_stats": summary}

    sg = StateGraph(AgentV2State)
    sg.add_node("pass1", pass1_validate_and_predict)
    sg.add_node("pass2", pass2_rank_risk_interpret)
    sg.add_edge(START, "pass1")
    sg.add_edge("pass1", "pass2")
    sg.add_edge("pass2", END)
    return sg.compile()
