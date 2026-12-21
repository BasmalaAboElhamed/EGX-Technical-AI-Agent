"""
Two-Pass LangGraph Orchestration for Technical Agent V2.2.1.

Minimal wrapper reusing frozen V2.2's exact Pass 1 validation/provenance and Pass 2
ML/calibration/ranking/risk logic read-only (`build_technical_agent_v22_graph` executed
with `use_llm=False` so ZERO duplicate ML/feature/risk math exists). Replaces ONLY the
interpretation layer with V2.2.1's constrained structured-plan grounding and deterministic
bilingual rendering, emitting `TechnicalAgentV221Output` with `agent_version="v2.2.1"` and
`explanation_policy_version="v2.2.1_constrained_structured_grounding"`.
"""
from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from technical_agent_v21.tools.inference_v21 import V21InferenceAdapter
from technical_agent_v22.graph import build_technical_agent_v22_graph

from . import AGENT_VERSION, EXPLANATION_POLICY_VERSION, RISK_POLICY_VERSION
from .llm.interpreter_v221 import (
    BatchLLMBudgetConfig,
    BatchLLMBudgetController,
    build_deterministic_interpretation_v221,
    interpret_with_structured_llm_v221,
)
from .schemas import TechnicalAgentV221Output


def build_technical_agent_v221_graph(adapter: V21InferenceAdapter, llm_client_override: Any = None):
    """Build V2.2.1 LangGraph delegating all deterministic work to frozen V2.2 verbatim."""
    v22_graph = build_technical_agent_v22_graph(adapter, llm_client_override=None)

    def run_v22_deterministic(state: dict[str, Any]) -> dict[str, Any]:
        # Force use_llm=False inside frozen V2.2 so V2.2 never alters/runs LLM code.
        v22_state = dict(state)
        v22_state["use_llm"] = False
        v22_state["engine_mode"] = "v22"
        res = v22_graph.invoke(v22_state)
        # Preserve original state keys (use_llm, llm_target_symbols, llm_budget_config, feed_complete, etc.)
        # because StateGraph(dict) replaces the state dict with the node's returned dict.
        return {
            **state,
            "v22_outputs": res.get("outputs_by_symbol", {}),
            "v22_summary": res.get("summary_stats", {}),
        }

    def apply_v221_interpretation(state: dict[str, Any]) -> dict[str, Any]:
        v22_outputs = state.get("v22_outputs") or {}
        use_llm = bool(state.get("use_llm", False))
        target_raw = state.get("llm_target_symbols")
        target_syms = {s.upper() for s in target_raw} if target_raw else None
        timeout_sec = float(state.get("llm_timeout_sec", 30.0))
        feed_complete = state.get("feed_complete")
        budget_cfg = state.get("llm_budget_config")
        budget = BatchLLMBudgetController(
            budget_cfg if isinstance(budget_cfg, BatchLLMBudgetConfig) else None
        )
        if llm_client_override is not None:
            provider_name = str(state.get("llm_provider") or "mock_override")
            model_name = state.get("llm_model") or "mock_v221"
        else:
            provider_name = str(state.get("llm_provider") or "deterministic")
            model_name = state.get("llm_model")

        out_221: dict[str, TechnicalAgentV221Output] = {}
        for sym, o22 in v22_outputs.items():
            base = o22.model_dump()
            base["agent_version"] = AGENT_VERSION
            base["explanation_policy_version"] = EXPLANATION_POLICY_VERSION
            base["engine_mode"] = "v221"

            if o22.processing_status == "PREDICTED" and o22.risk is not None and o22.prob_up_calibrated is not None and o22.prediction is not None:
                should_call_llm = use_llm and (target_syms is None or sym in target_syms)
                if should_call_llm:
                    allow_llm, skip_reason = budget.allow_call()
                    if allow_llm:
                        interp = interpret_with_structured_llm_v221(
                            symbol=o22.symbol,
                            as_of_date=o22.as_of_date,
                            prediction=o22.prediction,
                            prob_up_cal=o22.prob_up_calibrated,
                            confidence_tier=o22.confidence_tier or "LOW",
                            risk=o22.risk,
                            supporting=o22.supporting_evidence,
                            conflicting=o22.conflicting_evidence,
                            abstain_recommended=o22.abstain_recommended,
                            price_prov=o22.price_provenance,
                            finality_prov=o22.finality_provenance,
                            prob_flat_raw_diag=o22.prob_flat_raw_diag,
                            feed_complete=feed_complete,
                            client_override=llm_client_override,
                            timeout_sec=timeout_sec,
                            provider_name=provider_name,
                            model_name=model_name,
                        )
                        budget.record_outcome(interp.fallback_reason)
                    else:
                        interp = build_deterministic_interpretation_v221(
                            o22.symbol,
                            o22.as_of_date,
                            o22.prediction,
                            o22.prob_up_calibrated,
                            o22.confidence_tier or "LOW",
                            o22.risk,
                            o22.supporting_evidence,
                            o22.conflicting_evidence,
                            abstain_recommended=o22.abstain_recommended,
                            price_prov=o22.price_provenance,
                            finality_prov=o22.finality_provenance,
                            prob_flat_raw_diag=o22.prob_flat_raw_diag,
                            feed_complete=feed_complete,
                            fallback_reason=skip_reason,
                            sdk_timeout_ms=int(round(timeout_sec * 1000)),
                        )
                else:
                    interp = build_deterministic_interpretation_v221(
                        o22.symbol,
                        o22.as_of_date,
                        o22.prediction,
                        o22.prob_up_calibrated,
                        o22.confidence_tier or "LOW",
                        o22.risk,
                        o22.supporting_evidence,
                        o22.conflicting_evidence,
                        abstain_recommended=o22.abstain_recommended,
                        price_prov=o22.price_provenance,
                        finality_prov=o22.finality_provenance,
                        prob_flat_raw_diag=o22.prob_flat_raw_diag,
                        feed_complete=feed_complete,
                        fallback_reason="LLM_NOT_TARGETED" if use_llm else "LLM_DISABLED",
                        sdk_timeout_ms=int(round(timeout_sec * 1000)),
                    )
                base["interpretation"] = interp.model_dump()

            out_221[sym] = TechnicalAgentV221Output.model_validate(base)

        summary = dict(state.get("v22_summary") or {})
        summary["agent_version"] = AGENT_VERSION
        summary["explanation_policy_version"] = EXPLANATION_POLICY_VERSION
        summary["risk_policy_version"] = RISK_POLICY_VERSION
        summary["llm_budget"] = budget.stats()
        return {"outputs_by_symbol": out_221, "summary_stats": summary}

    sg = StateGraph(dict)
    sg.add_node("v22_deterministic", run_v22_deterministic)
    sg.add_node("v221_interpret", apply_v221_interpretation)
    sg.add_edge(START, "v22_deterministic")
    sg.add_edge("v22_deterministic", "v221_interpret")
    sg.add_edge("v221_interpret", END)
    return sg.compile()
