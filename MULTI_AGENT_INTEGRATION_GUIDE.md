# Multi-Agent Integration Guide

## 1. Role in the EGX Multi-Agent Investment Decision System
- **This component:** `TechnicalAgentV221` (`technical_agent_v221/`) — produces directional technical predictions, conditional probabilities, confidence/abstention flags, cross-sectional rankings, internal 6-dim Technical Risk scores, provenance metadata, and grounded bilingual explanations.
- **NOT implemented here:** The future **Independent Risk Agent** and **Decision Agent**. The internal Technical Risk Engine is a heuristic input signal for the Independent Risk Agent — it is **not** a replacement for independent portfolio/position risk management.

## 2. Public Import Paths & Initialization
```python
from technical_agent_v221 import AGENT_VERSION, EXPLANATION_POLICY_VERSION, RISK_POLICY_VERSION
from technical_agent_v221.agent import TechnicalAgentV221
from technical_agent_v221.schemas import TechnicalAgentV221Output, StructuredExplanationPlanV221
from technical_agent_v221.llm.interpreter_v221 import BatchLLMBudgetConfig

agent = TechnicalAgentV221()  # Loads frozen E1b_optuna_t3_equal read-only
```
Public methods:
- `agent.analyze_snapshot(...) -> dict` (primary offline/snapshot/orchestrator entry point)
- `agent.analyze_live_api(...) -> dict` (fetches daily snapshot via `fetch_daily_snapshot_v22` then calls `analyze_snapshot`)

## 3. LangGraph Integration Points
- Internal graph factory: `technical_agent_v221.graph.build_technical_agent_v221_graph(adapter, llm_client_override=None)`
- Two-node topology: `v22_deterministic` (reuses frozen V2.2 Pass 1 & Pass 2 verbatim with `use_llm=False`) → `v221_interpret` (constrained structured Gemini generation or deterministic EN/AR fallback, preserving full state dictionary).
- Downstream agents should consume `result["outputs_by_symbol"][symbol]` (validated `TechnicalAgentV221Output` Pydantic objects).

## 4. Mandatory Semantic Rules for Downstream Agents
1. **Never parse LLM prose** (`interpretation.summary_en` / `summary_ar`) for decisions or risk calculations. Use structured numeric/enum fields only.
2. **Conditional probability:** `prob_up_calibrated` and `prob_down_calibrated` represent **`P(UP | non-flat)`** and **`1 - P(UP | non-flat)`** — not unconditional next-session returns.
3. **Raw `P(FLAT)`:** `prob_flat_raw_diag` is uncalibrated (`prob_flat_is_calibrated == False`).
4. **Heuristic risk:** `risk.total_score` (`0–100`) has **`is_probability_of_loss == False`**.
5. **Production eligibility:** All rows from repository-temporal or unverified finality carry `prediction_eligibility == "PROVISIONAL_DEV_ONLY"` and `production_decision_eligible == False`.
6. **Abstention & confidence:** Respect `confidence_tier` (`LOW`/`MEDIUM`/`HIGH`) and `abstain_recommended` (`True`/`False`).
7. **Version identifiers:** Track `agent_version` (`"v2.2.1"`), `model_version` (`"v2.0"`), `risk_policy_version` (`"v2.2_conservative_temporal_dq10"`), and `explanation_policy_version` (`"v2.2.1_constrained_structured_grounding"`).

## 5. Frozen vs. Extensible Files
- **Do NOT modify:** `technical_agent_v2/models/v2_0/*`, `technical_agent_v2/`, `technical_agent_v21/`, `technical_agent_v22/`, `technical_agent_v221/`, `ml_research/src/preprocessing/`, `ml_research/src/features/`.
- **Safe to extend:** New downstream packages (e.g., `independent_risk_agent/`, `decision_agent/`), optional REST wrapper routers, and integration tests.
