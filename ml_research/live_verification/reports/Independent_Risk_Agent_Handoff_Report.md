# Independent Risk Agent — Handoff Report

**Generated:** `2026-12-20T21:47:23.301559+02:00` | **Status:** **`READY_FOR_INDEPENDENT_RISK_AGENT_DEVELOPMENT`**

- Entry point: `final_technical_agent_v221_package/technical_agent_v221/agent.py::TechnicalAgentV221`.
- Consume only machine-readable `TechnicalAgentV221Output` fields (18 top-level + 6 risk subfields); never parse LLM prose.
- Respect `PROVISIONAL_DEV_ONLY` / `production_decision_eligible=False`, conditional `P(UP | non-flat)`, uncalibrated raw `P(FLAT)`, and heuristic `is_probability_of_loss=False`.
- Independent Risk Agent & Decision Agent implementation have **NOT** started and require separate authorization.
