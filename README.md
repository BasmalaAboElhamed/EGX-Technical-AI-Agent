# EGX Technical AI Agent (`EGX-Technical-AI-Agent`)

**Accepted Development Implementation:** `technical_agent_v221/` (`v2.2.1-rev4_r2_r4_remediated`)
**Frozen Selected Model:** `E1b_optuna_t3_equal` (`model_version="v2.0"`)  
**Risk Policy (Internal 6-Dim Technical Risk):** `v2.2_conservative_temporal_dq10`  
**Explanation Policy:** `v2.2.1_constrained_structured_grounding`  
**Verdicts:** `TECHNICAL_AGENT_FINAL_DEVELOPMENT_ACCEPTED` | `READY_FOR_INDEPENDENT_RISK_AGENT_DEVELOPMENT` | **`FULL_PRODUCTION_READINESS_NOT_DEMONSTRATED`**

> **Scope Notice:** This repository contains the EGX **Live Data API**, **Collectors**, **Docker infrastructure**, and **Technical Agent V2.2.1 Rev3**. It does **not** implement the future **Independent Risk Agent** or **Decision Agent**, and does **not** yet expose a dedicated HTTP/REST Technical Agent inference endpoint (inference is currently Python-native).

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
  EGX["EGX Market Watch (beta.egx.com.eg)"] --> API["FastAPI Live Data API (app/) + SQLite"]
  CSV["Historical CSVs (csv_output/, Investing.com)"] --> P1["Pass 1: Validation, Price/Finality Provenance & 71 Variant B Features"]
  API --> P1
  P1 --> P2["Pass 2: Frozen E1b_optuna_t3_equal (50/50 LightGBM + T3) & Single Platt Cal"]
  P2 --> RK["Internal 6-Dim Technical Risk Engine (20/20/15/15/20/10, DQ+10)"]
  P2 --> EXP["V2.2.1 Constrained Structured Grounding"]
  RK --> EXP
  EXP --> GEM["Native Gemini 2.5 Flash (optional, attempts=1, timeout=30s)"]
  EXP --> DET["Deterministic EN/AR Bilingual Renderer & Fallback"]
  GEM --> OUT["TechnicalAgentV221Output (18 top-level + 6 risk fields)"]
  DET --> OUT
```

---

## 2. Model Selection, Training & Calibration Methodology
- **Walk-Forward Protocol:** 5 expanding chronological folds (`WF-1..WF-5`, strictly enforcing `trade_date < 2025-07-01` and `actual_target_date < 2025-07-01`).
- **Selected Frozen Model (`E1b_optuna_t3_equal`, `model_version="v2.0"`):**
  - 50/50 equal-weight ensemble of binary LightGBM (`lightgbm_v2.txt`) + multiclass 3-class LightGBM (`lightgbm_t3_v2.txt`) conditional `P(UP | non-flat)`.
  - 71 causal Variant B features (`ml_research/src/features/engineer.py` & `preprocessing/`).
  - **Single frozen Platt calibration** (`calibrator_v2.json`) outputting conditional **`P(UP | non-flat)`**; raw `P(FLAT)` (`prob_flat_raw_diag`) is **uncalibrated** (`prob_flat_is_calibrated=False`).
- **Matched-Cohort Comparison (Development Walk-Forward, `n = 78,721`, `1,082` days, exact-key aligned, `0` label mismatches):**

| Model | ROC-AUC | Within-Day AUC | Accuracy | Bal. Acc | MCC | LogLoss | Brier | ECE (10) | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrained Legacy V1 (raw) | `0.54068` | `0.53475` | `0.53227` | `0.52601` | `0.05499` | `0.69202` | `0.24926` | `0.02138` | `0.05951` |
| Retrained Legacy V1 (cal) | `0.54132` | `0.53475` | `0.52333` | `0.52521` | `0.05061` | `0.68991` | `0.24840` | `0.02483` | `0.05951` |
| Optimized V1 `E1_equal_pair` (raw) | `0.55250` | `0.53698` | **`0.53936`** | `0.53311` | `0.07000` | `0.68919` | `0.24798` | **`0.01272`** | `0.06740` |
| Optimized V1 `E1_equal_pair` (Platt) | `0.55062` | `0.53698` | `0.53253` | `0.53510` | `0.07074` | `0.68951` | `0.24818` | `0.02588` | `0.06740` |
| Selected V2.1/V2.2.1 `E1b_optuna_t3_equal` (raw) | `0.55328` | **`0.53934`** | `0.53857` | `0.53886` | `0.07767` | **`0.68854`** | **`0.24774`** | `0.02287` | **`0.07374`** |
| **Selected V2.1/V2.2.1 `E1b_optuna_t3_equal` (cal)** | **`0.55349`** | **`0.53934`** | `0.53892` | **`0.53911`** | **`0.07817`** | `0.68864` | `0.24779` | `0.02383` | **`0.07374`** |

*\*See [Final_Consolidated_Model_Comparison.md](ml_research/live_verification/reports/Final_Consolidated_Model_Comparison.md) and [final_closure_reconciliation.json](ml_research/live_verification/manifests/final_closure_reconciliation.json) for full verified decimals, block-5d bootstrap CIs, and Stage 11 transaction-cost sensitivity. Historical quarantine evidence was inspected read-only and never reused for model selection. Official prospective validation (`>= 60` sessions) remains **pending** (`0` completed).*

---

## 3. Internal Six-Dimensional Technical Risk Engine (`v2.2_conservative_temporal_dq10`)
Heuristic composite (`0–100`, Decimal `ROUND_HALF_EVEN`, **`is_probability_of_loss=False`** — NOT a probability of financial loss and NOT the future Independent Risk Agent):

| Dimension | Weight | Key Safeguard |
|---|---:|---|
| `volatility_risk` | `0.20` (20%) | Non-negative realized volatility & ATR% |
| `liquidity_risk` | `0.20` (20%) | Zero-vol share, days since trade, EGP/USD turnover |
| `downside_momentum_risk` | `0.15` (15%) | Drawdown, downside semivolatility, 5d return |
| `trend_instability_risk` | `0.15` (15%) | SMA spreads, MACD histogram, ADX, RSI |
| `model_uncertainty_risk` | `0.20` (20%) | Conditional confidence margin & ensemble disagreement |
| `data_quality_risk` | `0.10` (10%) | Single `+10.0` raw penalty for repo-temporal/unknown finality |

---

## 4. Verification Summary
- **Linux Isolated Container (`egx_agent_verify:r2`, `network_mode: none`):** **`141 passed, 0 failed, 0 skipped`** (`technical_agent_v2/v21/v22/v221` + CatBoost lazy-import + portable smoke + R2 integrity/portability + R3 metadata/contract; `1` benign upstream OpenTelemetry deprecation warning) + **`27 passed, 0 failed`** Live Data API offline tests (`tests/test_api.py`, `tests/test_bars.py`).
- **Windows Host Environment (`ml_research/venv_ml_research`, separate status):** Bare-metal Windows Smart App Control (`VerifiedAndReputablePolicyState = 1`) blocks unsigned `cryptography.hazmat.bindings._rust` inside `google.genai`, affecting 6 Gemini tests on Windows. Full `361/361` revision-aware integrity verification passes on the Windows host.
- **Adversarial & Positive-Control Grounding Fixtures:** **`75/75 PASS`** (`11 + 48 + 16`, `FA=0, FR=0`).
- **Real Gemini 2.5 Flash Smoke in Linux (`v2.2.1-rev4_r2_r4_remediated`, Dec 21 Phase C `COMI`):** **`source="llm"`**, **`grounding_passed=True`**, `latency=1210.6 ms`, `attempts=1`, `retries=0`, `numerical_invariance_ok=True`, `buy_sell_hits_en=[]`.
- **Exact Numerical Parity & Risk Reconciliation:** `max_abs_diff = 0.0` across Windows/Linux and live-adapter/snapshot paths (`Dec 20 Phase C=92`, `Dec 21 Phase C=92`); `552/552` exact Decimal risk checks (`0` mismatches); `calibration_passes=1` on `92` `PREDICTED` and `0` on `143` excluded outputs.
- **R3 Metadata & Provenance:** `live_client_v2.py` preserves `number_of_trades` and `source_timestamp` verbatim (`0` diffs vs snapshot path). `feed_completeness.pagination_complete` is legitimately path-specific (`True` live HTTP vs `None` snapshot); `feed_complete` stays `None` on **both** paths.

---

## 5. Historical Data Schema, Attribution & Redistribution Assessment
- **Historical CSV format (`csv_output/<symbol>_history.csv`, 100 files):**
  `date,open,high,low,close,adjusted_close,change,volume`
  - Example: `2005-01-02,3.27,3.27,3.13,3.17,,-1.55%,98312`
- **Data Attribution:**
  - **Historical Market Data (`csv_output/`):** **Investing.com** (Fusion Media Limited).
  - **Live Market Data (`app/collectors/egx_beta.py`):** **EGX Market Watch** (`beta.egx.com.eg`).
- **Redistribution Assessment (Attribution ≠ Permission):**
  - `csv_output/` (100 Investing.com CSVs): **`BLOCKED_PENDING_PROVIDER_PERMISSION`** — Investing.com Terms & Conditions prohibit storing, reproducing, modifying, transmitting, or distributing data without explicit prior written permission from Fusion Media and/or the data provider.
  - `technical_agent_v2/models/v2_0/*` (trained model artifacts): **`CAUTION_DERIVED_FROM_RESTRICTED_SOURCE`** — derived from historical Investing.com series; verify legal terms before external redistribution.
  - `ml_research/live_verification/manifests/gate_3d3a_r1_*_fixtures.json` (adversarial/positive-control fixtures): **`CLEAR_ORIGINAL_AUTHORED`** — original synthetic/test fixtures with no scraped price histories.

---

## 6. Known Limitations & Production-Readiness Blockers
1. `3D3A-REPO-FIN`: `app/database/repository.py` uses `max(is_final)` in-place; `prior_observations` missing from API payloads.
2. Unverified official EGX `closePrice` semantics & exchange finality.
3. Unverified independent exchange-feed completeness (`feed_complete=None`).
4. Observed source delay ~15.8–16.3 minutes.
5. Official EGX holiday calendar verification pending.
6. Fresh December 21 Phase A/B/C live verification completed (`PASS` active-session safety, `PARTIAL` closing-buffer wall-clock safety, `PARTIAL` post-close provisional predictive inference — `0` production-eligible).
7. Prospective validation (`>= 60` sessions) pending (`0` completed).
8. Modest daily directional predictive edge; historical transaction-cost & fold-reset backtesting limits.
9. Bare-metal Windows Gemini SDK imports remain blocked by Windows 11 Smart App Control (`VerifiedAndReputablePolicyState = 1`); use the verified Linux Docker container `egx_agent_verify:r2` for native Gemini execution and full regression verification.
10. Read-only SQLite fixture (`ml_research/live_verification/fixtures/egx_remediation_verify.sqlite3`) is local-only and excluded from GitHub publication; override via `EGX_VERIFY_SQLITE_PATH`.
11. Dedicated Technical Agent REST inference endpoint is **not implemented** (Python-native only: `TechnicalAgentV221.analyze_snapshot` / `analyze_live_api`).
12. Archived V1 (`technical_agent_pack/`) is excluded from published scope (`v1_rollback` unsupported from fresh clone).
13. Historical Investing.com CSV redistribution permission remains unresolved (`BLOCKED_PENDING_PROVIDER_PERMISSION`).

---

## 7. Team Handoff Documentation Index
- [QUICKSTART.md](QUICKSTART.md) — Setup, `.env.example`, CSV schema, and portable offline test command.
- [BACKEND_INTEGRATION_GUIDE.md](BACKEND_INTEGRATION_GUIDE.md) — Live Data API, Docker, self-contained copy-pasteable Python examples, and REST-endpoint gap.
- [MULTI_AGENT_INTEGRATION_GUIDE.md](MULTI_AGENT_INTEGRATION_GUIDE.md) — Python imports, LangGraph integration, conditional probabilities, risk vs. Independent Risk Agent.
- [API_REFERENCE.md](API_REFERENCE.md) — Existing 13 FastAPI endpoints & Python Technical Agent API.
- [INDEPENDENT_RISK_AGENT_INTEGRATION_CONTRACT.md](INDEPENDENT_RISK_AGENT_INTEGRATION_CONTRACT.md) — 18 top-level + 6 risk fields contract.
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Common errors, Gemini codes, exclusions, and portability notes.
