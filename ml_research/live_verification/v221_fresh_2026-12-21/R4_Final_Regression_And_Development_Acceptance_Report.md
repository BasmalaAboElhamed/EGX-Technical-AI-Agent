# Stage R4 — Final Regression & Development Acceptance Report

- **Generated:** `2026-12-21 ~20:28 Africa/Cairo` (`18:28 UTC`)
- **Final Revision Identifier:** `v2.2.1-rev4_r2_r4_remediated` *(model unchanged: `E1b_optuna_t3_equal` `v2.0`)*
- **Base Published Git Commit:** `2f4ead7838937b6e48c194859fbf1ea9f3d2e7a2`
- **Development Acceptance Verdicts:**
  - **`TECHNICAL_AGENT_FINAL_DEVELOPMENT_ACCEPTED`**
  - **`READY_FOR_INDEPENDENT_RISK_AGENT_DEVELOPMENT`**
  - **`FULL_PRODUCTION_READINESS: NOT_DEMONSTRATED`**

---

## 1. Full Regression Results (Reported Strictly Separately)

| Environment | Suite | Passed | Failed | Skipped | Warnings | Elapsed | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| **Linux `egx_agent_verify:r2`** (`network_mode: none`) | Agent + Remediation (`11` test files, incl. `75` grounding fixtures & `24` transport scenarios) | **`141`** | **`0`** | `0` | `1` *(upstream OpenTelemetry)* | `161.57 s` | `ml_research/live_verification/v221_fresh_2026-12-21/final_linux_pytest_output.txt` *(local-only raw log, excluded from Git)* |
| **Linux `egx_agent_verify:r2`** (`network_mode: none`) | Live Data API offline (`test_api.py`, `test_bars.py`) | **`27`** | **`0`** | `0` | `1` *(upstream OpenTelemetry)* | `2.01 s` | `ml_research/live_verification/v221_fresh_2026-12-21/final_linux_liveapi_pytest_output.txt` *(local-only raw log, excluded from Git)* |
| **Windows `venv_ml_research`** (`3.10.11`) | Agent + Remediation (`11` test files, incl. full `361/361` integrity via ledger) | **`141`** | **`0`** | `0` | `1` *(upstream OpenTelemetry)* | `405.39 s` | `ml_research/live_verification/v221_fresh_2026-12-21/final_windows_pytest_output.txt` *(local-only raw log, excluded from Git)* |

> **Important Note on Windows Smart App Control:** Although the final Windows run passed all `141/141` tests cleanly (including Gemini SDK imports), Windows 11 Smart App Control (`VerifiedAndReputablePolicyState = 1`) **previously** blocked unsigned `cryptography.hazmat.bindings._rust` earlier on December 21. Therefore, bare-metal Windows Gemini execution is **not** claimed guaranteed; the isolated Linux Docker image `egx_agent_verify:r2` is the reproducible, policy-compliant runtime for native Gemini execution.

- **Single Benign Warning:** `fastapi/telemetry/_api.py:10: DeprecationWarning: The opentelemetry._logs module is deprecated since version 1.46.0... Use opentelemetry.logs instead.` (`0` Starlette `PytestConfigWarning` messages after the `pytest.ini` fix!)

---

## 2. R4.2 Final Deterministic Replay (`final_deterministic_parity_results.json`)
- Executed inside `egx_agent_verify:r2` (`network_mode: none`) with `--expect-r3-calibration-semantics`:
  - `ok: true`, `errors: []`, exit code **`0`**
  - Snapshot SHA-256 verified (`phaseC_post_close_2026-12-21_151825.json`)
  - Outputs: **`235`** | Missing/Extra: **`0 / 0`** | Predicted: **`92`** (`13 UP / 79 DOWN`, `calibration_passes=1`) | Excluded: **`143`** (`calibration_passes=0`, `authorized_r3_calibration_deltas=143`) | Production-eligible: **`0`**
  - Numerical `max_abs_diff`: **`0.0`** | Categorical / Provenance / Feed-completeness / Indicator-key / Risk-key / Explanation / Non-finite mismatches: **`0`**
  - Cold load `0.287 s` | Replay `5.613 s`

---

## 3. R4.3 Single Bounded Real Native Gemini Smoke Test in Linux (`final_linux_gemini_smoke_result.json`)
- **Snapshot:** `phaseC_post_close_2026-12-21_151825.json` (`COMI`, original capture context)
- **Transport:** Native `google-genai==1.75.0` SDK, **`client_override_used: false`**, `gemini-2.5-flash`, `timeout=30.0s`, **`attempts_used: 1`**, **`sdk_retry_attempts: 0`**, key forwarded strictly at runtime (zero `.env` mount, zero key leakage verified)
- **Result:**
  - **`smoke_pass: true`**
  - **`source: "llm"`**
  - **`grounding_passed: true`**, `grounding_errors: []`, `fallback_reason: null`
  - **Latency:** `1210.6 ms` (`det_full_universe=5.655 s`, `llm_e2e_full_universe=7.008 s`)
  - **Evidence Refs:** `SUP:close_sma_20_ratio`, `CONF:ret_1`, `CONF:ret_5`
  - **Safety:** `buy_sell_hits_en: []`, explicit `PROVISIONAL_DEV_ONLY`, `REPO_TEMPORAL_RULE`, `VALID_UNVERIFIED_SEMANTICS`, uncalibrated `P(FLAT)`, heuristic risk disclaimer, and `feed_complete=None` in both EN & AR outputs
  - **Numerical Invariance:** **`numerical_invariance_ok: true`**, `numerical_invariance_diffs: []` (`COMI`: `DOWN`, `p_up_calibrated=0.44967`, `risk=27.11 LOW`, `rank=72/92`, `calibration_passes=1`)

---

## 4. Final Integrity Verification (`final_accepted_revision_manifest.json`)
- Historical 361-file manifest via `authorized_revision_ledger.json`: **`357` unchanged + `4` authorized revisions verified (`0` missing, `0` unauthorized)**
- Secondary V2.2 (`12`) and V2.2.1 Rev3 (`9`) manifests via `authorized_revision_ledger_secondary.json`: **PASS (`0` unauthorized)**
- Frozen model artifacts: **`8/8` exact match** | Historical CSVs (`100`): **unchanged** (`5cead989…b176`)
- Production DBs (`egx.sqlite3`, `data/egx.sqlite3`): **unchanged** | Dec 20 & Dec 21 snapshots: **unchanged**
- Git `HEAD`: **`2f4ead7838937b6e48c194859fbf1ea9f3d2e7a2`** (zero commits, pushes, or tags)
- Docker cleanup complete: zero leftover `egx_agent_linux_verify_r2` or `egx_agent_gemini_smoke` containers/networks; images `egx_agent_verify:r1b` and `egx_agent_verify:r2` preserved; production `egx_live_api` untouched; Docker Desktop left open.
