# Stage R2 — Revision-Aware Integrity, Test Portability & Environment Closure Report

- **Generated:** `2026-12-21 ~19:40 Africa/Cairo` (`17:40 UTC`)
- **Base Published Git Commit:** `2f4ead7838937b6e48c194859fbf1ea9f3d2e7a2`
- **Status:** **`PASS` (R2 Gate Satisfied)** — proceeding to Stage R3.

---

## 1. Summary of R2 Changes & Evidence

### R2.1 — Non-Circular Revision-Aware Integrity Verification
- Preserved byte-for-byte (never rewritten):
  - `ml_research/v1_optimization/manifests/approved_current_state_manifest.json` (`361` entries, SHA-256 `13ac7bf4829a94abc9430bd9a0604156c0d65e2288c18b05cacc883ee4e3d65e`)
  - `ml_research/live_verification/manifests/v22_implementation_manifest.json` (`12` entries, SHA-256 `6a76457d5acd2b975caa96e9f5a755564885370eb499fa581f6345ea48d2fff2`)
  - `ml_research/live_verification/manifests/v221_rev3_implementation_manifest.json` (`9` entries, SHA-256 `6d79e722e93e6b48851e080e56d5dcf95d6ce24af2f8beef09effe4a4440ccce`)
  - `ml_research/live_verification/manifests/post_catboost_lazy_import_manifest.json`
- Created:
  - `ml_research/live_verification/manifests/authorized_revision_ledger.json` (3 entries: `inference_v2.py`, `test_technical_agent_v2_e2e.py`, `test_v21_risk_and_integration.py`)
  - `ml_research/live_verification/manifests/authorized_revision_ledger_secondary.json` (3 entries: `test_v22_remediation.py`, `test_v221_grounding_remediation.py`, `test_v221_native_gemini_transport.py`)
  - `tests/revision_integrity.py` (`verify_revision_aware_integrity`, `verify_flat_manifest_integrity`, `verify_secondary_manifest_ledger`; fixed `_norm_rel` bug where `lstrip("./")` stripped the leading `.` from `.env`)
  - `tests/test_r2_revision_aware_integrity.py` (positive + negative `tmp_path` tests covering unauthorized modifications, missing files, unknown revision paths, wrong `original_sha256`, tampered backups, modified revised files, tampered historical manifest, and secondary flat manifests)
- Updated `technical_agent_v22/tests/test_v22_remediation.py::test_31_frozen_manifest_intact()` to use `verify_revision_aware_integrity(...)`.

### R2.2 & R2.3 — Cross-Platform Test Portability & Previously Blocked Gemini Test
- Recovered original SQLite fixture read-only to `ml_research/live_verification/fixtures/egx_remediation_verify.sqlite3` (`1,146,880` bytes, SHA-256 `3f02c4996053c334917dbefd5453824e65f6fe2283d83a3fd63cdfb04d5aa50f`; local-only, excluded from future GitHub publication).
- Created `tests/fixture_paths.py` (`get_repo_root`, `get_verify_sqlite_path` with `EGX_VERIFY_SQLITE_PATH` override).
- Replaced hardcoded Windows user/scratch paths in all 5 affected test files (backed up to `ml_research/live_verification/backups/r2_r4_pre_remediation_20261221/`):
  1. `technical_agent_v221/tests/test_v221_native_gemini_transport.py`
  2. `technical_agent_v221/tests/test_v221_grounding_remediation.py`
  3. `technical_agent_v22/tests/test_v22_remediation.py`
  4. `technical_agent_v21/tests/test_v21_risk_and_integration.py`
  5. `technical_agent_v2/tests/test_technical_agent_v2_e2e.py`
- Created `tests/test_r2_fixture_portability.py`.
- **`test_full_universe_graph_native_gemini_targeting_budget_deadline_invariance`:** **`PASS` in Linux `egx_agent_verify:r2`**.

### R2.4, R2.5, R2.6, R2.7 — Linux Image `egx_agent_verify:r2`, Warning Fix, Isolation & Verifier
- Preserved `egx_agent_verify:r1b` untouched (`sha256:e161b96f...7802`).
- Built `egx_agent_verify:r2` (`sha256:5a6879bd...24935`, `9.76 s`), adding `fastapi==0.162.5`, `starlette==1.7.0`, `python-dotenv==1.2.4`, `annotated-doc==0.0.6`, and transitive `opentelemetry-api==1.46.2`. Recorded `libgomp1 14.2.0-19`, `Python 3.10.22`, `pip check: No broken requirements found.` (`76` installed packages).
- Reconciled lockfile: `ml_research/live_verification/agent_linux_verify/requirements.agent-verify.r2.lock.txt`.
- Updated `pytest.ini` warning filter (`ignore::DeprecationWarning:starlette.*`) — **`0` Starlette `PytestConfigWarning` messages**!
- Hardened offline Compose (`docker-compose.agent-verify.r2.yml`): `network_mode: none`, non-root `uid=10001`, explicit read-only mounts only; verified `dotenv_mounted=false`, `root_prod_db_mounted=false`, `data_dir_mounted=false`, `git_dir_mounted=false`, `win_venv_mounted=false`.
- Prepared separate network-enabled smoke Compose (`docker-compose.agent-gemini-smoke.yml`) with NO `.env` mount (`GEMINI_API_KEY` forwarded strictly from host environment).
- Created strengthened `verify_linux_env_r2.py` (snapshot SHA check before inference, exact symbol-set check, key-set checks, non-finite detection, nonzero exit on failure).

---

## 2. R2 Verification Gate Results

| Verification | Environment | Result | Evidence |
|---|---|---|---|
| R2 targeted tests (`24` tests, incl. `test_31` & secondary manifests) | Windows venv (`3.10.11`) | **`24 / 24 PASS`** (`11.76 s`, `0` warnings) | Task 5273 |
| Original 17-test targeted suite (incl. previously blocked Gemini test) | Linux `egx_agent_verify:r2` (`network_mode: none`) | **`17 / 17 PASS`** | `r2_targeted_pytest_output.txt` |
| R2 new tests in Linux (`test_r2_fixture_portability` + secondary/negative integrity) | Linux `egx_agent_verify:r2` (`network_mode: none`) | **`12 / 13 PASS`** (`test_real_workspace_passes_revision_aware_integrity` saw `unauthorized_modifications=[]`, `revision_hash_mismatches=[]`, and `226` intentionally unmounted files outside minimal container mounts) | `r2_targeted_pytest_output.txt` |
| `verify_linux_env_r2.py` (Dec 21 Phase C replay) | Linux `egx_agent_verify:r2` (`network_mode: none`) | **`EXIT 0`, `ok: true`, `max_abs_diff = 0.0`, `0` mismatches** | `r2_verify_result.json` |
| `pip check` + all 12 native imports + `gemini_schema_ok` | Linux `egx_agent_verify:r2` | **`PASS`** (`76` pkgs, `cat_model_is_none=true`) | `r2_verify_result.json` |

---

## 3. Remaining Limitations & Notes
- Full 361-file manifest verification requires the full Windows workspace (because `.env`, `egx.sqlite3`, `data/`, `technical_agent_pack/`, and `Historical Data collector/` are intentionally excluded from the hardened minimal Linux container mounts for security isolation).
- Bare-metal Windows Gemini remains blocked by Windows 11 Smart App Control (`VerifiedAndReputablePolicyState = 1`).
- Stage R2 produced **zero** production runtime changes.
