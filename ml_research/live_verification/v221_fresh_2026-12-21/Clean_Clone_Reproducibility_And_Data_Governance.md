# Clean-Clone Reproducibility & Data Governance Guide

- **Generated:** `2026-12-21 ~21:30 Africa/Cairo` (`19:30 UTC`)
- **Applies To:** `EGX-Technical-AI-Agent` (`v2.2.1-rev4_r2_r4_remediated` + Stage R5.1 B1–B3 remediations)
- **Model Recipe:** `E1b_optuna_t3_equal` (`model_version="v2.0"`, unchanged)

---

## 1. Excluded Local-Only Dependencies & Clean-Clone Provisioning

All paths below are **repository-relative**. No production database should ever be substituted for a verification fixture.

| Dependency | Purpose | Expected Local Path | Provisioning & Env Var | Expected SHA-256 | Dependent Tests / Commands | Behavior When Unavailable |
|---|---|---|---|---|---|---|
| **SQLite verification fixture** | Read-only historical snapshot DB for controlled FastAPI `TestClient` integration tests | `ml_research/live_verification/fixtures/egx_remediation_verify.sqlite3` | Copy securely out-of-band (never commit; ignored via `*.sqlite3`) OR set `EGX_VERIFY_SQLITE_PATH` to a read-only copy | `3f02c4996053c334917dbefd5453824e65f6fe2283d83a3fd63cdfb04d5aa50f` | `technical_agent_v2/tests/test_technical_agent_v2_e2e.py`, `technical_agent_v21/tests/test_v21_risk_and_integration.py`, `tests/test_r2_fixture_portability.py` | Affected tests fail explicitly (`FileNotFoundError` / assertion failure) — **never** silently skipped or replaced by production DB |
| **Revision backups** | Verify `backup_sha256 == original_sha256` for every ledgered authorized revision | `ml_research/live_verification/backups/inference_v2_pre_lazy_catboost_20261221/`, `.../r2_r4_pre_remediation_20261221/`, `.../r51_pre_remediation_20261221/` | Provision securely out-of-band (ignored in `.gitignore` under `ml_research/live_verification/backups/`) | See `authorized_revision_ledger.json`, `authorized_revision_ledger_secondary.json`, and `R5.1_Revision_Manifest.json` | `tests/test_r2_revision_aware_integrity.py::test_real_workspace_passes_revision_aware_integrity`, `test_real_secondary_manifests_pass_revision_aware_integrity`, `technical_agent_v22/tests/test_v22_remediation.py::test_31_frozen_manifest_intact` | Verifier raises `IntegrityVerificationError: Missing backup` (fail-closed) |
| **Historical CSV dataset (100 files)** | Historical OHLCV series for rolling features & indicator calculations (`csv_output/<symbol>_history.csv`) | `csv_output/*.csv` | Currently tracked in the private repo; if removed under Option 2 below, provision authorized copies locally with exact schema `date,open,high,low,close,adjusted_close,change,volume` | Aggregate sorted-name hash: `5cead989097561c5f32b1e4c621fd0fcf86cfd6ea7d7f99aa8941db20cd9b176` | `load_csv_history_context(...)`, all snapshot replays, Phase C tests | Loader returns empty history; eligible stocks become `EXCLUDED_INSUFFICIENT_HISTORY` |
| **Archived Dec 20 & Dec 21 snapshots** | Immutable offline replay inputs for regression and parity checks | `ml_research/live_verification/snapshots/*.json` (Dec 20) & `ml_research/live_verification/v221_fresh_2026-12-21/snapshots/*.json` (Dec 21) | Provision out-of-band (`ml_research/live_verification/snapshots/` is ignored in `.gitignore`; Dec 21 raw snapshots excluded from R5 allowlist) | Dec 20 Phase C: `a2e6f64961cb4225afb4343bbb05f75058846985f6884f13943a727f021ac23b`; Dec 21 Phase C: `9d94b25f6161df43f7e20e8ec2b6a0a0aec19d3f64161e10b5edb934746f92bd` | `test_v221_native_gemini_transport.py`, `test_r3_metadata_and_contract.py`, `verify_linux_env_r2.py` | Tests/verifiers fail explicitly (`FileNotFoundError` or SHA-256 mismatch) |
| **Pre-R3 reference JSONs & reports** | Numerical parity comparison references (`v22_phaseC_replay_2026-12-20.json`, `phaseC_v221_per_symbol_outputs.json`) | `ml_research/live_verification/outputs/`, `ml_research/live_verification/v221_fresh_2026-12-21/` | Provision out-of-band if running parity replay scripts | Recorded in `R5.1_Revision_Manifest.json` | `verify_linux_env_r2.py`, `run_r3_archived_and_fresh_parity.py` | Parity scripts fail explicitly if reference JSON is absent |
| **Environment secrets (`.env`)** | Optional `GEMINI_API_KEY` for `use_llm=True` Gemini explanations | `.env` (never committed; ignored in `.gitignore`) | Copy `.env.example` to `.env` locally; for Docker Gemini smoke, forward `GEMINI_API_KEY` at runtime only (never mount `.env` into Docker!) | N/A (secret) | `run_r4_linux_gemini_smoke.py` | Deterministic mode (`use_llm=False`) works offline; LLM mode falls back to deterministic template with `MISSING_GEMINI_API_KEY` |
| **Production SQLite DBs** | Live Data API persistent storage | `egx.sqlite3`, `data/egx.sqlite3` | Created at runtime by Live Data API (`EGX_DATABASE_PATH`); **never** committed or used as test fixture | `egx.sqlite3`: `25fbeb84…7275`; `data/egx.sqlite3`: `8c40f69e…4a72` | Live Data API service only | API creates fresh empty DB schema |

### Portable Offline Smoke Subset (Works From Clean Clone Without Any Local-Only Fixtures)
```bash
python -m pytest tests/test_portable_v221_offline_smoke.py tests/test_catboost_lazy_import_remediation.py -v
```
*(Requires zero `.env`, zero SQLite fixtures, zero external snapshots, and zero network access.)*

---

## 2. Minimal Hardened Linux Container Integrity Policy (B2)

Inside `egx_agent_verify:r2` (`EGX_MINIMAL_CONTAINER_MOUNTS=1`), `tests/revision_integrity.py` derives `allowed_unmounted_paths` strictly from the reviewed mount policy (`docker-compose.agent-verify.r2.yml`) via `get_hardened_container_unmounted_allowlist(historical_manifest_path)`:
- **Mounted prefixes verified in container:** `technical_agent_v2/`, `technical_agent_v21/`, `technical_agent_v22/`, `technical_agent_v221/`, `app/`, `ml_research/src/`, `ml_research/live_verification/`, `ml_research/v1_optimization/manifests/`, `csv_output/`, `tests/`, `pytest.ini`.
- **Explicitly authorized unmounted exclusions (`226` of `361` historical entries):** `.env`, `Dockerfile`, `docker-compose.yml`, `egx.sqlite3`, `data/egx.sqlite3`, `Historical Data collector/`, `technical_agent_pack/`, `ml_research/models/`, `ml_research/reports/`.
- **Strict fail-closed enforcement:** Any unclassified entry, traversal path (`..`), absolute path, unexpected missing file, tampered present file (even if listed in the exclusion allowlist), or unauthorized revision entry causes immediate `IntegrityVerificationError`.
- On the full host workspace (`EGX_MINIMAL_CONTAINER_MOUNTS` unset), **all `361 / 361` entries** are verified with zero exclusions.

---

## 3. Restricted Historical Data (`csv_output/`, 100 Investing.com CSVs) — Status & Decision Options

- **Current Git Status:** All **100** `csv_output/*.csv` files are **already tracked** in commit `2f4ead7838937b6e48c194859fbf1ea9f3d2e7a2` on `origin/main` (`EGX-Technical-AI-Agent`, private repository).
- **Redistribution Status:** **`BLOCKED_PENDING_PROVIDER_PERMISSION`**. Neither attribution to Investing.com nor private-repository visibility constitutes permission to redistribute third-party data.
- **Important `.gitignore` Fact:** Adding `csv_output/` to `.gitignore` does **NOT** untrack or remove files that are already committed to Git.

### Decision Options for User Approval (NO Removal Executed in R5.1)

| Option | Action Required (Future Separate Prompt) | Effect on Current Tree (`HEAD`) | Effect on Past Commit `2f4ead78…` | Trade-Offs |
|---|---|---|---|---|
| **Option 1 — Retain in Private Repo (Current State)** | Keep `csv_output/` tracked unchanged; obtain written permission from Investing.com/Fusion Media before any broader sharing | Present (`100` CSVs) | Present (`100` CSVs) | Cleanest developer UX; **leaves unresolved third-party redistribution restriction active** |
| **Option 2 — Remove From Current Git Tree Only** | `git rm --cached csv_output/*.csv` + add `csv_output/` to `.gitignore` + document local CSV provisioning schema | **Removed** (local disk copies preserved) | **Still present in historical commit `2f4ead78…`** | Stops future commits from carrying CSVs without rewriting history; collaborators must provision authorized CSVs locally; old commit still holds history |
| **Option 3 — Full History Purge + Fresh Repo History** | Rewrite history (e.g., `git filter-repo`) or re-initialize a fresh orphan branch excluding `csv_output/`, plus force-push (requires explicit high-risk authorization) | **Removed** (local disk copies preserved) | **Purged from reachable history** (note: GitHub caches/forks may persist until purged/recreated) | Strongest compliance posture if permission is denied; breaks existing commit hashes & requires all collaborators to re-clone |

**Current Status of B4:** **`PENDING_USER_DECISION`** *(no dataset deletion, untracking, or history rewrite executed)*.
