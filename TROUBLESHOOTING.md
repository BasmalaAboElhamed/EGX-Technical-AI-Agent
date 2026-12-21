# Troubleshooting Guide

| Symptom | Cause | Resolution |
|---|---|---|
| `ModuleNotFoundError: No module named 'preprocessing'` | `ml_research/src/` missing from repo/path | Ensure `ml_research/src/` is present (it is included in this repo) and run from repo root. |
| `MISSING_GEMINI_API_KEY` | `GEMINI_API_KEY` unset in environment/`.env` | Copy `.env.example` to `.env` and add your key, or run with `use_llm=False`. |
| `PROVIDER_ERROR:ClientError:400:INVALID_ARGUMENT` | Schema or request-payload mismatch with Gemini API | Verify `technical_agent_v221/llm/interpreter_v221.py` is `v2.2.1-rev3_gemini_schema_compatibility` (uses explicit `build_gemini_response_schema_v221()` without `additional_properties`/`default`). |
| `PROVIDER_RATE_LIMIT_429` / `LLM_CIRCUIT_OPEN_429` | Gemini quota/rate limit hit | Expected fail-closed behavior; deterministic fallback preserves numeric outputs. Target fewer symbols via `llm_target_symbols`. |
| `PROVIDER_OLLAMA_UNVERIFIED_OPTIONAL` | `llm_provider="ollama"` requested | Ollama is intentionally disabled as an unverified optional provider; use `"gemini"` or `"deterministic"`. |
| `EXCLUDED_SUSPECT_STALE_CLOSE` or `EXCLUDED_DATA_ERROR` | OHLC envelope violation or suspect stale close (e.g., `NAHO`) | Expected safety exclusion; excluded before cross-sectional feature aggregation. |
| `EXCLUDED_INSUFFICIENT_HISTORY` | Fewer than `min_rows` historical bars for symbol | Provide authorized historical CSVs via `csv_dir` with sufficient history. |
| `ImportError: DLL load failed while importing _rust` (Windows) | Windows 11 Smart App Control (`VerifiedAndReputablePolicyState = 1`) blocks unsigned `cryptography.hazmat.bindings._rust` imported by `google.genai` | Do **not** disable Smart App Control. Use deterministic mode (`use_llm=False`) on Windows or run native Gemini inside the verified Linux Docker container `egx_agent_verify:r2`. |
| `ImportError: DLL load failed while importing _catboost` (Windows) | Windows Smart App Control blocks unsigned `_catboost.pyd` | Mitigated for active serving (`E1b_optuna_t3_equal` uses only LightGBM members) via lazy import in `technical_agent_v2/tools/inference_v2.py`. Do not configure `"catboost"` in `active_serving_members` on blocked hosts. |
| `IntegrityVerificationError` in `test_31_frozen_manifest_intact` | Unauthorized edit, missing file, tampered backup, or minimal-container mount without `EGX_MINIMAL_CONTAINER_MOUNTS=1` | Check `authorized_revision_ledger.json` and `authorized_revision_ledger_secondary.json`. Run full `361/361` verification on the complete Windows workspace. |
| `SQLite fixture missing` in V2/V2.1 tests | Local-only fixture excluded from GitHub | Provision the fixture at `ml_research/live_verification/fixtures/egx_remediation_verify.sqlite3` or set `EGX_VERIFY_SQLITE_PATH` (never use a production DB). |
| `PROVISIONAL_DEV_ONLY` / `production_decision_eligible=False` | Finality comes from `REPO_TEMPORAL_RULE`, not official exchange verification | Expected until `3D3A-REPO-FIN` & official finality/close/feed verification are completed. |
