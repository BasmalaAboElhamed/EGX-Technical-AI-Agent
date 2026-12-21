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
| Existing tests fail on a fresh machine with hardcoded path errors | 5 frozen test files reference author's local paths/external snapshots | Known limitation (`Final_Test_Portability_And_Rollback_Scope_Report.md`). Use `examples/run_technical_agent_v221_example.py` for quick offline smoke check. |
| `PROVISIONAL_DEV_ONLY` / `production_decision_eligible=False` | Finality comes from `REPO_TEMPORAL_RULE`, not official exchange verification | Expected until `3D3A-REPO-FIN` & official finality/close/feed verification are completed. |
