# QUICKSTART — EGX Technical AI Agent (`v2.2.1-rev4_r2_r4_remediated`)

## 1. Prerequisites
- **Windows deterministic mode:** Python `3.10.11` (`ml_research\venv_ml_research`). Note: Windows 11 Smart App Control (`VerifiedAndReputablePolicyState = 1`) blocks unsigned `cryptography.hazmat.bindings._rust`, so native Gemini execution on bare-metal Windows is blocked.
- **Recommended Linux Docker mode (supports native Gemini & full 141-test suite):** Docker Desktop with verified images `egx_agent_verify:r1b` and `egx_agent_verify:r2` (`Python 3.10.22`, `libgomp1 14.2.0-19`, `google-genai==1.75.0`, `cryptography==51.0.1`, `lightgbm==4.7.0`, `scikit-learn==1.7.2`, `pydantic==2.14.4`, `langgraph==1.2.25`; `catboost` intentionally omitted).
- **Optional:** Google Gemini API key (only if enabling `use_llm=True` Gemini explanations; deterministic EN/AR explanations work offline with zero API keys).

## 2. Linux Docker Verification & Regression (Recommended)
```powershell
# Build base r1b -> layered r2 (if not already built locally)
docker build -f ml_research/live_verification/agent_linux_verify/Dockerfile.agent-verify -t egx_agent_verify:r1b ml_research/live_verification/agent_linux_verify
docker build -f ml_research/live_verification/agent_linux_verify/Dockerfile.agent-verify.r2 -t egx_agent_verify:r2 ml_research/live_verification/agent_linux_verify

# Offline environment, native import & Phase C parity check (network_mode: none)
docker compose -f ml_research/live_verification/agent_linux_verify/docker-compose.agent-verify.r2.yml run --rm -T agent-verify python /opt/verify/verify_linux_env_r2.py --expect-r3-calibration-semantics

# Full offline regression suite (141 tests, network_mode: none)
docker compose -f ml_research/live_verification/agent_linux_verify/docker-compose.agent-verify.r2.yml run --rm -T agent-verify python -m pytest -p no:cacheprovider -v technical_agent_v2/tests technical_agent_v21/tests technical_agent_v22/tests technical_agent_v221/tests tests/test_catboost_lazy_import_remediation.py tests/test_portable_v221_offline_smoke.py tests/test_r2_revision_aware_integrity.py tests/test_r2_fixture_portability.py tests/test_r3_metadata_and_contract.py
```

## 3. Native Gemini Smoke in Linux (Explicit Runtime Key Only)
Never mount `.env` into Docker. Forward `GEMINI_API_KEY` at runtime from your shell environment:
```powershell
docker compose -f ml_research/live_verification/agent_linux_verify/docker-compose.agent-gemini-smoke.yml run --rm -T gemini-smoke python /workspace/ml_research/live_verification/v221_fresh_2026-12-21/run_r4_linux_gemini_smoke.py
```

## 4. Fixture Provisioning & Environment Variables
- Portable resolver: `tests/fixture_paths.py` (`get_repo_root()`, `get_verify_sqlite_path()`).
- Optional override: `EGX_VERIFY_SQLITE_PATH=/path/to/egx_remediation_verify.sqlite3` (never substitute a production database).
- Historical CSV schema (`csv_output/<symbol>_history.csv`, 100 files attributed to Investing.com): `date,open,high,low,close,adjusted_close,change,volume`. Redistribution permission remains **`BLOCKED_PENDING_PROVIDER_PERMISSION`**.
- Thread caps: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`.

## 5. Python Entry Points (No Dedicated Inference REST Endpoint)
- `TechnicalAgentV221.analyze_snapshot(...)` — offline snapshot analysis.
- `TechnicalAgentV221.analyze_live_api(...)` — fetches from existing Live Data API REST endpoints (`/api/v1/status`, `/api/v1/ohlcv/daily`).
- Quick portable smoke: `python -m pytest tests/test_portable_v221_offline_smoke.py -v`.

## 6. Rollback
- Pre-remediation backups are stored under `ml_research/live_verification/backups/inference_v2_pre_lazy_catboost_20261221/` and `ml_research/live_verification/backups/r2_r4_pre_remediation_20261221/`.
- Original historical manifests remain untouched byte-for-byte.
