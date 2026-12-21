# Isolated Linux Verification Environment (`egx_agent_verify:r1b`)

Dedicated offline Linux Docker environment for **TechnicalAgentV221 Rev3** that supports native `google-genai==1.75.0`, `google-auth==2.63.7`, and `cryptography==51.0.1` without modifying Windows 11 Smart App Control or bare-metal Windows Python environments.

## Build
```powershell
docker build `
  -f ml_research/live_verification/agent_linux_verify/Dockerfile.agent-verify `
  -t egx_agent_verify:r1b `
  ml_research/live_verification/agent_linux_verify
```

## Offline Environment & Phase C Parity Check
```powershell
docker compose -f ml_research/live_verification/agent_linux_verify/docker-compose.agent-verify.yml `
  run --rm -T agent-verify python /opt/verify/verify_linux_env.py
```

## Targeted Offline Gemini & Smoke Tests
```powershell
docker compose -f ml_research/live_verification/agent_linux_verify/docker-compose.agent-verify.yml `
  run --rm -T agent-verify python -m pytest -o cache_dir=/tmp/pytest_cache -v `
  technical_agent_v221/tests/test_v221_native_gemini_transport.py `
  technical_agent_v21/tests/test_v21_risk_and_integration.py::test_gemini_http_options_enforces_30s_timeout_and_zero_retries `
  tests/test_catboost_lazy_import_remediation.py `
  tests/test_portable_v221_offline_smoke.py
```

## Cleanup / Rollback
```powershell
# Remove only container & network (preserves image):
docker compose -f ml_research/live_verification/agent_linux_verify/docker-compose.agent-verify.yml down

# Full rollback (also removes the isolated verification image):
docker image rm egx_agent_verify:r1b
```
