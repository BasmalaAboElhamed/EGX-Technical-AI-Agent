# Final Test Portability & Rollback Scope Report

**Generated (Africa/Cairo):** `2026-12-21T03:40:19.556443+02:00` | **Test Portability:** **`DOCUMENTATION_ONLY + PACKAGE_PORTABILITY_LIMITATION`** | **Rollback Scope:** **`DOCUMENTATION_ONLY + PACKAGE_PORTABILITY_LIMITATION`**

## 1. Hardcoded Test-Path Reconciliation (`5` vs. Prior AUD-04 `4`)
- **Why 4 vs. 5:** AUD-04 reused the pre-rev2 count of 4 files; test_v221_native_gemini_transport.py (added in rev2) introduced a 5th hardcoded workspace ROOT constant.
- **Hardcoded paths in runtime modules:** **`0`**
- **Actual hardcoded test files (`5`):**

| Test File | Lines | Sample Reference |
|---|---|---|
| `technical_agent_v221/tests/test_v221_grounding_remediation.py` | `L46` | `ROOT = Path(r"c:\Users\bisoi\Downloads\egx_live_api (4)\egx_live_api")` |
| `technical_agent_v221/tests/test_v221_native_gemini_transport.py` | `L59` | `ROOT = Path(r"c:\Users\bisoi\Downloads\egx_live_api (4)\egx_live_api")` |
| `technical_agent_v22/tests/test_v22_remediation.py` | `L26` | `ROOT = Path(r"c:\Users\bisoi\Downloads\egx_live_api (4)\egx_live_api")` |
| `technical_agent_v21/tests/test_v21_risk_and_integration.py` | `L46` | `r"C:\Users\bisoi\.gemini\antigravity\brain\c5eb4524-f3ec-4fd8-9a76-6dbe6b594f5e\scratch\egx_remediation_verify.sqlite3"` |
| `technical_agent_v2/tests/test_technical_agent_v2_e2e.py` | `L38` | `r"C:\Users\bisoi\.gemini\antigravity\brain\c5eb4524-f3ec-4fd8-9a76-6dbe6b594f5e\scratch\egx_remediation_verify.sqlite3"` |

### External Fixtures Required by Packaged Tests
| Test File | External References |
|---|---|
| `technical_agent_v221/tests/test_v221_grounding_remediation.py` | `phaseC_post_close, gate_3d3a_r1_` |
| `technical_agent_v221/tests/test_v221_native_gemini_transport.py` | `phaseC_post_close` |
| `technical_agent_v21/tests/test_v21_risk_and_integration.py` | `egx_remediat` |
| `technical_agent_v2/tests/test_technical_agent_v2_e2e.py` | `egx_remediat` |

- **Runs verbatim from a different machine/location?** **`False`** — All 5 test files reference absolute local Windows paths (workspace root or .gemini scratch dir) and external fixtures (ml_research/live_verification snapshots/fixtures, csv_output/ CSVs) not bundled inside final_technical_agent_v221_package/.
- **Documented command reproducibility:** Reproducible on the **current workspace** using `ml_research\venv_ml_research\Scripts\python.exe`. **NOT** yet portable verbatim to a blank machine without configuring external fixture paths.
- **Smallest future correction proposal (NOT applied; frozen tests preserved):** Introduce an optional env-var/conftest fixture resolver (EGX_TEST_WORKSPACE_ROOT / EGX_TEST_CSV_DIR / EGX_TEST_SNAPSHOT_DIR) defaulting to repo-relative Path(__file__).parents[N] when available, and skip external-snapshot tests cleanly with explicit reason when fixtures are absent. Not applied now because frozen tests remain untouched.

---

## 2. Explicit Rollback Dependency & Inference Scope (Isolated Package Subprocess Verification)
TechnicalAgentV221.analyze_snapshot(..., engine_mode='*_rollback') returns a metadata delegation dict rather than executing the target agent directly. In isolated package final_technical_agent_v221_package/, V2.2, V2.1, and V2.0 are fully bundled and verified for real initialization AND 1-symbol inference; archived V1 (technical_agent_pack/) is intentionally excluded and therefore UNSUPPORTED inside the isolated package (must be run from original workspace if ever needed).

| Rollback Mode | Hook Present? | Init in Isolated Pkg? | Actual 1-Sym Inference in Isolated Pkg? | Status in Isolated Pkg | Evidence |
|---|---|---|---|---|---|
| `v22_rollback` | `True` | `True` | `True` | **`SUPPORTED`** | `{"status": "PREDICTED", "pred": "DOWN", "p_up": 0.460847}` |
| `v21_rollback` | `True` | `True` | `True` | **`SUPPORTED`** | `{"status": "PREDICTED", "pred": "DOWN", "p_up": 0.460847}` |
| `v20_rollback` | `True` | `True` | `True` | **`SUPPORTED`** | `{"status": "PREDICTED", "pred": "DOWN", "p_up": 0.460847}` |
| `v1_rollback` | `True` | `False` | `False` | **`UNSUPPORTED`** | `"NOT_AVAILABLE_EXCLUDED:No module named 'technical_agent_pack'"` |

**Explicit Clarification:** Archived V1 (`technical_agent_pack/`) rollback is **`UNSUPPORTED`** inside `final_technical_agent_v221_package/` because `technical_agent_pack/` is intentionally excluded as an archived version. V2.2, V2.1, and V2.0 rollback initializations and 1-symbol inferences are **`SUPPORTED`** inside `final_technical_agent_v221_package/`.
