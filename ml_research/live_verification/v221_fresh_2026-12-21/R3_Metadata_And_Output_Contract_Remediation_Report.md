# Stage R3 — Metadata & Output Contract Reconciliation Report

- **Generated:** `2026-12-21 ~19:41 Africa/Cairo` (`17:41 UTC`)
- **Base Published Git Commit:** `2f4ead7838937b6e48c194859fbf1ea9f3d2e7a2`
- **Status:** **`PASS` (R3 Gate Satisfied)** — proceeding to Stage R4.

---

## 1. Root-Cause Inventory (Before Production Edits)

| Metadata Field | Pre-R3 Snapshot Path | Pre-R3 Live Adapter Path | Exact Root Cause | Disposition |
|---|---|---|---|---|
| `price_provenance.raw_number_of_trades` (`227` diffs) | Present (e.g., `412`) | `None` | `app/api/routes_ohlcv.py` ALREADY returns `number_of_trades`, but `technical_agent_v2/adapters/live_client_v2.py` omitted it from `norm_bar`. | **FIXED** in `live_client_v2.py` (passthrough verbatim, preserving `0` and `None`). |
| `price_provenance.raw_source_timestamp` (`227` diffs) | Present (`2026-12-21T13:02:00Z`) | `None` | `app/api/routes_ohlcv.py` ALREADY returns `source_timestamp`, but `live_client_v2.py` omitted it from `norm_bar`. | **FIXED** in `live_client_v2.py` (passthrough verbatim, preserving timezone and `None`). |
| `feed_completeness.pagination_complete` (`235` diffs) | `None` | `True` | Legitimately path-specific: offline snapshot replay does not perform live HTTP pagination, while live adapter completes paginated HTTP fetch. `feed_complete` stays `None` on **BOTH** paths. | **DOCUMENTED** (intentional distinction; never treated as exchange completeness). |
| `calibration_passes` on `143` excluded outputs | `1` (misleading default) | `1` (misleading default) | `technical_agent_v22/schemas.py` defaulted `calibration_passes: int = 1` instead of `0`; `technical_agent_v22/graph.py:370` explicitly passes `p["calibration_passes"]` (`1`) for `PREDICTED` symbols only. | **FIXED** default to `0` (`1` = executed once on `PREDICTED`, `0` = not executed on excluded). |

---

## 2. Exact Minimal Production Changes (Ledgered & Backed Up)

1. `technical_agent_v2/adapters/live_client_v2.py` (`authorized_revision_ledger.json`):
   - Original SHA-256: `6952b2f5a7e08047ef10461171497bcf94123815e8cd8628fc88c2266f2155a1`
   - Revised SHA-256: `ac111e2e516389feff8b04d25055a7362978db0e86a8a85a9a2289c4595a108d`
   - Added `"number_of_trades": item.get("number_of_trades")` and `"source_timestamp": item.get("source_timestamp")` to `norm_bar`.
2. `technical_agent_v22/schemas.py` (`authorized_revision_ledger_secondary.json`):
   - Original SHA-256: `8a201fe9c6388c5edcfa8522267be8c3f011de4731b0a8502a68e853d51edf12`
   - Revised SHA-256: `f1e8e57d9c95a6a4bd78d0e84148d8db21ad9baf2c6f4ed61a9678aaa3be4a6e`
   - Changed `calibration_passes: int = 1` → `calibration_passes: int = 0` with comment documenting actual Platt execution count.

No FastAPI endpoint, collector, database, model artifact, feature, calibrator, risk formula, or finality rule was modified.

---

## 3. Six-Snapshot Archived & Fresh Verification (`r3_parity_results.json`)

> **Distinction:** All **six** snapshots (Dec 20 Phase A/B/C and Dec 21 Phase A/B/C) were **behaviorally verified** (output counts, safety exclusions, and `calibration_passes` semantics). **Numerical prediction parity** (`max_abs_diff = 0.0`) was applicable **only to the two Phase C snapshots** (`92` predicted symbols each); Phases A and B emitted `0` predictions by design (`N/A`).

| Snapshot | Outputs | Predicted | Excluded | `cal_passes` (Pred / Excl) | `max_abs_diff` vs Pre-R3 Ref |
|---|---:|---:|---:|---|---:|
| Dec 20 Phase A (active) | `232` | `0` | `232` | `{}` / `{0: 232}` | N/A |
| Dec 20 Phase B (closing buffer) | `233` | `0` | `233` | `{}` / `{0: 233}` | N/A |
| Dec 20 Phase C (post-close) | `233` | `92` | `141` | `{1: 92}` / `{0: 141}` | **`0.0` (`0` mismatches)** |
| Dec 21 Phase A (active) | `235` | `0` | `235` | `{}` / `{0: 235}` | N/A |
| Dec 21 Phase B (closing buffer) | `235` | `0` | `235` | `{}` / `{0: 235}` | N/A |
| Dec 21 Phase C (post-close) | `235` | `92` | `143` | `{1: 92}` / `{0: 143}` | **`0.0` (`0` mismatches)** |

---

## 4. Regression & Contract Tests (`tests/test_r3_metadata_and_contract.py`)
- Uses `httpx.MockTransport` (explicitly labeled as **mocked-HTTP adapter test**, not real external HTTP network).
- Verifies:
  1. `number_of_trades` (`412`, legitimate `0`, and `None`) and `source_timestamp` (`2026-12-21T13:02:00Z` and `None`) preserved verbatim.
  2. `0` differences in `price_provenance.raw_number_of_trades` and `price_provenance.raw_source_timestamp` across all `235` Dec 21 Phase C outputs between `analyze_snapshot` and `analyze_live_api`.
  3. `pagination_complete` is `None` (snapshot) vs `True` (live adapter); `feed_complete` is `None` on **both** paths.
  4. `calibration_passes == 1` on all `92` `PREDICTED` symbols and `0` on all `143` excluded symbols across every exclusion status.
  5. Exact numerical equality (`prob_up_calibrated`, `prob_down_calibrated`, `cross_sectional_rank`, `risk.total_score`), `PROVISIONAL_DEV_ONLY`, `production_decision_eligible=False`, nullability on excluded symbols, and complete IRA contract keys.

---

## 5. Remaining Limitations Preserved
- `3D3A-REPO-FIN` (repository temporal finality history limitation) remains open.
- Official exchange-verified finality, official `closePrice` semantics, independent exchange-feed completeness (`feed_complete=None`), and official EGX holiday calendar remain unverified.
