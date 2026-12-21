# Final Consolidated Model Comparison (Verified Existing Evidence — Zero Retraining)

- **Generated:** `2026-12-21 ~20:26 Africa/Cairo`
- **Model Selection Unchanged:** **`E1b_optuna_t3_equal` (`model_version="v2.0"`)**
- **Current Serving Agent Revision:** `v2.2.1-rev4_r2_r4_remediated` (implementation remediation ONLY — model weights, 71 features, ensemble weights `0.5/0.5`, and single Platt calibrator are **100% unchanged**)

---

## 1. Model Recipe vs. Agent Implementation Separation

| Layer | Identifier | Note |
|---|---|---|
| **Frozen Model Recipe** | `E1b_optuna_t3_equal` (`v2.0`) | 50/50 blend of binary LightGBM (`lightgbm_v2.txt`) + 3-class LightGBM (`lightgbm_t3_v2.txt`) conditional `P(UP \| non-flat)`, 71 Variant B features, single Platt calibrator (`calibrator_v2.json`) |
| **Agent Implementation** | `TechnicalAgentV221` (`v2.2.1-rev4_r2_r4_remediated`) | CatBoost lazy-import fix + R2 integrity/portability/Linux env + R3 provenance & `calibration_passes` execution semantics + R4 verification |
| **Research Challenger (NOT Promoted)** | Optimized V1 `E1_equal_pair` | Preserved for research comparison only |

---

## 2. Fair Matched-Cohort Development Metrics (`WF-1..WF-5`, `n = 78,721`, `1,082` days)

Source: [Final_Consolidated_Model_Comparison.md](../reports/Final_Consolidated_Model_Comparison.md) (exact-key aligned, `0` label mismatches, `trade_date < 2025-07-01` & `actual_target_date < 2025-07-01`).

| Model | `n` | Days | ROC-AUC | Within-Day AUC | Accuracy | Bal. Acc | MCC | LogLoss | Brier | ECE (10) | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrained Legacy V1 (raw) | `78,721` | `1,082` | `0.54068` | `0.53475` | `0.53227` | `0.52601` | `0.05499` | `0.69202` | `0.24926` | `0.02138` | `0.05951` |
| Retrained Legacy V1 (cal) | `78,721` | `1,082` | `0.54132` | `0.53475` | `0.52333` | `0.52521` | `0.05061` | `0.68991` | `0.24840` | `0.02483` | `0.05951` |
| Optimized V1 `E1_equal_pair` (raw) | `78,721` | `1,082` | `0.55250` | `0.53698` | **`0.53936`** | `0.53311` | `0.07000` | `0.68919` | `0.24798` | **`0.01272`** | `0.06740` |
| Optimized V1 `E1_equal_pair` (Platt) | `78,721` | `1,082` | `0.55062` | `0.53698` | `0.53253` | `0.53510` | `0.07074` | `0.68951` | `0.24818` | `0.02588` | `0.06740` |
| Selected V2.1/V2.2.1 `E1b_optuna_t3_equal` (raw) | `78,721` | `1,082` | `0.55328` | **`0.53934`** | `0.53857` | `0.53886` | `0.07767` | **`0.68854`** | **`0.24774`** | `0.02287` | **`0.07374`** |
| **Selected V2.1/V2.2.1 `E1b_optuna_t3_equal` (cal)** | `78,721` | `1,082` | **`0.55349`** | **`0.53934`** | `0.53892` | **`0.53911`** | **`0.07817`** | `0.68864` | `0.24779` | `0.02383` | **`0.07374`** |

> **Honest Interpretation:** The selected calibrated model (`E1b_optuna_t3_equal` cal) leads on ROC-AUC (`0.55349`), Within-Day AUC (`0.53934`), Balanced Accuracy (`0.53911`), MCC (`0.07817`), and Rank IC (`0.07374`), **NOT** every single metric: `Opt_V1_E1_raw` edges raw Accuracy (`0.53936` vs `0.53892`) and ECE (`0.01272` vs `0.02383`), and raw `E1b` edges LogLoss (`0.68854` vs `0.68864`) and Brier (`0.24774` vs `0.24779`).

---

## 3. Historical Quarantined Test Reference (Read-Only, `model_manifest.json`)

| Model | `n` | Accuracy | Bal. Acc | ROC-AUC | PR-AUC | LogLoss | Brier | ECE (10) | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selected `E1b_optuna_t3_equal` (`v2.0`)** | `30,583` | `0.53847` | `0.52839` | `0.54078` | `0.50812` | `0.68952` | `0.24819` | `0.00863` | `0.04202` |
| Retrained Legacy V1 | `30,686` | `0.52464` | `0.50716` | `0.52402` | `0.49710` | `0.69144` | `0.24915` | `0.00919` | `0.02755` |

*MCC was not recorded in `model_manifest.json` for the quarantined test block.* The quarantined test period was previously inspected read-only and was NOT reused for model selection, tuning, or calibration.

---

## 4. Statistical Comparison & Transaction-Cost Limitations
- **Block-5d Bootstrap (Stage 9B & 11):** `E1_raw_vs_V21_E1b_cal` `delta_auc = -0.00099`, `p_holm = 1.0000` (not statistically significant superiority). Open-to-open weekly net return difference `OptV1_Weekly_vs_V21_Weekly`: `+0.171 bps/day`, 95% CI `[-4.411, +4.997]`, `p_holm = 1.0000`.
- **Transaction-Cost Sensitivity (25 bps/side, Stage 11 Track B O2O):** Weekly net cumulative return `V21_E1b_cal = 0.9168` (`Sharpe 0.6584`, `Max DD -0.4163`, turnover `0.1643`), whereas daily rebalancing loses heavily (`-0.8376`, `Sharpe -1.2224`) due to turnover costs.
- **Key Limitations:** Modest daily predictive edge, conditional `P(UP | non-flat)` target semantics, fold-reset backtest accounting limitation, no guaranteed profitability, and `0 / 60+` official prospective sessions completed.
