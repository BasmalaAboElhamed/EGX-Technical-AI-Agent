# Final Consolidated Model Comparison (Read-Only Verified Evidence)

**Generated (Africa/Cairo):** `2026-12-21T03:40:19.556443+02:00` | **Classification:** **`DOCUMENTATION_ONLY`** | **Model Selection Unchanged:** **`E1b_optuna_t3_equal` (`model_version="v2.0"`)**

## 1. Evidence Separation
- **Development / Walk-Forward (`WF-1..WF-5`):** `5 folds WF-1..WF-5 (n=78,721 matched exact-key cohort, 1,082 days, trade_date < 2025-07-01 & actual_target_date < 2025-07-01)`
- **Historical Quarantine:** Previously inspected read-only in V2 Critical Acceptance Audit; NOT reopened or reused for model selection, tuning, or calibration.
- **Prospective Validation:** PENDING (0 official prospective sessions completed; Gate 4 deferred).

## 2. Native vs. Matched-Cohort Sample Counts
- Native counts: `opt_v1_E1_outer_valid_t1=81347`, `retrained_legacy_v1_test=84229`, `v21_E1b_optuna_t3_equal_test=81926`
- Exact-key aligned matched cohort (identical realized labels, 0 mismatches): **`n = 78721`** (`1,082` days)

## 3. Matched-Cohort Predictive & Calibration Metrics (Development Walk-Forward, `n = 78,721`)
| Model | `n` | Days | ROC-AUC | Within-Day AUC | Accuracy | Bal. Acc | MCC | LogLoss | Brier | ECE (10) | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrained Legacy V1 (raw) | `78721` | `1082` | `0.54068` | `0.53475` | `0.53227` | `0.52601` | `0.05499` | `0.69202` | `0.24926` | `0.02138` | `0.05951` |
| Retrained Legacy V1 (calibrated) | `78721` | `1082` | `0.54132` | `0.53475` | `0.52333` | `0.52521` | `0.05061` | `0.68991` | `0.24840` | `0.02483` | `0.05951` |
| Optimized V1 `E1_equal_pair` (raw) | `78721` | `1082` | `0.55250` | `0.53698` | `0.53936` | `0.53311` | `0.07000` | `0.68919` | `0.24798` | `0.01272` | `0.06740` |
| Optimized V1 `E1_equal_pair` (Platt) | `78721` | `1082` | `0.55062` | `0.53698` | `0.53253` | `0.53510` | `0.07074` | `0.68951` | `0.24818` | `0.02588` | `0.06740` |
| Selected V2.1/V2.2.1 `E1b_optuna_t3_equal` (raw) | `78721` | `1082` | `0.55328` | `0.53934` | `0.53857` | `0.53886` | `0.07767` | `0.68854` | `0.24774` | `0.02287` | `0.07374` |
| **Selected V2.1/V2.2.1 `E1b_optuna_t3_equal` (cal)** | `78721` | `1082` | `0.55349` | `0.53934` | `0.53892` | `0.53911` | `0.07817` | `0.68864` | `0.24779` | `0.02383` | `0.07374` |

*Selected `v21_E1b_cal` leads all matched models on ROC-AUC (`0.55349`), Within-Day AUC (`0.53934`), Balanced Accuracy (`0.53911`), MCC (`0.07817`), and LogLoss (`0.68864`). Note: raw `opt_v1_E1_raw` edges accuracy slightly (`0.53936` vs `0.53892`) — no claim of universal dominance on every single metric.*

## 4. Statistical Comparisons (`block_5d`, 1,000 Bootstrap Draws)
### Predictive Differences (Stage 9B, `stage9b_results.json`)
| Comparison | `delta_auc_obs` | `delta_within_date_auc` | `delta_logloss` |
|---|---:|---|---|
| `E1_platt_vs_E1_raw` | `-0.00220` | `0.00000` (p=`0.2727`) | `0.00030` (p_holm=`1.0000`) |
| `E1_raw_vs_stock_101_IC` | `0.00829` | `0.00261` (p=`0.0130`) | `-0.00200` (p_holm=`0.0060`) |
| `E1_raw_vs_Full_117_T1` | `0.00147` | `0.00381` (p=`0.0030`) | `-0.00048` (p_holm=`1.0000`) |
| `E1_raw_vs_V1_retrained_cal` | `0.01118` | `0.00223` (p=`0.3826`) | `-0.00071` (p_holm=`1.0000`) |
| `E1_raw_vs_V21_E1b_cal` | `-0.00099` | `-0.00236` (p=`0.2148`) | `0.00055` (p_holm=`1.0000`) |
| `E1_platt_vs_V21_E1b_cal` | `-0.00287` | `-0.00236` (p=`0.2148`) | `0.00087` (p_holm=`1.0000`) |

### Open-to-Open Financial Return Differences (Stage 11, 25 bps/side, `stage11_results.json`)
| Comparison | Mean Daily Diff (bps) | 95% CI (bps) | `p_raw` | `p_holm_family6` | Sharpe Diff |
|---|---:|---|---:|---:|---:|
| `OptV1_Weekly_vs_V21_Weekly` | `0.171` | `[-4.411, 4.997]` | `0.9381` | `1.0000` | `0.0203` |
| `OptV1_Hyst_vs_V21_Hyst` | `-4.469` | `[-10.771, 0.542]` | `0.0849` | `0.4735` | `-0.3508` |
| `OptV1_Weekly_vs_V1_Weekly` | `-0.324` | `[-5.452, 4.7]` | `0.8861` | `1.0000` | `-0.0027` |
| `OptV1_Weekly_vs_True_BH` | `-5.979` | `[-12.774, 0.863]` | `0.0969` | `0.4735` | `-0.7014` |
| `V21_Weekly_vs_True_BH` | `-6.150` | `[-13.219, 0.34]` | `0.0789` | `0.4735` | `-0.7217` |
| `OptV1_Weekly_vs_OptV1_Platt_Weekly` | `0.000` | `[0.0, 0.0]` | `1.0000` | `1.0000` | `0.0000` |

## 5. Transaction-Cost & Turnover Sensitivity (Stage 11 Common EGP Cohort, Track B O2O, 25 bps/side)
| Model | Weekly Net Cum | Weekly Sharpe | Weekly Max DD | Weekly Half-L1 Turnover | Daily Net Cum | Daily Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| `Opt_V1_E1_raw` | `0.9590` | `0.6786` | `-0.4346` | `0.1618` | `-0.9058` | `-1.6344` |
| `V21_E1b_cal` | `0.9168` | `0.6584` | `-0.4163` | `0.1643` | `-0.8376` | `-1.2224` |
| `V1_retrained_cal` | `0.9996` | `0.6814` | `-0.4572` | `0.1643` | `-0.8482` | `-1.2425` |

*Key limitation:* High-turnover daily rebalancing loses heavily net of 25 bps/side transaction costs despite strong zero-cost counterfactual returns; weekly rebalancing reduces turnover sharply. Backtesting retains documented fold-reset accounting and historical execution-cost limitations.

## 6. Confidence & Abstention Evidence (Source References)
- Stage 8 confidence buckets present: **`True`** | Abstention grid present: **`True`** (in `ml_research/v1_optimization/manifests/stage8_calibration_results.json`).
- Note: See Stage 9B and Stage 8 manifests for Opt_V1_E1 confidence/abstention grids (V2.1/V2.2.1 retains original confidence/abstention policy unchanged).
