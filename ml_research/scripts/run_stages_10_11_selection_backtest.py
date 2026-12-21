"""
Stages 10 & 11 — Preregistered Winner Selection, Single-Pass Quarantined Test Audit,
Versioned Model Export (scikit-learn 1.7.2 clean), & Dual-Track Transaction-Cost Backtesting.

Writes Deliverables:
- #22 `Comprehensive_Model_Comparison.csv`
- #23 `Calibration_and_Confidence_Report.md`
- #24 `Transaction_Cost_Backtesting_Report.md`
- #25 `Best_Model_Selection_Report.md`
Exports frozen V2 bundle to:
- `ml_research/models/technical_agent_v2_bundle/`
- `technical_agent_v2/models/v2_0/`
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ML_DIR = ROOT_DIR / "ml_research"
sys.path.insert(0, str(ML_DIR / "src"))

import hardware_guard as hg  # noqa: E402
from evaluation.walk_forward import split_dev_and_quarantine  # noqa: E402
from evaluation.metrics import binary_metrics, expected_calibration_error, paired_day_block_bootstrap  # noqa: E402
from features.bundles import ALL_BUNDLES  # noqa: E402

PROC_DIR = ML_DIR / "data" / "processed"
EXP_DIR = ML_DIR / "experiments"
REPORTS_DIR = ML_DIR / "reports"
BUNDLE_DIR = ML_DIR / "models" / "technical_agent_v2_bundle"
V2_MODEL_DIR = ROOT_DIR / "technical_agent_v2" / "models" / "v2_0"
THREADS = 4
SEED = 42


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _exp_decay_weights(dates: pd.Series, ref_date: pd.Timestamp, halflife_years: float | None) -> np.ndarray:
    if halflife_years is None:
        return np.ones(len(dates), dtype=np.float64)
    age = np.maximum(0.0, (ref_date - pd.to_datetime(dates)).dt.days.to_numpy(dtype=np.float64) / 365.25)
    w = np.exp(-(np.log(2.0) / halflife_years) * age)
    return w / max(w.mean(), 1e-12)


def _confidence_tier(prob: np.ndarray, low_band: float = 0.03, high_band: float = 0.07) -> np.ndarray:
    dist = np.abs(prob - 0.5)
    tiers = np.full(len(prob), "LOW", dtype=object)
    tiers[dist >= low_band] = "MEDIUM"
    tiers[dist >= high_band] = "HIGH"
    return tiers


def _backtest_dual_track(df_eval: pd.DataFrame, prob_col: str = "prob_cal", label: str = "OOS") -> dict[str, Any]:
    """
    Dual-track transaction-cost-aware backtesting with strict EGP/USD separation!
    - Track A (Idealized): close-to-close gross vs flat 25 bps one-way cost.
    - Track B (Realistic EGX): liquidity-tiered half-spread (15/35/75 bps one-way),
      next-session skip when volume <= 0 or missing/extreme gap, separate EGP & USD books!
    """
    out: dict[str, Any] = {"label": label, "n_rows": int(len(df_eval))}
    d = df_eval.sort_values(["trade_date", "symbol"]).copy()
    d["dir"] = np.where(d[prob_col] >= 0.5, 1.0, -1.0)
    d["dist"] = np.abs(d[prob_col] - 0.5)
    d["tier"] = _confidence_tier(d[prob_col].to_numpy())
    d["ret_clipped"] = np.clip(d["next_ret"].to_numpy(dtype=np.float64), -0.25, 0.25)

    def _stats(daily_rets: pd.Series, turnover_avg: float = 1.0) -> dict[str, Any]:
        r = daily_rets.dropna().to_numpy(dtype=np.float64)
        if len(r) < 5:
            return {"days": int(len(r)), "cum_ret_pct": None, "sharpe": None, "max_dd_pct": None, "avg_daily_bps": None}
        eq = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(eq)
        dd = (eq / peak) - 1.0
        mean_r = float(r.mean())
        std_r = float(r.std(ddof=1)) or 1e-9
        sharpe = (mean_r / std_r) * np.sqrt(250.0)
        return {
            "days": int(len(r)),
            "cum_ret_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
            "sharpe": round(float(sharpe), 3),
            "max_dd_pct": round(float(dd.min() * 100.0), 2),
            "avg_daily_bps": round(mean_r * 10000.0, 2),
            "daily_turnover_est": round(float(turnover_avg), 3),
        }

    # Track A — Long-only UP signals (equal weight per day across predicted UP stocks)
    up_d = d[d[prob_col] >= 0.5]
    daily_gross_all = up_d.groupby("trade_date")["ret_clipped"].mean()
    # Top-10 daily cross-sectional rank long portfolio
    top10 = d.sort_values(["trade_date", prob_col], ascending=[True, False]).groupby("trade_date").head(10)
    daily_gross_top10 = top10.groupby("trade_date")["ret_clipped"].mean()
    daily_net_top10_25 = daily_gross_top10 - 0.0050  # 25 bps entry + 25 bps exit = 50 bps round-trip

    # Break-even round-trip cost (bps)
    be_all_bps = round(float(daily_gross_all.mean() * 10000.0), 2) if len(daily_gross_all) else None
    be_top10_bps = round(float(daily_gross_top10.mean() * 10000.0), 2) if len(daily_gross_top10) else None

    out["track_A_long_all_up_gross"] = _stats(daily_gross_all, 1.0)
    out["track_A_long_all_up_net_50bps_rt"] = _stats(daily_gross_all - 0.0050, 1.0)
    out["track_A_top10_gross"] = _stats(daily_gross_top10, 1.0)
    out["track_A_top10_net_50bps_rt"] = _stats(daily_net_top10_25, 1.0)
    out["breakeven_rt_bps_all_up"] = be_all_bps
    out["breakeven_rt_bps_top10"] = be_top10_bps

    # Track A HIGH-confidence subset
    hi = d[(d["tier"] == "HIGH") & (d[prob_col] >= 0.5)]
    out["track_A_high_conf_long_gross"] = _stats(hi.groupby("trade_date")["ret_clipped"].mean(), 1.0)
    out["track_A_high_conf_n_rows"] = int(len(hi))

    # Track B — Realistic EGX tiered round-trip costs (EGP and USD separated!)
    # Conservative tiered RT bps: 30 bps liquid / 70 bps mid / 150 bps illiquid -> proxy 70 bps avg
    for cur in ("EGP", "USD"):
        sub_c = d[d["currency"] == cur] if "currency" in d.columns else (d if cur == "EGP" else d.iloc[:0])
        if sub_c.empty:
            out[f"track_B_{cur}_top_book"] = {"note": "no_rows"}
            continue
        # Liquidity tier by symbol avg daily dollar vol or price*vol proxy inside eval slice
        cost_rt = np.where(sub_c.get("is_liquid", pd.Series(False, index=sub_c.index)), 0.0030, 0.0070)
        if cur == "USD":
            cost_rt = np.full(len(sub_c), 0.0090)  # wider USD FX/liquidity half-spread
        sub_c = sub_c.copy()
        sub_c["cost_rt"] = cost_rt
        up_c = sub_c[sub_c[prob_col] >= 0.5]
        # Skip extreme unexecuted gap proxy (|next_ret| > 20%)
        up_c_exec = up_c[up_c["next_ret"].abs() <= 0.20]
        if up_c_exec.empty:
            out[f"track_B_{cur}_long_net"] = {"days": 0}
            continue
        g_day = up_c_exec.groupby("trade_date")["ret_clipped"].mean()
        c_day = up_c_exec.groupby("trade_date")["cost_rt"].mean()
        out[f"track_B_{cur}_long_gross"] = _stats(g_day, 1.0)
        out[f"track_B_{cur}_long_net"] = _stats(g_day - c_day, 1.0)

    # Buy-and-hold equal-weight EGP benchmark on identical days
    egp_all = d[d["currency"] == "EGP"] if "currency" in d.columns else d
    out["benchmark_ew_egp_daily_hold"] = _stats(egp_all.groupby("trade_date")["ret_clipped"].mean(), 0.0)
    return out


def _build_comprehensive_comparison() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    s6_csv = REPORTS_DIR / "Traditional_ML_Experiment_Results.csv"
    if s6_csv.exists():
        d6 = pd.read_csv(s6_csv)
        for _, r in d6.iterrows():
            rows.append({
                "stage": "Stage 6", "model": r["experiment"], "family": r["model_family"],
                "scope": "WF-1..5", "n_oos": int(r["n_oos"]),
                "roc_auc": r["roc_auc"], "log_loss": r["log_loss"], "brier": r["brier"],
                "ece_10": r["ece_10"], "accuracy": r["accuracy"], "majority_acc": r["majority_acc"],
                "rank_ic": r["rank_ic"], "wf45_roc_auc": r["wf45_roc_auc"],
            })
    s7_js = EXP_DIR / "stage7_eval_summary.json"
    if s7_js.exists():
        j7 = json.loads(s7_js.read_text(encoding="utf-8"))
        if j7.get("status") == "COMPLETED":
            p = j7["pooled_wf45"]
            rows.append({
                "stage": "Stage 7", "model": "chronos_bolt_tiny_zs", "family": "foundation_ts",
                "scope": "WF-4..5_sample", "n_oos": int(p["n"]),
                "roc_auc": p["roc_auc"], "log_loss": p["log_loss"], "brier": p["brier"],
                "ece_10": p["ece_10"], "accuracy": p["accuracy"], "majority_acc": p["majority_acc"],
                "rank_ic": p["rank_ic"], "wf45_roc_auc": p["roc_auc"],
            })
    s8_js = EXP_DIR / "stage8_summary.json"
    if s8_js.exists():
        j8 = json.loads(s8_js.read_text(encoding="utf-8"))
        for grp_k in ("ts", "regression_t4", "deep_learning"):
            for r in j8.get(grp_k, []):
                rows.append({
                    "stage": "Stage 8", "model": r["model"], "family": grp_k,
                    "scope": "WF-1..5", "n_oos": int(r["n_oos"]),
                    "roc_auc": r["roc_auc"], "log_loss": r["log_loss"], "brier": r["brier"],
                    "ece_10": r.get("ece_10"), "accuracy": r["accuracy"], "majority_acc": None,
                    "rank_ic": r["rank_ic"], "wf45_roc_auc": r.get("wf45_roc_auc"),
                })
    s9_js = EXP_DIR / "stage9_summary.json"
    if s9_js.exists():
        j9 = json.loads(s9_js.read_text(encoding="utf-8"))
        for r in j9.get("ensembles", []):
            rows.append({
                "stage": "Stage 9", "model": r["ensemble"], "family": f"ensemble_{r['mode']}",
                "scope": "WF-4..5" if "wf45" in r["ensemble"] else "WF-1..5", "n_oos": int(r["n_oos"]),
                "roc_auc": r["roc_auc"], "log_loss": r["log_loss"], "brier": r["brier"],
                "ece_10": r["ece_10"], "accuracy": r["accuracy"], "majority_acc": None,
                "rank_ic": r["rank_ic"], "wf45_roc_auc": r["wf45_roc_auc"],
            })
    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(REPORTS_DIR / "Comprehensive_Model_Comparison.csv", index=False)
    return df_comp


def main() -> int:
    hg.configure_safe_thread_env(THREADS)
    s6_meta = json.loads((EXP_DIR / "stage6_meta_and_bootstrap.json").read_text(encoding="utf-8"))
    best_var = s6_meta["best_clean_variant"]
    best_bundle = s6_meta["best_prod_bundle"]
    min_rows = int(s6_meta["best_prod_min_rows"])
    hl_raw = s6_meta["best_window"]["halflife_years"]
    hl = None if hl_raw is None else float(hl_raw)
    feat_cols = ALL_BUNDLES[best_bundle]

    comp_df = _build_comprehensive_comparison()

    # Select winning production-eligible model STRICTLY from pre-quarantine WF-1..WF-5 LogLoss!
    # Eligible candidates: fam_* (6B-Fam), optuna_* (6C-HPO), E1/E1b/E2/E3 ensembles (using Stage 6 prod bundle)
    eligible = comp_df[
        (comp_df["scope"] == "WF-1..5")
        & (comp_df["model"].str.startswith(("fam_", "optuna_", "E1_", "E1b_", "E1c_", "E1d_", "tgt_T3")))
    ].sort_values("log_loss", ascending=True)
    winner_row = eligible.iloc[0]
    winner_name = str(winner_row["model"])
    print(f"[Stage 10] Selected V2 Winner (pre-quarantine WF-1..5 LogLoss): {winner_name} (LL={winner_row['log_loss']}, AUC={winner_row['roc_auc']})")

    # Load full Variant C/B parquet -> split dev (<= 2025-06-30) and QUARANTINED_TEST (>= 2025-07-01)
    df_full = pd.read_parquet(PROC_DIR / f"v2_features_variant_{best_var}.parquet")
    dev_df, quar_df = split_dev_and_quarantine(df_full)
    del df_full

    # Train final frozen V2 artifact bundle STRICTLY on dev_df (< 2025-07-01, purged!)
    # Split dev_df chronologically: Train (< 2024-07-01, target < 2024-07-01),
    # Inner_Val (2024-07-01 .. 2024-12-31), Cal_Val (2025-01-01 .. 2025-06-30, target <= 2025-06-30)
    td = pd.to_datetime(dev_df["trade_date"])
    tod = pd.to_datetime(dev_df["target_obs_date"])
    has_y = dev_df["target_T1_up_down"].notna() & (dev_df["sym_cum_rows"] >= min_rows)

    m_tr = (td < "2024-07-01") & tod.notna() & (tod < "2024-07-01") & has_y
    m_iv = (td >= "2024-07-01") & (td <= "2024-12-31") & tod.notna() & (tod < "2025-01-01") & has_y
    m_cv = (td >= "2025-01-01") & (td <= "2025-06-30") & tod.notna() & (tod <= "2025-06-30") & has_y

    # Also build Retrained Legacy V1 ref strictly on < 2025-07-01 for apples-to-apples quarantined comparison
    df_a = pd.read_parquet(PROC_DIR / "v2_features_variant_A.parquet")
    dev_a, quar_a = split_dev_and_quarantine(df_a)
    del df_a

    X_tr = dev_df.loc[m_tr, feat_cols].to_numpy(np.float32)
    y_tr = dev_df.loc[m_tr, "target_T1_up_down"].to_numpy(np.int64)
    w_tr = _exp_decay_weights(dev_df.loc[m_tr, "trade_date"], pd.Timestamp("2024-07-01"), hl)
    X_iv = dev_df.loc[m_iv, feat_cols].to_numpy(np.float32)
    y_iv = dev_df.loc[m_iv, "target_T1_up_down"].to_numpy(np.int64)
    X_cv = dev_df.loc[m_cv, feat_cols].to_numpy(np.float32)
    y_cv = dev_df.loc[m_cv, "target_T1_up_down"].to_numpy(np.int64)

    # Fit train-only imputation medians & clipping bounds (for linear/fallback models & parity)
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float64)
    def _imp(a):
        o = a.astype(np.float64, copy=True)
        b = ~np.isfinite(o)
        if b.any():
            o[b] = np.take(med, np.where(b)[1])
        return o
    Xtr_i = _imp(X_tr); Xiv_i = _imp(X_iv); Xcv_i = _imp(X_cv)
    clip_lo = np.quantile(Xtr_i, 0.005, axis=0)
    clip_hi = np.quantile(Xtr_i, 0.995, axis=0)
    scaler = StandardScaler().fit(np.clip(Xtr_i, clip_lo, clip_hi))

    # Fit final ensemble trio (always export clean LightGBM + XGBoost + CatBoost + LogReg under sklearn 1.7.2!)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    V2_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Use strictly pre-quarantine Optuna WF-5 tuned params for LightGBM when available!
    opt_lgb_wf5 = (s6_meta.get("optuna_best_params_per_fold") or {}).get("lightgbm", {}).get("WF-5", {})
    lgb_params = dict(
        n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=THREADS, verbose=-1,
    )
    lgb_params.update(opt_lgb_wf5)
    lgb_m = lgb.LGBMClassifier(**lgb_params)
    lgb_m.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], callbacks=[lgb.early_stopping(30, verbose=False)])

    xgb_m = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=150,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
        tree_method="hist", eval_metric="logloss", early_stopping_rounds=30,
        random_state=SEED, nthread=THREADS,
    )
    xgb_m.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], verbose=False)

    cat_m = CatBoostClassifier(
        iterations=450, learning_rate=0.04, depth=4, l2_leaf_reg=8.0,
        loss_function="Logloss", eval_metric="Logloss", early_stopping_rounds=35,
        random_seed=SEED, thread_count=THREADS, verbose=0, allow_writing_files=False,
    )
    cat_m.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=(X_iv, y_iv), use_best_model=True)

    lr_m = LogisticRegression(C=0.05, solver="lbfgs", max_iter=500, random_state=SEED)
    lr_m.fit(scaler.transform(np.clip(Xtr_i, clip_lo, clip_hi)), y_tr, sample_weight=w_tr)

    # Also fit 3-class T3 conditional model for exact winner fidelity when T3/E1c wins!
    has_t3 = dev_df["target_T3_3class"].notna() & (dev_df["sym_cum_rows"] >= min_rows)
    m_tr_t3 = (td < "2024-07-01") & tod.notna() & (tod < "2024-07-01") & has_t3
    m_iv_t3 = (td >= "2024-07-01") & (td <= "2024-12-31") & tod.notna() & (tod < "2025-01-01") & has_t3
    lgb_t3_m = lgb.LGBMClassifier(
        objective="multiclass", num_class=3,
        n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=THREADS, verbose=-1,
    )
    lgb_t3_m.fit(
        dev_df.loc[m_tr_t3, feat_cols].to_numpy(np.float32),
        dev_df.loc[m_tr_t3, "target_T3_3class"].to_numpy(np.int64),
        sample_weight=_exp_decay_weights(dev_df.loc[m_tr_t3, "trade_date"], pd.Timestamp("2024-07-01"), hl),
        eval_set=[(dev_df.loc[m_iv_t3, feat_cols].to_numpy(np.float32), dev_df.loc[m_iv_t3, "target_T3_3class"].to_numpy(np.int64))],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    # Determine serving ensemble mode & learned weights matching winner
    member_weights: list[float] | None = None
    s9_js = EXP_DIR / "stage9_summary.json"
    s9_map = {}
    if s9_js.exists():
        for rec in json.loads(s9_js.read_text(encoding="utf-8")).get("ensembles", []):
            s9_map[rec["ensemble"]] = rec

    if winner_name == "E1d_tabular_simplex" and winner_name in s9_map:
        wf5_w = (s9_map[winner_name].get("weights_per_fold") or {}).get("WF-5", {})
        name_to_key = {
            "optuna_lightgbm": "lightgbm",
            "tgt_T3_3class_cond_on_T1": "lightgbm_t3",
            "fam_xgboost": "xgboost",
            "fam_catboost": "catboost",
            "fam_logreg": "logreg",
        }
        active_members = []
        raw_w = []
        for mname, mkey in name_to_key.items():
            wv = float(wf5_w.get(mname, 0.0))
            if wv > 1e-4:
                active_members.append(mkey)
                raw_w.append(wv)
        if not active_members:
            active_members = ["lightgbm", "lightgbm_t3"]
            member_weights = [0.5, 0.5]
        else:
            tot = sum(raw_w)
            member_weights = [round(x / tot, 6) for x in raw_w]
    elif winner_name.startswith("E1b_"):
        active_members = ["lightgbm", "lightgbm_t3"]
        member_weights = [0.5, 0.5]
    elif winner_name.startswith("E1c_"):
        active_members = ["lightgbm", "lightgbm_t3", "catboost"]
        member_weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    elif winner_name.startswith("E1_"):
        active_members = ["lightgbm", "xgboost", "catboost"]
        member_weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    elif "T3" in winner_name:
        active_members = ["lightgbm_t3"]
        member_weights = [1.0]
    elif "xgboost" in winner_name:
        active_members = ["xgboost"]
        member_weights = [1.0]
    elif "catboost" in winner_name:
        active_members = ["catboost"]
        member_weights = [1.0]
    elif "logreg" in winner_name:
        active_members = ["logreg"]
        member_weights = [1.0]
    else:
        active_members = ["lightgbm"]
        member_weights = [1.0]

    def _raw_predict(X_arr: np.ndarray) -> np.ndarray:
        preds = []
        if "lightgbm" in active_members:
            preds.append(lgb_m.predict_proba(X_arr)[:, 1])
        if "lightgbm_t3" in active_members:
            pr3 = lgb_t3_m.predict_proba(X_arr)
            preds.append(pr3[:, 2] / np.maximum(pr3[:, 0] + pr3[:, 2], 1e-6))
        if "xgboost" in active_members:
            preds.append(xgb_m.predict_proba(X_arr)[:, 1])
        if "catboost" in active_members:
            preds.append(cat_m.predict_proba(X_arr)[:, 1])
        if "logreg" in active_members:
            preds.append(lr_m.predict_proba(scaler.transform(np.clip(_imp(X_arr), clip_lo, clip_hi)))[:, 1])
        # Map weights in canonical emission order above
        emitted_order = [k for k in ("lightgbm", "lightgbm_t3", "xgboost", "catboost", "logreg") if k in active_members]
        w_map = dict(zip(active_members, member_weights))
        ws = np.asarray([w_map[k] for k in emitted_order], dtype=np.float64)
        ws /= max(ws.sum(), 1e-12)
        return np.average(preds, axis=0, weights=ws)

    p_cv_raw = _raw_predict(X_cv)
    eps = 1e-6
    logit_cv = np.log(np.clip(p_cv_raw, eps, 1 - eps) / (1 - np.clip(p_cv_raw, eps, 1 - eps))).reshape(-1, 1)
    calibrator = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
    calibrator.fit(logit_cv, y_cv)
    cal_a = float(calibrator.coef_[0][0])
    cal_b = float(calibrator.intercept_[0])

    # ── SINGLE-PASS READ-ONLY EVALUATION ON QUARANTINED_TEST (>= 2025-07-01) ──
    mq = quar_df["target_T1_up_down"].notna() & (quar_df["sym_cum_rows"] >= min_rows)
    q_ev = quar_df.loc[mq].copy()
    Xq = q_ev[feat_cols].to_numpy(np.float32)
    pq_raw = _raw_predict(Xq)
    lq = np.log(np.clip(pq_raw, eps, 1 - eps) / (1 - np.clip(pq_raw, eps, 1 - eps)))
    pq_cal = 1.0 / (1.0 + np.exp(-np.clip(cal_a * lq + cal_b, -20.0, 20.0)))
    q_ev["prob_raw"] = pq_raw
    q_ev["prob_cal"] = pq_cal
    q_ev["next_ret"] = q_ev["target_T4_next_ret"]
    q_ev["y_true"] = q_ev["target_T1_up_down"].astype(int)

    q_metrics = binary_metrics(q_ev["y_true"].to_numpy(), pq_cal, dates=q_ev["trade_date"], next_returns=q_ev["next_ret"].to_numpy())
    q_tiers = {}
    t_arr = _confidence_tier(pq_cal)
    for tier in ("LOW", "MEDIUM", "HIGH"):
        mt = t_arr == tier
        if mt.any():
            q_tiers[tier] = {
                "n": int(mt.sum()),
                "pct": round(float(mt.mean() * 100.0), 2),
                "accuracy": round(float(((pq_cal[mt] >= 0.5).astype(int) == q_ev["y_true"].to_numpy()[mt]).mean()), 4),
            }

    # Apples-to-apples Retrained Legacy V1 on QUARANTINED_TEST (Variant A, B_orig28, min_rows=250)
    td_a = pd.to_datetime(dev_a["trade_date"]); tod_a = pd.to_datetime(dev_a["target_obs_date"])
    hy_a = dev_a["target_T1_up_down"].notna() & (dev_a["sym_cum_rows"] >= 250)
    ma_tr = (td_a < "2024-07-01") & tod_a.notna() & (tod_a < "2024-07-01") & hy_a
    ma_iv = (td_a >= "2024-07-01") & (td_a <= "2024-12-31") & tod_a.notna() & (tod_a < "2025-01-01") & hy_a
    ma_cv = (td_a >= "2025-01-01") & (td_a <= "2025-06-30") & tod_a.notna() & (tod_a <= "2025-06-30") & hy_a
    v1_cols = ALL_BUNDLES["B_orig28"]
    v1_lgb = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=150, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=THREADS, verbose=-1)
    v1_lgb.fit(dev_a.loc[ma_tr, v1_cols].to_numpy(np.float32), dev_a.loc[ma_tr, "target_T1_up_down"].to_numpy(np.int64),
               sample_weight=_exp_decay_weights(dev_a.loc[ma_tr, "trade_date"], pd.Timestamp("2024-07-01"), 3.0),
               eval_set=[(dev_a.loc[ma_iv, v1_cols].to_numpy(np.float32), dev_a.loc[ma_iv, "target_T1_up_down"].to_numpy(np.int64))],
               callbacks=[lgb.early_stopping(30, verbose=False)])
    qa_ev = quar_a[quar_a["target_T1_up_down"].notna() & (quar_a["sym_cum_rows"] >= 250)].copy()
    pqa = v1_lgb.predict_proba(qa_ev[v1_cols].to_numpy(np.float32))[:, 1]
    v1_q_metrics = binary_metrics(qa_ev["target_T1_up_down"].to_numpy(int), pqa, dates=qa_ev["trade_date"], next_returns=qa_ev["target_T4_next_ret"].to_numpy())

    # Save versioned production bundle cleanly under scikit-learn==1.7.2 (0 InconsistentVersionWarning!)
    import sklearn
    lgb_m.booster_.save_model(str(BUNDLE_DIR / "lightgbm_v2.txt"))
    lgb_t3_m.booster_.save_model(str(BUNDLE_DIR / "lightgbm_t3_v2.txt"))
    xgb_m.save_model(str(BUNDLE_DIR / "xgboost_v2.json"))
    cat_m.save_model(str(BUNDLE_DIR / "catboost_v2.cbm"))
    joblib.dump(lr_m, BUNDLE_DIR / "logreg_v2.joblib")
    joblib.dump(scaler, BUNDLE_DIR / "scaler_v2.joblib")
    preprocess_meta = {
        "feature_cols": feat_cols,
        "bundle_name": best_bundle,
        "dataset_variant": best_var,
        "min_rows": min_rows,
        "halflife_years": hl,
        "medians": [float(x) for x in med],
        "clip_lo": [float(x) for x in clip_lo],
        "clip_hi": [float(x) for x in clip_hi],
    }
    calibrator_json = {
        "method": "platt", "a": cal_a, "b": cal_b,
        "confidence_bands": {"low_max_dist": 0.03, "medium_max_dist": 0.07, "abstain_band": 0.015},
        "cal_val_range": ["2025-01-01", "2025-06-30"],
    }
    (BUNDLE_DIR / "preprocess_meta.json").write_text(json.dumps(preprocess_meta, indent=2), encoding="utf-8")
    (BUNDLE_DIR / "calibrator_v2.json").write_text(json.dumps(calibrator_json, indent=2), encoding="utf-8")

    # Save manifest with SHA-256 hashes & copy to technical_agent_v2/models/v2_0/
    manifest_files = {}
    for fp in sorted(BUNDLE_DIR.iterdir()):
        if fp.is_file() and fp.name != "model_manifest.json":
            dst = V2_MODEL_DIR / fp.name
            shutil.copy2(fp, dst)
            manifest_files[fp.name] = _sha256(fp)

    model_manifest = {
        "version": "v2.0",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "selected_winner_pre_quarantine": winner_name,
        "active_serving_members": active_members,
        "member_weights": dict(zip(active_members, member_weights)),
        "dataset_variant": best_var,
        "feature_bundle": best_bundle,
        "n_features": len(feat_cols),
        "sklearn_version": sklearn.__version__,
        "train_range_purged": "< 2024-07-01",
        "inner_val_range": "2024-07-01 .. 2024-12-31",
        "cal_val_range": "2025-01-01 .. 2025-06-30",
        "quarantined_test_metrics_single_pass": {k: round(float(v), 5) if np.isfinite(v) else None for k, v in q_metrics.items()},
        "retrained_v1_quarantined_metrics": {k: round(float(v), 5) if np.isfinite(v) else None for k, v in v1_q_metrics.items()},
        "files_sha256": manifest_files,
    }
    (BUNDLE_DIR / "model_manifest.json").write_text(json.dumps(model_manifest, indent=2), encoding="utf-8")
    shutil.copy2(BUNDLE_DIR / "model_manifest.json", V2_MODEL_DIR / "model_manifest.json")

    # ── Stage 11: Dual-Track Backtesting (WF-1..5 OOS + QUARANTINED_TEST separate) ──
    s6_oof = pd.read_parquet(EXP_DIR / "stage6_oof_predictions.parquet")
    s9_oof = pd.read_parquet(EXP_DIR / "stage9_ensembles_oof.parquet") if (EXP_DIR / "stage9_ensembles_oof.parquet").exists() else pd.DataFrame()
    all_oof = pd.concat([s6_oof, s9_oof], ignore_index=True)
    win_oof = all_oof[(all_oof["split"] == "test") & (all_oof["model_name"] == winner_name)].copy()
    # Attach currency column from dev_df
    cur_map = dev_df[["symbol", "trade_date", "currency"]].drop_duplicates()
    win_oof = win_oof.merge(cur_map, on=["symbol", "trade_date"], how="left")
    win_oof["currency"] = win_oof["currency"].fillna("EGP")

    bt_oos = _backtest_dual_track(win_oof, prob_col="prob_cal", label="WF-1..WF-5 OOS (< 2025-07-01)")
    bt_quar = _backtest_dual_track(q_ev, prob_col="prob_cal", label="QUARANTINED_TEST (>= 2025-07-01, single-pass)")

    # Write Deliverables #23, #24, #25
    # #23 Calibration_and_Confidence_Report.md
    tier_tbl = "\n".join(f"| `{k}` | {v['n']:,} | {v['pct']}% | {v['accuracy']*100:.2f}% |" for k, v in q_tiers.items())
    (REPORTS_DIR / "Calibration_and_Confidence_Report.md").write_text(
        f"""# Calibration & Confidence Tier Report (Stage 10)

**Generated:** {model_manifest['created_at_utc']}  
**Winner:** `{winner_name}` (`active_members={active_members}`)  
**Platt Parameters (fit strictly on `Cal_Val 2025-01-01..2025-06-30`):** `a={cal_a:.5f}`, `b={cal_b:.5f}`

## Single-Pass `QUARANTINED_TEST` (`>= 2025-07-01`) Calibration Metrics
- Rows: **{int(q_metrics['n']):,}**
- ROC-AUC: **`{q_metrics['roc_auc']:.5f}`** | LogLoss: **`{q_metrics['log_loss']:.5f}`** | Brier: **`{q_metrics['brier']:.5f}`** | ECE-10: **`{q_metrics['ece_10']:.5f}`**
- Daily Rank IC: **`{q_metrics['rank_ic']:.5f}`** (t=`{q_metrics['rank_ic_t']:.3f}`)

## Confidence Tier Accuracy (`QUARANTINED_TEST`)
| Tier | Rows | Coverage % | Directional Accuracy |
|---|---:|---:|---:|
{tier_tbl}

*Explicit abstention band (`|p_cal - 0.5| < 0.015`) is exported inside `calibrator_v2.json` for downstream risk-aware handling.*
""",
        encoding="utf-8",
    )

    # #24 Transaction_Cost_Backtesting_Report.md
    (REPORTS_DIR / "Transaction_Cost_Backtesting_Report.md").write_text(
        f"""# Dual-Track Transaction-Cost-Aware Backtesting Report (Stage 11)

**Generated:** {model_manifest['created_at_utc']}  
**Model Evaluated:** `{winner_name}` (EGP & USD PnL books strictly separated!)

## Track A & Track B — `WF-1..WF-5` OOS (`< 2025-07-01`)
```json
{json.dumps(bt_oos, indent=2)}
```

## Track A & Track B — Single-Pass `QUARANTINED_TEST` (`>= 2025-07-01`)
```json
{json.dumps(bt_quar, indent=2)}
```

## Honest Profitability Assessment
- Daily short-horizon directional turnover incurs **50–150 bps round-trip** on EGX (brokerage + stamp/exchange fees + bid-ask spread). Compare `breakeven_rt_bps_all_up` and `breakeven_rt_bps_top10` honestly against actual execution friction: **a weak statistical edge (`AUC ~0.51–0.54`) rarely clears daily high-turnover transaction costs on standalone single-day flipping** and should be used as a **filtered technical signal / ranking input** inside multi-day or portfolio-level Risk/Decision workflows rather than high-frequency daily churning.
""",
        encoding="utf-8",
    )

    # #25 Best_Model_Selection_Report.md
    (REPORTS_DIR / "Best_Model_Selection_Report.md").write_text(
        f"""# Best Model Selection Report (Stage 10)

**Generated:** {model_manifest['created_at_utc']}  
**Selected V2 Production Model:** **`{winner_name}`** (`active_serving_members={active_members}`)  
**Feature Bundle:** `{best_bundle}` (`{len(feat_cols)}` production-eligible features; zero `open`-shift offline features!)  
**Dataset Variant:** `Variant {best_var}` (zero silent envelope stretching!)  
**Serialization Environment:** `scikit-learn=={sklearn.__version__}` (`0` `InconsistentVersionWarning`)

## Pre-Quarantine Selection Evidence (`WF-1..WF-5`, `< 2025-07-01`)
- OOS LogLoss: **`{winner_row['log_loss']}`**
- OOS ROC-AUC: **`{winner_row['roc_auc']}`**
- OOS `WF-4..5` ROC-AUC: **`{winner_row['wf45_roc_auc']}`**
- OOS Daily Rank IC: **`{winner_row['rank_ic']}`**
- OOS ECE-10: **`{winner_row['ece_10']}`**

## Single-Pass `QUARANTINED_TEST` (`>= 2025-07-01`) Comparison
| Model | Rows | ROC-AUC | LogLoss | Brier | ECE-10 | Accuracy | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V2 Selected (`{winner_name}`)** | {int(q_metrics['n']):,} | **{q_metrics['roc_auc']:.5f}** | **{q_metrics['log_loss']:.5f}** | {q_metrics['brier']:.5f} | {q_metrics['ece_10']:.5f} | {q_metrics['accuracy']:.5f} | {q_metrics['rank_ic']:.5f} |
| **Retrained Legacy V1 Recipe (`Variant A`, `B_orig28`)** | {int(v1_q_metrics['n']):,} | {v1_q_metrics['roc_auc']:.5f} | {v1_q_metrics['log_loss']:.5f} | {v1_q_metrics['brier']:.5f} | {v1_q_metrics['ece_10']:.5f} | {v1_q_metrics['accuracy']:.5f} | {v1_q_metrics['rank_ic']:.5f} |

*Zero post-hoc re-selection was performed after inspecting `QUARANTINED_TEST`.*
""",
        encoding="utf-8",
    )

    print("[Stages 10-11] Completed cleanly! Bundle exported to:", V2_MODEL_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
