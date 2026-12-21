"""
Stage 11B — Exact Flat-Inclusive Reference Prediction Recovery (V1_retrained & V2.1_E1b).

Reconstructs the exact V2 Stage 6/9 recipes (read-only imports of V2 fold/bundle definitions,
exact Optuna per-fold best_params from stage6_meta_and_bootstrap.json, ZERO HPO, ZERO tuning)
to generate predictions for ALL prediction-time eligible outer rows INCLUDING flat outcomes
(next_ret == 0), strictly < 2025-07-01.

Verifies exact non-flat prediction parity against saved stage6_oof_predictions.parquet
and stage9_ensembles_oof.parquet.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = Path(r"c:\Users\bisoi\Downloads\egx_live_api (4)\egx_live_api")
ML_DIR = ROOT / "ml_research"
PROC_DIR = ML_DIR / "data" / "processed"
EXP_V2_DIR = ML_DIR / "experiments"
OPT_DIR = ML_DIR / "v1_optimization"
S11_DIR = OPT_DIR / "experiments" / "stage11"
MANIFEST_DIR = OPT_DIR / "manifests"
S11_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ML_DIR / "src"))
from features.bundles import ALL_BUNDLES  # noqa: E402
from evaluation.walk_forward import PREREGISTERED_FOLDS, get_fold_indices, split_dev_and_quarantine  # noqa: E402

SEED = 42
THREADS = 4
QUARANTINE = pd.Timestamp("2025-07-01")


def _exp_decay_weights(dates: pd.Series, ref_date: pd.Timestamp, halflife_years: float | None) -> np.ndarray:
    if halflife_years is None:
        return np.ones(len(dates), dtype=np.float64)
    age_days = np.maximum(0.0, (ref_date - pd.to_datetime(dates)).dt.days.to_numpy(dtype=np.float64))
    w = 0.5 ** (age_days / (365.25 * halflife_years))
    return w / max(w.mean(), 1e-12)


def _default_lgb_params(**extra) -> dict:
    p = dict(
        n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=THREADS, verbose=-1,
    )
    p.update(extra)
    return p


def _fit_platt(p_cal: np.ndarray, y_cal: np.ndarray) -> LogisticRegression:
    pc = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    x = np.log(pc / (1.0 - pc)).reshape(-1, 1)
    return LogisticRegression(C=10.0, solver="lbfgs", max_iter=500).fit(x, y_cal.astype(int))


def _apply_platt(lr: LogisticRegression, p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    x = np.log(pc / (1.0 - pc)).reshape(-1, 1)
    return np.clip(lr.predict_proba(x)[:, 1], 1e-6, 1.0 - 1e-6)


def _eligible_outer_mask(dev_df: pd.DataFrame, fold, target_col_train: str, min_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact match to V2 walk_forward.get_fold_indices test eligibility (`sym_cum_rows >= min_rows`),
    WITHOUT filtering on future target_T1_up_down non-null / non-flat!
    """
    td = pd.to_datetime(dev_df["trade_date"])
    tod = pd.to_datetime(dev_df["target_obs_date"])
    te_s, te_e = pd.Timestamp(fold.test_start), pd.Timestamp(fold.test_end)
    mask_te = (td >= te_s) & (td <= te_e) & tod.notna() & (tod <= te_e) & (tod < QUARANTINE)
    if "sym_cum_rows" in dev_df.columns:
        mask_te &= (dev_df["sym_cum_rows"] >= min_rows)
    return np.flatnonzero(mask_te.to_numpy()), np.array(sorted(dev_df.loc[mask_te, "symbol"].unique()))


def _parity_stats(reconst: pd.DataFrame, orig: pd.DataFrame, col_r: str, col_o: str, label: str) -> dict:
    keys = ["fold_id", "symbol", "trade_date", "target_obs_date"]
    r = reconst.copy(); o = orig.copy()
    r["trade_date"] = pd.to_datetime(r["trade_date"]); r["target_obs_date"] = pd.to_datetime(r["target_obs_date"])
    o["trade_date"] = pd.to_datetime(o["trade_date"]); o["target_obs_date"] = pd.to_datetime(o["target_obs_date"])
    m = r.merge(o[keys + ["y_true", col_o]], on=keys, how="inner", suffixes=("_r", "_o"))
    if m.empty:
        return {"label": label, "n_matched": 0}
    diff = np.abs(m[col_r].to_numpy(dtype=float) - m[col_o].to_numpy(dtype=float))
    y_mis = int((m["y_true_r"].dropna().astype(int) != m["y_true_o"].dropna().astype(int)).sum()) if ("y_true_r" in m.columns and "y_true_o" in m.columns) else 0
    return {
        "label": label,
        "n_orig": int(len(o)),
        "n_reconst_all_incl_flat": int(len(r)),
        "n_reconst_flat": int((r["next_ret"] == 0).sum()),
        "n_matched_nonflat": int(len(m)),
        "coverage_of_orig_pct": round(100.0 * len(m) / max(len(o), 1), 4),
        "mae": round(float(np.mean(diff)), 6),
        "max_abs_err": round(float(np.max(diff)), 6),
        "p99_abs_err": round(float(np.percentile(diff, 99)), 6),
        "pearson_r": round(float(pearsonr(m[col_r], m[col_o])[0]), 6),
        "spearman_r": round(float(spearmanr(m[col_r], m[col_o])[0]), 6),
        "label_mismatches": y_mis,
    }


def main() -> None:
    t0 = time.time()
    cairo = datetime.now(ZoneInfo("Africa/Cairo"))
    vm = psutil.virtual_memory()
    print(f"[Stage 11B] Start Cairo={cairo.isoformat()}, RAM avail={vm.available/1e9:.2f}GB ({vm.percent}% used), threads={THREADS}", flush=True)
    assert vm.available / 1e9 >= 2.0 and (cairo.hour < 14 or (cairo.hour == 14 and cairo.minute < 10))

    meta6 = json.loads((EXP_V2_DIR / "stage6_meta_and_bootstrap.json").read_text(encoding="utf-8"))
    opt_lgb_bp = meta6["optuna_best_params_per_fold"]["lightgbm"]
    feat_v1 = ALL_BUNDLES["B_orig28"]
    feat_v2 = ALL_BUNDLES["B_prod_universe_hlc"]

    print("[Stage 11B] Loading v2_features_variant_A & variant_B (DEV <= 2025-06-30) ...", flush=True)
    df_a, _ = split_dev_and_quarantine(pd.read_parquet(PROC_DIR / "v2_features_variant_A.parquet"))
    df_b, _ = split_dev_and_quarantine(pd.read_parquet(PROC_DIR / "v2_features_variant_B.parquet"))

    # Enforce strict quarantine
    assert (pd.to_datetime(df_a["trade_date"]) < QUARANTINE).all()
    assert (pd.to_datetime(df_b["trade_date"]) < QUARANTINE).all()

    v1_rows, v2_opt_rows, v2_t3_rows, v2_e1b_rows = [], [], [], []
    fit_log = []

    for fold in PREREGISTERED_FOLDS:
        fid = fold.fold_id
        ft0 = time.time()
        ref_date = pd.Timestamp(fold.inner_val_start)

        # ── 1. retrained_legacy_v1_recipe (Variant A, B_orig28, min_rows=250, halflife=3.0) ──
        idx1 = get_fold_indices(df_a, fold, target_col="target_T1_up_down", min_rows=250)
        te1_all, _ = _eligible_outer_mask(df_a, fold, "target_T1_up_down", min_rows=250)
        w1 = _exp_decay_weights(df_a.iloc[idx1["train"]]["trade_date"], ref_date, 3.0)
        m1 = lgb.LGBMClassifier(**_default_lgb_params())
        m1.fit(
            df_a.iloc[idx1["train"]][feat_v1].to_numpy(dtype=np.float32),
            df_a.iloc[idx1["train"]]["target_T1_up_down"].to_numpy(dtype=np.int64),
            sample_weight=w1,
            eval_set=[(df_a.iloc[idx1["inner_val"]][feat_v1].to_numpy(dtype=np.float32),
                       df_a.iloc[idx1["inner_val"]]["target_T1_up_down"].to_numpy(dtype=np.int64))],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        p1_cv_raw = m1.predict_proba(df_a.iloc[idx1["cal_val"]][feat_v1].to_numpy(dtype=np.float32))[:, 1]
        p1_te_raw = m1.predict_proba(df_a.iloc[te1_all][feat_v1].to_numpy(dtype=np.float32))[:, 1]
        lr1 = _fit_platt(p1_cv_raw, df_a.iloc[idx1["cal_val"]]["target_T1_up_down"].to_numpy(dtype=np.int64))
        p1_te_cal = _apply_platt(lr1, p1_te_raw)
        df_te1 = df_a.iloc[te1_all]
        v1_rows.append(pd.DataFrame({
            "fold_id": fid, "symbol": df_te1["symbol"].to_numpy(),
            "trade_date": df_te1["trade_date"].to_numpy(), "target_obs_date": df_te1["target_obs_date"].to_numpy(),
            "y_true": df_te1["target_T1_up_down"].fillna(-1).astype(np.int8).to_numpy(),
            "next_ret": df_te1["target_T4_next_ret"].to_numpy(dtype=np.float32),
            "V1_retrained_raw": p1_te_raw.astype(np.float32),
            "V1_retrained_cal": p1_te_cal.astype(np.float32),
        }))

        # ── 2. optuna_lightgbm (Variant B, B_prod_universe_hlc, min_rows=120, expanding no decay) ──
        idx2 = get_fold_indices(df_b, fold, target_col="target_T1_up_down", min_rows=120)
        te2_all, _ = _eligible_outer_mask(df_b, fold, "target_T1_up_down", min_rows=120)
        X2_tr = df_b.iloc[idx2["train"]][feat_v2].to_numpy(dtype=np.float32)
        X2_iv = df_b.iloc[idx2["inner_val"]][feat_v2].to_numpy(dtype=np.float32)
        X2_cv = df_b.iloc[idx2["cal_val"]][feat_v2].to_numpy(dtype=np.float32)
        X2_te = df_b.iloc[te2_all][feat_v2].to_numpy(dtype=np.float32)
        y2_tr = df_b.iloc[idx2["train"]]["target_T1_up_down"].to_numpy(dtype=np.int64)
        y2_iv = df_b.iloc[idx2["inner_val"]]["target_T1_up_down"].to_numpy(dtype=np.int64)
        y2_cv = df_b.iloc[idx2["cal_val"]]["target_T1_up_down"].to_numpy(dtype=np.int64)

        m2 = lgb.LGBMClassifier(**_default_lgb_params(n_estimators=400, **opt_lgb_bp[fid]))
        m2.fit(X2_tr, y2_tr, eval_set=[(X2_iv, y2_iv)], callbacks=[lgb.early_stopping(30, verbose=False)])
        p2_cv_raw = m2.predict_proba(X2_cv)[:, 1]
        p2_te_raw = m2.predict_proba(X2_te)[:, 1]
        lr2 = _fit_platt(p2_cv_raw, y2_cv)
        p2_cv_cal = _apply_platt(lr2, p2_cv_raw)
        p2_te_cal = _apply_platt(lr2, p2_te_raw)

        # ── 3. tgt_T3_3class_cond_on_T1 (Variant B, multiclass, V2.1 denom<1e-3->0.5 guard) ──
        idx3 = get_fold_indices(df_b, fold, target_col="target_T3_3class", min_rows=120)
        X3_tr = df_b.iloc[idx3["train"]][feat_v2].to_numpy(dtype=np.float32)
        X3_iv = df_b.iloc[idx3["inner_val"]][feat_v2].to_numpy(dtype=np.float32)
        X3_cv = df_b.iloc[idx3["cal_val"]][feat_v2].to_numpy(dtype=np.float32)
        y3_tr = df_b.iloc[idx3["train"]]["target_T3_3class"].to_numpy(dtype=np.int64)
        y3_iv = df_b.iloc[idx3["inner_val"]]["target_T3_3class"].to_numpy(dtype=np.int64)
        y3_cv_t1 = df_b.iloc[idx3["cal_val"]]["target_T1_up_down"]
        m3 = lgb.LGBMClassifier(**_default_lgb_params(objective="multiclass", num_class=3))
        m3.fit(X3_tr, y3_tr, eval_set=[(X3_iv, y3_iv)], callbacks=[lgb.early_stopping(30, verbose=False)])

        def _cond_t3(pr3: np.ndarray) -> tuple[np.ndarray, int]:
            den = pr3[:, 0] + pr3[:, 2]
            ab = den < 1e-3
            return np.where(ab, 0.5, pr3[:, 2] / np.maximum(den, 1e-6)), int(ab.sum())

        p3_cv_raw_all, _ = _cond_t3(m3.predict_proba(X3_cv))
        p3_te_raw, ab_te = _cond_t3(m3.predict_proba(X2_te))
        # Calibrate T3 on non-flat cal_val rows (matching Stage 6)
        nf_cv = y3_cv_t1.notna().to_numpy()
        lr3 = _fit_platt(p3_cv_raw_all[nf_cv], y3_cv_t1[nf_cv].to_numpy(dtype=np.int64))
        p3_cv_cal_t1 = _apply_platt(lr3, p3_cv_raw_all[nf_cv])
        p3_te_cal = _apply_platt(lr3, p3_te_raw)

        # ── 4. E1b_optuna_t3_equal = 0.5 * optuna_lgb_cal + 0.5 * t3_cal -> Platt(C=10.0) on cal_val ──
        df_cv2 = df_b.iloc[idx2["cal_val"]][["symbol", "trade_date"]].copy()
        df_cv2["p2_cal"] = p2_cv_cal; df_cv2["y_cv"] = y2_cv
        df_cv3 = df_b.iloc[idx3["cal_val"]].iloc[np.where(nf_cv)[0]][["symbol", "trade_date"]].copy()
        df_cv3["p3_cal"] = p3_cv_cal_t1
        cv_m = df_cv2.merge(df_cv3, on=["symbol", "trade_date"], how="inner")
        e1b_cv_raw = 0.5 * cv_m["p2_cal"].to_numpy() + 0.5 * cv_m["p3_cal"].to_numpy()
        lr_e1b = _fit_platt(e1b_cv_raw, cv_m["y_cv"].to_numpy())
        e1b_te_raw = 0.5 * p2_te_cal + 0.5 * p3_te_cal
        e1b_te_cal = _apply_platt(lr_e1b, e1b_te_raw)

        df_te2 = df_b.iloc[te2_all]
        v2_opt_rows.append(pd.DataFrame({
            "fold_id": fid, "symbol": df_te2["symbol"].to_numpy(),
            "trade_date": df_te2["trade_date"].to_numpy(), "target_obs_date": df_te2["target_obs_date"].to_numpy(),
            "y_true": df_te2["target_T1_up_down"].fillna(-1).astype(np.int8).to_numpy(),
            "next_ret": df_te2["target_T4_next_ret"].to_numpy(dtype=np.float32),
            "optuna_lgb_raw": p2_te_raw.astype(np.float32), "optuna_lgb_cal": p2_te_cal.astype(np.float32),
        }))
        v2_t3_rows.append(pd.DataFrame({
            "fold_id": fid, "symbol": df_te2["symbol"].to_numpy(),
            "trade_date": df_te2["trade_date"].to_numpy(), "target_obs_date": df_te2["target_obs_date"].to_numpy(),
            "y_true": df_te2["target_T1_up_down"].fillna(-1).astype(np.int8).to_numpy(),
            "next_ret": df_te2["target_T4_next_ret"].to_numpy(dtype=np.float32),
            "t3_cond_raw": p3_te_raw.astype(np.float32), "t3_cond_cal": p3_te_cal.astype(np.float32),
        }))
        v2_e1b_rows.append(pd.DataFrame({
            "fold_id": fid, "symbol": df_te2["symbol"].to_numpy(),
            "trade_date": df_te2["trade_date"].to_numpy(), "target_obs_date": df_te2["target_obs_date"].to_numpy(),
            "y_true": df_te2["target_T1_up_down"].fillna(-1).astype(np.int8).to_numpy(),
            "next_ret": df_te2["target_T4_next_ret"].to_numpy(dtype=np.float32),
            "V21_E1b_raw": e1b_te_raw.astype(np.float32), "V21_E1b_cal": e1b_te_cal.astype(np.float32),
        }))

        fit_log.append({
            "fold_id": fid, "elapsed_sec": round(time.time() - ft0, 2),
            "v1_best_iter": int(m1.best_iteration_ or 400), "v1_platt_slope": round(float(lr1.coef_[0, 0]), 5), "v1_outer_all": int(len(te1_all)),
            "opt_lgb_best_iter": int(m2.best_iteration_ or 400), "opt_lgb_platt_slope": round(float(lr2.coef_[0, 0]), 5),
            "t3_best_iter": int(m3.best_iteration_ or 400), "t3_platt_slope": round(float(lr3.coef_[0, 0]), 5), "t3_guard_abst": ab_te,
            "e1b_platt_slope": round(float(lr_e1b.coef_[0, 0]), 5), "v2_outer_all": int(len(te2_all)),
        })
        print(f"  [{fid}] {time.time()-ft0:.1f}s | bi=(v1:{m1.best_iteration_}, opt:{m2.best_iteration_}, t3:{m3.best_iteration_}) | v1_all={len(te1_all)} v2_all={len(te2_all)}", flush=True)
        del m1, m2, m3
        gc.collect()

    v1_df = pd.concat(v1_rows, ignore_index=True)
    opt_df = pd.concat(v2_opt_rows, ignore_index=True)
    t3_df = pd.concat(v2_t3_rows, ignore_index=True)
    e1b_df = pd.concat(v2_e1b_rows, ignore_index=True)

    # Parity checks against saved historical OOFs
    s6_orig = pd.read_parquet(EXP_V2_DIR / "stage6_oof_predictions.parquet")
    s9_orig = pd.read_parquet(EXP_V2_DIR / "stage9_ensembles_oof.parquet")
    parity = {
        "retrained_legacy_v1_cal": _parity_stats(v1_df, s6_orig[(s6_orig["split"] == "test") & (s6_orig["model_name"] == "retrained_legacy_v1_recipe")], "V1_retrained_cal", "prob_cal", "V1_retrained_cal"),
        "optuna_lightgbm_cal": _parity_stats(opt_df, s6_orig[(s6_orig["split"] == "test") & (s6_orig["model_name"] == "optuna_lightgbm")], "optuna_lgb_cal", "prob_cal", "optuna_lgb_cal"),
        "tgt_T3_3class_cond_cal": _parity_stats(t3_df, s6_orig[(s6_orig["split"] == "test") & (s6_orig["model_name"] == "tgt_T3_3class_cond_on_T1")], "t3_cond_cal", "prob_cal", "t3_cond_cal"),
        "V21_E1b_cal": _parity_stats(e1b_df, s9_orig[(s9_orig["split"] == "test") & (s9_orig["model_name"] == "E1b_optuna_t3_equal")], "V21_E1b_cal", "prob_cal", "V21_E1b_cal"),
    }
    for k, v in parity.items():
        print(f"  PARITY {k}: n_all={v['n_reconst_all_incl_flat']} (flat={v['n_reconst_flat']}) | match={v['n_matched_nonflat']}/{v['n_orig']} | MAE={v['mae']} max={v['max_abs_err']} r={v['pearson_r']} y_mis={v['label_mismatches']}", flush=True)

    # Save versioned flat-inclusive reference parquets
    v1_out = S11_DIR / "stage11b_v1_retrained_flat_incl.parquet"
    v2_out = S11_DIR / "stage11b_v21_e1b_flat_incl.parquet"
    v1_df.to_parquet(v1_out, index=False)
    e1b_df.to_parquet(v2_out, index=False)

    out_meta = {
        "stage": "Stage 11B — Exact Flat-Inclusive Reference Prediction Recovery",
        "generated_at_cairo": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "total_lgbm_fits": 15,
        "threads": THREADS,
        "fit_log": fit_log,
        "parity_checks": parity,
        "outputs": {
            str(v1_out.relative_to(ROOT)): {"rows": int(len(v1_df)), "flat_rows": int((v1_df["next_ret"] == 0).sum())},
            str(v2_out.relative_to(ROOT)): {"rows": int(len(e1b_df)), "flat_rows": int((e1b_df["next_ret"] == 0).sum())},
        },
    }
    (MANIFEST_DIR / "stage11b_parity_results.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(f"[Stage 11B] COMPLETE in {out_meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
