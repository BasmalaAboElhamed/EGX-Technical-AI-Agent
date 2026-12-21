"""
Stage 6 — Bounded 4-Thread Walk-Forward Traditional ML, Ablations, Optuna HPO & Calibration.

Section 25 Hardware Safety (No Manual CPU Temp Monitoring Authorization):
- Hard cap: MAX_MODEL_THREADS = 4, OMP/MKL/OPENBLAS/NUMEXPR=1, Optuna n_jobs=1.
- Single active workload, lightweight WF-5 pilot first, JSON checkpointing after every
  experiment, active mid-training LightGBM/Optuna callbacks, 8s cooldown between blocks.
- CPU temperature explicitly logged as UNMONITORED_USER_SPACE_UNAVAILABLE_4_THREAD_BOUNDED_MODE.

Evaluation Integrity:
- Strictly enforces QUARANTINE (`trade_date >= 2025-07-01` OR `target_obs_date >= 2025-07-01`).
- Every fold fits imputers, winsorizers, scalers, early stopping, Optuna HPO, and calibrators
  STRICTLY inside each fold's Train / Inner_Val / Cal_Val slices.
- Writes Deliverables #13, #15, #16 and saves `stage6_oof_predictions.parquet` for Stage 9.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ML_DIR = ROOT_DIR / "ml_research"
sys.path.insert(0, str(ML_DIR / "src"))

import hardware_guard as hg  # noqa: E402
from evaluation.walk_forward import (  # noqa: E402
    PREREGISTERED_FOLDS,
    assert_not_quarantined,
    get_fold_indices,
    split_dev_and_quarantine,
)
from evaluation.metrics import binary_metrics, paired_day_block_bootstrap  # noqa: E402
from features.bundles import ALL_BUNDLES  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

PROC_DIR = ML_DIR / "data" / "processed"
EXP_DIR = ML_DIR / "experiments"
REPORTS_DIR = ML_DIR / "reports"
CKPT_JSON = EXP_DIR / "stage6_checkpoint.json"
OOF_PARQUET = EXP_DIR / "stage6_oof_predictions.parquet"
RESULTS_CSV = REPORTS_DIR / "Traditional_ML_Experiment_Results.csv"

THREADS = 4
SEED = 42


def _exp_decay_weights(dates: pd.Series, ref_date: pd.Timestamp, halflife_years: Optional[float]) -> np.ndarray:
    if halflife_years is None:
        return np.ones(len(dates), dtype=np.float64)
    age_years = np.maximum(0.0, (ref_date - pd.to_datetime(dates)).dt.days.to_numpy(dtype=np.float64) / 365.25)
    lam = np.log(2.0) / float(halflife_years)
    w = np.exp(-lam * age_years)
    return w / max(w.mean(), 1e-12)


def _fold_preprocess_linear(
    X_tr: np.ndarray, X_iv: np.ndarray, X_cv: np.ndarray, X_te: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fold-internal median impute + 0.5/99.5% winsorize + StandardScaler (train stats ONLY)."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def _imp(a: np.ndarray) -> np.ndarray:
        out = a.astype(np.float64, copy=True)
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.take(med, np.where(bad)[1])
        return out

    Xtr, Xiv, Xcv, Xte = _imp(X_tr), _imp(X_iv), _imp(X_cv), _imp(X_te)
    lo = np.quantile(Xtr, 0.005, axis=0)
    hi = np.quantile(Xtr, 0.995, axis=0)
    Xtr = np.clip(Xtr, lo, hi)
    Xiv = np.clip(Xiv, lo, hi)
    Xcv = np.clip(Xcv, lo, hi)
    Xte = np.clip(Xte, lo, hi)

    scaler = StandardScaler()
    return scaler.fit_transform(Xtr), scaler.transform(Xiv), scaler.transform(Xcv), scaler.transform(Xte)


def _fit_platt(probs_cal: np.ndarray, y_cal: np.ndarray) -> LogisticRegression:
    eps = 1e-6
    p = np.clip(probs_cal, eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
    lr.fit(logit, y_cal.astype(int))
    return lr


def _apply_platt(lr: LogisticRegression, probs: np.ndarray) -> np.ndarray:
    eps = 1e-6
    p = np.clip(probs, eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p)).reshape(-1, 1)
    return lr.predict_proba(logit)[:, 1]


def _calibrate_pair(
    p_cv_raw: np.ndarray, y_cv: np.ndarray, p_te_raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, str, dict[str, np.ndarray]]:
    """Fit Platt and Isotonic strictly on Cal_Val; choose best by Cal_Val split? Save both & pick Platt default."""
    platt = _fit_platt(p_cv_raw, y_cv)
    p_cv_platt = _apply_platt(platt, p_cv_raw)
    p_te_platt = _apply_platt(platt, p_te_raw)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
    p_cv_iso = iso.fit_transform(p_cv_raw, y_cv.astype(float))
    p_te_iso = iso.transform(p_te_raw)

    return p_cv_platt, p_te_platt, "platt", {"iso_te": p_te_iso, "iso_cv": p_cv_iso}


def _default_lgb_params(**extra) -> dict[str, Any]:
    params = dict(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=150,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=THREADS,
        verbose=-1,
    )
    params.update(extra)
    return params


def _eval_model_wf(
    dev_df: pd.DataFrame,
    feat_cols: list[str],
    exp_name: str,
    block: str,
    *,
    variant: str,
    bundle_name: str,
    model_family: str = "lightgbm",
    target_col: str = "target_T1_up_down",
    min_rows: int = 120,
    train_window_years: Optional[int] = None,
    halflife_years: Optional[float] = None,
    mon: Optional[hg.HardwareTelemetryMonitor] = None,
    collect_oof: bool = False,
    params_override: Optional[dict[str, Any]] = None,
    compare_on_T1_mask: bool = False,
) -> tuple[dict[str, Any], list[pd.DataFrame], dict[str, np.ndarray]]:
    """Run one complete walk-forward experiment across WF-1..WF-5 strictly on dev_df."""
    assert_not_quarantined(dev_df, context=exp_name)
    t0 = time.perf_counter()

    oof_te_rows: list[pd.DataFrame] = []
    oof_store: list[pd.DataFrame] = []
    fold_aucs: dict[str, float] = {}
    fold_lls: dict[str, float] = {}
    raw_all_y, raw_all_p = [], []
    iso_all_p = []

    for fold in PREREGISTERED_FOLDS:
        if mon is not None:
            mon.heartbeat()
        idx = get_fold_indices(
            dev_df, fold, target_col=target_col, min_rows=min_rows, train_window_years=train_window_years
        )
        i_tr, i_iv, i_cv, i_te = idx["train"], idx["inner_val"], idx["cal_val"], idx["test"]

        X_tr = dev_df.iloc[i_tr][feat_cols].to_numpy(dtype=np.float32)
        X_iv = dev_df.iloc[i_iv][feat_cols].to_numpy(dtype=np.float32)
        X_cv = dev_df.iloc[i_cv][feat_cols].to_numpy(dtype=np.float32)
        X_te = dev_df.iloc[i_te][feat_cols].to_numpy(dtype=np.float32)

        y_tr = dev_df.iloc[i_tr][target_col].to_numpy(dtype=np.int64)
        y_iv = dev_df.iloc[i_iv][target_col].to_numpy(dtype=np.int64)
        y_cv = dev_df.iloc[i_cv][target_col].to_numpy(dtype=np.int64)
        y_te = dev_df.iloc[i_te][target_col].to_numpy(dtype=np.int64)

        ref_date = pd.Timestamp(fold.inner_val_start)
        w_tr = _exp_decay_weights(dev_df.iloc[i_tr]["trade_date"], ref_date, halflife_years)

        p_cv_raw: np.ndarray
        p_te_raw: np.ndarray
        is_multiclass = (target_col == "target_T3_3class")

        if model_family == "lightgbm":
            if is_multiclass:
                clf = lgb.LGBMClassifier(**_default_lgb_params(objective="multiclass", num_class=3))
                cbs = [lgb.early_stopping(30, verbose=False)]
                if mon is not None:
                    cbs.append(mon.make_lgbm_callback(every_n_iters=15))
                clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], callbacks=cbs)
                pr_cv = clf.predict_proba(X_cv)
                pr_te = clf.predict_proba(X_te)
                # Conditional P(UP | non-flat) = P(2) / (P(0) + P(2))
                p_cv_raw = pr_cv[:, 2] / np.maximum(pr_cv[:, 0] + pr_cv[:, 2], 1e-6)
                p_te_raw = pr_te[:, 2] / np.maximum(pr_te[:, 0] + pr_te[:, 2], 1e-6)
            else:
                params = _default_lgb_params(**(params_override or {}))
                clf = lgb.LGBMClassifier(**params)
                cbs = [lgb.early_stopping(30, verbose=False)]
                if mon is not None:
                    cbs.append(mon.make_lgbm_callback(every_n_iters=15))
                clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], callbacks=cbs)
                p_cv_raw = clf.predict_proba(X_cv)[:, 1]
                p_te_raw = clf.predict_proba(X_te)[:, 1]

        elif model_family == "xgboost":
            xp = dict(
                n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=150,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                tree_method="hist", eval_metric="logloss", early_stopping_rounds=30,
                random_state=SEED, nthread=THREADS,
            )
            if params_override:
                xp.update(params_override)
            clf = xgb.XGBClassifier(**xp)
            clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], verbose=False)
            p_cv_raw = clf.predict_proba(X_cv)[:, 1]
            p_te_raw = clf.predict_proba(X_te)[:, 1]

        elif model_family == "catboost":
            cp = dict(
                iterations=450, learning_rate=0.04, depth=4, l2_leaf_reg=8.0,
                loss_function="Logloss", eval_metric="Logloss", early_stopping_rounds=35,
                random_seed=SEED, thread_count=THREADS, verbose=0, allow_writing_files=False,
            )
            if params_override:
                cp.update(params_override)
            clf = CatBoostClassifier(**cp)
            clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=(X_iv, y_iv), use_best_model=True)
            p_cv_raw = clf.predict_proba(X_cv)[:, 1]
            p_te_raw = clf.predict_proba(X_te)[:, 1]

        elif model_family == "logreg":
            Xtr_s, _, Xcv_s, Xte_s = _fold_preprocess_linear(X_tr, X_iv, X_cv, X_te)
            c_val = (params_override or {}).get("C", 0.05)
            clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=500, random_state=SEED)
            clf.fit(Xtr_s, y_tr, sample_weight=w_tr)
            p_cv_raw = clf.predict_proba(Xcv_s)[:, 1]
            p_te_raw = clf.predict_proba(Xte_s)[:, 1]

        elif model_family == "elasticnet":
            Xtr_s, _, Xcv_s, Xte_s = _fold_preprocess_linear(X_tr, X_iv, X_cv, X_te)
            clf = SGDClassifier(
                loss="log_loss", penalty="elasticnet", alpha=1e-3, l1_ratio=0.3,
                max_iter=100, tol=1e-4, random_state=SEED,
            )
            clf.fit(Xtr_s, y_tr, sample_weight=w_tr)
            p_cv_raw = clf.predict_proba(Xcv_s)[:, 1]
            p_te_raw = clf.predict_proba(Xte_s)[:, 1]

        elif model_family == "random_forest":
            Xtr_s, _, Xcv_s, Xte_s = _fold_preprocess_linear(X_tr, X_iv, X_cv, X_te)
            clf = RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=150,
                max_features="sqrt", n_jobs=THREADS, random_state=SEED,
            )
            clf.fit(Xtr_s, y_tr, sample_weight=w_tr)
            p_cv_raw = clf.predict_proba(Xcv_s)[:, 1]
            p_te_raw = clf.predict_proba(Xte_s)[:, 1]

        else:
            raise ValueError(f"Unknown model_family: {model_family}")

        # Fair target-diagnostic alignment: restrict evaluation to T1 binary UP/DOWN rows if requested
        if compare_on_T1_mask:
            t1_cv = dev_df.iloc[i_cv]["target_T1_up_down"].to_numpy()
            t1_te = dev_df.iloc[i_te]["target_T1_up_down"].to_numpy()
            m_cv = np.isfinite(t1_cv)
            m_te = np.isfinite(t1_te)
            y_cv_ev = t1_cv[m_cv].astype(np.int64)
            y_te_ev = t1_te[m_te].astype(np.int64)
            p_cv_ev = p_cv_raw[m_cv]
            p_te_ev = p_te_raw[m_te]
            df_cv_ev = dev_df.iloc[i_cv[m_cv]]
            df_te_ev = dev_df.iloc[i_te[m_te]]
        else:
            y_cv_ev, y_te_ev = y_cv, y_te
            p_cv_ev, p_te_ev = p_cv_raw, p_te_raw
            df_cv_ev, df_te_ev = dev_df.iloc[i_cv], dev_df.iloc[i_te]

        p_cv_cal, p_te_cal, _, extras = _calibrate_pair(p_cv_ev, y_cv_ev, p_te_ev)

        fm = binary_metrics(
            y_te_ev, p_te_cal,
            dates=df_te_ev["trade_date"],
            next_returns=df_te_ev["target_T4_next_ret"].to_numpy(),
        )
        fold_aucs[fold.fold_id] = round(fm["roc_auc"], 5)
        fold_lls[fold.fold_id] = round(fm["log_loss"], 5)

        raw_all_y.append(y_te_ev)
        raw_all_p.append(p_te_ev)
        iso_all_p.append(extras["iso_te"])

        oof_te_rows.append(pd.DataFrame({
            "fold_id": fold.fold_id,
            "symbol": df_te_ev["symbol"].to_numpy(),
            "trade_date": df_te_ev["trade_date"].to_numpy(),
            "target_obs_date": df_te_ev["target_obs_date"].to_numpy(),
            "y_true": y_te_ev,
            "next_ret": df_te_ev["target_T4_next_ret"].to_numpy(),
            "prob_raw": p_te_ev.astype(np.float64),
            "prob_cal": p_te_cal.astype(np.float64),
        }))

        if collect_oof:
            oof_store.append(pd.DataFrame({
                "fold_id": fold.fold_id,
                "split": "cal_val",
                "symbol": df_cv_ev["symbol"].to_numpy(),
                "trade_date": df_cv_ev["trade_date"].to_numpy(),
                "target_obs_date": df_cv_ev["target_obs_date"].to_numpy(),
                "y_true": y_cv_ev,
                "next_ret": df_cv_ev["target_T4_next_ret"].to_numpy(),
                "model_name": exp_name,
                "prob_raw": p_cv_ev.astype(np.float64),
                "prob_cal": p_cv_cal.astype(np.float64),
            }))
            oof_store.append(pd.DataFrame({
                "fold_id": fold.fold_id,
                "split": "test",
                "symbol": df_te_ev["symbol"].to_numpy(),
                "trade_date": df_te_ev["trade_date"].to_numpy(),
                "target_obs_date": df_te_ev["target_obs_date"].to_numpy(),
                "y_true": y_te_ev,
                "next_ret": df_te_ev["target_T4_next_ret"].to_numpy(),
                "model_name": exp_name,
                "prob_raw": p_te_ev.astype(np.float64),
                "prob_cal": p_te_cal.astype(np.float64),
            }))

    oof_te = pd.concat(oof_te_rows, ignore_index=True)
    pooled = binary_metrics(
        oof_te["y_true"].to_numpy(),
        oof_te["prob_cal"].to_numpy(),
        dates=oof_te["trade_date"],
        next_returns=oof_te["next_ret"].to_numpy(),
    )
    raw_m = binary_metrics(np.concatenate(raw_all_y), np.concatenate(raw_all_p))
    iso_m = binary_metrics(np.concatenate(raw_all_y), np.concatenate(iso_all_p))

    post23 = oof_te[oof_te["fold_id"].isin(["WF-4", "WF-5"])]
    p23_m = binary_metrics(
        post23["y_true"].to_numpy(),
        post23["prob_cal"].to_numpy(),
        dates=post23["trade_date"],
        next_returns=post23["next_ret"].to_numpy(),
    )

    elapsed = round(time.perf_counter() - t0, 2)
    row = {
        "experiment": exp_name,
        "block": block,
        "variant": variant,
        "bundle": bundle_name,
        "n_features": len(feat_cols),
        "model_family": model_family,
        "target": target_col,
        "min_rows": min_rows,
        "train_window_years": "expanding" if train_window_years is None else str(train_window_years),
        "halflife_years": "none" if halflife_years is None else str(halflife_years),
        "n_oos": int(pooled["n"]),
        "majority_acc": round(pooled["majority_acc"], 5),
        "accuracy": round(pooled["accuracy"], 5),
        "balanced_accuracy": round(pooled["balanced_accuracy"], 5),
        "roc_auc": round(pooled["roc_auc"], 5),
        "pr_auc": round(pooled["pr_auc"], 5),
        "log_loss": round(pooled["log_loss"], 5),
        "brier": round(pooled["brier"], 5),
        "ece_10": round(pooled["ece_10"], 5),
        "raw_log_loss": round(raw_m["log_loss"], 5),
        "iso_log_loss": round(iso_m["log_loss"], 5),
        "rank_ic": round(pooled["rank_ic"], 5),
        "rank_ic_t": round(pooled["rank_ic_t"], 3),
        "wf45_roc_auc": round(p23_m["roc_auc"], 5),
        "wf45_log_loss": round(p23_m["log_loss"], 5),
        "wf45_rank_ic": round(p23_m["rank_ic"], 5),
        "fold_aucs": json.dumps(fold_aucs),
        "runtime_sec": elapsed,
    }
    print(
        f"  [{block}] {exp_name:36s} | n={row['n_oos']:,} AUC={row['roc_auc']:.5f} "
        f"LL={row['log_loss']:.5f} ECE={row['ece_10']:.4f} IC={row['rank_ic']:.4f} "
        f"WF45_AUC={row['wf45_roc_auc']:.5f} ({elapsed:.1f}s)"
    )
    arr_pack = {
        "dates": oof_te["trade_date"].to_numpy(),
        "symbol": oof_te["symbol"].to_numpy(),
        "y_true": oof_te["y_true"].to_numpy(),
        "prob_cal": oof_te["prob_cal"].to_numpy(),
    }
    return row, oof_store, arr_pack


def _run_naive_baselines(dev_c: pd.DataFrame, min_rows: int = 120) -> list[dict[str, Any]]:
    rows = []
    # Collect identical WF-1..WF-5 T1 rows
    parts = []
    for fold in PREREGISTERED_FOLDS:
        idx = get_fold_indices(dev_c, fold, target_col="target_T1_up_down", min_rows=min_rows)
        sub = dev_c.iloc[idx["test"]][["symbol", "trade_date", "target_T1_up_down", "target_T4_next_ret", "ret_1"]].copy()
        sub["fold_id"] = fold.fold_id
        # Majority probability from fold train
        y_tr = dev_c.iloc[idx["train"]]["target_T1_up_down"].to_numpy()
        sub["p_maj"] = float(y_tr.mean())
        parts.append(sub)
    te = pd.concat(parts, ignore_index=True)
    y = te["target_T1_up_down"].to_numpy(dtype=np.int64)
    r1 = te["ret_1"].fillna(0.0).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(SEED)

    specs = [
        ("baseline_majority_prior", te["p_maj"].to_numpy()),
        ("baseline_random_uniform", rng.uniform(0.45, 0.55, size=len(y))),
        ("baseline_momentum_ret1", np.where(r1 > 0, 0.55, 0.45)),
        ("baseline_contrarian_ret1", np.where(r1 < 0, 0.55, 0.45)),
        ("baseline_persistence_sign", np.where(r1 > 0, 0.52, 0.48)),
    ]
    for name, p in specs:
        m = binary_metrics(y, p, dates=te["trade_date"], next_returns=te["target_T4_next_ret"].to_numpy())
        p23 = te["fold_id"].isin(["WF-4", "WF-5"]).to_numpy()
        m23 = binary_metrics(y[p23], p[p23], dates=te.loc[p23, "trade_date"], next_returns=te.loc[p23, "target_T4_next_ret"].to_numpy())
        rows.append({
            "experiment": name, "block": "6A-Base", "variant": "C", "bundle": "naive",
            "n_features": 1, "model_family": "naive", "target": "target_T1_up_down",
            "min_rows": min_rows, "train_window_years": "n/a", "halflife_years": "n/a",
            "n_oos": int(m["n"]), "majority_acc": round(m["majority_acc"], 5),
            "accuracy": round(m["accuracy"], 5), "balanced_accuracy": round(m["balanced_accuracy"], 5),
            "roc_auc": round(m["roc_auc"], 5), "pr_auc": round(m["pr_auc"], 5),
            "log_loss": round(m["log_loss"], 5), "brier": round(m["brier"], 5),
            "ece_10": round(m["ece_10"], 5), "raw_log_loss": round(m["log_loss"], 5),
            "iso_log_loss": round(m["log_loss"], 5), "rank_ic": round(m["rank_ic"], 5),
            "rank_ic_t": round(m["rank_ic_t"], 3), "wf45_roc_auc": round(m23["roc_auc"], 5),
            "wf45_log_loss": round(m23["log_loss"], 5), "wf45_rank_ic": round(m23["rank_ic"], 5),
            "fold_aucs": "{}", "runtime_sec": 0.1,
        })
        print(f"  [6A-Base] {name:36s} | n={int(m['n']):,} AUC={m['roc_auc']:.5f} LL={m['log_loss']:.5f}")
    return rows


def _run_optuna_family(
    dev_df: pd.DataFrame,
    feat_cols: list[str],
    family: str,
    *,
    variant: str,
    bundle_name: str,
    min_rows: int,
    halflife_years: Optional[float],
    n_trials: int,
    mon: hg.HardwareTelemetryMonitor,
) -> tuple[dict[str, Any], list[pd.DataFrame], dict[str, Any], dict[str, np.ndarray]]:
    """Nested fold-internal Optuna HPO (Optuna n_jobs=1, 4 model threads, checkpointed)."""
    t0 = time.perf_counter()
    oof_store: list[pd.DataFrame] = []
    oof_te_rows: list[pd.DataFrame] = []
    best_params_per_fold: dict[str, dict[str, Any]] = {}
    fold_aucs: dict[str, float] = {}

    for fold in PREREGISTERED_FOLDS:
        mon.heartbeat()
        idx = get_fold_indices(dev_df, fold, target_col="target_T1_up_down", min_rows=min_rows)
        i_tr, i_iv, i_cv, i_te = idx["train"], idx["inner_val"], idx["cal_val"], idx["test"]

        X_tr = dev_df.iloc[i_tr][feat_cols].to_numpy(dtype=np.float32)
        X_iv = dev_df.iloc[i_iv][feat_cols].to_numpy(dtype=np.float32)
        X_cv = dev_df.iloc[i_cv][feat_cols].to_numpy(dtype=np.float32)
        X_te = dev_df.iloc[i_te][feat_cols].to_numpy(dtype=np.float32)
        y_tr = dev_df.iloc[i_tr]["target_T1_up_down"].to_numpy(dtype=np.int64)
        y_iv = dev_df.iloc[i_iv]["target_T1_up_down"].to_numpy(dtype=np.int64)
        y_cv = dev_df.iloc[i_cv]["target_T1_up_down"].to_numpy(dtype=np.int64)
        y_te = dev_df.iloc[i_te]["target_T1_up_down"].to_numpy(dtype=np.int64)
        w_tr = _exp_decay_weights(dev_df.iloc[i_tr]["trade_date"], pd.Timestamp(fold.inner_val_start), halflife_years)

        def _objective(trial: optuna.Trial) -> float:
            if family == "lightgbm":
                p = _default_lgb_params(
                    n_estimators=350,
                    learning_rate=trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                    num_leaves=trial.suggest_int("num_leaves", 7, 31),
                    max_depth=trial.suggest_int("max_depth", 3, 6),
                    min_child_samples=trial.suggest_int("min_child_samples", 80, 400),
                    subsample=trial.suggest_float("subsample", 0.65, 0.95),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.95),
                    reg_alpha=trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
                )
                m = lgb.LGBMClassifier(**p)
                m.fit(
                    X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)],
                    callbacks=[lgb.early_stopping(25, verbose=False), mon.make_lgbm_callback(every_n_iters=20)],
                )
                pr = m.predict_proba(X_iv)[:, 1]
            elif family == "xgboost":
                p = dict(
                    n_estimators=350,
                    learning_rate=trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                    max_depth=trial.suggest_int("max_depth", 3, 5),
                    min_child_weight=trial.suggest_int("min_child_weight", 80, 350),
                    subsample=trial.suggest_float("subsample", 0.65, 0.95),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.95),
                    reg_alpha=trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
                    tree_method="hist", eval_metric="logloss", early_stopping_rounds=25,
                    random_state=SEED, nthread=THREADS,
                )
                m = xgb.XGBClassifier(**p)
                m.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], verbose=False)
                pr = m.predict_proba(X_iv)[:, 1]
            elif family == "catboost":
                p = dict(
                    iterations=400,
                    learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                    depth=trial.suggest_int("depth", 3, 6),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 2.0, 25.0, log=True),
                    loss_function="Logloss", eval_metric="Logloss", early_stopping_rounds=25,
                    random_seed=SEED, thread_count=THREADS, verbose=0, allow_writing_files=False,
                )
                m = CatBoostClassifier(**p)
                m.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=(X_iv, y_iv), use_best_model=True)
                pr = m.predict_proba(X_iv)[:, 1]
            elif family == "logreg":
                Xtr_s, Xiv_s, _, _ = _fold_preprocess_linear(X_tr, X_iv, X_cv, X_te)
                c_val = trial.suggest_float("C", 1e-4, 1.0, log=True)
                m = LogisticRegression(C=c_val, solver="lbfgs", max_iter=400, random_state=SEED)
                m.fit(Xtr_s, y_tr, sample_weight=w_tr)
                pr = m.predict_proba(Xiv_s)[:, 1]
            else:
                raise ValueError(family)
            return float(binary_metrics(y_iv, pr)["log_loss"])

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(
            _objective,
            n_trials=n_trials,
            n_jobs=1,
            callbacks=[mon.make_optuna_callback(cooldown_every_n=5, cooldown_sec=2.0)],
        )
        bp = dict(study.best_params)
        best_params_per_fold[fold.fold_id] = bp

        # Refit best params on Train (early stop on Inner_Val), calibrate on Cal_Val, evaluate on Test
        if family == "lightgbm":
            clf = lgb.LGBMClassifier(**_default_lgb_params(n_estimators=400, **bp))
            clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], callbacks=[lgb.early_stopping(30, verbose=False)])
            p_cv_raw, p_te_raw = clf.predict_proba(X_cv)[:, 1], clf.predict_proba(X_te)[:, 1]
        elif family == "xgboost":
            clf = xgb.XGBClassifier(n_estimators=400, tree_method="hist", eval_metric="logloss", early_stopping_rounds=30, random_state=SEED, nthread=THREADS, **bp)
            clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_iv, y_iv)], verbose=False)
            p_cv_raw, p_te_raw = clf.predict_proba(X_cv)[:, 1], clf.predict_proba(X_te)[:, 1]
        elif family == "catboost":
            clf = CatBoostClassifier(iterations=450, loss_function="Logloss", eval_metric="Logloss", early_stopping_rounds=30, random_seed=SEED, thread_count=THREADS, verbose=0, allow_writing_files=False, **bp)
            clf.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=(X_iv, y_iv), use_best_model=True)
            p_cv_raw, p_te_raw = clf.predict_proba(X_cv)[:, 1], clf.predict_proba(X_te)[:, 1]
        else:
            Xtr_s, _, Xcv_s, Xte_s = _fold_preprocess_linear(X_tr, X_iv, X_cv, X_te)
            clf = LogisticRegression(solver="lbfgs", max_iter=500, random_state=SEED, **bp)
            clf.fit(Xtr_s, y_tr, sample_weight=w_tr)
            p_cv_raw, p_te_raw = clf.predict_proba(Xcv_s)[:, 1], clf.predict_proba(Xte_s)[:, 1]

        p_cv_cal, p_te_cal, _, _ = _calibrate_pair(p_cv_raw, y_cv, p_te_raw)
        df_cv_ev, df_te_ev = dev_df.iloc[i_cv], dev_df.iloc[i_te]
        fold_aucs[fold.fold_id] = round(binary_metrics(y_te, p_te_cal)["roc_auc"], 5)

        model_name = f"optuna_{family}"
        oof_store.append(pd.DataFrame({
            "fold_id": fold.fold_id, "split": "cal_val",
            "symbol": df_cv_ev["symbol"].to_numpy(), "trade_date": df_cv_ev["trade_date"].to_numpy(),
            "target_obs_date": df_cv_ev["target_obs_date"].to_numpy(), "y_true": y_cv,
            "next_ret": df_cv_ev["target_T4_next_ret"].to_numpy(), "model_name": model_name,
            "prob_raw": p_cv_raw, "prob_cal": p_cv_cal,
        }))
        oof_te_rows.append(pd.DataFrame({
            "fold_id": fold.fold_id, "split": "test",
            "symbol": df_te_ev["symbol"].to_numpy(), "trade_date": df_te_ev["trade_date"].to_numpy(),
            "target_obs_date": df_te_ev["target_obs_date"].to_numpy(), "y_true": y_te,
            "next_ret": df_te_ev["target_T4_next_ret"].to_numpy(), "model_name": model_name,
            "prob_raw": p_te_raw, "prob_cal": p_te_cal,
        }))
        oof_store.append(oof_te_rows[-1])
        mon.cooldown(seconds=6.0, tag=f"optuna_{family}_{fold.fold_id}")

    oof_te = pd.concat(oof_te_rows, ignore_index=True)
    pooled = binary_metrics(oof_te["y_true"].to_numpy(), oof_te["prob_cal"].to_numpy(), dates=oof_te["trade_date"], next_returns=oof_te["next_ret"].to_numpy())
    p23 = oof_te[oof_te["fold_id"].isin(["WF-4", "WF-5"])]
    p23_m = binary_metrics(p23["y_true"].to_numpy(), p23["prob_cal"].to_numpy(), dates=p23["trade_date"], next_returns=p23["next_ret"].to_numpy())
    elapsed = round(time.perf_counter() - t0, 2)
    row = {
        "experiment": f"optuna_{family}", "block": "6C-HPO", "variant": variant,
        "bundle": bundle_name, "n_features": len(feat_cols), "model_family": family,
        "target": "target_T1_up_down", "min_rows": min_rows,
        "train_window_years": "expanding", "halflife_years": str(halflife_years),
        "n_oos": int(pooled["n"]), "majority_acc": round(pooled["majority_acc"], 5),
        "accuracy": round(pooled["accuracy"], 5), "balanced_accuracy": round(pooled["balanced_accuracy"], 5),
        "roc_auc": round(pooled["roc_auc"], 5), "pr_auc": round(pooled["pr_auc"], 5),
        "log_loss": round(pooled["log_loss"], 5), "brier": round(pooled["brier"], 5),
        "ece_10": round(pooled["ece_10"], 5), "raw_log_loss": round(binary_metrics(oof_te["y_true"].to_numpy(), oof_te["prob_raw"].to_numpy())["log_loss"], 5),
        "iso_log_loss": float("nan"), "rank_ic": round(pooled["rank_ic"], 5), "rank_ic_t": round(pooled["rank_ic_t"], 3),
        "wf45_roc_auc": round(p23_m["roc_auc"], 5), "wf45_log_loss": round(p23_m["log_loss"], 5),
        "wf45_rank_ic": round(p23_m["rank_ic"], 5), "fold_aucs": json.dumps(fold_aucs), "runtime_sec": elapsed,
    }
    print(f"  [6C-HPO] optuna_{family:29s} | n={row['n_oos']:,} AUC={row['roc_auc']:.5f} LL={row['log_loss']:.5f} WF45_AUC={row['wf45_roc_auc']:.5f} ({elapsed:.1f}s)")
    arr_pack = {"dates": oof_te["trade_date"].to_numpy(), "symbol": oof_te["symbol"].to_numpy(), "y_true": oof_te["y_true"].to_numpy(), "prob_cal": oof_te["prob_cal"].to_numpy()}
    return row, oof_store, best_params_per_fold, arr_pack


def _save_ckpt(results: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)
    CKPT_JSON.write_text(json.dumps({"meta": meta, "completed_experiments": [r["experiment"] for r in results]}, indent=2), encoding="utf-8")


def _paired_bootstrap_vs_ref(ref_pack: dict[str, np.ndarray], cand_pack: dict[str, np.ndarray], name: str) -> dict[str, Any]:
    r_df = pd.DataFrame({"trade_date": ref_pack["dates"], "symbol": ref_pack["symbol"], "y_true": ref_pack["y_true"], "prob_cal": ref_pack["prob_cal"]})
    c_df = pd.DataFrame({"trade_date": cand_pack["dates"], "symbol": cand_pack["symbol"], "y_true": cand_pack["y_true"], "prob_cal": cand_pack["prob_cal"]})
    m = r_df.merge(c_df, on=["symbol", "trade_date", "y_true"], suffixes=("_ref", "_cand"))
    if m.empty:
        return {"candidate": name, "matched": 0}
    b_auc = paired_day_block_bootstrap(m["trade_date"], m["y_true"].to_numpy(), m["prob_cal_cand"].to_numpy(), m["prob_cal_ref"].to_numpy(), metric="roc_auc", n_boot=1000, seed=SEED)
    b_ll = paired_day_block_bootstrap(m["trade_date"], m["y_true"].to_numpy(), m["prob_cal_cand"].to_numpy(), m["prob_cal_ref"].to_numpy(), metric="log_loss", n_boot=1000, seed=SEED)
    return {"candidate": name, "matched_rows": int(len(m)), "delta_auc": b_auc, "delta_logloss": b_ll}


def main() -> int:
    hg.configure_safe_thread_env(THREADS)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []
    arr_packs: dict[str, dict[str, np.ndarray]] = {}
    meta: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "threads_cap": THREADS,
        "optuna_n_jobs": 1,
        "cpu_temp_monitoring": hg.CPU_TEMP_STATUS,
        "quarantine_cutoff": "2025-07-01",
    }

    with hg.HardwareTelemetryMonitor(interval_sec=5.0, tag="stage6_trad_ml") as mon:
        print("[Stage 6] Loading Variant A/B/C parquet feature matrices (development <= 2025-06-30 ONLY)...")
        df_c = pd.read_parquet(PROC_DIR / "v2_features_variant_C.parquet")
        dev_c, _ = split_dev_and_quarantine(df_c)
        del df_c

        df_b = pd.read_parquet(PROC_DIR / "v2_features_variant_B.parquet")
        dev_b, _ = split_dev_and_quarantine(df_b)
        del df_b

        df_a = pd.read_parquet(PROC_DIR / "v2_features_variant_A.parquet")
        dev_a, _ = split_dev_and_quarantine(df_a)
        del df_a
        hg.cleanup_between_workloads(tag="stage6_loaded")

        # ── Pilot (WF-5 LightGBM 4 threads) ──────────────────────────────────
        p_t0 = time.perf_counter()
        idx_p = get_fold_indices(dev_c, PREREGISTERED_FOLDS[-1], min_rows=120)
        m_p = lgb.LGBMClassifier(**_default_lgb_params(n_estimators=150))
        m_p.fit(
            dev_c.iloc[idx_p["train"]][ALL_BUNDLES["B_prod_pure_hlc"]].to_numpy(dtype=np.float32),
            dev_c.iloc[idx_p["train"]]["target_T1_up_down"].to_numpy(dtype=np.int64),
            eval_set=[(dev_c.iloc[idx_p["inner_val"]][ALL_BUNDLES["B_prod_pure_hlc"]].to_numpy(dtype=np.float32),
                       dev_c.iloc[idx_p["inner_val"]]["target_T1_up_down"].to_numpy(dtype=np.int64))],
            callbacks=[lgb.early_stopping(25, verbose=False), mon.make_lgbm_callback(every_n_iters=15)],
        )
        meta["pilot_wf5_lgb_sec"] = round(time.perf_counter() - p_t0, 2)
        print(f"[Stage 6 Pilot] WF-5 LightGBM (4 threads) finished in {meta['pilot_wf5_lgb_sec']}s")
        del m_p
        mon.cooldown(seconds=3.0, tag="stage6_post_pilot")

        # ── Block 6A-Base: Naive + Retrained Legacy V1 ───────────────────────
        results.extend(_run_naive_baselines(dev_c, min_rows=120))
        r_v1, oof_v1, pack_v1 = _eval_model_wf(
            dev_a, ALL_BUNDLES["B_orig28"], "retrained_legacy_v1_recipe", "6A-Base",
            variant="A", bundle_name="B_orig28", min_rows=250, halflife_years=3.0,
            mon=mon, collect_oof=True,
        )
        results.append(r_v1); oof_frames.extend(oof_v1); arr_packs["retrained_legacy_v1_recipe"] = pack_v1
        _save_ckpt(results, meta)

        # ── Block 6A-Data: Variant A vs B vs C on B_prod_pure_hlc ────────────
        for v_label, v_df in (("A", dev_a), ("B", dev_b), ("C", dev_c)):
            r, _, pk = _eval_model_wf(
                v_df, ALL_BUNDLES["B_prod_pure_hlc"], f"variant_{v_label}_prod_pure_hlc", "6A-Data",
                variant=v_label, bundle_name="B_prod_pure_hlc", min_rows=120, halflife_years=3.0, mon=mon,
            )
            results.append(r); arr_packs[r["experiment"]] = pk
        _save_ckpt(results, meta)

        # Pick best clean variant (B vs C; NEVER pick stretched A!) by pooled OOS LogLoss
        clean_var_rows = [r for r in results if r["experiment"] in ("variant_B_prod_pure_hlc", "variant_C_prod_pure_hlc")]
        best_clean_row = min(clean_var_rows, key=lambda x: x["log_loss"])
        best_var = best_clean_row["variant"]
        best_df = dev_c if best_var == "C" else dev_b
        meta["best_clean_variant"] = best_var
        print(f"[Stage 6] Selected clean variant: Variant {best_var} (LL={best_clean_row['log_loss']:.5f})")
        del dev_a
        if best_var == "C":
            del dev_b
        else:
            del dev_c
        mon.cooldown(seconds=8.0, tag="stage6_after_6A_data")

        # ── Block 6A-Feat: Feature & Warmup Ablations ────────────────────────
        ablation_specs = [
            ("B_orig28", 120), ("B_corr28", 120),
            ("B_prod_universe_hlc", 120), ("B_prod_hlcv", 120),
            ("B_short_w30", 75), ("B_short_w50", 120),
            ("B_expanded", 250),
            ("B_no_close_pos", 120), ("B_no_ret1", 120),
            ("B_no_weekday", 120), ("B_no_cross_sectional", 120),
        ]
        for bname, mr in ablation_specs:
            r, _, pk = _eval_model_wf(
                best_df, ALL_BUNDLES[bname], f"ablate_{bname}_m{mr}", "6A-Feat",
                variant=best_var, bundle_name=bname, min_rows=mr, halflife_years=3.0, mon=mon,
            )
            results.append(r); arr_packs[r["experiment"]] = pk
        _save_ckpt(results, meta)

        # Pick best PRODUCTION-ELIGIBLE bundle (strictly excluding offline open-shift bundles!)
        prod_candidates = [
            r for r in results
            if r["bundle"] in ("B_prod_pure_hlc", "B_prod_universe_hlc", "B_prod_hlcv")
            and r["block"] in ("6A-Data", "6A-Feat")
            and r["variant"] == best_var
        ]
        best_prod_row = min(prod_candidates, key=lambda x: x["log_loss"])
        best_bundle = best_prod_row["bundle"]
        best_mr = int(best_prod_row["min_rows"])
        meta["best_prod_bundle"] = best_bundle
        meta["best_prod_min_rows"] = best_mr
        print(f"[Stage 6] Selected production bundle: {best_bundle} (min_rows={best_mr}, LL={best_prod_row['log_loss']:.5f})")
        mon.cooldown(seconds=8.0, tag="stage6_after_6A_feat")

        # ── Block 6A-Win: Training Windows & Decay ───────────────────────────
        win_specs = [
            ("win_expanding_no_decay", None, None),
            ("win_rolling_5y", 5, None),
            ("win_rolling_3y", 3, None),
            ("win_exp_hl_3y", None, 3.0),
            ("win_exp_hl_1p5y", None, 1.5),
        ]
        for wname, tw, hl in win_specs:
            r, _, _ = _eval_model_wf(
                best_df, ALL_BUNDLES[best_bundle], wname, "6A-Win",
                variant=best_var, bundle_name=best_bundle, min_rows=best_mr,
                train_window_years=tw, halflife_years=hl, mon=mon,
            )
            results.append(r)
        win_rows = [r for r in results if r["block"] == "6A-Win"]
        best_win_row = min(win_rows, key=lambda x: x["log_loss"])
        best_tw = None if best_win_row["train_window_years"] == "expanding" else int(best_win_row["train_window_years"])
        best_hl = None if best_win_row["halflife_years"] == "none" else float(best_win_row["halflife_years"])
        meta["best_window"] = {"name": best_win_row["experiment"], "train_window_years": best_tw, "halflife_years": best_hl}
        _save_ckpt(results, meta)
        mon.cooldown(seconds=8.0, tag="stage6_after_6A_win")

        # ── Block 6A-Tgt: Target Diagnostics (compared fairly on T1 rows) ────
        for tgt_name, tcol in (("tgt_T1_strict", "target_T1_up_down"), ("tgt_T2_up_not_up_on_T1", "target_T2_up_not_up"), ("tgt_T3_3class_cond_on_T1", "target_T3_3class")):
            r, _, _ = _eval_model_wf(
                best_df, ALL_BUNDLES[best_bundle], tgt_name, "6A-Tgt",
                variant=best_var, bundle_name=best_bundle, target_col=tcol, min_rows=best_mr,
                train_window_years=best_tw, halflife_years=best_hl, mon=mon,
                compare_on_T1_mask=(tcol != "target_T1_up_down"),
            )
            results.append(r)
        _save_ckpt(results, meta)
        mon.cooldown(seconds=8.0, tag="stage6_after_6A_tgt")

        # ── Block 6B-Fam: Multi-Family Benchmark (6 families, save OOF!) ─────
        best_cols = ALL_BUNDLES[best_bundle]
        for fam in ("logreg", "elasticnet", "lightgbm", "xgboost", "catboost", "random_forest"):
            r, oof_s, pk = _eval_model_wf(
                best_df, best_cols, f"fam_{fam}", "6B-Fam",
                variant=best_var, bundle_name=best_bundle, model_family=fam,
                min_rows=best_mr, train_window_years=best_tw, halflife_years=best_hl,
                mon=mon, collect_oof=True,
            )
            results.append(r); oof_frames.extend(oof_s); arr_packs[r["experiment"]] = pk
            _save_ckpt(results, meta)
        mon.cooldown(seconds=10.0, tag="stage6_after_6B_fam")

        # ── Block 6C-HPO: Nested Fold-Internal Optuna on Top 3 Families ──────
        fam_rows = sorted([r for r in results if r["block"] == "6B-Fam"], key=lambda x: x["log_loss"])
        top3_fams = [r["model_family"] for r in fam_rows if r["model_family"] in ("lightgbm", "xgboost", "catboost", "logreg")][:3]
        meta["optuna_top3_families"] = top3_fams
        optuna_params_log: dict[str, Any] = {}
        for fam in top3_fams:
            r, oof_s, bp_map, pk = _run_optuna_family(
                best_df, best_cols, fam, variant=best_var, bundle_name=best_bundle,
                min_rows=best_mr, halflife_years=best_hl, n_trials=15, mon=mon,
            )
            results.append(r); oof_frames.extend(oof_s); arr_packs[r["experiment"]] = pk
            optuna_params_log[fam] = bp_map
            _save_ckpt(results, meta)

        # Paired day-block bootstrap vs Retrained Legacy V1
        boot_reports = []
        for cand in sorted([k for k in arr_packs if k.startswith(("fam_", "optuna_"))]):
            boot_reports.append(_paired_bootstrap_vs_ref(arr_packs["retrained_legacy_v1_recipe"], arr_packs[cand], cand))
        meta["bootstrap_vs_retrained_v1"] = boot_reports
        meta["optuna_best_params_per_fold"] = optuna_params_log

        # Save OOF predictions for Stage 9 leak-free ensembling
        oof_all = pd.concat(oof_frames, ignore_index=True)
        oof_all.to_parquet(OOF_PARQUET, index=False)
        meta["oof_predictions_rows"] = int(len(oof_all))
        _save_ckpt(results, meta)
        (EXP_DIR / "stage6_meta_and_bootstrap.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        _write_stage6_reports(results, meta)
        mon.check_or_raise()
        print("[Stage 6] Completed cleanly!")
    return 0


def _write_stage6_reports(results: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    df = pd.DataFrame(results)

    # Deliverable #13: Advanced_Feature_Engineering_Report.md
    feat_tbl = "\n".join(
        f"| `{r['experiment']}` | {r['bundle']} | {r['n_features']} | {r['n_oos']:,} | {r['roc_auc']:.5f} | {r['log_loss']:.5f} | {r['rank_ic']:.4f} | {r['wf45_roc_auc']:.5f} |"
        for r in results if r["block"] in ("6A-Data", "6A-Feat")
    )
    (REPORTS_DIR / "Advanced_Feature_Engineering_Report.md").write_text(
        f"""# Advanced Feature Engineering & Ablation Report (Stage 6A)

**Generated:** {meta['generated_at_utc']}  
**Selected Clean Dataset Variant:** **`Variant {meta['best_clean_variant']}`**  
**Selected Production-Eligible Bundle:** **`{meta['best_prod_bundle']}`** (`min_rows={meta['best_prod_min_rows']}`)  
**Selected Window/Decay:** `{meta['best_window']}`

## Variant & Feature Bundle Ablations (Pooled `WF-1..WF-5` OOS, `< 2025-07-01`)
| Experiment | Bundle | # Feats | OOS Rows | ROC-AUC | LogLoss | Rank IC | `WF-4..5` AUC |
|---|---|---:|---:|---:|---:|---:|---:|
{feat_tbl}

## Key Takeaways
- All `OFFLINE_RESEARCH_ONLY_OPEN_SHIFT` features (`overnight_ret`, `intraday_ret`, `open_missing_flag`, `body_pct`, `body_to_range`, `upper_wick_pct`, `lower_wick_pct`) are excluded from all production-eligible bundles (`B_prod_*`).
- `B_expanded` is logged honestly above as an offline upper-bound reference only.
""",
        encoding="utf-8",
    )

    # Deliverable #16: Optuna_Optimization_Report.md
    opt_tbl = "\n".join(
        f"| `{r['experiment']}` | {r['n_oos']:,} | {r['roc_auc']:.5f} | {r['log_loss']:.5f} | {r['brier']:.5f} | {r['ece_10']:.4f} | {r['rank_ic']:.4f} | {r['wf45_roc_auc']:.5f} | {r['runtime_sec']:.1f}s |"
        for r in results if r["block"] in ("6B-Fam", "6C-HPO")
    )
    boot_lines = "\n".join(
        f"| `{b['candidate']}` | {b['matched_rows']:,} | {b['delta_auc']['point_diff_a_minus_b']:+.5f} [{b['delta_auc']['ci_95_low']:+.5f}, {b['delta_auc']['ci_95_high']:+.5f}] (p={b['delta_auc']['p_two_sided']:.3f}) | "
        f"{b['delta_logloss']['point_diff_a_minus_b']:+.5f} [{b['delta_logloss']['ci_95_low']:+.5f}, {b['delta_logloss']['ci_95_high']:+.5f}] (p={b['delta_logloss']['p_two_sided']:.3f}) |"
        for b in meta.get("bootstrap_vs_retrained_v1", [])
    )
    (REPORTS_DIR / "Optuna_Optimization_Report.md").write_text(
        f"""# Traditional ML Benchmark & Nested Optuna HPO Report (Stages 6B–6C)

**Generated:** {meta['generated_at_utc']}  
**Hardware Mode:** `4` model threads max, `OMP/MKL/OPENBLAS=1`, `Optuna n_jobs=1`, `15` trials/fold inside `Train -> Inner_Val` (**CPU temp unmonitored**)  
**Top 3 HPO Families Selected:** `{meta['optuna_top3_families']}`

## Multi-Family & Optuna Results (Pooled `WF-1..WF-5` OOS, `< 2025-07-01`)
| Model | OOS Rows | ROC-AUC | LogLoss | Brier | ECE-10 | Rank IC | `WF-4..5` AUC | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{opt_tbl}

## Paired Day-Block Bootstrap (`B=1,000`) vs Retrained Legacy V1 Recipe
| Candidate | Matched Rows | `Delta ROC-AUC` [95% CI] | `Delta LogLoss` [95% CI] |
|---|---:|---|---|
{boot_lines}
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
