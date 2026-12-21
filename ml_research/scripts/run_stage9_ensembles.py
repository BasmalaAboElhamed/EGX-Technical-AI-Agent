"""
Stage 9 — Leak-Free Ensembles & Nested Cal_Val Out-of-Fold Stacking.

Builds strictly causal ensembles from Stage 6, 7 & 8 OOS predictions (< 2025-07-01):
- E1: Equal-weight calibrated GBDT trio (`lightgbm + xgboost + catboost`)
- E2: Diverse Multi-Family Equal Blend (Top GBDT + LogReg + T4 Return-Reg Platt + GRU)
- E3: Nested Cal_Val-fitted Stacker (Cal_Val split 60/40 chronologically: fit non-negative
      simplex weights on Cal_Val_A, fit Platt calibrator on Cal_Val_B, eval once on Test!)
- E4: Hybrid Traditional ML + Chronos-Bolt-Tiny (on matched WF-4..WF-5 rows if Stage 7 ran)

Writes Deliverable #21 (`Ensemble_and_Hybrid_Evaluation_Report.md`) & `stage9_ensembles_oof.parquet`.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ML_DIR = ROOT_DIR / "ml_research"
sys.path.insert(0, str(ML_DIR / "src"))

from evaluation.metrics import binary_metrics, paired_day_block_bootstrap  # noqa: E402

EXP_DIR = ML_DIR / "experiments"
REPORTS_DIR = ML_DIR / "reports"
S6_OOF = EXP_DIR / "stage6_oof_predictions.parquet"
S7_OOF = EXP_DIR / "stage7_foundation_oof.parquet"
S8_OOF = EXP_DIR / "stage8_oof_predictions.parquet"
OUT_OOF = EXP_DIR / "stage9_ensembles_oof.parquet"


def _fit_simplex_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = P.shape[1]
    def _obj(w):
        p = np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y, p, labels=[0, 1]))
    res = minimize(
        _obj, np.full(k, 1.0 / k),
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0) if res.success else np.full(k, 1.0 / k)
    return w / max(w.sum(), 1e-12)


def _platt(p_fit: np.ndarray, y_fit: np.ndarray, p_app: np.ndarray) -> np.ndarray:
    def _logit(p):
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
    lr.fit(_logit(p_fit), y_fit.astype(int))
    return lr.predict_proba(_logit(p_app))[:, 1]


def _pivot_models(oof_df: pd.DataFrame, model_names: list[str], split: str) -> pd.DataFrame:
    sub = oof_df[(oof_df["split"] == split) & (oof_df["model_name"].isin(model_names))].copy()
    sub = sub.drop_duplicates(subset=["fold_id", "symbol", "trade_date", "model_name"], keep="last")
    piv = sub.pivot(index=["fold_id", "symbol", "trade_date", "target_obs_date", "y_true", "next_ret"], columns="model_name", values="prob_cal")
    piv = piv.dropna(subset=model_names).reset_index()
    return piv


def _eval_ensemble(
    oof_all: pd.DataFrame,
    ens_name: str,
    members: list[str],
    mode: str = "equal",
    folds: list[str] | None = None,
) -> tuple[dict[str, Any] | None, pd.DataFrame, dict[str, Any]]:
    cv_piv = _pivot_models(oof_all, members, "cal_val")
    te_piv = _pivot_models(oof_all, members, "test")
    if folds is not None:
        cv_piv = cv_piv[cv_piv["fold_id"].isin(folds)]
        te_piv = te_piv[te_piv["fold_id"].isin(folds)]
    if te_piv.empty or cv_piv.empty:
        return None, pd.DataFrame(), {}

    out_parts = []
    weights_log: dict[str, Any] = {}
    for fid in sorted(te_piv["fold_id"].unique()):
        cv_f = cv_piv[cv_piv["fold_id"] == fid].sort_values("trade_date")
        te_f = te_piv[te_piv["fold_id"] == fid].sort_values("trade_date")
        P_cv = cv_f[members].to_numpy(dtype=np.float64)
        y_cv = cv_f["y_true"].to_numpy(dtype=np.int64)
        P_te = te_f[members].to_numpy(dtype=np.float64)
        y_te = te_f["y_true"].to_numpy(dtype=np.int64)

        if mode == "equal":
            w = np.full(len(members), 1.0 / len(members))
            p_raw_cv = P_cv @ w
            p_raw_te = P_te @ w
            p_cal_te = _platt(p_raw_cv, y_cv, p_raw_te)
            weights_log[fid] = {m: round(float(v), 4) for m, v in zip(members, w)}
        elif mode == "nested_simplex":
            cut = int(len(cv_f) * 0.6)
            w = _fit_simplex_weights(P_cv[:cut], y_cv[:cut])
            p_cal_te = _platt(P_cv[cut:] @ w, y_cv[cut:], P_te @ w)
            p_raw_te = P_te @ w
            weights_log[fid] = {m: round(float(v), 4) for m, v in zip(members, w)}
        else:
            raise ValueError(mode)

        out_parts.append(pd.DataFrame({
            "fold_id": fid, "split": "test",
            "symbol": te_f["symbol"].to_numpy(), "trade_date": te_f["trade_date"].to_numpy(),
            "target_obs_date": te_f["target_obs_date"].to_numpy(), "y_true": y_te,
            "next_ret": te_f["next_ret"].to_numpy(), "model_name": ens_name,
            "prob_raw": p_raw_te, "prob_cal": p_cal_te,
        }))

    te_out = pd.concat(out_parts, ignore_index=True)
    m = binary_metrics(te_out["y_true"].to_numpy(), te_out["prob_cal"].to_numpy(), dates=te_out["trade_date"], next_returns=te_out["next_ret"].to_numpy())
    p23 = te_out[te_out["fold_id"].isin(["WF-4", "WF-5"])]
    m23 = binary_metrics(p23["y_true"].to_numpy(), p23["prob_cal"].to_numpy(), dates=p23["trade_date"], next_returns=p23["next_ret"].to_numpy()) if not p23.empty else m
    rec = {
        "ensemble": ens_name, "mode": mode, "members": members,
        "n_oos": int(m["n"]), "roc_auc": round(m["roc_auc"], 5),
        "log_loss": round(m["log_loss"], 5), "brier": round(m["brier"], 5),
        "ece_10": round(m["ece_10"], 5), "accuracy": round(m["accuracy"], 5),
        "rank_ic": round(m["rank_ic"], 5), "rank_ic_t": round(m["rank_ic_t"], 3),
        "wf45_roc_auc": round(m23["roc_auc"], 5),
        "weights_per_fold": weights_log,
    }
    print(f"  [Stage 9] {ens_name:30s} | n={rec['n_oos']:,} AUC={rec['roc_auc']:.5f} LL={rec['log_loss']:.5f} IC={rec['rank_ic']:.4f} WF45={rec['wf45_roc_auc']:.5f}")
    return rec, te_out, weights_log


def main() -> int:
    frames = [pd.read_parquet(S6_OOF)]
    if S8_OOF.exists():
        frames.append(pd.read_parquet(S8_OOF))
    if S7_OOF.exists():
        frames.append(pd.read_parquet(S7_OOF))
    oof_all = pd.concat(frames, ignore_index=True)

    avail = set(oof_all["model_name"].unique())
    print("[Stage 9] Available OOF models:", sorted(avail))

    ens_specs = [
        ("E1_gbdt_trio_equal", ["fam_lightgbm", "fam_xgboost", "fam_catboost"], "equal", None),
        ("E1c_lgb_rf_t3_equal", [m for m in ["fam_lightgbm", "fam_random_forest", "tgt_T3_3class_cond_on_T1"] if m in avail], "equal", None),
        ("E1d_tabular_simplex", [m for m in ["optuna_lightgbm", "tgt_T3_3class_cond_on_T1", "fam_xgboost", "fam_catboost", "fam_logreg"] if m in avail], "nested_simplex", None),
        ("E2_diverse_family_equal", [m for m in ["fam_lightgbm", "fam_catboost", "fam_logreg", "fam_random_forest", "tgt_T3_3class_cond_on_T1", "reg_t4_lightgbm", "dl_gru_s20"] if m in avail], "equal", None),
        ("E3_nested_simplex_stack", [m for m in ["fam_lightgbm", "fam_xgboost", "fam_catboost", "fam_logreg", "fam_random_forest", "tgt_T3_3class_cond_on_T1", "reg_t4_lightgbm", "dl_gru_s20"] if m in avail], "nested_simplex", None),
    ]
    # Add Optuna-tuned trio if present
    opt_gbdt = [m for m in ["optuna_lightgbm", "optuna_xgboost", "optuna_catboost", "optuna_logreg", "tgt_T3_3class_cond_on_T1"] if m in avail]
    if len(opt_gbdt) >= 2:
        ens_specs.append(("E1b_optuna_t3_equal", opt_gbdt, "equal", None))
        ens_specs.append(("E3b_optuna_nested_simplex", opt_gbdt + ([m for m in ["fam_random_forest", "reg_t4_lightgbm", "dl_gru_s20"] if m in avail]), "nested_simplex", None))

    if "chronos_bolt_tiny_zs" in avail:
        ens_specs.append(("E4_hybrid_ml_chronos_wf45", ["fam_lightgbm", "chronos_bolt_tiny_zs"], "equal", ["WF-4", "WF-5"]))

    res_rows = []
    out_oofs = []
    for name, members, mode, f_sub in ens_specs:
        if len(members) < 2:
            continue
        rec, te_out, _ = _eval_ensemble(oof_all, name, members, mode=mode, folds=f_sub)
        if rec is not None:
            res_rows.append(rec)
            out_oofs.append(te_out)

    # Paired bootstrap vs Retrained Legacy V1 on matched rows
    v1_te = oof_all[(oof_all["split"] == "test") & (oof_all["model_name"] == "retrained_legacy_v1_recipe")][["symbol", "trade_date", "y_true", "prob_cal"]]
    boot = []
    if out_oofs and not v1_te.empty:
        for df_e in out_oofs:
            ename = df_e["model_name"].iloc[0]
            if "wf45" in ename:
                continue
            m = v1_te.merge(df_e[["symbol", "trade_date", "y_true", "prob_cal"]], on=["symbol", "trade_date", "y_true"], suffixes=("_v1", "_ens"))
            if m.empty:
                continue
            ba = paired_day_block_bootstrap(m["trade_date"], m["y_true"].to_numpy(), m["prob_cal_ens"].to_numpy(), m["prob_cal_v1"].to_numpy(), metric="roc_auc", n_boot=1000, seed=42)
            bl = paired_day_block_bootstrap(m["trade_date"], m["y_true"].to_numpy(), m["prob_cal_ens"].to_numpy(), m["prob_cal_v1"].to_numpy(), metric="log_loss", n_boot=1000, seed=42)
            boot.append({"ensemble": ename, "matched": int(len(m)), "delta_auc": ba, "delta_logloss": bl})

    if out_oofs:
        pd.concat(out_oofs, ignore_index=True).to_parquet(OUT_OOF, index=False)
    (EXP_DIR / "stage9_summary.json").write_text(json.dumps({"ensembles": res_rows, "bootstrap_vs_retrained_v1": boot}, indent=2), encoding="utf-8")

    tbl = "\n".join(
        f"| `{r['ensemble']}` | {r['mode']} | {r['n_oos']:,} | {r['roc_auc']:.5f} | {r['log_loss']:.5f} | {r['brier']:.5f} | {r['ece_10']:.4f} | {r['rank_ic']:.4f} | {r['wf45_roc_auc']:.5f} |"
        for r in res_rows
    )
    b_tbl = "\n".join(
        f"| `{b['ensemble']}` | {b['matched']:,} | {b['delta_auc']['point_diff_a_minus_b']:+.5f} [{b['delta_auc']['ci_95_low']:+.5f}, {b['delta_auc']['ci_95_high']:+.5f}] (p={b['delta_auc']['p_two_sided']:.3f}) | "
        f"{b['delta_logloss']['point_diff_a_minus_b']:+.5f} [{b['delta_logloss']['ci_95_low']:+.5f}, {b['delta_logloss']['ci_95_high']:+.5f}] (p={b['delta_logloss']['p_two_sided']:.3f}) |"
        for b in boot
    )
    (REPORTS_DIR / "Ensemble_and_Hybrid_Evaluation_Report.md").write_text(
        f"""# Ensemble & Hybrid Model Evaluation Report (Stage 9)

**Generated:** {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}

## Leak-Free Ensemble Results (`Cal_Val`-Only Weight & Calibration Fitting)
| Ensemble | Mode | OOS Rows | ROC-AUC | LogLoss | Brier | ECE-10 | Rank IC | `WF-4..5` AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{tbl}

## Paired Day-Block Bootstrap (`B=1,000`) vs Retrained Legacy V1
| Ensemble | Matched Rows | `Delta ROC-AUC` [95% CI] | `Delta LogLoss` [95% CI] |
|---|---:|---|---|
{b_tbl}
""",
        encoding="utf-8",
    )
    print("[Stage 9] Completed cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
