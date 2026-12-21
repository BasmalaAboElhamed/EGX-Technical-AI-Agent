"""
Stage 5 — Evaluation Metrics, ECE, Daily Rank IC & Paired Day-Block Bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < (bins[i + 1] if i < n_bins - 1 else 1.0 + 1e-9))
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def daily_rank_ic(
    dates: pd.Series | np.ndarray,
    preds: np.ndarray,
    next_returns: np.ndarray,
    min_cross_section: int = 10,
) -> tuple[float, float, int]:
    """Mean daily Spearman Rank IC, t-statistic, and number of valid trading days."""
    tmp = pd.DataFrame({
        "d": pd.to_datetime(dates),
        "p": np.asarray(preds, dtype=np.float64),
        "r": np.asarray(next_returns, dtype=np.float64),
    }).dropna()
    ics: list[float] = []
    for _, grp in tmp.groupby("d"):
        if len(grp) < min_cross_section:
            continue
        if grp["p"].nunique() < 2 or grp["r"].nunique() < 2:
            continue
        rho, _ = stats.spearmanr(grp["p"], grp["r"])
        if np.isfinite(rho):
            ics.append(float(rho))
    if not ics:
        return float("nan"), float("nan"), 0
    arr = np.asarray(ics)
    mean_ic = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else float("nan")
    t_stat = mean_ic / se if (np.isfinite(se) and se > 0) else float("nan")
    return mean_ic, t_stat, len(ics)


def binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    dates: Optional_arr = None,
    next_returns: Optional_arr = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_hat = (p >= threshold).astype(np.int64)

    out: dict[str, float] = {
        "n": float(len(y_t)),
        "pos_rate": float(y_t.mean()) if len(y_t) else float("nan"),
        "majority_acc": float(max(y_t.mean(), 1.0 - y_t.mean())) if len(y_t) else float("nan"),
        "accuracy": float(accuracy_score(y_t, y_hat)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_hat)) if len(np.unique(y_t)) > 1 else float("nan"),
        "precision": float(precision_score(y_t, y_hat, zero_division=0)),
        "recall": float(recall_score(y_t, y_hat, zero_division=0)),
        "f1": float(f1_score(y_t, y_hat, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_t, p)) if len(np.unique(y_t)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_t, p)) if len(np.unique(y_t)) > 1 else float("nan"),
        "log_loss": float(log_loss(y_t, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y_t, p)),
        "ece_10": expected_calibration_error(y_t, p, n_bins=10),
    }
    if dates is not None and next_returns is not None:
        ic, ic_t, n_days = daily_rank_ic(dates, p, next_returns)
        out["rank_ic"] = ic
        out["rank_ic_t"] = ic_t
        out["rank_ic_days"] = float(n_days)
    return out


Optional_arr = np.ndarray | pd.Series | None


def paired_day_block_bootstrap(
    dates: pd.Series | np.ndarray,
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    *,
    metric: str = "roc_auc",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Paired trade-date block bootstrap for Delta = metric(A) - metric(B).
    Preserves same-day cross-sectional correlation across stocks.
    """
    rng = np.random.default_rng(seed)
    d = pd.to_datetime(dates).to_numpy()
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.clip(np.asarray(prob_a, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pb = np.clip(np.asarray(prob_b, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    uniq_days = np.unique(d)
    day_to_idx = {day: np.flatnonzero(d == day) for day in uniq_days}

    def _score(yy, pp):
        if metric == "roc_auc":
            return roc_auc_score(yy, pp) if len(np.unique(yy)) > 1 else np.nan
        if metric == "log_loss":
            return log_loss(yy, pp, labels=[0, 1])
        if metric == "brier":
            return brier_score_loss(yy, pp)
        if metric == "accuracy":
            return accuracy_score(yy, (pp >= 0.5).astype(np.int64))
        raise ValueError(f"Unsupported bootstrap metric: {metric}")

    point_diff = float(_score(y, pa) - _score(y, pb))
    diffs: list[float] = []
    n_days = len(uniq_days)
    for _ in range(n_boot):
        sampled = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([day_to_idx[uniq_days[i]] for i in sampled])
        sa = _score(y[idx], pa[idx])
        sb = _score(y[idx], pb[idx])
        if np.isfinite(sa) and np.isfinite(sb):
            diffs.append(float(sa - sb))

    arr = np.asarray(diffs)
    return {
        "metric": metric,
        "point_diff_a_minus_b": point_diff,
        "ci_95_low": float(np.percentile(arr, 2.5)) if len(arr) else float("nan"),
        "ci_95_high": float(np.percentile(arr, 97.5)) if len(arr) else float("nan"),
        "p_two_sided": float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean())) if len(arr) else float("nan"),
        "n_days": int(n_days),
        "n_boot": int(len(arr)),
    }
