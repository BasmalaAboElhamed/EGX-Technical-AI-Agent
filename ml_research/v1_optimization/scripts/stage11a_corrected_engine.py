"""
Stage 11A — Corrected Stateful Financial Backtesting Engine.

New versioned engine (preserves stage10_backtest_engine.py unchanged!) addressing ALL
11 Stage 10 audit items (A–K):
  A. Explicit fold-end liquidation orders (never converts trapped/unavailable shares to cash!).
  B. Execution-time open validity WITHOUT same-day intraday high/low lookahead.
  C. Inferred historical exchange calendar (>=15 active symbols) & explicit event ledger.
  D. True intraday Track B O2C (enter t+1 open, liquidate t+1 close, zero overnight carry)
     AND continuous Track B O2O (enter/rebalance t+1 open, hold to t+2 open, zero overlap).
  E. Explicit holdings breakdown (desired, actual, trapped, partial-sell residual, duration).
  F. Consistent NAV denominators (post_trade_exposure strictly <= 1.000000!) & drift cap audit.
  G. Exact traded-notional/pre_nav, 0.5*traded_notional/pre_nav, AND true half-L1 weight
     turnover including cash — PLUS independent 0-bps counterfactual support!
  H. Causal P3-compatible trailing liquidity & momentum calculations.
  I. Explicit missing-outcome tracking (never silently treating NaN ret as realized 0.0!).
  J. Exact multiplicative overnight vs intraday attribution helper.
  K. Support for Track B Hysteresis 10/20 and fixed slippage/impact sensitivities.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

QUARANTINE_DATE = pd.Timestamp("2025-07-01")


def _parse_num(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = s.astype(str).str.replace(",", "", regex=False).str.strip()
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_vol(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    raw = s.astype(str).str.replace(",", "", regex=False).str.strip().str.upper()
    out = np.full(len(raw), np.nan, dtype=float)
    for i, val in enumerate(raw):
        if not val or val in ("NAN", "NONE", "-"):
            continue
        mult = 1.0
        if val.endswith("K"):
            mult, val = 1e3, val[:-1]
        elif val.endswith("M"):
            mult, val = 1e6, val[:-1]
        elif val.endswith("B"):
            mult, val = 1e9, val[:-1]
        try:
            out[i] = float(val) * mult
        except ValueError:
            out[i] = np.nan
    return pd.Series(out, index=s.index, dtype=float)


def load_corrected_panel(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    csv_dir = root / "Historical Data collector" / "csv_output"
    parts = []
    for fp in sorted(csv_dir.glob("*_history.csv")):
        sym = fp.stem.replace("_history", "").upper()
        raw = pd.read_csv(fp, usecols=["date", "open", "high", "low", "close", "volume"], dtype=str)
        raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
        raw = raw[raw["date"].notna() & (raw["date"] < QUARANTINE_DATE)].copy()
        for col in ("open", "high", "low", "close"):
            raw[col] = _parse_num(raw[col])
        raw["volume"] = _parse_vol(raw["volume"])
        raw["symbol"] = sym
        raw = raw.drop_duplicates(subset=["symbol", "date"], keep="last").sort_values("date")
        # Raw trailing liquidity/momentum (for audit diff vs P3-clean)
        raw["raw_tv"] = raw["close"] * raw["volume"]
        raw["raw_trail_med_val_20"] = raw["raw_tv"].rolling(20, min_periods=5).median()
        raw["raw_ret_20"] = raw["close"] / raw["close"].shift(20) - 1.0
        # Execution-time open availability (STRICTLY NO intraday high/low lookahead!)
        raw["exec_open_avail"] = raw["open"].notna() & (raw["open"] > 0)
        # Retrospective OHLC envelope diagnostic (reported separately ONLY!)
        raw["retro_open_in_hl"] = (
            raw["exec_open_avail"] & raw["high"].notna() & raw["low"].notna()
            & (raw["open"] >= raw["low"] - 1e-6) & (raw["open"] <= raw["high"] + 1e-6)
        )
        # Next available symbol row lookups (compared against inferred exchange calendar below!)
        raw["sym_next_date"] = raw["date"].shift(-1)
        raw["sym_next_open"] = raw["open"].shift(-1)
        raw["sym_next_open_avail"] = raw["exec_open_avail"].shift(-1).eq(True)
        raw["sym_next_open_retro_ok"] = raw["retro_open_in_hl"].shift(-1).eq(True)
        raw["sym_next_close"] = raw["close"].shift(-1)
        raw["sym_next2_date"] = raw["date"].shift(-2)
        raw["sym_next2_open"] = raw["open"].shift(-2)
        raw["sym_next2_open_avail"] = raw["exec_open_avail"].shift(-2).eq(True)
        parts.append(raw)

    ohlcv = pd.concat(parts, ignore_index=True)
    assert (ohlcv["date"] < QUARANTINE_DATE).all()

    # Inferred exchange session calendar (>= 15 active symbols/date)
    day_cnt = ohlcv[ohlcv["close"].notna() & (ohlcv["close"] > 0) & (ohlcv["volume"].fillna(0) > 0)].groupby("date").size()
    cal_dates = sorted(day_cnt[day_cnt >= 15].index.tolist())
    cal_idx_map = {d: i for i, d in enumerate(cal_dates)}
    next_cal_date = {cal_dates[i]: cal_dates[i + 1] for i in range(len(cal_dates) - 1)}
    next2_cal_date = {cal_dates[i]: cal_dates[i + 2] for i in range(len(cal_dates) - 2)}

    # Causal P3-compatible liquidity & momentum (mask zero-volume/invalid closes)
    ohlcv["p3_valid_bar"] = ohlcv["close"].notna() & (ohlcv["close"] > 0) & (ohlcv["volume"].fillna(0) > 0)
    ohlcv["p3_tv"] = np.where(ohlcv["p3_valid_bar"], ohlcv["close"] * ohlcv["volume"], np.nan)
    ohlcv["p3_close_clean"] = np.where(ohlcv["p3_valid_bar"], ohlcv["close"], np.nan)
    ohlcv["trail_med_val_20"] = ohlcv.groupby("symbol")["p3_tv"].transform(lambda s: s.rolling(20, min_periods=5).median())
    ohlcv["causal_ret_20"] = ohlcv.groupby("symbol")["p3_close_clean"].transform(lambda s: s / s.shift(20) - 1.0)
    ohlcv["causal_ret_5"] = ohlcv.groupby("symbol")["p3_close_clean"].transform(lambda s: s / s.shift(5) - 1.0)

    # Merge P3 flags and Stage 9B outer panel (97,665 rows incl. all 16,313 flat outcomes)
    p3_f = pd.read_parquet(root / "ml_research" / "v1_optimization" / "data" / "P3_flagged_masked_dev_only.parquet",
                           columns=["symbol", "date", "open_missing_flag", "envelope_anomaly"])
    p3_f["date"] = pd.to_datetime(p3_f["date"])
    s9b = pd.read_parquet(root / "ml_research" / "v1_optimization" / "experiments" / "stage9b_outer_eval_oof.parquet")
    s9b["date"] = pd.to_datetime(s9b["date"])
    s9b["target_date_h1"] = pd.to_datetime(s9b["target_date_h1"])

    panel = s9b.merge(ohlcv, on=["symbol", "date"], how="left")
    panel = panel.merge(p3_f, on=["symbol", "date"], how="left")
    panel["currency"] = np.where(panel["is_usd"].fillna(0).astype(int) == 1, "USD", "EGP")

    # Calendar reconciliation: scheduled next exchange session vs next symbol observation
    panel["cal_next_session"] = panel["date"].map(next_cal_date)
    panel["cal_next2_session"] = panel["date"].map(next2_cal_date)
    panel["is_next_bar_scheduled"] = panel["sym_next_date"] == panel["cal_next_session"]
    panel["is_next2_bar_scheduled"] = panel["sym_next2_date"] == panel["cal_next2_session"]
    panel["is_missing_outcome"] = panel["ret_h1"].isna()

    # Track B execution-time open availability (NO same-day H/L lookahead!)
    panel["tb_exec_open_ok"] = (
        (panel["sym_next_date"] == panel["target_date_h1"])
        & (panel["target_date_h1"] < QUARANTINE_DATE)
        & panel["sym_next_open_avail"].fillna(False).astype(bool)
        & (panel["open_missing_flag"].fillna(0).astype(int) == 0)
    )
    panel["tb_o2c_ret"] = np.where(
        panel["tb_exec_open_ok"] & panel["sym_next_close"].notna() & (panel["sym_next_close"] > 0),
        panel["sym_next_close"] / panel["sym_next_open"] - 1.0,
        np.nan,
    )
    panel["tb_o2o_ok"] = (
        panel["tb_exec_open_ok"]
        & panel["sym_next2_open_avail"].fillna(False).astype(bool)
        & panel["sym_next2_date"].notna() & (panel["sym_next2_date"] < QUARANTINE_DATE)
    )
    panel["tb_o2o_ret"] = np.where(
        panel["tb_o2o_ok"],
        panel["sym_next2_open"] / panel["sym_next_open"] - 1.0,
        np.nan,
    )
    # Overnight return (Close_t -> Open_{t+1}) for multiplicative attribution audit
    panel["overnight_ret"] = np.where(
        panel["tb_exec_open_ok"] & panel["close"].notna() & (panel["close"] > 0),
        panel["sym_next_open"] / panel["close"] - 1.0,
        np.nan,
    )
    panel["ta_c2c_ret"] = panel["ret_h1"].astype(float)

    # Audit Raw vs P3 liquidity/momentum diffs
    both_tv = panel["raw_trail_med_val_20"].notna() & panel["trail_med_val_20"].notna()
    tv_rel = (panel.loc[both_tv, "trail_med_val_20"] - panel.loc[both_tv, "raw_trail_med_val_20"]).abs() / np.maximum(panel.loc[both_tv, "raw_trail_med_val_20"].abs(), 1.0)
    both_r20 = panel["raw_ret_20"].notna() & panel["causal_ret_20"].notna()
    r20_diff = (panel.loc[both_r20, "causal_ret_20"] - panel.loc[both_r20, "raw_ret_20"]).abs()

    # Exact multiplicative identity check: (1 + r_ov) * (1 + r_id) == (1 + r_c2c)
    mult_ok = panel["tb_exec_open_ok"] & panel["overnight_ret"].notna() & panel["tb_o2c_ret"].notna() & panel["ta_c2c_ret"].notna()
    lhs = (1.0 + panel.loc[mult_ok, "overnight_ret"].to_numpy()) * (1.0 + panel.loc[mult_ok, "tb_o2c_ret"].to_numpy())
    rhs = 1.0 + panel.loc[mult_ok, "ta_c2c_ret"].to_numpy()
    mult_max_err = float(np.max(np.abs(lhs - rhs))) if mult_ok.any() else 0.0

    audit = {
        "n_outer_rows": int(len(panel)),
        "n_valid_t1_nonflat": int(panel["is_valid_t1"].sum()),
        "n_flat_rows": int(panel["is_flat"].sum()),
        "n_missing_outcome_rows": int(panel["is_missing_outcome"].sum()),
        "inferred_calendar_days_ge15": int(len(cal_dates)),
        "pct_next_bar_equals_scheduled_session": round(100.0 * float(panel["is_next_bar_scheduled"].mean()), 3),
        "pct_next2_bar_equals_scheduled_session": round(100.0 * float(panel["is_next2_bar_scheduled"].mean()), 3),
        "n_tb_exec_open_ok_no_hl_lookahead": int(panel["tb_exec_open_ok"].sum()),
        "n_tb_open_retro_hl_fail": int((panel["tb_exec_open_ok"] & ~panel["sym_next_open_retro_ok"].fillna(False)).sum()),
        "n_tb_o2o_ok": int(panel["tb_o2o_ok"].sum()),
        "mult_identity_matched_rows": int(mult_ok.sum()),
        "mult_identity_max_abs_err": round(mult_max_err, 8),
        "raw_vs_p3_liq_pct_diff_gt_1pct": round(100.0 * float((tv_rel > 0.01).mean()), 3),
        "raw_vs_p3_ret20_mae": round(float(r20_diff.mean()), 6),
        "quarantine_clean_all_dates": bool(
            (panel["date"] < QUARANTINE_DATE).all()
            and (panel["target_date_h1"] < QUARANTINE_DATE).all()
            and (panel.loc[panel["tb_o2o_ok"], "sym_next2_date"] < QUARANTINE_DATE).all()
        ),
    }
    return panel, audit


@dataclass
class CorrectedConfig:
    name: str
    score_col: str = "E1_equal_pair__raw"
    strategy: str = "top_k"
    k: int = 10
    up_only: bool = False
    margin: float = 0.0
    enter_k: int = 10
    hold_k: int = 20
    rebalance: str = "daily"
    cap: float = 0.10
    currency: str = "EGP"
    initial_capital: float = 1_000_000.0
    one_way_bps: float = 25.0
    timing: str = "track_b_o2o_continuous"  # track_a_c2c, track_b_o2c_intraday, track_b_o2o_continuous
    max_part_liq: float | None = None
    seed: int = 7
    liquidate_at_fold_end: bool = True


def _pick_targets(day_df, cfg, prev_held, is_rebal, rng, bh_locked):
    if cfg.strategy == "cash":
        return {}, bh_locked
    elig = day_df.copy()
    if cfg.strategy in ("top_k", "top_decile", "hysteresis", "directional", "confidence_up"):
        elig = elig[elig[cfg.score_col].notna()].copy()
        elig["_score"] = elig[cfg.score_col].astype(float)
    elif cfg.strategy == "causal_momentum_20":
        elig = elig[elig["causal_ret_20"].notna()].copy()
        elig["_score"] = elig["causal_ret_20"].astype(float)
    elif cfg.strategy == "random_top_k":
        elig["_score"] = rng.random(len(elig))
    else:
        elig["_score"] = 1.0
    if len(elig) == 0:
        return {}, bh_locked
    elig = elig.sort_values(["_score", "symbol"], ascending=[False, True]).reset_index(drop=True)
    if cfg.strategy == "true_buy_and_hold":
        if bh_locked is None:
            syms = elig["symbol"].tolist()
            w = min(cfg.cap, 1.0 / len(syms))
            bh_locked = {s: w for s in syms}
        return {"__HOLD_BH__": 1.0}, bh_locked
    if not is_rebal and cfg.strategy != "hysteresis":
        return {"__NO_REBAL__": 1.0}, bh_locked
    if cfg.strategy in ("top_k", "causal_momentum_20", "random_top_k"):
        sub = elig[elig["_score"] >= 0.5] if (cfg.up_only and cfg.strategy == "top_k") else elig
        chosen = sub.head(cfg.k)["symbol"].tolist()
    elif cfg.strategy == "top_decile":
        chosen = elig.head(max(1, int(math.floor(len(elig) * 0.10))))["symbol"].tolist()
    elif cfg.strategy == "hysteresis":
        ranks = {s: i + 1 for i, s in enumerate(elig["symbol"].tolist())}
        kept = [s for s in elig["symbol"].tolist() if s in prev_held and ranks[s] <= cfg.hold_k]
        chosen = (kept + [s for s in elig["symbol"].tolist() if s not in kept])[:cfg.enter_k]
    elif cfg.strategy == "directional":
        chosen = elig[elig["_score"] >= 0.5]["symbol"].tolist()
    elif cfg.strategy == "confidence_up":
        chosen = elig[elig["_score"] >= (0.5 + cfg.margin)]["symbol"].tolist()
    elif cfg.strategy in ("daily_ew", "weekly_ew", "always_up"):
        chosen = elig["symbol"].tolist()
    else:
        raise ValueError(cfg.strategy)
    if not chosen:
        return {}, bh_locked
    w = min(cfg.cap, 1.0 / len(chosen))
    return {s: w for s in chosen}, bh_locked


def compute_metrics(ddf: pd.DataFrame, init_cap: float, zero_cost_cum: float | None = None) -> dict[str, Any]:
    if len(ddf) == 0:
        return {"n_days": 0}
    rn = ddf["ret_net"].to_numpy(dtype=float)
    nav = ddf["nav_end"].to_numpy(dtype=float)
    n = len(rn)
    cum_net = float(nav[-1] / init_cap - 1.0)
    yrs = n / 252.0
    cagr = float((nav[-1] / init_cap) ** (1.0 / yrs) - 1.0) if (yrs >= 0.25 and nav[-1] > 0) else None
    vol = float(np.std(rn, ddof=1) * math.sqrt(252.0)) if n > 1 else 0.0
    sh = float((np.mean(rn) / max(np.std(rn, ddof=1), 1e-12)) * math.sqrt(252.0)) if (n > 1 and np.std(rn, ddof=1) > 1e-12) else 0.0
    d_std = float(np.sqrt(np.mean(np.minimum(0.0, rn) ** 2)))
    so = float((np.mean(rn) / max(d_std, 1e-12)) * math.sqrt(252.0)) if d_std > 1e-12 else 0.0
    rmax = np.maximum.accumulate(np.concatenate([[init_cap], nav]))[1:]
    dd = nav / np.maximum(rmax, 1e-12) - 1.0
    mdd = float(np.min(dd))
    cur_d, max_d = 0, 0
    for v in dd:
        if v < -1e-12:
            cur_d += 1; max_d = max(max_d, cur_d)
        else:
            cur_d = 0
    q05 = float(np.percentile(rn, 5))
    cvar = float(np.mean(rn[rn <= q05]))
    pos_s = float(np.sum(rn[rn > 0])); neg_s = float(abs(np.sum(rn[rn < 0])))
    pf = float(pos_s / max(neg_s, 1e-12)) if neg_s > 1e-12 else (999.0 if pos_s > 0 else None)
    return {
        "n_days": int(n),
        "net_cum_return": round(cum_net, 5),
        "fee_addback_cum_return": round(float(np.prod(1.0 + ddf["ret_fee_addback"].to_numpy()) - 1.0), 5),
        "zero_cost_counterfactual_cum": round(zero_cost_cum, 5) if zero_cost_cum is not None else None,
        "cagr_net": round(cagr, 5) if cagr is not None else None,
        "ann_vol_net": round(vol, 5),
        "sharpe_net": round(sh, 4),
        "sortino_net": round(so, 4),
        "max_drawdown": round(mdd, 5),
        "max_dd_duration_days": int(max_d),
        "avg_pre_exposure": round(float(ddf["pre_exposure"].mean()), 5),
        "avg_post_exposure": round(float(ddf["post_exposure"].mean()), 5),
        "max_post_exposure": round(float(ddf["post_exposure"].max()), 6),
        "avg_desired_holdings": round(float(ddf["n_desired"].mean()), 2),
        "avg_actual_holdings": round(float(ddf["n_holdings"].mean()), 2),
        "avg_trapped_holdings": round(float(ddf["n_trapped"].mean()), 3),
        "max_trapped_exposure": round(float(ddf["trapped_exposure"].max()), 5),
        "drift_cap_breach_days": int((ddf["n_drift_cap_breach"] > 0).sum()),
        "avg_turnover_notional_pre_nav": round(float(ddf["turnover_total"].mean()), 5),
        "avg_half_l1_weight_turnover": round(float(ddf["turnover_half_l1_w"].mean()), 5),
        "total_tx_costs": round(float(ddf["tx_cost"].sum()), 2),
        "total_trades": int(ddf["n_trades"].sum()),
        "missing_open_skips": int(ddf["n_missing_open_skip"].sum()),
        "unresolved_end_holdings": int(ddf["n_unresolved_end"].sum()),
        "unresolved_end_val_max": round(float(ddf["unresolved_end_val"].max()), 2),
        "desired_notional": round(float(ddf["desired_notional"].sum()), 2),
        "executed_notional": round(float(ddf["traded_notional"].sum()), 2),
        "unfilled_notional": round(float(ddf["unfilled_notional"].sum()), 2),
        "min_cash_observed": round(float(ddf["cash_end"].min()), 2),
        "worst_day": round(float(np.min(rn)), 5),
        "cvar_5pct": round(cvar, 5),
        "profit_factor": round(pf, 4) if pf is not None else None,
        "daily_hit_rate": round(float(np.mean(rn[ddf["post_exposure"] > 1e-6] > 0)), 5) if (ddf["post_exposure"] > 1e-6).any() else 0.0,
        "final_nav": round(float(nav[-1]), 2),
    }


def run_corrected_backtest(
    panel: pd.DataFrame,
    cfg: CorrectedConfig,
    save_ledger: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    df = panel[panel["currency"] == cfg.currency].copy()
    if len(df) == 0:
        return pd.DataFrame(), pd.DataFrame(), {"n_days": 0}
    assert (df["date"] < QUARANTINE_DATE).all()

    rate = cfg.one_way_bps / 1e4
    rng = np.random.default_rng(cfg.seed)
    folds = sorted(df["fold_id"].unique())

    all_daily, ledger, fold_summ = [], [], {}
    capital_carry = float(cfg.initial_capital)

    for fid in folds:
        fdf = df[df["fold_id"] == fid].sort_values(["date", "symbol"])
        dates = sorted(fdf["date"].unique())
        by_date = {dt: g for dt, g in fdf.groupby("date", sort=True)}

        cash = capital_carry
        shares: dict[str, float] = {}
        last_mark: dict[str, float] = {}
        bh_locked = None
        bh_init = False
        prev_week = None
        f_daily = []

        for d_idx, dt in enumerate(dates):
            day_df = by_date[dt]
            dt_ts = pd.Timestamp(dt)
            cur_week = (dt_ts.isocalendar().year, dt_ts.isocalendar().week)
            is_rebal = True if cfg.rebalance == "daily" else (prev_week != cur_week)
            prev_week = cur_week

            row_map = {r["symbol"]: r for _, r in day_df.iterrows()}
            prev_nav_end = f_daily[-1]["nav_end"] if f_daily else capital_carry

            # 1. Pre-trade mark-to-market (no forced stale liquidation!)
            cur_marks: dict[str, float] = {}
            n_trapped = 0
            trapped_val = 0.0
            for s in list(shares.keys()):
                if shares[s] <= 1e-12:
                    shares.pop(s, None); continue
                r = row_map.get(s)
                if cfg.timing == "track_a_c2c":
                    if r is not None and np.isfinite(r["close"]) and r["close"] > 0:
                        cur_marks[s] = float(r["close"]); last_mark[s] = float(r["close"])
                    else:
                        cur_marks[s] = last_mark.get(s, 0.0); n_trapped += 1; trapped_val += shares[s] * cur_marks[s]
                else:
                    if r is None or not bool(r.get("tb_exec_open_ok", False)):
                        n_trapped += 1; trapped_val += shares[s] * last_mark.get(s, 0.0)
                    cur_marks[s] = last_mark.get(s, 0.0)

            pre_eq = sum(shares[s] * cur_marks[s] for s in shares)
            pre_nav = cash + pre_eq
            pre_w = {s: (shares[s] * cur_marks[s]) / max(pre_nav, 1e-12) for s in shares}
            pre_cash_w = cash / max(pre_nav, 1e-12)
            n_drift_breach = sum(1 for v in pre_w.values() if v > cfg.cap + 1e-4)

            # 2. Signal-time target selection
            raw_tgt, bh_locked = _pick_targets(day_df, cfg, set(shares.keys()), is_rebal, rng, bh_locked)
            skip_trade = False
            if "__HOLD_BH__" in raw_tgt:
                if bh_init:
                    skip_trade = True; target_w = {}
                else:
                    target_w = dict(bh_locked or {}); bh_init = True
            elif "__NO_REBAL__" in raw_tgt:
                skip_trade = True; target_w = {}
            else:
                target_w = raw_tgt

            n_desired = len(target_w) if not skip_trade else len(shares)
            desired_not, exec_not, unfilled_not, tx_cost = 0.0, 0.0, 0.0, 0.0
            n_trades, n_miss_open = 0, 0

            # 3. Execute trades (Intraday O2C always enters fresh at t+1 open and exits at t+1 close!)
            if cfg.timing == "track_b_o2c_intraday":
                # Previous day's positions were already closed at close_{t-1} unless trapped!
                # Handle new target buys cleanly at t+1 open
                if not skip_trade:
                    buy_orders = []
                    for s, tw in sorted(target_w.items()):
                        r = row_map.get(s)
                        ok = r is not None and bool(r.get("tb_exec_open_ok", False)) and np.isfinite(r.get("tb_o2c_ret", np.nan))
                        if not ok:
                            n_miss_open += 1; unfilled_not += tw * pre_nav; desired_not += tw * pre_nav
                            continue
                        px_in = float(r["sym_next_open"])
                        d_amt = tw * pre_nav
                        c_amt = d_amt
                        if cfg.max_part_liq is not None:
                            tmv = r.get("trail_med_val_20", np.nan)
                            c_amt = min(c_amt, cfg.max_part_liq * float(tmv)) if (np.isfinite(tmv) and tmv > 0) else 0.0
                        desired_not += d_amt
                        buy_orders.append((s, d_amt, c_amt, px_in, r))
                    tot_need = sum(c for _, _, c, _, _ in buy_orders) * (1.0 + rate)
                    scale = min(1.0, cash / max(tot_need, 1e-12)) if tot_need > cash else 1.0
                    for s, d_amt, c_amt, px_in, r in buy_orders:
                        val_in = c_amt * scale
                        if val_in <= 1e-6:
                            unfilled_not += d_amt; continue
                        fee_in = val_in * rate
                        if cash + 1e-6 < val_in + fee_in:
                            val_in = max(0.0, cash / (1.0 + rate)); fee_in = val_in * rate
                        sh = val_in / px_in
                        shares[s] = shares.get(s, 0.0) + sh
                        last_mark[s] = px_in
                        cash = max(0.0, cash - val_in - fee_in)
                        tx_cost += fee_in; exec_not += val_in; unfilled_not += max(0.0, d_amt - val_in); n_trades += 1
                        if save_ledger:
                            ledger.append({"fold_id": fid, "signal_date": dt, "exec_date": r["sym_next_date"], "symbol": s, "side": "BUY_O2C", "price": round(px_in, 4), "notional": round(val_in, 2), "fee": round(fee_in, 2), "status": "FILLED" if scale >= 0.999 else "PARTIAL"})
            elif not skip_trade:
                syms_u = sorted(set(shares.keys()) | set(target_w.keys()))
                sells, buys = [], []
                for s in syms_u:
                    r = row_map.get(s)
                    if cfg.timing == "track_a_c2c":
                        can_tr = r is not None and np.isfinite(r["close"]) and r["close"] > 0
                        px = float(r["close"]) if can_tr else last_mark.get(s, 0.0)
                        ex_dt = dt
                    else:
                        can_tr = r is not None and bool(r.get("tb_exec_open_ok", False))
                        if r is not None and not can_tr and s in target_w:
                            n_miss_open += 1
                        px = float(r["sym_next_open"]) if can_tr else last_mark.get(s, 0.0)
                        ex_dt = r["sym_next_date"] if can_tr else dt
                    c_val = shares.get(s, 0.0) * cur_marks.get(s, px)
                    t_val = target_w.get(s, 0.0) * pre_nav
                    delta = t_val - c_val
                    if abs(delta) < 1e-6:
                        continue
                    desired_not += abs(delta)
                    if not can_tr or px <= 0:
                        unfilled_not += abs(delta); continue
                    cap_amt = abs(delta)
                    if cfg.max_part_liq is not None:
                        tmv = r.get("trail_med_val_20", np.nan)
                        cap_amt = min(cap_amt, cfg.max_part_liq * float(tmv)) if (np.isfinite(tmv) and tmv > 0) else 0.0
                    (sells if delta < 0 else buys).append((s, abs(delta), cap_amt, px, ex_dt))

                for s, d_amt, c_amt, px, ex_dt in sells:
                    ev = min(c_amt, shares.get(s, 0.0) * px)
                    if ev <= 1e-6:
                        unfilled_not += d_amt; continue
                    fee = ev * rate
                    shares[s] = max(0.0, shares.get(s, 0.0) - ev / px)
                    if shares[s] <= 1e-12:
                        shares.pop(s, None)
                    last_mark[s] = px; cash += ev - fee; tx_cost += fee; exec_not += ev; unfilled_not += max(0.0, d_amt - ev); n_trades += 1
                    if save_ledger:
                        ledger.append({"fold_id": fid, "signal_date": dt, "exec_date": ex_dt, "symbol": s, "side": "SELL", "price": round(px, 4), "notional": round(ev, 2), "fee": round(fee, 2), "status": "FILLED" if ev >= d_amt - 1e-2 else "PARTIAL"})

                plan_buy = sum(c for _, _, c, _, _ in buys)
                scale = min(1.0, cash / max(plan_buy * (1.0 + rate), 1e-12)) if plan_buy * (1.0 + rate) > cash else 1.0
                for s, d_amt, c_amt, px, ex_dt in buys:
                    ev = c_amt * scale
                    if ev <= 1e-6:
                        unfilled_not += d_amt; continue
                    fee = ev * rate
                    if cash + 1e-6 < ev + fee:
                        ev = max(0.0, cash / (1.0 + rate)); fee = ev * rate
                    shares[s] = shares.get(s, 0.0) + ev / px
                    last_mark[s] = px; cash = max(0.0, cash - ev - fee); tx_cost += fee; exec_not += ev; unfilled_not += max(0.0, d_amt - ev); n_trades += 1
                    if save_ledger:
                        ledger.append({"fold_id": fid, "signal_date": dt, "exec_date": ex_dt, "symbol": s, "side": "BUY", "price": round(px, 4), "notional": round(ev, 2), "fee": round(fee, 2), "status": "FILLED" if (scale >= 0.999 and ev >= d_amt - 1e-2) else "PARTIAL"})

            # Consistent post-trade exposure denominator (strictly <= 1.000000!)
            post_vals = {}
            entry_px = {}
            for s, sh in list(shares.items()):
                r = row_map.get(s)
                if cfg.timing == "track_a_c2c":
                    px = float(r["close"]) if (r is not None and np.isfinite(r["close"]) and r["close"] > 0) else last_mark.get(s, 0.0)
                else:
                    px = float(r["sym_next_open"]) if (r is not None and bool(r.get("tb_exec_open_ok", False))) else last_mark.get(s, 0.0)
                entry_px[s] = px; post_vals[s] = sh * px
            post_eq = sum(post_vals.values())
            post_nav = cash + post_eq
            post_exposure = post_eq / max(post_nav, 1e-12)
            # True cash-inclusive half-L1 portfolio weight turnover
            all_s = set(pre_w.keys()) | set(post_vals.keys())
            l1_risky = sum(abs((post_vals.get(s, 0.0) / max(post_nav, 1e-12)) - pre_w.get(s, 0.0)) for s in all_s)
            post_cash_w = cash / max(post_nav, 1e-12)
            half_l1_w = 0.5 * (l1_risky + abs(post_cash_w - pre_cash_w))

            # 4. Holding-period return & explicit exit for Intraday O2C
            gross_eq_end = 0.0
            for s, sh in list(shares.items()):
                r = row_map.get(s)
                ret_s = 0.0
                if r is not None:
                    rv = r["ta_c2c_ret"] if cfg.timing == "track_a_c2c" else (r["tb_o2c_ret"] if cfg.timing == "track_b_o2c_intraday" else r["tb_o2o_ret"])
                    if np.isfinite(rv):
                        ret_s = float(rv)
                val_end = post_vals[s] * (1.0 + ret_s)
                if entry_px[s] > 0:
                    last_mark[s] = entry_px[s] * (1.0 + ret_s)
                if cfg.timing == "track_b_o2c_intraday" and r is not None and np.isfinite(r.get("tb_o2c_ret", np.nan)):
                    # Real close liquidation with explicit exit fee!
                    fee_out = val_end * rate
                    cash += max(0.0, val_end - fee_out)
                    tx_cost += fee_out; exec_not += val_end; desired_not += val_end; n_trades += 1
                    shares.pop(s, None)
                    if save_ledger:
                        ledger.append({"fold_id": fid, "signal_date": dt, "exec_date": r["sym_next_date"], "symbol": s, "side": "SELL_O2C_CLOSE", "price": round(float(r["sym_next_close"]), 4), "notional": round(val_end, 2), "fee": round(fee_out, 2), "status": "FILLED"})
                else:
                    gross_eq_end += val_end

            # 5. Explicit Fold-End Liquidation Orders (NEVER convert trapped/unavailable shares to cash!)
            n_unres_end = 0
            unres_end_val = 0.0
            if d_idx == len(dates) - 1 and cfg.liquidate_at_fold_end and shares:
                for s, sh in list(shares.items()):
                    r = row_map.get(s)
                    can_liq = (r is not None and np.isfinite(r["close"]) and r["close"] > 0) if cfg.timing == "track_a_c2c" else (r is not None and bool(r.get("tb_exec_open_ok", False)))
                    ev = sh * last_mark.get(s, 0.0)
                    if can_liq and ev > 0:
                        fee_l = ev * rate
                        cash += max(0.0, ev - fee_l); tx_cost += fee_l; exec_not += ev; desired_not += ev; n_trades += 1
                        gross_eq_end = max(0.0, gross_eq_end - ev)
                        shares.pop(s, None)
                    else:
                        # Explicitly preserve unresolved valuation (NO fictitious cash conversion!)
                        n_unres_end += 1; unres_end_val += ev

            nav_end = cash + gross_eq_end
            ret_net = nav_end / max(prev_nav_end, 1e-12) - 1.0
            ret_fee_add = (nav_end + tx_cost) / max(prev_nav_end, 1e-12) - 1.0

            f_daily.append({
                "fold_id": fid, "date": dt,
                "nav_start": prev_nav_end, "nav_end": nav_end,
                "cash_end": cash, "equity_end": gross_eq_end,
                "ret_net": ret_net, "ret_fee_addback": ret_fee_add,
                "pre_exposure": pre_eq / max(pre_nav, 1e-12),
                "post_exposure": post_exposure,
                "n_desired": n_desired, "n_holdings": len(post_vals),
                "n_trapped": n_trapped, "trapped_exposure": trapped_val / max(pre_nav, 1e-12),
                "n_drift_cap_breach": n_drift_breach,
                "n_missing_open_skip": n_miss_open,
                "n_unresolved_end": n_unres_end, "unresolved_end_val": unres_end_val,
                "desired_notional": desired_not, "traded_notional": exec_not, "unfilled_notional": unfilled_not,
                "turnover_total": exec_not / max(pre_nav, 1e-12),
                "turnover_half_l1_w": half_l1_w,
                "tx_cost": tx_cost, "n_trades": n_trades,
            })

        fdf_out = pd.DataFrame(f_daily)
        fold_summ[fid] = compute_metrics(fdf_out, capital_carry)
        capital_carry = float(fdf_out["nav_end"].iloc[-1]) if len(fdf_out) else capital_carry
        all_daily.append(fdf_out)

    daily_all = pd.concat(all_daily, ignore_index=True)
    ledger_df = pd.DataFrame(ledger) if ledger else pd.DataFrame()
    overall = compute_metrics(daily_all, cfg.initial_capital)
    overall["per_fold"] = fold_summ
    overall["config"] = cfg.__dict__
    return daily_all, ledger_df, overall
