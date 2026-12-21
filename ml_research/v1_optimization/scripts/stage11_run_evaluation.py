"""
Stage 11 (11A + 11B + 11C) — Corrected Financial Head-to-Head, Attribution & Final Comparison.

Uses ONLY stage11a_corrected_engine.py (never overwrites Stage 10!), Stage 9B flat-inclusive
outer predictions (97,665 rows), and Stage 11B reconstructed flat-inclusive V1 & V2.1 references.
Zero retraining, zero Optuna, CPU-only, single-threaded BLAS/OMP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import psutil

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage11a_corrected_engine import (
    CorrectedConfig,
    QUARANTINE_DATE,
    load_corrected_panel,
    run_corrected_backtest,
)

ROOT = Path(r"c:\Users\bisoi\Downloads\egx_live_api (4)\egx_live_api")
OPT_DIR = ROOT / "ml_research" / "v1_optimization"
S11_DIR = OPT_DIR / "experiments" / "stage11"
MANIFEST_DIR = OPT_DIR / "manifests"
S11_DIR.mkdir(parents=True, exist_ok=True)
PHASE_A_SNAPSHOT = ROOT / "ml_research" / "live_verification" / "snapshots" / "phaseA_active_2026-12-20_101917.json"
PHASE_A_EXPECTED_SHA = "6e68d9a7bbfeff4158036eee144a70c1edae5d41ef52849c5f72f26dc96064c7"
SEED = 7


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_361() -> dict:
    m = json.loads((MANIFEST_DIR / "approved_current_state_manifest.json").read_text(encoding="utf-8"))
    checked, missing, mismatched = 0, [], []
    for _, items in m["files"].items():
        for it in items:
            fp = ROOT / it["path"]
            if not fp.exists():
                missing.append(it["path"]); continue
            checked += 1
            if sha256_file(fp).lower() != it["sha256"].lower():
                mismatched.append(it["path"])
    return {"verified_at_utc": datetime.now(timezone.utc).isoformat(), "total_expected": m["total_files"], "checked": checked, "missing_count": len(missing), "mismatched_count": len(mismatched), "all_passed": len(missing) == 0 and len(mismatched) == 0}


def hw_snap(label: str) -> dict:
    vm = psutil.virtual_memory()
    gpu = "unavailable"
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], text=True, timeout=5).strip()
    except Exception:
        pass
    return {"label": label, "cairo_time": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(), "ram_avail_gb": round(vm.available / 1e9, 2), "ram_used_pct": vm.percent, "gpu": gpu, "cpu_temp": "UNMONITORED"}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals); order = np.argsort(pvals); adj = [0.0] * m; rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx]); rmax = max(rmax, val); adj[idx] = round(float(rmax), 6)
    return adj


def paired_boot(da: pd.DataFrame, db: pd.DataFrame, block_len: int = 5, n_boot: int = 1000, seed: int = SEED) -> dict:
    m = da[["date", "ret_net", "turnover_total"]].merge(db[["date", "ret_net", "turnover_total"]], on="date", suffixes=("_a", "_b"))
    ra, rb = m["ret_net_a"].to_numpy(float), m["ret_net_b"].to_numpy(float)
    diff = ra - rb; n = len(diff)
    rng = np.random.default_rng(seed + block_len)
    nb = math.ceil(n / block_len); ms = max(1, n - block_len + 1); off = np.arange(block_len)
    dm = np.empty(n_boot); dsh = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, ms, size=nb)
        idx = (st[:, None] + off[None, :]).ravel()[:n]
        a_s, b_s = ra[idx], rb[idx]
        dm[i] = np.mean(a_s - b_s)
        dsh[i] = ((np.mean(a_s) / max(np.std(a_s, ddof=1), 1e-12)) - (np.mean(b_s) / max(np.std(b_s, ddof=1), 1e-12))) * math.sqrt(252.0)
    p_sm = float(min(1.0, (2.0 * min(np.sum(dm <= 0.0), np.sum(dm >= 0.0)) + 1.0) / (n_boot + 1.0)))
    return {
        "n_days": int(n), "block_len_days": block_len, "n_boot": n_boot,
        "obs_mean_daily_diff_bps": round(float(np.mean(diff)) * 1e4, 3),
        "ci95_bps": [round(float(np.percentile(dm, 2.5)) * 1e4, 3), round(float(np.percentile(dm, 97.5)) * 1e4, 3)],
        "p_raw": round(p_sm, 6),
        "obs_sharpe_diff": round(float(((np.mean(ra) / max(np.std(ra, ddof=1), 1e-12)) - (np.mean(rb) / max(np.std(rb, ddof=1), 1e-12))) * math.sqrt(252.0)), 4),
        "obs_turnover_diff": round(float(np.mean(m["turnover_total_a"] - m["turnover_total_b"])), 5),
    }


def strip_pf(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("per_fold", "config")}


def run_with_zero_cf(panel: pd.DataFrame, cfg: CorrectedConfig, save_ledger: bool = False):
    ddf, ldf, res = run_corrected_backtest(panel, cfg, save_ledger=save_ledger)
    z_cfg = CorrectedConfig(**{**cfg.__dict__, "one_way_bps": 0.0, "name": cfg.name + "_0bps"})
    _, _, z_res = run_corrected_backtest(panel, z_cfg, save_ledger=False)
    res["zero_cost_counterfactual_cum"] = z_res["net_cum_return"]
    res["zero_cost_counterfactual_sharpe"] = z_res["sharpe_net"]
    return ddf, ldf, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if not args.pilot and not args.full:
        args.full = True

    t0 = time.time()
    hw_log = [hw_snap("start")]
    cairo = datetime.now(ZoneInfo("Africa/Cairo"))
    assert cairo.hour < 14 or (cairo.hour == 14 and cairo.minute < 10), f"Past checkpoint: {cairo}"
    pre_361 = verify_361()
    assert pre_361["all_passed"]
    pa_file_sha = sha256_file(PHASE_A_SNAPSHOT)
    pa_doc = json.loads(PHASE_A_SNAPSHOT.read_text(encoding="utf-8"))
    pa_saved = pa_doc.pop("snapshot_sha256")
    pa_recomp = hashlib.sha256(json.dumps(pa_doc, sort_keys=True).encode("utf-8")).hexdigest()
    assert pa_recomp == PHASE_A_EXPECTED_SHA == pa_saved

    print("[Stage 11] Loading corrected panel (Stage 11A) + flat-inclusive V1/V2.1 refs (Stage 11B) ...", flush=True)
    panel, panel_audit = load_corrected_panel(ROOT)
    print(f"  Panel: {panel_audit['n_outer_rows']} rows | mult_err={panel_audit['mult_identity_max_abs_err']} | raw_vs_p3_liq_gt1pct={panel_audit['raw_vs_p3_liq_pct_diff_gt_1pct']}%", flush=True)

    # Merge flat-inclusive reconstructed V1 & V2.1 predictions
    v1_fi = pd.read_parquet(S11_DIR / "stage11b_v1_retrained_flat_incl.parquet")
    v2_fi = pd.read_parquet(S11_DIR / "stage11b_v21_e1b_flat_incl.parquet")
    v1_fi["date"] = pd.to_datetime(v1_fi["trade_date"]); v1_fi["target_date_h1"] = pd.to_datetime(v1_fi["target_obs_date"])
    v2_fi["date"] = pd.to_datetime(v2_fi["trade_date"]); v2_fi["target_date_h1"] = pd.to_datetime(v2_fi["target_obs_date"])
    mk = ["fold_id", "symbol", "date", "target_date_h1"]
    panel = panel.merge(v1_fi[mk + ["V1_retrained_raw", "V1_retrained_cal"]], on=mk, how="left")
    panel = panel.merge(v2_fi[mk + ["V21_E1b_raw", "V21_E1b_cal"]], on=mk, how="left")

    # Common prediction-time eligible cohort (NO future-flat filtering!)
    common_mask = (
        panel["E1_equal_pair__raw"].notna()
        & panel["V1_retrained_cal"].notna()
        & panel["V21_E1b_cal"].notna()
        & (panel["currency"] == "EGP")
    )
    common_panel = panel[common_mask].copy()
    print(f"  Common prediction-time EGP cohort: {len(common_panel)} rows (flat={int(common_panel['is_flat'].sum())}, miss={int(common_panel['is_missing_outcome'].sum())})", flush=True)

    # Pilot: WF-1 E1_raw Top-10 across all 3 corrected tracks
    wf1 = panel[panel["fold_id"] == "WF-1"].copy()
    pilot_out = {}
    for tm in ("track_b_o2o_continuous", "track_b_o2c_intraday", "track_a_c2c"):
        ddf, ldf, res = run_with_zero_cf(wf1, CorrectedConfig(f"pilot_{tm}", timing=tm, one_way_bps=25.0), save_ledger=True)
        assert res["max_post_exposure"] <= 1.00001, f"Post exposure > 1: {res['max_post_exposure']}"
        assert res["min_cash_observed"] >= -1e-6
        pilot_out[tm] = {"net_cum": res["net_cum_return"], "zero_cost_cum": res["zero_cost_counterfactual_cum"], "fee_addback_cum": res["fee_addback_cum_return"], "max_post_exp": res["max_post_exposure"], "avg_holdings": res["avg_actual_holdings"], "avg_trapped": res["avg_trapped_holdings"], "unres_end": res["unresolved_end_holdings"], "half_l1_w_tov": res["avg_half_l1_weight_turnover"], "sample_ledger": ldf.head(6).astype(str).to_dict(orient="records") if len(ldf) else []}
        print(f"  [PILOT {tm:23s}] net={res['net_cum_return']:+.4f} 0bps={res['zero_cost_counterfactual_cum']:+.4f} max_post_exp={res['max_post_exposure']:.5f} hold={res['avg_actual_holdings']:.1f} trap={res['avg_trapped_holdings']:.2f}", flush=True)
    if args.pilot:
        return

    # ── 1. Matched Overnight vs Intraday Attribution (signal-level, exact cohort) ──
    ok_attr = panel[(panel["currency"] == "EGP") & panel["tb_exec_open_ok"] & panel["overnight_ret"].notna() & panel["tb_o2c_ret"].notna() & panel["ta_c2c_ret"].notna()].copy()
    ok_attr["pct_rk"] = ok_attr.groupby("date")["E1_equal_pair__raw"].rank(pct=True, method="first")
    attr_out = {}
    for lbl, sub in [
        ("all_egp_matched", ok_attr),
        ("E1_raw_top_decile", ok_attr[ok_attr["pct_rk"] >= 0.90]),
        ("E1_raw_bottom_decile", ok_attr[ok_attr["pct_rk"] <= 0.10]),
        ("E1_raw_top10_daily", ok_attr.sort_values(["date", "E1_equal_pair__raw", "symbol"], ascending=[True, False, True]).groupby("date").head(10)),
    ]:
        ov_bps = float(sub["overnight_ret"].mean() * 1e4)
        id_bps = float(sub["tb_o2c_ret"].mean() * 1e4)
        cc_bps = float(sub["ta_c2c_ret"].mean() * 1e4)
        attr_out[lbl] = {"n": int(len(sub)), "overnight_mean_bps": round(ov_bps, 2), "intraday_mean_bps": round(id_bps, 2), "c2c_mean_bps": round(cc_bps, 2), "sum_ov_plus_id_bps": round(ov_bps + id_bps, 2), "overnight_share_of_c2c_pct": round(100.0 * ov_bps / cc_bps, 1) if abs(cc_bps) > 1e-6 else None}

    # ── 2. Fair Head-to-Head on Common Flat-Inclusive EGP Cohort (Track B O2O primary + O2C + Track A) ──
    print("[Stage 11] Running fair head-to-head matrix on common flat-inclusive EGP cohort ...", flush=True)
    models = [
        ("Opt_V1_E1_raw", "E1_equal_pair__raw"),
        ("Opt_V1_E1_platt", "E1_equal_pair__platt"),
        ("V21_E1b_cal", "V21_E1b_cal"),
        ("V1_retrained_cal", "V1_retrained_cal"),
    ]
    strats = [
        ("Daily_Top10", dict(strategy="top_k", k=10, rebalance="daily")),
        ("Weekly_Top10", dict(strategy="top_k", k=10, rebalance="weekly")),
        ("Hysteresis_10_20", dict(strategy="hysteresis", enter_k=10, hold_k=20)),
        ("Directional_UP", dict(strategy="directional")),
        ("UP_m015", dict(strategy="confidence_up", margin=0.015)),
        ("UP_m030", dict(strategy="confidence_up", margin=0.030)),
        ("UP_m050", dict(strategy="confidence_up", margin=0.050)),
    ]
    h2h = {}
    daily_o2o: dict[str, pd.DataFrame] = {}
    for tm in ("track_b_o2o_continuous", "track_b_o2c_intraday", "track_a_c2c"):
        h2h[tm] = {}
        for mname, mcol in models:
            h2h[tm][mname] = {}
            for sname, skw in strats:
                if tm == "track_b_o2c_intraday" and sname in ("UP_m030", "UP_m050"):
                    continue
                save_l = (tm == "track_b_o2o_continuous" and mname == "Opt_V1_E1_raw" and sname == "Weekly_Top10")
                ddf, ldf, res = run_with_zero_cf(common_panel, CorrectedConfig(f"{tm}_{mname}_{sname}", mcol, timing=tm, one_way_bps=25.0, **skw), save_ledger=save_l)
                h2h[tm][mname][sname] = strip_pf(res)
                if tm == "track_b_o2o_continuous":
                    daily_o2o[f"{mname}__{sname}"] = ddf
                if save_l:
                    ddf.to_parquet(S11_DIR / "opt_v1_e1_raw_weekly_o2o_daily.parquet", index=False)
                    if len(ldf):
                        ldf.to_parquet(S11_DIR / "opt_v1_e1_raw_weekly_o2o_ledger.parquet", index=False)
                if tm == "track_b_o2o_continuous" and sname == "Weekly_Top10":
                    res_pf = res["per_fold"]
                    h2h[tm][mname]["Weekly_Top10_per_fold"] = {k: {"net_cum": v["net_cum_return"], "sharpe": v["sharpe_net"], "mdd": v["max_drawdown"]} for k, v in res_pf.items()}

    # ── 3. Benchmarks on Identical Common Cohort (O2O & Track A) ──
    print("[Stage 11] Running corrected benchmarks + slippage/impact + liquidity sensitivities ...", flush=True)
    bms = {}
    for tm in ("track_b_o2o_continuous", "track_b_o2c_intraday", "track_a_c2c"):
        bms[tm] = {}
        for bname, bkw in [
            ("Cash", dict(strategy="cash")),
            ("True_BuyAndHold", dict(strategy="true_buy_and_hold")),
            ("Daily_EW", dict(strategy="daily_ew")),
            ("Weekly_EW", dict(strategy="weekly_ew", rebalance="weekly")),
            ("Causal_Mom20_Top10", dict(strategy="causal_momentum_20", k=10)),
        ]:
            ddf, _, r = run_with_zero_cf(common_panel, CorrectedConfig(f"bm_{tm}_{bname}", timing=tm, one_way_bps=25.0, **bkw))
            bms[tm][bname] = strip_pf(r)
            if tm == "track_b_o2o_continuous":
                daily_o2o[f"BM__{bname}"] = ddf
        if tm == "track_b_o2o_continuous":
            rr = [run_corrected_backtest(common_panel, CorrectedConfig(f"rnd_{sd}", strategy="random_top_k", k=10, timing=tm, one_way_bps=25.0, seed=sd))[2]["net_cum_return"] for sd in (7, 11, 17, 23, 29)]
            bms[tm]["Random_Top10_5seeds"] = {"seeds": [7, 11, 17, 23, 29], "mean": round(float(np.mean(rr)), 5), "median": round(float(np.median(rr)), 5), "min": round(float(np.min(rr)), 5), "max": round(float(np.max(rr)), 5)}

    # ── 4. Slippage/Impact (25/35/50 bps) & P3 Liquidity (5% cap @ 1M EGP) on O2O Weekly/Hyst ──
    cost_liq_sens = []
    for mname, mcol in [("Opt_V1_E1_raw", "E1_equal_pair__raw"), ("V21_E1b_cal", "V21_E1b_cal"), ("V1_retrained_cal", "V1_retrained_cal")]:
        for sname, skw in [("Weekly_Top10", dict(strategy="top_k", k=10, rebalance="weekly")), ("Hysteresis_10_20", dict(strategy="hysteresis", enter_k=10, hold_k=20))]:
            for bps in (25.0, 35.0, 50.0):
                _, _, r = run_corrected_backtest(common_panel, CorrectedConfig(f"sl_{mname}_{sname}_{bps}", mcol, timing="track_b_o2o_continuous", one_way_bps=bps, **skw))
                cost_liq_sens.append({"model": mname, "strategy": sname, "one_way_bps": bps, "liq_cap": None, "net_cum": r["net_cum_return"], "sharpe": r["sharpe_net"], "mdd": r["max_drawdown"], "unfilled_not": r["unfilled_notional"]})
            _, _, r_liq = run_corrected_backtest(common_panel, CorrectedConfig(f"liq_{mname}_{sname}", mcol, timing="track_b_o2o_continuous", one_way_bps=25.0, max_part_liq=0.05, **skw))
            cost_liq_sens.append({"model": mname, "strategy": sname, "one_way_bps": 25.0, "liq_cap": 0.05, "net_cum": r_liq["net_cum_return"], "sharpe": r_liq["sharpe_net"], "mdd": r_liq["max_drawdown"], "unfilled_not": r_liq["unfilled_notional"], "exec_not": r_liq["executed_notional"], "des_not": r_liq["desired_notional"]})

    # ── 5. Native Prediction-Time Universe Check (Track B O2O Weekly Top-10) ──
    native_check = {}
    for mname, mcol in models:
        sub_nat = panel[(panel["currency"] == "EGP") & panel[mcol].notna()].copy()
        _, _, r = run_with_zero_cf(sub_nat, CorrectedConfig(f"nat_{mname}", mcol, "top_k", k=10, rebalance="weekly", timing="track_b_o2o_continuous", one_way_bps=25.0))
        native_check[mname] = {"native_rows": int(len(sub_nat)), "flat_rows": int(sub_nat["is_flat"].sum()), **strip_pf(r)}

    # ── 6. Paired Multi-Day Block Bootstrap (block_5d, n_boot=1,000, Holm family=6) ──
    print("[Stage 11] Running paired day-block bootstrap (block_5d, Holm family=6) ...", flush=True)
    comps = [
        ("OptV1_Weekly_vs_V21_Weekly", "Opt_V1_E1_raw__Weekly_Top10", "V21_E1b_cal__Weekly_Top10"),
        ("OptV1_Hyst_vs_V21_Hyst", "Opt_V1_E1_raw__Hysteresis_10_20", "V21_E1b_cal__Hysteresis_10_20"),
        ("OptV1_Weekly_vs_V1_Weekly", "Opt_V1_E1_raw__Weekly_Top10", "V1_retrained_cal__Weekly_Top10"),
        ("OptV1_Weekly_vs_True_BH", "Opt_V1_E1_raw__Weekly_Top10", "BM__True_BuyAndHold"),
        ("V21_Weekly_vs_True_BH", "V21_E1b_cal__Weekly_Top10", "BM__True_BuyAndHold"),
        ("OptV1_Weekly_vs_OptV1_Platt_Weekly", "Opt_V1_E1_raw__Weekly_Top10", "Opt_V1_E1_platt__Weekly_Top10"),
    ]
    boot_rows = []
    for cname, ka, kb in comps:
        r = paired_boot(daily_o2o[ka], daily_o2o[kb], block_len=5, n_boot=1000, seed=SEED)
        r["comparison"] = cname
        boot_rows.append(r)
    adj = holm_adjust([x["p_raw"] for x in boot_rows])
    for i, x in enumerate(boot_rows):
        x["p_holm_family6"] = adj[i]

    post_361 = verify_361()
    assert post_361["all_passed"]
    hw_log.append(hw_snap("end"))

    res_all = {
        "stage": "Stage 11 (11A + 11B + 11C) — Corrected Backtesting & Fair Final Comparison",
        "generated_at_cairo": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "panel_audit": panel_audit,
        "common_egp_cohort_rows": int(len(common_panel)),
        "common_egp_cohort_flat": int(common_panel["is_flat"].sum()),
        "common_egp_cohort_missing_outcome": int(common_panel["is_missing_outcome"].sum()),
        "pilot_wf1_summary": pilot_out,
        "overnight_vs_intraday_attribution": attr_out,
        "head_to_head_common_egp_25bps": h2h,
        "benchmarks_common_egp_25bps": bms,
        "cost_slippage_liquidity_o2o": cost_liq_sens,
        "native_universe_o2o_weekly": native_check,
        "statistical_comparisons_o2o_block5d": boot_rows,
    }
    res_p = MANIFEST_DIR / "stage11_results.json"
    res_p.write_text(json.dumps(res_all, indent=2), encoding="utf-8")

    # Separate integrity manifest preserving Stage 10 + Phase A hashes
    s10_paths = [
        OPT_DIR / "scripts" / "stage10_backtest_engine.py",
        OPT_DIR / "scripts" / "stage10_run_experiments.py",
        MANIFEST_DIR / "stage10_backtest_results.json",
    ]
    integ = {
        "verified_at_cairo": datetime.now(ZoneInfo("Africa/Cairo")).isoformat(),
        "approved_361_pre": pre_361,
        "approved_361_post": post_361,
        "phase_a_embedded_payload_sha256": pa_recomp,
        "phase_a_raw_file_sha256": pa_file_sha,
        "phase_a_match": pa_recomp == PHASE_A_EXPECTED_SHA,
        "stage10_preserved_hashes": {str(p.relative_to(ROOT)): sha256_file(p) for p in s10_paths if p.exists()},
        "stage11_hashes": {str(p.relative_to(ROOT)): {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in [res_p, MANIFEST_DIR / "stage11b_parity_results.json"] + sorted(S11_DIR.glob("*.parquet")) if p.exists()},
        "hardware_telemetry_log": hw_log,
    }
    (MANIFEST_DIR / "stage11_integrity_and_telemetry.json").write_text(json.dumps(integ, indent=2), encoding="utf-8")
    print(f"[Stage 11] COMPLETE in {res_all['elapsed_sec']}s | 361 PASS={post_361['all_passed']}", flush=True)


if __name__ == "__main__":
    main()
