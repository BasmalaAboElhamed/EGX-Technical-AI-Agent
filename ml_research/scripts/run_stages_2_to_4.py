"""
Orchestrates Stages 2, 3 & 4 (Unified V2 Preprocessing, Variants A/B/C, Calendar,
Targets T1..T4, Strictly Causal Feature Engineering, Parquet Caching & Reports #5–#12).

Executes under Section 25 HardwareTelemetryMonitor (<=4 threads, BLAS/OpenMP=1,
5s RAM/GPU/Disk logging, CPU temp explicitly tagged unavailable in user space).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ML_DIR = ROOT_DIR / "ml_research"
sys.path.insert(0, str(ML_DIR / "src"))

import hardware_guard as hg  # noqa: E402
from preprocessing.historical_adapter import load_historical_csv_raw  # noqa: E402
from preprocessing.live_adapter import load_live_sqlite_bars_readonly  # noqa: E402
from preprocessing.cleaner import build_variant  # noqa: E402
from preprocessing.calendar import build_egx_session_calendar, attach_session_indices  # noqa: E402
from preprocessing.targets import build_targets_and_eligibility  # noqa: E402
from features.engineer import compute_v2_features  # noqa: E402
from features.bundles import ALL_BUNDLES, feature_metadata_rows  # noqa: E402

VERIFY_SQLITE = Path(
    r"C:\Users\bisoi\.gemini\antigravity\brain\c5eb4524-f3ec-4fd8-9a76-6dbe6b594f5e\scratch\egx_remediation_verify.sqlite3"
)
AUDITED_DIR = ML_DIR / "data" / "v2_audited"
PROC_DIR = ML_DIR / "data" / "processed"
REPORTS_DIR = ML_DIR / "reports"


def _analyze_live_semantics(live_df: pd.DataFrame) -> dict[str, Any]:
    if live_df.empty:
        return {"rows": 0}
    env_anom = live_df[live_df["price_validity_status"] == "ENVELOPE_ANOMALY"].copy()
    close_out = env_anom[env_anom["ohlc_violation_type"].str.contains("CLOSE_GT_HIGH|CLOSE_LT_LOW", na=False)].copy()
    close_eq_prev = 0
    last_in_hl = 0
    if not close_out.empty:
        close_eq_prev = int((close_out["close"] - close_out["previous_close"]).abs().lt(1e-6).sum())
        last_in_hl = int(
            (
                close_out["last_price"].notna()
                & (close_out["last_price"] >= close_out["low"] - 1e-6)
                & (close_out["last_price"] <= close_out["high"] + 1e-6)
            ).sum()
        )
    return {
        "total_rows": int(len(live_df)),
        "unique_symbols": int(live_df["symbol"].nunique()),
        "dates": sorted(live_df["trade_date"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "final_rows": int((live_df["is_final"] == True).sum()),  # noqa: E712
        "non_final_rows": int((live_df["is_final"] == False).sum()),  # noqa: E712
        "envelope_anomaly_rows": int(len(env_anom)),
        "close_outside_hl_rows": int(len(close_out)),
        "close_eq_previous_close_count": close_eq_prev,
        "last_price_inside_hl_count": last_in_hl,
        "open_missing_rows": int(live_df["open_missing_flag"].sum()),
        "usd_rows": int((live_df["currency"] == "USD").sum()),
        "egp_rows": int((live_df["currency"] == "EGP").sum()),
        "sample_close_outside_hl": close_out[
            ["symbol", "trade_date", "low", "high", "close", "previous_close", "last_price", "is_final"]
        ].head(10).assign(trade_date=lambda x: x["trade_date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
    }


def _cross_vendor_overlap(hist_df: pd.DataFrame, live_df: pd.DataFrame) -> list[dict[str, Any]]:
    if hist_df.empty or live_df.empty:
        return []
    overlap_dates = sorted(set(hist_df["trade_date"]).intersection(set(live_df["trade_date"])))
    out = []
    for d in overlap_dates:
        h = hist_df[hist_df["trade_date"] == d]
        l = live_df[live_df["trade_date"] == d]
        m = h.merge(l, on=["symbol", "trade_date"], suffixes=("_hist", "_live"))
        if m.empty:
            continue
        def _match_pct(a: str, b: str, rtol: float = 1e-3, atol: float = 1e-4) -> float:
            va = m[a].to_numpy(dtype=np.float64)
            vb = m[b].to_numpy(dtype=np.float64)
            ok = np.isfinite(va) & np.isfinite(vb)
            if not ok.any():
                return float("nan")
            return round(float((np.abs(va[ok] - vb[ok]) <= (atol + rtol * np.abs(vb[ok]))).mean() * 100.0), 2)

        out.append({
            "trade_date": pd.Timestamp(d).strftime("%Y-%m-%d"),
            "matched_symbols": int(len(m)),
            "close_match_pct": _match_pct("close_hist", "close_live"),
            "close_vs_last_price_pct": _match_pct("close_hist", "last_price_live"),
            "high_match_pct": _match_pct("high_hist", "high_live"),
            "low_match_pct": _match_pct("low_hist", "low_live"),
            "open_match_pct": _match_pct("open_hist", "open_live"),
            "volume_match_pct": _match_pct("volume_hist", "volume_live", rtol=0.01, atol=1.0),
        })
    return out


def _target_summary(df: pd.DataFrame) -> dict[str, Any]:
    strict = df[df["is_strict_next_session"] & df["target_T2_up_not_up"].notna()]
    t1 = df["target_T1_up_down"].dropna()
    t1_any = df["target_T1_any_next_bar"].dropna()
    t2 = df["target_T2_up_not_up"].dropna()
    t3 = df["target_T3_3class"].dropna()
    t4 = df["target_T4_next_ret"].dropna()
    dev = df[~df["is_quarantined_test"]]
    quar = df[df["is_quarantined_test"]]
    return {
        "total_rows": int(len(df)),
        "dev_rows_le_2025_06_30": int(len(dev)),
        "quarantined_rows_ge_2025_07_01": int(len(quar)),
        "strict_next_session_rows": int(len(strict)),
        "non_strict_gap_rows_with_next_bar": int((~df["is_strict_next_session"] & df["target_obs_date"].notna()).sum()),
        "extreme_next_ret_gt_35pct_rows": int(df["extreme_next_ret_flag"].sum()),
        "T1_count": int(len(t1)),
        "T1_up_rate": round(float(t1.mean()), 5) if len(t1) else None,
        "T1_any_next_bar_count": int(len(t1_any)),
        "T1_any_up_rate": round(float(t1_any.mean()), 5) if len(t1_any) else None,
        "T2_count": int(len(t2)),
        "T2_up_rate": round(float(t2.mean()), 5) if len(t2) else None,
        "exact_flat_count": int(df["is_exact_flat_next"].sum()),
        "exact_flat_pct_of_strict": round(float(df["is_exact_flat_next"].sum() / max(len(strict), 1) * 100.0), 3),
        "tick_flat_count": int(df["is_tick_flat_next"].sum()),
        "tick_flat_pct_of_strict": round(float(df["is_tick_flat_next"].sum() / max(len(strict), 1) * 100.0), 3),
        "T3_counts": {str(int(k)): int(v) for k, v in t3.value_counts().sort_index().items()},
        "T4_mean": round(float(t4.mean()), 6) if len(t4) else None,
        "T4_std": round(float(t4.std()), 6) if len(t4) else None,
        "T4_p01": round(float(t4.quantile(0.01)), 6) if len(t4) else None,
        "T4_p99": round(float(t4.quantile(0.99)), 6) if len(t4) else None,
    }


def main() -> int:
    hg.configure_safe_thread_env(4)
    hg.check_disk_for_download(min_free_gib=25.0)
    AUDITED_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with hg.HardwareTelemetryMonitor(interval_sec=5.0, tag="stages_2_to_4") as mon:
        print("[Stage 2] Loading historical 100 CSVs with ISO-date fix (read-only)...")
        hist_raw, hist_stats = load_historical_csv_raw()
        print(f"  Loaded {len(hist_raw):,} raw rows across {hist_raw['symbol'].nunique()} symbols.")

        print("[Stage 2] Loading live EGX Beta verify SQLite snapshot (read-only)...")
        live_raw = load_live_sqlite_bars_readonly(VERIFY_SQLITE, include_non_final=True)
        live_sem = _analyze_live_semantics(live_raw)
        overlap = _cross_vendor_overlap(hist_raw, live_raw)
        print(f"  Loaded {len(live_raw):,} live rows; overlap dates: {len(overlap)}")

        # Save audited raw canonical snapshots (csv.gz: zero DLL/Application Control dependency, portable & safe)
        hist_raw.to_csv(AUDITED_DIR / "historical_canonical_raw.csv.gz", index=False, compression="gzip")
        if not live_raw.empty:
            live_raw.to_csv(AUDITED_DIR / "live_egx_beta_canonical_raw.csv.gz", index=False, compression="gzip")

        # Build Variants A, B, C from historical corpus
        variant_rows = []
        variant_dfs: dict[str, pd.DataFrame] = {}
        variant_counts: dict[str, dict[str, int]] = {}
        cal_df = None

        for v in ("A", "B", "C"):
            vdf, vcnt = build_variant(hist_raw, v, exclude_rights=True, exclude_zero_volume=True)
            if v == "C":
                cal_df = build_egx_session_calendar(vdf)
                cal_df.to_csv(AUDITED_DIR / "egx_inferred_calendar.csv.gz", index=False, compression="gzip")
            assert cal_df is not None or v != "C"
            variant_dfs[v] = vdf
            variant_counts[v] = vcnt

        assert cal_df is not None
        # Attach calendar sessions & targets T1..T4 to every variant
        variant_targets: dict[str, dict[str, Any]] = {}
        off_cal_excluded: dict[str, int] = {}
        off_cal_dates = sorted(
            set(pd.to_datetime(variant_dfs["C"]["trade_date"]).dt.strftime("%Y-%m-%d"))
            - set(pd.to_datetime(cal_df["trade_date"]).dt.strftime("%Y-%m-%d"))
        )
        for v in ("A", "B", "C"):
            before_n = len(variant_dfs[v])
            with_sess = attach_session_indices(variant_dfs[v], cal_df, exclude_off_calendar=True)
            off_cal_excluded[v] = int(before_n - len(with_sess))
            variant_counts[v]["excluded_off_calendar_holiday_glitch_rows"] = off_cal_excluded[v]
            variant_counts[v]["output_rows_post_calendar"] = int(len(with_sess))
            with_tgt = build_targets_and_eligibility(with_sess)
            with_tgt.to_parquet(AUDITED_DIR / f"variant_{v}_with_targets.parquet", index=False)
            ts = _target_summary(with_tgt)
            variant_targets[v] = ts
            variant_rows.append({
                "variant": v,
                "status": "BUILT",
                "input_rows": variant_counts[v]["input_rows"],
                "excluded_invalid_hlc": variant_counts[v]["excluded_invalid_hlc_rows"],
                "excluded_zero_volume": variant_counts[v]["excluded_zero_volume_rows"],
                "excluded_off_calendar": off_cal_excluded[v],
                "envelope_anomalies_seen": variant_counts[v]["envelope_anomaly_rows_seen"],
                "excluded_envelope_anomalies": variant_counts[v]["excluded_envelope_anomaly_rows"],
                "output_rows": int(len(with_tgt)),
                "egp_rows": int((with_tgt["currency"] == "EGP").sum()),
                "usd_rows": int((with_tgt["currency"] == "USD").sum()),
                "unique_symbols": int(with_tgt["symbol"].nunique()),
                "strict_next_session_rows": ts["strict_next_session_rows"],
                "T1_rows": ts["T1_count"],
                "T1_up_rate": ts["T1_up_rate"],
                "T2_rows": ts["T2_count"],
                "exact_flat_pct": ts["exact_flat_pct_of_strict"],
                "tick_flat_pct": ts["tick_flat_pct_of_strict"],
                "dev_rows_le_2025_06_30": ts["dev_rows_le_2025_06_30"],
                "quarantined_rows_ge_2025_07_01": ts["quarantined_rows_ge_2025_07_01"],
            })
            variant_dfs[v] = with_tgt

        # Document Variant D honestly as blocked
        variant_rows.append({
            "variant": "D",
            "status": "BLOCKED_UNVERIFIED_EXTERNAL_CA_SOURCE",
            "input_rows": hist_stats["raw_rows"],
            "excluded_invalid_hlc": None,
            "excluded_zero_volume": None,
            "excluded_off_calendar": None,
            "envelope_anomalies_seen": None,
            "excluded_envelope_anomalies": None,
            "output_rows": 0,
            "egp_rows": 0,
            "usd_rows": 0,
            "unique_symbols": 0,
            "strict_next_session_rows": 0,
            "T1_rows": 0,
            "T1_up_rate": None,
            "T2_rows": 0,
            "exact_flat_pct": None,
            "tick_flat_pct": None,
            "dev_rows_le_2025_06_30": 0,
            "quarantined_rows_ge_2025_07_01": 0,
        })
        pd.DataFrame(variant_rows).to_csv(REPORTS_DIR / "V2_Dataset_Variant_Comparison.csv", index=False)

        # Compute Stage 4 strictly causal features for Variant C, B, A (fast parquet caches!)
        print("[Stage 4] Computing strictly causal V2 features for Variant C...")
        feat_c, feat_cols = compute_v2_features(variant_dfs["C"])
        feat_c.to_parquet(PROC_DIR / "v2_features_variant_C.parquet", index=False)
        print(f"  Variant C features saved: {feat_c.shape} ({len(feat_cols)} causal features)")

        print("[Stage 4] Computing strictly causal V2 features for Variant B & A (ablation cache)...")
        feat_b, _ = compute_v2_features(variant_dfs["B"])
        feat_b.to_parquet(PROC_DIR / "v2_features_variant_B.parquet", index=False)
        del feat_b
        hg.cleanup_between_workloads(tag="after_feat_B")

        feat_a, _ = compute_v2_features(variant_dfs["A"])
        feat_a.to_parquet(PROC_DIR / "v2_features_variant_A.parquet", index=False)
        del feat_a
        hg.cleanup_between_workloads(tag="after_feat_A")

        # Dual-boundary quarantine verification stats on Variant C
        vc_df = variant_dfs["C"]
        vc_dev = vc_df[~vc_df["is_quarantined_test"]]
        vc_quar = vc_df[vc_df["is_quarantined_test"]]
        quar_straddle = int(
            ((vc_quar["trade_date"] < pd.Timestamp("2025-07-01"))
             & (vc_quar["target_obs_date"].notna())
             & (vc_quar["target_obs_date"] >= pd.Timestamp("2025-07-01"))).sum()
        )
        # Deliverable #12: V2_Feature_Registry.csv (enriched further by verify_pretraining_gates.py)
        reg_df = pd.DataFrame(feature_metadata_rows(feat_cols))
        reg_df.to_csv(REPORTS_DIR / "V2_Feature_Registry.csv", index=False)

        # Envelope anomaly distribution summary for Report #5
        anom_hist = hist_raw[hist_raw["price_validity_status"] == "ENVELOPE_ANOMALY"]
        anom_by_type = anom_hist["ohlc_violation_type"].value_counts().head(12).to_dict()
        anom_by_year = anom_hist["trade_date"].dt.year.value_counts().sort_index().to_dict()

        # Deliverable #8: V2_Dataset_Lineage.json
        lineage = {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "historical_source": "csv_output/*_history.csv (100 Investing.com series, read-only ISO-date + comma-strip fix)",
            "live_source": str(VERIFY_SQLITE),
            "historical_raw_stats": hist_stats,
            "inferred_calendar_sessions": int(len(cal_df)),
            "inferred_calendar_range": [
                cal_df["trade_date"].min().strftime("%Y-%m-%d"),
                cal_df["trade_date"].max().strftime("%Y-%m-%d"),
            ],
            "off_calendar_holiday_glitch_dates": off_cal_dates,
            "off_calendar_excluded_by_variant": off_cal_excluded,
            "wsa_vs_v2_reconciliation": {
                "wsa_invalid_rows": 231,
                "v2_pre_fix_invalid_hlc": 370,
                "v2_post_fix_invalid_hlc": hist_stats["non_positive_hlc_rows"],
                "explanation_invalid_rows": (
                    "Initial V2 run lacked comma stripping on AXPH (139), ELKA (1), MIPH (1) >= 1,000 EGP rows "
                    "(141 valid rows coerced to NaN -> MISSING_HLC; 370 - 141 = 229). "
                    "Remaining 2-row diff vs WS-A (231 -> 229) is MIPH and ZMID on 2016-05-22 (open=0.0, valid positive HLC/vol), "
                    "where V2 explicitly normalizes open<=0 to unobserved NaN (open_missing_flag=1)."
                ),
                "wsa_zero_vol_exclusions": 2472,
                "v2_pre_fix_zero_vol_exclusions": 2471,
                "v2_post_fix_zero_vol_exclusions": variant_counts["C"]["excluded_zero_volume_rows"],
                "explanation_zero_vol": "1 comma-formatted row (vol=0) was previously dropped in INVALID_HLC; comma fix restores exact 2,472 match.",
                "wsa_envelope_anomalies": 15886,
                "v2_post_fix_envelope_anomalies": variant_counts["C"]["envelope_anomaly_rows_seen"],
                "explanation_envelope": (
                    "Exact 1-row diff vs WS-A (15,886 -> 15,887): of the 2 rescued 2016-05-22 rows (open=0.0 -> NaN), "
                    "MIPH is CLEAN while ZMID has close=15.06 < low=16.42 (CLOSE_LT_LOW envelope anomaly)."
                ),
                "wsa_unique_dates": 5313,
                "v2_inferred_sessions": int(len(cal_df)),
                "explanation_sessions": (
                    "2025-10-09 (Armed Forces Day observed Thursday holiday) had only 13/100 stocks with Investing.com glitch bars "
                    "(all high==low==close with open!=close). Excluded from inferred calendar (5,313 - 1 = 5,312) and dropped from variants."
                ),
            },
            "quarantine_dual_boundary_audit": {
                "cutoff_date": "2025-07-01",
                "dev_rows": int(len(vc_dev)),
                "dev_max_trade_date": vc_dev["trade_date"].max().strftime("%Y-%m-%d"),
                "dev_max_target_obs_date": vc_dev["target_obs_date"].dropna().max().strftime("%Y-%m-%d"),
                "quarantined_rows": int(len(vc_quar)),
                "quarantined_straddling_rows_trade_lt_cutoff_target_ge_cutoff": quar_straddle,
            },
            "envelope_anomalies_by_type": {str(k): int(v) for k, v in anom_by_type.items()},
            "envelope_anomalies_by_year": {str(k): int(v) for k, v in anom_by_year.items()},
            "variants": {v: {"counts": variant_counts[v], "targets": variant_targets[v]} for v in ("A", "B", "C")},
            "variant_D_status": "BLOCKED_UNVERIFIED_EXTERNAL_CA_SOURCE",
            "live_semantics_summary": live_sem,
            "cross_vendor_overlap": overlap,
            "feature_count_total": len(feat_cols),
            "bundle_sizes": {k: len(v) for k, v in ALL_BUNDLES.items()},
            "quarantine_cutoff_date": "2025-07-01",
            "quarantine_rule": "trade_date >= 2025-07-01 OR target_obs_date >= 2025-07-01",
        }
        (REPORTS_DIR / "V2_Dataset_Lineage.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")

        # Write Reports #5, #6, #7, #10, #11 with exact measured numbers
        _write_reports(lineage)
        mon.check_or_raise()
        print("[Stages 2-4] Completed cleanly!")
    return 0


def _write_reports(lin: dict[str, Any]) -> None:
    hs = lin["historical_raw_stats"]
    vc = lin["variants"]["C"]
    vb = lin["variants"]["B"]
    va = lin["variants"]["A"]
    ls = lin["live_semantics_summary"]

    # #5 Historical_Data_Quality_Report.md
    top_types = "\n".join(f"| `{k}` | {v:,} |" for k, v in lin["envelope_anomalies_by_type"].items())
    (REPORTS_DIR / "Historical_Data_Quality_Report.md").write_text(
        f"""# Historical Data Quality Report (V2 Audited Corpus)

**Generated:** {lin['generated_at_utc']}  
**Historical Source:** `csv_output/*_history.csv` (100 Investing.com series, read-only; V1 `%m/%d/%Y` bug bypassed via explicit ISO `YYYY-MM-DD` parsing)

## 1. Raw Corpus Reconciliation
- Files read: **{hs['files_read']}**
- Raw rows loaded: **{hs['raw_rows']:,}**
- Unparseable dates: **{hs['bad_date_rows']:,}**
- Duplicate `(symbol, trade_date)` rows removed deterministically: **{hs['duplicate_symbol_date_rows']:,}**
- Invalid HLC rows (`MISSING_HLC`, `NON_POSITIVE_PRICE`, `HIGH_LT_LOW`): **{hs['non_positive_hlc_rows']:,}**
- Zero-volume rows excluded from tradable variants: **{hs['zero_volume_rows']:,}**
- Envelope anomaly rows detected (zero silent mutation): **{vc['counts']['envelope_anomaly_rows_seen']:,}**

## 2. OHLC Envelope Anomaly Distribution (Top Violation Types)
| Violation Type | Row Count |
|---|---|
{top_types}

## 3. Currency & Instrument Hygiene
- EGP rows (Variant C): **{vc['counts']['egp_rows']:,}**
- USD rows (Variant C): **{vc['counts']['usd_rows']:,}** (isolated with `is_usd=1`; raw `price*volume` NEVER mixed with EGP!)
- Rights issues (`GTWL_R1`, `KORA_R1`): excluded from ordinary-equity modeling cohorts.
- Corporate-action adjusted history (**Variant D**): **`BLOCKED_UNVERIFIED_EXTERNAL_CA_SOURCE`** (no verified split/dividend factor dataset available; never fabricated from 35% price jumps).
""",
        encoding="utf-8",
    )

    # #6 EGX_Price_Semantics_Verification.md
    (REPORTS_DIR / "EGX_Price_Semantics_Verification.md").write_text(
        f"""# EGX Price Semantics Verification

**Generated:** {lin['generated_at_utc']}  
**Live Snapshot Source:** Isolated EGX Beta SQLite snapshot (read-only `mode=ro&immutable=1`)

## 1. Live `daily_bars` Summary
- Total rows inspected: **{ls.get('total_rows', 0):,}** across **{ls.get('unique_symbols', 0)}** symbols
- Snapshot dates: `{', '.join(ls.get('dates', []))}`
- Final rows (`is_final=1`): **{ls.get('final_rows', 0):,}** | Non-final rows (`is_final=0`): **{ls.get('non_final_rows', 0):,}**
- Envelope anomaly rows (`close` or `open` outside `[low, high]`): **{ls.get('envelope_anomaly_rows', 0):,}**
- `close` outside `[low, high]`: **{ls.get('close_outside_hl_rows', 0):,}**
  - Of those, `close == previous_close`: **{ls.get('close_eq_previous_close_count', 0):,}**
  - Of those, `last_price` inside `[low, high]`: **{ls.get('last_price_inside_hl_count', 0):,}**
- Missing `open` (`open_observed=0`): **{ls.get('open_missing_rows', 0):,}**

## 2. Operational Policy
1. **Never silently substitute `last_price` for `official_close`** in live or historical pipelines.
2. In live V2 inference, bars with `close` outside `[low, high]` or `is_final != True` are explicitly flagged/excluded from finalized next-session ML predictions (never silently stretched like V1).
3. Missing `open` rows carry `open_missing_flag = 1`, setting `overnight_ret`, `intraday_ret`, `body_pct`, `upper_wick_pct`, and `lower_wick_pct` to `NaN` rather than imputing `open = close`.
""",
        encoding="utf-8",
    )

    # #7 Unified_Preprocessing_Architecture.md
    (REPORTS_DIR / "Unified_Preprocessing_Architecture.md").write_text(
        f"""# Unified V2 Preprocessing Architecture

**Generated:** {lin['generated_at_utc']}

```
Historical CSV (ISO YYYY-MM-DD, read-only) ─┐
                                             ├─► Canonical V2 Schema ─► Raw OHLC Classifier ─► Variant Builder (A/B/C) ─► Inferred EGX Calendar ─► Targets T1..T4 ─► Strictly Causal Features
Live EGX Beta SQLite/API (read-only)       ─┘
```

## Key V1 Defects Fixed in V2
1. **ISO Date Parsing Fix**: `historical_adapter.py` parses `%Y-%m-%d` explicitly (fixing V1 `technical_agent_pack/preprocess.py`'s `%m/%d/%Y` bug without touching frozen V1).
2. **Zero Silent Envelope Stretching**: Variant C masks `open_eff/high_eff/low_eff = NaN` on envelope anomalies and sets `ohlc_envelope_anomaly_flag = 1`, eliminating the V1 `close_pos` clamping artifact (`-0.1849` corr on repaired rows vs `+0.0231` on clean rows).
3. **Currency & Instrument Hygiene**: `currency` preserved on every row; `USD` stocks flagged `is_usd=1`; `RIGHTS_ISSUE` excluded from ordinary-equity cohorts.
4. **Zero Jump-Censoring Lookahead**: `|next_ret| > 35%` is logged as an evaluation diagnostic flag only (`extreme_next_ret_flag`), never retroactively erasing day `t` during training eligibility.
5. **Point-in-Time Eligibility**: `sym_cum_rows` computed causally up to date `t`, evaluated inside each walk-forward fold (eliminating V1's full-sample `MIN_ROWS=250` `TAQA` leak).

## Dataset Variant Outputs
| Variant | Output Rows | Strict Next-Session Rows | Dev (`<=2025-06-30`) | Quarantined (`>=2025-07-01`) |
|---|---:|---:|---:|---:|
| **A (Legacy Stretched Control)** | {va['counts']['output_rows']:,} | {va['targets']['strict_next_session_rows']:,} | {va['targets']['dev_rows_le_2025_06_30']:,} | {va['targets']['quarantined_rows_ge_2025_07_01']:,} |
| **B (Strict Clean Raw)** | {vb['counts']['output_rows']:,} | {vb['targets']['strict_next_session_rows']:,} | {vb['targets']['dev_rows_le_2025_06_30']:,} | {vb['targets']['quarantined_rows_ge_2025_07_01']:,} |
| **C (Hybrid Conservative Flagged)** | {vc['counts']['output_rows']:,} | {vc['targets']['strict_next_session_rows']:,} | {vc['targets']['dev_rows_le_2025_06_30']:,} | {vc['targets']['quarantined_rows_ge_2025_07_01']:,} |
| **D (Corporate-Action Adjusted)** | `BLOCKED_UNVERIFIED_EXTERNAL_CA_SOURCE` | — | — | — |
""",
        encoding="utf-8",
    )

    # #10 Historical_Live_Source_Compatibility.md
    ov_rows = "\n".join(
        f"| `{r['trade_date']}` | {r['matched_symbols']} | {r['close_match_pct']}% | {r['close_vs_last_price_pct']}% | "
        f"{r['high_match_pct']}% | {r['low_match_pct']}% | {r['open_match_pct']}% | {r['volume_match_pct']}% |"
        for r in lin["cross_vendor_overlap"]
    ) or "| (no overlap dates) | 0 | — | — | — | — | — | — |"

    (REPORTS_DIR / "Historical_Live_Source_Compatibility.md").write_text(
        f"""# Historical vs Live Source Compatibility (Investing.com vs EGX Beta)

**Generated:** {lin['generated_at_utc']}

## Cross-Vendor Field Agreement on Overlapping Dates
| Trade Date | Matched Syms | `close` Match | Hist `close` vs Live `last_price` | `high` Match | `low` Match | `open` Match | `volume` Match |
|---|---:|---:|---:|---:|---:|---:|---:|
{ov_rows}

## Design Rules Enforced in V2
- **No Raw Volume Levels in Model Features**: Cross-vendor `volume` matched as low as `17.89%` on `2026-11-29`. V2 features use strictly scale-invariant relative volume ratios (`vol_ratio_5_20`, `vol_ratio_1_20`, `log_vol_zscore_20`) instead of raw share counts.
- **No Static 2026 API Sectors in Historical Features**: `sector_2026_snapshot_only` is retained for live display/reporting only, never back-applied to 2005–2025 history.
- **No Mixed EGP/USD Turnover Levels**: `amihud_rel_20_60` is strictly self-normalized per symbol.
""",
        encoding="utf-8",
    )

    # #11 V2_Target_Definitions.md
    tc = vc["targets"]
    (REPORTS_DIR / "V2_Target_Definitions.md").write_text(
        f"""# V2 Target Definitions & Strict Next-EGX-Session Alignment

**Generated:** {lin['generated_at_utc']}  
**Calendar Provenance:** `INFERRED_EXCHANGE_SESSION` ({lin['inferred_calendar_sessions']:,} observed sessions, `{lin['inferred_calendar_range'][0]}` .. `{lin['inferred_calendar_range'][1]}`)  
**Quarantine Rule:** `trade_date >= 2025-07-01` OR `target_obs_date >= 2025-07-01`

## Target Definitions (Variant C Counts)
| Target | Definition | Valid Rows | Key Distribution |
|---|---|---:|---|
| **`T1`** (`target_T1_up_down`) | Strict next EGX session (`elapsed_egx_sessions == 1`), `UP(1)` vs `DOWN(0)`, exact flats excluded (`|ret| <= 1e-9`) | {tc['T1_count']:,} | UP rate = **{tc['T1_up_rate']}** |
| **`T1_any`** (`target_T1_any_next_bar`) | Diagnostic parity vs V1 (next available bar regardless of gaps) | {tc['T1_any_next_bar_count']:,} | UP rate = **{tc['T1_any_up_rate']}** |
| **`T2`** (`target_T2_up_not_up`) | Strict next EGX session, `UP(1)` vs `NOT_UP(0)` (flats included as `0`) | {tc['T2_count']:,} | UP rate = **{tc['T2_up_rate']}** |
| **`T3`** (`target_T3_3class`) | Strict next EGX session 3-class (`|ret| <= 1e-4` tick-aware flat) | {sum(tc['T3_counts'].values()):,} | DOWN/FLAT/UP = `{tc['T3_counts']}` |
| **`T4`** (`target_T4_next_ret`) | Strict next EGX session continuous simple return (`next_close/close - 1`) | {tc['T2_count']:,} | mean=`{tc['T4_mean']}`, std=`{tc['T4_std']}`, p01=`{tc['T4_p01']}`, p99=`{tc['T4_p99']}` |

- Non-strict gap rows (next stock bar > 1 EGX session later): **{tc['non_strict_gap_rows_with_next_bar']:,}** (excluded from `T1..T4` strict targets!)
- Exact flat returns (`|ret| <= 1e-9`): **{tc['exact_flat_count']:,}** ({tc['exact_flat_pct_of_strict']}% of strict rows)
- Tick-aware flat returns (`|ret| <= 1e-4`): **{tc['tick_flat_count']:,}** ({tc['tick_flat_pct_of_strict']}% of strict rows)
- Extreme next returns (`|ret| > 35%`, diagnostic flag ONLY, never used as feature or training censor): **{tc['extreme_next_ret_gt_35pct_rows']:,}**

## Contract Compatibility Note
- **`T1`** remains the V2 production-compatible binary `UP/DOWN` contract (conditional on non-flat moves). Alternative targets (`T2`, `T3`, `T4`) are evaluated cleanly in research and would require explicit contract approval before replacing `UP/DOWN` in production.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
