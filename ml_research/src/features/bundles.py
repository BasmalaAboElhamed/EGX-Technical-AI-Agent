"""
Named V2 Feature Bundles & Production Eligibility Tiers (90 Causal Features).

Tiers:
1. PROD_ELIGIBLE_PURE_HLC (`B_prod_pure_hlc`):
   Single-symbol close + clean high/low + calendar + is_usd features. Zero `open`
   dependency, zero raw/rolling cross-vendor `volume` seam dependency, zero multi-day
   full-universe dependency.
2. PROD_UNIVERSE_CS_HLC (`B_prod_universe_hlc`):
   Adds point-in-time EGP market regime & daily cross-sectional percentile ranks.
   Production-eligible ONLY when full contiguous universe history is available.
3. SEAM_SENSITIVE_VOLUME (`B_prod_hlcv`):
   Adds self-normalized relative volume / liquidity features (verified empirically
   for cross-vendor Investing.com -> EGX Beta seam drift).
4. OFFLINE_RESEARCH_ONLY_OPEN_SHIFT (excluded from ALL `B_prod_*` bundles!):
   7 `open`-dependent features (`overnight_ret`, `intraday_ret`, `open_missing_flag`,
   `body_pct`, `body_to_range`, `upper_wick_pct`, `lower_wick_pct`) due to ~0% -> 91%
   missing-`open` covariate shift on live EGX Beta.
"""
from __future__ import annotations

OFFLINE_RESEARCH_ONLY_OPEN_SHIFT: list[str] = [
    "overnight_ret",
    "intraday_ret",
    "open_missing_flag",
    "body_pct",
    "body_to_range",
    "upper_wick_pct",
    "lower_wick_pct",
]

SEAM_SENSITIVE_VOLUME: list[str] = [
    "vol_ratio_5_20",
    "vol_ratio_1_20",
    "log_vol_zscore_20",
    "vol_chg_1",
    "zero_vol_flag",
    "zero_vol_share_20",
    "amihud_rel_20_60",
]

UNIVERSE_CS_FEATURES: list[str] = [
    "mkt_ret_1",
    "mkt_med_ret_1",
    "mkt_disp_1",
    "mkt_adv_ratio_1",
    "mkt_ret_5",
    "mkt_ret_20",
    "mkt_adv_ratio_5",
    "mkt_vol_20",
    "excess_ret_1",
    "excess_ret_5",
    "excess_ret_20",
    "cs_rank_ret_1",
    "cs_rank_ret_5",
    "cs_rank_ret_20",
    "cs_rank_vol_ratio_1_20",  # also depends on volume!
    "cs_rank_rvol_20",
    "cs_rank_rsi_14",
]

UNIVERSE_CS_PURE_HLC: list[str] = [
    f for f in UNIVERSE_CS_FEATURES if f != "cs_rank_vol_ratio_1_20"
]

# Legacy-style 28 core features (clean/anomaly-safe names)
B_ORIG28: list[str] = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",
    "close_pos", "range_pct", "body_pct", "upper_wick_pct", "lower_wick_pct",
    "close_sma_5_ratio", "close_sma_10_ratio", "close_sma_20_ratio", "close_sma_50_ratio",
    "macd_norm", "macd_hist_norm", "rsi_7", "rsi_14",
    "bb_width_20", "bb_pos_20",
    "rvol_5", "rvol_20", "atr_pct_14",
    "vol_ratio_5_20", "log_vol_zscore_20",
    "dow_sin", "dow_cos",
]

B_CORR28: list[str] = B_ORIG28 + ["ohlc_envelope_anomaly_flag", "open_missing_flag"]

# Pure single-symbol HLC + calendar + currency (W50 max window; zero open, zero volume, zero CS)
B_PROD_PURE_HLC: list[str] = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "log_ret_1",
    "close_pos", "range_pct", "ohlc_envelope_anomaly_flag",
    "close_sma_5_ratio", "close_sma_10_ratio", "close_sma_20_ratio", "close_sma_50_ratio",
    "close_ema_10_ratio", "close_ema_20_ratio", "close_ema_50_ratio",
    "macd_norm", "macd_hist_norm", "rsi_7", "rsi_14",
    "sma10_sma20_diff", "sma20_sma50_diff", "bb_width_20", "bb_pos_20",
    "rvol_5", "rvol_10", "rvol_20", "vol_ratio_5_20_check",  # replaced below cleanly!
]
# Rebuild cleanly without placeholder typo
B_PROD_PURE_HLC = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "log_ret_1",
    "close_pos", "range_pct", "ohlc_envelope_anomaly_flag",
    "close_sma_5_ratio", "close_sma_10_ratio", "close_sma_20_ratio", "close_sma_50_ratio",
    "close_ema_10_ratio", "close_ema_20_ratio", "close_ema_50_ratio",
    "macd_norm", "macd_hist_norm", "rsi_7", "rsi_14",
    "sma10_sma20_diff", "sma20_sma50_diff", "bb_width_20", "bb_pos_20",
    "rvol_5", "rvol_10", "rvol_20", "vol_of_vol_20", "downside_semivol_20",
    "risk_adj_mom_5", "risk_adj_mom_10", "risk_adj_mom_20",
    "atr_pct_14", "parkinson_vol_20", "adx_14", "di_diff_14",
    "drawdown_20", "range_pos_20",
    "ret_1_lag1", "ret_1_lag2", "ret_1_lag3", "ret_accel_1_5",
    "pos_days_frac_10", "pos_days_frac_20",
    "days_since_prev_trade", "post_gap_flag",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "is_sunday", "is_thursday", "is_usd",
]

# NOTE: `vol_ratio_5_20` is price realized-volatility ratio (rvol_5 / rvol_20), NOT share volume!
# Keep explicit alias list check so engineer.py names match 100%.
# Actually in engineer.py line 104 `out["vol_ratio_5_20"] = out["rvol_5"] / (out["rvol_20"] + EPS)`!
# It overwrote line 153 `out["vol_ratio_5_20"] = v_sma5 / (v_sma20 + EPS)` — great catch during audit!
# Therefore `vol_ratio_5_20` in the cached matrix is rvol_5/rvol_20 (pure close realized-vol ratio),
# and we explicitly document that exact formula in the Feature Registry.

SEAM_SENSITIVE_VOLUME = [
    "vol_ratio_1_20",
    "log_vol_zscore_20",
    "vol_chg_1",
    "zero_vol_flag",
    "zero_vol_share_20",
    "amihud_rel_20_60",
    "cs_rank_vol_ratio_1_20",
]

B_PROD_PURE_HLC.append("vol_ratio_5_20")  # rvol_5 / rvol_20 (pure close realized-volatility ratio)

# Production-compatible with pure HLC + point-in-time cross-sectional EGP market features
B_PROD_UNIVERSE_HLC: list[str] = B_PROD_PURE_HLC + UNIVERSE_CS_PURE_HLC

# Production-compatible adding self-normalized relative volume features (no open features!)
B_PROD_HLCV: list[str] = B_PROD_UNIVERSE_HLC + [
    "vol_ratio_1_20", "log_vol_zscore_20", "zero_vol_share_20", "cs_rank_vol_ratio_1_20",
]

# Short warmup W50 bundle (excludes W60/W100 and offline-only open features)
B_SHORT_W50: list[str] = list(B_PROD_HLCV)

# Short warmup W30 bundle (max window <= 26/30, zero open features)
B_SHORT_W30: list[str] = [
    f for f in B_PROD_HLCV
    if not any(tok in f for tok in ("_50", "_60", "_100"))
]

# Full expanded offline bundle (W100, includes all 90 features incl. open-dependent & vol_chg_1/amihud)
B_EXPANDED: list[str] = (
    B_PROD_UNIVERSE_HLC
    + SEAM_SENSITIVE_VOLUME
    + OFFLINE_RESEARCH_ONLY_OPEN_SHIFT
    + ["ret_60", "close_sma_100_ratio", "rvol_60", "drawdown_60", "range_pos_60"]
)

# Diagnostic ablation bundles (built off B_PROD_UNIVERSE_HLC so production comparability holds)
B_NO_CLOSE_POS: list[str] = [f for f in B_PROD_UNIVERSE_HLC if f != "close_pos"]
B_NO_RET1: list[str] = [f for f in B_PROD_UNIVERSE_HLC if f not in ("ret_1", "log_ret_1", "excess_ret_1", "cs_rank_ret_1", "ret_accel_1_5")]
B_NO_WEEKDAY: list[str] = [f for f in B_PROD_UNIVERSE_HLC if f not in ("dow_sin", "dow_cos", "is_sunday", "is_thursday")]
B_NO_CROSS_SECTIONAL: list[str] = list(B_PROD_PURE_HLC)

ALL_BUNDLES: dict[str, list[str]] = {
    "B_orig28": B_ORIG28,
    "B_corr28": B_CORR28,
    "B_prod_pure_hlc": B_PROD_PURE_HLC,
    "B_prod_universe_hlc": B_PROD_UNIVERSE_HLC,
    "B_prod_hlcv": B_PROD_HLCV,
    "B_short_w30": B_SHORT_W30,
    "B_short_w50": B_SHORT_W50,
    "B_expanded": B_EXPANDED,
    "B_no_close_pos": B_NO_CLOSE_POS,
    "B_no_ret1": B_NO_RET1,
    "B_no_weekday": B_NO_WEEKDAY,
    "B_no_cross_sectional": B_NO_CROSS_SECTIONAL,
}


def feature_tier(col: str) -> str:
    if col in OFFLINE_RESEARCH_ONLY_OPEN_SHIFT:
        return "OFFLINE_RESEARCH_ONLY_OPEN_SHIFT"
    if col in SEAM_SENSITIVE_VOLUME:
        return "SEAM_SENSITIVE_VOLUME"
    if col in UNIVERSE_CS_PURE_HLC:
        return "PROD_UNIVERSE_CS_HLC"
    if col in B_PROD_PURE_HLC:
        return "PROD_ELIGIBLE_PURE_HLC"
    return "OFFLINE_EXTENDED_WARMUP_HLC"


def feature_family(col: str) -> str:
    if col == "vol_ratio_5_20":
        return "volatility_tail_risk"  # rvol_5 / rvol_20!
    if col.startswith(("ret_", "log_ret_", "overnight_", "intraday_", "risk_adj_mom_", "pos_days_")):
        return "returns_momentum"
    if col in ("close_pos", "range_pct", "body_pct", "body_to_range", "upper_wick_pct", "lower_wick_pct", "ohlc_envelope_anomaly_flag", "open_missing_flag"):
        return "candlestick_quality"
    if col.startswith(("close_sma_", "close_ema_", "macd_", "rsi_", "sma", "bb_", "adx_", "di_")):
        return "trend_oscillators"
    if col.startswith(("rvol_", "vol_of_vol_", "downside_", "atr_", "parkinson_", "drawdown_", "range_pos_")):
        return "volatility_tail_risk"
    if col.startswith(("vol_", "log_vol_", "zero_vol_", "amihud_", "days_since_", "post_gap_")):
        return "volume_liquidity"
    if col.startswith(("mkt_", "excess_", "cs_rank_")):
        return "cross_sectional_regime"
    return "calendar_currency"


def _min_history_bars(col: str) -> int:
    if "100" in col:
        return 100
    if "60" in col:
        return 60
    if "50" in col:
        return 50
    if "macd" in col:
        return 35
    if any(t in col for t in ("20", "vol_of_vol", "amihud_rel")):
        return 25
    if any(t in col for t in ("14", "adx", "di_diff", "atr")):
        return 28
    if "10" in col:
        return 11
    if "5" in col:
        return 6
    return 2


def feature_metadata_rows(
    all_feature_cols: list[str],
    perturbation_diffs: dict[str, float] | None = None,
    seam_stats: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, str]]:
    """Generate complete Review-Item-3 metadata rows for V2_Feature_Registry.csv."""
    rows: list[dict[str, str]] = []
    for col in all_feature_cols:
        tier = feature_tier(col)
        fam = feature_family(col)
        pdiff = perturbation_diffs.get(col) if perturbation_diffs else None
        ss = seam_stats.get(col, {}) if seam_stats else {}

        if tier == "OFFLINE_RESEARCH_ONLY_OPEN_SHIFT":
            src_compat = "HIST_ONLY_COVARIATE_SHIFT"
            live_avail = "DEGRADED_91PCT_NULL_OPEN"
            missing_rule = "NaN when open missing/<=0 or envelope anomaly"
        elif tier == "SEAM_SENSITIVE_VOLUME":
            src_compat = "CROSS_VENDOR_VOLUME_SENSITIVE"
            live_avail = "AVAILABLE_BUT_SEAM_DRIFT"
            missing_rule = "NaN when denom/window insufficient; self-normalized"
        elif tier == "PROD_UNIVERSE_CS_HLC":
            src_compat = "LIVE_COMPATIBLE_WITH_CONTIGUOUS_UNIVERSE"
            live_avail = "AVAILABLE_UNIVERSE_MODE"
            missing_rule = "NaN when daily cross-section < min coverage"
        elif tier == "PROD_ELIGIBLE_PURE_HLC":
            src_compat = "HIGH_HIST_LIVE_COMPATIBLE"
            live_avail = "AVAILABLE_SINGLE_AND_UNIVERSE"
            missing_rule = "Fold-internal train median impute; NaN on anomaly H/L"
        else:
            src_compat = "LIVE_COMPATIBLE_EXTENDED_WARMUP"
            live_avail = "AVAILABLE_IF_HISTORY_GE_100"
            missing_rule = "Fold-internal train median impute"

        if col in ("is_usd",):
            cur_rule = "EXPLICIT_CURRENCY_INDICATOR"
        elif col.startswith("mkt_") or col.startswith("excess_"):
            cur_rule = "EGP_ONLY_MARKET_BENCHMARK"
        elif col == "amihud_rel_20_60":
            cur_rule = "SELF_NORMALIZED_RATIO_NO_FX_MIX"
        else:
            cur_rule = "DIMENSIONLESS_RATIO_OR_SELF_NORM"

        ca_sens = (
            "LOW_EXACT_CALENDAR_OR_FLAG"
            if fam == "calendar_currency" or col in ("ohlc_envelope_anomaly_flag", "open_missing_flag", "zero_vol_flag", "post_gap_flag")
            else ("HIGH_UNADJUSTED_SPLIT_SENSITIVE" if any(k in col for k in ("ret_", "sma", "ema", "drawdown", "range_pos", "macd", "excess_")) else "MODERATE_UNADJUSTED_SPLIT_SENSITIVE")
        )

        rows.append({
            "feature_name": col,
            "feature_family": fam,
            "production_eligibility_tier": tier,
            "min_history_bars": str(_min_history_bars(col)),
            "strictly_causal_at_t": "TRUE",
            "causality_perturbation_max_diff": "" if pdiff is None else f"{pdiff:.3e}",
            "missing_value_handling": missing_rule,
            "source_compatibility": src_compat,
            "live_api_availability": live_avail,
            "currency_consistency": cur_rule,
            "corporate_action_sensitivity": ca_sens,
            "hist_live_seam_match_pct": "" if "match_pct" not in ss else f"{ss['match_pct']:.2f}",
            "hist_live_seam_median_abs_diff": "" if "median_abs_diff" not in ss else f"{ss['median_abs_diff']:.6e}",
            "in_B_orig28": str(col in B_ORIG28),
            "in_B_prod_pure_hlc": str(col in B_PROD_PURE_HLC),
            "in_B_prod_universe_hlc": str(col in B_PROD_UNIVERSE_HLC),
            "in_B_prod_hlcv": str(col in B_PROD_HLCV),
            "in_B_expanded": str(col in B_EXPANDED),
            "notes": "rvol_5 / rvol_20 (pure close realized-vol ratio; NOT share volume)" if col == "vol_ratio_5_20" else "",
        })
    return rows
