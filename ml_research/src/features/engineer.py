"""
Stage 4 — Strictly Causal V2 Feature Engineering.

All features at date `t` depend EXCLUSIVELY on observations at dates `<= t`:
- Zero future shifts (`shift(-k)` strictly forbidden here).
- Zero full-sample scalers, clipping bounds, or 2026 static sectors back-applied to history.
- Uses `open_eff`, `high_eff`, `low_eff` from the chosen dataset variant (A/B/C) so
  Variant C suppresses corrupted candlestick ratios rather than clamping close_pos to 0/1.
- Outputs float32 feature columns to keep ASUS V16 RAM well below 65%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-9


def _safe_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / (avg_loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_symbol_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("trade_date").copy()
    c = g["close"].astype("float64")
    o = g["open_eff"].astype("float64") if "open_eff" in g.columns else g["open"].astype("float64")
    h = g["high_eff"].astype("float64") if "high_eff" in g.columns else g["high"].astype("float64")
    l = g["low_eff"].astype("float64") if "low_eff" in g.columns else g["low"].astype("float64")
    v = g["volume"].astype("float64").clip(lower=0.0)
    prev_c = c.shift(1)

    out = pd.DataFrame(index=g.index)

    # ── Group 2: Multi-horizon returns & momentum ────────────────────────────
    for k in (1, 2, 3, 5, 10, 20, 60):
        out[f"ret_{k}"] = c.pct_change(k)
    out["log_ret_1"] = np.log((c + EPS) / (prev_c + EPS)).where(prev_c > 0)

    # Overnight / intraday split (only when open is genuinely valid/observed)
    open_valid = o.notna() & (o > 0) & (prev_c > 0)
    out["overnight_ret"] = ((o / prev_c) - 1.0).where(open_valid)
    out["intraday_ret"] = ((c / o) - 1.0).where(o.notna() & (o > 0))
    out["open_missing_flag"] = g["open_missing_flag"].astype("float32") if "open_missing_flag" in g.columns else (~open_valid).astype("float32")

    # ── Group 3: Anomaly-safe candlestick geometry ───────────────────────────
    hl_range = (h - l)
    has_hl = h.notna() & l.notna() & (hl_range > EPS)
    out["close_pos"] = ((c - l) / hl_range).clip(0.0, 1.0).where(has_hl)
    out["range_pct"] = (hl_range / (c + EPS)).where(h.notna() & l.notna() & (c > 0))
    has_ohlc = has_hl & o.notna() & (o > 0)
    out["body_pct"] = ((c - o) / (c + EPS)).where(o.notna() & (o > 0) & (c > 0))
    out["body_to_range"] = ((c - o).abs() / hl_range).clip(0.0, 1.0).where(has_ohlc)
    upper_body = np.maximum(o, c)
    lower_body = np.minimum(o, c)
    out["upper_wick_pct"] = ((h - upper_body).clip(lower=0.0) / hl_range).where(has_ohlc)
    out["lower_wick_pct"] = ((lower_body - l).clip(lower=0.0) / hl_range).where(has_ohlc)
    out["ohlc_envelope_anomaly_flag"] = (
        g["ohlc_envelope_anomaly_flag"].astype("float32")
        if "ohlc_envelope_anomaly_flag" in g.columns
        else 0.0
    )

    # ── Group 4: Trend, MA ratios & oscillators ──────────────────────────────
    for w in (5, 10, 20, 50, 100):
        sma = c.rolling(w, min_periods=w).mean()
        out[f"close_sma_{w}_ratio"] = (c / (sma + EPS)) - 1.0
    for w in (10, 20, 50):
        ema = c.ewm(span=w, min_periods=w, adjust=False).mean()
        out[f"close_ema_{w}_ratio"] = (c / (ema + EPS)) - 1.0
    ema12 = c.ewm(span=12, min_periods=12, adjust=False).mean()
    ema26 = c.ewm(span=26, min_periods=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, min_periods=9, adjust=False).mean()
    out["macd_norm"] = macd / (c + EPS)
    out["macd_hist_norm"] = (macd - macd_sig) / (c + EPS)
    out["rsi_7"] = _safe_rsi(c, 7)
    out["rsi_14"] = _safe_rsi(c, 14)

    # Trend slope / alignment
    sma10 = c.rolling(10, min_periods=10).mean()
    sma20 = c.rolling(20, min_periods=20).mean()
    sma50 = c.rolling(50, min_periods=50).mean()
    out["sma10_sma20_diff"] = (sma10 / (sma20 + EPS)) - 1.0
    out["sma20_sma50_diff"] = (sma20 / (sma50 + EPS)) - 1.0

    # Bollinger %B & width (20)
    std20 = c.rolling(20, min_periods=20).std()
    out["bb_width_20"] = (2.0 * std20) / (sma20 + EPS)
    out["bb_pos_20"] = (c - (sma20 - 2.0 * std20)) / (4.0 * std20 + EPS)

    # ── Group 5: Volatility, ATR, drawdowns & tail risk ──────────────────────
    r1 = out["ret_1"]
    for w in (5, 10, 20, 60):
        out[f"rvol_{w}"] = r1.rolling(w, min_periods=w).std()
    out["vol_ratio_5_20"] = out["rvol_5"] / (out["rvol_20"] + EPS)
    out["vol_of_vol_20"] = out["rvol_5"].rolling(20, min_periods=20).std()
    out["downside_semivol_20"] = r1.clip(upper=0.0).pow(2).rolling(20, min_periods=20).mean().pow(0.5)

    # Risk-adjusted momentum
    for k in (5, 10, 20):
        out[f"risk_adj_mom_{k}"] = out[f"ret_{k}"] / (out["rvol_20"] * np.sqrt(k) + EPS)

    # True Range & ATR% (causal; fallback to |c - prev_c| if h/l masked on anomaly)
    tr_hl = (h - l)
    tr_hc = (h - prev_c).abs()
    tr_lc = (l - prev_c).abs()
    tr_valid = pd.concat([tr_hl, tr_hc, tr_lc], axis=1).max(axis=1, skipna=True)
    tr = tr_valid.where(h.notna() & l.notna(), (c - prev_c).abs())
    out["atr_pct_14"] = tr.rolling(14, min_periods=14).mean() / (c + EPS)

    # Parkinson volatility (strictly on clean h > l > 0)
    pk_ok = h.notna() & l.notna() & (h > l) & (l > 0)
    pk_term = (np.log(h / l) ** 2 / (4.0 * np.log(2.0))).where(pk_ok)
    out["parkinson_vol_20"] = pk_term.rolling(20, min_periods=10).mean().pow(0.5)

    # ADX-14 (simplified causal Wilder)
    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0).where(pk_ok)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0).where(pk_ok)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / (atr14 + EPS))
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / (atr14 + EPS))
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPS)
    out["adx_14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["di_diff_14"] = (plus_di - minus_di) / 100.0

    # Rolling drawdowns
    for w in (20, 60):
        rmax = c.rolling(w, min_periods=w).max()
        rmin = c.rolling(w, min_periods=w).min()
        out[f"drawdown_{w}"] = (c / (rmax + EPS)) - 1.0
        out[f"range_pos_{w}"] = (c - rmin) / (rmax - rmin + EPS)

    # Lagged return autocorrelation proxy / reversal features
    out["ret_1_lag1"] = r1.shift(1)
    out["ret_1_lag2"] = r1.shift(2)
    out["ret_1_lag3"] = r1.shift(3)
    out["ret_accel_1_5"] = r1 - (out["ret_5"] / 5.0)
    out["pos_days_frac_10"] = (r1 > 0).astype("float64").rolling(10, min_periods=10).mean()
    out["pos_days_frac_20"] = (r1 > 0).astype("float64").rolling(20, min_periods=20).mean()

    # ── Group 6: Cross-vendor-safe relative volume & liquidity ───────────────
    log_v = np.log1p(v)
    v_sma5 = v.rolling(5, min_periods=5).mean()
    v_sma20 = v.rolling(20, min_periods=20).mean()
    out["vol_ratio_5_20"] = v_sma5 / (v_sma20 + EPS)
    out["vol_ratio_1_20"] = v / (v_sma20 + EPS)
    lv_m20 = log_v.rolling(20, min_periods=20).mean()
    lv_s20 = log_v.rolling(20, min_periods=20).std()
    out["log_vol_zscore_20"] = (log_v - lv_m20) / (lv_s20 + EPS)
    out["vol_chg_1"] = log_v - log_v.shift(1)
    out["zero_vol_flag"] = (v <= 0).astype("float32")
    out["zero_vol_share_20"] = out["zero_vol_flag"].rolling(20, min_periods=5).mean()

    # Amihud illiquidity (kept strictly relative to own 20d avg + currency flag logged!)
    # Raw turnover differs between EGP and USD, so raw level is NEVER mixed cross-sectionally!
    dollar_vol = c * v
    amihud_raw = r1.abs() / (dollar_vol + EPS)
    amihud_20 = amihud_raw.rolling(20, min_periods=10).mean()
    amihud_60 = amihud_raw.rolling(60, min_periods=20).mean()
    out["amihud_rel_20_60"] = (amihud_20 / (amihud_60 + EPS)).clip(0.0, 20.0)

    # Gap / suspension memory (strictly past!)
    if "cal_days_since_prev_bar" in g.columns:
        cal_gap = g["cal_days_since_prev_bar"].fillna(1.0)
    else:
        cal_gap = g["trade_date"].diff().dt.days.fillna(1.0)
    out["days_since_prev_trade"] = cal_gap.clip(1.0, 120.0)
    out["post_gap_flag"] = (cal_gap > 5.0).astype("float32")

    # ── Group 8: Calendar & currency ─────────────────────────────────────────
    dow = g["trade_date"].dt.dayofweek.astype("float64")  # EGX Sun=6, Mon=0..Thu=3
    egx_dow = (dow + 1.0) % 7.0  # Sun=0, Mon=1, Tue=2, Wed=3, Thu=4
    out["dow_sin"] = np.sin(2.0 * np.pi * egx_dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * egx_dow / 5.0)
    month = g["trade_date"].dt.month.astype("float64")
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    out["is_sunday"] = (dow == 6).astype("float32")
    out["is_thursday"] = (dow == 3).astype("float32")

    cur = g["currency"].astype(str).str.upper() if "currency" in g.columns else pd.Series("EGP", index=g.index)
    out["is_usd"] = (cur == "USD").astype("float32")

    return out


def compute_v2_features(panel_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Compute all strictly causal per-symbol and point-in-time cross-sectional features.
    Returns (full_df_with_features, feature_col_names).
    """
    base = panel_df.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    feat_parts: list[pd.DataFrame] = []
    for _, grp in base.groupby("symbol", sort=False):
        feat_parts.append(_compute_symbol_features(grp))
    sym_feats = pd.concat(feat_parts, axis=0).sort_index()

    # Combine identifiers + targets + features (avoid duplicate open_missing_flag / ohlc_envelope_anomaly_flag!)
    dup_cols = [c for c in sym_feats.columns if c in base.columns]
    base_clean = base.drop(columns=dup_cols) if dup_cols else base
    df = pd.concat([base_clean, sym_feats], axis=1)
    feature_cols = list(sym_feats.columns)

    # ── Group 7: Point-in-time Cross-Sectional & Market-Regime Features ──────
    # Market index computed STRICTLY from EGP ordinary equities on each date `t`
    egp_mask = df["currency"].astype(str).str.upper() == "EGP"
    egp_daily = (
        df.loc[egp_mask]
        .groupby("trade_date", sort=True)
        .agg(
            mkt_ret_1=("ret_1", "mean"),
            mkt_med_ret_1=("ret_1", "median"),
            mkt_disp_1=("ret_1", "std"),
            mkt_adv_ratio_1=("ret_1", lambda s: float((s.dropna() > 0).mean()) if s.notna().any() else np.nan),
        )
        .sort_index()
    )
    egp_daily["mkt_ret_5"] = egp_daily["mkt_ret_1"].rolling(5, min_periods=5).sum()
    egp_daily["mkt_ret_20"] = egp_daily["mkt_ret_1"].rolling(20, min_periods=20).sum()
    egp_daily["mkt_adv_ratio_5"] = egp_daily["mkt_adv_ratio_1"].rolling(5, min_periods=5).mean()
    egp_daily["mkt_vol_20"] = egp_daily["mkt_ret_1"].rolling(20, min_periods=20).std()

    mkt_cols = [
        "mkt_ret_1", "mkt_med_ret_1", "mkt_disp_1", "mkt_adv_ratio_1",
        "mkt_ret_5", "mkt_ret_20", "mkt_adv_ratio_5", "mkt_vol_20",
    ]
    df = df.merge(egp_daily[mkt_cols].reset_index(), on="trade_date", how="left")

    # Stock market-excess returns (causal on date t)
    df["excess_ret_1"] = df["ret_1"] - df["mkt_ret_1"]
    df["excess_ret_5"] = df["ret_5"] - df["mkt_ret_5"]
    df["excess_ret_20"] = df["ret_20"] - df["mkt_ret_20"]

    # Daily cross-sectional rank percentiles (0..1, strictly same-day `t`, zero lookahead!)
    cs_map = {
        "cs_rank_ret_1": "ret_1",
        "cs_rank_ret_5": "ret_5",
        "cs_rank_ret_20": "ret_20",
        "cs_rank_vol_ratio_1_20": "vol_ratio_1_20",
        "cs_rank_rvol_20": "rvol_20",
        "cs_rank_rsi_14": "rsi_14",
    }
    for new_col, src_col in cs_map.items():
        df[new_col] = df.groupby("trade_date")[src_col].rank(pct=True, method="average")

    # Replace inf with NaN and cast features to float32 for laptop RAM safety
    new_cols = mkt_cols + ["excess_ret_1", "excess_ret_5", "excess_ret_20"] + list(cs_map.keys())
    all_feat_cols = feature_cols + new_cols
    for col in all_feat_cols:
        arr = df[col].to_numpy(dtype=np.float64, copy=False)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        df[col] = arr.astype(np.float32)

    return df, all_feat_cols
