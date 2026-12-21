"""
Stage 2 — V2 OHLCV Cleaner & Dataset Variant Builder (Variants A, B, C, D).

Variants:
- Variant A (Legacy V1 Reference): reproduces V1 silent envelope stretching
  strictly as a diagnostic control. NEVER used blindly as clean V2 truth.
- Variant B (Strict Clean Raw): drops INVALID_HLC and ENVELOPE_ANOMALY rows
  from modeling/targets without stretching `[low, high]`.
- Variant C (Hybrid Conservative Flagged): retains valid close-to-close rows,
  explicitly flags `ohlc_envelope_anomaly_flag = 1`, and masks `high`/`low`/`open`
  to NaN for candlestick geometry ratios so `close_pos` is NOT clamped to 0.0/1.0!
- Variant D (Corporate-Action Adjusted): explicitly documented as
  `BLOCKED_UNVERIFIED_EXTERNAL_CA_SOURCE` (never fabricates adjustment factors).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_variant(
    canonical_df: pd.DataFrame,
    variant: str,
    *,
    exclude_rights: bool = True,
    exclude_zero_volume: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build dataset variant A, B, or C from canonical unmutated OHLCV rows."""
    variant = variant.upper()
    if variant == "D":
        raise NotImplementedError(
            "Variant D is BLOCKED_UNVERIFIED_EXTERNAL_CA_SOURCE: no verified split/dividend "
            "adjustment factor dataset exists locally; do not invent factors from 35% jumps."
        )
    if variant not in ("A", "B", "C"):
        raise ValueError(f"Unsupported variant: {variant!r}")

    df = canonical_df.copy()
    counts: dict[str, int] = {"input_rows": int(len(df))}

    if exclude_rights and "instrument_class" in df.columns:
        rights_mask = df["instrument_class"] == "RIGHTS_ISSUE"
        counts["excluded_rights_rows"] = int(rights_mask.sum())
        df = df.loc[~rights_mask].copy()
    else:
        counts["excluded_rights_rows"] = 0

    invalid_hlc = df["price_validity_status"] == "INVALID_HLC"
    counts["excluded_invalid_hlc_rows"] = int(invalid_hlc.sum())
    df = df.loc[~invalid_hlc].copy()

    if exclude_zero_volume:
        zero_vol = df["volume"].fillna(0) <= 0
        counts["excluded_zero_volume_rows"] = int(zero_vol.sum())
        df = df.loc[~zero_vol].copy()
    else:
        counts["excluded_zero_volume_rows"] = 0

    anomaly = df["price_validity_status"] == "ENVELOPE_ANOMALY"
    counts["envelope_anomaly_rows_seen"] = int(anomaly.sum())

    if variant == "A":
        # Legacy V1 stretching control (explicitly tagged)
        df["ohlc_envelope_anomaly_flag"] = anomaly.astype(np.int8)
        df["envelope_repaired_flag"] = anomaly.astype(np.int8)
        o_fill = df["open"].where(df["open"].notna() & (df["open"] > 0), df["close"])
        df["open_eff"] = o_fill
        df["high_eff"] = np.maximum.reduce([df["high"].to_numpy(), o_fill.to_numpy(), df["close"].to_numpy()])
        df["low_eff"] = np.minimum.reduce([df["low"].to_numpy(), o_fill.to_numpy(), df["close"].to_numpy()])
        df["candlestick_valid_flag"] = np.int8(1)
        counts["excluded_envelope_anomaly_rows"] = 0

    elif variant == "B":
        # Strict raw: remove envelope-violating rows completely
        counts["excluded_envelope_anomaly_rows"] = int(anomaly.sum())
        df = df.loc[~anomaly].copy()
        df["ohlc_envelope_anomaly_flag"] = np.int8(0)
        df["envelope_repaired_flag"] = np.int8(0)
        df["open_eff"] = df["open"]
        df["high_eff"] = df["high"]
        df["low_eff"] = df["low"]
        df["candlestick_valid_flag"] = np.int8(1)

    else:  # Variant C — Hybrid Conservative Flagged
        counts["excluded_envelope_anomaly_rows"] = 0
        df["ohlc_envelope_anomaly_flag"] = anomaly.astype(np.int8)
        df["envelope_repaired_flag"] = np.int8(0)
        df["open_eff"] = df["open"].where(~anomaly, np.nan)
        df["high_eff"] = df["high"].where(~anomaly, np.nan)
        df["low_eff"] = df["low"].where(~anomaly, np.nan)
        # Also mark candlestick invalid if open is missing/non-positive on non-anomaly rows
        open_bad = df["open"].isna() | (df["open"] <= 0)
        df["candlestick_valid_flag"] = ((~anomaly) & (~open_bad)).astype(np.int8)

    df["dataset_variant"] = variant
    df = df.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    counts["output_rows"] = int(len(df))
    counts["unique_symbols"] = int(df["symbol"].nunique())
    counts["egp_rows"] = int((df["currency"] == "EGP").sum())
    counts["usd_rows"] = int((df["currency"] == "USD").sum())
    return df, counts
