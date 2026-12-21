"""
Historical CSV Adapter (V2) — fixes V1's hardcoded `%m/%d/%Y` date parsing bug.

Reads the verified 100 `csv_output/*_history.csv` files read-only without
silently stretching `[low, high]`, substituting prices, or dropping anomalies.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .canonical import classify_ohlc_violation

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
CSV_OUTPUT_DIR = ROOT_DIR / "csv_output"
INVENTORY_CSV = ROOT_DIR / "ml_research" / "reports" / "Historical_Symbol_Coverage.csv"


def load_symbol_metadata_map(inventory_csv: Path = INVENTORY_CSV) -> dict[str, dict[str, str]]:
    if not inventory_csv.exists():
        return {}
    inv = pd.read_csv(inventory_csv)
    out: dict[str, dict[str, str]] = {}
    for _, r in inv.iterrows():
        sym = str(r["symbol"]).strip().upper()
        out[sym] = {
            "currency": str(r.get("currency", "UNKNOWN")).strip().upper() or "UNKNOWN",
            "instrument_class": str(r.get("instrument_class", "ORDINARY_EQUITY")).strip().upper(),
        }
    return out


def _parse_iso_dates(series: pd.Series) -> pd.Series:
    """Explicitly parse ISO YYYY-MM-DD first, falling back to generic coercion if needed."""
    parsed = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    bad = parsed.isna()
    if bad.any():
        fallback = pd.to_datetime(series[bad], errors="coerce")
        parsed.loc[bad] = fallback
    return parsed


def load_historical_csv_raw(
    csv_dir: Path = CSV_OUTPUT_DIR,
    inventory_csv: Path = INVENTORY_CSV,
    symbols: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Load all historical Investing.com CSV files into canonical V2 schema.
    Returns (canonical_df, raw_stats).
    """
    meta_map = load_symbol_metadata_map(inventory_csv)
    allow = {s.upper() for s in symbols} if symbols else None

    frames: list[pd.DataFrame] = []
    stats = {
        "files_read": 0,
        "raw_rows": 0,
        "bad_date_rows": 0,
        "duplicate_symbol_date_rows": 0,
        "non_positive_hlc_rows": 0,
        "zero_volume_rows": 0,
    }

    for fp in sorted(csv_dir.glob("*_history.csv")):
        sym = fp.name.replace("_history.csv", "").strip().upper()
        if allow is not None and sym not in allow:
            continue
        raw = pd.read_csv(fp)
        stats["files_read"] += 1
        stats["raw_rows"] += len(raw)

        d = pd.DataFrame()
        d["trade_date"] = _parse_iso_dates(raw["date"])
        stats["bad_date_rows"] += int(d["trade_date"].isna().sum())
        d = d.dropna(subset=["trade_date"]).copy()
        valid_idx = d.index

        d["symbol"] = sym
        for col in ("open", "high", "low", "close", "volume"):
            if col in raw.columns:
                cleaned = (
                    raw.loc[valid_idx, col]
                    .astype(str)
                    .str.replace(",", "", regex=False)
                    .str.strip()
                )
                d[col] = pd.to_numeric(cleaned, errors="coerce")
            else:
                d[col] = np.nan

        # Normalize open <= 0 with valid HLC to unobserved NaN (matches V1 semantics for MIPH/ZMID 2016-05-22)
        open_le0_mask = d["open"].notna() & (d["open"] <= 0)
        d.loc[open_le0_mask, "open"] = np.nan

        # Raw open availability preserved honestly
        open_obs = d["open"].notna() & (d["open"] > 0)
        d["open_observed"] = open_obs.astype(bool)
        d["open_missing_flag"] = (~open_obs).astype(np.int8)

        d["last_price"] = np.nan
        d["previous_close"] = np.nan
        d["traded_value"] = np.nan
        d["number_of_trades"] = np.nan

        meta = meta_map.get(sym, {})
        d["currency"] = meta.get("currency", "UNKNOWN")
        d["instrument_class"] = meta.get("instrument_class", "ORDINARY_EQUITY")
        d["source"] = "investing_com_csv"
        d["is_final"] = True  # Historical completed sessions (vendor archive; exchange finality unverified separately)

        # Track raw duplicates deterministically (keep last)
        dups = int(d.duplicated(subset=["symbol", "trade_date"], keep="last").sum())
        stats["duplicate_symbol_date_rows"] += dups
        if dups:
            d = d.drop_duplicates(subset=["symbol", "trade_date"], keep="last")

        frames.append(d)

    if not frames:
        return pd.DataFrame(), stats

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    # Vectorized OHLC violation classification (fast, zero mutation!)
    o = full["open"].to_numpy(dtype=np.float64)
    h = full["high"].to_numpy(dtype=np.float64)
    l = full["low"].to_numpy(dtype=np.float64)
    c = full["close"].to_numpy(dtype=np.float64)

    vtypes = []
    vmags = np.zeros(len(full), dtype=np.float64)
    for i in range(len(full)):
        vt, vm = classify_ohlc_violation(
            None if np.isnan(o[i]) else o[i],
            None if np.isnan(h[i]) else h[i],
            None if np.isnan(l[i]) else l[i],
            None if np.isnan(c[i]) else c[i],
        )
        vtypes.append(vt)
        vmags[i] = vm

    full["ohlc_violation_type"] = vtypes
    full["ohlc_violation_magnitude"] = vmags
    full["envelope_repaired_flag"] = np.int8(0)

    bad_hlc = full["ohlc_violation_type"].isin(["MISSING_HLC", "NON_POSITIVE_PRICE", "HIGH_LT_LOW"])
    stats["non_positive_hlc_rows"] = int(bad_hlc.sum())
    stats["zero_volume_rows"] = int((full["volume"].fillna(0) <= 0).sum())

    full["price_validity_status"] = np.where(
        bad_hlc,
        "INVALID_HLC",
        np.where(full["ohlc_violation_type"] == "CLEAN", "CLEAN", "ENVELOPE_ANOMALY"),
    )
    return full, stats
