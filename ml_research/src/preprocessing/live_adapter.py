"""
Read-only Live EGX Beta SQLite Adapter (V2).

Reads existing EGX Beta `daily_bars` snapshots strictly read-only (`mode=ro&immutable=1`)
preserving raw `close`, `last_price`, `previous_close`, `open_observed`, `volume`,
`traded_value`, `currency`, and per-(symbol, trade_date) `is_final` WITHOUT substituting
`last_price` for `close` or modifying the database.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .canonical import classify_ohlc_violation


def load_live_sqlite_bars_readonly(
    db_path: Path,
    *,
    include_non_final: bool = True,
    max_trade_date: Optional[str] = None,
) -> pd.DataFrame:
    """Load daily_bars joined with stocks metadata read-only into canonical V2 schema."""
    uri = f"file:{db_path.as_posix()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    try:
        query = """
            SELECT s.symbol, d.trade_date, d.open, d.open_observed, d.high, d.low,
                   d.close, d.last_price, d.previous_close, d.volume, d.traded_value,
                   d.number_of_trades, d.currency, s.symbol_type, s.type_name,
                   d.is_final
            FROM daily_bars d
            JOIN stocks s ON s.stock_key = d.stock_key
        """
        params: list[str] = []
        clauses: list[str] = []
        if not include_non_final:
            clauses.append("d.is_final = 1")
        if max_trade_date:
            clauses.append("d.trade_date <= ?")
            params.append(max_trade_date)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY s.symbol, d.trade_date"
        df = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()

    if df.empty:
        return df

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=["trade_date"]).copy()
    for col in ("open", "high", "low", "close", "last_price", "previous_close", "volume", "traded_value", "number_of_trades"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["open_observed"] = df["open_observed"].fillna(0).astype(int) == 1
    df["open_missing_flag"] = (~df["open_observed"]).astype(np.int8)
    df["currency"] = df["currency"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    df["instrument_class"] = np.where(
        df["symbol"].str.endswith(("_R1", "_R2", "_R3")),
        "RIGHTS_ISSUE",
        "ORDINARY_EQUITY",
    )
    df["source"] = "egx_beta_sqlite"
    df["is_final"] = df["is_final"].apply(lambda x: None if pd.isna(x) else bool(int(x)))

    vtypes, vmags = [], []
    for o, h, l, c in zip(df["open"], df["high"], df["low"], df["close"]):
        vt, vm = classify_ohlc_violation(
            None if pd.isna(o) else float(o),
            None if pd.isna(h) else float(h),
            None if pd.isna(l) else float(l),
            None if pd.isna(c) else float(c),
        )
        vtypes.append(vt)
        vmags.append(vm)
    df["ohlc_violation_type"] = vtypes
    df["ohlc_violation_magnitude"] = vmags
    df["envelope_repaired_flag"] = np.int8(0)
    bad_hlc = df["ohlc_violation_type"].isin(["MISSING_HLC", "NON_POSITIVE_PRICE", "HIGH_LT_LOW"])
    df["price_validity_status"] = np.where(
        bad_hlc,
        "INVALID_HLC",
        np.where(df["ohlc_violation_type"] == "CLEAN", "CLEAN", "ENVELOPE_ANOMALY"),
    )
    return df.drop(columns=["symbol_type", "type_name"], errors="ignore").reset_index(drop=True)
