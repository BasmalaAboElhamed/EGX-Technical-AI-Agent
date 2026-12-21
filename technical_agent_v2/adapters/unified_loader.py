"""
Read-only Unified Snapshot Loader for Technical Agent V2.

Loads historical Investing.com CSV context (ISO YYYY-MM-DD + comma stripping)
merged strictly in-memory with live EGX Beta SQLite/API bars without mutating
any source file or database.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CSV_OUTPUT_DIR = ROOT_DIR / "csv_output"


def load_csv_history_context(
    csv_dir: Path = CSV_OUTPUT_DIR,
    symbols: Optional[list[str]] = None,
    max_trade_date: Optional[str] = None,
    tail_bars: int = 160,
) -> dict[str, pd.DataFrame]:
    """Read-only ISO + comma-safe historical loader returning tail bars per symbol."""
    allow = {s.upper() for s in symbols} if symbols else None
    out: dict[str, pd.DataFrame] = {}
    if not csv_dir.exists():
        return out
    cutoff = pd.Timestamp(max_trade_date) if max_trade_date else None
    for fp in sorted(csv_dir.glob("*_history.csv")):
        sym = fp.name.replace("_history.csv", "").strip().upper()
        if allow is not None and sym not in allow:
            continue
        raw = pd.read_csv(fp, dtype=str)
        dates = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
        d = pd.DataFrame({"symbol": sym, "trade_date": dates})
        for col in ("open", "high", "low", "close", "volume"):
            cleaned = raw[col].astype(str).str.replace(",", "", regex=False).str.strip()
            d[col] = pd.to_numeric(cleaned, errors="coerce")
        d = d.dropna(subset=["trade_date"]).sort_values("trade_date")
        if cutoff is not None:
            d = d[d["trade_date"] <= cutoff]
        d.loc[d["open"].notna() & (d["open"] <= 0), "open"] = np.nan
        d["open_observed"] = d["open"].notna() & (d["open"] > 0)
        d["currency"] = "UNKNOWN"
        d["is_final"] = True
        d["source"] = "investing_com_csv"
        if tail_bars and len(d) > tail_bars:
            d = d.tail(tail_bars)
        out[sym] = d.reset_index(drop=True)
    return out


def load_sqlite_universe_snapshot(
    db_path: Path,
    as_of_date: str,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, str]]:
    """Read-only SQLite universe + exact as_of_date bars (mode=ro&immutable=1)."""
    uri = f"file:{db_path.as_posix()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    try:
        uni_rows = conn.execute("SELECT symbol, symbol_type, type_name FROM stocks ORDER BY symbol").fetchall()
        universe = [str(r[0]).strip().upper() for r in uni_rows]
        sym_types = {str(r[0]).strip().upper(): str(r[1] or "") for r in uni_rows}

        bar_rows = conn.execute(
            """
            SELECT s.symbol, d.trade_date, d.open, d.open_observed, d.high, d.low,
                   d.close, d.last_price, d.previous_close, d.volume, d.traded_value,
                   d.currency, d.is_final
            FROM daily_bars d
            JOIN stocks s ON s.stock_key = d.stock_key
            WHERE d.trade_date = ?
            """,
            (as_of_date,),
        ).fetchall()
    finally:
        conn.close()

    bars: dict[str, dict[str, Any]] = {}
    for r in bar_rows:
        sym = str(r[0]).strip().upper()
        bars[sym] = {
            "symbol": sym,
            "trade_date": str(r[1])[:10],
            "open": r[2],
            "open_observed": None if r[3] is None else bool(int(r[3])),
            "high": r[4],
            "low": r[5],
            "close": r[6],
            "last_price": r[7],
            "previous_close": r[8],
            "volume": r[9],
            "traded_value": r[10],
            "currency": str(r[11] or "UNKNOWN").upper(),
            "is_final": None if r[12] is None else bool(int(r[12])),
            "source": "egx_beta_sqlite",
        }
    return universe, bars, sym_types
