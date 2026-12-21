"""Public TechnicalAgentV2 facade with explicit read-only V1 rollback switch."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .adapters.live_client_v2 import fetch_daily_snapshot_v2
from .adapters.unified_loader import load_csv_history_context, load_sqlite_universe_snapshot
from .graph import build_technical_agent_v2_graph
from .tools.inference_v2 import DEFAULT_MODEL_DIR, V2ModelBundle


class TechnicalAgentV2:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, llm_client_override: Any = None):
        self.bundle = V2ModelBundle(model_dir=model_dir)
        self.graph = build_technical_agent_v2_graph(self.bundle, llm_client_override=llm_client_override)

    def analyze_snapshot(
        self,
        *,
        as_of_date: str,
        expected_universe: list[str],
        hist_by_symbol: dict[str, Any],
        live_bars_by_symbol: dict[str, dict[str, Any]],
        feed_complete: Optional[bool] = None,
        use_llm: bool = False,
        llm_provider: str = "gemini",
        llm_model: Optional[str] = None,
        llm_budget_config: Any = None,
        evaluation_datetime_utc: Optional[str] = None,
        holiday_source: str = "configured_egx_holidays",
        api_error: Optional[str] = None,
        engine_mode: str = "v2",
    ) -> dict[str, Any]:
        if engine_mode == "v1_rollback":
            # Read-only delegation hook preserving frozen V1 pack intact
            return {
                "engine_mode": "v1_rollback",
                "delegated_module": "technical_agent_pack.technical_agent",
                "note": "Frozen V1 rollback preserved intact; call technical_agent_pack directly for V1 execution.",
            }
        return self.graph.invoke({
            "as_of_date": as_of_date,
            "expected_universe": expected_universe,
            "raw_bars_by_symbol": hist_by_symbol,
            "latest_meta_by_symbol": live_bars_by_symbol,
            "feed_complete": feed_complete,
            "use_llm": use_llm,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_budget_config": llm_budget_config,
            "evaluation_datetime_utc": evaluation_datetime_utc,
            "holiday_source": holiday_source,
            "engine_mode": "v2",
            "api_error": api_error,
        })

    def analyze_sqlite_snapshot(
        self,
        db_path: Path,
        as_of_date: str,
        *,
        use_llm: bool = False,
        csv_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        universe, live_bars, _ = load_sqlite_universe_snapshot(db_path, as_of_date)
        hist = load_csv_history_context(
            csv_dir=csv_dir if csv_dir is not None else Path(__file__).resolve().parent.parent / "csv_output",
            max_trade_date=as_of_date,
        )
        return self.analyze_snapshot(
            as_of_date=as_of_date,
            expected_universe=universe,
            hist_by_symbol=hist,
            live_bars_by_symbol=live_bars,
            feed_complete=None,
            use_llm=use_llm,
        )

    def analyze_live_api(
        self,
        as_of_date: str,
        expected_universe: list[str],
        *,
        base_url: str = "http://127.0.0.1:8000",
        client: Any = None,
        use_llm: bool = False,
    ) -> dict[str, Any]:
        snap = fetch_daily_snapshot_v2(base_url=base_url, as_of_date=as_of_date, client=client)
        hist = load_csv_history_context(max_trade_date=as_of_date)
        return self.analyze_snapshot(
            as_of_date=as_of_date,
            expected_universe=expected_universe,
            hist_by_symbol=hist,
            live_bars_by_symbol=snap.get("bars_by_symbol", {}),
            feed_complete=snap.get("feed_complete"),
            use_llm=use_llm,
            api_error=snap.get("error") if not snap.get("ok") else None,
        )
