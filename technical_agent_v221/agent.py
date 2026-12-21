"""Public TechnicalAgentV221 facade with explicit rollback hooks to V2.2, V2.1, V2.0, and V1."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from technical_agent_v2.adapters.unified_loader import load_csv_history_context
from technical_agent_v2.tools.inference_v2 import DEFAULT_MODEL_DIR
from technical_agent_v21.tools.inference_v21 import V21InferenceAdapter
from technical_agent_v22.adapters.live_client_v22 import (
    build_feed_completeness_meta,
    fetch_daily_snapshot_v22,
)
from technical_agent_v22.schemas import FeedCompletenessMetadataV22

from .graph import build_technical_agent_v221_graph


class TechnicalAgentV221:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, llm_client_override: Any = None):
        self.adapter = V21InferenceAdapter(model_dir=model_dir)
        self.graph = build_technical_agent_v221_graph(
            self.adapter, llm_client_override=llm_client_override
        )

    def analyze_snapshot(
        self,
        *,
        as_of_date: str,
        expected_universe: list[str],
        hist_by_symbol: dict[str, Any],
        live_bars_by_symbol: dict[str, dict[str, Any]],
        prior_observations_by_symbol: Optional[dict[str, list[dict[str, Any]]]] = None,
        status_meta: Optional[dict[str, Any]] = None,
        captured_at_utc: Optional[str] = None,
        feed_complete: Optional[bool] = None,
        feed_completeness_meta: Optional[FeedCompletenessMetadataV22] = None,
        use_llm: bool = False,
        llm_provider: str = "deterministic",
        llm_model: Optional[str] = None,
        llm_timeout_sec: float = 30.0,
        llm_budget_config: Any = None,
        llm_target_symbols: Optional[list[str]] = None,
        evaluation_datetime_utc: Optional[str] = None,
        holiday_source: str = "configured_egx_holidays",
        api_error: Optional[str] = None,
        engine_mode: str = "v221",
    ) -> dict[str, Any]:
        if engine_mode == "v22_rollback":
            return {
                "engine_mode": "v22_rollback",
                "delegated_module": "technical_agent_v22.agent.TechnicalAgentV22",
                "note": "Frozen V2.2 preserved intact for rollback.",
            }
        if engine_mode == "v21_rollback":
            return {
                "engine_mode": "v21_rollback",
                "delegated_module": "technical_agent_v21.agent.TechnicalAgentV21",
                "note": "Frozen V2.1 preserved intact for rollback.",
            }
        if engine_mode == "v20_rollback":
            return {
                "engine_mode": "v20_rollback",
                "delegated_module": "technical_agent_v2.agent.TechnicalAgentV2",
                "note": "Hardened V2.0 preserved intact for rollback.",
            }
        if engine_mode == "v1_rollback":
            return {
                "engine_mode": "v1_rollback",
                "delegated_module": "technical_agent_pack.technical_agent",
                "note": "Frozen V1 rollback preserved intact.",
            }

        fc = feed_completeness_meta or build_feed_completeness_meta(
            expected_universe=expected_universe,
            bars_by_symbol=live_bars_by_symbol,
            status_meta=status_meta,
            captured_at_utc=captured_at_utc,
            independently_verified_feed_complete=feed_complete,
        )
        return self.graph.invoke({
            "as_of_date": as_of_date,
            "expected_universe": expected_universe,
            "raw_bars_by_symbol": hist_by_symbol,
            "latest_meta_by_symbol": live_bars_by_symbol,
            "prior_observations_by_symbol": prior_observations_by_symbol or {},
            "feed_complete": feed_complete,
            "feed_completeness_meta": fc,
            "use_llm": use_llm,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_timeout_sec": llm_timeout_sec,
            "llm_budget_config": llm_budget_config,
            "llm_target_symbols": llm_target_symbols,
            "evaluation_datetime_utc": evaluation_datetime_utc,
            "holiday_source": holiday_source,
            "engine_mode": "v221",
            "api_error": api_error,
        })

    def analyze_live_api(
        self,
        as_of_date: str,
        expected_universe: list[str],
        *,
        base_url: str = "http://127.0.0.1:8000",
        client: Any = None,
        use_llm: bool = False,
        llm_target_symbols: Optional[list[str]] = None,
        evaluation_datetime_utc: Optional[str] = None,
        captured_at_utc: Optional[str] = None,
    ) -> dict[str, Any]:
        snap = fetch_daily_snapshot_v22(
            base_url=base_url,
            as_of_date=as_of_date,
            expected_universe=expected_universe,
            client=client,
            captured_at_utc=captured_at_utc,
        )
        hist = load_csv_history_context(max_trade_date=as_of_date)
        return self.analyze_snapshot(
            as_of_date=as_of_date,
            expected_universe=expected_universe,
            hist_by_symbol=hist,
            live_bars_by_symbol=snap.get("bars_by_symbol", {}),
            feed_complete=None,
            feed_completeness_meta=snap.get("feed_completeness_meta"),
            use_llm=use_llm,
            llm_target_symbols=llm_target_symbols,
            evaluation_datetime_utc=evaluation_datetime_utc,
            api_error=snap.get("error") if not snap.get("ok") else None,
        )
