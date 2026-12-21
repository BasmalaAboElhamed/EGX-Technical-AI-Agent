"""LangGraph state definition for Technical Agent V2.1."""
from __future__ import annotations

from typing import Any, Optional, TypedDict
from .schemas import TechnicalAgentV21Output


class AgentV21State(TypedDict, total=False):
    as_of_date: str
    expected_universe: list[str]
    raw_bars_by_symbol: dict[str, Any]
    latest_meta_by_symbol: dict[str, dict[str, Any]]
    feed_complete: Optional[bool]
    use_llm: bool
    llm_provider: str
    llm_model: Optional[str]
    llm_timeout_sec: float
    llm_budget_config: Any
    llm_target_symbols: Optional[list[str]]
    evaluation_datetime_utc: Optional[str]
    holiday_source: Optional[str]
    engine_mode: str
    feature_rows: dict[str, dict[str, Any]]
    eligible_symbols: list[str]
    outputs_by_symbol: dict[str, TechnicalAgentV21Output]
    api_error: Optional[str]
    summary_stats: dict[str, Any]
