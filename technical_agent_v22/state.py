"""LangGraph state definition for Technical Agent V2.2."""
from __future__ import annotations

from typing import Any, Optional, TypedDict
from .schemas import FeedCompletenessMetadataV22, TechnicalAgentV22Output


class AgentV22State(TypedDict, total=False):
    as_of_date: str
    expected_universe: list[str]
    raw_bars_by_symbol: dict[str, Any]
    latest_meta_by_symbol: dict[str, dict[str, Any]]
    prior_observations_by_symbol: dict[str, list[dict[str, Any]]]
    feed_complete: Optional[bool]
    feed_completeness_meta: Optional[FeedCompletenessMetadataV22]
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
    price_prov_by_symbol: dict[str, dict[str, Any]]
    finality_prov_by_symbol: dict[str, dict[str, Any]]
    outputs_by_symbol: dict[str, TechnicalAgentV22Output]
    api_error: Optional[str]
    summary_stats: dict[str, Any]
