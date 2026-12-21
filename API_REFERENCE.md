# API Reference — Live Data API & Python Technical Agent

## Part A: Existing Live Data API Endpoints (FastAPI — IMPLEMENTED)
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service, database, and source health |
| `GET` | `/api/v1/status` | Collection status and data freshness |
| `GET` | `/api/v1/metrics` | System metrics, poller stats, DB counts |
| `GET` | `/api/v1/stocks` | Tracked EGX stock directory |
| `GET` | `/api/v1/stocks/{symbol}` | Directory entry plus latest quote |
| `GET` | `/api/v1/quotes` | Latest quote for every tracked stock |
| `GET` | `/api/v1/quotes/{symbol}` | Latest quote for one stock |
| `GET` | `/api/v1/quotes/{symbol}/history` | Historical quote observations |
| `GET` | `/api/v1/ohlcv/daily` | Daily OHLCV snapshot for all stocks on one trade date |
| `GET` | `/api/v1/ohlcv/daily/{symbol}` | Daily OHLCV history for one stock |
| `GET` | `/api/v1/market/summary` | Locally computed market summary estimate |
| `GET` | `/api/v1/live/stream` | Feature-flagged SSE quote stream |
| `GET` | `/api/v1/live/intraday/{symbol}` | Feature-flagged locally derived intraday bars |

## Part B: Technical Agent HTTP Inference Endpoints
- **Status:** **NOT IMPLEMENTED.** Do not call non-existent HTTP inference URLs.

## Part C: Technical Agent Python API (`technical_agent_v221.agent.TechnicalAgentV221` — IMPLEMENTED)
### `TechnicalAgentV221(model_dir=DEFAULT_MODEL_DIR, llm_client_override=None)`
- `analyze_snapshot(as_of_date, expected_universe, hist_by_symbol, live_bars_by_symbol, *, prior_observations_by_symbol=None, status_meta=None, captured_at_utc=None, feed_complete=None, feed_completeness_meta=None, use_llm=False, llm_provider="deterministic", llm_model=None, llm_timeout_sec=30.0, llm_budget_config=None, llm_target_symbols=None, evaluation_datetime_utc=None, holiday_source="configured_egx_holidays", api_error=None, engine_mode="v221") -> dict`
- `analyze_live_api(as_of_date, expected_universe, *, base_url="http://127.0.0.1:8000", client=None, use_llm=False, llm_target_symbols=None, evaluation_datetime_utc=None, captured_at_utc=None) -> dict`

### Supported Rollback Modes (`engine_mode`)
- `"v221"` (default, active)
- `"v22_rollback"`, `"v21_rollback"`, `"v20_rollback"` — **SUPPORTED** (return delegation metadata; target packages bundled).
- `"v1_rollback"` — **hook present, `technical_agent_pack/` excluded from repository** (unsupported from fresh clone).
