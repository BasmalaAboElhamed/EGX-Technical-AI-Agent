# Backend Integration Guide

## 1. Current Integration Architecture
| Component | Interface Type | Status |
|---|---|---|
| **Live Data API (`app/`)** | HTTP/REST via FastAPI (`http://127.0.0.1:8000`) | **IMPLEMENTED** |
| **Technical Agent V2.2.1 (`technical_agent_v221/`)** | Python package (`TechnicalAgentV221`) | **IMPLEMENTED** |
| **Dedicated Technical Agent REST Inference Endpoint** | HTTP/REST (e.g. `POST /api/v1/technical-agent/analyze`) | **NOT IMPLEMENTED** *(Integration Gap)* |

> **Call `TechnicalAgentV221` from Python today.** Do not call unimplemented HTTP inference URLs.

## 2. Starting the Existing Live Data API (Docker)
```powershell
docker compose up --build
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/api/v1/status
```
Existing market-data endpoints:
- `GET /api/v1/stocks` — tracked symbol directory
- `GET /api/v1/ohlcv/daily?trade_date=YYYY-MM-DD` — daily OHLCV snapshot across all stocks
- `GET /api/v1/ohlcv/daily/{symbol}` — daily OHLCV history for one stock
- `GET /api/v1/quotes` / `GET /api/v1/quotes/{symbol}` — latest quotes

## 3. Self-Contained Python Examples (Copy-Pasteable, Zero Undefined Variables)

### A. Offline Deterministic Single/Multi-Symbol Inference
```python
from pathlib import Path
import pandas as pd
from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
from technical_agent_v221.agent import TechnicalAgentV221

def make_demo_bar(symbol: str, last_close: float) -> tuple[pd.DataFrame, dict]:
    dates = pd.bdate_range(end="2026-12-18", periods=260)
    closes = [last_close - 10.0 + i * 0.04 for i in range(260)]
    hist_df = pd.DataFrame({
        "symbol": symbol, "trade_date": dates,
        "open": [c - 0.1 for c in closes], "high": [c + 0.6 for c in closes],
        "low": [c - 0.5 for c in closes], "close": closes,
        "volume": [120_000] * 260, "traded_value": [c * 120_000 for c in closes],
        "currency": "EGP",
    })
    bar = enrich_bar_provenance_v22({
        "symbol": symbol, "trade_date": "2026-12-20",
        "open": closes[-1], "high": closes[-1] + 0.7, "low": closes[-1] - 0.4,
        "close": closes[-1] + 0.25, "last_price": closes[-1] + 0.25,
        "previous_close": closes[-1], "volume": 140_000,
        "traded_value": (closes[-1] + 0.25) * 140_000,
        "currency": "EGP", "is_final": True, "open_observed": True,
        "source_timestamp": "2026-12-20T13:15:00Z", "source": "egx_beta_fastapi",
    })
    return hist_df, bar

hist_comi, bar_comi = make_demo_bar("COMI", 95.0)
expected_symbols = ["COMI", "UNKNOWN_SYM"]
hist = {"COMI": hist_comi}
live_bars = {"COMI": bar_comi}

agent = TechnicalAgentV221()
result = agent.analyze_snapshot(
    as_of_date="2026-12-20",
    expected_universe=expected_symbols,
    hist_by_symbol=hist,
    live_bars_by_symbol=live_bars,
    evaluation_datetime_utc="2026-12-20T13:30:00Z",
    use_llm=False,  # deterministic EN/AR output, zero external calls
)
print(result["outputs_by_symbol"]["COMI"].model_dump_json(indent=2))
print(result["outputs_by_symbol"]["UNKNOWN_SYM"].processing_status)
```

### B. Optional Native Gemini Explanations (Requires `GEMINI_API_KEY` in `.env`)
```python
import os
from pathlib import Path
from technical_agent_v2.adapters.unified_loader import load_csv_history_context
from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
from technical_agent_v221.agent import TechnicalAgentV221
from technical_agent_v221.llm.interpreter_v221 import BatchLLMBudgetConfig

assert os.environ.get("GEMINI_API_KEY"), "Set GEMINI_API_KEY before calling with use_llm=True"
as_of_date = "2026-12-20"
expected_symbols = ["COMI"]
hist = load_csv_history_context(csv_dir=Path("csv_output"), max_trade_date=as_of_date)
live_bars = {
    "COMI": enrich_bar_provenance_v22({
        "symbol": "COMI", "trade_date": as_of_date,
        "open": 95.0, "high": 96.0, "low": 94.5, "close": 95.5,
        "last_price": 95.5, "previous_close": 95.0, "volume": 500_000,
        "traded_value": 47_750_000.0, "currency": "EGP",
        "is_final": True, "open_observed": True,
        "source_timestamp": "2026-12-20T13:15:00Z", "source": "egx_beta_fastapi",
    })
}

agent = TechnicalAgentV221()
result = agent.analyze_snapshot(
    as_of_date=as_of_date,
    expected_universe=expected_symbols,
    hist_by_symbol=hist,
    live_bars_by_symbol=live_bars,
    evaluation_datetime_utc="2026-12-20T13:30:00Z",
    use_llm=True,
    llm_provider="gemini",
    llm_model="gemini-2.5-flash",
    llm_timeout_sec=30.0,
    llm_target_symbols=["COMI"],
    llm_budget_config=BatchLLMBudgetConfig(
        max_concurrency=1, max_llm_symbols=1, max_batch_seconds=60.0, max_retries=0, trip_on_429=True
    ),
)
print(result["outputs_by_symbol"]["COMI"].interpretation.model_dump_json(indent=2))
```
On any provider error (missing key, timeout, HTTP 429, invalid JSON, schema/grounding failure), the agent returns `source="deterministic_fallback"` (`sdk_retry_attempts=0`, zero provider switching) while keeping all authoritative numeric outputs unchanged.

## 4. Proposed Minimal Optional REST Adapter (Future Separate Authorization)
A thin FastAPI router (`app/api/routes_technical_agent.py`) wrapping a singleton `TechnicalAgentV221()` with `POST /api/v1/technical-agent/analyze` and `GET /api/v1/technical-agent/health`. **Not implemented in this release.**
