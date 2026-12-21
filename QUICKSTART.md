# QUICKSTART — EGX Technical AI Agent (`v2.2.1-rev3`)

## 1. Prerequisites
- Python `3.10.11` (verified environment: `google-genai==1.75.0`, `lightgbm==4.7.0`, `scikit-learn==1.7.2`, `pydantic==2.14.4`, `langgraph==1.2.25`).
- Optional: Docker Desktop (only for running the Live Data API container).
- Optional: Google Gemini API key (only if enabling `use_llm=True` Gemini explanations; deterministic EN/AR explanations work offline with zero API keys).

## 2. Clone & Install
```powershell
git clone https://github.com/BasmalaAboElhamed/EGX-Technical-AI-Agent.git
cd EGX-Technical-AI-Agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> Fresh-machine installation has **not** yet been verified independently of the author's existing `venv_ml_research` environment.

## 3. Configure Environment (Consistent with `.env.example`)
```powershell
Copy-Item .env.example .env
```
Key optional Technical Agent settings in `.env.example`:
- `GEMINI_API_KEY=` (leave blank for offline deterministic mode; never commit `.env`)
- `GEMINI_MODEL=gemini-2.5-flash`
- `EGX_LIVE_API_BASE_URL=http://127.0.0.1:8000`
- `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`

Live Data API settings (`EGX_SOURCE_BASE_URL`, `EGX_SOURCE_PATH`, `EGX_FETCH_MODE`, `EGX_DATABASE_PATH`, `EGX_MARKET_TIMEZONE`, etc.) are all documented inline in `.env.example`.

## 4. Historical CSV Schema & Setup
- **Filename pattern:** `csv_output/<symbol>_history.csv` (100 original files attributed to **Investing.com**; third-party redistribution permission remains **`BLOCKED_PENDING_PROVIDER_PERMISSION`**).
- **Exact columns (8):** `date,open,high,low,close,adjusted_close,change,volume`
- **Sample row:** `2005-01-02,3.27,3.27,3.13,3.17,,-1.55%,98312`
- Pass explicitly in Python via `load_csv_history_context(csv_dir=Path("csv_output"), max_trade_date="2026-12-20")`.

## 5. Run the Portable Offline Smoke Tests & Example
```powershell
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:NUMEXPR_NUM_THREADS="1"
python examples/run_technical_agent_v221_example.py
python -m pytest tests/test_portable_v221_offline_smoke.py -v
```
Both commands require **zero** external network calls, **zero** API keys, **zero** SQLite DBs, and **zero** hardcoded workspace paths.
