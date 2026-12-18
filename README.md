# DIAMOND.AI // Quant Valuation, Market Drift & Price Forecaster

An AI diamond pricing, recent market analytics, and future price forecasting platform
(FastAPI + scikit-learn backend, vanilla JS / Canvas frontend).

## Project structure

```
diamond-ai/
├── app/                      # FastAPI backend  (Vercel auto-detects app/main.py)
│   ├── main.py               # API routes
│   ├── ml_core.py            # features + ensemble model
│   ├── market_engine.py      # market drift / comps / CSV analysis
│   ├── forecast_engine.py    # price forecasting + backtest
│   ├── build_market_data.py  # market calibration + data generator
│   ├── train.py              # (re)trains the model
│   ├── test_api.py           # tests
│   ├── model_io.py           # loads the model from chunk files
│   ├── model_parts/          # trained model split in 12 MB chunks (GitHub 25 MB limit)
│   ├── data/  *.json  *.csv  # runtime data + training data
├── public/                   # Frontend (served from Vercel CDN)
├── requirements.txt          # runtime deps (pinned)
├── requirements-dev.txt      # + test deps
└── .python-version           # 3.12
```

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://localhost:8000 (UI + API) and http://localhost:8000/docs (API docs).

## Run tests

```bash
pip install -r requirements-dev.txt
python -m pytest app/test_api.py -q
```

## Retrain the model (optional)

```bash
cd app
python train.py                  # regenerates model_parts/, metrics.json, baseline.json, errors.csv
python build_market_data.py      # regenerates data/*.csv
```
If you retrain with a different scikit-learn version, update the pin in `requirements.txt` to match.

## Deploy on Vercel

1. Push this folder to a GitHub repo (the folder containing `app/` and `public/` must be the repo root).
2. On vercel.com: **Add New → Project → import the repo**. Framework preset: FastAPI/Other (auto-detected).
   Leave build/output settings empty. No environment variables are needed.
3. Click **Deploy**.

The first request after idle may take a few seconds (cold start while the model loads).

## What's inside

1. **Dual-mode ensemble ML predictor** (`app/ml_core.py`, `app/train.py`) - 4C-only and full-geometry models,
   conformalized 80% fair-value ranges, per-stone feature attribution and 5x5 sensitivity matrix.
2. **Market intelligence & drift engine** (`app/market_engine.py`) - 2018-2026 market index series,
   recent-listing comps, PSI / KS drift diagnostics, custom CSV upload.
3. **Forecasting engine** (`app/forecast_engine.py`) - Holt-Winters + Ridge AR + Monte Carlo ensemble,
   scenario presets, Natural vs Lab-Grown comparison, walk-forward backtest.
4. **Quant terminal UI** (`public/`) - 5 tabs, 3D diamond canvas, canvas charts, light/dark theme.
