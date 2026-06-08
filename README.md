# ShelfSense — Retail Demand & Inventory Intelligence

> An end-to-end platform that **forecasts product demand, flags stockout & spoilage risk, measures promotion uplift, and explains every recommendation** — built on real retail data and deployed as a live web app.

**Why this exists:** I work the floor at a large retailer. I watched stockouts and over-ordering happen in real time, so I built the system that predicts them. Every module is justified by that problem — nothing is bolted on for show.

This one project spans four roles: **Data Engineering** (ingestion + ETL + warehouse), **Data Science / ML** (forecasting, anomaly, uplift, SHAP), **Data Analysis** (BI + insight), and **SWE** (FastAPI service, dashboard, tests, CI/CD).

---

## Architecture

```
   OFFLINE (Colab / local)                         ONLINE (free-tier deploy)
 ┌────────────────────────────┐
 │ real or synthetic retail   │        Supabase / Postgres ◄── features, forecasts,
 │ panel + weather + holidays │              ▲                   alerts, segments
 │        │                   │              │
 │  ETL → feature engineering │        FastAPI + WebSocket  (HF Spaces, Docker)
 │        │                   │        /forecast /stockout /anomaly /explain /brief
 │  forecast ladder           │              │
 │  ARIMA → LGBM/XGB(Optuna)  │              ▼
 │        → LSTM              │        Streamlit dashboard (HF Spaces) — live demo
 │  stockout(SMOTE) · anomaly │        + Next.js / Vercel front end (flagship UI)
 │  (IsoForest) · SHAP · PCA  │              │
 │        │                   │              ▼
 │  MLflow registry ──────────┼──►    Claude → plain-English daily store briefing
 └────────────────────────────┘
```

## Data strategy — a resilient source ladder

Sandboxed/offline environments and missing API keys must never break the build, so the
loader tries sources in order and records which one it used (honest banner in the UI):

1. **Rossmann Store Sales** (Kaggle) — needs `~/.kaggle/kaggle.json`. Primary real source.
2. **UCI Online Retail II** — no auth, reshaped to daily store/product demand.
3. **Synthetic realistic panel** — always works, fully offline. Trend + weekly/yearly
   seasonality + promo lift + price elasticity + weather sensitivity + payday spikes.

Weather comes from **open-meteo** (no key). Holidays from the `holidays` package.
`metadata.json` records `data_is_real` so the dashboard and README never overstate what's behind a number.

## Tech stack

| Layer | Tools |
|---|---|
| Data / ETL | pandas, NumPy, PyArrow; **PySpark** (optional, offline M5 big-data ETL) |
| Modeling | scikit-learn, LightGBM, XGBoost, Optuna, statsmodels (ARIMA), TensorFlow/LSTM (optional) |
| Imbalanced / anomaly | imbalanced-learn (SMOTE), IsolationForest |
| Explainability | SHAP |
| Tracking | MLflow |
| Serving | FastAPI, Uvicorn, WebSockets |
| Dashboard | Streamlit + Plotly (live demo); Next.js + TypeScript on Vercel (flagship UI) |
| Geospatial | GeoPandas, Folium |
| LLM | Claude API (daily briefing + "ask your data") |
| Ops | uv, pytest, ruff, GitHub Actions, Docker (HF Spaces) |

## Repo layout

```
src/shelfsense/
  config.py            # central settings (SHELFSENSE_* env)
  data/                # generate (synthetic), load (source ladder), weather, holidays
  features/            # leakage-free feature engineering
  models/              # forecast, stockout, anomaly, uplift, segment, explain
  api/                 # FastAPI + WebSocket service
  llm/                 # Claude briefing
dashboard/             # Streamlit app
scripts/               # build_dataset, train, serve, deploy
notebooks/             # EDA + offline Spark M5 ETL
tests/
```

## Quickstart

```bash
uv sync                                   # build the .venv (py3.11)
uv run python scripts/build_dataset.py    # synthetic by default; --source auto for real
uv run python scripts/train.py            # forecasting ladder + stockout + anomaly (MLflow)
uv run uvicorn shelfsense.api.main:app --reload   # API at :8000/docs
uv run streamlit run dashboard/app.py     # dashboard
```

## Build status

- [x] Repo scaffold, config, tooling (uv / ruff / pytest)
- [ ] Data layer — synthetic generator + source-ladder loader + weather/holidays
- [ ] Feature engineering (leakage-free, walk-forward safe)
- [ ] Forecasting ladder (random-walk → ARIMA → LGBM/XGB+Optuna → LSTM) + MLflow
- [ ] Stockout (SMOTE) + anomaly (IsolationForest) + SHAP reason-codes
- [ ] Promo uplift / A-B module
- [ ] Store segmentation (PCA + K-means) + geospatial map
- [ ] FastAPI + WebSocket service + pytest
- [ ] Streamlit dashboard → deploy live (HF Spaces)
- [ ] Claude briefing layer
- [ ] Next.js / Vercel front end
- [ ] GitHub Actions CI/CD + nightly retrain

## Honest guardrails

- **Disk-aware:** full 42M-row M5 Spark ETL is an *offline/Colab* artifact; the live
  pipeline runs on a lean panel so it deploys on free tiers.
- **Data honesty:** the UI states whether numbers come from real or synthetic data.
- **LSTM on Apple Silicon:** train via a manual eager loop in a separate process —
  Keras `model.fit` can deadlock on this TF/M-series combo.
- **No fake metrics:** benchmarks are reported as measured, even when a simple baseline wins.

---

*Part of a job-ready capstone portfolio. Built one module at a time, each demo-able.*
