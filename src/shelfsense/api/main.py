"""ShelfSense API — serves precomputed forecasts, risk, explanations, and live alerts.

Endpoints: /health /stores /items /forecast /risk /explain /uplift /segments /alerts
and a WebSocket /ws/alerts that streams restock/spoilage alerts.

Artifacts are loaded lazily on first request so the container starts instantly.
"""

from __future__ import annotations

import asyncio
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from ..config import settings

app = FastAPI(title="ShelfSense API", version="0.1.0",
              description="Retail demand & inventory intelligence.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_CACHE: dict = {}
ART = settings.artifacts


def _load() -> dict:
    if _CACHE:
        return _CACHE
    proc = settings.data_processed
    _CACHE["serving"] = pd.read_parquet(ART / "serving.parquet")
    _CACHE["alerts"] = pd.read_parquet(ART / "alerts.parquet")
    _CACHE["latest"] = pd.read_parquet(ART / "latest_features.parquet")
    _CACHE["stockout"] = joblib.load(ART / "stockout_model.joblib")
    stores_p = proc / "stores.parquet"
    _CACHE["stores"] = pd.read_parquet(stores_p) if stores_p.exists() else pd.DataFrame()
    up = ART / "uplift.json"
    _CACHE["uplift"] = json.loads(up.read_text()) if up.exists() else {}
    seg = ART / "segments.csv"
    _CACHE["segments"] = pd.read_csv(seg) if seg.exists() else pd.DataFrame()
    meta = proc / "metadata.json"
    _CACHE["meta"] = json.loads(meta.read_text()) if meta.exists() else {}
    return _CACHE


def _series(store_id: str, item_id: str) -> pd.DataFrame:
    s = _load()["serving"]
    sub = s[(s["store_id"] == store_id) & (s["item_id"] == item_id)].sort_values("date")
    if sub.empty:
        raise HTTPException(404, f"no series for {store_id}/{item_id}")
    return sub


@app.get("/health")
def health():
    try:
        c = _load()
        return {"status": "ok", "serving_rows": int(len(c["serving"])),
                "data_is_real": c["meta"].get("data_is_real")}
    except Exception as exc:  # noqa: BLE001
        return {"status": "degraded", "error": str(exc)}


@app.get("/stores")
def stores():
    return sorted(_load()["serving"]["store_id"].unique().tolist())


@app.get("/items")
def items(store_id: str):
    s = _load()["serving"]
    return sorted(s.loc[s["store_id"] == store_id, "item_id"].unique().tolist())


@app.get("/forecast")
def forecast(store_id: str, item_id: str):
    sub = _series(store_id, item_id)
    return {
        "store_id": store_id, "item_id": item_id,
        "dates": [d.strftime("%Y-%m-%d") for d in pd.to_datetime(sub["date"])],
        "actual": sub["units"].tolist(),
        "forecast": sub["forecast"].tolist(),
    }


@app.get("/risk")
def risk(store_id: str, item_id: str):
    sub = _series(store_id, item_id)
    last = sub.iloc[-1]
    return {
        "store_id": store_id, "item_id": item_id,
        "stockout_proba": float(last["stockout_proba"]),
        "anomaly_score": float(last["anomaly_score"]),
        "stockout_series": sub["stockout_proba"].tolist(),
        "anomaly_series": sub["anomaly_score"].tolist(),
    }


@app.get("/explain")
def explain(store_id: str, item_id: str, top: int = 6):
    """SHAP reason-codes for the stockout-risk model on the latest observation."""
    from ..models.explain import explain_prediction

    c = _load()
    lf = c["latest"]
    row = lf[(lf["store_id"] == store_id) & (lf["item_id"] == item_id)]
    if row.empty:
        raise HTTPException(404, f"no features for {store_id}/{item_id}")
    so = c["stockout"]
    x = row[so["features"]].copy()
    for col in ("dow", "month"):
        if col in x.columns:
            x[col] = x[col].astype(int)
    return {"store_id": store_id, "item_id": item_id, "for": "stockout_risk",
            "reasons": explain_prediction(so["model"], x, top=top)}


@app.get("/uplift")
def uplift():
    return _load()["uplift"]


@app.get("/segments")
def segments():
    seg = _load()["segments"]
    return seg.to_dict(orient="records") if not seg.empty else []


@app.get("/alerts")
def alerts():
    return _load()["alerts"].to_dict(orient="records")


@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket):
    await ws.accept()
    rows = _load()["alerts"].to_dict(orient="records")
    try:
        i = 0
        while True:
            if rows:
                r = rows[i % len(rows)]
                await ws.send_json({
                    "store_id": r["store_id"], "item_id": r["item_id"],
                    "dept": r["dept"], "type": r["type"], "score": round(float(r["score"]), 4),
                })
                i += 1
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        return
