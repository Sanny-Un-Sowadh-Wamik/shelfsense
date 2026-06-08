"""API tests via FastAPI TestClient. Requires serving artifacts + the 'explain' extra.

Skips cleanly when artifacts aren't built, so a bare CI checkout doesn't fail:
    uv run python scripts/build_serving.py
    uv run --extra explain pytest tests/test_api.py
"""

from __future__ import annotations

import pytest

from shelfsense.config import settings

pytestmark = pytest.mark.skipif(
    not (settings.artifacts / "serving.parquet").exists(),
    reason="serving artifacts not built — run scripts/build_serving.py",
)


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from shelfsense.api.main import _CACHE, app

    _CACHE.clear()
    return TestClient(app)


def test_health_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["serving_rows"] > 0


def test_forecast_series(client):
    st = client.get("/stores").json()
    it = client.get("/items", params={"store_id": st[0]}).json()
    fc = client.get("/forecast", params={"store_id": st[0], "item_id": it[0]}).json()
    assert len(fc["dates"]) == len(fc["forecast"]) == len(fc["actual"]) > 0


def test_risk_and_explain(client):
    st = client.get("/stores").json()[0]
    it = client.get("/items", params={"store_id": st}).json()[0]
    rk = client.get("/risk", params={"store_id": st, "item_id": it}).json()
    assert 0.0 <= rk["stockout_proba"] <= 1.0
    ex = client.get("/explain", params={"store_id": st, "item_id": it}).json()
    assert len(ex["reasons"]) >= 1
    assert {"feature", "shap", "value"} <= set(ex["reasons"][0])


def test_uplift_segments_alerts(client):
    assert "overall" in client.get("/uplift").json()
    assert isinstance(client.get("/segments").json(), list)
    assert len(client.get("/alerts").json()) > 0


def test_ws_alerts_stream(client):
    with client.websocket_connect("/ws/alerts") as ws:
        msg = ws.receive_json()
        assert {"store_id", "item_id", "type", "score"} <= set(msg)


def test_missing_series_404(client):
    r = client.get("/forecast", params={"store_id": "NOPE", "item_id": "NOPE"})
    assert r.status_code == 404
