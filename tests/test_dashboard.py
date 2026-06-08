"""Dashboard smoke test (Streamlit AppTest) + briefing template test."""

from __future__ import annotations

import pytest

from shelfsense.config import settings
from shelfsense.llm.briefing import template_briefing


def test_briefing_template_without_key():
    facts = {
        "date": "2023-12-31", "stores": 20, "products": 60, "avg_daily_forecast": 6.1,
        "n_stockout_alerts": 25,
        "top_stockout_risks": [{"store": "S07", "product": "I045", "risk": 0.51}],
        "n_anomalies": 25, "top_anomalies": [], "promo_lift_pct": 95.3,
    }
    text = template_briefing(facts)
    assert "Daily briefing" in text
    assert "S07" in text
    assert "95.3%" in text


@pytest.mark.skipif(
    not (settings.artifacts / "serving.parquet").exists(),
    reason="serving artifacts not built — run scripts/build_serving.py",
)
def test_dashboard_renders_without_exception():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("dashboard/app.py", default_timeout=90).run()
    assert not at.exception
