"""Tests for promo uplift and store segmentation."""

from __future__ import annotations

from datetime import date

from shelfsense.config import Settings
from shelfsense.data.generate import generate
from shelfsense.models.segment import segment_stores
from shelfsense.models.uplift import measure_uplift


def _panel():
    cfg = Settings(n_stores=8, n_items=10, start=date(2022, 1, 1), end=date(2022, 8, 31))
    return generate(cfg).panel


def test_uplift_recovers_significant_positive_lift():
    over = measure_uplift(_panel())["overall"]
    assert over["lift_pct"] > 0           # promos genuinely lift demand in the generator
    assert over["p_value"] < 0.05         # and it's statistically significant
    assert over["naive_lift_pct"] > 0


def test_uplift_by_item_table():
    up = measure_uplift(_panel(), by_item=True)
    assert len(up["by_item"]) >= 1
    assert {"item_id", "lift_pct", "p_value"}.issubset(up["by_item"].columns)


def test_segment_assigns_every_store():
    seg = segment_stores(_panel(), k=4)
    assert len(seg.profiles) == 8
    assert seg.profiles["cluster"].between(0, seg.k - 1).all()
    assert 1 <= seg.profiles["cluster"].nunique() <= seg.k
    assert len(seg.explained_var) >= 1
