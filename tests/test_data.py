"""Tests for the data layer: synthetic generator, holidays, weather, loader."""

from __future__ import annotations

from datetime import date

import pandas as pd

from shelfsense.config import Settings
from shelfsense.data.generate import CANONICAL_COLUMNS, generate
from shelfsense.data.holidays import holiday_frame
from shelfsense.data.load import load
from shelfsense.data.weather import _synthetic_weather


def _small_cfg(**kw) -> Settings:
    base = {"n_stores": 3, "n_items": 5, "start": date(2022, 1, 1), "end": date(2022, 3, 31)}
    base.update(kw)
    return Settings(**base)


def test_generate_shape_and_columns():
    cfg = _small_cfg()
    p = generate(cfg)
    days = (cfg.end - cfg.start).days + 1
    assert len(p.panel) == cfg.n_stores * cfg.n_items * days
    for col in CANONICAL_COLUMNS:
        assert col in p.panel.columns
    assert p.panel["units"].min() >= 0
    assert set(p.stores["store_id"]) == set(p.panel["store_id"])
    assert len(p.items) == cfg.n_items
    assert {"lat", "lon"}.issubset(p.stores.columns)


def test_generate_is_deterministic():
    a = generate(_small_cfg()).panel
    b = generate(_small_cfg()).panel
    pd.testing.assert_frame_equal(a, b)


def test_event_rates_plausible():
    p = generate(_small_cfg(n_stores=10, n_items=20)).panel
    assert 0.02 < p["on_promo"].mean() < 0.25
    assert 0 < p["stockout"].mean() < 0.10  # rare but present
    assert p["units"].max() > p["units"].median()


def test_promo_lifts_demand():
    # on-promo rows should sell more than off-promo on average (direct + price effect)
    p = generate(_small_cfg(n_stores=10, n_items=20)).panel
    assert p.loc[p["on_promo"] == 1, "units"].mean() > p.loc[p["on_promo"] == 0, "units"].mean()


def test_holidays():
    h = holiday_frame(date(2022, 1, 1), date(2022, 12, 31))
    assert h["is_holiday"].sum() >= 5
    assert int(h.loc[h["date"] == pd.Timestamp("2022-01-01"), "is_holiday"].iloc[0]) == 1


def test_weather_synthetic_fallback():
    df = _synthetic_weather(date(2022, 1, 1), date(2022, 1, 31), lat=-37.8)
    assert list(df.columns) == ["date", "temp_c", "precip_mm"]
    assert len(df) == 31
    assert df["precip_mm"].min() >= 0


def test_load_synthetic_metadata():
    ds = load(_small_cfg())
    assert ds.meta["source"] == "synthetic"
    assert ds.meta["data_is_real"] is False
    assert ds.meta["n_rows"] == len(ds.panel)
    assert ds.meta["date_start"] == "2022-01-01"
