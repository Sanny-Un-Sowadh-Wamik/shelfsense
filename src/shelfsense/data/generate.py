"""Synthetic but realistic retail demand panel (store × item × day).

Deterministic given a seed. Encodes the structure that real forecasting / stockout /
uplift models must learn: trend, weekly & yearly seasonality, promotions with price
cuts, price elasticity, weather sensitivity, payday spikes, holidays, rare stockouts,
and injected anomalies. Hidden ground-truth columns (``demand_true``, ``is_anomaly``)
let us score detectors honestly.

Returns a :class:`Panel` bundling the long panel plus store/item metadata.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Settings, settings
from .holidays import holiday_frame
from .weather import get_weather

# Department behaviour: price range, temp sensitivity, holiday/weekend lift,
# yearly seasonal amplitude, and whether the goods are perishable (spoilage risk).
DEPTS: dict[str, dict] = {
    "Beverages": {"price": (2, 6), "weather": 0.35, "holiday": 0.15, "weekend": 0.10, "yearly_amp": 0.30, "perishable": False},
    "Alcohol": {"price": (8, 40), "weather": 0.20, "holiday": 0.45, "weekend": 0.30, "yearly_amp": 0.20, "perishable": False},
    "Snacks": {"price": (1, 5), "weather": 0.05, "holiday": 0.20, "weekend": 0.20, "yearly_amp": 0.10, "perishable": False},
    "Dairy": {"price": (1, 8), "weather": -0.05, "holiday": 0.10, "weekend": 0.05, "yearly_amp": 0.08, "perishable": True},
    "Produce": {"price": (1, 10), "weather": 0.10, "holiday": 0.10, "weekend": 0.10, "yearly_amp": 0.25, "perishable": True},
    "Bakery": {"price": (1, 7), "weather": -0.05, "holiday": 0.30, "weekend": 0.15, "yearly_amp": 0.10, "perishable": True},
    "Frozen": {"price": (2, 12), "weather": 0.15, "holiday": 0.10, "weekend": 0.10, "yearly_amp": 0.18, "perishable": False},
    "Household": {"price": (2, 20), "weather": 0.0, "holiday": 0.05, "weekend": 0.05, "yearly_amp": 0.05, "perishable": False},
}

CANONICAL_COLUMNS = ["date", "store_id", "item_id", "dept", "price", "on_promo", "units", "stockout"]

_REGIONS = ["North", "South", "East", "West", "Central"]
_REGION_OFFSET = {
    "North": (0.09, 0.0), "South": (-0.09, 0.0), "East": (0.0, 0.11),
    "West": (0.0, -0.11), "Central": (0.0, 0.0),
}


@dataclass
class Panel:
    panel: pd.DataFrame      # long store×item×day sales
    stores: pd.DataFrame     # store_id, region, lat, lon, size
    items: pd.DataFrame      # item_id, dept, base_price, perishable, elasticity
    weather_source: str      # "open-meteo" | "cache" | "synthetic"


def _build_stores(rng: np.random.Generator, n: int, lat0: float, lon0: float) -> pd.DataFrame:
    ids = [f"S{i + 1:02d}" for i in range(n)]
    regions = rng.choice(_REGIONS, n)
    offs = np.array([_REGION_OFFSET[r] for r in regions])
    return pd.DataFrame(
        {
            "store_id": ids,
            "region": regions,
            "lat": (lat0 + offs[:, 0] + rng.normal(0, 0.02, n)).round(5),
            "lon": (lon0 + offs[:, 1] + rng.normal(0, 0.02, n)).round(5),
            "store_size": rng.normal(0.0, 0.35, n),  # log demand multiplier
        }
    )


def _build_items(rng: np.random.Generator, n: int) -> pd.DataFrame:
    depts = rng.choice(list(DEPTS), n)
    return pd.DataFrame(
        {
            "item_id": [f"I{i + 1:03d}" for i in range(n)],
            "dept": depts,
            "base_pop": rng.normal(1.5, 0.6, n),  # log-scale base demand
            "base_price": np.array([rng.uniform(*DEPTS[d]["price"]) for d in depts]).round(2),
            "elasticity": rng.uniform(0.6, 1.8, n),
            "promo_freq": rng.uniform(0.04, 0.18, n),  # weekly promo probability
            "promo_strength": np.log(rng.uniform(1.3, 2.2, n)),  # direct demand lift
            "promo_discount": rng.uniform(0.15, 0.35, n),
            "trend": rng.normal(0.0, 0.12, n),  # total log change over the period
            "yearly_phase": rng.uniform(0, 2 * np.pi, n),
            "weather_sens": np.array([DEPTS[d]["weather"] for d in depts]),
            "holiday_sens": np.array([DEPTS[d]["holiday"] for d in depts]),
            "weekend_sens": np.array([DEPTS[d]["weekend"] for d in depts]),
            "yearly_amp": np.array([DEPTS[d]["yearly_amp"] for d in depts]),
            "perishable": np.array([DEPTS[d]["perishable"] for d in depts]),
        }
    )


def _build_days(cfg: Settings) -> tuple[pd.DataFrame, str]:
    wx, wx_source = get_weather(cfg.start, cfg.end)
    hol = holiday_frame(cfg.start, cfg.end)
    days = wx.merge(hol[["date", "is_holiday"]], on="date", how="left")
    days["is_holiday"] = days["is_holiday"].fillna(0).astype(int)

    d = days["date"]
    n = len(days)
    days["week_idx"] = ((d - d.iloc[0]).dt.days // 7).astype(int)
    days["dow"] = d.dt.dayofweek
    days["is_weekend"] = (days["dow"] >= 5).astype(int)
    days["doy"] = d.dt.dayofyear
    days["t_frac"] = np.linspace(0.0, 1.0, n)
    days["payday"] = d.dt.day.isin([1, 2, 15, 16]).astype(int)
    # standardise temperature for a unit-free weather effect
    days["temp_z"] = (days["temp_c"] - days["temp_c"].mean()) / (days["temp_c"].std() + 1e-9)
    return days, wx_source


def _assign_promos(rng: np.random.Generator, stores: pd.DataFrame, items: pd.DataFrame,
                   weeks: np.ndarray) -> pd.DataFrame:
    weeks = np.unique(weeks)
    grid = (
        stores[["store_id"]].merge(items[["item_id", "promo_freq"]], how="cross")
        .merge(pd.DataFrame({"week_idx": weeks}), how="cross")
    )
    grid["on_promo"] = (rng.random(len(grid)) < grid["promo_freq"]).astype(int)
    return grid[["store_id", "item_id", "week_idx", "on_promo"]]


def generate(cfg: Settings | None = None) -> Panel:
    """Generate the full synthetic panel and its store/item metadata."""
    cfg = cfg or settings
    rng = np.random.default_rng(cfg.seed)

    stores = _build_stores(rng, cfg.n_stores, cfg.melb_lat, cfg.melb_lon)
    items = _build_items(rng, cfg.n_items)
    days, weather_source = _build_days(cfg)

    # store × item × day cross product
    panel = (
        stores[["store_id", "store_size"]]
        .merge(items.drop(columns=["promo_freq"]), how="cross")
        .merge(days, how="cross")
    )
    promos = _assign_promos(rng, stores, items, days["week_idx"].to_numpy())
    panel = panel.merge(promos, on=["store_id", "item_id", "week_idx"], how="left")
    panel["on_promo"] = panel["on_promo"].fillna(0).astype(int)

    # price: base, discounted while on promo
    panel["price"] = np.where(
        panel["on_promo"] == 1,
        panel["base_price"] * (1 - panel["promo_discount"]),
        panel["base_price"],
    ).round(2)

    # ---- demand model (log-linear) ----
    log_mu = (
        panel["base_pop"]
        + panel["store_size"]
        + panel["trend"] * (panel["t_frac"] - 0.5)
        + panel["weekend_sens"] * panel["is_weekend"]
        + panel["yearly_amp"] * np.cos(2 * np.pi * panel["doy"] / 365.25 + panel["yearly_phase"])
        + panel["holiday_sens"] * panel["is_holiday"]
        + 0.08 * panel["payday"]
        + panel["weather_sens"] * panel["temp_z"]
        + panel["promo_strength"] * panel["on_promo"]
        - panel["elasticity"] * np.log(panel["price"] / panel["base_price"])
    )
    overdispersion = rng.normal(0.0, 0.15, len(panel))
    mu = np.exp(log_mu.to_numpy() + overdispersion).clip(0.05, None)
    demand_true = rng.poisson(mu)

    # ---- stockouts: driven by demand pressure (spikes outrun replenishment) ----
    # Reference = each store-item's typical demand; a busy day (pressure > 1) is where
    # actual demand outruns the stock kept for an average day → realistic, learnable.
    mu_ref = (
        pd.Series(mu)
        .groupby([panel["store_id"].to_numpy(), panel["item_id"].to_numpy()])
        .transform("median")
        .to_numpy()
    )
    pressure = mu / (mu_ref + 1e-9)
    stockout_prob = np.clip(
        0.006
        + 0.10 * np.clip(pressure - 1.0, 0, None)
        + 0.05 * panel["on_promo"].to_numpy()
        + 0.04 * panel["is_holiday"].to_numpy(),
        0.0, 0.5,
    )
    stockout = (rng.random(len(panel)) < stockout_prob).astype(int)
    capacity = np.floor(demand_true * rng.uniform(0.3, 0.7, len(panel))).astype(int)
    units = np.where(stockout == 1, np.minimum(demand_true, capacity), demand_true)

    # ---- injected anomalies (data-quality / spoilage spikes & drops) ----
    is_anom = (rng.random(len(panel)) < 0.0015).astype(int)
    spike = rng.random(len(panel)) < 0.5
    units = np.where(is_anom == 1, np.where(spike, units * rng.integers(4, 9, len(panel)),
                                            (units * 0.1).astype(int)), units)

    panel["units"] = np.maximum(units, 0).astype(int)
    panel["demand_true"] = demand_true.astype(int)
    panel["stockout"] = stockout
    panel["is_anomaly"] = is_anom

    panel = panel[CANONICAL_COLUMNS + ["demand_true", "is_anomaly"]].sort_values(
        ["store_id", "item_id", "date"]
    ).reset_index(drop=True)
    items_meta = items[["item_id", "dept", "base_price", "perishable", "elasticity"]].copy()
    return Panel(panel=panel, stores=stores, items=items_meta, weather_source=weather_source)
