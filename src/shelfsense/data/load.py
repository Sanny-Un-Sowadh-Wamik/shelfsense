"""Source-ladder dataset loader.

Tries real sources where possible and falls back to the synthetic panel so a build
always produces data. Every result carries provenance (``source``, ``data_is_real``)
so dashboards and the README never overstate what's behind a number.

Canonical output grain: store × item × day.
  - synthetic : native, feature-rich (promos, weather, stockouts, anomalies)
  - uci       : UCI Online Retail II (no auth) — real, but promo/dept unknown
  - rossmann  : Kaggle Rossmann (needs ~/.kaggle/kaggle.json)
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from ..config import Settings, settings
from .generate import CANONICAL_COLUMNS, generate

UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
_EXTRA_COLS = ["demand_true", "is_anomaly"]


@dataclass
class Dataset:
    panel: pd.DataFrame
    stores: pd.DataFrame
    items: pd.DataFrame
    meta: dict


def _meta(panel: pd.DataFrame, source: str, real: bool, **extra) -> dict:
    m = {
        "source": source,
        "data_is_real": real,
        "n_rows": int(len(panel)),
        "n_stores": int(panel["store_id"].nunique()),
        "n_items": int(panel["item_id"].nunique()),
        "date_start": str(pd.to_datetime(panel["date"]).min().date()),
        "date_end": str(pd.to_datetime(panel["date"]).max().date()),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    m.update(extra)
    return m


def _synthetic(cfg: Settings) -> Dataset:
    p = generate(cfg)
    meta = _meta(p.panel, "synthetic", real=False, weather_source=p.weather_source)
    return Dataset(p.panel, p.stores, p.items, meta)


def _load_uci(cfg: Settings) -> Dataset:
    """UCI Online Retail II → daily country×product demand. Cached after first build."""
    raw = cfg.data_raw
    raw.mkdir(parents=True, exist_ok=True)
    cache = raw / "uci_panel.parquet"

    if cache.exists():
        panel = pd.read_parquet(cache)
    else:
        zip_path = raw / "online_retail_II.zip"
        if not zip_path.exists():
            resp = requests.get(UCI_URL, timeout=180)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        with zipfile.ZipFile(zip_path) as zf:
            xlsx = next(n for n in zf.namelist() if n.endswith(".xlsx"))
            with zf.open(xlsx) as fh:
                xls = pd.ExcelFile(fh, engine="openpyxl")
                df = pd.concat([xls.parse(s) for s in xls.sheet_names], ignore_index=True)

        df.columns = [c.strip() for c in df.columns]
        df = df.rename(
            columns={"StockCode": "item_id", "InvoiceDate": "ts",
                     "Quantity": "qty", "Price": "price", "Country": "store_id"}
        )
        df = df[(df["qty"] > 0) & (df["price"] > 0)].copy()
        df["date"] = pd.to_datetime(df["ts"]).dt.normalize()
        df["item_id"] = df["item_id"].astype(str)
        panel = df.groupby(["date", "store_id", "item_id"], as_index=False).agg(
            units=("qty", "sum"), price=("price", "mean")
        )
        panel["price"] = panel["price"].round(2)
        panel["dept"] = "General"
        panel["on_promo"] = 0
        panel["stockout"] = 0
        panel["demand_true"] = panel["units"]
        panel["is_anomaly"] = 0
        panel = panel[CANONICAL_COLUMNS + _EXTRA_COLS]
        panel.to_parquet(cache, index=False)

    stores = panel[["store_id"]].drop_duplicates().assign(
        region="NA", lat=float("nan"), lon=float("nan"), store_size=0.0
    )
    items = (
        panel.groupby("item_id", as_index=False)
        .agg(base_price=("price", "mean"))
        .assign(dept="General", perishable=False, elasticity=1.0)
    )
    meta = _meta(panel, "uci", real=True, note="promo/dept unknown in UCI; set to defaults")
    return Dataset(panel, stores, items, meta)


def _load_rossmann(cfg: Settings) -> Dataset:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        raise RuntimeError(
            "Rossmann needs a Kaggle API token at ~/.kaggle/kaggle.json. "
            "Use --source uci (no auth) or synthetic instead."
        )
    # Implemented once a token is present (kaggle/kagglehub download → reshape store×day).
    raise NotImplementedError("Rossmann loader is wired but not yet exercised; add a Kaggle token.")


def load(cfg: Settings | None = None) -> Dataset:
    """Load a dataset by ``cfg.dataset`` (synthetic|uci|rossmann|auto)."""
    cfg = cfg or settings
    src = "synthetic" if cfg.force_synthetic else cfg.dataset

    if src == "synthetic":
        return _synthetic(cfg)
    if src == "uci":
        return _load_uci(cfg)
    if src == "rossmann":
        return _load_rossmann(cfg)
    if src == "auto":
        for fn in (_load_rossmann, _load_uci):
            try:
                return fn(cfg)
            except Exception as exc:  # noqa: BLE001 — fall through the ladder
                print(f"[load] {fn.__name__} unavailable: {exc}")
        return _synthetic(cfg)
    raise ValueError(f"unknown dataset source: {src!r}")
