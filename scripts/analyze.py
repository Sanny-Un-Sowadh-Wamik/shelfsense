"""Compute promo uplift + store segmentation and save analytics artifacts.

    uv run python scripts/analyze.py
"""

from __future__ import annotations

import json

import pandas as pd

from shelfsense.config import settings
from shelfsense.models.segment import segment_stores
from shelfsense.models.uplift import measure_uplift


def main() -> None:
    settings.ensure_dirs()
    panel = pd.read_parquet(settings.data_processed / "panel.parquet")

    up = measure_uplift(panel, by_item=True)
    seg = segment_stores(panel)

    art = settings.artifacts
    (art / "uplift.json").write_text(json.dumps({"overall": up["overall"]}, indent=2, default=str))
    up["by_item"].to_csv(art / "uplift_by_item.csv", index=False)
    seg.profiles.to_csv(art / "segments.csv", index=False)

    o = up["overall"]
    print(f"[uplift] promo lift = {o['lift_pct']}%  "
          f"(95% CI {o['ci_low_pct']}..{o['ci_high_pct']}, p={o['p_value']:.1e}; "
          f"naive {o['naive_lift_pct']}%)")
    print(f"[segment] {seg.k} clusters, PCA explained var = {seg.explained_var}")
    print(seg.profiles.groupby("cluster")[["avg_units", "promo_lift", "stockout_rate"]]
          .mean().round(2).to_string())


if __name__ == "__main__":
    main()
