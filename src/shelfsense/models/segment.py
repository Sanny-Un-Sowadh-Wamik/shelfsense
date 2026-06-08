"""Store segmentation — PCA + KMeans on demand profiles → store archetypes.

Each store becomes a vector of demand behaviour (volume, volatility, weekend skew,
promo responsiveness, stockout rate, category mix); PCA compresses it and KMeans
groups stores so each archetype can get a tailored ordering strategy. Store lat/lon
(from the stores table) lets the dashboard paint these clusters on a map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class SegmentOutput:
    profiles: pd.DataFrame  # store_id + behaviour features + cluster + pc1/pc2
    k: int
    explained_var: list[float]


def store_profiles(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    df["is_weekend"] = (pd.to_datetime(df["date"]).dt.dayofweek >= 5).astype(int)
    base = df.groupby("store_id").agg(
        avg_units=("units", "mean"),
        std_units=("units", "std"),
        promo_rate=("on_promo", "mean"),
        stockout_rate=("stockout", "mean"),
        avg_price=("price", "mean"),
    )
    wk = df.groupby(["store_id", "is_weekend"])["units"].mean().unstack()
    base["weekend_ratio"] = (wk.get(1) / wk.get(0)).replace([np.inf, -np.inf], np.nan)
    pr = df.groupby(["store_id", "on_promo"])["units"].mean().unstack()
    base["promo_lift"] = (pr.get(1) / pr.get(0)).replace([np.inf, -np.inf], np.nan)
    mix = df.pivot_table(index="store_id", columns="dept", values="units", aggfunc="sum")
    mix = mix.div(mix.sum(axis=1), axis=0).add_prefix("mix_")
    return base.join(mix).fillna(0.0)


def segment_stores(panel: pd.DataFrame, k: int = 4, n_components: int = 3) -> SegmentOutput:
    prof = store_profiles(panel)
    X = StandardScaler().fit_transform(prof.to_numpy())
    nc = max(1, min(n_components, X.shape[1], X.shape[0] - 1))
    pca = PCA(n_components=nc, random_state=7)
    coords = pca.fit_transform(X)
    k_eff = min(k, len(prof))
    labels = KMeans(n_clusters=k_eff, n_init=10, random_state=7).fit_predict(coords)

    out = prof.copy()
    out["cluster"] = labels
    out["pc1"] = coords[:, 0]
    out["pc2"] = coords[:, 1] if coords.shape[1] > 1 else 0.0
    return SegmentOutput(
        profiles=out.reset_index(),
        k=k_eff,
        explained_var=[round(float(v), 3) for v in pca.explained_variance_ratio_],
    )
