"""Daily weather features from open-meteo (no API key), with an offline fallback.

Returns ``(frame, source)`` where source is "open-meteo" | "cache" | "synthetic"
so callers can honestly record whether the weather behind a number is real.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import requests

from ..config import settings

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _synthetic_weather(start: date, end: date, lat: float, seed: int = 11) -> pd.DataFrame:
    """Deterministic seasonal weather so the build never depends on the network."""
    idx = pd.date_range(start, end, freq="D")
    doy = idx.dayofyear.to_numpy()
    # Southern hemisphere: warm in January, cool in July (flip for northern lat).
    hemi = 1.0 if lat < 0 else -1.0
    seasonal = 17 + 8 * np.cos(2 * np.pi * (doy - 20) / 365.25) * hemi
    rng = np.random.default_rng(seed)
    temp = seasonal + rng.normal(0, 2.5, len(idx))
    precip = np.clip(rng.gamma(0.6, 2.0, len(idx)) - 0.5, 0, None)
    return pd.DataFrame(
        {"date": idx, "temp_c": temp.round(1), "precip_mm": precip.round(1)}
    )


def get_weather(
    start: date,
    end: date,
    lat: float | None = None,
    lon: float | None = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Daily [date, temp_c, precip_mm] for a location; real if reachable, else synthetic."""
    lat = settings.melb_lat if lat is None else lat
    lon = settings.melb_lon if lon is None else lon
    cache = settings.data_raw / f"weather_{lat}_{lon}_{start}_{end}.parquet"

    if use_cache and cache.exists():
        return pd.read_parquet(cache), "cache"

    try:
        resp = requests.get(
            ARCHIVE_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": str(start),
                "end_date": str(end),
                "daily": "temperature_2m_mean,precipitation_sum",
                "timezone": "Australia/Sydney",
            },
            timeout=20,
        )
        resp.raise_for_status()
        daily = resp.json()["daily"]
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(daily["time"]),
                "temp_c": daily["temperature_2m_mean"],
                "precip_mm": daily["precipitation_sum"],
            }
        ).ffill().bfill()
        source = "open-meteo"
    except Exception:
        df = _synthetic_weather(start, end, lat)
        source = "synthetic"

    if use_cache:
        settings.data_raw.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    return df, source
