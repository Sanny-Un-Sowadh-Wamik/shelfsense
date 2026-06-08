"""Holiday calendar features (offline, no network).

Uses the ``holidays`` package. Absolute imports mean ``import holidays`` resolves
to the installed package, not this module.
"""

from __future__ import annotations

from datetime import date

import holidays as hol
import pandas as pd


def holiday_frame(
    start: date, end: date, country: str = "AU", subdiv: str = "VIC"
) -> pd.DataFrame:
    """Daily frame over [start, end] with is_holiday flag and holiday_name."""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    years = range(start_ts.year, end_ts.year + 1)
    cal = hol.country_holidays(country, subdiv=subdiv, years=years)

    idx = pd.date_range(start_ts, end_ts, freq="D")
    df = pd.DataFrame({"date": idx})
    df["is_holiday"] = df["date"].map(lambda d: d.date() in cal).astype(int)
    df["holiday_name"] = df["date"].map(lambda d: cal.get(d.date()) or "")
    return df
