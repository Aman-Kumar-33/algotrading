"""Resample bars to a higher timeframe with NSE session alignment (buckets start at 09:15).

Used to:
  * build 15m / 1h history from our own 5m / 1m archive (Yahoo only serves limited intraday history)
  * verify the live candle builder (replay parity check)
"""
from __future__ import annotations

import pandas as pd

from backend.core.timeframes import minutes


def resample_bars(bars: pd.DataFrame, tf: str, session_open: str = "09:15") -> pd.DataFrame:
    """bars: columns ts (tz-aware), open, high, low, close, volume. Returns the same columns at `tf`."""
    if bars.empty:
        return bars[["ts", "open", "high", "low", "close", "volume"]].copy()
    h, m = map(int, session_open.split(":"))
    ts = bars["ts"]
    day_open = ts.dt.normalize() + pd.Timedelta(hours=h, minutes=m)
    if tf == "1d":
        bucket = day_open
    else:
        step = pd.Timedelta(minutes=minutes(tf))
        bucket = day_open + ((ts - day_open) // step) * step
    out = bars.assign(_b=bucket).groupby("_b", sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum"))
    out.index.name = "ts"
    return out.reset_index()
