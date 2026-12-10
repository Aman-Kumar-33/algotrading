"""Daily bars for the pool builder: two years of OHLCV for ~600 NSE stocks plus the sector / global indices, fetched in batches from Yahoo (~1 minute
for the whole list; Angel's candle API is ~4.4 s per symbol, ~40 minutes for the same list) and cached on disk.  Read-only, no orders, no Angel login.

Data validation lives in technicals.panels (split / bonus breaks and dead prices -> NaN) and technicals.tradable (price, turnover, range, limit-locked).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from backend.selection.technicals import GLOBAL_TICKERS, MARKET_INDEX, SECTOR_INDEX

BATCH = 100


def _fresh(path: Path, max_age_hours: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600


def load_daily(symbols: list[str], cache: Path, max_age_hours: float = 4.0) -> dict[str, pd.DataFrame]:
    """{symbol: DataFrame(open, high, low, close, volume)}.  Reuses the cache when it is young enough AND covers every requested symbol."""
    symbols = list(dict.fromkeys(symbols))
    if _fresh(cache, max_age_hours):
        frames = pd.read_pickle(cache)
        if all(s in frames for s in symbols if not s.startswith("^")) or len(set(symbols) - set(frames)) < 0.02 * len(symbols):
            return frames
    import yfinance as yf                      # imported late: only the pool builder needs it
    frames: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), BATCH):
        chunk = symbols[i:i + BATCH]
        df = yf.download([s + ".NS" for s in chunk], period="2y", interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False)
        for s in chunk:
            try:
                x = df[s + ".NS"].dropna(subset=["Close"])
            except KeyError:
                continue
            if len(x):
                frames[s] = x[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(frames, cache)
    return frames


def load_indices(cache: Path, max_age_hours: float = 4.0) -> dict[str, pd.Series]:
    """Close series of the sector indices, the broad Nifty and the global indices used by technicals.sector_points."""
    if _fresh(cache, max_age_hours):
        return pd.read_pickle(cache)
    import yfinance as yf
    tickers = sorted(set(SECTOR_INDEX.values()) | set(GLOBAL_TICKERS) | {MARKET_INDEX})
    raw = yf.download(tickers, period="1y", interval="1d", auto_adjust=False, progress=False, group_by="ticker", threads=True)
    have = set(raw.columns.get_level_values(0))
    out = {t: raw[t]["Close"].dropna() for t in tickers if t in have}
    pd.to_pickle(out, cache)
    return out
