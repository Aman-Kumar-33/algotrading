from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.clock import IST  # noqa: E402
from backend.core.config import load_settings  # noqa: E402

TRADING_DAY = date(2026, 9, 25)   # a Friday, regular session


@pytest.fixture
def settings(tmp_path):
    s = load_settings(overrides={"paths": {"backtest_data": str(tmp_path / "backtest_data"),
                                           "live_data": str(tmp_path / "data"),
                                           "logs": str(tmp_path / "logs")}})
    s.paths.ensure()
    return s


def make_1m_day(d: date = TRADING_DAY, start_price: float = 1000.0, seed: int = 1, n: int = 375) -> pd.DataFrame:
    """Synthetic clean-format 1m bars for one session (ts tz-aware IST)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(datetime(d.year, d.month, d.day, 9, 15), periods=n, freq="1min", tz=IST)
    close = start_price * np.exp(np.cumsum(rng.normal(0, 0.0008, n)))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.0006, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.0006, n))
    vol = rng.integers(100, 5000, n)
    return pd.DataFrame({"ts": ts, "open": open_.round(2), "high": high.round(2), "low": low.round(2),
                         "close": close.round(2), "volume": vol.astype("int64")})


def make_raw_intraday(days: list[date], seed: int = 3, start_price: float = 500.0) -> pd.DataFrame:
    """Raw-format (as downloaded) 1m bars across several days: UTC timestamps + Yahoo columns."""
    frames = [make_1m_day(d, start_price=start_price, seed=seed + i) for i, d in enumerate(days)]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = df["ts"].dt.tz_convert("UTC")
    df["adj_close"] = df["close"]
    df["dividends"] = 0.0
    df["stock_splits"] = 0.0
    df["volume"] = df["volume"].astype(float)
    return df[["ts", "open", "high", "low", "close", "adj_close", "volume", "dividends", "stock_splits"]]


def make_raw_daily(days: list[date], seed: int = 5, start_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(days)
    close = start_price * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    return pd.DataFrame({
        "ts": pd.to_datetime(list(days)), "open": open_, "high": high, "low": low, "close": close,
        "adj_close": close, "volume": rng.integers(1e5, 1e6, n).astype(float),
        "dividends": 0.0, "stock_splits": 0.0,
    })
