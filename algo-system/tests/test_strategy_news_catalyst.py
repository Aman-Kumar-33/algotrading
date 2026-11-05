import numpy as np
import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.news_catalyst_momentum import NewsCatalystMomentum


def _df():
    n = 5
    ts = pd.to_datetime([f"2026-09-25 09:{15 + i:02d}" for i in range(n)])
    return pd.DataFrame({"ts": ts, "close": [100, 100, 100, 103.5, 105], "volume": [1000, 1000, 1000, 4000, 4500],
                        "avg_volume": [1000] * n, "atr_14": [1.0] * n, "regime": ["ranging"] * n})


@pytest.fixture
def strat():
    return NewsCatalystMomentum(params={"lookback_bars": 3, "min_move_atr": 2.5, "min_volume_ratio": 2.0})


def test_mechanical_surge_fires_without_a_news_service(strat):
    """No news_score provided (Phase 6 doesn't exist yet) - the mechanical proxy alone is enough."""
    out = strat.run(StrategyContext("X", "5m", _df()))
    assert len(out) == 2 and all(s.side.value == "BUY" for s in out)
    assert out[0].stop_loss == pytest.approx(103.5 - 1.0)
    assert out[0].confidence == pytest.approx(50.0)   # neutral score (0.5) shown as confidence


def test_bad_news_score_blocks_an_otherwise_qualifying_move(strat):
    news = pd.Series([np.nan, np.nan, np.nan, 0.1, 0.1])
    out = strat.run(StrategyContext("X", "5m", _df(), extra={"news_score": news}))
    assert out == []


def test_good_news_score_passes_through(strat):
    news = pd.Series([np.nan, np.nan, np.nan, 0.9, 0.9])
    out = strat.run(StrategyContext("X", "5m", _df(), extra={"news_score": news}))
    assert len(out) == 2 and out[0].confidence == pytest.approx(90.0)


def test_move_too_small_is_ignored(strat):
    df = _df()
    df["close"] = [100, 100, 100, 100.5, 100.8]
    assert strat.run(StrategyContext("X", "5m", df)) == []


def test_volume_too_low_is_ignored(strat):
    df = _df()
    df["volume"] = [1000, 1000, 1000, 1100, 1100]
    assert strat.run(StrategyContext("X", "5m", df)) == []


def test_bearish_catalyst_is_a_sell(strat):
    df = _df()
    df["close"] = [100, 100, 100, 96.5, 95.0]
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 2 and out[0].side.value == "SELL" and out[0].stop_loss == pytest.approx(96.5 + 1.0)
