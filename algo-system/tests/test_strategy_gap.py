import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.gap_fill_and_go import GapFillAndGo


def df_for(prior_close, open_, close, high, low, atr=1.0):
    ts = pd.to_datetime(["2026-09-24 15:29", "2026-09-25 09:15"])
    return pd.DataFrame({"ts": ts, "open": [prior_close, open_], "close": [prior_close, close],
                        "high": [prior_close, high], "low": [prior_close, low], "atr_14": [atr, atr],
                        "regime": ["ranging", "ranging"]})


@pytest.fixture
def strat():
    return GapFillAndGo(params={"min_gap_atr": 0.5, "large_gap_atr": 2.0, "stop_atr_buffer": 0.3})


def test_moderate_gap_up_reversing_is_a_fade_sell(strat):
    df = df_for(100.0, 101.0, 100.3, 101.2, 100.1)
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "SELL"
    assert out[0].stop_loss == pytest.approx(101.2 + 0.3)


def test_moderate_gap_down_reversing_is_a_fade_buy(strat):
    df = df_for(100.0, 99.0, 99.7, 99.9, 98.8)
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY"
    assert out[0].stop_loss == pytest.approx(98.8 - 0.3)


def test_moderate_gap_still_continuing_is_not_yet_confirmed_either_way(strat):
    df = df_for(100.0, 101.0, 101.5, 101.6, 100.9)
    assert strat.run(StrategyContext("X", "5m", df)) == []


def test_large_gap_up_continuing_is_gap_and_go_buy(strat):
    df = df_for(100.0, 103.0, 104.0, 104.2, 102.8)
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY"
    assert out[0].stop_loss == pytest.approx(102.8 - 0.3)


def test_large_gap_down_continuing_is_gap_and_go_sell(strat):
    df = df_for(100.0, 97.0, 96.0, 97.2, 95.8)
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "SELL"
    assert out[0].stop_loss == pytest.approx(97.2 + 0.3)


def test_small_gap_is_ignored(strat):
    df = df_for(100.0, 100.2, 100.5, 100.6, 100.1)
    assert strat.run(StrategyContext("X", "5m", df)) == []


def test_only_evaluated_on_the_first_bar_of_each_day(strat):
    ts = pd.to_datetime(["2026-09-25 09:15", "2026-09-25 09:20", "2026-09-25 09:25"])
    df = pd.DataFrame({"ts": ts, "open": [100.0, 101.0, 100.3], "close": [100.0, 100.3, 99.0],
                      "high": [100.0, 101.2, 100.4], "low": [100.0, 100.1, 98.9], "atr_14": [1.0] * 3,
                      "regime": ["ranging"] * 3})
    # bar 1 (09:20) looks like a big reversal but it's not the session's opening bar - not a gap event
    assert strat.run(StrategyContext("X", "5m", df)) == []
