import numpy as np
import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.longterm.time_series_momentum import TimeSeriesMomentum
from backend.strategies.longterm.week52_high_momentum import Week52HighMomentum


def daily_df(close, high=None, low=None, atr=1.0):
    n = len(close)
    ts = pd.bdate_range("2025-01-01", periods=n)
    close = pd.Series(close, dtype=float)
    return pd.DataFrame({"ts": ts, "close": close, "high": high if high is not None else close + 0.1,
                        "low": low if low is not None else close - 0.1, "open": close,
                        "atr_14": [atr] * n, "regime": ["ranging"] * n})


# ---------------------------------------------------------------------- 52-week high
def test_new_high_triggers_a_buy():
    close = [100.0] * 10 + [105.0]   # a clean break above the trailing 10-day high
    df = daily_df(close)
    out = Week52HighMomentum(params={"lookback_days": 10, "min_days_since_last_signal": 5}).run(
        StrategyContext("X", "1d", df))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].entry == 105.0
    assert out[0].stop_loss == pytest.approx(105.0 - 3.0 * 1.0)


def test_no_signal_without_a_new_high():
    close = [100.0] * 10 + [99.0]
    df = daily_df(close)
    out = Week52HighMomentum(params={"lookback_days": 10}).run(StrategyContext("X", "1d", df))
    assert out == []


def test_cooldown_prevents_re_signalling_too_soon():
    close = [100.0] * 10 + [105.0, 106.0, 107.0]   # three consecutive fresh highs right after each other
    df = daily_df(close)
    out = Week52HighMomentum(params={"lookback_days": 10, "min_days_since_last_signal": 5}).run(
        StrategyContext("X", "1d", df))
    assert len(out) == 1   # only the first one - the cooldown blocks the next two


def test_re_signals_after_cooldown_expires():
    close = [100.0] * 10 + [105.0] + [101.0] * 4 + [108.0]
    df = daily_df(close)
    out = Week52HighMomentum(params={"lookback_days": 10, "min_days_since_last_signal": 5}).run(
        StrategyContext("X", "1d", df))
    assert len(out) == 2


# ---------------------------------------------------------------------- time-series momentum
def test_momentum_flip_to_positive_is_a_buy():
    # bar `lookback` is the first bar with a valid reading (suppressed - no prior direction to flip from);
    # bar `lookback+1` is where the genuine, testable flip happens
    lookback = 10
    close = [100.0 - i * 0.5 for i in range(lookback + 1)] + [200.0]
    df = daily_df(close)
    out = TimeSeriesMomentum(params={"lookback_days": lookback, "stop_atr_mult": 3.0}).run(
        StrategyContext("X", "1d", df))
    assert len(out) == 1 and out[0].side.value == "BUY"
    assert out[0].stop_loss == pytest.approx(200.0 - 3.0)


def test_momentum_flip_to_negative_is_a_sell():
    lookback = 10
    close = [100.0 + i * 0.5 for i in range(lookback + 1)] + [50.0]
    df = daily_df(close)
    out = TimeSeriesMomentum(params={"lookback_days": lookback, "stop_atr_mult": 3.0, "allow_short": True}).run(
        StrategyContext("X", "1d", df))
    assert len(out) == 1 and out[0].side.value == "SELL"
    long_only = TimeSeriesMomentum(params={"lookback_days": lookback, "stop_atr_mult": 3.0}).run(
        StrategyContext("X", "1d", df))
    assert long_only == []   # default: no un-placeable delivery shorts
    assert out[0].stop_loss == pytest.approx(50.0 + 3.0)


def test_no_repeated_signal_while_momentum_direction_persists():
    lookback = 5
    close = [100.0 - i * 0.1 for i in range(lookback + 1)] + [110.0, 120.0, 130.0, 140.0]
    df = daily_df(close)
    out = TimeSeriesMomentum(params={"lookback_days": lookback}).run(StrategyContext("X", "1d", df))
    assert len(out) == 1   # only the flip bar, not every subsequent bar with the same-signed momentum


def test_first_valid_bar_is_not_treated_as_a_flip():
    """The very first bar with enough history has no prior direction to flip from."""
    lookback = 5
    close = [100.0] * lookback + [110.0]
    df = daily_df(close)
    out = TimeSeriesMomentum(params={"lookback_days": lookback}).run(StrategyContext("X", "1d", df))
    assert out == []
