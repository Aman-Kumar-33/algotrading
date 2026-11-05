import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.supertrend_adx_trend import SupertrendAdxTrend
from backend.strategies.intraday.vwap_reversion import VwapReversion
from backend.strategies.intraday.vwap_trend_pullback import VwapTrendPullback


def ts(n):
    return pd.to_datetime([f"2026-09-25 09:{15 + 5 * i:02d}" for i in range(n)])


# ---------------------------------------------------------------------- VWAP reversion
def test_vwap_reversion_long_when_stretched_below_and_turning_up():
    df = pd.DataFrame({"ts": ts(2), "open": [98.0, 96.0], "high": [98.5, 97.9], "low": [97.5, 95.5],
                      "close": [98.0, 97.8], "vwap": [100.0, 100.0], "atr_14": [1.0, 1.0], "regime": ["ranging"] * 2})
    out = VwapReversion(params={"entry_atr_mult": 2.0}).run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].targets == [100.0]
    assert out[0].stop_loss == pytest.approx(95.5 - 0.3 * 1.0)


def test_vwap_reversion_no_signal_when_not_stretched_enough():
    df = pd.DataFrame({"ts": ts(2), "open": [99.0, 99.2], "high": [99.5, 99.8], "low": [98.8, 99.0],
                      "close": [99.0, 99.5], "vwap": [100.0, 100.0], "atr_14": [1.0, 1.0], "regime": ["ranging"] * 2})
    out = VwapReversion(params={"entry_atr_mult": 2.0}).run(StrategyContext("X", "5m", df))
    assert out == []


def test_vwap_reversion_requires_a_turning_candle_not_just_distance():
    """Stretched far below VWAP but still a red (bearish) candle, not a turn - no signal yet."""
    df = pd.DataFrame({"ts": ts(2), "open": [98.0, 96.5], "high": [98.2, 96.7], "low": [96.0, 94.0],
                      "close": [96.5, 94.5], "vwap": [100.0, 100.0], "atr_14": [1.0, 1.0], "regime": ["ranging"] * 2})
    out = VwapReversion(params={"entry_atr_mult": 2.0}).run(StrategyContext("X", "5m", df))
    assert out == []


# ---------------------------------------------------------------------- VWAP trend pullback
def test_uptrend_pullback_to_vwap_is_a_buy():
    df = pd.DataFrame({"ts": ts(2), "open": [101.0, 100.2], "high": [101.5, 100.8], "low": [100.0, 99.9],
                      "close": [100.5, 100.6], "vwap": [100.0, 100.0], "atr_14": [1.0, 1.0],
                      "supertrend_dir": [1, 1], "regime": ["trending_up"] * 2})
    out = VwapTrendPullback(params={"touch_atr_tolerance": 0.3}).run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY"
    assert out[0].stop_loss == pytest.approx(100.0 - 0.5 * 1.0)


def test_no_pullback_signal_when_far_from_vwap():
    df = pd.DataFrame({"ts": ts(2), "open": [110.0, 109.0], "high": [110.5, 109.8], "low": [108.5, 108.8],
                      "close": [109.0, 109.5], "vwap": [100.0, 100.0], "atr_14": [1.0, 1.0],
                      "supertrend_dir": [1, 1], "regime": ["trending_up"] * 2})
    out = VwapTrendPullback(params={"touch_atr_tolerance": 0.3}).run(StrategyContext("X", "5m", df))
    assert out == []


def test_no_pullback_signal_when_trend_and_vwap_side_disagree():
    """Supertrend says down, but price is above VWAP - conflicting signals, skip."""
    df = pd.DataFrame({"ts": ts(2), "open": [101.0, 100.2], "high": [101.5, 100.8], "low": [100.0, 99.9],
                      "close": [100.5, 100.6], "vwap": [100.0, 100.0], "atr_14": [1.0, 1.0],
                      "supertrend_dir": [-1, -1], "regime": ["ranging"] * 2})
    out = VwapTrendPullback(params={"touch_atr_tolerance": 0.3}).run(StrategyContext("X", "5m", df))
    assert out == []


# ---------------------------------------------------------------------- Supertrend + ADX
def test_supertrend_flip_up_with_strong_adx_is_a_buy():
    df = pd.DataFrame({"ts": ts(2), "close": [99.0, 101.0], "adx_14": [15.0, 28.0],
                      "supertrend": [100.0, 98.0], "supertrend_dir": [-1, 1], "regime": ["trending_up"] * 2})
    out = SupertrendAdxTrend(params={"adx_min": 20.0}).run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].stop_loss == 98.0


def test_supertrend_flip_ignored_when_adx_is_weak():
    df = pd.DataFrame({"ts": ts(2), "close": [99.0, 101.0], "adx_14": [15.0, 18.0],
                      "supertrend": [100.0, 98.0], "supertrend_dir": [-1, 1], "regime": ["ranging"] * 2})
    out = SupertrendAdxTrend(params={"adx_min": 20.0}).run(StrategyContext("X", "5m", df))
    assert out == []


def test_no_flip_no_signal():
    df = pd.DataFrame({"ts": ts(2), "close": [99.0, 101.0], "adx_14": [28.0, 28.0],
                      "supertrend": [98.0, 98.0], "supertrend_dir": [1, 1], "regime": ["trending_up"] * 2})
    out = SupertrendAdxTrend(params={"adx_min": 20.0}).run(StrategyContext("X", "5m", df))
    assert out == []
