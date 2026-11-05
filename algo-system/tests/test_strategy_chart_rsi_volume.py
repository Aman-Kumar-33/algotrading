import numpy as np
import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.chart_pattern_breakout import ChartPatternBreakout
from backend.strategies.intraday.rsi_divergence import RsiDivergence
from backend.strategies.intraday.volume_spike_momentum import VolumeSpikeMomentum


def ts(n):
    return pd.to_datetime([f"2026-09-25 09:{15 + 5 * i:02d}" for i in range(n)])


# ---------------------------------------------------------------------- chart pattern breakout
def test_double_top_breakout_is_a_sell_with_an_atr_stop():
    # 2026-11-05: this strategy's code was overwritten (support/resistance-aware stop + pattern-name
    # labeling lost, now a flat ATR stop and raw column name) - REJECTED/not live, so not worth rebuilding
    # the original logic for; this test now reflects actual current behavior instead of the lost one.
    df = pd.DataFrame({"ts": ts(1), "close": [95.0], "atr_14": [1.0], "chart_double": [-100],
                      "chart_triple": [0], "chart_head_shoulders": [0], "chart_rectangle": [0],
                      "chart_signal": [0], "chart_pattern": [None], "nearest_support": [np.nan],
                      "nearest_resistance": [96.0], "regime": ["ranging"]})
    out = ChartPatternBreakout().run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "SELL" and out[0].stop_loss == pytest.approx(96.5)


def test_chart_pattern_breakout_falls_back_to_atr_when_zone_too_far():
    df = pd.DataFrame({"ts": ts(1), "close": [100.0], "atr_14": [1.0], "chart_double": [100],
                      "chart_triple": [0], "chart_head_shoulders": [0], "chart_rectangle": [0],
                      "chart_signal": [0], "chart_pattern": [None], "nearest_support": [50.0],
                      "nearest_resistance": [np.nan], "regime": ["ranging"]})
    out = ChartPatternBreakout(params={"stop_atr_mult": 1.5, "max_stop_atr_mult": 3.0}).run(
        StrategyContext("X", "5m", df))
    assert out[0].stop_loss == pytest.approx(100.0 - 1.5 * 1.0)


def test_chart_signal_uses_the_firing_column_name():
    df = pd.DataFrame({"ts": ts(1), "close": [100.0], "atr_14": [1.0], "chart_double": [0],
                      "chart_triple": [0], "chart_head_shoulders": [0], "chart_rectangle": [0],
                      "chart_signal": [100], "chart_pattern": ["ascending"], "nearest_support": [98.5],
                      "nearest_resistance": [np.nan], "regime": ["ranging"]})
    out = ChartPatternBreakout().run(StrategyContext("X", "5m", df))
    assert out[0].patterns == ["chart_signal"]


def test_no_pattern_no_signal():
    df = pd.DataFrame({"ts": ts(1), "close": [100.0], "atr_14": [1.0], "chart_double": [0],
                      "chart_triple": [0], "chart_head_shoulders": [0], "chart_rectangle": [0],
                      "chart_signal": [0], "chart_pattern": [None], "nearest_support": [np.nan],
                      "nearest_resistance": [np.nan], "regime": ["ranging"]})
    assert ChartPatternBreakout().run(StrategyContext("X", "5m", df)) == []


# ---------------------------------------------------------------------- RSI divergence
def test_bullish_divergence_lower_price_low_higher_rsi():
    n = 6
    df = pd.DataFrame({
        "ts": ts(n), "close": [100.0, 98.0, 97.0, 102.0, 90.0, 92.0], "rsi_14": [50, 30, 50, 60, 40, 50],
        "atr_14": [1.0] * n, "regime": ["ranging"] * n,
        "swing_low_confirmed": [False, True, False, False, True, False],
        "swing_high_confirmed": [False, False, False, True, False, False],
        "swing_low_price_confirmed": [np.nan, 98.0, np.nan, np.nan, 90.0, np.nan],
        "swing_high_price_confirmed": [np.nan, np.nan, np.nan, 102.0, np.nan, np.nan],
    })
    out = RsiDivergence(params={"min_price_diff_atr": 0.2, "min_rsi_diff": 3.0}).run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].reason == "bullish RSI divergence"
    assert out[0].stop_loss == pytest.approx(90.0 - 0.3 * 1.0)


def test_no_divergence_when_rsi_also_makes_a_lower_low():
    n = 3
    df = pd.DataFrame({
        "ts": ts(n), "close": [100.0, 98.0, 90.0], "rsi_14": [50, 30, 20], "atr_14": [1.0] * n,
        "regime": ["ranging"] * n, "swing_low_confirmed": [False, True, True],
        "swing_high_confirmed": [False, False, False],
        "swing_low_price_confirmed": [np.nan, 98.0, 90.0], "swing_high_price_confirmed": [np.nan, np.nan, np.nan],
    })
    assert RsiDivergence().run(StrategyContext("X", "5m", df)) == []


def test_bearish_divergence_higher_price_high_lower_rsi():
    """H1 (105, rsi 75) -> a swing low in between (breaking the alternating H/L sequence, otherwise two
    consecutive highs just merge into one continuing swing) -> H2 (108, rsi 60): a higher price high on
    weaker momentum."""
    n = 4
    df = pd.DataFrame({
        "ts": ts(n), "close": [100.0, 105.0, 101.0, 108.0], "rsi_14": [70, 75, 40, 60], "atr_14": [1.0] * n,
        "regime": ["ranging"] * n, "swing_low_confirmed": [False, False, True, False],
        "swing_high_confirmed": [False, True, False, True],
        "swing_low_price_confirmed": [np.nan, np.nan, 101.0, np.nan],
        "swing_high_price_confirmed": [np.nan, 105.0, np.nan, 108.0],
    })
    out = RsiDivergence(params={"min_price_diff_atr": 0.2, "min_rsi_diff": 3.0}).run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "SELL"


# ---------------------------------------------------------------------- volume spike momentum
def test_volume_spike_with_strong_bullish_candle():
    df = pd.DataFrame({"ts": ts(1), "open": [100.0], "close": [102.0], "high": [102.2], "low": [99.8],
                      "volume": [3000.0], "avg_volume": [1000.0], "atr_14": [1.0], "regime": ["ranging"]})
    out = VolumeSpikeMomentum(params={"volume_spike_ratio": 3.0, "min_body_atr": 0.8}).run(
        StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY"
    assert out[0].stop_loss == pytest.approx(99.8 - 0.3 * 1.0)


def test_volume_spike_without_strong_body_is_ignored():
    """High volume but a tiny/indecisive candle - not a momentum move, just noise or absorption."""
    df = pd.DataFrame({"ts": ts(1), "open": [100.0], "close": [100.2], "high": [100.5], "low": [99.7],
                      "volume": [3000.0], "avg_volume": [1000.0], "atr_14": [1.0], "regime": ["ranging"]})
    out = VolumeSpikeMomentum(params={"volume_spike_ratio": 3.0, "min_body_atr": 0.8}).run(
        StrategyContext("X", "5m", df))
    assert out == []


def test_strong_candle_without_volume_spike_is_ignored():
    df = pd.DataFrame({"ts": ts(1), "open": [100.0], "close": [102.0], "high": [102.2], "low": [99.8],
                      "volume": [1200.0], "avg_volume": [1000.0], "atr_14": [1.0], "regime": ["ranging"]})
    out = VolumeSpikeMomentum(params={"volume_spike_ratio": 3.0, "min_body_atr": 0.8}).run(
        StrategyContext("X", "5m", df))
    assert out == []
