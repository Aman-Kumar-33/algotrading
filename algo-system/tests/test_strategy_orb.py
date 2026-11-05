import numpy as np
import pandas as pd

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.opening_range_breakout import OpeningRangeBreakout


def make_df(closes, or_high, or_low, established, volume, atr=1.0):
    n = len(closes)
    ts = pd.to_datetime([f"2026-09-25 09:{15 + 5 * i:02d}" for i in range(n)])
    return pd.DataFrame({"ts": ts, "close": closes, "or_high": or_high, "or_low": or_low,
                        "or_established": established, "atr_14": [atr] * n, "avg_volume": [1000.0] * n,
                        "volume": volume, "regime": ["ranging"] * n})


def test_no_signal_before_range_established():
    df = make_df([100, 101, 100.8], [np.nan, np.nan, 101.0], [np.nan, np.nan, 99.5],
                [False, False, True], [1000, 1000, 1000])
    strat = OpeningRangeBreakout()
    assert strat.run(StrategyContext("X", "5m", df)) == []


def test_breakout_above_range_high_is_a_buy_with_stop_at_range_low():
    df = make_df([100, 101, 100.8, 105], [np.nan, np.nan, 101.0, 101.0], [np.nan, np.nan, 99.5, 99.5],
                [False, False, True, True], [1000, 1000, 1000, 2000])
    strat = OpeningRangeBreakout(params={"volume_confirm_ratio": 1.2})
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 1
    assert out[0].side.value == "BUY" and out[0].entry == 105 and out[0].stop_loss == 99.5


def test_breakdown_below_range_low_is_a_sell():
    df = make_df([100, 101, 100.8, 95], [np.nan, np.nan, 101.0, 101.0], [np.nan, np.nan, 99.5, 99.5],
                [False, False, True, True], [1000, 1000, 1000, 2000])
    strat = OpeningRangeBreakout(params={"volume_confirm_ratio": 1.2})
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 1
    assert out[0].side.value == "SELL" and out[0].stop_loss == 101.0


def test_low_volume_breakout_is_filtered_out():
    df = make_df([100, 101, 100.8, 105], [np.nan, np.nan, 101.0, 101.0], [np.nan, np.nan, 99.5, 99.5],
                [False, False, True, True], [1000, 1000, 1000, 500])
    strat = OpeningRangeBreakout(params={"volume_confirm_ratio": 1.2})
    assert strat.run(StrategyContext("X", "5m", df)) == []


def test_no_re_signal_while_price_stays_beyond_the_level():
    df = make_df([100, 100.8, 105, 104], [np.nan, 101.0, 101.0, 101.0], [np.nan, 99.5, 99.5, 99.5],
                [False, True, True, True], [1000, 1000, 2000, 2000])
    strat = OpeningRangeBreakout(params={"volume_confirm_ratio": 1.2})
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 1   # only the initial breakout, not every subsequent bar above the level


def test_re_breakout_after_pulling_back_inside_fires_again():
    df = make_df([100.8, 105, 98, 103], [101.0] * 4, [99.5] * 4, [True] * 4, [2000, 2000, 500, 1500])
    strat = OpeningRangeBreakout(params={"volume_confirm_ratio": 1.2})
    out = strat.run(StrategyContext("X", "5m", df))
    assert len(out) == 2   # first breakout, then (after the low-volume dip below range low is filtered) a re-breakout


def test_no_entry_after_cutoff_time():
    ts_late = pd.to_datetime(["2026-09-25 14:50"])
    df = pd.DataFrame({"ts": ts_late, "close": [105.0], "or_high": [101.0], "or_low": [99.5],
                       "or_established": [True], "atr_14": [1.0], "avg_volume": [1000.0], "volume": [2000.0],
                       "regime": ["ranging"]})
    strat = OpeningRangeBreakout(params={"no_entry_after": "14:45"})
    assert strat.run(StrategyContext("X", "5m", df)) == []


def test_stop_uses_atr_buffer_when_range_is_too_tight():
    """A narrow opening range right at the breakout price would give an unrealistically tight stop
    (entry 101.05, range low 100.9 -> only 0.15 away); the ATR buffer widens it out instead."""
    df = make_df([100.8, 101.05], [101.0, 101.0], [100.9, 100.9], [True, True], [1000, 2000], atr=2.0)
    strat = OpeningRangeBreakout(params={"volume_confirm_ratio": 1.2, "min_atr_buffer_mult": 0.5})
    out = strat.run(StrategyContext("X", "5m", df))
    assert out[0].stop_loss == 101.05 - 0.5 * 2.0


def test_stop_uses_range_edge_when_it_is_already_wider_than_the_atr_buffer():
    df = make_df([100.8, 105], [101.0, 101.0], [100.9, 100.9], [True, True], [1000, 2000], atr=2.0)
    strat = OpeningRangeBreakout(params={"volume_confirm_ratio": 1.2, "min_atr_buffer_mult": 0.5})
    out = strat.run(StrategyContext("X", "5m", df))
    assert out[0].stop_loss == 100.9   # already >= 1.0 ATR away from entry (105), so the range low is used as-is
