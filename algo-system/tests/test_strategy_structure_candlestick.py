import numpy as np
import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.candlestick_at_level import CandlestickAtLevel
from backend.strategies.intraday.price_action_structure import PriceActionStructure


def ts(n):
    return pd.to_datetime([f"2026-09-25 09:{15 + 5 * i:02d}" for i in range(n)])


# ---------------------------------------------------------------------- price action structure
def test_bos_continuation_uses_order_block_stop():
    df = pd.DataFrame({"ts": ts(1), "close": [110.0], "atr_14": [1.0], "struct_bos": [True],
                      "struct_choch": [False], "struct_trend": [1], "struct_bull_ob_low": [107.0],
                      "struct_bull_ob_high": [108.0], "struct_bear_ob_low": [np.nan], "struct_bear_ob_high": [np.nan],
                      "regime": ["trending_up"]})
    out = PriceActionStructure().run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].stop_loss == 107.0
    assert "BOS" in out[0].reason


def test_choch_reversal_falls_back_to_atr_stop_when_no_order_block():
    df = pd.DataFrame({"ts": ts(1), "close": [95.0], "atr_14": [2.0], "struct_bos": [False],
                      "struct_choch": [True], "struct_trend": [-1], "struct_bull_ob_low": [np.nan],
                      "struct_bull_ob_high": [np.nan], "struct_bear_ob_low": [np.nan], "struct_bear_ob_high": [np.nan],
                      "regime": ["trending_down"]})
    out = PriceActionStructure(params={"stop_atr_mult": 1.0}).run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "SELL" and out[0].stop_loss == pytest.approx(97.0)
    assert "CHoCH" in out[0].reason


def test_no_structure_event_no_signal():
    df = pd.DataFrame({"ts": ts(1), "close": [100.0], "atr_14": [1.0], "struct_bos": [False],
                      "struct_choch": [False], "struct_trend": [1], "struct_bull_ob_low": [np.nan],
                      "struct_bull_ob_high": [np.nan], "struct_bear_ob_low": [np.nan], "struct_bear_ob_high": [np.nan],
                      "regime": ["trending_up"]})
    assert PriceActionStructure().run(StrategyContext("X", "5m", df)) == []


def test_trade_choch_flag_disables_choch_signals():
    df = pd.DataFrame({"ts": ts(1), "close": [95.0], "atr_14": [2.0], "struct_bos": [False],
                      "struct_choch": [True], "struct_trend": [-1], "struct_bull_ob_low": [np.nan],
                      "struct_bull_ob_high": [np.nan], "struct_bear_ob_low": [np.nan], "struct_bear_ob_high": [np.nan],
                      "regime": ["trending_down"]})
    out = PriceActionStructure(params={"trade_choch": False}).run(StrategyContext("X", "5m", df))
    assert out == []


# ---------------------------------------------------------------------- candlestick at level
def _candle_df(n=1):
    base = {"ts": ts(n), "close": [100.0] * n, "open": [99.0] * n, "high": [100.5] * n, "low": [95.0] * n,
           "atr_14": [1.0] * n, "prior_trend": [-1] * n, "volume": [200] * n, "avg_volume": [100] * n,
           "regime": ["trending_down"] * n, "nearest_support": [100.0] * n, "nearest_resistance": [np.nan] * n,
           "cdl_hammer": [100] * n}
    for name in ("hanging_man", "inverted_hammer", "shooting_star", "doji_dragonfly", "doji_gravestone",
                "marubozu", "belt_hold", "engulfing", "harami", "harami_cross", "piercing_line",
                "dark_cloud_cover", "tweezer", "kicker", "on_neck", "in_neck", "matching_low",
                "morning_evening_star", "three_soldiers_crows", "three_inside", "three_outside",
                "abandoned_baby", "rising_falling_three_methods", "tri_star"):
        base[f"cdl_{name}"] = [0] * n
    base["cdl_spinning_top"] = [False] * n
    base["cdl_doji_long_legged"] = [False] * n
    return pd.DataFrame(base)


def test_high_scoring_pattern_at_support_becomes_a_signal():
    df = _candle_df()
    out = CandlestickAtLevel(params={"min_score": 50.0}).run(StrategyContext("X", "5m", df))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].patterns == ["hammer"]
    assert out[0].stop_loss == pytest.approx(95.0 - 0.3 * 1.0)
    assert out[0].confidence > 50.0


def test_low_scoring_pattern_is_not_a_signal():
    df = _candle_df()
    df["nearest_support"] = [np.nan]         # no location support -> weaker composite score
    df["prior_trend"] = [1]                  # fighting the prior trend instead of reversing it
    df["volume"] = [100]                     # no volume confirmation
    out = CandlestickAtLevel(params={"min_score": 60.0}).run(StrategyContext("X", "5m", df))
    assert out == []


def test_no_pattern_no_signal():
    df = _candle_df()
    df["cdl_hammer"] = [0]
    out = CandlestickAtLevel(params={"min_score": 10.0}).run(StrategyContext("X", "5m", df))
    assert out == []
