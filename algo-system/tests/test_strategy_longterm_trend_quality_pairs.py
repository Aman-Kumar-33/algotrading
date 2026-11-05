import numpy as np
import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.longterm.pairs_multiday import PairsMultiDay
from backend.strategies.longterm.quality_momentum_rank import QualityMomentumRank
from backend.strategies.longterm.trend_ema_cross import TrendEmaCross


def daily_df(**cols):
    n = len(next(iter(cols.values())))
    ts = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"ts": ts, **cols})


# ---------------------------------------------------------------------- EMA cross
def test_golden_cross_is_a_buy():
    df = daily_df(close=[100.0] * 3, ema_50=[95.0, 99.0, 102.0], ema_200=[100.0, 100.0, 100.0],
                 atr_14=[2.0] * 3, regime=["ranging"] * 3)
    out = TrendEmaCross(params={"stop_atr_mult": 3.0}).run(StrategyContext("X", "1d", df))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].stop_loss == pytest.approx(94.0)


def test_death_cross_is_a_sell_when_shorting_allowed():
    df = daily_df(close=[100.0] * 3, ema_50=[105.0, 101.0, 98.0], ema_200=[100.0, 100.0, 100.0],
                 atr_14=[2.0] * 3, regime=["ranging"] * 3)
    out = TrendEmaCross(params={"stop_atr_mult": 3.0, "allow_short": True}).run(StrategyContext("X", "1d", df))
    assert len(out) == 1 and out[0].side.value == "SELL" and out[0].stop_loss == pytest.approx(106.0)


def test_death_cross_ignored_when_shorting_disabled():
    df = daily_df(close=[100.0] * 3, ema_50=[105.0, 101.0, 98.0], ema_200=[100.0, 100.0, 100.0],
                 atr_14=[2.0] * 3, regime=["ranging"] * 3)
    out = TrendEmaCross(params={"allow_short": False}).run(StrategyContext("X", "1d", df))
    assert out == []


def test_no_cross_no_signal():
    df = daily_df(close=[100.0] * 3, ema_50=[95.0, 96.0, 97.0], ema_200=[100.0, 100.0, 100.0],
                 atr_14=[2.0] * 3, regime=["ranging"] * 3)
    assert TrendEmaCross().run(StrategyContext("X", "1d", df)) == []


# ---------------------------------------------------------------------- quality + momentum rank
def test_high_composite_rank_with_positive_momentum_is_a_buy():
    n = 5
    df = daily_df(close=[100.0] * n, atr_14=[1.0] * n, regime=["ranging"] * n)
    momentum_pct = pd.Series([0.5, 0.5, 0.9, 0.9, 0.9])
    quality_pct = pd.Series([0.5, 0.5, 0.9, 0.9, 0.9])
    strat = QualityMomentumRank(params={"top_pct": 0.8, "min_days_since_last_signal": 1, "stop_atr_mult": 2.0,
                                       "momentum_lookback": 2})
    # a real, rising close series so the strategy's own `momentum > 0` gate is genuinely exercised (not NaN)
    df["close"] = [100.0, 101.0, 105.0, 106.0, 107.0]
    out = strat.run(StrategyContext("X", "1d", df, extra={"momentum_percentile": momentum_pct,
                                                          "quality_percentile": quality_pct}))
    assert len(out) == 1 and out[0].side.value == "BUY" and out[0].ts == df["ts"].iloc[2]


def test_negative_momentum_blocks_entry_even_with_high_composite_rank():
    n = 5
    df = daily_df(close=[107.0, 106.0, 105.0, 101.0, 100.0], atr_14=[1.0] * n, regime=["ranging"] * n)
    momentum_pct = pd.Series([0.5, 0.5, 0.9, 0.9, 0.9])
    quality_pct = pd.Series([0.5, 0.5, 0.9, 0.9, 0.9])
    strat = QualityMomentumRank(params={"top_pct": 0.8, "min_days_since_last_signal": 1, "momentum_lookback": 2})
    out = strat.run(StrategyContext("X", "1d", df, extra={"momentum_percentile": momentum_pct,
                                                          "quality_percentile": quality_pct}))
    assert out == []


def test_cooldown_blocks_rapid_re_signals():
    n = 6
    df = daily_df(close=[100.0, 101.0, 102.0, 103.0, 104.0, 105.0], atr_14=[1.0] * n, regime=["ranging"] * n)
    momentum_pct = pd.Series([0.5, 0.9, 0.5, 0.9, 0.5, 0.9])
    quality_pct = pd.Series([0.5, 0.9, 0.5, 0.9, 0.5, 0.9])
    strat = QualityMomentumRank(params={"top_pct": 0.8, "min_days_since_last_signal": 5})
    out = strat.run(StrategyContext("X", "1d", df, extra={"momentum_percentile": momentum_pct,
                                                          "quality_percentile": quality_pct}))
    assert len(out) == 1


# ---------------------------------------------------------------------- pairs multi-day (subclass sanity)
def test_pairs_multiday_is_a_distinct_long_term_strategy():
    from backend.core.models import Horizon
    strat = PairsMultiDay()
    assert strat.strategy_id == "pairs_multiday" and strat.horizon == Horizon.LONG_TERM
    assert strat.params["zscore_window"] == 60 and strat.params["entry_z"] == 2.5


def test_pairs_multiday_generates_signals_like_its_parent():
    n = 20
    ts = pd.bdate_range("2025-01-01", periods=n)
    y = pd.Series([100.0] * 8 + [90.0] * 4 + [100.0] * 8)
    x = pd.Series([50.0] * n)
    df = pd.DataFrame({"ts": ts, "close": y})
    partner_df = pd.DataFrame({"ts": ts, "close": x})
    strat = PairsMultiDay(params={"entry_z": 2.0, "exit_z": 0.5, "stop_z": 3.5, "zscore_window": 5})
    ctx = StrategyContext(symbol="Y", timeframe="1d", df=df, extra={
        "partner_symbol": "X", "partner_df": partner_df, "hedge_ratio": 1.0, "intercept": 50.0})
    out = strat.run(ctx)
    assert len(out) == 4 and all(s.horizon.value == "LONG_TERM" for s in out)


def test_cross_band_ignores_wiggles_inside_the_band():
    """Brock et al.'s 1% band: EMA50 oscillating within +-1% of EMA200 must not flip-flop trades."""
    df = daily_df(close=[100.0] * 6, ema_50=[95.0, 100.5, 99.5, 100.8, 99.3, 102.0], ema_200=[100.0] * 6,
                 atr_14=[2.0] * 6, regime=["ranging"] * 6)
    out = TrendEmaCross(params={"stop_atr_mult": 3.0}).run(StrategyContext("X", "1d", df))
    assert len(out) == 1 and out[0].ts == df["ts"].iloc[5]   # only the decisive break above 101
    no_band = TrendEmaCross(params={"stop_atr_mult": 3.0, "cross_band_pct": 0.0}).run(StrategyContext("X", "1d", df))
    assert len(no_band) == 3   # without the band every crossing up is a new trade
