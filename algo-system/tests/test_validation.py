import pandas as pd
import pytest

from backend.core.models import Horizon, Side, Signal
from backend.research.validation import (MIN_BARS_FOR_WARMUP, build_cutoff_features, check_no_lookahead,
                                         check_no_lookahead_with_features)
from backend.strategies.base import Strategy, StrategyContext
from tests.conftest import make_raw_daily


def _sma_crossover_bars(df: pd.DataFrame, window: int = 10) -> pd.Series:
    """The same shape every real strategy uses: a condition evaluated with a rolling window ending at
    each bar, so a bar's classification never depends on how much *more* data comes after it."""
    sma = df["close"].rolling(window).mean()
    return (df["close"] > sma) & (df["close"].shift(1) <= sma.shift(1))


class CheatingStrategy(Strategy):
    """Finds legitimate crossover bars in a window well clear of "now" (an absolute, rolling-window
    condition - not a bug on its own; kept clear of the last `EDGE_BUFFER_BARS` so this tests a genuine
    unbounded-lookback bug, not the legitimate near-edge provisionality swing-pivot features have - see
    EDGE_BUFFER_BARS's docstring), then deliberately uses the *last available bar's* close to decide
    direction - the actual bug being tested. Because "the last available bar" is a different bar (and a
    different value) depending on how much history is available, this changes the signal for the same
    calendar bar when it's re-evaluated with more data - exactly what a real lookahead bug would do."""
    strategy_id = "cheater"
    horizon = Horizon.LONG_TERM

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        out = []
        future_close = df["close"].iloc[-1]   # the cheat: "the future" relative to earlier bars in this window
        window_start, window_end = len(df) - 40, len(df) - 25   # comfortably clear of EDGE_BUFFER_BARS=20
        for i in df.index[_sma_crossover_bars(df).fillna(False)]:
            if not (window_start <= i < window_end):
                continue
            row = df.iloc[i]
            out.append(Signal(symbol=ctx.symbol, side=Side.BUY if future_close > row["close"] else Side.SELL,
                              horizon=self.horizon, stop_loss=row["close"] * 0.95, strategy_id="",
                              strategy_version="", ts=row["ts"], entry=float(row["close"]), targets=[]))
        return out


class HonestStrategy(Strategy):
    """The same crossover condition, with no peek ahead - only the current and past bars."""
    strategy_id = "honest"
    horizon = Horizon.LONG_TERM

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        out = []
        for i in df.index[_sma_crossover_bars(df).fillna(False)]:
            row = df.iloc[i]
            out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=row["close"] * 0.95,
                              strategy_id="", strategy_version="", ts=row["ts"], entry=float(row["close"]), targets=[]))
        return out


@pytest.fixture
def raw_daily():
    days = pd.bdate_range(end="2026-09-25", periods=400).date
    return make_raw_daily(list(days), seed=7)


def test_detects_a_strategy_that_looks_at_future_data(raw_daily):
    report = check_no_lookahead(CheatingStrategy(), raw_daily, "X", "1d")
    assert not report.passed and len(report.mismatches) > 0


def test_honest_strategy_passes_with_no_mismatches(raw_daily):
    report = check_no_lookahead(HonestStrategy(), raw_daily, "X", "1d")
    assert report.passed and report.mismatches == []
    assert all(n > 0 for n in report.signal_counts.values())


def test_too_little_data_is_skipped_not_failed():
    tiny = make_raw_daily(list(pd.bdate_range(end="2026-09-25", periods=50).date))
    report = check_no_lookahead(HonestStrategy(), tiny, "X", "1d")
    assert report.passed and report.signal_counts == {}


def test_custom_cutoff_fractions_are_all_checked(raw_daily):
    report = check_no_lookahead(HonestStrategy(), raw_daily, "X", "1d", cutoff_fractions=(0.6, 0.8, 1.0))
    assert set(report.signal_counts) == {0.6, 0.8, 1.0}


def test_shared_cutoff_features_give_identical_result_to_the_one_shot_version(raw_daily):
    """The whole point of splitting build_cutoff_features out: reusing it across strategies must not
    change the answer versus building features fresh per strategy."""
    one_shot = check_no_lookahead(HonestStrategy(), raw_daily, "X", "1d")
    features = build_cutoff_features(raw_daily, "1d")
    shared_honest = check_no_lookahead_with_features(HonestStrategy(), features, "X", "1d")
    shared_cheater = check_no_lookahead_with_features(CheatingStrategy(), features, "X", "1d")
    assert shared_honest.passed and shared_honest.signal_counts == one_shot.signal_counts
    assert not shared_cheater.passed   # the same shared features still catch the cheat for a second strategy


class EdgeOnlyStrategy(Strategy):
    """Emits a signal derived from the last available bar, for the last available bar only - the
    textbook "provisional near the edge" pattern (e.g. an unconfirmed swing pivot), not a lookahead bug:
    a live system evaluating *at* that bar would see exactly this, every time."""
    strategy_id = "edge_only"
    horizon = Horizon.LONG_TERM

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        row = df.iloc[-1]
        return [Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=row["close"] * 0.9,
                       strategy_id="", strategy_version="", ts=row["ts"], entry=float(row["close"]), targets=[])]


def test_edge_buffer_excludes_provisional_signals_near_each_cutoffs_own_end(raw_daily):
    """A signal that only exists right at the edge of a smaller cutoff (and vanishes at the reference
    cutoff, because that calendar bar is no longer "the edge" there) must not be flagged - this is
    exactly the swing-pivot provisionality EDGE_BUFFER_BARS exists for, not a violation."""
    report = check_no_lookahead(EdgeOnlyStrategy(), raw_daily, "X", "1d")
    assert report.passed and report.mismatches == []


def test_features_can_be_built_once_and_reused_for_multiple_strategies(raw_daily):
    features = build_cutoff_features(raw_daily, "1d")
    r1 = check_no_lookahead_with_features(HonestStrategy(), features, "X", "1d")
    r2 = check_no_lookahead_with_features(HonestStrategy(), features, "X", "1d")
    assert r1.passed and r2.passed and r1.signal_counts == r2.signal_counts
