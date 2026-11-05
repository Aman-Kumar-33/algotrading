"""Tests for backend.research.param_sweep, using tiny synthetic strategies whose outcome is a fully
known, hand-computable function of their own params - so pick_best/plateau_fraction's *selection logic*
can be checked exactly, independent of any real strategy's trading behavior.

Every test symbol's df is flat (open=high=low=close for every bar) and the fake strategies set a stop
that's never hit and no target, so every trade exits at END_OF_DATA at the flat close price - pnl_gross
is then just (close - entry) * qty, fully determined by whatever `entry` the strategy chose for that
params combo. This isolates the sweep machinery from simulate_signals' path-dependent exit logic.
"""
import pandas as pd
import pytest

from backend.core.models import Horizon, Side, Signal
from backend.research.param_sweep import combos, evaluate_combo, pick_best, plateau_fraction, sweep
from backend.strategies.base import Strategy, StrategyContext

FLAT_CLOSE = 100.0


def _flat_df(n=3):
    ts = pd.to_datetime([f"2026-09-25 09:{15 + 5 * i:02d}" for i in range(n)])
    return pd.DataFrame({"ts": ts, "open": FLAT_CLOSE, "high": FLAT_CLOSE, "low": FLAT_CLOSE, "close": FLAT_CLOSE})


class _MonotonicStrategy(Strategy):
    """Higher `threshold` -> lower entry -> strictly bigger win. Exactly one combo (the highest
    threshold in any grid) is unambiguously best."""
    strategy_id = "sweep_test_monotonic"
    horizon = Horizon.INTRADAY
    default_params = {"threshold": 0.0}

    def generate_signals(self, ctx):
        entry = FLAT_CLOSE - self.params["threshold"]
        return [Signal(symbol=ctx.symbol, side=Side.BUY, horizon=Horizon.INTRADAY, stop_loss=1.0,
                       strategy_id="", strategy_version="", ts=ctx.df["ts"].iloc[0], entry=entry, targets=[])]


_SPIKE_ENTRY = {0: 100.0, 1: 105.0, 2: 80.0, 3: 105.0, 4: 100.0}   # threshold=2 is an isolated winner


class _SpikeStrategy(Strategy):
    """threshold=2 is a big winner surrounded on both sides by losers - the "lucky peak" the plateau
    check is supposed to catch."""
    strategy_id = "sweep_test_spike"
    horizon = Horizon.INTRADAY
    default_params = {"threshold": 0}

    def generate_signals(self, ctx):
        entry = _SPIKE_ENTRY[self.params["threshold"]]
        return [Signal(symbol=ctx.symbol, side=Side.BUY, horizon=Horizon.INTRADAY, stop_loss=1.0,
                       strategy_id="", strategy_version="", ts=ctx.df["ts"].iloc[0], entry=entry, targets=[])]


def _symbols(n) -> dict[str, pd.DataFrame]:
    return {f"SYM{i}": _flat_df() for i in range(n)}


def test_combos_is_the_full_cartesian_product():
    out = combos({"a": [1, 2], "b": [10, 20, 30]})
    assert len(out) == 6
    assert {"a": 1, "b": 10} in out and {"a": 2, "b": 30} in out


def test_combos_of_empty_grid_is_one_noop_combo():
    assert combos({}) == [{}]


def test_evaluate_combo_reports_one_trade_per_symbol():
    cand = evaluate_combo(_MonotonicStrategy, "v1", {"threshold": 2.0}, _symbols(5), "5m", 20_000.0,
                          entry_fill_mode="signal")
    assert cand.trades == 5
    assert cand.summary["net_pnl"] > 0   # threshold=2 is a clear winner (entry=98, exit=100)


def test_sweep_evaluates_every_combo_in_the_grid():
    results = sweep(_MonotonicStrategy, "v1", {"threshold": [0.0, 1.0, 2.0]}, _symbols(3), "5m", entry_fill_mode="signal")
    assert len(results) == 3
    assert {r.params["threshold"] for r in results} == {0.0, 1.0, 2.0}


def test_pick_best_chooses_the_highest_expectancy_combo():
    results = sweep(_MonotonicStrategy, "v1", {"threshold": [0.0, 1.0, 2.0, 5.0]}, _symbols(10), "5m", entry_fill_mode="signal")
    best = pick_best(results, min_trades=5)
    assert best is not None and best.params["threshold"] == 5.0


def test_pick_best_returns_none_when_nothing_clears_the_trade_floor():
    results = sweep(_MonotonicStrategy, "v1", {"threshold": [0.0, 5.0]}, _symbols(2), "5m", entry_fill_mode="signal")
    assert pick_best(results, min_trades=5) is None
    assert pick_best(results, min_trades=1) is not None


def test_plateau_fraction_is_zero_for_an_isolated_spike():
    grid = {"threshold": [0, 1, 2, 3, 4]}
    results = sweep(_SpikeStrategy, "v1", grid, _symbols(10), "5m", entry_fill_mode="signal")
    best = pick_best(results, min_trades=5)
    assert best.params["threshold"] == 2   # the spike is genuinely the best expectancy
    assert plateau_fraction(best, results, grid) == 0.0   # but both its neighbors (1, 3) are losers


def test_plateau_fraction_handles_list_valued_grid_params():
    """Real grids aren't always scalar-only - target_r_multiples is a list of lists. This must not
    crash trying to use a list as a dict key (a real bug hit on the real chart_pattern_breakout run)."""
    grid = {"threshold": [0.0, 1.0, 2.0], "target_r_multiples": [[1.0, 2.0], [1.5, 3.0]]}
    results = sweep(_MonotonicStrategy, "v1", grid, _symbols(10), "5m", entry_fill_mode="signal")
    best = pick_best(results, min_trades=5)
    assert best is not None
    assert 0.0 <= plateau_fraction(best, results, grid) <= 1.0   # just must not raise


def test_plateau_fraction_is_full_when_neighbors_are_also_profitable():
    grid = {"threshold": [0.0, 1.0, 2.0, 3.0, 4.0]}
    results = sweep(_MonotonicStrategy, "v1", grid, _symbols(10), "5m", entry_fill_mode="signal")
    best = pick_best(results, min_trades=5)
    assert plateau_fraction(best, results, grid) == 1.0
