"""Tests for backend.research.full_system_backtest - proving Phase 2 (strategies) and Phase 4
(allocator/risk manager) genuinely interact, not just run side by side. Uses fake, deterministic
one-shot strategies (fire exactly once, at a chosen symbol/timestamp) over flat synthetic price series
(the same trick test_param_sweep.py/test_walk_forward.py use) so every outcome is hand-computable - this
isolates the engine's event-ordering/state-sharing logic from any real strategy's trading behavior.
Tests that rely on a strategy's chosen entry price to force a win/loss use entry_fill_mode="signal";
the default ("next_open") would fill at the flat next-bar open instead.
"""
import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.ensemble.allocator import Allocator
from backend.ensemble.performance_tracker import PerformanceTracker
from backend.research.full_system_backtest import run_full_system_backtest
from backend.risk.risk_manager import RiskLimits, RiskManager
from backend.strategies.base import Strategy

FLAT_CLOSE = 100.0


def _daily_df(start="2026-01-01", n_days=10):
    ts = pd.to_datetime(pd.date_range(start, periods=n_days, freq="D"))
    return pd.DataFrame({"ts": ts, "open": FLAT_CLOSE, "high": FLAT_CLOSE, "low": FLAT_CLOSE,
                        "close": FLAT_CLOSE, "volume": 1_000_000})


def _intraday_multi_day_df(n_days=3):
    rows = []
    for d in pd.date_range("2026-01-01", periods=n_days, freq="D"):
        for minute in (15, 20, 25):
            rows.append(pd.Timestamp(d.date()) + pd.Timedelta(hours=9, minutes=minute))
    return pd.DataFrame({"ts": pd.Series(rows), "open": FLAT_CLOSE, "high": FLAT_CLOSE,
                        "low": FLAT_CLOSE, "close": FLAT_CLOSE, "volume": 1_000_000})


class _OneShotStrategy(Strategy):
    """Fires exactly one signal, for exactly one symbol, at exactly one timestamp - full test control
    over when/where/what, independent of any df content beyond the chosen timestamp existing in it."""

    def __init__(self, strategy_id, target_symbol, signal_ts, stop_loss=1.0, side=Side.BUY, entry=100.0,
                horizon=Horizon.LONG_TERM, regime=None, **kw):
        super().__init__(**kw)
        self.strategy_id = strategy_id
        self.horizon = horizon
        self.target_symbol = target_symbol
        self.signal_ts = pd.Timestamp(signal_ts)
        self.stop_loss = stop_loss
        self.side = side
        self.entry = entry
        self.regime = regime

    def generate_signals(self, ctx):
        if ctx.symbol != self.target_symbol or self.signal_ts not in set(ctx.df["ts"]):
            return []
        return [Signal(symbol=ctx.symbol, side=self.side, horizon=self.horizon, stop_loss=self.stop_loss,
                       strategy_id="", strategy_version="v1", ts=self.signal_ts, entry=self.entry,
                       targets=[], regime=self.regime)]


def _engine(risk_limits, tracker=None):
    risk_manager = RiskManager(risk_limits)
    tracker = tracker or PerformanceTracker()
    allocator = Allocator(tracker=tracker)
    return risk_manager, allocator, tracker


def _long_flat_daily_df(n_days=210, last_close=None):
    ts = pd.to_datetime(pd.date_range("2026-01-01", periods=n_days, freq="D"))
    closes = [FLAT_CLOSE] * n_days
    if last_close is not None:
        closes[-1] = last_close
    return pd.DataFrame({"ts": ts, "open": closes, "high": closes, "low": closes, "close": closes,
                        "volume": 1_000_000})


def _nifty50_gate_setup(last_daily_close=None):
    daily = _long_flat_daily_df(last_close=last_daily_close)
    signal_day = daily["ts"].iloc[-1] + pd.Timedelta(days=5, hours=10)   # well after the daily history ends
    bars = [signal_day, signal_day + pd.Timedelta(minutes=5)]   # a 2nd bar so entry_fill/scan_exit have somewhere to look
    intraday = pd.DataFrame({"ts": bars, "open": [FLAT_CLOSE] * 2, "high": [FLAT_CLOSE] * 2,
                            "low": [FLAT_CLOSE] * 2, "close": [FLAT_CLOSE] * 2, "volume": [1_000_000] * 2})
    feature_by_symbol_tf = {("RELIANCE", "1d"): daily, ("RELIANCE", "5m"): intraday}
    strategy = _OneShotStrategy("s", "RELIANCE", signal_day, entry=100.0, stop_loss=1.0,
                                horizon=Horizon.INTRADAY)
    risk_manager, allocator, tracker = _engine(
        RiskLimits(capital=1_000_000.0, intraday_capital_pct=1.0, max_concurrent_positions=10))
    return feature_by_symbol_tf, strategy, risk_manager, allocator, tracker


def test_nifty50_buy_blocked_when_not_trending_and_not_a_recent_loser():
    feature_by_symbol_tf, strategy, risk_manager, allocator, tracker = _nifty50_gate_setup()
    result = run_full_system_backtest(feature_by_symbol_tf, {"5m": [strategy]}, risk_manager, allocator,
                                      tracker, entry_fill_mode="signal", nifty50_symbols={"RELIANCE"})
    assert result.trades == [] and result.rejections["nifty50_not_trending"] == 1


def test_nifty50_buy_allowed_for_a_sharp_prior_day_loser_even_when_not_trending():
    feature_by_symbol_tf, strategy, risk_manager, allocator, tracker = _nifty50_gate_setup(last_daily_close=94.0)
    result = run_full_system_backtest(feature_by_symbol_tf, {"5m": [strategy]}, risk_manager, allocator,
                                      tracker, entry_fill_mode="signal", nifty50_symbols={"RELIANCE"})
    assert len(result.trades) == 1 and result.rejections.get("nifty50_not_trending", 0) == 0


def test_nifty50_gate_does_not_affect_symbols_outside_nifty50():
    feature_by_symbol_tf, strategy, risk_manager, allocator, tracker = _nifty50_gate_setup()
    result = run_full_system_backtest(feature_by_symbol_tf, {"5m": [strategy]}, risk_manager, allocator,
                                      tracker, entry_fill_mode="signal", nifty50_symbols={"SOME_OTHER_SYMBOL"})
    assert len(result.trades) == 1 and result.rejections.get("nifty50_not_trending", 0) == 0


def test_max_concurrent_positions_enforced_across_overlapping_symbols():
    dfs = {sym: _daily_df(n_days=10) for sym in ("A", "B", "C", "D")}
    feature_by_symbol_tf = {(sym, "1d"): df for sym, df in dfs.items()}
    strategies = [
        _OneShotStrategy("s", "A", dfs["A"]["ts"].iloc[0]),
        _OneShotStrategy("s", "B", dfs["B"]["ts"].iloc[2]),   # while A is still open
        _OneShotStrategy("s", "C", dfs["C"]["ts"].iloc[2]),   # also while A is still open
        _OneShotStrategy("s", "D", dfs["D"]["ts"].iloc[6]),   # after A has timed out (day0 + 5)
    ]
    risk_manager, allocator, tracker = _engine(
        RiskLimits(capital=1_000_000.0, max_concurrent_positions=1, long_term_capital_pct=1.0))

    result = run_full_system_backtest(feature_by_symbol_tf, {"1d": strategies}, risk_manager, allocator,
                                      tracker, max_holding_days=5)

    assert {t.symbol for t in result.trades} == {"A", "D"}
    assert result.rejections["max_positions"] == 2   # B and C both blocked while A was open


def test_kill_switch_blocks_a_same_day_signal_for_a_different_symbol_and_resets_next_day():
    df = _intraday_multi_day_df(n_days=3)
    feature_by_symbol_tf = {(sym, "5m"): df for sym in ("X", "Y", "Z")}
    strategies = [
        # a guaranteed loser: entry far above the flat exit price, stop far away (never hit).
        # Bar index 1 (09:20), not 0 (09:15) - RiskLimits.no_entry_before defaults to 09:20.
        _OneShotStrategy("s", "X", df["ts"].iloc[1], entry=150.0, stop_loss=1.0, horizon=Horizon.INTRADAY),
        _OneShotStrategy("s", "Y", df["ts"].iloc[2], entry=100.0, stop_loss=1.0, horizon=Horizon.INTRADAY),  # same day as X's exit (09:25)
        _OneShotStrategy("s", "Z", df["ts"].iloc[4], entry=100.0, stop_loss=1.0, horizon=Horizon.INTRADAY),  # next day, 09:20
    ]
    risk_manager, allocator, tracker = _engine(
        RiskLimits(capital=100_000.0, intraday_capital_pct=1.0, daily_loss_limit_pct=0.0003,
                  max_concurrent_positions=10))

    result = run_full_system_backtest(feature_by_symbol_tf, {"5m": strategies}, risk_manager, allocator,
                                      tracker, entry_fill_mode="signal")

    assert any(t.symbol == "X" and t.pnl_net < 0 for t in result.trades)
    assert "Y" not in {t.symbol for t in result.trades}
    assert result.rejections["kill_switch"] == 1
    assert "Z" in {t.symbol for t in result.trades}   # next day - kill switch reset


def test_agreeing_strategies_merge_into_one_trade():
    df = _daily_df(n_days=5)
    feature_by_symbol_tf = {("A", "1d"): df}
    ts0 = df["ts"].iloc[0]
    strategies = [_OneShotStrategy("strat1", "A", ts0), _OneShotStrategy("strat2", "A", ts0)]
    risk_manager, allocator, tracker = _engine(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0))

    result = run_full_system_backtest(feature_by_symbol_tf, {"1d": strategies}, risk_manager, allocator, tracker)

    assert len(result.trades) == 1   # not two separate trades for the same symbol/moment
    assert result.allocator_merges == 1


def test_merged_confluence_takes_a_bigger_position_than_a_lone_signal():
    df = _daily_df(n_days=5)
    ts0 = df["ts"].iloc[0]
    lone = run_full_system_backtest({("A", "1d"): df}, {"1d": [_OneShotStrategy("s1", "A", ts0)]},
                                    *_engine(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0)))
    both = run_full_system_backtest({("A", "1d"): df}, {"1d": [_OneShotStrategy("s1", "A", ts0),
                                                              _OneShotStrategy("s2", "A", ts0)]},
                                    *_engine(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0)))
    assert both.trades[0].qty > lone.trades[0].qty   # ensemble weight now actually scales size


def test_conflicting_strategies_with_no_dominance_open_no_trade():
    # same symbol/moment, opposite directions, equal (probation) weights
    df_i = _intraday_multi_day_df(n_days=2)
    t1 = df_i["ts"].iloc[1]
    strategies = [_OneShotStrategy("buy_strat", "A", t1, side=Side.BUY, horizon=Horizon.INTRADAY),
                  _OneShotStrategy("sell_strat", "A", t1, side=Side.SELL, stop_loss=200.0, horizon=Horizon.INTRADAY)]
    risk_manager, allocator, tracker = _engine(RiskLimits(capital=1_000_000.0))

    result = run_full_system_backtest({("A", "5m"): df_i}, {"5m": strategies}, risk_manager, allocator, tracker)

    assert result.trades == []
    assert result.rejections["allocator_conflict"] == 1


def test_delivery_short_is_rejected_and_never_shadow_credited():
    df = _daily_df(n_days=5)
    strategies = [_OneShotStrategy("trend_short", "A", df["ts"].iloc[0], side=Side.SELL, stop_loss=200.0)]
    risk_manager, allocator, tracker = _engine(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0))

    result = run_full_system_backtest({("A", "1d"): df}, {"1d": strategies}, risk_manager, allocator, tracker)

    assert result.trades == []
    assert result.rejections["delivery_short"] == 1
    assert result.shadow_samples == 0


def test_signals_blocked_by_risk_limits_are_still_shadow_tracked():
    dfs = {sym: _daily_df(n_days=10) for sym in ("A", "B")}
    strategies = [_OneShotStrategy("first", "A", dfs["A"]["ts"].iloc[0]),
                  _OneShotStrategy("blocked", "B", dfs["B"]["ts"].iloc[1])]   # blocked: A still open
    risk_manager, allocator, tracker = _engine(
        RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0, max_concurrent_positions=1))

    result = run_full_system_backtest({(s, "1d"): d for s, d in dfs.items()}, {"1d": strategies},
                                      risk_manager, allocator, tracker, max_holding_days=5)

    assert {t.symbol for t in result.trades} == {"A"}
    assert len(tracker._history[("blocked", "unknown")]) == 1   # its would-be outcome still counted


def test_tracker_only_learns_an_outcome_after_its_exit_time():
    """No lookahead in the ensemble: a big winner opened on day 0 (exits day 5) must not raise the
    strategy's weight for a day-2 signal, but must for a day-6 one."""
    dfs = {sym: _daily_df(n_days=12) for sym in ("A", "B", "C")}
    strategies = [
        _OneShotStrategy("s", "A", dfs["A"]["ts"].iloc[0], entry=50.0),    # fill 50, exits ~100: ~+1R
        _OneShotStrategy("s", "B", dfs["B"]["ts"].iloc[2], entry=100.0),   # before A's outcome is known
        _OneShotStrategy("s", "C", dfs["C"]["ts"].iloc[6], entry=100.0),   # after it is
    ]
    tracker = PerformanceTracker(min_trades_for_weighting=1, neutral_weight=0.25, full_weight_r=0.25)
    risk_manager, allocator, tracker = _engine(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0), tracker)

    result = run_full_system_backtest({(s, "1d"): d for s, d in dfs.items()}, {"1d": strategies},
                                      risk_manager, allocator, tracker, max_holding_days=5,
                                      entry_fill_mode="signal")

    qty = {t.symbol: t.qty for t in result.trades}
    assert qty["C"] > 3 * qty["B"]   # B sized at probation 0.25, C at full weight 1.0


def test_closed_trade_updates_the_shared_performance_tracker():
    df = _daily_df(n_days=5)
    strategies = [_OneShotStrategy("quality_momentum_rank", "A", df["ts"].iloc[0], regime="trending_up")]
    risk_manager, allocator, tracker = _engine(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0))

    run_full_system_backtest({("A", "1d"): df}, {"1d": strategies}, risk_manager, allocator, tracker)

    assert len(tracker._history[("quality_momentum_rank", "trending_up")]) == 1


def test_per_strategy_summary_breaks_down_results_by_strategy_id():
    df = _daily_df(n_days=10)
    strategies = [_OneShotStrategy("strat_a", "A", df["ts"].iloc[0]),
                  _OneShotStrategy("strat_b", "B", df["ts"].iloc[0])]
    risk_manager, allocator, tracker = _engine(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0,
                                                          max_concurrent_positions=10))

    result = run_full_system_backtest({("A", "1d"): df, ("B", "1d"): df}, {"1d": strategies},
                                      risk_manager, allocator, tracker)

    per_strategy = result.per_strategy_summary()
    assert set(per_strategy) == {"strat_a", "strat_b"}
    assert per_strategy["strat_a"]["trades"] == 1 and per_strategy["strat_b"]["trades"] == 1
