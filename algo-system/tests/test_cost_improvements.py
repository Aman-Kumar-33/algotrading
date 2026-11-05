"""Tests for the 2026-10-02 profitability changes: daily-trend filter, cost hurdles shared by research and
live, intraday churn cap, and the ensemble's positive edge margin."""
from datetime import datetime

import numpy as np
import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.ensemble.performance_tracker import PerformanceTracker
from backend.features.pipeline import daily_trend
from backend.research.simple_backtester import simulate_signals
from backend.risk.risk_manager import RiskLimits, RiskManager, pre_trade_check
from backend.strategies.base import Strategy, StrategyContext

MIDDAY = datetime(2026, 9, 25, 11, 0)


def _daily(closes, start="2026-01-01"):
    return pd.DataFrame({"ts": pd.date_range(start, periods=len(closes), freq="D"), "close": closes})


# ------------------------------------------------------------------ daily trend
def test_daily_trend_uses_only_completed_previous_days():
    daily = _daily([100.0] * 5 + [110.0, 90.0])          # day5 above its MA, day6 below
    bars = pd.Series(pd.to_datetime(["2026-01-06 10:00", "2026-01-07 10:00", "2026-01-08 10:00"]))
    t = daily_trend(bars, daily, lookback=3)
    # bar on Jan 6 (day5's own date) sees day4 = flat -> -1 (not above); Jan 7 sees day5 (110 > MA) -> +1;
    # Jan 8 sees day6 (90 < MA) -> -1. Never the bar's own day.
    assert t.tolist() == [-1.0, 1.0, -1.0]


def test_daily_trend_is_nan_without_enough_history_and_handles_tz():
    daily = _daily([100.0, 101.0])
    daily["ts"] = daily["ts"].dt.tz_localize("Asia/Kolkata")
    bars = pd.Series(pd.to_datetime(["2026-01-03 10:00"]).tz_localize("Asia/Kolkata"))
    assert np.isnan(daily_trend(bars, daily, lookback=200).iloc[0])


class _AlwaysLong(Strategy):
    strategy_id = "always_long"
    horizon = Horizon.INTRADAY

    def generate_signals(self, ctx):
        return [Signal(symbol="X", side=Side.BUY, horizon=self.horizon, stop_loss=1.0, strategy_id="",
                       strategy_version="", ts=t) for t in ctx.df["ts"]]


def test_daily_trend_filter_keeps_only_with_trend_signals():
    df = pd.DataFrame({"ts": pd.date_range("2026-01-01 10:00", periods=3, freq="D"),
                       "daily_trend": [1.0, -1.0, np.nan]})
    out = _AlwaysLong(params={"daily_trend_filter": True}).run(StrategyContext("X", "5m", df))
    assert [s.ts for s in out] == [df["ts"].iloc[0]]   # down-trend and unknown-trend longs rejected
    assert len(_AlwaysLong().run(StrategyContext("X", "5m", df))) == 3   # off by default


# ------------------------------------------------------------------ cost hurdles
def _sig(stop, targets=(), horizon=Horizon.INTRADAY, side=Side.BUY, symbol="RELIANCE"):
    return Signal(symbol=symbol, side=side, horizon=horizon, stop_loss=stop, strategy_id="s",
                 strategy_version="v1", targets=list(targets))


def test_intraday_fee_hurdle_is_stricter_than_long_term():
    limits = RiskLimits(capital=1.0)
    qty = 2000   # Rs 2L ticket at 100
    intraday, _ = pre_trade_check(_sig(99.5), 100.0, qty, limits)                    # 0.5% stop: fees ~12% of risk
    assert intraday is not None and "fees would eat" in intraday
    assert pre_trade_check(_sig(99.3), 100.0, qty, limits)[0] is None                # 0.7% stop: ~8%, passes
    long_term, _ = pre_trade_check(_sig(99.3, horizon=Horizon.LONG_TERM), 100.0, qty, limits)
    assert long_term is not None   # delivery fees (~0.3% of notional) are ~40% of a 0.7% stop's risk


def test_reward_to_target_must_be_a_multiple_of_fees():
    limits = RiskLimits(capital=1.0, min_reward_to_cost=3.0)
    near_target, _ = pre_trade_check(_sig(97.0, targets=(100.05,)), 100.0, 2000, limits)
    assert near_target is not None and "reward" in near_target
    assert pre_trade_check(_sig(97.0, targets=(103.0,)), 100.0, 2000, limits)[0] is None


def test_max_entries_per_symbol_per_day_then_resets():
    rm = RiskManager(RiskLimits(capital=1_000_000.0, max_entries_per_symbol_per_day=2))
    assert rm.evaluate(_sig(97.0), MIDDAY, 100.0).approved
    assert rm.evaluate(_sig(97.0), MIDDAY, 100.0).approved
    third = rm.evaluate(_sig(97.0), MIDDAY, 100.0)
    assert not third.approved and "per symbol per day" in third.reject_reason
    assert rm.evaluate(_sig(97.0, symbol="TCS"), MIDDAY, 100.0).approved   # other symbols unaffected
    rm.state.reset_for_new_day(datetime(2026, 9, 26).date())
    assert rm.evaluate(_sig(97.0), MIDDAY, 100.0).approved


def test_research_backtests_apply_the_live_trade_rules():
    ts = pd.date_range("2026-01-01", periods=5, freq="D")
    df = pd.DataFrame({"ts": ts, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    short = Signal(symbol="X", side=Side.SELL, horizon=Horizon.LONG_TERM, stop_loss=150.0, strategy_id="s",
                   strategy_version="v1", ts=ts[0])
    assert len(simulate_signals(df, [short]).trades) == 1                          # old behaviour
    assert simulate_signals(df, [short], limits=RiskLimits(capital=1.0)).trades == []   # not placeable live


# ------------------------------------------------------------------ ensemble margin
def test_ensemble_mutes_strategies_without_a_margin_over_costs():
    pt = PerformanceTracker(min_trades_for_weighting=3, min_edge_r=0.05, floor=0.0)
    for r in [0.04, 0.03, 0.05]:          # barely positive after costs - not enough margin
        pt.record("thin", "ranging", r)
    for r in [0.3, 0.2, 0.25]:
        pt.record("solid", "ranging", r)
    assert pt.weight("thin", "ranging") == 0.0
    assert pt.weight("solid", "ranging") > 0.5
