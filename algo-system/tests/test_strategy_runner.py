import asyncio
from datetime import date, datetime, timedelta

import pandas as pd

from backend.core.events import EventBus
from backend.core.models import Candle, Horizon, SessionEvent, SessionState, Side, Signal, Tick
from backend.ensemble.allocator import AllocatedSignal
from backend.execution.strategy_runner import StrategyRunner
from backend.risk.risk_manager import RiskDecision, RiskLimits, RiskManager
from backend.strategies.base import Strategy


class _FakeStrategy(Strategy):
    strategy_id = "fake_strat"
    horizon = Horizon.INTRADAY

    def generate_signals(self, ctx):
        last_ts = ctx.df["ts"].iloc[-1]
        return [Signal(symbol=ctx.symbol, side=Side.BUY, horizon=Horizon.INTRADAY, stop_loss=1.0,
                       strategy_id=self.strategy_id, strategy_version="v1", ts=last_ts, entry=100.0, targets=[])]


class _FakeAllocator:
    def __init__(self):
        self.calls = []

    def decide(self, signals):
        self.calls.append(list(signals))
        return [AllocatedSignal(signal=signals[0], weight=0.4)] if signals else []


class _FakeRiskManager:
    def __init__(self, approve=True):
        self.approve = approve
        self.calls = []
        self.state = RiskManager(RiskLimits(capital=1.0)).state

    def evaluate(self, signal, now, current_price, *, weight=1.0, bar_volume=None, atr=None):
        self.calls.append(dict(signal=signal, price=current_price, weight=weight, bar_volume=bar_volume))
        return RiskDecision(approved=self.approve, qty=10, reject_reason=None if self.approve else "nope")


class _FakeOrderManager:
    def __init__(self, holding=()):
        self.opened = []
        self.ticks = 0
        self.times = 0
        self.holding = set(holding)

    def has_position(self, symbol):
        return symbol in self.holding

    async def open(self, signal, qty, now):
        self.opened.append((signal, qty, now))

    async def on_tick(self, tick):
        self.ticks += 1

    async def on_time(self, now):
        self.times += 1


class _FakeShadowBook:
    def __init__(self):
        self.opened = []
        self.ticks = 0

    def open(self, signal, now, atr=None):
        self.opened.append(signal.strategy_id)

    def on_tick(self, tick):
        self.ticks += 1

    def on_time(self, now):
        pass


def _history_df(n=100):
    ts = pd.date_range("2026-09-01 09:15", periods=n, freq="5min")
    return pd.DataFrame({"ts": ts, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000})


def _candle(symbol="RELIANCE", timeframe="5m", start=None):
    start = start or datetime(2026, 9, 25, 10, 0)
    return Candle(symbol=symbol, timeframe=timeframe, start=start, end=start + timedelta(minutes=5),
                 open=100.0, high=101.0, low=99.0, close=100.5, volume=500, tick_count=10, closed=True)


def _runner(allowed=("fake_strat",), approve=True, holding=()):
    bus = EventBus()
    allocator, risk, order, shadow = _FakeAllocator(), _FakeRiskManager(approve), _FakeOrderManager(holding), _FakeShadowBook()
    runner = StrategyRunner(bus, strategies_by_timeframe={"5m": [_FakeStrategy()]},
                            allowed_strategy_ids=set(allowed),
                            history_by_symbol_tf={("RELIANCE", "5m"): _history_df()},
                            allocator=allocator, risk_manager=risk, order_manager=order, shadow_book=shadow,
                            history_bars=100)
    return bus, runner, allocator, risk, order, shadow


def test_candle_for_an_unconfigured_timeframe_is_ignored():
    bus, runner, allocator, risk, order, shadow = _runner()
    asyncio.run(bus.publish("candle.closed", _candle(timeframe="1h")))
    assert allocator.calls == [] and order.opened == [] and shadow.opened == []


def test_a_signal_flows_through_with_ensemble_weight_and_bar_volume():
    bus, runner, allocator, risk, order, shadow = _runner(approve=True)
    asyncio.run(bus.publish("candle.closed", _candle()))
    assert len(allocator.calls) == 1 and len(order.opened) == 1
    call = risk.calls[0]
    assert call["weight"] == 0.4 and call["bar_volume"] == 500 and call["price"] == 100.5


def test_buy_signal_skipped_when_broad_market_breadth_is_down():
    bus, runner, allocator, risk, order, shadow = _runner(approve=True)
    down_day = datetime(2026, 9, 25, 10, 0)
    for i in range(5):   # 5 other symbols, all closing below their own day's open - broad decline
        runner._today_bars[(f"SYM{i}", "5m")] = [
            Candle(symbol=f"SYM{i}", timeframe="5m", start=down_day, end=down_day, open=100.0, high=100.0,
                  low=95.0, close=95.0, volume=500, tick_count=10, closed=True)]
    asyncio.run(bus.publish("candle.closed", _candle(start=down_day)))   # RELIANCE's own candle closes UP
    assert allocator.calls == [] and order.opened == []   # the BUY signal never reached the allocator


def _flat_daily_df(n=300, last_close=None):
    ts = pd.date_range("2025-01-01", periods=n, freq="D")
    closes = [100.0] * n
    if last_close is not None:
        closes[-1] = last_close
    return pd.DataFrame({"ts": ts, "close": closes})


def test_nifty50_buy_blocked_when_not_trending_and_not_a_recent_loser():
    bus = EventBus()
    allocator, risk, order, shadow = _FakeAllocator(), _FakeRiskManager(True), _FakeOrderManager(), _FakeShadowBook()
    runner = StrategyRunner(bus, strategies_by_timeframe={"5m": [_FakeStrategy()]},
                            allowed_strategy_ids={"fake_strat"},
                            history_by_symbol_tf={("RELIANCE", "5m"): _history_df(),
                                                  ("RELIANCE", "1d"): _flat_daily_df()},
                            allocator=allocator, risk_manager=risk, order_manager=order, shadow_book=shadow,
                            history_bars=100, nifty50_symbols={"RELIANCE"})
    asyncio.run(bus.publish("candle.closed", _candle()))
    assert allocator.calls == [] and order.opened == []


def test_nifty50_buy_allowed_for_a_sharp_prior_day_loser_even_when_not_trending():
    bus = EventBus()
    allocator, risk, order, shadow = _FakeAllocator(), _FakeRiskManager(True), _FakeOrderManager(), _FakeShadowBook()
    runner = StrategyRunner(bus, strategies_by_timeframe={"5m": [_FakeStrategy()]},
                            allowed_strategy_ids={"fake_strat"},
                            history_by_symbol_tf={("RELIANCE", "5m"): _history_df(),
                                                  ("RELIANCE", "1d"): _flat_daily_df(last_close=94.0)},
                            allocator=allocator, risk_manager=risk, order_manager=order, shadow_book=shadow,
                            history_bars=100, nifty50_symbols={"RELIANCE"})
    asyncio.run(bus.publish("candle.closed", _candle()))
    assert len(allocator.calls) == 1 and len(order.opened) == 1


def test_nifty50_gate_does_not_affect_symbols_outside_nifty50():
    bus = EventBus()
    allocator, risk, order, shadow = _FakeAllocator(), _FakeRiskManager(True), _FakeOrderManager(), _FakeShadowBook()
    runner = StrategyRunner(bus, strategies_by_timeframe={"5m": [_FakeStrategy()]},
                            allowed_strategy_ids={"fake_strat"},
                            history_by_symbol_tf={("RELIANCE", "5m"): _history_df(),
                                                  ("RELIANCE", "1d"): _flat_daily_df()},
                            allocator=allocator, risk_manager=risk, order_manager=order, shadow_book=shadow,
                            history_bars=100, nifty50_symbols={"SOME_OTHER_SYMBOL"})
    asyncio.run(bus.publish("candle.closed", _candle()))
    assert len(allocator.calls) == 1 and len(order.opened) == 1


def test_rejected_by_risk_manager_never_reaches_order_manager():
    bus, runner, allocator, risk, order, shadow = _runner(approve=False)
    asyncio.run(bus.publish("candle.closed", _candle()))
    assert len(risk.calls) == 1 and order.opened == []


def test_unpromoted_strategy_is_shadow_tracked_but_never_traded():
    bus, runner, allocator, risk, order, shadow = _runner(allowed=())   # fake_strat is RESEARCH-only here
    asyncio.run(bus.publish("candle.closed", _candle()))
    assert shadow.opened == ["fake_strat"]   # forward-test record still builds
    assert allocator.calls == [] and order.opened == []


def test_no_second_position_in_a_symbol_already_held():
    bus, runner, allocator, risk, order, shadow = _runner(holding={"RELIANCE"})
    asyncio.run(bus.publish("candle.closed", _candle()))
    assert order.opened == [] and shadow.opened == ["fake_strat"]


def test_not_enough_combined_history_skips_strategy_execution_entirely():
    bus = EventBus()
    allocator, risk, order, shadow = _FakeAllocator(), _FakeRiskManager(), _FakeOrderManager(), _FakeShadowBook()
    StrategyRunner(bus, strategies_by_timeframe={"5m": [_FakeStrategy()]}, allowed_strategy_ids={"fake_strat"},
                  history_by_symbol_tf={}, allocator=allocator, risk_manager=risk, order_manager=order,
                  shadow_book=shadow)
    asyncio.run(bus.publish("candle.closed", _candle()))   # only 1 bar total, well under MIN_BARS_TO_RUN
    assert allocator.calls == [] and order.opened == []


def test_ticks_go_to_both_the_order_manager_and_the_shadow_book():
    bus, runner, allocator, risk, order, shadow = _runner()
    asyncio.run(bus.publish("tick", Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 1), ltp=100.0)))
    assert order.ticks == 1 and order.times == 1 and shadow.ticks == 1


def test_a_new_trading_day_resets_the_risk_managers_daily_counters():
    bus, runner, allocator, risk, order, shadow = _runner()
    risk.state.kill_switch.trip("daily loss limit")
    risk.state.realized_pnl_today = -5000.0
    asyncio.run(bus.publish("session", SessionEvent(state=SessionState.OPEN, previous=SessionState.PRE_OPEN,
                                                   ts=datetime(2026, 9, 26, 9, 15), trading_date="2026-09-26")))
    assert risk.state.kill_switch.tripped is False and risk.state.realized_pnl_today == 0.0
    assert risk.state.trading_date == date(2026, 9, 26)
