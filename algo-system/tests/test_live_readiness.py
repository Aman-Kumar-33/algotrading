"""Live-trading plumbing: Angel One tick parsing and thread hand-off, real-broker fill waiting, the trade
journal, the stale-feed entry pause, and queued (next-session) signals in the strategy runner."""
import asyncio
import sqlite3
import threading
from datetime import datetime, timedelta

import pandas as pd
import pytest

from backend.brokers.angel import AngelOneAdapter, AngelOrderError
from backend.brokers.angel_feed import AngelTickFeed, parse_quote
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.models import Candle, Horizon, Mode, Side, Signal
from backend.execution.journal import TradeJournal
from backend.execution.order_manager import ClosedTrade, Position
from backend.risk.risk_manager import RiskLimits, RiskManager
from backend.storage.db import init_db


# ------------------------------------------------------------------ tick feed
def test_parse_quote_converts_paise_and_epoch_ms():
    ts_ms = int(datetime(2026, 10, 5, 10, 0, tzinfo=IST).timestamp() * 1000)
    tick = parse_quote({"token": "2885", "last_traded_price": 141050, "exchange_timestamp": ts_ms,
                        "volume_trade_for_the_day": 123456}, {"2885": "RELIANCE"})
    assert tick.symbol == "RELIANCE" and tick.ltp == 1410.50 and tick.cum_volume == 123456
    assert tick.ts == datetime(2026, 10, 5, 10, 0, tzinfo=IST)


def test_parse_quote_ignores_unknown_tokens_and_empty_prices():
    assert parse_quote({"token": "999", "last_traded_price": 100, "exchange_timestamp": 1}, {"2885": "X"}) is None
    assert parse_quote({"token": "2885", "last_traded_price": 0, "exchange_timestamp": 1}, {"2885": "X"}) is None


def test_feed_hands_ticks_from_its_thread_to_the_event_loop():
    received = []

    async def go():
        bus = EventBus()
        bus.subscribe("tick", lambda t: received.append((t, threading.current_thread().name)))
        feed = AngelTickFeed(bus, asyncio.get_running_loop(), "jwt", "key", "C1", "feed", {"2885": "RELIANCE"})
        ts_ms = int(datetime(2026, 10, 5, 10, 0, tzinfo=IST).timestamp() * 1000)
        t = threading.Thread(target=feed.on_message, args=({"token": "2885", "last_traded_price": 100000,
                                                           "exchange_timestamp": ts_ms},), name="ws-thread")
        t.start(); t.join()
        await asyncio.sleep(0.05)
        return feed

    feed = asyncio.run(go())
    assert len(received) == 1 and received[0][0].ltp == 1000.0
    assert received[0][1] != "ws-thread"          # handled on the loop thread, not the websocket thread
    assert feed.ticks == 1 and feed.last_tick_at is not None


# ------------------------------------------------------------------ Angel One fills
class _BookClient:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def orderBook(self):
        self.calls += 1
        rows = self.rows(self.calls) if callable(self.rows) else self.rows
        return {"status": True, "data": rows}


def _adapter(client):
    return AngelOneAdapter(EventBus(), api_key="k", client_code="C", pin="1", totp_secret="JBSWY3DPEHPK3PXP",
                           client=client)


def test_wait_for_fill_polls_until_complete():
    def rows(n):
        status = "open" if n < 3 else "complete"
        return [{"orderid": "A1", "status": status, "averageprice": "100.5", "filledshares": "10" if n >= 3 else "0"}]
    client = _BookClient(rows)
    price, qty = asyncio.run(_adapter(client).wait_for_fill("A1", timeout=5, poll=0.01))
    assert price == 100.5 and qty == 10 and client.calls == 3


def test_wait_for_fill_raises_on_rejection_with_the_brokers_reason():
    client = _BookClient([{"orderid": "A1", "status": "rejected", "text": "RMS: margin shortfall"}])
    with pytest.raises(AngelOrderError, match="margin shortfall"):
        asyncio.run(_adapter(client).wait_for_fill("A1", timeout=5, poll=0.01))


def test_wait_for_fill_times_out_instead_of_assuming_a_fill():
    client = _BookClient([{"orderid": "A1", "status": "open", "filledshares": "0"}])
    with pytest.raises(AngelOrderError, match="not filled"):
        asyncio.run(_adapter(client).wait_for_fill("A1", timeout=0.05, poll=0.01))


# ------------------------------------------------------------------ journal
def test_journal_writes_closed_trades_to_the_trades_table(tmp_path):
    conn = init_db(tmp_path / "algo.db")
    journal = TradeJournal(conn, tmp_path / "pos.json", Mode.PAPER)
    pos = Position(symbol="RELIANCE", side=Side.BUY, horizon=Horizon.INTRADAY, qty=10, entry_price=100.0,
                   stop_loss=95.0, target=None, strategy_id="orb", strategy_version="v1", regime="ranging",
                   opened_at=datetime(2026, 10, 5, 10, 0))
    journal.record_trade(ClosedTrade(pos, 104.0, "SIGNAL", datetime(2026, 10, 6, 10, 0), 40.0, 30.0, 10.0, 0.8))
    row = conn.execute("select mode, symbol, side, pnl_net, exit_reason from trades").fetchone()
    assert tuple(row) == ("PAPER", "RELIANCE", "BUY", 10.0, "SIGNAL")


# ------------------------------------------------------------------ stale feed
def test_stale_data_feed_pauses_entries_without_tripping_the_kill_switch():
    rm = RiskManager(RiskLimits(capital=1_000_000.0))
    sig = Signal(symbol="X", side=Side.BUY, horizon=Horizon.INTRADAY, stop_loss=97.0, strategy_id="s",
                 strategy_version="v1")
    rm.data_feed_ok = False
    d = rm.evaluate(sig, datetime(2026, 10, 5, 11, 0), 100.0)
    assert not d.approved and "feed" in d.reject_reason and not rm.state.kill_switch.tripped
    rm.data_feed_ok = True
    assert rm.evaluate(sig, datetime(2026, 10, 5, 11, 0), 100.0).approved


# ------------------------------------------------------------------ queued signals (e.g. daily candle after close)
def test_signals_produced_after_the_close_execute_at_the_next_session():
    from backend.ensemble.allocator import AllocatedSignal
    from backend.execution.strategy_runner import StrategyRunner
    from backend.strategies.base import Strategy

    class _DailyBuy(Strategy):
        strategy_id = "lt"
        horizon = Horizon.LONG_TERM

        def generate_signals(self, ctx):
            return [Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=50.0, strategy_id="",
                           strategy_version="", ts=ctx.df["ts"].iloc[-1])]

    class _Alloc:
        def decide(self, sigs):
            return [AllocatedSignal(sigs[0], 1.0)]

    class _Orders:
        def __init__(self):
            self.opened = []

        def has_position(self, s):
            return False

        async def open(self, sig, qty, now):
            self.opened.append(now)

        async def on_tick(self, t):
            pass

        async def on_time(self, n):
            pass

    class _Shadow:
        def open(self, *a, **k):
            pass

        def on_tick(self, t):
            pass

        def on_time(self, n):
            pass

    bus, orders = EventBus(), _Orders()
    rm = RiskManager(RiskLimits(capital=1_000_000.0, long_term_capital_pct=1.0))
    hist = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=100, freq="D"), "open": 100.0, "high": 101.0,
                         "low": 99.0, "close": 100.0, "volume": 1000})
    StrategyRunner(bus, {"1d": [_DailyBuy()]}, {"lt"}, {("X", "1d"): hist}, _Alloc(), rm, orders, _Shadow())
    day = datetime(2026, 10, 5, 0, 0)
    candle = Candle(symbol="X", timeframe="1d", start=day, end=day.replace(hour=15, minute=30), open=100, high=101,
                    low=99, close=100, volume=1000, closed=True)
    from backend.core.models import Tick
    asyncio.run(bus.publish("candle.closed", candle))
    assert orders.opened == []                                    # market closed - queued, not sent
    asyncio.run(bus.publish("tick", Tick(symbol="X", ts=datetime(2026, 10, 6, 9, 16), ltp=101.0)))
    assert orders.opened == []                                    # first 5 minutes are a no-entry window
    asyncio.run(bus.publish("tick", Tick(symbol="X", ts=datetime(2026, 10, 6, 9, 21), ltp=101.0)))
    assert orders.opened == [datetime(2026, 10, 6, 9, 21)]        # executed at the next session
