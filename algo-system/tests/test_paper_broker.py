import asyncio
from datetime import datetime

import pytest

from backend.brokers.paper import PaperBroker
from backend.core.events import EventBus
from backend.core.models import OrderRequest, Side, Tick


def test_fills_at_last_price_with_zero_slippage_when_no_atr_known():
    broker = PaperBroker(EventBus(), starting_cash=1_000_000)
    broker.set_price("RELIANCE", 100.0)
    order_id = asyncio.run(broker.place_order(OrderRequest(symbol="RELIANCE", side=Side.BUY, qty=10)))
    assert broker.filled_orders[order_id]["fill_price"] == 100.0


def test_buy_slips_up_and_sell_slips_down_when_atr_is_known():
    broker = PaperBroker(EventBus(), starting_cash=1_000_000, atr_by_symbol={"RELIANCE": 2.0})
    broker.set_price("RELIANCE", 100.0)
    buy_id = asyncio.run(broker.place_order(OrderRequest(symbol="RELIANCE", side=Side.BUY, qty=10)))
    sell_id = asyncio.run(broker.place_order(OrderRequest(symbol="RELIANCE", side=Side.SELL, qty=10)))
    assert broker.filled_orders[buy_id]["fill_price"] > 100.0
    assert broker.filled_orders[sell_id]["fill_price"] < 100.0


def test_limit_order_fills_at_its_own_price_not_the_ltp():
    broker = PaperBroker(EventBus(), starting_cash=1_000_000)
    broker.set_price("RELIANCE", 100.0)
    order_id = asyncio.run(broker.place_order(
        OrderRequest(symbol="RELIANCE", side=Side.BUY, qty=10, order_type="LIMIT", price=97.5)))
    assert broker.filled_orders[order_id]["fill_price"] == 97.5


def test_raises_if_no_price_known_for_the_symbol_yet():
    broker = PaperBroker(EventBus(), starting_cash=1_000_000)
    with pytest.raises(RuntimeError, match="no known price"):
        asyncio.run(broker.place_order(OrderRequest(symbol="TCS", side=Side.BUY, qty=10)))


def test_connect_subscribes_to_ticks_and_updates_last_price():
    bus = EventBus()
    broker = PaperBroker(bus, starting_cash=1_000_000)
    asyncio.run(broker.connect())
    asyncio.run(bus.publish("tick", Tick(symbol="INFY", ts=datetime(2026, 9, 25, 10, 0), ltp=1500.0)))
    order_id = asyncio.run(broker.place_order(OrderRequest(symbol="INFY", side=Side.BUY, qty=5)))
    assert broker.filled_orders[order_id]["fill_price"] == 1500.0


def test_funds_reports_starting_cash():
    broker = PaperBroker(EventBus(), starting_cash=250_000)
    assert asyncio.run(broker.funds()) == {"cash": 250_000}


def test_modify_and_cancel_are_not_supported():
    broker = PaperBroker(EventBus(), starting_cash=1_000_000)
    with pytest.raises(NotImplementedError):
        asyncio.run(broker.modify_order("PAPER-1", price=100.0))
    with pytest.raises(NotImplementedError):
        asyncio.run(broker.cancel_order("PAPER-1"))
