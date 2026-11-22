"""Delivery mode: no square-off (a position is held over the close and over nights until the MACD sell, as many days as it needs),
every trade charged delivery costs, cash never limits a buy, no limit on open positions, and the dashboard rows show what was
invested, what came back and the profit / loss %.

Run from second-system/:  python -m pytest tests -q
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_macd_system import PER_DAY, build_system, make_closes, session_starts  # noqa: E402

from backend.analytics import dashboard_data as dd  # noqa: E402
from backend.core.clock import IST  # noqa: E402
from backend.core.models import Horizon, Side, Signal  # noqa: E402
from backend.execution import cost_model as cm  # noqa: E402
from backend.execution.order_manager import Position  # noqa: E402
from backend.notify import telegram as tg  # noqa: E402
from backend.strategies.intraday.macd_only import MacdOnly  # noqa: E402


@pytest.fixture(autouse=True)
def _no_telegram(monkeypatch):
    monkeypatch.setattr(tg, "notify", lambda *_a, **_k: None)


def _system():
    n = 300
    closes = make_closes(n)
    starts = session_starts(n // PER_DAY + 1)[:n]
    bus, paper, om, runner, log = build_system(closes, starts, 100)
    om.carry_longs, om.square_off_time, om.max_carry_days, om.delivery_costs = True, None, None, True
    runner.square_off_time = None
    return paper, om, runner, log


def _long(sym, qty, px, opened):
    return Position(sym, Side.BUY, Horizon.INTRADAY, qty, px, px * 0.95, None, "macd_only", "v1", None, opened, product="CNC")


def _buy(sym, ts):
    return Signal(symbol=sym, side=Side.BUY, horizon=Horizon.INTRADAY, stop_loss=1.0, strategy_id=MacdOnly.strategy_id,
                  strategy_version="v1", ts=ts, timeframe="15m", entry=100.0, reason="x")


# ---------------------------------------------------------------------- costs
def test_a_same_day_trade_is_charged_delivery_costs():
    for delivery in (True, False):
        paper, om, _runner, _log = _system()
        om.delivery_costs = delivery
        paper.set_price("AAA", 100.0)
        day = datetime(2026, 11, 17, 10, 0, tzinfo=IST)
        om.open_positions.append(_long("AAA", 1000, 100.0, day))
        paper.set_price("AAA", 102.0)
        trade = asyncio.run(om.close_on_signal("AAA", Side.SELL, day + timedelta(hours=2)))[0]
        want = cm.round_trip_cost(100.0, trade.exit_price, 1000, Side.BUY, Horizon.LONG_TERM if delivery else Horizon.INTRADAY).total
        assert trade.costs == pytest.approx(want)
        if delivery:
            assert trade.costs > 200 + 23                                    # STT 0.1% on buy and on sell + the DP charge
            delivery_costs = trade.costs
        else:
            assert trade.costs < delivery_costs
    assert delivery_costs > trade.costs


# ---------------------------------------------------------------------- nothing is squared off
def test_no_position_is_sold_at_the_close_or_over_the_nights_and_no_timeout():
    paper, om, _runner, _log = _system()
    paper.set_price("AAA", 100.0)
    bought = datetime(2026, 11, 16, 10, 0, tzinfo=IST)                       # a Monday
    om.open_positions.append(_long("AAA", 10, 100.0, bought))
    for when in (bought.replace(hour=15, minute=0), bought.replace(hour=15, minute=29), bought + timedelta(days=1, hours=1),
                 bought + timedelta(days=3, hours=2), bought + timedelta(days=200, hours=1)):
        if when.weekday() >= 5:
            when += timedelta(days=2)
        assert asyncio.run(om.on_time(when)) == []
    assert len(om.open_positions) == 1 and not om.open_positions[0].carried


def test_a_day_limit_still_works_when_one_is_set():
    paper, om, _runner, _log = _system()
    om.max_carry_days = 3
    paper.set_price("AAA", 100.0)
    bought = datetime(2026, 11, 16, 10, 0, tzinfo=IST)
    om.open_positions.append(_long("AAA", 10, 100.0, bought))
    closed = asyncio.run(om.on_time(bought + timedelta(days=4)))
    assert [t.exit_reason for t in closed] == ["TIMEOUT"]


def test_a_buy_is_taken_late_in_the_day_and_a_zero_carry_limit_means_never():
    paper, om, runner, log = _system()
    from backend.execution.order_manager import OrderManager
    assert OrderManager(paper, om.risk_manager, max_carry_days=0).max_carry_days is None
    paper.set_price("LATE", 100.0)
    asyncio.run(runner._act("LATE", _buy("LATE", datetime(2026, 11, 17, 14, 30, tzinfo=IST)), datetime(2026, 11, 17, 15, 20, tzinfo=IST), 100.0))
    assert om.has_position("LATE") and om.open_positions[-1].product == "CNC"


# ---------------------------------------------------------------------- no cash limit, no position limit
def test_cash_never_limits_a_buy_and_there_is_no_limit_on_open_positions():
    paper, om, runner, log = _system()
    runner.capital, runner.unlimited_cash, runner.max_open_positions = 1_000_000, True, 0
    now = datetime(2026, 11, 17, 11, 0, tzinfo=IST)
    for i in range(60):                                                       # 60 buys of 5-25% each: far more than 100% of the capital
        sym = f"S{i:02d}"
        paper.set_price(sym, 400.0)
        asyncio.run(runner._act(sym, _buy(sym, now), now, 400.0))
    assert len(om.open_positions) == 60 and om.invested() > 2 * runner.capital
    assert not any("free cash" in (why or "") or "max open" in (why or "") for *_x, why in log)


def test_a_very_expensive_stock_is_still_bought_with_one_share_when_cash_is_unlimited():
    paper, om, runner, log = _system()
    runner.capital, runner.unlimited_cash = 1_000_000, True
    now = datetime(2026, 11, 17, 11, 0, tzinfo=IST)
    paper.set_price("MRF", 300_000.0)
    asyncio.run(runner._act("MRF", _buy("MRF", now), now, 300_000.0))
    assert om.has_position("MRF") and om.open_positions[-1].qty == 1
    runner.unlimited_cash = False                                             # with a real cash limit it is still skipped
    paper.set_price("MRF2", 300_000.0)
    asyncio.run(runner._act("MRF2", _buy("MRF2", now), now, 300_000.0))
    assert not om.has_position("MRF2")


# ---------------------------------------------------------------------- the 5 minute tolerance
def test_the_5m_tolerance_is_0_04_scaled_by_the_atr():
    _paper, _om, runner, _log = _system()
    runner.tolerance, runner.tolerance_atr = 0.04, 0.04
    assert runner._tolerance_for(0.3) == 0.04                                 # a cheap stock: the floor
    assert runner._tolerance_for(25.0) == pytest.approx(1.0)                  # MARUTI-like: 0.04 x ATR
    assert runner._tolerance_for(None) == 0.04


# ---------------------------------------------------------------------- the dashboard rows
def test_a_finished_trade_shows_what_was_invested_what_came_back_and_the_percentage():
    t = dd.with_returns({"entry_price": 200.0, "exit_price": 210.0, "qty": 50, "pnl_gross": 500.0, "pnl_net": 400.0,
                         "entry_ts": "2026-11-16T10:05:00+05:30", "exit_ts": "2026-11-18T13:20:00+05:30"})
    assert t["invested"] == 10_000 and t["proceeds"] == 10_500
    assert t["return_pct"] == 4.0 and t["gross_return_pct"] == 5.0 and t["held_days"] == 2
    loss = dd.with_returns({"entry_price": 100.0, "exit_price": 99.0, "qty": 10, "pnl_gross": -10.0, "pnl_net": -35.0,
                            "entry_ts": "2026-11-17T09:20:00+05:30", "exit_ts": "2026-11-17T09:50:00+05:30"})
    assert loss["return_pct"] == -3.5 and loss["held_days"] == 0
    assert dd.with_returns({"entry_price": 0, "qty": 0})["return_pct"] is None


def test_open_positions_show_when_they_were_bought_the_quantity_and_the_standing(tmp_path):
    import json
    import sqlite3
    from backend.core.config import load_settings
    cfg = tmp_path / "s.yaml"
    cfg.write_text(f"extends: {(Path(__file__).resolve().parents[1] / 'config' / 'settings.yaml').as_posix()}\n"
                   f"paths:\n  live_data: {(tmp_path / 'd').as_posix()}\n  logs: {(tmp_path / 'l').as_posix()}\n", encoding="utf-8")
    s = load_settings(cfg)
    (s.paths.live_data / "state").mkdir(parents=True)
    opened = (datetime.now(IST) - timedelta(days=2)).replace(microsecond=0).isoformat()
    (s.paths.live_data / "state" / "open_positions_paper.json").write_text(json.dumps([{
        "symbol": "AAA", "side": "BUY", "horizon": "INTRADAY", "qty": 40, "entry_price": 50.0, "stop_loss": 47.5, "target": None,
        "strategy_id": "macd_only", "strategy_version": "v1", "regime": None, "opened_at": opened, "product": "CNC",
        "carried": False, "initial_risk": 2.5}]), encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("create table candles (symbol text, ts_start text, close real)")
    conn.execute("insert into candles values ('AAA', '2026-11-17T10:00:00', 55.0)")
    p = dd.positions_with_pnl(s, conn, "paper")[0]
    assert p["qty"] == 40 and p["opened_at"] == opened and p["invested"] == 2000.0
    assert p["unrealized_pnl"] == 200.0 and p["unrealized_pct"] == 10.0 and p["held_days"] == 2
