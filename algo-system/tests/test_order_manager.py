import asyncio
from datetime import datetime, timedelta

import pytest

from backend.brokers.paper import PaperBroker
from backend.core.events import EventBus
from backend.core.models import Horizon, Mode, Side, Signal, Tick
from backend.execution import cost_model as cm
from backend.execution.order_manager import OrderManager
from backend.risk.risk_manager import RiskLimits, RiskManager


def _signal(side=Side.BUY, stop_loss=95.0, targets=(110.0,), horizon=Horizon.INTRADAY, regime="trending_up"):
    return Signal(symbol="RELIANCE", side=side, horizon=horizon, stop_loss=stop_loss,
                 strategy_id="orb", strategy_version="v1", targets=list(targets), regime=regime)


def _manager(cash=1_000_000.0, **kw):
    bus = EventBus()
    broker = PaperBroker(bus, starting_cash=cash)   # no atr_by_symbol -> zero slippage, exact fills
    risk = RiskManager(RiskLimits(capital=cash))
    return OrderManager(broker, risk, mode=Mode.PAPER, **kw), broker, risk


def test_open_fills_at_current_price_and_registers_the_position_and_its_notional():
    om, broker, risk = _manager()
    broker.set_price("RELIANCE", 100.0)
    position = asyncio.run(om.open(_signal(), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    assert position.entry_price == 100.0 and position.qty == 50
    assert om.open_positions == [position] and om.has_position("RELIANCE")
    assert risk.state.open_positions == 1 and risk.state.open_notional["INTRADAY"] == pytest.approx(5_000)


def test_stop_hit_closes_the_position_as_a_loss_and_releases_exposure():
    om, broker, risk = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    broker.set_price("RELIANCE", 95.0)
    closed = asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 5), ltp=95.0)))
    assert len(closed) == 1
    trade = closed[0]
    assert trade.exit_reason == "STOP" and trade.exit_price == 95.0
    assert trade.pnl_gross == pytest.approx((95.0 - 100.0) * 50)
    assert om.open_positions == [] and risk.state.open_positions == 0
    assert risk.state.open_notional["INTRADAY"] == 0.0


def test_stop_trails_to_breakeven_at_2r_and_locks_in_profit_beyond_3r():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0, targets=(200.0,)), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    position = om.open_positions[0]

    broker.set_price("RELIANCE", 105.0)
    asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 1), ltp=105.0)))  # +1R
    assert position.stop_loss == pytest.approx(95.0)    # too early - not yet at the breakeven trigger

    broker.set_price("RELIANCE", 110.0)
    asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 2), ltp=110.0)))  # +2R
    assert position.stop_loss == pytest.approx(100.0)   # breakeven, not still 95

    broker.set_price("RELIANCE", 125.0)
    asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 3), ltp=125.0)))  # +5R
    assert position.stop_loss == pytest.approx(115.0)   # trailing 2R behind price

    broker.set_price("RELIANCE", 120.0)
    asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 4), ltp=120.0)))  # pulls back
    assert position.stop_loss == pytest.approx(115.0)   # never loosens

    broker.set_price("RELIANCE", 115.0)
    closed = asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 5), ltp=115.0)))
    assert closed and closed[0].exit_reason == "STOP" and closed[0].pnl_gross == pytest.approx(750.0)   # locked-in gain, not a loss


def test_target_hit_closes_the_position_as_a_win():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(targets=(110.0,)), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    broker.set_price("RELIANCE", 110.0)
    closed = asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 5), ltp=110.0)))
    assert closed[0].exit_reason == "TARGET" and closed[0].pnl_gross == pytest.approx((110.0 - 100.0) * 50)


def test_open_flattens_immediately_when_the_fill_already_breached_the_stop():
    om, broker, risk = _manager()
    broker.set_price("RELIANCE", 94.0)   # the fill lands AT/PAST the stop (95.0) - a volatile gap
    position = asyncio.run(om.open(_signal(stop_loss=95.0), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    assert position is None
    assert om.open_positions == [] and risk.state.open_positions == 0
    assert len(om.closed_trades) == 1 and om.closed_trades[0].exit_reason == "INVALID_STOP_AT_FILL"


def test_tick_for_a_different_symbol_does_not_touch_the_position():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    closed = asyncio.run(om.on_tick(Tick(symbol="TCS", ts=datetime(2026, 9, 25, 10, 5), ltp=1.0)))
    assert closed == [] and len(om.open_positions) == 1


def test_short_position_stop_and_target_directions_are_inverted():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(side=Side.SELL, stop_loss=105.0, targets=(90.0,)), qty=20,
                        now=datetime(2026, 9, 25, 10, 0)))
    broker.set_price("RELIANCE", 105.0)
    closed = asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 5), ltp=105.0)))
    assert closed[0].exit_reason == "STOP"
    assert closed[0].pnl_gross == pytest.approx((100.0 - 105.0) * 20)


def test_costs_and_net_pnl_match_the_real_cost_model():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(targets=(110.0,)), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    broker.set_price("RELIANCE", 110.0)
    trade = asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 5), ltp=110.0)))[0]
    expected_costs = cm.round_trip_cost(100.0, 110.0, 50, Side.BUY, Horizon.INTRADAY).total
    assert trade.costs == pytest.approx(expected_costs)
    assert trade.pnl_net == pytest.approx(trade.pnl_gross - expected_costs)
    assert trade.r_multiple == pytest.approx((trade.pnl_gross / 50) / 5.0)   # risk was 100-95=5/share


def test_square_off_at_1510_closes_intraday_shorts_only():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    broker.set_price("TCS", 200.0)
    asyncio.run(om.open(_signal(side=Side.SELL, stop_loss=105.0, targets=(90.0,), horizon=Horizon.INTRADAY),
                        qty=10, now=datetime(2026, 9, 25, 10, 0)))
    long_term_signal = Signal(symbol="TCS", side=Side.BUY, horizon=Horizon.LONG_TERM, stop_loss=180.0,
                              strategy_id="trend_ema_cross", strategy_version="v1")
    asyncio.run(om.open(long_term_signal, qty=5, now=datetime(2026, 9, 25, 10, 0)))

    before = asyncio.run(om.on_time(datetime(2026, 9, 25, 15, 5)))
    assert before == [] and len(om.open_positions) == 2   # too early

    closed = asyncio.run(om.on_time(datetime(2026, 9, 25, 15, 10)))   # ahead of Angel One's 15:15 RMS square-off
    assert len(closed) == 1 and closed[0].exit_reason == "SQUARE_OFF" and closed[0].position.symbol == "RELIANCE"
    assert len(om.open_positions) == 1 and om.open_positions[0].symbol == "TCS"


def test_long_term_position_times_out_after_max_holding_days():
    om, broker, _ = _manager(max_holding_days=30)
    broker.set_price("TCS", 200.0)
    opened = datetime(2026, 1, 5, 10, 0)
    asyncio.run(om.open(Signal(symbol="TCS", side=Side.BUY, horizon=Horizon.LONG_TERM, stop_loss=150.0,
                               strategy_id="quality_momentum_rank", strategy_version="v1"), qty=5, now=opened))
    assert asyncio.run(om.on_time(opened + timedelta(days=30))) == []
    closed = asyncio.run(om.on_time(opened + timedelta(days=31)))
    assert len(closed) == 1 and closed[0].exit_reason == "TIMEOUT"


def test_closing_a_trade_feeds_the_risk_managers_daily_loss_counter():
    om, broker, risk = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    broker.set_price("RELIANCE", 95.0)
    asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, 5), ltp=95.0)))
    assert risk.state.realized_pnl_today < 0 and risk.state.consecutive_losses == 1


# ------------------------------------------------------------------ carry-over rule
from backend.core.models import Mode as _Mode   # noqa: E402
from backend.execution.journal import TradeJournal   # noqa: E402


def test_intraday_long_is_bought_as_cnc_and_carried_past_square_off():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    pos = asyncio.run(om.open(_signal(stop_loss=95.0, targets=(110.0,)), qty=10, now=datetime(2026, 9, 25, 10, 0)))
    assert pos.product == "CNC"
    assert asyncio.run(om.on_time(datetime(2026, 9, 25, 15, 10))) == []
    assert om.open_positions[0].carried


def test_carried_long_exits_next_day_on_its_original_stop_with_delivery_costs():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0, targets=(110.0,)), qty=50, now=datetime(2026, 9, 24, 10, 0)))
    asyncio.run(om.on_time(datetime(2026, 9, 24, 15, 10)))
    broker.set_price("RELIANCE", 94.0)   # gapped below the stop at the next day's open
    trade = asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 9, 15), ltp=94.0)))[0]
    assert trade.exit_reason == "STOP" and trade.exit_price == 94.0
    delivery = cm.round_trip_cost(100.0, 94.0, 50, Side.BUY, Horizon.LONG_TERM).total
    assert trade.costs == pytest.approx(delivery)   # held overnight -> delivery STT + DP


def test_same_day_cnc_round_trip_is_charged_intraday_costs():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0, targets=(110.0,)), qty=50, now=datetime(2026, 9, 25, 10, 0)))
    broker.set_price("RELIANCE", 110.0)
    trade = asyncio.run(om.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 11, 0), ltp=110.0)))[0]
    assert trade.costs == pytest.approx(cm.round_trip_cost(100.0, 110.0, 50, Side.BUY, Horizon.INTRADAY).total)


def test_carried_long_times_out_after_max_carry_days():
    om, broker, _ = _manager(max_carry_days=3)
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=80.0, targets=()), qty=10, now=datetime(2026, 9, 21, 10, 0)))
    assert asyncio.run(om.on_time(datetime(2026, 9, 24, 10, 0))) == []          # day 3 - still held
    closed = asyncio.run(om.on_time(datetime(2026, 9, 25, 10, 0)))               # day 4
    assert len(closed) == 1 and closed[0].exit_reason == "TIMEOUT"


def test_no_orders_outside_market_hours():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(side=Side.SELL, stop_loss=105.0, targets=()), qty=10, now=datetime(2026, 9, 25, 10, 0)))
    assert asyncio.run(om.on_time(datetime(2026, 9, 25, 16, 0))) == []   # after the close: nothing placed


def test_opposite_signal_closes_the_position():
    om, broker, _ = _manager()
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=90.0, targets=()), qty=10, now=datetime(2026, 9, 25, 10, 0)))
    closed = asyncio.run(om.close_on_signal("RELIANCE", Side.SELL, datetime(2026, 9, 25, 11, 0)))
    assert len(closed) == 1 and closed[0].exit_reason == "SIGNAL" and om.open_positions == []
    assert asyncio.run(om.close_on_signal("RELIANCE", Side.BUY, datetime(2026, 9, 25, 11, 5))) == []


class _FlakyBroker:
    """Fills entries; the first exit attempt fails (e.g. a broker rejection)."""
    def __init__(self, inner):
        self.inner, self.exit_attempts = inner, 0

    async def place_order(self, order):
        if order.side == Side.SELL:
            self.exit_attempts += 1
            if self.exit_attempts == 1:
                raise RuntimeError("RMS rejection")
        return await self.inner.place_order(order)

    async def wait_for_fill(self, order_id, timeout=30.0):
        return await self.inner.wait_for_fill(order_id, timeout)


def test_failed_exit_keeps_the_position_and_retries_later():
    _, inner, risk = _manager()
    om = OrderManager(_FlakyBroker(inner), risk, exit_retry_seconds=10)
    inner.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0), qty=10, now=datetime(2026, 9, 25, 10, 0)))
    inner.set_price("RELIANCE", 94.0)

    def tick(m, s=0):
        return Tick(symbol="RELIANCE", ts=datetime(2026, 9, 25, 10, m, s), ltp=94.0)

    assert asyncio.run(om.on_tick(tick(5))) == [] and len(om.open_positions) == 1   # failed - kept
    assert asyncio.run(om.on_tick(tick(5, 5))) == []                                 # within retry wait
    assert len(asyncio.run(om.on_tick(tick(6)))) == 1 and om.open_positions == []    # retried and closed


def test_failed_entry_opens_nothing():
    class _Rejecting:
        async def place_order(self, order):
            raise RuntimeError("insufficient funds")
    _, _, risk = _manager()
    om = OrderManager(_Rejecting(), risk)
    assert asyncio.run(om.open(_signal(), qty=10, now=datetime(2026, 9, 25, 10, 0))) is None
    assert om.open_positions == [] and risk.state.open_positions == 0


def test_positions_survive_a_restart_via_the_journal(tmp_path):
    om, broker, _ = _manager()
    om.journal = TradeJournal(None, tmp_path / "open_positions.json", _Mode.PAPER)
    broker.set_price("RELIANCE", 100.0)
    asyncio.run(om.open(_signal(stop_loss=95.0), qty=10, now=datetime(2026, 9, 25, 10, 0)))
    asyncio.run(om.on_time(datetime(2026, 9, 25, 15, 10)))
    om2, _, risk2 = _manager()
    om2.restore(TradeJournal(None, tmp_path / "open_positions.json", _Mode.PAPER).load_positions())
    p = om2.open_positions[0]
    assert p.symbol == "RELIANCE" and p.carried and p.product == "CNC" and p.stop_loss == 95.0
    assert risk2.state.open_positions == 1


def test_restore_backfills_initial_risk_for_positions_saved_before_trailing_stops_existed():
    """A position persisted by an older build has no `initial_risk` in its JSON (defaults to 0.0), which
    would permanently exempt it from trailing/breakeven - restore() must backfill it from the stop
    that's actually on record, not leave it stuck at 0."""
    om, broker, risk = _manager()
    legacy_dict = {"symbol": "RELIANCE", "side": Side.BUY, "horizon": Horizon.INTRADAY, "qty": 10,
                  "entry_price": 100.0, "stop_loss": 95.0, "target": None, "strategy_id": "orb",
                  "strategy_version": "v1", "regime": None, "opened_at": datetime(2026, 9, 25, 10, 0),
                  "product": "CNC", "carried": True}   # no initial_risk key, like a pre-fix save file
    om.restore([legacy_dict])
    assert om.open_positions[0].initial_risk == pytest.approx(5.0)
