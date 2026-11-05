from datetime import datetime, timedelta

import pytest

from backend.core.models import Horizon, Side, Signal, Tick
from backend.ensemble.performance_tracker import PerformanceTracker
from backend.ensemble.shadow_book import ShadowBook
from backend.risk.risk_manager import RiskLimits, RiskManager


def _sig(side=Side.BUY, stop=95.0, targets=(110.0,), horizon=Horizon.INTRADAY, sid="orb", symbol="RELIANCE"):
    return Signal(symbol=symbol, side=side, horizon=horizon, stop_loss=stop, strategy_id=sid,
                 strategy_version="v1", targets=list(targets), regime="trending_up")


def _book(**kw):
    tracker = PerformanceTracker(min_trades_for_weighting=1)
    rm = RiskManager(RiskLimits(capital=1_000_000.0))
    return ShadowBook(tracker, rm, **kw), tracker


def _tick(ltp, minute=0, day=25, symbol="RELIANCE"):
    return Tick(symbol=symbol, ts=datetime(2026, 9, day, 10, minute), ltp=ltp)


def test_fills_on_the_next_tick_and_scores_a_target_hit_in_net_r():
    book, tracker = _book()
    book.open(_sig(stop=95.0, targets=(110.0,)), datetime(2026, 9, 25, 10, 0))
    book.on_tick(_tick(100.0, 1))    # fill
    book.on_tick(_tick(110.0, 2))    # target
    rs = list(tracker._history[("orb", "trending_up")])
    assert len(rs) == 1 and 1.5 < rs[0] < 2.0   # gross +2R, minus real costs


def test_stop_hit_scores_about_minus_one_r_net():
    book, tracker = _book()
    book.open(_sig(stop=95.0), datetime(2026, 9, 25, 10, 0))
    book.on_tick(_tick(100.0, 1))
    book.on_tick(_tick(95.0, 2))
    assert list(tracker._history[("orb", "trending_up")])[0] < -1.0   # -1R plus costs


def test_never_filled_or_already_breached_signals_teach_nothing():
    book, tracker = _book()
    book.open(_sig(stop=101.0), datetime(2026, 9, 25, 10, 0))
    book.on_tick(_tick(100.0, 1))   # stop above the fill for a long - drop it
    assert book.positions == {} and tracker.stats() == {}


def test_delivery_shorts_are_not_tracked():
    book, _ = _book()
    book.open(_sig(side=Side.SELL, stop=110.0, horizon=Horizon.LONG_TERM), datetime(2026, 9, 25, 10, 0))
    assert book.positions == {}


def test_one_shadow_position_per_strategy_and_symbol():
    book, _ = _book()
    book.open(_sig(), datetime(2026, 9, 25, 10, 0))
    book.open(_sig(), datetime(2026, 9, 25, 10, 5))
    book.open(_sig(sid="supertrend_adx"), datetime(2026, 9, 25, 10, 5))
    assert len(book.positions) == 2


def test_intraday_short_shadow_squares_off_at_the_cutoff():
    book, tracker = _book(square_off_time=datetime(2026, 1, 1, 15, 10).time())
    book.open(_sig(side=Side.SELL, stop=110.0, targets=()), datetime(2026, 9, 25, 10, 0))
    book.on_tick(_tick(100.0, 1))
    book.on_tick(_tick(98.0, 30))
    book.on_time(datetime(2026, 9, 25, 15, 10))
    assert book.positions == {} and len(tracker._history[("orb", "trending_up")]) == 1


def test_intraday_long_shadow_is_carried_like_the_real_position():
    book, tracker = _book(max_carry_days=3)
    book.open(_sig(stop=90.0, targets=()), datetime(2026, 9, 21, 10, 0))
    book.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 21, 10, 1), ltp=100.0))
    book.on_time(datetime(2026, 9, 21, 15, 10))
    assert len(book.positions) == 1                                   # carried, not squared off
    book.on_tick(Tick(symbol="RELIANCE", ts=datetime(2026, 9, 22, 9, 20), ltp=89.0))   # next-day stop
    assert book.positions == {} and len(tracker._history[("orb", "trending_up")]) == 1


def test_long_term_shadow_times_out():
    book, tracker = _book(max_holding_days=10)
    opened = datetime(2026, 9, 1, 10, 0)
    book.open(_sig(stop=80.0, targets=(), horizon=Horizon.LONG_TERM, sid="quality_momentum_rank"), opened)
    book.on_tick(Tick(symbol="RELIANCE", ts=opened + timedelta(minutes=1), ltp=100.0))
    book.on_time(opened + timedelta(days=10))
    assert len(book.positions) == 1
    book.on_time(opened + timedelta(days=11))
    assert book.positions == {} and len(tracker._history[("quality_momentum_rank", "trending_up")]) == 1


def test_intraday_pending_fill_expires_if_the_next_tick_is_a_new_day():
    book, tracker = _book()
    book.open(_sig(), datetime(2026, 9, 25, 15, 9))
    book.on_tick(_tick(100.0, 0, day=26))
    assert book.positions == {} and tracker.stats() == {}
