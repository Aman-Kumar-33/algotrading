from datetime import date, datetime, timedelta

import pytest

from backend.core.clock import IST
from backend.core.models import Tick
from backend.data.candle_builder import CandleBuilder
from backend.data.market_calendar import MarketCalendar

MARKET = {"pre_open": "09:00", "open": "09:15", "intraday_square_off": "15:15", "close": "15:30"}
D = date(2026, 9, 25)


def at(hh, mm, ss=0):
    return datetime(D.year, D.month, D.day, hh, mm, ss, tzinfo=IST)


@pytest.fixture
def builder():
    return CandleBuilder(["1m", "5m", "15m", "1h", "1d"], MarketCalendar(MARKET, holidays={}))


def test_ticks_build_ohlc_and_close_on_next_bucket(builder):
    builder.on_tick(Tick("X", at(9, 15, 1), 100, cum_volume=1000))   # pre-open volume lands in 09:15 candle
    builder.on_tick(Tick("X", at(9, 15, 20), 102, cum_volume=1100))
    builder.on_tick(Tick("X", at(9, 15, 40), 99, cum_volume=1150))
    builder.on_tick(Tick("X", at(9, 15, 59), 101, cum_volume=1200))
    closed = builder.on_tick(Tick("X", at(9, 16, 0), 101.5, cum_volume=1210))
    assert [c.timeframe for c in closed] == ["1m"]
    c = closed[0]
    assert (c.open, c.high, c.low, c.close, c.volume) == (100, 102, 99, 101, 1200)
    assert c.start == at(9, 15) and c.end == at(9, 16) and c.closed


def test_bucket_alignment_to_session_open(builder):
    builder.on_tick(Tick("X", at(10, 17, 5), 100, last_qty=1))
    assert builder.forming("X", "5m").start == at(10, 15)
    assert builder.forming("X", "15m").start == at(10, 15)
    assert builder.forming("X", "1h").start == at(10, 15) and builder.forming("X", "1h").end == at(11, 15)
    assert builder.forming("X", "1d").start == at(9, 15) and builder.forming("X", "1d").end == at(15, 30)


def test_last_hourly_bar_is_short(builder):
    builder.on_tick(Tick("X", at(15, 20), 100, last_qty=1))
    c = builder.forming("X", "1h")
    assert c.start == at(15, 15) and c.end == at(15, 30)


def test_on_time_closes_candles_without_new_ticks(builder):
    builder.on_tick(Tick("X", at(9, 15, 10), 100, last_qty=5))
    assert builder.on_time(at(9, 15, 59)) == []
    closed = builder.on_time(at(9, 16, 0))
    assert [c.timeframe for c in closed] == ["1m"]
    closed = builder.on_time(at(9, 20, 0))
    assert [c.timeframe for c in closed] == ["5m"]


def test_no_candle_invented_for_silent_minutes(builder):
    builder.on_tick(Tick("X", at(9, 15, 10), 100, last_qty=1))
    builder.on_tick(Tick("X", at(9, 18, 10), 101, last_qty=1))   # nothing traded 09:16-09:17
    builder.on_time(at(9, 19))
    starts = [c.start for c in builder.today("X", "1m")]
    assert starts == [at(9, 15), at(9, 18)]


def test_out_of_session_and_late_ticks_ignored(builder):
    assert builder.on_tick(Tick("X", at(9, 10), 100, last_qty=1)) == []
    assert builder.on_tick(Tick("X", at(15, 31), 100, last_qty=1)) == []
    assert builder.stats["out_of_session"] == 2
    builder.on_tick(Tick("X", at(9, 16, 5), 100, last_qty=1))
    builder.on_tick(Tick("X", at(9, 17, 5), 101, last_qty=1))       # closes 09:16
    builder.on_tick(Tick("X", at(9, 16, 50), 150, last_qty=1))      # late tick for closed 09:16 candle
    assert builder.stats["late_ticks"] >= 1
    assert builder.today("X", "1m")[0].high == 100


def test_cumulative_volume_reset_does_not_go_negative(builder):
    builder.on_tick(Tick("X", at(9, 15, 1), 100, cum_volume=5000))
    builder.on_tick(Tick("X", at(9, 15, 2), 100, cum_volume=100))    # feed reset
    assert builder.forming("X", "1m").volume == 5000
    assert builder.stats["volume_resets"] == 1


def test_non_trading_day_produces_nothing():
    cal = MarketCalendar(MARKET, holidays={D: "test holiday"})
    b = CandleBuilder(["1m"], cal)
    b.on_tick(Tick("X", at(10, 0), 100, last_qty=1))
    assert b.forming("X", "1m") is None


def test_flush_closes_everything_and_reset_day_clears(builder):
    builder.on_tick(Tick("X", at(15, 29, 30), 100, last_qty=1))
    builder.on_tick(Tick("Y", at(15, 29, 30), 50, last_qty=1))
    closed = builder.flush()
    assert len(closed) == 10
    builder.reset_day()
    assert builder.today("X", "1m") == [] and builder.stats["ticks"] == 0
