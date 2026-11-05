import asyncio
from datetime import date, datetime

import yaml

from backend.core.clock import IST, ReplayClock
from backend.core.events import EventBus
from backend.core.models import SessionState
from backend.data.market_calendar import MarketCalendar, load_holidays_file, refresh_holidays_file
from backend.data.session import SessionManager
from backend.data.universe import gap_scan, yf_symbol
from backend.storage.parquet_store import file_stem, yf_symbol_from_stem

MARKET = {"pre_open": "09:00", "open": "09:15", "intraday_square_off": "15:15", "close": "15:30"}


def test_real_holiday_file_loads(settings):
    cal = MarketCalendar.from_settings(settings)
    assert cal.is_holiday(date(2026, 10, 2))                 # Gandhi Jayanti
    assert not cal.is_trading_day(date(2026, 10, 2))
    assert not cal.is_trading_day(date(2026, 9, 26))         # Saturday
    assert cal.is_trading_day(date(2026, 9, 25))
    assert cal.next_trading_day(date(2026, 10, 1)) == date(2026, 10, 5)
    assert cal.previous_trading_day(date(2026, 10, 5)) == date(2026, 10, 1)


def test_special_session_on_weekend():
    cal = MarketCalendar(MARKET, holidays={}, special_sessions={
        date(2026, 11, 8): (datetime.strptime("18:00", "%H:%M").time(), datetime.strptime("19:00", "%H:%M").time(), "Muhurat")})
    st = cal.session_times(date(2026, 11, 8))
    assert st.special and st.open.hour == 18 and st.close.hour == 19


def test_refresh_holidays_file_merges_years(tmp_path):
    path = tmp_path / "h.yaml"
    path.write_text(yaml.safe_dump({"holidays": {2025: [{"date": "2025-12-25", "description": "Christmas"}]},
                                    "special_sessions": []}))
    n = refresh_holidays_file(path, [{"date": "2026-01-26", "description": "Republic Day"}])
    holidays, special = load_holidays_file(path)
    assert n == 1 and date(2025, 12, 25) in holidays and date(2026, 1, 26) in holidays and special == {}


def test_session_state_machine_transitions():
    cal = MarketCalendar(MARKET, holidays={})
    d = date(2026, 9, 25)
    clock = ReplayClock(datetime(2026, 9, 25, 8, 0, tzinfo=IST))
    bus = EventBus()
    seen = []
    bus.subscribe("session", lambda ev: seen.append(ev.state))
    sm = SessionManager(cal, clock, bus, eod_freeze_delay_minutes=5)

    async def walk():
        for hh, mm in [(8, 0), (9, 0), (9, 15), (12, 0), (15, 15), (15, 30), (15, 35), (20, 0)]:
            clock.set(datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST))
            await sm.step()

    asyncio.run(walk())
    assert seen == [SessionState.CLOSED, SessionState.PRE_OPEN, SessionState.OPEN, SessionState.SQUARE_OFF,
                    SessionState.POST_CLOSE, SessionState.EOD_FROZEN]


def test_symbol_name_mapping():
    assert yf_symbol("RELIANCE") == "RELIANCE.NS" and yf_symbol("^NSEI") == "^NSEI"
    assert file_stem("^NSEI") == "IDX_NSEI" and file_stem("M&M.NS") == "M&M"
    assert yf_symbol_from_stem("IDX_NSEI") == "^NSEI" and yf_symbol_from_stem("TCS") == "TCS.NS"


def test_gap_scan():
    df = gap_scan({"A": 100, "B": 100, "C": 100}, {"A": 103, "B": 100.5, "C": 97.5}, min_gap_pct=1.0)
    assert df["symbol"].tolist() == ["A", "C"] and df["gap_pct"].tolist() == [3.0, -2.5]
