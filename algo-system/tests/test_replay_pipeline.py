"""End-to-end Phase 1 test: a synthetic trading day replayed through session manager + candle builder +
storage must reproduce offline-resampled candles exactly, and freeze the day at the end."""
import asyncio
from datetime import timedelta

import pandas as pd
import pytest

from backend.brokers.replay import ReplayAdapter, bars_to_ticks, replay_start_time
from backend.core import events
from backend.core.clock import ReplayClock
from backend.core.events import EventBus
from backend.core.models import SessionState
from backend.data.candle_builder import CandleBuilder
from backend.data.market_calendar import MarketCalendar
from backend.data.market_data import MarketDataService
from backend.data.resample import resample_bars
from backend.data.session import SessionManager
from backend.storage import parquet_store
from backend.storage.db import init_db
from tests.conftest import TRADING_DAY, make_1m_day

TFS = ["1m", "5m", "15m", "1h", "1d"]


def test_bars_to_ticks_reproduces_1m_bars(settings):
    bars = make_1m_day(n=30)
    cal = MarketCalendar(settings.section("market"), holidays={})
    b = CandleBuilder(["1m"], cal)
    for t in bars_to_ticks("X", bars):
        b.on_tick(t)
    b.flush()
    built = pd.DataFrame([c.to_dict() for c in b.today("X", "1m")])
    for col in ("open", "high", "low", "close", "volume"):
        assert built[col].tolist() == pytest.approx(bars[col].tolist())


def run_replay(settings, symbols_bars: dict[str, pd.DataFrame]):
    for sym, bars in symbols_bars.items():
        parquet_store.write_atomic(bars, settings.paths.clean / "1m" / f"{sym}.parquet")
    cal = MarketCalendar.from_settings(settings)
    bus = EventBus()
    clock = ReplayClock(replay_start_time(TRADING_DAY))
    conn = init_db(settings.paths.db_file)
    mds = MarketDataService(bus, cal, conn, TFS, settings.paths.live_data / "replay", source="replay")
    session = SessionManager(cal, clock, bus, 5)
    states: list[SessionState] = []
    closed_counts: dict[str, int] = {}
    bus.subscribe(events.SESSION, lambda ev: states.append(ev.state))
    bus.subscribe(events.CANDLE_CLOSED,
                  lambda c: closed_counts.__setitem__(c.timeframe, closed_counts.get(c.timeframe, 0) + 1))
    adapter = ReplayAdapter(settings, bus, clock, TRADING_DAY)

    async def go():
        await adapter.subscribe(list(symbols_bars))
        await adapter.connect()
        await session.step()
        st = cal.session_times(TRADING_DAY)
        await adapter.run(on_time=[session.step, mds.on_clock], finish_at=st.close + timedelta(minutes=6))

    asyncio.run(go())
    return mds, conn, states, closed_counts


def test_replay_day_parity_and_eod_freeze(settings):
    bars = {"AAA": make_1m_day(seed=11), "BBB": make_1m_day(seed=12, start_price=250)}
    mds, conn, states, counts = run_replay(settings, bars)

    # candles closed per timeframe for 2 symbols
    assert counts == {"1m": 750, "5m": 150, "15m": 50, "1h": 14, "1d": 2}

    # parity: live builder == offline resampling, for every symbol and timeframe
    for sym, b in bars.items():
        for tf in TFS:
            expected = resample_bars(b, tf)
            built = pd.DataFrame([c.to_dict() for c in mds.builder.today(sym, tf)])
            assert len(built) == len(expected), (sym, tf)
            assert list(built["start"]) == list(expected["ts"]), (sym, tf)
            for col in ("open", "high", "low", "close", "volume"):
                assert built[col].tolist() == pytest.approx(expected[col].tolist()), (sym, tf, col)

    # session went through the day and froze
    assert states[0] == SessionState.CLOSED
    assert SessionState.OPEN in states and SessionState.SQUARE_OFF in states
    assert states[-1] == SessionState.EOD_FROZEN and mds.frozen

    # snapshot + database
    day_dir = settings.paths.live_data / "replay" / TRADING_DAY.isoformat()
    assert (day_dir / "FROZEN.json").exists()
    snap = pd.read_parquet(day_dir / "candles_5m.parquet")
    assert len(snap) == 150
    assert len(list((day_dir / "ticks").glob("*.parquet"))) == 1
    n = conn.execute("SELECT COUNT(*) FROM candles WHERE source='replay' AND timeframe='1m'").fetchone()[0]
    assert n == 750
    events_logged = [r[0] for r in conn.execute("SELECT event FROM session_log ORDER BY id")]
    assert events_logged[-1] == "EOD_FROZEN"


def test_replay_history_never_leaks_future(settings):
    days = pd.bdate_range(end=TRADING_DAY, periods=5, tz="Asia/Kolkata")
    daily = pd.DataFrame({"ts": days, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1})
    parquet_store.write_atomic(daily, settings.paths.clean / "1d" / "AAA.parquet")
    adapter = ReplayAdapter(settings, EventBus(), ReplayClock(replay_start_time(TRADING_DAY)), TRADING_DAY)
    hist = asyncio.run(adapter.get_historical("AAA", "1d", days[0].date(), TRADING_DAY))
    assert hist["ts"].dt.date.max() < TRADING_DAY
