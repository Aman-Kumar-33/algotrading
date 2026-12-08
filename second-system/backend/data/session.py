"""Market session state machine.

CLOSED -> PRE_OPEN (09:00) -> OPEN (09:15) -> SQUARE_OFF (15:15) -> POST_CLOSE (15:30) -> EOD_FROZEN (15:35)

Every transition is published on the event bus (topic SESSION). Other components react to it:
the candle builder starts a fresh day at OPEN, flushes at POST_CLOSE, and the day's snapshot is written
at EOD_FROZEN - that's when the dashboard switches to its static end-of-day view.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

from backend.core import events
from backend.core.clock import Clock
from backend.core.events import EventBus
from backend.core.models import SessionEvent, SessionState
from backend.data.market_calendar import MarketCalendar

log = logging.getLogger(__name__)


class SessionManager:
    def __init__(self, calendar: MarketCalendar, clock: Clock, bus: EventBus, eod_freeze_delay_minutes: int = 5):
        self.calendar = calendar
        self.clock = clock
        self.bus = bus
        self.freeze_delay = timedelta(minutes=eod_freeze_delay_minutes)
        self.state: SessionState | None = None
        self.trading_date: str | None = None

    def state_at(self, ts: datetime) -> SessionState:
        st = self.calendar.session_times(ts.date())
        if st is None or ts < st.pre_open:
            return SessionState.CLOSED
        if ts < st.open:
            return SessionState.PRE_OPEN
        if ts < st.square_off:
            return SessionState.OPEN
        if ts < st.close:
            return SessionState.SQUARE_OFF
        if ts < st.close + self.freeze_delay:
            return SessionState.POST_CLOSE
        return SessionState.EOD_FROZEN

    async def step(self, now: datetime | None = None) -> SessionEvent | None:
        """Check the clock; publish and return an event if the state changed."""
        now = now or self.clock.now()
        new = self.state_at(now)
        if new == self.state:
            return None
        trading_date = now.date().isoformat() if self.calendar.is_trading_day(now.date()) else None
        ev = SessionEvent(state=new, previous=self.state, ts=now, trading_date=trading_date)
        self.state = new
        self.trading_date = trading_date
        log.info("session state", extra={"data": {"state": new.value, "previous": ev.previous.value if ev.previous else None,
                                                  "ts": now.isoformat()}})
        await self.bus.publish(events.SESSION, ev)
        return ev

    async def run(self, stop: asyncio.Event, poll_seconds: float = 1.0) -> None:
        while not stop.is_set():
            await self.step()
            try:
                await asyncio.wait_for(stop.wait(), timeout=poll_seconds)
            except asyncio.TimeoutError:
                pass
