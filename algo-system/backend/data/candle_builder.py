"""Tick -> candle builder for all timeframes at once (1m, 5m, 15m, 1h, 1d).

Buckets are aligned to the session open (09:15), matching NSE/broker charts:
    5m : 09:15-09:20, 09:20-09:25, ...
    1h : 09:15-10:15, ..., 15:15-15:30 (last bar is short)
    1d : 09:15-15:30

A candle closes when a tick arrives for a later bucket, or when `on_time()` is called with a time past
its end (so candles close on time even if a stock stops trading). No candle is created for a bucket
with no ticks - we never invent prices.

Volume: broker feeds give cumulative day volume; each tick's volume is the difference from the previous
tick. The first tick of the day carries all volume so far, which puts the pre-open auction volume into
the 09:15 candle (same convention as broker charts).
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

from backend.core.models import Candle, Tick
from backend.core.timeframes import minutes
from backend.data.market_calendar import MarketCalendar, SessionTimes

log = logging.getLogger(__name__)


class CandleBuilder:
    def __init__(self, timeframes: list[str], calendar: MarketCalendar):
        self.timeframes = list(timeframes)
        self.calendar = calendar
        self._current: dict[tuple[str, str], Candle] = {}
        self._last_closed_start: dict[tuple[str, str], datetime] = {}
        self._last_cum: dict[str, int] = {}
        self._sessions: dict[date, SessionTimes | None] = {}
        self.closed: dict[tuple[str, str], list[Candle]] = {}   # today's closed candles, for charts
        self.stats = {"ticks": 0, "late_ticks": 0, "out_of_session": 0, "volume_resets": 0}

    # ------------------------------------------------------------------ public API
    def reset_day(self) -> None:
        self._current.clear()
        self._last_closed_start.clear()
        self._last_cum.clear()
        self.closed.clear()
        self._sessions.clear()
        self.stats = {k: 0 for k in self.stats}

    def on_tick(self, tick: Tick) -> list[Candle]:
        """Process one tick. Returns candles that closed because of it (oldest first)."""
        session = self._session(tick.ts.date())
        if session is None or not (session.open <= tick.ts < session.close):
            self.stats["out_of_session"] += 1
            return []
        self.stats["ticks"] += 1
        vol = self._volume(tick)
        closed: list[Candle] = []
        for tf in self.timeframes:
            key = (tick.symbol, tf)
            cur = self._current.get(key)
            if cur is not None and tick.ts >= cur.end:
                closed.append(self._close(key))
                cur = None
            if cur is not None:
                if tick.ts < cur.start:
                    self.stats["late_ticks"] += 1
                    continue
                cur.update(tick.ltp, vol)
                continue
            start, end = self._bucket(tf, tick.ts, session)
            last = self._last_closed_start.get(key)
            if last is not None and start <= last:
                self.stats["late_ticks"] += 1   # tick belongs to a candle we already closed
                continue
            self._current[key] = Candle(tick.symbol, tf, start, end, tick.ltp, tick.ltp, tick.ltp, tick.ltp,
                                        volume=vol, tick_count=1)
        return closed

    def on_time(self, now: datetime) -> list[Candle]:
        """Close every forming candle whose bucket has ended by `now`."""
        due = [k for k, c in self._current.items() if c.end <= now]
        return [self._close(k) for k in sorted(due, key=lambda k: (self._current[k].end, k))]

    def flush(self) -> list[Candle]:
        """Close everything (end of session)."""
        keys = sorted(self._current, key=lambda k: (self._current[k].end, k))
        return [self._close(k) for k in keys]

    def forming(self, symbol: str, tf: str) -> Candle | None:
        return self._current.get((symbol, tf))

    def today(self, symbol: str, tf: str) -> list[Candle]:
        return list(self.closed.get((symbol, tf), []))

    # ------------------------------------------------------------------ internals
    def _session(self, d: date) -> SessionTimes | None:
        if d not in self._sessions:
            self._sessions[d] = self.calendar.session_times(d)
        return self._sessions[d]

    @staticmethod
    def _bucket(tf: str, ts: datetime, session: SessionTimes) -> tuple[datetime, datetime]:
        if tf == "1d":
            return session.open, session.close
        step = timedelta(minutes=minutes(tf))
        n = (ts - session.open) // step
        start = session.open + n * step
        return start, min(start + step, session.close)

    def _volume(self, tick: Tick) -> int:
        if tick.cum_volume is None:
            return int(tick.last_qty or 0)
        prev = self._last_cum.get(tick.symbol)
        self._last_cum[tick.symbol] = tick.cum_volume
        if prev is None:
            return int(tick.cum_volume)
        if tick.cum_volume < prev:
            self.stats["volume_resets"] += 1   # feed restarted / corrected - don't create negative volume
            return 0
        return int(tick.cum_volume - prev)

    def _close(self, key: tuple[str, str]) -> Candle:
        c = self._current.pop(key)
        c.closed = True
        self._last_closed_start[key] = c.start
        self.closed.setdefault(key, []).append(c)
        return c
