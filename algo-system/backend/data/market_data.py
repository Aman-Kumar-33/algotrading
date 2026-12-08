"""Market data service - the live pipeline that connects everything in Phase 1:

    broker adapter --TICK--> MarketDataService --CANDLE_CLOSED--> (strategies, dashboard - later phases)
                                   |
                                   +--> SQLite `candles` table (today's candles, queryable by the dashboard)
                                   +--> data/<source>/<date>/  end-of-day snapshot (candles + raw ticks)

Session events drive the day:
    OPEN (new date)  -> fresh candle builder, charts start from zero
    POST_CLOSE       -> all forming candles are closed and saved
    EOD_FROZEN       -> snapshot written, day marked frozen (dashboard switches to static EOD view)
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from backend.core import events
from backend.core.events import EventBus
from backend.core.models import Candle, SessionEvent, SessionState, Tick
from backend.data.candle_builder import CandleBuilder
from backend.data.market_calendar import MarketCalendar
from backend.storage import parquet_store
from backend.storage.db import transaction

# flush this often (closed candles, summed across every symbol/timeframe) so the dashboard's live chart
# (which only ever reads the candles table, never the in-memory forming bar - see backend/analytics/
# dashboard_data.py) doesn't lag a trading session behind; was 500, which could sit unwritten for hours.
CANDLE_FLUSH_SIZE = 20

log = logging.getLogger(__name__)


class MarketDataService:
    def __init__(self, bus: EventBus, calendar: MarketCalendar, conn: sqlite3.Connection, timeframes: list[str],
                 snapshot_root: Path, source: str = "live", record_ticks: bool = True,
                 tick_flush_every: int = 200_000):
        self.bus = bus
        self.conn = conn
        self.source = source
        self.snapshot_root = Path(snapshot_root)
        self.builder = CandleBuilder(timeframes, calendar)
        self.record_ticks = record_ticks
        self.tick_flush_every = tick_flush_every
        self._tick_buf: list[tuple] = []
        self._tick_parts = 0
        self._candle_buf: list[Candle] = []
        self.trading_date: str | None = None
        self.frozen = False
        self.candles_closed = 0
        bus.subscribe(events.TICK, self.on_tick)
        bus.subscribe(events.SESSION, self.on_session)

    # ------------------------------------------------------------------ event handlers
    async def on_tick(self, tick: Tick) -> None:
        if self.frozen:
            return
        await self._publish(self.builder.on_time(tick.ts))
        closed = self.builder.on_tick(tick)
        if self.record_ticks and self.trading_date:
            self._tick_buf.append((tick.symbol, tick.ts, tick.ltp, tick.cum_volume, tick.last_qty))
            if len(self._tick_buf) >= self.tick_flush_every:
                self._flush_ticks()
        await self._publish(closed)
        if self.bus.has_subscribers(events.CANDLE_UPDATED):
            for tf in self.builder.timeframes:
                c = self.builder.forming(tick.symbol, tf)
                if c is not None:
                    await self.bus.publish(events.CANDLE_UPDATED, c)

    async def on_clock(self, now: datetime) -> None:
        """Call periodically (timer in live mode, every clock step in replay) to close candles on time."""
        await self._publish(self.builder.on_time(now))

    async def on_session(self, ev: SessionEvent) -> None:
        if ev.state in (SessionState.PRE_OPEN, SessionState.OPEN) and ev.trading_date and ev.trading_date != self.trading_date:
            self._start_day(ev.trading_date)
        elif ev.state == SessionState.POST_CLOSE:
            await self._publish(self.builder.flush())
            self._write_candles()
        elif ev.state == SessionState.EOD_FROZEN and self.trading_date and not self.frozen:
            await self._publish(self.builder.flush())
            self.freeze_day()
        self._log_session(ev)

    # ------------------------------------------------------------------ day lifecycle
    def _start_day(self, trading_date: str) -> None:
        self.builder.reset_day()
        self.trading_date = trading_date
        self.frozen = False
        self._tick_buf.clear()
        self._tick_parts = 0
        log.info("new trading day - charts start fresh", extra={"data": {"date": trading_date, "source": self.source}})

    def freeze_day(self) -> Path:
        """Write the end-of-day snapshot and mark the day frozen."""
        assert self.trading_date
        self._write_candles()
        self._flush_ticks()
        day_dir = self.snapshot_root / self.trading_date
        day_dir.mkdir(parents=True, exist_ok=True)
        rows = [c.to_dict() for cs in self.builder.closed.values() for c in cs]
        if rows:
            df = pd.DataFrame(rows).drop(columns=["closed"])
            for tf, part in df.groupby("timeframe"):
                parquet_store.write_atomic(part.sort_values(["symbol", "start"]).reset_index(drop=True),
                                           day_dir / f"candles_{tf}.parquet")
        marker = {"date": self.trading_date, "source": self.source, "frozen_at": datetime.now().isoformat(),
                  "candles": len(rows), "builder_stats": self.builder.stats}
        (day_dir / "FROZEN.json").write_text(json.dumps(marker, indent=2, default=str), encoding="utf-8")
        self.frozen = True
        log.info("day frozen - static end-of-day view", extra={"data": marker})
        return day_dir

    # ------------------------------------------------------------------ persistence
    async def _publish(self, candles: list[Candle]) -> None:
        for c in candles:
            self.candles_closed += 1
            self._candle_buf.append(c)
            await self.bus.publish(events.CANDLE_CLOSED, c)
        if len(self._candle_buf) >= CANDLE_FLUSH_SIZE:
            self._write_candles()

    def _write_candles(self) -> None:
        if not self._candle_buf:
            return
        rows = [(c.symbol, c.timeframe, c.start.isoformat(), c.end.isoformat(), c.open, c.high, c.low, c.close,
                 int(c.volume), c.tick_count, self.source) for c in self._candle_buf]
        with transaction(self.conn):
            self.conn.executemany(
                "INSERT OR REPLACE INTO candles (symbol, timeframe, ts_start, ts_end, open, high, low, close, volume,"
                " tick_count, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        self._candle_buf.clear()

    def _flush_ticks(self) -> None:
        if not self._tick_buf or not self.trading_date:
            return
        df = pd.DataFrame(self._tick_buf, columns=["symbol", "ts", "ltp", "cum_volume", "last_qty"])
        self._tick_parts += 1
        parquet_store.write_atomic(df, self.snapshot_root / self.trading_date / "ticks" / f"part-{self._tick_parts:04d}.parquet")
        self._tick_buf.clear()

    def _log_session(self, ev: SessionEvent) -> None:
        self.conn.execute("INSERT INTO session_log (ts, event, data_json) VALUES (?, ?, ?)",
                          (ev.ts.isoformat(), ev.state.value,
                           json.dumps({"previous": ev.previous.value if ev.previous else None,
                                       "trading_date": ev.trading_date, "source": self.source})))
