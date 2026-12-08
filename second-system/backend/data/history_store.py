"""Continuous warm-up history for the trading timeframe, fetched from Angel One and cached on disk.

Why this exists: MACD is an EMA of EMAs, so every value depends on every bar before it. Feeding it history
with a hole in it (the old `backtest_data/clean/30m` files stopped weeks before the live session began)
or without the 15:15 closing bar that broker charts show produces MACD values - and therefore crosses -
that don't match the chart. This module keeps one gap-free series per symbol: Angel One's own bars,
including the 15:15-15:30 stub, with the still-forming bar dropped.

Layout: data/history/<timeframe>/<SYMBOL>.parquet  (columns ts, open, high, low, close, volume)
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path

import pandas as pd

from backend.core.config import Settings
from backend.core.timeframes import minutes
from backend.storage import parquet_store

log = logging.getLogger(__name__)

COLUMNS = ["ts", "open", "high", "low", "close", "volume"]
CALL_SPACING_SECONDS = 4.0     # angelone.requests_per_minute is 15 -> one request every 4s
RETRY_WAITS = (5, 15)          # Angel intermittently rejects with "exceeding access rate"; fail fast, the runner retries the symbol every 5 min


def history_path(settings: Settings, timeframe: str, symbol: str) -> Path:
    return settings.paths.live_data / "history" / timeframe / f"{parquet_store.file_stem(symbol)}.parquet"


def load_history(settings: Settings, symbol: str, timeframe: str) -> pd.DataFrame | None:
    df = parquet_store.read(history_path(settings, timeframe, symbol))
    if df is None or df.empty:
        return None
    return settle_closing_bars(_normalise(df), timeframe)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    out = df[COLUMNS].copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    return out.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)


CLOSING_FROM = 15 * 60 + 15      # minute of day: from 15:15 Angel's bars are not ordinary trading bars


def closing_bar_start(timeframe: str) -> clock_time | None:
    """Start time of a session's last bar as Angel serves it once the day has settled (15:30 minus the bar length for
    1/5/15m; the 15:15 stub for 30m/1h), or None for daily bars."""
    if timeframe == "1d":
        return None
    m = minutes(timeframe)
    start = (15 * 60 + 14 if m == 1 else 15 * 60 + 30 - m) if m <= 15 else CLOSING_FROM   # 1m: Angel's last real minute
    return clock_time(start // 60, start % 60)


def settle_closing_bars(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Make a series pulled just after the close identical (for every close-based indicator) to the same days pulled next
    morning. Right after 15:30 Angel returns the real bars of the closing minutes (15:15-15:30 trades, with volume); by the
    next morning they are gone and the day ends with ONE flat, zero-volume bar at the official closing price. MACD only reads
    closes, but the extra closing bars add extra points to its EMAs, so the series MACD runs on must not depend on WHEN it
    was fetched. Per day, every bar from 15:15 on is replaced by a single flat bar - at the last bar's start - carrying the
    last close. A day that is already settled is left as it is (idempotent)."""
    if df.empty or timeframe == "1d":
        return df
    mod = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    closing = mod >= CLOSING_FROM
    if not closing.any():
        return df
    day = df["ts"].dt.normalize()
    keep = df.loc[~closing]
    rows = []
    for _, g in df.loc[closing].groupby(day[closing]):
        last = g.iloc[-1]
        px = float(last["close"])
        rows.append({"ts": last["ts"], "open": px, "high": px, "low": px, "close": px, "volume": 0})
    out = pd.concat([keep, pd.DataFrame(rows, columns=df.columns)], ignore_index=True)
    return out.sort_values("ts").reset_index(drop=True)


def covers_session(df: pd.DataFrame | None, timeframe: str, day: date) -> bool:
    """The series holds the whole of `day`'s session: it reaches a later day, or ends with that day's closing bar."""
    if df is None or df.empty:
        return False
    last = df["ts"].iloc[-1]
    if last.date() > day:
        return True
    if last.date() < day:
        return False
    closing = closing_bar_start(timeframe)
    return closing is None or last.time() >= closing


def drop_forming(df: pd.DataFrame, timeframe: str, now: datetime) -> pd.DataFrame:
    """Angel returns the bar that is still being built as if it were final - never let it into the series.
    A bar is complete only once its bucket has ended. The 15:15 stub bar ends at the 15:30 close, so it
    counts as complete from 15:30 (not from 15:15 + 30m)."""
    if df.empty:
        return df
    if timeframe == "1d":      # a daily bar is final once its session has closed (15:30)
        closed = df["ts"].dt.normalize() + pd.Timedelta(hours=15, minutes=30)
        return df.loc[closed <= pd.Timestamp(now)].reset_index(drop=True)
    step = timedelta(minutes=minutes(timeframe))
    ends = df["ts"] + step
    close_of_day = df["ts"].dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    ends = ends.where(ends <= close_of_day, close_of_day)
    return df.loc[ends <= pd.Timestamp(now)].reset_index(drop=True)


def fetch_history(angel, symbol_info: dict, timeframe: str, days: int, now: datetime,
                  sleep=time.sleep, retry_waits: tuple[float, ...] | None = None) -> pd.DataFrame:
    """One symbol's completed bars for the last `days` calendar days. Retries Angel's rate-limit rejections
    with a growing wait; raises the last error if every attempt fails."""
    last_exc: Exception | None = None
    for wait in (0, *(RETRY_WAITS if retry_waits is None else retry_waits)):
        if wait:
            sleep(wait)
        try:
            df, err = angel.get_candle_data(symbol_info, timeframe, now - timedelta(days=days), now)
        except Exception as exc:  # noqa: BLE001 - SDK raises DataException for the rate-limit text body
            last_exc = exc
            continue
        if err:
            last_exc = RuntimeError(str(err))
            continue
        if df is None or df.empty:
            raise RuntimeError("Angel One returned no candles")
        return settle_closing_bars(drop_forming(_normalise(df), timeframe, now), timeframe)
    raise RuntimeError(f"history fetch failed after retries: {last_exc!r}")


def trim_to_window(df: pd.DataFrame, days: int, now: datetime) -> pd.DataFrame:
    """Only the bars of the last `days` calendar days (whole sessions: the cut is at midnight)."""
    if df is None or df.empty:
        return df
    cutoff = (now - timedelta(days=days)).date()
    return df[df["ts"].dt.date >= cutoff].reset_index(drop=True)


def refresh_symbol(settings: Settings, angel, symbol: str, symbol_info: dict, timeframe: str, days: int,
                   now: datetime, retry_waits: tuple[float, ...] | None = None) -> pd.DataFrame:
    """Fetch, merge into the on-disk cache (newer bars win), save, and return the full series."""
    fresh = fetch_history(angel, symbol_info, timeframe, days, now, retry_waits=retry_waits)
    cached = load_history(settings, symbol, timeframe)
    merged = fresh if cached is None else _normalise(pd.concat([cached[cached["ts"] < fresh["ts"].iloc[0]], fresh]))
    merged = trim_to_window(merged, days, now)             # the cache is temporary: older days drop out as new ones arrive
    path = history_path(settings, timeframe, symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    parquet_store.write_atomic(merged, path)
    return merged


# ---------------------------------------------------------------------- loading many symbols with retries
RETRY_DELAYS = (30, 60, 120)    # seconds before the 1st, 2nd, 3rd+ retry round - the last value repeats forever
MAX_CONSECUTIVE_FAILURES = 2    # Angel's limiter rejects in streaks: after this many in a row stop the round and back off


async def load_all(symbols: list[str], fetch_one, on_loaded, stop, lock, *, spacing: float = CALL_SPACING_SECONDS,
                   first_delay: float = 0.0, retry_delays: tuple[float, ...] = RETRY_DELAYS,
                   max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES) -> list[str]:
    """Load every symbol's warm-up history, retrying until all have loaded (or `stop` is set).

    `fetch_one(symbol)` is an async callable returning the history frame (it may raise); `on_loaded(symbol, df)`
    is called on success. One round tries the pending symbols `spacing` seconds apart. A symbol that fails is
    retried in the next round, which starts after a growing pause (`retry_delays`, last value repeats). Two
    failures in a row end the round early: that is Angel's rate limiter rejecting a burst, and more requests
    only prolong it. Returns the symbols that never loaded (non-empty only if `stop` was set first)."""
    import asyncio

    async def pause(seconds: float) -> None:
        if seconds > 0:
            try:
                await asyncio.wait_for(stop.wait(), timeout=seconds)
            except asyncio.TimeoutError:
                pass

    pending = list(symbols)
    round_no = 0
    await pause(first_delay)
    while pending and not stop.is_set():
        if round_no:
            delay = retry_delays[min(round_no - 1, len(retry_delays) - 1)]
            log.warning("warm-up history missing - retrying", extra={"data": {
                "symbols": pending, "round": round_no, "wait_seconds": delay}})
            await pause(delay)
            if stop.is_set():
                break
        failed: list[str] = []
        streak = 0
        async with lock:
            for i, sym in enumerate(pending):
                if stop.is_set():
                    return pending
                if streak >= max_consecutive_failures:
                    failed.extend(pending[i:])      # not even tried this round
                    break
                try:
                    df = await fetch_one(sym)
                except Exception as exc:  # noqa: BLE001 - one symbol failing must not stop the others
                    failed.append(sym)
                    streak += 1
                    log.error("warm-up history failed", extra={"data": {"symbol": sym, "error": repr(exc)}})
                else:
                    streak = 0
                    on_loaded(sym, df)
                    log.info("warm-up history loaded", extra={"data": {
                        "symbol": sym, "bars": len(df), "last_bar": str(df["ts"].iloc[-1]),
                        "source": "disk" if df.attrs.get("from_cache") else "angel"}})
                    if df.attrs.get("from_cache"):
                        continue                      # nothing was asked of Angel: no need to space the next request
                await pause(spacing)
        print(f"  warm-up history: {len(pending) - len(failed)}/{len(pending)} loaded this round"
              + (f", still missing: {', '.join(failed)}" if failed else ""))
        pending = failed
        round_no += 1
    return pending
