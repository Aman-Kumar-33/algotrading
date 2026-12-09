"""Chart history for the dashboards: one fresh, gap-free series per stock and timeframe, never stitched from old files.

What went wrong before: the chart took the trading timeframe from the Angel One cache (good), but every other timeframe
from `backtest_data/clean/<tf>` - a data lake last refreshed on 28 Sept - and glued the bars the live system had built on
the days it happened to run onto its end. The 30m / 1h / 1d charts therefore had a 6-week hole, the 5 minute dashboard
showed September bars for every stock but its own 10, and a stock the system had never traded showed nothing on 5m.

Now a chart's series comes from, in this order:
  1. the cached Angel series of exactly that timeframe (this system's folder or the followed system's) - if it is fresh;
  2. a longer timeframe built from a fresh cached finer series (30m / 1h from the 15m cache, ...) plus the closed bars the
     live system has built today - only COMPLETE buckets, so no half-formed bar;
  3. a fetch from Angel One (one stock, one timeframe, spaced like the trading process does, cached for next time);
  4. whatever older cached series exists, so a chart is never empty because Angel refused a request.
The data lake is not used at all. "Fresh" = the series reaches the last trading session that has finished.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time as _time
from collections import OrderedDict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

from backend.core.clock import IST
from backend.core.config import Settings
from backend.data import history_store

log = logging.getLogger(__name__)

TF_MINUTES = {"1m": 1, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60}
OPEN_MIN = 9 * 60 + 15
CLOSING_STUB_MIN = 15 * 60 + 15         # the 15:15-15:30 bar: complete on its own whatever the timeframe
FETCH_DAYS = {"1m": 20, "5m": 60, "10m": 60, "15m": 60, "30m": 60, "1h": 120, "1d": 400}   # inside Angel's per-request limits
BAR_GRACE_SECONDS = 90                  # a bar that closed less than this long ago may not be on Angel's side yet
INTERACTIVE_WAIT_SECONDS = 8            # a chart request waits this long for the Angel session before using the cache
MIN_REFETCH_SECONDS = 60                # one (stock, timeframe) is fetched at most this often, whatever the chart polling
FETCH_COOLDOWN_SECONDS = 90             # after a failed fetch of one (stock, timeframe) leave Angel alone for this long

LiveBars = Callable[[str, str], pd.DataFrame]   # (timeframe, newer than ts) -> closed bars the live system built


# ---------------------------------------------------------------------- freshness
_calendars: dict[tuple, object] = {}


def _calendar(settings: Settings):
    """The trading calendar - built once per holidays file (a chart request used to re-read the YAML several times)."""
    from backend.data.market_calendar import MarketCalendar
    path = settings.resolve(settings.section("market").get("holidays_file", "config/nse_holidays.yaml"))
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return MarketCalendar.from_settings(settings)
    if key not in _calendars:
        _calendars.clear()
        _calendars[key] = MarketCalendar.from_settings(settings)
    return _calendars[key]


def last_finished_session(settings: Settings, now: datetime) -> date:
    """The most recent trading day whose session (09:15-15:30) has ended - today only once it has closed."""
    cal = _calendar(settings)
    d = now.date() if now.time() >= time(15, 30) else now.date() - timedelta(days=1)
    for _ in range(14):
        if cal.session_times(d) is not None:
            return d
        d -= timedelta(days=1)
    return d


def usable_at_start(settings: Settings, df: pd.DataFrame | None, tf: str, now: datetime) -> bool:
    """May a trading process starting at `now` take this cached series as its warm-up history without asking Angel? Yes when
    no bar of today has closed yet (nothing is missing but yesterday's) and the series already holds the whole of the last
    finished session - i.e. it was pulled after that close. A later start needs today's bars too, so it fetches."""
    return (required_last_bar(settings, now, tf) is None and now.time() < time(15, 30)
            and history_store.covers_session(df, tf, last_finished_session(settings, now)))


def required_last_bar(settings: Settings, now: datetime, tf: str) -> pd.Timestamp | None:
    """Start of the newest bar a `tf` series must contain right now, or None outside a session / for daily bars. While
    the market is open a series that stops at the bar before is a few candles short - the chart would end in the past.
    Angel has no bars after about 15:15 (the closing print comes later), so the requirement stops growing there."""
    if tf not in TF_MINUTES or _calendar(settings).session_times(now.date()) is None:
        return None
    open_t = now.replace(hour=9, minute=15, second=0, microsecond=0)
    t = min(now - timedelta(seconds=BAR_GRACE_SECONDS), now.replace(hour=15, minute=15, second=0, microsecond=0))
    step = TF_MINUTES[tf]
    done = int((t - open_t).total_seconds() // 60) // step      # bars that have closed since the open
    if done < 1 or now.time() >= time(15, 30):
        return None                                                # nothing closed yet / after the close: the date rule applies
    return pd.Timestamp(open_t + timedelta(minutes=(done - 1) * step))


def is_fresh(df: pd.DataFrame | None, want: date, need: pd.Timestamp | None = None, tf: str | None = None) -> bool:
    """Holds the whole of the last finished session (with `tf`: down to its closing bar, so a series pulled at 15:05 does not
    count) and, while a session is on, its newest closed bar (`need`)."""
    if df is None or df.empty or df["ts"].iloc[-1].date() < want:
        return False
    if tf is not None and not history_store.covers_session(df, tf, want):
        return False
    return need is None or df["ts"].iloc[-1] >= need


# ---------------------------------------------------------------------- building a longer timeframe
def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Bars of `minutes`, aligned to the 09:15 open like the broker's, from a finer series. A bucket that is still
    missing some of its finer bars (the newest one, while it is being built) is left out; the 15:15-15:30 closing bar
    is a bucket of its own and counts as complete."""
    if df.empty:
        return df
    d = df.copy()
    mod = d["ts"].dt.hour * 60 + d["ts"].dt.minute
    start_min = OPEN_MIN + ((mod - OPEN_MIN) // minutes) * minutes
    d["_b"] = d["ts"].dt.normalize() + pd.to_timedelta(start_min, unit="m")
    d["_m"] = start_min
    g = d.groupby("_b", sort=True)
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                volume=("volume", "sum"), n=("close", "size"), start_min=("_m", "first"))
    base = int(round((d["ts"].diff().dt.total_seconds() / 60).mode().iloc[0])) if len(d) > 1 else minutes
    full = max(minutes // max(base, 1), 1)
    last_bucket = out.index[-1]
    last_complete = out["n"].iloc[-1] >= full or out["start_min"].iloc[-1] >= CLOSING_STUB_MIN
    out = out.drop(columns=["n", "start_min"])
    if not last_complete:
        out = out.drop(index=last_bucket)
    out.index.name = "ts"
    return out.reset_index()


def _newest(frames: list[pd.DataFrame]) -> pd.DataFrame | None:
    frames = [f for f in frames if f is not None and not f.empty]
    return max(frames, key=lambda f: f["ts"].iloc[-1]) if frames else None


_peer_cache: dict[tuple, Settings] = {}


def _systems(settings: Settings) -> list[Settings]:
    """This system and the ones whose history cache it may read: the system it follows and `instance.history_peers` (the
    other dashboard). Angel's bars are the same whoever fetched them, so each series is fetched once, not once per system."""
    from backend.core.config import ROOT, load_settings
    out = [settings]
    names = list(settings.section("instance").get("history_peers") or [])
    follow = settings.section("instance").get("follow")
    if follow:
        names.append(follow)
    for name in names:
        path = Path(name) if Path(name).is_absolute() else ROOT / "config" / name
        try:
            key = (str(path), path.stat().st_mtime)
        except OSError:
            continue
        if key not in _peer_cache:
            _peer_cache[key] = load_settings(path)
        peer = _peer_cache[key]
        if all(peer.paths.live_data != o.paths.live_data for o in out):
            out.append(peer)
    return out


def prune_history(settings: Settings, now: datetime) -> int:
    """The saved histories are temporary: every series keeps only its fetch window (FETCH_DAYS) and the days before it are
    deleted - run after the close, when the new day's bars have arrived. Returns the number of files that were shortened."""
    from backend.storage import parquet_store
    shortened = 0
    for tf, days in FETCH_DAYS.items():
        folder = settings.paths.live_data / "history" / tf
        if not folder.exists():
            continue
        for path in folder.glob("*.parquet"):
            try:
                df = parquet_store.read(path)
                if df is None or df.empty:
                    continue
                ts = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
                keep = ts.dt.date >= (now - timedelta(days=days)).date()
                if not keep.all():
                    parquet_store.write_atomic(df[keep.to_numpy()].reset_index(drop=True), path)
                    shortened += 1
            except Exception:  # noqa: BLE001 - a file that cannot be read is simply left for the next fetch to replace
                log.warning("history file not pruned", extra={"data": {"path": str(path)}})
    return shortened


_series_cache: "OrderedDict[str, tuple[tuple, pd.DataFrame | None]]" = OrderedDict()
_series_lock = threading.Lock()
SERIES_CACHE_SIZE = 160          # parsed series kept in memory (a few hundred KB each)


def _load_series(s: Settings, symbol: str, tf: str) -> pd.DataFrame | None:
    """`history_store.load_history`, remembered until the file changes: a chart asks for the same few series every few seconds,
    and parsing six systems' parquet files each time was most of what a chart request cost. The returned frame is shared -
    callers only slice or copy it."""
    path = history_store.history_path(s, tf, symbol)
    try:
        st = path.stat()
    except OSError:
        return None
    sig = (st.st_mtime_ns, st.st_size)
    key = str(path)
    with _series_lock:
        hit = _series_cache.get(key)
        if hit is not None and hit[0] == sig:
            _series_cache.move_to_end(key)
            return hit[1]
    df = history_store.load_history(s, symbol, tf)
    with _series_lock:
        _series_cache[key] = (sig, df)
        _series_cache.move_to_end(key)
        while len(_series_cache) > SERIES_CACHE_SIZE:
            _series_cache.popitem(last=False)
    return df


def _cached(settings: Settings, symbol: str, tf: str) -> pd.DataFrame | None:
    """The newest cached Angel series of `tf` among this system's folder and its peers' folders."""
    return _newest([_load_series(s, symbol, tf) for s in _systems(settings)])


def live_rows(settings: Settings, symbol: str, tf: str, after: str, own_conn: sqlite3.Connection | None = None,
              own_only: bool = False) -> pd.DataFrame:
    """Closed candles newer than `after` that the running systems built from their tick feeds - this system's database
    and its peers'. A trading process writes every closed bar of every stock it subscribes to, so a dashboard whose own
    system is idle still gets today's bars from the other one without asking Angel."""
    sql = ("select ts_start as ts, open, high, low, close, volume from candles "
           "where symbol=? and timeframe=? and ts_start>? order by ts_start")
    cols = ["ts", "open", "high", "low", "close", "volume"]
    frames = []
    for i, system in enumerate(_systems(settings)[:1] if own_only else _systems(settings)):
        try:
            if i == 0 and own_conn is not None:
                rows = own_conn.execute(sql, (symbol, tf, after)).fetchall()
            else:
                path = system.paths.db_file
                if not path.exists():
                    continue
                con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=2)
                try:
                    rows = con.execute(sql, (symbol, tf, after)).fetchall()
                finally:
                    con.close()
        except sqlite3.Error:
            continue
        frames.append(pd.DataFrame([tuple(r) for r in rows], columns=cols))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames, ignore_index=True)
    key = pd.to_datetime(out["ts"], format="mixed", utc=True)
    return out.loc[~key.duplicated(keep="first")].sort_values("ts", key=lambda c: pd.to_datetime(c, format="mixed", utc=True)).reset_index(drop=True)


# ---------------------------------------------------------------------- fetching from Angel on demand
class _Fetcher:
    """One lazily created Angel session shared by every chart request of this process; requests are serialised and
    spaced like the trading process spaces its own, and a failed one is not repeated for a few minutes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._guard = threading.Lock()                     # protects _inflight
        self.waiting = 0                                   # chart requests currently waiting for the lock
        self._angel = None
        self._symbols: dict | None = None
        self._last_call = 0.0
        self._failed_until: dict[tuple, float] = {}
        self._next_fetch: dict[tuple, float] = {}
        self._inflight: set[tuple] = set()

    def _session(self, settings: Settings):
        if self._angel is None:
            from backend.brokers.angel import AngelOneAdapter
            from backend.core.events import EventBus
            from backend.core.secrets import get_angel_credentials
            from backend.data import angel_instruments as ai
            creds = get_angel_credentials()
            angel = AngelOneAdapter(EventBus(), creds.api_key, creds.client_code, creds.pin, creds.totp_secret)
            angel.login()
            cfg = settings.section("angelone")
            master = ai.load_instrument_master(settings.paths.universe / "angel_instrument_master.json",
                                               cfg["instrument_master_url"], cfg.get("instrument_master_refresh_hours", 24))
            self._symbols = ai.build_symbol_map(master, exchange="NSE")
            self._angel = angel
        return self._angel, self._symbols

    def fetch(self, settings: Settings, symbol: str, tf: str, now: datetime, interactive: bool = True) -> pd.DataFrame | None:
        """`interactive` = a person is waiting for a chart: go ahead of the background sweep, give up after a few seconds
        (the chart is then drawn from what is cached) and retry Angel's refusals only once, quickly."""
        key = (str(settings.paths.live_data), symbol, tf)
        if interactive:
            self.waiting += 1
        elif self.waiting:
            _time.sleep(2.0)                               # let the person's request take the lock first
        got_lock = self._lock.acquire(timeout=INTERACTIVE_WAIT_SECONDS if interactive else -1)
        if interactive:
            self.waiting -= 1
        if not got_lock:
            return None
        try:
            if _time.monotonic() < max(self._failed_until.get(key, 0.0), self._next_fetch.get(key, 0.0)):
                return None
            try:
                angel, symbols = self._session(settings)
                info = symbols.get(symbol)
                if info is None:
                    raise KeyError(f"{symbol} is not in Angel One's instrument master")
                wait = history_store.CALL_SPACING_SECONDS - (_time.monotonic() - self._last_call)
                if wait > 0:
                    _time.sleep(wait)
                try:
                    got = history_store.refresh_symbol(settings, angel, symbol, info, tf, FETCH_DAYS[tf], now,
                                                       retry_waits=(3,) if interactive else None)
                    self._next_fetch[key] = _time.monotonic() + MIN_REFETCH_SECONDS
                    return got
                finally:
                    self._last_call = _time.monotonic()
            except Exception as exc:  # noqa: BLE001 - a chart must still draw from whatever is cached
                if "access rate" not in repr(exc):       # a refusal by the rate limiter is not a dead session - do not log in again
                    self._angel = None                   # anything else may be an expired session: next try logs in again
                self._failed_until[key] = _time.monotonic() + FETCH_COOLDOWN_SECONDS
                log.warning("chart history fetch failed", extra={"data": {"symbol": symbol, "timeframe": tf, "error": repr(exc)}})
                return None
        finally:
            self._lock.release()


    def refresh_in_background(self, settings: Settings, symbol: str, tf: str, now: datetime) -> None:
        """Start fetching (symbol, tf) without making the caller wait; one fetch per key at a time. The chart that asked is
        drawn from what is cached; the next request finds the new bars."""
        key = (str(settings.paths.live_data), symbol, tf)
        with self._guard:
            if key in self._inflight:
                return
            self._inflight.add(key)

        def run() -> None:
            try:
                self.fetch(settings, symbol, tf, now)
            finally:
                with self._guard:
                    self._inflight.discard(key)

        threading.Thread(target=run, name=f"chart-fetch-{symbol}-{tf}", daemon=True).start()


_fetcher = _Fetcher()


# ---------------------------------------------------------------------- the series a chart is drawn from
def chart_history(settings: Settings, symbol: str, tf: str, limit: int, **kw) -> pd.DataFrame | None:
    """The newest `limit` bars of `symbol` on `tf` for a chart (columns ts, open, high, low, close, volume), or None.
    Waits for Angel when the series is behind; see `chart_history_ex` for the version that never does."""
    return chart_history_ex(settings, symbol, tf, limit, **kw)[0]


def chart_history_ex(settings: Settings, symbol: str, tf: str, limit: int, *, live: LiveBars | None = None,
                     now: datetime | None = None, fetch: Callable | None = None, blocking: bool = True,
                     refresh: Callable | None = None) -> tuple[pd.DataFrame | None, bool]:
    """(series, stale). With `blocking=False` (the dashboard) a series that is behind is returned at once, flagged stale,
    and the missing bars are fetched in the background - a chart never waits for Angel while it has something to draw. Only
    a stock with nothing cached at all waits for its first fetch."""
    now = now or datetime.now(IST)
    fetch = _fetcher.fetch if fetch is None else fetch
    refresh = _fetcher.refresh_in_background if refresh is None else refresh
    want = last_finished_session(settings, now)

    def reaches(df: pd.DataFrame | None, frame_tf: str) -> bool:
        """Fresh for the date AND (during a session) up to the newest closed bar - counting the bars the live system built."""
        need = required_last_bar(settings, now, frame_tf)
        if is_fresh(df, want, need, frame_tf):
            return True
        if df is None or df.empty or need is None or live is None or not is_fresh(df, want, tf=frame_tf):
            return False
        extra = live(frame_tf, str(df["ts"].iloc[-1]))
        return extra is not None and not extra.empty and             pd.to_datetime(extra["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata").max() >= need

    exact = _cached(settings, symbol, tf)
    if reaches(exact, tf):
        return exact.tail(limit).reset_index(drop=True), False

    def derived(require_fresh: bool) -> pd.DataFrame | None:
        if tf not in TF_MINUTES:                         # a daily bar is not built from intraday ones here
            return None
        for base_tf in sorted(TF_MINUTES, key=TF_MINUTES.get, reverse=True):
            if TF_MINUTES[base_tf] >= TF_MINUTES[tf] or TF_MINUTES[tf] % TF_MINUTES[base_tf]:
                continue
            base = _cached(settings, symbol, base_tf)
            if base is None or (require_fresh and not reaches(base, base_tf)):
                continue
            if live is not None:                          # today's closed bars, so the newest bucket is not a day old
                extra = live(base_tf, str(base["ts"].iloc[-1]))
                if extra is not None and not extra.empty:
                    extra = extra.assign(ts=pd.to_datetime(extra["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata"))
                    base = pd.concat([base, extra[base.columns]], ignore_index=True).drop_duplicates("ts", keep="first")
            out = resample(base, TF_MINUTES[tf])
            if not out.empty:
                return out
        return None

    series = derived(True)
    if series is not None:
        return series.tail(limit).reset_index(drop=True), False
    behind = exact if exact is not None else derived(False)
    if not blocking:
        refresh(settings, symbol, tf, now)                  # fetched in the background; this chart is drawn from what exists
        if behind is None:
            return None, True                               # nothing yet: answer at once ("stale" - the page asks again in a moment)
        return behind.tail(limit).reset_index(drop=True), True
    got = fetch(settings, symbol, tf, now) if fetch is not None else None
    if got is not None and not got.empty:
        return got.tail(limit).reset_index(drop=True), False
    return (None, False) if behind is None else (behind.tail(limit).reset_index(drop=True), True)


# ---------------------------------------------------------------------- keeping the trading timeframe loaded for every stock
QUIET_FROM, QUIET_UNTIL = time(9, 0), time(9, 10)    # the trading processes load their own history then - leave Angel's limiter to them


def warm_once(settings: Settings, *, now: datetime | None = None, fetch: Callable | None = None,
              priority: Callable[[], list[str]] | None = None) -> list[str]:
    """Make sure every stock of the index has a fresh cached series of the system's trading timeframe, so a chart opens
    from disk instead of waiting for (or failing on) a fetch, and the next session starts from disk. The stocks of the trending
    list (next session's after the close, else today's) are loaded first - the list may appear while this runs, so the order
    is looked at again after every fetch. Returns the stocks that are still missing or stale."""
    from backend.data import next_session, trending
    now = now or datetime.now(IST)
    fetch = (lambda *a: _fetcher.fetch(*a, interactive=False)) if fetch is None else fetch      # the sweep yields to people
    priority = priority or (lambda: next_session.priority_symbols(settings, now))
    tf = settings.section("trading").get("intraday_timeframe", "15m")
    want = last_finished_session(settings, now)
    symbols = trending.universe_symbols(settings)
    from backend.execution import process_control as pc
    # while this system's own trading process runs, the bars of today come from its live candles - only the date rule is needed
    need = None if pc.status(settings, "paper").get("running") else required_last_bar(settings, now, tf)

    def covered(sym: str) -> bool:
        df = _cached(settings, sym, tf)
        if is_fresh(df, want, need, tf):
            return True
        if df is None or df.empty or need is None or not is_fresh(df, want, tf=tf):
            return False
        extra = live_rows(settings, sym, tf, str(df["ts"].iloc[-1]))
        return not extra.empty and pd.to_datetime(extra["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata").max() >= need

    pending = [s for s in symbols if not covered(s)]
    attempted: set[str] = set()
    while True:
        queue = [s for s in pending if s not in attempted]
        if not queue or QUIET_FROM <= now.time() < QUIET_UNTIL:
            break
        first = set(priority())
        sym = min(queue, key=lambda s: (s not in first, symbols.index(s)))
        attempted.add(sym)
        fetch(settings, sym, tf, now)
    return [s for s in symbols if not covered(s)]


CHART_ONLY_TIMEFRAMES = ("1d",)    # drawn by the stock chart (and its quote strip) but used by no trading process: fetched here, once a day


def warm_chart_series(settings: Settings, *, now: datetime | None = None, fetch: Callable | None = None) -> list[str]:
    """Keep the daily series of every stock of the index cached too, so the stock window opens at once instead of waiting
    ~4 s per series for Angel (the quote strip reads the daily series). Runs after the trading timeframe is complete; a series
    one system (or its peers) already fetched is not fetched again. Returns the (stock, timeframe) pairs still missing."""
    from backend.data import trending
    now = now or datetime.now(IST)
    fetch = (lambda *a: _fetcher.fetch(*a, interactive=False)) if fetch is None else fetch
    want = last_finished_session(settings, now)
    missing: list[str] = []
    for tf in CHART_ONLY_TIMEFRAMES:
        for sym in trending.universe_symbols(settings):
            if is_fresh(_cached(settings, sym, tf), want):
                continue
            if QUIET_FROM <= datetime.now(IST).time() < QUIET_UNTIL:
                missing.append(f"{sym}/{tf}")
                continue
            fetch(settings, sym, tf, now)
            if not is_fresh(_cached(settings, sym, tf), want):
                missing.append(f"{sym}/{tf}")
    return missing


def announce_ready(settings: Settings, now: datetime, picks: list[dict] | None = None) -> bool:
    """After the close, once every stock's series holds the whole of today's session: tell the person (Telegram + log), once
    per day, that the next session is ready to start. Returns True when a message was sent."""
    import json
    from backend.notify import telegram as tg
    tf = settings.section("trading").get("intraday_timeframe", "15m")
    marker = settings.paths.live_data / "state" / "history_ready.json"
    today = now.date().isoformat()
    try:
        if json.loads(marker.read_text(encoding="utf-8")).get("date") == today:
            return False
    except (OSError, ValueError):
        pass
    nxt = now.date() + timedelta(days=1)
    for _ in range(14):
        if _calendar(settings).session_times(nxt) is not None:
            break
        nxt += timedelta(days=1)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"date": today, "timeframe": tf}), encoding="utf-8")
    log.info("history ready for the next session", extra={"data": {"timeframe": tf, "next_session": nxt.isoformat()}})
    from backend.data import watchlist
    if picks and watchlist.trades_whole_index(settings):
        listed = f"\nBoth systems trade the whole index on {nxt:%a %d %b}: all {len(picks)} stocks are monitored."
    else:
        listed = f"\nTrending list for {nxt:%a %d %b} (both systems trade these): " + ", ".join(p["symbol"] for p in picks) if picks else ""
    trading = settings.section("trading")
    ends = ("no square-off (delivery: positions are held until the MACD sell)" if trading.get("carry_longs", False)
            else f"square-off {trading.get('square_off', '15:00')}")
    tg.notify(f"HISTORY READY - the 5m and 15m candles of every stock are loaded and saved after today's close.{listed}\n"
              f"Both systems start by themselves at {trading.get('auto_start_time', '09:10')} on {nxt:%a %d %b}; "
              f"orders from {trading.get('trade_start', '09:15')}, {ends}.")
    return True


def start_warmer(settings: Settings, first_delay: float = 20.0) -> threading.Thread:
    """Background thread of a dashboard: keeps `warm_once` going - quickly again while stocks are missing (Angel refuses
    some requests), every 10 minutes otherwise (which picks up each new session's bars after the close)."""
    def run() -> None:
        _time.sleep(first_delay)
        while True:
            wait = 600.0 if required_last_bar(settings, datetime.now(IST), "5m") is None else 60.0   # during a session: every minute
            try:
                missing = warm_once(settings)
                if not missing:
                    missing = warm_chart_series(settings)      # the daily bars the stock window shows
                if missing:
                    wait = min(wait, 120.0)
                else:
                    now = datetime.now(IST)
                    if now.time() >= time(15, 30) and _calendar(settings).session_times(now.date()) is not None:
                        from backend.data import next_session
                        if not next_session.after_close(settings, now):
                            wait = min(wait, 60.0)      # the list is not there yet (the 5 minute system waits for the main system's)
            except Exception as exc:  # noqa: BLE001 - a warm-up problem must never reach the dashboard
                log.warning("chart history warm-up failed", extra={"data": {"error": repr(exc)}})
                wait = 120.0
            _time.sleep(wait)

    t = threading.Thread(target=run, name="chart-history-warmer", daemon=True)
    t.start()
    return t
