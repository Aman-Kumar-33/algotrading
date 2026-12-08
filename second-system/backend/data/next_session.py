"""After the close: the list for the next session, and the histories it needs - made, saved and checked.

Every trading day, after 15:30 (when the day's last 5m / 15m candles exist):
  1. each system loads its trading timeframe's history for every stock of the universe - NIFTY 200 (chart_history.warm_once) - the 15 minute system the
     15m series, the 5 minute system the 5m series; the picks of the list go first;
  2. the 15 minute system's dashboard makes the NEXT SESSION's list: with `trade_universe: all` that is simply the whole
     index (nothing is ranked); otherwise the trending top-N, ranked from its 15m history and saved;
  3. the 5 minute system does not make a list of its own - it reads that same file (`instance.follow`), so both systems trade
     exactly the same stocks;
  4. each system writes a manifest of what is ready (the list, and for every stock of it the bars saved and the last bar) and sends
     a Telegram message.
Next morning (09:10) the trading processes find the list as "today's list" (trending.load_today takes it over) and the histories
on disk (history_store.covers_session / chart_history.usable_at_start): nothing is fetched, nothing is ranked, and they are
listening when the first tick of 09:15 arrives. If any of it is missing - the PC was off after the close - the trading process falls
back to what it always did (fetch the history, rank before the open), and the 5 minute system waits for the main system's list.
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta

from backend.core.config import Settings
from backend.data import chart_history, history_store, trending, watchlist

log = logging.getLogger(__name__)

MIN_RANKED_SHARE = 0.9          # the list is made once at least this share of the index has its full history


def trading_tf(settings: Settings) -> str:
    return settings.section("trading").get("intraday_timeframe", "15m")


def next_session_day(settings: Settings, now: datetime) -> date:
    """The next trading day after `now`'s date."""
    cal = chart_history._calendar(settings)
    d = now.date() + timedelta(days=1)
    for _ in range(14):
        if cal.session_times(d) is not None:
            return d
        d += timedelta(days=1)
    return d


def list_owner(settings: Settings) -> Settings:
    """The system whose trending list both systems trade: the main system (the one that does not follow another)."""
    return watchlist.follow_settings(settings) or settings


def whole_index_picks(settings: Settings) -> list[dict]:
    """`trade_universe: all`: the "list" is the whole index - nothing is ranked."""
    return [{"rank": i, "symbol": s} for i, s in enumerate(trending.universe_symbols(settings), 1)]


def priority_symbols(settings: Settings, now: datetime, mode: str = "paper") -> list[str]:
    """The stocks whose history is loaded first: the next session's list once it exists, else today's list (the whole index
    when every stock is traded)."""
    owner = list_owner(settings)
    if watchlist.trades_whole_index(owner):
        return trending.universe_symbols(owner)
    data = trending.load_next(owner, mode, next_session_day(settings, now)) or trending.load_today(owner, mode, now.date())
    return trending.symbols_of(data)


def build_next_list(settings: Settings, now: datetime, mode: str = "paper") -> list[dict] | None:
    """Rank the index on the history that now includes today's whole session and save the result as the next session's list.
    Only the system that owns the list calls this. Returns the picks, or None while too little of the index is loaded."""
    tf = trading_tf(settings)
    day = next_session_day(settings, now)
    if watchlist.trades_whole_index(settings):
        # every stock is traded: the list needs no ranking, only the histories of all of them (checked by the caller)
        universe = trending.universe_symbols(settings)
        done = sum(1 for sym in universe if history_store.covers_session(chart_history._cached(settings, sym, tf), tf, now.date()))
        return whole_index_picks(settings) if universe and done >= MIN_RANKED_SHARE * len(universe) else None
    existing = trending.load_next(settings, mode, day)
    if existing:
        return existing["picks"]
    cfg = settings.section("trading")
    history = {}
    universe = trending.universe_symbols(settings)
    for sym in universe:
        df = chart_history._cached(settings, sym, tf)
        if history_store.covers_session(df, tf, now.date()):
            history[sym] = df
    if not universe or len(history) < MIN_RANKED_SHARE * len(universe):
        return None
    capital = float(cfg.get("paper_capital", 1_000_000))
    picks = trending.rank_picks(history, {}, int(cfg.get("trending_count", 10)),
                                max_price=float(cfg.get("max_position_pct", 0.25)) * capital)
    if not picks:
        return None
    trending.save_next(settings, mode, picks, day, tf)
    log.info("trending list made for the next session", extra={"data": {
        "session": day.isoformat(), "ranked": len(history), "picks": [p["symbol"] for p in picks]}})
    return picks


def write_manifest(settings: Settings, now: datetime, picks: list[dict]) -> dict:
    """What this system has ready for the next session - kept next to its other state files, replaced every evening."""
    tf = trading_tf(settings)
    day = next_session_day(settings, now)
    histories = {}
    for p in picks:
        df = chart_history._cached(settings, p["symbol"], tf)
        histories[p["symbol"]] = ({"bars": int(len(df)), "last_bar": str(df["ts"].iloc[-1]),
                                   "complete": bool(history_store.covers_session(df, tf, now.date()))}
                                  if df is not None and not df.empty else {"bars": 0, "last_bar": None, "complete": False})
    # both timeframes of every listed stock must be saved (this system's own series, and the other system's through the shared cache)
    timeframes = {}
    for other in ("5m", "15m"):
        done = sum(1 for p in picks if history_store.covers_session(chart_history._cached(settings, p["symbol"], other), other, now.date()))
        timeframes[other] = {"complete": done, "of": len(picks)}
    manifest = {"for_session": day.isoformat(), "made_at": now.isoformat(timespec="seconds"), "timeframe": tf,
                "system": settings.section("instance").get("name") or "main",
                "list": [p["symbol"] for p in picks], "histories": histories, "timeframes": timeframes,
                "ready": bool(histories) and all(h["complete"] for h in histories.values())
                         and all(t["complete"] == t["of"] for t in timeframes.values())}
    path = settings.paths.live_data / "state" / "next_session.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    tmp.replace(path)
    return manifest


def after_close(settings: Settings, now: datetime, mode: str = "paper") -> bool:
    """Called by a dashboard's warmer once this system's history of all stocks is complete after the close. Makes (main system)
    or reads (5 minute system) the next session's list, writes the manifest and says so once. True when this system is ready."""
    owner = list_owner(settings)
    if owner is settings:
        picks = build_next_list(settings, now, mode)
    elif watchlist.trades_whole_index(owner):
        picks = whole_index_picks(owner)
    else:
        data = trending.load_next(owner, mode, next_session_day(settings, now))
        picks = data["picks"] if data else None
    if not picks:
        return False
    manifest = write_manifest(settings, now, picks)
    if manifest["ready"]:
        chart_history.prune_history(settings, now)          # the saved histories are temporary: days older than the window are deleted
        chart_history.announce_ready(settings, now, picks)
    return manifest["ready"]
