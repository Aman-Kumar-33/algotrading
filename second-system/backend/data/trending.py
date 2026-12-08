"""Auto mode: when the stock box is empty, the system trades today's top N "trending" stocks of the index
(NIFTY 50) - the ones where MACD has been giving the most crosses and the most profit, and that are moving today.

How a stock is scored (all of it measurable, nothing hand-tuned per stock):
  from its last `SESSIONS` sessions of 15m bars (Angel One history, the same series the strategy trades on)
    - crosses_per_session : bullish MACD crosses per session   (more crosses = more trades)
    - net_return_pct      : long/flat MACD run over those bars, after round-trip costs (profit)
    - whipsaw_pct         : share of those trades that reversed within 2 bars at a loss (bad crosses)
    - range_pct           : average bar range as % of price (room to move)
  from Angel One's live quote - only when the list is picked after the first bar (09:30+), e.g. a late restart
    - day_range_pct, vol_ratio, pct_change : is it moving today, on real volume?
The list is normally picked BEFORE the open (as soon as the index's history is loaded, 09:00-09:20), from history alone,
so trading can start at 09:15 - nothing about today exists yet to rank on.
Each metric is ranked across the index and the ranks are blended (profit and crosses weigh most); the top N are
kept for the day. The result is saved to data/state/trending_<mode>.json so a restart reuses it.

This ranks PAST behaviour - it raises the odds of more good crosses, it cannot promise profit.
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.config import Settings
from backend.data import universe as uni
from backend.features import indicators as ind
from backend.strategies.intraday.macd_only import macd_cross_masks

log = logging.getLogger(__name__)

SESSIONS = 10
PICK_FROM, PICK_UNTIL = time(9, 0), time(15, 20)   # the day's list is made in this window...
HISTORY_DEADLINE = time(9, 20)                     # ...once the index's history is loaded, or at this time with what has loaded
QUOTES_FROM = time(9, 30)                          # today's quote is only worth ranking on once the first 15m bar has closed
LOAD_PATIENCE = timedelta(minutes=8)               # a process started late still gets this long to load the index
MIN_BARS = 80                 # a cross count / backtest on less than this is not meaningful
ROUND_TRIP_COST_PCT = 0.10    # % of the trade value, a conservative all-in estimate for a delivery round trip
WHIPSAW_BARS = 2
# metric -> (weight, higher_is_better)
WEIGHTS: dict[str, tuple[float, bool]] = {
    "net_return_pct": (2.0, True),
    "crosses_per_session": (1.5, True),
    "whipsaw_pct": (1.0, False),
    "range_pct": (1.0, True),
    "day_range_pct": (1.0, True),
    "vol_ratio": (1.0, True),
    "pct_change_abs": (0.5, True),
}


def trending_path(settings: Settings, mode: str) -> Path:
    return settings.paths.live_data / "state" / f"trending_{mode.lower()}.json"


def pick_plan(now: datetime, started_at: datetime, loaded: int, total: int) -> tuple[bool, bool]:
    """(pick now?, rank on today's quote too?). Picks as soon as every stock's history is loaded; if some are still
    missing it waits until 09:20 (or 8 minutes after a late start) and then ranks what has loaded."""
    if not PICK_FROM <= now.time() < PICK_UNTIL:
        return False, False
    if loaded < total:
        wait_until = max(now.replace(hour=HISTORY_DEADLINE.hour, minute=HISTORY_DEADLINE.minute, second=0, microsecond=0),
                         started_at + LOAD_PATIENCE)
        if now < wait_until:
            return False, False
    return True, now.time() >= QUOTES_FROM


def universe_symbols(settings: Settings) -> list[str]:
    """The index list plus `trading.extra_symbols` (stocks added by hand on top of the index - e.g. for one day)."""
    from backend.data import watchlist
    base = uni.load_universe(settings, settings.section("trading").get("universe", "nifty50"))
    extra = [s for s in watchlist.parse(settings.section("trading").get("extra_symbols") or []) if s not in base]
    return base + extra


# ------------------------------------------------------------------ per-stock history metrics
def history_metrics(df: pd.DataFrame, sessions: int = SESSIONS) -> dict | None:
    """MACD behaviour over the last `sessions` sessions of `df` (ts, open, high, low, close, volume). The MACD itself
    is computed on the whole series (it needs the warm-up); only the bars of the last sessions are judged."""
    if df is None or len(df) < MIN_BARS:
        return None
    df = df.reset_index(drop=True)
    close = df["close"].astype(float)
    m = ind.macd(close)
    bull, bear = macd_cross_masks(m["macd"].to_numpy(), m["signal"].to_numpy())
    days = df["ts"].dt.date
    keep_days = sorted(days.unique())[-sessions:]
    first = int(np.argmax(days.isin(keep_days).to_numpy()))
    n_days = len(keep_days)

    cost = ROUND_TRIP_COST_PCT / 100.0
    trades: list[tuple[float, int]] = []   # (net return fraction, bars held)
    entry, entry_i = None, 0
    for i in range(first, len(df)):
        if entry is None and bull[i]:
            entry, entry_i = float(close.iloc[i]), i
        elif entry is not None and bear[i]:
            trades.append(((float(close.iloc[i]) - entry) / entry - cost, i - entry_i))
            entry = None
    if entry is not None:   # still long at the end: mark it to the last close
        trades.append(((float(close.iloc[-1]) - entry) / entry - cost, len(df) - 1 - entry_i))

    rets = [r for r, _ in trades]
    whips = [1 for r, held in trades if held <= WHIPSAW_BARS and r < 0]
    window = df.iloc[first:]
    return {
        "crosses_per_session": round(int(bull[first:].sum()) / max(n_days, 1), 2),
        "trades": len(trades),
        "net_return_pct": round(100.0 * float(sum(rets)), 2),
        "whipsaw_pct": round(100.0 * len(whips) / len(trades), 1) if trades else 100.0,
        "range_pct": round(100.0 * float(((window["high"] - window["low"]) / window["close"]).mean()), 3),
        "first_bar_volume": float(window[window["ts"].dt.strftime("%H:%M") == "09:15"]["volume"].mean() or 0.0),
        "last_close": float(close.iloc[-1]),
    }


def quote_metrics(row: dict | None, first_bar_volume: float) -> dict:
    """Today's activity from one FULL-mode quote row (see AngelOneAdapter.quotes_full_sync)."""
    if not row:
        return {}
    ltp = float(row.get("ltp") or 0)
    hi, lo = float(row.get("high") or 0), float(row.get("low") or 0)
    vol = float(row.get("tradeVolume") or 0)
    return {
        "ltp": ltp,
        "pct_change": round(float(row.get("percentChange") or 0), 2),
        "day_range_pct": round(100.0 * (hi - lo) / ltp, 3) if ltp > 0 and hi >= lo > 0 else 0.0,
        "vol_ratio": round(vol / first_bar_volume, 2) if first_bar_volume > 0 else 0.0,
    }


# ------------------------------------------------------------------ ranking
def rank_picks(history: dict[str, pd.DataFrame], quotes: dict[str, dict], count: int = 10,
               max_price: float | None = None) -> list[dict]:
    """Score every symbol that has enough history and return the best `count`, best first. `quotes` maps symbol ->
    a FULL-mode quote row; with no quote at all the today-metrics are left out and only the history decides."""
    rows: list[dict] = []
    for sym, df in history.items():
        hm = history_metrics(df)
        if hm is None or hm["trades"] < 2:
            continue
        row = {"symbol": sym, **hm, **quote_metrics(quotes.get(sym), hm["first_bar_volume"])}
        price = row.get("ltp") or hm["last_close"]
        if max_price is not None and price > max_price:
            continue   # one share costs more than the largest allowed trade
        row["pct_change_abs"] = abs(row.get("pct_change", 0.0))
        row["price"] = round(price, 2)
        rows.append(row)
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    used = {k: w for k, w in WEIGHTS.items() if k in frame and (k not in ("day_range_pct", "vol_ratio", "pct_change_abs") or frame[k].abs().sum() > 0)}
    total = sum(w for w, _ in used.values())
    score = pd.Series(0.0, index=frame.index)
    for key, (weight, higher) in used.items():
        score += weight * frame[key].rank(pct=True, ascending=higher)
    frame["score"] = (100.0 * score / total).round(1)
    frame = frame.sort_values("score", ascending=False).head(count).reset_index(drop=True)
    frame["rank"] = frame.index + 1
    keep = ["rank", "symbol", "score", "price", "pct_change", "crosses_per_session", "trades", "net_return_pct",
            "whipsaw_pct", "range_pct", "day_range_pct", "vol_ratio"]
    return [{k: (None if pd.isna(r[k]) else (r[k].item() if hasattr(r[k], "item") else r[k])) for k in keep if k in frame}
            for _, r in frame.iterrows()]


# ------------------------------------------------------------------ the day's saved list
def save_picks(settings: Settings, mode: str, picks: list[dict], day: date, timeframe: str) -> None:
    path = trending_path(settings, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"date": day.isoformat(), "picked_at": datetime.now().isoformat(timespec="seconds"),
                               "timeframe": timeframe, "picks": picks}, indent=1), encoding="utf-8")
    tmp.replace(path)


def next_path(settings: Settings, mode: str) -> Path:
    return settings.paths.live_data / "state" / f"trending_next_{mode.lower()}.json"


def save_next(settings: Settings, mode: str, picks: list[dict], session_day: date, timeframe: str) -> None:
    """The list made AFTER a close for the next trading session `session_day`. It sits beside today's list until that session
    starts, so today's trading and the dashboards keep seeing today's stocks."""
    path = next_path(settings, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"date": session_day.isoformat(), "picked_at": datetime.now().isoformat(timespec="seconds"),
                               "timeframe": timeframe, "picks": picks, "made_after_close": True}, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_next(settings: Settings, mode: str, session_day: date) -> dict | None:
    try:
        data = json.loads(next_path(settings, mode).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if data.get("date") == session_day.isoformat() else None


def load_today(settings: Settings, mode: str, today: date | None = None) -> dict | None:
    """The saved picks if they are from `today` (default: now), else None - yesterday's list is never reused. The list made
    after yesterday's close for today's session is taken over as today's list the first time anyone asks (both systems read the
    same file, so both trade the same stocks)."""
    day = today or datetime.now().date()
    path = trending_path(settings, mode)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = None
    if data is not None and data.get("date") == day.isoformat():
        return data
    nxt = load_next(settings, mode, day)
    if nxt is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(nxt, indent=1), encoding="utf-8")
    tmp.replace(path)
    return nxt


def symbols_of(data: dict | None) -> list[str]:
    return [p["symbol"] for p in (data or {}).get("picks", [])]
