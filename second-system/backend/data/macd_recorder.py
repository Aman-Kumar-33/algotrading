"""Research recorder: keeps every data point of the trading day for the stocks on the active list, so the MACD
cross tolerance can be decided later by testing on real data instead of guessing.

Folder (one per trading day, next to the code so it is easy to find and copy):

    macd_tolerance_data/<YYYY-MM-DD>/
        README.txt                     what every column means
        picks.json                     the day's trending picks (auto mode), when they were made
        bars_15m/<SYMBOL>.csv          one row per closed live bar: OHLCV + every indicator + the MACD cross
                                       analysis (gap, prev gap, steepness, cross flag) + what the system did
        ticks/<SYMBOL>.csv             every tick received (time, last price, cumulative volume, last qty)
        signals_and_actions.csv        every MACD signal and what happened to it (bought/sold/skipped and why)
        official_15m/<SYMBOL>.csv      after the close: Angel One's own bars with the same analysis columns, so the
                                       tick-built live bars can be compared with, or replaced by, the official ones
        live_vs_official.csv           per stock: how many bars differ and by how much, and crosses that disagree

Nothing here is read by the trading logic; a failure to write is logged and never stops trading.
"""
from __future__ import annotations

import csv
import json
import logging
import time as _time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backend.features import indicators as ind
from backend.strategies.intraday.macd_only import macd_cross_masks

log = logging.getLogger(__name__)

OHLCV = ["open", "high", "low", "close", "volume"]
FEATURES = ["ema_9", "ema_20", "ema_50", "ema_200", "rsi_14", "mfi_14", "bb_mid", "bb_upper", "bb_lower", "bb_width",
            "atr_14", "plus_di", "minus_di", "adx_14", "supertrend", "supertrend_dir", "vwap", "or_high", "or_low",
            "or_established", "regime", "avg_volume", "prior_trend"]
MACD_COLUMNS = ["ema_12", "ema_26", "macd", "macd_signal", "macd_hist", "prev_macd", "prev_macd_signal", "gap",
                "prev_gap", "gap_change", "gap_pct_of_price", "gap_in_atr", "cross", "bars_since_cross"]
DECISION = ["signal", "status", "reject_reason", "action", "holding_after", "trend_score", "pick_rank", "logged_at"]
BAR_FIELDS = ["source", "bar_start", "bar_end", "tick_count"] + OHLCV + MACD_COLUMNS + FEATURES + DECISION
TICK_FIELDS = ["ts", "ltp", "cum_volume", "last_qty"]
SIGNAL_FIELDS = ["logged_at", "bar_start", "symbol", "strategy", "side", "timeframe", "price", "status", "reject_reason", "action"]
FLUSH_EVERY_SECONDS = 5.0

README = """MACD tolerance research data - {day}  (timeframe {tf})
=============================================================

Purpose: decide the MACD/signal-line cross tolerance (how far the MACD line must be above/below the signal line
before a signal counts) by testing candidate values on this data. The live system used tolerance 0:
BUY when prev macd <= prev signal and macd > signal; SELL is the mirror.

bars_{tf}/<SYMBOL>.csv   one row per CLOSED bar (source=live: built from ticks; source=backfill: bars of the day
                         that closed before the stock was picked/ready, rebuilt from the same series)
  bar_start, bar_end     bucket times (IST); a signal is stamped with bar_start of the bar whose close completes the cross
  tick_count             ticks that built the bar (live only)
  open..volume           the bar
  ema_12, ema_26         exponential averages of close (adjust=False, the same as the system and TradingView)
  macd                   ema_12 - ema_26
  macd_signal            9-period EMA of macd
  macd_hist              macd - macd_signal
  prev_macd, prev_macd_signal   the same two lines one bar earlier
  gap, prev_gap          macd - macd_signal on this and the previous bar (the cross happens when its sign flips)
  gap_change             gap - prev_gap (how steeply the lines are moving apart)
  gap_pct_of_price       gap / close * 100
  gap_in_atr             gap / atr_14
  cross                  BULL / BEAR on the bar where the zero-tolerance cross completed, else empty
  bars_since_cross       bars since the last cross of either kind (0 on the cross bar)
  ema_9 ... prior_trend  every other indicator the system computes (rsi, mfi, bollinger, atr, adx, supertrend, vwap ...)
  signal                 BUY / SELL if the system's MACD strategy fired on this bar
  status, reject_reason, action   what the system did with that signal (bought / sold / skipped and why)
  holding_after          1 if a long position in this stock was open after the bar was processed
  trend_score, pick_rank the stock's score and rank in today's trending list (auto mode)
  logged_at              wall-clock time the row was written

ticks/<SYMBOL>.csv       every tick of the day for the listed stocks (from the time the stock was on the list)
signals_and_actions.csv  every signal and the action taken, including carried-over 15:15 signals at the next open
official_{tf}/<SYMBOL>.csv   Angel One's official bars for the day, written after the close, with the same MACD columns
                         (computed on the full official series). Use these to test tolerance on clean bars.
live_vs_official.csv     per stock: bars compared, bars whose close differs, largest close difference, and the
                         crosses present in one series but not the other.

Notes: the list is normally picked before the open, so ticks are recorded from 09:15. A stock that joins the list
later (a late restart, a hand-edited list) has no ticks before that, but its bars from 09:15 are in bars_{tf} (source=backfill). The first {warm} bars of every stock come from warm-up history, so MACD is fully warmed up.
"""


def _clean(v):
    """CSV cell: NaN/None -> empty, numpy types -> python, bools -> 0/1."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return "" if v != v else float(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


def analyse(feat: pd.DataFrame) -> pd.DataFrame:
    """The MACD cross analysis columns for every bar of a feature frame (must hold ts, close, macd, macd_signal,
    macd_hist and atr_14). Pure; also used on the official bars after the close."""
    close = feat["close"].astype(float)
    macd = feat["macd"].to_numpy(dtype=float)
    sig = feat["macd_signal"].to_numpy(dtype=float)
    bull, bear = macd_cross_masks(macd, sig)
    gap = macd - sig
    prev_gap = np.roll(gap, 1)
    prev_gap[0] = np.nan
    atr = feat["atr_14"].to_numpy(dtype=float) if "atr_14" in feat.columns else np.full(len(feat), np.nan)
    since = np.full(len(feat), np.nan)
    last = None
    for i in range(len(feat)):
        if bull[i] or bear[i]:
            last = i
        if last is not None:
            since[i] = i - last
    out = pd.DataFrame({
        "ema_12": ind.ema(close, 12).to_numpy(), "ema_26": ind.ema(close, 26).to_numpy(),
        "macd": macd, "macd_signal": sig, "macd_hist": feat["macd_hist"].to_numpy(dtype=float),
        "prev_macd": np.concatenate([[np.nan], macd[:-1]]), "prev_macd_signal": np.concatenate([[np.nan], sig[:-1]]),
        "gap": gap, "prev_gap": prev_gap, "gap_change": gap - prev_gap,
        "gap_pct_of_price": gap / close.to_numpy() * 100.0,
        "gap_in_atr": np.where(atr > 0, gap / np.where(atr > 0, atr, 1.0), np.nan),
        "cross": np.where(bull, "BULL", np.where(bear, "BEAR", "")), "bars_since_cross": since})
    out.index = feat.index
    return out


class MacdRecorder:
    def __init__(self, root: Path, timeframe: str, day: date, warmup_bars: int = 60):
        self.timeframe = timeframe
        self.day = day
        self.dir = Path(root) / day.isoformat()
        self.warmup_bars = warmup_bars
        self._seen: dict[str, set[str]] = {}
        self._ticks: dict[str, object] = {}
        self._tick_writers: dict[str, csv.writer] = {}
        self._signals = None
        self._signals_writer = None
        self._decisions: dict[tuple[str, str], dict] = {}
        self._last_flush = _time.monotonic()
        self.symbols: set[str] = set()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "README.txt").write_text(README.format(day=day.isoformat(), tf=timeframe, warm=warmup_bars),
                                                 encoding="utf-8")
        except OSError:
            log.exception("could not create the research folder")

    # ------------------------------------------------------------------ helpers
    def _open_csv(self, path: Path, fields: list[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        fh = open(path, "a", newline="", encoding="utf-8")
        w = csv.writer(fh)
        if new:
            w.writerow(fields)
        return fh, w

    def _seen_bars(self, symbol: str) -> set[str]:
        if symbol not in self._seen:
            seen: set[str] = set()
            path = self.dir / f"bars_{self.timeframe}" / f"{symbol}.csv"
            if path.exists():
                try:
                    seen = set(pd.read_csv(path, usecols=["bar_start"])["bar_start"].astype(str))
                except Exception:  # noqa: BLE001 - a damaged file just means a few rows may repeat
                    log.exception("could not read the existing bar file", extra={"data": {"symbol": symbol}})
            self._seen[symbol] = seen
        return self._seen[symbol]

    # ------------------------------------------------------------------ ticks
    def record_tick(self, tick) -> None:
        try:
            w = self._tick_writers.get(tick.symbol)
            if w is None:
                fh, w = self._open_csv(self.dir / "ticks" / f"{tick.symbol}.csv", TICK_FIELDS)
                self._ticks[tick.symbol], self._tick_writers[tick.symbol] = fh, w
                self.symbols.add(tick.symbol)
            w.writerow([tick.ts.isoformat(), tick.ltp, "" if tick.cum_volume is None else tick.cum_volume,
                        "" if tick.last_qty is None else tick.last_qty])
            if _time.monotonic() - self._last_flush > FLUSH_EVERY_SECONDS:
                self.flush()
        except Exception:  # noqa: BLE001 - recording must never disturb trading
            log.exception("could not record tick")

    def flush(self) -> None:
        self._last_flush = _time.monotonic()
        for fh in list(self._ticks.values()) + ([self._signals] if self._signals else []):
            try:
                fh.flush()
            except OSError:
                pass

    # ------------------------------------------------------------------ signals / decisions
    def note_decision(self, symbol: str, bar_ts: datetime, strategy: str, side: str, timeframe: str, price: float,
                      status: str, reject_reason: str | None, action: str) -> None:
        """What the system did with a signal. Kept for the bar row and appended to signals_and_actions.csv."""
        try:
            now = datetime.now(bar_ts.tzinfo).isoformat(timespec="seconds")
            self._decisions[(symbol, bar_ts.isoformat())] = {"signal": side, "status": status,
                                                             "reject_reason": reject_reason or "", "action": action}
            if self._signals is None:
                self._signals, self._signals_writer = self._open_csv(self.dir / "signals_and_actions.csv", SIGNAL_FIELDS)
            self._signals_writer.writerow([now, bar_ts.isoformat(), symbol, strategy, side, timeframe, price, status,
                                           reject_reason or "", action])
            self._signals.flush()
        except Exception:  # noqa: BLE001
            log.exception("could not record signal decision")

    # ------------------------------------------------------------------ bars
    def record_bars(self, symbol: str, feat: pd.DataFrame, only_day: bool, source: str,
                    live_candle=None, holding: bool = False, trend_score: float | None = None,
                    pick_rank: int | None = None) -> int:
        """Append rows for the bars of `feat` (a full feature frame, warm-up included). With `only_day` every bar
        dated today is written (backfill); otherwise just the newest bar. Bars already in the file are skipped."""
        try:
            seen = self._seen_bars(symbol)
            ana = analyse(feat)
            idx = [i for i in range(len(feat)) if feat["ts"].iloc[i].date() == self.day] if only_day else [len(feat) - 1]
            rows = []
            for i in idx:
                row = feat.iloc[i]
                start = pd.Timestamp(row["ts"])
                key = start.isoformat()
                if key in seen:
                    continue
                dec = self._decisions.get((symbol, key), {})
                rec = {"source": source, "bar_start": key, "bar_end": "", "tick_count": ""}
                if live_candle is not None and pd.Timestamp(live_candle.start) == start:
                    rec["bar_end"], rec["tick_count"] = live_candle.end.isoformat(), live_candle.tick_count
                for c in OHLCV + FEATURES:
                    rec[c] = row.get(c)
                for c in MACD_COLUMNS:
                    rec[c] = ana[c].iloc[i]
                rec.update({"signal": dec.get("signal", ""), "status": dec.get("status", ""),
                            "reject_reason": dec.get("reject_reason", ""), "action": dec.get("action", ""),
                            "holding_after": int(holding), "trend_score": trend_score, "pick_rank": pick_rank,
                            "logged_at": datetime.now().isoformat(timespec="seconds")})
                rows.append((key, rec))
            if not rows:
                return 0
            fh, w = self._open_csv(self.dir / f"bars_{self.timeframe}" / f"{symbol}.csv", BAR_FIELDS)
            with fh:
                for key, rec in rows:
                    w.writerow([_clean(rec.get(c)) for c in BAR_FIELDS])
                    seen.add(key)
            self.symbols.add(symbol)
            return len(rows)
        except Exception:  # noqa: BLE001
            log.exception("could not record bar", extra={"data": {"symbol": symbol}})
            return 0

    def save_picks(self, picks: list[dict], picked_at: datetime) -> None:
        try:
            (self.dir / "picks.json").write_text(json.dumps({"picked_at": picked_at.isoformat(), "picks": picks}, indent=2),
                                                 encoding="utf-8")
        except OSError:
            log.exception("could not save picks")

    # ------------------------------------------------------------------ end of day
    def save_official(self, symbol: str, feat: pd.DataFrame) -> dict | None:
        """Write today's official bars (with MACD analysis, computed on the whole official series) and compare them
        with the live ones. Returns the comparison row."""
        try:
            ana = analyse(feat)
            day_idx = [i for i in range(len(feat)) if feat["ts"].iloc[i].date() == self.day]
            if not day_idx:
                return None
            path = self.dir / f"official_{self.timeframe}" / f"{symbol}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            fields = ["bar_start"] + OHLCV + MACD_COLUMNS + FEATURES
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(fields)
                for i in day_idx:
                    row = feat.iloc[i]
                    cells = [pd.Timestamp(row["ts"]).isoformat()] + [row.get(c) for c in OHLCV] + \
                            [ana[c].iloc[i] for c in MACD_COLUMNS] + [row.get(c) for c in FEATURES]
                    w.writerow([_clean(c) for c in cells])
            live_path = self.dir / f"bars_{self.timeframe}" / f"{symbol}.csv"
            if not live_path.exists():
                return None
            live = pd.read_csv(live_path)
            off = pd.read_csv(path)
            m = live.merge(off, on="bar_start", suffixes=("_live", "_off"))
            if m.empty:
                return None
            diff = (m["close_live"] - m["close_off"]).abs()
            live_x = set(m.loc[m["cross_live"].fillna("") != "", "bar_start"])
            off_x = set(m.loc[m["cross_off"].fillna("") != "", "bar_start"])
            return {"symbol": symbol, "bars_compared": len(m), "bars_close_differs": int((diff > 1e-9).sum()),
                    "max_close_diff": round(float(diff.max()), 4), "max_macd_diff": round(float((m["macd_live"] - m["macd_off"]).abs().max()), 4),
                    "crosses_live": len(live_x), "crosses_official": len(off_x),
                    "crosses_only_live": ";".join(sorted(live_x - off_x)), "crosses_only_official": ";".join(sorted(off_x - live_x))}
        except Exception:  # noqa: BLE001
            log.exception("could not save official bars", extra={"data": {"symbol": symbol}})
            return None

    def save_comparison(self, rows: list[dict]) -> None:
        rows = [r for r in rows if r]
        if not rows:
            return
        try:
            pd.DataFrame(rows).to_csv(self.dir / "live_vs_official.csv", index=False)
        except OSError:
            log.exception("could not save the live-vs-official comparison")

    def close(self) -> None:
        for fh in list(self._ticks.values()) + ([self._signals] if self._signals else []):
            try:
                fh.close()
            except OSError:
                pass
        self._ticks.clear()
        self._tick_writers.clear()
        self._signals = None
