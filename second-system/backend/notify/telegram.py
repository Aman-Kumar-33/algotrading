"""Telegram alerts on every entry/exit. Reads TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID from the environment
(.env) - a no-op (logged once) if either is unset, never raises into the caller.

Sending happens on a background thread: the trading loop is single-threaded asyncio, and a slow Telegram
round-trip (two real timeouts were logged on 2026-11-11) used to freeze tick handling for up to 5 seconds.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)
_warned = False
_label = ""   # e.g. "5M": a second system's messages are tagged so they can't be mistaken for the main system's
ATTEMPTS = 3
TIMEOUT_SECONDS = 10
MIN_GAP_SECONDS = 1.1        # Telegram allows about one message per second to a chat; with 200 stocks a candle close can fire dozens at once
MAX_RETRY_AFTER = 60         # longest wait honoured when Telegram answers "too many requests"
_queue: "queue.Queue[str]" = queue.Queue()
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()


def _credentials() -> tuple[str | None, str | None]:
    # .env is loaded lazily by backend.core.secrets; call it here so a script that never logs in to the
    # broker (the dashboard, a test) still finds the Telegram settings.
    from backend.core.secrets import load_env
    load_env()
    return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() or None, os.environ.get("TELEGRAM_CHAT_ID", "").strip() or None


def set_label(label: str) -> None:
    global _label
    _label = (label or "").strip()


def send_sync(text: str) -> tuple[bool, str]:
    """Send one message, retrying on transient errors. Returns (ok, detail) - used by the connection test."""
    token, chat_id = _credentials()
    if _label:
        text = f"[{_label}] {text}"
    if not token or not chat_id:
        return False, "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set in .env"
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
    detail = ""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=TIMEOUT_SECONDS) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if body.get("ok"):
                return True, "sent"
            detail = f"Telegram rejected the message: {body.get('description')}"
            break   # a rejection (bad token / chat id) won't fix itself on retry
        except urllib.error.HTTPError as exc:
            detail = repr(exc)
            if exc.code == 429:   # "too many requests": Telegram says how long to wait - wait, then try again (not lost)
                try:
                    wait = float(json.loads(exc.read().decode("utf-8")).get("parameters", {}).get("retry_after", 5))
                except Exception:  # noqa: BLE001
                    wait = 5.0
                time.sleep(min(max(wait, 1.0), MAX_RETRY_AFTER) + 0.5)
        except Exception as exc:  # noqa: BLE001 - network hiccup; try again
            detail = repr(exc)
    return False, detail


def _send_loop() -> None:
    """One sender for the whole process: messages go out in the order they were made, about one a second, so a burst of
    signals (many stocks closing a candle together) is queued instead of being thrown at Telegram all at once and refused."""
    while True:
        text = _queue.get()
        try:
            ok, detail = send_sync(text)
            if not ok:
                log.error("telegram notify failed", extra={"data": {"error": detail}})
        except Exception:  # noqa: BLE001 - the sender must never die
            log.exception("telegram sender error")
        time.sleep(MIN_GAP_SECONDS)


def notify(text: str) -> None:
    """Fire-and-forget: returns immediately, the message is queued and sent (with retries) by a daemon thread."""
    global _warned, _worker
    token, chat_id = _credentials()
    if not token or not chat_id:
        if not _warned:
            log.warning("Telegram not configured (TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID unset) - alerts disabled")
            _warned = True
        return
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_send_loop, name="telegram-notify", daemon=True)
            _worker.start()
    _queue.put(text)


def _money(x: float) -> str:
    return f"Rs {x:,.2f}"


def format_entry(symbol: str, strategy: str, side: str, qty: int, price: float, mode: str, when: str,
                 timeframe: str = "") -> str:
    return (f"{'BUY' if side == 'BUY' else 'SELL'} - {mode}\n"
            f"Stock: {symbol}\n"
            f"Strategy: {strategy}\n"
            + (f"Timeframe: {timeframe}\n" if timeframe else "") +
            f"Side: {side}\n"
            f"Quantity: {qty}\n"
            f"Price: {_money(price)}\n"
            f"Total {'buy' if side == 'BUY' else 'sell'} value: {_money(qty * price)}\n"
            f"P&L: - (position opened)\n"
            f"Time: {when}")


def format_exit(symbol: str, strategy: str, side: str, qty: int, price: float, entry_price: float,
                pnl_gross: float, costs: float, pnl_net: float, reason: str, mode: str, when: str,
                timeframe: str = "", bought_at: str = "") -> str:
    exit_side = "SELL" if side == "BUY" else "BUY"
    pct = f" ({100 * pnl_net / (entry_price * qty):+.2f}% of the money invested)" if entry_price and qty else ""
    return (f"{exit_side} - {mode}\n"
            f"Stock: {symbol}\n"
            f"Strategy: {strategy}\n"
            + (f"Timeframe: {timeframe}\n" if timeframe else "") +
            f"Side: {exit_side} (closing {side})\n"
            f"Quantity: {qty}\n"
            f"Price: {_money(price)}  (entry {_money(entry_price)})\n"
            f"Total {'sell' if exit_side == 'SELL' else 'buy'} value: {_money(qty * price)}\n"
            f"P&L: {pnl_net:+,.2f} net  ({pnl_gross:+,.2f} gross - {costs:,.2f} charges){pct}\n"
            f"Exit reason: {reason}\n"
            + (f"Bought at: {bought_at}\n" if bought_at else "") +
            f"Time: {when}")


def format_startup(what: str, mode: str, timeframe: str, strategy: str, capital: float, min_pct: float,
                   max_pct: float, max_open: int, stocks: list[str], source: str, when: str,
                   unlimited: bool = False, delivery: bool = False) -> str:
    listing = ", ".join(stocks) if stocks else "none yet - the list is made after the close for the next session (if missing: picked before the open); trading from 09:15"
    return (f"{what} STARTED - {mode}\n"
            f"Strategy: {strategy} ({timeframe})\n"
            + (f"Capital: unlimited (trade size measured on {_money(capital)})\n" if unlimited else f"Capital: {_money(capital)}\n") +
            (f"Delivery: no square-off, positions are held until the MACD sell; delivery charges on every trade\n" if delivery else "") +
            f"Trade size: {min_pct:.0%} to {max_pct:.0%} of capital (system decides), "
            f"{f'max {max_open} open positions' if max_open else ('no limit on open positions' if unlimited else 'no limit on open positions (free cash decides)')}\n"
            f"Stocks ({source}): {listing}\n"
            f"Time: {when}")


def format_picks(mode: str, timeframe: str, picks: list[dict], when: str) -> str:
    lines = [f"{p['rank']}. {p['symbol']}  score {p['score']:.0f}  {p.get('crosses_per_session', 0):.1f} crosses/day  "
             f"MACD {p.get('net_return_pct', 0):+.1f}%  today {p.get('pct_change', 0):+.1f}%" for p in picks]
    return (f"TRENDING STOCKS PICKED - {mode}\n"
            f"Only these will be bought today ({timeframe} MACD):\n" + "\n".join(lines) + f"\nTime: {when}")


def format_signal(symbol: str, strategy: str, side: str, timeframe: str, bar_start: str, close: float,
                  reason: str, action: str, mode: str, live: bool = False) -> str:
    """One MACD signal, whether or not it led to a trade - `action` says what the system did with it."""
    cross = "bullish cross (MACD above signal)" if side == "BUY" else "bearish cross (MACD below signal)"
    candle = f"Candle: {bar_start} IST"
    try:   # the candle is named by its START; the signal exists, and the order is placed, when it CLOSES
        from datetime import datetime, timedelta
        from backend.core.timeframes import minutes
        start = datetime.strptime(bar_start[:16], "%Y-%m-%d %H:%M")
        end = start + timedelta(minutes=minutes(timeframe))
        candle = f"Candle: {start:%Y-%m-%d %H:%M} - {end:%H:%M} IST ({timeframe}), signal and order at {end:%H:%M}"
    except Exception:  # noqa: BLE001 - an odd timeframe or time text must never stop the message
        pass
    return (f"{side} SIGNAL - {mode}\n"
            f"Stock: {symbol}\n"
            f"Strategy: {strategy}\n"
            f"Timeframe: {timeframe}\n"
            f"Signal: MACD {cross}\n"
            + (f"Time: {bar_start} IST, live price {_money(close)}\n" if live else
               f"{candle}, closed at {_money(close)}\n") +
            f"Detail: {reason}\n"
            f"Action: {action}")
