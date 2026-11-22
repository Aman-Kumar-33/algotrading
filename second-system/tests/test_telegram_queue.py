"""Telegram messages go out one at a time, in order, and a "too many requests" answer is waited out instead of losing the message
(200 stocks can close a candle with dozens of signals at once).

Run from second-system/:  python -m pytest tests -q
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.notify import telegram as tg  # noqa: E402


def test_a_burst_of_messages_is_sent_in_order_by_one_sender(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(tg, "MIN_GAP_SECONDS", 0.01)
    sent, threads = [], set()

    def fake(text):
        import threading
        sent.append(text)
        threads.add(threading.current_thread().name)
        return True, "sent"
    monkeypatch.setattr(tg, "send_sync", fake)
    for i in range(30):
        tg.notify(f"m{i}")
    deadline = time.time() + 5
    while len(sent) < 30 and time.time() < deadline:
        time.sleep(0.02)
    assert sent == [f"m{i}" for i in range(30)] and threads == {"telegram-notify"}


def test_a_429_is_waited_out_and_the_message_is_then_delivered(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    calls = []

    class Ok:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"ok": True}).encode()

    def fake_urlopen(req, timeout=0):
        calls.append(time.time())
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, io.BytesIO(json.dumps({"ok": False, "parameters": {"retry_after": 1}}).encode()))
        return Ok()
    monkeypatch.setattr(tg.urllib.request, "urlopen", fake_urlopen)
    ok, detail = tg.send_sync("hello")
    assert ok and len(calls) == 2 and calls[1] - calls[0] >= 1.0


def test_trade_messages_name_the_stock_side_quantity_timeframe_and_times():
    sig = tg.format_signal("EICHERMOT", "macd_only", "BUY", "5m", "2026-11-20 12:45", 7210.5, "why", "BOUGHT 20", "PAPER")
    assert "Stock: EICHERMOT" in sig and "Timeframe: 5m" in sig and "12:45 - 12:50" in sig and "order at 12:50" in sig
    buy = tg.format_entry("EICHERMOT", "macd_only", "BUY", 20, 7210.5, "PAPER", "2026-11-20 12:50:00", "5m")
    assert "BUY - PAPER" in buy and "Stock: EICHERMOT" in buy and "Quantity: 20" in buy and "Timeframe: 5m" in buy and "Time: 2026-11-20 12:50:00" in buy
    sell = tg.format_exit("EICHERMOT", "macd_only", "BUY", 20, 7250.0, 7210.5, 790, 95, 695, "SIGNAL", "PAPER",
                          "2026-11-21 10:05:00", "5m", "2026-11-20 12:50:00")
    assert sell.startswith("SELL - PAPER") and "Quantity: 20" in sell and "Timeframe: 5m" in sell
    assert "Bought at: 2026-11-20 12:50:00" in sell and "Time: 2026-11-21 10:05:00" in sell and "+0.48%" in sell
