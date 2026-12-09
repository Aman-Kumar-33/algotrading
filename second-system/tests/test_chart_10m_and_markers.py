"""10m chart timeframe, the open-position IN marker data and the rule caption of the stock chart (all 3 systems share this code).

Run from second-system/:  python -m pytest tests/test_chart_10m_and_markers.py -q
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.analytics import dashboard_data as dd  # noqa: E402
from backend.core.clock import IST  # noqa: E402
from backend.core.config import load_settings  # noqa: E402
from backend.data import chart_history as ch  # noqa: E402
from test_chart_history import DAYS, NOW, _bars, _cache, _no_fetch, _settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_10m_is_a_chart_timeframe_with_its_own_fetch_window():
    assert ch.TF_MINUTES["10m"] == 10 and ch.FETCH_DAYS["10m"] > 0


def test_10m_bars_align_to_the_open_and_the_closing_buckets_are_kept():
    b5 = _bars(DAYS[:1], 5)
    out = ch.resample(b5, 10)
    starts = [t.strftime("%H:%M") for t in out["ts"]]
    assert starts[:4] == ["09:15", "09:25", "09:35", "09:45"]                 # the same 10m bars the strategy builds (09:25, 09:35 ... closes)
    assert starts[-2:] == ["15:15", "15:25"]                                  # closing buckets count as complete
    first = b5.iloc[:2]
    assert out["open"].iloc[0] == first["open"].iloc[0] and out["close"].iloc[0] == first["close"].iloc[-1]
    assert out["high"].iloc[0] == first["high"].max() and out["low"].iloc[0] == first["low"].min()
    assert out["volume"].iloc[0] == first["volume"].sum()


def test_a_10m_chart_is_built_from_the_cached_5m_series_without_fetching(tmp_path):
    s, _ = _settings(tmp_path)
    _cache(s, "SBIN", "5m", _bars(DAYS, 5))
    out = ch.chart_history(s, "SBIN", "10m", 1000, now=NOW, fetch=_no_fetch)
    assert out is not None and sorted({t.date() for t in out["ts"]}) == [d.date() for d in DAYS]
    assert out["ts"].is_monotonic_increasing and not out["ts"].duplicated().any()
    assert {t.minute % 10 for t in out["ts"] if t.hour != 15} == {5}          # 09:15, 09:25 ... -> every start is :x5


def test_a_cached_10m_series_is_used_as_is(tmp_path):
    s, _ = _settings(tmp_path)
    _cache(s, "SBIN", "10m", ch.resample(_bars(DAYS, 5), 10))
    out = ch.chart_history(s, "SBIN", "10m", 60, now=NOW, fetch=_no_fetch)
    assert len(out) == 60 and out["ts"].iloc[-1].date() == DAYS[-1].date()


def test_the_other_timeframes_are_built_exactly_as_before(tmp_path):
    s, _ = _settings(tmp_path)
    _cache(s, "SBIN", "15m", _bars(DAYS, 15))
    for tf in ("30m", "1h"):
        out = ch.chart_history(s, "SBIN", tf, 1000, now=NOW, fetch=_no_fetch)
        assert sorted({t.date() for t in out["ts"]}) == [d.date() for d in DAYS]
    assert [t.strftime("%H:%M") for t in ch.resample(_bars(DAYS[:1], 15), 30)["ts"]][:3] == ["09:15", "09:45", "10:15"]


def test_the_chart_gets_the_open_position_of_that_stock_only(tmp_path):
    s, _ = _settings(tmp_path)
    state = s.paths.live_data / "state"
    state.mkdir(parents=True, exist_ok=True)
    pos = [{"symbol": "JPL", "side": "BUY", "qty": 178, "entry_price": 1403.4, "opened_at": "2026-12-08T13:55:00+05:30",
            "stop_loss": 1381.6, "strategy_id": "sys3_exit4tf", "carried": False, "product": "CNC", "initial_risk": 21.8},
           {"symbol": "ITC", "side": "BUY", "qty": 10, "entry_price": 400.0, "opened_at": "2026-12-08T09:25:00+05:30",
            "stop_loss": 390.0, "strategy_id": "sys3_exit4tf", "carried": True}]
    (state / "open_positions_paper.json").write_text(json.dumps(pos), encoding="utf-8")
    got = dd.chart_open_positions(s, "paper", "JPL")
    assert [p["symbol"] for p in got] == ["JPL"] and got[0]["opened_at"] == "2026-12-08T13:55:00+05:30" and got[0]["entry_price"] == 1403.4
    assert "initial_risk" not in got[0]
    assert dd.chart_open_positions(s, "paper", "TCS") == []
    assert dd.chart_open_positions(s, "live", "JPL") == []                      # no file for that mode


def test_the_chart_caption_states_each_systems_own_rule():
    sys3 = dd.chart_rules(load_settings(ROOT / "config" / "settings_sys3_exit4tf.yaml"))
    assert "10m close" in sys3 and "1m, 3m, 5m, 10m" in sys3 and "EXIT" in sys3
    base = dd.chart_rules(load_settings(ROOT / "config" / "settings.yaml"))
    sys5 = dd.chart_rules(load_settings(ROOT / "config" / "settings_sys5_mfi_bounce.yaml"))
    assert base and sys5 and "10m close" not in base and "10m close" not in sys5


def test_a_finished_trade_row_carries_the_profit_before_costs():
    t = dd.with_returns({"entry_price": 100.0, "exit_price": 101.0, "qty": 10, "pnl_gross": 10.0, "costs": 4.0, "pnl_net": 6.0,
                         "entry_ts": "2026-12-08T09:25:00+05:30", "exit_ts": "2026-12-08T10:00:00+05:30"})
    assert t["pnl_gross"] == 10.0 and t["gross_return_pct"] == 1.0 and t["return_pct"] == 0.6


class _NoAngel:
    """The chart must never reach for the broker in a test (the cached bars are older than today's real clock)."""
    def fetch(self, *_a, **_k):
        return None

    def refresh_in_background(self, *_a, **_k):
        return None


def test_the_candles_endpoint_returns_open_positions_and_a_10m_chart(tmp_path, monkeypatch):
    """The real HTTP handler on a spare port, with a throw-away data folder: /api/candles?timeframe=10m ... carries `open_positions` and `rules`."""
    from backend.api.dashboard_server import make_server
    from backend.storage import db
    monkeypatch.setattr(ch, "_fetcher", _NoAngel())
    s, _ = _settings(tmp_path)
    (s.paths.live_data / "state").mkdir(parents=True, exist_ok=True)
    db.init_db(s.paths.db_file).close()
    _cache(s, "SBIN", "5m", _bars(DAYS, 5))
    _cache(s, "SBIN", "15m", _bars(DAYS, 15))
    (s.paths.live_data / "state" / "open_positions_paper.json").write_text(json.dumps([
        {"symbol": "SBIN", "side": "BUY", "qty": 5, "entry_price": 1010.0, "opened_at": "2026-11-17T14:55:00+05:30", "stop_loss": 990.0,
         "strategy_id": "macd_cross", "carried": False}]), encoding="utf-8")
    srv = make_server(s, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        for tf in ("10m", "15m"):
            d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/candles?symbol=SBIN&timeframe={tf}&mode=paper&limit=60", timeout=30))
            assert d["candles"], tf
            assert [p["symbol"] for p in d["open_positions"]] == ["SBIN"], tf
            assert "rules" in d["context"] and "trades" in d and "signals" in d
        ten = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/candles?symbol=SBIN&timeframe=10m&mode=paper&limit=60", timeout=30))
        assert {c["ts"][14:16] for c in ten["candles"] if not c["ts"][11:13] == "15"} <= {"15", "25", "35", "45", "55", "05"}
    finally:
        srv.shutdown()
