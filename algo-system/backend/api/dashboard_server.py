"""Minimal dashboard HTTP server - stdlib only, no new runtime dependency, since this only needs to serve
a handful of small JSON endpoints plus three static files to one local browser tab. Binds to 127.0.0.1 -
not meant for concurrent users or the open internet.

Routes:
  GET  /, /*                                 -> the static React build (frontend/dashboard-react/dist)
  GET  /api/overview                         -> capital + paper/live aggregate + TODAY-only metrics
  GET  /api/daily_pnl?mode=paper|live&days=30 -> net P&L grouped by calendar day
  GET  /api/strategies                       -> per-strategy backtest/paper/live metrics + status
  GET  /api/ensemble?mode=paper|live         -> saved ensemble weights/history
  GET  /api/positions?mode=paper|live        -> open positions + live ltp/unrealized_pnl
  GET  /api/status                           -> {paper: {...}, live: {...}, capital: {...}}
  GET  /api/market_status                    -> {state, is_open, ts}
  GET  /api/trades?mode=paper|live&limit=500 -> raw closed-trade rows from the DB
  GET  /api/backtests                        -> list of available backtest runs (picker metadata)
  GET  /api/backtests/<kind>/<id>            -> full run detail: summary, metrics, equity curve, folds
  GET  /api/strategy_equity?id=&mode=paper|live -> that strategy's live/paper equity curve from the DB
  GET  /api/candles?symbol=&timeframe=5m&limit=300&mode= -> OHLC candles + chart-pattern annotations + trade markers
  GET  /api/events?mode=paper|live&since=    -> parsed log lines newer than `since` (drives animation)
  GET  /api/logs?source=run_trading_paper&lines=200
  POST /api/paper/start {symbols?}  | /api/paper/stop
  POST /api/live/start {confirm: "I_ACCEPT_REAL_MONEY_RISK", symbols?}  | /api/live/stop
"""
from __future__ import annotations

import json
import mimetypes
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from backend.analytics import backtest_views as bv
from backend.analytics import chart_annotations as ca
from backend.analytics import dashboard_data as dd
from backend.core.config import Settings
from backend.execution import process_control as pc
from backend.features.pipeline import build_features

if getattr(sys, "frozen", False):
    # PyInstaller onefile: the frontend's static files are bundled and extracted to this temp dir -
    # read-only assets, so re-extracting on every run (losing nothing) is the right tradeoff, unlike
    # config/data/logs which stay next to the exe (see backend/core/config.py).
    FRONTEND_DIR = Path(sys._MEIPASS) / "frontend" / "dashboard-react" / "dist"
else:
    FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dashboard-react" / "dist"
LIVE_CONFIRM_PHRASE = "I_ACCEPT_REAL_MONEY_RISK"


def _send_json(handler: BaseHTTPRequestHandler, payload, status: int = 200) -> None:
    body = json.dumps(payload, default=str).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_static(handler: BaseHTTPRequestHandler, path: Path) -> None:
    if not path.is_file():
        return _send_json(handler, {"error": "not found"}, 404)
    body = path.read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _resolve_static(url_path: str) -> Path | None:
    """Any file under the built React app, traversal-guarded - needed because Vite's build emits hashed
    asset filenames under assets/, unlike the old 3-file hand-written frontend. Falls back to index.html
    for any unknown path (no router yet, but safe for a future client-side one)."""
    rel = url_path.lstrip("/") or "index.html"
    candidate = (FRONTEND_DIR / rel).resolve()
    try:
        candidate.relative_to(FRONTEND_DIR.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        candidate = FRONTEND_DIR / "index.html"
    return candidate


def make_handler(settings: Settings) -> type[BaseHTTPRequestHandler]:
    db_lock = threading.Lock()

    def with_db(fn):
        conn = sqlite3.connect(str(settings.paths.db_file))
        conn.row_factory = sqlite3.Row
        try:
            with db_lock:
                return fn(conn)
        finally:
            conn.close()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass   # quiet - the dashboard polls every few seconds, don't spam stdout

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path, qs = parsed.path, parse_qs(parsed.query)
            if not path.startswith("/api/"):
                target = _resolve_static(path)
                return _send_json(self, {"error": "forbidden"}, 403) if target is None else _send_static(self, target)
            try:
                if path == "/api/overview":
                    return _send_json(self, with_db(lambda conn: dd.overview(settings, conn)))
                if path == "/api/strategies":
                    return _send_json(self, with_db(lambda conn: dd.strategy_rows(settings, conn)))
                if path == "/api/ensemble":
                    return _send_json(self, dd.ensemble_weights(settings, qs.get("mode", ["paper"])[0]))
                if path == "/api/positions":
                    mode = qs.get("mode", ["paper"])[0]
                    return _send_json(self, with_db(lambda conn: dd.positions_with_pnl(settings, conn, mode)))
                if path == "/api/status":
                    return _send_json(self, {"paper": pc.status(settings, "paper"), "live": pc.status(settings, "live"),
                                             "capital": dd.load_capital(settings)})
                if path == "/api/market_status":
                    return _send_json(self, dd.market_status(settings))
                if path == "/api/trades":
                    mode = qs.get("mode", ["paper"])[0]
                    limit = int(qs.get("limit", ["500"])[0])
                    return _send_json(self, with_db(lambda conn: dd.db_trade_rows(conn, mode, limit)))
                if path == "/api/backtests":
                    return _send_json(self, bv.list_backtest_runs(settings))
                if path.startswith("/api/backtests/"):
                    parts = [p for p in path.split("/")[3:] if p]
                    if len(parts) != 2:
                        return _send_json(self, {"error": "not found"}, 404)
                    kind, run_id = parts
                    try:
                        return _send_json(self, bv.backtest_run_detail(settings, kind, run_id))
                    except FileNotFoundError as exc:
                        return _send_json(self, {"error": str(exc)}, 404)
                    except ValueError as exc:
                        return _send_json(self, {"error": str(exc)}, 400)
                if path == "/api/daily_pnl":
                    mode = qs.get("mode", ["paper"])[0]
                    days = int(qs.get("days", ["30"])[0])
                    return _send_json(self, with_db(lambda conn: dd.daily_pnl(conn, mode, days)))
                if path == "/api/candles":
                    symbol = qs.get("symbol", [""])[0]
                    timeframe = qs.get("timeframe", ["5m"])[0]
                    limit = int(qs.get("limit", ["300"])[0])
                    mode = qs.get("mode", ["paper"])[0]
                    if not symbol:
                        return _send_json(self, {"error": "symbol is required"}, 400)
                    candles_df = with_db(lambda conn: dd.symbol_candles(settings, conn, symbol, timeframe, limit))
                    patterns = []
                    if not candles_df.empty:
                        try:
                            feat = build_features(candles_df, timeframe)
                            patterns = ca.chart_annotations(feat)
                        except Exception:  # noqa: BLE001 - annotations are a nice-to-have overlay, not critical
                            patterns = []
                    trades = with_db(lambda conn: dd.db_trade_rows(conn, mode, 100, symbol))
                    return _send_json(self, {"candles": candles_df.to_dict("records"), "patterns": patterns,
                                             "trades": trades})
                if path == "/api/strategy_equity":
                    sid = qs.get("id", [""])[0]
                    mode = qs.get("mode", ["paper"])[0]
                    return _send_json(self, with_db(lambda conn: bv.live_strategy_equity(settings, conn, sid, mode)))
                if path == "/api/events":
                    mode = qs.get("mode", ["paper"])[0]
                    since = qs.get("since", [None])[0]
                    return _send_json(self, dd.pipeline_events(settings, f"run_trading_{mode}", since))
                if path == "/api/logs":
                    source = qs.get("source", ["run_trading_paper"])[0]
                    n = int(qs.get("lines", ["200"])[0])
                    return _send_json(self, dd.tail_log(settings, source, n))
                return _send_json(self, {"error": "not found"}, 404)
            except Exception as exc:  # noqa: BLE001 - one bad request must not take the server down
                return _send_json(self, {"error": repr(exc)}, 500)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                body = {}
            try:
                if path == "/api/paper/start":
                    return _send_json(self, pc.start(settings, "paper", body.get("symbols")))
                if path == "/api/paper/stop":
                    return _send_json(self, pc.stop(settings, "paper"))
                if path == "/api/live/start":
                    if body.get("confirm") != LIVE_CONFIRM_PHRASE:
                        return _send_json(self, {"error": f"send {{\"confirm\": \"{LIVE_CONFIRM_PHRASE}\"}} to "
                                                          f"start live trading - this is deliberately not a single click"}, 400)
                    if dd.load_capital(settings)["capital"] <= 0:
                        return _send_json(self, {"error": "trading.capital is 0 in config/settings.yaml - "
                                                          "set your real capital first"}, 400)
                    return _send_json(self, pc.start(settings, "live", body.get("symbols")))
                if path == "/api/live/stop":
                    return _send_json(self, pc.stop(settings, "live"))
                if path.startswith("/api/positions/") and path.endswith("/close"):
                    symbol = unquote(path[len("/api/positions/"):-len("/close")])
                    mode = body.get("mode", "paper")
                    if not pc.status(settings, mode).get("running"):
                        return _send_json(self, {"error": f"{mode} trading process isn't running"}, 400)
                    pc.queue_close_position(settings, mode, symbol)
                    return _send_json(self, {"queued": True, "symbol": symbol, "mode": mode})
                return _send_json(self, {"error": "not found"}, 404)
            except Exception as exc:  # noqa: BLE001
                return _send_json(self, {"error": repr(exc)}, 500)

    return Handler


def make_server(settings: Settings, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(settings))
