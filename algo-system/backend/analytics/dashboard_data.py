"""Gathers data from disk (backtest/full-system results, the `trades` DB table, state files, logs) into
the plain-dict shapes the dashboard API returns as JSON. Kept separate from the HTTP server so that
module stays pure routing, and separate from backend.analytics.metrics so the maths stays reusable by
anything else (a future CLI report, the weekly evolution loop) without pulling in file/DB access.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from backend.analytics.metrics import benchmark_daily_returns, compute_metrics
from backend.core.config import Settings
from backend.storage import parquet_store
from backend.strategies import ALL_STRATEGIES
from backend.strategies.registry import get_status

# strategy_id -> "INTRADAY" | "LONG_TERM", so a log line can be bucketed even though it only ever
# mentions the strategy_id (in data.strategy), never the horizon itself.
STRATEGY_HORIZON = {cls.strategy_id: cls.horizon.value for cls in ALL_STRATEGIES}


def _trades_from_df(df: pd.DataFrame | None) -> list:
    if df is None or df.empty or not {"pnl_gross", "costs", "pnl_net"} <= set(df.columns):
        return []
    exit_col = "exit_ts" if "exit_ts" in df.columns else "closed_at" if "closed_at" in df.columns else None
    out = []
    for row in df.itertuples(index=False):
        d = row._asdict()
        ns = SimpleNamespace(pnl_gross=d["pnl_gross"], costs=d["costs"], pnl_net=d["pnl_net"])
        ns.exit_ts = d.get(exit_col) if exit_col else None
        out.append(ns)
    return out


def _trades_from_db_rows(rows) -> list:
    return [SimpleNamespace(pnl_gross=r["pnl_gross"] or 0.0, costs=r["costs"] or 0.0, pnl_net=r["pnl_net"] or 0.0,
                           exit_ts=r["exit_ts"]) for r in rows if r["exit_ts"] is not None]


def benchmark_returns(settings: Settings) -> pd.Series | None:
    path = settings.paths.clean / "1d" / "IDX_NSEI.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return benchmark_daily_returns(df) if not df.empty else None


def load_capital(settings: Settings) -> dict:
    cfg = settings.section("trading")
    return {"capital": float(cfg.get("capital") or 0), "paper_capital": float(cfg.get("paper_capital", 1_000_000)),
           "intraday_pct": cfg.get("intraday_capital_pct"), "long_term_pct": cfg.get("long_term_capital_pct")}


def market_status(settings: Settings) -> dict:
    """Pure function of calendar + wall clock - no live bus/process needed, so the dashboard can show
    this even when nothing is running. "is_open" means actively in a trading session (OPEN/SQUARE_OFF);
    everything else (closed, pre-open, post-close, EOD) is when the live/paper tab should show analysis
    instead of controls."""
    from backend.core.clock import RealClock
    from backend.data.market_calendar import MarketCalendar
    from backend.data.session import SessionManager

    now = RealClock().now()
    sm = SessionManager(MarketCalendar.from_settings(settings), RealClock(), bus=None)
    state = sm.state_at(now)
    return {"state": state.value, "is_open": state.value in ("OPEN", "SQUARE_OFF"), "ts": now.isoformat()}


def db_trade_rows(conn: sqlite3.Connection, mode: str, limit: int = 500, symbol: str | None = None) -> list[dict]:
    base = """select symbol, strategy_id, horizon, side, qty, entry_ts, entry_price, exit_ts,
                    exit_price, stop_loss, target, pnl_gross, costs, pnl_net, r_multiple, exit_reason
             from trades where mode=? and exit_ts is not null"""
    args: list = [mode.upper()]
    if symbol:
        base += " and symbol=?"
        args.append(symbol)
    rows = conn.execute(base + " order by exit_ts desc limit ?", (*args, limit)).fetchall()
    return [dict(r) for r in rows]


def _load_clean_candles(settings: Settings, symbol: str, timeframe: str, n: int) -> pd.DataFrame | None:
    """Same loader pattern as scripts/run_trading.py's load_clean(), duplicated here (not imported - a
    script shouldn't be a library dependency of backend/) rather than historical candle data."""
    stem = parquet_store.file_stem(symbol)
    df = parquet_store.read(settings.paths.clean / timeframe / f"{stem}.parquet")
    if df is None or df.empty:
        return None
    if timeframe != "1d" and "day_ok" in df.columns:
        df = df.loc[df["day_ok"]]
    return df.tail(n).reset_index(drop=True)


def symbol_candles(settings: Settings, conn: sqlite3.Connection, symbol: str, timeframe: str = "5m",
                   limit: int = 300) -> pd.DataFrame:
    """Historical clean candles for context, plus any more-recent closed candles already written to the
    live `candles` table (populated during paper/live trading - see backend/data/market_data.py). There
    is no forming/in-progress bar available cross-process (see that module's docstring) - this is "last
    closed bar, polled", not true tick-by-tick streaming."""
    hist = _load_clean_candles(settings, symbol, timeframe, limit)
    hist = hist[["ts", "open", "high", "low", "close", "volume"]] if hist is not None else \
        pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    last_ts = str(hist["ts"].iloc[-1]) if not hist.empty else "0"
    live_rows = conn.execute("""select ts_start as ts, open, high, low, close, volume from candles
                               where symbol=? and timeframe=? and ts_start>? order by ts_start""",
                            (symbol, timeframe, last_ts)).fetchall()
    live = pd.DataFrame([dict(r) for r in live_rows], columns=["ts", "open", "high", "low", "close", "volume"])
    out = pd.concat([hist, live], ignore_index=True) if not live.empty else hist
    if out.empty:
        return out
    parsed = pd.to_datetime(out["ts"], format="mixed", utc=True).dt.tz_convert("Asia/Kolkata")
    if timeframe == "1d":
        # a daily bar still being built live can get stored with the session-open time (09:15) instead
        # of midnight - normalize so it doesn't land out of order among the historical midnight-ts rows
        # (lightweight-charts requires strictly ascending time, a single out-of-order bar breaks the chart)
        parsed = parsed.dt.normalize()
    out = out.assign(_t=parsed).sort_values("_t").drop_duplicates("_t", keep="last") \
        .tail(limit).drop(columns="_t").reset_index(drop=True)
    out["ts"] = out["ts"].astype(str)
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].astype(float)
    out["volume"] = out["volume"].fillna(0).astype(int)
    return out


def db_trades(conn: sqlite3.Connection, mode: str, strategy_id: str | None = None,
              since: str | None = None) -> list:
    where, args = "mode=?", [mode.upper()]
    if strategy_id:
        where += " and strategy_id=?"
        args.append(strategy_id)
    if since:
        where += " and exit_ts>=?"
        args.append(since)
    rows = conn.execute(f"select pnl_gross, costs, pnl_net, exit_ts from trades where {where}", args).fetchall()
    return _trades_from_db_rows(rows)


def today_ist() -> str:
    from backend.core.clock import RealClock
    return RealClock().now().date().isoformat()


def daily_pnl(conn: sqlite3.Connection, mode: str, days: int = 30) -> list[dict]:
    """Net P&L grouped by calendar day (IST exit date) - what a day-by-day hedge-fund-style P&L chart
    needs, which `overview()`'s single running total can't show."""
    rows = conn.execute("""select substr(exit_ts, 1, 10) as day, sum(pnl_gross) as gross, sum(costs) as costs,
                                 sum(pnl_net) as net, count(*) as trades
                          from trades where mode=? and exit_ts is not null
                          group by day order by day desc limit ?""", (mode.upper(), days)).fetchall()
    return [dict(r) for r in reversed(rows)]


def latest_backtest_trades(settings: Settings, strategy_id: str) -> list:
    """Prefer the newest full-system run (live-parity fills/costs) over the older per-strategy backtest -
    both write trades.parquet with the same SimTrade columns, so the same loader handles either."""
    root = settings.paths.results / "full_system"
    best_path, best_mtime = None, -1.0
    if root.exists():
        for run_dir in root.iterdir():
            p = run_dir / "trades.parquet"
            if p.exists() and p.stat().st_mtime > best_mtime:
                best_path, best_mtime = p, p.stat().st_mtime
    if best_path is not None:
        df = pd.read_parquet(best_path)
        return _trades_from_df(df[df["strategy_id"] == strategy_id] if "strategy_id" in df.columns else df)
    p = settings.paths.results / strategy_id / "v1" / "trades.parquet"
    return _trades_from_df(pd.read_parquet(p)) if p.exists() else []


def strategy_rows(settings: Settings, conn: sqlite3.Connection) -> list[dict]:
    bench = benchmark_returns(settings)
    capital = load_capital(settings)
    live_cap = capital["capital"] or capital["paper_capital"]
    out = []
    for cls in ALL_STRATEGIES:
        sid = cls.strategy_id
        bt = compute_metrics(latest_backtest_trades(settings, sid), capital["paper_capital"], bench)
        paper = compute_metrics(db_trades(conn, "paper", sid), capital["paper_capital"], bench)
        live = compute_metrics(db_trades(conn, "live", sid), live_cap, bench)
        out.append({"id": sid, "horizon": cls.horizon.value, "status": get_status(conn, sid, "v1") or "RESEARCH",
                   "backtest": bt.as_dict(), "paper": paper.as_dict(), "live": live.as_dict()})
    return out


def overview(settings: Settings, conn: sqlite3.Connection) -> dict:
    bench = benchmark_returns(settings)
    capital = load_capital(settings)
    today = today_ist()
    paper = compute_metrics(db_trades(conn, "paper"), capital["paper_capital"], bench)
    live = compute_metrics(db_trades(conn, "live"), capital["capital"] or capital["paper_capital"], bench)
    paper_today = compute_metrics(db_trades(conn, "paper", since=today), capital["paper_capital"], bench)
    live_today = compute_metrics(db_trades(conn, "live", since=today), capital["capital"] or capital["paper_capital"], bench)
    return {"capital": capital, "paper": paper.as_dict(), "live": live.as_dict(),
           "paper_today": paper_today.as_dict(), "live_today": live_today.as_dict()}


def ensemble_weights(settings: Settings, mode: str) -> dict:
    path = settings.paths.live_data / "state" / f"tracker_{mode}.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for key, trades in payload.get("history", {}).items():
        sid, regime = key.split("|", 1)
        n = len(trades)
        mean_r = sum(trades) / n if n else 0.0
        out.setdefault(sid, {})[regime] = {"n": n, "mean_r": round(mean_r, 4)}
    return out


def process_status(settings: Settings) -> dict:
    out = {}
    for mode in ("paper", "live"):
        path = settings.paths.live_data / "state" / f"trading_process_{mode}.json"
        if path.exists():
            try:
                out[mode] = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                out[mode] = {"running": False}
        else:
            out[mode] = {"running": False}
    return out


def open_positions(settings: Settings, mode: str) -> list:
    path = settings.paths.live_data / "state" / f"open_positions_{mode}.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def positions_with_pnl(settings: Settings, conn: sqlite3.Connection, mode: str) -> list:
    """Open positions enriched with the latest closed-candle price and unrealized P&L - without this, the
    dashboard only ever shows the entry price, so a position's current standing (like the TRENT/AXISBANK
    cases) can only be worked out by hand against a separate price source."""
    positions = open_positions(settings, mode)
    for p in positions:
        row = conn.execute("select close from candles where symbol=? order by ts_start desc limit 1",
                          (p["symbol"],)).fetchone()
        ltp = float(row["close"]) if row else None
        p["ltp"] = ltp
        if ltp is not None:
            direction = 1 if p["side"] == "BUY" else -1
            p["unrealized_pnl"] = round(direction * (ltp - p["entry_price"]) * p["qty"], 2)
        else:
            p["unrealized_pnl"] = None
    return positions


def _parse_log_line(line: str) -> dict:
    """One structured entry: ts/level/logger/msg kept as-is, `data` flattened out, plus `horizon`
    classified from data.strategy where possible (None for lines with no strategy - session/feed/system
    events - the frontend buckets those separately rather than dropping them)."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return {"raw": line}
    data = row.get("data") or {}
    strategy_id = data.get("strategy") or data.get("strategy_id")
    return {"ts": row.get("ts"), "level": row.get("level"), "logger": row.get("logger"), "msg": row.get("msg"),
           "data": data, "horizon": STRATEGY_HORIZON.get(strategy_id)}


def tail_log(settings: Settings, name: str, n: int = 200) -> list[dict]:
    path = settings.paths.logs / f"{name}.jsonl"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return [_parse_log_line(ln.rstrip("\n")) for ln in lines[-n:] if ln.strip()]


def pipeline_events(settings: Settings, name: str, since: str | None = None, lines: int = 500) -> list[dict]:
    """Feeds the live ensemble animation / engine feed - same parsed shape as tail_log, just newer-than-
    `since` (an ISO timestamp string; plain lexicographic compare works since ISO-8601 sorts correctly)."""
    entries = tail_log(settings, name, lines)
    if since:
        entries = [e for e in entries if e.get("ts") and e["ts"] > since]
    return entries
