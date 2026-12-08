"""Strategy Vault and Stocks pages: what every system of the fleet did, built from each system's own trades table.

Every dashboard shows the SAME fleet-wide numbers (its own database plus its peers', read-only), so the Strategy Vault and the
Stocks page are identical whichever of the three dashboards you open. Pure functions of the databases + settings: no HTTP here.

    vault_table(settings, mode)                     one row per system/strategy: the comparison table
    strategy_detail(settings, system_key, mode)     everything about one system's strategy (stats, curves, distributions, trades ...)
    stock_performance(settings, mode)               one row per NIFTY 50 stock: result per system/strategy, open positions
    stock_detail(settings, symbol, mode)            one stock: its trades in every system, equity per system
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from backend.analytics import dashboard_data as dd
from backend.analytics.metrics import compute_metrics
from backend.core.clock import IST
from backend.core.config import Settings

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
RECENT_TRADES = 400


# ------------------------------------------------------------------------------------------- the fleet
def system_key(s: Settings) -> str:
    """The key both_systems.py uses for a system: macd_baseline, sys3_exit4tf, sys5_mfi_bounce (from its data folder)."""
    name = s.paths.live_data.name
    return "macd_baseline" if name == "data" else name.removeprefix("data_")


def system_name(s: Settings) -> str:
    return s.section("instance").get("name") or "MACD Baseline"


def fleet(settings: Settings) -> list[Settings]:
    """This system first, then every other one whose database this dashboard may read."""
    from backend.data.chart_history import _systems
    return _systems(settings)


def _connect(s: Settings, own: Settings | None = None, own_conn: sqlite3.Connection | None = None) -> sqlite3.Connection | None:
    if own is not None and s is own and own_conn is not None:
        return own_conn
    path = s.paths.db_file
    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def _closed_trades(con: sqlite3.Connection | None, mode: str) -> pd.DataFrame:
    cols = ["symbol", "strategy_id", "horizon", "side", "qty", "entry_ts", "entry_price", "exit_ts", "exit_price", "stop_loss",
            "pnl_gross", "costs", "pnl_net", "r_multiple", "exit_reason"]
    if con is None:
        return pd.DataFrame(columns=cols)
    try:
        rows = con.execute(f"select {', '.join(cols)} from trades where mode=? and exit_ts is not null order by exit_ts",
                           (mode.upper(),)).fetchall()
    except sqlite3.Error:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([tuple(r) for r in rows], columns=cols)
    return _enrich(df)


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        for c in ("invested", "proceeds", "return_pct", "held_minutes", "held_days", "entry_dt", "exit_dt"):
            df[c] = pd.Series(dtype=float)
        return df
    for c in ("pnl_gross", "costs", "pnl_net", "entry_price", "exit_price", "qty"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["invested"] = (df["entry_price"] * df["qty"]).round(2)
    df["proceeds"] = (df["exit_price"] * df["qty"]).round(2)
    df["return_pct"] = np.where(df["invested"] > 0, 100.0 * df["pnl_net"] / df["invested"].where(df["invested"] > 0, 1), np.nan)
    df["entry_dt"] = pd.to_datetime(df["entry_ts"], utc=True, format="mixed").dt.tz_convert("Asia/Kolkata")
    df["exit_dt"] = pd.to_datetime(df["exit_ts"], utc=True, format="mixed").dt.tz_convert("Asia/Kolkata")
    df["held_minutes"] = (df["exit_dt"] - df["entry_dt"]).dt.total_seconds() / 60.0
    df["held_days"] = (df["exit_dt"].dt.normalize() - df["entry_dt"].dt.normalize()).dt.days
    return df


def _clean(obj: Any) -> Any:
    """JSON-safe: NaN / inf -> None, numpy scalars -> python, Timestamps -> ISO strings."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if obj is pd.NaT:
        return None
    return obj


# ------------------------------------------------------------------------------------------- statistics
def _streaks(wins: list[bool]) -> tuple[int, int]:
    best_w = best_l = cur_w = cur_l = 0
    for w in wins:
        cur_w, cur_l = (cur_w + 1, 0) if w else (0, cur_l + 1)
        best_w, best_l = max(best_w, cur_w), max(best_l, cur_l)
    return best_w, best_l


def _trade_drawdown(cum: np.ndarray) -> float:
    """Deepest fall of the cumulative net P&L from its best point (never below the start), after any trade - unlike the daily
    figure of compute_metrics, this is not 0 for a system that has only traded for one day."""
    if len(cum) == 0:
        return 0.0
    return float((cum - np.maximum.accumulate(np.maximum(cum, 0.0))).min())


def group_stats(df: pd.DataFrame) -> dict:
    """The few numbers every breakdown row carries."""
    n = len(df)
    if n == 0:
        return {"trades": 0, "wins": 0, "win_rate": None, "gross": 0.0, "costs": 0.0, "net": 0.0, "avg_return_pct": None,
                "best": None, "worst": None, "invested": 0.0}
    wins = int((df["pnl_net"] > 0).sum())
    return {"trades": n, "wins": wins, "win_rate": wins / n, "gross": float(df["pnl_gross"].sum()), "costs": float(df["costs"].sum()),
            "net": float(df["pnl_net"].sum()), "avg_return_pct": float(df["return_pct"].mean()),
            "best": float(df["pnl_net"].max()), "worst": float(df["pnl_net"].min()), "invested": float(df["invested"].sum())}


def _breakdown(df: pd.DataFrame, by: str) -> list[dict]:
    out = []
    for key, g in df.groupby(by, sort=False):
        out.append({by: key, **group_stats(g)})
    return out


def analyze(df: pd.DataFrame, capital: float, bench=None) -> dict:
    """Everything the strategy page shows about a set of closed trades (one system's strategy, in one mode)."""
    df = df.reset_index(drop=True)
    if df.empty:
        return {"summary": compute_metrics([], capital, bench).as_dict(), "extra": {}, "equity": [], "daily": [], "hist": [],
                "by_symbol": [], "by_hour": [], "by_weekday": [], "by_exit": [], "by_side": [], "trades": []}
    trades = [type("T", (), {"pnl_gross": r.pnl_gross, "costs": r.costs, "pnl_net": r.pnl_net, "exit_ts": r.exit_ts})()
              for r in df.itertuples()]
    summary = compute_metrics(trades, capital, bench).as_dict()
    net = df["pnl_net"].to_numpy()
    summary["max_drawdown"] = _trade_drawdown(df["pnl_net"].cumsum().to_numpy())
    wins, losses = net[net > 0], net[net <= 0]
    streak_w, streak_l = _streaks([v > 0 for v in net])
    turnover = float(df["invested"].sum() + df["proceeds"].sum())
    extra = {
        "wins": int(len(wins)), "losses": int(len(losses)),
        "avg_win": float(wins.mean()) if len(wins) else None, "avg_loss": float(losses.mean()) if len(losses) else None,
        "payoff_ratio": float(wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() < 0 else None,
        "best_trade": float(net.max()), "worst_trade": float(net.min()),
        "max_win_streak": streak_w, "max_loss_streak": streak_l,
        "avg_return_pct": float(df["return_pct"].mean()), "median_return_pct": float(df["return_pct"].median()),
        "avg_invested": float(df["invested"].mean()), "total_invested": float(df["invested"].sum()),
        "turnover": turnover, "cost_pct_of_turnover": (100.0 * float(df["costs"].sum()) / turnover) if turnover else None,
        "avg_cost_per_trade": float(df["costs"].mean()),
        "avg_held_minutes": float(df["held_minutes"].mean()), "avg_held_days": float(df["held_days"].mean()),
        "overnight_trades": int((df["held_days"] > 0).sum()), "stocks_traded": int(df["symbol"].nunique()),
        "first_trade": df["entry_dt"].min().isoformat(), "last_trade": df["exit_dt"].max().isoformat(),
        "avg_r": float(df["r_multiple"].astype(float).mean()) if df["r_multiple"].notna().any() else None,
    }
    cum = df["pnl_net"].cumsum()
    gcum, ccum = df["pnl_gross"].cumsum(), df["costs"].cumsum()
    dd_curve = cum - np.maximum.accumulate(np.maximum(cum.to_numpy(), 0.0))
    equity = [{"n": i + 1, "ts": df["exit_dt"].iloc[i].isoformat(), "symbol": df["symbol"].iloc[i], "net": float(cum.iloc[i]),
               "gross": float(gcum.iloc[i]), "costs": float(ccum.iloc[i]), "drawdown": float(dd_curve[i]),
               "trade": float(df["pnl_net"].iloc[i])} for i in range(len(df))]
    day = df["exit_dt"].dt.strftime("%Y-%m-%d")
    daily = [{"day": d, **{k: v for k, v in group_stats(g).items() if k in ("trades", "wins", "gross", "costs", "net")}}
             for d, g in df.groupby(day, sort=True)]
    run = 0.0
    for row in daily:
        run += row["net"]
        row["cumulative"] = run
    rets = df["return_pct"].dropna().to_numpy()
    hist = []
    if len(rets):
        lo, hi = float(np.floor(rets.min() * 2) / 2), float(np.ceil(rets.max() * 2) / 2)
        edges = np.arange(lo, hi + 0.5, 0.5) if hi > lo else np.array([lo, lo + 0.5])
        counts, edges = np.histogram(rets, bins=edges)
        hist = [{"from": float(edges[i]), "to": float(edges[i + 1]), "label": f"{edges[i]:.1f}", "count": int(counts[i]),
                 "winning": bool(edges[i + 1] > 0)} for i in range(len(counts))]
    entry = df.assign(hour=df["entry_dt"].dt.hour, weekday=df["entry_dt"].dt.weekday)
    by_hour = [{"hour": f"{int(h):02d}:00", **group_stats(g)} for h, g in entry.groupby("hour", sort=True)]
    by_weekday = [{"weekday": WEEKDAYS[int(w)], **group_stats(g)} for w, g in entry.groupby("weekday", sort=True)]
    by_symbol = sorted(_breakdown(df, "symbol"), key=lambda r: -r["net"])
    by_exit = sorted(_breakdown(df.assign(exit_reason=df["exit_reason"].fillna("-")), "exit_reason"), key=lambda r: -r["trades"])
    by_side = _breakdown(df, "side")
    recent = df.tail(RECENT_TRADES).iloc[::-1]
    trade_rows = [{"symbol": r.symbol, "side": r.side, "qty": int(r.qty), "entry_ts": r.entry_ts, "entry_price": r.entry_price,
                   "exit_ts": r.exit_ts, "exit_price": r.exit_price, "exit_reason": r.exit_reason, "invested": r.invested,
                   "gross": r.pnl_gross, "costs": r.costs, "net": r.pnl_net, "return_pct": r.return_pct,
                   "held_minutes": r.held_minutes, "held_days": r.held_days, "r": r.r_multiple} for r in recent.itertuples()]
    return {"summary": summary, "extra": extra, "equity": equity, "daily": daily, "hist": hist, "by_symbol": by_symbol,
            "by_hour": by_hour, "by_weekday": by_weekday, "by_exit": by_exit, "by_side": by_side, "trades": trade_rows}


# ------------------------------------------------------------------------------------------- the vault table
DESCRIPTIONS = {
    "macd_only": "Buys when the 15m MACD line crosses above its signal line, sells when it crosses back below. Long only, nothing is squared off.",
    "mfi_bounce": "Buys when the 15m Money Flow Index has dived under 20 and bounces off its trough by more than its own bar-to-bar "
                  "volatility; sells when it has risen over 80 and pulls back off its peak by more than that. Long only.",
}


def strategy_description(s: Settings, sid: str) -> str:
    cfg = s.section("trading")
    if cfg.get("signal_mode") == "mtf_confirmed":
        entry = cfg.get("mtf_entry_tfs") or []
        exit_ = cfg.get("mtf_exit_tfs") or []
        if str(cfg.get("mtf_entry_mode", "")).startswith("forming15_at_"):
            chk = str(cfg["mtf_entry_mode"]).rsplit("_at_", 1)[1]
            tol = float(cfg.get("macd_cross_tolerance", 0.0))
            k = float(cfg.get("macd_cross_tolerance_atr", 0.0))
            a = (f"ENTRY is early: the forming {cfg.get('intraday_timeframe', '15m')} candle is read at every {chk} close and the stock is bought when its MACD is above the "
                 f"signal line by more than max({tol:g}, {k:g} x ATR14) after being at/below it (no buy from the bar that closes at 15:00)")
        else:
            a = (f"ENTRY is predicted: the MACD must be bullish on {', '.join(entry)} together with the {cfg.get('intraday_timeframe', '15m')} trend"
                 if entry else f"ENTRY is the plain native {cfg.get('intraday_timeframe', '15m')} MACD cross up")
        tf15 = cfg.get("intraday_timeframe", "15m")
        if cfg.get("mtf_exit_rule") == "all_bearish":
            when = ("judged as each of those bars closes, not waiting for the 15m bar" if cfg.get("mtf_exit_instant")
                    else f"checked on every closed {tf15} bar")
            return (f"{a}. EXIT only when the MACD is below its signal on {', '.join(exit_)} ALL together while the stock is held ({when}). "
                    f"The {tf15} MACD turning down never sells on its own. Long only, nothing is squared off.")
        if cfg.get("mtf_exit_rule") == "all_bearish_or_native" and cfg.get("mtf_exit_instant"):
            return (f"{a}. EXIT, whichever comes first, while held: FORCED - the moment the MACD is below its signal on {', '.join(exit_)} all "
                    f"together (judged as each of those bars closes, not waiting for the {tf15} bar), even though the {tf15} MACD has not turned; or "
                    f"NATIVE - the {tf15} MACD itself is below its signal, checked on every closed {tf15} bar. Long only, nothing is squared off.")
        if cfg.get("mtf_exit_rule") == "all_bearish_or_native":
            return (f"{a}. EXIT, whichever comes first, checked on every closed {tf15} bar while held: FORCED - the MACD is below its signal on "
                    f"{', '.join(exit_)} all together, even though the {tf15} MACD has not turned; or NATIVE - the {tf15} MACD itself is below its "
                    f"signal. Long only, nothing is squared off.")
        return (f"{a}. EXIT is predicted: sells as soon as the MACD turns bearish on {', '.join(exit_)} together - before the slow "
                f"{tf15} cross confirms it. Long only, nothing is squared off.")
    return DESCRIPTIONS.get(sid, "")


def strategy_config(s: Settings, sid: str) -> list[dict]:
    """The settings a strategy runs under, as label/value rows for the page."""
    cfg, inst = s.section("trading"), s.section("instance")
    rows = [("System", system_name(s)), ("Strategy id", sid), ("Trading timeframe", cfg.get("intraday_timeframe", "15m")),
            ("Signal mode", cfg.get("signal_mode", "bar_close"))]
    if cfg.get("signal_mode") == "mtf_confirmed":
        if str(cfg.get("mtf_entry_mode", "")).startswith("forming15_at_"):
            rows.append(("Entry", f"early - forming 15m candle read at each {str(cfg['mtf_entry_mode']).rsplit('_at_', 1)[1]} close, MACD above signal by more than max({float(cfg.get('macd_cross_tolerance', 0.0)):g}, "
                                  f"{float(cfg.get('macd_cross_tolerance_atr', 0.0)):g} x ATR14)"))
        rows += [("Entry timeframes", ", ".join(cfg.get("mtf_entry_tfs") or []) or "native only (no prediction)"),
                 ("Exit timeframes", ", ".join(cfg.get("mtf_exit_tfs") or [])),
                 ("Exit rule", {"all_bearish": "ONLY when all exit timeframes are bearish (the 15m MACD never sells on its own)",
                                "all_bearish_or_native": "all exit timeframes bearish (forced) OR 15m MACD below signal - first to happen"}
                  .get(cfg.get("mtf_exit_rule"), "any exit timeframe no longer bullish"))]
        if cfg.get("mtf_exit_instant"):
            rows.append(("Forced exit timing", "instant - as soon as the last exit timeframe's bar closes bearish (not at the 15m close)"))
    if cfg.get("manual_start"):
        rows.append(("Trading start", "manual - connects and loads history by itself, places orders only after you press Start"))
    rows += [("Stocks", "only the stocks in this system's stock box (empty box = nothing is bought)" if cfg.get("stock_box_only") else
              (f"the whole {str(cfg.get('universe', 'nifty50')).upper()}" if str(cfg.get("trade_universe", "")).lower() == "all" else "trending / listed")),
             ("Trade size", f"{float(cfg.get('min_position_pct', 0.05)) * 100:.0f}% - {float(cfg.get('max_position_pct', 0.25)) * 100:.0f}% of capital"),
             ("Paper capital", f"{float(cfg.get('paper_capital', 1_000_000)):,.0f}"),
             ("Trading starts", cfg.get("trade_start")), ("Square-off", "none - positions are carried (delivery)" if cfg.get("carry_longs") else cfg.get("square_off")),
             ("Cost model", f"{cfg.get('cost_model', 'intraday')} (same-day trades pay intraday charges, overnight ones delivery charges)"
              if str(cfg.get("cost_model", "intraday")).lower() == "intraday" else "delivery (every trade charged as delivery)"),
             ("Feed group", f"{inst.get('feed_group') or 'own socket'} (shared Angel websocket)"), ("Dashboard port", inst.get("port"))]
    from backend.strategies import STRATEGY_BY_ID
    cls = STRATEGY_BY_ID.get(sid)
    if cls is not None:
        rows += [(f"param: {k}", v) for k, v in cls.default_params.items()]
    return [{"label": k, "value": v} for k, v in rows if v is not None]


def _open_positions(s: Settings, con: sqlite3.Connection | None, mode: str) -> list[dict]:
    positions = dd.open_positions(s, mode)
    out = []
    for p in positions:
        ltp = None
        if con is not None:
            try:
                row = con.execute("select close from candles where symbol=? order by ts_start desc limit 1", (p["symbol"],)).fetchone()
                ltp = float(row["close"]) if row else None
            except sqlite3.Error:
                ltp = None
        invested = float(p["entry_price"]) * float(p["qty"])
        unreal = (ltp - float(p["entry_price"])) * float(p["qty"]) * (1 if p.get("side") == "BUY" else -1) if ltp is not None else None
        out.append({"symbol": p["symbol"], "side": p.get("side"), "qty": p["qty"], "entry_price": p["entry_price"],
                    "opened_at": p.get("opened_at"), "invested": round(invested, 2), "ltp": ltp,
                    "unrealized": None if unreal is None else round(unreal, 2),
                    "unrealized_pct": None if unreal is None or not invested else round(100 * unreal / invested, 2),
                    "strategy_id": p.get("strategy_id")})
    return out


def _systems_with_strategies(settings: Settings) -> list[tuple[Settings, str]]:
    return [(s, sid) for s in fleet(settings) for sid in dd._system_strategy_ids(s.section("trading"))]


def vault_table(settings: Settings, mode: str = "paper", own_conn: sqlite3.Connection | None = None) -> list[dict]:
    from backend.execution import process_control as pc
    bench = dd.benchmark_returns(settings)
    today = datetime.now(IST).date().isoformat()
    rows = []
    for s, sid in _systems_with_strategies(settings):
        con = _connect(s, settings, own_conn)
        try:
            df = _closed_trades(con, mode)
            df = df[df["strategy_id"] == sid] if not df.empty else df
            cap = dd.load_capital(s)["paper_capital"]
            m = compute_metrics([type("T", (), {"pnl_gross": r.pnl_gross, "costs": r.costs, "pnl_net": r.pnl_net, "exit_ts": r.exit_ts})()
                                 for r in df.itertuples()], cap, bench).as_dict() if not df.empty else compute_metrics([], cap, None).as_dict()
            st = group_stats(df)
            today_df = df[df["exit_dt"].dt.strftime("%Y-%m-%d") == today] if not df.empty else df
            positions = _open_positions(s, con, mode)
            from backend.strategies.registry import get_status
            try:
                status = (get_status(con, sid, "v1") if con is not None else None) or "PAPER"
            except sqlite3.Error:
                status = "PAPER"
            rows.append({
                "key": system_key(s), "system": system_name(s), "strategy_id": sid, "status": status,
                "running": bool(pc.status(s, mode).get("running")), "feed_group": s.section("instance").get("feed_group"),
                "timeframe": s.section("trading").get("intraday_timeframe", "15m"), "capital": cap,
                "trades": st["trades"], "wins": st["wins"], "win_rate": st["win_rate"], "gross": st["gross"], "costs": st["costs"],
                "net": st["net"], "net_pct": 100.0 * st["net"] / cap if cap else None, "avg_return_pct": st["avg_return_pct"],
                "best": st["best"], "worst": st["worst"], "profit_factor": m["profit_factor"], "expectancy": m["expectancy"],
                "max_drawdown": _trade_drawdown(df["pnl_net"].cumsum().to_numpy()) if not df.empty else 0.0, "sharpe": m["sharpe"], "stocks_traded": int(df["symbol"].nunique()) if not df.empty else 0,
                "today_net": float(today_df["pnl_net"].sum()) if not today_df.empty else 0.0,
                "today_trades": int(len(today_df)) if not today_df.empty else 0,
                "open_positions": len(positions), "open_unrealized": sum(p["unrealized"] or 0.0 for p in positions),
                "spark": [round(float(v), 2) for v in df["pnl_net"].cumsum().tail(60).tolist()] if not df.empty else [],
            })
        finally:
            if con is not None and con is not own_conn:
                con.close()
    return _clean(rows)


def strategy_detail(settings: Settings, key: str, mode: str = "paper", own_conn: sqlite3.Connection | None = None) -> dict:
    """Everything about the strategy of the system `key` (see system_key): numbers, curves, distributions, trades, config."""
    bench = dd.benchmark_returns(settings)
    for s in fleet(settings):
        if system_key(s) != key:
            continue
        sid = dd._system_strategy_ids(s.section("trading"))[0]
        con = _connect(s, settings, own_conn)
        try:
            df = _closed_trades(con, mode)
            cap = dd.load_capital(s)["paper_capital"]
            out = analyze(df, cap, bench)
            out.update({"key": key, "system": system_name(s), "strategy_id": sid, "mode": mode, "capital": cap,
                        "description": strategy_description(s, sid), "config": strategy_config(s, sid),
                        "open_positions": _open_positions(s, con, mode), "signals": _signal_stats(con, mode)})
            try:
                bt = compute_metrics(dd.latest_backtest_trades(s, sid), cap, bench)
                out["backtest"] = bt.as_dict() if bt.trades else None
            except Exception:  # noqa: BLE001 - no backtest on disk is normal
                out["backtest"] = None
            out["regimes"] = [{"regime": r, "n": w["n"], "mean_r": w["mean_r"]} for r, w in dd.ensemble_weights(s, mode).get(sid, {}).items()]
            return _clean(out)
        finally:
            if con is not None and con is not own_conn:
                con.close()
    raise KeyError(f"no system {key!r}")


def _signal_stats(con: sqlite3.Connection | None, mode: str) -> dict:
    if con is None:
        return {"total": 0, "by_status": [], "reject_reasons": [], "recent": []}
    try:
        by_status = [dict(r) for r in con.execute("select status, count(*) as n from signals where mode=? group by status order by n desc", (mode.upper(),))]
        reasons = [dict(r) for r in con.execute(
            "select coalesce(reject_reason,'-') as reason, count(*) as n from signals where mode=? and status!='ACCEPTED' "
            "group by reason order by n desc limit 8", (mode.upper(),))]
        recent = [dict(r) for r in con.execute(
            "select ts, symbol, side, status, reject_reason, reason, entry from signals where mode=? order by ts desc limit 60", (mode.upper(),))]
    except sqlite3.Error:
        return {"total": 0, "by_status": [], "reject_reasons": [], "recent": []}
    return {"total": sum(r["n"] for r in by_status), "by_status": by_status, "reject_reasons": reasons, "recent": recent}


# ------------------------------------------------------------------------------------------- the stocks page
def _universe_table(settings: Settings) -> pd.DataFrame:
    import pandas as pd_
    path = settings.paths.universe / f"{settings.section('trading').get('universe', 'nifty50')}.csv"
    try:
        u = pd_.read_csv(path)[["symbol", "company", "industry"]]
    except (OSError, KeyError, ValueError):
        u = pd_.DataFrame(columns=["symbol", "company", "industry"])
    u = u.assign(symbol=u["symbol"].astype(str).str.strip())
    # stocks added on top of the index (trading.extra_symbols); `extra_info: {SYMBOL: [company, industry]}` names them
    cfg = settings.section("trading")
    info = cfg.get("extra_info") or {}
    extra = [s for s in (str(x).strip().upper() for x in (cfg.get("extra_symbols") or [])) if s and s not in set(u["symbol"])]
    if extra:
        rows = [{"symbol": s, "company": (info.get(s) or [s, "Added"])[0], "industry": (info.get(s) or [s, "Added"])[1]} for s in extra]
        u = pd_.concat([u, pd_.DataFrame(rows)], ignore_index=True)
    return u


def _all_trades(settings: Settings, mode: str, own_conn=None) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    frames, opens = [], {}
    for s in fleet(settings):
        con = _connect(s, settings, own_conn)
        try:
            df = _closed_trades(con, mode)
            if not df.empty:
                frames.append(df.assign(system_key=system_key(s), system=system_name(s)))
            opens[system_key(s)] = _open_positions(s, con, mode)
        finally:
            if con is not None and con is not own_conn:
                con.close()
    allt = pd.concat(frames, ignore_index=True) if frames else _enrich(pd.DataFrame(
        columns=["symbol", "strategy_id", "horizon", "side", "qty", "entry_ts", "entry_price", "exit_ts", "exit_price", "stop_loss",
                 "pnl_gross", "costs", "pnl_net", "r_multiple", "exit_reason", "system_key", "system"]))
    return allt, opens


def stock_performance(settings: Settings, mode: str = "paper", own_conn: sqlite3.Connection | None = None) -> dict:
    allt, opens = _all_trades(settings, mode, own_conn)
    systems = [{"key": system_key(s), "name": system_name(s), "strategy_id": dd._system_strategy_ids(s.section("trading"))[0]}
               for s in fleet(settings)]
    uni = _universe_table(settings)
    symbols = list(dict.fromkeys(list(uni["symbol"]) + (list(allt["symbol"].unique()) if not allt.empty else [])))
    meta = {r.symbol: (r.company, r.industry) for r in uni.itertuples()}
    rows = []
    for sym in symbols:
        g = allt[allt["symbol"] == sym] if not allt.empty else allt
        by_system = {}
        for sysd in systems:
            gs = g[g["system_key"] == sysd["key"]] if not g.empty else g
            st = group_stats(gs)
            pos = [p for p in opens.get(sysd["key"], []) if p["symbol"] == sym]
            by_system[sysd["key"]] = {"trades": st["trades"], "wins": st["wins"], "win_rate": st["win_rate"], "net": st["net"],
                                      "gross": st["gross"], "costs": st["costs"], "avg_return_pct": st["avg_return_pct"],
                                      "open_qty": sum(p["qty"] for p in pos), "open_unrealized": sum(p["unrealized"] or 0.0 for p in pos)}
        st = group_stats(g)
        traded = {k: v for k, v in by_system.items() if v["trades"]}
        best = max(traded, key=lambda k: traded[k]["net"]) if traded else None
        worst = min(traded, key=lambda k: traded[k]["net"]) if traded else None
        open_all = [dict(p, system_key=k) for k, ps in opens.items() for p in ps if p["symbol"] == sym]
        rows.append({"symbol": sym, "company": meta.get(sym, ("", ""))[0], "industry": meta.get(sym, ("", "Other"))[1],
                     "in_universe": sym in meta,
                     **{k: st[k] for k in ("trades", "wins", "win_rate", "gross", "costs", "net", "avg_return_pct", "best", "worst")},
                     "by_system": by_system, "best_system": best, "worst_system": worst, "open_positions": open_all,
                     "open_unrealized": sum(p["unrealized"] or 0.0 for p in open_all),
                     "systems_used": len(traded)})
    industries = []
    if rows:
        ind = pd.DataFrame([{"industry": r["industry"] or "Other", "trades": r["trades"], "net": r["net"], "wins": r["wins"]} for r in rows])
        industries = [{"industry": k, "stocks": int(len(g)), "trades": int(g["trades"].sum()), "net": float(g["net"].sum()),
                       "win_rate": (float(g["wins"].sum()) / float(g["trades"].sum())) if g["trades"].sum() else None}
                      for k, g in ind.groupby("industry")]
        industries.sort(key=lambda r: -r["net"])
    totals = group_stats(allt) if not allt.empty else group_stats(allt)
    return _clean({"mode": mode, "systems": systems, "stocks": rows, "industries": industries, "totals": totals})


def stock_detail(settings: Settings, symbol: str, mode: str = "paper", own_conn: sqlite3.Connection | None = None) -> dict:
    allt, opens = _all_trades(settings, mode, own_conn)
    g = allt[allt["symbol"] == symbol] if not allt.empty else allt
    uni = _universe_table(settings)
    u = uni[uni["symbol"] == symbol]
    per_system = []
    for s in fleet(settings):
        k = system_key(s)
        gs = g[g["system_key"] == k] if not g.empty else g
        a = analyze(gs, dd.load_capital(s)["paper_capital"], None) if not gs.empty else None
        per_system.append({"key": k, "system": system_name(s), "strategy_id": dd._system_strategy_ids(s.section("trading"))[0],
                           **group_stats(gs), "equity": [{"n": e["n"], "ts": e["ts"], "net": e["net"]} for e in (a["equity"] if a else [])],
                           "open_positions": [p for p in opens.get(k, []) if p["symbol"] == symbol]})
    trade_rows = []
    if not g.empty:
        for r in g.sort_values("exit_dt", ascending=False).head(RECENT_TRADES).itertuples():
            trade_rows.append({"system": r.system, "system_key": r.system_key, "strategy_id": r.strategy_id, "side": r.side, "qty": int(r.qty),
                               "entry_ts": r.entry_ts, "entry_price": r.entry_price, "exit_ts": r.exit_ts, "exit_price": r.exit_price,
                               "exit_reason": r.exit_reason, "gross": r.pnl_gross, "costs": r.costs, "net": r.pnl_net,
                               "return_pct": r.return_pct, "held_minutes": r.held_minutes})
    return _clean({"symbol": symbol, "company": u["company"].iloc[0] if len(u) else "", "industry": u["industry"].iloc[0] if len(u) else "",
                   "mode": mode, "totals": group_stats(g), "per_system": per_system, "trades": trade_rows})
