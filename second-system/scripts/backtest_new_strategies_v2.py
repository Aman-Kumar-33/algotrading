"""v2 of the new-strategies research backtest: combines the live tick-built DB with freshly
API-fetched Angel One history (scripts/fetch_angel_history_v2.py) for the most recent days, so
thinner-liquidity NIFTY200 names get complete 15m bars instead of the tick-reconstruction gaps v1 hit.
Also adds `macd_trail_tol` - strategy A with a dynamic tolerance gate on entry (same formula the live
5m system already uses: max(0.04, 0.04*ATR14)), to isolate whether v1's losses came from the entry
(unfiltered raw crossover) or the exit (the ATR trailing stop) - the exit is left unchanged.

Reuses every strategy/cost/fill convention from backtest_new_strategies.py (v1) unchanged - only the
data loader and the new macd_trail_tol strategy are new here.

    python scripts/backtest_new_strategies_v2.py
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from _bootstrap import init

from backtest_new_strategies import (
    MIN_BARS, Trade, _make_trade, add_indicators, raw_macd_crosses, summarize, top_bottom,
    simulate_baseline, simulate_macd_trail, simulate_signal_turn, simulate_mfi_bounce,
)

TIMEFRAMES = ["15m", "5m"]


def load_combined(con: sqlite3.Connection, symbol: str, timeframe: str, api_dir) -> pd.DataFrame | None:
    """DB candles (tick-built) for every day NOT covered by the fresh API fetch, plus the API-fetched
    candles (exchange-aggregated, complete) for whichever days it covers - the API data wins on overlap
    since it's the more authoritative source for thin-liquidity names."""
    df_db = pd.read_sql_query(
        "select ts_start, open, high, low, close, volume from candles where symbol = ? and timeframe = ? "
        "order by ts_start", con, params=(symbol, timeframe))
    if not df_db.empty:
        df_db["ts"] = pd.to_datetime(df_db["ts_start"], utc=False)
        df_db = df_db.drop(columns=["ts_start"])

    api_path = api_dir / timeframe / f"{symbol}.parquet"
    df_api = pd.read_parquet(api_path) if api_path.exists() else pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    if not df_api.empty:
        df_api["ts"] = pd.to_datetime(df_api["ts"], utc=False)
        api_days = set(df_api["ts"].dt.date)
        if not df_db.empty:
            df_db = df_db[~df_db["ts"].dt.date.isin(api_days)]

    parts = [p for p in (df_db, df_api) if len(p)]
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset="ts", keep="last").sort_values("ts").reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    if len(df) < MIN_BARS:
        return None
    return df


def simulate_macd_trail_tol(symbol: str, timeframe: str, df: pd.DataFrame) -> list[Trade]:
    """Strategy A, entry-gated: BUY only on the first bar where macd-signal clears a dynamic tolerance
    (max(0.04, 0.04*ATR14) - identical constants to the live 5m system's candle_confirmed mode) after
    the previous bar did NOT clear it. Exit unchanged: the same 2xATR ratcheting trailing stop as
    macd_trail (v1) - only the entry differs, to isolate entry vs exit as the source of v1's losses."""
    macd_v, sig_v, atr14 = df["macd"].to_numpy(), df["signal"].to_numpy(), df["atr14"].to_numpy()
    highs, lows, opens, closes = (df[c].to_numpy() for c in ("high", "low", "open", "close"))
    gap = macd_v - sig_v
    tol = np.where(np.isnan(atr14), 0.04, np.maximum(0.04, 0.04 * atr14))
    cleared = (~np.isnan(gap)) & (gap > tol)
    _, bear = raw_macd_crosses(df)
    bear_idx = np.flatnonzero(bear)

    trades, n, in_pos = [], len(df), False
    entry_i = entry_price = stop_level = peak = None
    for idx in range(2, n - 1):
        if not in_pos and cleared[idx] and not cleared[idx - 1] and idx + 1 < n:
            entry_i = idx + 1
            entry_price = opens[entry_i]
            peak = entry_price
            tol0 = 2.0 * atr14[entry_i] if not np.isnan(atr14[entry_i]) else entry_price * 0.02
            stop_level = entry_price - tol0
            in_pos = True
            continue
        if in_pos:
            j = idx
            peak = max(peak, highs[j])
            t = 2.0 * atr14[j] if not np.isnan(atr14[j]) else peak * 0.02
            stop_level = max(stop_level, peak - t)
            if lows[j] <= stop_level:
                exit_price = min(stop_level, opens[j])
                next_bear = bear_idx[bear_idx > j]
                next_bear_j = int(next_bear[0]) if len(next_bear) else None
                beat = (next_bear_j is not None) and (j < next_bear_j)
                saved = (next_bear_j - j) if beat else None
                trades.append(_make_trade("macd_trail_tol", timeframe, symbol, df, entry_i, entry_price, j, exit_price,
                                         "TRAIL_STOP", beat=beat if next_bear_j is not None else None, saved=saved))
                in_pos = False
    if in_pos:
        j = n - 1
        next_bear = bear_idx[bear_idx > j]
        beat = False if len(next_bear) else None
        trades.append(_make_trade("macd_trail_tol", timeframe, symbol, df, entry_i, entry_price, j, closes[j],
                                 "END_OF_DATA", beat=beat))
    return trades


def day_table(all_trades: dict[tuple[str, str], list[Trade]]) -> pd.DataFrame:
    rows = []
    for (strat, tf), trades in all_trades.items():
        if not trades:
            continue
        d = pd.DataFrame([{"entry_date": t.entry_ts.date(), "exit_date": t.exit_ts.date(), "pnl_net": t.pnl_net} for t in trades])
        entries_per_day = d.groupby("entry_date").size()
        closed = d.groupby("exit_date").agg(trades_closed=("pnl_net", "size"), wins=("pnl_net", lambda s: int((s > 0).sum())),
                                           net_pnl=("pnl_net", "sum")).reset_index().rename(columns={"exit_date": "day"})
        closed["trades_opened"] = closed["day"].map(entries_per_day).fillna(0).astype(int)
        closed = closed.sort_values("day").reset_index(drop=True)
        closed["win_rate"] = closed["wins"] / closed["trades_closed"]
        closed["cum_pnl"] = closed["net_pnl"].cumsum()
        closed["strategy"], closed["timeframe"] = strat, tf
        rows.append(closed)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out[["timeframe", "strategy", "day", "trades_opened", "trades_closed", "wins", "win_rate", "net_pnl", "cum_pnl"]]


def main() -> int:
    settings, log = init("backtest_new_strategies_v2")
    con = sqlite3.connect(settings.paths.db_file)
    cur = con.cursor()
    api_dir = settings.paths.live_data / "research" / "api_fetch"
    out_dir = settings.paths.live_data / "research" / "new_strategies_backtest_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_trades: dict[tuple[str, str], list[Trade]] = {}
    bar_count_before_after = []

    for tf in TIMEFRAMES:
        cur.execute("select distinct symbol from candles where timeframe = ? order by symbol", (tf,))
        symbols = [r[0] for r in cur.fetchall()]
        used, skipped = 0, 0
        bucket = {"baseline": [], "macd_trail": [], "macd_trail_tol": [], "signal_turn": [], "mfi_bounce": []}
        for sym in symbols:
            df = load_combined(con, sym, tf, api_dir)
            if df is None:
                skipped += 1
                continue
            if sym in ("GROWW", "MRF") and tf == "15m":
                cur.execute("select count(*) from candles where symbol=? and timeframe=?", (sym, tf))
                before = cur.fetchone()[0]
                bar_count_before_after.append((sym, tf, before, len(df)))
            df = add_indicators(df)
            used += 1
            bucket["baseline"] += simulate_baseline(sym, tf, df)
            bucket["macd_trail"] += simulate_macd_trail(sym, tf, df)
            bucket["macd_trail_tol"] += simulate_macd_trail_tol(sym, tf, df)
            bucket["signal_turn"] += simulate_signal_turn(sym, tf, df)
            bucket["mfi_bounce"] += simulate_mfi_bounce(sym, tf, df)
        print(f"[{tf}] symbols used={used} skipped(<{MIN_BARS} bars)={skipped}")
        for strat, trades in bucket.items():
            all_trades[(strat, tf)] = trades
            if trades:
                pd.DataFrame([t.__dict__ for t in trades]).to_parquet(out_dir / f"{strat}_{tf}.parquet")

    con.close()

    print("\n=== BEFORE/AFTER bar counts for previously-thin symbols (15m) ===")
    for sym, tf, before, after in bar_count_before_after:
        print(f"  {sym} [{tf}]: DB-only bars={before}  combined (DB + API-fetch) bars={after}")

    print("\n=== AGGREGATE: strategy x timeframe (combined dataset) ===")
    header = f"{'strategy':<16}{'tf':<5}{'trades':>7}{'win%':>7}{'avg%':>8}{'net_pnl':>14}{'PF':>7}{'avg_bars':>9}{'max_dd':>12}"
    print(header)
    for (strat, tf), trades in all_trades.items():
        s = summarize(trades)
        if s["trades"] == 0:
            print(f"{strat:<16}{tf:<5}{0:>7}")
            continue
        thin = "  (THIN n<15)" if s["trades"] < 15 else ""
        print(f"{strat:<16}{tf:<5}{s['trades']:>7}{s['win_rate']*100:>6.1f}%{s['avg_pct']*100:>7.2f}%"
             f"{s['net_pnl']:>14,.0f}{s['profit_factor']:>7.2f}{s['avg_bars_held']:>9.1f}{s['max_drawdown']:>12,.0f}{thin}")
        if strat in ("macd_trail", "macd_trail_tol") and "beat_macd_sell_rate" in s:
            saved_txt = f"{s['avg_bars_saved']:.1f}" if s.get("avg_bars_saved") is not None else "n/a"
            print(f"    -> beat MACD sell signal: {s['beat_macd_sell_rate']*100:.1f}% of {s['beat_macd_sell_n']} trades, avg bars saved={saved_txt}")

    print("\n=== DAY x TIMEFRAME x STRATEGY ===")
    dt = day_table(all_trades)
    if not dt.empty:
        dt = dt.sort_values(["timeframe", "strategy", "day"])
        with pd.option_context("display.max_rows", None, "display.width", 160):
            print(dt.to_string(index=False, formatters={
                "net_pnl": lambda v: f"{v:,.0f}", "cum_pnl": lambda v: f"{v:,.0f}", "win_rate": lambda v: f"{v*100:.0f}%"}))
        dt.to_csv(out_dir / "day_timeframe_strategy.csv", index=False)
    else:
        print("  no trades to report")

    print("\n=== TOP / BOTTOM 5 SYMBOLS BY NET PNL (per strategy x timeframe) ===")
    for (strat, tf), trades in all_trades.items():
        if not trades:
            continue
        top5, bot5 = top_bottom(trades)
        print(f"{strat} [{tf}]  best: " + ", ".join(f"{s}={v:,.0f}" for s, v in top5))
        print(f"{strat} [{tf}]  worst: " + ", ".join(f"{s}={v:,.0f}" for s, v in bot5))

    log.info("backtest_new_strategies_v2 complete", extra={"data": {
        "counts": {f"{k[0]}_{k[1]}": len(v) for k, v in all_trades.items()}}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
