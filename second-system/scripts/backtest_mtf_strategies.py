"""Strategies D (macd_mtf2) and E (macd_mtf3): multi-timeframe MACD-alignment entries, testing the
user's hypothesis that Strategy A's losses came from a weak ENTRY (any raw 15m crossover, including
noise) rather than the exit (a 2xATR trailing stop that already beats the MACD sell signal's own timing
on 100% of trades, per v1/v2). Idea: if 1m AND 5m (D), or 1m AND 5m AND 10m (E), MACD are ALL already
bullish, that predicts the slower 15m MACD will turn bullish too - entering on that alignment, instead of
waiting for 15m's own crossover, should catch the move earlier/cleaner.

Both D and E trade on the 15m bar series (that's the position's own holding timeframe) with the EXACT
SAME exit as macd_trail (Strategy A): a 2xATR dynamic ratcheting trailing stop, recomputed every 15m bar.
Only the entry rule changes. 1m/5m/10m are read-only inputs to the entry filter, never traded themselves.

Reuses backtest_new_strategies.py / _v2.py's cost model, Trade dataclass, fill convention and combined
data loader unchanged - only the entry logic and the multi-timeframe alignment plumbing are new here.

    python scripts/backtest_mtf_strategies.py
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from _bootstrap import init

from backend.core.timeframes import minutes as tf_minutes
from backend.data.resample import resample_bars
from backend.features.indicators import macd as macd_ind

from backtest_new_strategies import Trade, _make_trade, add_indicators, raw_macd_crosses, summarize, top_bottom
from backtest_new_strategies_v2 import load_combined, day_table

TIMEFRAME = "15m"
FAST_TFS = {"macd_mtf2": ["1m", "5m"], "macd_mtf3": ["1m", "5m", "10m"]}


def _with_macd(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    m = macd_ind(out["close"])
    out["macd"], out["signal"] = m["macd"], m["signal"]
    return out


def _bullish_asof(fast_df: pd.DataFrame, tf: str, target_close_ts: pd.Series) -> np.ndarray:
    """Bullish (macd>signal) state of the most recently CLOSED bar of `fast_df` at or before each
    timestamp in target_close_ts - no lookahead (only bars closed by that moment count)."""
    f = fast_df[["ts", "macd", "signal"]].copy()
    f["close_ts"] = f["ts"] + pd.Timedelta(minutes=tf_minutes(tf))
    f["bullish"] = (f["macd"] > f["signal"]) & f["macd"].notna() & f["signal"].notna()
    f = f[["close_ts", "bullish"]].sort_values("close_ts")
    target = pd.DataFrame({"close_ts": pd.Series(target_close_ts).reset_index(drop=True)})
    merged = pd.merge_asof(target, f, on="close_ts", direction="backward")
    return merged["bullish"].fillna(False).to_numpy()


def _classify_vs_native(idx: int, above_native: np.ndarray, bull_native: np.ndarray) -> dict:
    """Did this entry (signal bar idx) come before the native 15m MACD had even crossed bullish
    ('early', predictive), or after it had already been bullish for a while ('late'/'same',
    confirmatory)? 'unresolved' if the data ends before a comparison point is found."""
    n = len(above_native)
    if not above_native[idx]:
        j = idx + 1
        while j < n and not bull_native[j]:
            j += 1
        return {"cls": "early", "bars": j - idx} if j < n else {"cls": "unresolved", "bars": None}
    j = idx
    while j >= 0 and not bull_native[j]:
        j -= 1
    if j < 0:
        return {"cls": "unresolved", "bars": None}
    return {"cls": "same" if idx == j else "late", "bars": idx - j}


def simulate_mtf(label: str, symbol: str, df15: pd.DataFrame, fast_bullish: dict[str, np.ndarray]) -> tuple[list[Trade], list[dict]]:
    align = np.ones(len(df15), dtype=bool)
    for arr in fast_bullish.values():
        align &= arr
    prev_align = np.concatenate([[False], align[:-1]])
    entry_trigger = align & ~prev_align

    macd15, sig15 = df15["macd"].to_numpy(), df15["signal"].to_numpy()
    above_native = (macd15 > sig15) & ~np.isnan(macd15) & ~np.isnan(sig15)
    bull_native, _ = raw_macd_crosses(df15)
    highs, lows, opens, closes, atr14 = (df15[c].to_numpy() for c in ("high", "low", "open", "close", "atr14"))

    n = len(df15)
    trades: list[Trade] = []
    vs_native: list[dict] = []
    in_pos = False
    entry_i = entry_price = stop_level = peak = None
    for idx in range(2, n - 1):
        if not in_pos and entry_trigger[idx] and idx + 1 < n:
            entry_i = idx + 1
            entry_price = opens[entry_i]
            peak = entry_price
            tol0 = 2.0 * atr14[entry_i] if not np.isnan(atr14[entry_i]) else entry_price * 0.02
            stop_level = entry_price - tol0
            in_pos = True
            vs_native.append(_classify_vs_native(idx, above_native, bull_native))
            continue
        if in_pos:
            j = idx
            peak = max(peak, highs[j])
            tol = 2.0 * atr14[j] if not np.isnan(atr14[j]) else peak * 0.02
            stop_level = max(stop_level, peak - tol)
            if lows[j] <= stop_level:
                exit_price = min(stop_level, opens[j])
                trades.append(_make_trade(label, TIMEFRAME, symbol, df15, entry_i, entry_price, j, exit_price, "TRAIL_STOP"))
                in_pos = False
    if in_pos:
        j = n - 1
        trades.append(_make_trade(label, TIMEFRAME, symbol, df15, entry_i, entry_price, j, closes[j], "END_OF_DATA"))
    return trades, vs_native


def summarize_frame(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"trades": 0}
    pnl, pct, bars = df["pnl_net"].to_numpy(), df["pnl_net_pct"].to_numpy(), df["bars_held"].to_numpy()
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    cum = np.cumsum(pnl)
    dd = (cum - np.maximum.accumulate(cum)).min() if len(cum) else 0.0
    return {"trades": len(df), "win_rate": float((pnl > 0).mean()), "avg_pct": float(pct.mean()),
           "net_pnl": float(pnl.sum()),
           "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else 0.0),
           "avg_bars_held": float(bars.mean()), "max_drawdown": float(dd)}


def exit_reason_share(trades: list[Trade]) -> dict:
    total = sum(t.pnl_net for t in trades)
    eod = sum(t.pnl_net for t in trades if t.exit_reason == "END_OF_DATA")
    n_eod = sum(1 for t in trades if t.exit_reason == "END_OF_DATA")
    return {"eod_pnl_share_pct": (eod / total * 100.0) if total else None, "n_eod": n_eod, "n_total": len(trades)}


def vs_native_summary(vs_native: list[dict]) -> dict:
    resolved = [v for v in vs_native if v["cls"] != "unresolved"]
    early = [v for v in resolved if v["cls"] == "early"]
    return {"n_entries": len(vs_native), "n_resolved": len(resolved), "n_unresolved": len(vs_native) - len(resolved),
           "early_rate": (len(early) / len(resolved)) if resolved else None,
           "avg_bars_early": (float(np.mean([v["bars"] for v in early]))) if early else None,
           "n_early": len(early), "n_late_or_same": len(resolved) - len(early)}


def main() -> int:
    settings, log = init("backtest_mtf_strategies")
    con = sqlite3.connect(settings.paths.db_file)
    cur = con.cursor()
    api_dir = settings.paths.live_data / "research" / "api_fetch"
    out_dir = settings.paths.live_data / "research" / "mtf_backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    cur.execute("select distinct symbol from candles where timeframe = '15m' order by symbol")
    symbols = [r[0] for r in cur.fetchall()]

    all_trades: dict[str, list[Trade]] = {"macd_mtf2": [], "macd_mtf3": []}
    all_vs_native: dict[str, list[dict]] = {"macd_mtf2": [], "macd_mtf3": []}
    used, skipped = 0, 0

    for sym in symbols:
        df1 = load_combined(con, sym, "1m", api_dir)
        df5 = load_combined(con, sym, "5m", api_dir)
        df15 = load_combined(con, sym, "15m", api_dir)
        if df1 is None or df5 is None or df15 is None:
            skipped += 1
            continue
        df1m = _with_macd(df1)
        df5m = _with_macd(df5)
        df15m = add_indicators(df15)
        df10 = resample_bars(df5[["ts", "open", "high", "low", "close", "volume"]], "10m")
        df10m = _with_macd(df10)
        used += 1

        close_ts_15 = df15m["ts"] + pd.Timedelta(minutes=15)
        bull_1m = _bullish_asof(df1m, "1m", close_ts_15)
        bull_5m = _bullish_asof(df5m, "5m", close_ts_15)
        bull_10m = _bullish_asof(df10m, "10m", close_ts_15)

        t2, v2 = simulate_mtf("macd_mtf2", sym, df15m, {"1m": bull_1m, "5m": bull_5m})
        t3, v3 = simulate_mtf("macd_mtf3", sym, df15m, {"1m": bull_1m, "5m": bull_5m, "10m": bull_10m})
        all_trades["macd_mtf2"] += t2
        all_vs_native["macd_mtf2"] += v2
        all_trades["macd_mtf3"] += t3
        all_vs_native["macd_mtf3"] += v3

    con.close()
    print(f"[15m] symbols used={used} skipped(<60 bars on 1m/5m/15m)={skipped}")

    for strat, trades in all_trades.items():
        if trades:
            pd.DataFrame([t.__dict__ for t in trades]).to_parquet(out_dir / f"{strat}_15m.parquet")

    # --- reuse v2's already-computed baseline/macd_trail/macd_trail_tol summaries, don't re-run them ---
    v2_dir = settings.paths.live_data / "research" / "new_strategies_backtest_v2"
    comparison_rows = []
    for strat in ("baseline", "macd_trail", "macd_trail_tol"):
        p = v2_dir / f"{strat}_15m.parquet"
        s = summarize_frame(pd.read_parquet(p)) if p.exists() else {"trades": 0}
        comparison_rows.append((strat, s))
    for strat, trades in all_trades.items():
        s = summarize([t for t in trades]) if trades else {"trades": 0}
        comparison_rows.append((strat, s))

    print("\n=== AGGREGATE: 15m, baseline/A/A-tol vs D (macd_mtf2) / E (macd_mtf3) ===")
    header = f"{'strategy':<16}{'trades':>7}{'win%':>7}{'avg%':>8}{'net_pnl':>14}{'PF':>7}{'avg_bars':>9}{'max_dd':>12}"
    print(header)
    for strat, s in comparison_rows:
        if s.get("trades", 0) == 0:
            print(f"{strat:<16}{0:>7}  (no trades)")
            continue
        thin = "  (THIN n<15)" if s["trades"] < 15 else ""
        print(f"{strat:<16}{s['trades']:>7}{s['win_rate']*100:>6.1f}%{s['avg_pct']*100:>7.2f}%"
             f"{s['net_pnl']:>14,.0f}{s['profit_factor']:>7.2f}{s['avg_bars_held']:>9.1f}{s['max_drawdown']:>12,.0f}{thin}")

    print("\n=== D/E trade counts vs original macd_trail (should be far fewer - AND-filter is strict) ===")
    mtrail_n = next((s["trades"] for strat, s in comparison_rows if strat == "macd_trail"), 0)
    for strat in ("macd_mtf2", "macd_mtf3"):
        n = len(all_trades[strat])
        print(f"  {strat}: {n} trades  (macd_trail had {mtrail_n})")

    print("\n=== exit-reason composition (how much pnl is real closed trades vs unrealized END_OF_DATA marks) ===")
    for strat in ("macd_mtf2", "macd_mtf3"):
        r = exit_reason_share(all_trades[strat])
        share_txt = f"{r['eod_pnl_share_pct']:.1f}%" if r["eod_pnl_share_pct"] is not None else "n/a"
        print(f"  {strat}: {r['n_eod']}/{r['n_total']} trades still open at END_OF_DATA, "
             f"{share_txt} of total pnl is unrealized marks")

    print("\n=== does multi-timeframe alignment front-run the native 15m MACD crossover? ===")
    for strat in ("macd_mtf2", "macd_mtf3"):
        r = vs_native_summary(all_vs_native[strat])
        early_txt = f"{r['early_rate']*100:.1f}%" if r["early_rate"] is not None else "n/a"
        avg_txt = f"{r['avg_bars_early']:.1f}" if r["avg_bars_early"] is not None else "n/a"
        print(f"  {strat}: {r['n_entries']} entries ({r['n_unresolved']} unresolved/excluded) - "
             f"{early_txt} entered BEFORE the native 15m crossover (avg {avg_txt} bars early), "
             f"{r['n_late_or_same']} entered at/after it (confirmatory, not predictive)")

    print("\n=== DAY x STRATEGY (15m, macd_mtf2 / macd_mtf3) ===")
    dt = day_table({(strat, "15m"): trades for strat, trades in all_trades.items()})
    if not dt.empty:
        dt = dt.sort_values(["strategy", "day"])
        with pd.option_context("display.max_rows", None, "display.width", 160):
            print(dt.to_string(index=False, formatters={
                "net_pnl": lambda v: f"{v:,.0f}", "cum_pnl": lambda v: f"{v:,.0f}", "win_rate": lambda v: f"{v*100:.0f}%"}))
        dt.to_csv(out_dir / "day_strategy_15m.csv", index=False)
    else:
        print("  no trades to report")

    print("\n=== TOP / BOTTOM 5 SYMBOLS BY NET PNL ===")
    for strat, trades in all_trades.items():
        if not trades:
            continue
        top5, bot5 = top_bottom(trades)
        print(f"{strat}  best: " + ", ".join(f"{s}={v:,.0f}" for s, v in top5))
        print(f"{strat}  worst: " + ", ".join(f"{s}={v:,.0f}" for s, v in bot5))

    log.info("backtest_mtf_strategies complete", extra={"data": {
        "counts": {k: len(v) for k, v in all_trades.items()}}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
