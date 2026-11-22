"""Offline research backtest for 3 candidate strategies, run BEFORE building any live subsystem for
them. Reads candles straight out of the live DB (data/algo.db) - the only data covering all 200 NIFTY200
symbols at 5m/15m right now. Read-only: touches no existing strategy/config/runner code.

    python scripts/backtest_new_strategies.py

Strategies (see each simulate_* function for the exact rule - this intentionally duplicates nothing from
backend/strategies since all 3 are path-dependent, bar-by-bar exits that backend/research/simple_backtester's
fixed stop/target scan_exit cannot express):
  A  macd_trail   - raw MACD/signal crossover entry, ATR-based ratcheting trailing stop exit (no wait for
                    the MACD sell signal).
  B  signal_turn  - buys/sells on the MACD *signal line's own* local turning points (dynamic tolerance).
  C  mfi_bounce   - buys the bounce off an MFI<20 dip, sells the roll-over of an MFI>80 spike.
  baseline        - plain MACD/signal crossover both ways (buy on bull cross, sell on next bear cross) -
                    the yardstick the 3 new ones must beat.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from _bootstrap import init

from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm
from backend.features.indicators import atr as atr_ind
from backend.features.indicators import macd as macd_ind
from backend.features.indicators import mfi as mfi_ind

NOTIONAL = 1_000_000.0   # flat notional per trade ("unlimited capital" = no cap on qty/concurrent positions)
TIMEFRAMES = ["15m", "5m"]
MIN_BARS = 60


@dataclass
class Trade:
    strategy: str
    timeframe: str
    symbol: str
    entry_ts: pd.Timestamp
    entry_price: float
    exit_ts: pd.Timestamp
    exit_price: float
    qty: int
    exit_reason: str
    pnl_net: float
    pnl_net_pct: float
    bars_held: int
    beat_macd_sell: bool | None = None       # strategy A only
    bars_saved_vs_macd_sell: int | None = None


def load_candles(con: sqlite3.Connection, symbol: str, timeframe: str) -> pd.DataFrame | None:
    df = pd.read_sql_query(
        "select ts_start, open, high, low, close, volume from candles "
        "where symbol = ? and timeframe = ? order by ts_start", con, params=(symbol, timeframe))
    if len(df) < MIN_BARS:
        return None
    df["ts"] = pd.to_datetime(df["ts_start"], utc=False)
    df = df.drop(columns=["ts_start"]).reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    m = macd_ind(out["close"])
    out["macd"], out["signal"] = m["macd"], m["signal"]
    out["mfi"] = mfi_ind(out["high"], out["low"], out["close"], out["volume"], 14)
    out["atr14"] = atr_ind(out["high"], out["low"], out["close"], 14)
    out["signal_tol"] = out["signal"].diff().rolling(20, min_periods=20).std()
    out["mfi_tol"] = out["mfi"].diff().rolling(20, min_periods=20).std()
    return out


def _cost(entry_price: float, exit_price: float, qty: int, entry_ts, exit_ts) -> float:
    overnight = pd.Timestamp(exit_ts).date() != pd.Timestamp(entry_ts).date()
    return cm.actual_trade_cost(entry_price, exit_price, qty, Side.BUY, Horizon.INTRADAY, overnight).total


def _make_trade(strategy, timeframe, symbol, df, entry_i, entry_price, exit_j, exit_price, exit_reason,
                beat=None, saved=None) -> Trade:
    qty = max(1, int(NOTIONAL // entry_price))
    costs = _cost(entry_price, exit_price, qty, df["ts"].iloc[entry_i], df["ts"].iloc[exit_j])
    pnl_gross = (exit_price - entry_price) * qty
    pnl_net = pnl_gross - costs
    return Trade(strategy=strategy, timeframe=timeframe, symbol=symbol,
                entry_ts=df["ts"].iloc[entry_i], entry_price=entry_price,
                exit_ts=df["ts"].iloc[exit_j], exit_price=exit_price, qty=qty, exit_reason=exit_reason,
                pnl_net=pnl_net, pnl_net_pct=pnl_net / (entry_price * qty), bars_held=exit_j - entry_i,
                beat_macd_sell=beat, bars_saved_vs_macd_sell=saved)


def raw_macd_crosses(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    macd_v, sig_v = df["macd"].to_numpy(), df["signal"].to_numpy()
    above = macd_v > sig_v
    valid = (~pd.isna(macd_v)) & (~pd.isna(sig_v))
    bull = valid & above & np.concatenate([[False], ~above[:-1] & valid[:-1]])
    bear = valid & (~above) & np.concatenate([[False], above[:-1] & valid[:-1]])
    return bull, bear


def simulate_baseline(symbol: str, timeframe: str, df: pd.DataFrame) -> list[Trade]:
    bull, bear = raw_macd_crosses(df)
    trades, n, i, in_pos = [], len(df), 0, False
    entry_i = entry_price = None
    for idx in range(2, n - 1):
        if not in_pos and bull[idx] and idx + 1 < n:
            entry_i, entry_price, in_pos = idx + 1, df["open"].iloc[idx + 1], True
        elif in_pos and bear[idx] and idx + 1 < n:
            exit_j, exit_price = idx + 1, df["open"].iloc[idx + 1]
            trades.append(_make_trade("baseline", timeframe, symbol, df, entry_i, entry_price, exit_j, exit_price, "MACD_SELL"))
            in_pos = False
    if in_pos:
        trades.append(_make_trade("baseline", timeframe, symbol, df, entry_i, entry_price, n - 1, df["close"].iloc[-1], "END_OF_DATA"))
    return trades


def simulate_macd_trail(symbol: str, timeframe: str, df: pd.DataFrame) -> list[Trade]:
    bull, bear = raw_macd_crosses(df)
    bear_idx = np.flatnonzero(bear)
    trades, n, in_pos = [], len(df), False
    entry_i = entry_price = stop_level = peak = None
    highs, lows, opens, closes, atr14 = (df[c].to_numpy() for c in ("high", "low", "open", "close", "atr14"))
    for idx in range(2, n - 1):
        if not in_pos and bull[idx] and idx + 1 < n:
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
            tol = 2.0 * atr14[j] if not np.isnan(atr14[j]) else peak * 0.02
            stop_level = max(stop_level, peak - tol)
            if lows[j] <= stop_level:
                exit_price = min(stop_level, opens[j])
                next_bear = bear_idx[bear_idx > j]
                next_bear_j = int(next_bear[0]) if len(next_bear) else None
                beat = (next_bear_j is not None) and (j < next_bear_j)
                saved = (next_bear_j - j) if beat else None
                trades.append(_make_trade("macd_trail", timeframe, symbol, df, entry_i, entry_price, j, exit_price,
                                         "TRAIL_STOP", beat=beat if next_bear_j is not None else None, saved=saved))
                in_pos = False
    if in_pos:
        j = n - 1
        next_bear = bear_idx[bear_idx > j]
        beat = False if len(next_bear) else None
        trades.append(_make_trade("macd_trail", timeframe, symbol, df, entry_i, entry_price, j, closes[j],
                                 "END_OF_DATA", beat=beat))
    return trades


def simulate_signal_turn(symbol: str, timeframe: str, df: pd.DataFrame) -> list[Trade]:
    sig, tol = df["signal"].to_numpy(), df["signal_tol"].to_numpy()
    opens, closes = df["open"].to_numpy(), df["close"].to_numpy()
    trades, n, in_pos = [], len(df), False
    entry_i = entry_price = None
    for i in range(2, n - 1):
        if np.isnan(sig[i]) or np.isnan(sig[i - 1]) or np.isnan(sig[i - 2]) or np.isnan(tol[i]):
            continue
        if not in_pos:
            if sig[i - 2] > sig[i - 1] and (sig[i] - sig[i - 1]) > tol[i] and i + 1 < n:
                entry_i, entry_price, in_pos = i + 1, opens[i + 1], True
        else:
            if sig[i - 2] < sig[i - 1] and (sig[i - 1] - sig[i]) > tol[i] and i + 1 < n:
                exit_j, exit_price = i + 1, opens[i + 1]
                trades.append(_make_trade("signal_turn", timeframe, symbol, df, entry_i, entry_price, exit_j, exit_price, "SIGNAL_TURN_DOWN"))
                in_pos = False
    if in_pos:
        trades.append(_make_trade("signal_turn", timeframe, symbol, df, entry_i, entry_price, n - 1, closes[-1], "END_OF_DATA"))
    return trades


def simulate_mfi_bounce(symbol: str, timeframe: str, df: pd.DataFrame) -> list[Trade]:
    mfi_v, tol = df["mfi"].to_numpy(), df["mfi_tol"].to_numpy()
    opens, closes = df["open"].to_numpy(), df["close"].to_numpy()
    trades, n = [], len(df)
    in_pos, watching_os, watching_ob = False, False, False
    running_min = running_max = None
    entry_i = entry_price = None
    for i in range(1, n - 1):
        if np.isnan(mfi_v[i]) or np.isnan(mfi_v[i - 1]):
            continue
        if not in_pos:
            if not watching_os and mfi_v[i - 1] >= 20 and mfi_v[i] < 20:
                watching_os, running_min = True, mfi_v[i]
            elif watching_os:
                if mfi_v[i] >= 20:
                    watching_os = False
                else:
                    running_min = min(running_min, mfi_v[i])
                    if not np.isnan(tol[i]) and (mfi_v[i] - running_min) > tol[i] and i + 1 < n:
                        entry_i, entry_price, in_pos = i + 1, opens[i + 1], True
                        watching_os = False
        else:
            if not watching_ob and mfi_v[i - 1] <= 80 and mfi_v[i] > 80:
                watching_ob, running_max = True, mfi_v[i]
            elif watching_ob:
                if mfi_v[i] <= 80:
                    watching_ob = False
                else:
                    running_max = max(running_max, mfi_v[i])
                    if not np.isnan(tol[i]) and (running_max - mfi_v[i]) > tol[i] and i + 1 < n:
                        exit_j, exit_price = i + 1, opens[i + 1]
                        trades.append(_make_trade("mfi_bounce", timeframe, symbol, df, entry_i, entry_price, exit_j, exit_price, "MFI_ROLLOVER"))
                        in_pos, watching_ob = False, False
    if in_pos:
        trades.append(_make_trade("mfi_bounce", timeframe, symbol, df, entry_i, entry_price, n - 1, closes[-1], "END_OF_DATA"))
    return trades


def summarize(trades: list[Trade]) -> dict:
    if not trades:
        return {"trades": 0}
    pnl = np.array([t.pnl_net for t in trades])
    pct = np.array([t.pnl_net_pct for t in trades])
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    cum = np.cumsum(pnl)
    running_max = np.maximum.accumulate(cum)
    dd = (cum - running_max).min() if len(cum) else 0.0
    bars = np.array([t.bars_held for t in trades])
    out = {
        "trades": len(trades), "win_rate": float((pnl > 0).mean()), "avg_pct": float(pct.mean()),
        "net_pnl": float(pnl.sum()),
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else 0.0),
        "avg_bars_held": float(bars.mean()), "max_drawdown": float(dd),
    }
    beat = [t.beat_macd_sell for t in trades if t.beat_macd_sell is not None]
    if beat:
        saved = [t.bars_saved_vs_macd_sell for t in trades if t.bars_saved_vs_macd_sell is not None]
        out["beat_macd_sell_rate"] = float(np.mean(beat))
        out["avg_bars_saved"] = float(np.mean(saved)) if saved else None
        out["beat_macd_sell_n"] = len(beat)
    return out


def top_bottom(trades: list[Trade], n=5) -> tuple[list, list]:
    by_sym: dict[str, float] = {}
    for t in trades:
        by_sym[t.symbol] = by_sym.get(t.symbol, 0.0) + t.pnl_net
    ranked = sorted(by_sym.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:n], ranked[-n:]


def main() -> int:
    settings, log = init("backtest_new_strategies")
    con = sqlite3.connect(settings.paths.db_file)
    cur = con.cursor()
    out_dir = settings.paths.live_data / "research" / "new_strategies_backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_trades: dict[tuple[str, str], list[Trade]] = {}
    skipped_report: dict[str, int] = {}

    for tf in TIMEFRAMES:
        cur.execute("select distinct symbol from candles where timeframe = ? order by symbol", (tf,))
        symbols = [r[0] for r in cur.fetchall()]
        used, skipped = 0, 0
        bucket = {"baseline": [], "macd_trail": [], "signal_turn": [], "mfi_bounce": []}
        for sym in symbols:
            df = load_candles(con, sym, tf)
            if df is None:
                skipped += 1
                continue
            df = add_indicators(df)
            used += 1
            bucket["baseline"] += simulate_baseline(sym, tf, df)
            bucket["macd_trail"] += simulate_macd_trail(sym, tf, df)
            bucket["signal_turn"] += simulate_signal_turn(sym, tf, df)
            bucket["mfi_bounce"] += simulate_mfi_bounce(sym, tf, df)
        print(f"[{tf}] symbols used={used} skipped(<{MIN_BARS} bars)={skipped}")
        skipped_report[tf] = skipped
        for strat, trades in bucket.items():
            all_trades[(strat, tf)] = trades
            if trades:
                pd.DataFrame([t.__dict__ for t in trades]).to_parquet(out_dir / f"{strat}_{tf}.parquet")

    con.close()

    print("\n=== AGGREGATE: strategy x timeframe ===")
    header = f"{'strategy':<12}{'tf':<5}{'trades':>7}{'win%':>7}{'avg%':>8}{'net_pnl':>14}{'PF':>7}{'avg_bars':>9}{'max_dd':>12}"
    print(header)
    for (strat, tf), trades in all_trades.items():
        s = summarize(trades)
        if s["trades"] == 0:
            print(f"{strat:<12}{tf:<5}{0:>7}")
            continue
        thin = "  (THIN n<15)" if s["trades"] < 15 else ""
        print(f"{strat:<12}{tf:<5}{s['trades']:>7}{s['win_rate']*100:>6.1f}%{s['avg_pct']*100:>7.2f}%"
             f"{s['net_pnl']:>14,.0f}{s['profit_factor']:>7.2f}{s['avg_bars_held']:>9.1f}{s['max_drawdown']:>12,.0f}{thin}")
        if strat == "macd_trail" and "beat_macd_sell_rate" in s:
            print(f"    -> beat MACD sell signal: {s['beat_macd_sell_rate']*100:.1f}% of {s['beat_macd_sell_n']} trades "
                 f"with a next bear-cross, avg bars saved={s['avg_bars_saved']:.1f}" if s["avg_bars_saved"] else "")

    print("\n=== TOP / BOTTOM 5 SYMBOLS BY NET PNL (per strategy x timeframe) ===")
    for (strat, tf), trades in all_trades.items():
        if not trades:
            continue
        top5, bot5 = top_bottom(trades)
        print(f"{strat} [{tf}]  best: " + ", ".join(f"{s}={v:,.0f}" for s, v in top5))
        print(f"{strat} [{tf}]  worst: " + ", ".join(f"{s}={v:,.0f}" for s, v in bot5))

    print(f"\nskipped-for-insufficient-bars per timeframe: {skipped_report}")
    log.info("backtest_new_strategies complete", extra={"data": {
        "counts": {f"{k[0]}_{k[1]}": len(v) for k, v in all_trades.items()}}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
