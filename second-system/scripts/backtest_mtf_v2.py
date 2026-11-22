"""v2 of the multi-timeframe research round, re-specified by the user after the first mtf fork was
stopped mid-flight:

  - Strategy D/E no longer use Strategy A's ATR trailing stop. They are baseline-shaped (enter on a
    bullish signal, exit on the opposite bearish signal) - the only twist is that the bullish/bearish
    signal is PREDICTED early from faster timeframes all agreeing, instead of waiting for the native 15m
    MACD/signal crossover (which the user's own theory says exits too late, after price has already
    started falling).
  - Every strategy this round (shared 5 + D/E) runs on a clean, continuous 3-trading-day window only
    (2026-11-18/19/20 - confirmed this is exactly what's in data/research/api_fetch/{1m,5m,15m}, the
    official Angel One candles fetched by two earlier forks), no blending with the older, patchier
    tick-built DB history - this keeps every comparison in this round apples-to-apples.
  - The 5 shared strategies (baseline, macd_trail, macd_trail_tol, signal_turn, mfi_bounce) are run on
    BOTH nifty50 and nifty200 universes, same window, to test the user's hypothesis that NIFTY200's
    thinner-liquidity names (not the strategies themselves) are the main source of the losses seen so far.
  - D and E are 15m-only, NIFTY50-only, per the user's explicit instruction this round.

Reuses backtest_new_strategies.py / _v2.py's Trade dataclass, cost model, fill convention, summarize(),
day_table() unchanged - only the data loader (API-fetch-only, no DB blend) and the D/E strategies are new.

    python scripts/backtest_mtf_v2.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from _bootstrap import init

from backend.data.resample import resample_bars
from backend.data.universe import load_universe
from backend.features.indicators import macd as macd_ind

from backtest_new_strategies import (
    MIN_BARS, Trade, _make_trade, add_indicators, raw_macd_crosses, summarize, top_bottom,
    simulate_baseline, simulate_macd_trail, simulate_signal_turn, simulate_mfi_bounce,
)
from backtest_new_strategies_v2 import simulate_macd_trail_tol, day_table

API_DAYS = [pd.Timestamp("2026-11-18").date(), pd.Timestamp("2026-11-19").date(), pd.Timestamp("2026-11-20").date()]
SHARED_TFS = ["15m", "5m"]
TF_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15}


def load_api_only(symbol: str, timeframe: str, api_dir: Path) -> pd.DataFrame | None:
    path = api_dir / timeframe / f"{symbol}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["ts"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df = df.sort_values("ts").drop_duplicates(subset="ts").reset_index(drop=True)
    if len(df) < MIN_BARS:
        return None
    return df


def bullish_state(df: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    """ts = bar start, close_ts = bar close, bullish = macd > signal on that closed bar."""
    m = macd_ind(df["close"])
    out = pd.DataFrame({"close_ts": df["ts"] + pd.Timedelta(minutes=tf_minutes),
                       "bullish": (m["macd"] > m["signal"]).to_numpy()})
    return out.dropna(subset=["bullish"]).sort_values("close_ts").reset_index(drop=True)


def align_to_15m(df15: pd.DataFrame, fast_states: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For each 15m bar's own close time, the most recent (already-closed) bullish/bearish state of each
    faster timeframe - no lookahead, matched on close_ts with merge_asof(direction='backward')."""
    base = pd.DataFrame({"close_ts": df15["ts"] + pd.Timedelta(minutes=15)}).reset_index().rename(columns={"index": "i"})
    for tf, states in fast_states.items():
        base = pd.merge_asof(base.sort_values("close_ts"), states.rename(columns={"bullish": f"bull_{tf}"}),
                            on="close_ts", direction="backward")
    return base.sort_values("i").reset_index(drop=True)


def simulate_mtf(symbol: str, df15: pd.DataFrame, aligned: pd.DataFrame, tfs: list[str], label: str) -> list[Trade]:
    bull15, bear15 = raw_macd_crosses(df15)
    bull_idx, bear_idx = np.flatnonzero(bull15), np.flatnonzero(bear15)
    cols = [f"bull_{tf}" for tf in tfs]
    bull_all = aligned[cols].all(axis=1).to_numpy()
    valid = ~aligned[cols].isna().any(axis=1).to_numpy()
    bear_all = (~aligned[cols].fillna(True)).all(axis=1).to_numpy() & valid

    opens, closes = df15["open"].to_numpy(), df15["close"].to_numpy()
    n = len(df15)
    trades, in_pos = [], False
    entry_i = entry_price = None
    entry_lead = exit_lead = None

    def nearest_signed(idx_arr: np.ndarray, j: int) -> int | None:
        if len(idx_arr) == 0:
            return None
        k = int(idx_arr[np.argmin(np.abs(idx_arr - j))])
        return k - j   # positive = native crossing comes AFTER j -> predicted signal led (fired early)

    for i in range(1, n - 1):
        if not valid[i] or not valid[i - 1]:
            continue
        if not in_pos:
            if bull_all[i] and not bull_all[i - 1]:
                entry_i, entry_price, in_pos = i + 1, opens[i + 1], True
                entry_lead = nearest_signed(bull_idx, i)
        else:
            if bear_all[i] and not bear_all[i - 1]:
                exit_j, exit_price = i + 1, opens[i + 1]
                exit_lead = nearest_signed(bear_idx, i)
                t = _make_trade(label, "15m", symbol, df15, entry_i, entry_price, exit_j, exit_price, "MTF_PREDICTED_SELL")
                t.bars_saved_vs_macd_sell = exit_lead   # reuse this field: signed bars vs nearest native 15m bear-cross
                t.beat_macd_sell = entry_lead           # reuse this field: signed bars vs nearest native 15m bull-cross (entry side)
                trades.append(t)
                in_pos = False
    if in_pos:
        trades.append(_make_trade(label, "15m", symbol, df15, entry_i, entry_price, n - 1, closes[-1], "END_OF_DATA"))
    return trades


def realized_split(trades: list[Trade]) -> tuple[float, float, int, int]:
    realized = sum(t.pnl_net for t in trades if t.exit_reason != "END_OF_DATA")
    unrealized = sum(t.pnl_net for t in trades if t.exit_reason == "END_OF_DATA")
    n_realized = sum(1 for t in trades if t.exit_reason != "END_OF_DATA")
    n_unrealized = sum(1 for t in trades if t.exit_reason == "END_OF_DATA")
    return realized, unrealized, n_realized, n_unrealized


def main() -> int:
    settings, log = init("backtest_mtf_v2")
    api_dir = settings.paths.live_data / "research" / "api_fetch"
    out_dir = settings.paths.live_data / "research" / "mtf_backtest_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    nifty50 = set(load_universe(settings, "nifty50"))
    nifty200 = set(load_universe(settings, "nifty200"))
    print(f"nifty50={len(nifty50)} nifty200={len(nifty200)} overlap={len(nifty50 & nifty200)}")

    # -------- confirm the 3-day window + data completeness --------
    print(f"\n3-day window used (API-fetch only, no DB blend): {API_DAYS}")
    for tf in ["1m", "5m", "15m"]:
        files = list((api_dir / tf).glob("*.parquet"))
        print(f"  api_fetch/{tf}: {len(files)} symbol files")

    # -------- shared strategies: nifty50 vs nifty200, 15m & 5m --------
    all_trades: dict[tuple[str, str, str], list[Trade]] = {}   # (strategy, tf, universe) -> trades
    for universe_name, universe_syms in (("nifty50", nifty50), ("nifty200", nifty200)):
        for tf in SHARED_TFS:
            bucket = {"baseline": [], "macd_trail": [], "macd_trail_tol": [], "signal_turn": [], "mfi_bounce": []}
            used = skipped = 0
            for sym in sorted(universe_syms):
                df = load_api_only(sym, tf, api_dir)
                if df is None:
                    skipped += 1
                    continue
                df = add_indicators(df)
                used += 1
                bucket["baseline"] += simulate_baseline(sym, tf, df)
                bucket["macd_trail"] += simulate_macd_trail(sym, tf, df)
                bucket["macd_trail_tol"] += simulate_macd_trail_tol(sym, tf, df)
                bucket["signal_turn"] += simulate_signal_turn(sym, tf, df)
                bucket["mfi_bounce"] += simulate_mfi_bounce(sym, tf, df)
            print(f"[{universe_name}/{tf}] symbols used={used} skipped(<{MIN_BARS} bars in 3-day window)={skipped}")
            for strat, trades in bucket.items():
                all_trades[(strat, tf, universe_name)] = trades
                if trades:
                    pd.DataFrame([t.__dict__ for t in trades]).to_parquet(out_dir / f"{strat}_{tf}_{universe_name}.parquet")

    # -------- Strategy D / E: nifty50, 15m only --------
    mtf_trades: dict[str, list[Trade]] = {"macd_mtf_d": [], "macd_mtf_e": []}
    used_mtf = skipped_mtf = 0
    for sym in sorted(nifty50):
        df15 = load_api_only(sym, "15m", api_dir)
        df1 = load_api_only(sym, "1m", api_dir)
        df5 = load_api_only(sym, "5m", api_dir)
        if df15 is None or df1 is None or df5 is None:
            skipped_mtf += 1
            continue
        df3 = resample_bars(df1, "3m")
        df10 = resample_bars(df5, "10m")
        if len(df3) < 20 or len(df10) < 10:
            skipped_mtf += 1
            continue
        df15 = add_indicators(df15)
        states = {
            "1m": bullish_state(df1, 1), "3m": bullish_state(df3, 3),
            "5m": bullish_state(df5, 5), "10m": bullish_state(df10, 10),
        }
        aligned = align_to_15m(df15, states)
        used_mtf += 1
        mtf_trades["macd_mtf_d"] += simulate_mtf(sym, df15, aligned, ["1m", "3m", "5m"], "macd_mtf_d")
        mtf_trades["macd_mtf_e"] += simulate_mtf(sym, df15, aligned, ["1m", "3m", "5m", "10m"], "macd_mtf_e")
    print(f"[nifty50/15m, D&E] symbols used={used_mtf} skipped={skipped_mtf}")
    for strat, trades in mtf_trades.items():
        all_trades[(strat, "15m", "nifty50")] = trades
        if trades:
            pd.DataFrame([t.__dict__ for t in trades]).to_parquet(out_dir / f"{strat}_15m_nifty50.parquet")

    # -------- aggregate report --------
    print("\n=== AGGREGATE: strategy x timeframe x universe (3-day window) ===")
    header = f"{'strategy':<16}{'tf':<5}{'universe':<10}{'trades':>7}{'win%':>7}{'avg%':>8}{'net_pnl':>14}{'PF':>7}{'avg_bars':>9}  realized/unrealized"
    print(header)
    for (strat, tf, uni), trades in all_trades.items():
        s = summarize(trades)
        if s["trades"] == 0:
            print(f"{strat:<16}{tf:<5}{uni:<10}{0:>7}")
            continue
        real, unreal, nr, nu = realized_split(trades)
        thin = "  (THIN)" if nr < 10 else ""
        print(f"{strat:<16}{tf:<5}{uni:<10}{s['trades']:>7}{s['win_rate']*100:>6.1f}%{s['avg_pct']*100:>7.2f}%"
             f"{s['net_pnl']:>14,.0f}{s['profit_factor']:>7.2f}{s['avg_bars_held']:>9.1f}"
             f"   realized={real:,.0f}(n={nr}) unrealized={unreal:,.0f}(n={nu}){thin}")

    print("\n=== Strategy D/E entry/exit timing vs native 15m crossover (signed bars; +ve = predicted led/fired earlier) ===")
    for strat in ("macd_mtf_d", "macd_mtf_e"):
        trades = all_trades.get((strat, "15m", "nifty50"), [])
        entry_leads = [t.beat_macd_sell for t in trades if t.beat_macd_sell is not None]
        exit_leads = [t.bars_saved_vs_macd_sell for t in trades if t.bars_saved_vs_macd_sell is not None]
        print(f"{strat}: n_trades={len(trades)}  entries_with_native_match={len(entry_leads)} "
             f"avg_entry_lead_bars={np.mean(entry_leads) if entry_leads else float('nan'):.2f}  "
             f"exits_with_native_match={len(exit_leads)} avg_exit_lead_bars={np.mean(exit_leads) if exit_leads else float('nan'):.2f}")

    print("\n=== DAY x TIMEFRAME x STRATEGY (nifty50 only, this round's 3-day window) ===")
    nifty50_trades = {(s, tf): tr for (s, tf, uni), tr in all_trades.items() if uni == "nifty50"}
    dt = day_table(nifty50_trades)
    if not dt.empty:
        dt = dt.sort_values(["timeframe", "strategy", "day"])
        with pd.option_context("display.max_rows", None, "display.width", 160):
            print(dt.to_string(index=False, formatters={
                "net_pnl": lambda v: f"{v:,.0f}", "cum_pnl": lambda v: f"{v:,.0f}", "win_rate": lambda v: f"{v*100:.0f}%"}))
        dt.to_csv(out_dir / "day_timeframe_strategy_nifty50.csv", index=False)

    log.info("backtest_mtf_v2 complete", extra={"data": {
        "counts": {f"{k[0]}_{k[1]}_{k[2]}": len(v) for k, v in all_trades.items()}}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
