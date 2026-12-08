"""Parity check for Sys3's `mtf_entry_mode: forming15_at_5m` entry: the research engine (scripts/research_sys3_early_k.py, `early k` entry + live Sys3 forced exit,
mode "D") against the REAL SimpleRunner fed the same candles.

    python scripts/replay_sys3_early_parity.py [--days 5] [--k 0.09] [--symbols RELIANCE,TCS,...] [--end 2026-11-27]

Candles of every Sys3 timeframe (1m 3m 5m 10m 15m) are cut from the stitched 1m series of the engine and replayed in the live builder's order (bar end time,
then 1m,3m,5m,10m,15m) through a paper broker.  Decisions are compared as (stock, buy minute, sell minute); prices are not (the runner fills at the 5m bar's
close it is shown, the engine at the next minute's open).  Exit 0 = identical.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_sys3_early_k as E  # noqa: E402  (also puts the project root on sys.path)

from backend.brokers.paper import PaperBroker  # noqa: E402
from backend.core import events  # noqa: E402
from backend.core.clock import IST  # noqa: E402
from backend.core.events import EventBus  # noqa: E402
from backend.core.models import Candle, Mode  # noqa: E402
from backend.data.resample import resample_bars  # noqa: E402
from backend.execution.order_manager import OrderManager  # noqa: E402
from backend.execution.strategy_runner import SimpleRunner  # noqa: E402
from backend.risk.risk_manager import RiskLimits, RiskManager  # noqa: E402

LC = E.LC
TFS = ["1m", "3m", "5m", "10m", "15m"]
MINS = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15}
DEFAULT = "RELIANCE,TCS,HDFCBANK,INFY,SBIN,TATASTEEL,BAJFINANCE,ITC,MARUTI,ONGC"


def to_min(epoch_s: float) -> pd.Timestamp:
    return pd.Timestamp(epoch_s, unit="s", tz="UTC").tz_convert(IST).floor("min").tz_localize(None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--k", type=float, default=0.09)
    ap.add_argument("--symbols", default=DEFAULT)
    ap.add_argument("--end", default="2026-11-27")
    ap.add_argument("--floor", type=float, default=0.02)
    ap.add_argument("--checkpoint", type=int, default=5, choices=(5, 10), help="read the forming 15m candle at every 5m or every 10m close")
    a = ap.parse_args()
    symbols = [s for s in a.symbols.split(",") if s]
    stocks, fasts = E.load_all(symbols)
    end = pd.Timestamp(a.end).date()
    days_all = sorted({d for S in stocks.values() for d in S.days_all if d <= end})
    # full sessions only (the Nov 8 Diwali special hour is dropped by the engine's MIN_ROWS rule)
    probe = stocks[symbols[0]]
    real = probe.df1[~probe.df1["synthetic"]]
    n_rows = real.groupby(real["ts"].dt.date).size()
    full = [d for d in days_all if n_rows.get(d, 0) >= LC.MIN_ROWS]
    days = full[-a.days:]
    first, last = days[0], days[-1]
    print(f"replaying {first} .. {last} ({len(days)} sessions) for {len(symbols)} stocks, k={a.k}", flush=True)

    # ---- the engine's decisions
    E.set_window(stocks, first, last)
    rows = []
    for sym, S in stocks.items():
        o = LC.tick_obs(S, "auto")                          # = E.entry_sets(S)[f"early k{k:.3f}"] without building the other 12 sets
        if a.checkpoint == 10:
            m5 = o.sub(LC.minute_close_mask(o) & (((((o.t + E.IST) // 60.0) % 1440 - 555) % 10) == 9))      # the minute that closes a 09:15-anchored 10m bar
        else:
            m5 = o.sub(LC.minute_close_mask(o) & np.isin(LC.rel_minute(o), [4, 9, 14]))
        fires = LC.make_fires(S, m5, a.k, E.FLOOR, None, 1)
        rows += E.run_machine(S, fasts[sym], fires, "D")
    exp = pd.DataFrame(rows, columns=["sym", "td", "tf", "entry", "te", "tx", "exit", "why", "b0"])
    exp["open"] = exp["why"].eq("open_mark")
    exp["b"] = exp["tf"].map(to_min)
    exp["x"] = exp["tx"].map(to_min).where(~exp["open"], pd.NaT)

    # ---- the real runner
    bus = EventBus()
    paper = PaperBroker(bus, starting_cash=10_000_000)
    om = OrderManager(paper, RiskManager(RiskLimits(capital=10_000_000)), mode=Mode.PAPER, profit_lock_stop=False, trail_stop=False, square_off_time=None)
    sink: list[tuple] = []
    runner = SimpleRunner(bus, {tf: [] for tf in TFS}, {}, om, capital=10_000_000, history_bars=3000, require_history=True, unlimited_cash=True,
                          signal_sink=lambda sig, status, why: sink.append((sig.symbol, sig.side.value, status, sig.reason)),
                          signal_mode="mtf_confirmed", mtf_entry_tfs=None, mtf_exit_tfs=["1m", "3m", "5m", "10m"], mtf_decision_tf="15m",
                          mtf_strategy_id="sys3", mtf_exit_rule="all_bearish", mtf_exit_instant=True, mtf_entry_mode=f"forming15_at_{a.checkpoint}m",
                          tolerance=a.floor, tolerance_atr=a.k, notify_signals=False)
    window = set(days)
    candles: list[Candle] = []
    for sym in symbols:
        S = stocks[sym]
        df = S.df1[["ts", "open", "high", "low", "close"]].copy()
        df["volume"] = 1000.0
        df["ts"] = df["ts"].dt.tz_convert(IST)
        for tf in TFS:
            src = df[~S.df1["synthetic"].to_numpy()] if tf == "1m" else df          # 1m: real prints only; the coarser bars keep the engine's flat closing minutes
            bars = src if tf == "1m" else resample_bars(src, tf)
            hist = bars[bars["ts"].dt.date < first][["ts", "open", "high", "low", "close", "volume"]]
            runner.set_history(sym, tf, hist.reset_index(drop=True))
            for r in bars[bars["ts"].dt.date.isin(window)].itertuples():
                start = r.ts.to_pydatetime()
                end_t = min(start + timedelta(minutes=MINS[tf]), start.replace(hour=15, minute=30))
                candles.append(Candle(sym, tf, start, end_t, float(r.open), float(r.high), float(r.low), float(r.close), volume=int(r.volume), closed=True))
    candles.sort(key=lambda c: (c.end, TFS.index(c.timeframe)))
    runner.set_watchlist(symbols)
    print(f"{len(candles):,} candle events", flush=True)

    async def go():
        day = None
        for i, c in enumerate(candles):
            if c.start.date() != day:                       # live, the trading process ends at 15:35 and a new one starts each morning: no timeframe state
                day = c.start.date()                        # carries over, so a timeframe that has not closed a bar TODAY never counts as bearish
                runner._fast_bull.clear()
            paper.set_price(c.symbol, float(c.close))
            await bus.publish(events.CANDLE_CLOSED, c)
            if i % 10000 == 0:
                print(f"  {i:,}/{len(candles):,}", flush=True)
    asyncio.run(go())

    got = [dict(symbol=t.position.symbol, b=pd.Timestamp(t.position.opened_at).tz_localize(None) if pd.Timestamp(t.position.opened_at).tzinfo is None
                else pd.Timestamp(t.position.opened_at).tz_convert(IST).tz_localize(None), x=pd.Timestamp(t.closed_at).tz_convert(IST).tz_localize(None)
                if pd.Timestamp(t.closed_at).tzinfo is not None else pd.Timestamp(t.closed_at)) for t in om.closed_trades]
    for p in om.open_positions:
        o = pd.Timestamp(p.opened_at)
        got.append(dict(symbol=p.symbol, b=o.tz_convert(IST).tz_localize(None) if o.tzinfo is not None else o, x=pd.NaT))
    g = pd.DataFrame(got)
    key_e = set((r.sym, r.b, None if pd.isna(r.x) else r.x) for r in exp.itertuples())
    key_g = set((r.symbol, r.b.floor("min"), None if pd.isna(r.x) else r.x.floor("min")) for r in g.itertuples())
    print(f"\nengine trades: {len(exp)}   real runner trades: {len(g)}   (engine open at the end: {int(exp['open'].sum())})")
    print(f"identical (stock, buy minute, sell minute): {len(key_e & key_g)} of {len(key_e)} engine / {len(key_g)} runner")
    for name, s in (("only in the engine", key_e - key_g), ("only in the runner", key_g - key_e)):
        if s:
            print(f"\n{name}:")
            for x in sorted(s, key=str):
                print("  ", x)
    print("\nbuys by reason:", pd.Series([x[3].split(":")[0] for x in sink if x[1] == "BUY" and x[2] == "ACCEPTED"]).value_counts().to_dict())
    print("PARITY OK" if key_e == key_g else "PARITY MISMATCH")
    return 0 if key_e == key_g else 1


if __name__ == "__main__":
    raise SystemExit(main())
