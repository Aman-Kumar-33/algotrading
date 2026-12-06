"""Parity check: the month backtest (scripts/backtest_sys3_instant.py) against the REAL StrategyRunner.

    python scripts/replay_sys3_parity.py [--days 3] [--symbols RELIANCE,TCS,...]

The recorded candles of the last N sessions are replayed through the real `SimpleRunner` (signal_mode mtf_confirmed, the Sys3 settings with
`mtf_exit_instant`) in the order the live candle builder closes them (a bar's end time, then the timeframe order 1m,3m,5m,10m,15m), with a
paper broker, and the trades it takes are diffed against the backtest's INSTANT variant for the same stocks and days (entry time, exit time,
exit reason).  Prices are not compared (the runner fills at the bar close it is shown, the backtest at the next open) - the decisions are.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta

import pandas as pd

from _bootstrap import init
import backtest_native_predicted_exit as bt
import backtest_sys3_instant as bs

from backend.brokers.paper import PaperBroker
from backend.core import events
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.models import Candle, Mode
from backend.execution.order_manager import OrderManager
from backend.execution.strategy_runner import SimpleRunner
from backend.risk.risk_manager import RiskLimits, RiskManager

TFS = ["1m", "3m", "5m", "10m", "15m"]
MINS = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15}
DEFAULT = "RELIANCE,TCS,HDFCBANK,INFY,SBIN,TATASTEEL,BAJFINANCE,ITC,MARUTI,ONGC"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--symbols", default=DEFAULT)
    ap.add_argument("--instant", type=int, default=1)
    ap.add_argument("--rule", default="all_bearish", choices=["all_bearish", "all_bearish_or_native"],
                    help="all_bearish = the live Sys3 rule from 2026-11-29 (forced exit only); all_bearish_or_native = build 12")
    args = ap.parse_args()
    settings, _ = init("replay_sys3_parity")
    symbols = [s for s in args.symbols.split(",") if s]
    uni = bt.load_universe(settings, "nifty50")
    all_days = bt.session_days(uni)
    days = all_days[-args.days:]
    window, regular = set(days), set(all_days)
    first = days[0]
    print(f"replaying {days[0]} .. {days[-1]} for {symbols}", flush=True)

    # ---- the backtest's decisions
    var = bs.Variant("C", ("forced_only" if args.rule == "all_bearish" else "instant") if args.instant else "close15")
    expected = []
    for sym in symbols:
        S = bs.prepare(sym, regular)
        expected += bs.simulate(S, var, window)
    exp = bs.finish(expected, {d: 1 for d in days})

    # ---- the real runner
    bus = EventBus()
    paper = PaperBroker(bus, starting_cash=10_000_000)
    om = OrderManager(paper, RiskManager(RiskLimits(capital=10_000_000)), mode=Mode.PAPER, profit_lock_stop=False, trail_stop=False,
                      square_off_time=None)
    sink: list[tuple] = []
    runner = SimpleRunner(bus, {tf: [] for tf in TFS}, {}, om, capital=10_000_000, history_bars=3000, require_history=True, unlimited_cash=True,
                          signal_sink=lambda sig, status, why: sink.append((sig.symbol, sig.side.value, status, sig.reason)),
                          signal_mode="mtf_confirmed", mtf_entry_tfs=None, mtf_exit_tfs=bt.FAST_TFS, mtf_decision_tf="15m",
                          mtf_strategy_id="sys3", mtf_exit_rule=args.rule, mtf_exit_instant=bool(args.instant), notify_signals=False)
    candles: list[Candle] = []
    for sym in symbols:
        for tf in TFS:
            df = bt.load_tf(sym, tf)
            df["ts"] = df["ts"].dt.tz_convert(IST)
            hist = df[df["ts"].dt.date < first][["ts", "open", "high", "low", "close", "volume"]]
            runner.set_history(sym, tf, hist.reset_index(drop=True))
            for r in df[df["ts"].dt.date.isin(window)].itertuples():
                start = r.ts.to_pydatetime()
                end = min(start + timedelta(minutes=MINS[tf]), start.replace(hour=15, minute=30))
                candles.append(Candle(sym, tf, start, end, float(r.open), float(r.high), float(r.low), float(r.close), volume=int(r.volume), closed=True))
    candles.sort(key=lambda c: (c.end, TFS.index(c.timeframe)))
    print(f"{len(candles):,} candle events", flush=True)

    async def go():
        for i, c in enumerate(candles):
            paper.set_price(c.symbol, float(c.close))
            await bus.publish(events.CANDLE_CLOSED, c)
            if i % 5000 == 0:
                print(f"  {i:,}/{len(candles):,}", flush=True)
    asyncio.run(go())

    got = [dict(symbol=t.position.symbol, entry=pd.Timestamp(t.position.opened_at), exit=pd.Timestamp(t.closed_at)) for t in om.closed_trades]
    got += [dict(symbol=p.symbol, entry=pd.Timestamp(p.opened_at), exit=None) for p in om.open_positions]
    g = pd.DataFrame(got).sort_values(["symbol", "entry"]).reset_index(drop=True)
    e = exp[["symbol", "entry_ts", "exit_ts", "why", "open"]].copy()
    e["exit_ts"] = e["exit_ts"].where(~e["open"], pd.NaT)
    e = e.rename(columns={"entry_ts": "entry", "exit_ts": "exit"}).sort_values(["symbol", "entry"]).reset_index(drop=True)
    print(f"\nbacktest trades: {len(e)}   real runner trades: {len(g)}")
    key = lambda d: set((r.symbol, r.entry.floor("min"), None if pd.isna(r.exit) else r.exit.floor("min")) for r in d.itertuples())
    ke, kg = key(e), key(g)
    print(f"identical (symbol, buy time, sell time): {len(ke & kg)} of {len(ke)} backtest / {len(kg)} runner")
    for name, a, b in (("only in the backtest", ke - kg, e), ("only in the runner", kg - ke, g)):
        if a:
            print(f"\n{name}:")
            for x in sorted(a, key=str):
                print("  ", x)
    print("\nsells by reason in the runner:", pd.Series([x[3].split(":")[0] for x in sink if x[1] == "SELL" and x[2] == "ACCEPTED"]).value_counts().to_dict())
    print("PARITY OK" if ke == kg else "PARITY MISMATCH")
    return 0 if ke == kg else 1


if __name__ == "__main__":
    raise SystemExit(main())
