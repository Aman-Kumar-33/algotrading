"""Sys3 early entry read at the 10m closes instead of the 5m closes - same engine, exit (live Sys3 forced exit, mode D), costs (DELIVERY) and windows as
scripts/research_sys3_early_k.py.  (RESEARCH ONLY: nothing live is read or written.)

The forming 15m candle is read when a 10m bar closes (09:25, 09:35, 09:45, 09:55 ... : minutes 10, 20, 30 ... after the 09:15 open), with the same tolerance
rule max(0.02, k x ATR14 of the last closed 15m bar) after being at/below the signal line.  Every 10m close is also a 5m close, so this reads every second 5m
checkpoint (it sees the forming candle at minute 10 of one 15m bar, minute 5 of the next, and the close of the one after).

    python scripts/research_sys3_early_10m.py        # -> reports/sys3_early_10m_summary_2026-12-07.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_sys3_early_k as E  # noqa: E402

LC = E.LC
KS10 = [0.0, 0.05, 0.08, 0.10]


def minute_in_10m(o) -> np.ndarray:
    lm = ((o.t + E.IST) // 60.0) % 1440
    return (lm - 555) % 10                                   # 9 = the minute that closes a 09:15-anchored 10m bar


def entry_sets(S):
    o = LC.tick_obs(S, "auto")
    mc = LC.minute_close_mask(o)
    rel = LC.rel_minute(o)
    m5 = o.sub(mc & np.isin(rel, [4, 9, 14]))
    m10 = o.sub(mc & (minute_in_10m(o) == 9))
    out = {"early 5m  k0.080": LC.make_fires(S, m5, 0.08, E.FLOOR, None, 1),
           "REF 15m bar-close": LC.make_fires(S, o.sub(mc & (rel == 14)), 0.0, 0.0, None, 1)}
    for k in KS10:
        out[f"early 10m k{k:.3f}"] = LC.make_fires(S, m10, k, E.FLOOR, None, 1)
    return out


def main():
    t0 = time.time()
    stocks, fasts = E.load_all()
    summ = []
    for wname, (a, b) in E.WINDOWS.items():
        E.set_window(stocks, a, b)
        days = sorted({d for S in stocks.values() for d in S.eval_days})
        rows = {}
        for sym, S in stocks.items():
            ex = E.exit_arrays(S, fasts[sym])
            for name, fires in entry_sets(S).items():
                rows.setdefault(name, []).extend(E.run_machine(S, fasts[sym], fires, "D", ex))
        print(f"[{wname}] {len(days)} sessions {days[0]}..{days[-1]} {time.time() - t0:.0f}s", flush=True)
        for name, r in rows.items():
            summ.append({"window": wname, "entry": name, "sessions": len(days), **E.summarize(E.finish(r, stocks, LC.VALUE))})
    S_ = pd.DataFrame(summ)
    S_.to_csv(E.OUT / "sys3_early_10m_summary_2026-12-07.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for w in E.WINDOWS:
        X = S_[S_.window == w]
        print(f"\n{w}\n", X[["entry", "n", "open", "win_net_%", "gross/trade", "charges/trade", "net/trade", "se", "total_net", "same_day_%", "avg_nights"]].round(1).to_string(index=False), flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
