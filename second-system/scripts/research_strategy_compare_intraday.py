"""Strategy comparison S1..S4 as INTRADAY (MIS): same entries and the same live Sys3 exit as research_strategy_compare.py, but every position is squared off at
15:15 at the latest and every trade pays INTRADAY costs.  Rs 1.5L/trade, 50 Nifty stocks.  RESEARCH ONLY (nothing live is read or written).

What is different from the delivery run (and nothing else):
  EXIT    the first of  (a) the strategy's own exit (1m+3m+5m+10m all bearish, or the native 15m exit for the baseline)  and  (b) the 15:15 square-off.
          The square-off decision is taken at 15:15:00 and filled at the close of the last real 1-minute bar (the 15:14 bar), the same price LC.find_exit uses.
          Nothing is carried overnight, so there are no open positions at the end of a window.
  COSTS   cost_model INTRADAY (brokerage 0.1% capped Rs 20 per order, STT 0.025% on the sell, stamp 0.003% on the buy, exchange, SEBI, GST; no DP charge)
          + the same 0.03% slippage per fill.
  k       re-picked on the validation window (May 18 - Sep 30) under the intraday rules; the full curve is reported (report_data picks it).
Entries are the delivery run's entries (same entry_sets), so a stock/fill-minute joins one-to-one with the delivery trades.

    python scripts/research_strategy_compare_intraday.py        # -> reports/strategy_compare_intraday_summary_2026-12-06.csv + _strategy_compare_intraday_trades.pkl
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_strategy_compare as SC  # noqa: E402

E = SC.E
LC, cm, Side, Horizon = E.LC, E.cm, E.Side, E.Horizon
OUT, WINDOWS = SC.OUT, SC.WINDOWS


def run_machine_id(S, fs, fires, mode: str, ex):
    """-> rows like E.run_machine; every position ends at the signal exit or the 15:15 square-off of its entry day, whichever is first."""
    inst_t, inst_px = ex["inst_t"], ex["inst_px"]
    rows, free_at = [], -np.inf
    for td, tf, fpx, b0 in sorted(fires):
        if td < free_at or b0 >= len(S.bday):
            continue
        d0 = S.bday[b0]
        lr = S.day_last[d0]
        sq_t, sq_px = float(S.m_epoch[lr] + 60.0), float(S.m_close[lr])          # 15:15:00, the close of the last real 1m bar
        cand = [(sq_t, 2, sq_px, "squareoff")]
        if mode in ("D", "C"):
            q = int(np.searchsorted(inst_t, tf, side="right"))                    # first 1m close strictly after the buy fill
            if q < len(inst_t) and inst_t[q] <= sq_t:
                cand.append((float(inst_t[q]), 1, float(inst_px[q]), "forced"))
        if mode in ("C", "native"):
            ne, nb = ex["nat_end"], ex["nat_bars"]
            p = int(np.searchsorted(ne, tf, side="right"))
            if p < len(ne) and ne[p] <= sq_t:
                te = float(ne[p])
                r = S.row_at(te)
                px = float(S.m_open[r]) if r >= 0 else sq_px                      # the 15:15 bar: the last real print
                cand.append((te, 0, px, "native"))
        te, _, xpx, why = min(cand, key=lambda c: (c[0], c[1]))
        rows.append((S.sym, td, tf, fpx, te, te, xpx, why, b0))
        free_at = te
    return rows


def finish_id(rows, S_by, value: float) -> pd.DataFrame:
    LC.VALUE = value
    df = LC.finish(rows, S_by, "intraday")
    if df.empty:
        return df
    cb = [cm.round_trip_cost(e, x, int(q), Side.BUY, Horizon.INTRADAY) for e, x, q in zip(df["entry"], df["exit"], df["qty"])]
    df["brokerage"] = [c.brokerage for c in cb]
    df["stt"] = [c.stt for c in cb]
    df["stamp"] = [c.stamp_duty for c in cb]
    df["dp"] = [c.dp_charge for c in cb]
    df["other"] = [c.exchange_txn + c.sebi_fee + c.gst for c in cb]
    df["charges"] = [c.total for c in cb]
    df["slip"] = 2 * LC.SLIP * df["qty"] * df["entry"]
    df["net_chg"] = df["gross"] - df["charges"]
    df["net"] = df["net_chg"] - df["slip"]                                        # recomputed explicitly: LC.finish's own `net` is not reused
    df["open"] = False
    df["nights"] = [(pd.Timestamp(x) - pd.Timestamp(e)).days for e, x in zip(df["eday"], df["xday"])]
    df["minute_in_bar"] = (((df["td"] + 1.0 + E.IST) // 60) % 1440 - 555) % 15
    df.loc[df["minute_in_bar"] == 0, "minute_in_bar"] = 15
    assert (df["nights"] == 0).all(), "an intraday trade crossed midnight"
    assert (df["dp"] == 0).all()
    return df


def run_window(stocks, fasts, a, b):
    E.set_window(stocks, a, b)
    days = sorted({d for S in stocks.values() for d in S.eval_days})
    rows = {}
    for sym, S in stocks.items():
        ex = E.exit_arrays(S, fasts[sym])
        for name, (fires, mode) in SC.entry_sets(S, fasts[sym]).items():
            rows.setdefault(name, []).extend(run_machine_id(S, fasts[sym], fires, mode, ex))
    return {n: finish_id(r, stocks, LC.VALUE) for n, r in rows.items()}, days


def main():
    t0 = time.time()
    syms = sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    stocks, fasts = {}, {}
    for i, s in enumerate(syms, 1):
        stocks[s] = LC.Stock(s)
        fasts[s] = SC.Fast2(stocks[s])
        if i % 10 == 0:
            print(f"loaded {i}/{len(syms)} {time.time() - t0:.0f}s", flush=True)
    out, summ = {}, []
    for w, (a, b) in WINDOWS.items():
        res, days = run_window(stocks, fasts, a, b)
        out[w] = {"days": days, "trades": res}
        print(f"[{w}] {len(days)} sessions {time.time() - t0:.0f}s", flush=True)
        for name, T in res.items():
            summ.append({"window": w, "entry": name, "sessions": len(days), **E.summarize(T)})
    S_ = pd.DataFrame(summ)
    S_.to_csv(OUT / "strategy_compare_intraday_summary_2026-12-06.csv", index=False)
    with open(OUT / "_strategy_compare_intraday_trades.pkl", "wb") as f:
        pickle.dump(out, f)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    for w in WINDOWS:
        X = S_[S_.window == w]
        print(w, "\n", X[["entry", "n", "win_gross_%", "win_net_%", "gross/trade", "charges/trade", "net/trade", "se", "total_net"]].round(1).to_string(index=False))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
