"""Strategy comparison S1..S4 (entry variants x the live Sys3 predicted exit), delivery, Rs 1.5L/trade, 50 Nifty stocks.  RESEARCH ONLY.

S1  15m bar-CLOSE cross ("intersection") filtered by tolerance  tol = max(0.02, k x ATR14)           -> make_fires(close_obs, k, FLOOR)
S2  FORMING (unfinished) 15m candle read at the 5m closes, only the 0.02 floor (no ATR tolerance)       -> make_fires(m5_obs, 0, FLOOR)
    S2t = the same with the ATR tolerance k (Round 12)
S3  PREDICTED entry = mirror of the exit: the first 1m close at which 1m, 3m, 5m AND 10m are ALL MACD-bullish (after a close at which they were not)
    while the last CLOSED 15m bar is still at/below its signal line (the 15m cross is being predicted, not yet printed).  No tolerance.
    S3f = the same without the 15m condition (reference: a pure fast-timeframe system)
S4  S3 + tolerance: every one of the four fast timeframes must show  gap > max(0.02, k x ATR14 of that timeframe's last closed bar)
EXIT (all) the deployed Sys3 rule: sell the minute 1m, 3m, 5m AND 10m are all bearish (mode D).  Fill at that 1m bar's close.
REF  "baseline" = 15m bar-close cross, no tolerance, native 15m exit (what Sys3's entry/exit looked like before the 4-timeframe exit)

Every decision uses only bars CLOSED at the decision instant; every buy fills at the next real 1-minute open.
k for S1 / S2t / S4 is chosen on the VALIDATION window (May 18 - Sep 30) and reported out of sample on Oct 1 - Nov 27.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_sys3_early_k as E  # noqa: E402

LC, R, ind = E.LC, E.R, E.ind
FLOOR, KS, FAST = E.FLOOR, E.KS, E.FAST
OUT = LC.OUT
WINDOWS = E.WINDOWS


class Fast2(E.Fast):
    """E.Fast + per-timeframe MACD gap G[t,i] and ATR14 A[t,i] of the last CLOSED bar of each fast timeframe (NaN when there is none today)."""

    def __init__(self, S):
        super().__init__(S)
        df = S.df1
        G = np.full(self.F.shape, np.nan)
        A = np.full(self.F.shape, np.nan)
        for i, m in enumerate(FAST):
            bars = R.to_bars(df, m)
            c = bars["close"].astype(float)
            mm = ind.macd(c)
            gap = (mm["macd"] - mm["signal"]).to_numpy()
            atr = ind.atr(bars["high"], bars["low"], c, 14).to_numpy()
            b0 = E.day_epoch(bars["day"].to_numpy())
            cl = b0 + bars["end_min"].to_numpy() * 60.0
            day0 = E.day_epoch(self.day)
            j = np.searchsorted(cl, self.t1, side="right") - 1
            jj = np.clip(j, 0, None)
            good = (j >= 0) & (b0[jj] == day0)
            G[:, i] = np.where(good, gap[jj], np.nan)
            A[:, i] = np.where(good, atr[jj], np.nan)
        self.G, self.A = G, A


def pred_fires(S, fs: Fast2, k, armed15: bool = True):
    """S3 (k=None) / S4 (k=float) / S3f (k=None, armed15=False).  -> fires (td, tf, fill_px, bar) like LC.make_fires."""
    o = LC.tick_obs(S, "auto")
    om = o.sub(LC.minute_close_mask(o))
    want = om.t + 1.0
    idx = np.searchsorted(fs.t1, want - 1e-6)
    idx = np.minimum(idx, len(fs.t1) - 1)
    have = np.abs(fs.t1[idx] - want) < 1e-3
    F, G, A = fs.F[idx], fs.G[idx], fs.A[idx]
    cond = have & fs.ok[idx] & (F == 1).all(axis=1)
    if k is not None:
        with np.errstate(invalid="ignore"):
            cond &= (G > np.maximum(FLOOR, k * A)).all(axis=1)
    if armed15:
        cond &= np.nan_to_num(om.pg, nan=1.0) <= 0           # the last closed 15m bar's MACD is still at/below its signal
    cond &= S.end_min[np.minimum(om.bar, len(S.end_min) - 1)] < 900      # same cut-off as the baseline: no new buys from the bar closing 15:00
    prev = np.r_[False, cond[:-1]] & np.r_[False, om.day[1:] == om.day[:-1]]
    fire = np.flatnonzero(cond & ~prev)
    out = []
    for f in fire:
        r = S.next_open(om.t[f])
        if r is not None:
            out.append((om.t[f], r[0], r[1], int(om.bar[f])))
    return out


def entry_sets(S, fs):
    o = LC.tick_obs(S, "auto")
    mc = LC.minute_close_mask(o)
    rel = LC.rel_minute(o)
    close_obs = o.sub(mc & (rel == 14))
    m5_obs = o.sub(mc & np.isin(rel, [4, 9, 14]))
    out = {"REF baseline": (LC.make_fires(S, close_obs, 0.0, 0.0, None, 1), "native"),
           "S2 early": (LC.make_fires(S, m5_obs, 0.0, FLOOR, None, 1), "D"),
           "S3 predicted": (pred_fires(S, fs, None), "D"),
           "S3f predicted (no 15m cond)": (pred_fires(S, fs, None, armed15=False), "D")}
    for k in KS:
        out[f"S1 bar-close k{k:.3f}"] = (LC.make_fires(S, close_obs, k, FLOOR, None, 1), "D")
        out[f"S2t early k{k:.3f}"] = (LC.make_fires(S, m5_obs, k, FLOOR, None, 1), "D")
        out[f"S4 predicted k{k:.3f}"] = (pred_fires(S, fs, k), "D")
    return out


def run_window(stocks, fasts, a, b):
    E.set_window(stocks, a, b)
    days = sorted({d for S in stocks.values() for d in S.eval_days})
    rows = {}
    for sym, S in stocks.items():
        ex = E.exit_arrays(S, fasts[sym])
        for name, (fires, mode) in entry_sets(S, fasts[sym]).items():
            rows.setdefault(name, []).extend(E.run_machine(S, fasts[sym], fires, mode, ex))
    return {n: E.finish(r, stocks, LC.VALUE) for n, r in rows.items()}, days


def main():
    t0 = time.time()
    syms = sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    stocks, fasts = {}, {}
    for i, s in enumerate(syms, 1):
        stocks[s] = LC.Stock(s)
        fasts[s] = Fast2(stocks[s])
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
    S_.to_csv(OUT / "strategy_compare_summary_2026-12-06.csv", index=False)
    with open(OUT / "_strategy_compare_trades.pkl", "wb") as f:
        pickle.dump(out, f)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    for w in WINDOWS:
        X = S_[S_.window == w]
        print(w, "\n", X[["entry", "n", "open", "win_gross_%", "win_net_%", "gross/trade", "charges/trade", "net/trade", "se", "total_net", "same_day_%", "avg_nights"]].round(1).to_string(index=False))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
