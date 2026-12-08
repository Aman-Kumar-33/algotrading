"""Sys3 with the entry read at the 10m closes + a TOLERANCE on the predicted exit (1m/3m/5m/10m all bearish), all NIFTY 50 vs only the 'best performing' stocks of the
day.  (RESEARCH ONLY: nothing live is read or written.)  Same engine / data / costs / windows as research_sys3_early_k.py and research_sys3_early_10m.py.

ENTRY   forming 15m candle read at the 10m closes, BUY when the MACD gap > max(0.02, k_e x ATR14 of the last closed 15m bar) after being <= 0.
EXIT    "D" (the live Sys3 rule): sell the minute 1m, 3m, 5m AND 10m are all MACD-bearish on their last closed bar.  With a tolerance k_x a timeframe counts as
        bearish only when  signal - macd > k_x x ATR14 of THAT timeframe's own last closed bar  (k_x = 0 is the live rule).  "C" = D or the native 15m exit.
COSTS   DELIVERY round trip (nothing is squared off) + 0.03% slippage per fill, Rs 1.5 lakh per trade, positions carried until the exit signal.
SELECT  which stocks may be bought on a day (fires of other stocks are dropped BEFORE the position machine; a held stock is always exited):
          ALL        all 50
          PRIOR1     top N by the previous session's return                       (known at the open - tradable)
          TRAIL5     top N by the trailing 5-session return                       (tradable)
          STRAT20    up to N stocks with a positive sum of this strategy's trade returns over the last 20 sessions (tradable)
          LIVERS     the stock is in the top N of the 50 by day-to-date return AT THE SIGNAL MINUTE (tradable)
          HINDSIGHT  top N by the SAME day's close-to-close return - uses the future, an upper bound only, NOT tradable
        The news pool cannot be back-tested (NewsAPI keeps 1 month).

    python scripts/research_sys3_10m_select.py smoke     # 3 symbols, primary window
    python scripts/research_sys3_10m_select.py           # -> reports/sys3_10m_select_summary_2026-12-07.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_sys3_early_k as E  # noqa: E402
import research_sys3_early_10m as T10  # noqa: E402

LC, R, ind = E.LC, E.R, E.ind
IST = E.IST
KE = [0.05, 0.08, 0.10]                  # entry tolerance (x ATR14 of the last closed 15m bar)
KX = [0.0, 0.05, 0.075, 0.10]            # exit tolerance (x ATR14 of the timeframe's own bars); 0 = the live rule
MODES = ("D", "C")
TOPN = (5, 10)
RULES = ("PRIOR1", "TRAIL5", "STRAT20", "LIVERS", "HINDSIGHT")
HEADLINE = ("0.08", "0.0", "D", "ALL")   # fixed before the run: the configuration that is live now (10m entry k0.08, exit k0, mode D, all 50)


# ------------------------------------------------------------------------------------------------------------------ fast timeframes with a gap matrix
class FastTol:
    """gap (macd - signal) and ATR14 of the last closed bar of each of 1m/3m/5m/10m at every real 1-minute close.  all_bear(kx) is the exit instant mask."""

    def __init__(self, S: LC.Stock):
        df = S.df1
        real = np.flatnonzero(~S.m_synth)
        self.t1 = S.m_epoch[real] + 60.0
        self.px1 = S.m_close[real]
        self.day = S.m_day[real]
        day0 = E.day_epoch(self.day)
        mod = ((self.t1 + IST) // 60) % 1440
        cnt = pd.Series(self.day).value_counts()
        regular = np.isin(self.day, list(cnt.index[cnt >= LC.MIN_ROWS]))
        self.ok = (mod >= 9 * 60 + 16) & (mod <= 15 * 60 + 15) & regular
        self.regular_days = set(cnt.index[cnt >= LC.MIN_ROWS])
        n = len(real)
        self.G = np.full((n, len(E.FAST)), np.nan)
        self.A = np.full((n, len(E.FAST)), np.nan)
        for i, m in enumerate(E.FAST):
            bars = R.to_bars(df, m)
            c = bars["close"].astype(float)
            mm = ind.macd(c)
            gap = (mm["macd"] - mm["signal"]).to_numpy()
            atr = ind.atr(bars["high"].astype(float), bars["low"].astype(float), c, 14).to_numpy()
            b0 = E.day_epoch(bars["day"].to_numpy())
            cl = b0 + bars["end_min"].to_numpy() * 60.0
            j = np.searchsorted(cl, self.t1, side="right") - 1
            jj = np.clip(j, 0, None)
            good = (j >= 0) & (b0[jj] == day0) & np.isfinite(gap[jj])
            self.G[:, i] = np.where(good, gap[jj], np.nan)
            self.A[:, i] = np.where(good, atr[jj], np.nan)
        self.all_bear = None

    def set_kx(self, kx: float):
        with np.errstate(invalid="ignore"):
            bear = self.G <= -kx * self.A                                   # nan -> False (no closed bar today / no value)
        self.all_bear = bear.all(axis=1) & self.ok
        return self


# ------------------------------------------------------------------------------------------------------------------ stock selection tables
def daily_tables(stocks):
    days = sorted({d for S in stocks.values() for d in S.days_sorted})
    idx = {d: i for i, d in enumerate(days)}
    close = {s: {d: float(S.m_close[S.day_last[d]]) for d in S.days_sorted} for s, S in stocks.items()}

    def val(s, d, kind):
        i = idx[d]
        try:
            if kind == "PRIOR1":
                return close[s][days[i - 1]] / close[s][days[i - 2]] - 1
            if kind == "TRAIL5":
                return close[s][days[i - 1]] / close[s][days[i - 6]] - 1
            if kind == "HINDSIGHT":
                return close[s][d] / close[s][days[i - 1]] - 1
        except (KeyError, IndexError):
            return np.nan
        return np.nan

    top = {}
    for kind in ("PRIOR1", "TRAIL5", "HINDSIGHT"):
        for d in days:
            v = {s: val(s, d, kind) for s in stocks}
            v = {s: x for s, x in v.items() if np.isfinite(x)}
            order = sorted(v, key=lambda s: -v[s])
            for n in TOPN:
                top[(kind, n, d)] = set(order[:n])
    return days, idx, top


def live_rank(stocks, fires_all):
    """(sym, td) -> rank (1 = best) of the stock's day-to-date return among the 50 at the decision minute."""
    syms = list(stocks)
    pc, dord = {}, {}
    for s, S in stocks.items():
        prev = {}
        ds = S.days_sorted
        for a, b in zip(ds[:-1], ds[1:]):
            prev[b] = float(S.m_close[S.day_last[a]])
        pc[s] = pd.Series(S.m_day).map(prev).to_numpy(float)
        dord[s] = pd.Series(S.m_day).map(lambda d: d.toordinal()).to_numpy()
    keys = sorted(fires_all)                                  # (sym, td, day_ordinal)
    td = np.array([k[1] for k in keys])
    fday = np.array([k[2] for k in keys])
    M = np.full((len(keys), len(syms)), np.nan)
    for j, s in enumerate(syms):
        S = stocks[s]
        r = np.clip(np.searchsorted(S.m_epoch, td, side="right") - 1, 0, len(S.m_epoch) - 1)
        okd = dord[s][r] == fday
        with np.errstate(invalid="ignore", divide="ignore"):
            M[:, j] = np.where(okd, S.m_close[r] / pc[s][r] - 1, np.nan)
    col = {s: j for j, s in enumerate(syms)}
    own = np.array([M[i, col[k[0]]] for i, k in enumerate(keys)])
    with np.errstate(invalid="ignore"):
        rank = 1 + (M > own[:, None]).sum(axis=1)
    rank = np.where(np.isfinite(own), rank, 10_000)
    return {(k[0], k[1]): int(rk) for k, rk in zip(keys, rank)}


def strat20_sets(rows, days, idx, n):
    """per day: stocks with a positive sum of trade returns (exits in the previous 20 sessions), best n.  Uses only trades already closed before the day."""
    by = {}
    for sym, td, tf, fpx, te, tx, xpx, why, b0 in rows:
        if why == "open_mark":
            continue
        xd = pd.Timestamp(tx + IST, unit="s").date()
        by.setdefault(sym, []).append((xd, xpx / fpx - 1))
    out = {}
    for d in days:
        i = idx[d]
        lo = days[max(0, i - 20)]
        sc = {s: sum(r for xd, r in L if lo <= xd < d) for s, L in by.items()}
        sc = {s: v for s, v in sc.items() if v > 0}
        out[d] = set(sorted(sc, key=lambda s: -sc[s])[:n])
    return out


# ------------------------------------------------------------------------------------------------------------------ concurrency
def open_stats(T: pd.DataFrame, t_end: float) -> dict:
    if T.empty:
        return {"max_open": 0, "avg_open": 0.0}
    ev = [(t, 1) for t in T["tf"]] + [(t, -1) for t in T["tx"]]
    ev.sort()
    cur = mx = 0
    for _, d in ev:
        cur += d
        mx = max(mx, cur)
    span = float((T["tx"] - T["tf"]).sum())
    return {"max_open": mx, "avg_open": span / max(1.0, float(T["tx"].max() - T["tf"].min()))}


# ------------------------------------------------------------------------------------------------------------------ run
def run_window(stocks, fasts, wname, a, b):
    t0 = time.time()
    E.set_window(stocks, a, b)
    days_w = sorted({d for S in stocks.values() for d in S.eval_days})
    gdays, gidx, top = daily_tables(stocks)
    fires, fday_keys = {}, set()
    for sym, S in stocks.items():
        o = LC.tick_obs(S, "auto")
        mc = LC.minute_close_mask(o)
        m10 = o.sub(mc & (T10.minute_in_10m(o) == 9))
        for ke in KE:
            f = LC.make_fires(S, m10, ke, E.FLOOR, None, 1)
            fires[(sym, ke)] = f
            for td, tf, fpx, b0 in f:
                fday_keys.add((sym, td, S.bday[b0].toordinal()))
        fires[(sym, "ref")] = LC.make_fires(S, o.sub(mc & (LC.rel_minute(o) == 14)), 0.0, 0.0, None, 1)
    live = live_rank(stocks, fday_keys)
    print(f"[{wname}] {len(days_w)} sessions {days_w[0]}..{days_w[-1]}  fires built {time.time() - t0:.0f}s", flush=True)
    exits = {}
    for kx in KX:
        for sym, S in stocks.items():
            exits[(sym, kx)] = E.exit_arrays(S, fasts[sym].set_kx(kx))
    lr = {s: S.day_last[max(S.eval_days)] for s, S in stocks.items()}
    t_end = max(S.m_epoch[lr[s]] + 60.0 for s, S in stocks.items())

    def keep(sym, S, f, rule, n, d_sets):
        out = []
        for fr in f:
            d = S.bday[fr[3]]
            if rule == "LIVERS":
                if live.get((sym, fr[0]), 10_000) <= n:
                    out.append(fr)
            elif sym in d_sets.get(d, ()):
                out.append(fr)
        return out

    res, summ = [], []

    def record(name, ke, kx, mode, sel, rows):
        Tt = E.finish(rows, stocks, LC.VALUE)
        s = E.summarize(Tt)
        s.update(open_stats(Tt, t_end) if not Tt.empty else {"max_open": 0, "avg_open": 0.0})
        summ.append({"window": wname, "sessions": len(days_w), "entry_k": ke, "exit_k": kx, "mode": mode, "select": sel, **s})

    # reference: the Baseline (15m bar-close entry, native 15m exit)
    rows = []
    for sym, S in stocks.items():
        rows += E.run_machine(S, fasts[sym], fires[(sym, "ref")], "native", exits[(sym, 0.0)])
    record("REF", "15m-close", "native", "native", "ALL", rows)
    for ke in KE:
        for kx in KX:
            for mode in MODES:
                allrows = []
                for sym, S in stocks.items():
                    allrows += E.run_machine(S, fasts[sym], fires[(sym, ke)], mode, exits[(sym, kx)])
                record("grid", ke, kx, mode, "ALL", allrows)
                for rule in RULES:
                    for n in TOPN:
                        if rule == "LIVERS":
                            sets = None
                        elif rule == "STRAT20":
                            sets = strat20_sets(allrows, gdays, gidx, n)
                        else:
                            sets = {d: top[(rule, n, d)] for d in gdays}
                        rows = []
                        for sym, S in stocks.items():
                            f = keep(sym, S, fires[(sym, ke)], rule, n, sets)
                            rows += E.run_machine(S, fasts[sym], f, mode, exits[(sym, kx)])
                        record("grid", ke, kx, mode, f"{rule}-{n}", rows)
        print(f"  [{wname}] entry k{ke:.2f} done {time.time() - t0:.0f}s", flush=True)
    return summ


def main(smoke=False):
    t0 = time.time()
    syms = None
    if smoke:
        syms = ["RELIANCE", "HDFCBANK", "TCS"]
    allsyms = syms or sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    stocks, fasts = {}, {}
    for i, s in enumerate(allsyms, 1):
        stocks[s] = LC.Stock(s)
        fasts[s] = FastTol(stocks[s])
        if i % 10 == 0:
            print(f"loaded {i}/{len(allsyms)} {time.time() - t0:.0f}s", flush=True)
    wins = {"primary": E.WINDOWS["primary"]} if smoke else E.WINDOWS
    out = []
    for wname, (a, b) in wins.items():
        out += run_window(stocks, fasts, wname, a, b)
    S_ = pd.DataFrame(out)
    path = E.OUT / ("_smoke_sys3_10m_select.csv" if smoke else "sys3_10m_select_summary_2026-12-07.csv")
    S_.to_csv(path, index=False)
    print(f"wrote {path}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(smoke=len(sys.argv) > 1 and sys.argv[1] == "smoke")
