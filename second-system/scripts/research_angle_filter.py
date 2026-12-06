"""Cross-ANGLE + ATR-gap entry filter - 2 month NIFTY 50 backtest (RESEARCH ONLY: nothing live is read or written).

Question: the Baseline buys when a closed 15m bar has MACD above signal after the bar before it did not. A cross whose two lines meet at a
shallow angle (or where the gap is tiny relative to ATR) is the "parallel / coinciding curves" case. Does requiring a steep angle, a
big-enough gap, or both, remove the bad crosses without removing the good ones?

Everything is decided on the CLOSED 15m bar and filled at the next real 1-minute open (no pseudo-tick fills). The EXIT is the Baseline's and
is held fixed (first closed 15m bar with MACD below signal; intraday = square-off at the last real minute; delivery = carry).

Angle measures (all divided by the ATR14 of the bar, so they are scale-free; a "slope" is ATR per 15m bar):
  d1   (gap[t]-gap[t-1])/ATR            the crossing angle: how fast the MACD line moves through the signal line (= MACD slope - signal slope)
  d2   (gap[t]-gap[t-2])/(2 ATR)        the same over 2 bars (less noisy)
  m1   (macd[t]-macd[t-1])/ATR          steepness of the MACD line itself
  m2   (macd[t]-macd[t-2])/(2 ATR)
  s1   (signal[t]-signal[t-1])/ATR      steepness of the signal line (used only in the "both rising" rule)
Degrees are shown as atan(slope / typical crossing slope), the typical crossing slope = median d1 of the pre-window crosses, so a typical cross is 45 degrees.

Two ways of using a filter:  skip = take the cross bar only if it passes (a failing cross is lost),
                              wait = take the first bar of that up-run that passes (a failing cross may enter later while MACD stays above signal).
Thresholds are the p25/p50/p75/p90 of each measure over the fresh crosses BEFORE the evaluation window (April-September), not from P&L.

    python scripts/research_angle_filter.py          # full: reports/angle_filter_summary_2026-12-05.csv + _angle_filter_trades.pkl
    python scripts/research_angle_filter.py smoke    # 4 stocks
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_live_candle as LC  # noqa: E402  (also puts the project root on sys.path)

R = LC.R
OUT, FLOOR = LC.OUT, LC.FLOOR
PRIMARY_START = pd.Timestamp("2026-10-01").date()       # thresholds come from crosses before this date (features only, never P&L)
VAL_WIN = (pd.Timestamp("2026-05-18").date(), pd.Timestamp("2026-09-30").date())      # untouched validation period (same grid, same thresholds)
FEATS = ["d1", "d2", "m1", "m2"]
QS = [25, 50, 75, 90]
GAP_KS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15]
COMBO_KS = [0.03, 0.05, 0.1]
EARLY_KS = [0.0, 0.03, 0.05]
HUG = [0.07, 0.10, 0.15]
CHOP = [2, 3]
N_DRAWS = 400
# fixed BEFORE the first full run; everything else in the grid is exploratory
HEADLINE = ["GAP k0.05 skip", "ANG d1>=p50 skip", "ANG d1>=p75 skip", "GAP+ANG k0.03 d1>=p50 skip", "GAP+ANG k0.03 d1>=p50 wait",
            "ANG m2>=p50 skip", "EARLY5 k0.03 d1>=p50 n1"]


# ------------------------------------------------------------------------------------------------------------------ features
def shift(x, k):
    return np.r_[np.full(k, np.nan), x[:-k]]


def bar_features(S: LC.Stock) -> dict:
    g, atr = S.gap, S.atr
    a = np.where(atr > 0, atr, np.nan)
    macd, sig = S.bs.e12 - S.bs.e26, S.bs.sig
    return {"gapN": g / a, "d1": (g - shift(g, 1)) / a, "d2": (g - shift(g, 2)) / (2 * a), "m1": (macd - shift(macd, 1)) / a,
            "m2": (macd - shift(macd, 2)) / (2 * a), "s1": (sig - shift(sig, 1)) / a, "hug": R.hug_ratio(g, atr, 12), "chop": R.chop_count(g, 12)}


def fresh_crosses(S: LC.Stock) -> np.ndarray:
    g = S.gap
    c = np.flatnonzero((g[1:] > 0) & (g[:-1] <= 0)) + 1
    return c[S.end_min[c] < 900]


def thresholds(stocks: dict, feats: dict) -> tuple[dict, pd.DataFrame]:
    """p25/50/75/90 of each measure over fresh tradable crosses before the window; + a table for the report."""
    pool = {f: [] for f in ["gapN"] + FEATS}
    for sym, S in stocks.items():
        c = fresh_crosses(S)
        c = c[np.array([S.bday[i] < PRIMARY_START for i in c], dtype=bool)]
        for f in pool:
            pool[f].append(feats[sym][f][c])
    pool = {f: np.concatenate(v) for f, v in pool.items()}
    pool = {f: v[np.isfinite(v)] for f, v in pool.items()}
    th = {f: {q: float(np.percentile(pool[f], q)) for q in QS} for f in FEATS}
    scale = th["d1"][50]
    rows = []
    for f in ["gapN"] + FEATS:
        r = {"measure": f, "n_crosses": len(pool[f])}
        for q in QS:
            v = float(np.percentile(pool[f], q))
            r[f"p{q}"] = v
            r[f"p{q}_deg"] = float(np.degrees(np.arctan(v / scale)))
        rows.append(r)
    return {"q": th, "scale": scale}, pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------ closed-bar entries
def bar_fires(S: LC.Stock, ok: np.ndarray, wait: bool):
    """One entry per fresh up-run. skip: only at the cross bar if ok[c]. wait: at the first bar of the run (same day) with ok[j]. Fill = next 1m open."""
    g, n = S.gap, len(S.gap)
    out = []
    for c in np.flatnonzero((g[1:] > 0) & (g[:-1] <= 0)) + 1:
        d = S.bday[c]
        if d not in S.eval_days:
            continue
        j = c
        while True:
            if S.end_min[j] >= 900:
                break
            if ok[j]:
                td = S.end_ep[j] - 1.0
                r = S.next_open(td)
                if r is not None:
                    out.append((td, r[0], r[1], int(j)))
                break
            if not wait:
                break
            j += 1
            if j >= n or S.bday[j] != d or not g[j] > 0:
                break
    return out


def bar_mask(S: LC.Stock, F: dict, k: float, conds: list) -> np.ndarray:
    g = S.gap
    ok = np.isfinite(g) & (g > (np.maximum(FLOOR, k * S.atr) if k > 0 else 0.0))
    for feat, op, th in conds:
        v = F[feat]
        ok &= np.isfinite(v) & ((v >= th) if op == ">=" else (v < th) if op == "<" else (v > th))
    return ok


def early_fires(S: LC.Stock, o: LC.Obs, k: float, th, n: int):
    """Forming 15m candle read at the 5m closes (minute 5/10/15); angle = (live gap - last closed gap)/ATR projected to a full bar (x15/elapsed)."""
    tol = np.maximum(FLOOR, k * o.atr)
    if th is not None:
        el = LC.rel_minute(o) + 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            ang = (o.g - o.pg) / np.where(o.atr > 0, o.atr, np.nan) * 15.0 / el
        tol = np.where(np.isfinite(ang) & (ang >= th), tol, np.inf)
    allow = S.end_min[np.minimum(o.bar, len(S.end_min) - 1)] < 900
    idx = LC.gen_events(o.t, o.g, tol, allow, o.armed0, None, n, o.day, np.nan_to_num(o.pg, nan=1.0))
    out = []
    for f in idx:
        r = S.next_open(o.t[f])
        if r is not None:
            out.append((o.t[f], r[0], r[1], int(o.bar[f])))
    return out


# ------------------------------------------------------------------------------------------------------------------ the grid
def build_cells(th: dict) -> list:
    """(name, meta, kind, params). kind 'bar' -> (k, conds, wait); kind 'early' -> (k, theta, n)."""
    cells = []
    for how in ("skip", "wait"):
        w = how == "wait"
        for k in GAP_KS:
            cells.append((f"GAP k{k} {how}", dict(fam="GAP", k=k, feat="", q=np.nan, how=how), "bar", (k, [], w)))
        for f in FEATS:
            for q in QS:
                t = th["q"][f][q]
                cells.append((f"ANG {f}>=p{q} {how}", dict(fam="ANG", k=0.0, feat=f, q=q, how=how), "bar", (0.0, [(f, ">=", t)], w)))
                for k in COMBO_KS:
                    cells.append((f"GAP+ANG k{k} {f}>=p{q} {how}", dict(fam="GAP+ANG", k=k, feat=f, q=q, how=how), "bar", (k, [(f, ">=", t)], w)))
        for h in HUG:
            cells.append((f"PRIOR hug>={h} {how}", dict(fam="PRIOR", k=0.0, feat="hug", q=h, how=how), "bar", (0.0, [("hug", ">=", h)], w)))
        for c in CHOP:
            cells.append((f"PRIOR chop<{c} {how}", dict(fam="PRIOR", k=0.0, feat="chop", q=c, how=how), "bar", (0.0, [("chop", "<", c)], w)))
        cells.append((f"RISING macd m1>0 {how}", dict(fam="RISING", k=0.0, feat="m1>0", q=np.nan, how=how), "bar", (0.0, [("m1", ">", 0.0)], w)))
        cells.append((f"RISING both m1>0 s1>0 {how}", dict(fam="RISING", k=0.0, feat="m1&s1>0", q=np.nan, how=how), "bar", (0.0, [("m1", ">", 0.0), ("s1", ">", 0.0)], w)))
    for k in EARLY_KS:
        for q in (None, 50, 75):
            for n in (1, 2):
                t = None if q is None else th["q"]["d1"][q]
                nm = f"EARLY5 k{k} " + ("noang" if q is None else f"d1>=p{q}") + f" n{n}"
                cells.append((nm, dict(fam="EARLY5", k=k, feat="" if q is None else "d1", q=np.nan if q is None else q, how=f"n{n}"), "early", (k, t, n)))
    return cells


# ------------------------------------------------------------------------------------------------------------------ extras
def thin_stats(T: pd.DataFrame, Bt: pd.DataFrame, perm: np.ndarray, bnet: np.ndarray) -> dict:
    """Random-thinning control: the same number of Baseline trades drawn at random (N_DRAWS times)."""
    n, N = len(T), len(Bt)
    if n == 0 or n >= N:
        return {"keep_%": round(100 * n / N, 1), "thin_mean": np.nan, "thin_p95": np.nan, "thin_p": np.nan, "thin_pctile": np.nan}
    d = bnet[perm[:, :n]].mean(1)
    m = T["net"].mean()
    return {"keep_%": round(100 * n / N, 1), "thin_mean": round(d.mean(), 1), "thin_p95": round(float(np.percentile(d, 95)), 1),
            "thin_p": round(float((d >= m).mean()), 3), "thin_pctile": round(100 * float((d < m).mean()), 1)}


def main(symbols=None, smoke=False, val=False):
    t0 = time.time()
    if val:
        LC.WIN = VAL_WIN
    syms = symbols or sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    OUT.mkdir(exist_ok=True)
    stocks, feats = {}, {}
    for si, s in enumerate(syms, 1):
        stocks[s] = LC.Stock(s)
        feats[s] = bar_features(stocks[s])
        if si % 10 == 0:
            print(f"loaded {si}/{len(syms)} {time.time() - t0:.0f}s", flush=True)
    th, qtab = thresholds(stocks, feats)
    print("scale (median crossing slope, ATR/bar):", round(th["scale"], 4), flush=True)
    print(qtab.round(3).to_string(index=False), flush=True)
    cells = build_cells(th)
    print(len(cells), "cells", flush=True)
    rows = {m: {} for m in ("intraday", "delivery")}

    def add(name, fires, S):
        for m in rows:
            rows[m].setdefault(name, []).extend(LC.run_machine(S, fires, m))

    for si, (sym, S) in enumerate(stocks.items(), 1):
        F = feats[sym]
        o_auto = LC.tick_obs(S, "auto")
        close_obs = o_auto.sub(LC.minute_close_mask(o_auto) & (LC.rel_minute(o_auto) == 14))
        m5_obs = o_auto.sub(LC.minute_close_mask(o_auto) & np.isin(LC.rel_minute(o_auto), [4, 9, 14]))
        add("BASELINE", LC.make_fires(S, close_obs, 0.0, 0.0, None, 1), S)
        add("BASELINE-bar", bar_fires(S, bar_mask(S, F, 0.0, []), False), S)         # equivalence check of the bar-level generator
        for name, meta, kind, p in cells:
            if kind == "bar":
                k, conds, w = p
                add(name, bar_fires(S, bar_mask(S, F, k, conds), w), S)
            else:
                k, t, n = p
                add(name, early_fires(S, m5_obs, k, t, n), S)
        if si % 10 == 0 or smoke:
            print(f"[{si}/{len(stocks)}] {sym} {time.time() - t0:.0f}s", flush=True)

    days = sorted({d for S in stocks.values() for d in S.eval_days})
    print("evaluation days:", len(days), days[0], days[-1], flush=True)
    meta_by = {n: m for n, m, _, _ in cells}
    rng = np.random.default_rng(20261205)
    summ, trades, base_feat = [], {}, {}
    for m in rows:
        Bt = LC.finish(rows[m]["BASELINE"], stocks, m)
        trades[(m, "BASELINE")] = Bt
        Bb = LC.finish(rows[m]["BASELINE-bar"], stocks, m)
        same = set(zip(Bt["sym"], Bt["key"])) == set(zip(Bb["sym"], Bb["key"])) and abs(Bt["net"].sum() - Bb["net"].sum()) < 1e-6
        print(f"[{m}] bar-level baseline == tick-engine baseline: {same} ({len(Bt)} vs {len(Bb)} trades)", flush=True)
        # features of every baseline trade at its cross bar
        bf = Bt.copy()
        for f in ["gapN", "d1", "d2", "m1", "m2", "s1", "hug", "chop"]:
            bf[f] = [feats[s][f][int(b)] for s, b in zip(bf["sym"], bf["b0"])]
        base_feat[m] = bf
        bnet = Bt["net"].to_numpy()
        perm = np.argsort(rng.random((N_DRAWS, len(Bt))), axis=1)
        r0 = LC.metrics("BASELINE", m, Bt, Bt, days)
        r0.update(fam="BASELINE", k=0.0, feat="", q=np.nan, how="")
        summ.append(r0)
        for name, rr in rows[m].items():
            if name in ("BASELINE", "BASELINE-bar"):
                continue
            T = LC.finish(rr, stocks, m)
            r = LC.metrics(name, m, T, Bt, days)
            r.update(meta_by[name])
            r.update(thin_stats(T, Bt, perm, bnet))
            summ.append(r)
            if name in HEADLINE:
                trades[(m, name)] = T
    S_ = pd.DataFrame(summ)
    tag = ("smoke_" if smoke else "") + ("val_" if val else "")
    S_.to_csv(OUT / f"{tag}angle_filter_summary_2026-12-05.csv", index=False)
    qtab.to_csv(OUT / f"{tag}angle_filter_thresholds_2026-12-05.csv", index=False)
    pd.to_pickle({"trades": trades, "days": days, "base_feat": base_feat, "thresholds": th, "qtab": qtab,
                  "skipped": {s: [str(d) for d in S.skipped] for s, S in stocks.items()}}, OUT / f"{tag}_angle_filter_trades.pkl")
    print(f"done {time.time() - t0:.0f}s", flush=True)
    return S_


if __name__ == "__main__":
    smoke = "smoke" in sys.argv
    S_ = main(["RELIANCE", "SBIN", "TCS", "INFY"] if smoke else None, smoke, "val" in sys.argv)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["variant", "mode", "n", "keep_%", "gross_%/trade", "net_Rs/trade", "win_%", "edge_z", "thin_p", "net/trade_oct", "net/trade_nov"]
    print(S_[S_["variant"].isin(["BASELINE"] + HEADLINE)][cols].to_string(index=False))
