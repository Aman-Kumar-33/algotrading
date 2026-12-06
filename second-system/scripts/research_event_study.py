"""PRE-REGISTERED event study (RESEARCH ONLY - nothing live is read or written): can any standard indicator mark the PEAK (exit side) or the
TROUGH (entry side) of a Sys3-style 15m MACD trade better than chance?   Written 2026-12-01 BEFORE any result was looked at.

Signals (standard textbook parameters, NO tuning), all causal - computed from bars up to and including the bar they fire on:
  rsi_div    RSI(14) divergence: close makes a new 20-bar extreme but RSI(14) does not confirm it
  hist_div   same with the MACD histogram
  vol_clim   volume z-score (20 bars) > 2 on an up bar (peak) / on a down bar (trough)
  bb_rej     Bollinger(20,2): close back inside the band after closing outside it
  kc_rej     Keltner(EMA20, 2 x ATR10): same
  st_flip    Supertrend(10,3) flip
  psar_flip  Parabolic SAR(0.02,0.2) flip
  ha_flip    Heikin-Ashi colour change
  vwap_z     distance from the day's VWAP, in 100-bar standard deviations, crosses +2 (peak) / -2 (trough)

Populations (15m bars, continuous series like Sys3's MACD):
  EXIT side : every bar inside a Sys3-style open position = 15m MACD above signal and not the cross bar itself.
  ENTRY side: every bar of a bear phase (15m MACD below signal).
Outcome: forward return of a fill at the NEXT bar's open, measured to the close k bars after the signal bar (k = 2, 4, 8), same day only.
Control: the mean outcome of ALL bars of that population ON THE SAME DAY (so market direction of the day cancels).  Statistic: mean of the daily
(signal - control) differences, over days that had >= 1 signal; t-stat across days.  Windows: DEV 2023-10..2025-06, VAL 2025-07..2025-12, HOLD 2026-01..2026-11.

PASS BAR (fixed in advance; 9 signals x 3 horizons x 2 sides = 54 tests, so a single window's t is meaningless):
  EXIT : difference <= -0.10 percent at the same k in ALL three windows AND pooled t <= -3.
  ENTRY: difference >= +0.10 percent at the same k in ALL three windows AND pooled t >= +3 AND signal mean outcome > 0.07 percent (intraday round-trip cost).
Only a survivor gets a full trade simulation; nothing here goes live.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_swing as rs  # noqa: E402

WIN = {"DEV": ("2023-10-03", "2025-06-30"), "VAL": ("2025-07-01", "2025-12-31"), "HOLD": ("2026-01-01", "2026-11-30")}
KS = (2, 4, 8)
SIGS = ["rsi_div", "hist_div", "vol_clim", "bb_rej", "kc_rej", "st_flip", "psar_flip", "ha_flip", "vwap_z"]


def wilder(a, n):
    return pd.Series(a).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def rsi14(c):
    d = np.diff(c, prepend=c[0])
    return 100 - 100 / (1 + wilder(np.clip(d, 0, None), 14) / np.maximum(wilder(np.clip(-d, 0, None), 14), 1e-9))


def supertrend(h, l, c, n=10, m=3.0):
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    atr = wilder(tr, n)
    hl2 = (h + l) / 2
    ub, lb = hl2 + m * atr, hl2 - m * atr
    fub, flb = ub.copy(), lb.copy()
    up = np.ones(len(c), bool)
    for i in range(1, len(c)):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if up[i - 1]:
            up[i] = not (c[i] < flb[i])
        else:
            up[i] = c[i] > fub[i]
    return up


def psar(h, l, af0=0.02, afmax=0.2):
    n = len(h)
    up = np.ones(n, bool)
    sar = l[0]
    ep, af = h[0], af0
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up[i - 1]:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up[i] = False
                sar, ep, af = ep, l[i], af0
            else:
                up[i] = True
                if h[i] > ep:
                    ep, af = h[i], min(af + af0, afmax)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up[i] = True
                sar, ep, af = ep, h[i], af0
            else:
                up[i] = False
                if l[i] < ep:
                    ep, af = l[i], min(af + af0, afmax)
    return up


def roll(a, n, fn):
    return getattr(pd.Series(a).rolling(n), fn)().to_numpy()


def signals(df: pd.DataFrame, S: rs.Stock):
    """-> (peak dict, trough dict) of bool arrays."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = df["volume"].to_numpy(float)
    n = len(c)
    rsi = rsi14(c)
    hist = S.hist
    pk, tr = {}, {}
    prev = lambda a, k=1: np.r_[np.full(k, np.nan), a[:-k]]
    # divergences vs the prior 20 bars
    pmax_c, pmin_c = prev(roll(c, 20, "max")), prev(roll(c, 20, "min"))
    pk["rsi_div"] = (c > pmax_c) & (rsi < prev(roll(rsi, 20, "max")))
    tr["rsi_div"] = (c < pmin_c) & (rsi > prev(roll(rsi, 20, "min")))
    pk["hist_div"] = (c > pmax_c) & (hist < prev(roll(hist, 20, "max"))) & (hist > 0)
    tr["hist_div"] = (c < pmin_c) & (hist > prev(roll(hist, 20, "min"))) & (hist < 0)
    # volume climax
    vz = (v - prev(roll(v, 20, "mean"))) / np.maximum(prev(roll(v, 20, "std")), 1e-9)
    pk["vol_clim"] = (vz > 2) & (c > o)
    tr["vol_clim"] = (vz > 2) & (c < o)
    # bollinger / keltner re-entry
    ma, sd = roll(c, 20, "mean"), roll(c, 20, "std")
    ub, lb = ma + 2 * sd, ma - 2 * sd
    pk["bb_rej"] = (prev(c) > prev(ub)) & (c <= ub)
    tr["bb_rej"] = (prev(c) < prev(lb)) & (c >= lb)
    trg = np.maximum(h - l, np.maximum(np.abs(h - prev(c)), np.abs(l - prev(c))))
    atr10 = pd.Series(trg).ewm(alpha=1 / 10, adjust=False).mean().to_numpy()
    em = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
    ku, kl = em + 2 * atr10, em - 2 * atr10
    pk["kc_rej"] = (prev(c) > prev(ku)) & (c <= ku)
    tr["kc_rej"] = (prev(c) < prev(kl)) & (c >= kl)
    # supertrend / psar flips
    stu = supertrend(h, l, c)
    pk["st_flip"] = prev(stu.astype(float)) == 1
    pk["st_flip"] &= ~stu
    tr["st_flip"] = (prev(stu.astype(float)) == 0) & stu
    pu = psar(h, l)
    pk["psar_flip"] = (prev(pu.astype(float)) == 1) & ~pu
    tr["psar_flip"] = (prev(pu.astype(float)) == 0) & pu
    # heikin-ashi colour
    hac = (o + h + l + c) / 4
    hao = np.empty(n)
    hao[0] = (o[0] + c[0]) / 2
    for i in range(1, n):
        hao[i] = (hao[i - 1] + hac[i - 1]) / 2
    green = hac > hao
    pk["ha_flip"] = (prev(green.astype(float)) == 1) & ~green
    tr["ha_flip"] = (prev(green.astype(float)) == 0) & green
    # day-vwap distance z
    day = S.day
    tp = (h + l + c) / 3
    pv = pd.Series(tp * v).groupby(day).cumsum().to_numpy()
    vv = pd.Series(v).groupby(day).cumsum().to_numpy()
    vwap = pv / np.maximum(vv, 1)
    dist = (c - vwap) / vwap
    z = dist / np.maximum(prev(roll(dist, 100, "std")), 1e-9)
    pk["vwap_z"] = (z > 2) & (prev(z) <= 2)
    tr["vwap_z"] = (z < -2) & (prev(z) >= -2)
    ok = np.arange(n) > 120
    for d in (pk, tr):
        for k in d:
            d[k] = np.asarray(d[k], bool) & ok
    return pk, tr


def main():
    stocks = rs.load_stocks(None, "nifty50")
    recs = []
    for S in stocks:
        df = rs.load_series(S.sym)
        n = S.n
        c, o = S.c, S.o
        day = S.day
        pk, tr = signals(df, S)
        in_trade = S.bull & ~S.cross
        bear = S.below
        # next-open fill, forward return to close k bars after the signal bar, same day only
        base = {}
        nxt_o = np.r_[o[1:], np.nan]
        same1 = np.r_[day[1:] == day[:-1], False]
        for k in KS:
            ck = np.r_[c[k:], np.full(k, np.nan)]
            samek = np.r_[day[k:] == day[:-k], np.zeros(k, bool)]
            base[k] = np.where(same1 & samek, (ck / nxt_o - 1) * 100, np.nan)
        dstr = pd.Series(day).astype(str).to_numpy()
        for side, pop, sg in (("EXIT", in_trade, pk), ("ENTRY", bear, tr)):
            for k in KS:
                f = base[k]
                m = pop & ~np.isnan(f)
                recs.append(pd.DataFrame({"side": side, "sig": "_base", "k": k, "day": dstr[m], "f": f[m], "sym": S.sym}))
                for name in SIGS:
                    mm = m & sg[name]
                    if mm.any():
                        recs.append(pd.DataFrame({"side": side, "sig": name, "k": k, "day": dstr[mm], "f": f[mm], "sym": S.sym}))
        # the cross bar itself as the entry-side reference (what Sys3 actually does)
        for k in KS:
            f = base[k]
            mm = S.cross & ~np.isnan(f)
            recs.append(pd.DataFrame({"side": "ENTRY", "sig": "_cross", "k": k, "day": dstr[mm], "f": f[mm], "sym": S.sym}))
    R = pd.concat(recs, ignore_index=True)
    R["win"] = "other"
    for w, (a, b) in WIN.items():
        R.loc[(R["day"] >= a) & (R["day"] <= b), "win"] = w
    R = R[R["win"] != "other"]
    out = []
    for (side, k), g in R.groupby(["side", "k"]):
        b = g[g.sig == "_base"].groupby("day")["f"].mean().rename("base")
        ref_cross = g[g.sig == "_cross"]
        for name in SIGS + ["_cross"]:
            s = g[g.sig == name]
            if s.empty:
                continue
            d = s.groupby("day")["f"].agg(["mean", "size"]).join(b, how="inner")
            d["diff"] = d["mean"] - d["base"]
            d["win"] = d.index.map(lambda x: next(w for w, (a, bb) in WIN.items() if a <= x <= bb))
            row = {"side": side, "k": k, "sig": name}
            for w in list(WIN) + ["ALL"]:
                x = d if w == "ALL" else d[d.win == w]
                if len(x) < 5:
                    row[f"{w}_diff"], row[f"{w}_t"], row[f"{w}_n"], row[f"{w}_mean"] = np.nan, np.nan, 0, np.nan
                    continue
                row[f"{w}_diff"] = x["diff"].mean()
                row[f"{w}_t"] = x["diff"].mean() / (x["diff"].std(ddof=1) / np.sqrt(len(x)) + 1e-12)
                row[f"{w}_n"] = int(x["size"].sum())
                row[f"{w}_mean"] = np.average(x["mean"], weights=x["size"])
            out.append(row)
    T = pd.DataFrame(out)

    def passes(r):
        ds = [r["DEV_diff"], r["VAL_diff"], r["HOLD_diff"]]
        if any(pd.isna(ds)):
            return False
        if r["side"] == "EXIT":
            return all(x <= -0.10 for x in ds) and r["ALL_t"] <= -3
        return all(x >= 0.10 for x in ds) and r["ALL_t"] >= 3 and r["ALL_mean"] > 0.07

    T["PASS"] = T.apply(passes, axis=1)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", lambda v: f"{v:,.3f}")
    cols = ["side", "k", "sig", "DEV_diff", "VAL_diff", "HOLD_diff", "ALL_diff", "ALL_t", "ALL_n", "ALL_mean", "PASS"]
    print(T[cols].sort_values(["side", "k", "ALL_t"]).to_string(index=False))
    print("\nbase (all-population mean outcome %) by window:")
    bb = R[R.sig == "_base"].groupby(["side", "k", "win"])["f"].mean().unstack()
    print(bb.to_string())
    print("\nPASSED:", int(T.PASS.sum()), "of", len(T))
    outp = Path(rs.ROOT) / "logs_excel" / "research_event_study_2026-12-01.csv"
    T.to_csv(outp, index=False)
    print("saved", outp)


if __name__ == "__main__":
    main()
