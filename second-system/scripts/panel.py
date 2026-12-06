"""Daily cross-sectional panel (research only): one row per (stock, session) with features known at the 15:15 decision point and forward returns."""
from __future__ import annotations
import numpy as np, pandas as pd
import research_swing as rs


def daily_frames(stocks):
    out = {}
    for S in stocks:
        g = pd.DataFrame({"day": S.day, "o": S.o, "h": S.h, "l": S.l, "c": S.c, "v": np.zeros(S.n)})
        # volume is not kept on Stock; reload cheaply
        agg = g.groupby("day").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
        out[S.sym] = agg
    return out


def with_volume(stocks):
    out = {}
    for S in stocks:
        df = rs.load_series(S.sym)
        day = df["ts"].dt.tz_localize(None).dt.normalize().to_numpy("datetime64[D]")
        a = df.assign(day=day).groupby("day").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), v=("volume", "sum"))
        out[S.sym] = a
    return out


def rsi(c: pd.DataFrame, n: int) -> pd.DataFrame:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build(stocks, horizons=(1, 2, 3, 5, 10, 20)):
    fr = with_volume(stocks)
    days = sorted(set().union(*[set(v.index) for v in fr.values()]))
    P = {k: pd.DataFrame({s: f[k] for s, f in fr.items()}).reindex(days) for k in "ohlcv"}
    c, o, h, l, v = P["c"], P["o"], P["h"], P["l"], P["v"]
    feat = {}
    for n in (1, 2, 3, 5, 10, 20, 60, 120):
        feat[f"r{n}"] = c / c.shift(n) - 1
    feat["gap"] = o / c.shift(1) - 1
    feat["intraday"] = c / o - 1
    feat["hi20"] = c / h.rolling(20).max() - 1
    feat["lo20"] = c / l.rolling(20).min() - 1
    feat["hi60"] = c / h.rolling(60).max() - 1
    feat["rsi2"] = rsi(c, 2)
    feat["rsi14"] = rsi(c, 14)
    ret = c.pct_change()
    feat["vol20"] = ret.rolling(20).std()
    feat["volratio"] = v / v.rolling(20).mean()
    feat["e50"] = c / c.ewm(span=50, adjust=False).mean() - 1
    feat["e20"] = c / c.ewm(span=20, adjust=False).mean() - 1
    feat["range"] = (h - l) / c
    feat["clv"] = (c - l) / (h - l).replace(0, np.nan)            # closing location within the day's range
    mkt = ret.mean(axis=1)
    feat["rs5"] = feat["r5"].sub(feat["r5"].mean(axis=1), axis=0)
    feat["rs20"] = feat["r20"].sub(feat["r20"].mean(axis=1), axis=0)
    fwd = {}
    for hz in horizons:
        fwd[f"f{hz}"] = c.shift(-hz) / c - 1
    return dict(c=c, o=o, h=h, l=l, v=v, feat=feat, fwd=fwd, mkt=mkt, days=days)


def ic_table(pn, windows=rs.WINDOWS, feats=None, hz=("f1", "f2", "f3", "f5", "f10")):
    from scipy.stats import spearmanr
    days = pn["days"]
    rows = []
    for fname, F in pn["feat"].items():
        if feats and fname not in feats:
            continue
        for h in hz:
            Y = pn["fwd"][h]
            Yx = Y.sub(Y.mean(axis=1), axis=0)                     # excess over the day's average stock
            ics = {}
            for d in days:
                x, y = F.loc[d], Yx.loc[d]
                m = x.notna() & y.notna()
                if m.sum() >= 25:
                    ics[d] = spearmanr(x[m], y[m])[0]
            s = pd.Series(ics)
            for w, (a, b) in windows.items():
                z = s[(s.index >= np.datetime64(a)) & (s.index <= np.datetime64(b))]
                if len(z) > 20:
                    rows.append(dict(feature=fname, h=h, win=w, ic=z.mean(), t=z.mean() / (z.std() / np.sqrt(len(z))), days=len(z)))
    return pd.DataFrame(rows)
