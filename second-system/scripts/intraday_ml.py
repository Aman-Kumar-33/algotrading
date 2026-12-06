"""Bar-level intraday model (research only).  For EVERY 15m bar of every stock (09:30..14:15 starts) the point-in-time indicator vector is the input; the targets are the
gross return from the next bar's open to (a) the 15:15 close and (b) 4 bars later.  A gradient-boosting model is retrained every quarter on the previous 12 months and
scored on the next quarter only (Oct 2024 - Nov 2026).  Diagnostic first: does the top-ranked slice earn more than the intraday cost (~0.07%) + slippage (0.06%)?"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from _bootstrap import init
import research_lab as L

FEATS = None


def build(lab: L.Lab) -> pd.DataFrame:
    S0 = lab.stocks
    G = pd.DatetimeIndex(sorted(set().union(*[set(S.ts) for S in S0])))
    ng, ns = len(G), len(S0)
    parts = {}
    for j, S in enumerate(S0):
        x = lab.X[S.sym]
        n = S.n
        pos = G.get_indexer(pd.DatetimeIndex(S.ts))
        sid = x.day_id
        bar_k = pd.Series(np.arange(n)).groupby(sid).cumcount().to_numpy()
        dayhi = pd.Series(S.h).groupby(sid).cummax().to_numpy(); daylo = pd.Series(S.l).groupby(sid).cummin().to_numpy()
        cumv = pd.Series(np.nan_to_num(x.volr)).groupby(sid).cumsum().to_numpy()

        def sh(a, k):
            out = np.full(n, np.nan); out[k:] = a[:-k]; out[bar_k < k] = np.nan
            return out
        last_idx = np.flatnonzero(S.last)
        day_last = last_idx[sid]
        nxt = np.minimum(np.arange(n) + 1, n - 1)
        fill = S.o[nxt]
        k4 = np.minimum(np.arange(n) + 4, day_last)
        f = dict(minute=x.minute, dayret=x.dayret, gap=x.gap, rsi=x.rsi, mfi=x.mfi, adx=x.adx, volr=x.volr, cumvolr=cumv / (bar_k + 1), vwapd=(S.c - x.vwap) / np.maximum(S.atr, 1e-9),
                 hj=x.hj, histn=S.hist / np.maximum(S.atr, 1e-9), atrp=x.atrp, hhist=S.x["h_hist"] / np.maximum(S.atr, 1e-9), hbull=x.prev_h_bull.astype(float),
                 e50p=x.prev_e50, rsi14p=x.prev_rsi14, atrdp=x.prev_atr_d / S.c, bull=S.bull.astype(float), cross=S.cross.astype(float),
                 r1=S.c / sh(S.c, 1) - 1, r2=S.c / sh(S.c, 2) - 1, r4=S.c / sh(S.c, 4) - 1,
                 posr=(S.c - daylo) / np.maximum(dayhi - daylo, 1e-9), rngd=(dayhi - daylo) / np.maximum(S.atr, 1e-9),
                 pr1=lab.prevfeat("r1", S.sym), pr5=lab.prevfeat("r5", S.sym), pr20=lab.prevfeat("r20", S.sym), pvol20=lab.prevfeat("vol20", S.sym), pclv=lab.prevfeat("clv", S.sym),
                 y_close=S.c[day_last] / fill - 1, y_4=S.c[k4] / fill - 1)
        valid = (bar_k >= 1) & (np.arange(n) < day_last) & (x.minute >= 570) & (x.minute <= 855)
        for k, v in f.items():
            m = np.full(ng, np.nan, dtype=np.float32)
            vv = np.asarray(v, dtype=np.float64).copy()
            vv[~valid] = np.nan
            m[pos] = vv
            parts.setdefault(k, np.full((ng, ns), np.nan, dtype=np.float32))[:, j] = m
        parts.setdefault("_day", np.zeros((ng, ns), dtype="int64"))
    day = G.tz_localize(None).normalize().to_numpy("datetime64[D]")
    A = parts; A.pop("_day", None)
    mkt = np.nanmean(A["dayret"], axis=1)
    A["mktret"] = np.repeat(mkt[:, None], ns, axis=1).astype(np.float32)
    A["rel"] = A["dayret"] - A["mktret"]
    def csrank(a):
        return pd.DataFrame(a).rank(axis=1, pct=True).to_numpy().astype(np.float32)
    A["rk_dayret"] = csrank(A["dayret"]); A["rk_cumvol"] = csrank(A["cumvolr"]); A["rk_r4"] = csrank(A["r4"])
    ok = ~np.isnan(A["y_close"]) & ~np.isnan(A["y_4"])
    bi, sj = np.nonzero(ok)
    df = pd.DataFrame({k: v[bi, sj] for k, v in A.items()})
    df["bar"] = bi.astype(np.int32); df["stock"] = sj.astype(np.int16); df["day"] = day[bi]
    df = df.dropna(subset=["rsi", "mfi", "adx", "e50p", "pr20", "r4"]).reset_index(drop=True)
    return df


def features(df):
    return [c for c in df.columns if c not in ("y_close", "y_4", "bar", "stock", "day")]


def walk(df: pd.DataFrame, target: str, start="2024-10-01", end="2026-11-30", months_train=12, models=None):
    F = features(df)
    q = pd.period_range(start, end, freq="Q")
    day = pd.to_datetime(df["day"])
    pred = pd.Series(np.nan, index=df.index, dtype="float64")
    for p in q:
        a, b = p.start_time, p.end_time
        te = (day >= a) & (day <= b)
        tr = (day < a) & (day >= a - pd.DateOffset(months=months_train))
        if te.sum() == 0 or tr.sum() < 50000:
            continue
        # train on every 2nd row (adjacent bars are highly correlated) to keep it quick
        idx = np.flatnonzero(tr.to_numpy())[::2]
        mdl = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=150, l2_regularization=20.0, min_samples_leaf=500, random_state=0)
        mdl.fit(df.loc[df.index[idx], F].to_numpy(), df[target].to_numpy()[idx])
        pred[te] = mdl.predict(df.loc[te, F].to_numpy())
        if models is not None:
            models[str(p)] = mdl
        print("  trained", p, len(idx), flush=True)
    return pred


def diag(df, pred, target, label):
    ok = pred.notna()
    d = df.loc[ok, ["day", target]].copy(); d["pred"] = pred[ok]
    d["q"] = pd.to_datetime(d["day"]).dt.to_period("Q")
    d["dec"] = d.groupby("q")["pred"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    ic = d[["pred", target]].corr(method="spearman").iloc[0, 1]
    t = d.groupby("dec")[target].agg(["mean", "count"]); t["mean"] *= 100
    top = d[d.dec == 9]
    print(f"\n[{label}] target={target} rows={len(d):,} rank-IC={ic:.4f}")
    print("  mean gross return % by prediction decile (0=lowest .. 9=top):", [round(v, 3) for v in t["mean"].tolist()])
    print(f"  top decile: mean {100*top[target].mean():.3f}%  (cost+slippage needs about 0.13%), top 1%: {100*d[d.pred >= d.pred.quantile(0.99)][target].mean():.3f}%")
    return d


if __name__ == "__main__":
    init("intraday_ml")
    lab = L.Lab()
    df = build(lab)
    print("rows", len(df), "features", len(features(df)), flush=True)
    df.to_pickle(L.ROOT / "logs_excel" / "_bars_nifty50.pkl")
    for tgt in ("y_close", "y_4"):
        pred = walk(df, tgt)
        d = diag(df, pred, tgt, "NIFTY50 out-of-sample")
        df[f"pred_{tgt}"] = pred
    df[["bar", "stock", "day", "y_close", "y_4", "pred_y_close", "pred_y_4"]].to_pickle(L.ROOT / "logs_excel" / "_bars_pred.pkl")
