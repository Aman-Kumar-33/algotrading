"""Walk-forward meta-labelling (research only): can ANY combination of indicators, measured at a 15m MACD cross, predict which crosses pay after costs?

For every MACD-cross trade of a base rule the indicator vector at the signal bar is the input and the trade's net return (after the mode's costs) the target.
A shallow gradient-boosting model is re-trained every month on the trailing 12 months of trades that were already CLOSED, then used to filter the next month's crosses.
Everything printed is out-of-sample (Oct 2024 - Nov 2026, 26 months).  Thresholds are fixed in advance: predicted net return > 0, > 0.05%, > 0.10%.
"""
from __future__ import annotations
import sys, json, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from _bootstrap import init
import research_lab as L
import research_swing as rs

FEATS = ["rsi", "mfi", "adx", "volr", "vwapd", "dayret", "gap", "hj", "histn", "atrp", "minute", "e50p", "rsi14p", "atrdp", "r1", "r5", "r20", "vol20", "clv", "hi20", "volratio",
         "dbull", "hbull", "hhist", "mkt_r1", "mkt_r5", "mkt_r20", "breadth", "rel_r5", "dayhi_d", "daylo_d", "macdn"]


def featurize(lab: L.Lab, df: pd.DataFrame) -> pd.DataFrame:
    pn = lab.pn
    ew = pn["c"].pct_change().mean(axis=1).fillna(0)
    mk1 = ew.shift(1); mk5 = ew.rolling(5).sum().shift(1); mk20 = ew.rolling(20).sum().shift(1)
    breadth = (pn["c"] > pn["c"].ewm(span=50, adjust=False).mean()).mean(axis=1).shift(1)
    rows = []
    for sym, g in df.groupby("symbol"):
        S = next(s for s in lab.stocks if s.sym == sym); x = lab.X[sym]
        i = g["sig_i"].to_numpy()
        p = lab.pos[sym][i]
        dayhi = pd.Series(S.h).groupby(S.day.astype("int64")).cummax().to_numpy()
        daylo = pd.Series(S.l).groupby(S.day.astype("int64")).cummin().to_numpy()
        f = pd.DataFrame({
            "rsi": x.rsi[i], "mfi": x.mfi[i], "adx": x.adx[i], "volr": x.volr[i], "vwapd": (S.c[i] - x.vwap[i]) / np.maximum(S.atr[i], 1e-9), "dayret": x.dayret[i],
            "gap": x.gap[i], "hj": x.hj[i], "histn": S.hist[i] / np.maximum(S.atr[i], 1e-9), "atrp": x.atrp[i], "minute": x.minute[i], "e50p": x.prev_e50[i], "rsi14p": x.prev_rsi14[i],
            "atrdp": x.prev_atr_d[i] / S.c[i], "r1": lab.prevfeat("r1", sym)[i], "r5": lab.prevfeat("r5", sym)[i], "r20": lab.prevfeat("r20", sym)[i],
            "vol20": lab.prevfeat("vol20", sym)[i], "clv": lab.prevfeat("clv", sym)[i], "hi20": lab.prevfeat("hi20", sym)[i], "volratio": lab.prevfeat("volratio", sym)[i],
            "dbull": x.prev_d_bull[i].astype(float), "hbull": x.prev_h_bull[i].astype(float), "hhist": S.x["h_hist"][i] / np.maximum(S.atr[i], 1e-9),
            "mkt_r1": mk1.to_numpy()[p], "mkt_r5": mk5.to_numpy()[p], "mkt_r20": mk20.to_numpy()[p], "breadth": breadth.to_numpy()[p],
            "rel_r5": lab.prevfeat("r5", sym)[i] - mk5.to_numpy()[p], "dayhi_d": (dayhi[i] - S.c[i]) / np.maximum(S.atr[i], 1e-9), "daylo_d": (S.c[i] - daylo[i]) / np.maximum(S.atr[i], 1e-9),
            "macdn": S.hist[i] / S.c[i]}, index=g.index)
        rows.append(f)
    return pd.concat(rows).loc[df.index]


def walk(df: pd.DataFrame, F: pd.DataFrame, start="2024-10-01", end="2026-11-30", train_months=12):
    y = df["net"] / df["invested"]
    entry = pd.to_datetime(df["entry_day"]); exitd = pd.to_datetime(df["exit_day"])
    months = pd.period_range(start, end, freq="M")
    pred = pd.Series(np.nan, index=df.index)
    for m in months:
        a, b = m.start_time, m.end_time
        te = (entry >= a) & (entry <= b)
        if te.sum() == 0:
            continue
        tr = (exitd < a) & (entry >= a - pd.DateOffset(months=train_months))
        if tr.sum() < 1500:
            continue
        mdl = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=120, l2_regularization=10.0, min_samples_leaf=200, random_state=0)
        mdl.fit(F[tr].to_numpy(), y[tr].to_numpy())
        pred[te] = mdl.predict(F[te].to_numpy())
    return pred


def main():
    init("meta_wf")
    lab = L.Lab()
    bases = {"intra": dict(mode="intra"), "deliv_macd": dict(mode="deliv"), "deliv_5d": dict(mode="deliv", exit="none", max_days=5)}
    out = []
    for name, cfg in bases.items():
        df = L.run(lab, cfg)
        F = featurize(lab, df)
        ok = F.notna().all(axis=1)
        df, F = df[ok].reset_index(drop=True), F[ok].reset_index(drop=True)
        pred = walk(df, F)
        oos = pred.notna()
        y = df["net"] / df["invested"]
        ic = pd.Series(pred[oos]).corr(y[oos], method="spearman")
        print(f"\n== {name}: {len(df)} crosses, OOS {oos.sum()} | OOS rank-IC of predicted vs realised net return = {ic:.3f}", flush=True)
        for thr in (0.0, 0.0005, 0.001, None):
            sel = oos & (pred > thr) if thr is not None else oos
            d = df[sel]
            if len(d) < 30:
                print(f"  thr {thr}: {len(d)} trades"); continue
            mon = d.groupby(pd.to_datetime(d["entry_day"]).dt.to_period("M"))["net"].sum()
            lab_ = "all OOS crosses" if thr is None else f"pred net > {thr*100:.2f}%"
            r = dict(base=name, rule=lab_, trades=len(d), gross=round(d["gross"].mean(), 1), cost=round(d["costs"].mean(), 1), net_per=round(d["net"].mean(), 1),
                     NET=round(d["net"].sum()), NET_slip=round(d["net_slip"].sum()), win=round(100 * (d["net"] > 0).mean(), 1), months_pos=f"{int((mon > 0).sum())}/{len(mon)}")
            out.append(r); print("  ", r, flush=True)
        df["pred"] = pred
        df.to_pickle(L.ROOT / "logs_excel" / f"_meta_{name}.pkl")
    pd.DataFrame(out).to_csv(L.ROOT / "logs_excel" / "research_meta_wf.csv", index=False)


if __name__ == "__main__":
    main()
