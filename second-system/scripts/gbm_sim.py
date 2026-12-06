"""Causal simulation of the bar-level model strategy (research only).
At each 15m bar close, a stock is bought at the NEXT bar's open if the model's predicted return to the close is above the 99th percentile of the model's predictions over
the previous 60 sessions (so the threshold is known at decision time); one entry per stock per day; sold at the 15:15 close; INTRADAY cost model; Rs 1.5 lakh a trade."""
from __future__ import annotations
import sys, json
import numpy as np, pandas as pd
from _bootstrap import init
import research_lab as L, intraday_ml as M
from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm

D = L.ROOT / "logs_excel"
MACD_FEATS = ["histn", "hhist", "bull", "cross", "hj", "hbull"]


def fit_predict(f, g, drop=()):
    F = [c for c in M.features(f) if c not in drop]
    models = {}
    import types
    sub = f.drop(columns=[c for c in drop if c in f.columns])
    M.features_orig = M.features
    pred_f = M.walk(sub, "y_close", models=models)
    day = pd.to_datetime(g.day)
    pred_g = pd.Series(np.nan, index=g.index)
    for qs, mdl in models.items():
        p = pd.Period(qs); m = (day >= p.start_time) & (day <= p.end_time)
        if m.sum():
            pred_g[m] = mdl.predict(g.loc[m, F].to_numpy())
    return pred_f, pred_g


def simulate(df, pred, frac=0.01, lookback=60, start="2025-01-01"):
    d = df[["day", "bar", "stock", "y_close"]].copy(); d["pred"] = pred.values
    d = d[d.pred.notna()].sort_values(["day", "bar"])
    days = np.array(sorted(d.day.unique()))
    # trailing threshold per day from the previous `lookback` sessions' predictions
    by_day = {k: v.pred.to_numpy() for k, v in d.groupby("day")}
    thr = {}
    for i, k in enumerate(days):
        past = [by_day[x] for x in days[max(0, i - lookback):i]]
        if len(past) >= 20:
            thr[k] = np.quantile(np.concatenate(past), 1 - frac)
    d["thr"] = d.day.map(thr)
    d = d[d.thr.notna() & (pd.to_datetime(d.day) >= start) & (d.pred >= d.thr)]
    t = d.drop_duplicates(["day", "stock"]).copy()
    y = t.y_close.to_numpy(float)
    t["cost"] = [cm.round_trip_cost(1000.0, 1000.0 * (1 + v), 150, Side.BUY, Horizon.INTRADAY).total for v in y]
    t["gross"] = 150_000 * y
    t["net"] = t.gross - t.cost
    t["net_slip"] = t.net - 2 * 0.0003 * 150_000
    t["month"] = pd.to_datetime(t.day).dt.to_period("M")
    return t


def summ(t, label):
    m = t.groupby("month").net_slip.sum(); mm = t.groupby("month").net.sum()
    dd = t.groupby("day").net_slip.sum()
    print(f"{label}: trades {len(t)}, win {100*(t.net>0).mean():.0f}%, gross/trade {t.gross.mean():.0f}, cost {t.cost.mean():.0f}, net/trade {t.net.mean():.0f}, net after slippage/trade {t.net_slip.mean():.0f} | "
          f"NET {t.net.sum():,.0f}, after slippage {t.net_slip.sum():,.0f} | months+ (net) {int((mm>0).sum())}/{len(mm)}, (slip) {int((m>0).sum())}/{len(m)} | days+ {100*(dd>0).mean():.0f}%", flush=True)
    return m


if __name__ == "__main__":
    init("gbm_sim")
    f = pd.read_pickle(D / "_bars_nifty50.pkl"); g = pd.read_pickle(D / "_bars_next50.pkl")
    out = {}
    for name, drop in (("FULL model", ()), ("NO-MACD model (6 MACD inputs removed)", MACD_FEATS)):
        pf, pg = fit_predict(f, g, drop)
        ic_f = pd.concat([pf, f.y_close], axis=1).dropna().corr(method="spearman").iloc[0, 1]
        ic_g = pd.concat([pg, g.y_close], axis=1).dropna().corr(method="spearman").iloc[0, 1]
        print(f"\n== {name}: rank-IC NIFTY50 OOS {ic_f:.4f} | NEXT50 {ic_g:.4f}", flush=True)
        for frac in (0.01, 0.02):
            tf = simulate(f, pf, frac); tg = simulate(g, pg, frac)
            summ(tf, f"  top {frac*100:.0f}% NIFTY50 2025-01..");  summ(tg, f"  top {frac*100:.0f}% NEXT50  2025-01..")
            out[(name, frac)] = (tf, tg)
    pd.to_pickle(out, D / "_gbm_sim.pkl")
