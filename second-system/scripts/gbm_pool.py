"""Pooled (NIFTY 100) bar-level model, pre-registered protocol (research only).  Tune on 2025 only; test once on 2026-01..2026-09.
Variants fixed in advance: training window {12, 24} months x top fraction {1%, 2%}."""
import sys, numpy as np, pandas as pd
from _bootstrap import init
import research_lab as L, intraday_ml as M, gbm_sim as G
D = L.ROOT / "logs_excel"
init("gbm_pool")
f = pd.read_pickle(D / "_bars_nifty50.pkl"); g = pd.read_pickle(D / "_bars_next50.pkl")
g = g.copy(); g["stock"] = g["stock"] + 100
p = pd.concat([f, g], ignore_index=True)
p["bar"] = p["minute"].astype(np.int32)                     # same-day ordering key across the two grids
F = M.features(p)
res = {}
for mt in (12, 24):
    pred = M.walk(p, "y_close", months_train=mt)
    ic = pd.concat([pred, p.y_close], axis=1).dropna().corr(method="spearman").iloc[0, 1]
    print(f"\n== train window {mt} months: pooled rank-IC {ic:.4f}", flush=True)
    for frac in (0.01, 0.02):
        t = G.simulate(p, pred, frac, start="2025-01-01")
        for lab_, (a, b) in (("TUNE 2025", ("2025-01-01", "2025-12-31")), ("TEST 2026", ("2026-01-01", "2026-12-31"))):
            s = t[(pd.to_datetime(t.day) >= a) & (pd.to_datetime(t.day) <= b)]
            G.summ(s, f"  win{mt} top{frac*100:.0f}% {lab_}")
        res[(mt, frac)] = t
pd.to_pickle(res, D / "_gbm_pool.pkl")
