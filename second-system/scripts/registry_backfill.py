"""Append the backtests that were not written by L.evaluate (walk-forward batches, model runs, earlier rule tests) to the registry (research only)."""
import json, pickle, time
import numpy as np, pandas as pd
import research_lab as L

S = r"C:/Users/AKD/AppData/Local/Temp/claude/D--Business-algo-trading-v17-anthropic/8a28ba9f-580d-42e2-b281-0002967a5da5/scratchpad/"
RNG = {"DEV": (0, 21), "VAL": (21, 27), "HOLD": (27, 38)}      # month index 0 = Oct 2023
n_added = 0
with open(L.REGISTRY, "a", encoding="utf-8") as fh:
    def put(tag, cfg, m, passed=False):
        global n_added
        fh.write(json.dumps(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), tag=tag, cfg=cfg, m=m, passed=passed, secs=0, note="backfilled (monthly aggregates)"), default=str) + "\n")
        n_added += 1
    for mode in ("intra", "deliv"):
        for cfg, o in pickle.load(open(S + f"wf_{mode}.pkl", "rb")):
            m = {}
            for w, (a, b) in RNG.items():
                n = int(o["n_e"][a:b].sum()); ns = float(o["net_e"][a:b].sum()); g = float(o["g_e"][a:b].sum())
                mon = o["net_e"][a:b]; has = o["n_e"][a:b] > 0
                m[w] = dict(n=n, net=None, net_slip=round(ns), per=None, gross=round(g / n, 1) if n else 0, cost=None, wins=None, mpos=int(((mon > 0) & has).sum()), mn=int(has.sum()), t=None)
            put(f"WF_{mode}", cfg, m, L.passes(m))
    for f, tag in (("research_swing_r1.csv", "SWING_R1"), ("research_swing_r2.csv", "SWING_R2"), ("research_meta_wf.csv", "META_WF"), ("research_sys3_exact_rulepicks.csv", "SYS3_EXACT")):
        p = L.ROOT / "logs_excel" / f
        if p.exists():
            for r in pd.read_csv(p).to_dict("records"):
                put(tag, {"mode": "n/a", "result_row": r}, {})
print("appended", n_added)
