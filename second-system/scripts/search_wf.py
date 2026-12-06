"""Re-run random configs storing MONTHLY results, so a walk-forward 'pick the best config on the trailing 12 months, trade it next quarter' can be scored (research only)."""
from __future__ import annotations
import argparse, json, random, time, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from _bootstrap import init
import search_lab as SL

NM = 38      # Oct 2023 .. Nov 2026


def _work(cfg):
    import research_lab as L
    df = L.run(SL.LAB, cfg)
    if df.empty:
        return cfg, None
    me = ((pd.to_datetime(df["entry_day"]).dt.year - 2023) * 12 + pd.to_datetime(df["entry_day"]).dt.month - 10).to_numpy()
    mx = ((pd.to_datetime(df["exit_day"]).dt.year - 2023) * 12 + pd.to_datetime(df["exit_day"]).dt.month - 10).to_numpy()
    out = {}
    for nm, idx in (("e", me), ("x", mx)):
        ok = (idx >= 0) & (idx < NM)
        out[f"n_{nm}"] = np.bincount(idx[ok], minlength=NM)
        out[f"net_{nm}"] = np.bincount(idx[ok], weights=df["net_slip"].to_numpy()[ok], minlength=NM)
        out[f"g_{nm}"] = np.bincount(idx[ok], weights=df["gross"].to_numpy()[ok], minlength=NM)
    return cfg, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True); ap.add_argument("--n", type=int, default=3000); ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rng = random.Random(a.seed); cfgs = []; seen = set()
    while len(cfgs) < a.n:
        c = SL.draw(rng, a.mode); k = json.dumps(c, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k); cfgs.append(c)
    res = []; t0 = time.time()
    with Pool(a.workers, initializer=SL._init) as pool:
        for cfg, out in pool.imap_unordered(_work, cfgs, chunksize=4):
            if out is not None:
                res.append((cfg, out))
            if len(res) % 500 == 0:
                print(len(res), round(time.time() - t0), "s", flush=True)
    pickle.dump(res, open(a.out, "wb"))
    print("saved", len(res))

if __name__ == "__main__":
    main()
