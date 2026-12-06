"""Random search over strategy configs (research only).  Ranking uses the DEV window ONLY; VAL/HOLD are computed and logged but not used to rank.

    python scripts/search_lab.py --mode intra --n 1500 --seed 1 --tag B1
"""
from __future__ import annotations
import argparse, json, random, time
from multiprocessing import Pool
import pandas as pd
from _bootstrap import init

LAB = None


def _init():
    global LAB
    init("search_lab")
    import research_lab as L
    LAB = L.Lab()


def _work(cfg):
    import research_lab as L
    t = time.time()
    df = L.run(LAB, cfg)
    return cfg, L.metrics(df), time.time() - t


SELS = ["none", "vol", "combo_vr", "rev3", "revclv", "rev1", "mom20", "combo_vm", "trend", "volume", "lowvol", "mom60", "rs20"]
KS = [3, 5, 8, 10, 15]


def draw(rng: random.Random, mode: str) -> dict:
    cfg = {"mode": mode}
    s = rng.choice(SELS)
    cfg["sel"] = (s, 0 if s == "none" else rng.choice(KS))
    gates = [
        ("rsi", lambda: rng.choice([(40, 70), (50, 70), (55, 80), (30, 55), (40, 60), (50, 65)])),
        ("mfi", lambda: rng.choice([40, 50, 60])),
        ("vwap", lambda: True),
        ("volr", lambda: rng.choice([1.0, 1.5, 2.0])),
        ("adx", lambda: rng.choice([15, 20, 25])),
        ("hbull", lambda: True),
        ("dbull", lambda: True),
        ("e50", lambda: rng.choice([0.0, -0.02])),
        ("mkt", lambda: rng.choice([20, 50])),
        ("hj", lambda: rng.choice([0.05, 0.1, 0.2])),
        ("gap", lambda: rng.choice([(-0.01, 0.01), (0.0, 0.02), (-0.02, 0.0)])),
        ("dayret", lambda: rng.choice([(-0.01, 0.01), (0.0, 0.015), (-0.015, 0.0)])),
        ("rsid", lambda: rng.choice([(30, 60), (40, 70), (50, 80)])),
    ]
    for g, f in gates:
        if rng.random() < 0.25:
            cfg[g] = f()
    if rng.random() < 0.6:
        cfg["tmin"] = rng.choice([570, 585, 615])
    if rng.random() < 0.6:
        cfg["tmax"] = rng.choice([720, 810, 870]) if mode == "intra" else rng.choice([720, 810, 870, 885])
    if rng.random() < 0.3:
        cfg["stop_atr"] = rng.choice([1.0, 1.5, 2.0, 3.0])
    if rng.random() < 0.4:
        cfg["trail_atr"] = rng.choice([1.5, 2.5, 3.5, 5.0])
    if rng.random() < 0.3:
        cfg["tgt_atr"] = rng.choice([1.5, 2.5, 4.0, 6.0])
    if rng.random() < 0.3:
        cfg["max_bars"] = rng.choice([4, 8, 12, 25])
    if mode == "deliv":
        cfg["exit"] = rng.choice(["macd", "macd", "hourly", "none"])
        if rng.random() < 0.5:
            cfg["minhold"] = 1
        if rng.random() < 0.4:
            cfg["max_days"] = rng.choice([2, 3, 5, 10, 20])
        cfg["atr"] = rng.choice(["15m", "d"])
        if cfg["exit"] == "none" and not any(k in cfg for k in ("stop_atr", "trail_atr", "tgt_atr", "max_days", "max_bars")):
            cfg["max_days"] = rng.choice([3, 5, 10])
    else:
        cfg["exit"] = rng.choice(["macd", "macd", "none"])
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="B")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    cfgs, seen = [], set()
    while len(cfgs) < args.n:
        c = draw(rng, args.mode)
        k = json.dumps(c, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k); cfgs.append(c)
    import research_lab as L
    t0 = time.time(); done = 0
    with Pool(args.workers, initializer=_init) as pool:
        for cfg, m, secs in pool.imap_unordered(_work, cfgs, chunksize=4):
            L.log(cfg, m, args.tag, secs)
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(cfgs)} {time.time()-t0:.0f}s", flush=True)
    print("done", done, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
