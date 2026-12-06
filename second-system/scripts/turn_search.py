"""DEV-ranked random refinement of the early-entry / early-exit MACD strategies (RESEARCH ONLY, one bounded pass).
Adds 'stretched' gates (depth, vdev, rsi, dayret), volume, stock selectors, stops/targets.  VAL/HOLD are logged but not used to rank.

    python scripts/turn_search.py --mode intra --n 1500 --seed 11 --tag TURN_ref
"""
from __future__ import annotations
import argparse, json, random, time
from multiprocessing import Pool
from _bootstrap import init

LAB = None


def _init():
    global LAB
    init("turn_search")
    import research_lab as L
    LAB = L.Lab()


def _work(cfg):
    import research_lab as L
    t = time.time()
    df = L.run(LAB, cfg)
    return cfg, L.metrics(df), time.time() - t


SELS = ["none", "none", "vol", "combo_vr", "rev3", "revclv", "rev1", "volume", "lowvol", "trend", "mom20"]
KS = [3, 5, 8, 10, 15]


def draw(rng: random.Random, mode: str) -> dict:
    cfg = {"mode": mode}
    fam = rng.choice(["S1", "S1", "S2"])
    cfg["fam"] = fam
    if fam == "S1":
        e = rng.choice(["h_turn", "m_turn", "p_turn", "pred"])
        cfg["entry"] = e
        if e in ("h_turn", "m_turn"):
            cfg["ek"] = rng.choice([1, 2, 3])
        elif e == "p_turn":
            cfg["ek"] = rng.choice([2, 3, 4]); cfg["ew"] = rng.choice([12, 26])
        else:
            cfg["em"] = rng.choice([2, 3, 4])
        x = rng.choice(["h_peak", "m_peak", "p_peak", "xdn", "xdn"])
    else:
        cfg.update(entry="s_low", ew=rng.choice([50, 100]), elo=rng.choice([0.05, 0.1, 0.25]), ek=rng.choice([1, 2]))
        x = rng.choice(["s_high", "xdn", "h_peak"])
    cfg["exit"] = x
    if x in ("h_peak", "m_peak"):
        cfg["xk"] = rng.choice([1, 2, 3])
    elif x == "p_peak":
        cfg["xk"] = rng.choice([2, 3, 4]); cfg["xw"] = rng.choice([12, 26])
    elif x == "s_high":
        cfg.update(xw=rng.choice([50, 100]), xhi=rng.choice([0.7, 0.8, 0.9]), xk=1)
    s = rng.choice(SELS)
    cfg["sel"] = (s, 0 if s == "none" else rng.choice(KS))
    if rng.random() < 0.7:
        cfg["depth"] = rng.choice([1.5, 2.5, 4.0, 6.0])
    if rng.random() < 0.4:
        cfg["vdev"] = rng.choice([0.003, 0.006, 0.01])
    if rng.random() < 0.4:
        cfg["rsi"] = rng.choice([(0, 30), (0, 35), (0, 40), (0, 50)])
    if rng.random() < 0.3:
        cfg["dayret"] = rng.choice([(-0.06, -0.01), (-0.04, -0.005), (-0.03, 0.0)])
    if rng.random() < 0.3:
        cfg["volr"] = rng.choice([1.0, 1.5, 2.0])
    if rng.random() < 0.3:
        cfg["mkt"] = rng.choice([20, 50])
    if rng.random() < 0.4:
        cfg["tmin"] = rng.choice([585, 615, 660])
    if rng.random() < 0.4:
        cfg["tmax"] = rng.choice([750, 810, 870])
    if rng.random() < 0.35:
        cfg["stop_atr"] = rng.choice([1.5, 2.5, 4.0])
    if rng.random() < 0.3:
        cfg["tgt_atr"] = rng.choice([1.5, 3.0, 5.0])
    if rng.random() < 0.25:
        cfg["trail_atr"] = rng.choice([2.0, 3.5])
    if mode == "intra":
        if rng.random() < 0.3:
            cfg["max_bars"] = rng.choice([4, 8, 16])
    else:
        cfg["max_days"] = rng.choice([3, 5, 10, 20])
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="TURN_ref")
    ap.add_argument("--workers", type=int, default=6)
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
            if done % 250 == 0:
                print(f"  {done}/{len(cfgs)} {time.time()-t0:.0f}s", flush=True)
    print("done", done, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
