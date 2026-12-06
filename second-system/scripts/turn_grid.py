"""Pre-registered grid for the early-entry / early-exit strategies (RESEARCH ONLY).  Protocol: logs_excel/research_turn_PROTOCOL_2026-11-29.md

    python scripts/turn_grid.py --tag TURN_grid --workers 6
"""
from __future__ import annotations
import argparse, itertools, json, time
from multiprocessing import Pool
from _bootstrap import init

LAB = None


def _init():
    global LAB
    init("turn_grid")
    import research_lab as L
    LAB = L.Lab()


def _work(cfg):
    import research_lab as L
    t = time.time()
    df = L.run(LAB, cfg)
    return cfg, L.metrics(df), time.time() - t


def grid():
    S1_E = [dict(entry="h_turn", ek=k) for k in (1, 2)] + [dict(entry="m_turn", ek=k) for k in (1, 2)] + [dict(entry="p_turn", ek=k, ew=12) for k in (2, 3)] + \
           [dict(entry="pred", em=m) for m in (2, 4)]
    S1_X = [dict(exit="h_peak", xk=k) for k in (1, 2)] + [dict(exit="m_peak", xk=k) for k in (1, 2)] + [dict(exit="p_peak", xk=k, xw=12) for k in (2, 3)] + [dict(exit="xdn")]
    S2_E = [dict(entry="s_low", ew=w, elo=lo, ek=k) for w in (50, 100) for lo in (0.1, 0.25) for k in (1, 2)]
    S2_X = [dict(exit="s_high", xw=w, xhi=h, xk=1) for w in (50, 100) for h in (0.8, 0.9)] + [dict(exit="xdn")]
    out = []
    for mode in ("intra", "deliv"):
        for fam, E, X in (("S1", S1_E, S1_X), ("S2", S2_E, S2_X)):
            for e, x, stop in itertools.product(E, X, (0.0, 2.5)):
                cfg = dict(mode=mode, fam=fam, **e, **x)
                if stop:
                    cfg["stop_atr"] = stop
                if mode == "deliv":
                    cfg["max_days"] = 10
                out.append(cfg)
    return out


def controls():
    """C1 = plain MACD cross entry, C2 = 10:15 clock entry; both with the SAME exit/stop/max_days as the strategy they match."""
    seen, out = set(), []
    for cfg in grid():
        base = {k: v for k, v in cfg.items() if k in ("mode", "exit", "xk", "xw", "xhi", "stop_atr", "max_days")}
        for name, ent in (("C1_cross", dict(entry="macd")), ("C2_clock", dict(entry="clock", clock=615))):
            c = dict(base, **ent, fam=name)
            k = json.dumps(c, sort_keys=True)
            if k not in seen:
                seen.add(k); out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="TURN_grid")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    cfgs = grid() + controls()
    if args.smoke:
        cfgs = cfgs[::max(1, len(cfgs) // args.smoke)][:args.smoke]
    print(len(cfgs), "configs", flush=True)
    import research_lab as L
    t0 = time.time(); done = 0
    with Pool(args.workers, initializer=_init) as pool:
        for cfg, m, secs in pool.imap_unordered(_work, cfgs, chunksize=2):
            L.log(cfg, m, args.tag if not args.smoke else "smoke", secs)
            done += 1
            if done % 25 == 0:
                print(f"  {done}/{len(cfgs)} {time.time()-t0:.0f}s", flush=True)
    print("done", done, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
