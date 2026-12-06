"""Daily-bar (1996-2026) test of the early-entry / early-exit MACD strategies, delivery only (RESEARCH ONLY).
Same entry/exit families as turn_grid.py applied to daily closes; each config has two matched controls (plain daily-MACD cross entry, clock entry) with the SAME exit.
Periods: DESIGN 1996-2011, VALIDATE 2012-2019, FINAL 2020-2022 (SEEN 2023-26 reported only).  Survivor-biased universe (today's NIFTY 50) - see the daily protocol.

    python scripts/daily_turn.py
"""
from __future__ import annotations
import itertools, json, time
import numpy as np
import pandas as pd
import daily_lab as DL


def grid():
    S1_E = [dict(entry="h_turn", ek=k) for k in (1, 2)] + [dict(entry="m_turn", ek=k) for k in (1, 2)] + [dict(entry="p_turn", ek=k, ew=12) for k in (2, 3)] + \
           [dict(entry="pred", em=m) for m in (2, 4)]
    S1_X = [dict(exit="h_peak", xk=k) for k in (1, 2)] + [dict(exit="m_peak", xk=k) for k in (1, 2)] + [dict(exit="p_peak", xk=k, xw=12) for k in (2, 3)] + [dict(exit="xdn")]
    S2_E = [dict(entry="s_low", ew=w, elo=lo, ek=k) for w in (50, 100) for lo in (0.1, 0.25) for k in (1, 2)]
    S2_X = [dict(exit="s_high", xw=w, xhi=h, xk=1) for w in (50, 100) for h in (0.8, 0.9)] + [dict(exit="xdn")]
    out = []
    for fam, E, X in (("S1", S1_E, S1_X), ("S2", S2_E, S2_X)):
        for e, x, tm in itertools.product(E, X, (0, 30)):
            cfg = dict(fam=fam, **e, **x)
            if tm:
                cfg["time"] = tm
            out.append(cfg)
    return out


def ctrl(cfg, kind):
    c = {k: v for k, v in cfg.items() if k in ("exit", "xk", "xw", "xhi", "time")}
    return dict(c, fam=kind, entry="macd" if kind == "C1_cross" else "clock")


def main():
    D = DL.Daily()
    print(D.n, "days", len(D.syms), "stocks", flush=True)
    t0 = time.time()
    cache = {}
    def ev(cfg, control):
        k = json.dumps((cfg, control), sort_keys=True)
        if k not in cache:
            R = DL.run(D, cfg, control=control)
            cache[k] = (DL.evaluate(D, R), DL.roll3(D, R))
        return cache[k]
    rows = []
    cfgs = grid()
    for i, cfg in enumerate(cfgs):
        m, r3 = ev(cfg, False)
        c1, _ = ev(ctrl(cfg, "C1_cross") | {"entry": "macd"}, False)           # plain daily-MACD cross entry, same exit
        c2, _ = ev(cfg, True)                                                     # clock entry (control=True), same exit
        row = dict(cfg=cfg, m=m, r3=r3, c1=c1, c2=c2)
        rows.append(row)
        DL.log("TURN_daily", cfg, m, False)
        if i % 20 == 0:
            print(f"  {i}/{len(cfgs)} {time.time()-t0:.0f}s", flush=True)
    pd.to_pickle(rows, "turn_daily_rows.pkl")
    # report
    def g(m, p, q):
        return m.get(p, {}).get(q, 0)
    ok = []
    for r in rows:
        m = r["m"]
        passes = all(g(m, p, "net_slip") > 0 and g(m, p, "n") >= 100 for p in ("DESIGN", "VALIDATE", "FINAL"))
        if passes:
            ok.append(r)
    print(f"\n{len(rows)} configs; positive net (after 0.05%/fill slippage) in DESIGN+VALIDATE+FINAL with >=100 trades each: {len(ok)}")
    for r in ok:
        print(r["cfg"], {p: (g(r['m'], p, 'n'), g(r['m'], p, 'ann_ret_on_deployed_pct'), g(r['c1'], p, 'ann_ret_on_deployed_pct'), g(r['c2'], p, 'ann_ret_on_deployed_pct')) for p in ('DESIGN', 'VALIDATE', 'FINAL')})
    df = pd.DataFrame([dict(fam=r["cfg"]["fam"], entry=r["cfg"]["entry"], exit=r["cfg"]["exit"], time=r["cfg"].get("time", 0),
                            **{f"{p[:3]}_ann": g(r["m"], p, "ann_ret_on_deployed_pct") for p in ("DESIGN", "VALIDATE", "FINAL", "SEEN")},
                            **{f"{p[:3]}_n": g(r["m"], p, "n") for p in ("DESIGN", "VALIDATE", "FINAL")},
                            **{f"c1_{p[:3]}": g(r["c1"], p, "ann_ret_on_deployed_pct") for p in ("DESIGN", "VALIDATE", "FINAL")},
                            **{f"c2_{p[:3]}": g(r["c2"], p, "ann_ret_on_deployed_pct") for p in ("DESIGN", "VALIDATE", "FINAL")}) for r in rows])
    df.to_pickle("turn_daily_summary.pkl")
    print(df[["DES_ann", "VAL_ann", "FIN_ann", "c1_DES", "c1_VAL", "c1_FIN", "c2_DES", "c2_VAL", "c2_FIN"]].describe().round(1).to_string())
    print("configs beating BOTH controls in all three periods and positive in all three:",
          int(((df.DES_ann > 0) & (df.VAL_ann > 0) & (df.FIN_ann > 0) & (df.DES_ann > df[["c1_DES", "c2_DES"]].max(axis=1)) & (df.VAL_ann > df[["c1_VAL", "c2_VAL"]].max(axis=1)) & (df.FIN_ann > df[["c1_FIN", "c2_FIN"]].max(axis=1))).sum()))
    print("configs positive in DESIGN:", int((df.DES_ann > 0).sum()), " in VALIDATE:", int((df.VAL_ann > 0).sum()), " in FINAL:", int((df.FIN_ann > 0).sum()))


if __name__ == "__main__":
    main()
