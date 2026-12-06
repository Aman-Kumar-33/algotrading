import itertools, json, sys
import numpy as np, pandas as pd
import daily_lab as DL

D = DL.Daily()
sels = [("none", 0)] + [(n, k) for n in ("mom120", "rs60", "lowvol", "rev5") for k in (10, 20)]
exits = [dict(exit="macd"), dict(exit="none", time=20), dict(exit="none", trail=3.0), dict(exit="regime")]
rows = []
for entry, gate, sel, ex in itertools.product(("macd", "wmacd"), ("none", "trend", "regime", "both", "rsi", "vol"), sels, exits):
    cfg = dict(entry=entry, gate=gate, sel=sel, **ex)
    R = DL.run(D, cfg); Rc = DL.run(D, cfg, control=True)
    m, mc = DL.evaluate(D, R), DL.evaluate(D, Rc)
    r3 = DL.roll3(D, R)
    DL.log("DAILY_grid", cfg, {k: {a: b for a, b in v.items() if a != "yearly"} for k, v in m.items()})
    row = dict(cfg=json.dumps(cfg, default=str), r3=f"{r3[0]}/{r3[1]}", ctl_trades=len(Rc["trades"]))
    for p in ("DESIGN", "VALIDATE", "FINAL", "SEEN"):
        for q in ("n", "ann_ret_on_deployed_pct", "years_pos", "years", "net_slip"):
            row[f"{p}_{q}"] = m[p][q]
        row[f"{p}_ctl"] = mc[p]["ann_ret_on_deployed_pct"]
        row[f"{p}_yearly"] = m[p]["yearly"]
    rows.append(row)
T = pd.DataFrame(rows)
T.to_pickle(r"D:\Business\algo trading\v17 anthropic\second-system\logs_excel\_daily_grid.pkl")
print("configs run:", len(T))
pd.set_option("display.width", 320, "display.max_colwidth", 100, "display.max_rows", 100)
# ---- STAGE 1: DESIGN only
d = T[(T.DESIGN_n >= 150) & (T.DESIGN_years_pos / T.DESIGN_years >= 0.7)].copy()
d["DESIGN_excess"] = d.DESIGN_ann_ret_on_deployed_pct - d.DESIGN_ctl
s1 = d.sort_values("DESIGN_excess", ascending=False).head(15)
print("\nSTAGE 1 (DESIGN 1996-2011 only): configs with n>=150 and >=70% positive years:", len(d))
print(s1[["cfg", "DESIGN_n", "DESIGN_ann_ret_on_deployed_pct", "DESIGN_ctl", "DESIGN_excess", "DESIGN_years_pos"]].to_string(index=False))
# ---- STAGE 2: VALIDATE for those 15
s1 = s1.copy(); s1["VAL_excess"] = s1.VALIDATE_ann_ret_on_deployed_pct - s1.VALIDATE_ctl
print("\nSTAGE 2 (VALIDATE 2012-2019) for the 15 shortlisted")
print(s1[["cfg", "VALIDATE_n", "VALIDATE_ann_ret_on_deployed_pct", "VALIDATE_ctl", "VAL_excess", "VALIDATE_years_pos"]].to_string(index=False))
surv = s1[(s1.VALIDATE_n >= 150) & (s1.VALIDATE_years_pos / s1.VALIDATE_years >= 0.7) & (s1.VAL_excess > 0)]
print("\nsurvivors of stage 2:", len(surv))
# ---- STAGE 3: FINAL (single use) for survivors
if len(surv):
    surv = surv.copy(); surv["FIN_excess"] = surv.FINAL_ann_ret_on_deployed_pct - surv.FINAL_ctl
    print("\nSTAGE 3 (FINAL 2020-2022, single use)")
    print(surv[["cfg", "FINAL_n", "FINAL_ann_ret_on_deployed_pct", "FINAL_ctl", "FIN_excess", "FINAL_years_pos", "r3"]].to_string(index=False))
