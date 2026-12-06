"""Build the Excel workbooks + the side-by-side summary for the strategies discussed (research only)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from _bootstrap import init
import research_lab as L
import report_lab as R

init("make_reports")
OUT = L.ROOT / "logs_excel"
STRATS = {
    "sys3_picks_INTRADAY": ("Sys3 entry + native 15m exit, intraday, picks: combo_vr top3 (chosen from the DEV window only)",
                            dict(mode="intra", sel=("combo_vr", 3))),
    "sys3_picks_DELIVERY": ("Sys3 entry + native 15m exit, delivery, picks: vol top3 (chosen from the DEV window only)",
                            dict(mode="deliv", sel=("vol", 3))),
    "best_found_INTRADAY": ("Closest intraday config found (vol top10 + VWAP + 1h trend, 09:30-13:30 entries, 3.5 ATR trail) - does NOT pass",
                            dict(mode="intra", sel=("vol", 10), vwap=True, hbull=True, tmin=570, tmax=810, trail_atr=3.5, exit="none")),
    "best_found_DELIVERY": ("Only config passing the pre-set rule: volume top10, gap/RSI gates, MACD cross entry, 20-day time exit (MACD adds nothing - see controls)",
                            dict(mode="deliv", sel=("volume", 10), gap=(-0.01, 0.01), rsid=(30, 60), tmin=570, tmax=870, exit="none", minhold=1, max_days=20, atr="15m")),
}
summ = []
for key, (title, cfg) in STRATS.items():
    path = OUT / f"research_{key}_2026-11-28.xlsx"
    R.build(cfg, path, title)
    x = pd.ExcelFile(path)
    ov = x.parse("Summary", header=2)
    tr = x.parse("Trades"); dy = x.parse("Daywise", header=2); wk = x.parse("Weekwise"); mo = x.parse("Monthwise")
    tot = ov.loc[ov["window"] == "ALL", "NET"].iloc[0]
    chk = dict(trades=round(tr["net"].sum()), day=round(dy["net"].sum()), week=round(wk["net"].sum()), month=round(mo["net"].sum()), summary=tot)
    ok = max(abs(v - tot) for v in chk.values()) < 2
    extra = ""
    if cfg["mode"] == "intra":
        et = pd.to_datetime(tr["entry time"]); xt = pd.to_datetime(tr["exit time"])
        same = bool((et.dt.date == xt.dt.date).all()); late = bool((xt.dt.strftime("%H:%M") <= "15:15").all())
        extra = f" intraday same-date={same} exits<=15:15={late}"
        ok = ok and same and late
    print(key, "RECONCILES" if ok else "MISMATCH", chk, extra, flush=True)
    for w in ("DEV", "VAL", "HOLD", "ALL"):
        r = ov[ov["window"] == w]
        if len(r):
            r = r.iloc[0]
            summ.append({"strategy": key, "description": title, "window": w, "trades": r["trades"], "win %": r["win %"], "avg gross/trade": r["avg gross / trade"], "avg cost/trade": r["avg cost / trade"],
                         "avg net/trade": r["avg net / trade"], "NET": r["NET"], "NET after 0.03%/fill slippage": r["NET after 0.03%/fill slippage"], "months +": r["months +"]})
pd.DataFrame(summ).to_pickle(OUT / "_summary_rows.pkl")
