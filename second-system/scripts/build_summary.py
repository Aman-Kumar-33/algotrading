"""Side-by-side summary workbook for intraday vs delivery (research only)."""
import json, pickle
import numpy as np, pandas as pd
from _bootstrap import init
import research_lab as L
import report_lab as R

init("build_summary")
OUT = L.ROOT / "logs_excel"
S = r"C:/Users/AKD/AppData/Local/Temp/claude/D--Business-algo-trading-v17-anthropic/8a28ba9f-580d-42e2-b281-0002967a5da5/scratchpad/"

summ = pd.read_pickle(OUT / "_summary_rows.pkl")

# registry views
recs = [json.loads(l) for l in open(L.REGISTRY, encoding="utf-8")]
def reg_rows(tag):
    rows = []
    for r in recs:
        if r["tag"] == tag:
            m = r["m"]
            rows.append({"config": json.dumps(r["cfg"], default=str), **{f"{w} {q}": m.get(w, {}).get(q) for w in ("DEV", "VAL", "HOLD") for q in ("n", "per", "net_slip")}})
    return pd.DataFrame(rows)
next50 = reg_rows("E_next50")
controls = pd.concat([reg_rows("C_controls"), reg_rows("D_robust")], ignore_index=True)

# walk-forward selection
months = pd.period_range("2023-10", "2026-11", freq="M")
wf = []
for mode in ("intra", "deliv"):
    res = pickle.load(open(S + f"wf_{mode}.pkl", "rb"))
    nx = np.array([r[1]["n_x"] for r in res], float); gx = np.array([r[1]["net_x"] for r in res])
    ne = np.array([r[1]["n_e"] for r in res], float); ge = np.array([r[1]["net_e"] for r in res])
    for q0 in range(12, 38, 3):
        q1 = min(q0 + 3, 38)
        trN = nx[:, q0 - 12:q0].sum(1); trG = gx[:, q0 - 12:q0].sum(1)
        per = np.where(trN >= 100, trG / np.maximum(trN, 1), -1e9)
        b = int(np.argmax(per)); t5 = np.argsort(-per)[:5]
        oN = ne[:, q0:q1].sum(1); oG = ge[:, q0:q1].sum(1)
        wf.append({"mode": mode, "quarter": f"{months[q0]}..{months[q1-1]}", "configs to choose from": len(res), "best config's trailing-12m net/trade": round(per[b]),
                   "its OOS trades": int(oN[b]), "its OOS NET (after 0.03%/fill)": round(oG[b]), "top-5 configs OOS NET": round(oG[t5].sum()),
                   "median config OOS net/trade": round(float(np.nanmedian(np.where(oN >= 20, oG / np.maximum(oN, 1), np.nan))))})
wf = pd.DataFrame(wf)
exact = pd.read_csv(OUT / "research_sys3_exact_rulepicks.csv")
meta = pd.read_csv(OUT / "research_meta_wf.csv")
swing = pd.concat([pd.read_csv(OUT / "research_swing_r1.csv"), pd.read_csv(OUT / "research_swing_r2.csv")], ignore_index=True)
n_reg = sum(1 for _ in recs)
pool = pd.read_pickle(OUT / "_gbm_pool.pkl")
gp = []
for (mt, frac), t in pool.items():
    for lab_, (a, b) in (("TUNE 2025", ("2025-01-01", "2025-12-31")), ("TEST 2026 (untouched)", ("2026-01-01", "2026-12-31"))):
        x = t[(pd.to_datetime(t.day) >= a) & (pd.to_datetime(t.day) <= b)]
        gp.append({"training window (months)": mt, "top fraction": f"{frac*100:.0f}%", "period": lab_, "trades": len(x), "gross/trade": round(x.gross.mean()), "cost/trade": round(x.cost.mean()),
                   "net/trade": round(x.net.mean()), "net/trade after slippage": round(x.net_slip.mean()), "NET": round(x.net.sum()), "months +": f"{int((x.groupby('month').net.sum() > 0).sum())}/{x.month.nunique()}"})
gp = pd.DataFrame(gp)
dg = pd.read_pickle(OUT / "_daily_grid.pkl")
dg = dg[["cfg", "DESIGN_n", "DESIGN_ann_ret_on_deployed_pct", "DESIGN_ctl", "VALIDATE_n", "VALIDATE_ann_ret_on_deployed_pct", "VALIDATE_ctl", "VALIDATE_years_pos", "FINAL_n", "FINAL_ann_ret_on_deployed_pct", "FINAL_ctl", "FINAL_years_pos", "SEEN_ann_ret_on_deployed_pct", "SEEN_ctl", "r3"]].copy()
dg["VALIDATE_excess"] = dg.VALIDATE_ann_ret_on_deployed_pct - dg.VALIDATE_ctl
dg["FINAL_excess"] = dg.FINAL_ann_ret_on_deployed_pct - dg.FINAL_ctl
dg = dg.sort_values("VALIDATE_excess", ascending=False)

notes = pd.DataFrame({"finding": [
    f"Backtests recorded in the registry (logs_excel/research_registry.jsonl): {n_reg:,}.",
    "Windows (by ENTRY date): DEV 2023-10-03..2025-06-30 (search), VAL 2025-07-01..2025-12-31 (screen), HOLD 2026-01-01..2026-11-27. Trade size Rs 1.5 lakh. Intraday = square-off 15:15 with intraday charges; delivery = carried, delivery charges.",
    "Pass rule fixed in advance: net positive after 0.03%/fill slippage in DEV, VAL and HOLD, >=100 trades in each, >=60% of months positive.",
    "Stocks for day D are ranked from data up to the close of D-1 only (rule-based picks; hand-picking 750 days is not feasible and the earlier hand-picks showed no skill).",
    "The 1m/3m/5m/10m forced exit exists only for Oct-Nov 2026 data: the 3-year sheets use Sys3's entry with the native 15m exit; 'Exact Sys3' reproduces the real Sys3 on Oct 12-Nov 27.",
    "Rounds 3-4 (after the user asked to continue): bar-level model won its tuning year and lost its untouched test year; 432 daily-bar configs on 1996-2026 data all fail the pre-registered pass rule (the two VALIDATE survivors lose to their controls in FINAL). Daily universe is survivor-biased.",
    "RESULT: no MACD-based strategy passed out of sample. Picking the best config on the trailing 12 months lost money in the next quarter in both modes (see Walk-forward sheet).",
    "The one record that passes the rule is a 20-day-hold delivery config; its no-MACD controls do as well in DEV/VAL, a MACD exit makes it lose, and on 50 other stocks its validation window turns negative.",
    "Slippage 0.03%/fill (0.06% round trip) is applied in the 'after slippage' columns; the first round used 0.05%.",
    "Nothing was deployed or committed."]})

path = OUT / "research_SUMMARY_intraday_vs_delivery_2026-11-28.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    R.sheet(xw, "Read me", notes)
    R.sheet(xw, "Overall summary", summ.drop(columns=["description"]).rename(columns={"strategy": "strategy (see Descriptions)"}))
    R.sheet(xw, "Descriptions", summ[["strategy", "description"]].drop_duplicates())
    R.sheet(xw, "Exact Sys3 Oct12-Nov27", exact, "Real Sys3 (native 15m entry + 1m/3m/5m/10m instant forced exit, delivery costs), Rs 1.5 lakh a trade, entries limited to rule-based daily picks.")
    R.sheet(xw, "Walk-forward selection", wf, "Each quarter: pick the config with the best trailing-12-month net per trade, trade it next quarter. All figures out of sample.")
    R.sheet(xw, "Model filter (meta)", meta, "Gradient-boosting filter on 32 indicators at each MACD cross, retrained monthly on closed trades; out-of-sample Oct 2024-Nov 2026.")
    R.sheet(xw, "Other 50 stocks", next50, "Same configs on NIFTY Next 50 (never used in the search), Oct 2023-Sep 2026.")
    R.sheet(xw, "Matched controls", controls, "Controls and neighbour variants of the delivery config (clock entry = no MACD).")
    R.sheet(xw, "Round3 bar-level model", gp, "Gradient-boosting model on every 15m bar (34 indicators), pooled NIFTY 100, retrained quarterly; fixed in advance: tune on 2025, test once on 2026. Positive in 2025, negative in 2026 in all four variants. Removing every MACD input did not hurt.")
    R.sheet(xw, "Round4 daily 1996-2026", dg, "432 pre-registered daily-bar delivery configs (daily/weekly MACD x gates x selectors x exits), each against a matched no-MACD control. Columns are annualised % return on deployed capital after costs+slippage (see research_daily_PROTOCOL). Sorted by VALIDATE excess over control; the survivors fail FINAL.")
    R.sheet(xw, "Earlier 3-yr rule tests", swing, "Plain MACD rules (15m, never-sell-same-day, 1h, daily, forced intraday) on all 50 stocks.")
print(path)
