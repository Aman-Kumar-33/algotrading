"""EXACT Sys3 (native 15m entry + 1m/3m/5m/10m instant forced exit, delivery costs) with entries limited to a rule-based daily pick list, on the only window that has
1m/3m/5m/10m bars (Oct 12 - Nov 27 2026), at Rs 1.5 lakh a trade.  Picks for day D use data up to the close of D-1 only.  (research only)"""
from __future__ import annotations
import numpy as np, pandas as pd
from _bootstrap import init
import backtest_native_predicted_exit as bt
import backtest_sys3_instant as bs
import research_lab as L

settings, _ = init("sys3_exact_picks")
bt.INVEST = L.VALUE
lab = L.Lab()
uni = bt.load_universe(settings, "nifty50")
all_days = bt.session_days(uni)
days = [d for d in all_days if d >= pd.Timestamp("2026-10-12").date()]
window, regular = set(days), set(all_days)
stocks = {s: bs.prepare(s, regular) for s in uni}
stocks = {k: v for k, v in stocks.items() if v is not None}


def allowed(sel, k):
    if sel == "none":
        return None
    fr = lab.sel_frame(sel, k)
    out = {}
    for d in days:
        ts = pd.Timestamp(d)
        out[d] = set(fr.columns[fr.loc[ts].to_numpy()]) if ts in fr.index else set()
    return out


def run(var, al):
    rows = []
    for sym, S in stocks.items():
        if al is None:
            v = var
        else:
            ok = {d for d, ss in al.items() if sym in ss}
            v = bs.Variant(var.name, var.exit, filt=(lambda E, S_, ok=ok: E["sig_day"].isin(ok).to_numpy()))
        rows += bs.simulate(S, v, window)
    df = bs.finish(rows, {})
    return df[~df["open"]], df[df["open"]]


res = []
for sel, k in [("none", 0), ("vol", 3), ("combo_vr", 3), ("vol", 10)]:
    al = allowed(sel, k)
    for nm, var in [("Sys3 instant exit", bs.Variant("C", "instant")), ("native 15m exit only", bs.Variant("A", "native"))]:
        cl, op = run(var, al)
        res.append(dict(selector=f"{sel} top{k}" if k else "all 50", system=nm, trades=len(cl), win_pct=round(100 * (cl.net > 0).mean(), 1), gross_per_trade=round(cl.gross.mean(), 1),
                        cost_per_trade=round(cl.costs.mean(), 1), net_per_trade=round(cl.net.mean(), 1), NET=round(cl.net.sum()), NET_slip03=round((cl.net - 2 * 0.0003 * cl.qty * cl.entry_px).sum()),
                        open_positions=len(op), open_mark_net=round(op.net.sum()) if len(op) else 0))
        print(res[-1], flush=True)
out = pd.DataFrame(res)
out.to_csv(L.ROOT / "logs_excel" / "research_sys3_exact_rulepicks.csv", index=False)
print(out.to_string(index=False))
