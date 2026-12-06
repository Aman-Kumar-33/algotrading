"""Excel for the early-entry / early-exit strategies (RESEARCH ONLY): one summary workbook + one detailed workbook (day/week/month with trade times) per
strategy family and mode, for the config that came CLOSEST to passing (best worst-window net per trade among configs with >=100 trades in every window).

    python scripts/turn_reports.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import report_lab as R
from _bootstrap import init

OUT = R.L.ROOT / "logs_excel"
STAMP = "2026-11-29"
init("turn_reports")


def regdf(tags):
    rows = []
    for ln in open(R.L.REGISTRY, encoding="utf-8"):
        r = json.loads(ln)
        if r["tag"] not in tags:
            continue
        c, m = r["cfg"], r["m"]
        d = dict(tag=r["tag"], mode=c["mode"], fam=c.get("fam"), cfg=c, passed=r["passed"])
        for w in ("DEV", "VAL", "HOLD"):
            for q in ("n", "per", "gross", "net_slip", "mpos", "mn"):
                d[f"{w}_{q}"] = m.get(w, {}).get(q, 0)
        rows.append(d)
    return pd.DataFrame(rows)


def fix(cfg):
    cfg = dict(cfg)
    for k in ("sel", "rsi", "gap", "dayret", "rsid"):
        if k in cfg and isinstance(cfg[k], list):
            cfg[k] = tuple(cfg[k])
    return cfg


def main():
    D = regdf({"TURN_grid", "TURN_ref"})
    S = D[D.fam.isin(["S1", "S2"])].copy()
    S["worst"] = S[["DEV_per", "VAL_per", "HOLD_per"]].min(axis=1)
    big = S[(S.DEV_n >= 100) & (S.VAL_n >= 100) & (S.HOLD_n >= 100)]
    best = {}
    for mode in ("intra", "deliv"):
        for fam in ("S1", "S2"):
            b = big[(big["mode"] == mode) & (big.fam == fam)].sort_values("worst", ascending=False)
            if len(b):
                best[(mode, fam)] = b.iloc[0]
    # ---- summary workbook
    flat = lambda df: df.assign(config=df.cfg.map(lambda c: json.dumps(c, default=str))).drop(columns=["cfg"])
    grid = flat(D[D.tag == "TURN_grid"]).sort_values(["mode", "fam", "worst" if "worst" in D else "DEV_per"], ascending=[True, True, False])
    ref = flat(big[big.tag == "TURN_ref"]).sort_values("worst", ascending=False)
    lag = pd.read_pickle(OUT / "_turn_lag_rows.pkl")
    lag_tab = pd.DataFrame([{"measure": k, "n": int(lag[k].notna().sum()), "mean %": round(lag[k].mean() * 100, 3), "median %": round(lag[k].median() * 100, 3),
                             "share above intraday cost (0.127%)": round(100 * (lag[k] > 0.00127).mean(), 1), "share above delivery cost (0.33%)": round(100 * (lag[k] > 0.0033).mean(), 1)}
                            for k in ("r_oracle", "r_hist_in_oracle_out", "r_hist_in_hist_out", "r_cross_in_hist_out", "r_hist_in_cross_out", "r_mac_in_cross_out", "r_cross")])
    lag_tab["what it is"] = ["UNREACHABLE: buy the exact low, sell the exact high (hindsight)", "UNREACHABLE: buy at histogram trough, sell at the exact high",
                             "HINDSIGHT-PICKED trough and peak (argmin/argmax over the whole phase) - not tradable", "plain cross entry, hindsight histogram-peak exit - not tradable",
                             "hindsight trough entry, cross exit - not tradable", "hindsight MACD-line trough entry, cross exit - not tradable", "the plain MACD cross rule (tradable) - for reference"]
    lagq = pd.DataFrame({"turning point": ["price low", "histogram low", "MACD-line low", "price high", "histogram high", "MACD-line high"],
                         "bars before the cross (median)": [lag.lag_p.median(), lag.lag_h.median(), lag.lag_m.median(), lag.lag_pp.median(), lag.lag_hp.median(), lag.lag_mp.median()],
                         "10th-90th pct": [f"{lag[c].quantile(.1):.0f}-{lag[c].quantile(.9):.0f}" for c in ("lag_p", "lag_h", "lag_m", "lag_pp", "lag_hp", "lag_mp")]})
    daily = pd.read_pickle(OUT / "_turn_daily_summary.pkl") if (OUT / "_turn_daily_summary.pkl").exists() else pd.DataFrame()
    notes = pd.DataFrame({"finding": [
        "Idea tested: strategy 1 = buy BEFORE the MACD buy signal (at the low) and sell BEFORE the sell signal (at the high); strategy 2 = use the signal line's low/high between signals. Long-only; intraday = flat at 15:15, delivery = carried.",
        "The exact low/high is known only afterwards. Bought at the exact low and sold at the exact high, a trade would make +1.7% on average (UNREACHABLE; see Hindsight sheet). The tradable versions confirm a turn using past bars only and fill at the next open.",
        "Strategy 2 as worded (signal-line turn) is IDENTICAL to the MACD bull cross for a 9-EMA signal line (34,586 of 34,586 turn-up bars are cross bars) - so it was tested as: signal line at the low end of its recent range + MACD line turning up.",
        "Lookahead check: all signals recomputed from candles cut at the decision bar: 12,000 decisions, 0 differences.",
        f"Registered grid: 384 configs (+88 matched controls): 0 pass; 0 configs positive in all three windows. Refinement (3,000 DEV-ranked random configs with stretched/oversold gates, volume, selectors, stops): 0 pass. Of the 22 configs that were positive in all three windows every one had 1-46 trades in DEV (lottery); among configs with >=100 trades in every window the rank correlation DEV->VAL is ~0.",
        "30 years of daily bars (delivery, 192 configs, survivor-biased NIFTY 50): every config is positive because the stocks rose, but 0 of 192 beat both no-MACD controls in all three periods.",
        "Reading: a stock bought at a confirmed turn is about as likely to keep falling as to rise; the gross edge per trade is ~0 intraday (Rs -18..+8) and the cost is Rs 100 (intraday) / Rs 400 (delivery). Earlier entry buys more trades, not better ones.",
        "The per-strategy workbooks show the config CLOSEST to passing; it still loses after costs in at least one window. Nothing was deployed or committed."]})
    path = OUT / f"research_turn_SUMMARY_{STAMP}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        R.sheet(xw, "Read me", notes)
        R.sheet(xw, "Hindsight ceiling (no trade)", lag_tab, "DEV only (2023-10..2025-06), every bear->bull segment of the 15m MACD. Troughs/peaks picked WITH hindsight and only for turns that did become a cross (selection on the outcome) - a ceiling, not a result.")
        R.sheet(xw, "Lag of turning points", lagq, "Bars between each turning point and the MACD cross (15-minute bars).")
        R.sheet(xw, "Registered grid", grid, "384 pre-registered configs + matched controls (C1_cross = plain MACD cross entry with the same exit; C2_clock = 10:15 entry with the same exit). Per-trade net in Rs after costs.")
        R.sheet(xw, "Refinement n>=100", ref, "Refinement-pass configs with >=100 trades in every window, best worst-window first. Windows: DEV 2023-10..2025-06, VAL 2025-07..12, HOLD 2026-01..11.")
        if len(daily):
            R.sheet(xw, "Daily 1996-2026", daily, "Annualised % return on deployed capital after costs+slippage: strategy vs the plain daily-MACD-cross control (c1) and the clock-entry control (c2). DES=1996-2011, VAL=2012-2019, FIN=2020-2022, SEE=2023-26.")
        R.sheet(xw, "Backtest registry", pd.DataFrame([{"tag": r.tag, "mode": r["mode"], "config": json.dumps(r.cfg, default=str), "passed": r.passed, **{k: r[k] for k in r.index if k.startswith(("DEV_", "VAL_", "HOLD_"))}} for _, r in D.iterrows()]), "Every backtest of this round.")
    print(path)
    for (mode, fam), r in best.items():
        cfg = fix(r.cfg)
        name = f"research_turn_{'STRATEGY1_early_entry_exit' if fam == 'S1' else 'STRATEGY2_signal_line_level'}_{'INTRADAY' if mode == 'intra' else 'DELIVERY'}_{STAMP}.xlsx"
        print(R.build(cfg, OUT / name, f"{'Strategy 1 (early entry/exit)' if fam == 'S1' else 'Strategy 2 (signal-line level)'} - closest-to-passing config"), r.worst)


if __name__ == "__main__":
    main()
