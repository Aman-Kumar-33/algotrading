"""Shared data layer for the strategy-comparison report + workbook: one schema for S1..S5 trades, period tags, k picked on the validation window."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
IST = "Asia/Kolkata"
SC = pd.read_csv(REP / "strategy_compare_summary_2026-12-06.csv")
KS = [round(x, 3) for x in np.arange(0.05, 0.1001, 0.005)]
PERIODS = {"Oct-Nov": ("primary",), "Apr-Sep": ("untouched", "validation")}      # S5's test A = Apr 20 - Sep 30 = untouched + validation windows of S1-S4
PERIOD_LABEL = {"Oct-Nov": "Oct 1 - Nov 27 (out of sample, 38 sessions)", "May-Sep": "May 18 - Sep 30 (validation, 95 sessions)", "Apr-May": "Apr 20 - May 15 (19 sessions)",
                "Apr-Sep": "Apr 20 - Sep 30 (114 sessions)"}
WIN_OF = {"primary": "Oct-Nov", "validation": "May-Sep", "untouched": "Apr-May"}

# ---- k picked on the VALIDATION window only (highest net per trade), never on Oct-Nov
def pick_k(prefix):
    v = SC[(SC.window == "validation") & SC.entry.str.startswith(prefix)]
    v = v[v.entry.str.contains(" k")]
    r = v.sort_values("net/trade", ascending=False).iloc[0]
    return float(r.entry.split(" k")[1])


K_S1, K_S2T, K_S4 = pick_k("S1 "), pick_k("S2t "), pick_k("S4 ")
STRATS = [  # key, label, short description
    ("S1", f"S1  bar-close cross + tolerance (k={K_S1:.3f})", "15m MACD cross at the bar close, gap > max(0.02, k x ATR); Sys3 predicted exit"),
    ("S2", "S2  unfinished-candle entry", "forming 15m candle read at the 5m closes, 0.02 floor only; Sys3 predicted exit"),
    ("S3", "S3  predicted entry (mirror of exit)", "1m+3m+5m+10m all bullish while the 15m has not crossed yet; Sys3 predicted exit"),
    ("S4", f"S4  predicted entry + tolerance (k={K_S4:.3f})", "S3 + every fast timeframe gap > max(0.02, k x its ATR); Sys3 predicted exit"),
    ("S5", "S5  per-stock chart pattern (strict)", "each stock trades only the pattern that passed the pre-set consistency rule on 2023-26 data; pattern stop/target"),
]
EXTRA = [("S2t", f"S2 + tolerance (k={K_S2T:.3f})", "Round-12 strategy: unfinished candle + ATR tolerance"),
         ("S3f", "S3 without the 15m condition", "all four fast timeframes bullish, any 15m state"),
         ("S5b", "S5b  best pattern per stock (forced)", "every stock trades its highest-t pattern whatever its sign"),
         ("REF", "Baseline (native 15m cross + native exit)", "plain 15m bar-close cross, native 15m exit; the reference the fleet started from")]
NAME = {"S1": f"S1 bar-close k{K_S1:.3f}", "S2": "S2 early", "S3": "S3 predicted", "S4": f"S4 predicted k{K_S4:.3f}", "S2t": f"S2t early k{K_S2T:.3f}",
        "S3f": "S3f predicted (no 15m cond)", "REF": "REF baseline"}
LABEL = {k: l for k, l, _ in STRATS + EXTRA}
SHORT = {"S1": "S1 bar-close+tol", "S2": "S2 unfinished candle", "S3": "S3 predicted entry", "S4": "S4 predicted+tol", "S5": "S5 patterns (strict)", "S2t": "S2+tol", "S3f": "S3 no-15m",
         "S5b": "S5b patterns (forced)", "REF": "Baseline"}
COL = {"S1": "#0072B2", "S2": "#E69F00", "S3": "#009E73", "S4": "#CC79A7", "S5": "#D55E00", "S2t": "#56B4E9", "S3f": "#999999", "S5b": "#8c564b", "REF": "#444444"}

COLS = ["sym", "tf", "tx", "entry", "exit", "qty", "gross", "charges", "slip", "net_chg", "net", "eday", "xday", "nights", "open", "why", "pattern", "period"]


def _from_s14(df: pd.DataFrame, period: str) -> pd.DataFrame:
    d = pd.DataFrame({"sym": df["sym"], "tf": pd.to_datetime(df["tf"], unit="s", utc=True).dt.tz_convert(IST), "tx": pd.to_datetime(df["tx"], unit="s", utc=True).dt.tz_convert(IST),
                      "entry": df["entry"], "exit": df["exit"], "qty": df["qty"], "gross": df["gross"], "charges": df["charges"], "slip": df["slip"], "net_chg": df["net_chg"],
                      "net": df["net"], "eday": df["eday"], "xday": df["xday"], "nights": df["nights"], "open": df["open"], "why": df["why"]})
    d["pattern"] = ""
    d["period"] = period
    return d[COLS]


def load():
    with open(REP / "_strategy_compare_trades.pkl", "rb") as f:
        raw = pickle.load(f)
    with open(REP / "_pattern_results.pkl", "rb") as f:
        pat = pickle.load(f)
    out = {}
    for key, nm in NAME.items():
        parts = []
        for w, per in WIN_OF.items():
            parts.append(_from_s14(raw[w]["trades"][nm], per))
        out[key] = pd.concat(parts, ignore_index=True)
    for key, tag in (("S5", "strict"), ("S5b", "forced")):
        T = pat[f"trades_{tag}"].copy()
        d = pd.DataFrame({"sym": T["sym"], "tf": T["tf"], "tx": T["tx"], "entry": T["entry"], "exit": T["exit"], "qty": T["qty"], "gross": T["gross"], "charges": T["charges"],
                          "slip": T["slip"], "net_chg": T["net_chg"], "net": T["net"], "eday": T["eday"], "xday": T["xday"], "nights": T["nights"], "open": T["open"], "why": T["why"],
                          "pattern": T["pattern"]})
        d["period"] = np.where(d["eday"] >= pd.Timestamp("2026-10-01").date(), "Oct-Nov", np.where(d["eday"] >= pd.Timestamp("2026-05-18").date(), "May-Sep", "Apr-May"))
        out[key] = d[COLS]
    days = {w: raw[w]["days"] for w in raw}
    return out, pat, raw, days


def stats(T: pd.DataFrame) -> dict:
    C = T[~T["open"]]
    if C.empty:
        return {"n": 0}
    y = C["net"].to_numpy()
    s = pd.Series(y - y.mean()).groupby(C["eday"].to_numpy()).sum()
    se = float(np.sqrt((s ** 2).sum()) / len(y)) if len(y) > 2 else float("nan")
    return {"n": len(C), "open": int(T["open"].sum()), "win_gross": 100 * float((C.gross > 0).mean()), "win_chg": 100 * float((C.net_chg > 0).mean()), "win_net": 100 * float((C.net > 0).mean()),
            "gross_pt": float(C.gross.mean()), "charges_pt": float(C.charges.mean()), "slip_pt": float(C.slip.mean()), "net_pt": float(y.mean()), "se": se,
            "gross": float(C.gross.sum()), "charges": float(C.charges.sum()), "slip": float(C.slip.sum()), "net": float(y.sum()), "same_day": 100 * float((C.nights == 0).mean()),
            "nights": float(C.nights.mean()), "flip": int(((C.gross > 0) & (C.net <= 0)).sum()), "pos_gross": int((C.gross > 0).sum())}


def week_label(d):
    d = pd.Timestamp(d)
    mon = d - pd.Timedelta(days=d.weekday())
    fri = mon + pd.Timedelta(days=4)
    return f"{mon:%d %b} - {fri:%d %b}"


def by_week(T):
    C = T[~T["open"]].copy()
    C["week"] = [pd.Timestamp(x) - pd.Timedelta(days=pd.Timestamp(x).weekday()) for x in C["xday"]]
    g = C.groupby("week").agg(trades=("net", "size"), wins_gross=("gross", lambda s: int((s > 0).sum())), wins_net=("net", lambda s: int((s > 0).sum())), gross=("gross", "sum"),
                              charges=("charges", "sum"), slip=("slip", "sum"), net=("net", "sum")).reset_index()
    g["label"] = [week_label(w) for w in g["week"]]
    return g


def by_day(T):
    C = T[~T["open"]]
    g = C.groupby("xday").agg(trades=("net", "size"), gross=("gross", "sum"), charges=("charges", "sum"), slip=("slip", "sum"), net=("net", "sum")).reset_index()
    return g


def by_stock(T):
    C = T[~T["open"]]
    return C.groupby("sym").agg(trades=("net", "size"), gross=("gross", "sum"), charges=("charges", "sum"), slip=("slip", "sum"), net=("net", "sum"),
                                wins_net=("net", lambda s: int((s > 0).sum()))).reset_index()


def by_month(T):
    C = T[~T["open"]].copy()
    C["month"] = [pd.Timestamp(x).strftime("%Y-%m") for x in C["xday"]]
    return C.groupby("month").agg(trades=("net", "size"), gross=("gross", "sum"), charges=("charges", "sum"), slip=("slip", "sum"), net=("net", "sum")).reset_index()
