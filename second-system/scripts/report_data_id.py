"""Data layer for the INTRADAY strategy-comparison report: loads the intraday trades in the same schema as report_data (S1..S5), re-picks k on the validation window,
re-costs the delivery trades as the exchange would actually charge them, and joins intraday trades to the delivery trades they came from."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_data as D  # noqa: E402
from report_data import COLS, REP, WIN_OF, _from_s14, stats  # noqa: E402,F401

ID_SC = pd.read_csv(REP / "strategy_compare_intraday_summary_2026-12-06.csv")


def pick_k_id(prefix):
    v = ID_SC[(ID_SC.window == "validation") & ID_SC.entry.str.startswith(prefix)]
    v = v[v.entry.str.contains(" k")]
    return float(v.sort_values("net/trade", ascending=False).iloc[0].entry.split(" k")[1])


K_S1, K_S2T, K_S4 = pick_k_id("S1 "), pick_k_id("S2t "), pick_k_id("S4 ")          # intraday picks (May-Sep)
D_S1, D_S2T, D_S4 = D.K_S1, D.K_S2T, D.K_S4                                        # delivery picks
NAME_ID = {"S1": f"S1 bar-close k{K_S1:.3f}", "S2": "S2 early", "S3": "S3 predicted", "S4": f"S4 predicted k{K_S4:.3f}", "S2t": f"S2t early k{K_S2T:.3f}",
           "S3f": "S3f predicted (no 15m cond)", "REF": "REF baseline"}
NAME_SAMEK = {"S1": f"S1 bar-close k{D_S1:.3f}", "S4": f"S4 predicted k{D_S4:.3f}", "S2t": f"S2t early k{D_S2T:.3f}"}      # intraday trades at the DELIVERY k
LABEL = dict(D.LABEL)
LABEL["S1"] = f"S1  bar-close cross + tolerance (k={K_S1:.3f})"
LABEL["S4"] = f"S4  predicted entry + tolerance (k={K_S4:.3f})"
LABEL["S2t"] = f"S2 + tolerance (k={K_S2T:.3f})"
LABEL["S5b"] = "S5b  best pattern per stock (forced)"
LABEL["S5r"] = "S5r  S5 with the delivery 1.0% target floor"
SHORT = dict(D.SHORT)
SHORT["S5r"] = "S5r patterns (1.0% floor)"
COL = dict(D.COL)
COL["S5r"] = "#B0735A"


def _s5(T, period_of_eday=True):
    d = pd.DataFrame({c: T[c] for c in ("sym", "tf", "tx", "entry", "exit", "qty", "gross", "charges", "slip", "net_chg", "net", "eday", "xday", "nights", "open", "why", "pattern")})
    d["period"] = np.where(d["eday"] >= pd.Timestamp("2026-10-01").date(), "Oct-Nov", np.where(d["eday"] >= pd.Timestamp("2026-05-18").date(), "May-Sep", "Apr-May"))
    return d[COLS]


def load_id():
    with open(REP / "_strategy_compare_intraday_trades.pkl", "rb") as f:
        raw = pickle.load(f)
    with open(REP / "_pattern_results_intraday.pkl", "rb") as f:
        pat = pickle.load(f)
    out, same_k = {}, {}
    for key, nm in NAME_ID.items():
        out[key] = pd.concat([_from_s14(raw[w]["trades"][nm], per) for w, per in WIN_OF.items()], ignore_index=True)
    for key, nm in NAME_SAMEK.items():
        same_k[key] = pd.concat([_from_s14(raw[w]["trades"][nm], per) for w, per in WIN_OF.items()], ignore_index=True)
    for key, tag, which in (("S5", "v04", "strict"), ("S5b", "v04", "forced"), ("S5r", "v10", "strict")):
        out[key] = _s5(pat[tag][f"trades_{which}"])
    days = {w: raw[w]["days"] for w in raw}
    return out, same_k, pat, raw, days


def recost_actual(T: pd.DataFrame) -> pd.DataFrame:
    """Delivery trades re-costed as the exchange charges them: a buy and sell on the same day is an INTRADAY round trip even on a CNC order (cost_model.actual_trade_cost);
    only positions carried overnight pay delivery charges.  Gross and slippage are unchanged."""
    from backend.execution import cost_model as cm
    from backend.core.models import Horizon, Side
    d = T.copy()
    ch = []
    for e, x, q, n, old in zip(d["entry"], d["exit"], d["qty"], d["nights"], d["charges"]):
        ch.append(old if n > 0 else cm.round_trip_cost(e, x, int(q), Side.BUY, Horizon.INTRADAY).total)
    d["charges"] = ch
    d["net_chg"] = d["gross"] - d["charges"]
    d["net"] = d["net_chg"] - d["slip"]
    return d


def join_modes(dl: pd.DataFrame, idt: pd.DataFrame) -> dict:
    """Join delivery and intraday S1-S4 trades on (stock, fill instant).  Returns the groups used by the waterfall plus the invariant counts.
    A: delivery exited the same day (the intraday exit must be identical)   B: delivery carried overnight (intraday must be the 15:15 square-off or an earlier signal exit)
    O: delivery position still open at the window end   C: intraday trades with no delivery counterpart (the stock was blocked by a carried position)
    X: delivery trades with no intraday counterpart (an earlier intraday entry on the same stock was still open, so the later signal was skipped)"""
    key = lambda df: (df["sym"] + "|" + df["tf"].astype("int64").astype(str)).to_numpy()      # noqa: E731
    dl, idt = dl.copy(), idt.copy()
    dl["k"], idt["k"] = key(dl), key(idt)
    m = dl.merge(idt, on="k", how="left", suffixes=("_d", "_i"))
    X = m[m["tx_i"].isna()]                                              # delivery trades whose slot an earlier intraday entry had already taken
    missing = len(X)
    mm = m[m["tx_i"].notna()]
    A = mm[(mm["nights_d"] == 0) & ~mm["open_d"]]
    B = mm[(mm["nights_d"] > 0) & ~mm["open_d"]]
    O = mm[mm["open_d"]]
    C = idt[~idt["k"].isin(dl["k"])]
    badA = int(((A["tx_d"] != A["tx_i"]) | ((A["exit_d"] - A["exit_i"]).abs() > 1e-9)).sum())
    return {"A": A, "B": B, "O": O, "C": C, "X": X, "missing": missing, "badA": badA, "n_del": len(dl), "n_id": len(idt)}


def waterfall(dl: pd.DataFrame, it: pd.DataFrame) -> dict:
    """Delivery closed-trade net  ->  intraday net, split into exact pieces (all in Rs, for the trades given).
    cost    = charges saved on the matched trades (same entry, same qty, same slippage; only the charge schedule differs)
    squareoff = gross change on the matched trades that delivery carried overnight and intraday sold at 15:15
    opened  = delivery positions still open at the window end (not in the delivery total) that intraday closed the same day
    only_id / only_del = trades that exist in one mode only (a different position was already holding the stock)"""
    J = join_modes(dl, it)
    A, B, O, C, X = J["A"], J["B"], J["O"], J["C"], J["X"]
    base = float(dl.loc[~dl["open"], "net"].sum())
    AB = pd.concat([A, B])
    assert np.allclose(AB["slip_d"], AB["slip_i"])
    out = {"base": base, "cost": float((AB["charges_d"] - AB["charges_i"]).sum()), "squareoff": float((B["gross_i"] - B["gross_d"]).sum()),
           "opened": float(O["net_i"].sum()), "only_id": float(C["net"].sum()), "only_del": -float(X.loc[~X["open_d"], "net_d"].sum()), "target": float(it["net"].sum()),
           "n_A": len(A), "n_B": len(B), "n_O": len(O), "n_C": len(C), "n_X": len(X), "badA": J["badA"]}
    out["check"] = out["base"] + out["cost"] + out["squareoff"] + out["opened"] + out["only_id"] + out["only_del"] - out["target"]
    out["A_gross"] = float(A["gross_d"].sum())
    out["B_gross_del"], out["B_gross_id"] = float(B["gross_d"].sum()), float(B["gross_i"].sum())
    return out


def daily_diff(dl: pd.DataFrame, it: pd.DataFrame):
    """Daily net P&L (by sell day) intraday minus delivery -> (mean per day, standard error, days)."""
    a = dl[~dl["open"]].groupby("xday")["net"].sum()
    b = it.groupby("xday")["net"].sum()
    days = sorted(set(a.index) | set(b.index))
    d = (b.reindex(days).fillna(0) - a.reindex(days).fillna(0)).to_numpy()
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), len(d)
