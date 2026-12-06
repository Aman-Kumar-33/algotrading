"""S5 intraday - per-stock chart-pattern strategy as INTRADAY (MIS), walk-forward, Rs 1.5L/trade, 50 Nifty stocks, 15-minute bars.  RESEARCH ONLY.

Same detectors, same selection rule, same data split, same stop/target geometry as research_patterns.py (see its docstring).  What the intraday version changes,
written BEFORE the first intraday number was looked at:
EXIT        stop / measured-move target as before; the 75-bar time stop is replaced by the 15:15 square-off = the CLOSE of the last 15m bar of the entry day.
            A bar touching both stop and target = stop; a gap through the stop fills at the open.  Nothing is carried overnight.
ENTRY       the signal bar and the fill bar are on the same day, and the fill bar starts no later than 14:45 (the S1-S4 cut-off: no new buys from the bar closing 15:00).
TARGET FLOOR  a signal whose target is < 0.4% above the fill is skipped.  The delivery run used 1.0% = about 3x its ~0.33% round-trip cost; the intraday round trip
            costs ~0.12% (Rs 95 charges + Rs 90 slippage on Rs 1.5L), 3x = ~0.4%.  Set before running.  The 1.0% floor is ALSO run and reported as a labelled reference.
COSTS       INTRADAY charges (no DP) + 0.03% slippage per fill.
SELECTION   re-done on 2023-10-03..2026-04-17 with these exit/cost rules, then frozen (the picks are NOT the delivery picks).  PLACEBO draws random signal times from the
            same allowed bars (same-day, <= 14:45 entry), same per-period counts and stop/target geometry.
The pattern signals and the event study do not depend on the exit mode and are reused from the delivery run (_pattern_results.pkl).

    python scripts/research_patterns_intraday.py     # -> reports/_pattern_results_intraday.pkl
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_lib as PL  # noqa: E402
import research_patterns as RP  # noqa: E402

LC, cm, Side, Horizon = RP.LC, RP.cm, RP.Side, RP.Horizon
OUT, VALUE, SLIP, MIN_N, WINS = RP.OUT, RP.VALUE, RP.SLIP, RP.MIN_N, RP.WINS
LAST_ENTRY_MIN = 14 * 60 + 45
MT = 0.004                       # target floor; main() runs 0.004 (headline) and 0.010 (reference)


def prep(S):
    if hasattr(S, "mod"):
        return
    ts = pd.to_datetime(S.df["ts"], utc=True).dt.tz_convert("Asia/Kolkata")          # the selection and test halves carry different tz objects
    S.mod = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    idx = pd.Series(np.arange(S.n))
    S.lastbar = idx.groupby(S.df["day"].to_numpy()).transform("max").to_numpy()      # index of the last bar (15:00-15:15) of each bar's day


def resolve_id(S, t: int, stop: float, target: float):
    """-> (entry idx, entry px, exit idx, exit px, why) or None.  Entry = open of bar t+1 (same day, starts <= 14:45); scanned to the day's last bar."""
    prep(S)
    e = t + 1
    if e >= S.n or S.day[e] != S.day[t] or S.mod[e] > LAST_ENTRY_MIN:
        return None
    px = S.O[e]
    if not (stop < px < target) or target / px - 1 < MT:
        return None
    j1 = int(S.lastbar[e])
    lo, hi, op = S.L[e:j1 + 1], S.H[e:j1 + 1], S.O[e:j1 + 1]
    hs = np.flatnonzero(lo <= stop)
    ht = np.flatnonzero(hi >= target)
    s0 = hs[0] if len(hs) else 10 ** 9
    t0 = ht[0] if len(ht) else 10 ** 9
    if s0 == 10 ** 9 and t0 == 10 ** 9:
        return e, px, j1, S.C[j1], "squareoff"
    if s0 <= t0:
        return e, px, e + s0, min(stop, op[s0]), "stop"
    return e, px, e + t0, max(target, op[t0]), "target"


def trades_for_id(S, sigs, lo_idx=0, hi_idx=None, name=None):
    hi_idx = S.n - 1 if hi_idx is None else hi_idx
    rows, free = [], -1
    for t, nm, stop, tgt in sorted(sigs):
        if name is not None and nm != name:
            continue
        e = t + 1
        if e < lo_idx or e > hi_idx or e <= free:
            continue
        r = resolve_id(S, t, stop, tgt)
        if r is None:
            continue
        ei, ep, xi, xp, why = r
        rows.append((S.sym, nm, t, ei, ep, xi, xp, why))
        free = xi
    return rows


def finish_rows_id(rows, S_by):
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["sym", "pattern", "t", "ei", "entry", "xi", "exit", "why"])
    qty = np.floor(VALUE / df["entry"].to_numpy()).astype(int)
    df["qty"] = qty
    df["gross"] = (df["exit"] - df["entry"]) * qty
    cb = [cm.round_trip_cost(e, x, int(q), Side.BUY, Horizon.INTRADAY) for e, x, q in zip(df["entry"], df["exit"], qty)]
    df["brokerage"] = [c.brokerage for c in cb]
    df["stt"] = [c.stt for c in cb]
    df["stamp"] = [c.stamp_duty for c in cb]
    df["dp"] = [c.dp_charge for c in cb]
    df["other"] = [c.exchange_txn + c.sebi_fee + c.gst for c in cb]
    df["charges"] = [c.total for c in cb]
    df["slip"] = 2 * SLIP * qty * df["entry"]
    df["net_chg"] = df["gross"] - df["charges"]
    df["net"] = df["net_chg"] - df["slip"]
    df["ret"] = df["exit"] / df["entry"] - 1
    ts = lambda sym, i: pd.Timestamp(S_by[sym].df["ts"].iloc[i]).tz_convert("Asia/Kolkata")      # noqa: E731
    df["tf"] = [ts(s, i) for s, i in zip(df["sym"], df["ei"])]
    # a stop/target is hit somewhere inside its bar (shown at the bar start); the square-off is the CLOSE of the last bar = 15:15
    df["tx"] = [ts(s, i) + (pd.Timedelta(minutes=15) if w == "squareoff" else pd.Timedelta(0)) for s, i, w in zip(df["sym"], df["xi"], df["why"])]
    df["td"] = [ts(s, i) for s, i in zip(df["sym"], df["t"])]
    df["eday"] = [x.date() for x in df["tf"]]
    df["xday"] = [x.date() for x in df["tx"]]
    df["nights"] = [(b - a).days for a, b in zip(df["eday"], df["xday"])]
    assert (df["nights"] == 0).all() and (df["dp"] == 0).all()
    df["open"] = False
    df["cat"] = "na"
    return df


def select_id(S_by, sigs_by):
    out = {}
    for sym, S in S_by.items():
        rows = []
        for nm in PL.BULL:
            tr = finish_rows_id(trades_for_id(S, sigs_by[sym], 0, S.sel_end, nm), S_by)
            if len(tr):
                tr = tr[tr["xi"] <= S.sel_end]
            sc = RP.score_pattern(tr) if len(tr) else None
            if sc:
                rows.append({"pattern": nm, **sc})
        tab = pd.DataFrame(rows)
        strict = forced = None
        if len(tab):
            ok = tab[(tab["n"] >= MIN_N)]
            if len(ok):
                forced = ok.sort_values("t", ascending=False).iloc[0]["pattern"]
                q = ok[(ok["mean"] > 0) & (ok["h1"] > 0) & (ok["h2"] > 0) & (ok["blocks_pos"] >= 3)]
                if len(q):
                    strict = q.sort_values("t", ascending=False).iloc[0]["pattern"]
        out[sym] = {"strict": strict, "forced": forced, "table": tab}
    return out


def test_trades_id(S_by, sigs_by, picks, which):
    rows = []
    for sym, S in S_by.items():
        nm = picks[sym][which]
        if nm is not None:
            rows += trades_for_id(S, sigs_by[sym], S.sel_end + 1, None, nm)
    return finish_rows_id(rows, S_by)


def placebo_sigs_id(S, sigs, rng):
    """Random bar times from the ALLOWED bars (entry bar on the same day, starting <= 14:45); same per-period counts and stop/target geometry."""
    prep(S)
    t = np.arange(S.n - 1)
    ok = np.flatnonzero(np.isfinite(S.A[:-1]) & (S.day[t] == S.day[t + 1]) & (S.mod[t + 1] <= LAST_ENTRY_MIN))
    sel = ok[ok + 1 <= S.sel_end]
    tst = ok[ok > S.sel_end]
    byp = {}
    for tt, nm, stop, tgt in sigs:
        byp.setdefault(nm, []).append((tt, stop, tgt))
    out = []
    for nm, lst in byp.items():
        for tt, stop, tgt in lst:
            pool = sel if tt <= S.sel_end else tst
            if len(pool) == 0:
                continue
            u = int(rng.choice(pool))
            c0 = S.C[tt]
            out.append((u, nm, S.C[u] * (stop / c0), S.C[u] * (tgt / c0)))
    return out


def main():
    global MT
    t0 = time.time()
    syms = sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    syms = [s for s in syms if RP.clean_path(s).exists()]
    S_by, sigs_by = {}, {}
    for i, s in enumerate(syms, 1):
        S_by[s] = RP.Series(s)
        sigs_by[s] = S_by[s].signals()
        prep(S_by[s])
    print(f"detected {len(syms)} {time.time() - t0:.0f}s", flush=True)
    bull = {s: sigs_by[s][0] for s in syms}
    res = {"syms": syms}
    for tag, mt in (("v04", 0.004), ("v10", 0.010)):
        MT = mt
        picks = select_id(S_by, bull)
        print(tag, "selection:", sum(p["strict"] is not None for p in picks.values()), "strict picks,", sum(p["forced"] is not None for p in picks.values()), "forced", f"{time.time() - t0:.0f}s", flush=True)
        r = {"mt": mt, "picks": picks}
        for which in ("strict", "forced"):
            T = test_trades_id(S_by, bull, picks, which)
            r[f"trades_{which}"] = T
            for w, (a, b) in WINS.items():
                print(tag, which, w, {k: round(v, 1) for k, v in RP.summarize(RP.window_slice(T, a, b)).items()}, flush=True)
        plc = []
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            psig = {s: placebo_sigs_id(S_by[s], bull[s], rng) for s in syms}
            pp = select_id(S_by, psig)
            row = {"seed": seed, "strict_n": sum(p["strict"] is not None for p in pp.values())}
            for which in ("strict", "forced"):
                T = test_trades_id(S_by, psig, pp, which)
                for w, (a, b) in WINS.items():
                    row[f"{which}_{w}"] = RP.summarize(RP.window_slice(T, a, b))
            plc.append(row)
            print(tag, "placebo", seed, row["strict_n"], {k: round(v.get("net/trade", float("nan")), 0) for k, v in row.items() if isinstance(v, dict)}, f"{time.time() - t0:.0f}s", flush=True)
        r["placebo"] = plc
        res[tag] = r
    with open(OUT / "_pattern_results_intraday.pkl", "wb") as f:
        pickle.dump(res, f)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
