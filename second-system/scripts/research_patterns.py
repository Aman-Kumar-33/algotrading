"""S5 - per-stock chart-pattern strategy, walk-forward, delivery, Rs 1.5L/trade, 50 Nifty stocks, 15-minute bars.  RESEARCH ONLY.

PRE-REGISTERED RULES (written before any test-period number was looked at):
DATA        selection bars = backtest_data/clean/15m, 2023-10-03 .. 2026-04-17.   Test bars = 15m bars built from the real 1-minute stream, 2026-04-20 .. 2026-11-27
            (A = Apr 20 - Sep 30, B = Oct 1 - Nov 27, the same Oct-Nov window as S1-S4).  The last 15m bar of a day starts 15:00 (the 15:15 candle is dropped on both sides).
SIGNAL      a pattern completes at the CLOSE of bar t (pivots are known only W=4 bars after they form); the order fills at the OPEN of bar t+1.
TRADE       stop = the pattern's invalidation level, target = its measured move (candlesticks: stop = pattern low, target = 2R, R = risk), time stop = 75 bars (3 sessions)
            at that bar's close.  A bar that touches both stop and target = stop.  A gap through the stop fills at the open.  One position per stock/pattern.
FILTER      a signal whose measured-move target is < 1.0% above the entry fill is skipped (it cannot pay ~0.33% costs); fixed from selection-period data only.
COSTS       delivery charges (every trade) + 0.03% slippage per fill, Rs 1.5 lakh per trade, whole shares.
SELECTION   per stock, per bullish pattern, on the selection data only:  n >= 30 closed trades, mean net per trade (after charges + slippage) > 0, positive in BOTH halves of the
            selection span and in >= 3 of its 5 half-year blocks; the pattern with the highest t-stat is that stock's pattern.  No qualifier -> the stock is NOT traded
            (the rule is never loosened).  S5b (reference) = the highest-t pattern with n >= 30 whatever its sign.  Frozen on 2026-04-17: nothing is re-selected in the test.
PLACEBO     the same pipeline on random signal times with the same per-period counts and the same stop/target geometry.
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
import research_live_candle as LC  # noqa: E402

ind, cm, Side, Horizon, R = LC.ind, LC.cm, LC.Side, LC.Horizon, LC.R
ROOT = LC.ROOT
CLEAN = ROOT.parent / "backtest_data" / "clean" / "15m"
OUT = LC.OUT
VALUE, SLIP = LC.VALUE, LC.SLIP
SEL_END = pd.Timestamp("2026-04-17").date()
TEST_START = pd.Timestamp("2026-04-20").date()
WINS = {"A": (pd.Timestamp("2026-04-20").date(), pd.Timestamp("2026-09-30").date()), "B": (pd.Timestamp("2026-10-01").date(), pd.Timestamp("2026-11-27").date())}
MIN_N = 30
MIN_TGT = 0.01          # a signal is skipped when its measured-move target is < 1.0% above the entry fill (about 3x the round-trip cost)
HOLD = PL.HOLD


# ------------------------------------------------------------------------------------------------------------------ data
def bars_from_1m(sym: str) -> pd.DataFrame:
    df = LC.load_stitched(sym)
    df = df[(~df["synthetic"]) & (df["ts"].dt.date >= TEST_START)]
    mod = (df["ts"].dt.hour * 60 + df["ts"].dt.minute).to_numpy()
    df = df[mod < 15 * 60 + 15].copy()
    mod = (df["ts"].dt.hour * 60 + df["ts"].dt.minute).to_numpy()
    df["b"] = (mod - 555) // 15
    g = df.groupby([df["ts"].dt.date.rename("day"), "b"], sort=True)
    bars = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("open", "size")).reset_index()
    cnt = bars.groupby("day")["b"].transform("size")
    bars = bars[(cnt >= 24)].copy()                                     # full sessions only (drops the Diwali special hour and half days)
    bars["ts"] = [pd.Timestamp(d).tz_localize("Asia/Kolkata") + pd.Timedelta(minutes=555 + 15 * int(b)) for d, b in zip(bars["day"], bars["b"])]
    return bars[["ts", "day", "open", "high", "low", "close"]]


def clean_path(sym: str) -> Path:
    for fn in (sym, sym.replace("&", "_AND_")):
        if (CLEAN / f"{fn}.parquet").exists():
            return CLEAN / f"{fn}.parquet"
    return CLEAN / f"{sym}.parquet"


def load_bars(sym: str) -> pd.DataFrame:
    a = pd.read_parquet(clean_path(sym), columns=["ts", "open", "high", "low", "close"])
    a["day"] = a["ts"].dt.date
    a = a[a["day"] <= SEL_END]
    mod = (a["ts"].dt.hour * 60 + a["ts"].dt.minute)
    a = a[mod < 15 * 60 + 15]
    cnt = a.groupby("day")["ts"].transform("size")
    a = a[cnt >= 24]
    b = bars_from_1m(sym)
    df = pd.concat([a[["ts", "day", "open", "high", "low", "close"]], b], ignore_index=True).sort_values("ts").reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df["first"] = df["day"] != df["day"].shift(1)
    return df


class Series:
    def __init__(self, sym):
        self.sym = sym
        d = self.df = load_bars(sym)
        self.O, self.H, self.L, self.C = (d[c].to_numpy(float) for c in ("open", "high", "low", "close"))
        self.A = ind.atr(d["high"], d["low"], d["close"], 14).to_numpy(float)
        self.first = d["first"].to_numpy()
        self.day = d["day"].to_numpy()
        self.n = len(d)
        self.sel_end = int(np.flatnonzero(d["day"].to_numpy() <= SEL_END)[-1])

    def signals(self):
        return PL.detect_both(self.O, self.H, self.L, self.C, self.A, self.first)


# ------------------------------------------------------------------------------------------------------------------ trade resolution
def resolve(S: Series, t: int, stop: float, target: float):
    """-> (entry idx, entry px, exit idx, exit px, why) or None.  Entry = open of bar t+1; stop/target scanned from the entry bar on; same-bar touch = stop."""
    e = t + 1
    if e >= S.n:
        return None
    px = S.O[e]
    if not (stop < px < target) or target / px - 1 < MIN_TGT:
        return None
    j1 = min(e + HOLD - 1, S.n - 1)
    lo, hi, op = S.L[e:j1 + 1], S.H[e:j1 + 1], S.O[e:j1 + 1]
    hs = np.flatnonzero(lo <= stop)
    ht = np.flatnonzero(hi >= target)
    s0 = hs[0] if len(hs) else 10 ** 9
    t0 = ht[0] if len(ht) else 10 ** 9
    if s0 == 10 ** 9 and t0 == 10 ** 9:
        if e + HOLD - 1 > S.n - 1:
            return e, px, S.n - 1, S.C[S.n - 1], "open_mark"
        return e, px, j1, S.C[j1], "time"
    if s0 <= t0:
        return e, px, e + s0, min(stop, op[s0]), "stop"
    return e, px, e + t0, max(target, op[t0]), "target"


def trades_for(S: Series, sigs, lo_idx=0, hi_idx=None, name=None):
    """Non-overlapping trades (one position at a time) from `sigs` (t, name, stop, target) whose ENTRY bar lies in [lo_idx, hi_idx]."""
    hi_idx = S.n - 1 if hi_idx is None else hi_idx
    rows, free = [], -1
    for t, nm, stop, tgt in sorted(sigs):
        if name is not None and nm != name:
            continue
        e = t + 1
        if e < lo_idx or e > hi_idx or e <= free:
            continue
        r = resolve(S, t, stop, tgt)
        if r is None:
            continue
        ei, ep, xi, xp, why = r
        rows.append((S.sym, nm, t, ei, ep, xi, xp, why))
        free = xi if why != "open_mark" else 10 ** 9
    return rows


def finish_rows(rows, S_by):
    """rows -> DataFrame with the same money columns as the S1-S4 engine."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["sym", "pattern", "t", "ei", "entry", "xi", "exit", "why"])
    qty = np.floor(VALUE / df["entry"].to_numpy()).astype(int)
    df["qty"] = qty
    df["gross"] = (df["exit"] - df["entry"]) * qty
    cb = [cm.round_trip_cost(e, x, int(q), Side.BUY, Horizon.LONG_TERM) for e, x, q in zip(df["entry"], df["exit"], qty)]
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
    ts = lambda sym, i: S_by[sym].df["ts"].iloc[i]      # noqa: E731
    df["tf"] = [ts(s, i) for s, i in zip(df["sym"], df["ei"])]
    df["tx"] = [ts(s, i) for s, i in zip(df["sym"], df["xi"])]
    df["td"] = [ts(s, i) for s, i in zip(df["sym"], df["t"])]
    df["eday"] = [x.date() for x in df["tf"]]
    df["xday"] = [x.date() for x in df["tx"]]
    df["nights"] = [(b - a).days for a, b in zip(df["eday"], df["xday"])]
    df["open"] = df["why"].eq("open_mark")
    df["cat"] = "na"
    return df


def cluster_se(y, groups):
    n = len(y)
    if n < 3:
        return float("nan")
    s = pd.Series(y - y.mean()).groupby(groups).sum()
    return float(np.sqrt((s ** 2).sum()) / n)


def summarize(T):
    if T is None or len(T) == 0:
        return {"n": 0, "open": 0}
    C, O = T[~T["open"]], T[T["open"]]
    y = C["net"].to_numpy()
    return {"n": len(C), "open": len(O), "win_gross_%": 100 * float((C["gross"] > 0).mean()), "win_net_%": 100 * float((C["net"] > 0).mean()), "gross/trade": float(C["gross"].mean()),
            "charges/trade": float(C["charges"].mean()), "slip/trade": float(C["slip"].mean()), "net/trade": float(y.mean()), "se": cluster_se(y, C["eday"].to_numpy()),
            "total_gross": float(C["gross"].sum()), "total_charges": float(C["charges"].sum()), "total_slip": float(C["slip"].sum()), "total_net": float(y.sum()),
            "same_day_%": 100 * float((C["nights"] == 0).mean()), "avg_nights": float(C["nights"].mean())}


# ------------------------------------------------------------------------------------------------------------------ selection
def half_year_block(day):
    return (day.year - 2023) * 2 + (0 if day.month <= 6 else 1)


def score_pattern(T: pd.DataFrame):
    """T = closed selection trades of ONE pattern in ONE stock."""
    n = len(T)
    if n < 2:
        return None
    y = T["net"].to_numpy()
    sd = y.std(ddof=1)
    t = y.mean() / (sd / np.sqrt(n)) if sd > 0 else 0.0
    mid = T["eday"].iloc[0] + (T["eday"].iloc[-1] - T["eday"].iloc[0]) / 2
    h1, h2 = T[T["eday"] <= mid]["net"], T[T["eday"] > mid]["net"]
    blocks = T.groupby(T["eday"].map(half_year_block))["net"].mean()
    return {"n": n, "mean": float(y.mean()), "t": float(t), "h1": float(h1.mean()) if len(h1) else np.nan, "h2": float(h2.mean()) if len(h2) else np.nan,
            "blocks_pos": int((blocks > 0).sum()), "blocks": int(len(blocks))}


def select(S_by, sigs_by):
    """-> {sym: {'strict': pattern|None, 'forced': pattern|None, 'table': DataFrame}} using SELECTION data only."""
    out = {}
    for sym, S in S_by.items():
        rows = []
        for nm in PL.BULL:
            tr = finish_rows(trades_for(S, sigs_by[sym], 0, S.sel_end, nm), S_by)
            if len(tr):
                tr = tr[~tr["open"] & (tr["xi"] <= S.sel_end)]
            sc = score_pattern(tr) if len(tr) else None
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


def test_trades(S_by, sigs_by, picks, which):
    rows = []
    for sym, S in S_by.items():
        nm = picks[sym][which]
        if nm is None:
            continue
        lo = S.sel_end + 1
        rows += trades_for(S, sigs_by[sym], lo, None, nm)
    return finish_rows(rows, S_by)


def window_slice(T, a, b):
    if len(T) == 0:
        return T
    return T[(T["eday"] >= a) & (T["eday"] <= b)]


# ------------------------------------------------------------------------------------------------------------------ placebo
def placebo_sigs(S: Series, sigs, rng):
    """Same per-period counts, same stop/target geometry (as % of the signal close), random bar times, per pattern."""
    ok = np.flatnonzero(np.isfinite(S.A))
    ok = ok[ok < S.n - 2]
    sel = ok[ok <= S.sel_end - HOLD]
    tst = ok[ok > S.sel_end]
    out = []
    byp = {}
    for t, nm, stop, tgt in sigs:
        byp.setdefault(nm, []).append((t, stop, tgt))
    for nm, lst in byp.items():
        for t, stop, tgt in lst:
            pool = sel if t <= S.sel_end else tst
            if len(pool) == 0:
                continue
            u = int(rng.choice(pool))
            c0 = S.C[t]
            out.append((u, nm, S.C[u] * (stop / c0), S.C[u] * (tgt / c0)))
    return out


# ------------------------------------------------------------------------------------------------------------------ replay (look-ahead proof)
def replay_check(S_by, sigs_by, n_checks=40, seed=7):
    """Truncate a stock's data at a random bar T, re-detect on bars <= T, and demand exactly the signals (t <= T) the full-data run produced."""
    rng = np.random.default_rng(seed)
    syms = list(S_by)
    bad = tot = 0
    for _ in range(n_checks):
        sym = syms[int(rng.integers(len(syms)))]
        S = S_by[sym]
        T = int(rng.integers(3000, S.n - 10))
        bull, bear = PL.detect_both(S.O[:T + 1], S.H[:T + 1], S.L[:T + 1], S.C[:T + 1], S.A[:T + 1], S.first[:T + 1])
        full_b, full_r = sigs_by[sym]
        for a, b in ((bull, full_b), (bear, full_r)):
            x = sorted((t, nm, round(st, 6), round(tg, 6)) for t, nm, st, tg in a if t <= T)
            y = sorted((t, nm, round(st, 6), round(tg, 6)) for t, nm, st, tg in b if t <= T)
            tot += len(y)
            bad += len(set(x) ^ set(y))
    return bad, tot


# ------------------------------------------------------------------------------------------------------------------ event study (what do the patterns predict?)
HORIZONS = (4, 25, 75)


def event_study(S_by, sigs_by, lo_fn, hi_fn, which):
    """Mean forward return after each pattern's signal (entry = next open, exit = close h bars later) minus the same stock's mean forward return over all bars in the period."""
    rows = []
    for sym, S in S_by.items():
        lo, hi = lo_fn(S), hi_fn(S)
        for h in HORIZONS:
            ret = np.full(S.n, np.nan)
            e = np.arange(S.n - 1 - h)
            ret[e] = S.C[e + h] / S.O[e + 1] - 1                  # signal at e, entry = open e+1, exit = close of bar e+h
            base = np.nanmean(ret[lo:hi + 1])
            for t, nm, _, _ in sigs_by[sym][which]:
                if lo <= t <= hi and np.isfinite(ret[t]):
                    rows.append((sym, nm, h, ret[t] - base, ret[t], S.day[t]))
    return pd.DataFrame(rows, columns=["sym", "pattern", "h", "excess", "ret", "day"])


def main():
    t0 = time.time()
    syms = sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    syms = [s for s in syms if clean_path(s).exists()]
    S_by, sigs_by = {}, {}
    for i, s in enumerate(syms, 1):
        S_by[s] = Series(s)
        sigs_by[s] = S_by[s].signals()
        if i % 10 == 0:
            print(f"detected {i}/{len(syms)} {time.time() - t0:.0f}s", flush=True)
    bad, tot = replay_check(S_by, sigs_by)
    print(f"replay check: {bad} differences in {tot} signals ({time.time() - t0:.0f}s)", flush=True)
    picks = select(S_by, {s: sigs_by[s][0] for s in syms})
    print("selection done", sum(p["strict"] is not None for p in picks.values()), "strict picks,", sum(p["forced"] is not None for p in picks.values()), "forced", f"{time.time() - t0:.0f}s", flush=True)
    res = {"syms": syms, "picks": picks, "replay": (bad, tot)}
    for which in ("strict", "forced"):
        T = test_trades(S_by, {s: sigs_by[s][0] for s in syms}, picks, which)
        res[f"trades_{which}"] = T
        for w, (a, b) in WINS.items():
            print(which, w, summarize(window_slice(T, a, b)), flush=True)
    # placebo: re-select on random-time signals, test the placebo picks on random-time test signals
    plc = []
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        psig = {s: placebo_sigs(S_by[s], sigs_by[s][0], rng) for s in syms}
        pp = select(S_by, psig)
        row = {"seed": seed, "strict_n": sum(p["strict"] is not None for p in pp.values())}
        for which in ("strict", "forced"):
            T = test_trades(S_by, psig, pp, which)
            for w, (a, b) in WINS.items():
                row[f"{which}_{w}"] = summarize(window_slice(T, a, b))
        plc.append(row)
        print("placebo", seed, row["strict_n"], {k: v.get("net/trade") for k, v in row.items() if isinstance(v, dict)}, f"{time.time() - t0:.0f}s", flush=True)
    res["placebo"] = plc
    # event study: selection period and test period
    res["events_sel"] = {w: event_study(S_by, sigs_by, lambda S: 0, lambda S: S.sel_end, w) for w in (0, 1)}
    res["events_test"] = {w: event_study(S_by, sigs_by, lambda S: S.sel_end + 1, lambda S: S.n - 1, w) for w in (0, 1)}
    res["sig_counts"] = {s: {"bull": len(sigs_by[s][0]), "bear": len(sigs_by[s][1])} for s in syms}
    res["bars"] = {s: S_by[s].df[["ts", "open", "high", "low", "close"]] for s in syms}
    with open(OUT / "_pattern_results.pkl", "wb") as f:
        pickle.dump(res, f)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
