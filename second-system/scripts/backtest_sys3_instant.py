"""Sys3 with the INSTANT forced exit - month backtest on every NIFTY 50 stock, per day / per 15m slot / per timeframe.  (research only)

    python scripts/fetch_month_history.py          # first: 1m/3m/5m/10m/15m candles (research_data/native_pred_exit_month)
    python scripts/backtest_sys3_instant.py        # then: the 4 weeks ending at the newest session, Rs 30,000 a trade

It mirrors `strategy_runner._mtf_candle` / `_instant_exit` exactly (scripts/replay_sys3_parity.py proves it against the real runner):
  ENTRY    the native 15m MACD bullish cross, bought at the next 15m open (the 15:15 closing bar: the 15:00 close).
  EXIT     the first of
             * INSTANT FORCED  every one of 1m/3m/5m/10m is MACD-bearish on its last closed bar - judged each time one of those bars closes
                               (on every closed 1m bar all coarser bars that end at that minute count), filled at that bar's close;
                               only bars closing 09:16..15:15, never a bar closing at or before the buy, and a timeframe that has not
                               closed a bar TODAY yet is never bearish (so nothing fires before the 10m bar of 09:25);
             * NATIVE          the 15m MACD is below its signal on a closed 15m bar - filled at the next open.
  COSTS    DELIVERY rates on every trade (the systems' own `cost_model: delivery`), positions carried over nights and weekends.
Other variants on the same data: the old rule (all four checked only at the 15m close), the plain native exit, entry filters, entry-lag
alternatives.  Everything is no-lookahead: a decision only uses bars that had closed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from _bootstrap import init
import backtest_native_predicted_exit as bt
from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm
from backend.features.indicators import macd as macd_ind

NS = 1_000_000_000
MIN_NS = 60 * NS
SLIP = 0.0005                    # 0.05% per fill (research sensitivity)
FAST = bt.FAST_TFS
CLOSE_1515 = 15 * 60 + 15
FILLS = ("B", "R", "-")          # bullish / bearish / no bar today
CLOSING = "live"                 # a decision on the 15:15-15:30 bar (it closes at 15:30): "live" = filled at that bar's close, as the paper broker does today;
                                 # "next_open" = the realistic reading - the market is shut, so it fills at the next session's open


def ns(s) -> np.ndarray:
    return pd.Series(s).to_numpy(dtype="datetime64[ns]").astype("int64")


def slot(minute_of_day: int) -> str:
    m = (minute_of_day - 555) // 15 * 15 + 555
    return f"{m // 60:02d}:{m % 60:02d}"


# ------------------------------------------------------------------------------------------------- per-stock data
@dataclass
class Stock:
    sym: str
    # 15m bars
    n: int; start: np.ndarray; end: np.ndarray; opens: np.ndarray; closes: np.ndarray; day: np.ndarray
    below: np.ndarray; fbear15: np.ndarray; isclose: np.ndarray
    # 1m timeline (a decision point = the close of a 1m bar)
    t1: np.ndarray; c1: np.ndarray; F: np.ndarray            # F[t, k]: 1 bullish, 0 bearish, -1 no bar today yet (k indexes FAST)
    ok: np.ndarray; day1: np.ndarray
    entries: pd.DataFrame = field(default_factory=pd.DataFrame)


def prepare(sym: str, regular: set) -> Stock | None:
    dfs = {tf: bt.load_tf(sym, tf) for tf in ("15m", *FAST)}
    if any(v is None for v in dfs.values()):
        return None
    df15 = dfs["15m"]
    m = macd_ind(df15["close"].astype(float))
    mac, sig = m["macd"].to_numpy(), m["signal"].to_numpy()
    valid = ~(np.isnan(mac) | np.isnan(sig))
    above = np.where(valid, mac > sig, False)
    below = np.where(valid, mac < sig, False)
    cross = np.zeros(len(df15), bool)
    cross[1:] = valid[1:] & valid[:-1] & above[1:] & ~above[:-1]
    states = {tf: bt.bullish_states(dfs[tf], bt.TF_MIN[tf]) for tf in FAST}
    al = bt.align(df15, states, strict=True)                          # the OLD rule: only fast bars closed STRICTLY before the 15m close
    fast = al[FAST]
    fvalid = ~fast.isna().any(axis=1).to_numpy()
    fbear15 = (~fast.fillna(True).astype(bool)).all(axis=1).to_numpy() & fvalid
    keep = df15["ts"].dt.date.isin(regular).to_numpy()
    price = df15["close"].to_numpy(float)
    gap = (mac - sig) / price
    h1 = hourly_bull(df15)
    d15 = df15[keep].reset_index(drop=True)
    below, cross, fbear15, gap, h1 = below[keep], cross[keep], fbear15[keep], gap[keep], h1[keep]
    opens, closes = d15["open"].to_numpy(float), d15["close"].to_numpy(float)
    isclose = ((d15["ts"].dt.hour == 15) & (d15["ts"].dt.minute == 15)).to_numpy()
    opens = np.where(isclose, np.r_[closes[:1], closes[:-1]], opens)   # the 15:15 bar is the closing auction: fill = the 15:00 close
    start = ns(d15["ts"])
    end = start + 15 * MIN_NS
    n = len(d15)

    one = dfs["1m"]
    t1_dt = one["ts"] + pd.Timedelta(minutes=1)
    base = pd.DataFrame({"close_ts": t1_dt, "px": one["close"].to_numpy(float)}).sort_values("close_ts").reset_index(drop=True)
    cols = []
    for tf in FAST:
        st = states[tf].copy()
        st["bull"] = st["bull"].astype(bool)
        st[f"cts_{tf}"] = st["close_ts"]
        base = pd.merge_asof(base, st.rename(columns={"bull": tf}).sort_values("close_ts"), on="close_ts", direction="backward", allow_exact_matches=True)
        today = base[f"cts_{tf}"].dt.date.to_numpy() == base["close_ts"].dt.date.to_numpy()      # a state from an earlier day does not count
        cols.append(np.where(today & base[tf].notna().to_numpy(), base[tf].fillna(False).astype(bool).to_numpy().astype(int), -1))
    F = np.column_stack(cols).astype(np.int8)
    minute = (base["close_ts"].dt.hour * 60 + base["close_ts"].dt.minute).to_numpy()
    day1 = base["close_ts"].dt.date.to_numpy()
    ok = (minute >= 9 * 60 + 16) & (minute <= CLOSE_1515) & pd.Series(day1).isin(regular).to_numpy()
    S = Stock(sym, n, start, end, opens, closes, d15["ts"].dt.date.to_numpy(), below, fbear15, isclose,
              ns(base["close_ts"]), base["px"].to_numpy(float), F, ok, day1)
    sidx = np.flatnonzero(cross)
    live_close = isclose[sidx] & (CLOSING == "live")                    # a cross on the closing bar buys at that bar's close, at 15:30
    sidx = sidx[(sidx + 1 < n) | live_close]
    live_close = isclose[sidx] & (CLOSING == "live")
    nxt = np.minimum(sidx + 1, n - 1)
    S.entries = pd.DataFrame({"sig_i": sidx, "fill": np.where(live_close, end[sidx], start[nxt]), "px": np.where(live_close, closes[sidx], opens[nxt]), "sig_day": S.day[sidx],
                              "gap": gap[sidx], "h1_bull": h1[sidx], "kind": "15m cross"})
    S.cross_extra = None
    S._raw = (dfs, states, df15)        # for the alternative-entry builders
    return S


def hourly_bull(df15: pd.DataFrame) -> np.ndarray:
    """For every 15m bar: is the 1h MACD above its signal on the last 1h bar that had CLOSED by that bar's close? (1h bars = four 15m bars from 09:15)"""
    d = df15[["ts", "close"]].copy()
    mod = d["ts"].dt.hour * 60 + d["ts"].dt.minute - 555
    d["g"] = d["ts"].dt.normalize() + pd.to_timedelta(555 + (mod // 60) * 60, unit="m")
    h = d.groupby("g", sort=True).agg(close=("close", "last"), last_start=("ts", "max")).reset_index()
    mm = macd_ind(h["close"].astype(float))
    ok = mm["macd"].notna() & mm["signal"].notna()
    h["bull"] = (mm["macd"] > mm["signal"]).where(ok)
    h["close_ts"] = (h["g"] + pd.Timedelta(minutes=60)).clip(upper=h["g"].dt.normalize() + pd.Timedelta(hours=15, minutes=30))
    base = pd.DataFrame({"close_ts": df15["ts"] + pd.Timedelta(minutes=15)}).reset_index().rename(columns={"index": "i"})
    mg = pd.merge_asof(base.sort_values("close_ts"), h[["close_ts", "bull"]].dropna().sort_values("close_ts"), on="close_ts", direction="backward")
    return mg.sort_values("i")["bull"].fillna(False).astype(bool).to_numpy()


def alt_entries(S: Stock, kind: str) -> pd.DataFrame:
    """Entry-lag alternatives, as entry lists in the same shape."""
    dfs, states, df15 = S._raw
    ts1 = S.t1
    px1 = S.c1
    out = []
    if kind == "predicted15":          # (a) all four fast timeframes bullish together, edge, judged at each 15m close (the live `mtf_entry_tfs` path)
        al = bt.align(df15, states, strict=True)
        fast = al[FAST]
        allb = fast.notna().all(axis=1) & fast.fillna(False).astype(bool).all(axis=1)
        prev = allb.shift(1, fill_value=False)
        sig_idx = np.flatnonzero((allb & ~prev).to_numpy())
        d15 = df15.reset_index(drop=True)
        for i in sig_idx:
            t = ns(pd.Series([d15["ts"].iloc[i] + pd.Timedelta(minutes=15)]))[0]
            p = int(np.searchsorted(ts1, t, side="right")) - 1
            if p >= 0 and S.ok[p] and ts1[p] == t:
                out.append((t, px1[p], S.day1[p]))
    elif kind == "predicted1m":         # (a') the same AND-state edge, judged on every closed 1m bar
        allb = (S.F == 1).all(axis=1)
        edge = allb & ~np.r_[False, allb[:-1]] & S.ok
        for p in np.flatnonzero(edge):
            out.append((S.t1[p], px1[p], S.day1[p]))
    elif kind == "cross5m":             # (b) a 5m MACD bullish cross while the 15m MACD is above its signal (last closed 15m bar), judged at the 5m close
        d5 = dfs["5m"]
        m5 = macd_ind(d5["close"].astype(float))
        v = (m5["macd"].notna() & m5["signal"].notna()).to_numpy()
        up = (m5["macd"] > m5["signal"]).to_numpy() & v
        cr = np.zeros(len(d5), bool)
        cr[1:] = up[1:] & v[:-1] & ~up[:-1]
        close_ts = (d5["ts"] + pd.Timedelta(minutes=5))
        m15 = macd_ind(df15["close"].astype(float))
        b15 = pd.DataFrame({"close_ts": df15["ts"] + pd.Timedelta(minutes=15),
                            "bull": (m15["macd"] > m15["signal"]).where(m15["macd"].notna() & m15["signal"].notna())}).dropna()
        b15["bull"] = b15["bull"].astype(bool)
        ev = pd.DataFrame({"close_ts": close_ts[cr]}).sort_values("close_ts")
        ev = pd.merge_asof(ev, b15.sort_values("close_ts"), on="close_ts", direction="backward", allow_exact_matches=True)
        ev = ev[ev["bull"].fillna(False)]
        for t in ns(ev["close_ts"]):
            p = int(np.searchsorted(ts1, t, side="right")) - 1
            if p >= 0 and S.ok[p] and ts1[p] == t:
                out.append((t, px1[p], S.day1[p]))
    if not out:
        return pd.DataFrame(columns=["sig_i", "fill", "px", "sig_day", "gap", "h1_bull", "kind"])
    o = pd.DataFrame(out, columns=["fill", "px", "sig_day"]).sort_values("fill")
    o["sig_i"] = np.maximum(np.searchsorted(S.end, o["fill"].to_numpy(), side="left") - 1, 0)
    o["gap"] = 0.0
    o["h1_bull"] = True
    o["kind"] = kind
    return o.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------- variants
@dataclass
class Variant:
    name: str
    exit: str                                  # "native" | "close15" | "instant" | "forced_only" (instant all-4 and the 15m-close all-4, NO native exit)
    entries: str = "native15"                  # native15 | predicted15 | predicted1m | cross5m
    filt: object = None                        # callable(entries_df, stock) -> bool mask
    no_reentry: bool = False                   # no second buy of the same stock on the day it was sold
    note: str = ""
    min_hold: int = 0                          # minutes after the buy before ANY signal exit is allowed
    last_min: int = CLOSE_1515                 # instant checks only on 1m bars closing up to this minute of the day (15:15 live)
    entry_from: int = 0                        # entries only when the buy fills at/after this minute of the day (0 = any)
    entry_to: int = 24 * 60                    # ... and before this one
    gap_min: float = -1.0                      # MACD gap at the cross, share of price


def simulate(S: Stock, v: Variant, window: set) -> list[dict]:
    E = S.entries if v.entries == "native15" else alt_entries(S, v.entries)
    if E.empty:
        return []
    keepmask = E["sig_day"].isin(window).to_numpy().copy()
    if v.entry_from or v.entry_to < 24 * 60 or v.gap_min >= 0:
        tt = pd.to_datetime(E["fill"], utc=True).dt.tz_convert("Asia/Kolkata")
        mm = (tt.dt.hour * 60 + tt.dt.minute).to_numpy()
        keepmask &= (mm >= v.entry_from) & (mm < v.entry_to) & (E["gap"].to_numpy(float) >= v.gap_min)
    if v.filt is not None:
        keepmask &= np.asarray(v.filt(E, S), bool)
    fills, pxs = E["fill"].to_numpy(), E["px"].to_numpy(float)
    trig = S.below | S.fbear15 if v.exit == "close15" else (S.fbear15 if v.exit == "forced_only" else S.below)     # forced_only = live rule "all_bearish": no native 15m exit
    trig = trig.copy()
    if not (CLOSING == "live" and S.isclose[-1]):
        trig[-1] = False                                               # the last bar has no next open to fill at
    tidx = np.flatnonzero(trig)
    tend = S.end[tidx]
    minute1 = (pd.to_datetime(S.t1, utc=True).tz_convert("Asia/Kolkata").hour * 60 + pd.to_datetime(S.t1, utc=True).tz_convert("Asia/Kolkata").minute).to_numpy()
    inst = np.flatnonzero((S.F == 0).all(axis=1) & S.ok & (minute1 <= v.last_min)) if v.exit in ("instant", "forced_only") else np.array([], int)
    inst_t = S.t1[inst]
    rows, free_at, strict, sold_day = [], -1, True, None
    for k in range(len(E)):
        f = int(fills[k])
        if not keepmask[k] or f < free_at or (f == free_at and strict):
            continue
        if v.no_reentry and sold_day is not None and E["sig_day"].iloc[k] == sold_day:
            continue
        e_px = float(pxs[k])
        qty = int(bt.INVEST // e_px)
        if qty < 1:
            continue
        cand = []
        fh = f + v.min_hold * MIN_NS
        p = int(np.searchsorted(tend, fh, side="right"))
        if p < len(tidx):
            j = tidx[p]
            why = "native 15m MACD below signal" if (S.below[j] and v.exit != "forced_only") else "15m close: all 4 fast bearish"
            if CLOSING == "live" and S.isclose[j]:
                cand.append((int(S.end[j]), 0, float(S.closes[j]), why, int(S.end[j])))
            else:
                cand.append((int(S.end[j]), 0, float(S.opens[j + 1]), why, int(S.start[j + 1])))
        if len(inst):
            q = int(np.searchsorted(inst_t, fh, side="right"))
            if q < len(inst):
                cand.append((int(inst_t[q]), 1, float(S.c1[inst[q]]), "INSTANT: 1m+3m+5m+10m all bearish", int(inst_t[q])))
        sp = int(np.searchsorted(S.t1, f, side="right")) - 1
        fast_in = "".join(FILLS[1 - S.F[sp, i]] if S.F[sp, i] >= 0 else "-" for i in range(4)) if sp >= 0 else "----"
        if not cand:
            px = float(S.closes[-1])
            rows.append(dict(symbol=S.sym, entry_ns=f, entry_px=e_px, qty=qty, open=True, exit_ns=int(S.end[-1]), exit_px=px, why="still open at data end",
                             gross=(px - e_px) * qty, costs=bt.trip_cost(e_px, px, qty).total, fast_in=fast_in, fast_out="????", mfe=np.nan, mae=np.nan,
                             gap=float(E["gap"].iloc[k])))
            continue
        T, pr, x_px, why, fill_t = min(cand, key=lambda c: (c[0], c[1]))      # T = when it was decided, fill_t = when the sell fills (the 15:15 bar sells at the next open)
        a, b = int(np.searchsorted(S.t1, f, side="right")), int(np.searchsorted(S.t1, T, side="right"))
        path = S.c1[a:b] if b > a else np.array([e_px])
        mfe = float((path.max() / e_px - 1) * 100) if len(path) else 0.0
        mae = float((path.min() / e_px - 1) * 100) if len(path) else 0.0
        sq = int(np.searchsorted(S.t1, T, side="right")) - 1
        fast_out = "".join(FILLS[1 - S.F[sq, i]] if S.F[sq, i] >= 0 else "-" for i in range(4))
        gross = (x_px - e_px) * qty
        rows.append(dict(symbol=S.sym, entry_ns=f, entry_px=e_px, qty=qty, open=False, exit_ns=fill_t, exit_px=x_px, why=why, gross=gross,
                         costs=bt.trip_cost(e_px, x_px, qty).total, fast_in=fast_in, fast_out=fast_out, mfe=mfe, mae=mae, gap=float(E["gap"].iloc[k])))
        free_at, strict = T, pr == 0
        sold_day = pd.Timestamp(T, tz="UTC").tz_convert("Asia/Kolkata").date()
    return rows


def finish(rows: list[dict], week_of: dict) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ist = "Asia/Kolkata"
    df["entry_ts"] = pd.to_datetime(df["entry_ns"], utc=True).dt.tz_convert(ist)
    df["exit_ts"] = pd.to_datetime(df["exit_ns"], utc=True).dt.tz_convert(ist)
    df["entry_day"], df["exit_day"] = df["entry_ts"].dt.date, df["exit_ts"].dt.date
    df["same_day"] = df["entry_day"] == df["exit_day"]
    df["held_min"] = (df["exit_ns"] - df["entry_ns"]) / MIN_NS
    df["net"] = df["gross"] - df["costs"]
    df["net_slip"] = df["net"] - 2 * SLIP * df["qty"] * df["entry_px"]
    intra = [cm.round_trip_cost(r.entry_px, r.exit_px, r.qty, Side.BUY, Horizon.INTRADAY).total if r.same_day else r.costs for r in df.itertuples()]
    df["costs_if_intraday_rates"] = intra                              # what the SAME trade would cost if same-day round trips paid intraday rates
    df["net_if_intraday_rates"] = df["gross"] - df["costs_if_intraday_rates"]
    df["entry_slot"] = [slot(t.hour * 60 + t.minute) for t in df["entry_ts"]]
    df["exit_slot"] = [slot(t.hour * 60 + t.minute) for t in df["exit_ts"]]
    df["week"] = df["exit_day"].map(week_of).fillna(0).astype(int)
    df["ret_pct"] = (df["exit_px"] / df["entry_px"] - 1) * 100
    return df


def summarize(name: str, df: pd.DataFrame) -> dict:
    cl = df[~df["open"]]
    op = df[df["open"]]
    return {"variant": name, "trades": len(cl), "win %": round(100 * (cl["net"] > 0).mean(), 1), "gross": round(cl["gross"].sum()), "costs": round(cl["costs"].sum()),
            "NET": round(cl["net"].sum()), "NET @0.05% slip": round(cl["net_slip"].sum()), "NET if same-day paid intraday rates": round(cl["net_if_intraday_rates"].sum()),
            "avg hold min": round(cl["held_min"].mean()), "% same day": round(100 * cl["same_day"].mean()), "avg gross/trade": round(cl["gross"].mean()),
            "avg cost/trade": round(cl["costs"].mean()), "still open": len(op), "open mark net": round(op["net"].sum()) if len(op) else 0}


def default_variants() -> list[Variant]:
    return [
        Variant("A. native 15m exit only (MACD Baseline)", "native"),
        Variant("B. old Sys3: all-4 checked at the 15m close", "close15"),
        Variant("C. Sys3 build 12: INSTANT all-4 OR native 15m exit", "instant"),
        Variant("D. NEW Sys3 (2026-11-29): INSTANT all-4 ONLY, no native 15m exit", "forced_only"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=4)
    ap.add_argument("--only", default="", help="comma list of symbols (parity checks)")
    ap.add_argument("--from-day", default="", help="first signal day (YYYY-MM-DD) instead of the week window")
    ap.add_argument("--variants", default="base", help="base | entries | filters | cand | all")
    ap.add_argument("--to-day", default="", help="last signal day (YYYY-MM-DD): a second, earlier window")
    ap.add_argument("--closing", default="live", choices=["live", "next_open"], help="how a decision on the 15:15 bar is filled (see CLOSING)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    settings, _ = init("backtest_sys3_instant")
    symbols = bt.load_universe(settings, "nifty50")
    if args.only:
        symbols = [s for s in symbols if s in args.only.split(",")]
    all_days = bt.session_days(bt.load_universe(settings, "nifty50"))
    last = all_days[-1]
    first_monday = last - timedelta(days=last.weekday()) - timedelta(weeks=args.weeks - 1)
    global CLOSING
    CLOSING = args.closing
    days = [d for d in all_days if d >= (pd.Timestamp(args.from_day).date() if args.from_day else first_monday)
            and (not args.to_day or d <= pd.Timestamp(args.to_day).date())]
    window, regular = set(days), set(all_days)
    week_of = {d: 1 + (d - first_monday).days // 7 for d in days}
    print(f"{len(days)} sessions {days[0]} .. {days[-1]}, {len(symbols)} stocks", flush=True)

    variants = default_variants()
    if args.variants in ("entries", "all", "cand"):
        variants += entry_variants()
    if args.variants in ("filters", "all", "cand"):
        variants += filter_variants()
    if args.variants == "cand":
        variants += candidate_variants()
    rows = {v.name: [] for v in variants}
    mkt: dict = {}
    for n_sym, sym in enumerate(symbols, 1):
        S = prepare(sym, regular)
        if S is None:
            continue
        dfs15 = pd.DataFrame({"day": S.day, "o": S.opens, "c": S.closes})
        for d, g in dfs15.groupby("day"):
            mkt.setdefault(d, []).append(g["c"].iloc[-1] / g["o"].iloc[0] - 1)
        for v in variants:
            rows[v.name] += simulate(S, v, window)
        if n_sym % 10 == 0:
            print(f"  {n_sym}/{len(symbols)} stocks", flush=True)
    out = {v.name: finish(rows[v.name], week_of) for v in variants}
    return report(variants, out, days, week_of, mkt, args)


# the improvement / entry-lag candidates (filled in once the base result is understood)
def entry_variants() -> list[Variant]:
    return [
        Variant("E1. predicted entry (4 fast bullish, at 15m close) + instant exit", "instant", "predicted15"),
        Variant("E2. predicted entry judged every 1m + instant exit", "instant", "predicted1m"),
        Variant("E3. 5m MACD cross with 15m bullish + instant exit", "instant", "cross5m"),
    ]


def filter_variants() -> list[Variant]:
    hhmm = lambda E: pd.to_datetime(E["fill"], utc=True).dt.tz_convert("Asia/Kolkata")
    def minute(E):
        t = hhmm(E)
        return (t.dt.hour * 60 + t.dt.minute).to_numpy()
    return [
        Variant("F1. + 1h MACD bullish at entry", "instant", filt=lambda E, S: E["h1_bull"].to_numpy(bool)),
        Variant("F2. + no re-buy of a stock the day it was sold", "instant", no_reentry=True),
        Variant("F3. + skip entries in the first and last 30 min", "instant", filt=lambda E, S: (minute(E) >= 9 * 60 + 45) & (minute(E) < 15 * 60)),
        Variant("F4. + MACD gap at the cross >= 0.05% of price", "instant", filt=lambda E, S: E["gap"].to_numpy(float) >= 0.0005),
        Variant("F5. + 1h bullish AND skip first/last 30 min", "instant",
                filt=lambda E, S: E["h1_bull"].to_numpy(bool) & (minute(E) >= 9 * 60 + 45) & (minute(E) < 15 * 60)),
    ]


def candidate_variants() -> list[Variant]:
    """Improvement candidates (advisor list): each on the instant exit (C-style) and on the plain native exit (A-style)."""
    out = [Variant("C2. instant until 15:29 (not 15:15)", "instant", last_min=15 * 60 + 29)]
    cands = [("G1", "late entries only (buy fills 13:15-15:15)", dict(entry_from=13 * 60 + 15, entry_to=15 * 60 + 15)),
             ("G2", "MACD gap at the cross >= 0.02%", dict(gap_min=0.0002)),
             ("G3", "MACD gap at the cross >= 0.03%", dict(gap_min=0.0003)),
             ("G4", "MACD gap at the cross >= 0.05%", dict(gap_min=0.0005)),
             ("G5", "minimum hold 60 min before any signal exit", dict(min_hold=60)),
             ("G6", "minimum hold 120 min before any signal exit", dict(min_hold=120)),
             ("G7", "late entries + gap >= 0.03%", dict(entry_from=13 * 60 + 15, entry_to=15 * 60 + 15, gap_min=0.0003)),
             ("G8", "late entries + min hold 120", dict(entry_from=13 * 60 + 15, entry_to=15 * 60 + 15, min_hold=120))]
    for code, name, kw in cands:
        out.append(Variant(f"{code}a. {name} | instant exit", "instant", **kw))
        out.append(Variant(f"{code}b. {name} | native exit only", "native", **kw))
    return out


# ------------------------------------------------------------------------------------------------- reporting
def tables(df: pd.DataFrame, days: list, mkt: dict) -> dict:
    cl = df[~df["open"]].copy()
    g = lambda by: cl.groupby(by).agg(trades=("net", "size"), wins=("net", lambda s: int((s > 0).sum())), gross=("gross", "sum"), costs=("costs", "sum"),
                                        net=("net", "sum"), avg_gross=("gross", "mean"), avg_hold_min=("held_min", "mean")).round(1).reset_index()
    day = g("exit_day")
    day["win %"] = (100 * day["wins"] / day["trades"]).round(1)
    day["market (avg stock day move %)"] = [round(100 * float(np.mean(mkt.get(d, [np.nan]))), 2) for d in day["exit_day"]]
    cl["hold bucket"] = pd.cut(cl["held_min"], [0, 15, 30, 60, 120, 390, 1e9], labels=["<=15m", "15-30m", "30-60m", "1-2h", "2h-1day", "overnight+"])
    hold = g("hold bucket")
    return {"By day (sell day)": day, "By entry 15m slot": g("entry_slot"), "By exit 15m slot": g("exit_slot"), "By hold time": hold,
            "Same-day vs overnight": g("same_day"), "By exit reason": g("why"), "By week": g("week"), "By stock": g("symbol").sort_values("net")}


def report(variants, out: dict, days, week_of, mkt, args) -> int:
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60, "display.max_rows", 200)
    summ = pd.DataFrame([summarize(v.name, out[v.name]) for v in variants if len(out[v.name])])
    print(summ.to_string(index=False))
    tag = f"_{args.tag}" if args.tag else ""
    path = bt.ROOT / "logs_excel" / f"sys3_instant_exit_month{tag}_{days[0]}_to_{days[-1]}.xlsx"
    perday = pd.DataFrame({d: {v.name: round(out[v.name][(~out[v.name]['open']) & (out[v.name]['exit_day'] == d)]['net'].sum()) for v in variants if len(out[v.name])}
                           for d in days}).T
    perday.index.name = "sell day"
    new = next(v for v in variants if v.name.startswith("C."))
    T = tables(out[new.name], days, mkt)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summ.to_excel(xw, sheet_name="Summary", index=False)
        perday.reset_index().to_excel(xw, sheet_name="Net by sell day, all variants", index=False)
        for name, t in T.items():
            t.to_excel(xw, sheet_name=name[:31], index=False)
        for v in variants:
            d = out[v.name]
            if len(d):
                cols = ["symbol", "entry_ts", "entry_px", "qty", "exit_ts", "exit_px", "why", "gross", "costs", "net", "net_slip", "net_if_intraday_rates", "held_min", "same_day",
                        "fast_in", "fast_out", "mfe", "mae", "entry_slot", "exit_slot", "week", "open"]
                d2 = d[cols].copy()
                d2["entry_ts"] = d2["entry_ts"].dt.tz_localize(None)
                d2["exit_ts"] = d2["exit_ts"].dt.tz_localize(None)
                d2.rename(columns={"fast_in": "1m3m5m10m at buy (B/R)", "fast_out": "1m3m5m10m at sell", "mfe": "best %", "mae": "worst %"}).to_excel(
                    xw, sheet_name=("T " + v.name.split(".")[0] + " " + v.name.split(". ", 1)[1])[:31].replace("/", "-").replace(":", ""), index=False)
    print("\nwritten:", path)
    for name, t in T.items():
        if name in ("By day (sell day)", "By hold time", "Same-day vs overnight", "By exit reason", "By entry 15m slot", "By exit 15m slot"):
            print(f"\n== {name} (variant C)")
            print(t.to_string(index=False))
    summ.to_csv(bt.ROOT / "logs_excel" / f"sys3_instant_summary{tag}.csv", index=False)
    for v in variants:
        if len(out[v.name]):
            out[v.name].drop(columns=["entry_ts", "exit_ts"]).to_pickle(bt.ROOT / "logs_excel" / f"_trades{tag}_{v.name.split('.')[0]}.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
