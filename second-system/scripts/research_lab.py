"""Strategy lab for the "MACD + other indicators + point-in-time stock selection" search (RESEARCH ONLY - nothing live is read or written).

A *config* (plain dict) describes one complete strategy:

    mode      "intra" (every position sold at the 15:00-bar close = 15:15, INTRADAY cost rates)  |  "deliv" (carried, DELIVERY cost rates)
    sel       stock selector name + K ("none" = all 50).  The stocks allowed for day D are ranked ONLY from data up to the close of day D-1.
    entry     15m MACD bull cross AND-ed with the gates in the config (rsi, mfi, vwap, volr, adx, hbull, dbull, e50, mkt, tmin/tmax, hj, gap, dayret)
    exit      "macd" (15m MACD below signal) | "hourly" (1h MACD below signal) | "none", plus stop_atr / trail_atr / tgt_atr / max_bars / max_days / minhold

Fills never use a price from before the decision: a decision on a bar is filled at the NEXT bar's open, or at the bar's own close when it is the 15:00 bar
(its close is the 15:15 price).  Costs are the systems' own cost model (delivery or intraday) at Rs 1.5 lakh a trade; the slippage column charges 0.03% a fill.

Every run is appended to logs_excel/research_registry.jsonl (config + per-window results) - the record of every backtest.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import research_swing as rs
import panel
import turn_signals as TS
from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm

ROOT = rs.ROOT
REGISTRY = ROOT / "logs_excel" / "research_registry.jsonl"
WIN = {"DEV": ("2023-10-03", "2025-06-30"), "VAL": ("2025-07-01", "2025-12-31"), "HOLD": ("2026-01-01", "2026-11-27")}
SLIP = 0.0003
VALUE = rs.TRADE_VALUE


def window_of(d) -> str:
    d = str(np.datetime64(d, "D"))
    for k, (a, b) in WIN.items():
        if a <= d <= b:
            return k
    return "other"


# ------------------------------------------------------------------------------------------------- features
def wilder(a: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(a).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


class X:
    """Per-stock extra arrays (all known at the close of the bar they sit on)."""

    def __init__(self, S: rs.Stock, df: pd.DataFrame, lab: "Lab"):
        c, h, l, o, v = S.c, S.h, S.l, S.o, df["volume"].to_numpy(float)
        n = S.n
        d = np.diff(c, prepend=c[0])
        self.rsi = 100 - 100 / (1 + wilder(np.clip(d, 0, None), 14) / np.maximum(wilder(np.clip(-d, 0, None), 14), 1e-9))
        tp = (h + l + c) / 3
        mf = tp * v
        up = np.where(np.diff(tp, prepend=tp[0]) > 0, mf, 0.0)
        dn = np.where(np.diff(tp, prepend=tp[0]) < 0, mf, 0.0)
        su, sd = pd.Series(up).rolling(14).sum().to_numpy(), pd.Series(dn).rolling(14).sum().to_numpy()
        self.mfi = 100 - 100 / (1 + su / np.maximum(sd, 1e-9))
        pdm = np.clip(np.diff(h, prepend=h[0]), 0, None)
        ndm = np.clip(-np.diff(l, prepend=l[0]), 0, None)
        pdm, ndm = np.where(pdm > ndm, pdm, 0.0), np.where(ndm > pdm, ndm, 0.0)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
        atr = np.maximum(wilder(tr, 14), 1e-9)
        pdi, ndi = 100 * wilder(pdm, 14) / atr, 100 * wilder(ndm, 14) / atr
        self.adx = wilder(100 * np.abs(pdi - ndi) / np.maximum(pdi + ndi, 1e-9), 14)
        self.volr = v / np.maximum(pd.Series(v).rolling(20).mean().to_numpy(), 1.0)
        day = pd.Series(S.day.astype("int64"))
        cv = pd.Series(tp * v).groupby(day).cumsum().to_numpy()
        vv = pd.Series(v).groupby(day).cumsum().to_numpy()
        self.vwap = np.where(vv > 0, cv / np.maximum(vv, 1.0), c)
        self.minute = (df["ts"].dt.hour * 60 + df["ts"].dt.minute).to_numpy()
        first = pd.Series(np.arange(n)).groupby(day).transform("min").to_numpy()
        self.day_open = o[first]
        self.dayret = c / self.day_open - 1
        pos = lab.pos[S.sym]
        prevclose = lab.prev("c", S.sym)
        self.gap = self.day_open / prevclose - 1
        self.hj = (np.diff(S.hist, prepend=S.hist[0])) / np.maximum(S.atr, 1e-9)
        self.atrp = S.atr / c
        # previous-day (known at yesterday's close) daily context
        self.prev_atr_d = lab.prev("atr_d", S.sym)
        self.prev_e50 = lab.prev("e50", S.sym)                 # close / EMA50 - 1
        self.prev_rsi14 = lab.prev("rsi14", S.sym)
        self.prev_d_bull = prev_day_value(S, S.x["d_bull"].astype(float)) > 0.5
        self.prev_h_bull = S.x["h_bull"]                       # hourly state as of this bar (completed bars only)
        # bar -> index of the first bar of its day / day ids
        self.day_id = np.cumsum(np.r_[0, (S.day[1:] != S.day[:-1]).astype(int)])
        self.day_first = np.flatnonzero(np.r_[True, S.day[1:] != S.day[:-1]])
        self.day_last = np.flatnonzero(S.last)


def prev_day_value(S: rs.Stock, arr: np.ndarray) -> np.ndarray:
    """value of `arr` at the last bar of the PREVIOUS session, for every bar of a session (nan for the first session)."""
    last_idx = np.flatnonzero(S.last)
    day_id = np.cumsum(np.r_[0, (S.day[1:] != S.day[:-1]).astype(int)])
    out = np.full(S.n, np.nan)
    ok = day_id > 0
    out[ok] = arr[last_idx[day_id[ok] - 1]]
    return out


class Lab:
    def __init__(self, limit: int | None = None, universe: str = "nifty50"):
        self.stocks = rs.load_stocks(limit, universe)
        self.pn = panel.build(self.stocks)
        c = self.pn["c"]
        self.idx = pd.DatetimeIndex(c.index)
        self.pos = {S.sym: self.idx.get_indexer(pd.DatetimeIndex(S.day)) for S in self.stocks}
        h, l, cc = self.pn["h"], self.pn["l"], self.pn["c"]
        tr = np.maximum(h - l, np.maximum((h - cc.shift(1)).abs(), (l - cc.shift(1)).abs()))
        self.daily = {"c": cc, "atr_d": tr.ewm(alpha=1 / 14, adjust=False).mean(), "e50": self.pn["feat"]["e50"], "rsi14": self.pn["feat"]["rsi14"]}
        ret = cc.pct_change()
        ew = ret.mean(axis=1).fillna(0)
        self.ew_idx = (1 + ew).cumprod()
        self.mkt_ok = {sp: (self.ew_idx > self.ew_idx.ewm(span=sp, adjust=False).mean()) for sp in (20, 50)}
        self.X: dict[str, X] = {}
        for S in self.stocks:
            df = rs.load_series(S.sym)
            assert len(df) == S.n
            self.X[S.sym] = X(S, df, self)
        self.sel_cache: dict = {}
        self.perf = None

    def prev(self, name: str, sym: str) -> np.ndarray:
        F = self.daily[name].shift(1)[sym].to_numpy()
        p = self.pos[sym]
        return F[p]

    def prevfeat(self, name: str, sym: str) -> np.ndarray:
        return self.pn["feat"][name].shift(1)[sym].to_numpy()[self.pos[sym]]

    def mkt_prev(self, span: int, sym: str) -> np.ndarray:
        s = self.mkt_ok[span].shift(1).fillna(False).astype(bool).to_numpy()
        return s[self.pos[sym]]

    # ---------------------------------------------------------------- stock selection (rank on yesterday's data only)
    def score(self, name: str) -> pd.DataFrame:
        f = self.pn["feat"]
        if name == "vol":
            return f["vol20"]
        if name == "rev1":
            return -f["r1"]
        if name == "rev3":
            return -f["r3"]
        if name == "revclv":
            return -f["clv"]
        if name == "mom20":
            return f["r20"]
        if name == "mom60":
            return f["r60"]
        if name == "rs20":
            return f["rs20"]
        if name == "trend":
            return f["e50"]
        if name == "lowvol":
            return -f["vol20"]
        if name == "volume":
            return f["volratio"]
        if name == "combo_vr":                       # volatile AND beaten down
            return f["vol20"].rank(axis=1) + (-f["r3"]).rank(axis=1)
        if name == "combo_vm":                       # volatile AND trending up
            return f["vol20"].rank(axis=1) + f["r20"].rank(axis=1)
        if name == "perf":
            return self.perf
        raise KeyError(name)

    def sel_frame(self, name: str, k: int) -> pd.DataFrame | None:
        if name == "none":
            return None
        key = (name, k)
        if key not in self.sel_cache:
            sc = self.score(name).shift(1)                     # ranks known at the close of D-1 decide day D
            r = sc.rank(axis=1, ascending=False, method="first")
            self.sel_cache[key] = (r <= k) & sc.notna()
        return self.sel_cache[key]

    def sel_mask(self, name: str, k: int, sym: str) -> np.ndarray | None:
        fr = self.sel_frame(name, k)
        if fr is None:
            return None
        return fr[sym].to_numpy()[self.pos[sym]]

    def selected_table(self, name: str, k: int) -> pd.DataFrame:
        fr = self.sel_frame(name, k)
        rows = []
        for d, row in fr.iterrows():
            rows.append(dict(day=d.date(), stocks=",".join(row.index[row.to_numpy()])))
        return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- simulation
def entry_array(S: rs.Stock, x: X, lab: Lab, cfg: dict, selmask) -> np.ndarray:
    kind = cfg.get("entry", "macd")
    if kind in TS.ENTRY_KINDS:                                                                                      # early-entry (turning-point) signals
        a = TS.entry(S, x, cfg)
    else:
        a = S.cross.copy() if kind == "macd" else (x.minute == cfg.get("clock", 615)).copy()      # "clock" = a time-of-day entry, no MACD (control)
    if cfg["mode"] == "intra":
        a &= ~S.last
    a &= (x.minute >= cfg.get("tmin", 0)) & (x.minute <= cfg.get("tmax", 9999))
    if "rsi" in cfg:
        a &= (x.rsi >= cfg["rsi"][0]) & (x.rsi <= cfg["rsi"][1])
    if "mfi" in cfg:
        a &= x.mfi >= cfg["mfi"]
    if cfg.get("vwap"):
        a &= S.c > x.vwap
    if "volr" in cfg:
        a &= x.volr >= cfg["volr"]
    if "adx" in cfg:
        a &= x.adx >= cfg["adx"]
    if cfg.get("hbull"):
        a &= x.prev_h_bull
    if cfg.get("dbull"):
        a &= x.prev_d_bull
    if "e50" in cfg:
        a &= x.prev_e50 >= cfg["e50"]
    if "mkt" in cfg:
        a &= lab.mkt_prev(cfg["mkt"], S.sym)
    if "hj" in cfg:
        a &= x.hj >= cfg["hj"]
    if "depth" in cfg:                                                  # stretched: the close is >= `depth` ATRs under its last-two-sessions high
        a &= TS.depth(S, cfg["depth"])
    if "vdev" in cfg:                                                   # stretched: the close is >= `vdev` below the session VWAP
        a &= S.c <= x.vwap * (1 - cfg["vdev"])
    if "gap" in cfg:
        a &= (x.gap >= cfg["gap"][0]) & (x.gap <= cfg["gap"][1])
    if "dayret" in cfg:
        a &= (x.dayret >= cfg["dayret"][0]) & (x.dayret <= cfg["dayret"][1])
    if "rsid" in cfg:
        a &= (x.prev_rsi14 >= cfg["rsid"][0]) & (x.prev_rsi14 <= cfg["rsid"][1])
    if selmask is not None:
        a &= selmask
    return a


def exit_array(S: rs.Stock, cfg: dict) -> np.ndarray:
    kind = cfg.get("exit", "macd")
    if kind == "macd":
        ex = S.below.copy()
    elif kind in TS.EXIT_KINDS:
        ex = TS.exit(S, cfg)
    elif kind == "hourly":
        ex = S.x["h_below"] & S.x["h_done"]
    else:
        ex = np.zeros(S.n, bool)
    if cfg["mode"] == "intra":
        ex = ex | S.last
    return ex


def _cost(px, xpx, qty, intra):
    return cm.round_trip_cost(px, xpx, qty, Side.BUY, Horizon.INTRADAY if intra else Horizon.LONG_TERM).total


def simulate_stock(S: rs.Stock, x: X, lab: Lab, cfg: dict, selmask) -> list[dict]:
    n = S.n
    intra = cfg["mode"] == "intra"
    ent = entry_array(S, x, lab, cfg, selmask)
    ex = exit_array(S, cfg)
    idxs = np.arange(n)
    nxt = np.minimum.accumulate(np.where(ex, idxs, n)[::-1])[::-1]          # next rule-exit bar at or after p
    minhold = int(cfg.get("minhold", 0))
    stop_atr, trail_atr, tgt_atr = cfg.get("stop_atr", 0.0), cfg.get("trail_atr", 0.0), cfg.get("tgt_atr", 0.0)
    max_bars, max_days = int(cfg.get("max_bars", 0)), int(cfg.get("max_days", 0))
    atr_basis = cfg.get("atr", "15m")
    rows = []
    i = 1
    cand = np.flatnonzero(ent)
    ci = 0
    while ci < len(cand):
        i = cand[ci]
        if i >= n - 1:
            break
        fnow = S.fnow[i]
        f = i if fnow else i + 1
        px = S.c[i] if fnow else S.o[i + 1]
        qty = int(VALUE // px)
        if qty < 1:
            ci += 1
            continue
        start = i + 1
        d0 = x.day_id[f]
        # decision-bar candidates for a "rule" exit
        first_ok = start
        if minhold:
            nd = d0 + minhold
            first_ok = x.day_first[nd] if nd < len(x.day_first) else n
        E = nxt[min(max(first_ok, start), n - 1)] if first_ok < n else n
        if max_bars:
            E = min(E, start + max_bars - 1)
        if max_days:
            nd = d0 + max_days
            if nd < len(x.day_last):
                E = min(E, x.day_last[nd])
        reason = "rule"
        open_end = False
        if E >= n:
            E = n - 1
            open_end = True
        a = (S.atr[i] if atr_basis == "15m" else (x.prev_atr_d[i] if not np.isnan(x.prev_atr_d[i]) else S.atr[i] * 5))
        kk = None
        if (stop_atr or trail_atr or tgt_atr) and E >= start:
            lo, hi = S.l[start:E + 1], S.h[start:E + 1]
            lvl = np.full(E - start + 1, -np.inf)
            if stop_atr:
                lvl = np.maximum(lvl, px - stop_atr * a)
            if trail_atr:
                rm = np.maximum.accumulate(hi)
                prior = np.r_[px, np.maximum(px, rm[:-1])]
                lvl = np.maximum(lvl, prior - trail_atr * a)
            hit_s = np.flatnonzero(lo <= lvl)
            ks = hit_s[0] if len(hit_s) else None
            kt = None
            if tgt_atr:
                hit_t = np.flatnonzero(hi >= px + tgt_atr * a)
                kt = hit_t[0] if len(hit_t) else None
            if ks is not None and (kt is None or ks <= kt):
                kk = start + ks
                xpx = min(S.o[kk], lvl[ks])
                reason = "stop" if not trail_atr else "trail"
                evt = kk
            elif kt is not None:
                kk = start + kt
                xpx = max(S.o[kk], px + tgt_atr * a)
                reason = "target"
                evt = kk
        if kk is None:
            evt = E
            if open_end:
                xpx, reason = S.c[-1], "open"
                kfill = n - 1
            elif S.fnow[E] or E + 1 >= n:
                xpx, kfill = S.c[E], E
            else:
                xpx, kfill = S.o[E + 1], E + 1
        else:
            kfill = kk
        gross = (xpx - px) * qty
        cost = _cost(px, xpx, qty, intra)
        q15 = pd.Timedelta(minutes=15)
        t_in = S.ts.iloc[f] + (q15 if fnow else pd.Timedelta(0))                                  # a fill at a bar's CLOSE happens 15 minutes after its start
        at_close = kk is None and (open_end or S.fnow[E] or E + 1 >= n)
        t_out = S.ts.iloc[kfill] + (q15 if at_close else pd.Timedelta(0))                          # stop/target fills happen inside the bar: shown at the bar start
        rows.append(dict(symbol=S.sym, sig_i=int(i), entry_ts=t_in, entry_day=S.day[f], entry_px=px, exit_ts=t_out, exit_day=S.day[kfill], exit_px=xpx,
                         qty=qty, gross=gross, costs=cost, net=gross - cost, net_slip=gross - cost - 2 * SLIP * qty * px, why=reason, open=open_end,
                         days=int((S.day[kfill] - S.day[f]).astype(int)), bars=int(kfill - f), invested=qty * px))
        if open_end:
            break
        ci = np.searchsorted(cand, evt + 1, side="left")
    return rows


def run(lab: Lab, cfg: dict) -> pd.DataFrame:
    rows = []
    name, k = cfg.get("sel", ("none", 0))
    for S in lab.stocks:
        rows += simulate_stock(S, lab.X[S.sym], lab, cfg, lab.sel_mask(name, k, S.sym))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- metrics + registry
def metrics(df: pd.DataFrame) -> dict:
    out = {}
    if df.empty:
        return out
    df = df.copy()
    df["win"] = df["entry_day"].map(window_of)
    for w in ["DEV", "VAL", "HOLD"]:
        d = df[df["win"] == w]
        if len(d) == 0:
            out[w] = dict(n=0, net=0, net_slip=0, per=0, gross=0, cost=0, wins=0, mpos=0, mn=0, t=0)
            continue
        mon = d.groupby(pd.to_datetime(d["entry_day"]).dt.to_period("M"))["net"].sum()
        sd = d["net"].std()
        out[w] = dict(n=len(d), net=round(d["net"].sum()), net_slip=round(d["net_slip"].sum()), per=round(d["net"].mean(), 1), gross=round(d["gross"].mean(), 1),
                      cost=round(d["costs"].mean(), 1), wins=round(100 * (d["net"] > 0).mean(), 1), mpos=int((mon > 0).sum()), mn=len(mon),
                      t=round(d["net"].mean() / (sd / np.sqrt(len(d))), 2) if sd > 0 else 0.0)
    return out


def passes(m: dict) -> bool:
    try:
        return all(m[w]["n"] >= 100 and m[w]["net_slip"] > 0 for w in ("DEV", "VAL", "HOLD")) and \
               sum(m[w]["mpos"] for w in m) / max(1, sum(m[w]["mn"] for w in m)) >= 0.6
    except KeyError:
        return False


def log(cfg: dict, m: dict, tag: str, secs: float) -> None:
    REGISTRY.parent.mkdir(exist_ok=True)
    with open(REGISTRY, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), tag=tag, cfg=cfg, m=m, passed=passes(m), secs=round(secs, 1)), default=str) + "\n")


def evaluate(lab: Lab, cfg: dict, tag: str = "") -> tuple[dict, pd.DataFrame]:
    t = time.time()
    df = run(lab, cfg)
    m = metrics(df)
    log(cfg, m, tag, time.time() - t)
    return m, df


def line(cfg: dict, m: dict) -> str:
    s = []
    for w in ("DEV", "VAL", "HOLD"):
        if w in m:
            s.append(f"{w}: n={m[w]['n']:>5} per={m[w]['per']:>7} gross={m[w]['gross']:>6} NET={m[w]['net']:>9} slip={m[w]['net_slip']:>9} m+={m[w]['mpos']}/{m[w]['mn']}")
    return " | ".join(s)
