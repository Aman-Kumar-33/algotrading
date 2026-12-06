"""Daily-bar delivery research on 1996-2026 data (RESEARCH ONLY).  Protocol: logs_excel/research_daily_PROTOCOL_2026-11-28.md (fixed before any daily result was seen).

Decision at a day's close, fill at the NEXT open.  Delivery costs at Rs 1.5 lakh, slippage 0.05% a fill.  Daily P&L is marked to market so calendar-year and rolling
three-year results can be read straight off the P&L series.  Universe = today's NIFTY 50 constituents with data on each date (survivor-biased).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from types import SimpleNamespace

import numpy as np
import pandas as pd

import turn_signals as TS
from _bootstrap import init
import backtest_native_predicted_exit as bt
import research_swing as rs
from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm

ROOT = rs.ROOT
CLEAN = ROOT.parent / "backtest_data" / "clean" / "1d"
REGISTRY = ROOT / "logs_excel" / "research_registry.jsonl"
VALUE = 150_000.0
SLIP = 0.0005
PERIODS = {"DESIGN": ("1996-01-01", "2011-12-31"), "VALIDATE": ("2012-01-01", "2019-12-31"), "FINAL": ("2020-01-01", "2022-12-31"), "SEEN": ("2023-01-01", "2026-12-31")}


def wilder(a, n):
    return pd.Series(a).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


class Daily:
    def __init__(self):
        settings, _ = init("daily_lab")
        syms = bt.load_universe(settings, "nifty50")
        fr = {}
        for s in syms:
            p = CLEAN / f"{s}.parquet"
            if p.exists():
                d = pd.read_parquet(p)
                d["day"] = d["ts"].dt.tz_localize(None).dt.normalize()
                fr[s] = d.drop_duplicates("day").set_index("day")[["open", "high", "low", "close", "volume"]]
        self.syms = list(fr)
        self.dates = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in fr.values()])))
        self.n = len(self.dates)
        P = {k: pd.DataFrame({s: f[k] for s, f in fr.items()}).reindex(self.dates) for k in ("open", "high", "low", "close", "volume")}
        self.P = P
        c = P["close"]
        self.cf = c.ffill()
        ret = c.pct_change()
        ew = ret.mean(axis=1).fillna(0)
        self.ew = ew
        self.idx = (1 + ew).cumprod()
        self.regime = (self.idx > self.idx.ewm(span=200, adjust=False).mean()).to_numpy()
        self.F = {}
        f = self.F
        f["mom120"] = c / c.shift(120) - 1
        r60 = c / c.shift(60) - 1
        f["rs60"] = r60.sub(r60.mean(axis=1), axis=0)
        f["lowvol"] = -ret.rolling(60).std()
        f["rev5"] = -(c / c.shift(5) - 1)
        self.A = {}
        wk_key = pd.Series(self.dates.isocalendar().year.astype(int) * 100 + self.dates.isocalendar().week.astype(int), index=self.dates)
        wk_last = (wk_key != wk_key.shift(-1)).to_numpy()                 # last trading day of each ISO week
        for s in self.syms:
            cc = c[s].to_numpy(float)
            ok = ~np.isnan(cc)
            mac, sig, bull, below, cross = rs.macd_arrays(pd.Series(cc[ok]).to_numpy())
            def put(v, fill=False):
                out = np.full(self.n, fill, dtype=type(fill) if not isinstance(fill, bool) else bool)
                out[ok] = v
                return out
            A = {}
            A["cross"] = put(cross); A["below"] = put(below)
            # weekly MACD from the weekly closes (signal completes on the week's last trading day)
            idxs = np.flatnonzero(ok & wk_last)
            wmac, wsig, wbull, wbelow, wcross = rs.macd_arrays(cc[idxs]) if len(idxs) > 40 else (None,) * 5
            wc = np.zeros(self.n, bool); wb = np.zeros(self.n, bool)
            if wmac is not None:
                wc[idxs] = wcross; wb[idxs] = wbelow
            A["wcross"] = wc; A["wbelow"] = wb
            ser = pd.Series(cc)
            A["trend"] = (ser > ser.ewm(span=200, adjust=False).mean()).to_numpy() & ok
            d_ = np.diff(cc, prepend=cc[0]); d_ = np.nan_to_num(d_)
            rsi = 100 - 100 / (1 + wilder(np.clip(d_, 0, None), 14) / np.maximum(wilder(np.clip(-d_, 0, None), 14), 1e-9))
            A["rsi"] = (rsi >= 40) & (rsi <= 70) & ok
            v = P["volume"][s].to_numpy(float)
            A["vol"] = (v >= 1.2 * pd.Series(v).rolling(20).mean().shift(1).to_numpy()) & ok
            h, l = P["high"][s].to_numpy(float), P["low"][s].to_numpy(float)
            tr = np.nan_to_num(np.maximum(h - l, np.maximum(np.abs(h - np.r_[cc[0], cc[:-1]]), np.abs(l - np.r_[cc[0], cc[:-1]]))))
            A["atr"] = wilder(tr, 14)
            A["valid"] = ok
            self.A[s] = A
        self.sel_cache = {}
        self.turn_cache = {}

    def turn(self, s, cfg, which):
        """turn_signals on the stock's own (gap-free) daily close series, mapped back onto the common date index"""
        key = (s, which, tuple(sorted((k, v) for k, v in cfg.items() if k in ("entry", "ek", "ew", "elo", "em", "exit", "xk", "xw", "xhi", "once"))))
        if key not in self.turn_cache:
            ok = self.A[s]["valid"]
            shim = SimpleNamespace(sym=f"{s}_daily", c=self.P["close"][s].to_numpy(float)[ok])
            f = TS.entry(shim, None, dict(cfg, mode="deliv")) if which == "entry" else TS.exit(shim, cfg)
            out = np.zeros(self.n, bool)
            out[ok] = f
            self.turn_cache[key] = out
        return self.turn_cache[key]

    def sel(self, name, k):
        if name == "none":
            return None
        key = (name, k)
        if key not in self.sel_cache:
            sc = self.F[name]
            r = sc.rank(axis=1, ascending=False, method="first")
            self.sel_cache[key] = (r <= k) & sc.notna()
        return self.sel_cache[key]


def _cost(px, xpx, qty):
    return cm.round_trip_cost(px, xpx, qty, Side.BUY, Horizon.LONG_TERM).total


def run(D: Daily, cfg: dict, control: bool = False) -> dict:
    n = D.n
    pnl = np.zeros(n); expo = np.zeros(n); cost = np.zeros(n); slip = np.zeros(n)
    trades = []
    selfr = D.sel(*cfg.get("sel", ("none", 0)))
    ex_kind = cfg.get("exit", "macd")
    time_n = int(cfg.get("time", 0)); trail = float(cfg.get("trail", 0.0))
    gate = cfg.get("gate", "none")
    clock = (np.arange(n) % 21 == 0)
    for j, s in enumerate(D.syms):
        A = D.A[s]
        o = D.P["open"][s].to_numpy(float); c = D.P["close"][s].to_numpy(float)
        cf = D.cf[s].to_numpy(float)
        if control:
            ent = clock & A["valid"]
        elif cfg.get("entry", "macd") in TS.ENTRY_KINDS:
            ent = D.turn(s, cfg, "entry")
        elif cfg.get("entry", "macd") == "macd":
            ent = A["cross"].copy()
        else:
            ent = A["wcross"].copy()
        if gate in ("trend", "both"):
            ent &= A["trend"]
        if gate in ("regime", "both"):
            ent &= D.regime
        if gate == "rsi":
            ent &= A["rsi"]
        if gate == "vol":
            ent &= A["vol"]
        if selfr is not None:
            ent &= selfr[s].to_numpy()
        if ex_kind in TS.EXIT_KINDS:
            ex = D.turn(s, cfg, "exit")                                                      # early-exit signals (and the control uses the same exit)
        elif ex_kind == "macd":
            ex = A["below"] if cfg.get("entry", "macd") == "macd" else A["wbelow"]          # the control uses the SAME exit as the strategy
        elif ex_kind == "regime":
            ex = A["below"] | ~D.regime
        else:
            ex = np.zeros(n, bool)
        nxt = np.minimum.accumulate(np.where(ex, np.arange(n), n)[::-1])[::-1]
        cand = np.flatnonzero(ent)
        ci = 0
        dc = np.diff(cf, prepend=cf[0])
        while ci < len(cand):
            d = cand[ci]
            if d >= n - 2 or np.isnan(o[d + 1]):
                ci += 1
                continue
            e = d + 1
            px = o[e]
            qty = int(VALUE // px)
            if qty < 1:
                ci += 1
                continue
            K = int(nxt[e]) if nxt[e] < n else n
            if time_n:
                K = min(K, e + time_n - 1)
            if trail:
                top = min(K, n - 1)
                cs = cf[e:top + 1]
                lvl = np.maximum.accumulate(cs) - trail * A["atr"][e - 1]
                br = np.flatnonzero(cs < lvl)
                if len(br):
                    K = min(K, e + int(br[0]))
            is_open = K >= n - 1
            if is_open:
                x = n - 1; xpx = cf[-1]
            else:
                x = K + 1; xpx = o[x]
                if np.isnan(xpx):
                    x = K; xpx = cf[x]
            gross = (xpx - px) * qty
            cst = _cost(px, xpx, qty)
            sl = 2 * SLIP * qty * px
            # daily mark-to-market
            pnl[e] += (cf[e] - px) * qty
            if x > e + 1:
                pnl[e + 1:x] += dc[e + 1:x] * qty
            if x > e:
                pnl[x] += (xpx - cf[x - 1]) * qty if x > e + 0 else 0.0
            expo[e:x] += qty * px
            cost[x] += cst; slip[x] += sl
            trades.append((s, D.dates[e], D.dates[x], px, xpx, qty, gross, cst, gross - cst, gross - cst - sl, is_open))
            if is_open:
                break
            ci = int(np.searchsorted(cand, x, side="left"))
    T = pd.DataFrame(trades, columns=["symbol", "entry", "exit", "entry_px", "exit_px", "qty", "gross", "costs", "net", "net_slip", "open"])
    return dict(trades=T, pnl=pd.Series(pnl, index=D.dates), expo=pd.Series(expo, index=D.dates), cost=pd.Series(cost, index=D.dates), slip=pd.Series(slip, index=D.dates))


def evaluate(D: Daily, R: dict) -> dict:
    net = R["pnl"] - R["cost"]
    nets = net - R["slip"]
    out = {}
    T = R["trades"]
    for name, (a, b) in PERIODS.items():
        m = (D.dates >= a) & (D.dates <= b)
        if m.sum() == 0:
            continue
        yrs = pd.Series(D.dates[m]).dt.year.to_numpy()
        ex = R["expo"][m]
        avg = float(ex.mean()) if ex.mean() > 0 else np.nan
        years = max(1e-9, m.sum() / 250)
        by = pd.DataFrame({"y": yrs, "net": nets[m].to_numpy(), "ex": ex.to_numpy()}).groupby("y")
        yr = by.agg(net=("net", "sum"), ex=("ex", "mean"))
        yr["ret"] = yr["net"] / yr["ex"].replace(0, np.nan)
        ntr = int(((T["entry"] >= a) & (T["entry"] <= b)).sum()) if len(T) else 0
        out[name] = dict(n=ntr, net=round(float(net[m].sum())), net_slip=round(float(nets[m].sum())), ann_ret_on_deployed_pct=round(100 * float(nets[m].sum()) / avg / years, 2) if avg == avg else 0.0,
                         avg_deployed=round(avg) if avg == avg else 0, years_pos=int((yr["net"] > 0).sum()), years=len(yr), yearly={int(k): round(float(v)) for k, v in yr["net"].items()},
                         exposure_pct=round(100 * float((ex > 0).mean()), 1))
    return out


def roll3(D: Daily, R: dict, y0=2012, y1=2022) -> tuple[int, int]:
    nets = R["pnl"] - R["cost"] - R["slip"]
    ok = tot = 0
    for y in range(y0, y1 - 1):
        m = (D.dates.year >= y) & (D.dates.year <= y + 2)
        tot += 1
        ok += int(nets[m].sum() > 0)
    return ok, tot


def log(tag, cfg, m, passed=False):
    with open(REGISTRY, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), tag=tag, cfg=cfg, m=m, passed=passed, secs=0), default=str) + "\n")
