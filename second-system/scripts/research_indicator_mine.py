"""BROAD indicator search for the PEAK (exit) and TROUGH (entry) of a Sys3-style 15m MACD trade (RESEARCH ONLY - nothing live is touched).  2026-12-01.

Protocol (fixed before looking at results):
  * ~110 indicator series (momentum, trend, volatility, volume, candle, relative-strength families, several parameter sets), each turned into 6 events:
      z>1.5 cross up | z falls back <=1.5 | z<-1.5 cross down | z rises back >=-1.5 | series crosses above its EMA9 | below its EMA9      (z = 100-bar z-score)
  * Outcome = forward return of a fill at the NEXT bar's open, to the close k bars later (k=2,4,8), same day.  Control = same-day mean over the whole population.
      EXIT population = bars inside a Sys3 position (15m MACD above signal, not the cross bar);  ENTRY population = bear-phase bars (MACD below signal).
  * SELECTION uses the DEV window only (2023-10..2025-06), on k=8 (t-stat of the day-matched difference).  CONFIRMATION uses VAL (2025-07..12) and HOLD (2026-01..11)
    which were never used to choose.  Same procedure on a PLACEBO (each stock's events rolled by a random number of bars) shows how many survivors luck alone gives.
  * Combos: pairs of the top DEV events (A and B within 3 bars), selected on DEV, confirmed the same way.  LightGBM on all z-values: train DEV, score VAL/HOLD.
  * Survivors get an end-to-end Sys3 trade simulation (native entry; exit = first of native exit / indicator signal), delivery costs, per window.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_swing as rs  # noqa: E402
from backend.core.models import Horizon, Side  # noqa: E402
from backend.execution import cost_model as cm  # noqa: E402

WIN = {"DEV": ("2023-10-03", "2025-06-30"), "VAL": ("2025-07-01", "2025-12-31"), "HOLD": ("2026-01-01", "2026-11-30")}
KS = (2, 4, 8)
SEL_K = 8
RNG = np.random.default_rng(20261201)
OUT = Path(rs.ROOT) / "logs_excel"


# ------------------------------------------------------------------------------------------------ indicator library
def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def wil(a, n):
    return pd.Series(a).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def sma(a, n):
    return pd.Series(a).rolling(n).mean().to_numpy()


def rstd(a, n):
    return pd.Series(a).rolling(n).std().to_numpy()


def rmax(a, n):
    return pd.Series(a).rolling(n).max().to_numpy()


def rmin(a, n):
    return pd.Series(a).rolling(n).min().to_numpy()


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    return 100 - 100 / (1 + wil(np.clip(d, 0, None), n) / np.maximum(wil(np.clip(-d, 0, None), n), 1e-12))


def linreg_slope(c, n):
    x = np.arange(n) - (n - 1) / 2
    w = x / (x ** 2).sum()
    s = np.convolve(c, w[::-1], mode="full")[: len(c)]
    s[: n - 1] = np.nan
    return s / c


def series_library(df: pd.DataFrame, S: rs.Stock, mkt: np.ndarray) -> dict[str, np.ndarray]:
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = df["volume"].to_numpy(float)
    day = S.day
    n = len(c)
    P: dict[str, np.ndarray] = {}
    ret1 = np.r_[0.0, c[1:] / c[:-1] - 1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - sh(c)), np.abs(l - sh(c))))
    tr[0] = h[0] - l[0]
    # momentum / oscillators
    for k in (5, 7, 14, 21):
        P[f"rsi{k}"] = rsi(c, k)
    for k in (5, 9, 14, 21):
        hh, ll = rmax(h, k), rmin(l, k)
        K = (c - ll) / np.maximum(hh - ll, 1e-12) * 100
        P[f"stochK{k}"] = K
        P[f"stochD{k}"] = sma(K, 3)
    r14 = rsi(c, 14)
    P["stochrsi14"] = (r14 - rmin(r14, 14)) / np.maximum(rmax(r14, 14) - rmin(r14, 14), 1e-12)
    tp = (h + l + c) / 3
    for k in (14, 20, 40):
        P[f"cci{k}"] = (tp - sma(tp, k)) / np.maximum(0.015 * pd.Series(np.abs(tp - sma(tp, k))).rolling(k).mean().to_numpy(), 1e-12)
    mf = tp * v
    dtp = np.diff(tp, prepend=tp[0])
    for k in (7, 14, 21):
        pos = pd.Series(np.where(dtp > 0, mf, 0)).rolling(k).sum().to_numpy()
        neg = pd.Series(np.where(dtp < 0, mf, 0)).rolling(k).sum().to_numpy()
        P[f"mfi{k}"] = 100 - 100 / (1 + pos / np.maximum(neg, 1e-9))
    for k in (1, 3, 5, 10, 20):
        P[f"roc{k}"] = c / sh(c, k) - 1
    d = np.diff(c, prepend=c[0])
    up, dn = pd.Series(np.clip(d, 0, None)).rolling(14).sum().to_numpy(), pd.Series(np.clip(-d, 0, None)).rolling(14).sum().to_numpy()
    P["cmo14"] = (up - dn) / np.maximum(up + dn, 1e-12)
    e1 = ema(ema(ema(np.log(c), 15), 15), 15)
    P["trix15"] = e1 - sh(e1)
    for a, b in ((12, 26), (5, 13), (8, 17)):
        P[f"ppo{a}_{b}"] = (ema(c, a) - ema(c, b)) / ema(c, b)
    mp = (h + l) / 2
    P["ao"] = (sma(mp, 5) - sma(mp, 34)) / c
    bp = c - np.minimum(l, sh(c))
    avg = lambda k: pd.Series(bp).rolling(k).sum().to_numpy() / np.maximum(pd.Series(tr).rolling(k).sum().to_numpy(), 1e-12)
    P["uo"] = (4 * avg(7) + 2 * avg(14) + avg(28)) / 7
    P["tsi"] = ema(ema(d, 25), 13) / np.maximum(ema(ema(np.abs(d), 25), 13), 1e-12)
    # trend
    up_m = h - sh(h)
    dn_m = sh(l) - l
    pdm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    mdm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    atr14 = wil(tr, 14)
    pdi, mdi = 100 * wil(pdm, 14) / np.maximum(atr14, 1e-12), 100 * wil(mdm, 14) / np.maximum(atr14, 1e-12)
    P["pdi14"], P["mdi14"], P["di_diff14"] = pdi, mdi, pdi - mdi
    P["adx14"] = wil(100 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-12), 14)
    for k in (14, 25):
        ia = pd.Series(h).rolling(k + 1).apply(lambda x: k - np.argmax(x), raw=True).to_numpy() if False else None
        hi_i = pd.Series(h).rolling(k + 1).apply(np.argmax, raw=True).to_numpy()
        lo_i = pd.Series(l).rolling(k + 1).apply(np.argmin, raw=True).to_numpy()
        P[f"aroon{k}"] = (hi_i - lo_i) / k * 100
    for k in (5, 10, 20, 50, 100):
        P[f"dist_ema{k}"] = c / ema(c, k) - 1
    for k in (5, 10, 20):
        e = ema(c, k)
        P[f"slope_ema{k}"] = e / sh(e) - 1
    for k in (10, 20):
        P[f"linreg{k}"] = linreg_slope(c, k)
    P["ema5_20"] = ema(c, 5) / ema(c, 20) - 1
    mac, sig, *_ = rs.macd_arrays(c)
    P["macd_line"] = mac / c
    P["macd_hist"] = (mac - sig) / c
    P["macd_hist_d"] = np.r_[0, np.diff(mac - sig)] / c
    for a, b, s_ in ((5, 35, 5), (8, 17, 9), (19, 39, 9)):
        m_ = ema(c, a) - ema(c, b)
        P[f"macd{a}_{b}_hist"] = (m_ - ema(m_, s_)) / c
    # volatility
    for k in (10, 20, 50):
        ma_, sd_ = sma(c, k), rstd(c, k)
        P[f"bbpb{k}"] = (c - (ma_ - 2 * sd_)) / np.maximum(4 * sd_, 1e-12)
    P["bbw20"] = 4 * rstd(c, 20) / sma(c, 20)
    for k in (7, 14, 28):
        P[f"atrp{k}"] = wil(tr, k) / c
    P["kc_pos"] = (c - ema(c, 20)) / np.maximum(wil(tr, 10), 1e-12)
    for k in (10, 20, 55):
        hh, ll = rmax(h, k), rmin(l, k)
        P[f"donch{k}"] = (c - ll) / np.maximum(hh - ll, 1e-12)
    P["range_z"] = (tr - sma(tr, 20)) / np.maximum(rstd(tr, 20), 1e-12)
    P["tr_atr"] = tr / np.maximum(atr14, 1e-12)
    for k in (10, 20):
        P[f"retstd{k}"] = rstd(ret1, k)
    # volume
    for k in (20, 50):
        P[f"vol_z{k}"] = (v - sma(v, k)) / np.maximum(rstd(v, k), 1e-9)
    obv = np.cumsum(np.sign(d) * v)
    P["obv_d20"] = (obv - sh(obv, 20)) / np.maximum(sma(v, 20) * 20, 1e-9)
    clv = ((c - l) - (h - c)) / np.maximum(h - l, 1e-12)
    for k in (10, 20):
        P[f"cmf{k}"] = pd.Series(clv * v).rolling(k).sum().to_numpy() / np.maximum(pd.Series(v).rolling(k).sum().to_numpy(), 1e-9)
    fi = d * v
    P["force2"], P["force13"] = ema(fi, 2) / np.maximum(sma(v, 20) * c, 1e-9), ema(fi, 13) / np.maximum(sma(v, 20) * c, 1e-9)
    emv = ((h + l) / 2 - sh((h + l) / 2)) / np.maximum(v / np.maximum(h - l, 1e-12) / 1e6, 1e-12)
    P["eom14"] = sma(emv, 14) / c
    vtp = pd.Series(tp * v).groupby(day).cumsum().to_numpy() / np.maximum(pd.Series(v).groupby(day).cumsum().to_numpy(), 1)
    P["vwap_dist"] = c / vtp - 1
    P["vwap_dist_z"] = P["vwap_dist"] / np.maximum(rstd(P["vwap_dist"], 100), 1e-9)
    P["vpt"] = np.cumsum(ret1 * v) / np.maximum(sma(v, 20) * 20, 1e-9)
    P["adl_d"] = (np.cumsum(clv * v) - sh(np.cumsum(clv * v), 20)) / np.maximum(sma(v, 20) * 20, 1e-9)
    upv = pd.Series(np.where(d > 0, v, 0)).rolling(10).sum().to_numpy()
    dnv = pd.Series(np.where(d < 0, v, 0)).rolling(10).sum().to_numpy()
    P["updown_vol10"] = (upv - dnv) / np.maximum(upv + dnv, 1e-9)
    # candle
    rg = np.maximum(h - l, 1e-12)
    P["body"] = (c - o) / rg
    P["upper_wick"] = (h - np.maximum(c, o)) / rg
    P["lower_wick"] = (np.minimum(c, o) - l) / rg
    P["close_pos"] = (c - l) / rg
    P["gap"] = o / sh(c) - 1
    P["ret1"], P["ret3"] = ret1, c / sh(c, 3) - 1
    ups = (d > 0).astype(float)
    run = np.zeros(n)
    for i in range(1, n):
        run[i] = run[i - 1] + 1 if ups[i] else 0
    P["up_run"] = run
    gday = pd.Series(np.arange(n)).groupby(day).transform("min").to_numpy()
    dopen = o[gday]
    P["day_ret"] = c / dopen - 1
    dhi = pd.Series(h).groupby(day).cummax().to_numpy()
    dlo = pd.Series(l).groupby(day).cummin().to_numpy()
    P["from_day_high"], P["from_day_low"] = c / dhi - 1, c / dlo - 1
    P["day_range_atr"] = (dhi - dlo) / np.maximum(atr14, 1e-12)
    # relative strength to the equal-weight market
    mk = np.r_[0.0, mkt[1:] / mkt[:-1] - 1]
    for k in (5, 20):
        P[f"rs{k}"] = (c / sh(c, k) - 1) - (mkt / sh(mkt, k) - 1)
    P["beta_resid"] = ret1 - mk
    return P


def zscore(a, n=100):
    s = pd.Series(a)
    return ((s - s.rolling(n).mean()) / s.rolling(n).std().replace(0, np.nan)).to_numpy()


def events_from(P: dict[str, np.ndarray]):
    names, cols = [], []
    warm = np.arange(len(next(iter(P.values())))) < 160
    for nm, s in P.items():
        s = np.where(np.isfinite(s), s, np.nan)
        z = np.nan_to_num(zscore(s), nan=0.0)
        pz = sh(z)
        pz = np.nan_to_num(pz, nan=0.0)
        e9 = ema(np.nan_to_num(s, nan=np.nanmedian(s) if np.isfinite(s).any() else 0.0), 9)
        s0 = np.nan_to_num(s, nan=0.0)
        ev = {
            "hi_x": (z > 1.5) & (pz <= 1.5),
            "hi_back": (z <= 1.5) & (pz > 1.5),
            "lo_x": (z < -1.5) & (pz >= -1.5),
            "lo_back": (z >= -1.5) & (pz < -1.5),
            "xup_ema9": (s0 > e9) & (sh(s0) <= sh(e9)),
            "xdn_ema9": (s0 < e9) & (sh(s0) >= sh(e9)),
        }
        for en, a in ev.items():
            names.append(f"{nm}:{en}")
            cols.append(np.asarray(a, bool) & ~warm)
    return names, np.stack(cols, axis=1)


# ------------------------------------------------------------------------------------------------ accumulation
class Accum:
    def __init__(self, nev: int, ndays: int):
        self.S = {(p, k): np.zeros((nev + 1, ndays)) for p in ("EXIT", "ENTRY") for k in KS}
        self.C = {(p, k): np.zeros((nev + 1, ndays)) for p in ("EXIT", "ENTRY") for k in KS}

    def add(self, E: np.ndarray, pops: dict, fk: dict, starts: np.ndarray, gidx: np.ndarray):
        Ef = np.concatenate([np.ones((E.shape[0], 1), np.float32), E.astype(np.float32)], axis=1)       # col 0 = base
        for (p, k), mask in pops.items():
            f = fk[k]
            valid = mask & ~np.isnan(f)
            W = Ef * valid[:, None]
            fz = np.where(valid, f, 0.0).astype(np.float32)
            self.C[(p, k)][:, gidx] += np.add.reduceat(W, starts, axis=0).T
            self.S[(p, k)][:, gidx] += np.add.reduceat(W * fz[:, None], starts, axis=0).T


def stats(acc: Accum, dwin: np.ndarray, names: list[str]) -> pd.DataFrame:
    rows = []
    for (p, k), Sm in acc.S.items():
        Cm = acc.C[(p, k)]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = Sm / Cm
        base = mean[0]
        for ei, nm in enumerate(names, start=1):
            d = mean[ei] - base
            ok = (Cm[ei] > 0) & (Cm[0] > 0)
            row = {"pop": p, "k": k, "ev": nm}
            for w in ("DEV", "VAL", "HOLD", "VALHOLD", "ALL"):
                sel = ok & (np.isin(dwin, ["VAL", "HOLD"]) if w == "VALHOLD" else (np.ones_like(ok) if w == "ALL" else dwin == w))
                x = d[sel]
                nn = int(Cm[ei][sel].sum())
                if len(x) < 5:
                    row.update({f"{w}_d": np.nan, f"{w}_t": np.nan, f"{w}_n": nn, f"{w}_m": np.nan})
                    continue
                row[f"{w}_d"] = x.mean()
                row[f"{w}_t"] = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)) + 1e-12)
                row[f"{w}_n"] = nn
                row[f"{w}_m"] = float(np.nansum(Sm[ei][sel]) / max(Cm[ei][sel].sum(), 1))
            rows.append(row)
    return pd.DataFrame(rows)


def select_confirm(T: pd.DataFrame, top: int = 40, min_n: int = 500) -> pd.DataFrame:
    """Pick on DEV (k=SEL_K), confirm on VAL & HOLD."""
    out = []
    for pop, sign in (("EXIT", -1), ("ENTRY", +1)):
        g = T[(T["pop"] == pop) & (T["k"] == SEL_K) & (T["DEV_n"] >= min_n)].copy()
        g["rank_t"] = sign * g["DEV_t"]
        g = g.sort_values("rank_t", ascending=False).head(top)
        g["confirmed"] = (sign * g["VAL_d"] >= 0.03) & (sign * g["HOLD_d"] >= 0.03) & (sign * g["VALHOLD_t"] >= 2.5)
        out.append(g)
    return pd.concat(out)


def fwd_and_pops(S):
    c, o, day = S.c, S.o, S.day
    nxt_o = np.r_[o[1:], np.nan]
    same1 = np.r_[day[1:] == day[:-1], False]
    fk = {}
    for k in KS:
        ck = np.r_[c[k:], np.full(k, np.nan)]
        samek = np.r_[day[k:] == day[:-k], np.zeros(k, bool)]
        fk[k] = np.where(same1 & samek, (ck / nxt_o - 1) * 100, np.nan)
    return fk, S.bull & ~S.cross, S.below


# ------------------------------------------------------------------------------------------------ main
def main():
    t0 = time.time()
    stocks = rs.load_stocks(None, "nifty50")
    dfs = {S.sym: rs.load_series(S.sym) for S in stocks}
    alld = sorted(set().union(*[set(pd.Series(S.day).astype(str).unique()) for S in stocks]))
    udays = np.array(alld)
    dwin = np.array(["other"] * len(udays), dtype=object)
    for w, (a, b) in WIN.items():
        dwin[(udays >= a) & (udays <= b)] = w
    closes = pd.concat({S.sym: pd.Series(S.c / S.c[0], index=pd.to_datetime(S.ts, utc=True)) for S in stocks}, axis=1).sort_index().ffill()
    mk_all = closes.mean(axis=1)
    MKT = {S.sym: mk_all.reindex(pd.to_datetime(S.ts, utc=True)).to_numpy() for S in stocks}
    DAYINFO = {}
    for S in stocks:
        ds = pd.Series(S.day).astype(str).to_numpy()
        st = np.r_[0, np.flatnonzero(ds[1:] != ds[:-1]) + 1]
        DAYINFO[S.sym] = (ds, st, np.searchsorted(udays, ds[st]))
    print("market proxy built", flush=True)

    names = None
    real, plac = None, None
    Z_rows, Y_rows, META = [], [], []
    EV_STORE = {}
    for si, S in enumerate(stocks):
        df = dfs[S.sym]
        P = series_library(df, S, MKT[S.sym])
        nm, E = events_from(P)
        if names is None:
            names = nm
            real, plac = Accum(len(names), len(udays)), Accum(len(names), len(udays))
            print(f"{len(P)} indicator series -> {len(names)} events", flush=True)
        fk, in_trade, bear = fwd_and_pops(S)
        pops = {(p, k): (in_trade if p == "EXIT" else bear) for p in ("EXIT", "ENTRY") for k in KS}
        _, st_, gi_ = DAYINFO[S.sym]
        real.add(E, pops, fk, st_, gi_)
        plac.add(np.roll(E, int(RNG.integers(2000, 15000)), axis=0), pops, fk, st_, gi_)
        EV_STORE[S.sym] = np.packbits(E, axis=0)
        # model data (every 2nd bar of DEV, every bar of VAL/HOLD later) - z of every series at that bar
        Zm = np.stack([np.nan_to_num(zscore(P[k_]), nan=0.0) for k_ in P], axis=1).astype(np.float32)
        Z_rows.append(Zm)
        Y_rows.append(np.stack([fk[4], fk[8]], axis=1).astype(np.float32))
        META.append(np.stack([in_trade, bear], axis=1))
        if si % 10 == 0:
            print(f"  stock {si + 1}/{len(stocks)} done ({time.time() - t0:.0f}s)", flush=True)
    series_names = list(P.keys())

    T_real, T_plac = stats(real, dwin, names), stats(plac, dwin, names)
    SC = select_confirm(T_real)
    SP = select_confirm(T_plac)
    print("\n================ SINGLE EVENTS (picked on DEV k=8, confirmed on VAL+HOLD) ================")
    show = ["pop", "ev", "DEV_d", "DEV_t", "VAL_d", "HOLD_d", "VALHOLD_t", "DEV_n", "confirmed"]
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", lambda v: f"{v:,.3f}", "display.max_rows", 500)
    for pop in ("EXIT", "ENTRY"):
        g = SC[SC["pop"] == pop]
        print(f"\n{pop}: top 40 on DEV -> confirmed {int(g.confirmed.sum())}   (PLACEBO confirmed: {int(SP[SP['pop'] == pop].confirmed.sum())})")
        print(g[show].head(15).to_string(index=False))
    T_real.to_csv(OUT / "research_indicator_mine_singles_2026-12-01.csv", index=False)

    # ------------------------------------------------------------ pairs
    print("\n================ PAIRS (A and B within 3 bars) ================", flush=True)
    pair_best = {}
    for pop in ("EXIT", "ENTRY"):
        tops = SC[SC["pop"] == pop]["ev"].head(25).tolist()
        idx = [names.index(x) for x in tops]
        pnames = [(tops[i], tops[j]) for i in range(len(tops)) for j in range(i + 1, len(tops)) if tops[i].split(":")[0] != tops[j].split(":")[0]]
        accR, accP = Accum(len(pnames), len(udays)), Accum(len(pnames), len(udays))
        for S in stocks:
            E = np.unpackbits(EV_STORE[S.sym], axis=0)[:S.n].astype(bool)
            sub = E[:, idx]
            w3 = np.stack([pd.Series(sub[:, j]).rolling(3, min_periods=1).max().to_numpy().astype(bool) for j in range(sub.shape[1])], axis=1)
            cols = []
            for a_, b_ in pnames:
                ia, ib = tops.index(a_), tops.index(b_)
                cols.append((sub[:, ia] & w3[:, ib]) | (sub[:, ib] & w3[:, ia]))
            PE = np.stack(cols, axis=1)
            fk, in_trade, bear = fwd_and_pops(S)
            pops = {(pp, k): (in_trade if pp == "EXIT" else bear) for pp in ("EXIT", "ENTRY") for k in KS}
            _, st_, gi_ = DAYINFO[S.sym]
            accR.add(PE, pops, fk, st_, gi_)
            accP.add(np.roll(PE, int(RNG.integers(2000, 15000)), axis=0), pops, fk, st_, gi_)
        PT = stats(accR, dwin, ["&".join(p) for p in pnames])
        PTp = stats(accP, dwin, ["&".join(p) for p in pnames])
        PT = PT[PT["pop"] == pop]
        PTp = PTp[PTp["pop"] == pop]
        SCp, SPp = select_confirm(PT, top=25, min_n=300), select_confirm(PTp, top=25, min_n=300)
        SCp, SPp = SCp[SCp["pop"] == pop], SPp[SPp["pop"] == pop]
        print(f"\n{pop} pairs: {len(pnames)} tested, top 25 on DEV -> confirmed {int(SCp.confirmed.sum())} (PLACEBO confirmed: {int(SPp.confirmed.sum())})")
        print(SCp[show].head(10).to_string(index=False))
        pair_best[pop] = (SCp, PT)
        PT.to_csv(OUT / f"research_indicator_mine_pairs_{pop}_2026-12-01.csv", index=False)

    # ------------------------------------------------------------ LightGBM on every z-value
    print("\n================ LightGBM on all z-values (train DEV, score VAL / HOLD) ================", flush=True)
    import lightgbm as lgb
    from scipy.stats import spearmanr
    Z = np.concatenate(Z_rows)
    Y = np.concatenate(Y_rows)
    M = np.concatenate(META)
    bar_day = np.concatenate([DAYINFO[S.sym][0] for S in stocks])
    wmask = {w: (bar_day >= a) & (bar_day <= b) for w, (a, b) in WIN.items()}
    for pi, pop in enumerate(("EXIT", "ENTRY")):
        for ki, k in enumerate((4, 8)):
            y = Y[:, ki]
            base = M[:, pi] & ~np.isnan(y)
            tr = base & wmask["DEV"]
            tr_idx = np.flatnonzero(tr)[::2]
            mdl = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=400, subsample=0.7, subsample_freq=1,
                                    colsample_bytree=0.5, reg_lambda=10, verbose=-1, n_jobs=8)
            mdl.fit(Z[tr_idx], np.clip(y[tr_idx], -3, 3))
            res = []
            for w in ("DEV", "VAL", "HOLD"):
                ii = np.flatnonzero(base & wmask[w])
                pr = mdl.predict(Z[ii])
                ic = spearmanr(pr, y[ii]).statistic
                lo, hi = np.quantile(pr, 0.05), np.quantile(pr, 0.95)
                res.append(f"{w}: IC {ic:+.3f}  bottom5% {y[ii][pr <= lo].mean():+.3f}  top5% {y[ii][pr >= hi].mean():+.3f}  all {y[ii].mean():+.3f}")
            print(f"{pop} k={k}  " + " | ".join(res), flush=True)
            if pop == "EXIT" and k == 8:
                imp = pd.Series(mdl.feature_importances_, index=series_names).sort_values(ascending=False).head(10)
                print("   top features:", ", ".join(f"{a}({b})" for a, b in imp.items()))

    # ------------------------------------------------------------ end-to-end simulation of confirmed exit signals
    print("\n================ END-TO-END: Sys3 native entry, exit = first of native exit / signal  (delivery costs, Rs 1.5L/trade) ================", flush=True)
    exit_sigs = SC[(SC["pop"] == "EXIT") & SC.confirmed]["ev"].tolist()
    cand = SC[SC["pop"] == "EXIT"]["ev"].head(8).tolist()   # always show the 8 best DEV exit events too, confirmed or not
    to_sim = list(dict.fromkeys(exit_sigs + cand))
    simulate(stocks, EV_STORE, names, to_sim, DAYINFO)
    print(f"\nfinished in {time.time() - t0:.0f}s")


def rt_cost(px, xpx, qty):
    return cm.round_trip_cost(px, xpx, qty, Side.BUY, Horizon.LONG_TERM).total


def simulate(stocks, EV_STORE, names, sig_names, DAYINFO):
    idx = [names.index(s) for s in sig_names]
    res = {s: [] for s in ["native"] + sig_names}
    for S in stocks:
        n = S.n
        dstr = DAYINFO[S.sym][0]
        E = np.unpackbits(EV_STORE[S.sym], axis=0)[:n].astype(bool)[:, idx]
        c, o = S.c, S.o
        nat_ex = S.below                                   # native exit decision bar
        cand = np.flatnonzero(S.cross)
        for variant in ["native"] + sig_names:
            sig = None if variant == "native" else E[:, sig_names.index(variant)]
            for i in cand:
                if i >= n - 1:
                    continue
                f = i if S.fnow[i] else i + 1
                px = c[i] if S.fnow[i] else o[i + 1]
                qty = int(rs.TRADE_VALUE // px)
                if qty < 1:
                    continue
                start = i + 1
                dec = nat_ex[start:] if sig is None else (nat_ex[start:] | sig[start:])
                hit = np.flatnonzero(dec)
                if len(hit) == 0:
                    continue
                E_ = start + hit[0]
                xpx = c[E_] if (S.fnow[E_] or E_ + 1 >= n) else o[E_ + 1]
                gross = (xpx - px) * qty
                res[variant].append((dstr[i], gross, gross - rt_cost(px, xpx, qty), (xpx / px - 1) * 100))
    rows = []
    for v, r in res.items():
        a = pd.DataFrame(r, columns=["day", "gross", "net", "pct"])
        for w, (x, y) in WIN.items():
            g = a[(a.day >= x) & (a.day <= y)]
            rows.append({"exit": v, "win": w, "trades": len(g), "gross/trade": g.gross.mean(), "net/trade": g.net.mean(), "net total": g.net.sum(), "win%": (g.net > 0).mean() * 100})
    R = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda v: f"{v:,.1f}")
    print(R.pivot(index="exit", columns="win", values=["gross/trade", "net/trade"]).to_string())
    R.to_csv(OUT / "research_indicator_mine_sim_2026-12-01.csv", index=False)


if __name__ == "__main__":
    main()
