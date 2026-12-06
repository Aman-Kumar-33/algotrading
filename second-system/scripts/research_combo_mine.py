"""Combination search for ENTRY and PEAK (exit) points on fresh stocks (RESEARCH ONLY - nothing live is read or written).

Design (fixed before running, after review):
  data      15m bars, 2023-10..2026-09-25: Nifty-50 (N, already studied in earlier rounds) + 300 other liquid Nifty-500 stocks split at random into halves A and B.
            Only A (Nifty 50) is used to search; B (other full-history stocks) and L (recent-only stocks) are untouched until confirmation.  Rows = decision bars 1..15 of a session, liquid stock-days (20d turnover >= Rs5cr), all 24 bars
            present, warm-up and the 3 sessions after any >15% gap excluded.
  features  ~30 causal indicator states (momentum, MACD, RSI, VWAP, day high/low, bands, volume, previous-day, market-relative, time of day).
  rules     conditions = feature <= q10/q25 or >= q75/q90 (quantiles from DEV-A only) + flags; singles, ALL pairs, beam-searched triples.
  events    one event per contiguous run of bars per stock (first bar only).
  target    entry at the NEXT open, exit at the close of bar t+8 (<= 15:15).  `exc` = that return minus the same-(day,slot) average of all stocks.
  stats     clustered by DAY (never by bar):  t = mean / sqrt(sum_d (sum of residuals in day d)^2) * n
  placebo   the whole search re-run on targets shifted by a random number of days per stock; the best |t| it reaches is the bar a real rule must beat.
  confirm   DEV-B, VAL-B, HOLD-B (fresh stocks), plus N; entry tradeable only if the ABSOLUTE 8-bar mean beats 0.123% (cost Rs95 + slip Rs90 on Rs1.5L).
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BT = Path(r"D:\Business\algo trading\v17 anthropic\backtest_data")
OUT = Path(r"D:\Business\algo trading\v17 anthropic\second-system\logs_excel")
START, END = "2023-10-03", "2026-09-25"
WIN = {"DEV": ("2023-10-03", "2025-06-30"), "VAL": ("2025-07-01", "2025-12-31"), "HOLD": ("2026-01-01", "2026-09-25")}
COST = 0.00123
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
N_OTHERS = 40 if SMOKE else 300
N_PLACEBO = 1 if SMOKE else 5
NMIN, MIN_DAYS = (150, 30) if SMOKE else (800, 120)
K = 8
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ universe + liquidity
n50 = pd.read_csv(BT / "universe" / "nifty50.csv")["symbol"].tolist()
u500 = pd.read_csv(BT / "universe" / "nifty500.csv")["symbol"].tolist()
have = [s for s in u500 if (BT / "clean" / "15m" / f"{s}.parquet").exists() and (BT / "clean" / "1d" / f"{s}.parquet").exists()]
others_all = [s for s in have if s not in set(n50)]


def daily_turn(sym):
    x = pd.read_parquet(BT / "clean" / "1d" / f"{sym}.parquet")
    d = pd.to_datetime(x["ts"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    t = pd.Series((x["close"] * x["volume"]).to_numpy(), index=d.to_numpy()).groupby(level=0).last()
    return t.rolling(20).mean().shift(1)


def n_days_15m(sym):
    x = pd.read_parquet(BT / "clean" / "15m" / f"{sym}.parquet", columns=["ts"])
    return pd.to_datetime(x["ts"], utc=True).dt.tz_convert("Asia/Kolkata").dt.normalize().nunique()


# groups: A = Nifty 50 (the ONLY stocks used to search);  B = the other stocks with full 3-year 15m history (fresh, untouched until confirmation);
#         L = the ~400 stocks whose 15m history is only the last ~41 sessions (fresh, HOLD window only)
B_list, L_list = [], []
for s_ in others_all:
    (B_list if n_days_15m(s_) >= 600 else L_list).append(s_)
if SMOKE:
    B_list, L_list = B_list[:20], L_list[:30]
L_keep = []
for s_ in L_list:
    tt = daily_turn(s_).loc["2026-08-01":END]
    if len(tt) and float((tt >= 5e7).mean()) >= 0.7:
        L_keep.append(s_)
syms = n50 + B_list + L_keep
grp = np.array(["A"] * len(n50) + ["B"] * len(B_list) + ["L"] * len(L_keep))
S = len(syms)
log(f"{S} stocks: A(N50)={len(n50)} B(other full-history)={len(B_list)} L(recent-only, liquid)={len(L_keep)}")

# ------------------------------------------------------------------------------------------------ per-stock features
FEATS = ["r1a", "r3a", "r8a", "rsi14", "rsi6", "hist_a", "dhist_a", "macd_a", "age", "d_ema20", "d_ema50", "d_vwap", "fdh", "fdl", "dayret", "gap", "volr", "atrp",
         "bbpos", "stoch", "clv", "body", "pdret", "pdclv", "mkt", "mrel"]
FLAGS = ["bull", "cross", "below", "div"]
ref = pd.read_parquet(BT / "clean" / "15m" / "RELIANCE.parquet")
rt = pd.to_datetime(ref["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
ref_days = rt.dt.tz_localize(None).dt.normalize()
ALLDAYS = pd.DatetimeIndex(sorted(set(ref_days[(ref_days >= START) & (ref_days <= END)])))
D = len(ALLDAYS)
dwin = np.array(["other"] * D, dtype=object)
for w, (a, b) in WIN.items():
    dwin[(ALLDAYS >= a) & (ALLDAYS <= b)] = w
log("days", D)


def wil(a, n):
    return pd.Series(a).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def stock_arrays(sym):
    x = pd.read_parquet(BT / "clean" / "15m" / f"{sym}.parquet")[["ts", "open", "high", "low", "close", "volume"]]
    t = pd.to_datetime(x["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    x["day"] = t.dt.tz_localize(None).dt.normalize()
    x["hm"] = t.dt.hour * 60 + t.dt.minute
    x = x[(x["day"] >= START) & (x["day"] <= END) & (x["hm"] >= 555) & (x["hm"] <= 900)]
    x = x[x["day"].isin(ALLDAYS)]
    x["slot"] = (x["hm"] - 555) // 15
    cnt = x.groupby("day")["slot"].transform("count")
    first = x.groupby("day")["slot"].transform("min")
    x = x[(cnt >= 18) & (first == 0)]                                   # a thinly traded name misses some bars: keep days with >= 18 real bars incl. the 09:15 one
    if x.empty:
        return x
    days = pd.DatetimeIndex(sorted(x["day"].unique()))
    idx = pd.MultiIndex.from_product([days, range(24)], names=["day", "slot"])
    y = x.set_index(["day", "slot"]).reindex(idx)
    real = ~y["close"].isna()
    y["close"] = y.groupby(level=0)["close"].ffill()
    for k in ("open", "high", "low"):
        y[k] = y[k].fillna(y["close"])
    y["volume"] = y["volume"].fillna(0.0)
    y = y.reset_index()
    y["ts"] = y["day"] + pd.to_timedelta(555 + 15 * y["slot"], unit="m")
    y["filled"] = ~real.to_numpy()
    return y


def feats_for(sym):
    x = stock_arrays(sym)
    if len(x) < 24 * 30:
        return None
    filled_frac = float(x["filled"].mean())
    o, h, l, c, v = (x[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    di = ALLDAYS.get_indexer(pd.DatetimeIndex(x["day"]))
    n = len(c)
    slot = np.tile(np.arange(24), n // 24)
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = np.maximum(wil(tr, 14), 1e-9)
    F = {}
    for k in (1, 3, 8):
        F[f"r{k}a"] = (c - np.r_[np.full(k, np.nan), c[:-k]]) / atr
    d = np.diff(c, prepend=c[0])
    for nn, nm in ((14, "rsi14"), (6, "rsi6")):
        F[nm] = 100 - 100 / (1 + wil(np.clip(d, 0, None), nn) / np.maximum(wil(np.clip(-d, 0, None), nn), 1e-9))
    cs = pd.Series(c)
    e12, e26 = cs.ewm(span=12, adjust=False).mean(), cs.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    sig = macd.ewm(span=9, adjust=False).mean()
    hist = (macd - sig).to_numpy()
    F["hist_a"] = hist / atr
    F["dhist_a"] = (hist - np.r_[np.nan, hist[:-1]]) / atr
    F["macd_a"] = macd.to_numpy() / atr
    bull = (macd > sig).to_numpy()
    pb = np.r_[False, bull[:-1]]
    cross = bull & ~pb
    chg = bull != pb
    last_chg = np.maximum.accumulate(np.where(chg, np.arange(n), 0))
    F["age"] = np.minimum(np.arange(n) - last_chg, 40).astype(float)
    F["d_ema20"] = (c - cs.ewm(span=20, adjust=False).mean().to_numpy()) / atr
    F["d_ema50"] = (c - cs.ewm(span=50, adjust=False).mean().to_numpy()) / atr
    dser = pd.Series(di)
    tp = (h + l + c) / 3
    cv = pd.Series(tp * v).groupby(dser).cumsum().to_numpy()
    vv = pd.Series(v).groupby(dser).cumsum().to_numpy()
    vwap = np.where(vv > 0, cv / np.maximum(vv, 1), c)
    F["d_vwap"] = (c - vwap) / atr
    dh = pd.Series(h).groupby(dser).cummax().to_numpy()
    dl = pd.Series(l).groupby(dser).cummin().to_numpy()
    F["fdh"] = (dh - c) / atr
    F["fdl"] = (c - dl) / atr
    first = np.arange(n) - slot
    dopen = o[first]
    F["dayret"] = c / dopen - 1
    dclose = c[first + 23]                       # close of the day (known only at its end: used for PREVIOUS day only)
    prev_close_day = np.r_[np.nan, dclose[::24][:-1]]
    pcd = np.repeat(prev_close_day, 24)
    F["gap"] = dopen / pcd - 1
    ppc = np.r_[np.nan, np.nan, dclose[::24][:-2]]
    F["pdret"] = np.repeat(prev_close_day / ppc - 1, 24)
    dhi = pd.Series(h).groupby(dser).transform("max").to_numpy()
    dlo = pd.Series(l).groupby(dser).transform("min").to_numpy()
    clvd = (dclose - dlo) / np.maximum(dhi - dlo, 1e-9)
    F["pdclv"] = np.repeat(np.r_[np.nan, clvd[::24][:-1]], 24)
    F["volr"] = v / np.maximum(pd.Series(v).rolling(20).mean().to_numpy(), 1.0)
    F["atrp"] = atr / c
    sm = cs.rolling(20).mean().to_numpy()
    sd = cs.rolling(20).std().to_numpy()
    F["bbpos"] = (c - sm) / np.maximum(2 * sd, 1e-9)
    lo14, hi14 = pd.Series(l).rolling(14).min().to_numpy(), pd.Series(h).rolling(14).max().to_numpy()
    F["stoch"] = (c - lo14) / np.maximum(hi14 - lo14, 1e-9)
    F["clv"] = (c - l) / np.maximum(h - l, 1e-9)
    F["body"] = (c - o) / atr
    divf = (c >= cs.rolling(12).max().to_numpy()) & (hist < pd.Series(hist).rolling(12).max().to_numpy()) & (hist > 0)
    Fl = {"bull": bull, "cross": cross, "below": ~bull, "div": divf}
    # validity: warm-up (first 3 sessions) and 3 sessions after a >15% overnight gap
    gapd = np.abs(F["gap"][::24]) > 0.15
    bad_day = np.zeros(len(gapd), bool)
    for k in range(4):
        bad_day[k:] |= gapd[:len(gapd) - k] if k else gapd
    bad_day[:3] = True
    valid = ~np.repeat(bad_day, 24)
    # targets (entry at next open, exit at close of bar t+K / t+4), same session only
    tg8 = np.full(n, np.nan)
    tg4 = np.full(n, np.nan)
    m8 = slot <= 23 - K
    idx = np.arange(n)
    tg8[m8] = c[idx[m8] + K] / o[idx[m8] + 1] - 1
    m4 = slot <= 19
    tg4[m4] = c[idx[m4] + 4] / o[idx[m4] + 1] - 1
    return dict(filled=filled_frac, x=x, di=di, slot=slot, F=F, Fl=Fl, valid=valid, tg8=tg8, tg4=tg4, o=o, h=h, l=l, c=c, gaps=int(gapd.sum()))


rows_stock, rows_day, rows_bar = [], [], []
colF = {k: [] for k in FEATS if k not in ("mkt", "mrel")}
colB = {k: [] for k in FLAGS}
tg8_l, tg4_l = [], []
GR = {}                                                   # per-stock grids for the trade engine: (D,24) o/h/l/c
gaps_total = 0
fill_fracs = []
dropped = []
kept = []
for si, sym in enumerate(syms):
    r = feats_for(sym)
    if r is None:
        dropped.append(sym)
        continue
    gaps_total += r["gaps"]
    fill_fracs.append(r["filled"])
    tt = daily_turn(sym)
    liq_d = (tt >= 5e7).reindex(ALLDAYS).fillna(False).to_numpy().astype(bool)
    ldx = np.repeat(liq_d[r["di"][::24]], 24)
    m = r["valid"] & ldx & (r["slot"] >= 1) & (r["slot"] <= 15)
    sidx = len(kept)
    kept.append(sym)
    n_rows = int(m.sum())
    rows_stock.append(np.full(n_rows, sidx, np.int16))
    rows_day.append(r["di"][m].astype(np.int16))
    rows_bar.append(r["slot"][m].astype(np.int8))
    for k in colF:
        colF[k].append(r["F"][k][m].astype(np.float32))
    for k in FLAGS:
        colB[k].append(r["Fl"][k][m])
    tg8_l.append(r["tg8"][m].astype(np.float32))
    tg4_l.append(r["tg4"][m].astype(np.float32))
    g = np.full((D, 24, 4), np.nan, np.float32)
    ii = r["di"]
    g[ii[::24], :, 0] = r["o"].reshape(-1, 24)
    g[ii[::24], :, 1] = r["h"].reshape(-1, 24)
    g[ii[::24], :, 2] = r["l"].reshape(-1, 24)
    g[ii[::24], :, 3] = r["c"].reshape(-1, 24)
    bull_all, cross_all = r["Fl"]["bull"].reshape(-1, 24), r["Fl"]["cross"].reshape(-1, 24)
    GR[sym] = (g, bull_all, cross_all, ii[::24], m.reshape(-1, 24))
    if si % 40 == 0:
        log("features", si, sym)
    del r
syms = kept
grp = np.array([("A" if s in set(n50) else ("B" if s in set(B_list) else "L")) for s in syms])
S = len(syms)
stock = np.concatenate(rows_stock)
day = np.concatenate(rows_day).astype(np.int32)
bar = np.concatenate(rows_bar)
R = len(stock)
X = {k: np.concatenate(v) for k, v in colF.items()}
B = {k: np.concatenate(v) for k, v in colB.items()}
tg8 = np.concatenate(tg8_l)
tg4 = np.concatenate(tg4_l)
del colF, colB, rows_stock, rows_day, rows_bar, tg8_l, tg4_l
log(f"dropped (too little data): {len(dropped)} {dropped[:10]};  mean share of forward-filled bars {np.mean(fill_fracs):.3%}, max {np.max(fill_fracs):.3%}")
log(f"rows {R:,}  gap>15% sessions removed (with 3 after): {gaps_total}")

# market state (cross-sectional) per (day, bar)
key = day.astype(np.int64) * 24 + bar
nk = D * 24
cnt = np.bincount(key, minlength=nk).astype(float)
for nm_src, nm in (("dayret", "mkt"),):
    sm = np.bincount(key, weights=np.nan_to_num(X["dayret"]), minlength=nk)
    mk = sm / np.maximum(cnt, 1)
    X["mkt"] = mk[key].astype(np.float32)
X["mrel"] = (X["dayret"] - X["mkt"]).astype(np.float32)
# excess targets: minus the same (day, bar) mean over all liquid rows
def excess(t):
    ok = ~np.isnan(t)
    s = np.bincount(key[ok], weights=t[ok], minlength=nk)
    c_ = np.bincount(key[ok], minlength=nk)
    return (t - (s / np.maximum(c_, 1))[key]).astype(np.float32)


exc8, exc4 = excess(tg8), excess(tg4)
win = dwin[day]
sp = {"A": grp[stock] == "A", "B": grp[stock] == "B", "L": grp[stock] == "L"}
# sanity: spot-check hygiene
log("hygiene: median |r1a| %.2f, 99.9%% |r1a| %.1f, median atrp %.4f" % (np.nanmedian(np.abs(X["r1a"])), np.nanpercentile(np.abs(X["r1a"]), 99.9), np.nanmedian(X["atrp"])))

# ------------------------------------------------------------------------------------------------ conditions
devA = (win == "DEV") & sp["A"]
CN, CM = [], []                                           # condition names, boolean arrays (full rows)
for k in [f for f in FEATS]:
    v = X[k]
    q = np.nanquantile(v[devA], [0.10, 0.25, 0.75, 0.90])
    for nm, arr in ((f"{k}<=q10", v <= q[0]), (f"{k}<=q25", v <= q[1]), (f"{k}>=q75", v >= q[2]), (f"{k}>=q90", v >= q[3])):
        CN.append(nm)
        CM.append(np.asarray(arr) & ~np.isnan(v))
for k in FLAGS:
    CN.append(k)
    CM.append(B[k])
for nm, lo, hi in (("early(<10:15)", 1, 3), ("mid(10:15-12:30)", 4, 9), ("late(12:30-13:15+)", 10, 15)):
    CN.append(nm)
    CM.append((bar >= lo) & (bar <= hi))
C = len(CN)
log("conditions", C)

# ------------------------------------------------------------------------------------------------ search machinery
def local_view(mask):
    idx = np.flatnonzero(mask)
    st, dy, br = stock[idx], day[idx], bar[idx]
    contig = np.r_[False, (st[1:] == st[:-1]) & (dy[1:] == dy[:-1]) & (br[1:] == br[:-1] + 1)]
    return idx, dict(dy=dy, contig=contig, C=[a[idx] for a in CM])


def cluster_t(y, dy):
    ok = ~np.isnan(y)
    y, dy = y[ok], dy[ok]
    n = len(y)
    if n < NMIN:
        return n, np.nan, np.nan, 0
    m = y.mean()
    sd = np.bincount(dy, weights=y - m, minlength=D)
    var = (sd ** 2).sum() / n ** 2
    nd = int((np.bincount(dy, minlength=D) > 0).sum())
    if nd < MIN_DAYS or var <= 0:
        return n, m, np.nan, nd
    return n, m, m / np.sqrt(var), nd


def search(LV, y_exc, label):
    """singles + all pairs + beam triples on the local view; returns a DataFrame of candidates with day-clustered t of y_exc."""
    Cl, contig, dy = LV["C"], LV["contig"], LV["dy"]
    res = []
    prev_of = [np.r_[False, a[:-1]] for a in Cl]
    for a in range(C):
        ev = Cl[a] & ~(prev_of[a] & contig)
        n, m, t, nd = cluster_t(y_exc[ev], dy[ev])
        res.append(((a,), n, m, t, nd))
    rate = np.array([c.mean() for c in Cl])
    for a in range(C):
        ia = np.flatnonzero(Cl[a])
        if len(ia) < NMIN:
            continue
        for b in range(a + 1, C):
            sub = ia[Cl[b][ia]]
            if len(sub) < NMIN:
                continue
            pv = contig[sub] & prev_of[a][sub] & prev_of[b][sub]
            ev = sub[~pv]
            n, m, t, nd = cluster_t(y_exc[ev], dy[ev])
            res.append(((a, b), n, m, t, nd))
    df = pd.DataFrame(res, columns=["ids", "n", "mean", "t", "days"]).dropna(subset=["t"])
    pairs = df[df["ids"].map(len) == 2]
    beam = list(pairs.nlargest(120, "t")["ids"]) + list(pairs.nsmallest(120, "t")["ids"])
    tri = []
    for (a, b) in beam:
        base = np.flatnonzero(Cl[a] & Cl[b])
        for c_ in range(C):
            if c_ in (a, b):
                continue
            sub = base[Cl[c_][base]]
            if len(sub) < NMIN:
                continue
            pv = contig[sub] & prev_of[a][sub] & prev_of[b][sub] & prev_of[c_][sub]
            ev = sub[~pv]
            n, m, t, nd = cluster_t(y_exc[ev], dy[ev])
            tri.append((tuple(sorted((a, b, c_))), n, m, t, nd))
    tdf = pd.DataFrame(tri, columns=["ids", "n", "mean", "t", "days"]).dropna(subset=["t"]).drop_duplicates("ids")
    out = pd.concat([df, tdf], ignore_index=True)
    out["order"] = out["ids"].map(len)
    log(f"search[{label}]: {len(out):,} candidate rules; max t {out['t'].max():+.2f}, min t {out['t'].min():+.2f}")
    return out


def placebo_targets(seed):
    r = np.random.default_rng(seed)
    gridrow = np.full((S, D, 24), -1, np.int64)
    gridrow[stock.astype(np.int64), day.astype(np.int64), bar.astype(np.int64)] = np.arange(R)
    out = []
    for yv in (exc8,):
        yp = np.full(R, np.nan, np.float32)
        for s in range(S):
            off = int(r.integers(40, D - 40))
            src = np.roll(gridrow[s], -off, axis=0)               # row at (d+off)
            dst = gridrow[s]
            ok = (dst >= 0) & (src >= 0)
            yp[dst[ok]] = yv[src[ok]]
        out.append(yp)
    return out[0]


# ------------------------------------------------------------------------------------------------ run
idxA, LVA = local_view(devA)
log(f"DEV-A rows {len(idxA):,}")
real = search(LVA, exc8[idxA], "REAL")
pl_max, pl_min = [], []
for p in range(N_PLACEBO):
    yp = placebo_targets(100 + p)[idxA]
    pr = search(LVA, yp, f"PLACEBO{p + 1}")
    pl_max.append(pr["t"].max())
    pl_min.append(pr["t"].min())
bar_pos, bar_neg = max(pl_max), min(pl_min)
log(f"PLACEBO best t over {N_PLACEBO} runs: max {pl_max} min {pl_min}  -> bar: t > {bar_pos:.2f} (entry-like) or t < {bar_neg:.2f} (peak-like)")
n_tested = len(real)
n_beat_pos = int((real["t"] > bar_pos).sum())
n_beat_neg = int((real["t"] < bar_neg).sum())
log(f"REAL: tested {n_tested:,}; beat placebo bar: positive {n_beat_pos}, negative {n_beat_neg}")


def name(ids):
    return " & ".join(CN[i] for i in ids)


def split_stats(ids, y_exc, y_abs, mask_rows):
    m = np.ones(R, bool)
    for i in ids:
        m &= CM[i]
    m &= mask_rows
    idx = np.flatnonzero(m)
    prev = np.zeros(len(idx), bool)
    if len(idx):
        j = idx - 1
        okj = j >= 0
        p = np.zeros(len(idx), bool)
        p[okj] = (stock[j[okj]] == stock[idx[okj]]) & (day[j[okj]] == day[idx[okj]]) & (bar[j[okj]] == bar[idx[okj]] - 1)
        for i in ids:
            p[okj] &= CM[i][j[okj]]
        prev = p
    ev = idx[~prev]
    n, me, t, nd = cluster_t(exc8[ev], day[ev])
    ya = tg8[ev]
    ya = ya[~np.isnan(ya)]
    return n, me, t, (ya.mean() if len(ya) else np.nan)


SPLITS = {"DEV-A": devA, "VAL-A": (win == "VAL") & sp["A"], "HOLD-A": (win == "HOLD") & sp["A"], "DEV-B": (win == "DEV") & sp["B"], "VAL-B": (win == "VAL") & sp["B"],
          "HOLD-B": (win == "HOLD") & sp["B"], "HOLD-L": (win == "HOLD") & sp["L"], "VAL+HOLD-B": np.isin(win, ["VAL", "HOLD"]) & sp["B"]}
sel = pd.concat([real.nlargest(40, "t"), real.nsmallest(40, "t")]).drop_duplicates("ids")
out_rows = []
for _, r in sel.iterrows():
    ids = r["ids"]
    row = {"rule": name(ids), "order": len(ids)}
    for sn, mk_ in SPLITS.items():
        n, me, t, ab = split_stats(ids, exc8, tg8, mk_)
        row[f"{sn}_n"], row[f"{sn}_exc%"], row[f"{sn}_abs%"], row[f"{sn}_t"] = n, round(100 * me, 4) if me == me else np.nan, round(100 * ab, 4) if ab == ab else np.nan, round(t, 2) if t == t else np.nan
    sign = 1 if r["t"] > 0 else -1
    row["kind"] = "ENTRY-like" if sign > 0 else "PEAK-like"
    row["beats_placebo"] = bool((sign > 0 and r["t"] > bar_pos) or (sign < 0 and r["t"] < bar_neg))
    tb = row["DEV-B_t"]
    tv = row["VAL+HOLD-B_t"]
    row["confirm_B"] = bool(row["beats_placebo"] and tb == tb and tv == tv and sign * tb >= 2 and sign * tv >= 2 and sign * row["VAL-B_t"] > 0 and sign * row["HOLD-B_t"] > 0)
    row["tradeable_entry"] = bool(sign > 0 and all((row[f"{w}-B_abs%"] or 0) > 100 * COST for w in ("DEV", "VAL", "HOLD")))
    out_rows.append(row)
RES = pd.DataFrame(out_rows)
pd.set_option("display.width", 320, "display.max_columns", 60, "display.max_colwidth", 70)
RES.to_csv(OUT / "research_combo_mine_rules_2026-12-02.csv", index=False)
summ = dict(stocks=S, rows=R, tested=n_tested, placebo_pos=bar_pos, placebo_neg=bar_neg, beat_pos=n_beat_pos, beat_neg=n_beat_neg, confirmed=int(RES["confirm_B"].sum()),
            tradeable=int(RES["tradeable_entry"].sum()))
log("SUMMARY", summ)
print(RES[["rule", "kind", "DEV-A_n", "DEV-A_t", "DEV-B_exc%", "DEV-B_t", "VAL-B_exc%", "HOLD-B_exc%", "HOLD-L_exc%", "HOLD-L_t", "VAL+HOLD-B_t", "DEV-B_abs%", "VAL-B_abs%", "HOLD-B_abs%", "beats_placebo", "confirm_B", "tradeable_entry"]].head(60).to_string(index=False))
pd.DataFrame([summ]).to_csv(OUT / "research_combo_mine_summary_2026-12-02.csv", index=False)

# ------------------------------------------------------------------------------------------------ end-to-end trade engine (intraday, MACD cross entry, native exit +- peak rule)
log("engine ...")
SYMS = syms
G = np.stack([GR[s][0] for s in SYMS])                     # (S,D,24,4)
# the per-stock arrays above are in that stock's own day order: scatter to global day axis
def to_global(arr_list, fill):
    outg = np.full((S, D, 24), fill, dtype=arr_list[0].dtype)
    for si, s in enumerate(SYMS):
        di = GR[s][3]
        outg[si, di] = arr_list[si]
    return outg


BULLg = to_global([GR[s][1] for s in SYMS], False)
CRSg = to_global([GR[s][2] for s in SYMS], False)
Gg = G                                                     # already on global day axis (filled with NaN)
Og, Cg = Gg[..., 0], Gg[..., 3]
gridrow = np.full((S, D, 24), -1, np.int64)
gridrow[stock.astype(np.int64), day.astype(np.int64), bar.astype(np.int64)] = np.arange(R)


def cond_grid(ids):
    m = np.ones(R, bool)
    for i in ids:
        m &= CM[i]
    g = np.zeros((S, D, 24), bool)
    ok = gridrow >= 0
    g[ok] = m[gridrow[ok]]
    return g


last = np.zeros((S, D, 24), bool)
last[..., 23] = True
winD = dwin


def run_trades(entry_sig, exit_rule=None, hold=None):
    """entry_sig: decision bar (S,D,24); entry = next open; exit = first bar with (MACD below | exit_rule | 15:15) -> next open (15:15 close) or fixed `hold` bars -> close."""
    sig = entry_sig.copy()
    sig[..., 22:] = False
    sig &= ~np.isnan(Og)
    s_i, d_i, t_i = np.nonzero(sig)
    if len(s_i) == 0:
        return None
    px = Og[s_i, d_i, t_i + 1]
    if hold is not None:
        xpx = Cg[s_i, d_i, np.minimum(t_i + hold, 23)]
    else:
        ex = ~BULLg | last
        if exit_rule is not None:
            ex = ex | exit_rule
        idx = np.where(ex, np.arange(24)[None, None, :], 99)
        nxt = np.minimum.accumulate(idx[..., ::-1], axis=2)[..., ::-1]
        E = nxt[s_i, d_i, t_i + 1]
        E = np.minimum(E, 23)
        xpx = np.where(E >= 23, Cg[s_i, d_i, 23], Og[s_i, d_i, np.minimum(E + 1, 23)])
    g = xpx / px - 1
    ok = ~np.isnan(g)
    return pd.DataFrame(dict(s=s_i[ok], d=d_i[ok], gross=g[ok], net=g[ok] - COST, win=winD[d_i[ok]], grp=grp[s_i[ok]]))


def summ_trades(T, label):
    out = {"strategy": label}
    if T is None or len(T) == 0:
        return out
    for w in ("DEV", "VAL", "HOLD"):
        a = T[T["win"] == w]
        if len(a) < 20:
            out[f"{w}_n"] = len(a)
            continue
        dd = a.groupby("d")["net"].sum()
        n = len(a)
        m = a["net"].mean()
        var = ((a["net"] - m).groupby(a["d"]).sum() ** 2).sum() / n ** 2
        out[f"{w}_n"] = n
        out[f"{w}_gross%"] = round(100 * a["gross"].mean(), 3)
        out[f"{w}_net%"] = round(100 * m, 3)
        out[f"{w}_t"] = round(m / np.sqrt(var), 1) if var > 0 else 0
    return out


rows_eng = []
base_sig = CRSg & ~np.isnan(Og)
rows_eng.append(summ_trades(run_trades(base_sig), "BASELINE: MACD cross, native exit (all stocks)"))
rows_eng.append(summ_trades(run_trades(base_sig & (grp == "B")[:, None, None]), "BASELINE on fresh stocks B"))
top_e = RES[(RES["kind"] == "ENTRY-like")].sort_values("DEV-A_t", ascending=False).head(10)
top_x = RES[(RES["kind"] == "PEAK-like")].sort_values("DEV-A_t").head(10)
nm2id = {nm: i for i, nm in enumerate(CN)}


def ids_of(rule):
    return [nm2id[p] for p in rule.split(" & ")]


EG = {r: cond_grid(ids_of(r)) for r in top_e["rule"]}
XG = {r: cond_grid(ids_of(r)) for r in top_x["rule"]}
log("combination table:", len(EG), "entry rules x", len(XG), "peak rules")
for er, eg in EG.items():
    rows_eng.append(summ_trades(run_trades(eg, hold=K), f"ENTRY only (hold {K} bars): {er}"))
    rows_eng.append(summ_trades(run_trades(CRSg & eg), f"MACD cross & {er} | native exit"))
for xr, xg in XG.items():
    rows_eng.append(summ_trades(run_trades(base_sig, exit_rule=xg), f"MACD cross | native OR peak: {xr}"))
for er, eg in EG.items():
    for xr, xg in XG.items():
        rows_eng.append(summ_trades(run_trades(CRSg & eg, exit_rule=xg), f"COMBO cross & {er} || exit {xr}"))
ENG = pd.DataFrame(rows_eng)
ENG.to_csv(OUT / "research_combo_mine_engine_2026-12-02.csv", index=False)
print(ENG.head(30).to_string(index=False))
log("done")
