"""Concept backtest 1/2 - STOCK POOL selection (RESEARCH ONLY, nothing live is read or written).

Concept: every morning buy the top-K stocks of the point-in-time composite score (ranked from data up to the PREVIOUS close, liquid Nifty-500, turnover >= Rs 5 cr),
equal Rs 1.5 lakh each, sell at the 15:15 close (intraday cost rates + 0.03% slippage per fill).  Pre-registered variants (nothing is tuned afterwards):
  entry time   09:15 / 09:30 / 09:45 / 10:15 open  (the opening bar fades, so a later fill may be better)
  K            5, 11, 20
  gap gate     skip stocks whose open gapped more than +-1% / +-2% vs the previous close (gate applied BEFORE ranking, known at 09:30)
  sector cap   at most 2 names per industry (nifty500.csv)
  rank sizing  weight proportional to K+1-rank
  controls     liquid-universe average at the same entry time, and 300 random-K draws
Windows are the lab's: DEV 2023-10..2025-06, VAL 2025-07..2025-12, HOLD 2026-01..2026-09-25.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import init  # noqa: E402

init("research_concepts_pool")
from backend.core.models import Horizon, Side  # noqa: E402
from backend.execution import cost_model as cm  # noqa: E402

BT = Path(r"D:\Business\algo trading\v17 anthropic\backtest_data")
OUT = Path(r"D:\Business\algo trading\v17 anthropic\second-system\logs_excel")
VALUE, SLIP = 150_000.0, 0.0003
WIN = {"DEV": ("2023-10-03", "2025-06-30"), "VAL": ("2025-07-01", "2025-12-31"), "HOLD": ("2026-01-01", "2026-09-25")}
LAST_DAY = "2026-09-25"

uni = pd.read_csv(BT / "universe" / "nifty500.csv")
industry = dict(zip(uni["symbol"], uni["industry"]))
syms = [s for s in uni["symbol"] if (BT / "clean" / "1d" / f"{s}.parquet").exists() and (BT / "clean" / "15m" / f"{s}.parquet").exists()]
print(len(syms), "symbols with daily + 15m", flush=True)

# ---------------------------------------------------------------- daily panel -> composite score (as validated on 2016-2026)
fr = {}
for s in syms:
    x = pd.read_parquet(BT / "clean" / "1d" / f"{s}.parquet")
    x["day"] = pd.to_datetime(x["ts"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    fr[s] = x.drop_duplicates("day").set_index("day")[["open", "high", "low", "close", "volume"]]
O, H, L, C, V = [pd.DataFrame({s: fr[s][c] for s in fr}).sort_index().loc["2016-01-01":LAST_DAY] for c in ("open", "high", "low", "close", "volume")]
ret = C.pct_change()
turn = (C * V).rolling(20).mean()
liq = turn >= 5e7


def z(f):
    f = f.where(liq)
    return f.sub(f.mean(axis=1), axis=0).div(f.std(axis=1), axis=0)


feat = {"lowvol": -ret.rolling(20).std(), "rev1": -ret, "rev3": -(C / C.shift(3) - 1),
        "rsi2_low": -(ret.clip(lower=0).rolling(2).mean() / (ret.abs().rolling(2).mean())),
        "near52h": C / C.rolling(250).max(), "range_ratio": (H - L) / C, "gap_today": O / C.shift() - 1}
comp = ((z(feat["lowvol"]) + z(feat["rev1"]) + z(feat["rev3"]) + z(feat["rsi2_low"]) + z(feat["near52h"]) - z(feat["range_ratio"]) - z(feat["gap_today"])) / 7).where(liq)
comp_prev = comp.shift(1)            # the score that decides day D is the one computed at the close of D-1
days_daily = comp.index

# ---------------------------------------------------------------- 15m panel: days x 24 bars (09:15 .. 15:00 start, the last closes 15:15)
slots = [f"{9 + (15 + 15 * k) // 60:02d}:{(15 + 15 * k) % 60:02d}" for k in range(24)]
OP, CL = {}, {}
for s in syms:
    x = pd.read_parquet(BT / "clean" / "15m" / f"{s}.parquet")[["ts", "open", "close"]]
    t = pd.to_datetime(x["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    x["day"] = t.dt.tz_localize(None).dt.normalize()
    x["slot"] = t.dt.strftime("%H:%M")
    x = x[(x["day"] >= "2023-10-03") & (x["day"] <= LAST_DAY)]
    cnt = x.groupby("day")["slot"].transform("count")
    x = x[cnt == 24]
    OP[s] = x.pivot(index="day", columns="slot", values="open").reindex(columns=slots)
    CL[s] = x.pivot(index="day", columns="slot", values="close").reindex(columns=slots)
days = sorted(set().union(*[set(v.index) for v in OP.values()]))
days = pd.DatetimeIndex(days)
OPa = np.full((len(days), len(syms), 24), np.nan)
CLa = np.full_like(OPa, np.nan)
for j, s in enumerate(syms):
    OPa[days.get_indexer(OP[s].index), j, :] = OP[s].to_numpy()
    CLa[days.get_indexer(CL[s].index), j, :] = CL[s].to_numpy()
print("15m panel", OPa.shape, flush=True)
prev_close = np.full((len(days), len(syms)), np.nan)
prev_close[1:] = CLa[:-1, :, 23]                                  # previous SESSION's 15:15 close (same stock, consecutive panel days)
gap = OPa[:, :, 0] / prev_close - 1
score = comp_prev.reindex(days).to_numpy()[:, [list(comp.columns).index(s) for s in syms]]
ind = np.array([industry.get(s, "?") for s in syms])
win_of = np.array(["other"] * len(days), dtype=object)
for w, (a, b) in WIN.items():
    win_of[(days >= a) & (days <= b)] = w


def trade_cost(px: float, xpx: float) -> float:
    q = int(VALUE // px)
    return cm.round_trip_cost(px, xpx, q, Side.BUY, Horizon.INTRADAY).total + 2 * SLIP * q * px, q


def day_trades(d: int, be: int, K: int, gate: float | None, cap: int | None, rng=None):
    """-> list of (stock index, rank) for day d."""
    sc = score[d].copy()
    ok = ~np.isnan(sc) & ~np.isnan(OPa[d, :, be]) & ~np.isnan(CLa[d, :, 23])
    if gate is not None:
        ok &= np.abs(np.nan_to_num(gap[d], nan=9.0)) <= gate
    idx = np.flatnonzero(ok)
    if rng is not None:
        pick = rng.choice(idx, size=min(K, len(idx)), replace=False)
        return [(int(j), r) for r, j in enumerate(pick)]
    order = idx[np.argsort(-sc[idx])]
    out, per = [], {}
    for j in order:
        if cap is not None and per.get(ind[j], 0) >= cap:
            continue
        per[ind[j]] = per.get(ind[j], 0) + 1
        out.append((int(j), len(out)))
        if len(out) >= K:
            break
    return out


def run(be: int, K: int, gate=None, cap=None, rank_w=False, rng=None, universe=False):
    rows = []
    for d in range(len(days)):
        if win_of[d] == "other":
            continue
        if universe:
            ok = ~np.isnan(score[d]) & ~np.isnan(OPa[d, :, be]) & ~np.isnan(CLa[d, :, 23])
            picks = [(int(j), 0) for j in np.flatnonzero(ok)]
        else:
            picks = day_trades(d, be, K, gate, cap, rng)
        if not picks:
            continue
        w = np.array([(K + 1 - r) if rank_w else 1.0 for _, r in picks], float)
        w = w / w.mean()
        for (j, r), wi in zip(picks, w):
            px, xpx = OPa[d, j, be], CLa[d, j, 23]
            c, q = trade_cost(px, xpx)
            if q < 1:
                continue
            g = (xpx - px) * q
            rows.append((d, win_of[d], g * wi, (g - c) * wi, wi * q * px))
    return pd.DataFrame(rows, columns=["d", "win", "gross", "net", "inv"])


def summarise(name: str, T: pd.DataFrame) -> dict:
    out = {"variant": name}
    for w in ("DEV", "VAL", "HOLD"):
        a = T[T["win"] == w]
        if a.empty:
            out[w] = "n=0"
            continue
        dd = a.groupby("d")["net"].sum() / a.groupby("d").size()      # per-day mean net per trade
        t = dd.mean() / (dd.std() / np.sqrt(len(dd))) if dd.std() > 0 else 0
        out[f"{w}_n"] = len(a)
        out[f"{w}_gross%"] = round(100 * a["gross"].sum() / a["inv"].sum(), 3)
        out[f"{w}_net/trade"] = round(a["net"].mean(), 1)
        out[f"{w}_net%"] = round(100 * a["net"].sum() / a["inv"].sum(), 3)
        out[f"{w}_t"] = round(t, 1)
    allm = T[T["win"].isin(["DEV", "VAL", "HOLD"])]
    out["ALL_net/trade"] = round(allm["net"].mean(), 1)
    return out


rows = []
ENTRY = {0: "09:15", 1: "09:30", 2: "09:45", 4: "10:15"}
print("--- universe average (control) ---", flush=True)
for be in ENTRY:
    rows.append(summarise(f"UNIVERSE avg @{ENTRY[be]}", run(be, 0, universe=True)))
print("--- composite top-K x entry time ---", flush=True)
for K in (5, 11, 20):
    for be in ENTRY:
        rows.append(summarise(f"top{K} @{ENTRY[be]}", run(be, K)))
print("--- gap gate (entry 09:30) ---", flush=True)
for K in (5, 11):
    for g in (0.01, 0.02):
        rows.append(summarise(f"top{K} @09:30 gap<=+-{g:.0%}", run(1, K, gate=g)))
print("--- sector cap 2 / rank sizing (entry 09:30) ---", flush=True)
for K in (11, 20):
    rows.append(summarise(f"top{K} @09:30 sector-cap2", run(1, K, cap=2)))
for K in (5, 11):
    rows.append(summarise(f"top{K} @09:30 rank-weighted", run(1, K, rank_w=True)))
print("--- random-K control (entry 09:30), 300 draws ---", flush=True)
rng = np.random.default_rng(7)
for K in (5, 11):
    per = []
    for _ in range(300):
        T = run(1, K, rng=rng)
        per.append(T[T["win"].isin(["DEV", "VAL", "HOLD"])]["net"].mean())
    real = summarise("x", run(1, K))["ALL_net/trade"]
    pct = (np.array(per) < real).mean() * 100
    rows.append({"variant": f"RANDOM top{K}-sized draws @09:30 (mean of 300)", "ALL_net/trade": round(float(np.mean(per)), 1)})
    rows.append({"variant": f"  composite top{K} @09:30 beats {pct:.0f}% of random draws", "ALL_net/trade": real})
R = pd.DataFrame(rows)
pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 60)
print(R.to_string(index=False))
R.to_csv(OUT / "research_concepts_pool_2026-12-02.csv", index=False)
