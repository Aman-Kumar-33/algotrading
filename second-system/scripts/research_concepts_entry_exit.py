"""Concept backtest 2/2 - ENTRY and PEAK-EXIT concepts on the Sys3/Baseline native 15m MACD-cross trades (RESEARCH ONLY).

Every 15m bullish MACD cross of the 50 Nifty stocks is one SIGNAL (Rs 1.5 lakh, same cost model + 0.03% slippage per fill as research_lab).  Each concept is evaluated on the
SAME signals and compared PAIRED with the baseline (market buy at the next open, native MACD-below exit).  Unfilled limit orders count as zero P&L and zero cost.
Pre-registered concepts (parameters fixed here, nothing is tuned afterwards):

 ENTRY   mid_N2/N4   resting limit buy at the signal bar's mid price, valid 2 / 4 bars (same session)
         atr25_N2    limit at close - 0.25 ATR, 2 bars          atr50_N4   limit at close - 0.5 ATR, 4 bars
         vwap_N4     limit at the session VWAP (or the close if VWAP is above it), 4 bars
         confirm1    wait one bar, buy at the following open only if that bar closed >= the signal close
         skip_open   ignore crosses completed before 09:45
 EXIT    tgt1/1.5/2  resting limit sell at entry + 1 / 1.5 / 2 ATR (fills only if the bar trades ABOVE the level), else native exit
         trail15_*   intrabar ATR trail on 15m bars (0.75 / 1.0 ATR)
         trail5_*    intrabar ATR trail on 5m bars (0.5 / 0.75 / 1.0 / 1.5 ATR, ATR of the signal bar)
         ctrail_*    close-based trail on 15m (exit when the bar CLOSES k ATR under the high since entry, k = 1 / 1.5 / 2; filled next open)
         armed5      5m trail 0.75 ATR that arms only after +1 ATR of open profit (protect gains, never cut a fresh trade)
         div_tight   bearish divergence (12-bar price high with a lower MACD histogram) tightens to a 0.75 ATR trail
         scale_*     half the size sold at +1 / +1.5 ATR, the rest on the native exit
 Native exit = 15m MACD below signal (deliv mode: carried, delivery costs) or the same forced out at 15:15 (intra mode: intraday costs).
 Success bar (fixed before running): paired net_slip gain over baseline > 0 in DEV, VAL and HOLD, and day-clustered |t| >= 2.5 on the pooled gain.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_lab as RL  # noqa: E402
import research_swing as rs  # noqa: E402

OUT = rs.ROOT / "logs_excel"
SLIP, VALUE = RL.SLIP, RL.VALUE
BT5 = rs.CLEAN.parent / "5m"
RECENT5 = rs.RECENT.parent / "5m"
Q15 = np.timedelta64(15, "m")


def load5(sym: str):
    a = pd.read_parquet(BT5 / f"{sym}.parquet")[["ts", "open", "high", "low", "close"]]
    q = RECENT5 / f"{sym}.parquet"
    if q.exists():
        b = pd.read_parquet(q)[["ts", "open", "high", "low", "close"]]
        a = pd.concat([a, b[b["ts"] > a["ts"].max()]], ignore_index=True)
    a = a.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    hm = a["ts"].dt.hour * 60 + a["ts"].dt.minute
    a = a[(hm >= 555) & (hm <= 15 * 60 + 10)].reset_index(drop=True)                     # bars that close by 15:15
    t = a["ts"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
    return t, a["open"].to_numpy(float), a["high"].to_numpy(float), a["low"].to_numpy(float)


def tns(S):
    return S.ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")


class Ctx:
    def __init__(self, lab, S, mode):
        self.S, self.x, self.mode = S, lab.X[S.sym], mode
        self.intra = mode == "intra"
        self.t = tns(S)
        self.t5, self.o5, self.h5, self.l5 = load5(S.sym)
        n = S.n
        ex = S.below.copy() | (S.last if self.intra else False)
        idx = np.arange(n)
        self.nxt = np.minimum.accumulate(np.where(ex, idx, n)[::-1])[::-1]
        c = pd.Series(S.c)
        hs = pd.Series(S.hist)
        self.div = ((c >= c.rolling(12).max()) & (hs < hs.rolling(12).max()) & (hs > 0)).to_numpy()


# ------------------------------------------------------------------------------------------------- entry
def entry_fill(cx: Ctx, i: int, kind: str):
    """-> (f, px, start) or None (unfilled / skipped)."""
    S, x = cx.S, cx.x
    n = S.n
    fnow = bool(S.fnow[i])
    if kind == "market":
        return (i, S.c[i], i + 1) if fnow else (i + 1, S.o[i + 1], i + 1)
    if kind == "skip_open":
        return None if x.minute[i] < 585 else entry_fill(cx, i, "market")
    if kind == "confirm1":
        if fnow or i + 2 >= n or S.day[i + 1] != S.day[i] or S.fnow[i + 1]:
            return None
        return (i + 2, S.o[i + 2], i + 2) if S.c[i + 1] >= S.c[i] else None
    if fnow:
        return None
    name, N = kind.rsplit("_N", 1)
    N = int(N)
    if name == "mid":
        lp = (S.h[i] + S.l[i]) / 2
    elif name == "atr25":
        lp = S.c[i] - 0.25 * S.atr[i]
    elif name == "atr50":
        lp = S.c[i] - 0.5 * S.atr[i]
    elif name == "vwap":
        lp = min(x.vwap[i], S.c[i])
    else:
        raise KeyError(kind)
    for j in range(i + 1, min(i + N, n - 1) + 1):
        if S.day[j] != S.day[i]:
            break
        if cx.intra and S.last[j]:
            break
        if S.l[j] < lp:
            return j, min(S.o[j], lp), j
    return None


# ------------------------------------------------------------------------------------------------- exit
def native_exit(cx: Ctx, start: int):
    S = cx.S
    n = S.n
    E = cx.nxt[min(start, n - 1)]
    open_end = E >= n
    if open_end:
        E = n - 1
    return int(E), open_end


def rule_fill(cx: Ctx, E: int, open_end: bool):
    S = cx.S
    if open_end:
        return S.c[-1], E
    if S.fnow[E] or E + 1 >= S.n:
        return S.c[E], E
    return S.o[E + 1], E + 1


def exit_trade(cx: Ctx, i: int, f: int, px: float, start: int, xk: str):
    """-> (xpx, kfill_index_or_None) for the exit concept xk; the native exit is the fallback / reference."""
    S = cx.S
    a = S.atr[i]
    E, open_end = native_exit(cx, start)
    if xk == "native":
        return rule_fill(cx, E, open_end)[0]
    lo, hi, cl = S.l[start:E + 1], S.h[start:E + 1], S.c[start:E + 1]
    if len(lo) == 0:
        return rule_fill(cx, E, open_end)[0]
    if xk.startswith("tgt"):
        m = float(xk[3:])
        hit = np.flatnonzero(hi > px + m * a)
        if len(hit):
            k = start + hit[0]
            return max(S.o[k], px + m * a)
        return rule_fill(cx, E, open_end)[0]
    if xk.startswith("trail15_"):
        m = float(xk.split("_")[1])
        rm = np.maximum.accumulate(hi)
        lvl = np.r_[px, np.maximum(px, rm[:-1])] - m * a
        hit = np.flatnonzero(lo <= lvl)
        if len(hit):
            k = hit[0]
            return min(S.o[start + k], lvl[k])
        return rule_fill(cx, E, open_end)[0]
    if xk.startswith("ctrail_"):
        m = float(xk.split("_")[1])
        rm = np.maximum.accumulate(hi)
        hit = np.flatnonzero(cl < rm - m * a)
        if len(hit):
            kb = start + hit[0]
            if S.fnow[kb] or kb + 1 >= S.n:
                return S.c[kb]
            return S.o[kb + 1]
        return rule_fill(cx, E, open_end)[0]
    if xk == "div_tight":
        d = np.flatnonzero(cx.div[start:E + 1])
        if len(d):
            d0 = d[0]
            rm = np.maximum.accumulate(hi)
            lvl = np.maximum(px, rm) - 0.75 * a                      # level after bar k uses highs up to bar k
            ks = np.arange(len(lo))
            hit = np.flatnonzero((ks > d0) & (lo <= np.r_[lvl[0], lvl[:-1]]))
            if len(hit):
                k = hit[0]
                return min(S.o[start + k], np.r_[lvl[0], lvl[:-1]][k])
        return rule_fill(cx, E, open_end)[0]
    if xk.startswith("trail5_") or xk == "armed5":
        t0 = cx.t[f] + (Q15 if S.fnow[f] and f == i else np.timedelta64(0, "ns"))
        t1 = cx.t[E] + Q15 if (S.fnow[E] or E + 1 >= S.n or open_end) else cx.t[E + 1]
        a0, a1 = np.searchsorted(cx.t5, t0, side="left"), np.searchsorted(cx.t5, t1, side="left")
        if a1 > a0:
            h5, l5, o5 = cx.h5[a0:a1], cx.l5[a0:a1], cx.o5[a0:a1]
            rm = np.maximum.accumulate(h5)
            prior = np.r_[px, np.maximum(px, rm[:-1])]
            if xk == "armed5":
                m, arm = 0.75, 1.0
                armed = np.r_[False, (rm[:-1] - px) >= arm * a]
                lvl = np.where(armed, prior - m * a, -np.inf)
            else:
                m = float(xk.split("_")[1])
                lvl = prior - m * a
            hit = np.flatnonzero(l5 <= lvl)
            if len(hit):
                k = hit[0]
                return min(o5[k], lvl[k])
        return rule_fill(cx, E, open_end)[0]
    raise KeyError(xk)


def evaluate(lab, mode: str, entry: str, xk: str, ctxs: dict) -> pd.DataFrame:
    rows = []
    intra = mode == "intra"
    for S in lab.stocks:
        cx = ctxs[S.sym]
        cand = np.flatnonzero(S.cross & ~(S.last if intra else False))
        for i in cand:
            if i >= S.n - 1:
                continue
            if xk.startswith("scale_"):
                m = xk.split("_")[1]
                fl = entry_fill(cx, i, entry)
                if fl is None:
                    rows.append((S.sym, i, S.day[i], 0.0, 0.0, False))
                    continue
                f, px, start = fl
                qty = int(VALUE // px)
                if qty < 1:
                    continue
                g = 0.0
                cost = 0.0
                for part, k in ((0.5, "tgt" + m), (0.5, "native")):
                    xpx = exit_trade(cx, i, f, px, start, k)
                    g += part * (xpx - px) * qty
                    cost += part * RL._cost(px, xpx, qty, intra)
                rows.append((S.sym, i, S.day[f], g, cost + 2 * SLIP * qty * px, True))
                continue
            fl = entry_fill(cx, i, entry)
            if fl is None:
                rows.append((S.sym, i, S.day[i], 0.0, 0.0, False))
                continue
            f, px, start = fl
            qty = int(VALUE // px)
            if qty < 1:
                continue
            xpx = exit_trade(cx, i, f, px, start, xk)
            rows.append((S.sym, i, S.day[f], (xpx - px) * qty, RL._cost(px, xpx, qty, intra) + 2 * SLIP * qty * px, True))
    df = pd.DataFrame(rows, columns=["sym", "i", "day", "gross", "cost", "filled"])
    df["net"] = df["gross"] - df["cost"]
    df["win"] = df["day"].map(RL.window_of)
    return df


def report(name: str, df: pd.DataFrame, base: pd.DataFrame | None) -> dict:
    out = {"concept": name, "signals": len(df), "fill%": round(100 * df["filled"].mean(), 1)}
    df = df.merge(base[["sym", "i", "net"]].rename(columns={"net": "net0"}), on=["sym", "i"], how="left") if base is not None else df.assign(net0=df["net"])
    f = df[df["filled"]]
    out["gross/trade"] = round(f["gross"].mean(), 1)
    out["net/trade"] = round(f["net"].mean(), 1)
    ok = True
    for w in ("DEV", "VAL", "HOLD"):
        d = df[df["win"] == w]
        out[f"{w}_net"] = round(d["net"].sum())
        out[f"{w}_gain"] = round((d["net"] - d["net0"]).sum())
        ok &= (d["net"] - d["net0"]).sum() > 0
    a = df[df["win"].isin(["DEV", "VAL", "HOLD"])]
    dd = (a["net"] - a["net0"]).groupby(a["day"]).sum()
    out["t_gain"] = round(dd.mean() / (dd.std() / np.sqrt(len(dd))), 2) if dd.std() > 0 else 0.0
    out["PASS"] = bool(ok and abs(out["t_gain"]) >= 2.5 and out["t_gain"] > 0 and name != "BASELINE")
    return out


def main() -> int:
    universe = sys.argv[1] if len(sys.argv) > 1 else "nifty50"
    t0 = time.time()
    lab = RL.Lab(universe=universe)
    print("lab ready", round(time.time() - t0), "s", flush=True)
    ENTRIES = ["mid_N2", "mid_N4", "atr25_N2", "atr50_N4", "vwap_N4", "confirm1", "skip_open"]
    EXITS = ["tgt1", "tgt1.5", "tgt2", "trail15_0.75", "trail15_1.0", "trail5_0.5", "trail5_0.75", "trail5_1.0", "trail5_1.5", "ctrail_1", "ctrail_1.5", "ctrail_2",
             "armed5", "div_tight", "scale_1", "scale_1.5"]
    res = []
    for mode in ("intra", "deliv"):
        ctxs = {S.sym: Ctx(lab, S, mode) for S in lab.stocks}
        base = evaluate(lab, mode, "market", "native", ctxs)
        chk = RL.run(lab, {"mode": mode, "entry": "macd", "exit": "macd"})
        print(f"[{mode}] baseline engine check: mine n={len(base)} net={base['net'].sum():,.0f}  | lab n={len(chk)} net={chk['net'].sum():,.0f}  (lab is sequential, tiny diff expected)", flush=True)
        b = report("BASELINE", base, None)
        b["mode"] = mode
        res.append(b)
        best_e, best_x = None, None
        for e in ENTRIES:
            r = report(f"ENTRY {e}", evaluate(lab, mode, e, "native", ctxs), base)
            r["mode"] = mode
            res.append(r)
            print(mode, r, flush=True)
        for xk in EXITS:
            r = report(f"EXIT {xk}", evaluate(lab, mode, "market", xk, ctxs), base)
            r["mode"] = mode
            res.append(r)
            print(mode, r, flush=True)
        # combination chosen on DEV only (highest DEV gain among entries and among exits), then reported on all windows
        R = pd.DataFrame([r for r in res if r["mode"] == mode])
        pe = R[R["concept"].str.startswith("ENTRY")].sort_values("DEV_gain", ascending=False).iloc[0]["concept"].split(" ")[1]
        px_ = R[R["concept"].str.startswith("EXIT")].sort_values("DEV_gain", ascending=False).iloc[0]["concept"].split(" ")[1]
        r = report(f"COMBO(DEV-picked) {pe} + {px_}", evaluate(lab, mode, pe, px_, ctxs), base)
        r["mode"] = mode
        res.append(r)
        print(mode, r, flush=True)
    R = pd.DataFrame(res)
    pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 50)
    print(R.to_string(index=False))
    R.to_csv(OUT / f"research_concepts_entry_exit_{universe}_2026-12-02.csv", index=False)
    print("done", round(time.time() - t0), "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
