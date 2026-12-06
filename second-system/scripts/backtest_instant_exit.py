"""Does selling the INSTANT the fast timeframes turn bearish beat waiting for the 15m bar to close?  (research only - nothing live is touched)

    python scripts/backtest_instant_exit.py [--weeks 4]

Same data, entries, costs and no-lookahead rules as scripts/backtest_native_predicted_exit.py (read that docstring first):
  ENTRY   native 15m MACD bullish cross on the closed 15m bar, bought at the next 15m open (15:15 fill = the 15:00 close), Rs 30,000 a trade,
          DELIVERY costs on every trade, positions carried over nights.
  EXIT    the first of
            * the plain 15m exit (15m MACD below its signal at a closed 15m bar - filled at the next open), and
            * the variant's own fast-timeframe rule:
                15M-CLOSE  all four of 1m/3m/5m/10m bearish, looked at only when a 15m bar closes (today's Sys3 rule, the reference)
                INSTANT    >= k of the four bearish, looked at on EVERY closed 1m bar (a 3m/5m/10m bar closing at the same minute counts - it has
                           closed). Filled at that 1m bar's close = the price at the decision instant. Only before 15:15 (the 15:15 bar is
                           the closing auction bar, which the live system defers to the next open).
                           level = sell while the state holds; edge = only when the state turns bearish AFTER the buy (it was not already
                           bearish when we bought).
A fast timeframe with no closed bar yet never counts as bearish.
"""
from __future__ import annotations

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

from _bootstrap import init
import backtest_native_predicted_exit as bt

NS = 1_000_000_000
SLIP = 0.0005     # 0.05% per fill


def ns(s: pd.Series) -> np.ndarray:
    return s.to_numpy(dtype="datetime64[ns]").astype("int64")          # UTC nanoseconds, whatever unit the frame carries


VARIANTS = [
    # name, fast rule at 15m closes?, instant k (None = off), edge?
    ("native 15m exit only (Baseline)", False, None, False),
    ("all-4 at 15m close (today's Sys3)", True, None, False),
    ("INSTANT all-4, level", False, 4, False),
    ("INSTANT all-4, edge (turns bearish after buy)", False, 4, True),
    ("INSTANT 3-of-4, level", False, 3, False),
    ("INSTANT 2-of-4, level", False, 2, False),
    ("INSTANT any-1-of-4, level", False, 1, False),
]


def load(sym: str):
    dfs = {tf: bt.load_tf(sym, tf) for tf in ("15m", *bt.FAST_TFS)}
    if any(v is None for v in dfs.values()):
        return None
    return dfs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=4)
    args = ap.parse_args()
    settings, _ = init("backtest_instant_exit")
    symbols = bt.load_universe(settings, "nifty50")
    all_days = bt.session_days(symbols)
    last = all_days[-1]
    first_monday = last - timedelta(days=last.weekday()) - timedelta(weeks=args.weeks - 1)
    days = [d for d in all_days if d >= first_monday]
    window = set(days)
    week_of = {d: 1 + (d - first_monday).days // 7 for d in days}
    regular = set(all_days)
    print(f"{len(days)} sessions {days[0]} .. {days[-1]}, {len(symbols)} stocks", flush=True)

    rows = {v[0]: [] for v in VARIANTS}
    opened = {v[0]: [] for v in VARIANTS}
    for n_sym, sym in enumerate(symbols, 1):
        dfs = load(sym)
        if dfs is None:
            continue
        df15 = dfs["15m"]
        m = bt.macd_ind(df15["close"].astype(float))
        mac, sig = m["macd"].to_numpy(), m["signal"].to_numpy()
        valid = ~(np.isnan(mac) | np.isnan(sig))
        above = np.where(valid, mac > sig, False)
        below = np.where(valid, mac < sig, False)
        cross = np.zeros(len(df15), bool)
        cross[1:] = valid[1:] & valid[:-1] & above[1:] & ~above[:-1]
        states = {tf: bt.bullish_states(dfs[tf], bt.TF_MIN[tf]) for tf in bt.FAST_TFS}
        al = bt.align(df15, states, strict=True)
        fast = al[bt.FAST_TFS]
        fvalid = ~fast.isna().any(axis=1).to_numpy()
        fbear15 = (~fast.fillna(True).astype(bool)).all(axis=1).to_numpy() & fvalid
        keep = df15["ts"].dt.date.isin(regular).to_numpy()
        below, cross, fbear15 = below[keep], cross[keep], fbear15[keep]
        d15 = df15[keep].reset_index(drop=True)
        opens, closes = d15["open"].to_numpy(float), d15["close"].to_numpy(float)
        isclose = ((d15["ts"].dt.hour == 15) & (d15["ts"].dt.minute == 15)).to_numpy()
        opens = np.where(isclose, np.r_[closes[:1], closes[:-1]], opens)
        start_ns = ns(d15["ts"])
        end_ns = start_ns + 15 * 60 * NS
        days15 = d15["ts"].dt.date.to_numpy()
        n = len(d15)

        # the 1m timeline: at each 1m bar's close, how many of the four timeframes are bearish (their last closed bar, this minute's included)
        one = dfs["1m"]
        t1 = one["ts"] + pd.Timedelta(minutes=1)
        base = pd.DataFrame({"close_ts": t1}).sort_values("close_ts")
        for tf in bt.FAST_TFS:
            st = states[tf].copy()
            st["bull"] = st["bull"].astype(bool)
            base = pd.merge_asof(base, st.rename(columns={"bull": tf}).sort_values("close_ts"), on="close_ts", direction="backward", allow_exact_matches=True)
        bear_n = (~base[bt.FAST_TFS].fillna(True).astype(bool)).sum(axis=1).to_numpy()
        c1 = one["close"].to_numpy(float)
        t1_ns = ns(base["close_ts"])
        order = np.argsort(t1_ns, kind="stable")
        t1_ns, bear_n = t1_ns[order], bear_n[order]
        c1 = one["close"].to_numpy(float)[np.argsort(ns(t1), kind="stable")]
        minute = ((base["close_ts"].dt.hour * 60 + base["close_ts"].dt.minute).to_numpy())[order]
        ok = (minute >= 9 * 60 + 16) & (minute <= 15 * 60 + 15) & pd.Series(base["close_ts"].dt.date.to_numpy()[order]).isin(regular).to_numpy()

        for name, fast15, k, edge in VARIANTS:
            trig15 = below | fbear15 if fast15 else below
            cond = (bear_n >= k) & ok if k else np.zeros(len(t1_ns), bool)
            if edge:
                prev = np.r_[False, (bear_n[:-1] >= k)]          # state one check earlier (not restricted to the session)
                cond = cond & ~prev
            idx = np.flatnonzero(cond)
            i = 1
            while i < n:
                if not (cross[i] and days15[i] in window and i + 1 < n):
                    i += 1
                    continue
                e_fill, e_px = i + 1, opens[i + 1]
                qty = int(bt.INVEST // e_px)
                if qty < 1:
                    i += 1
                    continue
                fill_ns = start_ns[e_fill]
                j15 = next((j for j in range(e_fill, n - 1) if trig15[j]), None)       # decision at the close of bar j, filled at the next open
                cand = []
                if j15 is not None:
                    cand.append((end_ns[j15], 0, opens[j15 + 1], "15m close: " + ("MACD below signal" if below[j15] else "all 4 fast bearish")))
                if k and len(idx):
                    p = np.searchsorted(t1_ns[idx], fill_ns, side="right")
                    if p < len(idx):
                        jj = idx[p]
                        cand.append((t1_ns[jj], 1, c1[jj], f"INSTANT: {k}+ of 1m/3m/5m/10m bearish"))
                if not cand:                                   # still open at the end of the data
                    px = closes[-1]
                    g = (px - e_px) * qty
                    opened[name].append(dict(symbol=sym, entry_px=e_px, qty=qty, gross=g, costs=bt.trip_cost(e_px, px, qty).total))
                    break
                T, _, x_px, why = min(cand, key=lambda c: (c[0], c[1]))
                gross = (x_px - e_px) * qty
                cost = bt.trip_cost(e_px, x_px, qty).total
                x_ts = pd.Timestamp(T, tz="UTC").tz_convert("Asia/Kolkata")
                rows[name].append(dict(symbol=sym, entry_ts=d15["ts"].iloc[e_fill], entry_px=e_px, exit_ts=x_ts, exit_px=x_px, qty=qty, gross=gross, costs=cost,
                                       net=gross - cost, net_slip=gross - cost - 2 * SLIP * qty * e_px, reason=why, held_min=(T - fill_ns) / NS / 60,
                                       overnight=x_ts.date() > d15["ts"].iloc[e_fill].date(), week=week_of.get(x_ts.date(), 0)))
                i = max(i + 1, int(np.searchsorted(end_ns, T, side="right")))      # the next entry must be a bar that closes after this exit
        if n_sym % 10 == 0:
            print(f"  {n_sym}/{len(symbols)} stocks", flush=True)

    out = []
    for name, *_ in VARIANTS:
        df = pd.DataFrame(rows[name])
        o = pd.DataFrame(opened[name])
        wk = df.groupby("week")["net"].sum().reindex([1, 2, 3, 4]).fillna(0).round(0).astype(int).tolist() if len(df) else []
        out.append({"variant": name, "trades": len(df), "win %": round(100 * (df["net"] > 0).mean(), 1), "gross": round(df["gross"].sum()),
                    "costs": round(df["costs"].sum()), "NET": round(df["net"].sum()), "net @0.05% slip": round(df["net_slip"].sum()),
                    "avg hold min": round(df["held_min"].mean()), "% sold same day": round(100 * (~df["overnight"]).mean()),
                    "wk1..4 net": wk, "still open": len(o), "open mark (gross-costs)": round((o["gross"] - o["costs"]).sum()) if len(o) else 0})
        df.to_csv(bt.ROOT / "logs_excel" / f"instant_exit_trades_{name.split(',')[0].replace(' ', '_').replace('/', '')[:40]}.csv", index=False)
    res = pd.DataFrame(out)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 48)
    print(res.to_string(index=False))
    res.to_csv(bt.ROOT / "logs_excel" / "instant_exit_variants.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
