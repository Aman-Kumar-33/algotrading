"""Early (5m-checkpoint) 15m MACD entry with an ATR-gap filter k x ATR, k = 0.050 .. 0.100, + the LIVE Sys3 exit, as DELIVERY - 2 month NIFTY 50 backtest.
(RESEARCH ONLY: nothing live is read or written.)

ENTRY   the forming 15m candle is read at the 5m closes (minute 5 / 10 / 15 of the bar): the MACD(12,26,9) of the 15m series with the forming bar's
        live close must be ABOVE its signal by more than  tol = max(0.02, k x ATR14 of the last closed 15m bar)  after it was not (armed again by any
        reading with gap <= 0).  A reading that fails tol may still pass at the next checkpoint / bar close while the gap stays > 0.  The order is
        filled at the next real 1-minute open.  No new buys from the bar closing 15:00 (same as the Baseline).
EXIT    Sys3 as deployed (config/settings_sys3_exit4tf.yaml: mtf_exit_rule: all_bearish, mtf_exit_instant: true): sell the minute that 1m, 3m, 5m AND 10m
        are ALL MACD-bearish on their last closed bar (judged every time a 1m bar closes; a timeframe with no closed bar today never counts; only bars
        closing 09:16..15:15; never on a bar closing at/before the buy).  Filled at that 1m bar's close.  NO native 15m exit.
        Variant C = the same OR the 15m MACD below signal on a closed 15m bar (filled at the next minute open); `native` = the Baseline's exit only.
DELIVERY nothing is squared off: a position is carried over nights/weekends until its exit signal; every trade pays DELIVERY costs (cost_model delivery:
        brokerage, STT 0.1% both sides, stamp duty, DP charge on the sell, exchange, SEBI, GST) + 0.03% slippage per fill.  Rs 1.5 lakh per trade.
        Positions still open at the end of the window are listed separately and are NOT in the closed totals.

    python scripts/research_sys3_early_k.py parity     # engine check against backtest_sys3_instant.py (variant D), Nov 2-27
    python scripts/research_sys3_early_k.py            # sweep: reports/_sys3_early_k_trades.pkl + sys3_early_k_summary_2026-12-06.csv
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_live_candle as LC  # noqa: E402  (also puts the project root on sys.path)

R, cm, ind, Side, Horizon = LC.R, LC.cm, LC.ind, LC.Side, LC.Horizon
OUT, FLOOR = LC.OUT, LC.FLOOR
IST = 19800.0
FAST = (1, 3, 5, 10)
KS = [round(x, 3) for x in np.arange(0.05, 0.1001, 0.005)]
D_ = lambda s: pd.Timestamp(s).date()      # noqa: E731
WINDOWS = {"primary": (D_("2026-10-01"), D_("2026-11-27")),            # the requested 2 months
           "validation": (D_("2026-05-18"), D_("2026-09-30")),         # same grid, 95 sessions, checked after the k sweep
           "untouched": (D_("2026-04-20"), D_("2026-05-15"))}
EXITS = ("D", "C", "native")


def day_epoch(days) -> np.ndarray:
    return np.array(list(days), dtype="datetime64[D]").astype("datetime64[s]").astype(np.int64).astype(float) - IST


# ------------------------------------------------------------------------------------------------------------------ fast timeframe states
class Fast:
    """MACD bullish/bearish state of 1m/3m/5m/10m at every real 1-minute close (resampled from the stitched 1m series, EMAs warm since April).
    F[t, i] = 1 bullish, 0 bearish, -1 no closed bar of that timeframe today yet (or no MACD value)."""

    def __init__(self, S: LC.Stock, strict: bool = False, with_synth: bool = True):
        df = S.df1 if with_synth else S.df1[~S.df1["synthetic"]].reset_index(drop=True)
        real = np.flatnonzero(~S.m_synth)
        self.t1 = S.m_epoch[real] + 60.0                       # the instant this 1m bar closes
        self.px1 = S.m_close[real]
        self.day = S.m_day[real]
        day0 = day_epoch(self.day)
        mod = ((self.t1 + IST) // 60) % 1440
        cnt = pd.Series(self.day).value_counts()
        regular = np.isin(self.day, list(cnt.index[cnt >= LC.MIN_ROWS]))       # full sessions only: nothing is decided on the Diwali special hour (like the harness)
        self.ok = (mod >= 9 * 60 + 16) & (mod <= 15 * 60 + 15) & regular
        self.regular_days = set(cnt.index[cnt >= LC.MIN_ROWS])
        F = np.full((len(real), len(FAST)), -1, np.int8)
        for i, m in enumerate(FAST):
            bars = R.to_bars(df, m)
            mm = ind.macd(bars["close"].astype(float))
            valid = (mm["macd"].notna() & mm["signal"].notna()).to_numpy()
            bull = (mm["macd"] > mm["signal"]).to_numpy()
            b0 = day_epoch(bars["day"].to_numpy())
            cl = b0 + bars["end_min"].to_numpy() * 60.0
            j = np.searchsorted(cl, self.t1, side="left" if strict else "right") - 1
            jj = np.clip(j, 0, None)
            good = (j >= 0) & (b0[jj] == day0) & valid[jj]
            F[:, i] = np.where(good, bull[jj].astype(np.int8), -1)
        self.F = F
        self.all_bear = (F == 0).all(axis=1) & self.ok


# ------------------------------------------------------------------------------------------------------------------ position machine
def exit_arrays(S: LC.Stock, fs: Fast):
    nat = np.array([S.bday[j] in fs.regular_days for j in S.exit_bars], bool)
    return {"inst_t": fs.t1[fs.all_bear], "inst_px": fs.px1[fs.all_bear], "nat_end": S.exit_end[nat], "nat_bars": S.exit_bars[nat]}


def run_machine(S: LC.Stock, fs: Fast, fires, mode: str, ex=None):
    """-> rows (sym, td, tf, entry, te, tx, exit, why, b0) like LC.run_machine.  One position per stock; entry decisions during a position are skipped."""
    ex = ex or exit_arrays(S, fs)
    inst_t, inst_px = ex["inst_t"], ex["inst_px"]
    last_day = max(S.eval_days)
    lr = S.day_last[last_day]
    t_end, px_end = S.m_epoch[lr] + 60.0, S.m_close[lr]            # the window's last minute: open positions are marked here
    rows, free_at = [], -np.inf
    for td, tf, fpx, b0 in sorted(fires):
        if td < free_at or b0 >= len(S.bday):
            continue
        cand = []
        if mode in ("D", "C"):
            q = int(np.searchsorted(inst_t, tf, side="right"))          # first 1m close strictly after the buy fill
            if q < len(inst_t) and inst_t[q] <= t_end:
                cand.append((float(inst_t[q]), 1, float(inst_px[q]), "forced"))
        if mode in ("C", "native"):
            ne, nb = ex["nat_end"], ex["nat_bars"]
            p = int(np.searchsorted(ne, tf, side="right"))               # first closed 15m bar (<=15:15) with MACD below signal that closes after the buy
            if p < len(ne) and ne[p] <= t_end:
                te = float(ne[p])
                r = S.row_at(te)
                px = float(S.m_open[r]) if r >= 0 else float(S.m_close[S.day_last[S.bday[nb[p]]]])      # the 15:15 bar: the last real print
                cand.append((te, 0, px, "native"))
        if cand:
            te, _, xpx, why = min(cand, key=lambda c: (c[0], c[1]))
            rows.append((S.sym, td, tf, fpx, te, te, xpx, why, b0))
            free_at = te
        else:
            rows.append((S.sym, td, tf, fpx, t_end, t_end, float(px_end), "open_mark", b0))
            free_at = np.inf
    return rows


def finish(rows, S_by, value: float) -> pd.DataFrame:
    LC.VALUE = value
    df = LC.finish(rows, S_by, "delivery")
    if df.empty:
        return df
    cb = [cm.round_trip_cost(e, x, int(q), Side.BUY, Horizon.LONG_TERM) for e, x, q in zip(df["entry"], df["exit"], df["qty"])]
    df["brokerage"] = [c.brokerage for c in cb]
    df["stt"] = [c.stt for c in cb]
    df["stamp"] = [c.stamp_duty for c in cb]
    df["dp"] = [c.dp_charge for c in cb]
    df["other"] = [c.exchange_txn + c.sebi_fee + c.gst for c in cb]
    df["charges"] = [c.total for c in cb]
    df["slip"] = 2 * LC.SLIP * df["qty"] * df["entry"]
    df["net_chg"] = df["gross"] - df["charges"]                      # after the delivery charges only
    df["open"] = df["why"].eq("open_mark")
    df["nights"] = [(pd.Timestamp(x) - pd.Timestamp(e)).days for e, x in zip(df["eday"], df["xday"])]
    df["minute_in_bar"] = (((df["td"] + 1.0 + IST) // 60) % 1440 - 555) % 15
    df.loc[df["minute_in_bar"] == 0, "minute_in_bar"] = 15
    return df


# ------------------------------------------------------------------------------------------------------------------ metrics
def cluster_se(y: np.ndarray, groups: np.ndarray) -> float:
    n = len(y)
    if n < 3:
        return float("nan")
    m = y.mean()
    s = pd.Series(y - m).groupby(groups).sum()
    return float(np.sqrt((s ** 2).sum()) / n)


def summarize(T: pd.DataFrame) -> dict:
    if T.empty:
        return {"n": 0, "open": 0}
    C, O = T[~T["open"]], T[T["open"]]
    y = C["net"].to_numpy()
    se = cluster_se(y, C["eday"].to_numpy())
    return {"n": len(C), "open": len(O), "open_net": float(O["net"].sum()),
            "win_net_%": 100 * float((C["net"] > 0).mean()), "win_chg_%": 100 * float((C["net_chg"] > 0).mean()), "win_gross_%": 100 * float((C["gross"] > 0).mean()),
            "gross/trade": float(C["gross"].mean()), "gross_%/trade": 100 * float(C["ret"].mean()), "charges/trade": float(C["charges"].mean()), "slip/trade": float(C["slip"].mean()),
            "net_chg/trade": float(C["net_chg"].mean()), "net/trade": float(y.mean()), "se": se,
            "total_gross": float(C["gross"].sum()), "total_charges": float(C["charges"].sum()), "total_slip": float(C["slip"].sum()), "total_net_chg": float(C["net_chg"].sum()),
            "total_net": float(y.sum()), "same_day_%": 100 * float((C["nights"] == 0).mean()), "avg_nights": float(C["nights"].mean()),
            "false_%": 100 * float((C["cat"] == "false").mean()), "early_%": 100 * float((C["cat"] == "early").mean())}


# ------------------------------------------------------------------------------------------------------------------ build
def load_all(symbols=None):
    syms = symbols or sorted(p.name.replace("_AND_", "&") for p in LC.A1M.iterdir() if p.is_dir())
    t0 = time.time()
    stocks, fasts = {}, {}
    for i, s in enumerate(syms, 1):
        stocks[s] = LC.Stock(s)
        fasts[s] = Fast(stocks[s])
        if i % 10 == 0:
            print(f"loaded {i}/{len(syms)} {time.time() - t0:.0f}s", flush=True)
    return stocks, fasts


def set_window(stocks, a, b):
    for S in stocks.values():
        real = S.df1[~S.df1["synthetic"]]
        rows = real.groupby(real["ts"].dt.date).size()
        S.eval_days = {d for d in S.days_all if a <= d <= b and rows[d] >= LC.MIN_ROWS}


def entry_sets(S: LC.Stock):
    """name -> fires.  REF bar = the Baseline's plain 15m bar-close entry; REF early0 = checkpoint entry with only the 0.02 floor; k.. = the sweep."""
    o = LC.tick_obs(S, "auto")
    mc = LC.minute_close_mask(o)
    rel = LC.rel_minute(o)
    close_obs = o.sub(mc & (rel == 14))
    m5_obs = o.sub(mc & np.isin(rel, [4, 9, 14]))
    out = {"REF bar-close k0": LC.make_fires(S, close_obs, 0.0, 0.0, None, 1), "REF early k0": LC.make_fires(S, m5_obs, 0.0, FLOOR, None, 1)}
    for k in KS:
        out[f"early k{k:.3f}"] = LC.make_fires(S, m5_obs, k, FLOOR, None, 1)
    return out


def run_window(stocks, fasts, a, b, value=LC.VALUE):
    set_window(stocks, a, b)
    days = sorted({d for S in stocks.values() for d in S.eval_days})
    rows = {}
    for si, (sym, S) in enumerate(stocks.items(), 1):
        ex = exit_arrays(S, fasts[sym])
        for name, fires in entry_sets(S).items():
            for mode in EXITS:
                rows.setdefault((name, mode), []).extend(run_machine(S, fasts[sym], fires, mode, ex))
    res = {key: finish(r, stocks, value) for key, r in rows.items()}
    return res, days


def main():
    t0 = time.time()
    stocks, fasts = load_all()
    out, summ = {}, []
    for wname, (a, b) in WINDOWS.items():
        res, days = run_window(stocks, fasts, a, b)
        print(f"[{wname}] {len(days)} sessions {days[0]}..{days[-1]} {time.time() - t0:.0f}s", flush=True)
        out[wname] = {"days": days, "trades": res}
        for (name, mode), T in res.items():
            summ.append({"window": wname, "entry": name, "exit": mode, "sessions": len(days), **summarize(T)})
    S_ = pd.DataFrame(summ)
    S_.to_csv(OUT / "sys3_early_k_summary_2026-12-06.csv", index=False)
    with open(OUT / "_sys3_early_k_trades.pkl", "wb") as f:
        pickle.dump(out, f)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for w in WINDOWS:
        X = S_[(S_.window == w) & (S_.exit == "D")]
        print(w, "\n", X[["entry", "n", "open", "win_gross_%", "win_net_%", "gross/trade", "charges/trade", "net/trade", "se", "total_net", "same_day_%", "avg_nights"]].round(1).to_string(index=False))
    print(f"done {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------------------------ parity vs backtest_sys3_instant.py
def parity():
    """Engine check: native 15m bar-close entry + the forced-only instant exit at Rs 30,000 for Nov 2-27 against the harness's variant D (same data
    EXCEPT the fast timeframes: harness = Angel native candles, here = resampled from 1m)."""
    import backtest_sys3_instant as b3
    from _bootstrap import init
    settings, _ = init("parity_sys3_early_k")
    symbols = b3.bt.load_universe(settings, "nifty50")
    all_days = b3.bt.session_days(symbols)
    days = [d for d in all_days if D_("2026-11-02") <= d <= D_("2026-11-27")]
    window, regular = set(days), set(all_days)
    b3.CLOSING = "next_open"
    b3.bt.INVEST = 30_000.0
    stocks, fasts = load_all([s for s in symbols if (LC.A1M / s.replace("&", "_AND_")).exists()])
    set_window(stocks, days[0], days[-1])
    v = b3.Variant("D", "forced_only")
    h_rows, my_rows = [], []
    state_agree = state_tot = 0
    for sym, S in stocks.items():
        P = b3.prepare(sym, regular)
        if P is None:
            continue
        h_rows += b3.simulate(P, v, window)
        # fast-state parity (resampled vs native) on the harness's own 1m decision points, Nov only
        fs = fasts[sym]
        t_h = P.t1
        pos = np.searchsorted(fs.t1, t_h / 1e9)
        okm = (pos < len(fs.t1)) & (np.abs(fs.t1[np.minimum(pos, len(fs.t1) - 1)] - t_h / 1e9) < 1) & P.ok & np.isin(P.day1, list(window))
        a = P.F[okm]
        b_ = fs.F[pos[okm]]
        state_agree += int((a == b_).sum())
        state_tot += a.size
        o = LC.tick_obs(S, "auto")
        close_obs = o.sub(LC.minute_close_mask(o) & (LC.rel_minute(o) == 14))
        fires = LC.make_fires(S, close_obs, 0.0, 0.0, None, 1)
        my_rows += run_machine(S, fs, fires, "D")
    H = pd.DataFrame(h_rows)
    H = H[~H["open"]].copy()
    H["entry_t"] = H["entry_ns"] / 1e9
    H["exit_t"] = H["exit_ns"] / 1e9
    H = H[((H["entry_t"] + IST) // 60 % 1440) < 15 * 60]          # the Baseline-style entry rule: no new buys from the bar closing 15:00
    M = finish(my_rows, stocks, 30_000.0)
    M = M[~M["open"]]
    print(f"fast-timeframe state agreement (resampled vs native, Nov 1m decision points): {100 * state_agree / state_tot:.3f}% of {state_tot:,}")
    print(f"harness D trades {len(H)}   engine trades {len(M)}")
    key_h = {(r.symbol, round(r.entry_t)): r for r in H.itertuples()}
    key_m = {(r.sym, round(r.tf)): r for r in M.itertuples()}
    both = set(key_h) & set(key_m)
    same_exit = sum(1 for k in both if abs(key_h[k].exit_t - key_m[k].tx) < 1)
    print(f"same entry (stock, fill minute): {len(both)}  of which same exit instant: {same_exit};  only harness: {len(set(key_h) - set(key_m))}  only engine: {len(set(key_m) - set(key_h))}")
    print(f"gross total  harness {H['gross'].sum():,.0f}  engine {M['gross'].sum():,.0f}")
    pd.to_pickle({"H": H, "M": M, "key_h": list(set(key_h) - set(key_m)), "key_m": list(set(key_m) - set(key_h))}, OUT / "_parity_tmp.pkl")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "parity":
        parity()
    else:
        main()
