"""Research engine for the Sys3 / Baseline improvement cycle (RESEARCH ONLY - nothing live is read or written).

    python scripts/research_swing.py --variants control,nosameday --tag t1

Data: ~3 years of 15m bars for the NIFTY 50 (backtest_data/clean, Oct 2023 - Sep 2026, split/bonus adjusted) joined to the recorded Oct-Nov 2026 bars
(research_data/native_pred_exit_month).  The 15:15 "closing auction" bar is dropped everywhere (the clean set never had it); a decision on the 15:00
bar (closes 15:15) is filled at that bar's close, any other decision at the NEXT bar's open - never a price from before the decision.

Costs: the systems' own DELIVERY cost model on every trade, at the LIVE trade size (default Rs 1.5 lakh, the live average), plus a 0.05%-per-fill slippage column.
A trade is assigned to a window by its ENTRY date:
    DEV   2023-10-03 .. 2025-06-30   (all idea-hunting happens here)
    VAL   2025-07-01 .. 2026-09-28   (touched only to accept / reject a finished candidate)
    FINAL 2026-10-05 .. 2026-11-27   (the recent live-like window, the only one with 1m/3m/5m/10m bars)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from _bootstrap import init
import backtest_native_predicted_exit as bt
from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT.parent / "backtest_data" / "clean" / "15m"
RECENT = ROOT / "research_data" / "native_pred_exit_month" / "15m"
WINDOWS = {"DEV": ("2023-10-03", "2025-06-30"), "VAL": ("2025-07-01", "2026-09-28"), "FINAL": ("2026-10-05", "2026-11-27")}
TRADE_VALUE = 150_000.0
SLIP = 0.0005


# ------------------------------------------------------------------------------------------------- data
KEEP1515 = False          # parity mode only: keep the settled 15:15 bar of the recent data (as the month harness does)


def load_series(sym: str) -> pd.DataFrame | None:
    p = CLEAN / f"{sym}.parquet"
    if not p.exists():
        return None
    a = pd.read_parquet(p)[["ts", "open", "high", "low", "close", "volume"]]
    q = RECENT / f"{sym}.parquet"
    if q.exists():
        b = pd.read_parquet(q)[["ts", "open", "high", "low", "close", "volume"]]
        b = b[b["ts"] > a["ts"].max()]
        a = pd.concat([a, b], ignore_index=True)
    a = a.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    hm = a["ts"].dt.hour * 60 + a["ts"].dt.minute
    top = 15 * 60 + (15 if KEEP1515 else 0)
    return a[(hm >= 9 * 60 + 15) & (hm <= top)].reset_index(drop=True)     # no 15:15 bar (unless KEEP1515)


@dataclass
class Stock:
    sym: str
    n: int
    ts: pd.Series
    day: np.ndarray            # datetime64[D]
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    last: np.ndarray           # bool: the 15:00 bar (closes 15:15) of its day
    fnow: np.ndarray           # bool: a decision on this bar is filled at its own close (the 15:00 bar, or the one before a settled 15:15 bar)
    bull: np.ndarray           # 15m MACD > signal at this bar's close
    cross: np.ndarray          # 15m bullish cross completed at this bar
    below: np.ndarray          # 15m MACD < signal
    hist: np.ndarray
    atr: np.ndarray
    x: dict = field(default_factory=dict)     # derived series (hourly / daily states, ...)


def ema(a: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(a).ewm(span=span, adjust=False).mean().to_numpy()


def macd_arrays(close: np.ndarray):
    m = bt.macd_ind(pd.Series(close))
    mac, sig = m["macd"].to_numpy(float), m["signal"].to_numpy(float)
    valid = ~(np.isnan(mac) | np.isnan(sig))
    bull = np.where(valid, mac > sig, False)
    below = np.where(valid, mac < sig, False)
    cross = np.zeros(len(close), bool)
    cross[1:] = valid[1:] & valid[:-1] & bull[1:] & ~bull[:-1]
    return mac, sig, bull, below, cross


def prepare(sym: str) -> Stock | None:
    df = load_series(sym)
    if df is None or len(df) < 200:
        return None
    c = df["close"].to_numpy(float)
    mac, sig, bull, below, cross = macd_arrays(c)
    day = df["ts"].dt.tz_localize(None).dt.normalize().to_numpy("datetime64[D]")
    last = np.zeros(len(df), bool)
    last[:-1] = day[1:] != day[:-1]
    last[-1] = True
    tr = np.maximum(df["high"].to_numpy(float) - df["low"].to_numpy(float), np.abs(df["high"].to_numpy(float) - np.r_[c[0], c[:-1]]))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    hmv = (df["ts"].dt.hour * 60 + df["ts"].dt.minute).to_numpy()
    settled = hmv == 15 * 60 + 15
    fnow = last | np.r_[settled[1:], False]
    S = Stock(sym, len(df), df["ts"], day, df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), c, last, fnow, bull, cross, below,
              mac - sig, atr)
    add_higher_tf(S, df)
    return S


def add_higher_tf(S: Stock, df: pd.DataFrame) -> None:
    """Hourly and daily MACD states built only from COMPLETED bars: a state is visible from the 15m bar that completes its bar onward."""
    ts = df["ts"]
    mins = (ts.dt.hour * 60 + ts.dt.minute - (9 * 60 + 15)).to_numpy()
    for name, key in (("h", S.day.astype("int64") * 10 + mins // 60), ("d", S.day.astype("int64"))):
        g = pd.DataFrame({"key": key, "o": S.o, "h": S.h, "l": S.l, "c": S.c, "i": np.arange(S.n)})
        agg = g.groupby("key", sort=True).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), i=("i", "last"))
        mac, sig, bull, below, cross = macd_arrays(agg["c"].to_numpy(float))
        idx = agg["i"].to_numpy()

        def spread(v, fill=0.0):
            out = np.full(S.n, np.nan)
            out[idx] = v
            return pd.Series(out).ffill().fillna(fill).to_numpy()
        S.x[f"{name}_bull"] = spread(bull.astype(float)).astype(bool)
        S.x[f"{name}_below"] = spread(below.astype(float)).astype(bool)
        done = np.zeros(S.n, bool)
        done[idx] = True
        crs = np.zeros(S.n, bool)
        crs[idx] = cross
        S.x[f"{name}_cross"] = crs                  # True only at the 15m bar that completes the crossing bar
        S.x[f"{name}_done"] = done
        S.x[f"{name}_c"] = spread(agg["c"].to_numpy(float), fill=np.nan)
        e20 = ema(agg["c"].to_numpy(float), 20) if name == "d" else None
        e50 = ema(agg["c"].to_numpy(float), 50) if name == "d" else None
        if name == "d":
            S.x["d_above20"] = spread((agg["c"].to_numpy(float) > e20).astype(float)).astype(bool)
            S.x["d_above50"] = spread((agg["c"].to_numpy(float) > e50).astype(float)).astype(bool)
            S.x["d_e50"] = spread(e50, fill=np.nan)
        S.x[f"{name}_hist"] = spread(mac - sig)


# ------------------------------------------------------------------------------------------------- engine
@dataclass
class Rule:
    name: str
    entry: callable                 # (S) -> bool array: entry signal complete at this bar's close
    exit: callable                  # (S) -> bool array: exit signal at this bar's close
    no_sameday: bool = False        # never sell on the buy day
    min_days: int = 0               # never sell before this many sessions after the buy session
    stop_pct: float = 0.0           # >0: sell when a bar's low touches entry*(1-stop) (filled at the stop)
    max_days: int = 0               # >0: force-exit at the close of the Nth session after the buy
    entry_gate: callable | None = None   # (S) -> bool array AND-ed on the entry signal
    square_off: bool = False        # intraday: sell at the 15:00-bar close if still open, no entry on that last bar, INTRADAY cost rates
    note: str = ""


def run_rule(S: Stock, R: Rule, value: float = TRADE_VALUE) -> list[dict]:
    ent = R.entry(S)
    if R.entry_gate is not None:
        ent = ent & R.entry_gate(S)
    ex = R.exit(S)
    if R.square_off:
        ent = ent & ~S.last
        ex = ex | S.last
    n = S.n
    rows = []
    i = 1
    day_id = np.cumsum(np.r_[0, (S.day[1:] != S.day[:-1]).astype(int)])
    while i < n - 1:
        if not ent[i]:
            i += 1
            continue
        f = i if S.fnow[i] else i + 1                   # fill bar: this bar's close (15:15) or the next bar's open
        px = S.c[i] if S.fnow[i] else S.o[i + 1]
        qty = int(value // px)
        if qty < 1:
            i += 1
            continue
        start = i + 1                                   # first bar whose close can trigger the exit
        d0 = day_id[f]
        j = None
        stop_px = px * (1 - R.stop_pct) if R.stop_pct else 0.0
        k = start
        while k < n:
            dk = day_id[k]
            held_days = dk - d0
            if R.stop_pct and S.l[k] <= stop_px:
                j, xpx, why, fill_i = k, min(S.o[k], stop_px), "stop", k
                break
            if R.max_days and held_days >= R.max_days and S.last[k]:
                j, xpx, why, fill_i = k, S.c[k], "max days", k
                break
            ok_day = held_days >= max(R.min_days, 1 if R.no_sameday else 0)
            if ex[k] and ok_day:
                if S.fnow[k] or k + 1 >= n:
                    j, xpx = k, S.c[k]
                else:
                    j, xpx = k + 1, S.o[k + 1]
                why, fill_i = "rule", j
                break
            k += 1
        if j is None:                                   # still open at the end of the data: marked at the last close
            xpx, why, fill_i = S.c[-1], "open", n - 1
            rows.append(_row(S, f, px, fill_i, xpx, qty, why, True, R.square_off))
            break
        rows.append(_row(S, f, px, fill_i, xpx, qty, why, False, R.square_off))
        i = max(i + 1, k + 1)                           # the next entry must be signalled on a bar that closes after this exit
    return rows


def _row(S, f, px, j, xpx, qty, why, is_open, intraday=False):
    gross = (xpx - px) * qty
    cost = (cm.round_trip_cost(px, xpx, qty, Side.BUY, Horizon.INTRADAY) if intraday else bt.trip_cost(px, xpx, qty)).total
    return dict(symbol=S.sym, entry_i=f, entry_ts=S.ts.iloc[f], entry_day=S.day[f], entry_px=px, exit_ts=S.ts.iloc[j], exit_day=S.day[j], exit_px=xpx, qty=qty,
                gross=gross, costs=cost, net=gross - cost, net_slip=gross - cost - 2 * SLIP * qty * px, why=why, open=is_open,
                held_bars=j - f, days=int((S.day[j] - S.day[f]).astype(int)), invested=qty * px)


# ------------------------------------------------------------------------------------------------- reporting
def window_of(d) -> str:
    d = str(np.datetime64(d, "D"))
    for k, (a, b) in WINDOWS.items():
        if a <= d <= b:
            return k
    return "other"


def summarize(name: str, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["win"] = df["entry_day"].map(window_of)
    out = []
    for w in ["DEV", "VAL", "FINAL", "ALL"]:
        d = df if w == "ALL" else df[df["win"] == w]
        if d.empty:
            continue
        mon = d.groupby(pd.to_datetime(d["entry_day"]).dt.to_period("M"))["net"].sum()
        a, b = (WINDOWS[w] if w != "ALL" else ("2023-10-03", "2026-11-27"))
        days = max(1, np.busday_count(a, b))
        dep = (d["invested"] * np.maximum(d["held_bars"], 1) / 25.0).sum() / days          # average Rs deployed per trading day (25 bars a day)
        out.append(dict(rule=name, window=w, trades=len(d), win_pct=round(100 * (d["net"] > 0).mean(), 1), gross_trade=round(d["gross"].mean(), 1),
                        cost_trade=round(d["costs"].mean(), 1), net_trade=round(d["net"].mean(), 1), NET=round(d["net"].sum()), NET_slip=round(d["net_slip"].sum()),
                        ret_on_trade_pct=round(100 * d["net"].sum() / d["invested"].sum(), 3), avg_hold_days=round(d["days"].mean(), 2),
                        pct_sameday=round(100 * (d["days"] == 0).mean()), avg_deployed=round(dep), annual_ret_on_deployed_pct=round(100 * d["net"].sum() / dep / (days / 250), 1),
                        months_pos=f"{int((mon > 0).sum())}/{len(mon)}"))
    return pd.DataFrame(out)


def buy_hold(stocks: list[Stock]) -> pd.DataFrame:
    rows = []
    for w, (a, b) in WINDOWS.items():
        rets = []
        for S in stocks:
            m = (S.day >= np.datetime64(a)) & (S.day <= np.datetime64(b))
            if m.sum() > 10:
                rets.append(S.c[m][-1] / S.o[m][0] - 1)
        rows.append(dict(window=w, equal_weight_buy_hold_pct=round(100 * float(np.mean(rets)), 1)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- rule library
def r_control() -> Rule:
    return Rule("control: native 15m (Baseline)", lambda S: S.cross, lambda S: S.below)


def r_nosameday() -> Rule:
    return Rule("native 15m, never sell on buy day", lambda S: S.cross, lambda S: S.below, no_sameday=True)


def r_hourly() -> Rule:
    return Rule("1h MACD cross in, 1h below out", lambda S: S.x["h_cross"], lambda S: S.x["h_below"] & S.x["h_done"])


def r_daily() -> Rule:
    return Rule("daily MACD cross in, daily below out", lambda S: S.x["d_cross"], lambda S: S.x["d_below"] & S.x["d_done"])


def r_15m_in_daily_out() -> Rule:
    return Rule("15m cross in (daily trend up), daily MACD below out", lambda S: S.cross & S.x["d_bull"], lambda S: S.x["d_below"] & S.x["d_done"])


def r_15m_in_hourly_out() -> Rule:
    return Rule("15m cross in (1h bull), 1h below out", lambda S: S.cross & S.x["h_bull"], lambda S: S.x["h_below"] & S.x["h_done"])


def r_intraday() -> Rule:
    return Rule("INTRADAY: native 15m, square off 15:15, intraday costs", lambda S: S.cross, lambda S: S.below, square_off=True)


LIBRARY = {"intraday": r_intraday, "control": r_control, "nosameday": r_nosameday, "hourly": r_hourly, "daily": r_daily, "in15_daily_out": r_15m_in_daily_out,
           "in15_hourly_out": r_15m_in_hourly_out}


def run_all(stocks: list[Stock], R: Rule, value: float) -> pd.DataFrame:
    rows = []
    for S in stocks:
        rows += run_rule(S, R, value)
    return pd.DataFrame(rows)


def load_stocks(limit: int | None = None, universe: str = "nifty50") -> list[Stock]:
    settings, _ = init("research_swing")
    syms = bt.load_universe(settings, "nifty50")
    if universe == "next50":
        syms = [x for x in bt.load_universe(settings, "nifty100") if x not in set(syms)]
    out = []
    for s in syms[:limit]:
        S = prepare(s)
        if S is not None:
            out.append(S)
    print(f"{len(out)} stocks, {out[0].n} bars each (first {out[0].ts.iloc[0]}, last {out[0].ts.iloc[-1]})", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="control,nosameday")
    ap.add_argument("--value", type=float, default=TRADE_VALUE)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="t")
    args = ap.parse_args()
    stocks = load_stocks(args.limit or None)
    print(buy_hold(stocks).to_string(index=False), flush=True)
    res = []
    for v in args.variants.split(","):
        R = LIBRARY[v]()
        df = run_all(stocks, R, args.value)
        df.to_pickle(ROOT / "logs_excel" / f"_rs_{args.tag}_{v}.pkl")
        res.append(summarize(R.name, df))
    out = pd.concat(res, ignore_index=True)
    pd.set_option("display.width", 280, "display.max_columns", 30, "display.max_colwidth", 55)
    print(out.to_string(index=False))
    out.to_csv(ROOT / "logs_excel" / f"research_swing_{args.tag}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
