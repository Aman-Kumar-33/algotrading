"""Live-candle + tolerance entry, and 5m-simulated 15m entry - 2 month NIFTY 50 backtest (RESEARCH ONLY: nothing live is read or written).

Baseline = the Baseline system's rule on 15m bars: BUY when a closed 15m bar has MACD above signal after the bar before it did not
(fill = next 1-minute open), SELL when a closed 15m bar has MACD below signal. Every variant keeps THAT exit and changes only the entry:

  S1  live candle + tolerance: the forming 15m candle's MACD-signal gap (EMA state of the last closed bar + the live price) must exceed
      tolerance = max(0.02, k x ATR14) for `hold` seconds (pseudo-ticks from 1m bars), or at 1-minute-close checkpoints.
  S2  5m simulating 15m:  A) forming 15m candle checked at the 5m closes (:05 / :10 / :15),
                          B) MACD(36,78,27) on 5m bars (the 15m EMAs rescaled x3), C) rolling 15m candles (the last 3 5m bars, i.e. 15m series shifted by 5 and 10 min).
  ORACLE rows = hindsight entries at the bar open / +5 / +10 min / bar low of every baseline cross: an upper bound for ANY earlier-entry method.

Window 2026-10-01..2026-11-27 (1m bars of angel_1m + native_pred_exit_month stitched; EMAs warmed up from April). Rs 1.5L per trade,
intraday cost model or delivery (LONG_TERM) cost model + 0.03% slippage per fill. Intraday = square-off at the last real minute.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.core.models import Horizon, Side  # noqa: E402
from backend.execution import cost_model as cm  # noqa: E402
from backend.features import indicators as ind  # noqa: E402
from backend.research import live_macd_replay as R  # noqa: E402

A1M, NAT = ROOT / "research_data" / "angel_1m", ROOT / "research_data" / "native_pred_exit_month" / "1m"
OUT = ROOT / "reports"
WIN = (pd.Timestamp("2026-10-01").date(), pd.Timestamp("2026-11-27").date())
VALUE, SLIP, FLOOR, MIN_ROWS = 150_000.0, 0.0003, 0.02, 358
KS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15]      # x ATR; a fresh cross's gap/ATR at the bar close has median 0.03, p75 0.06, p90 0.10
HOLDS = [30, 60, 90, 120, 180, 300]
ORDERS = ["auto", "low_first", "high_first"]
HEADLINE = ["S1 tick k0.0 h60", "S1 tick k0.03 h60", "S1 tick k0.1 h60", "S1 1m-close k0.03 n2", "S2A 5m-close k0.0 n1", "S2A 5m-close k0.03 n1",
            "S2B scaled-5m k0.03", "S2C rolling-15m k0.03"]      # fixed BEFORE the first run; everything else is exploratory


# ------------------------------------------------------------------------------------------------------------------ data
def epoch(ts: pd.Series) -> np.ndarray:
    return ((ts.dt.tz_convert("UTC").dt.tz_localize(None) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(float)


def load_stitched(sym: str) -> pd.DataFrame:
    fn = sym.replace("&", "_AND_")
    a = R.load_1m(A1M / fn, fill_close=False)
    p = NAT / f"{sym}.parquet"
    if not p.exists():
        p = NAT / f"{fn}.parquet"
    b = pd.read_parquet(p)
    b["ts"] = pd.to_datetime(b["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    mod = b["ts"].dt.hour * 60 + b["ts"].dt.minute
    b = b[(mod >= R.SESSION_OPEN_MIN) & (mod < R.FEED_END_MIN)][["ts", "open", "high", "low", "close"]].copy()
    for c in ("open", "high", "low", "close"):
        b[c] = b[c].astype(float)
    df = pd.concat([a[a["ts"] < b["ts"].min()][["ts", "open", "high", "low", "close"]], b], ignore_index=True)
    df = df.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    df["synthetic"] = False
    last = df.groupby(df["ts"].dt.date).tail(1)       # flat 15:15-15:29 bars, as R.load_1m does, so the EMAs carry on a normal 25-bar day
    extra = []
    for _, r in last.iterrows():
        for m in range(R.FEED_END_MIN, 15 * 60 + 30):
            extra.append({"ts": r["ts"].normalize() + pd.Timedelta(minutes=m), "open": r["close"], "high": r["close"], "low": r["close"], "close": r["close"], "synthetic": True})
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True).sort_values("ts").reset_index(drop=True)


class Stock:
    """Everything one stock needs: 1m arrays, 15m bars + MACD state, evaluation days."""

    def __init__(self, sym: str):
        self.sym = sym
        df = load_stitched(sym)
        self.df1 = df
        real = df[~df["synthetic"]]
        rows = real.groupby(real["ts"].dt.date).size()
        self.days_all = sorted(rows.index)
        self.skipped = [d for d in self.days_all if WIN[0] <= d <= WIN[1] and rows[d] < MIN_ROWS]
        self.eval_days = {d for d in self.days_all if WIN[0] <= d <= WIN[1] and rows[d] >= MIN_ROWS}
        self.m_epoch = epoch(df["ts"])
        self.m_open, self.m_high, self.m_low, self.m_close = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
        self.m_synth = df["synthetic"].to_numpy(bool)
        self.m_day = df["ts"].dt.date.to_numpy()
        bars = R.to_bars(df, 15)
        self.bs = R.bar_state(bars)
        self.bars = bars
        self.gap = self.bs.gap
        self.atr = np.nan_to_num(self.bs.atr, nan=0.0)
        self.bday = bars["day"].to_numpy()
        self.end_min = bars["end_min"].to_numpy()
        dstart = {d: epoch(pd.Series([pd.Timestamp(d, tz="Asia/Kolkata")]))[0] for d in set(self.bday)}
        self.start_ep = np.array([dstart[d] + m * 60 for d, m in zip(self.bday, bars["start_min"])])
        self.end_ep = self.start_ep + 900.0
        g = self.gap
        up = g > 0
        prev_up = np.r_[False, up[:-1]]
        us = np.full(len(g), -1)
        for i in range(len(g)):
            if up[i]:
                us[i] = i if not prev_up[i] else us[i - 1]
        self.up_start = us
        self.exit_bars = np.flatnonzero((g < 0) & (self.end_min <= 915))
        self.exit_end = self.end_ep[self.exit_bars]
        # per-day first/last REAL minute rows
        ridx = np.flatnonzero(~self.m_synth)
        self.day_first, self.day_last = {}, {}
        for i in ridx:
            self.day_first.setdefault(self.m_day[i], i)
            self.day_last[self.m_day[i]] = i
        self.days_sorted = sorted(self.day_first)
        self.base_gap0 = {}

    def row_at(self, e: float) -> int:
        i = int(np.searchsorted(self.m_epoch, e))
        return i if i < len(self.m_epoch) and self.m_epoch[i] == e and not self.m_synth[i] else -1

    def next_open(self, minute_close_td: float):
        """Fill price/time of an order decided at the close of the minute whose close tick is `minute_close_td`: next minute's open."""
        e = np.floor(minute_close_td / 60.0) * 60.0 + 60.0
        r = self.row_at(e)
        if r < 0:
            return None
        return e, self.m_open[r]

    def bar_of(self, e: float) -> int:
        return int(np.searchsorted(self.end_ep, e, side="right"))        # the 15m bar containing time e


# ------------------------------------------------------------------------------------------------------------------ signal generation
def gen_events(t, g, tol, bar_allow, armed0, hold=None, n=1, day=None, pg=None):
    """Indices of observations where an ENTRY fires (position-independent, like the live state machine).
    +1 run (g>tol) after a -1 observation (g<=0) fires after `hold` seconds, or at the n-th consecutive observation. Runs break at day changes."""
    m = len(t)
    if m == 0:
        return []
    v = np.where(g > tol, 1, np.where(g <= 0, -1, 0)).astype(np.int8)
    brk = np.r_[True, (v[1:] != v[:-1]) | (day[1:] != day[:-1])]
    starts = np.flatnonzero(brk)
    ends = np.r_[starts[1:] - 1, m - 1]
    armed, fires = armed0, []
    for a, b in zip(starts, ends):
        if a == 0 or day[a] != day[a - 1]:
            armed = bool(pg[a] <= 0)           # new day: only a MACD that was still below signal at the last close is armed (a cross on the 15:00-15:30 bars is not traded)
        x = v[a]
        if x == -1:
            armed = True
        elif x == 1 and armed:
            if hold is not None:
                f = a if hold <= 0 else a + int(np.searchsorted(t[a:b + 1], t[a] + hold, side="left"))
            else:
                f = a + n - 1
            if f > b:
                continue
            armed = False
            if bar_allow[f]:
                fires.append(f)
    return fires


class Obs:
    """An observation stream: time of the decision (epoch s), gap, ATR of the last closed 15m bar, price, forming 15m bar index, day idx."""
    def __init__(self, t, g, atr, px, bar, day, armed0, pg):
        self.t, self.g, self.atr, self.px, self.bar, self.day, self.armed0, self.pg = t, g, atr, px, bar, day, armed0, pg

    def sub(self, mask):
        return Obs(self.t[mask], self.g[mask], self.atr[mask], self.px[mask], self.bar[mask], self.day[mask], self.armed0, self.pg[mask])


def tick_obs(S: Stock, order: str) -> Obs:
    d1 = S.df1[S.df1["ts"].dt.date.isin(S.eval_days)].reset_index(drop=True)
    tk = R.pseudo_ticks(d1, S.bs, 15, FLOOR, order)
    labels = np.array([d in S.eval_days for d in tk.day_labels])
    keep = labels[tk.day]
    bar = tk.bar + 1
    first = np.flatnonzero(keep)[0]
    armed0 = bool(S.gap[tk.bar[first]] <= 0) if np.isfinite(S.gap[tk.bar[first]]) else False
    dayd = np.array([tk.day_labels[i] for i in tk.day[keep]])
    # day as int ordinal for run breaking
    dayi = np.array([pd.Timestamp(x).toordinal() for x in dayd])
    return Obs(tk.secs[keep], tk.gap[keep], tk.atr[keep], tk.px[keep], bar[keep], dayi, armed0, S.gap[tk.bar[keep]])


def minute_close_mask(o: Obs):
    return np.isclose(o.t % 60.0, 59.0)


def rel_minute(o: Obs):
    lm = ((o.t + 19800.0) // 60.0) % 1440
    return (lm - 555) % 15


def five_min_obs(S: Stock, base: Obs) -> Obs:
    """B: MACD(36,78,27) on 5m bars (15m EMAs x3), observed at every real 5m close."""
    b5 = R.to_bars(S.df1, 5)
    c = b5["close"].astype(float)
    m = ind.macd(c, 36, 78, 27)
    gap5 = (m["macd"] - m["signal"]).to_numpy()
    days = b5["day"].to_numpy()
    d0 = {d: epoch(pd.Series([pd.Timestamp(d, tz="Asia/Kolkata")]))[0] for d in set(days)}
    end_ep = np.array([d0[d] + e * 60 for d, e in zip(days, b5["end_min"])])
    ok = (b5["end_min"].to_numpy() <= 915) & np.array([d in S.eval_days for d in days])
    td = end_ep[ok] - 1.0
    bar = np.array([S.bar_of(x) for x in td])
    atr = S.atr[np.maximum(bar - 1, 0)]
    first_gap = gap5[np.flatnonzero(ok)[0] - 1]
    px = b5["close"].to_numpy(float)[ok]
    dayi = np.array([pd.Timestamp(d).toordinal() for d in days[ok]])
    pgv = np.r_[np.nan, gap5[:-1]][ok]
    return Obs(td, gap5[ok], atr, px, bar, dayi, bool(first_gap <= 0) if np.isfinite(first_gap) else False, pgv)


def phase_obs(S: Stock, p: int) -> Obs:
    """C: 15m candles that close at :p past the usual 15m boundary (p = 5 or 10 min): a fresh 15m candle of the last 3 5m bars."""
    df = S.df1
    mod = (df["ts"].dt.hour * 60 + df["ts"].dt.minute).to_numpy()
    shift = (15 - p) % 15
    bucket = (mod - 555 + shift) // 15
    key = pd.Series(bucket, index=df.index, name="b")
    g = df.groupby([df["ts"].dt.date.rename("day"), key], sort=True)
    bars = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")).reset_index()
    bars["end_min"] = 555 + (bars["b"] + 1) * 15 - shift
    bs = R.bar_state(bars)
    gap = bs.gap
    days = bars["day"].to_numpy()
    d0 = {d: epoch(pd.Series([pd.Timestamp(d, tz="Asia/Kolkata")]))[0] for d in set(days)}
    end_ep = np.array([d0[d] + e * 60 for d, e in zip(days, bars["end_min"])])
    ok = (bars["end_min"].to_numpy() <= 915) & (bars["end_min"].to_numpy() > 555 + 4) & np.array([d in S.eval_days for d in days])
    td = end_ep[ok] - 1.0
    bar = np.array([S.bar_of(x) for x in td])
    atr = np.nan_to_num(bs.atr, nan=0.0)[ok]
    first_gap = gap[np.flatnonzero(ok)[0] - 1]
    px = bars["close"].to_numpy(float)[ok]
    dayi = np.array([pd.Timestamp(d).toordinal() for d in days[ok]])
    pgv = np.r_[np.nan, gap[:-1]][ok]
    return Obs(td, gap[ok], atr, px, bar, dayi, bool(first_gap <= 0) if np.isfinite(first_gap) else False, pgv)


def make_fires(S: Stock, o: Obs, k: float, floor: float, hold=None, n=1, fill="next_open"):
    tol = np.maximum(floor, k * o.atr) if k is not None else np.full(len(o.t), floor)
    allow = S.end_min[np.minimum(o.bar, len(S.end_min) - 1)] < 900
    idx = gen_events(o.t, o.g, tol, allow, o.armed0, hold, n, o.day, np.nan_to_num(o.pg, nan=1.0))
    out = []
    for f in idx:
        if fill == "tick":
            out.append((o.t[f], o.t[f], o.px[f], int(o.bar[f])))
        else:
            r = S.next_open(o.t[f])
            if r is not None:
                out.append((o.t[f], r[0], r[1], int(o.bar[f])))
    return out


# ------------------------------------------------------------------------------------------------------------------ position machine
def find_exit(S: Stock, td: float, b0: int, mode: str):
    """-> (decision time, fill time, fill price, reason) of the native exit for a long entered at decision time td inside forming bar b0."""
    pos = int(np.searchsorted(S.exit_end, td, side="right"))
    d0 = S.bday[b0]
    last_row = S.day_last[d0]
    sq = (S.m_epoch[last_row] + 60.0, S.m_epoch[last_row] + 60.0, S.m_close[last_row], "squareoff")
    if mode == "intraday":
        if pos < len(S.exit_bars):
            j = S.exit_bars[pos]
            if S.bday[j] == d0:
                te = S.exit_end[pos]
                if S.end_min[j] == 915:
                    return (te, te, S.m_close[last_row], "signal")
                r = S.row_at(te)
                return (te, te, S.m_open[r] if r >= 0 else S.m_close[last_row], "signal")
        return sq
    # delivery
    if pos < len(S.exit_bars):
        j = S.exit_bars[pos]
        te = S.exit_end[pos]
        dj = S.bday[j]
        if S.end_min[j] == 915:
            ds = S.days_sorted
            k = ds.index(dj) + 1
            if k < len(ds):
                r = S.day_first[ds[k]]
                return (te, S.m_epoch[r], S.m_open[r], "signal")
            lr = S.day_last[dj]
            return (te, S.m_epoch[lr] + 60.0, S.m_close[lr], "open_mark")
        r = S.row_at(te)
        return (te, te, S.m_open[r] if r >= 0 else S.m_close[S.day_last[dj]], "signal")
    lr = S.day_last[S.days_sorted[-1]]
    return (S.m_epoch[lr] + 60.0, S.m_epoch[lr] + 60.0, S.m_close[lr], "open_mark")


def run_machine(S: Stock, fires, mode: str):
    rows, free_at = [], -np.inf
    for td, tf, fpx, b0 in sorted(fires):
        if td < free_at or b0 >= len(S.bday):
            continue
        te, tx, xpx, why = find_exit(S, td, b0, mode)
        rows.append((S.sym, td, tf, fpx, te, tx, xpx, why, b0))
        free_at = te
    return rows


COLS = ["sym", "td", "tf", "entry", "te", "tx", "exit", "why", "b0"]
HZ = {"intraday": Horizon.INTRADAY, "delivery": Horizon.LONG_TERM}


def finish(rows, S_by_sym, mode: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLS)
    if df.empty:
        return df
    q = np.floor(VALUE / df["entry"]).astype(int)
    cost = np.array([cm.round_trip_cost(e, x, int(qq), Side.BUY, HZ[mode]).total + 2 * SLIP * qq * e for e, x, qq in zip(df["entry"], df["exit"], q)])
    df["qty"] = q
    df["gross"] = (df["exit"] - df["entry"]) * q
    df["cost"] = cost
    df["net"] = df["gross"] - cost
    df["ret"] = df["exit"] / df["entry"] - 1
    cat, key, lead = [], [], []
    for r in df.itertuples():
        S = S_by_sym[r.sym]
        b = int(r.b0)
        if S.gap[b] > 0:
            c = int(S.up_start[b])
            cat.append("early" if c == b else "late")
            key.append(c)
            lead.append((S.end_ep[c] - r.tf) / 60.0)
        else:
            cat.append("false")
            key.append(-1)
            lead.append(np.nan)
    df["cat"], df["key"], df["lead_min"] = cat, key, lead
    df["eday"] = [S_by_sym[s].bday[int(b)] for s, b in zip(df["sym"], df["b0"])]
    xd = pd.to_datetime(df["tx"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.date
    df["xday"] = xd.to_numpy()
    return df


# ------------------------------------------------------------------------------------------------------------------ metrics
def metrics(name: str, mode: str, T: pd.DataFrame, B: pd.DataFrame, days: list) -> dict:
    out = {"variant": name, "mode": mode, "n": len(T)}
    if T.empty:
        return out
    out["gross_%/trade"] = round(100 * T["ret"].mean(), 4)
    out["net_Rs/trade"] = round(T["net"].mean(), 1)
    out["gross_Rs/trade"] = round(T["gross"].mean(), 1)
    out["win_%"] = round(100 * (T["net"] > 0).mean(), 1)
    out["total_net_Rs"] = round(T["net"].sum())
    day_v = T.groupby("xday")["net"].sum().reindex(days, fill_value=0.0)
    day_b = B.groupby("xday")["net"].sum().reindex(days, fill_value=0.0)
    d = day_v - day_b
    out["d_total_vs_base_Rs"] = round(d.sum())
    out["d_t(day)"] = round(d.mean() / (d.std() / np.sqrt(len(d))), 2) if d.std() > 0 else 0.0
    sd = np.sqrt(T["net"].var() / len(T) + B["net"].var() / len(B))
    out["edge_z"] = round((T["net"].mean() - B["net"].mean()) / sd, 2) if sd > 0 else 0.0
    out["early_n"], out["late_n"], out["false_n"] = (int((T["cat"] == c).sum()) for c in ("early", "late", "false"))
    out["false_rate_%"] = round(100 * out["false_n"] / len(T), 1)
    bk = set(zip(B["sym"], B["key"]))
    tg = T[T["cat"] != "false"]
    matched = tg[[ (s, k) in bk for s, k in zip(tg["sym"], tg["key"])]]
    out["matched_n"] = len(matched)
    out["recall_%"] = round(100 * len(set(zip(matched["sym"], matched["key"]))) / max(len(B), 1), 1)
    out["precision_%"] = round(100 * len(matched) / len(T), 1)
    out["min_earlier"] = round(matched["lead_min"].mean(), 2) if len(matched) else np.nan
    out["min_earlier_median"] = round(matched["lead_min"].median(), 2) if len(matched) else np.nan
    if len(matched):
        bmap = B.set_index(["sym", "key"])
        be = bmap.loc[list(zip(matched["sym"], matched["key"])), "entry"].to_numpy()
        gain = (be / matched["entry"].to_numpy() - 1) * 100
        out["entry_gain_%"] = round(gain.mean(), 4)
        dn = matched["net"].to_numpy() - bmap.loc[list(zip(matched["sym"], matched["key"])), "net"].to_numpy()
        out["matched_d_net_Rs"] = round(dn.mean(), 1)
    fl = T[T["cat"] == "false"]
    out["false_net_Rs/trade"] = round(fl["net"].mean(), 1) if len(fl) else np.nan
    seen = set(zip(matched["sym"], matched["key"])) if len(matched) else set()
    miss = B[[(s, k) not in seen for s, k in zip(B["sym"], B["key"])]]
    out["missed_n"] = len(miss)
    out["missed_base_net_Rs"] = round(miss["net"].mean(), 1) if len(miss) else np.nan
    for lab, m in (("oct", T["eday"].map(lambda x: x.month == 10)), ("nov", T["eday"].map(lambda x: x.month == 11))):
        out[f"net/trade_{lab}"] = round(T.loc[m, "net"].mean(), 1) if m.any() else np.nan
    out["open_marks"] = int((T["why"] == "open_mark").sum())
    return out


# ------------------------------------------------------------------------------------------------------------------ oracle (hindsight) entries
def oracle_rows(S: Stock, base_rows, rel: int | str):
    """For each baseline trade, buy at the open of minute `rel` of the cross bar (0/5/10) or at that bar's low; same exit as the baseline."""
    rows = []
    for (sym, td, tf, fpx, te, tx, xpx, why, b0) in base_rows:
        c = b0
        r0 = S.row_at(S.start_ep[c])
        if r0 < 0:
            continue
        if rel == "low":
            rr = [S.row_at(S.start_ep[c] + 60 * i) for i in range(15)]
            rr = [x for x in rr if x >= 0]
            if not rr:
                continue
            px, t0 = float(min(S.m_low[x] for x in rr)), S.start_ep[c] + 14 * 60 + 59
        else:
            r = S.row_at(S.start_ep[c] + 60 * int(rel))
            if r < 0:
                continue
            px, t0 = S.m_open[r], S.m_epoch[r]
        rows.append((sym, t0, t0, px, te, tx, xpx, why, c))
    return rows


# ------------------------------------------------------------------------------------------------------------------ main
def main(symbols=None, smoke=False):
    t0 = time.time()
    syms = symbols or sorted(p.name.replace("_AND_", "&") for p in A1M.iterdir() if p.is_dir())
    OUT.mkdir(exist_ok=True)
    rows = {m: {} for m in ("intraday", "delivery")}            # variant -> list of raw rows
    S_by = {}
    skipped = {}

    def add(name, fires, S, base=False):
        for m in rows:
            rows[m].setdefault(name, []).extend(run_machine(S, fires, m))

    for si, sym in enumerate(syms, 1):
        S = Stock(sym)
        S_by[sym] = S
        skipped[sym] = [str(d) for d in S.skipped]
        o_auto = tick_obs(S, "auto")
        mc = minute_close_mask(o_auto)
        rel = rel_minute(o_auto)
        close_obs = o_auto.sub(mc & (rel == 14))
        m5_obs = o_auto.sub(mc & np.isin(rel, [4, 9, 14]))
        m1_obs = o_auto.sub(mc)
        # baseline (tolerance 0, bar close, next-open fill)
        for m in rows:
            pass
        bf = make_fires(S, close_obs, 0.0, 0.0, None, 1)
        add("BASELINE", bf, S)
        for kk in KS:
            for n in (1, 2, 3):
                add(f"S1 1m-close k{kk} n{n}", make_fires(S, m1_obs, kk, FLOOR, None, n), S)
            for n in (1, 2):
                add(f"S2A 5m-close k{kk} n{n}", make_fires(S, m5_obs, kk, FLOOR, None, n), S)
        for order in ORDERS:
            o = o_auto if order == "auto" else tick_obs(S, order)
            for kk in KS:
                for h in HOLDS:
                    nm = f"S1 tick k{kk} h{h}" + ("" if order == "auto" else f" [{order}]")
                    add(nm, make_fires(S, o, kk, FLOOR, h, 1, "tick"), S)
                    if h in (30, 60, 120):      # causal fill: the pseudo-tick only DECIDES; the order fills at the next real 1m open
                        add(nm.replace("S1 tick", "S1 tick-nextopen"), make_fires(S, o, kk, FLOOR, h, 1, "next_open"), S)
        o5 = five_min_obs(S, o_auto)
        p5, p10 = phase_obs(S, 5), phase_obs(S, 10)
        for kk in (0.0, 0.01, 0.03, 0.05, 0.1):
            add(f"S2B scaled-5m k{kk}", make_fires(S, o5, kk, FLOOR, None, 1), S)
            f5, f10 = make_fires(S, p5, kk, FLOOR, None, 1), make_fires(S, p10, kk, FLOOR, None, 1)
            fa = make_fires(S, close_obs, kk, FLOOR, None, 1)
            add(f"S2C rolling-15m k{kk}", f5 + f10 + fa, S)
            add(f"S2C shifted-only k{kk}", f5 + f10, S)
        for r_ in (0, 5, 10, "low"):
            lab = {0: "bar open (-15m)", 5: "+5m (-10m)", 10: "+10m (-5m)", "low": "bar low"}[r_]
            for m in rows:
                rb = run_machine(S, bf, m)
                rows[m].setdefault(f"ORACLE {lab}", []).extend(oracle_rows(S, rb, r_))
        if si % 5 == 0 or smoke:
            print(f"[{si}/{len(syms)}] {sym} {time.time() - t0:.0f}s", flush=True)
        if smoke and si >= 3:
            break

    days = sorted({d for S in S_by.values() for d in S.eval_days})
    print("evaluation days:", len(days), days[0], days[-1], flush=True)
    summ, trades = [], {}
    for m in rows:
        Bt = finish(rows[m]["BASELINE"], S_by, m)
        trades[(m, "BASELINE")] = Bt
        summ.append(metrics("BASELINE", m, Bt, Bt, days))
        for name, rr in rows[m].items():
            if name == "BASELINE":
                continue
            T = finish(rr, S_by, m)
            summ.append(metrics(name, m, T, Bt, days))
            if name in HEADLINE or name.startswith("ORACLE") or name in ("S1 tick-nextopen k0.03 h60", "S1 tick-nextopen k0.0 h60"):
                trades[(m, name)] = T
    S_ = pd.DataFrame(summ)
    tag = "smoke_" if smoke else ""
    S_.to_csv(OUT / f"{tag}live_candle_summary_2026-12-05.csv", index=False)
    pd.to_pickle({"trades": trades, "days": days, "skipped": skipped}, OUT / f"{tag}_live_candle_trades.pkl")
    print(f"done {time.time() - t0:.0f}s", flush=True)
    return S_, trades


if __name__ == "__main__":
    smoke = "smoke" in sys.argv
    S_, _ = main(["RELIANCE", "SBIN", "TCS", "INFY"] if smoke else None, smoke)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(S_[S_["variant"].isin(["BASELINE"] + HEADLINE)].to_string(index=False))
