"""Month backtest of the "native entry, predicted exit" system (Sys3) on every NIFTY 50 stock, written to one Excel workbook.

    python scripts/fetch_month_history.py                    # first: the 1m/3m/5m/10m/15m candles (research_data/native_pred_exit_month)
    python scripts/backtest_native_predicted_exit.py         # then: 4 weeks, Rs 30,000 per trade

The rule being tested (the user's):
  ENTRY  the plain native 15m MACD bullish cross. Signal on the closed 15m bar, bought at the next bar's open.
  EXIT   whichever comes first, checked on every closed 15m bar while the stock is held:
           * FORCED  - MACD is below its signal line on ALL of 1m, 3m, 5m and 10m (each timeframe's last closed bar). The 15m MACD
                       has not turned yet; the sell is raised on the 15m timeframe anyway, filled at the next 15m open.
           * NATIVE  - the 15m MACD is itself below its signal line (the plain baseline exit).
Two reference columns are computed on the same data so the question "does the forced exit help?" has a number:
  BASELINE   the same entries, native 15m exit only (what the MACD Baseline system does)
  LIVE RULE  what the deployed Sys3 code actually does today: sell when the four fast timeframes are NO LONGER ALL bullish (any one
             turning bearish), edge-triggered, with no native exit (backend/execution/strategy_runner.py `_mtf_candle`)

Capital is unlimited; every trade invests as close to Rs 30,000 as whole shares allow (qty = floor(30000 / price), never above it);
no limit on the number of trades; one open position per stock. DELIVERY: nothing is squared off at the close - a position is carried over
nights and weekends until its exit signal - and every trade is charged delivery rates (settings cost_model: delivery).
NO FUTURE DATA: decisions use only candles that had closed; the headline run is STRICT (a fast bar closing at the same instant as the 15m
bar is not used) and `replay_check` re-derives every decision from truncated data to prove it.
A trade belongs to the day (and week) its SELL signal fired.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from _bootstrap import init

from backend.core.models import Horizon, Side
from backend.data.universe import load_universe
from backend.execution import cost_model as cm
from backend.features.indicators import macd as macd_ind
from backend.storage import parquet_store

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research_data" / "native_pred_exit_month"
FAST_TFS = ["1m", "3m", "5m", "10m"]
TF_MIN = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15}
INVEST = 30_000.0

REASON_FORCED = "FORCED: 1m+3m+5m+10m all bearish"
REASON_NATIVE = "NATIVE: 15m MACD below signal"
REASON_LIVE = "LIVE RULE: a fast timeframe turned bearish"
REASON_OPEN = "OPEN at month end (marked at last close)"


@dataclass
class Trade:
    variant: str
    symbol: str
    entry_signal_ts: pd.Timestamp       # close of the 15m bar that gave the BUY
    entry_fill_ts: pd.Timestamp         # open of the next 15m bar
    entry_price: float
    qty: int
    invested: float
    exit_signal_ts: pd.Timestamp
    exit_fill_ts: pd.Timestamp
    exit_price: float
    exit_reason: str
    gross: float
    costs: float
    net: float
    ret_pct: float
    bars_held: int                      # 15m bars the position was held (the bar it was bought on counts as 1)
    is_open: bool = False
    native_exit_signal_ts: pd.Timestamp | None = None     # FORCED trades: when the plain 15m sell would have come
    native_exit_price: float | None = None
    native_net: float | None = None
    cost_brokerage: float = 0.0
    cost_stt: float = 0.0
    cost_stamp: float = 0.0
    cost_dp: float = 0.0
    cost_other: float = 0.0             # exchange transaction + SEBI fee + GST
    nights_held: int = 0                # session closes the position was carried through (0 = bought and sold the same day)
    fast_bull_at_signal: int = -1       # how many of 1m/3m/5m/10m were MACD-bullish when the BUY fired (-1 = a timeframe had no value yet)


# ------------------------------------------------------------------------------------------------- data
def load_tf(symbol: str, tf: str) -> pd.DataFrame | None:
    df = parquet_store.read(DATA / tf / f"{parquet_store.file_stem(symbol)}.parquet")
    if df is None or df.empty:
        return None
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def bullish_states(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    m = macd_ind(df["close"].astype(float))
    ok = m["macd"].notna() & m["signal"].notna()
    return pd.DataFrame({"close_ts": df["ts"] + pd.Timedelta(minutes=minutes), "bull": (m["macd"] > m["signal"]).where(ok)}).dropna()


def align(df15: pd.DataFrame, states: dict[str, pd.DataFrame], strict: bool = False) -> pd.DataFrame:
    """For each 15m bar's own close time, the most recent already-closed bullish/bearish state of every fast timeframe (no lookahead).
    strict=False: a fast bar that closes at the very same instant as the 15m bar counts (its close is the price the next bar opens at).
    strict=True:  only fast bars that closed STRICTLY BEFORE the 15m bar's close count - nothing that closes at the decision instant is used."""
    base = pd.DataFrame({"close_ts": df15["ts"] + pd.Timedelta(minutes=15)}).reset_index().rename(columns={"index": "i"})
    for tf, st in states.items():
        st = st.copy()
        st["bull"] = st["bull"].astype(bool)
        base = pd.merge_asof(base.sort_values("close_ts"), st.rename(columns={"bull": tf}).sort_values("close_ts"),
                             on="close_ts", direction="backward", allow_exact_matches=not strict)
    return base.sort_values("i").reset_index(drop=True)


def session_days(symbols: list[str]) -> list[date]:
    """Regular sessions: days on which the typical stock has (nearly) a full day of 15m bars. The Muhurat evening hour, weekends and
    exchange holidays have none or a handful and are not trading days for this report."""
    counts: dict[date, list[int]] = {}
    for sym in symbols:
        df = load_tf(sym, "15m")
        if df is None:
            continue
        for d, n in df.groupby(df["ts"].dt.date).size().items():
            counts.setdefault(d, []).append(int(n))
    return sorted(d for d, ns in counts.items() if float(np.median(ns)) >= 20)


# ------------------------------------------------------------------------------------------------- simulation
def trip_cost(entry_price: float, exit_price: float, qty: int) -> cm.CostBreakdown:
    """DELIVERY charges (STT 0.1% on buy AND sell, delivery stamp duty, DP charge on the sell, brokerage, exchange, SEBI, GST) on every trade -
    also on one bought and sold the same day. This is the systems' own `cost_model: delivery` setting (config/settings.yaml); the exchange
    would charge the cheaper intraday rates to a same-day round trip, so this is the conservative reading."""
    return cm.round_trip_cost(entry_price, exit_price, qty, Side.BUY, Horizon.LONG_TERM)


def make_trade(variant, sym, df15, e_sig, e_fill, e_price, x_sig, x_fill, x_price, reason, is_open=False) -> Trade | None:
    qty = int(INVEST // e_price)
    if qty < 1:
        return None
    gross = (x_price - e_price) * qty
    c = trip_cost(e_price, x_price, qty)
    costs = c.total
    ts = df15["ts"]
    return Trade(variant, sym, ts.iloc[e_sig] + pd.Timedelta(minutes=15), ts.iloc[e_fill], e_price, qty, qty * e_price,
                 ts.iloc[x_sig] + pd.Timedelta(minutes=15), ts.iloc[x_sig] + pd.Timedelta(minutes=15) if is_open else ts.iloc[x_fill],
                 x_price, reason, gross, costs, gross - costs, (gross - costs) / (qty * e_price), x_sig - e_fill + 1, is_open,
                 cost_brokerage=c.brokerage, cost_stt=c.stt, cost_stamp=c.stamp_duty, cost_dp=c.dp_charge,
                 cost_other=c.exchange_txn + c.sebi_fee + c.gst)


def simulate(sym: str, df15: pd.DataFrame, aligned: pd.DataFrame, window: set[date], regular: set[date]) -> tuple[list[Trade], list[Trade], list[Trade], list[dict]]:
    m = macd_ind(df15["close"].astype(float))
    mac, sig = m["macd"].to_numpy(), m["signal"].to_numpy()
    valid = ~(np.isnan(mac) | np.isnan(sig))
    above = np.where(valid, mac > sig, False)
    below = np.where(valid, mac < sig, False)
    bull_cross = np.zeros(len(df15), bool)
    bull_cross[1:] = valid[1:] & valid[:-1] & above[1:] & ~above[:-1]       # was at/below, now above (same as the live runner's pm <= ps and macd > sig)
    fast = aligned[FAST_TFS]
    fvalid = ~fast.isna().any(axis=1).to_numpy()
    fbull = fast.fillna(True).astype(bool).all(axis=1).to_numpy() & fvalid
    fbear = (~fast.fillna(True).astype(bool)).all(axis=1).to_numpy() & fvalid
    live_exit = np.zeros(len(df15), bool)
    live_exit[1:] = fvalid[1:] & fvalid[:-1] & ~fbull[1:] & fbull[:-1]
    fcount = np.where(fvalid, fast.fillna(False).astype(bool).sum(axis=1).to_numpy(), -1)
    # The Muhurat hour (and any other off-session bar) stays in the indicators, as it does in the live history, but nothing is decided
    # or filled on it: a Friday 15:15 signal is filled at Monday's 09:15 open, not at the Sunday evening bar.
    keep = df15["ts"].dt.date.isin(regular).to_numpy()
    mac, sig, above, below, bull_cross, fbull, fbear, live_exit, fcount = (a[keep] for a in (mac, sig, above, below, bull_cross, fbull, fbear, live_exit, fcount))
    df15 = df15[keep].reset_index(drop=True)
    opens, closes = df15["open"].to_numpy(float), df15["close"].to_numpy(float)
    # FILL PRICE = the price at the instant the previous bar closed. That is the next bar's open - EXCEPT for the 15:15 bar: the stored history
    # replaces it (history_store.settle_closing_bars) by one flat bar whose "open" is the 15:30 official closing price, which does not exist at 15:15.
    # Filling a 15:00-bar signal at that price would peek 15 minutes ahead, so there the fill is the 15:00 bar's close (= the last price known at 15:15).
    is_closing_bar = ((df15["ts"].dt.hour == 15) & (df15["ts"].dt.minute == 15)).to_numpy()
    opens = np.where(is_closing_bar, np.r_[closes[:1], closes[:-1]], opens)
    days = df15["ts"].dt.date.to_numpy()
    n = len(df15)
    ordinal = {d: k for k, d in enumerate(sorted(set(days)))}
    # the decision arrays the simulation runs on, kept so the truncated-data replay can be compared with them bar by bar
    dec = pd.DataFrame({"ts": df15["ts"], "cross": bull_cross, "below": below, "fbear": fbear, "fbull": fbull, "live_exit": live_exit})
    skipped: list[dict] = []
    forced, base, live = [], [], []
    hold_forced, hold_base = [], []

    def run(rule: str, out: list[Trade], with_native_counterfactual: bool = False, hold: bool = False) -> None:
        """hold=True is DELIVERY-HOLD: nothing may be sold on the day it was bought - an exit signal counts only if its fill falls on a LATER
        session day (a sell signalled on the 15:15 bar fills at the next morning's open, so it still counts). Every such trade is carried overnight."""
        pos = None                                  # (signal index, fill index)
        i = 1
        while i < n:
            if pos is None:
                if bull_cross[i] and days[i] in window and i + 1 < n:
                    if int(INVEST // opens[i + 1]) < 1:
                        if rule == "forced":
                            skipped.append({"symbol": sym, "ts": df15["ts"].iloc[i] + pd.Timedelta(minutes=15), "price": opens[i + 1],
                                            "why": f"one share costs more than Rs {INVEST:,.0f}"})
                    else:
                        pos = (i, i + 1)
                i += 1
                continue
            e_sig, e_fill = pos
            hit_pred = fbear[i] if rule == "forced" else False
            hit_native = below[i] if rule in ("forced", "native") else False
            hit_live = live_exit[i] if rule == "live" else False
            if i >= e_fill and (hit_pred or hit_native or hit_live):
                xf = i + 1
                if hold and not (xf < n and days[xf] > days[e_fill]):
                    i += 1
                    continue
                if xf >= n:                                  # sell signalled on the last bar of the data: it would be filled tomorrow
                    i += 1
                    continue
                reason = (REASON_FORCED if (hit_pred and not hit_native) else REASON_NATIVE) if rule != "live" else REASON_LIVE
                t = make_trade(rule, sym, df15, e_sig, e_fill, opens[e_fill], i, xf, opens[xf], reason)
                if t is not None:
                    t.nights_held = ordinal[days[xf]] - ordinal[days[e_fill]]
                    t.fast_bull_at_signal = int(fcount[e_sig])
                    if with_native_counterfactual and hit_pred and not hit_native:
                        k = next((j for j in range(i + 1, n) if below[j]), None)
                        if k is not None and k + 1 < n:
                            cost = trip_cost(t.entry_price, opens[k + 1], t.qty).total
                            t.native_exit_signal_ts = df15["ts"].iloc[k] + pd.Timedelta(minutes=15)
                            t.native_exit_price = float(opens[k + 1])
                            t.native_net = (opens[k + 1] - t.entry_price) * t.qty - cost
                        else:
                            t.native_exit_signal_ts = None            # the plain exit had not come by the end of the data
                            t.native_exit_price = float(closes[-1])
                            cost = trip_cost(t.entry_price, closes[-1], t.qty).total
                            t.native_net = (closes[-1] - t.entry_price) * t.qty - cost
                    elif with_native_counterfactual:
                        t.native_exit_signal_ts, t.native_exit_price, t.native_net = t.exit_signal_ts, t.exit_price, t.net
                    out.append(t)
                pos = None
            i += 1
        if pos is not None:
            e_sig, e_fill = pos
            t = make_trade(rule, sym, df15, e_sig, e_fill, opens[e_fill], n - 1, n - 1, closes[-1], REASON_OPEN, is_open=True)
            if t is not None:
                t.nights_held = ordinal[days[n - 1]] - ordinal[days[e_fill]]
                t.fast_bull_at_signal = int(fcount[e_sig])
                out.append(t)

    run("forced", forced, with_native_counterfactual=True)
    run("native", base)
    run("live", live)
    run("forced", hold_forced, hold=True)
    run("native", hold_base, hold=True)
    return forced, base, live, skipped, dec, hold_forced, hold_base


# ------------------------------------------------------------------------------------------------- statistics
def stats(df: pd.DataFrame) -> dict:
    closed = df[~df["is_open"]] if len(df) else df
    if closed.empty:
        return {"Trades closed": 0, "Wins": 0, "Win rate": np.nan, "Gross P&L": 0.0, "Costs": 0.0, "Net P&L": 0.0, "Avg gross / trade": np.nan, "Avg cost / trade": np.nan, "Avg net / trade": np.nan,
                "Profit factor": np.nan, "Avg 15m bars held": np.nan, "Invested (sum)": 0.0, "Net return on invested": np.nan}
    win = closed["net"] > 0
    loss_sum = -closed.loc[~win, "net"].sum()
    return {"Trades closed": len(closed), "Wins": int(win.sum()), "Win rate": win.mean(), "Gross P&L": closed["gross"].sum(),
            "Costs": closed["costs"].sum(), "Net P&L": closed["net"].sum(), "Avg gross / trade": closed["gross"].mean(), "Avg cost / trade": closed["costs"].mean(),
            "Avg net / trade": closed["net"].mean(),
            "Profit factor": (closed.loc[win, "net"].sum() / loss_sum) if loss_sum > 0 else np.nan,
            "Avg 15m bars held": closed["bars_held"].mean(), "Invested (sum)": closed["invested"].sum(),
            "Net return on invested": closed["net"].sum() / closed["invested"].sum()}


def rank_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """One row per (group, stock) for the closed trades, ranked within the group by net P&L (best = 1)."""
    closed = df[~df["is_open"]]
    if closed.empty:
        return pd.DataFrame()
    g = closed.groupby(by + ["symbol"]).agg(trades=("net", "size"), wins=("net", lambda s: int((s > 0).sum())), gross=("gross", "sum"),
                                            costs=("costs", "sum"), net=("net", "sum"), invested=("invested", "sum"),
                                            best_trade=("net", "max"), worst_trade=("net", "min")).reset_index()
    g["win_rate"] = g["wins"] / g["trades"]
    g["return_pct"] = g["net"] / g["invested"]
    g = g.sort_values(by + ["net", "symbol"], ascending=[True] * len(by) + [False, True])
    g.insert(len(by), "rank", g.groupby(by).cumcount() + 1)
    return g.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------- Excel
HEAD_FILL = PatternFill("solid", fgColor="1F3A5F")
BANNER_FILL = PatternFill("solid", fgColor="DCE6F2")
MONEY = '[Color10]#,##0.00;[Red]-#,##0.00;0.00'
PRICE = "#,##0.00"
PCT = "0.0%"
NUM = "#,##0.00"
INT = "#,##0"


def put_table(ws, df: pd.DataFrame, r: int, c: int = 1, fmts: dict | None = None, widths: bool = True) -> int:
    fmts = fmts or {}
    for j, col in enumerate(df.columns):
        cell = ws.cell(r, c + j, col)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), 1):
        for j, v in enumerate(row):
            if v is pd.NaT or v is None:
                v = None
            elif isinstance(v, pd.Timestamp):
                v = v.strftime("%Y-%m-%d %H:%M")
            elif isinstance(v, date):
                v = v.strftime("%Y-%m-%d")
            elif isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v)):
                v = None
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            elif isinstance(v, (np.bool_,)):
                v = bool(v)
            cell = ws.cell(r + i, c + j, v)
            f = fmts.get(df.columns[j])
            if f:
                cell.number_format = f
    if widths:
        for j, col in enumerate(df.columns):
            letter = get_column_letter(c + j)
            longest = max([len(str(col))] + [len(str(x)) for x in df.iloc[:, j].head(300)]) if len(df) else len(str(col))
            ws.column_dimensions[letter].width = max(ws.column_dimensions[letter].width or 0, min(max(10, longest + 2), 48))
    return r + len(df) + 2


def banner(ws, r: int, text: str, ncols: int = 10) -> int:
    for j in range(1, ncols + 1):
        ws.cell(r, j).fill = BANNER_FILL
    ws.cell(r, 1, text).font = Font(bold=True, size=12)
    return r + 1


TRADE_FMT = {"entry_price": PRICE, "exit_price": PRICE, "invested": PRICE, "gross": MONEY, "costs": NUM, "net": MONEY, "ret_pct": "0.00%",
             "native_exit_price": PRICE, "native_net": MONEY, "net_if_native_exit": MONEY, "forced_exit_gain": MONEY}
RANK_FMT = {"gross": MONEY, "costs": NUM, "net": MONEY, "invested": INT, "best_trade": MONEY, "worst_trade": MONEY, "win_rate": PCT, "return_pct": "0.00%"}
STAT_FMT = {"Win rate": PCT, "Gross P&L": MONEY, "Costs": NUM, "Net P&L": MONEY, "Avg gross / trade": MONEY, "Avg cost / trade": NUM, "Avg net / trade": MONEY, "Profit factor": NUM,
            "Avg 15m bars held": "0.0", "Invested (sum)": INT, "Net return on invested": "0.00%"}


def trip_net_with_slippage(df: pd.DataFrame, slip_pct: float) -> pd.Series:
    """Net P&L of every trade if each fill (buy and sell) were worse by slip_pct of its price."""
    return df["net"] - (df["entry_price"] + df["exit_price"]) * df["qty"] * slip_pct


# ------------------------------------------------------------------------------------------------- audits
def _ns(s: pd.Series) -> np.ndarray:
    return s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()


def replay_check(sym: str, dfs: dict, dec: pd.DataFrame, window: set[date], strict: bool) -> dict:
    """PROOF THAT NO FUTURE CANDLE IS USED. For every 15m decision bar in the window, every timeframe's series is cut to the bars that had
    CLOSED by that bar's close (strictly before it when strict) - later candles are physically removed - and the five decision flags
    (15m bull cross, 15m below signal, 1m+3m+5m+10m all bearish, all bullish, live-rule edge) are recomputed from that truncated data
    alone. They are compared with the flags the simulation used, which were computed once over the whole month."""
    d15 = dfs["15m"]
    c15 = d15["close"].astype(float).to_numpy()
    pos_of = {t: k for k, t in enumerate(d15["ts"])}
    t15_close = _ns(d15["ts"] + pd.Timedelta(minutes=15))
    fast = {tf: (dfs[tf]["close"].astype(float).to_numpy(), _ns(dfs[tf]["ts"] + pd.Timedelta(minutes=TF_MIN[tf]))) for tf in FAST_TFS}
    memo: dict[int, tuple] = {}

    def fast_state(k: int) -> tuple[bool, bool, bool]:
        if k in memo:
            return memo[k]
        bulls = []
        for tf, (cl, cts) in fast.items():
            j = int(np.searchsorted(cts, t15_close[k], side="left" if strict else "right"))   # bars closed by the decision instant
            if j == 0:
                bulls.append(None)
                continue
            m = macd_ind(pd.Series(cl[:j]))                     # ONLY those bars exist for this computation
            a, b = m["macd"].iloc[-1], m["signal"].iloc[-1]
            bulls.append(None if (np.isnan(a) or np.isnan(b)) else bool(a > b))
        ok = all(x is not None for x in bulls)
        memo[k] = (ok, ok and all(bulls), ok and not any(bulls))     # (all four have a value, all bullish, all bearish)
        return memo[k]

    checked, bad = 0, []
    for row in dec.itertuples(index=False):
        if row.ts.date() not in window:
            continue
        k = pos_of[row.ts]
        m = macd_ind(pd.Series(c15[:k + 1]))                     # the 15m series up to and including this bar, nothing later
        mac, sg = m["macd"].to_numpy(), m["signal"].to_numpy()
        v = ~(np.isnan(mac) | np.isnan(sg))
        ab = np.where(v, mac > sg, False)
        cross = bool(k >= 1 and v[k] and v[k - 1] and ab[k] and not ab[k - 1])
        below = bool(v[k] and mac[k] < sg[k])
        ok_now, bull_now, bear_now = fast_state(k)
        ok_prev, bull_prev, _ = fast_state(k - 1) if k >= 1 else (False, False, False)
        live = bool(k >= 1 and ok_now and ok_prev and not bull_now and bull_prev)
        got = (cross, below, bool(bear_now), bool(bull_now), live)
        want = (bool(row.cross), bool(row.below), bool(row.fbear), bool(row.fbull), bool(row.live_exit))
        checked += 1
        if got != want:
            bad.append({"symbol": sym, "bar": str(row.ts), "replayed(cross,below,all_bear,all_bull,live)": str(got), "used(...)": str(want)})
    return {"symbol": sym, "bars_replayed": checked, "flags_compared": checked * 5, "mismatches": len(bad), "details": bad}


def fill_audit(F: pd.DataFrame, opens_1m: dict[str, pd.Series], closes_1m: dict[str, pd.Series]) -> dict:
    """Every fill is at the open of a 15m bar = the price at that exact minute. Check it against the 1m candle that starts then."""
    n = hit = 0
    worst = 0.0
    off = []
    for t in F.itertuples(index=False):
        for ts, px in ((t.entry_fill_ts, t.entry_price), (None if t.is_open else t.exit_fill_ts, t.exit_price)):
            if ts is None:
                continue
            if ts.hour == 15 and ts.minute == 15:        # no 1m bar starts at 15:15 (settled): the price then is the close of the 15:14 minute
                o = closes_1m[t.symbol].get(ts - pd.Timedelta(minutes=1))
            else:
                o = opens_1m[t.symbol].get(ts)
            n += 1
            if o is not None and abs(float(o) - px) < 0.005:
                hit += 1
            elif o is not None:
                worst = max(worst, abs(float(o) - px))
                off.append({"symbol": t.symbol, "fill time": ts.strftime("%Y-%m-%d %H:%M"), "15m open used": px, "1m open": float(o)})
    return {"fills": n, "same_as_1m_open": hit, "other": n - hit, "worst_gap": worst, "examples": off[:25]}


# ------------------------------------------------------------------------------------------------- the whole run
def build_context(settings, weeks: int, invest: float, replay: bool = True) -> dict:
    global INVEST
    INVEST = invest
    symbols = load_universe(settings, "nifty50")
    all_days = session_days(symbols)
    last = all_days[-1]
    first_monday = last - timedelta(days=last.weekday()) - timedelta(weeks=weeks - 1)
    days = [d for d in all_days if d >= first_monday]
    window = set(days)
    week_of = {d: 1 + (d - first_monday).days // 7 for d in days}
    print(f"sessions in the report window: {len(days)} ({days[0]} .. {days[-1]}), {weeks} weeks from {first_monday}", flush=True)

    res = {True: {"F": [], "B": [], "L": [], "H": [], "HB": []}, False: {"F": [], "B": [], "L": [], "H": [], "HB": []}}      # strict / inclusive alignment
    skipped_all, missing, replays, opens_1m, closes_1m = [], [], [], {}, {}
    for n_sym, sym in enumerate(symbols, 1):
        dfs = {tf: load_tf(sym, tf) for tf in ("15m", *FAST_TFS)}
        if any(v is None for v in dfs.values()):
            missing.append(sym)
            continue
        opens_1m[sym] = dfs["1m"].set_index("ts")["open"]
        closes_1m[sym] = dfs["1m"].set_index("ts")["close"]
        states = {tf: bullish_states(dfs[tf], TF_MIN[tf]) for tf in FAST_TFS}
        for strict in (True, False):
            f, b, l, sk, dec, h, hb = simulate(sym, dfs["15m"], align(dfs["15m"], states, strict), window, set(all_days))
            res[strict]["H"] += h
            res[strict]["HB"] += hb
            res[strict]["F"] += f
            res[strict]["B"] += b
            res[strict]["L"] += l
            if strict:
                skipped_all += sk
                if replay:
                    replays.append(replay_check(sym, dfs, dec, window, True))
        if n_sym % 10 == 0:
            print(f"  {n_sym}/{len(symbols)} stocks simulated{' and replayed' if replay else ''}", flush=True)
    print(f"symbols simulated: {len(symbols) - len(missing)}  missing data: {missing}")

    def frame(trades: list[Trade]) -> pd.DataFrame:
        df = pd.DataFrame([asdict(t) for t in trades])
        if df.empty:
            return df
        df["sig_day"] = df["exit_signal_ts"].dt.date
        df["week"] = df["sig_day"].map(week_of).fillna(0).astype(int)       # 0 = sold after the window (never happens: the window ends at the last session)
        df["entry_day"] = df["entry_signal_ts"].dt.date
        df["held_overnight"] = df["nights_held"] > 0
        return df.sort_values(["exit_signal_ts", "symbol"]).reset_index(drop=True)

    out = {"symbols": symbols, "all_days": all_days, "days": days, "window": window, "week_of": week_of, "weeks": weeks, "first_monday": first_monday,
           "skipped": skipped_all, "missing": missing, "replays": replays, "invest": invest}
    for key, strict in (("", True), ("_inc", False)):
        out["F" + key], out["B" + key], out["L" + key], out["H" + key], out["HB" + key] = (frame(res[strict][k]) for k in ("F", "B", "L", "H", "HB"))
    if replay:
        out["fills"] = fill_audit(out["F"], opens_1m, closes_1m)
    return out


# ------------------------------------------------------------------------------------------------- the readable trade book
REASON_SHORT = {REASON_FORCED: "FORCED - 1m+3m+5m+10m all bearish", REASON_NATIVE: "NATIVE - 15m MACD below signal",
                REASON_LIVE: "LIVE RULE - a fast timeframe turned bearish", REASON_OPEN: "STILL OPEN - marked at last close"}
TB_FMT = {"Buy price": PRICE, "Sell price": PRICE, "Invested": PRICE, "Gross P&L": MONEY, "Brokerage": NUM, "STT": NUM, "Stamp duty": NUM, "DP charge": NUM,
          "Other charges": NUM, "Total costs": NUM, "Net P&L": MONEY, "Return %": "0.00%", "Qty": INT}


def trade_book(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trade, the date and the time of every step in separate columns."""
    if df.empty:
        return pd.DataFrame()
    d, t = (lambda s: s.dt.strftime("%Y-%m-%d")), (lambda s: s.dt.strftime("%H:%M"))
    o = df["is_open"].to_numpy()
    blank = lambda s: pd.Series(np.where(o, "open", s), index=s.index)
    return pd.DataFrame({
        "Week": ["Week %d" % w if w else "-" for w in df["week"]], "Stock": df["symbol"],
        "Buy signal date": d(df["entry_signal_ts"]), "Buy signal time": t(df["entry_signal_ts"]),
        "Buy date": d(df["entry_fill_ts"]), "Buy time": t(df["entry_fill_ts"]), "Buy price": df["entry_price"], "Qty": df["qty"], "Invested": df["invested"],
        "Sell signal date": blank(d(df["exit_signal_ts"])), "Sell signal time": blank(t(df["exit_signal_ts"])),
        "Sell date": blank(d(df["exit_fill_ts"])), "Sell time": blank(t(df["exit_fill_ts"])), "Sell price": df["exit_price"],
        "Exit reason": df["exit_reason"].map(REASON_SHORT), "Nights held": df["nights_held"], "Held overnight": np.where(df["nights_held"] > 0, "YES", "no - same day"),
        "15m bars held": df["bars_held"], "Gross P&L": df["gross"], "Brokerage": df["cost_brokerage"], "STT": df["cost_stt"], "Stamp duty": df["cost_stamp"],
        "DP charge": df["cost_dp"], "Other charges": df["cost_other"], "Total costs": df["costs"], "Net P&L": df["net"], "Return %": df["ret_pct"],
        "Open position": np.where(o, "YES - not in totals", "")})


def order_blotter(df: pd.DataFrame) -> pd.DataFrame:
    """Every buy and every sell as its own line (the order book): date, time, stock, side, price, qty, value, the charges of that leg."""
    rows = []
    for t in df.itertuples(index=False):
        rows.append({"ts": t.entry_fill_ts, "Date": t.entry_fill_ts.strftime("%Y-%m-%d"), "Time": t.entry_fill_ts.strftime("%H:%M"), "Stock": t.symbol, "Side": "BUY",
                     "Price": t.entry_price, "Qty": t.qty, "Value": t.entry_price * t.qty, "Why": "native 15m MACD bullish cross (signal at " + t.entry_signal_ts.strftime("%H:%M") + ")",
                     "Week": f"Week {t.week}" if t.week else "-"})
        if not t.is_open:
            rows.append({"ts": t.exit_fill_ts, "Date": t.exit_fill_ts.strftime("%Y-%m-%d"), "Time": t.exit_fill_ts.strftime("%H:%M"), "Stock": t.symbol, "Side": "SELL",
                         "Price": t.exit_price, "Qty": t.qty, "Value": t.exit_price * t.qty,
                         "Why": REASON_SHORT.get(t.exit_reason, t.exit_reason) + " (signal at " + t.exit_signal_ts.strftime("%Y-%m-%d %H:%M") + f"); trade net {t.net:,.2f}",
                         "Week": f"Week {t.week}" if t.week else "-"})
    b = pd.DataFrame(rows).sort_values(["ts", "Stock", "Side"]).drop(columns="ts").reset_index(drop=True)
    return b[["Date", "Time", "Stock", "Side", "Price", "Qty", "Value", "Why", "Week"]]


# ------------------------------------------------------------------------------------------------- Excel
def week_table(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    rows = []
    for w in range(1, ctx["weeks"] + 1):
        wdays = [d for d in ctx["days"] if ctx["week_of"][d] == w]
        rows.append({"Week": f"Week {w}", "From": wdays[0].strftime("%a %d-%b") if wdays else "", "To": wdays[-1].strftime("%a %d-%b") if wdays else "",
                     "Sessions": len(wdays), **stats(df[df["week"] == w])})
    return pd.DataFrame(rows)


def day_table(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    rows, cum = [], 0.0
    for d in ctx["days"]:
        sub = df[(df["sig_day"] == d) & ~df["is_open"]]
        st = stats(sub.assign(is_open=False))
        cum += st["Net P&L"]
        by_stock = sub.groupby("symbol")["net"].sum().sort_values(ascending=False)
        rows.append({"Week": f"Week {ctx['week_of'][d]}", "Date": d.strftime("%a %d-%b-%Y"),
                     **{k: v for k, v in st.items() if k in ("Trades closed", "Wins", "Win rate", "Gross P&L", "Costs", "Net P&L")}, "Cumulative net P&L": cum,
                     "Best stock": f"{by_stock.index[0]} ({by_stock.iloc[0]:,.0f})" if len(by_stock) else "",
                     "Worst stock": f"{by_stock.index[-1]} ({by_stock.iloc[-1]:,.0f})" if len(by_stock) else ""})
    return pd.DataFrame(rows)


def write_main_workbook(ctx: dict, out: Path) -> pd.DataFrame:
    F, B, L, F_inc, B_inc, L_inc = (ctx[k] for k in ("F", "B", "L", "F_inc", "B_inc", "L_inc"))
    days, week_of, window, weeks, invest = ctx["days"], ctx["week_of"], ctx["window"], ctx["weeks"], ctx["invest"]
    skipped_all, missing = ctx["skipped"], ctx["missing"]

    forced_only = F[(F["exit_reason"] == REASON_FORCED) & ~F["is_open"]].copy()
    forced_only["bars_earlier_than_native"] = [
        (int(round((nat - sig).total_seconds() / 60 / 15)) if pd.notna(nat) else None)
        for sig, nat in zip(forced_only["exit_signal_ts"], forced_only["native_exit_signal_ts"])]
    forced_only["net_if_native_exit"] = forced_only["native_net"]
    forced_only["forced_exit_gain"] = forced_only["net"] - forced_only["native_net"]

    # signals log (date and time in separate columns)
    sig_rows = []
    for t in F.itertuples(index=False):
        sig_rows.append({"_ts": t.entry_signal_ts, "_day": t.entry_signal_ts.date(), "Signal date": t.entry_signal_ts.strftime("%Y-%m-%d"), "Signal time": t.entry_signal_ts.strftime("%H:%M"),
                         "Stock": t.symbol, "Signal": "BUY (native 15m MACD bullish cross)", "Fill date": t.entry_fill_ts.strftime("%Y-%m-%d"), "Fill time": t.entry_fill_ts.strftime("%H:%M"),
                         "Fill price": t.entry_price, "Qty": t.qty, "Invested": t.invested, "Note": "" if not t.is_open else REASON_OPEN})
        if not t.is_open:
            note = ""
            if t.exit_reason == REASON_FORCED:
                note = ("the plain 15m sell would have come at " + t.native_exit_signal_ts.strftime("%Y-%m-%d %H:%M")) if pd.notna(t.native_exit_signal_ts) \
                    else "the plain 15m sell had not come by the end of the data"
            sig_rows.append({"_ts": t.exit_signal_ts, "_day": t.exit_signal_ts.date(), "Signal date": t.exit_signal_ts.strftime("%Y-%m-%d"), "Signal time": t.exit_signal_ts.strftime("%H:%M"),
                             "Stock": t.symbol, "Signal": "SELL - FORCED (1m+3m+5m+10m all bearish)" if t.exit_reason == REASON_FORCED else "SELL - native 15m MACD",
                             "Fill date": t.exit_fill_ts.strftime("%Y-%m-%d"), "Fill time": t.exit_fill_ts.strftime("%H:%M"), "Fill price": t.exit_price, "Qty": t.qty, "Invested": t.invested,
                             "Note": f"{note}; trade net {t.net:,.2f}".strip("; ")})
    S = pd.DataFrame(sig_rows).sort_values(["_ts", "Stock"]).reset_index(drop=True)
    S["week"] = S["_day"].map(week_of).fillna(0).astype(int)
    S = S[S["_day"].isin(window)].reset_index(drop=True)
    is_buy = S["Signal"].str.startswith("BUY")

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "Native 15m entry + predicted exit (1m / 3m / 5m / 10m) - NIFTY 50 month backtest - DELIVERY, no future candles"
    ws["A1"].font = Font(bold=True, size=14)
    notes = [
        f"Window: {days[0]:%a %d-%b-%Y} to {days[-1]:%a %d-%b-%Y}: {len(days)} trading sessions in {weeks} Monday-Friday weeks "
        f"(holidays 10-Nov and 24-Nov and the Sunday 8-Nov Muhurat hour are not sessions). Earlier days of the data are MACD warm-up only.",
        "DELIVERY: a position is never squared off at the end of the day. It is carried over the close, nights and weekends until the exit signal; a BUY signalled on the 15:15 bar "
        "is filled at the next session's 09:15 open. Every trade is charged DELIVERY rates (the systems' cost_model: delivery setting), also the ones that happen to be sold the same day.",
        "Entry: native 15m MACD bullish cross on the closed 15m bar; bought at the NEXT 15m bar's open.",
        "Exit (first that happens, checked on every closed 15m bar): FORCED - MACD below its signal line on ALL of 1m, 3m, 5m and 10m (each timeframe's last closed bar) although the 15m MACD has not "
        "turned; or NATIVE - the 15m MACD itself below its signal line. Sold at the next 15m bar's open.",
        f"NO FUTURE DATA: every decision uses only candles that had closed. The headline numbers are the STRICT version: a 1m/3m/5m/10m bar that closes at the very same instant as the 15m bar "
        f"is NOT used (only bars closed strictly before). The looser version is shown in section B. The replay in section B removes the future candles physically and recomputes every decision.",
        f"Capital unlimited; each trade buys floor(Rs {invest:,.0f} / price) shares, so it never exceeds Rs {invest:,.0f}; no cap on the number of trades; one open position per stock. No slippage is added "
        "(the sensitivity to slippage is in the trade-selection workbook).",
        "A trade belongs to the day / week its SELL signal fired. Positions still open at the end of the data are listed on the Trades sheet and are NOT in the closed totals.",
        "DELIVERY-HOLD (section C and the 'Delivery Hold' sheets) is the stricter reading of delivery: a position is NEVER sold on the day it was bought, so every trade spends at least one night in the "
        "account. Same entries, same no-future-data rules; an exit signal that fires on the buy day is ignored and the rule is checked again from the next bar.",
        "Fills: a fill is the open of the next 15m bar = the price at the instant the signal bar closed. The stored history turns the 15:15 bar into one flat bar at the 15:30 closing price, "
        "so a signal on the 15:00 bar is filled at that bar's close (the last price known at 15:15) - not at the later closing price.",
        "DELIVERY-HOLD (section C and the 'Delivery Hold' sheets) is the stricter reading of delivery: a position is NEVER sold on the day it was bought, so every trade spends at least one night in the "
        "account. Same entries, same no-future-data rules; an exit signal that fires on the buy day is ignored and the rule is checked again from the next bar.",
        "Fills: a fill is the open of the next 15m bar = the price at the instant the signal bar closed. The stored history turns the 15:15 bar into one flat bar at the 15:30 closing price, "
        "so a signal on the 15:00 bar is filled at that bar's close (the last price known at 15:15) - not at the later closing price.",
        "Data: Angel One native candles for each timeframe, normalised exactly like the live systems' warm-up history.",
    ]
    r = 3
    for line in notes:
        ws.cell(r, 1, line).alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
        ws.row_dimensions[r].height = 46
        r += 1
    r += 1

    r = banner(ws, r, "A. Delivery check - how long were the positions held? (your rule, closed trades)")
    closed = F[~F["is_open"]]
    dl = []
    for name, sub in (("All closed trades", closed), ("Bought and sold the SAME day", closed[closed["nights_held"] == 0]),
                      ("CARRIED OVERNIGHT (1 or more nights)", closed[closed["nights_held"] > 0]), ("  of which 2+ nights", closed[closed["nights_held"] >= 2])):
        s = stats(sub)
        dl.append({"Group": name, "Trades": s["Trades closed"], "Share of trades": len(sub) / max(1, len(closed)), "Net P&L": s["Net P&L"], "Gross P&L": s["Gross P&L"], "Costs": s["Costs"],
                   "Win rate": s["Win rate"], "Avg nights held": float(sub["nights_held"].mean()) if len(sub) else np.nan, "Max nights": int(sub["nights_held"].max()) if len(sub) else 0})
    r = put_table(ws, pd.DataFrame(dl), r, 1, {**STAT_FMT, "Share of trades": PCT, "Avg nights held": "0.00"})
    cc = pd.DataFrame([{"Charge": k, "Total Rs": float(closed[c].sum()), "Per trade Rs": float(closed[c].mean()), "Share of all costs": float(closed[c].sum() / closed["costs"].sum())}
                       for k, c in (("Brokerage", "cost_brokerage"), ("STT (0.1% buy + 0.1% sell)", "cost_stt"), ("Stamp duty", "cost_stamp"), ("DP charge (sell)", "cost_dp"),
                                    ("Exchange + SEBI + GST", "cost_other"), ("TOTAL", "costs"))])
    r = put_table(ws, cc, r, 1, {"Total Rs": NUM, "Per trade Rs": NUM, "Share of all costs": PCT})
    openp = F[F["is_open"]]
    if len(openp):
        ws.cell(r - 1, 1, f"Still held when the data ends (delivery): {len(openp)} positions, Rs {openp['invested'].sum():,.0f} invested; if sold at the last close: gross {openp['gross'].sum():,.2f}, "
                          f"costs {openp['costs'].sum():,.2f}, net {openp['net'].sum():,.2f}. NOT included in any total below.")
        r += 1

    r = banner(ws, r, "B. No-future-data audit")
    rep = ctx["replays"]
    if rep:
        n_bars, n_bad = sum(x["bars_replayed"] for x in rep), sum(x["mismatches"] for x in rep)
        fa = ctx["fills"]
        aud = pd.DataFrame([
            {"Check": "Truncated replay: 15m decision bars recomputed using ONLY candles closed by that moment (all 5 timeframes cut)", "Result": f"{n_bars:,} bars, {n_bars * 5:,} decision flags compared"},
            {"Check": "  ...flags that differ from the ones the backtest used", "Result": f"{n_bad}"},
            {"Check": "Fill prices equal to the real 1m price at that exact minute (the 1m open; for a 15:15 fill the close of the 15:14 minute)", "Result": f"{fa['same_as_1m_open']:,} of {fa['fills']:,}"},
            {"Check": "  ...largest gap on the others, Rs", "Result": f"{fa['worst_gap']:.2f}"},
        ])
        r = put_table(ws, aud, r, 1)
    cmp_inc = pd.DataFrame([
        {"Exit rule": "YOUR RULE (forced OR native 15m exit)", **{f"STRICT {k}": v for k, v in stats(F).items() if k in ("Trades closed", "Net P&L")},
         **{f"inclusive {k}": v for k, v in stats(F_inc).items() if k in ("Trades closed", "Net P&L")}},
        {"Exit rule": "BASELINE (native 15m exit only)", **{f"STRICT {k}": v for k, v in stats(B).items() if k in ("Trades closed", "Net P&L")},
         **{f"inclusive {k}": v for k, v in stats(B_inc).items() if k in ("Trades closed", "Net P&L")}},
        {"Exit rule": "LIVE Sys3 CODE (a fast timeframe turns bearish)", **{f"STRICT {k}": v for k, v in stats(L).items() if k in ("Trades closed", "Net P&L")},
         **{f"inclusive {k}": v for k, v in stats(L_inc).items() if k in ("Trades closed", "Net P&L")}}])
    ws.cell(r - 1, 1, "Strict (used for every number in this workbook) vs inclusive (a fast bar that closes at the same instant counts):").font = Font(italic=True)
    r = put_table(ws, cmp_inc, r, 1, {c: MONEY if "Net" in c else INT for c in cmp_inc.columns if c != "Exit rule"})

    r = banner(ws, r, "C. Does the forced exit help?  Same entries, three different exits (closed trades)")
    cmp_rows = []
    for name, df in (("YOUR RULE: forced exit OR native 15m exit", F), ("BASELINE: native 15m exit only", B),
                     ("LIVE Sys3 CODE TODAY: any fast timeframe turns bearish", L),
                     ("DELIVERY-HOLD: your rule, but never sold on the day it was bought", ctx["H"]),
                     ("DELIVERY-HOLD: baseline (native exit), never sold on the day it was bought", ctx["HB"])):
        s = stats(df)
        s["Open at end"] = int(df["is_open"].sum()) if len(df) else 0
        s["Open positions, unrealised net"] = float(df.loc[df["is_open"], "net"].sum()) if len(df) else 0.0
        cmp_rows.append({"Exit rule": name, **s})
    cmp = pd.DataFrame(cmp_rows)
    r = put_table(ws, cmp, r, 1, {**STAT_FMT, "Open positions, unrealised net": MONEY})
    fo = forced_only
    if len(fo):
        helped = int((fo["forced_exit_gain"] > 0).sum())
        r = banner(ws, r, "D. Where the forced exit fired before the 15m sell (your hypothesis: MACD lags)")
        facts = pd.DataFrame([
            {"Measure": "Trades closed by a forced exit", "Value": len(fo)},
            {"Measure": "  share of all closed trades", "Value": f"{len(fo) / max(1, int((~F['is_open']).sum())):.1%}"},
            {"Measure": "  of those, the forced exit beat the plain 15m exit", "Value": helped},
            {"Measure": "  of those, it was worse", "Value": int((fo["forced_exit_gain"] < 0).sum())},
            {"Measure": "Net gain (+) / loss (-) from exiting early instead of waiting for the 15m sell, total Rs", "Value": float(fo["forced_exit_gain"].sum())},
            {"Measure": "  average per forced trade, Rs", "Value": float(fo["forced_exit_gain"].mean())},
            {"Measure": "  average 15m bars earlier than the plain sell", "Value": float(fo["bars_earlier_than_native"].dropna().mean()) if fo["bars_earlier_than_native"].notna().any() else None},
        ])
        facts["Value"] = [v if isinstance(v, str) else (f"{v:,.2f}" if isinstance(v, float) else f"{v:,}") for v in facts["Value"]]
        r = put_table(ws, facts, r, 1)
    r = banner(ws, r, "E. Weeks (your rule)")
    wk = []
    for w in range(1, weeks + 1):
        wdays = [d for d in days if week_of[d] == w]
        s = stats(F[F["week"] == w])
        wk.append({"Week": f"Week {w}", "From": wdays[0].strftime("%a %d-%b") if wdays else "", "To": wdays[-1].strftime("%a %d-%b") if wdays else "", "Sessions": len(wdays), **s})
    r = put_table(ws, pd.DataFrame(wk), r, 1, STAT_FMT)
    if skipped_all:
        r = banner(ws, r, "F. Buy signals skipped: one share costs more than the Rs limit")
        r = put_table(ws, pd.DataFrame(skipped_all).drop_duplicates(), r, 1, {"price": PRICE})
    if missing:
        ws.cell(r, 1, f"Stocks with no data (not simulated): {', '.join(missing)}")
    ws.column_dimensions["A"].width = 58
    ws.sheet_view.showGridLines = False

    # Weeks + Daily
    wsw = wb.create_sheet("Weeks")
    rows = []
    for w in range(1, weeks + 1):
        wdays = [d for d in days if week_of[d] == w]
        sub = F[(F["week"] == w) & ~F["is_open"]]
        by_stock = sub.groupby("symbol")["net"].sum().sort_values(ascending=False)
        by_day = sub.groupby("sig_day")["net"].sum()
        sw = S["week"] == w
        rows.append({"Week": f"Week {w}", "From": wdays[0], "To": wdays[-1], "Sessions": len(wdays),
                     "BUY signals": int((sw & is_buy).sum()), "SELL signals (forced)": int((sw & S["Signal"].str.contains("FORCED")).sum()),
                     "SELL signals (native)": int((sw & S["Signal"].str.contains("native")).sum()), **stats(sub.assign(is_open=False)),
                     "Best day": f"{by_day.idxmax():%a %d-%b} ({by_day.max():,.0f})" if len(by_day) else "",
                     "Worst day": f"{by_day.idxmin():%a %d-%b} ({by_day.min():,.0f})" if len(by_day) else "",
                     "Best stock": f"{by_stock.index[0]} ({by_stock.iloc[0]:,.0f})" if len(by_stock) else "",
                     "Worst stock": f"{by_stock.index[-1]} ({by_stock.iloc[-1]:,.0f})" if len(by_stock) else ""})
    WK = pd.DataFrame(rows)
    WK["From"] = pd.to_datetime(WK["From"]).dt.strftime("%a %d-%b-%Y")
    WK["To"] = pd.to_datetime(WK["To"]).dt.strftime("%a %d-%b-%Y")
    put_table(wsw, WK, 1, 1, STAT_FMT)
    wsw.freeze_panes = "A2"

    wsd = wb.create_sheet("Daily")
    rows, cum = [], 0.0
    for d in days:
        sub = F[(F["sig_day"] == d) & ~F["is_open"]]
        sd = S[S["_day"] == d]
        by_stock = sub.groupby("symbol")["net"].sum().sort_values(ascending=False)
        st = stats(sub.assign(is_open=False))
        cum += st["Net P&L"]
        rows.append({"Week": f"Week {week_of[d]}", "Date": d.strftime("%a %d-%b-%Y"), "BUY signals": int(sd["Signal"].str.startswith("BUY").sum()),
                     "SELL forced": int(sd["Signal"].str.contains("FORCED").sum()), "SELL native": int(sd["Signal"].str.contains("native").sum()),
                     **{k: v for k, v in st.items() if k in ("Trades closed", "Wins", "Win rate", "Gross P&L", "Costs", "Net P&L")},
                     "Cumulative net P&L": cum,
                     "Best stock": f"{by_stock.index[0]} ({by_stock.iloc[0]:,.0f})" if len(by_stock) else "",
                     "Worst stock": f"{by_stock.index[-1]} ({by_stock.iloc[-1]:,.0f})" if len(by_stock) else ""})
    put_table(wsd, pd.DataFrame(rows), 1, 1, {**STAT_FMT, "Cumulative net P&L": MONEY})
    wsd.freeze_panes = "C2"

    # one sheet per week: day by day, signals then ranking
    sig_cols = ["Signal date", "Signal time", "Stock", "Signal", "Fill date", "Fill time", "Fill price", "Qty", "Invested", "Note"]
    for w in range(1, weeks + 1):
        wsx = wb.create_sheet(f"Week {w}")
        r = 1
        for d in [x for x in days if week_of[x] == w]:
            sub = F[(F["sig_day"] == d) & ~F["is_open"]]
            sd = S[S["_day"] == d]
            st = stats(sub.assign(is_open=False))
            r = banner(wsx, r, f"{d:%A %d-%b-%Y}   |   BUY {int(sd['Signal'].str.startswith('BUY').sum())}   SELL {int((~sd['Signal'].str.startswith('BUY')).sum())}"
                               f"   |   closed {st['Trades closed']}   net P&L {st['Net P&L']:,.2f}", 10)
            if sd.empty:
                wsx.cell(r, 1, "no signals this day")
                r += 2
                continue
            wsx.cell(r, 1, "Signals - what fired, when, and where it was filled").font = Font(bold=True)
            r = put_table(wsx, sd[sig_cols], r + 1, 1, {"Fill price": PRICE, "Invested": PRICE, "Qty": INT}, widths=False)
            rk = rank_table(sub, ["sig_day"]).drop(columns=["sig_day"], errors="ignore") if len(sub) else pd.DataFrame()
            if len(rk):
                wsx.cell(r - 1, 1, "Ranking of stocks by net P&L of trades sold today").font = Font(bold=True)
                r = put_table(wsx, rk.rename(columns={"symbol": "stock"}), r, 1, RANK_FMT, widths=False)
        for col, width in zip("ABCDEFGHIJ", (13, 13, 14, 40, 13, 11, 12, 10, 12, 60)):
            wsx.column_dimensions[col].width = width

    # rankings
    D = rank_table(F, ["sig_day"])
    wsr = wb.create_sheet("Daily Ranking")
    if len(D):
        weeks_col = ["Week %d" % week_of[x] for x in D["sig_day"]]
        D["sig_day"] = pd.to_datetime(D["sig_day"]).dt.strftime("%a %d-%b-%Y")
        D.insert(0, "week", weeks_col)
        put_table(wsr, D.rename(columns={"sig_day": "day", "symbol": "stock"}), 1, 1, RANK_FMT)
        wsr.freeze_panes = "A2"
        wsr.auto_filter.ref = wsr.dimensions
    W = rank_table(F, ["week"])
    wsk = wb.create_sheet("Weekly Ranking")
    if len(W):
        W["week"] = W["week"].map(lambda x: f"Week {x}")
        put_table(wsk, W.rename(columns={"symbol": "stock"}), 1, 1, RANK_FMT)
        wsk.freeze_panes = "A2"
        wsk.auto_filter.ref = wsk.dimensions
    M = rank_table(F.assign(all="Month"), ["all"]).drop(columns=["all"])
    wsm = wb.create_sheet("Month Ranking")
    if len(M):
        put_table(wsm, M.rename(columns={"symbol": "stock"}), 1, 1, RANK_FMT)
        wsm.freeze_panes = "A2"

    wsx = wb.create_sheet("Day x Stock")
    closed_w = F[~F["is_open"] & F["sig_day"].isin(window)]
    if len(closed_w):
        mat = closed_w.pivot_table(index="symbol", columns="sig_day", values="net", aggfunc="sum").reindex(columns=days)
        mat.columns = [d.strftime("%d-%b %a") for d in days]
        mat["Month"] = mat.sum(axis=1, skipna=True)
        mat = mat.sort_values("Month", ascending=False).reset_index().rename(columns={"symbol": "stock"})
        put_table(wsx, mat, 1, 1, {c: MONEY for c in mat.columns if c != "stock"})
        wsx.freeze_panes = "B2"

    wss = wb.create_sheet("Signals")
    put_table(wss, S.drop(columns=["_ts", "_day"]), 1, 1, {"Fill price": PRICE, "Invested": PRICE, "Qty": INT})
    wss.freeze_panes = "A2"
    wss.auto_filter.ref = wss.dimensions

    wst = wb.create_sheet("Trades")
    put_table(wst, trade_book(F), 1, 1, TB_FMT)
    wst.freeze_panes = "C2"
    wst.auto_filter.ref = wst.dimensions

    wsf = wb.create_sheet("Forced Exits")
    if len(forced_only):
        fcols = ["symbol", "week", "entry_fill_ts", "entry_price", "exit_signal_ts", "exit_price", "native_exit_signal_ts", "native_exit_price",
                 "bars_earlier_than_native", "net", "net_if_native_exit", "forced_exit_gain"]
        put_table(wsf, forced_only.sort_values("forced_exit_gain", ascending=False)[fcols], 1, 1,
                  {"entry_price": PRICE, "exit_price": PRICE, "native_exit_price": PRICE, "net": MONEY, "net_if_native_exit": MONEY, "forced_exit_gain": MONEY})
        wsf.freeze_panes = "B2"
        wsf.auto_filter.ref = wsf.dimensions

    wsv = wb.create_sheet("Rule Comparison")
    vr = []
    for d in days:
        row = {"Date": d.strftime("%a %d-%b-%Y"), "Week": f"Week {week_of[d]}"}
        for name, df in (("Your rule", F), ("Baseline", B), ("Live code", L)):
            sub = df[(df["sig_day"] == d) & ~df["is_open"]]
            row[f"{name} net"] = float(sub["net"].sum())
            row[f"{name} trades"] = len(sub)
        vr.append(row)
    VR = pd.DataFrame(vr)
    put_table(wsv, VR, 1, 1, {c: MONEY for c in VR.columns if c.endswith("net")})
    wsv.freeze_panes = "A2"

    # DELIVERY-HOLD: nothing is sold on the day it was bought
    H = ctx["H"]
    wsh = wb.create_sheet("Delivery Hold")
    r = banner(wsh, 1, "DELIVERY-HOLD - your entry and exit rule, but a position can never be sold on the day it was bought (every trade spends at least one night in the account)", 12)
    wsh.cell(r, 1, "An exit signal that fires during the buy day is ignored; the rule is then checked again on every later closed 15m bar (a sell signalled on the 15:15 bar fills at the next "
                   "morning's open and counts). Still nothing from the future is used. Open positions at the end are shown separately - they are NOT in the closed numbers.").alignment = Alignment(wrap_text=True)
    wsh.merge_cells(start_row=r, start_column=1, end_row=r, end_column=12)
    wsh.row_dimensions[r].height = 34
    r += 2
    hrows = []
    for name, df in (("YOUR RULE + hold overnight", H), ("BASELINE (native exit) + hold overnight", ctx["HB"])):
        s_ = stats(df)
        s_["Open at end"] = int(df["is_open"].sum())
        s_["Unrealised net of open"] = float(df.loc[df["is_open"], "net"].sum())
        s_["Closed + unrealised"] = s_["Net P&L"] + s_["Unrealised net of open"]
        hrows.append({"Rule": name, **s_})
    r = put_table(wsh, pd.DataFrame(hrows), r, 1, {**STAT_FMT, "Unrealised net of open": MONEY, "Closed + unrealised": MONEY})
    r = banner(wsh, r, "Weeks (by the day the sell fired)", 12)
    r = put_table(wsh, week_table(H, ctx), r, 1, STAT_FMT)
    r = banner(wsh, r, "Days", 12)
    r = put_table(wsh, day_table(H, ctx), r, 1, {**STAT_FMT, "Cumulative net P&L": MONEY})
    wsh.column_dimensions["A"].width = 42
    wsh.sheet_view.showGridLines = False
    HM = rank_table(H.assign(all="Month"), ["all"]).drop(columns=["all"])
    if len(HM):
        put_table(wb.create_sheet("Hold Month Ranking"), HM.rename(columns={"symbol": "stock"}), 1, 1, RANK_FMT)
    HD = rank_table(H, ["sig_day"])
    if len(HD):
        HD.insert(0, "week", ["Week %d" % week_of[x] for x in HD["sig_day"]])
        HD["sig_day"] = pd.to_datetime(HD["sig_day"]).dt.strftime("%a %d-%b-%Y")
        wsq = wb.create_sheet("Hold Daily Ranking")
        put_table(wsq, HD.rename(columns={"sig_day": "day", "symbol": "stock"}), 1, 1, RANK_FMT)
        wsq.freeze_panes = "A2"
        wsq.auto_filter.ref = wsq.dimensions
    wsht = wb.create_sheet("Hold Trades")
    put_table(wsht, trade_book(H), 1, 1, TB_FMT)
    wsht.freeze_panes = "C2"
    wsht.auto_filter.ref = wsht.dimensions

    if rep:
        wsa = wb.create_sheet("Audit")
        a = pd.DataFrame([{"stock": x["symbol"], "15m bars replayed": x["bars_replayed"], "flags compared": x["flags_compared"], "differences": x["mismatches"]} for x in rep])
        r = put_table(wsa, a, 1, 1, {"15m bars replayed": INT, "flags compared": INT})
        bad = [d for x in rep for d in x["details"]]
        if bad:
            wsa.cell(r, 1, "Differences found:").font = Font(bold=True)
            r = put_table(wsa, pd.DataFrame(bad), r + 1, 1)
        fa = ctx["fills"]
        wsa.cell(r, 1, f"Fills: {fa['same_as_1m_open']:,} of {fa['fills']:,} equal the real 1m price at that minute; largest gap on the rest Rs {fa['worst_gap']:.2f}.").font = Font(bold=True)
        if fa["examples"]:
            put_table(wsa, pd.DataFrame(fa["examples"]), r + 2, 1, {"15m open used": PRICE, "1m open": PRICE})

    wb.save(out)
    print(f"\nworkbook: {out}")
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    return forced_only


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weeks", type=int, default=4, help="trailing Monday-Friday weeks to report (the latest session ends the last one)")
    ap.add_argument("--invest", type=float, default=30_000.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-replay", action="store_true", help="skip the truncated-data replay audit (about two minutes)")
    args = ap.parse_args()
    settings, log = init("backtest_native_predicted_exit")
    ctx = build_context(settings, args.weeks, args.invest, replay=not args.no_replay)
    if ctx["F"].empty:
        print("no trades - nothing to report")
        return 1
    first, last = ctx["days"][0], ctx["days"][-1]
    out = Path(args.out) if args.out else ROOT / "logs_excel" / f"native_entry_predicted_exit_DELIVERY_nolookahead_{args.weeks}weeks_{first:%Y-%m-%d}_to_{last:%m-%d}.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    forced_only = write_main_workbook(ctx, out)
    if ctx["replays"]:
        print(f"\nreplay on truncated data: {sum(x['bars_replayed'] for x in ctx['replays']):,} bars, {sum(x['mismatches'] for x in ctx['replays'])} differences; "
              f"fills equal to the 1m open: {ctx['fills']['same_as_1m_open']}/{ctx['fills']['fills']}")
    if len(forced_only):
        print(f"forced exits: {len(forced_only)}  beat plain 15m exit: {int((forced_only['forced_exit_gain'] > 0).sum())}  total gain {forced_only['forced_exit_gain'].sum():,.0f}")
    log.info("backtest_native_predicted_exit complete", extra={"data": {"workbook": str(out), "trades": len(ctx["F"])}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
