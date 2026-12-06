"""Which of the Sys3 backtest trades were "worth investing"?  Two workbooks from the DELIVERY / no-lookahead month backtest
(backtest_native_predicted_exit.py, strict alignment, your rule: forced exit OR native 15m exit):

    python scripts/analyze_trade_selection.py

  *_TRADE_BOOK_*.xlsx       every trade and every order with its date and time of buy and sell, all charges, held nights.
  *_TRADE_SELECTION_*.xlsx  what the result becomes if only some of the trades are taken, in three honestly separated tiers:
        HINDSIGHT CEILINGS   pick trades by how they ended (winners only ...). Cannot be done live - an upper bound, nothing more.
        WALK-FORWARD         a filter that uses ONLY what was known before each buy (volatility, time of day, how many fast timeframes agree,
                             market breadth, the stock's own record so far ...). Each week's filter is chosen from the weeks BEFORE it and then
                             applied to that week - the only numbers here a live system could have reproduced.
        IN-SAMPLE BEST       the best single filter over the whole month (picked after seeing it - optimistic, shown only for scale).
"""
from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

from _bootstrap import init

import backtest_native_predicted_exit as bt
from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm
from backend.features.indicators import macd as macd_ind

MIN_TRAIN_TRADES = 30
ROUND_TRIP_PCT = 0.0045          # the ~0.45% a Rs 30,000 delivery round trip costs, for the "needed move" read-out


# ------------------------------------------------------------------------------------------------- features known at the buy
def feature_tables(symbols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Per stock and 15m bar, everything below is computed from candles that had closed at that bar (trailing windows only)."""
    frames = []
    for sym in symbols:
        d = bt.load_tf(sym, "15m")
        if d is None:
            continue
        c = d["close"].astype(float)
        m = macd_ind(c)
        mac, sig = m["macd"], m["signal"]
        valid = mac.notna() & sig.notna()
        flat = (d["ts"].dt.hour == 15) & (d["ts"].dt.minute == 15)                 # the settled closing bar has no range
        rng = ((d["high"] - d["low"]) / d["close"]).where(~flat)
        frames.append(pd.DataFrame({
            "symbol": sym, "bar_ts": d["ts"], "bull": (mac > sig) & valid, "valid": valid,
            "atr_pct": rng.rolling(14, min_periods=10).mean() * 100,                # average 15m high-low range, % of price, last 14 bars
            "hist_pct": (mac - sig) / c * 100,                                      # MACD minus signal, % of price
            "macd_pos": mac > 0, "above_ema100": c > c.ewm(span=100, adjust=False).mean(),
            "ret_1h": (c / c.shift(4) - 1) * 100}))
    allf = pd.concat(frames, ignore_index=True)
    tot = allf.groupby("bar_ts")[["bull", "valid"]].sum()
    breadth = (tot["bull"] / tot["valid"].clip(lower=1)).rename("breadth")
    return allf, breadth


def add_features(F: pd.DataFrame, allf: pd.DataFrame, breadth: pd.Series) -> pd.DataFrame:
    T = F.copy()
    T["bar_ts"] = T["entry_signal_ts"] - pd.Timedelta(minutes=15)                    # the 15m bar that gave the BUY
    T = T.merge(allf[["symbol", "bar_ts", "atr_pct", "hist_pct", "macd_pos", "above_ema100", "ret_1h"]], on=["symbol", "bar_ts"], how="left")
    T = T.merge(breadth, left_on="bar_ts", right_index=True, how="left")
    T["sig_start_min"] = T["bar_ts"].dt.hour * 60 + T["bar_ts"].dt.minute
    T = T.sort_values(["entry_signal_ts", "symbol"]).reset_index(drop=True)
    # the stock's own record BEFORE this buy: only trades already sold by the moment of the signal
    prior_net, prior_n = [], []
    for t in T.itertuples():
        done = T[(T["symbol"] == t.symbol) & (T["exit_fill_ts"] <= t.entry_signal_ts) & ~T["is_open"]]
        prior_net.append(float(done["net"].sum()))
        prior_n.append(len(done))
    T["prior_net"], T["prior_n"] = prior_net, prior_n
    return T


def candidate_filters(T: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    c: list[tuple[str, str, pd.Series]] = []
    for thr in (0.15, 0.20, 0.25, 0.30, 0.40):
        c.append((f"stock moves enough: avg 15m range >= {thr:.2f}% of price", "volatility vs cost", T["atr_pct"] >= thr))
    for k in (3, 4):
        c.append((f"{k} of the 4 fast timeframes already bullish at the buy", "fast-timeframe agreement", T["fast_bull_at_signal"] >= k))
    for cut in ("13:30", "14:00", "14:30"):
        h, m = map(int, cut.split(":"))
        c.append((f"buy signal before {cut}", "time of day", T["sig_start_min"] < h * 60 + m))
    c.append(("skip the first 15m bar of the day", "time of day", T["sig_start_min"] >= 9 * 60 + 30))
    c.append(("skip the first hour (signals from 10:15)", "time of day", T["sig_start_min"] >= 10 * 60 + 15))
    for thr in (0.40, 0.50, 0.60):
        c.append((f"market breadth: >= {thr:.0%} of NIFTY 50 MACD-bullish", "market breadth", T["breadth"] >= thr))
    c.append(("15m MACD above zero at the buy", "trend", T["macd_pos"]))
    c.append(("price above its 100-bar EMA at the buy", "trend", T["above_ema100"]))
    for thr in (0.0, 0.3, 0.6):
        c.append((f"last hour already up >= {thr:.1f}%", "momentum", T["ret_1h"] >= thr))
    for thr in (0.02, 0.05, 0.10):
        c.append((f"MACD histogram >= {thr:.2f}% of price", "momentum", T["hist_pct"] >= thr))
    c.append(("stock not a loser so far (or no trades yet)", "stock record so far", (T["prior_n"] == 0) | (T["prior_net"] >= 0)))
    c.append(("stock a winner so far", "stock record so far", (T["prior_n"] > 0) & (T["prior_net"] > 0)))
    return c


def agg(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"Trades": 0, "Wins": 0, "Win rate": np.nan, "Gross P&L": 0.0, "Costs": 0.0, "Net P&L": 0.0, "Avg net / trade": np.nan}
    return {"Trades": n, "Wins": int((df["net"] > 0).sum()), "Win rate": float((df["net"] > 0).mean()), "Gross P&L": float(df["gross"].sum()),
            "Costs": float(df["costs"].sum()), "Net P&L": float(df["net"].sum()), "Avg net / trade": float(df["net"].mean())}


# ------------------------------------------------------------------------------------------------- selection logic
def walk_forward(T: pd.DataFrame, cands, weeks: int, first_monday: date) -> tuple[pd.Series, pd.DataFrame]:
    """kept[i] for every trade. Entry week 1 = no filter (nothing to learn from yet). Entry week k >= 2: the filter (or "no filter") with the best
    NET on trades already SOLD before week k starts, among those that kept >= MIN_TRAIN_TRADES of them; applied to the trades bought in week k."""
    kept = pd.Series(True, index=T.index)
    rows = []
    for k in range(2, weeks + 1):
        start = (pd.Timestamp(first_monday) + pd.Timedelta(days=7 * (k - 1))).tz_localize("Asia/Kolkata")
        train = T[(T["exit_fill_ts"] < start) & ~T["is_open"]]
        test_idx = T.index[(T["entry_week"] == k)]
        best = ("no filter (trade everything)", None, float(train["net"].sum()), len(train))
        for name, fam, mask in cands:
            tr = train[mask.loc[train.index]]
            if len(tr) >= MIN_TRAIN_TRADES and float(tr["net"].sum()) > best[2]:
                best = (name, mask, float(tr["net"].sum()), len(tr))
        if best[1] is not None:
            kept.loc[test_idx] = best[1].loc[test_idx]
        test = T.loc[test_idx]
        test = test[~test["is_open"]]
        ktest = test[kept.loc[test.index]]
        rows.append({"Test week": f"Week {k}", "Filter chosen from earlier weeks": best[0], "Trades it was chosen on": best[3], "Net on those (training) trades": best[2],
                     "Trades bought this week (closed)": len(test), "Kept by the filter": len(ktest), "Net WITHOUT filter": float(test["net"].sum()),
                     "Net WITH filter": float(ktest["net"].sum()), "Change": float(ktest["net"].sum() - test["net"].sum())})
    return kept, pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- workbooks
def write_trade_book(ctx: dict, variants: list, out: Path) -> None:
    """variants: [(sheet prefix, trade frame, feature frame with kept_wf)] - the plain rule and the delivery-hold rule."""
    wb = Workbook()
    first = True
    for prefix, F, T in variants:
        ws = wb.active if first else wb.create_sheet()
        first = False
        ws.title = f"{prefix}All Trades"
        book = bt.trade_book(F)
        flags = T.set_index(["symbol", "entry_fill_ts"])
        key = list(zip(F["symbol"], F["entry_fill_ts"]))
        book["Winner after costs"] = ["YES" if (not o and n > 0) else ("" if o else "no") for o, n in zip(F["is_open"], F["net"])]
        book["Kept by walk-forward filter"] = ["" if k not in flags.index else ("YES" if flags.loc[k, "kept_wf"] else "no") for k in key]
        bt.put_table(ws, book, 1, 1, bt.TB_FMT)
        ws.freeze_panes = "C2"
        ws.auto_filter.ref = ws.dimensions

        wso = wb.create_sheet(f"{prefix}Order Blotter")
        bt.put_table(wso, bt.order_blotter(F), 1, 1, {"Price": bt.PRICE, "Qty": bt.INT, "Value": bt.PRICE})
        wso.freeze_panes = "A2"
        wso.auto_filter.ref = wso.dimensions

        wsd = wb.create_sheet(f"{prefix}Per Day")
        rows = []
        for d in ctx["days"]:
            sub = F[(F["sig_day"] == d) & ~F["is_open"]]
            bought = F[F["entry_fill_ts"].dt.date == d]
            rows.append({"Date": d.strftime("%a %d-%b-%Y"), "Week": f"Week {ctx['week_of'][d]}", "Bought today": len(bought), "Sold today": len(sub),
                         "Of those sold, bought on an earlier day": int((sub["entry_fill_ts"].dt.date < d).sum()), "Gross P&L": float(sub["gross"].sum()),
                         "Costs": float(sub["costs"].sum()), "Net P&L": float(sub["net"].sum()),
                         "Stocks bought (time)": ", ".join(f"{t.symbol} {t.entry_fill_ts:%H:%M}" for t in bought.sort_values("entry_fill_ts").itertuples()),
                         "Stocks sold (time)": ", ".join(f"{t.symbol} {t.exit_fill_ts:%H:%M}" for t in sub.sort_values("exit_fill_ts").itertuples())})
        bt.put_table(wsd, pd.DataFrame(rows), 1, 1, {"Gross P&L": bt.MONEY, "Costs": bt.NUM, "Net P&L": bt.MONEY})
        for col, w in (("I", 100), ("J", 100)):
            wsd.column_dimensions[col].width = w
        wsd.freeze_panes = "C2"

        wsp = wb.create_sheet(f"{prefix}Per Stock")
        closed = F[~F["is_open"]]
        ps = closed.groupby("symbol").agg(trades=("net", "size"), wins=("net", lambda s: int((s > 0).sum())), gross=("gross", "sum"), costs=("costs", "sum"), net=("net", "sum"),
                                          avg_nights=("nights_held", "mean")).reset_index().sort_values("net", ascending=False)
        ps.insert(0, "rank", range(1, len(ps) + 1))
        bt.put_table(wsp, ps.rename(columns={"symbol": "stock"}), 1, 1, {"gross": bt.MONEY, "costs": bt.NUM, "net": bt.MONEY, "avg_nights": "0.00"})
        wsp.freeze_panes = "A2"

        op = F[F["is_open"]]
        if len(op):
            wsq = wb.create_sheet(f"{prefix}Still Open")
            b = bt.trade_book(op)
            bt.put_table(wsq, b[["Stock", "Buy signal date", "Buy signal time", "Buy date", "Buy time", "Buy price", "Qty", "Invested", "Nights held", "Gross P&L", "Total costs", "Net P&L"]]
                         .rename(columns={"Gross P&L": "Unrealised gross at last close", "Net P&L": "Unrealised net if sold at last close"}), 1, 1, bt.TB_FMT)
    wb.save(out)
    print("trade book:", out)


def selection_block(wb: Workbook, prefix: str, label: str, ctx: dict, T: pd.DataFrame, cands, wf_table: pd.DataFrame) -> dict:
    days, week_of, weeks = ctx["days"], ctx["week_of"], ctx["weeks"]
    C = T[~T["is_open"]].copy()
    base = agg(C)
    winners = C[C["net"] > 0]
    month_stock = C.groupby("symbol")["net"].sum()
    pos_stock = C[C["symbol"].isin(month_stock[month_stock > 0].index)]
    day_net = C.groupby("sig_day")["net"].sum()
    pos_day = C[C["sig_day"].isin(day_net[day_net > 0].index)]
    wf = C[C["kept_wf"]]
    filt_rows = []
    for name, fam, mask in cands:
        sub = C[mask.loc[C.index]]
        r = {"Filter (known BEFORE the buy)": name, "Type": fam, **agg(sub)}
        r["Share of trades kept"] = len(sub) / len(C)
        r["Change vs all trades"] = r["Net P&L"] - base["Net P&L"]
        for w in range(1, weeks + 1):
            r[f"Net, bought wk {w}"] = float(sub[sub["entry_week"] == w]["net"].sum())
        filt_rows.append(r)
    FT = pd.DataFrame(filt_rows).sort_values("Net P&L", ascending=False).reset_index(drop=True)
    best_in = FT.iloc[0]
    best_mask = next(m for n, f, m in cands if n == best_in["Filter (known BEFORE the buy)"])
    in_sample = C[best_mask.loc[C.index]]

    tiers = []

    def tier(name, why, sub, kind):
        a = agg(sub)
        tiers.append({"Variant": label, "Tier": kind, "Selection": name, "How it works": why, **a, "Share of trades kept": len(sub) / len(C), "Change vs all trades": a["Net P&L"] - base["Net P&L"]})
    tier("ALL trades of the rule", "take every signal (the backtest as run)", C, "0 - BASELINE")
    tier("Walk-forward filters (week 1 unfiltered, weeks 2-4 filtered)", "each week's filter picked from the weeks before it, using only what is known before each buy", wf, "1 - REALISTIC (no hindsight)")
    tier("Best single filter over the whole month: " + best_in["Filter (known BEFORE the buy)"], "chosen after seeing all 4 weeks - optimistic", in_sample, "2 - IN-SAMPLE (optimistic)")
    tier("Only stocks that finished the month positive", "needs the month's result to know which stocks - impossible live", pos_stock, "3 - HINDSIGHT ceiling")
    tier("Only days that finished positive", "needs the day's result - impossible live", pos_day, "3 - HINDSIGHT ceiling")
    tier("Only trades that ended as winners after costs", "the perfect pick: skip every loser. The most this rule could ever have made on these signals", winners, "3 - HINDSIGHT ceiling")
    TI = pd.DataFrame(tiers)

    wsf = wb.create_sheet(f"{prefix}Filters")
    bt.put_table(wsf, FT, 1, 1, {"Win rate": bt.PCT, "Gross P&L": bt.MONEY, "Costs": bt.NUM, "Net P&L": bt.MONEY, "Avg net / trade": bt.MONEY, "Share of trades kept": bt.PCT,
                                 "Change vs all trades": bt.MONEY, **{f"Net, bought wk {w}": bt.MONEY for w in range(1, weeks + 1)}})
    wsf.freeze_panes = "B2"
    wsf.auto_filter.ref = wsf.dimensions

    wsw = wb.create_sheet(f"{prefix}By Week")
    rows = []
    for w in range(1, weeks + 1):
        row = {"Week": f"Week {w}"}
        for lab, sub in (("All trades", C), ("Walk-forward", wf), ("Winners only (hindsight)", winners)):
            s = sub[sub["week"] == w]
            row[f"{lab}: trades"], row[f"{lab}: net"] = len(s), float(s["net"].sum())
        rows.append(row)
    tot = {"Week": "MONTH"}
    for k in rows[0]:
        if k != "Week":
            tot[k] = sum(x[k] for x in rows)
    rows.append(tot)
    bt.put_table(wsw, pd.DataFrame(rows), 1, 1, {k: (bt.MONEY if k.endswith("net") else bt.INT) for k in rows[0] if k != "Week"})

    wsd = wb.create_sheet(f"{prefix}By Day")
    rows = []
    for d in days:
        row = {"Date": d.strftime("%a %d-%b-%Y"), "Week": f"Week {week_of[d]}"}
        for lab, sub in (("All trades", C), ("Walk-forward", wf), ("Winners only (hindsight)", winners)):
            s = sub[sub["sig_day"] == d]
            row[f"{lab}: trades"], row[f"{lab}: net"] = len(s), float(s["net"].sum())
        rows.append(row)
    bt.put_table(wsd, pd.DataFrame(rows), 1, 1, {k: (bt.MONEY if k.endswith("net") else bt.INT) for k in rows[0] if k not in ("Date", "Week")})
    wsd.freeze_panes = "C2"

    def listing(df: pd.DataFrame, title: str):
        sh = wb.create_sheet(title)
        b = bt.trade_book(df)
        b["Buy-time breadth"] = df["breadth"].to_numpy()
        b["Avg 15m range % (ATR)"] = df["atr_pct"].to_numpy()
        b["Fast TFs bullish at buy"] = df["fast_bull_at_signal"].to_numpy()
        b["Stock's net so far"] = df["prior_net"].to_numpy()
        bt.put_table(sh, b, 1, 1, {**bt.TB_FMT, "Buy-time breadth": bt.PCT, "Avg 15m range % (ATR)": "0.000", "Stock's net so far": bt.MONEY})
        sh.freeze_panes = "C2"
        sh.auto_filter.ref = sh.dimensions
    listing(wf.sort_values("entry_fill_ts"), f"{prefix}Walk-forward kept")
    listing(winners.sort_values("entry_fill_ts"), f"{prefix}Winners (hindsight)")

    # sensitivities
    alt_cost = []
    for t in C.itertuples():
        horizon = Horizon.LONG_TERM if t.nights_held > 0 else Horizon.INTRADAY
        alt_cost.append(cm.round_trip_cost(t.entry_price, t.exit_price, t.qty, Side.BUY, horizon).total)
    C["costs_exchange_rule"] = alt_cost
    sens = []
    for lab, sub in (("All trades", C), ("Walk-forward kept", C[C["kept_wf"]]), ("Winners only (hindsight)", C[C["net"] > 0])):
        for slip in (0.0, 0.0005, 0.0010):
            sens.append({"Variant": label, "Selection": lab, "Cost basis": "delivery on every trade (as run)", "Slippage per fill": f"{slip:.2%}", "Trades": len(sub),
                         "Net P&L": float(bt.trip_net_with_slippage(sub, slip).sum())})
        sens.append({"Variant": label, "Selection": lab, "Cost basis": "exchange rule: same-day sale pays intraday rates, overnight pays delivery", "Slippage per fill": "0.00%",
                     "Trades": len(sub), "Net P&L": float((sub["gross"] - sub["costs_exchange_rule"]).sum())})
    need = pd.DataFrame([
        {"Variant": label, "Measure": "Average gross profit per trade, Rs", "Value": f"{C['gross'].mean():,.2f}"},
        {"Variant": label, "Measure": "Average cost per trade (delivery), Rs", "Value": f"{C['costs'].mean():,.2f}"},
        {"Variant": label, "Measure": "Share of trades whose GROSS beat the delivery costs", "Value": f"{(C['gross'] > C['costs']).mean():.1%}"},
        {"Variant": label, "Measure": "Average amount invested per trade, Rs", "Value": f"{C['invested'].mean():,.0f}"},
        {"Variant": label, "Measure": "Price move needed just to cover costs (cost / invested)", "Value": f"{C['costs'].sum() / C['invested'].sum():.2%}"},
        {"Variant": label, "Measure": "Average price move of a trade (gross / invested)", "Value": f"{C['gross'].sum() / C['invested'].sum():.2%}"},
    ])
    open_ = T[T["is_open"]]
    return {"tiers": TI, "walk": wf_table.assign(Variant=label), "filters": FT, "sens": pd.DataFrame(sens), "need": need,
            "open": (label, len(open_), float(open_["net"].sum()))}


def write_selection(ctx: dict, variants: list, out: Path) -> list[dict]:
    """variants: [(sheet prefix, label, T, cands, wf_table)]"""
    days = ctx["days"]
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    blocks = []
    wb_sheets_first = []
    for prefix, label, T, cands, wf_table in variants:
        blocks.append(selection_block(wb, prefix, label, ctx, T, cands, wf_table))
    allC = variants[0][2][~variants[0][2]["is_open"]]
    ws["A1"] = "If only the trades worth investing had been taken - Sys3 (native entry, predicted exit), NIFTY 50, delivery, Rs 30,000 per trade"
    ws["A1"].font = Font(bold=True, size=14)
    text = [
        f"Trades: the closed trades of the rule, {days[0]:%d-%b} to {days[-1]:%d-%b-%Y}, STRICT no-lookahead fills, delivery charges on every trade "
        f"(about Rs {allC['costs'].mean():,.0f} per round trip = {allC['costs'].sum() / allC['invested'].sum():.2%} of the amount invested). Two variants: YOUR RULE as specified, and "
        "DELIVERY-HOLD (never sold on the day it was bought).",
        "Tier 3 answers 'what was the best this strategy could have done': it keeps only the trades that turned out to win. That is a ceiling, not a plan - nobody knows beforehand which trade wins.",
        "Tier 1 is what a live system could have reproduced: the rule for each week is chosen from earlier weeks only. Tier 2 is the best single filter found by looking at the whole month - "
        "with this many candidate filters and so few days, part of it is luck.",
        "Weeks are by the day the BUY was made for the filter tests; the By Week / By Day sheets report by the day the SELL fired, like the main workbook. Positions still open at the end are not in any total.",
    ]
    r = 3
    for line in text:
        ws.cell(r, 1, line).alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
        ws.row_dimensions[r].height = 44
        r += 1
    r += 1
    TI = pd.concat([b["tiers"] for b in blocks], ignore_index=True)
    r = bt.banner(ws, r, "1. Result by selection tier", 12)
    r = bt.put_table(ws, TI, r, 1, {"Win rate": bt.PCT, "Gross P&L": bt.MONEY, "Costs": bt.NUM, "Net P&L": bt.MONEY, "Avg net / trade": bt.MONEY, "Share of trades kept": bt.PCT,
                                    "Change vs all trades": bt.MONEY})
    r = bt.banner(ws, r, "2. Walk-forward, week by week (the realistic tier)", 12)
    WF = pd.concat([b["walk"] for b in blocks], ignore_index=True)
    WF = WF[["Variant"] + [c for c in WF.columns if c != "Variant"]]
    r = bt.put_table(ws, WF, r, 1, {"Net on those (training) trades": bt.MONEY, "Net WITHOUT filter": bt.MONEY, "Net WITH filter": bt.MONEY, "Change": bt.MONEY})
    r = bt.banner(ws, r, "3. Positions still open when the data ends (not in any total)", 12)
    r = bt.put_table(ws, pd.DataFrame([{"Variant": lab, "Open positions": n, "Unrealised net if sold at last close": v} for lab, n, v in (b["open"] for b in blocks)]), r, 1,
                     {"Unrealised net if sold at last close": bt.MONEY})
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 30
    ws.column_dimensions["C"].width = 62
    ws.column_dimensions["D"].width = 62
    ws.sheet_view.showGridLines = False

    wss = wb.create_sheet("Sensitivity")
    r = bt.put_table(wss, pd.concat([b["sens"] for b in blocks], ignore_index=True), 1, 1, {"Net P&L": bt.MONEY})
    bt.put_table(wss, pd.concat([b["need"] for b in blocks], ignore_index=True), r + 1, 1)
    wss.column_dimensions["A"].width = 18
    wss.column_dimensions["B"].width = 52
    wss.column_dimensions["C"].width = 70

    wsx = wb.create_sheet("Definitions")
    defs = [("ATR %", "average of (high-low)/close over the last 14 15m bars, in %, up to and including the bar that gave the buy"),
            ("Fast TFs bullish", "how many of 1m/3m/5m/10m had MACD above signal on their last closed bar when the buy fired"),
            ("Breadth", "share of the 50 stocks whose 15m MACD was above its signal at that bar"),
            ("Stock's net so far", "net P&L of that stock's trades already SOLD at the moment of the buy signal"),
            ("Walk-forward", "for buy-week k the filter with the best net on trades sold before week k (min 30 trades kept), applied to week k; week 1 trades everything"),
            ("Hindsight tiers", "select by the outcome - for scale only, cannot be traded")]
    bt.put_table(wsx, pd.DataFrame(defs, columns=["Term", "Meaning"]), 1, 1)
    wsx.column_dimensions["B"].width = 120
    wb.save(out)
    print("selection workbook:", out)
    return blocks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weeks", type=int, default=4)
    args = ap.parse_args()
    settings, log = init("analyze_trade_selection")
    ctx = bt.build_context(settings, args.weeks, 30_000.0, replay=False)
    allf, breadth = feature_tables(ctx["symbols"])
    variants_tb, variants_sel = [], []
    for prefix, label, key in (("", "YOUR RULE", "F"), ("Hold ", "DELIVERY-HOLD", "H")):
        T = add_features(ctx[key], allf, breadth)
        T["entry_week"] = T["entry_signal_ts"].dt.date.map(lambda d: 1 + (d - ctx["first_monday"]).days // 7)
        cands = candidate_filters(T)
        kept, wf_table = walk_forward(T, cands, args.weeks, ctx["first_monday"])
        T["kept_wf"] = kept
        variants_tb.append((prefix, ctx[key], T))
        variants_sel.append((prefix, label, T, cands, wf_table))
    first, last = ctx["days"][0], ctx["days"][-1]
    stamp = f"{first:%Y-%m-%d}_to_{last:%m-%d}"
    outdir = bt.ROOT / "logs_excel"
    write_trade_book(ctx, variants_tb, outdir / f"native_entry_predicted_exit_TRADE_BOOK_{stamp}.xlsx")
    blocks = write_selection(ctx, variants_sel, outdir / f"native_entry_predicted_exit_TRADE_SELECTION_{stamp}.xlsx")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    for b in blocks:
        print(b["tiers"][["Variant", "Tier", "Selection", "Trades", "Win rate", "Gross P&L", "Costs", "Net P&L", "Change vs all trades"]].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        print(b["walk"].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        print(b["filters"].head(8)[["Filter (known BEFORE the buy)", "Trades", "Net P&L", "Avg net / trade", "Change vs all trades"]].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        print(b["sens"].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
