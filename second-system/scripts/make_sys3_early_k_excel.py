"""Excel workbook for the early-entry + ATR-gap k sweep + live Sys3 exit, DELIVERY (reads reports/_sys3_early_k_trades.pkl from research_sys3_early_k.py).

    python scripts/make_sys3_early_k_excel.py [k]        # k = the k whose trade log / breakdowns are written (default: best net/trade in the primary window)
-> reports/Sys3_Exit_Early_Entry_ATR_k_Sweep_DELIVERY_2026-12-06.xlsx
Colours: Gross P&L (before costs), Net after delivery charges, Net after delivery charges + slippage each get green (>0) / red (<0) on their own.
A trade belongs to the day / week its SELL happened (a position carried over nights counts when it is closed); the buy day is shown on every row.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_sys3_early_k as E  # noqa: E402

OUT = E.OUT
OUTFILE = OUT / "Sys3_Exit_Early_Entry_ATR_k_Sweep_DELIVERY_2026-12-06.xlsx"
HEAD = PatternFill("solid", fgColor="1F3A5F")
BAN = PatternFill("solid", fgColor="DCE6F2")
GREEN, RED, GREY, AMBER, GOLD = (PatternFill("solid", fgColor=c) for c in ("C6EFCE", "FFC7CE", "EDEDED", "FFEB9C", "FFE699"))
GFONT, RFONT = Font(color="006100"), Font(color="9C0006")
MONEY, PRICE, NUM, PCT2, INT = "#,##0.00;[Red]-#,##0.00", "#,##0.00", "#,##0.00", "0.00%", "#,##0"
IST = "Asia/Kolkata"


def ts(x) -> pd.Series:
    return pd.to_datetime(x, unit="s", utc=True).dt.tz_convert(IST)


def week_label(d, first_day, last_day):
    mon = d - pd.Timedelta(days=d.weekday())
    a, b = max(mon, first_day), min(mon + pd.Timedelta(days=4), last_day)
    return f"{a:%d %b} - {b:%d %b}"


def paint(cell, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return
    if v > 0:
        cell.fill, cell.font = GREEN, GFONT
    elif v < 0:
        cell.fill, cell.font = RED, RFONT
    else:
        cell.fill = GREY


def put(ws, df: pd.DataFrame, r: int, c: int = 1, fmt: dict | None = None, colour: tuple = (), widths: bool = True, hi_rows: set | None = None) -> int:
    fmt = fmt or {}
    for j, col in enumerate(df.columns):
        cell = ws.cell(r, c + j, col)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEAD
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[r].height = 32
    vals = df.astype(object).where(df.notna(), None).values.tolist()
    colour_idx = {j for j, col in enumerate(df.columns) if col in colour}
    for i, row in enumerate(vals, 1):
        for j, v in enumerate(row):
            if isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            elif isinstance(v, (np.bool_,)):
                v = bool(v)
            elif isinstance(v, pd.Timestamp):
                v = v.strftime("%Y-%m-%d")
            cell = ws.cell(r + i, c + j, v)
            f = fmt.get(df.columns[j])
            if f:
                cell.number_format = f
            if j in colour_idx:
                paint(cell, v)
            if hi_rows and (i - 1) in hi_rows:
                if j in colour_idx:
                    cell.font = Font(bold=True, color=("006100" if (v or 0) > 0 else "9C0006" if (v or 0) < 0 else "000000"))
                else:
                    cell.fill, cell.font = GOLD, Font(bold=True)
    if widths:
        for j, col in enumerate(df.columns):
            L = get_column_letter(c + j)
            longest = max([len(str(col)) * 0.8] + [len(str(x)) for x in df.iloc[:, j].head(200)]) if len(df) else len(str(col))
            ws.column_dimensions[L].width = max(ws.column_dimensions[L].width or 0, min(max(9, longest + 2), 46))
    return r + len(df) + 2


def banner(ws, r: int, text: str, n: int = 14) -> int:
    for j in range(1, n + 1):
        ws.cell(r, j).fill = BAN
    ws.cell(r, 1, text).font = Font(bold=True, size=12)
    return r + 1


def para(ws, r: int, text: str, n: int = 14, h: int = 30, bold=False) -> int:
    ws.cell(r, 1, text).alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(r, 1).font = Font(bold=bold)
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=n)
    ws.row_dimensions[r].height = h
    return r + 1


# ------------------------------------------------------------------------------------------------------------------ tables
def stats(C: pd.DataFrame) -> dict:
    if C.empty:
        return {"Trades closed": 0, "Wins before costs": 0, "Wins after costs": 0, "Gross P&L": 0.0, "Delivery charges": 0.0, "Slippage": 0.0, "Net P&L": 0.0,
                "Avg gross / trade": np.nan, "Avg net / trade": np.nan, "Best trade": np.nan, "Worst trade": np.nan}
    return {"Trades closed": len(C), "Wins before costs": int((C["gross"] > 0).sum()), "Wins after costs": int((C["net"] > 0).sum()), "Gross P&L": float(C["gross"].sum()),
            "Delivery charges": float(C["charges"].sum()), "Slippage": float(C["slip"].sum()), "Net P&L": float(C["net"].sum()), "Avg gross / trade": float(C["gross"].mean()),
            "Avg net / trade": float(C["net"].mean()), "Best trade": float(C["net"].max()), "Worst trade": float(C["net"].min())}


ST_FMT = {"Gross P&L": MONEY, "Delivery charges": NUM, "Slippage": NUM, "Net P&L": MONEY, "Avg gross / trade": MONEY, "Avg net / trade": MONEY, "Best trade": MONEY, "Worst trade": MONEY,
          "Cumulative net": MONEY, "Total net": MONEY}
ST_COL = ("Gross P&L", "Net P&L", "Avg gross / trade", "Avg net / trade", "Cumulative net", "Total net")


def prep(T: pd.DataFrame, days: list) -> pd.DataFrame:
    T = T.copy()
    T["buy_ts"], T["sell_ts"] = ts(T["tf"]), ts(T["tx"])
    T["buy_day"], T["sell_day"] = T["buy_ts"].dt.date, T["sell_ts"].dt.date
    first, last = pd.Timestamp(days[0]), pd.Timestamp(days[-1])
    T["week"] = [week_label(pd.Timestamp(d), first, last) for d in T["sell_day"]]
    T["month"] = [pd.Timestamp(d).strftime("%b %Y") for d in T["sell_day"]]
    return T.sort_values(["sell_ts", "sym"]).reset_index(drop=True)


def trade_log(C: pd.DataFrame) -> pd.DataFrame:
    sig = ts(C["td"] + 1.0)
    flag = np.where((C["gross"] > 0) & (C["net_chg"] <= 0), "PROFIT before costs -> LOSS after delivery charges",
                    np.where((C["net_chg"] > 0) & (C["net"] <= 0), "profit after charges -> loss after slippage", ""))
    mk = {"early": "EARLY - the 15m candle then closed above signal", "late": "LATE - joined a cross already running", "false": "FALSE - the 15m candle closed below signal"}
    return pd.DataFrame({
        "#": np.arange(1, len(C) + 1), "Week (by sell day)": C["week"], "Stock": C["sym"],
        "Buy signal date": C["buy_ts"].dt.strftime("%Y-%m-%d"), "Buy signal time": sig.dt.strftime("%H:%M"), "Minute in 15m candle": C["minute_in_bar"].astype(int),
        "Buy date": C["buy_ts"].dt.strftime("%Y-%m-%d"), "Buy time": C["buy_ts"].dt.strftime("%H:%M"), "Buy price": C["entry"], "Qty": C["qty"], "Invested": C["entry"] * C["qty"],
        "Sell signal date": C["sell_ts"].dt.strftime("%Y-%m-%d"), "Sell signal time": C["sell_ts"].dt.strftime("%H:%M"),
        "Sell date": C["sell_ts"].dt.strftime("%Y-%m-%d"), "Sell time": C["sell_ts"].dt.strftime("%H:%M"), "Sell price": C["exit"],
        "Exit reason": np.where(C["why"] == "forced", "Sys3: 1m+3m+5m+10m all bearish", "native 15m MACD below signal"),
        "Nights held": C["nights"], "Held": np.where(C["nights"] > 0, "carried over " + C["nights"].astype(str) + " night(s)", "same day"),
        "GROSS P&L (before costs)": C["gross"], "Brokerage": C["brokerage"], "STT": C["stt"], "Stamp duty": C["stamp"], "DP charge": C["dp"], "Exchange+SEBI+GST": C["other"],
        "Delivery charges": C["charges"], "NET after delivery charges": C["net_chg"], "Slippage (0.03%/fill, model)": C["slip"], "NET after charges + slippage": C["net"],
        "Gross return %": C["ret"], "Net return %": C["net"] / (C["entry"] * C["qty"]), "Costs flipped it?": flag, "Signal quality": C["cat"].map(mk)})


TL_FMT = {"Buy price": PRICE, "Sell price": PRICE, "Invested": PRICE, "GROSS P&L (before costs)": MONEY, "Brokerage": NUM, "STT": NUM, "Stamp duty": NUM, "DP charge": NUM,
          "Exchange+SEBI+GST": NUM, "Delivery charges": NUM, "NET after delivery charges": MONEY, "Slippage (0.03%/fill, model)": NUM, "NET after charges + slippage": MONEY,
          "Gross return %": PCT2, "Net return %": PCT2, "Qty": INT}
TL_COL = ("GROSS P&L (before costs)", "NET after delivery charges", "NET after charges + slippage")


def main():
    with open(OUT / "_sys3_early_k_trades.pkl", "rb") as f:
        D = pickle.load(f)
    SM = pd.read_csv(OUT / "sys3_early_k_summary_2026-12-06.csv")
    P = D["primary"]
    days = P["days"]
    kname = lambda k: f"early k{k:.3f}"          # noqa: E731
    prim = SM[(SM.window == "primary") & (SM.exit == "D") & SM.entry.str.startswith("early k") & (SM.entry != "early k0")]
    best_k = float(sys.argv[1]) if len(sys.argv) > 1 else float(prim.loc[prim["net/trade"].idxmax(), "entry"].split("k")[1])
    chosen = kname(best_k)
    print("k written to the trade log:", best_k, flush=True)
    wb = Workbook()
    # ------------------------------------------------------------------ Summary
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "15m MACD early entry + ATR-gap filter (k x ATR, k 0.050-0.100) + live Sys3 exit - DELIVERY - NIFTY 50, 1 Oct - 27 Nov 2026"
    ws["A1"].font = Font(bold=True, size=14)
    r = 3
    for line in [
        f"ENTRY: the 15m MACD(12,26,9) is read as the 15m candle FORMS, at every 5-minute close (minute 5 / 10 / 15 of the candle). BUY when the live MACD is above its signal by MORE than "
        f"k x ATR14 (ATR of the last closed 15m bar; at least 0.02) after it was not (lines at/below each other earlier = a fresh cross). A cross that is still too thin may qualify at a later "
        f"checkpoint while the MACD stays above signal. Filled at the next real 1-minute open. No new buys from the candle closing 15:00. One open position per stock.",
        "EXIT = Sys3 as it is deployed today (config/settings_sys3_exit4tf.yaml: mtf_exit_rule all_bearish, mtf_exit_instant true): SELL the minute 1m, 3m, 5m AND 10m are all MACD-bearish on their last "
        "closed bar (checked every time a 1m bar closes, 09:16-15:15; a timeframe with no closed bar yet today never counts; never on a bar that closed at/before the buy). Filled at that 1m bar's close. "
        "There is NO native 15m sell any more (the older 'forced OR native' rule is shown as exit C in section B).",
        "DELIVERY: nothing is squared off at the close. A position stays until the exit signal, over nights and weekends. EVERY trade pays delivery charges (the systems' cost_model: delivery - brokerage, STT 0.1% on buy AND sell, "
        "stamp duty, DP charge on the sell, exchange, SEBI, GST), also one that happens to be sold the same day. Rs 1.5 lakh per trade (whole shares), unlimited capital, all 50 stocks.",
        "SLIPPAGE 0.03% on each fill is a MODEL assumption added on top; 'net after delivery charges' (no slippage) is shown next to it everywhere so the two can be told apart.",
        "A trade belongs to the day / week of its SELL (a carried position counts when it is closed). Weeks run Monday-Friday; 1 Oct is a one-session first week (2 Oct is a holiday). 8 Nov (Diwali special session) is not a trading day here.",
        "Positions still open on 27 Nov are listed on the 'Open positions' sheet and are NOT in any closed total.",
        "DATA: Angel One 1-minute candles; 3m/5m/10m/15m candles are built from them (MACD EMAs warmed up from April). The 15:15-15:30 candle is a flat bar at the last real print (not the exchange's closing VWAP). "
        "Checked: the exit engine reproduces the existing Sys3 instant-exit backtest on the same inputs (801 of 802 trades identical); fast-timeframe MACD states agree with Angel's own 1m/3m/5m/10m candles at the decision points 99.1%.",
    ]:
        r = para(ws, r, line, 14, 58)
    r += 1
    # sweep table
    r = banner(ws, r, "A. The k sweep - closed trades, 1 Oct - 27 Nov (38 sessions), exit = live Sys3, delivery. k = 0 rows are references.")
    sw = SM[(SM.window == "primary") & (SM.exit == "D")].copy()
    sw["k"] = sw["entry"].map(lambda x: x.split("k")[-1] if "early k" in x else "")
    order = ["REF bar-close k0", "REF early k0"] + [kname(k) for k in E.KS]
    sw = sw.set_index("entry").loc[order].reset_index()
    lab = {"REF bar-close k0": "reference: plain 15m bar-close entry (Baseline entry)", "REF early k0": "reference: early entry, no ATR filter (floor 0.02 only)"}
    tbl = pd.DataFrame({"Entry": [lab.get(e, f"early entry, tolerance k = {e.split('k')[-1]} x ATR") for e in sw["entry"]], "Trades closed": sw["n"].astype(int), "Still open": sw["open"].astype(int),
                        "Win % before costs": sw["win_gross_%"] / 100, "Win % after costs": sw["win_net_%"] / 100, "Avg gross / trade": sw["gross/trade"], "Delivery charges / trade": sw["charges/trade"],
                        "Slippage / trade": sw["slip/trade"], "Avg NET / trade": sw["net/trade"],
                        "NET / trade vs early entry with no ATR filter": [None if "REF" in e else v - float(sw.loc[sw["entry"] == "REF early k0", "net/trade"].iloc[0]) for e, v in zip(sw["entry"], sw["net/trade"])],
                        "+/- 1 SE": sw["se"], "TOTAL NET": sw["total_net"], "Same-day exits": sw["same_day_%"] / 100,
                        "Avg nights held": sw["avg_nights"]})
    hi = {int(np.flatnonzero(sw["entry"].to_numpy() == chosen)[0])}
    r = put(ws, tbl, r, 1, {**ST_FMT, "Avg gross / trade": MONEY, "Delivery charges / trade": NUM, "Slippage / trade": NUM, "Avg NET / trade": MONEY, "TOTAL NET": MONEY, "+/- 1 SE": NUM, "NET / trade vs early entry with no ATR filter": MONEY,
                            "Win % before costs": "0.0%", "Win % after costs": "0.0%", "Same-day exits": "0%", "Avg nights held": "0.0", "Trades closed": INT, "Still open": INT},
            colour=("Avg gross / trade", "Avg NET / trade", "TOTAL NET", "NET / trade vs early entry with no ATR filter"), hi_rows=hi)
    ws.cell(r - 1, 1, f"Gold row = the k with the best average net per trade in this window (k = {best_k:.3f}); its trade log and all breakdowns are in the sheets that follow. SE = day-clustered "
                      "standard error of the average net per trade (trades bought the same day move together).").font = Font(italic=True)
    r += 1
    ws.column_dimensions["A"].width = 56

    # ------------------------------------------------------------------ B. exit comparison
    r = banner(ws, r, "B. Same entries, three exits (closed trades, 1 Oct - 27 Nov, delivery): live Sys3 exit D, the older 'forced OR native 15m' exit C, and the plain native 15m exit")
    rows = []
    for e in ["REF bar-close k0", "REF early k0", chosen]:
        for m, nm in (("D", "D  Sys3 live: 1m+3m+5m+10m all bearish only"), ("C", "C  all bearish OR 15m MACD below signal"), ("native", "N  native 15m MACD below signal only (Baseline exit)")):
            x = SM[(SM.window == "primary") & (SM.entry == e) & (SM.exit == m)].iloc[0]
            rows.append({"Entry": lab.get(e, f"early k = {best_k:.3f} x ATR"), "Exit": nm, "Trades closed": int(x["n"]), "Still open": int(x["open"]), "Avg gross / trade": x["gross/trade"],
                         "Avg NET / trade": x["net/trade"], "+/- 1 SE": x["se"], "TOTAL NET": x["total_net"], "Same-day exits": x["same_day_%"] / 100})
    r = put(ws, pd.DataFrame(rows), r, 1, {"Avg gross / trade": MONEY, "Avg NET / trade": MONEY, "TOTAL NET": MONEY, "+/- 1 SE": NUM, "Same-day exits": "0%", "Trades closed": INT, "Still open": INT},
            colour=("Avg gross / trade", "Avg NET / trade", "TOTAL NET"))

    # ------------------------------------------------------------------ C. is the optimum real? (three periods)
    cur = {w: E_curve(SM, w) for w in ("primary", "validation", "untouched")}
    r = banner(ws, r, "C. Is the best k real?  The same sweep on two earlier periods (not used to choose k): net per trade by k")
    cmp = pd.DataFrame({"k (x ATR)": cur["primary"]["k"]})
    for w, nm in (("primary", "1 Oct-27 Nov (chosen on)"), ("validation", "18 May-30 Sep (95 sessions)"), ("untouched", "20 Apr-15 May (19 sessions)")):
        cmp[f"{nm}: trades"] = cur[w]["n"].astype(int).to_numpy()
        cmp[f"{nm}: net/trade"] = cur[w]["net/trade"].to_numpy()
        cmp[f"{nm}: +/-SE"] = cur[w]["se"].to_numpy()
    r = put(ws, cmp, r, 1, {c: (NUM if "SE" in c else MONEY if "net" in c else INT) for c in cmp.columns if c != "k (x ATR)"},
            colour=tuple(c for c in cmp.columns if "net/trade" in c), hi_rows={int(np.flatnonzero(cur["primary"]["k"].to_numpy() == best_k)[0])})
    # ------------------------------------------------------------------ D. what it shows (every number computed from the tables above)
    from scipy.stats import spearmanr
    cp, cv, cu = cur["primary"], cur["validation"], cur["untouched"]
    ref = {w: SM[(SM.window == w) & (SM.exit == "D") & (SM.entry == "REF early k0")].iloc[0] for w in ("primary", "validation", "untouched")}
    bar = SM[(SM.window == "primary") & (SM.exit == "D") & (SM.entry == "REF bar-close k0")].iloc[0]
    ch = cp[cp["k"] == best_k].iloc[0]
    bi, wi = cp["net/trade"].idxmax(), cp["net/trade"].idxmin()
    rho_v, rho_u = spearmanr(cp["net/trade"], cv["net/trade"])[0], spearmanr(cp["net/trade"], cu["net/trade"])[0]
    vb = cv.loc[cv["net/trade"].idxmax()]
    ub = cu.loc[cu["net/trade"].idxmax()]
    cost_pt = ch["charges/trade"] + ch["slip/trade"]
    exs = {m: [float(SM[(SM.window == w) & (SM.entry == chosen) & (SM.exit == m)]["net/trade"].iloc[0]) for w in ("primary", "validation", "untouched")] for m in E.EXITS}
    T0 = prep(D["primary"]["trades"][(chosen, "D")], days)
    C0 = T0[~T0["open"]]
    gw = C0[C0["gross"] > 0]
    flipped = int((gw["net_chg"] <= 0).sum())
    alt = []
    for x in C0.itertuples():
        alt.append(E.cm.round_trip_cost(x.entry, x.exit, int(x.qty), E.Side.BUY, E.Horizon.INTRADAY).total if x.nights == 0 else x.charges)
    C0 = C0.assign(charges_alt=alt)
    net_alt = float((C0["gross"] - C0["charges_alt"] - C0["slip"]).mean())
    r = banner(ws, r, "D. What the sweep shows")
    facts = [
        f"1. EVERY k LOSES MONEY after delivery costs. 1 Oct-27 Nov: average net per trade runs from {cp.loc[wi, 'net/trade']:,.0f} (k = {cp.loc[wi, 'k']:.3f}) to {cp.loc[bi, 'net/trade']:,.0f} (k = {cp.loc[bi, 'k']:.3f}) Rs; "
        f"18 May-30 Sep: {cv['net/trade'].min():,.0f} to {cv['net/trade'].max():,.0f}; 20 Apr-15 May: {cu['net/trade'].min():,.0f} to {cu['net/trade'].max():,.0f}. No value between 0.05 and 0.10 gets near zero.",
        f"2. WHY: at k = {best_k:.3f} the average trade earns Rs {ch['gross/trade']:,.0f} BEFORE costs ({ch['gross_%/trade']:.2f}% of the Rs 1.5 lakh) and pays delivery charges Rs {ch['charges/trade']:,.0f} + modelled slippage Rs {ch['slip/trade']:,.0f} "
        f"= Rs {cost_pt:,.0f} ({cost_pt / 1500:.2f}% of the trade). In the 95-session check the gross is NEGATIVE ({cv.loc[cv['k'] == best_k, 'gross/trade'].iloc[0]:,.0f} Rs per trade).",
        f"3. THE 'BEST' k = {best_k:.3f} ({ch['net/trade']:,.0f} Rs/trade) CANNOT BE TOLD APART FROM THE OTHER VALUES. Each period picks a different best k: {best_k:.3f} in Oct-Nov, {vb['k']:.3f} on 18 May-30 Sep, {ub['k']:.3f} on 20 Apr-15 May; "
        f"the rank correlation of the net-per-trade curve between Oct-Nov and May-Sep is {rho_v:+.2f}, between Oct-Nov and Apr-May {rho_u:+.2f}. The 11 values lie within Rs {cp['net/trade'].max() - cp['net/trade'].min():,.0f} of each other "
        f"(the +/-SE of one k is about Rs {cp['se'].mean():,.0f}; neighbouring k values share most of their trades, so that overstates the noise BETWEEN them, but the period-to-period flip is the stronger evidence).",
        f"4. THE ATR FILTER GIVES NO CONSISTENT IMPROVEMENT PER TRADE. Early entry with no ATR filter: {ref['primary']['net/trade']:,.0f} Rs/trade (Oct-Nov), {ref['validation']['net/trade']:,.0f} (May-Sep), {ref['untouched']['net/trade']:,.0f} (Apr-May); "
        f"at k = {best_k:.3f}: {ch['net/trade']:,.0f}, {cv.loc[cv['k'] == best_k, 'net/trade'].iloc[0]:,.0f}, {cu.loc[cu['k'] == best_k, 'net/trade'].iloc[0]:,.0f} (changes {ch['net/trade'] - ref['primary']['net/trade']:+,.0f}, "
        f"{cv.loc[cv['k'] == best_k, 'net/trade'].iloc[0] - ref['validation']['net/trade']:+,.0f}, {cu.loc[cu['k'] == best_k, 'net/trade'].iloc[0] - ref['untouched']['net/trade']:+,.0f}; no consistent sign). "
        f"The TOTAL loss is smaller with a filter mainly because it takes fewer trades ({int(ch['n']):,} vs {int(ref['primary']['n']):,}). The plain 15m bar-close entry (the Baseline's): {bar['net/trade']:,.0f} Rs/trade.",
        f"5. COSTS DECIDE: of the {len(gw):,} closed trades that made money BEFORE costs at k = {best_k:.3f}, {flipped:,} ({100 * flipped / max(1, len(gw)):.0f}%) were losers after the delivery charges alone "
        f"(amber rows in the trade-log sheet). Win rate {ch['win_gross_%']:.0f}% before costs, {ch['win_net_%']:.0f}% after.",
        f"6. SAME-DAY SELLS: {ch['same_day_%']:.0f}% of the exits happen on the buy day, yet they pay full delivery charges in this model (STT 0.1% on both legs). IF same-day round trips were charged intraday rates instead "
        f"(not how the model charges them; unverified - needs an Angel contract note) the average net would be Rs {net_alt:,.0f} per trade instead of {ch['net/trade']:,.0f} - still negative.",
        f"7. EXIT at k = {best_k:.3f}, net per trade (Oct-Nov / May-Sep / Apr-May): live Sys3 exit D {exs['D'][0]:,.0f} / {exs['D'][1]:,.0f} / {exs['D'][2]:,.0f}; D-or-native-15m (C) {exs['C'][0]:,.0f} / {exs['C'][1]:,.0f} / {exs['C'][2]:,.0f}; "
        f"native 15m exit only {exs['native'][0]:,.0f} / {exs['native'][1]:,.0f} / {exs['native'][2]:,.0f}. The gaps (at most Rs {max(abs(exs['D'][i] - exs['native'][i]) for i in range(3)):,.0f}) are small against standard errors of Rs 60-150: no exit rule stands out; none is profitable.",
    ]
    for t in facts:
        r = para(ws, r, t, 14, 48)
    r += 1
    r = banner(ws, r, "E. Caveats")
    for t in ["Two months, 38 sessions, is a small sample: one standard error of the average net per trade is about Rs 90, so differences of a few tens of rupees between neighbouring k values cannot be told from luck.",
              "The k values were swept on 1 Oct-27 Nov and 'best' picked there; the other two periods were not used for the choice. Different days, same 50 stocks, same rule - not a different market.",
              "Costs are the model's: delivery charges from cost_model.py, slippage 0.03% a fill is an assumption. A real Angel contract note would give the true charges, especially for a stock bought and sold the same day.",
              "Fills: the buy at the next 1-minute open after the 5-minute checkpoint; the sell at the close of the 1-minute bar that completed the all-bearish state (as the live Sys3 does). No real tick data - fills inside a minute are not modelled.",
              "Long-only; no stop-loss (Sys3 has none); positions can stay open for days. No capital limit or position cap is applied - every signal is taken."]:
        r = para(ws, r, t, 14, 32)
    r += 1
    r = banner(ws, r, "F. Sheets")
    for t in [f"Trades k={best_k:.3f}: every closed trade, date and time of buy signal / buy / sell, charges item by item, GROSS and NET colour-coded (green profit, red loss), amber = costs flipped profit to loss",
              "Weeks / Days / Months: totals by sell week, sell day, month (best and worst stock of each)",
              "Stocks 2 months: all 50 stocks over the whole window, ranked, with Oct and Nov separately.   Stocks by week: stock x week matrices (net, gross, trade counts).   Stock x Week list: the same as a filterable list with rank inside the week",
              "Weeks x k: the weekly net for every k.   All trades (all k): every closed trade of all 11 k values in one filterable list (column A = k).   Open positions: still held on 27 Nov, not in totals"]:
        r = para(ws, r, t, 14, 30)
    ws.sheet_view.showGridLines = False
    TT, WK, DY, SX = sheets(wb, D, SM, best_k, chosen, days)
    wb.move_sheet("Open positions", offset=len(wb.sheetnames))
    wb.save(OUTFILE)
    print("saved", OUTFILE, flush=True)
    return wb, TT, WK, DY, SX, best_k


def E_curve(SM, window, exit="D"):
    x = SM[(SM.window == window) & (SM.exit == exit) & SM.entry.str.startswith("early k")].copy()
    x["k"] = x["entry"].str.split("k").str[-1].astype(float)
    return x.sort_values("k").reset_index(drop=True)


def sheets(wb, D, SM, best_k, chosen, days):
    P = D["primary"]["trades"]
    TT = {k: prep(P[(kname_(k), "D")], days) for k in E.KS}
    T = TT[best_k]
    C, O = T[~T["open"]], T[T["open"]]
    sessions = [pd.Timestamp(d) for d in days]
    mon = lambda d: d - pd.Timedelta(days=d.weekday())          # noqa: E731
    first, last = sessions[0], sessions[-1]
    weeks = list(dict.fromkeys(week_label(d, first, last) for d in sessions))

    # ---- trade log of the chosen k
    ws = wb.create_sheet(f"Trades k={best_k:.3f}")
    L = trade_log(C)
    ws.cell(1, 1, f"Every closed trade, k = {best_k:.3f} x ATR, delivery. Green = profit, red = loss, each colour column on its own: GROSS (before any cost) / NET after the delivery charges / NET after charges + modelled slippage. "
                  "Amber in 'Costs flipped it?' = a trade that made money before costs and lost money after them.").font = Font(italic=True)
    put(ws, L, 3, 1, TL_FMT, TL_COL)
    ws.freeze_panes = "D4"
    ws.auto_filter.ref = f"A3:{get_column_letter(L.shape[1])}{3 + len(L)}"
    flag_col = list(L.columns).index("Costs flipped it?") + 1
    for i in range(len(L)):
        c = ws.cell(4 + i, flag_col)
        if c.value:
            c.fill = AMBER
    tot_r = 4 + len(L) + 1
    ws.cell(tot_r, 3, "TOTAL (closed)").font = Font(bold=True)
    for name in ("Invested", *TL_COL, "Brokerage", "STT", "Stamp duty", "DP charge", "Exchange+SEBI+GST", "Delivery charges", "Slippage (0.03%/fill, model)"):
        j = list(L.columns).index(name) + 1
        cell = ws.cell(tot_r, j, float(L[name].sum()))
        cell.number_format, cell.font = MONEY, Font(bold=True)
        if name in TL_COL:
            paint(cell, float(L[name].sum()))
    ws.row_dimensions[3].height = 44

    # ---- open positions
    wo = wb.create_sheet("Open positions")
    wo.cell(1, 1, f"k = {best_k:.3f}: positions still held when the data ends (27 Nov close). Marked at the last close and NOT in any total. 'If sold now' = what it would make after delivery charges + slippage.").font = Font(italic=True)
    if len(O):
        Ov = pd.DataFrame({"Stock": O["sym"], "Buy date": O["buy_ts"].dt.strftime("%Y-%m-%d"), "Buy time": O["buy_ts"].dt.strftime("%H:%M"), "Buy price": O["entry"], "Qty": O["qty"],
                           "Invested": O["entry"] * O["qty"], "Last price 27 Nov": O["exit"], "Nights held": O["nights"], "Unrealised gross": O["gross"], "Delivery charges": O["charges"],
                           "Slippage": O["slip"], "If sold now: NET": O["net"]})
        put(wo, Ov, 3, 1, {"Buy price": PRICE, "Last price 27 Nov": PRICE, "Invested": PRICE, "Unrealised gross": MONEY, "Delivery charges": NUM, "Slippage": NUM, "If sold now: NET": MONEY, "Qty": INT},
            ("Unrealised gross", "If sold now: NET"))
    else:
        wo.cell(3, 1, "None - every position was closed by an exit signal.")

    # ---- weeks / days / months
    def table(group_col, keys, label):
        rows, cum = [], 0.0
        for kx in keys:
            s = C[C[group_col] == kx]
            st = stats(s)
            cum += st["Net P&L"]
            by = s.groupby("sym")["net"].sum().sort_values(ascending=False)
            rows.append({label: kx, **st, "Cumulative net": cum, "Best stock": f"{by.index[0]} ({by.iloc[0]:,.0f})" if len(by) else "", "Worst stock": f"{by.index[-1]} ({by.iloc[-1]:,.0f})" if len(by) else ""})
        return pd.DataFrame(rows)

    ww = wb.create_sheet("Weeks")
    WK = table("week", weeks, "Week (sell day)")
    buys = pd.Series([week_label(pd.Timestamp(d), first, last) for d in T["buy_day"]]).value_counts()
    WK.insert(1, "Sessions", [sum(1 for d in sessions if week_label(d, first, last) == w) for w in weeks])
    WK.insert(2, "Buys (incl. still open)", [int(buys.get(w, 0)) for w in weeks])
    put(ww, WK, 1, 1, {**ST_FMT, "Trades closed": INT}, ST_COL)
    ww.freeze_panes = "B2"

    wd = wb.create_sheet("Days")
    daystr = [d.date() for d in sessions]
    C = C.assign(sday=C["sell_day"])
    T = T.assign(bday_=T["buy_day"])
    DY = table("sday", daystr, "Sell day")
    DY.insert(0, "Week", [week_label(d, first, last) for d in sessions])
    DY["Sell day"] = [f"{pd.Timestamp(d):%a %d-%b-%Y}" for d in daystr]
    DY.insert(2, "Buys that day", [int((T["buy_day"] == d).sum()) for d in daystr])
    put(wd, DY, 1, 1, {**ST_FMT, "Trades closed": INT}, ST_COL)
    wd.freeze_panes = "C2"

    wm = wb.create_sheet("Months")
    months = list(dict.fromkeys(pd.Timestamp(d).strftime("%b %Y") for d in daystr))
    MO = table("month", months, "Month (sell day)")
    tot = {"Month (sell day)": "BOTH MONTHS", **stats(C), "Cumulative net": float(C["net"].sum()), "Best stock": "", "Worst stock": ""}
    MO = pd.concat([MO, pd.DataFrame([tot])], ignore_index=True)
    put(wm, MO, 1, 1, {**ST_FMT, "Trades closed": INT}, ST_COL)

    # ---- stocks, whole 2 months (+ per month) and per week
    wsx = wb.create_sheet("Stocks 2 months")
    syms = sorted(C["sym"].unique()) if len(C) else []
    rows = []
    for s in sorted(set(T["sym"])):
        x = C[C["sym"] == s]
        st = stats(x)
        mon_net = {m: float(x.loc[x["month"] == m, "net"].sum()) for m in months}
        rows.append({"Stock": s, **st, **{f"Net {m}": v for m, v in mon_net.items()}, "Open now": int((O["sym"] == s).sum()), "Win % before costs": st["Wins before costs"] / max(1, st["Trades closed"]),
                     "Win % after costs": st["Wins after costs"] / max(1, st["Trades closed"])})
    SX = pd.DataFrame(rows).sort_values("Net P&L", ascending=False).reset_index(drop=True)
    SX.insert(0, "Rank", np.arange(1, len(SX) + 1))
    put(wsx, SX, 1, 1, {**ST_FMT, **{f"Net {m}": MONEY for m in months}, "Win % before costs": "0%", "Win % after costs": "0%", "Trades closed": INT}, ST_COL + tuple(f"Net {m}" for m in months))
    wsx.freeze_panes = "C2"

    wsw = wb.create_sheet("Stocks by week")
    all_syms = sorted(set(T["sym"]) | set(E_syms(D)))
    mat_n = pd.DataFrame({w: C[C["week"] == w].groupby("sym")["net"].sum() for w in weeks}).reindex(all_syms).fillna(0.0)
    mat_c = pd.DataFrame({w: C[C["week"] == w].groupby("sym").size() for w in weeks}).reindex(all_syms).fillna(0).astype(int)
    mat_g = pd.DataFrame({w: C[C["week"] == w].groupby("sym")["gross"].sum() for w in weeks}).reindex(all_syms).fillna(0.0)
    r = 1
    for title, mat, fmt_, colr in ((f"NET P&L (after delivery charges + slippage) by stock and week - k = {best_k:.3f}", mat_n, MONEY, True),
                                  ("GROSS P&L (before costs) by stock and week", mat_g, MONEY, True), ("Trades closed by stock and week", mat_c, INT, False)):
        r = banner(wsw, r, title, len(weeks) + 3)
        M = mat.copy()
        M["TOTAL"] = M.sum(axis=1)
        M = M.reset_index()
        M.columns = ["Stock"] + list(M.columns[1:])
        M.loc[len(M)] = ["ALL STOCKS"] + [M[c].sum() for c in M.columns[1:]]
        r = put(wsw, M, r, 1, {c: fmt_ for c in M.columns[1:]}, tuple(M.columns[1:]) if colr else ())
    wsw.freeze_panes = "B2"

    wl = wb.create_sheet("Stock x Week list")
    rows = []
    for w in weeks:
        s = C[C["week"] == w]
        g = s.groupby("sym")
        for sym, x in g:
            rows.append({"Week": w, "Stock": sym, **stats(x)})
    LW = pd.DataFrame(rows)
    if len(LW):
        LW["Rank in week"] = LW.groupby("Week")["Net P&L"].rank(ascending=False, method="first").astype(int)
        LW = LW.sort_values(["Week", "Rank in week"], key=lambda s_: s_.map({w: i for i, w in enumerate(weeks)}) if s_.name == "Week" else s_).reset_index(drop=True)
    put(wl, LW, 1, 1, {**ST_FMT, "Trades closed": INT}, ST_COL)
    wl.auto_filter.ref = f"A1:{get_column_letter(LW.shape[1])}{1 + len(LW)}"
    wl.freeze_panes = "C2"

    # ---- all k: weekly net and a compact trade list with a k column
    wk_ = wb.create_sheet("Weeks x k")
    WKK = pd.DataFrame({"Week (sell day)": weeks})
    for k in E.KS:
        c_ = TT[k][~TT[k]["open"]]
        WKK[f"k={k:.3f}"] = [float(c_.loc[c_["week"] == w, "net"].sum()) for w in weeks]
    WKK.loc[len(WKK)] = ["TOTAL"] + [WKK[c].sum() for c in WKK.columns[1:]]
    r = banner(wk_, 1, "NET P&L (after delivery charges + slippage) per week for every k - closed trades, by sell week", len(E.KS) + 1)
    r = put(wk_, WKK, r, 1, {c: MONEY for c in WKK.columns[1:]}, tuple(WKK.columns[1:]))
    TR = pd.DataFrame({"Week (sell day)": weeks})
    for k in E.KS:
        c_ = TT[k][~TT[k]["open"]]
        TR[f"k={k:.3f}"] = [int((c_["week"] == w).sum()) for w in weeks]
    r = banner(wk_, r, "Trades closed per week for every k", len(E.KS) + 1)
    put(wk_, TR, r, 1, {c: INT for c in TR.columns[1:]})

    wa = wb.create_sheet("All trades (all k)")
    frames = []
    for k in E.KS:
        c_ = TT[k][~TT[k]["open"]]
        frames.append(pd.DataFrame({"k (x ATR)": k, "Stock": c_["sym"], "Buy date": c_["buy_ts"].dt.strftime("%Y-%m-%d"), "Buy time": c_["buy_ts"].dt.strftime("%H:%M"), "Buy price": c_["entry"],
                                    "Qty": c_["qty"], "Sell date": c_["sell_ts"].dt.strftime("%Y-%m-%d"), "Sell time": c_["sell_ts"].dt.strftime("%H:%M"), "Sell price": c_["exit"],
                                    "Nights": c_["nights"], "GROSS P&L": c_["gross"], "Delivery charges": c_["charges"], "NET after charges": c_["net_chg"], "Slippage": c_["slip"],
                                    "NET after charges + slippage": c_["net"], "Week (sell day)": c_["week"]}))
    A = pd.concat(frames, ignore_index=True)
    put(wa, A, 1, 1, {"Buy price": PRICE, "Sell price": PRICE, "GROSS P&L": MONEY, "Delivery charges": NUM, "NET after charges": MONEY, "Slippage": NUM, "NET after charges + slippage": MONEY, "Qty": INT,
                      "k (x ATR)": "0.000"}, ("GROSS P&L", "NET after charges", "NET after charges + slippage"))
    wa.auto_filter.ref = f"A1:{get_column_letter(A.shape[1])}{1 + len(A)}"
    wa.freeze_panes = "C2"
    net_all = float(C["net"].sum())
    for nm, tab in (("Weeks", WK), ("Days", DY), ("Stocks 2 months", SX), ("Stock x Week list", LW)):
        assert abs(float(tab["Net P&L"].sum()) - net_all) < 0.01, (nm, float(tab["Net P&L"].sum()), net_all)
        assert int(tab["Trades closed"].sum()) == len(C), (nm, int(tab["Trades closed"].sum()), len(C))
    assert abs(float(mat_n.values.sum()) - net_all) < 0.01 and int(mat_c.values.sum()) == len(C)
    print("tie-out OK: weeks, days, stocks, stock x week all sum to", round(net_all, 2), "over", len(C), "trades", flush=True)
    return TT, WK, DY, SX


def kname_(k):
    return f"early k{k:.3f}"


def E_syms(D):
    return sorted({s for (_, _), T in D["primary"]["trades"].items() for s in T["sym"].unique()})


if __name__ == "__main__":
    main()
