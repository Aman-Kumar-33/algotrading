"""Build reports/Strategy_Comparison_S1-S5_Delivery_Backtest_2026-12-06.docx from research_strategy_compare.py + research_patterns.py output."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_lib as PL  # noqa: E402
import report_data as D  # noqa: E402
import report_figs as F  # noqa: E402
import report_figs5 as G  # noqa: E402

OUTFILE = D.REP / "Strategy_Comparison_S1-S5_Delivery_Backtest_2026-12-06.docx"
data, pat, raw, days = D.load()
KEYS = ["S1", "S2", "S3", "S4", "S5"]
PER = ["Oct-Nov", "May-Sep", "Apr-May"]
ST = {(k, p): D.stats(data[k][data[k].period == p]) for k in data for p in PER}
POOL = {k: D.stats(data[k]) for k in data}
n_all_syms = 50
syms5 = pat["syms"]
missing5 = sorted(set(p.name.replace("_AND_", "&") for p in (D.ROOT / "research_data" / "angel_1m").iterdir() if p.is_dir()) - set(syms5))


def rs(x, d=0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+,.{d}f}"


def rn(x, d=0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


# ------------------------------------------------------------------ derived numbers used in the text
_et = G.event_table(pat, 25)
EVS, EVT = _et["sel"].copy(), _et["test"].copy()
for _t in (EVS, EVT):
    _t["signed"] = np.where(_t["side"] == "bull", _t["mean"], -_t["mean"])
    _t["t"] = _t["signed"] / _t["se"]
G_MIN = min(ST[(k, p)]["gross_pt"] for k in KEYS for p in PER)
G_MAX = max(ST[(k, p)]["gross_pt"] for k in KEYS for p in PER)
SD_MIN = min(ST[(k, p)]["same_day"] for k in KEYS[:4] for p in PER)
SD_MAX = max(ST[(k, p)]["same_day"] for k in KEYS[:4] for p in PER)
CS = ST[("S1", "Oct-Nov")]["charges_pt"] + ST[("S1", "Oct-Nov")]["slip_pt"]

# ------------------------------------------------------------------ docx helpers
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
for lvl, sz in ((1, 16), (2, 13), (3, 11)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold = "Calibri", Pt(sz), True
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.85)
sec.top_margin = sec.bottom_margin = Inches(0.8)
N_FIG = [0]
N_TAB = [0]
GREEN, RED, AMBER, HEAD = "D5F0E3", "F8D7CF", "FDEBC8", "1F3A5F"


def P(text="", bold=False, italic=False, size=None, after=6, align=None, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    p.paragraph_format.space_after = Pt(after)
    if align:
        p.alignment = align
    return p


def B(items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(t, tuple):
            p.add_run(t[0]).bold = True
            p.add_run(t[1])
        else:
            p.add_run(t)
        p.paragraph_format.space_after = Pt(2)


def H(text, lvl=1):
    return doc.add_heading(text, level=lvl)


def link(par, text, url):
    part = par.part
    rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    c = OxmlElement("w:color")
    c.set(qn("w:val"), "0563C1")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "19")
    rpr.append(c)
    rpr.append(u)
    rpr.append(sz)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    r.append(t)
    h.append(r)
    par._p.append(h)


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    for e in tcPr.findall(qn("w:shd")):
        tcPr.remove(e)
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def T(df, widths=None, size=8.5, hl_rows=None, color_cols=None, caption=None, left_cols=(0,)):
    """color_cols: column names whose numeric text is shaded green (>0) / red (<0) from the raw values in df (cells hold strings; sign parsed from the leading char)."""
    if caption:
        N_TAB[0] += 1
        P(f"Table {N_TAB[0]}. {caption}", bold=True, size=9, after=3)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c))
        r.bold, r.font.size = True, Pt(size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, HEAD)
    colset = set(color_cols or [])
    for ri, rw in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for i, v in enumerate(rw):
            cells[i].text = ""
            para = cells[i].paragraphs[0]
            txt = "" if (isinstance(v, float) and np.isnan(v)) else str(v)
            run = para.add_run(txt)
            run.font.size = Pt(size)
            if i not in left_cols:
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if hl_rows and ri in hl_rows:
                run.bold = True
            if df.columns[i] in colset and txt:
                s_ = txt.replace(",", "").replace("Rs", "").strip()
                try:
                    v_ = float(s_.replace("+", ""))
                except ValueError:
                    v_ = None
                if v_ is not None and v_ != 0:
                    shade(cells[i], GREEN if v_ > 0 else RED)
    if widths:
        for rw in t.rows:
            for i, w in enumerate(widths):
                rw.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def fig(path, width=6.5, caption=None):
    N_FIG[0] += 1
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(f"Figure {N_FIG[0]}. {caption}" if caption else f"Figure {N_FIG[0]}.", italic=True, size=8.5, after=8, align=WD_ALIGN_PARAGRAPH.CENTER)


def dt(x):
    return pd.Timestamp(x).strftime("%d %b %H:%M")


def trade_table(T_, n_first=12, caption=None):
    T_ = T_.sort_values("tf")
    d = pd.DataFrame({"Stock": T_["sym"], "Buy": [dt(x) for x in T_["tf"]], "Sell": [dt(x) for x in T_["tx"]], "Buy px": T_["entry"].map(lambda v: f"{v:,.2f}"),
                      "Sell px": T_["exit"].map(lambda v: f"{v:,.2f}"), "Qty": T_["qty"], "Gross": T_["gross"].map(lambda v: f"{v:+,.0f}"),
                      "Charges": T_["charges"].map(lambda v: f"-{v:,.0f}"), "Net after charges": T_["net_chg"].map(lambda v: f"{v:+,.0f}"),
                      "Slippage": T_["slip"].map(lambda v: f"-{v:,.0f}"), "Net after slippage": T_["net"].map(lambda v: f"{v:+,.0f}")})
    if "pattern" in T_ and (T_["pattern"] != "").any():
        d.insert(1, "Pattern", T_["pattern"].values)
    cc = ["Gross", "Net after charges", "Net after slippage"]
    T(d, size=7, color_cols=cc, caption=caption, left_cols=(0, 1, 2, 3) if "Pattern" in d.columns else (0, 1, 2))


def block_stats(k, per):
    s = ST[(k, per)]
    return s


# =================================================================== TITLE + ANSWER
t = doc.add_heading("Five Entry Strategies Compared", 0)
P("Sys3 predicted exit vs chart patterns, as DELIVERY trades on 50 NIFTY stocks, 20 April - 27 November 2026", size=12, color="1F3A5F", after=2)
P("Research backtest only. Nothing in this report is applied to the live or paper systems.   Prepared 6 December 2026.", italic=True, size=9, after=10)

H("1  The answer in one page", 1)
s4o, s1o = ST[("S4", "Oct-Nov")], ST[("S1", "Oct-Nov")]
allneg = all(ST[(k, p)]["net_pt"] < 0 for k in KEYS for p in PER)
B([("No strategy made money after delivery costs. ", f"All five lose in all three periods ({'confirmed: every one of the 15 strategy-period results is negative' if allneg else 'see table'}). "
    f"In the out-of-sample window (1 Oct - 27 Nov) the net result per trade runs from {rs(max(ST[(k, 'Oct-Nov')]['net_pt'] for k in KEYS))} to {rs(min(ST[(k, 'Oct-Nov')]['net_pt'] for k in KEYS))} Rs; "
    f"every trade costs about Rs {rn(s1o['charges_pt'] + s1o['slip_pt'])} in delivery charges plus slippage."),
   ("The entry methods differ, but not reliably. ", f"S4 (predicted entry + tolerance) is the least bad in Oct-Nov at {rs(s4o['net_pt'])} Rs per trade (standard error {rn(s4o['se'])}) against {rs(s1o['net_pt'])} for S1 "
    f"(standard error {rn(s1o['se'])}). In May-Sep the order flips: S4 {rs(ST[('S4', 'May-Sep')]['net_pt'])} vs S1 {rs(ST[('S1', 'May-Sep')]['net_pt'])}. The gross edge is positive in Oct-Nov and negative in May-Sep for every MACD strategy, "
    "so the difference between the entries is mostly the market period, not the entry rule."),
   ("The tolerance k = 0.05-0.10 x ATR does not have a stable optimum. ", f"Chosen on May-Sep only: S1 k={D.K_S1:.3f}, S2+tol k={D.K_S2T:.3f}, S4 k={D.K_S4:.3f}. The curves are nearly flat for S1 and S2+tol; only S4 slopes upward in Oct-Nov, and it does not in May-Sep."),
   ("Chart patterns (S5) did not give each stock a pattern that persists. ", f"Only {sum(p['strict'] is not None for p in pat['picks'].values())} of {len(syms5)} stocks passed the pre-set consistency rule on 2023-26 data; "
    f"random-time placebo runs pass {min(p['strict_n'] for p in pat['placebo'])}-{max(p['strict_n'] for p in pat['placebo'])} stocks, so the rule finds nothing beyond chance. Their selection-period profits "
    f"(roughly Rs +40 to +460 per trade) turned negative in the test for 8 of the 9 stocks. Across all {len(EVS)} pattern forms (bullish and their bearish mirrors) {int((EVS['t'].abs() > 2).sum())} show a 25-bar move distinguishable from chance "
    f"({int((EVS['t'] > 2).sum())} in the textbook direction, {int((EVS['t'] < -2).sum())} against it) - about what chance alone gives."),
   ("What decides the result is cost, not the signal. ", f"Gross profit per trade runs from Rs {G_MIN:+,.0f} to {G_MAX:+,.0f} across the strategies and periods; delivery charges plus slippage are about Rs {CS:,.0f} per Rs 1.5 lakh trade. The single biggest lever remains "
    f"paying delivery rates on trades that are sold the same day ({SD_MIN:.0f}-{SD_MAX:.0f}% of the MACD-strategy trades); a real Angel One contract note for a same-day CNC round trip is still the thing to check.")])
doc.add_paragraph()
rows = []
for k in KEYS + ["REF"]:
    s = ST[(k, "Oct-Nov")]
    rows.append([D.LABEL[k], rn(s["n"]), f"{s['win_gross']:.0f}% / {s['win_net']:.0f}%", rs(s["gross_pt"]), f"-{rn(s['charges_pt'])}", f"-{rn(s['slip_pt'])}", rs(s["net_pt"]), f"{rn(s['se'])}", rs(s["net"] / 1e3, 0)])
T(pd.DataFrame(rows, columns=["Strategy", "Trades", "Win % before / after costs", "Gross / trade", "Charges", "Slippage", "NET / trade", "Std err", "Total net, Rs k"]),
  widths=[2.35, 0.5, 0.85, 0.6, 0.6, 0.6, 0.65, 0.5, 0.7], size=8, color_cols=["Gross / trade", "NET / trade", "Total net, Rs k"],
  caption="Out-of-sample window 1 Oct - 27 Nov 2026 (38 sessions). Rs 1.5 lakh per trade, delivery, closed trades only")
fig(F.fig_headline(data), 6.6, "Net per trade in the three periods. The tolerance k for S1 and S4 was chosen on May-Sep, never on Oct-Nov.")

# =================================================================== WHAT WAS TESTED
H("2  What was tested", 1)
P("All five strategies are long-only DELIVERY trades: nothing is squared off at 15:15; a position is held until its exit fires, over nights and weekends. "
  "Each trade is Rs 1.5 lakh (whole shares). Every trade pays delivery charges (brokerage, STT 0.1% on both sides, stamp duty, DP charge on the sell, exchange, SEBI and GST fees) even when it is sold the same day, "
  "plus 0.03% slippage on each of the two fills. There is no capital limit; one position per stock at a time.")
rows = [[D.LABEL[k], d] for k, _, d in D.STRATS]
T(pd.DataFrame(rows, columns=["Strategy", "Entry and exit rule"]), widths=[2.4, 4.7], size=8.5, caption="The five strategies")
P("Shared exit for S1-S4 (the Sys3 rule deployed today): sell at the close of the first 1-minute bar at which the MACD of the 1m, 3m, 5m and 10m series are ALL bearish "
  "(a timeframe with no closed bar yet today never counts, so the earliest exit is 09:25; never on or before the buy bar). There is no native 15m exit. "
  "Entry rules, in plain words:", after=3)
B([("S1 - intersection with tolerance. ", f"Buy at the next 1-minute open after a 15m bar CLOSES with MACD above signal by more than max(0.02, k x ATR14), after the MACD was at or below the signal. k = {D.K_S1:.3f}."),
   ("S2 - unfinished candle. ", "The MACD of the forming 15m candle (with its live close) is read at the 5-minute closes inside it (minute 5, 10, 15). Buy when it crosses above the signal; only the 0.02 floor, no ATR tolerance."),
   ("S3 - predicted entry, the mirror of the exit. ", "Buy at the next minute's open after the first 1-minute close at which the MACD of 1m, 3m, 5m and 10m are ALL bullish (after a close at which they were not) while the last CLOSED 15m bar is still at or below its signal line. "
    "That condition makes it a prediction of the coming 15m cross. A variant without that condition (S3 no-15m) is shown as a reference."),
   ("S4 - predicted entry with tolerance. ", f"S3, and in addition each of the four fast timeframes must show MACD - signal > max(0.02, k x ATR14 of that timeframe's last closed bar). k = {D.K_S4:.3f}."),
   ("S5 - per-stock chart patterns. ", "See section 7. Different timeframe (15-minute bars), different exit (the pattern's own stop, measured-move target and a 3-session time stop).")])
P("Interpretation note: S3 and S4 are my reading of 'predict the entry like the exit'. The exit has no 15m condition; I added 'the 15m has not crossed yet' so the entry is a genuine prediction rather than a fast-timeframe system that trades every 1-minute MACD flip. "
  "The version without it is the S3 no-15m row; it is a little worse in Oct-Nov and Apr-May and equal in May-Sep.", italic=True, size=9)

# =================================================================== NO CHEATING
H("3  How look-ahead and over-fitting were controlled", 1)
B([("Closed bars only. ", "Every signal uses bars that were closed at the decision instant; every buy fills at the next real 1-minute open (S1-S4) or the next 15-minute open (S5). The S1-S4 exit engine reproduces the existing Sys3 instant-exit backtest on 801 of 802 trades when fed its entries."),
   ("k chosen out of sample. ", f"For S1, S2+tol and S4 the tolerance was picked on May 18 - Sep 30 only (highest net per trade) and then reported on Oct 1 - Nov 27. The full 11-value curve is shown (Figure 4), so a different pick can be read off."),
   ("S5 is walk-forward. ", "Each stock's pattern is selected on 2023-10-03 to 2026-04-17 data only (the clean 15m history), the choice is frozen on 17 April, and it is traded on 20 April - 27 November. The selection rule was written before any test-period number was looked at: at least 30 closed trades, positive mean net after costs, positive in both halves of the selection span and in at least 3 of its 5 half-year blocks, best t-statistic wins; no qualifier means the stock is not traded."),
   ("Pivot confirmation. ", f"A swing high or low is only known four bars after it forms. A replay check truncated the data at random bars, re-ran every detector and compared: {pat['replay'][0]} differences in {pat['replay'][1]:,} signals."),
   ("Placebo for the selection step. ", "With roughly 33 patterns per stock, some always look consistent by luck. The same selection pipeline was therefore run five times on random signal times with the same counts and the same stop/target geometry; the real result is compared with them (Figure 13)."),
   ("Costs and open positions. ", "Charges come from the project's cost model for a delivery round trip. Positions still open at the end of a window are excluded from every total."),
   ("Limits that remain. ", f"The stocks are today's NIFTY 50 constituents (survivorship bias flatters long strategies). Fills inside a minute are not modelled. The 15:15 candle is rebuilt from 1-minute data, so it differs slightly from Angel's own. S5 covers {len(syms5)} stocks{(' (' + ', '.join(missing5) + ' has no 15-minute selection history)') if missing5 else ''}. Weeks run Monday-Friday and a trade belongs to the week of its SELL.")])

# =================================================================== COMPARISON
H("4  Strategy comparison", 1)
H("4.1  Where the money goes", 2)
fig(F.fig_costs(data), 6.3, "Per trade, 1 Oct - 27 Nov: gross profit (blue) is more than eaten by delivery charges (amber) and slippage (light amber); the diamond is the net result.")
B([f"{D.SHORT[k]}: gross {rs(ST[(k, 'Oct-Nov')]['gross_pt'])}, charges -{rn(ST[(k, 'Oct-Nov')]['charges_pt'])}, slippage -{rn(ST[(k, 'Oct-Nov')]['slip_pt'])} = net {rs(ST[(k, 'Oct-Nov')]['net_pt'])} Rs per trade" for k in KEYS + ["REF"]])
H("4.2  Win rate, before and after costs", 2)
fig(F.fig_wins(data), 6.3, "Share of trades that made money before costs, after delivery charges, and after charges and slippage.")
rows = []
for k in KEYS + ["REF"]:
    s = ST[(k, "Oct-Nov")]
    rows.append([D.SHORT[k], rn(s["pos_gross"]), rn(s["flip"]), f"{100 * s['flip'] / s['pos_gross']:.0f}%"])
T(pd.DataFrame(rows, columns=["Strategy", "Trades profitable before costs", "...of which lost money after costs", "Share flipped"]), widths=[2.4, 1.6, 1.8, 1.0], size=8.5,
  caption="Trades that were profitable on paper but lost after delivery charges and slippage (1 Oct - 27 Nov)")
H("4.3  The tolerance sweep, 0.05 to 0.10 x ATR", 2)
fig(F.fig_kcurves(D.SC), 6.6, "Net per trade against k for the three strategies that have a tolerance. Circles mark the k chosen on May-Sep.")
rows = []
for k in D.KS:
    r = [f"{k:.3f}"]
    for pre in ("S1 bar-close k", "S2t early k", "S4 predicted k"):
        for w in ("validation", "primary", "untouched"):
            r.append(rs(float(D.SC[(D.SC.window == w) & (D.SC.entry == f"{pre}{k:.3f}")]["net/trade"].iloc[0])))
    rows.append(r)
cols = ["k"] + [f"{a} {b}" for a in ("S1", "S2+tol", "S4") for b in ("May-Sep", "Oct-Nov", "Apr-May")]
T(pd.DataFrame(rows, columns=cols), widths=[0.45] + [0.72] * 9, size=7, color_cols=cols[1:], hl_rows=[D.KS.index(D.K_S1)], caption="Net per trade (Rs) for every tolerance value. Bold row = the k picked for S1 on May-Sep")
P("Reading the table: for S1 and S2+tol the 11 values are within about Rs 55 of each other in every period - well inside the standard error of roughly Rs 90 - so no value is better than another. "
  "S4 rises from -284 to -164 in Oct-Nov as k grows (fewer, higher-quality entries), but stays between -537 and -568 in May-Sep and is non-monotonic in Apr-May. A real optimum would show the same shape in all three periods; it does not.", size=10)
H("4.4  All three periods and the pooled seven months", 2)
rows = []
for k in KEYS + ["REF"]:
    r = [D.SHORT[k]]
    for p in PER:
        s = ST[(k, p)]
        r += [rn(s["n"]), rs(s["gross_pt"]), rs(s["net_pt"])]
    s = POOL[k]
    r += [rn(s["n"]), rs(s["net_pt"]), rn(s["se"]), rs(s["net"] / 1e5, 1)]
    rows.append(r)
cols = ["Strategy", "Oct-Nov n", "gross", "net", "May-Sep n", "gross", "net", "Apr-May n", "gross", "net", "All n", "net/trade", "std err", "total, Rs lakh"]
T(pd.DataFrame(rows, columns=cols), widths=[1.55] + [0.45] * 13, size=6.8, color_cols=["gross", "net", "net/trade", "total, Rs lakh"],
  caption="Per-trade gross and net (Rs) in each period. 'All' pools 20 Apr - 27 Nov (the k values were selected inside this span, so treat it as descriptive)")
d41 = s4o["net_pt"] - s1o["net_pt"]
se41 = (s4o["se"] ** 2 + s1o["se"] ** 2) ** 0.5
P(f"Paired check, Oct-Nov: S4 minus S1 = {rs(d41)} Rs per trade, combined standard error about {rn(se41)} (the two strategies share trading days, so this overstates the error a little). "
  f"That is {d41 / se41:.1f} standard errors in one window, and the sign is reversed in May-Sep ({rs(ST[('S4', 'May-Sep')]['net_pt'] - ST[('S1', 'May-Sep')]['net_pt'])}). I would not call S4 better.", size=10)
H("4.5  The profit curve over time", 2)
fig(F.fig_cum(data), 6.3, "Cumulative net P&L by sell date, 1 Oct - 27 Nov (Rs lakh). S5 looks flat only because it trades 56 times in the window.")

# =================================================================== TIME BREAKDOWN
H("5  Week-wise, month-wise, day-wise and stock-wise", 1)
H("5.1  Weeks (by sell day, Monday-Friday)", 2)
fig(F.fig_weekly(data), 6.4, "Net P&L per sell week. The first bar is 28 Sep - 2 Oct and contains only 1 Oct (2 Oct is a holiday).")
wk = {k: D.by_week(data[k][data[k].period == "Oct-Nov"]).set_index("label") for k in KEYS}
weeks = list(wk["S1"].index)
rows = []
for w in weeks:
    r = [w]
    for k in KEYS:
        g = wk[k]
        r += [rn(g["trades"].get(w, 0)), rs(g["net"].get(w, 0) / 1e3, 1)]
    rows.append(r)
cols = ["Week"]
for k in KEYS:
    cols += [f"{k} trades", f"{k} net Rs k"]
T(pd.DataFrame(rows, columns=cols), widths=[1.0] + [0.55, 0.62] * 5, size=7.5, color_cols=[c for c in cols if "net" in c], caption="Weekly trades and net P&L (Rs thousand) by strategy, 1 Oct - 27 Nov")
H("5.2  Months", 2)
fig(F.fig_monthly(data), 5.8, "Net P&L by month of sale (Rs thousand).")
rows = []
for k in KEYS:
    g = D.by_month(data[k][data[k].period == "Oct-Nov"]).set_index("month")
    r = [D.SHORT[k]]
    for m in ("2026-10", "2026-11"):
        r += [rn(g["trades"].get(m, 0)), rs(g["gross"].get(m, 0) / 1e3, 1), rs(g["net"].get(m, 0) / 1e3, 1)]
    rows.append(r)
cols = ["Strategy", "Oct trades", "Oct gross k", "Oct net k", "Nov trades", "Nov gross k", "Nov net k"]
T(pd.DataFrame(rows, columns=cols), widths=[1.8, 0.7, 0.8, 0.8, 0.7, 0.8, 0.8], size=8, color_cols=["Oct gross k", "Oct net k", "Nov gross k", "Nov net k"], caption="Monthly trades, gross and net P&L (Rs thousand)")
H("5.3  Days", 2)
fig(F.fig_daily(data), 6.5, "Daily net P&L by sell day for each strategy.")
dd = {k: D.by_day(data[k][data[k].period == "Oct-Nov"]).set_index("xday")["net"] for k in KEYS}
alld = sorted(set().union(*[set(v.index) for v in dd.values()]))
rows = [[pd.Timestamp(d).strftime("%a %d %b")] + [rs(dd[k][d] / 1e3, 1) if d in dd[k].index else "" for k in KEYS] for d in alld]
T(pd.DataFrame(rows, columns=["Day"] + [f"{k} Rs k" for k in KEYS]), widths=[1.2] + [0.9] * 5, size=7.5, color_cols=[f"{k} Rs k" for k in KEYS], caption="Daily net P&L (Rs thousand) by strategy; blank = no sells that day")
fig(F.fig_hold(data), 5.6, "Share of trades sold on the day they were bought. These pay delivery charges although they are intraday in time.")
H("5.4  Stocks", 2)
fig(F.fig_stock_heat(data), 4.6, "Net P&L by stock and strategy, 1 Oct - 27 Nov, sorted by the average of S1-S4 (blue = profit, red = loss). A '-' means S5 did not trade the stock.")
SB = {k: D.by_stock(data[k][data[k].period == "Oct-Nov"]).set_index("sym") for k in KEYS}
rows = []
for k in KEYS:
    g = SB[k]["net"].sort_values()
    best = ", ".join(f"{s} {v / 1e3:+.1f}k" for s, v in g[::-1].head(4).items())
    worst = ", ".join(f"{s} {v / 1e3:+.1f}k" for s, v in g.head(4).items())
    npos = int((g > 0).sum())
    rows.append([D.SHORT[k], f"{npos} of {len(g)}", best, worst])
T(pd.DataFrame(rows, columns=["Strategy", "Stocks with positive net", "Best four", "Worst four"]), widths=[1.4, 0.9, 2.4, 2.4], size=7.5, caption="Stock-wise best and worst (net, Rs thousand) in Oct-Nov. Full 50-stock table in the appendix")
P("Stock rankings are not a reliable guide: the best and worst names differ by strategy, each stock has only 15-60 trades in 38 sessions, and the stock order changes from period to period (compare with the earlier Round 12 workbook).", size=10)

# =================================================================== PER STRATEGY
H("6  Strategy by strategy", 1)
P("Each page shows the three-period result, the best and worst trade and a log excerpt: the first 12 trades of Oct-Nov in time order. "
  "Green cells made money, red lost money, shown three ways: gross (before costs), after delivery charges, after charges and slippage. The complete trade logs are in the companion workbook.", size=10)
for k in KEYS:
    doc.add_page_break()
    H(D.LABEL[k], 2)
    P(dict((a, c) for a, _, c in D.STRATS)[k] + ".", italic=True, size=9.5)
    rows = []
    for p in PER:
        s = ST[(k, p)]
        rows.append([D.PERIOD_LABEL[p], rn(s["n"]), f"{s['win_gross']:.0f}% / {s['win_chg']:.0f}% / {s['win_net']:.0f}%", rs(s["gross_pt"]), f"-{rn(s['charges_pt'])}", f"-{rn(s['slip_pt'])}", rs(s["net_pt"]),
                     rn(s["se"]), rs(s["net"] / 1e3, 0), f"{s['same_day']:.0f}%"])
    T(pd.DataFrame(rows, columns=["Period", "Trades", "Win % gross / after charges / net", "Gross", "Charges", "Slip", "Net / trade", "Std err", "Total net Rs k", "Sold same day"]),
      widths=[1.9, 0.5, 1.2, 0.5, 0.55, 0.5, 0.6, 0.45, 0.65, 0.55], size=7.5, color_cols=["Gross", "Net / trade", "Total net Rs k"], caption=f"{D.SHORT[k]}: results in each period")
    C = data[k][(data[k].period == "Oct-Nov") & ~data[k]["open"]].sort_values("xday")
    fg = F.FIG / f"s_{k}.png"
    import matplotlib.pyplot as plt
    f_, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    dday = C.groupby("xday")["net"].sum()
    xd = pd.to_datetime(dday.index)
    a1.bar(xd, dday.values / 1e3, color=np.where(dday.values >= 0, F.GOOD, F.BAD), width=0.8, zorder=2)
    a1.axhline(0, color=F.INK, lw=0.7)
    a1.set_title("daily net, Rs thousand", fontsize=8, loc="left")
    a2.hist(C["net"], bins=np.linspace(-6000, 6000, 41), color=D.COL[k], zorder=2)
    a2.axvline(0, color=F.INK, lw=0.8)
    a2.axvline(C["net"].mean(), color=F.INK, lw=1, ls="--")
    a2.set_title("distribution of net per trade, Rs (dashed = mean)", fontsize=8, loc="left")
    import matplotlib.dates as mdates
    a1.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=5))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    a1.tick_params(axis="x", labelsize=7)
    f_.tight_layout()
    f_.savefig(fg)
    plt.close(f_)
    fig(fg, 6.4, f"{D.SHORT[k]}: daily net and the distribution of trade outcomes, Oct-Nov.")
    bw = C.sort_values("net")
    trade_table(pd.concat([bw.head(5), bw.tail(5)]), caption=f"{D.SHORT[k]}: the 5 worst and 5 best trades of Oct-Nov (after charges and slippage)")
    first = data[k][(data[k].period == "Oct-Nov") & ~data[k]["open"]].sort_values("tf").head(12)
    trade_table(first, caption=f"{D.SHORT[k]}: log excerpt, the first 12 trades of Oct-Nov (full log in the workbook)")
    P(f"Open at the end of the window (not in totals): {int(ST[(k, 'Oct-Nov')].get('open', 0))} positions.", size=9, italic=True)

# =================================================================== S5 RESEARCH
doc.add_page_break()
H("7  Strategy 5: chart patterns, one pattern per stock", 1)
H("7.1  What the sources say patterns predict", 2)
P("I searched the web for the patterns traders use most and for evidence of what they predict. Bulkowski's pattern site blocked automated access (HTTP 403), so none of his tables are quoted here; "
  "what follows is only what the pages I could read report, and most are educational or vendor material.", size=10)
srcs = [("StockCharts ChartSchool - chart patterns (definitions, measured moves)", "https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-patterns",
         "Defines the classic reversal and continuation patterns; the measured-move targets used here (double top/bottom = neckline distance; flag = pole length; cup = cup depth) follow this convention."),
        ("Bybit education - chart patterns and price targets", "https://medium.com/bybit/section-4-chart-patterns-price-targets-43bb801e7c81", "Measured-move rules for head & shoulders, double tops/bottoms, flags and triangles."),
        ("ICICI Direct iLearn - chart patterns", "https://www.icicidirect.com/ilearn/technical-analysis/courses/chapter-8-chart-patterns", "An Indian retail-broker course covering the same pattern families."),
        ("StockCharts Insider - every candlestick scan, ranked", "https://articles.stockcharts.com/article/stockcharts-insider-every-candlestick-scan-in-the-library-ranked-and-why-the-popular-ones-may-fall-short/",
         "Ranks the candlestick scans and says the popular ones may fall short; reports hammer near a coin flip and a high 'breakout' rate for three white soldiers that stalls afterwards."),
        ("StockCharts Insider - 5 bullish candlestick patterns, ranked and tested", "https://articles.stockcharts.com/article/stockcharts-insider-5-bullish-candlestick-patterns-ranked-tested-and-mostly-easy-to-spot/", "Says bullish engulfing is not much better than chance statistically."),
        ("University of Cape Town study of candlesticks on the JSE", "https://open.uct.ac.za/bitstreams/85e5328d-4d5e-4fcd-83fe-4c6416aeb231/download", "As summarised by the search tool: only one candlestick pattern (three outside down) showed predictive ability and fees remove any edge versus a benchmark."),
        ("MQL5 forum - 23 candlestick patterns across four markets", "https://www.mql5.com/en/forum/522537", "A user test (not peer reviewed) reporting bullish engulfing did worse than a random candle on all four markets."),
        ("Investing.com - chart patterns ranked by accuracy", "https://au.investing.com/analysis/chart-patterns-ranked-by-accuracy-200612052", "A popular ranking that cites Bulkowski-style statistics."),
        ("LuxAlgo - pattern failure statistics", "https://www.luxalgo.com/library/concept/pattern-failure-statistics.md", "Notes that survivorship-biased stock samples flatter bullish patterns, which also applies to this report.")]
for name, url, note in srcs:
    p = doc.add_paragraph(style="List Bullet")
    link(p, name, url)
    p.add_run(" - " + note).font.size = Pt(9)
    p.paragraph_format.space_after = Pt(2)
P("Take-away from the sources: the textbook claims (a hammer marks a bottom, a double bottom targets its neckline distance) are widely repeated, but the independent tests I could find on stocks report weak or no predictive power for candlesticks, "
  "and any chart-pattern statistics come from US daily bars, not NSE 15-minute bars. This report tests the claims on this fleet's own data.", size=10)

H("7.2  The pattern catalogue that was coded", 2)
INFO = {"Hammer": ("small body, long lower shadow after a fall: buyers reject lower prices", "lower shadow >= 2x body, tiny upper shadow, preceded by a 5-bar fall"),
        "Inverted hammer": ("long upper shadow after a fall: possible bottom after confirmation", "upper shadow >= 2x body, preceded by a fall"),
        "Dragonfly doji": ("open = close near the high, long lower shadow: bottom", "body <= 10% of range, lower shadow >= 60%"),
        "Bullish marubozu": ("full-body bullish candle: strong buying", "body >= 90% of range and >= 1 ATR"),
        "Bullish engulfing": ("bullish candle swallows the prior bearish one: reversal up", "after a fall; body engulfs the previous body"),
        "Piercing line": ("closes above the midpoint of the prior bearish candle", "after a fall; close above the prior body's midpoint"),
        "Bullish harami": ("small bullish candle inside a large bearish one: reversal", "after a fall; body inside the prior large body"),
        "Bullish harami cross": ("doji inside a large bearish candle: reversal", "doji inside the prior body"),
        "Tweezer bottom": ("two lows at the same level: support", "lows within 0.1 ATR, bearish then bullish"),
        "Morning star": ("bearish, small, bullish: three-bar bottom", "after a fall; third closes above the first body's midpoint"),
        "Morning doji star": ("morning star with a doji in the middle", "as above, middle bar a doji"),
        "Three white soldiers": ("three rising bullish candles: strong up-trend", "each opens inside and closes above the previous, small upper shadows"),
        "Three inside up": ("harami then a close above the first candle's open", "confirmation bar closes above bar-2's open"),
        "Three outside up": ("engulfing then a higher close", "confirmation bar closes above the engulfing close"),
        "Rising three methods": ("up-trend continuation after a small pause", "long bull, three small bears inside its range, long bull above its close"),
        "Bullish belt hold": ("opens at the low and closes strong", "no lower shadow, body >= 60% of range"),
        "Three-line strike (bull)": ("three lower closes then a bar closing above the first open", "after three bearish closes, one bullish bar above bar-3's open"),
        "Bullish kicker": ("sudden reversal from bearish to a bullish candle opening above", "bullish marubozu opening at/above the prior open"),
        "Matching low": ("two bearish candles closing at the same price: support", "closes within 0.05 ATR"),
        "Homing pigeon": ("second bearish candle inside the first: selling slows", "bear inside bear"),
        "Bullish abandoned baby": ("gap-down doji then a gap-up: rare strong reversal", "doji gapped away on both sides"),
        "Double bottom": ("two equal lows, breakout above the middle peak: target = neckline + depth", "lows within 0.5 ATR, depth >= 2.5 ATR, close above the neckline"),
        "Triple bottom": ("three equal lows then a breakout", "three lows within 0.6 ATR"),
        "Inverse head & shoulders": ("lower middle low, two higher shoulders, break of the neckline: target = neckline + head depth", "head lower than both shoulders by >= 1 ATR, sloped neckline"),
        "Ascending triangle": ("flat top, rising lows, breakout up: target = triangle height", "two highs within 0.5 ATR + a higher low"),
        "Symmetrical triangle (up)": ("converging highs and lows, a breakout up continues the move", "falling highs and rising lows, close above the upper line"),
        "Falling wedge": ("both lines fall and converge: reversal up", "both slopes falling, lower line flatter"),
        "Rectangle (up)": ("a range, breakout above the top: target = range height", "two flat highs and two flat lows"),
        "Cup & handle": ("rounded base then a shallow pullback: breakout above the rim", "depth >= 6 ATR, handle <= 50% of depth, close above the rim"),
        "Bull flag / pennant": ("sharp pole then a tight pause: continuation, target = pole length", "pole >= 5 ATR, flag <= 50% of the pole, close above the flag high"),
        "Range breakout 50": ("close above the 50-bar high (channel / resistance break)", "stop 2 ATR, target 4 ATR"),
        "Range breakout 100": ("close above the 100-bar high", "stop 2 ATR, target 4 ATR"),
        "Gap up": ("opening gap above the prior high that holds: momentum", "open above the prior high by >= 1 ATR, first bar closes up")}
et = G.event_table(pat, 25)
sel_b = et["sel"][et["sel"].side == "bull"].set_index("pattern")
tst_b = et["test"][et["test"].side == "bull"].set_index("pattern")
sel_r = et["sel"][et["sel"].side == "bear"].set_index("pattern")
tst_r = et["test"][et["test"].side == "bear"].set_index("pattern")
rows = []
for n in PL.BULL:
    a = sel_b.loc[n] if n in sel_b.index else None
    b = tst_b.loc[n] if n in tst_b.index else None
    c = sel_r.loc[PL.BEAR_OF[n]] if PL.BEAR_OF[n] in sel_r.index else None
    rows.append([n, PL.KIND[n][:6], PL.BEAR_OF[n], INFO[n][0], rn(a["n"]) if a is not None else "0",
                 f"{a['mean']:+.2f}" if a is not None else "", f"{b['mean']:+.2f}" if b is not None else "", f"{c['mean']:+.2f}" if c is not None else ""])
T(pd.DataFrame(rows, columns=["Bullish pattern", "Type", "Bearish mirror", "What it is said to predict", "Signals (selection)", "Bull: +25 bars, % sel.", "Bull: % test", "Mirror: % sel."]),
  widths=[1.2, 0.5, 1.15, 2.2, 0.6, 0.55, 0.45, 0.55], size=6.6, color_cols=["Bull: +25 bars, % sel.", "Bull: % test"], left_cols=(0, 1, 2, 3),
  caption="33 bullish patterns (and their 33 mirrored bearish forms). Columns on the right: mean excess return 25 bars (about 1 session) after the signal, in per cent, versus the same stock's average 25-bar return; "
          "the mirror column should be NEGATIVE if the bearish form works")
fig(G.fig_pat_counts(pat), 5.4, "How many signals each form produced in the 2023-26 selection data over all stocks (log scale).")
fp, ev = G.fig_pat_events(pat)
fig(fp, 6.4, "What the patterns actually predicted: average excess return 25 bars later, measured in the textbook direction, with 95% intervals. Almost every bar straddles zero in both periods.")
evs, evt = EVS, EVT
j = evs.set_index(["side", "pattern"]).join(evt.set_index(["side", "pattern"]), lsuffix="_s", rsuffix="_t", how="inner")
from scipy import stats as sps  # noqa: E402
rho_ev, p_ev = sps.spearmanr(j["signed_s"], j["signed_t"])
P(f"Reading Figure {N_FIG[0]}: of {len(evs)} pattern forms, {int((evs['t'].abs() > 2).sum())} have |t| > 2 in the selection data ({int((evs['t'] > 2).sum())} in the textbook direction, {int((evs['t'] < -2).sum())} against it); "
  f"{int((evt['t'].abs() > 2).sum())} in the test data. With {len(evs)} patterns, two or three 'significant' ones are expected from chance alone. The average signed excess is {evs['signed'].mean():+.3f}% (selection) and {evt['signed'].mean():+.3f}% (test) over 25 bars - "
  f"against about 0.33% round-trip delivery cost plus 0.06% slippage. The pattern ranking in the selection data does not carry into the test data (Spearman rho = {rho_ev:+.2f}, p = {p_ev:.2f}).", size=10)
H("7.3  Choosing a pattern per stock, and what happened", 2)
P("The idea tested: some stocks may respect one particular pattern consistently. For each stock and each of the 33 bullish patterns the long trade (entry next open, stop, measured-move target, 3-session time stop) "
  "was simulated on the 2023-26 selection data; a pattern had to pass the consistency rule. The result:", size=10)
fp2, dfs = G.fig_pat_strict(pat, data)
rows = [[r.sym, r.pattern, rn(r.sel_n), rs(r.sel), f"{r.t:.1f}", rn(r.test_n), rs(r.test)] for r in dfs.itertuples()]
T(pd.DataFrame(rows, columns=["Stock", "Pattern picked", "Selection trades", "Selection net / trade", "t-stat", "Test trades", "Test net / trade"]), widths=[1.1, 1.7, 0.8, 1.0, 0.6, 0.7, 0.9], size=8, color_cols=["Selection net / trade", "Test net / trade"],
  left_cols=(0, 1), caption=f"The {len(dfs)} stocks that passed the strict rule, their pattern, and its out-of-sample result (20 Apr - 27 Nov 2026)")
fig(fp2, 6.4, "The nine 'consistent' stocks: the blue bars are what made them qualify; the orange bars are what happened next.")
fp3 = G.fig_pat_placebo(pat)
fig(fp3, 6.4, "Left: the strict rule finds as many 'consistent' stocks on random signals as on real patterns. Right: test-period net per trade, real patterns against five random-time placebo runs (dots).")
fp4, dfp, (rho5, pv5) = G.fig_pat_persistence(pat, data)
fig(fp4, 4.6, "Forced picks (S5b, every stock trades its best-t pattern): selection-period result against test-period result per stock.")
P(f"For S5b the correlation between how well a stock's chosen pattern did in selection and how it did in the test is {rho5:+.2f} (p = {pv5:.2f}, {len(dfp)} stocks): knowing a stock's best pattern in 2023-26 says nothing about what it does next.", size=10)
rows = []
for k in ("S5", "S5b"):
    for p_ in ("Apr-May", "May-Sep", "Oct-Nov"):
        s = ST[(k, p_)]
        rows.append([D.SHORT[k], D.PERIOD_LABEL[p_], rn(s["n"]), f"{s['win_gross']:.0f}% / {s['win_net']:.0f}%", rs(s["gross_pt"]), rs(s["net_pt"]), rn(s["se"]), rs(s["net"] / 1e3, 0)])
T(pd.DataFrame(rows, columns=["Strategy", "Period", "Trades", "Win % gross / net", "Gross / trade", "Net / trade", "Std err", "Total net Rs k"]), widths=[1.4, 1.9, 0.5, 0.9, 0.7, 0.7, 0.5, 0.7], size=8,
  color_cols=["Gross / trade", "Net / trade", "Total net Rs k"], left_cols=(0, 1), caption="S5 (strict) and S5b (forced) in each test period")
_e = data["S5"][~data["S5"]["open"]]
_sh = _e["why"].value_counts(normalize=True) * 100
_gp = _e.groupby("why")["gross"].mean()
fig(G.fig_pat_exits(data), 6.2, f"How the pattern trades ended. For S5 (strict): {_sh.get('stop', 0):.0f}% hit the stop (average gross {_gp.get('stop', 0):+,.0f} Rs), {_sh.get('target', 0):.0f}% reached the measured-move target ({_gp.get('target', 0):+,.0f} Rs) and only {_sh.get('time', 0):.0f}% ran to the 75-bar time stop.")
H("7.4  What could not be coded mechanically", 2)
P("Diamond tops and bottoms, bump-and-run reversals, broadening formations, rounding bottoms, harmonic patterns (Gartley, Bat, Butterfly, Crab), Elliott waves, trend-line channels drawn by eye and volume-confirmed breakouts need human judgement or volume data that "
  "are not defined precisely enough to test without cheating. They are not included and nothing is claimed about them. Each pattern here uses ATR-scaled tolerances fixed before testing; other tolerances would give slightly different signal sets.", size=10)

# =================================================================== CONCLUSIONS
H("8  Conclusions and what to do next", 1)
B([f"Entry rule is not the problem. Whatever the entry (intersection, unfinished candle, predicted from lower timeframes, or a stock's favourite pattern), the average trade earns between Rs {G_MIN:+,.0f} and {G_MAX:+,.0f} before costs and pays about Rs {CS:,.0f} in delivery charges and slippage.",
   "Tolerance filtering, predicted entries and per-stock patterns change the number of trades more than their quality. S4 looks better in Oct-Nov and does not in May-Sep; no result survives in every period.",
   "A per-stock pattern is not stable: the rule that was meant to find consistency finds as many 'consistent' stocks in random data as in real patterns, and the stocks it picked lost money out of sample.",
   f"Real cost check first: ask Angel One for a contract note (or a charges statement) for a CNC buy and sell on the same day. {SD_MIN:.0f}-{SD_MAX:.0f}% of the MACD-strategy trades are sold the same day. If same-day round trips are charged at intraday rates, the cost line drops sharply; "
   "at intraday rates the earlier k=0.080 workbook computed about Rs -177 per trade (an unverified estimate) - still negative, so this alone would not rescue the signal.",
   "Larger moves per trade are the only route that survives costs: all strategies here trade moves of 0.2-1% against a 0.33% + 0.06% cost. Longer holding periods (daily patterns, multi-day holds) or instruments with lower costs (futures, shorting) would need their own test; both are untested."])
P("Reproduce: python scripts/research_strategy_compare.py (S1-S4 engine, ~10 minutes), python scripts/research_patterns.py (S5, ~3 minutes), python scripts/make_strategy_compare_report.py (this report) and make_strategy_compare_excel.py (workbook). "
  "Detectors: scripts/pattern_lib.py. Data files: reports/strategy_compare_summary_2026-12-06.csv, _strategy_compare_trades.pkl, _pattern_results.pkl.", size=9, italic=True)

# =================================================================== APPENDIX
doc.add_page_break()
H("Appendix A  Stock-wise net P&L, all 50 stocks (1 Oct - 27 Nov, Rs thousand)", 1)
M = pd.DataFrame({k: SB[k]["net"] for k in KEYS}).fillna(0) / 1e3
M["trades S1"] = SB["S1"]["trades"]
M = M.sort_values("S1", ascending=False)
rows = [[s] + [rs(M.loc[s, k], 1) if M.loc[s, k] else "-" for k in KEYS] for s in M.index]
T(pd.DataFrame(rows, columns=["Stock"] + [f"{k} net k" for k in KEYS]), widths=[1.2] + [0.9] * 5, size=7.5, color_cols=[f"{k} net k" for k in KEYS], caption="Net P&L by stock and strategy, Oct-Nov, sorted by S1")
H("Appendix B  Cost model", 1)
P("Delivery round trip on Rs 1.5 lakh: about Rs 402 in statutory charges and brokerage (0.27%) plus Rs 89 modelled slippage (0.03% on each fill). Charges are computed by the project's cost_model for each trade with its own prices, "
  "so the figure varies slightly with price. These are model estimates, not contract-note values.", size=10)
doc.save(OUTFILE)
print("saved", OUTFILE, "figures", N_FIG[0], "tables", N_TAB[0])
