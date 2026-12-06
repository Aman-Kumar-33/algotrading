"""Build reports/Strategy_Comparison_S1-S5_INTRADAY_vs_Delivery_2026-12-06.docx from the intraday engines (research_strategy_compare_intraday.py, research_patterns_intraday.py)
and the delivery results of the previous report."""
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
import report_data_id as I  # noqa: E402
import report_figs5 as G  # noqa: E402
import report_figs_id as FI  # noqa: E402

OUTFILE = D.REP / "Strategy_Comparison_S1-S5_INTRADAY_vs_Delivery_2026-12-06.docx"
DEL_FIG = D.REP / "figures_strategy_compare"
dl, pat, raw, days = D.load()
idd, samek, patid, rawid, daysid = I.load_id()
rec = {k: I.recost_actual(dl[k]) for k in dl}
KEYS = ["S1", "S2", "S3", "S4", "S5"]
ALLK = KEYS + ["REF"]
PER = ["Oct-Nov", "May-Sep", "Apr-May"]
SI = {(k, p): D.stats(idd[k][idd[k].period == p]) for k in idd for p in PER}
SD = {(k, p): D.stats(dl[k][dl[k].period == p]) for k in dl for p in PER}
SR = {(k, p): D.stats(rec[k][rec[k].period == p]) for k in rec for p in PER}
POOL_I = {k: D.stats(idd[k]) for k in idd}
POOL_D = {k: D.stats(dl[k]) for k in dl}
LABEL, SHORT, COL = I.LABEL, I.SHORT, I.COL


def rs(x, d=0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+,.{d}f}"


def rn(x, d=0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


# ------------------------------------------------------------------ derived numbers
CH_I = SI[("S1", "Oct-Nov")]["charges_pt"]
CH_D = SD[("S1", "Oct-Nov")]["charges_pt"]
SL = SI[("S1", "Oct-Nov")]["slip_pt"]
pos_i = [(k, p) for k in KEYS for p in PER if SI[(k, p)]["net_pt"] > 0]
better = sum(SI[(k, p)]["net_pt"] > SD[(k, p)]["net_pt"] for k in ALLK for p in PER)
better_rec = sum(SI[(k, p)]["net_pt"] > SR[(k, p)]["net_pt"] for k in ALLK for p in PER)
WF = {}
for p_ in ("Oct-Nov", "May-Sep"):
    for k in ["S1", "S2", "S3", "S4", "REF"]:
        it = samek[k] if k in samek else idd[k]
        WF[(k, p_)] = I.waterfall(dl[k][dl[k].period == p_], it[it.period == p_])
CNT_REC = {p_: sum(SI[(k, p_)]["net_pt"] > SR[(k, p_)]["net_pt"] for k in ALLK) for p_ in PER}
REC_WINS = [f"{SHORT[k]} {p_} ({SR[(k, p_)]['net_pt'] - SI[(k, p_)]['net_pt']:+,.0f})" for k in ALLK for p_ in PER if SR[(k, p_)]["net_pt"] > SI[(k, p_)]["net_pt"]]
G_MIN4 = min(SI[(k, p)]["gross_pt"] for k in KEYS[:4] for p in PER)
G_MAX4 = max(SI[(k, p)]["gross_pt"] for k in KEYS[:4] for p in PER)
JOIN_OK = all(WF[key]["badA"] == 0 and abs(WF[key]["check"]) < 1 for key in WF)
G_MIN = min(SI[(k, p)]["gross_pt"] for k in KEYS for p in PER)
G_MAX = max(SI[(k, p)]["gross_pt"] for k in KEYS for p in PER)
n_picks_i = sum(p["strict"] is not None for p in patid["v04"]["picks"].values())
n_picks_d = sum(p["strict"] is not None for p in pat["picks"].values())
pl_i = [p["strict_n"] for p in patid["v04"]["placebo"]]
pl_d = [p["strict_n"] for p in pat["placebo"]]
PLC = {w: float(np.mean([r[f"strict_{w}"]["net/trade"] for r in patid["v04"]["placebo"]])) for w in ("A", "B")}
_S5 = idd["S5"]
S5_A = D.stats(_S5[_S5["eday"] <= pd.Timestamp("2026-09-30").date()])
S5_B = D.stats(_S5[_S5["eday"] >= pd.Timestamp("2026-10-01").date()])
both_pick = [s for s in pat["picks"] if pat["picks"][s]["strict"] is not None and patid["v04"]["picks"][s]["strict"] is not None]
same_pat = [s for s in both_pick if pat["picks"][s]["strict"] == patid["v04"]["picks"][s]["strict"]]
_et = G.event_table(pat, 25)
EVS, EVT = _et["sel"].copy(), _et["test"].copy()
for _t in (EVS, EVT):
    _t["signed"] = np.where(_t["side"] == "bull", _t["mean"], -_t["mean"])
    _t["t"] = _t["signed"] / _t["se"]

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
N_FIG, N_TAB = [0], [0]
GREEN, RED, HEAD = "D5F0E3", "F8D7CF", "1F3A5F"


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


def trade_table(T_, caption=None):
    T_ = T_.sort_values("tf")
    d = pd.DataFrame({"Stock": T_["sym"], "Buy": [dt(x) for x in T_["tf"]], "Sell": [dt(x) for x in T_["tx"]], "Buy px": T_["entry"].map(lambda v: f"{v:,.2f}"),
                      "Sell px": T_["exit"].map(lambda v: f"{v:,.2f}"), "Qty": T_["qty"], "Gross": T_["gross"].map(lambda v: f"{v:+,.0f}"),
                      "Charges": T_["charges"].map(lambda v: f"-{v:,.0f}"), "Net after charges": T_["net_chg"].map(lambda v: f"{v:+,.0f}"),
                      "Slippage": T_["slip"].map(lambda v: f"-{v:,.0f}"), "Net after slippage": T_["net"].map(lambda v: f"{v:+,.0f}"), "Exit": T_["why"]})
    if "pattern" in T_ and (T_["pattern"] != "").any():
        d.insert(1, "Pattern", T_["pattern"].values)
    T(d, size=7, color_cols=["Gross", "Net after charges", "Net after slippage"], caption=caption, left_cols=(0, 1, 2, 3, len(d.columns) - 1) if "Pattern" in d.columns else (0, 1, 2, len(d.columns) - 1))


# =================================================================== TITLE + ANSWER
doc.add_heading("Five Strategies as Intraday Trades, Compared with Delivery", 0)
P("S1-S5 on 50 NIFTY stocks, every position sold by 15:15, intraday costs. 20 April - 27 November 2026", size=12, color="1F3A5F", after=2)
P("Research backtest only. Nothing in this report is applied to the live or paper systems.   Prepared 6 December 2026.", italic=True, size=9, after=10)

H("1  The answer in one page", 1)
bi = {p: max(KEYS, key=lambda k: SI[(k, p)]["net_pt"]) for p in PER}
_c3 = idd["S3"][idd["S3"].period == "Oct-Nov"]
SQ_G, FO_G = _c3[_c3.why == "squareoff"]["gross"].mean(), _c3[_c3.why == "forced"]["gross"].mean()
SO_MAY = [WF[(k, "May-Sep")]["squareoff"] / 1e5 for k in ("S2", "S3", "S4")]
B([("Intraday trading cuts the loss, but it does not make a profit. ", f"{15 - len(pos_i)} of the 15 strategy-period results are still negative after intraday charges and slippage. "
    + ("The exception" + ("s are " if len(pos_i) > 1 else " is ") + "; ".join(f"{D.SHORT[k]} in {D.PERIOD_LABEL[p].split(' (')[0]} ({rs(SI[(k, p)]['net_pt'])} Rs per trade from {rn(SI[(k, p)]['n'])} trades, standard error {rn(SI[(k, p)]['se'])})" for k, p in pos_i)
       + ", which is noise." if pos_i else "None of them is positive.")),
   ("Costs per trade fall from about Rs " + rn(CH_D + SL) + " to Rs " + rn(CH_I + SL) + ". ", f"Delivery charges are Rs {rn(CH_D)} on a Rs 1.5 lakh trade (STT 0.1% on both sides); intraday charges are Rs {rn(CH_I)}. Slippage (0.03% per fill, Rs {rn(SL)}) is the same in both."),
   ("In the out-of-sample window (1 Oct - 27 Nov) net per trade improves by Rs " + f"{min(SI[(k, 'Oct-Nov')]['net_pt'] - SD[(k, 'Oct-Nov')]['net_pt'] for k in ALLK):,.0f} to {max(SI[(k, 'Oct-Nov')]['net_pt'] - SD[(k, 'Oct-Nov')]['net_pt'] for k in ALLK):,.0f}. ",
    f"Intraday beats delivery in {better} of the 18 strategy-period cells (6 strategies x 3 periods)."),
   ("The saving is smaller than the charge cut because the square-off gives back overnight gains. ", "The positions still open at 15:15 are the ones the exit rule had not yet sold, and they carry the profit: in Oct-Nov "
    f"they earn Rs {rs(SQ_G)} gross each at 15:15 (S3), while trades sold by the strategy's own exit earn Rs {rs(FO_G)}. Delivery let the winners run overnight; the forced square-off forgoes that "
    f"(S4: {WF[('S4', 'Oct-Nov')]['squareoff'] / 1e5:+.2f} lakh in Oct-Nov), but in May-Sep holding overnight did not help (square-off effect {SO_MAY[0]:+.2f}, {SO_MAY[1]:+.2f}, {SO_MAY[2]:+.2f} lakh for S2, S3, S4)."),
   ("The entry rule still does not matter reliably. ", f"Best strategy by period: Oct-Nov {D.SHORT[bi['Oct-Nov']]}, May-Sep {D.SHORT[bi['May-Sep']]}, Apr-May {D.SHORT[bi['Apr-May']]}. S4 at "
    f"{rs(SI[('S4', 'Oct-Nov')]['net_pt'])} (standard error {rn(SI[('S4', 'Oct-Nov')]['se'])}) beats S1 at {rs(SI[('S1', 'Oct-Nov')]['net_pt'])} (standard error {rn(SI[('S1', 'Oct-Nov')]['se'])}) by less than one combined standard error, and in May-Sep they are level "
    f"({rs(SI[('S4', 'May-Sep')]['net_pt'])} vs {rs(SI[('S1', 'May-Sep')]['net_pt'])})."),
   ("Chart patterns (S5): a weak hint, still a loss. ", f"Re-selected under the intraday rules, {n_picks_i} of {len(patid['syms'])} stocks pass the pre-set consistency rule while random-time placebo runs pass {min(pl_i)}-{max(pl_i)} - this time the real patterns pass more often than chance. "
    f"Out of sample they still lose: S5 is {rs(SI[('S5', 'Oct-Nov')]['net_pt'])} in Oct-Nov, {rs(SI[('S5', 'May-Sep')]['net_pt'])} in May-Sep and {rs(SI[('S5', 'Apr-May')]['net_pt'])} in Apr-May (53 trades, within noise). "
    f"They lose less than random-time picks with the same stop/target geometry ({rs(S5_B['net_pt'])} vs {rs(PLC['B'])} in Oct-Nov, {rs(S5_A['net_pt'])} vs {rs(PLC['A'])} in Apr-Sep), a gap of {(S5_B['net_pt'] - PLC['B']) / S5_B['se']:.1f} and {(S5_A['net_pt'] - PLC['A']) / S5_A['se']:.1f} standard errors - not enough to call it an edge."),
   ("One caution on the cost saving. ", f"If the exchange really charges a same-day CNC round trip at intraday rates, the delivery run would already have been much closer to the intraday one: S4 delivery would be {rs(SR[('S4', 'Oct-Nov')]['net_pt'])} per trade in Oct-Nov "
    f"(but {rs(SR[('S4', 'May-Sep')]['net_pt'])} in May-Sep) and S1 {rs(SR[('S1', 'Oct-Nov')]['net_pt'])} / {rs(SR[('S1', 'May-Sep')]['net_pt'])} (orange bars in Figure 8). "
    "That is a model assumption that has still not been checked against a real Angel One contract note.")])
doc.add_paragraph()
rows = []
for k in ALLK:
    a, b, c = SD[(k, "Oct-Nov")], SR[(k, "Oct-Nov")], SI[(k, "Oct-Nov")]
    rows.append([SHORT[k], rn(a["n"]), rs(a["net_pt"]), rs(b["net_pt"]), rn(c["n"]), rs(c["gross_pt"]), f"-{rn(c['charges_pt'] + c['slip_pt'])}", rs(c["net_pt"]), rn(c["se"]), rs(c["net"] / 1e3, 0)])
T(pd.DataFrame(rows, columns=["Strategy", "Delivery trades", "Delivery net/trade", "Delivery, same-day at intraday rates", "Intraday trades", "Intraday gross/trade", "Charges + slippage", "INTRADAY NET/trade", "Std err", "Total net Rs k"]),
  widths=[1.5, 0.55, 0.65, 0.8, 0.55, 0.6, 0.65, 0.7, 0.45, 0.6], size=7.5, color_cols=["Delivery net/trade", "Delivery, same-day at intraday rates", "Intraday gross/trade", "INTRADAY NET/trade", "Total net Rs k"],
  caption="Out-of-sample window 1 Oct - 27 Nov 2026 (38 sessions), Rs 1.5 lakh per trade. Delivery columns repeat the earlier report; the 'same-day at intraday rates' column re-costs the delivery trades as the exchange is assumed to charge them")
fig(FI.fig_headline(idd), 6.6, "Intraday net per trade in the three periods. The tolerance k for S1, S2+tol and S4 was chosen on May-Sep, never on Oct-Nov.")

# =================================================================== WHAT CHANGED
H("2  What was changed from the delivery test", 1)
P("Everything not listed here is identical to the delivery report: the same 50 stocks, the same three windows (1 Oct - 27 Nov out of sample, 18 May - 30 Sep validation, 20 Apr - 15 May), "
  "Rs 1.5 lakh per trade in whole shares, the same entry rules and the same 1-minute-open fills.", size=10)
rows = [["Exit", "Sell when the strategy's exit fires (S1-S4: 1m, 3m, 5m and 10m MACD all bearish; baseline: native 15m exit; S5: the pattern's stop or target), carried over nights if it does not.",
         "The same exits, but every position that is still open at 15:15 is sold at 15:15: the decision is taken at 15:15:00 and filled at the close of the last real 1-minute bar. Nothing is carried; there are no open positions at the end of a window."],
        ["Charges", f"Delivery: brokerage, STT 0.1% on both sides, stamp duty 0.015%, DP charge on the sell, exchange, SEBI, GST = about Rs {rn(CH_D)} on Rs 1.5 lakh.",
         f"Intraday: brokerage (0.1% capped at Rs 20 per order), STT 0.025% on the sell, stamp duty 0.003%, exchange, SEBI, GST, no DP charge = about Rs {rn(CH_I)}."],
        ["Slippage", "0.03% on each fill", "0.03% on each fill (unchanged)"],
        ["Entries", "S1-S4: no new buys from the bar closing 15:00. S5: any 15m bar.", "S1-S4 unchanged. S5: the fill bar must start by 14:45 on the same day as the signal."],
        ["Tolerance k", f"S1 {D.K_S1:.3f}, S2+tol {D.K_S2T:.3f}, S4 {D.K_S4:.3f}", f"Re-picked on May-Sep under the intraday rules: S1 {I.K_S1:.3f}, S2+tol {I.K_S2T:.3f}, S4 {I.K_S4:.3f}. A table at the delivery k values is in section 5.5."],
        ["S5 trades", "stop, measured-move target, 75-bar (3-session) time stop; target floor 1.0%", "stop, target, or the 15:15 square-off; target floor 0.4% (fixed before the run: about 3 x the new Rs 189 cost, as 1.0% was for Rs 491). A reference run with the 1.0% floor is S5r."],
        ["S5 selection", "9 stocks passed on 2023-26 data", f"Selection repeated under the intraday rules and frozen on 17 April 2026: {n_picks_i} stocks passed. These are new picks: only {len(same_pat)} of the {len(both_pick)} stocks picked in both runs have the same pattern."]]
T(pd.DataFrame(rows, columns=["Item", "Delivery test (earlier report)", "This intraday test"]), widths=[0.9, 3.0, 3.2], size=8, left_cols=(0, 1, 2), caption="Differences between the two tests")
P("The five strategies (unchanged rules):", after=3)
B([("S1 - intersection with tolerance. ", "Buy after a 15m bar CLOSES with MACD above signal by more than max(0.02, k x ATR14)."),
   ("S2 - unfinished candle. ", "The forming 15m candle is read at the 5-minute closes inside it; buy when its MACD crosses above the signal (0.02 floor only)."),
   ("S3 - predicted entry. ", "Buy at the first 1-minute close at which the 1m, 3m, 5m and 10m MACDs are all bullish while the last closed 15m bar is still at or below its signal. This is my reading of 'predict the entry like the exit'."),
   ("S4 - predicted entry with tolerance. ", "S3 plus every fast timeframe's gap above max(0.02, k x that timeframe's ATR14)."),
   ("S5 - per-stock chart pattern. ", "33 bullish candlestick and chart patterns on 15m bars; each stock trades the one pattern that passed the consistency rule on 2023-26 data."),
   ("Baseline. ", "Plain 15m bar-close cross with the native 15m exit.")])

# =================================================================== CONTROLS
H("3  Look-ahead controls and integrity checks", 1)
B([("Closed bars only, next-open fills. ", "Unchanged from the delivery test. The square-off uses the close of the last real 1-minute bar (15:14 bar), a price that exists at 15:15:00; no later price is used."),
   ("k out of sample. ", f"k was picked on May 18 - Sep 30 only and reported on Oct 1 - Nov 27. For S4 the intraday pick ({I.K_S4:.3f}) differs from the delivery pick ({D.K_S4:.3f}); the full curve is shown (Figure 4)."),
   ("S5 is walk-forward. ", "The target floor (0.4%), the exit and the cost model were written down before the first intraday S5 number was seen (docstring of research_patterns_intraday.py). Selection uses 2023-10-03 to 2026-04-17 only and is frozen."),
   ("No overnight carry. ", f"Checked on every trade of every strategy: sell date = buy date, sell time at or before 15:15, no DP charge, zero open positions. net = gross - charges - slippage holds on every row."),
   ("Matched-entry check against the delivery trades. ", f"Entries are identical in both tests, so every intraday trade can be joined to its delivery trade (stock + fill minute). For the trades delivery sold the same day, the intraday exit time and price are identical "
    f"({sum(WF[k]['n_A'] for k in WF if k[1] == 'Oct-Nov' or k[1] == 'May-Sep'):,} trades checked, {sum(WF[k]['badA'] for k in WF)} differences). For the trades delivery carried overnight, every intraday exit is the 15:15 square-off. "
    "The waterfall in section 5.3 adds up to the exact change in total P&L (difference 0)." if JOIN_OK else "Matched-entry check FAILED - see log."),
   ("Cost spot check. ", f"Charges of 8 random trades were recomputed with the project's cost model for an intraday round trip: all equal to the paise (about Rs {rn(CH_I)} on Rs 1.5 lakh)."),
   ("Limits that remain. ", "Today's NIFTY 50 constituents (survivorship bias flatters long strategies); fills inside a minute are not modelled; costs are modelled, not taken from contract notes; no MIS leverage is used (each trade is Rs 1.5 lakh of notional). "
    "The live order manager squares MIS positions off at 15:10; this test uses 15:15, the limit you gave.")])

# =================================================================== INTRADAY RESULTS
H("4  Intraday results", 1)
H("4.1  Where the money goes", 2)
fig(FI.fig_costs(idd), 6.3, "Per trade, 1 Oct - 27 Nov: gross profit (blue) against intraday charges (amber) and slippage (light amber); the diamond is the net result.")
B([f"{D.SHORT[k]}: gross {rs(SI[(k, 'Oct-Nov')]['gross_pt'])}, charges -{rn(SI[(k, 'Oct-Nov')]['charges_pt'])}, slippage -{rn(SI[(k, 'Oct-Nov')]['slip_pt'])} = net {rs(SI[(k, 'Oct-Nov')]['net_pt'])} Rs per trade" for k in ALLK])
H("4.2  Win rate before and after costs", 2)
fig(FI.fig_wins(idd), 6.3, "Share of trades that made money before costs, after intraday charges, and after charges and slippage.")
rows = []
for k in ALLK:
    s = SI[(k, "Oct-Nov")]
    rows.append([SHORT[k], rn(s["pos_gross"]), rn(s["flip"]), f"{100 * s['flip'] / s['pos_gross']:.0f}%"])
T(pd.DataFrame(rows, columns=["Strategy", "Trades profitable before costs", "...of which lost money after costs", "Share flipped"]), widths=[2.4, 1.6, 1.8, 1.0], size=8.5,
  caption="Trades that were profitable on paper but lost after intraday charges and slippage (1 Oct - 27 Nov)")
H("4.3  The tolerance sweep, 0.05 to 0.10 x ATR", 2)
fig(FI.fig_kcurves(I.ID_SC), 6.6, "Net per trade against k, intraday. Circles mark the k chosen on May-Sep.")
rows = []
for k in D.KS:
    r = [f"{k:.3f}"]
    for pre in ("S1 bar-close k", "S2t early k", "S4 predicted k"):
        for w in ("validation", "primary", "untouched"):
            r.append(rs(float(I.ID_SC[(I.ID_SC.window == w) & (I.ID_SC.entry == f"{pre}{k:.3f}")]["net/trade"].iloc[0])))
    rows.append(r)
cols = ["k"] + [f"{a} {b}" for a in ("S1", "S2+tol", "S4") for b in ("May-Sep", "Oct-Nov", "Apr-May")]
T(pd.DataFrame(rows, columns=cols), widths=[0.45] + [0.72] * 9, size=7, color_cols=cols[1:], hl_rows=[D.KS.index(I.K_S1)], caption="Intraday net per trade (Rs) for every tolerance value. Bold row = the k picked for S1")
s4_oct = [float(I.ID_SC[(I.ID_SC.window == "primary") & (I.ID_SC.entry == f"S4 predicted k{k:.3f}")]["net/trade"].iloc[0]) for k in D.KS]
s4_may = [float(I.ID_SC[(I.ID_SC.window == "validation") & (I.ID_SC.entry == f"S4 predicted k{k:.3f}")]["net/trade"].iloc[0]) for k in D.KS]
s1_oct = [float(I.ID_SC[(I.ID_SC.window == "primary") & (I.ID_SC.entry == f"S1 bar-close k{k:.3f}")]["net/trade"].iloc[0]) for k in D.KS]
s4_apr = [float(I.ID_SC[(I.ID_SC.window == "untouched") & (I.ID_SC.entry == f"S4 predicted k{k:.3f}")]["net/trade"].iloc[0]) for k in D.KS]
P(f"Reading the table: across the 11 values S1 moves within Rs {max(s1_oct) - min(s1_oct):.0f} in Oct-Nov, inside its standard error of about Rs {rn(SI[('S1', 'Oct-Nov')]['se'])}. "
  f"S4 goes from {s4_oct[0]:.0f} (k=0.050) to {s4_oct[-1]:.0f} (k=0.100) in Oct-Nov, from {s4_may[0]:.0f} to {s4_may[-1]:.0f} in May-Sep and from {s4_apr[0]:.0f} to {s4_apr[-1]:.0f} in Apr-May. "
  "A real optimum would show the same shape in every period; it does not.", size=10)
H("4.4  All three periods and the pooled seven months", 2)
rows = []
for k in ALLK:
    r = [SHORT[k]]
    for p in PER:
        s = SI[(k, p)]
        r += [rn(s["n"]), rs(s["gross_pt"]), rs(s["net_pt"])]
    s = POOL_I[k]
    r += [rn(s["n"]), rs(s["net_pt"]), rn(s["se"]), rs(s["net"] / 1e5, 1)]
    rows.append(r)
cols = ["Strategy", "Oct-Nov n", "gross", "net", "May-Sep n", "gross", "net", "Apr-May n", "gross", "net", "All n", "net/trade", "std err", "total, Rs lakh"]
T(pd.DataFrame(rows, columns=cols), widths=[1.55] + [0.45] * 13, size=6.8, color_cols=["gross", "net", "net/trade", "total, Rs lakh"],
  caption="Intraday per-trade gross and net (Rs) in each period. 'All' pools 20 Apr - 27 Nov (k was selected inside this span, so treat it as descriptive)")
d41 = SI[("S4", "Oct-Nov")]["net_pt"] - SI[("S1", "Oct-Nov")]["net_pt"]
se41 = (SI[("S4", "Oct-Nov")]["se"] ** 2 + SI[("S1", "Oct-Nov")]["se"] ** 2) ** 0.5
P(f"Paired check, Oct-Nov: S4 minus S1 = {rs(d41)} Rs per trade, combined standard error about {rn(se41)} ({d41 / se41:.1f} standard errors); in May-Sep the difference is "
  f"{rs(SI[('S4', 'May-Sep')]['net_pt'] - SI[('S1', 'May-Sep')]['net_pt'])}. I would not call S4 better.", size=10)
H("4.5  The profit curve over time", 2)
fig(FI.fig_cum(idd), 6.3, "Cumulative net P&L by sell date, 1 Oct - 27 Nov (Rs lakh).")
H("4.6  How the trades ended", 2)
fig(FI.fig_exits(idd), 6.5, "Left: share of trades sold by the strategy's own exit and by the 15:15 square-off. Right: average GROSS profit per trade in each group (Oct-Nov). "
    "Trades the exit rule sold early lost money or broke even on average; the trades still open at 15:15 were the winners.")
ex = {k: idd[k][(idd[k].period == "Oct-Nov")]["why"].value_counts(normalize=True) * 100 for k in ["S1", "S4"]}
P(f"About {ex['S1'].get('squareoff', 0):.0f}% of S1 trades and {ex['S4'].get('squareoff', 0):.0f}% of S4 trades reach 15:15. This is a selection effect, not a timing skill: a trade that is still open at 15:15 is by construction one whose "
  "fast timeframes did not all turn bearish during the day, which tends to be a trade that went up.", size=10)
H("4.7  Time of day", 2)
fig(FI.fig_hour(idd), 6.5, "Average gross and net per trade by the hour of the buy, all 152 sessions pooled (S1-S4).")

# =================================================================== INTRADAY vs DELIVERY
H("5  Intraday against delivery", 1)
H("5.1  Side by side", 2)
rows = []
for k in ALLK:
    for p in PER:
        a, b, c = SD[(k, p)], SR[(k, p)], SI[(k, p)]
        rows.append([SHORT[k], D.PERIOD_LABEL[p].split(" (")[0], rn(a["n"]), rs(a["gross_pt"]), rs(a["net_pt"]), rs(b["net_pt"]), rn(c["n"]), rs(c["gross_pt"]), rs(c["net_pt"]), rs(c["net_pt"] - a["net_pt"])])
T(pd.DataFrame(rows, columns=["Strategy", "Period", "Del. trades", "Del. gross", "Del. net", "Del. net, same-day at intraday rates", "Intra. trades", "Intra. gross", "Intra. net", "Intra. - Del. net"]),
  widths=[1.35, 1.1, 0.5, 0.5, 0.5, 0.8, 0.5, 0.5, 0.55, 0.6], size=6.8, color_cols=["Del. gross", "Del. net", "Del. net, same-day at intraday rates", "Intra. gross", "Intra. net", "Intra. - Del. net"],
  caption="Per-trade results (Rs): delivery, delivery re-costed so that trades sold the same day pay intraday charges, and intraday with the 15:15 square-off")
fig(FI.fig_modes(dl, rec, idd), 6.7, "Net per trade in the three set-ups. Grey = the delivery test as reported; orange = the same delivery trades if the exchange charges same-day CNC round trips at intraday rates (unverified); blue = the intraday test.")
P(f"Reading Figure {N_FIG[0]}: grey to blue is the full effect of switching to intraday. Grey to orange is the cost effect alone, which needs no change to the strategy but only works if the exchange applies the intraday schedule to a same-day CNC trade. "
  f"Intraday beats the re-costed delivery in {CNT_REC['Oct-Nov']} of 6 strategies in Oct-Nov, {CNT_REC['May-Sep']} of 6 in May-Sep and {CNT_REC['Apr-May']} of 6 in Apr-May. "
  + ("Re-costed delivery is ahead in: " + "; ".join(REC_WINS) + " (Rs per trade). " if REC_WINS else "") + "Where delivery stays ahead, holding the survivors overnight paid; where intraday is ahead, the overnight carry lost money or did not pay.", size=10)
H("5.2  What is the same and what is different", 2)
rows = [["Per-trade cost", f"Rs {rn(CH_D + SL)}", f"Rs {rn(CH_I + SL)}"],
        ["Sold the same day", f"{SD[('S1', 'Oct-Nov')]['same_day']:.0f}% of S1 trades (all paid delivery charges)", "100% by construction"],
        ["Average nights held", f"{SD[('S1', 'Oct-Nov')]['nights']:.1f} (S1, Oct-Nov)", "0"],
        ["Open at window end", f"{SD[('S1', 'Oct-Nov')].get('open', 0)} (S1, Oct-Nov), excluded from totals", "0"],
        ["Number of trades S1, Oct-Nov", rn(SD[('S1', 'Oct-Nov')]['n']), rn(SI[('S1', 'Oct-Nov')]['n'])]]
T(pd.DataFrame(rows, columns=["", "Delivery", "Intraday"]), widths=[2.0, 2.7, 2.3], size=8.5, left_cols=(0, 1, 2), caption="Structural differences, S1 as the example")
H("5.3  Where the difference comes from", 2)
P("Because both tests use the same entries, every intraday trade can be traced to its delivery twin. The change in total net P&L splits exactly into: (1) the charges saved on the same trades, (2) the gross P&L given up or gained "
  "by selling at 15:15 the trades that delivery carried overnight, (3) positions that were still open when the delivery window ended, and (4) trades that only one mode took (an earlier position on the same stock blocked a later signal).", size=10)
parts = [WF[(k, "Oct-Nov")] for k in ["S1", "S2", "S3", "S4", "REF"]]
fig(FI.fig_waterfall(parts, [D.SHORT[k] for k in ["S1", "S2", "S3", "S4", "REF"]]), 6.5, "Oct-Nov: change in total net P&L from delivery to intraday, split into its parts (Rs lakh). Entries use the delivery k values so the trades match one to one.")
for p_ in ("Oct-Nov", "May-Sep"):
    rows = []
    for k in ["S1", "S2", "S3", "S4", "REF"]:
        w = WF[(k, p_)]
        rows.append([D.SHORT[k], rs(w["base"] / 1e3, 0), rs(w["cost"] / 1e3, 0), rs(w["squareoff"] / 1e3, 0), rs(w["opened"] / 1e3, 0), rs((w["only_id"] + w["only_del"]) / 1e3, 0), rs(w["target"] / 1e3, 0),
                     f"{w['n_A']:,} / {w['n_B']:,}", rs(w["A_gross"] / 1e3, 0), rs(w["B_gross_del"] / 1e3, 0), rs(w["B_gross_id"] / 1e3, 0)])
    T(pd.DataFrame(rows, columns=["Strategy", "Delivery net", "+ lower charges", "+ square-off effect", "+ open at end", "+ one-mode trades", "= Intraday net", "Same-day / carried trades",
                                  "Same-day trades gross", "Carried trades gross (delivery)", "Carried trades gross (sold 15:15)"]),
      widths=[1.2, 0.6, 0.6, 0.6, 0.55, 0.55, 0.65, 0.75, 0.6, 0.7, 0.7], size=6.8, color_cols=["Delivery net", "+ lower charges", "+ square-off effect", "+ open at end", "+ one-mode trades", "= Intraday net",
                                                                                           "Same-day trades gross", "Carried trades gross (delivery)", "Carried trades gross (sold 15:15)"],
      caption=f"{D.PERIOD_LABEL[p_].split(' (')[0]}: delivery to intraday, Rs thousand. The columns add up exactly")
P("What the split shows: the trades delivery sold the same day lose money before costs (they are the ones the exit rule sold early), the trades it carried overnight made money, and the square-off turns the second group into a 15:15 sale. "
  f"In Oct-Nov the carried trades of S4 earned {WF[('S4', 'Oct-Nov')]['B_gross_del'] / 1e3:+,.0f}k gross when held overnight against {WF[('S4', 'Oct-Nov')]['B_gross_id'] / 1e3:+,.0f}k when sold at 15:15, so the square-off forgoes the overnight part; "
  f"in May-Sep the same comparison for S4 is {WF[('S4', 'May-Sep')]['B_gross_del'] / 1e3:+,.0f}k against {WF[('S4', 'May-Sep')]['B_gross_id'] / 1e3:+,.0f}k, i.e. the 15:15 price was about as good as the next-day exit.", size=10)
H("5.4  Is the difference more than noise?", 2)
rows = []
for k in ["S1", "S2", "S3", "S4", "REF"]:
    it = samek[k] if k in samek else idd[k]
    for p_ in ("Oct-Nov", "May-Sep"):
        m, se, n = I.daily_diff(dl[k][dl[k].period == p_], it[it.period == p_])
        rows.append([D.SHORT[k], D.PERIOD_LABEL[p_].split(" (")[0], str(n), rs(m, 0), rn(se, 0), f"{m / se:.1f}"])
T(pd.DataFrame(rows, columns=["Strategy", "Period", "Days", "Mean daily gain, intraday - delivery (Rs)", "Std err of mean", "t"]), widths=[1.7, 1.5, 0.6, 1.6, 1.0, 0.5], size=8, color_cols=["Mean daily gain, intraday - delivery (Rs)"],
  caption="Daily total net P&L, intraday minus delivery (by sell day, same entries). A t above 2 means the gain is unlikely to be chance")
_tt = [(r[0], r[1], float(r[5])) for r in rows]
_weak = [f"{a_} {b_} (t = {t_:.1f})" for a_, b_, t_ in _tt if t_ < 2]
P(f"{len(_tt) - len(_weak)} of {len(_tt)} cells have t above 2: the gain from intraday charges is reliable day by day. " + ("The cells below 2 are " + "; ".join(_weak) + ", where the charge saving is mostly cancelled by the gross given up at the square-off. " if _weak else "")
  + "This comparison says intraday is cheaper to run; it does not say any version is profitable.", size=10)
H("5.5  Sensitivity: the delivery k values", 2)
rows = []
for k in ["S1", "S2t", "S4"]:
    for p_ in PER:
        a = D.stats(samek[k][samek[k].period == p_])
        b = SI[(k, p_)]
        kd = {"S1": D.K_S1, "S2t": D.K_S2T, "S4": D.K_S4}[k]
        ki = {"S1": I.K_S1, "S2t": I.K_S2T, "S4": I.K_S4}[k]
        rows.append([D.SHORT[k], f"{kd:.3f}", f"{ki:.3f}", D.PERIOD_LABEL[p_].split(" (")[0], rn(a["n"]), rs(a["net_pt"]), rn(b["n"]), rs(b["net_pt"])])
T(pd.DataFrame(rows, columns=["Strategy", "k delivery pick", "k intraday pick", "Period", "Trades at delivery k", "Net/trade at delivery k", "Trades at intraday k", "Net/trade at intraday k"]), widths=[1.4, 0.7, 0.7, 1.4, 0.7, 0.9, 0.7, 0.9],
  size=7.5, color_cols=["Net/trade at delivery k", "Net/trade at intraday k"], caption="Intraday net per trade with the k picked for delivery and with the k re-picked for intraday. S1 and S2+tol keep the same k; S4 moves from 0.090 to 0.095")

# =================================================================== TIME BREAKDOWN
H("6  Week-wise, month-wise, day-wise and stock-wise (intraday)", 1)
H("6.1  Weeks (by sell day, Monday-Friday)", 2)
fig(FI.fig_weekly(idd), 6.4, "Net P&L per week. The first bar is 28 Sep - 2 Oct and contains only 1 Oct (2 Oct is a holiday).")
wk = {k: D.by_week(idd[k][idd[k].period == "Oct-Nov"]).set_index("label") for k in KEYS}
rows = []
for w in list(wk["S1"].index):
    r = [w]
    for k in KEYS:
        r += [rn(wk[k]["trades"].get(w, 0)), rs(wk[k]["net"].get(w, 0) / 1e3, 1)]
    rows.append(r)
cols = ["Week"]
for k in KEYS:
    cols += [f"{k} trades", f"{k} net Rs k"]
T(pd.DataFrame(rows, columns=cols), widths=[1.0] + [0.55, 0.62] * 5, size=7.5, color_cols=[c for c in cols if "net" in c], caption="Weekly trades and net P&L (Rs thousand) by strategy, 1 Oct - 27 Nov, intraday")
H("6.2  Months", 2)
fig(FI.fig_monthly(idd), 5.8, "Net P&L by month of sale (Rs thousand).")
rows = []
for k in KEYS:
    g = D.by_month(idd[k][idd[k].period == "Oct-Nov"]).set_index("month")
    r = [SHORT[k]]
    for m in ("2026-10", "2026-11"):
        r += [rn(g["trades"].get(m, 0)), rs(g["gross"].get(m, 0) / 1e3, 1), rs(g["net"].get(m, 0) / 1e3, 1)]
    rows.append(r)
cols = ["Strategy", "Oct trades", "Oct gross k", "Oct net k", "Nov trades", "Nov gross k", "Nov net k"]
T(pd.DataFrame(rows, columns=cols), widths=[1.8, 0.7, 0.8, 0.8, 0.7, 0.8, 0.8], size=8, color_cols=["Oct gross k", "Oct net k", "Nov gross k", "Nov net k"], caption="Monthly trades, gross and net P&L (Rs thousand), intraday")
H("6.3  Days", 2)
fig(FI.fig_daily(idd), 6.5, "Daily net P&L for each strategy.")
dd = {k: D.by_day(idd[k][idd[k].period == "Oct-Nov"]).set_index("xday")["net"] for k in KEYS}
alld = sorted(set().union(*[set(v.index) for v in dd.values()]))
rows = [[pd.Timestamp(d).strftime("%a %d %b")] + [rs(dd[k][d] / 1e3, 1) if d in dd[k].index else "" for k in KEYS] for d in alld]
T(pd.DataFrame(rows, columns=["Day"] + [f"{k} Rs k" for k in KEYS]), widths=[1.2] + [0.9] * 5, size=7.5, color_cols=[f"{k} Rs k" for k in KEYS], caption="Daily net P&L (Rs thousand) by strategy; blank = no trades that day")
H("6.4  Stocks", 2)
fig(FI.fig_stock_heat(idd), 4.6, "Net P&L by stock and strategy, 1 Oct - 27 Nov, sorted by the average of S1-S4 (blue = profit, red = loss). A '-' means S5 did not trade the stock.")
SB = {k: D.by_stock(idd[k][idd[k].period == "Oct-Nov"]).set_index("sym") for k in KEYS}
rows = []
for k in KEYS:
    g = SB[k]["net"].sort_values()
    rows.append([SHORT[k], f"{int((g > 0).sum())} of {len(g)}", ", ".join(f"{s} {v / 1e3:+.1f}k" for s, v in g[::-1].head(4).items()), ", ".join(f"{s} {v / 1e3:+.1f}k" for s, v in g.head(4).items())])
T(pd.DataFrame(rows, columns=["Strategy", "Stocks with positive net", "Best four", "Worst four"]), widths=[1.4, 0.9, 2.4, 2.4], size=7.5, caption="Stock-wise best and worst (net, Rs thousand) in Oct-Nov. The full table is in Appendix A")

# =================================================================== PER STRATEGY
H("7  Strategy by strategy", 1)
P("Each page: the three-period result with its delivery counterpart, the daily result and trade distribution, the best and worst trades, and the first 12 trades of Oct-Nov. Green = made money, red = lost money, "
  "shown three ways (gross, after charges, after charges and slippage). The complete logs are in the companion workbook.", size=10)
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from report_figs import BAD, GOOD, INK  # noqa: E402

for k in KEYS:
    doc.add_page_break()
    H(LABEL[k], 2)
    P(dict((a, c) for a, _, c in D.STRATS)[k] + ". Intraday: sold at the strategy's exit or at 15:15, whichever comes first.", italic=True, size=9.5)
    rows = []
    for p in PER:
        s, d_ = SI[(k, p)], SD[(k, p)]
        rows.append([D.PERIOD_LABEL[p].split(" (")[0], rn(s["n"]), f"{s['win_gross']:.0f}% / {s['win_chg']:.0f}% / {s['win_net']:.0f}%", rs(s["gross_pt"]), f"-{rn(s['charges_pt'])}", f"-{rn(s['slip_pt'])}", rs(s["net_pt"]),
                     rn(s["se"]), rs(s["net"] / 1e3, 0), rs(d_["net_pt"]), rn(d_["n"])])
    T(pd.DataFrame(rows, columns=["Period", "Trades", "Win % gross / after charges / net", "Gross", "Charges", "Slip", "Net / trade", "Std err", "Total net Rs k", "Delivery net / trade", "Delivery trades"]),
      widths=[1.3, 0.5, 1.2, 0.5, 0.55, 0.45, 0.6, 0.45, 0.65, 0.65, 0.55], size=7.2, color_cols=["Gross", "Net / trade", "Total net Rs k", "Delivery net / trade"], caption=f"{SHORT[k]}: intraday results in each period (delivery net per trade for comparison)")
    C = idd[k][(idd[k].period == "Oct-Nov") & ~idd[k]["open"]].sort_values("xday")
    f_, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    dday = C.groupby("xday")["net"].sum()
    a1.bar(pd.to_datetime(dday.index), dday.values / 1e3, color=np.where(dday.values >= 0, GOOD, BAD), width=0.8, zorder=2)
    a1.axhline(0, color=INK, lw=0.7)
    a1.set_title("daily net, Rs thousand", fontsize=8, loc="left")
    a2.hist(C["net"], bins=np.linspace(-6000, 6000, 41), color=COL[k], zorder=2)
    a2.axvline(0, color=INK, lw=0.8)
    a2.axvline(C["net"].mean(), color=INK, lw=1, ls="--")
    a2.set_title("distribution of net per trade, Rs (dashed = mean)", fontsize=8, loc="left")
    a1.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=5))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    a1.tick_params(axis="x", labelsize=7)
    f_.tight_layout()
    fg = FI.FIG / f"is_{k}.png"
    f_.savefig(fg)
    plt.close(f_)
    fig(fg, 6.4, f"{SHORT[k]}: daily net and the distribution of trade outcomes, Oct-Nov (intraday).")
    bw = C.sort_values("net")
    trade_table(pd.concat([bw.head(5), bw.tail(5)]), caption=f"{SHORT[k]}: the 5 worst and 5 best trades of Oct-Nov (after charges and slippage)")
    trade_table(idd[k][(idd[k].period == "Oct-Nov") & ~idd[k]["open"]].sort_values("tf").head(12), caption=f"{SHORT[k]}: log excerpt, the first 12 trades of Oct-Nov (full log in the workbook)")

# =================================================================== S5
doc.add_page_break()
H("8  Strategy 5 as an intraday strategy", 1)
P("The pattern detectors, the 33 bullish forms (21 candlestick, 12 chart), their mirrored bearish forms for the event study, the web sources and the list of patterns that could not be coded are the same as in the delivery report "
  "(sections 7.1, 7.2 and 7.4 there). The sources I could read report weak or no predictive power for candlesticks; Bulkowski's site blocked automated access, so none of his numbers are quoted. "
  "The event study (what each pattern predicts) does not depend on how the trade is exited, so it is reused unchanged.", size=10)
et = G.event_table(pat, 25)
sel_b = et["sel"][et["sel"].side == "bull"].set_index("pattern")
tst_b = et["test"][et["test"].side == "bull"].set_index("pattern")
picks_cnt = pd.Series([p["strict"] for p in patid["v04"]["picks"].values() if p["strict"] is not None]).value_counts()
rows = []
for n in PL.BULL:
    a = sel_b.loc[n] if n in sel_b.index else None
    b = tst_b.loc[n] if n in tst_b.index else None
    rows.append([n, PL.KIND[n][:6], PL.BEAR_OF[n], rn(a["n"]) if a is not None else "0", f"{a['mean']:+.2f}" if a is not None else "", f"{b['mean']:+.2f}" if b is not None else "", str(int(picks_cnt.get(n, 0)))])
T(pd.DataFrame(rows, columns=["Bullish pattern", "Type", "Bearish mirror", "Signals (selection)", "Bull: +25 bars, % sel.", "Bull: % test", "Stocks that picked it (intraday)"]),
  widths=[1.6, 0.6, 1.5, 0.8, 0.85, 0.65, 0.9], size=7, color_cols=["Bull: +25 bars, % sel.", "Bull: % test"], left_cols=(0, 1, 2),
  caption="The 33 bullish patterns: mean excess return 25 bars after the signal (per cent, versus the same stock's average), and how many stocks selected the pattern in the intraday run")
fig(DEL_FIG / "f12_pattern_counts.png", 5.4, "How many signals each form produced in the 2023-26 selection data (log scale). Same detectors as the delivery report.")
fig(DEL_FIG / "f11_pattern_events.png", 6.4, "What the patterns predicted: average excess return 25 bars later, measured in the textbook direction, with 95% intervals (same figure as in the delivery report).")
P(f"Of {len(EVS)} pattern forms, {int((EVS['t'].abs() > 2).sum())} have |t| > 2 in the selection data ({int((EVS['t'] > 2).sum())} in the textbook direction, {int((EVS['t'] < -2).sum())} against it) and {int((EVT['t'].abs() > 2).sum())} in the test data. "
  "With that many patterns, two or three 'significant' ones are expected from chance alone.", size=10)
H("8.1  Choosing a pattern per stock under the intraday rules", 2)
fp, dfs = FI.fig_s5_strict(patid, idd)
has = dfs[dfs["test_n"] > 0]
n_pos = int((has["test"] > 0).sum())
rows = [[r.sym, r.pattern, rn(r.sel_n), rs(r.sel), f"{r.t:.1f}", rn(r.test_n), rs(r.test) if r.test_n else "no trades"] for r in dfs.itertuples()]
T(pd.DataFrame(rows, columns=["Stock", "Pattern picked", "Selection trades", "Selection net / trade", "t-stat", "Test trades", "Test net / trade"]), widths=[1.1, 1.7, 0.8, 1.0, 0.6, 0.7, 0.9], size=7.5,
  color_cols=["Selection net / trade", "Test net / trade"], left_cols=(0, 1), caption=f"The {len(dfs)} stocks that passed the strict rule under the intraday rules, and their out-of-sample result (20 Apr - 27 Nov 2026)")
fig(fp, 6.5, f"The {len(dfs)} 'consistent' stocks: blue = what made them qualify, orange = what happened next. {n_pos} of the {len(has)} stocks that traded in the test earned a positive net per trade.")
fig(FI.fig_s5_placebo(patid), 6.4, f"Left: the strict rule passes {n_picks_i} real stocks and {min(pl_i)}-{max(pl_i)} stocks on random signal times. Right: test-period net per trade, real patterns against five placebo runs (dots).")
rows = []
for k in ("S5", "S5r", "S5b"):
    for p_ in ("Apr-May", "May-Sep", "Oct-Nov"):
        s = SI[(k, p_)]
        d_ = SD[(k, p_)] if k in dl else None
        rows.append([SHORT[k], D.PERIOD_LABEL[p_].split(" (")[0], rn(s["n"]), f"{s['win_gross']:.0f}% / {s['win_net']:.0f}%", rs(s["gross_pt"]), rs(s["net_pt"]), rn(s["se"]), rs(s["net"] / 1e3, 0), rs(d_["net_pt"]) if d_ else "-"])
T(pd.DataFrame(rows, columns=["Strategy", "Period", "Trades", "Win % gross / net", "Gross / trade", "Net / trade", "Std err", "Total net Rs k", "Delivery net / trade"]), widths=[1.5, 1.4, 0.5, 0.8, 0.65, 0.65, 0.5, 0.65, 0.8], size=7.5,
  color_cols=["Gross / trade", "Net / trade", "Total net Rs k", "Delivery net / trade"], left_cols=(0, 1), caption="S5 (strict, 0.4% target floor), S5r (strict, 1.0% floor, reference) and S5b (forced, 0.4% floor) in each test period")
fig(FI.fig_s5_exits(idd), 6.2, "How the pattern trades ended: stop, measured-move target, or the 15:15 square-off.")
s5 = idd["S5"][~idd["S5"]["open"]]
sh = s5["why"].value_counts(normalize=True) * 100
P(f"S5, Apr-Nov: {len(s5)} trades; {sh.get('stop', 0):.0f}% hit the stop, {sh.get('target', 0):.0f}% reached the target and {sh.get('squareoff', 0):.0f}% were sold at 15:15. "
  f"The selection step found {n_picks_i} stocks, against {n_picks_d} in the delivery run, and random-time runs passed {min(pl_i)}-{max(pl_i)} stocks here ({min(pl_d)}-{max(pl_d)} in the delivery run), so under the intraday rules the real patterns look somewhat more 'consistent' than chance. "
  f"The picks differ from the delivery ones (only {len(same_pat)} of the {len(both_pick)} stocks picked in both runs chose the same pattern), as expected when the exit and costs change. "
  f"Out of sample, {n_pos} of the {len(has)} stocks that traded earned a positive net per trade; the combined result is {rs(S5_A['net_pt'])} (Apr-Sep, {rn(S5_A['n'])} trades) and {rs(S5_B['net_pt'])} (Oct-Nov, {rn(S5_B['n'])} trades) against placebo means of {rs(PLC['A'])} and {rs(PLC['B'])}. "
  f"The Apr-May result ({rs(SI[('S5', 'Apr-May')]['net_pt'])} per trade from {rn(SI[('S5', 'Apr-May')]['n'])} trades, standard error {rn(SI[('S5', 'Apr-May')]['se'])}) is the only positive cell in this comparison and is not distinguishable from zero. "
  f"The S5r reference (1.0% target floor) gives {rs(SI[('S5r', 'Oct-Nov')]['net_pt'])}, {rs(SI[('S5r', 'May-Sep')]['net_pt'])} and {rs(SI[('S5r', 'Apr-May')]['net_pt'])} (Oct-Nov, May-Sep, Apr-May): the sign of the comparison with S5 changes between periods, so the target-floor setting moves the result by more than the difference between S5 and chance.", size=10)

# =================================================================== CONCLUSIONS
H("9  Conclusions and what to do next", 1)
B([f"Intraday is a cheaper way to run the same signals, not a profitable one. Net per trade improves in {better} of 18 cells, but {15 - len(pos_i)} of 15 strategy-period results remain negative; gross profit per trade is between Rs {G_MIN4:+,.0f} and {G_MAX4:+,.0f} for S1-S4 (S5, with far fewer trades, reaches {G_MAX:+,.0f} in one period) against Rs {rn(CH_I + SL)} of charges and slippage.",
   "The square-off is not free: it forgoes overnight gains of the trades that survive to 15:15. In Oct-Nov that give-back is large for S2-S4 and the baseline; in May-Sep it is small or positive.",
   "No entry rule is reliably better. S4 is the best MACD entry in Oct-Nov and level with S1 in May-Sep; the k curves have no stable optimum; the S5 picks lose out of sample (a weak, statistically unconvincing advantage over random-time picks).",
   "Real cost check first: ask Angel One for a contract note for a CNC buy and sell on the same day. If it is charged at intraday rates, the orange bars in Figure 2 are the right delivery numbers and most of the gap to intraday disappears; the choice between MIS and CNC would then rest on the overnight gains, not on charges.",
   "Still untested: longer holds (daily patterns, multi-day), futures or other low-cost instruments, shorting, and the 30-minute and 60-minute MACD."])
P("Reproduce: python scripts/research_strategy_compare_intraday.py (S1-S4, ~12 minutes), python scripts/research_patterns_intraday.py (S5, ~8 minutes), python scripts/make_intraday_report.py (this report) and make_intraday_excel.py (workbook). "
  "Data files: reports/strategy_compare_intraday_summary_2026-12-06.csv, _strategy_compare_intraday_trades.pkl, _pattern_results_intraday.pkl.", size=9, italic=True)

# =================================================================== APPENDIX
doc.add_page_break()
H("Appendix A  Stock-wise net P&L, all 50 stocks (1 Oct - 27 Nov, Rs thousand, intraday)", 1)
M = pd.DataFrame({k: SB[k]["net"] for k in KEYS}).fillna(0) / 1e3
M = M.sort_values("S1", ascending=False)
T(pd.DataFrame([[s] + [rs(M.loc[s, k], 1) if M.loc[s, k] else "-" for k in KEYS] for s in M.index], columns=["Stock"] + [f"{k} net k" for k in KEYS]), widths=[1.2] + [0.9] * 5, size=7.5,
  color_cols=[f"{k} net k" for k in KEYS], caption="Net P&L by stock and strategy, Oct-Nov, sorted by S1")
H("Appendix B  Cost model", 1)
P(f"Intraday round trip on Rs 1.5 lakh: about Rs {rn(CH_I)} in statutory charges and brokerage plus Rs {rn(SL)} modelled slippage (0.03% on each fill) = Rs {rn(CH_I + SL)}. "
  f"Delivery round trip: about Rs {rn(CH_D)} plus the same slippage = Rs {rn(CH_D + SL)}. Brokerage is Rs 20 per order at this ticket size on both products; the difference is STT (0.025% on the sell vs 0.1% on both legs), stamp duty "
  "(0.003% vs 0.015%) and the DP charge (Rs 23.60 on a delivery sell). Charges are computed by the project's cost_model for each trade with its own prices. They are model estimates, not contract-note values.", size=10)
doc.save(OUTFILE)
print("saved", OUTFILE, "figures", N_FIG[0], "tables", N_TAB[0])
