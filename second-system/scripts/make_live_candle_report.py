"""Build reports/Live_Candle_and_5m_Entry_Backtest_2026-12-05.docx (+ an Excel workbook of the tables) from research_live_candle.py output."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(exist_ok=True)
S = pd.read_csv(REP / "live_candle_summary_2026-12-05.csv")
D = pd.read_pickle(REP / "_live_candle_trades.pkl")
TR, DAYS, SKIPPED = D["trades"], D["days"], D["skipped"]
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6b6b6b"
MODES = ("intraday", "delivery")
BASE = {m: S[(S["mode"] == m) & (S.variant == "BASELINE")].iloc[0] for m in MODES}


def g(name, mode, col):
    r = S[(S["mode"] == mode) & (S.variant == name)]
    return r.iloc[0][col] if len(r) else np.nan


def rs(x, d=0):
    return "n/a" if pd.isna(x) else f"{x:+,.{d}f}"


# ------------------------------------------------------------------ docx helpers
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
for lvl, sz in ((1, 16), (2, 13), (3, 11)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold = "Calibri", Pt(sz), True
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.9)
sec.top_margin = sec.bottom_margin = Inches(0.9)


def P(text, bold=False, italic=False, size=None, after=6, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    if align:
        p.alignment = align
    return p


def B(items, style="List Bullet"):
    for t in items:
        p = doc.add_paragraph(style=style)
        if isinstance(t, tuple):
            r = p.add_run(t[0])
            r.bold = True
            p.add_run(t[1])
        else:
            p.add_run(t)
        p.paragraph_format.space_after = Pt(2)


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def T(df, widths=None, size=8.5, hl_rows=None, note=None):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c))
        r.bold, r.font.size = True, Pt(size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, "1F3A5F")
    for ri, row in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            para = cells[i].paragraphs[0]
            run = para.add_run("" if (isinstance(v, float) and np.isnan(v)) else str(v))
            run.font.size = Pt(size)
            if i > 0:
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if hl_rows and ri in hl_rows:
                run.bold = True
                shade(cells[i], "E8EEF6")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    if note:
        P(note, italic=True, size=8.5, after=8)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def fig(path, width=6.4, caption=None):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        P(caption, italic=True, size=8.5, after=8, align=WD_ALIGN_PARAGRAPH.CENTER)


def landscape():
    s = doc.add_section()
    s.orientation = WD_ORIENT.LANDSCAPE
    s.page_width, s.page_height = s.page_height, s.page_width
    s.left_margin = s.right_margin = Inches(0.6)
    return s


def portrait():
    s = doc.add_section()
    s.orientation = WD_ORIENT.PORTRAIT
    s.page_width, s.page_height = s.page_height, s.page_width
    s.left_margin = s.right_margin = Inches(0.9)
    return s


# ------------------------------------------------------------------ numbers
bi, bd = BASE["intraday"], BASE["delivery"]
fam_re = r"^(S1 tick-nextopen|S1 tick|S1 1m-close|S2A|S2B|S2C rolling|S2C shifted)"
G = S[~S.variant.str.startswith(("BASELINE", "ORACLE"))].copy()
G["family"] = G.variant.str.extract(fam_re + r"")[0]
G["k"] = G.variant.str.extract(r" k([\d.]+)")[0].astype(float)
G["order"] = G.variant.str.extract(r"\[(\w+)\]")[0].fillna("auto")
G["edge"] = G.apply(lambda r: r["net_Rs/trade"] - BASE[r["mode"]]["net_Rs/trade"], axis=1)
CAUSAL = G[(G["order"] == "auto") & (~G.variant.str.startswith("S1 tick ") | G.variant.str.contains("nextopen"))]    # everything except the pseudo-tick-price fills


def cnt(df, cond):
    return int(cond(df).sum())


# ------------------------------------------------------------------ figures
def fig1():
    fig_, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
    X = G[(G["mode"] == "intraday") & (G.variant.str.match(r"S2A 5m-close k[\d.]+ n1$"))].sort_values("k")
    Y = G[(G["mode"] == "intraday") & (G.variant.str.match(r"S1 1m-close k[\d.]+ n1$"))].sort_values("k")
    for d_, c, lab in ((X, BLUE, "S2A 5m checkpoints"), (Y, ORANGE, "S1 1-min checkpoints")):
        ax[0].plot(d_.k, d_["false_rate_%"], "-o", color=c, ms=4, label=lab)
        ax[1].plot(d_.k, d_["recall_%"], "-o", color=c, ms=4, label=lab)
        ax[2].plot(d_.k, d_["net_Rs/trade"], "-o", color=c, ms=4, label=lab)
    ax[2].axhline(bi["net_Rs/trade"], color=GREY, ls="--", lw=1)
    ax[2].text(0.0, bi["net_Rs/trade"] + 2, "baseline", color=GREY, fontsize=8)
    for a, t in zip(ax, ("False-fire rate (% of trades)", "Share of baseline crosses still traded (%)", "Net Rs per trade (intraday)")):
        a.set_title(t, fontsize=9)
        a.set_xlabel("tolerance k (x ATR)", fontsize=8)
        a.tick_params(labelsize=8)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(FIG / "fig1_tolerance_tradeoff.png", dpi=170)
    plt.close()


def fig2():
    fig_, ax = plt.subplots(figsize=(7.5, 3.4))
    labs = ["Baseline\n(bar close)", "Hindsight\n+10 min\n(5 min early)", "Hindsight\n+5 min\n(10 min early)", "Hindsight\nbar open\n(15 min early)", "Hindsight\nbar low"]
    names = ["BASELINE", "ORACLE +10m (-5m)", "ORACLE +5m (-10m)", "ORACLE bar open (-15m)", "ORACLE bar low"]
    x = np.arange(len(names))
    for j, (m, c) in enumerate(zip(MODES, (BLUE, ORANGE))):
        v = [g(n, m, "net_Rs/trade") for n in names]
        bars = ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=c, label=m)
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + (14 if val >= 0 else -34), f"{val:+.0f}", ha="center", fontsize=7.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, labs, fontsize=8)
    ax.set_ylabel("Net Rs per trade", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "fig2_oracle.png", dpi=170)
    plt.close()


def fig3():
    fig_, ax = plt.subplots(figsize=(7.2, 3.8))
    X = CAUSAL[CAUSAL["mode"] == "intraday"]
    cols = {"S1 tick-nextopen": ORANGE, "S1 1m-close": ORANGE, "S2A": BLUE, "S2B": GREEN, "S2C rolling": GREEN, "S2C shifted": GREEN}
    for f, c in cols.items():
        d_ = X[X.family == f]
        ax.scatter(d_.n, d_.total_net_Rs / 1000, s=14, color=c, alpha=0.75, label=None)
    xs = np.array([X.n.min() - 50, bi["n"] + 50])
    ax.plot(xs, xs * bi["net_Rs/trade"] / 1000, color=GREY, ls="--", lw=1)
    ax.scatter([bi["n"]], [bi["total_net_Rs"] / 1000], s=60, color="black", zorder=5)
    ax.annotate("baseline", (bi["n"], bi["total_net_Rs"] / 1000), (bi["n"] + 60, bi["total_net_Rs"] / 1000 + 22), fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.text(1330, -335, "dashed line: baseline per-trade result\n(-Rs 147) on any number of trades", color=GREY, fontsize=8)
    for lab, c in (("S1 live candle", ORANGE), ("S2A 5m checkpoints", BLUE), ("S2B / S2C 5m-built 15m", GREEN)):
        ax.scatter([], [], color=c, s=14, label=lab)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_xlabel("number of trades", fontsize=9)
    ax.set_ylabel("total net Rs (thousand)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "fig3_thinning.png", dpi=170)
    plt.close()


fig1(), fig2(), fig3()

# ------------------------------------------------------------------ document
t = doc.add_paragraph()
r = t.add_run("Live-candle tolerance and 5-minute-simulated 15-minute entries")
r.bold, r.font.size = True, Pt(21)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
P("Backtest on every NIFTY 50 stock, 2 Oct - 27 Nov 2026 (38 sessions)  |  prepared 5 Dec 2026  |  research only: nothing here is implemented in the live systems", italic=True, size=9.5, after=10)

doc.add_heading("1. Bottom line", 1)
bk_k = "S2A 5m-close k0.0 n1"
B([
    ("Starting point. ", f"The Baseline's 15m MACD bar-close entry made {int(bi.n):,} trades across the 50 stocks: gross {bi['gross_%/trade']:+.3f}% per trade, net {rs(bi['net_Rs/trade'])} Rs per trade "
                         f"({rs(bi['total_net_Rs'])} Rs total) with intraday costs, and {rs(bd['net_Rs/trade'])} Rs per trade ({rs(bd['total_net_Rs'])} Rs) if positions are carried (delivery costs)."),
    ("Entering on the forming candle or at the 5-minute marks does fire earlier, but it does not turn the system profitable. ",
     f"The fastest variants (no tolerance) enter a median {g('S2A 5m-close k0.0 n1','intraday','min_earlier_median'):.0f} min before the bar closes, "
     f"yet {g(bk_k,'intraday','false_rate_%'):.0f}% of their trades are false fires (the 15m bar then closes without the cross) and each loses about Rs {abs(g(bk_k,'intraday','false_net_Rs/trade')):,.0f}. "
     f"Net result vs baseline: {rs(g(bk_k,'intraday','d_total_vs_base_Rs'))} Rs (day-clustered t = {g(bk_k,'intraday','d_t(day)'):.2f})."),
    ("A tolerance removes the false fires but pushes the entry later. ",
     "With k = 0.03-0.1 x ATR the false-fire rate falls to 1-7%, but the price at entry is no longer better than the baseline's (it is 0.01-0.15% worse), and 10-45% of the baseline crosses never reach the tolerance."),
    ("The apparent total-P&L improvements of the high-tolerance variants are mostly trade-less artifacts. ",
     f"Their per-trade net stays near the baseline's {rs(bi['net_Rs/trade'])} Rs (best causal cell {rs(CAUSAL[CAUSAL['mode']=='intraday'].sort_values('net_Rs/trade').iloc[-1]['net_Rs/trade'])} Rs); fewer trades of the same quality simply lose less in total (Figure 3)."),
    ("Ceiling. ", f"A hindsight entry 5 minutes before the bar close (knowing the cross will happen) would add {rs(g('ORACLE +10m (-5m)','intraday','matched_d_net_Rs'))} Rs per trade, 10 minutes early {rs(g('ORACLE +5m (-10m)','intraday','matched_d_net_Rs'))} Rs, "
                  f"the bar open {rs(g('ORACLE bar open (-15m)','intraday','matched_d_net_Rs'))} Rs. A live predictor only captures a fraction of that and pays the false-fire loss, which is why nothing nets out positive."),
    ("Tick-level warning. ", "Minute bars cannot show the order of prices inside a minute. Filling at an assumed intra-minute high or low swings the result from about -Rs 160 to +Rs 75 per trade depending on the assumption, "
                             "so those fills are reported only as bounds; the credible tick-level numbers use the next real 1-minute open as the fill (section 5)."),
    ("Recommendation. ", "Do not implement either idea on this evidence. If the tolerance idea is to be judged properly it needs real tick data; the live recorder (macd_tolerance_data) already exists and 2 sessions are saved - recording more is the cheap next step."),
])

doc.add_heading("2. What was tested", 1)
P("Every variant keeps the Baseline's own exit (sell at the first closed 15m bar whose MACD is below its signal line, or square-off at the last real minute in intraday mode), so only the entry changes and the numbers are directly comparable.")
rows = [
    ["Baseline", "BUY when a closed 15m bar has MACD above signal and the previous bar did not (no new buys from the bar closing 15:00). Filled at the next 1-minute open."],
    ["S1  Live candle + tolerance", "The forming 15m candle's MACD-signal gap (EMA state of the last closed bar + the live price) must exceed max(0.02, k x ATR14) for 'hold' seconds, then BUY. k = 0 to 0.15, hold 30-300 s. Minute data has no ticks, so each minute is turned into 4 pseudo-ticks (open, first extreme, second extreme, close). Variants: tick-level, and 1-minute-close checkpoints with n consecutive confirmations."],
    ["S2A  5m checkpoints", "The forming 15m candle is evaluated only at the 5-minute closes (minute 5, 10 and 15 of the bar) with the same tolerance; n = 1 or 2 consecutive confirmations. Filled at the next 1-minute open."],
    ["S2B  Scaled 5m MACD", "MACD(36,78,27) on 5m bars - the 15m EMAs rescaled x3 - checked at every 5m close."],
    ["S2C  Rolling 15m candles", "A fresh 15m candle (the last three 5m bars) at every 5m close, i.e. 15m series shifted by 5 and 10 minutes, plus the normal one; any of them crossing triggers the buy."],
    ["Hindsight (oracle) rows", "NOT tradeable: buy at the open of minute 0, 5 or 10 of the cross bar (or its low) for every baseline cross. They give the maximum any earlier-entry method could gain."],
]
T(pd.DataFrame(rows, columns=["Strategy", "Rule"]), widths=[1.7, 5.0], size=8.5)
P("Tolerance scale: at the close of a fresh cross the MACD-signal gap is a median 0.03 x ATR (75th percentile 0.06, 90th 0.10), so k = 0.03 means 'wait until the cross is as strong as a typical confirmed one'. Nothing in the grid was tuned on the results; the eight headline variants were fixed before the first run.", size=9.5)

doc.add_heading("3. Data, costs and checks", 1)
B([
    f"Stocks: all 50 NIFTY 50 constituents. Window 1 Oct - 27 Nov 2026 = {len(DAYS)} full sessions; the Sunday Diwali special session (8 Nov, 55 minutes) was left out for every stock. EMAs were warmed up on 1-minute bars from April 2026.",
    "Data: 1-minute bars from research_data/angel_1m (to 17 Nov) stitched with native_pred_exit_month (5 Oct - 27 Nov); the 10,855 overlapping minutes per stock were compared and are identical. 5m and 15m bars are built from the 1-minute bars, so every timeframe is consistent.",
    "Size and costs: Rs 1.5 lakh per trade; the project's own cost model (intraday rates, or LONG_TERM/delivery rates for carried positions) plus 0.03% slippage on each fill. Intraday: whatever is open is sold at the last real minute (15:14 close). Delivery: positions are carried and sold on the next MACD-below-signal bar (a signal on the last bar is filled at the next morning's open); positions still open on 27 Nov are marked at the last close.",
    "Fills: bar-close and checkpoint decisions fill at the next 1-minute open (what the live Baseline does). Tick-level decisions fill at the pseudo-tick price only in the 'bound' rows (section 5).",
    "Checks run before the full backtest: (1) the 15m MACD gaps equal an independent pandas recomputation (maximum difference 0.0, 4 stocks); (2) the engine's baseline entries are identical to a plain loop on 4 stocks (28, 30, 31 and 31 entries, 0 differences); (3) 800 random forming-candle gaps recomputed from data truncated at that minute: 0 mismatches, i.e. no future data is used.",
    "Statistics: per-trade means; day-clustered t of the daily net difference to the baseline; per-trade 'edge z' = difference of means / standard error. 38 sessions and about 1,500 trades is a small sample.",
])
P("How trades are classified (paired with the baseline cross they belong to):", bold=True, after=2)
B([("early: ", "entered inside the cross bar, before its close, and the bar did close with the cross."),
   ("late: ", "entered after the baseline would have (tolerance or confirmation needed more time)."),
   ("false fire: ", "entered, but the 15m bar closed without the cross; the Baseline exit then sells immediately at that close."),
   ("missed: ", "a baseline cross the variant never traded.")])

doc.add_heading("4. Baseline results", 1)
rows = []
for m in MODES:
    b = BASE[m]
    rows.append([m, int(b.n), f"{b['gross_%/trade']:+.3f}%", rs(b["net_Rs/trade"]), rs(b["total_net_Rs"]), f"{b['win_%']:.0f}%", rs(b["net/trade_oct"]), rs(b["net/trade_nov"])])
T(pd.DataFrame(rows, columns=["Mode", "Trades", "Gross / trade", "Net Rs / trade", "Total net Rs", "Win rate", "Net/trade Oct", "Net/trade Nov"]), widths=[0.9, 0.7, 0.9, 0.9, 1.0, 0.7, 0.9, 0.9])
P(f"The baseline is slightly positive before costs (+0.03% intraday) and clearly negative after them, in both months. Cost per trade is about Rs 100 intraday plus Rs 90 slippage, or Rs 405 plus slippage for delivery. This is the same picture as the earlier 3-year tests.")

doc.add_heading("5. Strategy 1 - live candle with tolerance", 1)
doc.add_heading("5.1 One-minute and 5-minute checkpoints (no price-path assumption)", 2)
P("These variants only use prices that really existed at the decision time (the close of a completed minute), so they are the most trustworthy rows. Net Rs per trade, intraday; baseline = " + rs(bi["net_Rs/trade"]) + ".")
ks = sorted(G.k.unique())
rows = []
for fam, pat in (("S1 1-min close, n=1", r"S1 1m-close k{k} n1$"), ("S1 1-min close, n=2", r"S1 1m-close k{k} n2$"), ("S1 1-min close, n=3", r"S1 1m-close k{k} n3$"),
                 ("S2A 5m close, n=1", r"S2A 5m-close k{k} n1$"), ("S2A 5m close, n=2", r"S2A 5m-close k{k} n2$")):
    row = [fam]
    for k in ks:
        name = pat.replace(r"$", "").replace("k{k}", f"k{k}").replace("\\", "")
        row.append(rs(g(name, "intraday", "net_Rs/trade")))
    rows.append(row)
T(pd.DataFrame(rows, columns=["Variant \\ k (x ATR)"] + [f"{k:g}" for k in ks]), widths=[1.6] + [0.62] * len(ks), size=8)
rows = []
for fam, pat in (("S1 1-min close, n=1", "S1 1m-close k{k} n1"), ("S2A 5m close, n=1", "S2A 5m-close k{k} n1")):
    row = [fam + " - false fires %"]
    for k in ks:
        row.append(f"{g(pat.format(k=k), 'intraday', 'false_rate_%'):.1f}")
    rows.append(row)
    row = [fam + " - baseline crosses kept %"]
    for k in ks:
        row.append(f"{g(pat.format(k=k), 'intraday', 'recall_%'):.0f}")
    rows.append(row)
T(pd.DataFrame(rows, columns=["Intraday"] + [f"k={k:g}" for k in ks]), widths=[2.0] + [0.55] * len(ks), size=8)
fig(FIG / "fig1_tolerance_tradeoff.png", 6.6, "Figure 1 - What a tolerance buys: false fires fall quickly, but so does the share of baseline crosses that are traded, and the per-trade result stays near the baseline.")

doc.add_heading("5.2 Pseudo-tick decisions (hold time)", 2)
P("Here the decision is taken on the pseudo-tick path inside each minute and held for 'hold' seconds, as the live tick mode would. Because minute bars do not say whether the high or the low came first, three path orders were run. Filling at the pseudo-tick price makes the answer depend on that assumption:")
rows = []
for o in ("low_first", "auto", "high_first"):
    row = [{"low_first": "low, then high, inside every minute", "auto": "rising minute: low first; falling minute: high first (default)", "high_first": "high, then low, inside every minute"}[o]]
    for k in (0.0, 0.03, 0.1):
        nm = f"S1 tick k{k} h30" + ("" if o == "auto" else f" [{o}]")
        row.append(rs(g(nm, "intraday", "net_Rs/trade")))
    rows.append(row)
T(pd.DataFrame(rows, columns=["Intra-minute path assumed", "k=0, hold 30s", "k=0.03, hold 30s", "k=0.1, hold 30s"]), widths=[3.2, 1.1, 1.2, 1.1], size=8.5,
  note="Net Rs per trade, intraday. The 230-Rs swing comes only from the assumed order of prices inside the minute, not from the strategy. These fills are therefore not evidence for or against the idea.")
P("The causal version lets the pseudo-tick decide but fills at the next real 1-minute open (a latency of up to 60 seconds, still faster than waiting for the bar close):")
rows = []
for h in (30, 60, 120):
    row = [f"hold {h}s"]
    for k in ks:
        row.append(rs(g(f"S1 tick-nextopen k{k} h{h}", "intraday", "net_Rs/trade")))
    rows.append(row)
T(pd.DataFrame(rows, columns=["Net Rs/trade, intraday"] + [f"k={k:g}" for k in ks]), widths=[1.3] + [0.62] * len(ks), size=8)
rows = []
for k in (0.0, 0.03, 0.1):
    for h in (60,):
        nm = f"S1 tick-nextopen k{k} h{h}"
        rows.append([f"k={k:g}, hold {h}s", int(g(nm, "intraday", "n")), f"{g(nm,'intraday','false_rate_%'):.1f}%", f"{g(nm,'intraday','recall_%'):.0f}%", f"{g(nm,'intraday','min_earlier_median'):.1f}",
                     f"{g(nm,'intraday','entry_gain_%'):+.3f}%", rs(g(nm, "intraday", "net_Rs/trade")), rs(g(nm, "intraday", "d_total_vs_base_Rs")), f"{g(nm,'intraday','d_t(day)'):.2f}"])
T(pd.DataFrame(rows, columns=["Variant", "Trades", "False fires", "Crosses kept", "Median min earlier", "Entry price gain", "Net Rs/trade", "Total vs base Rs", "t (day)"]), widths=[1.4, 0.6, 0.7, 0.8, 0.8, 0.8, 0.8, 0.9, 0.5], size=8)

doc.add_heading("6. Strategy 2 - 5-minute data simulating the 15-minute candle", 1)
rows = []
for nm in ["S2A 5m-close k0.0 n1", "S2A 5m-close k0.0 n2", "S2A 5m-close k0.03 n1", "S2A 5m-close k0.03 n2", "S2A 5m-close k0.075 n2", "S2B scaled-5m k0.0", "S2B scaled-5m k0.03", "S2B scaled-5m k0.1",
           "S2C rolling-15m k0.0", "S2C rolling-15m k0.03", "S2C rolling-15m k0.1"]:
    rows.append([nm, int(g(nm, "intraday", "n")), f"{g(nm,'intraday','false_rate_%'):.1f}%", f"{g(nm,'intraday','recall_%'):.0f}%", f"{g(nm,'intraday','min_earlier_median'):.0f}", f"{g(nm,'intraday','entry_gain_%'):+.3f}%",
                 rs(g(nm, "intraday", "net_Rs/trade")), rs(g(nm, "intraday", "total_net_Rs")), f"{g(nm,'intraday','edge_z'):+.1f}", rs(g(nm, "delivery", "net_Rs/trade"))])
T(pd.DataFrame(rows, columns=["Variant", "Trades", "False fires", "Crosses kept", "Median min earlier", "Entry gain", "Net Rs/trade", "Total net Rs", "Edge z", "Net Rs/trade (delivery)"]),
  widths=[1.5, 0.5, 0.6, 0.6, 0.65, 0.6, 0.65, 0.8, 0.45, 0.8], size=8, hl_rows={0},
  note=f"Baseline: {int(bi.n)} trades, {rs(bi['net_Rs/trade'])} Rs per trade, {rs(bi['total_net_Rs'])} Rs total (intraday); {rs(bd['net_Rs/trade'])} Rs per trade (delivery). 'Median min earlier' is for trades that matched a baseline cross; negative = later than the baseline.")
B([
    ("S2A (forming 15m candle at the 5-minute marks): ", "the cheapest way to be early. Without tolerance 15% of trades are false fires; with k=0.03 and two confirmations the false-fire rate is about 2% but the entry is on average 0.05% worse than the baseline's."),
    ("S2B (rescaled 5m MACD): ", "its crosses arrive within about 15 minutes of the 15m crosses but not systematically earlier (median lead near zero or negative), with a lower per-trade result than S2A."),
    ("S2C (rolling 15m candles): ", "about the same as S2A without tolerance (about 15% false fires, a few more trades); with tolerance it behaves like S2A."),
])

doc.add_heading("7. Anatomy of an early entry", 1)
P("The table separates the three things an earlier entry does. 'Matched gain' is the net difference per trade on the same baseline crosses (price and timing only); false fires and missed crosses are where the damage or the selection effect happens.")
rows = []
for nm in ["S2A 5m-close k0.0 n1", "S2A 5m-close k0.03 n1", "S2A 5m-close k0.075 n2", "S1 1m-close k0.03 n2", "S1 tick-nextopen k0.0 h60", "S1 tick-nextopen k0.03 h60", "S2B scaled-5m k0.03", "S2C rolling-15m k0.03"]:
    rows.append([nm, int(g(nm, "intraday", "matched_n")), rs(g(nm, "intraday", "matched_d_net_Rs")), int(g(nm, "intraday", "false_n")), rs(g(nm, "intraday", "false_net_Rs/trade")),
                 int(g(nm, "intraday", "missed_n")), rs(g(nm, "intraday", "missed_base_net_Rs")), rs(g(nm, "intraday", "d_total_vs_base_Rs"))])
T(pd.DataFrame(rows, columns=["Variant (intraday)", "Matched trades", "Matched gain Rs/trade", "False fires", "Loss per false fire Rs", "Crosses missed", "Baseline result of missed Rs", "Total vs baseline Rs"]),
  widths=[1.7, 0.7, 0.8, 0.6, 0.8, 0.7, 0.9, 0.9], size=8)
P("Two effects stand out. Fast variants gain Rs 25-100 per matched trade but lose Rs 500-1,000 on every false fire, which happens 5-15% of the time, so the gain is cancelled. Slow (tolerant) variants skip the weakest crosses, which lost about Rs 500 each in the baseline - that is the only reason their total improves; their matched trades are Rs 50-300 worse because they enter higher. Whether 'cross strength' is a real filter cannot be settled from 38 sessions (section 9).")

doc.add_heading("8. How much could earlier entries be worth? (hindsight ceiling)", 1)
fig(FIG / "fig2_oracle.png", 5.9, "Figure 2 - Net Rs per trade if every baseline cross were bought earlier with perfect knowledge. Not tradeable.")
rows = []
for nm in ["BASELINE", "ORACLE +10m (-5m)", "ORACLE +5m (-10m)", "ORACLE bar open (-15m)", "ORACLE bar low"]:
    rows.append([nm, f"{g(nm,'intraday','entry_gain_%'):+.3f}%", rs(g(nm, "intraday", "net_Rs/trade")), rs(g(nm, "delivery", "net_Rs/trade"))])
T(pd.DataFrame(rows, columns=["Entry (hindsight)", "Price gain vs baseline fill", "Net Rs/trade intraday", "Net Rs/trade delivery"]), widths=[2.2, 1.5, 1.4, 1.4], size=8.5)
P("Even knowing a cross is coming, entering 5 minutes early is worth about Rs 120 per trade, roughly the round-trip cost. A real predictor is wrong 5-15% of the time at the fast settings, so its realised gain is far below this ceiling. The ceiling does show where the opportunity lies: the move happens inside the signal bar, so the entry timing is a large lever only if the cross can be forecast reliably - 15 minutes early is worth about Rs 490 per trade.")

doc.add_heading("9. The whole grid", 1)
Xi = CAUSAL[CAUSAL["mode"] == "intraday"]
Xd = CAUSAL[CAUSAL["mode"] == "delivery"]
P(f"{len(Xi)} causal variants were run per mode (pseudo-tick bound rows excluded). Intraday: {cnt(Xi, lambda d: d['net_Rs/trade'] > 0)} have a positive net per trade; "
  f"{cnt(Xi, lambda d: d.edge > 0)} beat the baseline's per-trade net; {cnt(Xi, lambda d: d.edge_z > 2)} do so by more than 2 standard errors; best edge z = {Xi.edge_z.max():.1f}. "
  f"Delivery: {cnt(Xd, lambda d: d['net_Rs/trade'] > 0)} positive, {cnt(Xd, lambda d: d.edge_z > 2)} beat the baseline by more than 2 standard errors. With this many correlated cells, a few results above 2 standard errors would be expected by chance; here there are none.")
top = Xi.sort_values("edge_z", ascending=False).head(6)
T(pd.DataFrame([[r.variant, int(r.n), rs(r["net_Rs/trade"]), rs(r.edge), f"{r.edge_z:.1f}", rs(r["net/trade_oct"]), rs(r["net/trade_nov"])] for _, r in top.iterrows()],
               columns=["Best six by edge z (intraday)", "Trades", "Net Rs/trade", "Edge vs baseline", "z", "Oct", "Nov"]), widths=[2.2, 0.6, 0.9, 0.9, 0.5, 0.7, 0.7], size=8,
  note=f"Baseline: {rs(bi['net_Rs/trade'])} (Oct {rs(bi['net/trade_oct'])}, Nov {rs(bi['net/trade_nov'])}). A positive edge here means 'less negative', not profitable.")
fig(FIG / "fig3_thinning.png", 5.6, "Figure 3 - Each dot is one causal variant. They scatter around the dashed line, i.e. roughly the baseline's per-trade loss on more or fewer trades; variants with fewer trades simply lose less in total.")

# per stock tables (landscape)
landscape()
doc.add_heading("10. Every stock", 1)
pk = [("S1 tick-nextopen k0.03 h60", "S1 live k0.03 h60"), ("S2A 5m-close k0.0 n1", "S2A 5m k0 n1"), ("S2A 5m-close k0.03 n1", "S2A 5m k0.03 n1")]
tabs = {}
for m in MODES:
    base = TR[(m, "BASELINE")].groupby("sym").agg(n=("net", "size"), net=("net", "sum"))
    out = pd.DataFrame(index=sorted(base.index))
    out["Base n"], out["Base net"] = base["n"], base["net"].round()
    for nm, lab in pk:
        v = TR[(m, nm)].groupby("sym").agg(n=("net", "size"), net=("net", "sum"))
        out[f"{lab} n"] = v["n"]
        out[f"{lab} net"] = v["net"].round()
        out[f"{lab} vs base"] = (v["net"] - base["net"]).round()
    tabs[m] = out.fillna(0)
for m in MODES:
    P(f"{m.capitalize()} mode - total net Rs per stock (Rs 1.5 lakh per trade, costs and slippage included). 'vs base' = variant minus baseline for that stock.", bold=True, after=3)
    d = tabs[m].reset_index().rename(columns={"index": "Stock"})
    d = d.astype({c: int for c in d.columns if c != "Stock"})
    tot = pd.DataFrame([["TOTAL"] + [int(d[c].sum()) for c in d.columns if c != "Stock"]], columns=d.columns)
    d = pd.concat([d, tot], ignore_index=True)
    for c in d.columns:
        if c != "Stock":
            d[c] = d[c].map(lambda x: f"{x:,}")
    T(d, widths=[1.05] + [0.72] * (len(d.columns) - 1), size=7, hl_rows={len(d) - 1})
    if m == "intraday":
        for k in (0,):
            pass
better = (tabs["intraday"][[f"{lab} vs base" for _, lab in pk]] > 0).sum()
P("Stocks where the variant beat the baseline (intraday, of 50): " + "; ".join(f"{lab}: {int(better[f'{lab} vs base'])}" for _, lab in pk) + ". Differences per stock are small relative to their noise (about 30 trades per stock) and should not be used to select stocks.", size=9.5)
portrait()

doc.add_heading("11. Conclusions and next steps", 1)
B([
    ("Neither idea improves the Baseline on this data. ", "Live-candle and 5m-simulated entries trade the same trade-off: earlier fills mean more false fires; tolerance removes the false fires but delays the entry and skips weak crosses. The best causal variant reaches -Rs 114 per trade intraday against the baseline's -Rs 147, and none is profitable."),
    ("The entry-timing lever is real but needs a reliable forecast. ", "A hindsight entry 10-15 minutes early would turn the baseline positive (+Rs 95 to +Rs 340 per trade intraday); the live-candle methods tested here recover little of it."),
    ("One result worth following, not trusting: ", "strong-cross filtering (tolerance 0.05-0.1 x ATR) lifts per-trade net by roughly Rs 25-30 with the skipped crosses being the weakest. That is below 2 standard errors on 38 sessions and may be chance."),
    ("Not tested here: ", "tick-exact behaviour (needs real ticks), live-candle exits (only the entry was changed), shorts, and any time-of-day filter."),
    ("Suggested next steps: ", "(1) keep the existing tick recorder on for 2-4 weeks and re-run the tolerance tests on real ticks; (2) test a live-candle EXIT (sell as the forming candle loses its signal) with the same engine; (3) test strong-cross confirmation as a filter on a longer history using 5m bars (3 years exist)."),
])
doc.add_heading("Appendix A - Files", 1)
B(["scripts/research_live_candle.py - the backtest (research only; imports backend.research.live_macd_replay, writes nothing to the live system).",
   "scripts/make_live_candle_report.py - builds this document and the workbook.",
   "reports/live_candle_summary_2026-12-05.csv - every variant x mode: trades, gross, net, false-fire rate, recall, minutes earlier, entry gain, month split, t-stats.",
   "reports/Live_Candle_Backtest_Tables_2026-12-05.xlsx - summary, per-stock tables, headline trade lists.",
   "reproduce: python scripts/research_live_candle.py (about 6 minutes), then python scripts/make_live_candle_report.py."])
doc.add_heading("Appendix B - Earlier reports moved into this folder", 1)
moved = sorted(p.name for p in (REP / "earlier_research").iterdir())
P(f"{len(moved)} earlier research outputs (all Excel files except trade_log.xlsx, plus the research CSV/markdown reports) now live in reports/earlier_research/. trade_log.xlsx stays in logs_excel because the live trade-log exporter writes it there, and five research CSV/JSON files stay because research scripts read them (research_registry.jsonl, research_meta_wf.csv, research_swing_r1.csv, research_swing_r2.csv, research_sys3_exact_rulepicks.csv). Cache (.pkl) and log files were not moved.", size=9.5)
P("; ".join(moved), size=7.5)
doc.add_heading("Appendix C - Limitations", 1)
B(["38 sessions, one market regime (Oct-Nov 2026): every conclusion is provisional.",
   "1-minute bars hide the order of prices inside a minute; pseudo-tick results need real ticks to confirm.",
   "Slippage is a flat 0.03% per fill; a fast entry in a moving market may slip more, a limit order less.",
   "Delivery mode includes overnight gaps and marks 13-17 positions still open on 27 Nov at the last close.",
   f"The grid is exploratory (about {len(S) // 2} variants per mode); the eight headline variants were fixed before the first run."])

out = REP / "Live_Candle_and_5m_Entry_Backtest_2026-12-05.docx"
doc.save(out)
print("saved", out)

# Excel workbook
with pd.ExcelWriter(REP / "Live_Candle_Backtest_Tables_2026-12-05.xlsx") as xw:
    S.to_excel(xw, sheet_name="Summary_all_variants", index=False)
    for m in MODES:
        tabs[m].reset_index().rename(columns={"index": "Stock"}).to_excel(xw, sheet_name=f"PerStock_{m}", index=False)
    for (m, nm), df in TR.items():
        if nm in ("BASELINE",) or nm in [p for p, _ in pk]:
            d = df.copy()
            for c in ("eday", "xday"):
                d[c] = d[c].astype(str)
            d.to_excel(xw, sheet_name=f"{m[:3]}_{nm}"[:31].replace(" ", "_").replace(".", "").replace("-", "_"), index=False)
print("workbook saved")
