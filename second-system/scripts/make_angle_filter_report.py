"""Build reports/Angle_and_ATR_Entry_Filter_Backtest_2026-12-05.docx (+ an Excel workbook of the tables) from research_angle_filter.py / research_angle_band.py output."""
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(exist_ok=True)
SP = pd.read_csv(REP / "angle_filter_summary_2026-12-05.csv")
SV = pd.read_csv(REP / "val_angle_filter_summary_2026-12-05.csv")
BAND = pd.read_csv(REP / "angle_band_check_2026-12-05.csv")
DP = pd.read_pickle(REP / "_angle_filter_trades.pkl")
DV = pd.read_pickle(REP / "val__angle_filter_trades.pkl")
QT = DP["qtab"]
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6b6b6b"
MODES = ("intraday", "delivery")
HEAD = ["GAP k0.05 skip", "ANG d1>=p50 skip", "ANG d1>=p75 skip", "GAP+ANG k0.03 d1>=p50 skip", "GAP+ANG k0.03 d1>=p50 wait", "ANG m2>=p50 skip", "EARLY5 k0.03 d1>=p50 n1"]
NICE = {"GAP k0.05 skip": "ATR gap only: gap > 0.05 ATR", "ANG d1>=p50 skip": "Angle only: crossing angle >= median (45 deg)",
        "ANG d1>=p75 skip": "Angle only: crossing angle >= p75 (57 deg)", "GAP+ANG k0.03 d1>=p50 skip": "Gap > 0.03 ATR AND angle >= 45 deg",
        "GAP+ANG k0.03 d1>=p50 wait": "Same, but wait for it inside the up-run", "ANG m2>=p50 skip": "MACD-line slope (2 bars) >= median",
        "EARLY5 k0.03 d1>=p50 n1": "Early (5m checkpoint): gap > 0.03 ATR, angle >= 45 deg"}


def rs(x, d=0):
    return "n/a" if pd.isna(x) else f"{x:+,.{d}f}"


def row(S, name, mode):
    r = S[(S["mode"] == mode) & (S.variant == name)]
    return r.iloc[0] if len(r) else None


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


def B(items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(t, tuple):
            p.add_run(t[0]).bold = True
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
    for ri, rw in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for i, v in enumerate(rw):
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
        for rw in t.rows:
            for i, w in enumerate(widths):
                rw.cells[i].width = Inches(w)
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


def section(orient):
    s = doc.add_section()
    s.orientation = orient
    s.page_width, s.page_height = s.page_height, s.page_width
    s.left_margin = s.right_margin = Inches(0.6 if orient == WD_ORIENT.LANDSCAPE else 0.9)


# ------------------------------------------------------------------ numbers
BFP, BFV = DP["base_feat"], DV["base_feat"]
sheets = {}


def base_row(mode):
    out = []
    for lab, S in (("Oct 1 - Nov 27 (requested 2 months)", SP), ("May 18 - Sep 30 (validation)", SV)):
        r = row(S, "BASELINE", mode)
        out.append((lab, r))
    r = BAND[(BAND["window"].str.startswith("Apr20")) & (BAND["mode"] == mode) & (BAND.variant == "BASELINE")].iloc[0]
    out.append(("Apr 20 - May 15 (untouched slice)", r))
    return out


def baseline_table(mode):
    rows = []
    for lab, r in base_row(mode):
        cost = r["gross_Rs/trade"] - r["net_Rs/trade"]
        rows.append([lab, int(r["n"]), f"{r['gross_%/trade']:+.3f}%", rs(r["gross_Rs/trade"]), f"{cost:,.0f}", rs(r["net_Rs/trade"]), f"{r['win_%']:.0f}%"])
    return pd.DataFrame(rows, columns=["Period", "Trades", "Gross %/trade", "Gross Rs/trade", "Cost Rs/trade", "Net Rs/trade", "Win rate"])


def quint(bf, f):
    q = pd.qcut(bf[f], 5, duplicates="drop", labels=False)
    g = bf.groupby(q).agg(n=("net", "size"), lo=(f, "min"), hi=(f, "max"), gross=("ret", lambda x: 100 * x.mean()), net=("net", "mean"), win=("net", lambda x: 100 * (x > 0).mean()))
    return g


def quint_table(f, mode):
    rows = []
    for lab, bf in (("Oct-Nov", BFP[mode]), ("May-Sep", BFV[mode])):
        g = quint(bf, f)
        for i, r in g.iterrows():
            rows.append([lab, f"Q{i + 1}", f"{r.lo:.3f} - {r.hi:.3f}", int(r.n), f"{r.gross:+.3f}%", rs(r.net), f"{r.win:.0f}%"])
    return pd.DataFrame(rows, columns=["Period", "Fifth", f"{f} range (ATR/bar)", "Trades", "Gross %", "Net Rs/trade", "Win"])


def spearman(bf, f):
    r, p = stats.spearmanr(bf[f], bf["ret"], nan_policy="omit")
    return r, p


def figure_quintiles():
    fig_, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
    for a, mode in zip(ax, MODES):
        x = np.arange(5)
        for j, (lab, bf, c) in enumerate((("Oct-Nov (requested)", BFP[mode], BLUE), ("May-Sep (validation)", BFV[mode], ORANGE))):
            g = quint(bf, "d1")
            a.bar(x + (j - 0.5) * 0.38, g["net"].to_numpy(), 0.36, color=c, label=lab)
            a.axhline(bf["net"].mean(), color=c, ls="--", lw=1)
        a.set_xticks(x)
        a.set_xticklabels(["Q1\nshallowest", "Q2", "Q3", "Q4", "Q5\nsteepest"], fontsize=8)
        a.set_title(f"Net Rs per trade by crossing-angle fifth ({mode})", fontsize=9)
        a.tick_params(labelsize=8)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(FIG / "fig1_angle_quintiles.png", dpi=170)
    plt.close()


def figure_gapbins():
    bins = [0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 1.0]
    labs = ["<.03", ".03-.05", ".05-.08", ".08-.10", ".10-.15", ".15-.20", ">.20"]
    fig_, ax = plt.subplots(figsize=(7.5, 3.3))
    x = np.arange(len(labs))
    for j, (lab, bf, c) in enumerate((("Oct-Nov", BFP["intraday"], BLUE), ("May-Sep", BFV["intraday"], ORANGE))):
        g = bf.groupby(pd.cut(bf["gapN"], bins), observed=False)["net"].mean().reindex(pd.cut(pd.Series([0.01, 0.04, 0.06, 0.09, 0.12, 0.17, 0.3]), bins)).to_numpy()
        ax.bar(x + (j - 0.5) * 0.38, g, 0.36, color=c, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_xlabel("gap at the cross bar close, in ATR (MACD minus signal, divided by ATR14)", fontsize=8)
    ax.set_title("Net Rs per trade by size of the gap at the cross (intraday)", fontsize=9)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "fig2_gap_bins.png", dpi=170)
    plt.close()


def joined(mode):
    p = SP[SP["mode"] == mode]
    v = SV[SV["mode"] == mode]
    j = p.merge(v, on="variant", suffixes=("_p", "_v"))
    bp = p[p.variant == "BASELINE"]["net_Rs/trade"].iloc[0]
    bv = v[v.variant == "BASELINE"]["net_Rs/trade"].iloc[0]
    j = j[j.variant != "BASELINE"].copy()
    j["dp"] = j["net_Rs/trade_p"] - bp
    j["dv"] = j["net_Rs/trade_v"] - bv
    return j


def figure_scatter():
    fig_, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, mode in zip(ax, MODES):
        j = joined(mode)
        j = j[(j.n_p >= 100) & (j.n_v >= 100)]
        a.scatter(j.dp, j.dv, s=12, color=BLUE, alpha=0.6)
        for nm in ["GAP k0.15 skip"]:
            r = j[j.variant == nm]
            if len(r):
                a.scatter(r.dp, r.dv, s=40, color=ORANGE, zorder=3)
                a.annotate("gap > 0.15 ATR", (r.dp.iloc[0], r.dv.iloc[0]), fontsize=7, xytext=(-70, 12), textcoords="offset points")
        a.axhline(0, color=GREY, lw=0.8)
        a.axvline(0, color=GREY, lw=0.8)
        rho = j[["dp", "dv"]].corr(method="spearman").iloc[0, 1]
        a.set_title(f"{mode}: every filter cell, Oct-Nov vs May-Sep (rank corr {rho:+.2f})", fontsize=9)
        a.set_xlabel("net Rs/trade gained vs baseline, Oct-Nov", fontsize=8)
        a.set_ylabel("same filter, May-Sep", fontsize=8)
        a.tick_params(labelsize=8)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / "fig3_cells_two_periods.png", dpi=170)
    plt.close()


figure_quintiles()
figure_gapbins()
figure_scatter()

# ------------------------------------------------------------------ headline numbers for the text
bi_p, bi_v = row(SP, "BASELINE", "intraday"), row(SV, "BASELINE", "intraday")
bd_p, bd_v = row(SP, "BASELINE", "delivery"), row(SV, "BASELINE", "delivery")
ji, jd = joined("intraday"), joined("delivery")
rho_i = ji[(ji.n_p >= 100) & (ji.n_v >= 100)][["dp", "dv"]].corr(method="spearman").iloc[0, 1]
rho_d = jd[(jd.n_p >= 100) & (jd.n_v >= 100)][["dp", "dv"]].corr(method="spearman").iloc[0, 1]
ncell = len(SP[(SP["mode"] == "intraday") & (SP.variant != "BASELINE")])
sig_p_i = int((SP[(SP["mode"] == "intraday")].thin_p < 0.05).sum())
sig_v_i = int((SV[(SV["mode"] == "intraday")].thin_p < 0.05).sum())
sig_p_d = int((SP[(SP["mode"] == "delivery")].thin_p < 0.05).sum())
sig_v_d = int((SV[(SV["mode"] == "delivery")].thin_p < 0.05).sum())
both_i = int(((ji.dp > 0) & (ji.dv > 0)).sum())
both_d = int(((jd.dp > 0) & (jd.dv > 0)).sum())
g15p, g15v = row(SP, "GAP k0.15 skip", "intraday"), row(SV, "GAP k0.15 skip", "intraday")
rho_d1 = [spearman(bf["intraday"], "d1")[0] for bf in (BFP, BFV)]
ov = BFP["intraday"][["d1", "gapN"]].corr(method="spearman").iloc[0, 1]
GROSS_NEEDED = (bi_p["gross_Rs/trade"] - bi_p["net_Rs/trade"]) / 150000 * 100

# ------------------------------------------------------------------ DOCUMENT
doc.add_heading("Cross angle and ATR gap as entry filters - 50-stock backtest", 0)
P("NIFTY 50, 15-minute MACD Baseline. Requested window: 1 Oct - 27 Nov 2026 (38 sessions). Extra validation: 18 May - 30 Sep (95 sessions) and an untouched slice 20 Apr - 15 May. Research only: nothing here was applied to the live fleet. Prepared 2026-12-05.", italic=True, size=9.5)

doc.add_heading("1. The answer", 1)
B([("Does a good angle make a trade not bad? No. ", f"Ranking the Baseline's own crosses by crossing angle does not rank their results. Net per trade by angle fifth is not a staircase in either period (Section 3), and the rank correlation between angle and trade return is {rho_d1[0]:+.3f} (Oct-Nov) and {rho_d1[1]:+.3f} (May-Sep): slightly negative, not positive."),
   ("A big gap relative to ATR does not help either. ", f"The gap-only cell that looked best in the requested window (gap above 0.15 ATR, {rs(g15p['net_Rs/trade'])} Rs/trade net, {int(g15p['n'])} trades) fell to {rs(g15v['net_Rs/trade'])} Rs/trade on the 95-session validation ({g15v['gross_%/trade']:+.3f}% gross, only Rs {g15v['net_Rs/trade'] - bi_v['net_Rs/trade']:.0f} above that period's Baseline, and no better than random thinning: thin_p {g15v['thin_p']:.2f}). The first-period result was a handful of big days."),
   ("Across all %d filter cells x 2 modes, none is stable. " % ncell, f"No cell beats random thinning (p < 0.05) in both periods, in either mode. The gain a cell shows in Oct-Nov is unrelated to its gain in May-Sep (rank correlation {rho_i:+.2f} intraday, {rho_d:+.2f} delivery). Only {both_i} of {len(ji)} cells ({100 * both_i / len(ji):.0f}%) beat the Baseline net in both periods intraday, no more than chance gives."),
   ("The Baseline is not profitable after costs in any period I can test. ", f"Gross is {bi_p['gross_%/trade']:+.3f}% per trade in Oct-Nov and {bi_v['gross_%/trade']:+.3f}% in May-Sep. The round trip costs about Rs {bi_p['gross_Rs/trade'] - bi_p['net_Rs/trade']:,.0f} per Rs 1.5 lakh trade ({GROSS_NEEDED:.2f}%), so a trade has to gain {GROSS_NEEDED:.2f}% gross just to break even. If you have a run where the Baseline made money intraday, it was either before costs or a different cost assumption; see the table in Section 2."),
   ("Recommendation: ", "do not add an angle or ATR-gap filter to the entry. The filters thin out the trades but the ones they keep are no better; the problem is the size of the gross move per trade against the cost, not which crosses are 'weak'.")])

doc.add_heading("2. What was tested", 1)
P("Rule held fixed: BUY when a closed 15m bar has MACD(12,26,9) above signal and the bar before did not; fill at the next real 1-minute open; no new buys from the bar closing 15:00; Rs 1.5 lakh per trade; costs = the project cost model + 0.03% slippage per fill. EXIT is the Baseline's and was NOT changed: first closed 15m bar with MACD below signal (intraday squares off at the last real minute; delivery carries positions). Every filter below only decides whether to take a cross, so the comparison is clean.")
P("Angle, measured on the closed bar and divided by that bar's ATR14 so it does not depend on the stock's price:", bold=True, after=2)
B([("d1 (crossing angle): ", "(gap now - gap one bar ago) / ATR. The gap is MACD minus signal, so this is how fast the MACD line is moving through the signal line (MACD slope minus signal slope). A shallow d1 is the 'parallel / coinciding curves' case."),
   ("d2: ", "the same over 2 bars, divided by 2 (less noisy)."),
   ("m1 / m2: ", "slope of the MACD line itself over 1 / 2 bars, per ATR. s1 = slope of the signal line (used in the 'both lines rising' rule)."),
   ("Degrees: ", f"shown as atan(slope / typical crossing slope), where the typical crossing slope is the median d1 of crosses before October ({QT.loc[QT.measure == 'd1', 'p50'].iloc[0]:.3f} ATR per bar). A typical cross is therefore 45 degrees; this is only a way to read the number."),
   ("ATR gap: ", "gap / ATR at the cross bar; the rule is gap > max(Rs 0.02, k x ATR).")])
q = QT.copy()
tab = pd.DataFrame({"Measure": q["measure"], "Crosses used": q["n_crosses"],
                    "p25": [f"{a:.3f} ({d:.0f} deg)" if m != "gapN" else f"{a:.3f}" for m, a, d in zip(q.measure, q.p25, q.p25_deg)],
                    "p50": [f"{a:.3f} ({d:.0f} deg)" if m != "gapN" else f"{a:.3f}" for m, a, d in zip(q.measure, q.p50, q.p50_deg)],
                    "p75": [f"{a:.3f} ({d:.0f} deg)" if m != "gapN" else f"{a:.3f}" for m, a, d in zip(q.measure, q.p75, q.p75_deg)],
                    "p90": [f"{a:.3f} ({d:.0f} deg)" if m != "gapN" else f"{a:.3f}" for m, a, d in zip(q.measure, q.p90, q.p90_deg)]})
P("Thresholds were taken from the distribution of every fresh cross before 1 October (April-September, all 50 stocks), never from profits:", after=2)
T(tab, widths=[0.9, 1.0, 1.2, 1.2, 1.2, 1.2], note="Slopes are ATR per 15m bar. gapN is the gap at the bar close in ATR.")
P("Two ways of using a filter:", bold=True, after=2)
B([("skip: ", "take the cross bar only if it passes; a failing cross is lost."),
   ("wait: ", "if the cross bar fails, take the first later bar of the same up-run (MACD still above signal, same day, before 15:00) that passes. This is the way to avoid 'losing' good crosses that were just a little shallow at first.")])
P("Controls: (a) random thinning - for every filter, the same number of Baseline trades drawn at random, 400 times; thin_p is the share of those draws that did at least as well as the filter (a small value means the filter picked better-than-random trades); (b) the grid was run unchanged on a second period with 2.5x as many sessions; (c) with %d cells, about 5%% will look 'significant' by luck, so I count how many do." % ncell)
P("The Baseline itself, gross versus net:", bold=True, after=2)
for m in MODES:
    P(m.capitalize(), italic=True, after=1)
    T(baseline_table(m), widths=[2.4, 0.7, 0.9, 0.9, 0.9, 0.9, 0.7])
P("Gross profit per trade is a small positive number in Oct-Nov and about zero in the longer period, while costs are about Rs 190 per intraday trade (0.13%) and about Rs 490 per delivery trade (0.33%). A filter therefore has to raise gross per trade by roughly 0.1% or more, not by a few hundredths of a percent.", italic=True, size=9.5)

doc.add_heading("3. Is a steeper angle better? The direct test", 1)
P("Take every Baseline cross, sort it by the angle it had at the bar close, split into five equal groups and look at how those trades turned out with the unchanged exit. If 'a good angle is not bad', net per trade should climb from the shallowest fifth (Q1) to the steepest (Q5).")
fig(FIG / "fig1_angle_quintiles.png", 6.6, "Figure 1 - Net Rs per trade of the Baseline's crosses, by crossing-angle fifth. Dashed lines = the Baseline average of that period.")
T(quint_table("d1", "intraday"), widths=[0.8, 0.6, 1.5, 0.7, 0.8, 0.9, 0.6], size=8, note="Intraday, crossing angle d1. Fifths are cut within each period.")
B([("No staircase. ", "Oct-Nov: the net result by fifth is %s; May-Sep: %s. The steepest fifth is not better than the shallowest in either period." % (
    " / ".join(rs(x) for x in quint(BFP['intraday'], 'd1')['net']), " / ".join(rs(x) for x in quint(BFV['intraday'], 'd1')['net']))),
   ("Delivery is the same story: ", "net by fifth is %s (Oct-Nov) and %s (May-Sep)." % (" / ".join(rs(x) for x in quint(BFP['delivery'], 'd1')['net']), " / ".join(rs(x) for x in quint(BFV['delivery'], 'd1')['net']))),
   ("Rank correlation of angle with trade return: ", "intraday d1 %+.3f / %+.3f, d2 %+.3f / %+.3f, m1 %+.3f / %+.3f (Oct-Nov / May-Sep). All are close to zero and slightly negative, i.e. a steeper cross is, if anything, a little worse." % (
       rho_d1[0], rho_d1[1], spearman(BFP['intraday'], 'd2')[0], spearman(BFV['intraday'], 'd2')[0], spearman(BFP['intraday'], 'm1')[0], spearman(BFV['intraday'], 'm1')[0])),
   ("Possible reason (not tested here): ", "a cross that is already steep at the bar close has moved a lot in that one bar, so the entry comes after the spike, while a shallow cross is mostly noise. Neither end is the clean case.")])
T(quint_table("m1", "intraday"), widths=[0.8, 0.6, 1.5, 0.7, 0.8, 0.9, 0.6], size=8, note="Intraday, MACD-line slope m1: same picture.")
sheets["quintiles_d1_intraday"] = quint_table("d1", "intraday")
sheets["quintiles_d1_delivery"] = quint_table("d1", "delivery")
sheets["quintiles_m1_intraday"] = quint_table("m1", "intraday")

doc.add_heading("Angle and gap are largely the same information", 2)
P(f"At a fresh cross the gap one bar earlier was zero or negative, so the crossing angle can never be smaller than the new gap: d1 x ATR >= gap. In the data the rank correlation between d1 and the gap/ATR is {ov:+.2f}. So an angle filter and a gap filter mostly pick the same crosses. To see whether angle adds anything beyond the gap, the table splits the pooled crosses of both periods (about {len(BFP['intraday']) + len(BFV['intraday']):,} trades) by gap fifth and angle third (net Rs/trade, intraday):")
pool = pd.concat([BFP["intraday"], BFV["intraday"]])
pool["gq"] = pd.qcut(pool["gapN"], 5, labels=["gap Q1 (smallest)", "gap Q2", "gap Q3", "gap Q4", "gap Q5 (largest)"])
pool["aq"] = pd.qcut(pool["d1"], 3, labels=["shallow", "middle", "steep"])
pv = pool.pivot_table(index="gq", columns="aq", values="net", aggfunc="mean", observed=True).round(0)
pn = pool.pivot_table(index="gq", columns="aq", values="net", aggfunc="size", observed=True)
t2 = pd.DataFrame({"Gap fifth": pv.index.astype(str)})
for c in pv.columns:
    t2[f"angle {c}"] = [("-" if pd.isna(b) else f"{rs(a)}  (n={int(b)})") for a, b in zip(pv[c], pn[c])]
T(t2, widths=[1.5, 1.7, 1.7, 1.7], note="Net Rs per trade (trades). Within a gap fifth, moving from shallow to steep angle does not give a consistent improvement. The empty corner (largest gaps with a shallow angle) shows how tightly the two measures overlap.")
sheets["gap_x_angle_pooled"] = t2
res = pool.assign(gr=pool.groupby("gq", observed=True)["ret"].rank(), ar=pool.groupby("gq", observed=True)["d1"].rank())
pc, pp = stats.spearmanr(res["ar"], res["ret"])
P(f"Rank correlation of angle with return after removing the gap fifth: {pc:+.3f} (p = {pp:.2f}). Angle adds nothing measurable beyond the gap.")

doc.add_heading("4. Is a bigger ATR gap better?", 1)
fig(FIG / "fig2_gap_bins.png", 5.8, "Figure 2 - Net Rs per trade by gap/ATR at the cross, intraday.")
P(f"The gap alone does not sort the crosses either. In the requested window, crosses with a gap of 0.08-0.15 ATR were clearly WORSE than the average and only the tail above 0.2 ATR was positive. A threshold of 0.15 ATR therefore looked like a winner in the requested window: {int(g15p['n'])} trades, {rs(g15p['net_Rs/trade'])} Rs/trade, {g15p['gross_%/trade']:+.3f}% gross, and it beat random thinning (thin_p {g15p['thin_p']:.3f}). It does not survive:")
B([f"The median trade in that set lost Rs 200; the average was carried by a few large winners (10 trades on one day, 5 Nov, made Rs 15,127 of the Rs 22,673 total; without the 5 best trades the average is about -Rs 36).",
   f"Bootstrapping by day, the 90% range of its net per trade was about -Rs 198 to +Rs 636.",
   f"On May-Sep the same rule gave {int(g15v['n'])} trades at {rs(g15v['net_Rs/trade'])} Rs/trade and {g15v['gross_%/trade']:+.3f}% gross (thin_p {g15v['thin_p']:.2f}). In delivery mode it was {rs(row(SV, 'GAP k0.15 skip', 'delivery')['net_Rs/trade'])} Rs/trade."])
T(pd.DataFrame([[k, int(row(SP, f"GAP k{k} skip", "intraday")["n"]), rs(row(SP, f"GAP k{k} skip", "intraday")["net_Rs/trade"]), f"{row(SP, f'GAP k{k} skip', 'intraday')['thin_p']:.2f}",
                 int(row(SV, f"GAP k{k} skip", "intraday")["n"]), rs(row(SV, f"GAP k{k} skip", "intraday")["net_Rs/trade"]), f"{row(SV, f'GAP k{k} skip', 'intraday')['thin_p']:.2f}"] for k in (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15)],
                columns=["Gap > k x ATR", "Oct-Nov trades", "Oct-Nov net/trade", "thin_p", "May-Sep trades", "May-Sep net/trade", "thin_p"]),
  widths=[1.1, 0.9, 1.0, 0.6, 0.9, 1.0, 0.6], note=f"Gap-only 'skip' rule, intraday. Baseline: {rs(bi_p['net_Rs/trade'])} (Oct-Nov), {rs(bi_v['net_Rs/trade'])} (May-Sep).")

doc.add_heading("5. The whole grid, and why nothing survives", 1)
P(f"{ncell} filter cells per mode: gap only (7 thresholds), angle only (4 measures x 4 thresholds), gap + angle (4 x 4 x 3), the 'both lines rising' rules, the earlier whipsaw gates (hug / chop), and an early version at the 5-minute checkpoints - each as skip and wait where that applies. Fixed before the first run: the 7 headline cells in the table below; everything else is exploratory.")
B([f"Cells that beat random thinning at p < 0.05: Oct-Nov {sig_p_i} intraday / {sig_p_d} delivery; May-Sep {sig_v_i} intraday / {sig_v_d} delivery, out of about {ncell} each. By pure chance you expect about {ncell * 0.05:.0f}.",
   f"Cells better than the Baseline in BOTH periods: {both_i} of {len(ji)} (intraday), {both_d} of {len(jd)} (delivery).",
   f"Rank correlation between a cell's gain in Oct-Nov and its gain in May-Sep: {rho_i:+.2f} intraday, {rho_d:+.2f} delivery. Negative means the cells that looked best in the first period were the worst in the second - the signature of picking noise."])
fig(FIG / "fig3_cells_two_periods.png", 6.7, "Figure 3 - Each dot is one filter cell. Right of zero = better than the Baseline in Oct-Nov; above zero = better in May-Sep. A real effect would sit in the top-right. The orange dot (gap > 0.15 ATR) is there only because the Baseline was worse still in May-Sep; its net was -Rs 188 and its gross zero.")
hl = []
for mode in MODES:
    for nm in ["BASELINE"] + HEAD:
        a, b = row(SP, nm, mode), row(SV, nm, mode)
        hl.append([mode if nm == "BASELINE" else "", NICE.get(nm, "BASELINE (no filter)"), int(a["n"]), f"{a['gross_%/trade']:+.3f}", rs(a["net_Rs/trade"]), "" if nm == "BASELINE" else f"{a['thin_p']:.2f}",
                   int(b["n"]), f"{b['gross_%/trade']:+.3f}", rs(b["net_Rs/trade"]), "" if nm == "BASELINE" else f"{b['thin_p']:.2f}"])
hdf = pd.DataFrame(hl, columns=["Mode", "Rule (fixed before running)", "Trades", "Gross %", "Net Rs/tr", "thin_p", "Trades ", "Gross % ", "Net Rs/tr ", "thin_p "])
T(hdf, widths=[0.6, 2.4, 0.5, 0.55, 0.6, 0.45, 0.5, 0.55, 0.6, 0.45], size=7.5, hl_rows=[0, 8], note="Left block: Oct-Nov (requested). Right block: May-Sep (validation). thin_p = share of random thinnings of the Baseline that did as well (small = real selection skill).")
sheets["headline_cells"] = hdf

doc.add_heading("The best cells of the requested window, followed forward", 2)
top = []
for mode in MODES:
    j = joined(mode)
    j = j[(j.n_p >= 100)].sort_values("net_Rs/trade_p", ascending=False).head(6)
    for r in j.itertuples():
        bp_ = (bi_p if mode == "intraday" else bd_p)["net_Rs/trade"]
        bv_ = (bi_v if mode == "intraday" else bd_v)["net_Rs/trade"]
        top.append([mode, r.variant, r.n_p, rs(bp_ + r.dp), r.n_v, rs(bv_ + r.dv), rs(r.dp), rs(r.dv)])
T(pd.DataFrame(top, columns=["Mode", "Cell", "Oct-Nov trades", "Oct-Nov net/tr", "May-Sep trades", "May-Sep net/tr", "gain vs base (Oct-Nov)", "gain vs base (May-Sep)"]),
  widths=[0.7, 2.1, 0.6, 0.7, 0.6, 0.7, 0.8, 0.8], size=7.5, note="Top 6 cells by Oct-Nov net per trade (at least 100 trades). The Oct-Nov gains do not carry into May-Sep.")
sheets["top_cells_followed"] = pd.DataFrame(top)

doc.add_heading("What the grid does show", 2)
pr_i = row(SP, "PRIOR hug>=0.15 skip", "delivery")
pr_v = row(SV, "PRIOR hug>=0.15 skip", "delivery")
B([("The earlier 'hugging' gate is the only family that points the same way in both periods ", f"(delivery, mean |gap|/ATR over 12 bars >= 0.15: {rs(pr_i['net_Rs/trade'])} vs {rs(bd_p['net_Rs/trade'])} in Oct-Nov, {rs(pr_v['net_Rs/trade'])} vs {rs(bd_v['net_Rs/trade'])} in May-Sep). The gain is much smaller in the longer period, it does not beat random thinning there (thin_p {pr_v['thin_p']:.2f}), and the net is still deeply negative. It also keeps ~44% of trades, so it is cutting cost, not finding profit."),
   ("Angle-only 'wait' rules do slightly better in May-Sep ", "(they are a bit less bad than the Baseline, thin_p about 0.02-0.06 for the steepest quartile) but do not in Oct-Nov, and their gross per trade is still about zero. I would not trade on it."),
   ("Early entry at the 5-minute checkpoints with an angle test ", "changes almost nothing: the 18 early cells land within about Rs 15 per trade of the Baseline in Oct-Nov (intraday -163 to -133 against -147), and none is better than random thinning in a way that holds in May-Sep.")])

doc.add_heading("6. A pattern I looked at and rejected", 1)
b = BAND
def bv(w, m, v):
    return b[(b["window"].str.startswith(w)) & (b["mode"] == m) & (b.variant == v)].iloc[0]
a1, a2, a3 = bv("Oct1", "intraday", "BAND d1 p50-p75"), bv("May18", "intraday", "BAND d1 p50-p75"), bv("Apr20", "intraday", "BAND d1 p50-p75")
c1, c2, c3 = bv("Oct1", "intraday", "BASELINE"), bv("May18", "intraday", "BASELINE"), bv("Apr20", "intraday", "BASELINE")
P("In the quintile tables the middle fifth of the crossing angle was the best in both periods and both modes. That was noticed after the grid, so I treated it as a hypothesis and fixed one rule before testing it on a slice nothing else had touched (20 Apr - 15 May): take the cross only if the angle is between the median and the 75th percentile (about 45-57 degrees).")
T(pd.DataFrame([["Oct 1 - Nov 27", int(a1["n"]), rs(a1["net_Rs/trade"]), rs(c1["net_Rs/trade"]), f"{a1['thin_p']:.2f}"], ["May 18 - Sep 30", int(a2["n"]), rs(a2["net_Rs/trade"]), rs(c2["net_Rs/trade"]), f"{a2['thin_p']:.2f}"],
                ["Apr 20 - May 15 (untouched)", int(a3["n"]), rs(a3["net_Rs/trade"]), rs(c3["net_Rs/trade"]), f"{a3['thin_p']:.2f}"]],
               columns=["Window", "Band trades", "Band net/trade", "Baseline net/trade", "thin_p"]), widths=[2.2, 1.0, 1.1, 1.2, 0.7], note="Intraday. A real effect would be better than the Baseline in every window.")
P(f"On the untouched slice the band was worse than the Baseline ({rs(a3['net_Rs/trade'])} against {rs(c3['net_Rs/trade'])}), and in May-Sep it was only {rs(a2['net_Rs/trade'] - c2['net_Rs/trade'])} Rs/trade better. It was noise, as the grid already suggested. The same test in delivery mode failed in both later periods.")
sheets["band_check"] = BAND

doc.add_heading("7. What this means and what I would do next", 1)
B(["Keep the Baseline entry as it is. The angle and ATR-gap filters are not an entry improvement: they change how many trades you take, not how good each one is.",
   f"The constraint is the size of the gross move per trade against the round-trip cost ({GROSS_NEEDED:.2f}% of the trade). On 15-minute bars the average trade earns about 0 to 0.03% gross, so no filter on which crosses to take can fix it. What changes it is a larger move per trade or a lower cost per trade.",
   "Next test I would run with the same engine (not done here): the same MACD on 30-minute and 60-minute bars, where each trade has a larger move to absorb the same cost, with the same skip/wait filters as a control.",
   "For the exit (still open as you said): the same discipline applies. Judge an exit by the net per trade on two separate periods, not on one two-month window; this report's first-period winners (gap > 0.15 ATR) reversed on the second.",
   "Real intraday cost: a single contract note for a same-day buy and sell would let me replace the 0.03%-per-fill slippage and the cost-model estimate with the real figure; it moves every result in this report by the same amount."])
P("Not done: exits were held fixed; shorts were not tested; the 1-4 December 15m bars (5 sessions) were not used - too few trades to settle anything. Costs are model estimates, not contract notes.", italic=True, size=9.5)

# ------------------------------------------------------------------ per-stock appendix
section(WD_ORIENT.LANDSCAPE)
doc.add_heading("Appendix A - every stock, requested window (Oct 1 - Nov 27)", 1)
P("Net Rs per trade and number of trades for the Baseline and four of the headline filters, per stock. Stock-level numbers are based on a handful of trades (0-60 each); read the column totals, not individual stocks.", size=9.5)
cols = [("BASELINE", "Baseline"), ("ANG d1>=p50 skip", "angle >= 45 deg"), ("GAP k0.05 skip", "gap > 0.05 ATR"), ("GAP+ANG k0.03 d1>=p50 skip", "gap > 0.03 ATR + angle >= 45 deg"), ("ANG m2>=p50 skip", "MACD slope >= median")]
for mode in MODES:
    P(mode.capitalize(), bold=True, after=2)
    syms = sorted(DP["trades"][(mode, "BASELINE")]["sym"].unique())
    rows = []
    for s in syms:
        r = [s]
        for nm, _ in cols:
            t = DP["trades"].get((mode, nm))
            t = t[t["sym"] == s] if t is not None else None
            r += [len(t), rs(t["net"].mean()) if len(t) else "-"]
        rows.append(r)
    tot = ["ALL"]
    for nm, _ in cols:
        t = DP["trades"][(mode, nm)]
        tot += [len(t), rs(t["net"].mean())]
    rows.append(tot)
    hdr = ["Stock"] + [x for _, lab in cols for x in (f"{lab}: n", "net/tr")]
    T(pd.DataFrame(rows, columns=hdr), size=7, hl_rows=[len(rows) - 1])
    sheets[f"per_stock_{mode}"] = pd.DataFrame(rows, columns=hdr)

out = REP / "Angle_and_ATR_Entry_Filter_Backtest_2026-12-05.docx"
doc.save(out)
with pd.ExcelWriter(REP / "Angle_Filter_Backtest_Tables_2026-12-05.xlsx") as xw:
    SP.to_excel(xw, sheet_name="grid_Oct-Nov", index=False)
    SV.to_excel(xw, sheet_name="grid_May-Sep", index=False)
    QT.to_excel(xw, sheet_name="thresholds", index=False)
    for k, v in sheets.items():
        v.to_excel(xw, sheet_name=k[:31], index=False)
print("saved", out)
