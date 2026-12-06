"""Figures for the INTRADAY strategy-comparison report (same look as report_figs.py; writes to reports/figures_intraday_compare/)."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import report_data as D
import report_data_id as I
from report_figs import BAD, GOOD, INK, MUTED  # noqa: F401  (importing report_figs also applies the shared matplotlib style)

FIG = D.REP / "figures_intraday_compare"
FIG.mkdir(exist_ok=True)
KEYS = ["S1", "S2", "S3", "S4", "S5"]
C_DEL, C_REC, C_ID = "#999999", "#E69F00", "#0072B2"
PER_TITLE = {"Oct-Nov": "Oct-Nov (out of sample)", "May-Sep": "May-Sep (95 sessions)", "Apr-May": "Apr 20-May 15 (19)"}


def _save(fig, name):
    p = FIG / name
    fig.savefig(p)
    plt.close(fig)
    return p


def _lim(vals, lo_pad=0.25, hi_pad=0.15):
    lo, hi = min(vals), max(vals)
    return lo - lo_pad * (hi - lo) - 30, max(hi + hi_pad * (hi - lo), 40)


def fig_headline(data):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    order = KEYS + ["REF"]
    allv = [D.stats(data[k][data[k].period == p])["net_pt"] - D.stats(data[k][data[k].period == p])["se"] for k in order for p in PER_TITLE if D.stats(data[k][data[k].period == p])["n"] > 2]
    hi = max(D.stats(data[k][data[k].period == p])["net_pt"] + D.stats(data[k][data[k].period == p])["se"] for k in order for p in PER_TITLE if D.stats(data[k][data[k].period == p])["n"] > 2)
    xl = (min(allv) - 90, max(80, hi + 30))
    for ax, per in zip(axes, PER_TITLE):
        for i, k in enumerate(order[::-1]):
            s = D.stats(data[k][data[k].period == per])
            v, se = s["net_pt"], s["se"]
            ax.barh(i, v, color=D.COL[k], height=0.62, zorder=2)
            ax.errorbar(v, i, xerr=se, color=INK, capsize=2, lw=0.8, zorder=3)
            ax.text(min(v - se, v) - 8, i, f"{v:,.0f}", va="center", ha="right", fontsize=7.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(PER_TITLE[per], fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(*xl)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([D.SHORT[k] for k in order[::-1]])
        ax.set_xlabel("net per trade, Rs")
    fig.suptitle("INTRADAY: net result per trade after intraday charges and slippage (bar = mean, whisker = +/-1 standard error)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, "i01_headline.png")


def fig_modes(dl, rec, idd):
    """net per trade: delivery as run / delivery re-costed (same-day trades at intraday rates) / intraday square-off at 15:15."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.4), sharey=True)
    order = KEYS + ["REF"]
    allv = []
    for per, ax in zip(PER_TITLE, axes):
        for i, k in enumerate(order[::-1]):
            vals = []
            for j, (src, c, lab) in enumerate(((dl, C_DEL, "delivery (all trades at delivery charges)"), (rec, C_REC, "delivery, same-day trades at intraday charges"), (idd, C_ID, "intraday, square-off 15:15"))):
                s = D.stats(src[k][src[k].period == per])
                v = s["net_pt"] if s["n"] else np.nan
                vals.append(v)
                ax.barh(i + (1 - j) * 0.26, v, 0.24, color=c, zorder=2, label=lab if (i == 0 and per == "Oct-Nov") else None)
            allv += vals
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(PER_TITLE[per], fontsize=8.5, color=INK, loc="left")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([D.SHORT[k] for k in order[::-1]], fontsize=7.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("net per trade, Rs")
    for ax in axes:
        ax.set_xlim(min(np.nanmin(allv) - 40, -1000), 120)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Same strategies, three cost / holding set-ups", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, "i02_modes.png")


def fig_waterfall(parts, labels):
    """stacked contributions to (intraday total - delivery total), Oct-Nov, Rs lakh."""
    comp = [("cost", "lower charges (same trades)", "#0072B2"), ("squareoff", "forced 15:15 sale instead of carrying", "#D55E00"), ("opened", "positions open at window end, now closed", "#999999"),
            ("only_id", "trades only one mode took (net)", "#CC79A7")]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, (p, lab) in enumerate(zip(parts, labels)):
        pos = neg = 0.0
        p = dict(p)
        p["only_id"] = p["only_id"] + p["only_del"]
        for key, name, c in comp:
            v = p[key] / 1e5
            base = pos if v >= 0 else neg
            ax.barh(i, v, left=base, color=c, height=0.55, zorder=2, label=name if i == 0 else None)
            if v >= 0:
                pos += v
            else:
                neg += v
        tot = (p["target"] - p["base"]) / 1e5
        ax.plot(tot, i, marker="D", color=INK, ms=5, zorder=4, label="total change" if i == 0 else None)
        ax.text(max(pos, tot) + 0.05, i, f"{tot:+.2f}", va="center", fontsize=7.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("change in total net P&L, delivery -> intraday, Oct-Nov, Rs lakh")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2)
    return _save(fig, "i03_waterfall.png")


def fig_costs(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    keys = KEYS + ["REF"]
    for i, k in enumerate(keys):
        s = D.stats(data[k][data[k].period == per])
        ax.bar(i, s["gross_pt"], color="#0072B2", width=0.55, zorder=2, label="gross profit per trade" if i == 0 else None)
        ax.bar(i, -s["charges_pt"], color="#E69F00", width=0.55, zorder=2, label="intraday charges" if i == 0 else None)
        ax.bar(i, -s["slip_pt"], bottom=-s["charges_pt"], color="#F0C987", width=0.55, zorder=2, label="slippage (0.03% per fill)" if i == 0 else None)
        ax.plot(i, s["net_pt"], marker="D", color=INK, ms=5, zorder=4, label="net per trade" if i == 0 else None)
        ax.text(i, min(s["net_pt"], -s["charges_pt"] - s["slip_pt"]) - 12, f"{s['net_pt']:,.0f}", ha="center", va="top", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(["\n".join(textwrap.wrap(D.SHORT[k], 12)) for k in keys], fontsize=7.5)
    ax.set_ylabel("Rs per trade")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(-320, 230)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=7.5)
    return _save(fig, "i04_costs.png")


def fig_wins(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    keys = KEYS + ["REF"]
    w = 0.26
    for j, (col, lab, c) in enumerate((("win_gross", "profitable before costs", "#0072B2"), ("win_chg", "after intraday charges", "#E69F00"), ("win_net", "after charges + slippage", "#D55E00"))):
        vals = [D.stats(data[k][data[k].period == per])[col] for k in keys]
        b = ax.bar(np.arange(len(keys)) + (j - 1) * w, vals, w, color=c, label=lab, zorder=2)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center", fontsize=6.8, color=INK)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(["\n".join(textwrap.wrap(D.SHORT[k], 12)) for k in keys], fontsize=7.5)
    ax.set_ylabel("% of trades that made money")
    ax.set_ylim(0, 68)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=7.5)
    return _save(fig, "i05_wins.png")


def fig_kcurves(sc):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    series = [("S1", "S1 bar-close k", D.COL["S1"], I.K_S1), ("S2t", "S2t early k", D.COL["S2t"], I.K_S2T), ("S4", "S4 predicted k", D.COL["S4"], I.K_S4)]
    for ax, (w, title) in zip(axes, [("primary", "Oct-Nov"), ("validation", "May-Sep"), ("untouched", "Apr 20-May 15")]):
        for key, pre, c, kk in series:
            ys = [float(sc[(sc.window == w) & (sc.entry == f"{pre}{k:.3f}")]["net/trade"].iloc[0]) for k in D.KS]
            ax.plot(D.KS, ys, color=c, lw=1.3, marker="o", ms=2.5, label=D.SHORT[key])
            ax.plot([kk], [ys[D.KS.index(kk)]], marker="o", ms=7, mfc="none", mec=c, mew=1.4)
        ref = float(sc[(sc.window == w) & (sc.entry == "S2 early")]["net/trade"].iloc[0])
        ax.axhline(ref, color=MUTED, lw=0.8, ls="--")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("k  (tolerance = k x ATR)")
        ax.set_xticks([0.05, 0.075, 0.10])
    axes[0].set_ylabel("net per trade, Rs")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("INTRADAY tolerance sweep 0.05-0.10 x ATR. Circle = k chosen on May-Sep only; dashed = S2 (no tolerance)", fontsize=9, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _save(fig, "i06_kcurves.png")


def fig_cum(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    for k in KEYS + ["REF"]:
        d = D.by_day(data[k][data[k].period == per]).sort_values("xday")
        x = pd.to_datetime(d["xday"])
        y = d["net"].cumsum() / 1e5
        ax.plot(x, y, color=D.COL[k], lw=1.6 if k != "REF" else 1.0, ls="-" if k != "REF" else "--", label=D.SHORT[k])
        ax.text(x.iloc[-1] + pd.Timedelta(hours=14), y.iloc[-1], f"{y.iloc[-1]:.1f}", color=D.COL[k], fontsize=7.5, va="center")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("cumulative net, Rs lakh")
    ax.legend(ncol=3, fontsize=7.5, loc="lower left")
    ax.set_xlim(right=pd.Timestamp("2026-12-03"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    return _save(fig, "i07_cumulative.png")


def fig_weekly(data, per="Oct-Nov"):
    weeks = sorted({w for k in KEYS for w in D.by_week(data[k][data[k].period == per])["week"]})
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    w = 0.16
    for j, k in enumerate(KEYS):
        g = D.by_week(data[k][data[k].period == per]).set_index("week")["net"].reindex(weeks).fillna(0) / 1e3
        ax.bar(np.arange(len(weeks)) + (j - 2) * w, g.values, w, color=D.COL[k], label=D.SHORT[k], zorder=2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels([D.week_label(x).replace(" - ", "\n") for x in weeks], fontsize=7)
    ax.set_ylabel("net P&L by week, Rs thousand")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    return _save(fig, "i08_weekly.png")


def fig_monthly(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    w = 0.16
    for j, k in enumerate(KEYS):
        g = D.by_month(data[k][data[k].period == per]).set_index("month")
        for m_i, m in enumerate(("2026-10", "2026-11")):
            net = g["net"].get(m, 0) / 1e3
            ax.bar(m_i + (j - 2) * w, net, w, color=D.COL[k], label=D.SHORT[k] if m_i == 0 else None, zorder=2)
            ax.text(m_i + (j - 2) * w, net - 2, f"{net:,.0f}", ha="center", va="top", fontsize=6.8, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(2))
    ax.set_xticklabels(["October 2026", "November 2026"])
    ax.set_ylabel("net P&L, Rs thousand")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.set_ylim(None, 8)
    return _save(fig, "i09_monthly.png")


def fig_daily(data, per="Oct-Nov"):
    fig, axes = plt.subplots(len(KEYS), 1, figsize=(7.2, 6.8), sharex=True)
    for ax, k in zip(axes, KEYS):
        d = D.by_day(data[k][data[k].period == per]).sort_values("xday")
        ax.bar(pd.to_datetime(d["xday"]), d["net"] / 1e3, color=np.where(d["net"] >= 0, GOOD, BAD), width=0.8, zorder=2)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_ylabel("Rs k", fontsize=7.5)
        ax.set_title(D.SHORT[k], fontsize=8, loc="left", color=D.COL[k], pad=2)
        ax.grid(axis="x", visible=False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.suptitle("Daily net P&L (green = profit day, orange-red = loss day)", fontsize=9, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _save(fig, "i10_daily.png")


def fig_stock_heat(data, per="Oct-Nov"):
    M = pd.DataFrame({k: D.by_stock(data[k][data[k].period == per]).set_index("sym")["net"] for k in KEYS}).fillna(0) / 1e3
    M = M.loc[M[["S1", "S2", "S3", "S4"]].mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(5.2, 9.2))
    norm = TwoSlopeNorm(vmin=min(M.values.min(), -1), vcenter=0, vmax=max(M.values.max(), 1))
    im = ax.imshow(M.values, aspect="auto", cmap="RdBu", norm=norm)
    ax.set_xticks(range(len(KEYS)))
    ax.set_xticklabels(["\n".join(textwrap.wrap(D.SHORT[k], 12)) for k in KEYS], fontsize=7)
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels(M.index, fontsize=6.6)
    ax.xaxis.tick_top()
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:,.0f}" if v else "-", ha="center", va="center", fontsize=6, color="white" if abs(v) > 0.55 * max(abs(M.values.min()), M.values.max()) else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("net P&L, Rs thousand (blue = profit, red = loss)", fontsize=7)
    return _save(fig, "i11_stock_heat.png")


def fig_exits(data, per="Oct-Nov"):
    """how the S1-S4 + baseline trades ended: strategy exit vs the 15:15 square-off, and what each group earned."""
    keys = ["S1", "S2", "S3", "S4", "REF"]
    cols = {"forced": ("#0072B2", "Sys3 exit (all 4 timeframes bearish)"), "native": ("#009E73", "native 15m exit"), "squareoff": ("#D55E00", "forced 15:15 square-off")}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axes[0]
    for i, k in enumerate(keys):
        C = data[k][(data[k].period == per) & ~data[k]["open"]]
        sh = C["why"].value_counts(normalize=True) * 100
        left = 0
        for r, (c, lab) in cols.items():
            v = sh.get(r, 0)
            ax.barh(i, v, left=left, color=c, height=0.6, zorder=2, label=lab if i == 0 else None)
            if v > 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7, color="white")
            left += v
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([D.SHORT[k] for k in keys], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("% of trades")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=1)
    ax = axes[1]
    w = 0.26
    for j, r in enumerate(cols):
        vals = []
        for k in keys:
            C = data[k][(data[k].period == per) & ~data[k]["open"] & (data[k]["why"] == r)]
            vals.append(C["gross"].mean() if len(C) else np.nan)
        ax.bar(np.arange(len(keys)) + (j - 1) * w, vals, w, color=cols[r][0], zorder=2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([D.SHORT[k].split()[0] for k in keys], fontsize=7.5)
    ax.set_ylabel("average GROSS per trade, Rs")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, "i12_exits.png")


def fig_hour(data):
    """gross and net per trade by the hour of the buy, pooled over all three periods (the day's time structure)."""
    keys = ["S1", "S2", "S3", "S4"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, col, title in zip(axes, ("gross", "net"), ("gross per trade", "net per trade")):
        for k in keys:
            C = data[k][~data[k]["open"]]
            h = pd.to_datetime(C["tf"], utc=True).dt.tz_convert("Asia/Kolkata").dt.hour
            g = C.groupby(h)[col].mean()
            ax.plot(g.index, g.values, marker="o", ms=3, color=D.COL[k], lw=1.3, label=D.SHORT[k])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xlabel("hour of the buy (IST)")
        ax.set_title(title + ", Rs (all 152 sessions)", fontsize=8, loc="left", color=INK)
    axes[0].legend(fontsize=6.8, loc="lower left")
    fig.tight_layout()
    return _save(fig, "i13_hour.png")


# ---------------------------------------------------------------- S5
CHART = "#E69F00"


def fig_s5_exits(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    reasons = ["stop", "target", "squareoff"]
    cols = {"stop": BAD, "target": GOOD, "squareoff": "#999999"}
    for ax, k in zip(axes, ["S5", "S5b"]):
        T = data[k][~data[k]["open"]]
        sh = T["why"].value_counts(normalize=True) * 100
        gp = T.groupby("why")["gross"].mean()
        for i, r in enumerate(reasons):
            ax.bar(i, sh.get(r, 0), color=cols[r], width=0.55, zorder=2)
            ax.text(i, sh.get(r, 0) + 1.2, f"{sh.get(r, 0):.0f}%\navg gross {gp.get(r, 0):+,.0f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["hit stop", "hit target", "15:15\nsquare-off"], fontsize=7.5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("% of trades")
        ax.set_title({"S5": "S5 strict picks", "S5b": "S5b forced picks"}[k] + f" ({len(T)} trades)", fontsize=8, loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, "i14_s5_exits.png")


def fig_s5_placebo(patid, tag="v04"):
    from research_patterns import WINS, summarize, window_slice
    r = patid[tag]
    pl = r["placebo"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    n_real = sum(p["strict"] is not None for p in r["picks"].values())
    ax.bar(0, n_real, color=CHART, width=0.55, zorder=2)
    ax.text(0, n_real + 0.3, str(n_real), ha="center", fontsize=8)
    ax.scatter(np.full(len(pl), 1) + np.linspace(-0.15, 0.15, len(pl)), [p["strict_n"] for p in pl], color=MUTED, s=24, zorder=3)
    ax.bar(1, np.mean([p["strict_n"] for p in pl]), color="#d9d9d9", width=0.55, zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["real patterns", "random times\n(5 placebo runs)"], fontsize=7.5)
    ax.set_ylabel("stocks that passed the strict rule (of 50)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Passing the rule vs chance", fontsize=8, loc="left", color=INK)
    ax = axes[1]
    items = [("strict", "A", "strict\nApr-Sep"), ("strict", "B", "strict\nOct-Nov"), ("forced", "A", "forced\nApr-Sep"), ("forced", "B", "forced\nOct-Nov")]
    allv = []
    for i, (wh, w, lab) in enumerate(items):
        a, b = WINS[w]
        v = summarize(window_slice(r[f"trades_{wh}"], a, b)).get("net/trade", np.nan)
        pv = [p[f"{wh}_{w}"].get("net/trade", np.nan) for p in pl]
        allv += [v] + pv
        ax.bar(i - 0.2, v, 0.36, color=CHART, zorder=2, label="real patterns" if i == 0 else None)
        ax.bar(i + 0.2, np.nanmean(pv), 0.36, color="#bdbdbd", zorder=2, label="random times (mean of 5)" if i == 0 else None)
        ax.scatter(np.full(len(pv), i + 0.2), pv, color=MUTED, s=10, zorder=3)
        ax.text(i - 0.2, v - 15, f"{v:,.0f}", ha="center", va="top", fontsize=7, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([x[2] for x in items], fontsize=7)
    ax.set_ylabel("net per trade, Rs")
    ax.set_ylim(min(allv) - 90, max(allv) + 60)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Test-period result: real vs random-time placebo", fontsize=8, loc="left", color=INK)
    fig.tight_layout()
    return _save(fig, "i15_s5_placebo.png")


def fig_s5_strict(patid, data, tag="v04"):
    T = data["S5"]
    T = T[~T["open"]]
    rows = []
    for sym, p in patid[tag]["picks"].items():
        if p["strict"] is None:
            continue
        r = p["table"][p["table"].pattern == p["strict"]].iloc[0]
        tt = T[T.sym == sym]
        rows.append((sym, p["strict"], float(r["mean"]), int(r["n"]), float(tt["net"].mean()) if len(tt) else np.nan, len(tt), float(r["t"])))
    df = pd.DataFrame(rows, columns=["sym", "pattern", "sel", "sel_n", "test", "test_n", "t"])
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["sel"], 0.38, color="#0072B2", label="selection data (2023-26): what made it 'consistent'", zorder=2)
    ax.bar(x + 0.2, df["test"].fillna(0), 0.38, color=CHART, label="test data (Apr-Nov 2026)", zorder=2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n{p}".replace(" / ", "/").replace("Inverse head & shoulders", "Inv H&S") for s, p in zip(df["sym"], df["pattern"])], fontsize=5.2, rotation=90)
    ax.set_ylabel("net per trade, Rs")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, "i16_s5_strict.png"), df
