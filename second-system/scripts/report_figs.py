"""Figures for the strategy-comparison report (matplotlib; Okabe-Ito palette; one axis per chart; profit/loss = green/vermilion pair that survives colour-blindness)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import textwrap

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import report_data as D

FIG = D.REP / "figures_strategy_compare"
FIG.mkdir(exist_ok=True)
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
GOOD, BAD = "#009E73", "#D55E00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight"})
KEYS = ["S1", "S2", "S3", "S4", "S5"]


def _save(fig, name):
    p = FIG / name
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_headline(data):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    order = KEYS + ["REF"]
    for ax, per in zip(axes, ["Oct-Nov", "May-Sep", "Apr-May"]):
        for i, k in enumerate(order[::-1]):
            s = D.stats(data[k][data[k].period == per])
            v, se = s["net_pt"], s["se"]
            ax.barh(i, v, color=D.COL[k], height=0.62, zorder=2)
            ax.errorbar(v, i, xerr=se, color=INK, capsize=2, lw=0.8, zorder=3)
            ax.text(min(v - se, v) - 12, i, f"{v:,.0f}", va="center", ha="right", fontsize=7.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title({"Oct-Nov": "Oct-Nov (out of sample)", "May-Sep": "May-Sep (95 sessions)", "Apr-May": "Apr 20-May 15 (19)"}[per], fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(-1250, 60)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([D.SHORT[k] for k in order[::-1]])
        ax.set_xlabel("net per trade, Rs")
    fig.suptitle("Net result per trade after delivery charges and slippage (bar = mean, whisker = +/-1 standard error)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, "f01_headline.png")


def fig_costs(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    keys = KEYS + ["REF"]
    x = np.arange(len(keys))
    for i, k in enumerate(keys):
        s = D.stats(data[k][data[k].period == per])
        ax.bar(i, s["gross_pt"], color="#0072B2", width=0.55, zorder=2, label="gross profit per trade" if i == 0 else None)
        ax.bar(i, -s["charges_pt"], color="#E69F00", width=0.55, zorder=2, label="delivery charges" if i == 0 else None)
        ax.bar(i, -s["slip_pt"], bottom=-s["charges_pt"], color="#F0C987", width=0.55, zorder=2, label="slippage (0.03% per fill)" if i == 0 else None)
        ax.plot(i, s["net_pt"], marker="D", color=INK, ms=5, zorder=4, label="net per trade" if i == 0 else None)
        ax.text(i, s["net_pt"] - 45, f"{s['net_pt']:,.0f}", ha="center", va="top", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["\n".join(textwrap.wrap(D.SHORT[k], 12)) for k in keys], fontsize=7.5)
    ax.set_ylabel("Rs per trade")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=7.5)
    ax.set_ylim(-760, 520)
    return _save(fig, "f02_costs.png")


def fig_wins(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    keys = KEYS + ["REF"]
    w = 0.26
    for j, (col, lab, c) in enumerate((("win_gross", "profitable before costs", "#0072B2"), ("win_chg", "after delivery charges", "#E69F00"), ("win_net", "after charges + slippage", "#D55E00"))):
        vals = [D.stats(data[k][data[k].period == per])[col] for k in keys]
        b = ax.bar(np.arange(len(keys)) + (j - 1) * w, vals, w, color=c, label=lab, zorder=2)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center", fontsize=6.8, color=INK)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(["\n".join(textwrap.wrap(D.SHORT[k], 12)) for k in keys], fontsize=7.5)
    ax.set_ylabel("% of trades that made money")
    ax.set_ylim(0, 62)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=7.5)
    return _save(fig, "f03_wins.png")


def fig_kcurves(sc):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=False)
    series = [("S1", "S1 bar-close k", D.COL["S1"], D.K_S1), ("S2t", "S2t early k", D.COL["S2t"], D.K_S2T), ("S4", "S4 predicted k", D.COL["S4"], D.K_S4)]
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
    fig.suptitle("Tolerance sweep 0.05-0.10 x ATR. Circle = k chosen on May-Sep only; dashed = S2 (no tolerance)", fontsize=9, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _save(fig, "f04_kcurves.png")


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
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    return _save(fig, "f05_cumulative.png")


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
    ax.set_ylabel("net P&L by sell week, Rs thousand")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    return _save(fig, "f06_weekly.png")


def fig_monthly(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    months = ["2026-10", "2026-11"]
    w = 0.16
    for j, k in enumerate(KEYS):
        g = D.by_month(data[k][data[k].period == per]).set_index("month")
        for m_i, m in enumerate(months):
            net = g["net"].get(m, 0) / 1e3
            ax.bar(m_i + (j - 2) * w, net, w, color=D.COL[k], label=D.SHORT[k] if m_i == 0 else None, zorder=2)
            ax.text(m_i + (j - 2) * w, net - 6, f"{net:,.0f}", ha="center", va="top", fontsize=6.8, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(2))
    ax.set_xticklabels(["October 2026", "November 2026"])
    ax.set_ylabel("net P&L, Rs thousand")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.set_ylim(None, 10)
    return _save(fig, "f07_monthly.png")


def fig_daily(data, per="Oct-Nov"):
    fig, axes = plt.subplots(len(KEYS), 1, figsize=(7.2, 6.8), sharex=True)
    for ax, k in zip(axes, KEYS):
        d = D.by_day(data[k][data[k].period == per]).sort_values("xday")
        x = pd.to_datetime(d["xday"])
        ax.bar(x, d["net"] / 1e3, color=np.where(d["net"] >= 0, GOOD, BAD), width=0.8, zorder=2)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_ylabel("Rs k", fontsize=7.5)
        ax.set_title(D.SHORT[k], fontsize=8, loc="left", color=D.COL[k], pad=2)
        ax.grid(axis="x", visible=False)
    import matplotlib.dates as mdates
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.suptitle("Daily net P&L by sell day (green = profit day, orange-red = loss day)", fontsize=9, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _save(fig, "f08_daily.png")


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
    return _save(fig, "f09_stock_heat.png")


def fig_hold(data, per="Oct-Nov"):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    keys = KEYS + ["REF"]
    vals = [D.stats(data[k][data[k].period == per])["same_day"] for k in keys]
    b = ax.bar(range(len(keys)), vals, color=[D.COL[k] for k in keys], width=0.6, zorder=2)
    for r, v, k in zip(b, vals, keys):
        ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(["\n".join(textwrap.wrap(D.SHORT[k], 12)) for k in keys], fontsize=7.5)
    ax.set_ylabel("% of trades sold the day they were bought")
    ax.set_ylim(0, 85)
    ax.grid(axis="x", visible=False)
    return _save(fig, "f10_sameday.png")
