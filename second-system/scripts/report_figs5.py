"""S5 (chart-pattern) figures + the event-study aggregation."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

import pattern_lib as PL
import report_data as D
from report_figs import BAD, GOOD, INK, MUTED, _save

CAND, CHART = "#0072B2", "#E69F00"


def clustered(ev: pd.DataFrame, h: int):
    """-> DataFrame pattern, n, mean, se  (mean excess forward return in %, day-clustered SE)."""
    rows = []
    e = ev[ev.h == h]
    for nm, g in e.groupby("pattern"):
        y = g["excess"].to_numpy() * 100
        s = pd.Series(y - y.mean()).groupby(g["day"].to_numpy()).sum()
        se = float(np.sqrt((s ** 2).sum()) / len(y)) if len(y) > 2 else np.nan
        rows.append({"pattern": nm, "n": len(y), "mean": float(y.mean()), "se": se})
    return pd.DataFrame(rows)


def event_table(pat, h=25):
    out = {}
    for per, key in (("sel", "events_sel"), ("test", "events_test")):
        b = clustered(pat[key][0], h)
        r = clustered(pat[key][1], h)
        out[per] = pd.concat([b.assign(side="bull"), r.assign(side="bear")], ignore_index=True)
    return out


def fig_pat_events(pat, h=25):
    ev = event_table(pat, h)
    sel, tst = ev["sel"].copy(), ev["test"].copy()
    for t in (sel, tst):
        t["signed"] = np.where(t["side"] == "bull", t["mean"], -t["mean"])
        t["sse"] = t["se"]
    names = list(sel.sort_values(["side", "signed"], ascending=[True, False])["pattern"])
    bull = [n for n in names if n in PL.EXPECT and PL.EXPECT[n] == "up"]
    bear = [n for n in names if PL.EXPECT.get(n) == "down"]
    order = bull + bear
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 11.0), sharey=True)
    for ax, T, title in ((axes[0], sel, "Selection data 2023-10 to 2026-04"), (axes[1], tst, "Test data 2026-04-20 to 2026-11-27")):
        T = T.set_index("pattern")
        for i, nm in enumerate(order[::-1]):
            if nm not in T.index:
                continue
            r = T.loc[nm]
            ax.barh(i, r["signed"], xerr=1.96 * r["sse"], color=CAND if PL.KIND[nm] == "Candlestick" else CHART, height=0.62, ecolor=MUTED, error_kw={"lw": 0.7, "capsize": 1.5}, zorder=2)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.set_ylim(-0.8, len(order) - 0.2)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order[::-1], fontsize=6.6)
    fig.supxlabel(f"average excess return after {h} bars, measured in the textbook direction, % (right of zero = the pattern worked; whiskers = 95% interval)", fontsize=7.5, y=-0.005)
    for ax in axes:
        ax.axhline(len(bear) - 0.5, color=INK, lw=0.6, ls=":")
    axes[0].text(axes[0].get_xlim()[0], len(bear) - 0.3, " bullish patterns (expected up) above, bearish (expected down) below", fontsize=6.5, color=MUTED, va="bottom") if False else None
    from matplotlib.patches import Patch
    fig.legend([Patch(color=CAND), Patch(color=CHART)], ["candlestick", "chart pattern"], loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    return _save(fig, "f11_pattern_events.png"), ev


def fig_pat_counts(pat):
    sel_b = pat["events_sel"][0]
    sel_r = pat["events_sel"][1]
    h = 25
    cb = sel_b[sel_b.h == h].groupby("pattern").size()
    cr = sel_r[sel_r.h == h].groupby("pattern").size()
    rows = []
    for n in PL.BULL:
        rows.append((n, int(cb.get(n, 0)), int(cr.get(PL.BEAR_OF[n], 0))))
    df = pd.DataFrame(rows, columns=["pattern", "bull", "bear"]).sort_values("bull")
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    y = np.arange(len(df))
    ax.barh(y - 0.2, df["bull"], 0.4, color=CAND, label="bullish form", zorder=2)
    ax.barh(y + 0.2, df["bear"], 0.4, color="#CC79A7", label="bearish mirror", zorder=2)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yticks(y)
    ax.set_yticklabels(df["pattern"], fontsize=7)
    ax.set_xlabel("signals found in 2023-26 selection data, all stocks (log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.5, loc="lower right")
    return _save(fig, "f12_pattern_counts.png")


def fig_pat_placebo(pat):
    pl = pat["placebo"]
    real = {w: D.stats(pd.DataFrame()) for w in ()}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    n_real = sum(p["strict"] is not None for p in pat["picks"].values())
    ax.bar(0, n_real, color=CHART, width=0.55, zorder=2)
    ax.text(0, n_real + 0.3, str(n_real), ha="center", fontsize=8)
    ax.scatter(np.full(len(pl), 1) + np.linspace(-0.15, 0.15, len(pl)), [p["strict_n"] for p in pl], color=MUTED, s=24, zorder=3)
    ax.bar(1, np.mean([p["strict_n"] for p in pl]), color="#d9d9d9", width=0.55, zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["real patterns", "random times\n(5 placebo runs)"], fontsize=7.5)
    ax.set_ylabel("stocks that passed the strict rule (of 50)")
    ax.grid(axis="x", visible=False)
    ax.set_title("The rule finds no more 'consistent' stocks than chance", fontsize=8, loc="left", color=INK)
    ax = axes[1]
    from research_patterns import summarize, window_slice, WINS
    items = [("strict", "A", "strict\nApr-Sep"), ("strict", "B", "strict\nOct-Nov"), ("forced", "A", "forced\nApr-Sep"), ("forced", "B", "forced\nOct-Nov")]
    for i, (wh, w, lab) in enumerate(items):
        T = pat[f"trades_{wh}"]
        a, b = WINS[w]
        v = summarize(window_slice(T, a, b)).get("net/trade", np.nan)
        pv = [p[f"{wh}_{w}"].get("net/trade", np.nan) for p in pl]
        ax.bar(i - 0.2, v, 0.36, color=CHART, zorder=2, label="real patterns" if i == 0 else None)
        ax.bar(i + 0.2, np.nanmean(pv), 0.36, color="#bdbdbd", zorder=2, label="random times (mean of 5)" if i == 0 else None)
        ax.scatter(np.full(len(pv), i + 0.2), pv, color=MUTED, s=10, zorder=3)
        ax.text(i - 0.2, v - 25, f"{v:,.0f}", ha="center", va="top", fontsize=7, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([x[2] for x in items], fontsize=7)
    ax.set_ylabel("net per trade, Rs")
    ax.set_ylim(-1150, 60)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Test-period result: real vs random-time placebo", fontsize=8, loc="left", color=INK)
    fig.tight_layout()
    return _save(fig, "f13_pattern_placebo.png")


def fig_pat_persistence(pat, data):
    """forced pick per stock: selection-period mean net vs test-period net per trade."""
    rows = []
    T = data["S5b"]
    T = T[~T["open"]]
    for sym, p in pat["picks"].items():
        nm = p["forced"]
        if nm is None:
            continue
        tab = p["table"]
        selv = float(tab[tab.pattern == nm]["mean"].iloc[0])
        tt = T[T.sym == sym]
        if len(tt) >= 3:
            rows.append((sym, nm, selv, float(tt["net"].mean()), len(tt)))
    df = pd.DataFrame(rows, columns=["sym", "pattern", "sel", "test", "n"])
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.scatter(df["sel"], df["test"], s=8 + 3 * df["n"], color=CHART, alpha=0.75, zorder=3, edgecolor="white", lw=0.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    rho, pv = sps.spearmanr(df["sel"], df["test"])
    ax.set_xlabel("selection-period net per trade of the stock's chosen pattern, Rs")
    ax.set_ylabel("test-period net per trade (Apr 20-Nov 27), Rs")
    ax.text(0.02, 0.04, f"Spearman rho = {rho:+.2f} (p = {pv:.2f}), {len(df)} stocks;\nmarker size = number of test trades", transform=ax.transAxes, fontsize=7.5, color=INK)
    return _save(fig, "f14_pattern_persistence.png"), df, (rho, pv)


def fig_pat_strict(pat, data):
    T = data["S5"]
    T = T[~T["open"]]
    rows = []
    for sym, p in pat["picks"].items():
        if p["strict"] is None:
            continue
        tab = p["table"]
        r = tab[tab.pattern == p["strict"]].iloc[0]
        tt = T[T.sym == sym]
        rows.append((sym, p["strict"], float(r["mean"]), int(r["n"]), float(tt["net"].mean()) if len(tt) else np.nan, len(tt), float(r["t"])))
    df = pd.DataFrame(rows, columns=["sym", "pattern", "sel", "sel_n", "test", "test_n", "t"])
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["sel"], 0.38, color="#0072B2", label="selection data (2023-26): what made it 'consistent'", zorder=2)
    ax.bar(x + 0.2, df["test"].fillna(0), 0.38, color=CHART, label="test data (Apr-Nov 2026)", zorder=2)
    for i, r in df.iterrows():
        ax.text(i + 0.2, (r["test"] if np.isfinite(r["test"]) else 0) - 40, f"n={r['test_n']}", ha="center", va="top", fontsize=6.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n{p}".replace(" / ", "/") for s, p in zip(df["sym"], df["pattern"])], fontsize=6.3)
    ax.set_ylabel("net per trade, Rs")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, "f15_pattern_strict.png"), df


def fig_pat_exits(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    reasons = ["stop", "target", "time"]
    cols = {"stop": BAD, "target": GOOD, "time": "#999999"}
    for ax, k in zip(axes, ["S5", "S5b"]):
        T = data[k][~data[k]["open"]]
        sh = T["why"].value_counts(normalize=True) * 100
        gp = T.groupby("why")["gross"].mean()
        for i, r in enumerate(reasons):
            ax.bar(i, sh.get(r, 0), color=cols[r], width=0.55, zorder=2)
            ax.text(i, sh.get(r, 0) + 1.2, f"{sh.get(r, 0):.0f}%\navg gross {gp.get(r, 0):+,.0f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["hit stop", "hit target", "time stop\n(75 bars)"], fontsize=7.5)
        ax.set_ylim(0, 80)
        ax.set_ylabel("% of trades")
        ax.set_title({"S5": "S5 strict picks", "S5b": "S5b forced picks"}[k] + f" ({len(T)} trades)", fontsize=8, loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, "f16_pattern_exits.png")
