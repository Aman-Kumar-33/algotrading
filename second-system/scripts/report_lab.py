"""Excel report for one strategy config (research only): summary, overall, month-wise, week-wise, day-wise (with trade times), trade book, daily stock picks,
and the registry of every backtest run so far.

    python scripts/report_lab.py --cfg path/to/config.json --out logs_excel/name.xlsx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from _bootstrap import init
import research_lab as L

HEAD = PatternFill("solid", fgColor="1F3A5F")
MONEY = '[Color10]#,##0.00;[Red]-#,##0.00;0.00'
FMT = {"gross": MONEY, "costs": "#,##0.00", "net": MONEY, "net_slip": MONEY, "cum_net": MONEY, "entry_px": "#,##0.00", "exit_px": "#,##0.00", "invested": "#,##0",
       "win_pct": "0.0", "avg_net": MONEY, "avg_gross": MONEY, "avg_cost": "#,##0.00"}


def sheet(wb_writer, name: str, df: pd.DataFrame, note: str | None = None) -> None:
    start = 2 if note else 0
    df.to_excel(wb_writer, sheet_name=name, index=False, startrow=start)
    ws = wb_writer.sheets[name]
    if note:
        ws.cell(1, 1, note).font = Font(italic=True)
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(start + 1, j)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(horizontal="center", wrap_text=True)
        width = min(48, max(10, len(str(col)) + 2, int(df[col].astype(str).str.len().quantile(0.9)) + 2 if len(df) else 10))
        ws.column_dimensions[get_column_letter(j)].width = width
        f = FMT.get(col)
        if f:
            for r in range(start + 2, start + 2 + len(df)):
                ws.cell(r, j).number_format = f
    ws.freeze_panes = ws.cell(start + 2, 1)


def agg(df: pd.DataFrame, key) -> pd.DataFrame:
    g = df.groupby(key)
    out = g.agg(trades=("net", "size"), wins=("net", lambda s: int((s > 0).sum())), gross=("gross", "sum"), costs=("costs", "sum"), net=("net", "sum"),
                net_slip=("net_slip", "sum"), invested=("invested", "sum")).reset_index()
    out["win_pct"] = (100 * out["wins"] / out["trades"]).round(1)
    out["avg_net"] = (out["net"] / out["trades"]).round(2)
    out["avg_gross"] = (out["gross"] / out["trades"]).round(2)
    out["avg_cost"] = (out["costs"] / out["trades"]).round(2)
    out["cum_net"] = out["net"].cumsum()
    return out


def build(cfg: dict, out: Path, title: str) -> Path:
    lab = L.Lab()
    df = L.run(lab, cfg)
    df["exit_day"] = pd.to_datetime(df["exit_day"])
    df["entry_day"] = pd.to_datetime(df["entry_day"])
    df["window"] = df["entry_day"].map(L.window_of)
    df["month"] = df["exit_day"].dt.to_period("M").astype(str)
    df["week"] = df["exit_day"].dt.strftime("%G-W%V") + " (" + (df["exit_day"] - pd.to_timedelta(df["exit_day"].dt.weekday, unit="D")).dt.strftime("%d %b") + ")"
    df = df.sort_values(["entry_ts", "symbol"]).reset_index(drop=True)
    df["entry_time"] = pd.to_datetime(df["entry_ts"]).dt.strftime("%Y-%m-%d %H:%M")
    df["exit_time"] = pd.to_datetime(df["exit_ts"]).dt.strftime("%Y-%m-%d %H:%M")
    mode = "INTRADAY (squared off 15:15, intraday charges)" if cfg["mode"] == "intra" else "DELIVERY (carried, delivery charges)"

    book = df[["symbol", "entry_time", "entry_px", "exit_time", "exit_px", "qty", "invested", "gross", "costs", "net", "net_slip", "why", "days", "bars", "window"]].copy()
    book.columns = ["symbol", "entry time", "entry_px", "exit time", "exit_px", "qty", "invested", "gross", "costs", "net", "net_slip", "exit reason", "days held", "bars held", "window"]

    daily = agg(df, df["exit_day"].dt.strftime("%Y-%m-%d").rename("day"))
    first = df.groupby(df["exit_day"].dt.strftime("%Y-%m-%d"))["entry_time"].min()
    last = df.groupby(df["exit_day"].dt.strftime("%Y-%m-%d"))["exit_time"].max()
    names = df.groupby(df["exit_day"].dt.strftime("%Y-%m-%d"))["symbol"].apply(lambda s: ",".join(sorted(set(s))))
    daily["first entry"] = daily["day"].map(first)
    daily["last exit"] = daily["day"].map(last)
    daily["stocks sold"] = daily["day"].map(names)
    weekly = agg(df, "week")
    order = df.groupby("week")["exit_day"].min().sort_values().index
    weekly = weekly.set_index("week").loc[order].reset_index()
    weekly["cum_net"] = weekly["net"].cumsum()
    monthly = agg(df, "month")

    rows = []
    for w, (a, b) in list(L.WIN.items()) + [("ALL", ("2023-10-03", "2026-11-27"))]:
        d = df if w == "ALL" else df[df["window"] == w]
        if d.empty:
            continue
        mon = d.groupby("month")["net"].sum()
        rows.append({"window": w, "from": a, "to": b, "trades": len(d), "win %": round(100 * (d["net"] > 0).mean(), 1), "gross": round(d["gross"].sum(), 0), "costs": round(d["costs"].sum(), 0),
                     "NET": round(d["net"].sum(), 0), "NET after 0.03%/fill slippage": round(d["net_slip"].sum(), 0), "avg gross / trade": round(d["gross"].mean(), 1),
                     "avg cost / trade": round(d["costs"].mean(), 1), "avg net / trade": round(d["net"].mean(), 1), "best trade": round(d["net"].max(), 0), "worst trade": round(d["net"].min(), 0),
                     "profit factor": round(d.loc[d["net"] > 0, "net"].sum() / max(1.0, -d.loc[d["net"] < 0, "net"].sum()), 2), "months +": f"{int((mon > 0).sum())}/{len(mon)}",
                     "avg hold days": round(d["days"].mean(), 2)})
    overall = pd.DataFrame(rows)

    cfg_rows = pd.DataFrame([{"setting": k, "value": json.dumps(v) if not isinstance(v, (str, int, float)) else v} for k, v in cfg.items()])
    sel = lab.selected_table(*cfg["sel"]) if cfg.get("sel", ("none", 0))[0] != "none" else pd.DataFrame({"day": [], "stocks": []})

    reg = []
    if L.REGISTRY.exists():
        for ln in open(L.REGISTRY, encoding="utf-8"):
            r = json.loads(ln)
            m = r["m"]
            reg.append({"time": r["ts"], "tag": r["tag"], "mode": r["cfg"].get("mode"), "config": json.dumps(r["cfg"], default=str), "passed": r["passed"],
                        **{f"{w} {q}": m.get(w, {}).get(q) for w in ("DEV", "VAL", "HOLD") for q in ("n", "per", "net", "net_slip")}})
    reg = pd.DataFrame(reg)

    out.parent.mkdir(exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        sheet(xw, "Summary", overall, f"{title} - {mode}. Rs {L.VALUE:,.0f} a trade, trades assigned to windows by entry date; day/week/month sheets use the EXIT date. "
                                       "Stocks for each day are chosen from the previous close only.")
        sheet(xw, "Config", cfg_rows)
        sheet(xw, "Monthwise", monthly)
        sheet(xw, "Weekwise", weekly)
        sheet(xw, "Daywise", daily, "One row per exit date: trades, P&L, first entry time and last exit time of that day, stocks sold. The Trades sheet lists every trade with its times.")
        sheet(xw, "Trades", book)
        sheet(xw, "Daily stock picks", sel, "The stocks allowed for each day (ranked on the PREVIOUS day's close).")
        sheet(xw, "Backtest registry", reg, "Every backtest run so far (config + development / validation / hold-out results).")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Strategy")
    args = ap.parse_args()
    init("report_lab")
    cfg = json.loads(Path(args.cfg).read_text())
    if "sel" in cfg:
        cfg["sel"] = tuple(cfg["sel"])
    for k in ("rsi", "gap", "dayret", "rsid"):
        if k in cfg:
            cfg[k] = tuple(cfg[k])
    print(build(cfg, Path(args.out), args.title))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
