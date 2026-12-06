"""Companion workbook to the strategy-comparison report: full trade logs (green/red before and after costs) + week / day / stock tables + k sweep + S5 picks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_data as D  # noqa: E402
import report_figs5 as G  # noqa: E402

OUT = D.REP / "Strategy_Comparison_S1-S5_Trade_Logs_DELIVERY_2026-12-06.xlsx"
data, pat, raw, days = D.load()
ORDER = ["S1", "S2", "S3", "S4", "S5", "S2t", "S3f", "S5b", "REF"]
GREEN, RED = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFC7CE")
HEAD = PatternFill("solid", fgColor="1F3A5F")


def log_frame(T: pd.DataFrame, key: str) -> pd.DataFrame:
    T = T.sort_values("tf").reset_index(drop=True)
    wk = [pd.Timestamp(x) - pd.Timedelta(days=pd.Timestamp(x).weekday()) for x in T["xday"]]
    d = pd.DataFrame({"Period": T["period"], "Sell week (Mon)": [w.date() for w in wk], "Stock": T["sym"]})
    if key.startswith("S5"):
        d["Pattern"] = T["pattern"]
    d["Buy date"] = [x.date() for x in T["tf"]]
    d["Buy time"] = [x.strftime("%H:%M") for x in T["tf"]]
    d["Sell date"] = [x.date() for x in T["tx"]]
    d["Sell time"] = [x.strftime("%H:%M") for x in T["tx"]]
    d["Nights held"] = T["nights"]
    d["Buy price"] = T["entry"].round(2)
    d["Sell price"] = T["exit"].round(2)
    d["Qty"] = T["qty"]
    d["Invested"] = (T["entry"] * T["qty"]).round(0)
    d["GROSS P&L (before costs)"] = T["gross"].round(2)
    d["Delivery charges"] = T["charges"].round(2)
    d["NET after charges"] = T["net_chg"].round(2)
    d["Slippage"] = T["slip"].round(2)
    d["NET after charges + slippage"] = T["net"].round(2)
    d["Exit reason"] = T["why"]
    d["Still open at window end"] = np.where(T["open"], "yes (excluded from totals)", "")
    d["Costs flipped it?"] = np.where((T["gross"] > 0) & (T["net"] <= 0) & ~T["open"], "profit -> loss", "")
    return d


def style(ws, ncols, colour_cols, nrows):
    for c in range(1, ncols + 1):
        cell = ws.cell(1, c)
        cell.fill, cell.font = HEAD, Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = max(11, min(26, len(str(cell.value)) * 0.95))
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ncols)}{nrows + 1}"
    ws.row_dimensions[1].height = 42
    for col in colour_cols:
        rng = f"{get_column_letter(col)}2:{get_column_letter(col)}{nrows + 1}"
        ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["0"], fill=GREEN))
        ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["0"], fill=RED))


def main():
    sheets = {}
    s_rows = []
    for k in ORDER:
        for p in ("Oct-Nov", "May-Sep", "Apr-May"):
            s = D.stats(data[k][data[k].period == p])
            s_rows.append({"Strategy": D.LABEL[k], "Period": D.PERIOD_LABEL[p], "Trades (closed)": s["n"], "Open at end (excluded)": s.get("open", 0),
                           "Win % before costs": round(s["win_gross"], 1), "Win % after charges": round(s["win_chg"], 1), "Win % after charges+slippage": round(s["win_net"], 1),
                           "Gross / trade": round(s["gross_pt"], 1), "Charges / trade": round(s["charges_pt"], 1), "Slippage / trade": round(s["slip_pt"], 1), "NET / trade": round(s["net_pt"], 1),
                           "Std error / trade": round(s["se"], 1), "Total gross": round(s["gross"]), "Total charges": round(s["charges"]), "Total slippage": round(s["slip"]),
                           "TOTAL NET": round(s["net"]), "Sold same day %": round(s["same_day"], 1), "Profit->loss after costs": s["flip"]})
    sheets["Summary"] = pd.DataFrame(s_rows)
    # k sweep
    sw = D.SC[D.SC.entry.str.contains(" k")][["window", "entry", "n", "win_gross_%", "win_net_%", "gross/trade", "charges/trade", "net/trade", "se", "total_net", "same_day_%"]].copy()
    sw["window"] = sw["window"].map({"primary": "Oct-Nov", "validation": "May-Sep", "untouched": "Apr-May"})
    sheets["k sweep"] = sw.round(1)
    # time tables (Oct-Nov)
    wk, dd, sk = [], [], []
    for k in ORDER:
        T = data[k][data[k].period == "Oct-Nov"]
        g = D.by_week(T)
        g.insert(0, "Strategy", D.SHORT[k])
        wk.append(g.drop(columns=["week"]).rename(columns={"label": "Week (sell day)"}))
        g = D.by_day(T)
        g.insert(0, "Strategy", D.SHORT[k])
        dd.append(g)
        g = D.by_stock(T)
        g.insert(0, "Strategy", D.SHORT[k])
        sk.append(g)
    sheets["Weeks Oct-Nov"] = pd.concat(wk, ignore_index=True).round(0)
    sheets["Days Oct-Nov"] = pd.concat(dd, ignore_index=True).round(0)
    sheets["Stocks Oct-Nov"] = pd.concat(sk, ignore_index=True).round(0)
    # S5
    rows = []
    for sym, p in pat["picks"].items():
        t = p["table"]
        for which in ("strict", "forced"):
            nm = p[which]
            if nm is not None:
                r = t[t.pattern == nm].iloc[0]
                rows.append({"Stock": sym, "Rule": which, "Pattern": nm, "Selection trades": int(r["n"]), "Selection net/trade": round(r["mean"], 1), "t-stat": round(r["t"], 2),
                             "Net/trade 1st half": round(r["h1"], 1), "Net/trade 2nd half": round(r["h2"], 1), "Half-years positive": f"{int(r['blocks_pos'])} of {int(r['blocks'])}"})
    sheets["S5 selected patterns"] = pd.DataFrame(rows)
    ev = G.event_table(pat, 25)
    e = pd.concat([ev["sel"].assign(period="selection 2023-10..2026-04"), ev["test"].assign(period="test 2026-04-20..2026-11-27")])
    e["mean"], e["se"] = e["mean"].round(3), e["se"].round(3)
    sheets["Pattern events +25 bars"] = e.rename(columns={"mean": "mean excess return % (+25 bars)", "se": "std err %", "n": "signals"})
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        logs = {}
        for k in ORDER:
            L = log_frame(data[k], k)
            nm = f"Log {k}"
            L.to_excel(xw, sheet_name=nm, index=False)
            logs[nm] = L
    wb = load_workbook(OUT)
    for name in sheets:
        ws = wb[name]
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(1, c)
            cell.fill, cell.font = HEAD, Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(c)].width = 16
        ws.freeze_panes = "A2"
        ws.row_dimensions[1].height = 40
    ws = wb["Summary"]
    ws.column_dimensions["A"].width = 44
    ws.column_dimensions["B"].width = 38
    for col in ("NET / trade", "TOTAL NET", "Gross / trade"):
        ci = list(sheets["Summary"].columns).index(col) + 1
        rng = f"{get_column_letter(ci)}2:{get_column_letter(ci)}{len(sheets['Summary']) + 1}"
        ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["0"], fill=GREEN))
        ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["0"], fill=RED))
    for name, L in logs.items():
        ws = wb[name]
        cols = list(L.columns)
        style(ws, len(cols), [cols.index(c) + 1 for c in ("GROSS P&L (before costs)", "NET after charges", "NET after charges + slippage")], len(L))
        for c in cols:
            if c in ("Buy date", "Sell date", "Sell week (Mon)"):
                ci = cols.index(c) + 1
                for r in range(2, len(L) + 2):
                    ws.cell(r, ci).number_format = "dd-mmm-yyyy"
    # colour the stat sheets' net columns
    for name, cols in (("Weeks Oct-Nov", ["net"]), ("Days Oct-Nov", ["net"]), ("Stocks Oct-Nov", ["net"])):
        ws = wb[name]
        hdr = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        for col in cols + ["gross"]:
            if col in hdr:
                ci = hdr.index(col) + 1
                rng = f"{get_column_letter(ci)}2:{get_column_letter(ci)}{ws.max_row}"
                ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["0"], fill=GREEN))
                ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["0"], fill=RED))
    wb.save(OUT)
    print("saved", OUT, {k: len(v) for k, v in logs.items()})


if __name__ == "__main__":
    main()
