"""Companion workbook to the intraday report: every intraday trade (green/red before and after costs) + week / day / stock tables + k sweep + S5 picks + intraday-vs-delivery summary."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_strategy_compare_excel as X  # noqa: E402  (style helpers; also loads the delivery data)
import report_data as D  # noqa: E402
import report_data_id as I  # noqa: E402

OUT = D.REP / "Strategy_Comparison_S1-S5_Trade_Logs_INTRADAY_2026-12-06.xlsx"
dl = X.data
idd, samek, patid, rawid, daysid = I.load_id()
rec = {k: I.recost_actual(dl[k]) for k in dl}
ORDER = ["S1", "S2", "S3", "S4", "S5", "S2t", "S3f", "S5b", "S5r", "REF"]
SHORT, LABEL = I.SHORT, I.LABEL


def log_frame(T: pd.DataFrame, key: str) -> pd.DataFrame:
    T = T.sort_values("tf").reset_index(drop=True)
    wk = [pd.Timestamp(x) - pd.Timedelta(days=pd.Timestamp(x).weekday()) for x in T["xday"]]
    d = pd.DataFrame({"Period": T["period"], "Week (Mon)": [w.date() for w in wk], "Stock": T["sym"]})
    if key.startswith("S5"):
        d["Pattern"] = T["pattern"]
    d["Buy date"] = [x.date() for x in T["tf"]]
    d["Buy time"] = [x.strftime("%H:%M") for x in T["tf"]]
    d["Sell date"] = [x.date() for x in T["tx"]]
    d["Sell time"] = [x.strftime("%H:%M") for x in T["tx"]]
    d["Buy price"] = T["entry"].round(2)
    d["Sell price"] = T["exit"].round(2)
    d["Qty"] = T["qty"]
    d["Invested"] = (T["entry"] * T["qty"]).round(0)
    d["GROSS P&L (before costs)"] = T["gross"].round(2)
    d["Intraday charges"] = T["charges"].round(2)
    d["NET after charges"] = T["net_chg"].round(2)
    d["Slippage"] = T["slip"].round(2)
    d["NET after charges + slippage"] = T["net"].round(2)
    d["Exit reason"] = T["why"]
    d["Costs flipped it?"] = np.where((T["gross"] > 0) & (T["net"] <= 0), "profit -> loss", "")
    return d


def main():
    sheets, s_rows = {}, []
    for k in ORDER:
        for p in ("Oct-Nov", "May-Sep", "Apr-May"):
            s = D.stats(idd[k][idd[k].period == p])
            dd = D.stats(dl[k][dl[k].period == p]) if k in dl else None
            rr = D.stats(rec[k][rec[k].period == p]) if k in rec else None
            s_rows.append({"Strategy": LABEL[k], "Period": D.PERIOD_LABEL[p], "Trades (all closed same day)": s["n"], "Win % before costs": round(s["win_gross"], 1), "Win % after charges": round(s["win_chg"], 1),
                           "Win % after charges+slippage": round(s["win_net"], 1), "Gross / trade": round(s["gross_pt"], 1), "Charges / trade": round(s["charges_pt"], 1), "Slippage / trade": round(s["slip_pt"], 1),
                           "NET / trade": round(s["net_pt"], 1), "Std error / trade": round(s["se"], 1), "Total gross": round(s["gross"]), "Total charges": round(s["charges"]), "Total slippage": round(s["slip"]),
                           "TOTAL NET": round(s["net"]), "Profit->loss after costs": s["flip"],
                           "Delivery trades": dd["n"] if dd else None, "Delivery NET / trade": round(dd["net_pt"], 1) if dd else None,
                           "Delivery NET / trade, same-day at intraday rates": round(rr["net_pt"], 1) if rr else None})
    sheets["Summary"] = pd.DataFrame(s_rows)
    sw = I.ID_SC[I.ID_SC.entry.str.contains(" k")][["window", "entry", "n", "win_gross_%", "win_net_%", "gross/trade", "charges/trade", "net/trade", "se", "total_net"]].copy()
    sw["window"] = sw["window"].map({"primary": "Oct-Nov", "validation": "May-Sep", "untouched": "Apr-May"})
    sheets["k sweep"] = sw.round(1)
    wk, dd_, sk = [], [], []
    for k in ORDER:
        T = idd[k][idd[k].period == "Oct-Nov"]
        g = D.by_week(T)
        g.insert(0, "Strategy", SHORT[k])
        wk.append(g.drop(columns=["week"]).rename(columns={"label": "Week"}))
        g = D.by_day(T)
        g.insert(0, "Strategy", SHORT[k])
        dd_.append(g)
        g = D.by_stock(T)
        g.insert(0, "Strategy", SHORT[k])
        sk.append(g)
    sheets["Weeks Oct-Nov"] = pd.concat(wk, ignore_index=True).round(0)
    sheets["Days Oct-Nov"] = pd.concat(dd_, ignore_index=True).round(0)
    sheets["Stocks Oct-Nov"] = pd.concat(sk, ignore_index=True).round(0)
    rows = []
    for tag, lab in (("v04", "S5 (0.4% floor)"), ("v10", "S5r (1.0% floor)")):
        for sym, p in patid[tag]["picks"].items():
            t = p["table"]
            for which in ("strict", "forced"):
                nm = p[which]
                if nm is not None:
                    r = t[t.pattern == nm].iloc[0]
                    rows.append({"Run": lab, "Stock": sym, "Rule": which, "Pattern": nm, "Selection trades": int(r["n"]), "Selection net/trade": round(r["mean"], 1), "t-stat": round(r["t"], 2),
                                 "Net/trade 1st half": round(r["h1"], 1), "Net/trade 2nd half": round(r["h2"], 1), "Half-years positive": f"{int(r['blocks_pos'])} of {int(r['blocks'])}"})
    sheets["S5 selected patterns"] = pd.DataFrame(rows)
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        logs = {}
        for k in ORDER:
            L = log_frame(idd[k], k)
            L.to_excel(xw, sheet_name=f"Log {k}", index=False)
            logs[f"Log {k}"] = L
    wb = load_workbook(OUT)
    for name in sheets:
        ws = wb[name]
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(1, c)
            cell.fill, cell.font = X.HEAD, Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(c)].width = 16
        ws.freeze_panes = "A2"
        ws.row_dimensions[1].height = 52
    ws = wb["Summary"]
    ws.column_dimensions["A"].width = 44
    ws.column_dimensions["B"].width = 38
    for col in ("Gross / trade", "NET / trade", "TOTAL NET", "Delivery NET / trade", "Delivery NET / trade, same-day at intraday rates"):
        ci = list(sheets["Summary"].columns).index(col) + 1
        rng = f"{get_column_letter(ci)}2:{get_column_letter(ci)}{len(sheets['Summary']) + 1}"
        ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["0"], fill=X.GREEN))
        ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["0"], fill=X.RED))
    for name, L in logs.items():
        ws = wb[name]
        cols = list(L.columns)
        X.style(ws, len(cols), [cols.index(c) + 1 for c in ("GROSS P&L (before costs)", "NET after charges", "NET after charges + slippage")], len(L))
        for c in ("Buy date", "Sell date", "Week (Mon)"):
            ci = cols.index(c) + 1
            for r in range(2, len(L) + 2):
                ws.cell(r, ci).number_format = "dd-mmm-yyyy"
    for name in ("Weeks Oct-Nov", "Days Oct-Nov", "Stocks Oct-Nov"):
        ws = wb[name]
        hdr = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        for col in ("net", "gross"):
            if col in hdr:
                ci = hdr.index(col) + 1
                rng = f"{get_column_letter(ci)}2:{get_column_letter(ci)}{ws.max_row}"
                ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["0"], fill=X.GREEN))
                ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["0"], fill=X.RED))
    wb.save(OUT)
    print("saved", OUT, {k: len(v) for k, v in logs.items()})


if __name__ == "__main__":
    main()
