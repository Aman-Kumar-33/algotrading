"""Exports every system's trade log to one Excel workbook - an exact mirror of the Overview page's "completed
trades" and "open positions" tables (same columns, including the transaction cost), with each row's own
system and source table named so a row makes sense out of context. Rewritten in full each time it runs (not
appended to), so it always reflects the latest state. both_systems.py's supervisor runs this automatically
once after the close; it can also be run by hand:

    python scripts/export_trade_log_excel.py

Written to <second-system>/logs_excel/trade_log.xlsx.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from _bootstrap import init

from backend.analytics import dashboard_data as dd
from backend.core.clock import IST
from backend.core.config import ROOT, load_settings
from backend.storage.db import init_db

SYSTEMS = [
    ("MACD Baseline", "settings.yaml"),
    ("Sys3 (early 10m entry, exit 1/3/5/10m)", "settings_sys3_exit4tf.yaml"),
    ("Sys5 (MFI bounce)", "settings_sys5_mfi_bounce.yaml"),
]
TRADE_COLUMNS = ["system", "table", "symbol", "strategy_id", "side", "entry_ts", "exit_ts", "qty", "entry_price",
                 "exit_price", "invested", "proceeds", "exit_reason", "costs", "pnl_net", "return_pct"]
POSITION_COLUMNS = ["system", "table", "symbol", "strategy_id", "side", "opened_at", "qty", "entry_price",
                    "invested", "ltp", "unrealized_pnl", "unrealized_pct", "stop_loss", "held_days"]


def _sheet_name(prefix: str, system_name: str) -> str:
    # Excel sheet names: <=31 chars, no : \ / ? * [ ]
    safe = "".join("-" if c in ':\\/?*[]' else c for c in system_name)
    return f"{prefix} {safe}"[:31]


def main() -> int:
    settings, log = init("export_trade_log_excel")
    out_dir = settings.paths.root / "logs_excel"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "trade_log.xlsx"
    out_path = out_dir / ".trade_log.writing.xlsx"      # written whole, then moved over the real file (an open Excel blocks only that move)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary_rows = []
        for system_name, cfg_name in SYSTEMS:
            s = settings if cfg_name == "settings.yaml" else load_settings(ROOT / "config" / cfg_name)
            conn = init_db(s.paths.db_file)   # creates the schema if this system has never run yet
            try:
                trades = dd.db_trade_rows(conn, "paper", limit=100_000)
                for t in trades:
                    t["system"], t["table"] = system_name, "trades"
                trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else pd.DataFrame(columns=TRADE_COLUMNS)
                trades_df.to_excel(writer, sheet_name=_sheet_name("Trades", system_name), index=False)

                positions = dd.positions_with_pnl(s, conn, "paper")
                for p in positions:
                    p["system"], p["table"] = system_name, "open_positions"
                pos_df = pd.DataFrame(positions, columns=POSITION_COLUMNS) if positions else pd.DataFrame(columns=POSITION_COLUMNS)
                pos_df.to_excel(writer, sheet_name=_sheet_name("Open", system_name), index=False)

                closed = [t for t in trades if t.get("pnl_net") is not None]
                wins = sum(1 for t in closed if t["pnl_net"] > 0)
                summary_rows.append({
                    "system": system_name, "trades_closed": len(closed),
                    "wins": wins, "win_rate_pct": round(100.0 * wins / len(closed), 1) if closed else None,
                    "gross_pnl": round(sum(t["pnl_gross"] or 0 for t in closed), 2),
                    "total_costs": round(sum(t["costs"] or 0 for t in closed), 2),
                    "net_pnl": round(sum(t["pnl_net"] or 0 for t in closed), 2),
                    "open_positions": len(positions),
                })
            finally:
                conn.close()
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)

    generated = datetime.now(IST).isoformat()
    try:
        out_path.replace(final_path)
        out_path = final_path
    except PermissionError:
        # trade_log.xlsx is open in Excel, which locks it: keep this export under a dated name instead of losing it
        out_path = out_path.replace(out_dir / f"trade_log_{datetime.now(IST):%Y-%m-%d_%H%M}.xlsx")
        print(f"  {final_path.name} is open in Excel and cannot be replaced - saved as {out_path.name} instead")
    print(f"  trade log exported: {out_path}  ({generated})")
    log.info("trade log exported", extra={"data": {"path": str(out_path), "systems": len(SYSTEMS)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
