"""Fresh Angel One pull for the "which stocks tomorrow" study (READ-ONLY, writes only research_data/picks_<date>/):
15m bars (last 12 calendar days) and daily bars (last 150 days) for every NIFTY 50 stock.

    python scripts/fetch_picks_data.py
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

from _bootstrap import init
import backtest_native_predicted_exit as bt

from backend.brokers.angel import AngelOneAdapter, AngelLoginError
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.secrets import get_angel_credentials
from backend.data import angel_instruments as ai, history_store

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    settings, log = init("fetch_picks_data")
    out = ROOT / "research_data" / f"picks_{datetime.now(IST).date().isoformat()}"
    out.mkdir(parents=True, exist_ok=True)
    creds = get_angel_credentials()
    angel = AngelOneAdapter(EventBus(), creds.api_key, creds.client_code, creds.pin, creds.totp_secret)
    try:
        angel.login()
    except AngelLoginError as exc:
        print("LOGIN FAILED", exc)
        return 1
    a = settings.section("angelone")
    master = ai.load_instrument_master(settings.paths.universe / "angel_instrument_master.json", a["instrument_master_url"], a.get("instrument_master_refresh_hours", 24))
    smap = ai.build_symbol_map(master, exchange="NSE")
    syms = bt.load_universe(settings, "nifty50")
    now = datetime.now(IST)
    t0 = time.time()
    ok = err = 0
    for tf, days in (("15m", 12), ("1d", 150)):
        (out / tf).mkdir(exist_ok=True)
        for s in syms:
            info = smap.get(s)
            if info is None:
                print("not in master:", s)
                continue
            try:
                df = history_store.fetch_history(angel, info, tf, days, now)
                df.to_parquet(out / tf / f"{s}.parquet")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                err += 1
                print(f"  {s} {tf}: {exc!r}", flush=True)
            time.sleep(history_store.CALL_SPACING_SECONDS)
        print(f"{tf}: done  ok={ok} err={err}  {time.time() - t0:.0f}s", flush=True)
    print("saved to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
