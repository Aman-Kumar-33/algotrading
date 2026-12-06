"""Refresh every system's own warm-up history cache (NIFTY 50, every timeframe it actually trades on) straight
from Angel One, so tomorrow's 09:10 auto-start finds an already-warm cache instead of fetching 50 stocks from
scratch. Meant to be run once after the close (both_systems.py's supervisor spawns it automatically around
15:35); can also be run by hand:

    python scripts/prepare_next_day.py

One Angel login, shared across every system and timeframe. Read-only against the broker (no orders). Each
system's cache lives under its own paths.live_data/history/<timeframe>/ - exactly what run_trading.py reads
at startup, so a fresh cache here means little or nothing left to fetch at 09:10.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime

from _bootstrap import init

from backend.brokers.angel import AngelOneAdapter, AngelLoginError
from backend.core.clock import IST
from backend.core.config import ROOT, load_settings     # ROOT: the project folder - also inside the packaged exe, where __file__ is not
from backend.core.events import EventBus
from backend.core.secrets import get_angel_credentials
from backend.core.timeframes import minutes
from backend.data import angel_instruments as ai, history_store, trending

SETTINGS_FILES = ["settings.yaml", "settings_sys3_exit4tf.yaml", "settings_sys5_mfi_bounce.yaml"]
CALL_SPACING_SECONDS = history_store.CALL_SPACING_SECONDS


def required_timeframes(cfg: dict) -> list[str]:
    tf = cfg.get("intraday_timeframe", "15m")
    if cfg.get("signal_mode") == "mtf_confirmed":
        exit_tfs = list(cfg.get("mtf_exit_tfs") or [])
        entry_tfs = list(cfg.get("mtf_entry_tfs") or [])
        return sorted({tf, *exit_tfs, *entry_tfs}, key=minutes)
    return [tf]


def main() -> int:
    settings, log = init("prepare_next_day")
    creds = get_angel_credentials()
    bus = EventBus()
    angel = AngelOneAdapter(bus, creds.api_key, creds.client_code, creds.pin, creds.totp_secret)
    try:
        angel.login()
    except AngelLoginError as exc:
        print(f"LOGIN FAILED: {exc}")
        return 1
    print("Angel One session established.")

    angelone_cfg = settings.section("angelone")
    master = ai.load_instrument_master(settings.paths.universe / "angel_instrument_master.json",
                                       angelone_cfg["instrument_master_url"],
                                       angelone_cfg.get("instrument_master_refresh_hours", 24))
    symbol_map = ai.build_symbol_map(master, exchange="NSE")
    symbols = trending.universe_symbols(settings)     # the index plus trading.extra_symbols
    if len(sys.argv) > 1:                             # e.g. `prepare_next_day.py AZAD FINCABLES` = only these (all timeframes)
        wanted = {s.upper() for a in sys.argv[1:] for s in a.replace(",", " ").split()}
        symbols = [s for s in symbols if s in wanted]
    print(f"universe: {len(symbols)} symbols (index + extras)")

    now = datetime.now(IST)
    total_ok = total_err = 0
    for name in SETTINGS_FILES:
        sys_settings = settings if name == "settings.yaml" else load_settings(ROOT / "config" / name)
        cfg = sys_settings.section("trading")
        tfs = required_timeframes(cfg)
        history_days = int(cfg.get("history_days", 60))
        print(f"\n== {name}: timeframes {tfs} ==")
        for tf in tfs:
            ok = err = 0
            for sym in symbols:
                info = symbol_map.get(sym)
                if info is None:
                    continue
                try:
                    history_store.refresh_symbol(sys_settings, angel, sym, info, tf, history_days, now)
                    ok += 1
                except Exception as exc:  # noqa: BLE001 - one bad symbol/timeframe must not stop the rest
                    err += 1
                    log.warning("prepare_next_day: refresh failed", extra={"data": {
                        "settings": name, "symbol": sym, "timeframe": tf, "error": repr(exc)}})
                time.sleep(CALL_SPACING_SECONDS)
            print(f"  {tf}: ok={ok} err={err}")
            total_ok += ok
            total_err += err

    print(f"\n=== prepare_next_day complete: ok={total_ok} err={total_err} ===")
    log.info("prepare_next_day complete", extra={"data": {"ok": total_ok, "err": total_err}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
