"""Warm one system's history cache for every stock in ITS stock box (the stocks outside the index/extras that prepare_next_day.py refuses),
so the 09:10 start finds the cache fresh instead of fetching ~5 timeframes x 4.7 s per stock live.

    python scripts/prepare_box_history.py [settings_file] [SYMBOL ...]

settings_file defaults to settings_sys3_exit4tf.yaml; with no symbols it uses the system's saved box (data_*/state/watchlist_paper.json) plus any
open position. One Angel login, read-only (no orders). Prints one line per timeframe and the symbols that failed.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime

from _bootstrap import init

from backend.brokers.angel import AngelOneAdapter, AngelLoginError
from backend.core.clock import IST
from backend.core.config import ROOT, load_settings
from backend.core.events import EventBus
from backend.core.secrets import get_angel_credentials
from backend.data import angel_instruments as ai, history_store, watchlist
from prepare_next_day import required_timeframes


def main() -> int:
    settings, log = init("prepare_box_history")
    args = sys.argv[1:]
    name = args.pop(0) if args and args[0].endswith(".yaml") else "settings_sys3_exit4tf.yaml"
    sys_settings = load_settings(ROOT / "config" / name)
    symbols = watchlist.parse(args) if args else (watchlist.load(sys_settings, "paper") or [])
    try:
        held = json.loads((sys_settings.paths.live_data / "state" / "open_positions_paper.json").read_text(encoding="utf-8"))
        symbols += [p.get("symbol") for p in (held if isinstance(held, list) else held.get("positions", [])) if p.get("symbol") and p.get("symbol") not in symbols]
    except (OSError, ValueError):
        pass
    cfg = sys_settings.section("trading")
    tfs = required_timeframes(cfg)
    history_days = int(cfg.get("history_days", 60))
    print(f"{name}: {len(symbols)} symbols x {tfs}  (history_days={history_days})")

    creds = get_angel_credentials()
    angel = AngelOneAdapter(EventBus(), creds.api_key, creds.client_code, creds.pin, creds.totp_secret)
    try:
        angel.login()
    except AngelLoginError as exc:
        print(f"LOGIN FAILED: {exc}")
        return 1
    ac = settings.section("angelone")
    master = ai.load_instrument_master(settings.paths.universe / "angel_instrument_master.json", ac["instrument_master_url"], ac.get("instrument_master_refresh_hours", 24))
    symbol_map = ai.build_symbol_map(master, exchange="NSE")
    now = datetime.now(IST)
    failed: list[tuple[str, str, str]] = []
    for tf in tfs:
        ok = 0
        for sym in symbols:
            info = symbol_map.get(sym)
            if info is None:
                failed.append((sym, tf, "not in the Angel instrument master"))
                continue
            try:
                history_store.refresh_symbol(sys_settings, angel, sym, info, tf, history_days, now)
                ok += 1
            except Exception as exc:  # noqa: BLE001 - one bad symbol/timeframe must not stop the rest
                failed.append((sym, tf, repr(exc)[:120]))
            time.sleep(history_store.CALL_SPACING_SECONDS)
        print(f"  {tf}: ok={ok} of {len(symbols)}", flush=True)
    print(f"=== done: {len(failed)} failures ===")
    for f in failed:
        print("  FAILED", *f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
