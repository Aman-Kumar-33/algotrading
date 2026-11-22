"""One-off: pull Angel One's official historical 15m/5m candles for all NIFTY200 symbols, covering
today and yesterday, straight from the exchange-aggregated REST endpoint (not our tick-reconstructed
live DB). Used to fix the live DB's gap for thinner-liquidity names, where many 15-minute windows never
got a tick and so never built a candle locally.

Read-only against the broker (no orders). Does ONE login and reuses it for every call. Writes to a new
location - does not touch data/algo.db or the live systems' own disk history cache.

    python scripts/fetch_angel_history_v2.py
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta

import pandas as pd

from _bootstrap import init

from backend.brokers.angel import AngelOneAdapter, AngelLoginError
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.secrets import get_angel_credentials
from backend.data import angel_instruments as ai
from backend.data.universe import load_universe

TIMEFRAMES = ["15m", "5m"]
LOOKBACK_DAYS = 3        # covers today + yesterday with margin for weekends/boundary rounding
CALL_SPACING_SECONDS = 4.0


def main() -> int:
    settings, log = init("fetch_angel_history_v2")
    out_root = settings.paths.live_data / "research" / "api_fetch"
    for tf in TIMEFRAMES:
        (out_root / tf).mkdir(parents=True, exist_ok=True)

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

    symbols = load_universe(settings, "nifty200")
    print(f"NIFTY200 universe: {len(symbols)} symbols")

    now = datetime.now(IST).replace(tzinfo=None)
    start = now - timedelta(days=LOOKBACK_DAYS)

    ok, no_data, missing_map, errors = 0, 0, [], {}
    total = len(symbols) * len(TIMEFRAMES)
    done = 0
    for sym in symbols:
        info = symbol_map.get(sym)
        if info is None:
            missing_map.append(sym)
            done += len(TIMEFRAMES)
            continue
        for tf in TIMEFRAMES:
            df, err = angel.get_candle_data(info, tf, start, now)
            done += 1
            if err:
                errors[f"{sym}:{tf}"] = err
            elif df is None or df.empty:
                no_data += 1
            else:
                df.to_parquet(out_root / tf / f"{sym}.parquet")
                ok += 1
            if done % 25 == 0:
                print(f"  progress {done}/{total}  ok={ok} no_data={no_data} errors={len(errors)}")
            time.sleep(CALL_SPACING_SECONDS)

    print(f"\n=== fetch complete ===")
    print(f"ok={ok}  no_data={no_data}  not_in_symbol_map={len(missing_map)}  errors={len(errors)}")
    if missing_map:
        print(f"  not in symbol_map (sample): {missing_map[:10]}")
    if errors:
        sample = list(errors.items())[:10]
        print(f"  error samples: {sample}")
    log.info("fetch_angel_history_v2 complete", extra={"data": {
        "ok": ok, "no_data": no_data, "not_in_symbol_map": len(missing_map), "errors": len(errors)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
