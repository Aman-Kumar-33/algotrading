"""One-off: pull Angel One's official historical 1m candles for all NIFTY200 symbols, covering today +
yesterday + a short buffer, straight from the exchange-aggregated REST endpoint - same fix v2 applied to
15m/5m, applied here to 1m (the live DB's tick-reconstructed 1m candles are also thin: ~790-800 bars per
symbol over 9 days, only ~23% of theoretical session density, from the same empty-tick-window gap).

Read-only against the broker (no orders). Does ONE login and reuses it for every call. Writes to a new
location - does not touch data/algo.db or the live systems' own disk history cache.

    python scripts/fetch_angel_history_1m.py
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta

from _bootstrap import init

from backend.brokers.angel import AngelOneAdapter, AngelLoginError
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.secrets import get_angel_credentials
from backend.data import angel_instruments as ai
from backend.data.universe import load_universe

TIMEFRAME = "1m"
LOOKBACK_DAYS = 3
CALL_SPACING_SECONDS = 4.0


def main() -> int:
    settings, log = init("fetch_angel_history_1m")
    out_root = settings.paths.live_data / "research" / "api_fetch" / TIMEFRAME
    out_root.mkdir(parents=True, exist_ok=True)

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
    total = len(symbols)
    done = 0
    for sym in symbols:
        out_path = out_root / f"{sym}.parquet"
        if out_path.exists():
            ok += 1
            done += 1
            continue
        info = symbol_map.get(sym)
        if info is None:
            missing_map.append(sym)
            done += 1
            continue
        for attempt in range(3):
            try:
                df, err = angel.get_candle_data(info, TIMEFRAME, start, now)
                break
            except Exception as exc:  # transport/auth errors - retry a couple of times, then give up on this symbol
                df, err = None, f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(CALL_SPACING_SECONDS * 2)
        done += 1
        if err:
            errors[sym] = err
        elif df is None or df.empty:
            no_data += 1
        else:
            df.to_parquet(out_path)
            ok += 1
        if done % 25 == 0:
            print(f"  progress {done}/{total}  ok={ok} no_data={no_data} errors={len(errors)}")
        time.sleep(CALL_SPACING_SECONDS)

    print(f"\n=== fetch complete ===")
    print(f"ok={ok}  no_data={no_data}  not_in_symbol_map={len(missing_map)}  errors={len(errors)}")
    if missing_map:
        print(f"  not in symbol_map (sample): {missing_map[:10]}")
    if errors:
        print(f"  error samples: {list(errors.items())[:10]}")
    log.info("fetch_angel_history_1m complete", extra={"data": {
        "ok": ok, "no_data": no_data, "not_in_symbol_map": len(missing_map), "errors": len(errors)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
