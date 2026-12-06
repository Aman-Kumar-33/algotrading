"""Pull ONE MONTH (plus MACD warm-up) of Angel One candles for every NIFTY 50 stock on 1m, 3m, 5m, 10m and 15m.

    python scripts/fetch_month_history.py                       # 2026-10-05 -> now, resumable
    python scripts/fetch_month_history.py --start 2026-10-05 --force

Angel caps one request at ~30 days of 1m (3m 60, 5m/10m 100, 15m 200), so each series is pulled in chunks below those
caps and stitched together. Bars are normalised exactly like the live systems' warm-up history (history_store), so the
backtest in backtest_native_predicted_exit.py reads the same series the trading processes would. Read-only against the
broker (no orders). ONE login, kept for the whole run (and renewed if Angel says "Invalid Token").

Output: research_data/native_pred_exit_month/<tf>/<SYMBOL>.parquet   (+ fetch_report.json)
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from _bootstrap import init

from backend.brokers.angel import AngelLoginError, AngelOneAdapter
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.secrets import get_angel_credentials
from backend.data import angel_instruments as ai, history_store
from backend.data.universe import load_universe
from backend.storage import parquet_store

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research_data" / "native_pred_exit_month"
TIMEFRAMES = ["1m", "3m", "5m", "10m", "15m"]
CHUNK_DAYS = {"1m": 25, "3m": 50, "5m": 90, "10m": 90, "15m": 170}      # below Angel's per-request caps
RETRY_WAITS = (5, 15, 40, 90)


class Fetcher:
    def __init__(self, spacing: float):
        creds = get_angel_credentials()
        self.angel = AngelOneAdapter(EventBus(), creds.api_key, creds.client_code, creds.pin, creds.totp_secret)
        self.spacing = spacing
        self.calls = self.relogins = self.rate_waits = 0
        self.login()

    def login(self) -> None:
        self.angel.login_with_retry()

    def one_call(self, info: dict, tf: str, start: datetime, end: datetime) -> pd.DataFrame:
        last: Exception | None = None
        for wait in (0, *RETRY_WAITS):
            if wait:
                time.sleep(wait)
                self.rate_waits += 1
            try:
                self.calls += 1
                df, err = self.angel.get_candle_data(info, tf, start, end)
                time.sleep(self.spacing)
            except Exception as exc:  # noqa: BLE001 - the SDK raises for the rate-limit text body and transport errors
                last = exc
                err = repr(exc)
            else:
                if not err:
                    return df if df is not None else pd.DataFrame()
                last = RuntimeError(str(err))
            if "token" in str(err).lower():          # Invalid Token / session expired: log in again, then retry
                try:
                    self.login()
                    self.relogins += 1
                except AngelLoginError as exc:
                    last = exc
        raise RuntimeError(f"{tf} {start:%Y-%m-%d}..{end:%Y-%m-%d}: {last!r}")

    def series(self, info: dict, tf: str, first_day: datetime, now: datetime) -> pd.DataFrame:
        parts, cursor, step = [], first_day, timedelta(days=CHUNK_DAYS[tf])
        while cursor < now:
            end = min(cursor + step, now)
            df = self.one_call(info, tf, cursor, end)
            if df is not None and not df.empty:
                parts.append(df)
            cursor = end + timedelta(minutes=1)
        if not parts:
            raise RuntimeError("Angel One returned no candles")
        raw = pd.concat(parts, ignore_index=True)
        aware_now = now.replace(tzinfo=IST)          # the bars are tz-aware IST; drop_forming compares against an aware "now"
        return history_store.settle_closing_bars(history_store.drop_forming(history_store._normalise(raw), tf, aware_now), tf)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-10-05", help="first calendar day pulled (MACD warm-up + the month)")
    ap.add_argument("--spacing", type=float, default=1.2, help="seconds between Angel calls")
    ap.add_argument("--force", action="store_true", help="refetch series already on disk")
    ap.add_argument("--refresh", action="store_true", help="refetch series on disk that were last written before today (resumable top-up)")
    args = ap.parse_args()
    settings, log = init("fetch_month_history")

    now = datetime.now(IST).replace(tzinfo=None)
    first_day = datetime.fromisoformat(args.start).replace(hour=9, minute=0)
    try:
        fetcher = Fetcher(args.spacing)
    except AngelLoginError as exc:
        print(f"LOGIN FAILED: {exc}")
        return 1
    print("Angel One session established.")

    angelone_cfg = settings.section("angelone")
    master = ai.load_instrument_master(settings.paths.universe / "angel_instrument_master.json",
                                       angelone_cfg["instrument_master_url"],
                                       angelone_cfg.get("instrument_master_refresh_hours", 24))
    symbol_map = ai.build_symbol_map(master, exchange="NSE")
    symbols = load_universe(settings, "nifty50")
    print(f"NIFTY50 universe: {len(symbols)} symbols, {', '.join(TIMEFRAMES)}, from {first_day:%Y-%m-%d} to {now:%Y-%m-%d %H:%M}")

    for tf in TIMEFRAMES:
        (OUT / tf).mkdir(parents=True, exist_ok=True)
    report: dict = {"fetched_at": now.isoformat(), "start": args.start, "symbols": len(symbols), "ok": {}, "failed": {}, "missing_in_master": []}
    t0 = time.time()
    for n, sym in enumerate(symbols, 1):
        info = symbol_map.get(sym)
        if info is None:
            report["missing_in_master"].append(sym)
            continue
        for tf in TIMEFRAMES:
            path = OUT / tf / f"{parquet_store.file_stem(sym)}.parquet"
            if path.exists() and not args.force and not (args.refresh and datetime.fromtimestamp(path.stat().st_mtime).date() < now.date()):
                continue
            try:
                df = fetcher.series(info, tf, first_day, now)
            except Exception as exc:  # noqa: BLE001 - one bad series must not stop the other 249
                report["failed"][f"{sym}:{tf}"] = repr(exc)
                log.warning("month fetch failed", extra={"data": {"symbol": sym, "timeframe": tf, "error": repr(exc)}})
                continue
            parquet_store.write_atomic(df, path)
            report["ok"][f"{sym}:{tf}"] = {"bars": len(df), "first": str(df["ts"].iloc[0]), "last": str(df["ts"].iloc[-1])}
        print(f"  {n:>2}/{len(symbols)} {sym:<12} done  ({time.time() - t0:,.0f}s, calls={fetcher.calls}, rate-waits={fetcher.rate_waits}, "
              f"relogins={fetcher.relogins}, failed so far={len(report['failed'])})", flush=True)

    (OUT / "fetch_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n=== month fetch complete: {len(report['ok'])} series ok, {len(report['failed'])} failed, "
          f"{len(report['missing_in_master'])} not in the instrument master ===")
    for tf in TIMEFRAMES:
        firsts = [v["first"] for k, v in report["ok"].items() if k.endswith(f":{tf}")]
        if firsts:
            print(f"  {tf}: earliest bar {min(firsts)}")
    for k, v in list(report["failed"].items())[:15]:
        print(f"  FAILED {k}: {v}")
    return 0 if not report["failed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
