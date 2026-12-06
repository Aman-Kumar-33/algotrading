"""Latency check of the running dashboards (READ-MOSTLY; the only writes are the optional --box test, which saves and restores a stock box).

    python scripts/lag_check.py [--symbols HDFCBANK,AXISBANK] [--box]

Prints, per system (Baseline 8766, Sys3 8769, Sys5 8771): page and asset load, /api/status, /api/trending, /api/positions, /api/trades, and
/api/candles for the chosen stocks on every timeframe the system uses - the FIRST call of each (cold) and the second (warm).
Times are wall-clock milliseconds seen by a client on the same machine.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request

SYSTEMS = {"Baseline": 8766, "Sys3": 8769, "Sys5": 8771}
TFS = {"Baseline": ["15m", "1d"], "Sys3": ["1m", "3m", "5m", "10m", "15m", "1d"], "Sys5": ["15m", "1d"]}


def get(port, path, timeout=60):
    t = time.perf_counter()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        body = r.read()
    return (time.perf_counter() - t) * 1000, len(body), body


def post(port, path, body, timeout=60):
    t = time.perf_counter()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return (time.perf_counter() - t) * 1000, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="HDFCBANK,AXISBANK")
    ap.add_argument("--box", action="store_true", help="also time a stock-box save (and restore the previous list)")
    args = ap.parse_args()
    symbols = [s for s in args.symbols.split(",") if s]
    worst = 0.0
    for name, port in SYSTEMS.items():
        print(f"\n=== {name} (port {port})")
        try:
            ms, n, html = get(port, "/")
        except Exception as exc:  # noqa: BLE001
            print(f"  NOT REACHABLE: {exc!r}")
            continue
        print(f"  page /                       {ms:7.0f} ms  {n/1024:6.1f} KB")
        assets = re.findall(rb'(?:src|href)="(/assets/[^"]+)"', html)
        tot = 0.0
        for a in assets:
            ms, n, _ = get(port, a.decode())
            tot += ms
            print(f"  asset {a.decode():34s} {ms:7.0f} ms  {n/1024:6.1f} KB")
        for p in ("/api/status", "/api/market_status", "/api/watchlist?mode=paper", "/api/trending?mode=paper", "/api/positions?mode=paper", "/api/trades?mode=paper&limit=50", "/api/overview"):
            try:
                ms, n, _ = get(port, p)
                worst = max(worst, ms)
                print(f"  {p:38s} {ms:7.0f} ms  {n/1024:6.1f} KB")
            except Exception as exc:  # noqa: BLE001
                print(f"  {p:38s} ERROR {exc!r}")
        for sym in symbols:
            for tf in TFS[name]:
                row = []
                for _ in range(2):
                    try:
                        ms, n, body = get(port, f"/api/candles?symbol={sym}&timeframe={tf}&limit=300&mode=paper")
                        d = json.loads(body)
                        row.append((ms, len(d.get("candles", [])), bool(d.get("stale"))))
                    except Exception as exc:  # noqa: BLE001
                        row.append((float("nan"), 0, repr(exc)))
                worst = max(worst, row[0][0] if row[0][0] == row[0][0] else 0)
                print(f"  candles {sym:10s} {tf:4s} cold {row[0][0]:7.0f} ms ({row[0][1]} bars{', STALE' if row[0][2] is True else ''})   warm {row[1][0]:6.0f} ms")
        if args.box:
            saved = json.loads(get(port, "/api/watchlist?mode=paper")[2]).get("symbols", [])
            ms, out = post(port, "/api/watchlist", {"mode": "paper", "symbols": saved})
            print(f"  box save (same list, {len(saved)} stocks) {ms:7.0f} ms -> process_running={out.get('process_running')}")
    print(f"\nslowest API call (excluding candles warm): {worst:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
