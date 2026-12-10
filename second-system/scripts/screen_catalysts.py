"""Screen the last session's NSE filings for catalysts that could show up in the NEXT session's price (read-only; changes nothing live).

For every filing of an "event" kind (order win, buyback, approval, acquisition, capacity, credit upgrade ...) it works out
  * how big the event is next to the company (order / deal / buyback size as a % of market cap),
  * for a buyback: the offer price against the last close,
  * whether today's price already reacted (return, where in the day's range it closed, volume vs the last 10 days),
and writes reports/pool/catalyst_screen_<day>.csv, biggest-vs-company first.  The pool itself is a judgment made from this list
(config/pools/pool_<day>.json, applied with `build_pool.py --from-file`).

Needs the filings saved by scripts/collect_news_sources.py (reports/news_sources_<day>/by_source/nse_announcements.json).

    python scripts/collect_news_sources.py
    python scripts/screen_catalysts.py --since "2026-12-10 12:00"
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.selection import announcements as ann  # noqa: E402

EVENT_CLASSES = {"order_win", "pr_order", "buyback", "approval", "acquisition", "capacity", "credit_upgrade", "agreement", "press_release", "results"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", help="folder reports/news_sources_<day> (default: the newest)")
    ap.add_argument("--since", default=None, help="only filings made at or after this IST time, e.g. '2026-12-10 12:00' (default: everything saved)")
    ap.add_argument("--min-pct", type=float, default=0.0, help="only events at least this % of market cap (events with no size are kept when 0)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    reports = ROOT / "reports"
    folder = reports / f"news_sources_{args.day}" if args.day else max(reports.glob("news_sources_*"), key=lambda p: p.name, default=None)
    if folder is None or not (folder / "by_source" / "nse_announcements.json").exists():
        print("no saved filings - run scripts/collect_news_sources.py first")
        return 1
    rows = json.loads((folder / "by_source" / "nse_announcements.json").read_text(encoding="utf-8"))["items"]
    events = []
    for it in rows:
        when = it.get("published_ist") or ""
        if args.since and when < args.since:
            continue
        sym = it["symbols"][0]
        text = it["title"].split(": ", 1)[-1]
        summ = it.get("summary") or ""
        e = ann.classify(sym, datetime.now(), (it.get("extra") or {}).get("category") or "", text, summ)
        if e.veto or e.cls not in EVENT_CLASSES:
            continue
        body = f"{text} {summ}"
        size = ann.event_size_crore(body)
        events.append({"symbol": sym, "filed_ist": when, "cls": e.cls, "category": (it.get("extra") or {}).get("category"), "size_crore": size,
                       "buyback_price": ann.buyback_price(summ) if e.cls == "buyback" else None, "text": (summ or text)[:230]})
    if not events:
        print("no events in the window")
        return 0
    df = pd.DataFrame(events)
    syms = sorted(df["symbol"].unique())
    import yfinance as yf
    px = yf.download([s + ".NS" for s in syms], period="12d", interval="1d", group_by="ticker", progress=False, auto_adjust=False, threads=True)
    info: dict[str, dict] = {}
    for s in syms:
        try:
            t = px[s + ".NS"].dropna(subset=["Close"])
            c, h, l, v = t["Close"], t["High"], t["Low"], t["Volume"]
            try:
                mcap = float(yf.Ticker(s + ".NS").fast_info["market_cap"]) / 1e7
            except Exception:  # noqa: BLE001
                mcap = None
            info[s] = {"close": float(c.iloc[-1]), "ret_pct": (c.iloc[-1] / c.iloc[-2] - 1) * 100, "ret5_pct": (c.iloc[-1] / c.iloc[-6] - 1) * 100 if len(c) > 6 else None,
                       "close_in_range": (c.iloc[-1] - l.iloc[-1]) / max(h.iloc[-1] - l.iloc[-1], 1e-9), "vol_x": v.iloc[-1] / max(v.iloc[:-1].tail(10).mean(), 1), "mcap_crore": mcap,
                       "bar": str(t.index[-1].date())}
        except Exception:  # noqa: BLE001
            info[s] = {}
    for col in ("close", "ret_pct", "ret5_pct", "close_in_range", "vol_x", "mcap_crore", "bar"):
        df[col] = df["symbol"].map(lambda s, c=col: info.get(s, {}).get(c))
    df["size_pct_mcap"] = (df["size_crore"] / df["mcap_crore"] * 100).round(2)
    df["buyback_premium_pct"] = ((df["buyback_price"] / df["close"] - 1) * 100).round(1)
    df = df.sort_values(["size_pct_mcap", "buyback_premium_pct"], ascending=False, na_position="last")
    if args.min_pct:
        df = df[df["size_pct_mcap"].fillna(0) >= args.min_pct]
    out = reports / "pool" / f"catalyst_screen_{(args.day or folder.name.split('_')[-1])}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(2).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} events from {df['symbol'].nunique()} stocks -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
