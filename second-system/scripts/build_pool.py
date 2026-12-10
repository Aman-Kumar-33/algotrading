"""Pre-market stock pool for the next session.  The flow (user's diagram):

    NSE announcements | Marketaux news | daily price + volume   ->  collection / cleaning / validation  ->  technical analysis + news analysis
        ->  100-point ranking  ->  preliminary pool of 20-30 stocks (rerun at 08:45 with the overnight filings and news)

    python scripts/build_pool.py                      # pool for the next trading day, writes reports/pool/pool_for_<day>.csv/.json, changes nothing live
    python scripts/build_pool.py --top 30 --apply     # ... and save the top N into the stock boxes of all 3 systems (old boxes are backed up first)
    python scripts/build_pool.py --from-file config/pools/pool_2026-12-11.json --apply
                                                      # a hand-curated catalyst pool (see scripts/screen_catalysts.py and docs/pool_engine.md): no scoring, just
                                                      # the file's symbols, applied the same way

Score (100):  previous-day momentum 15 | volume strength 15 | volatility (ATR) 10 | MACD / RSI / EMA 15 | corporate announcements 20 |
news sentiment and impact 10 | sector and global strength 10 | breakout potential 5.      See backend/selection/*.py for every formula.
A stock that fails the tradability gate (price >= Rs 30, 20-day turnover >= Rs 5 cr, 20-day range >= 1.2%, not locked at a limit) or has a negative
"veto" filing (default, insolvency, fraud, SEBI action, auditor / CFO resignation, rating downgrade ...) is never in the pool.

Honest status: the weights are the user's, the shapes inside them are documented priors; a 10-week check (see CHANGELOG / the v8 notes) found no
statistically solid next-day edge in the score, so the pool is a screen for liquid, active, catalyst-bearing names, not a forecast.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from _bootstrap import init

from backend.core.config import ROOT, load_settings
from backend.data import watchlist
from backend.data.market_calendar import MarketCalendar
from backend.data.nse_client import NSEClient
from backend.selection import announcements as ann
from backend.selection import news as nws
from backend.selection import technicals as tech
from backend.selection.daily_data import load_daily, load_indices

IST = timezone(timedelta(hours=5, minutes=30))
REP = ROOT / "reports" / "pool"
SYSTEM_FILES = {"MACD Baseline": "settings.yaml", "Sys3": "settings_sys3_exit4tf.yaml", "Sys5": "settings_sys5_mfi_bounce.yaml"}
UNIVERSE_CSV = ROOT.parent / "backtest_data" / "universe" / "nifty500.csv"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--for", dest="for_day", help="session the pool is for (default: the next trading day)")
    ap.add_argument("--top", type=int, default=30, help="pool size (20-30 in the flow)")
    ap.add_argument("--apply", action="store_true", help="save the pool into the stock boxes of all 3 systems (backs the old boxes up)")
    ap.add_argument("--allow-stale", action="store_true", help="score the newest complete daily bar even if it is older than the last session")
    ap.add_argument("--max-per-industry", type=int, default=5, help="at most this many stocks of one industry (the IT index alone can fill a pool)")
    ap.add_argument("--explain", default="", help="comma-separated symbols: print their full score breakdown and rank, then continue")
    ap.add_argument("--keep", default="", help="comma-separated symbols to force into the pool (a judgment call; they must still pass the tradability and veto gates)")
    ap.add_argument("--drop", default="", help="comma-separated symbols to keep out of the pool (a judgment call, e.g. a blow-off day)")
    ap.add_argument("--max-age-hours", type=float, default=4.0, help="reuse cached daily bars younger than this")
    ap.add_argument("--news-requests", type=int, default=20, help="Marketaux request budget for this run (free plan = 25 a day)")
    ap.add_argument("--ann-days", type=int, default=6, help="how many sessions of announcements to read")
    ap.add_argument("--from-file", default="", help="use the symbols of a curated pool file (JSON with a `picks` list, see config/pools/) instead of scoring")
    return ap.parse_args(argv)


def load_boxes() -> dict:
    boxes = {}
    for label, f in SYSTEM_FILES.items():
        s = load_settings(ROOT / "config" / f)
        boxes[label] = (s, watchlist.load(s, "paper") or [])
    return boxes


def apply_pool(symbols: list[str], target, boxes: dict) -> None:
    """Save `symbols` as the stock box of every system; each old box is backed up once per target day (backups_pool/)."""
    stamp = str(target)
    for label, (s, old) in boxes.items():
        bak = ROOT / "backups_pool" / f"{label.replace(' ', '_').lower()}_watchlist_before_pool_{stamp}.json"
        bak.parent.mkdir(exist_ok=True)
        if not bak.exists():
            bak.write_text(json.dumps({"symbols": old}), encoding="utf-8")
        new = watchlist.save(s, "paper", list(symbols))
        print(f"{label}: box saved ({len(new)} stocks); previous box backed up to {bak.name}")


def pool_from_file(args) -> int:
    """A curated pool: the symbols of the file, in its order.  Nothing is scored here - the judgment (and the reasons) are in the file."""
    spec = json.loads(Path(args.from_file).read_text(encoding="utf-8"))
    picks = spec["picks"]
    target = date.fromisoformat(args.for_day or spec["for"])
    symbols = list(dict.fromkeys(p["symbol"].strip().upper() for p in picks))
    REP.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(picks)
    df.insert(0, "rank", range(1, len(df) + 1))
    df.to_csv(REP / f"pool_for_{target}.csv", index=False, encoding="utf-8-sig")
    (REP / f"pool_for_{target}.json").write_text(json.dumps({"for": str(target), "source": str(args.from_file), "symbols": symbols}), encoding="utf-8")
    print(f"curated pool for {target}: {len(symbols)} stocks")
    for p in picks:
        print(f"  {p.get('tier', '?'):2s} {p['symbol']:11s} {p.get('catalyst', '')[:110]}")
    if args.apply:
        apply_pool(symbols, target, load_boxes())
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    settings, log = init("build_pool")
    if args.from_file:
        return pool_from_file(args)
    cal = MarketCalendar.from_settings(settings)
    now = datetime.now(IST)
    today = now.date()
    last_done = today if (cal.is_trading_day(today) and now.time() >= cal.close_t) else cal.previous_trading_day(today if cal.is_trading_day(today) else today + timedelta(days=1))
    target = date.fromisoformat(args.for_day) if args.for_day else cal.next_trading_day(last_done)
    REP.mkdir(parents=True, exist_ok=True)
    print(f"pool for {target}  (last completed session {last_done}, now {now:%Y-%m-%d %H:%M} IST)")

    uni = pd.read_csv(UNIVERSE_CSV)
    industry = dict(zip(uni["symbol"], uni["industry"]))
    names = dict(zip(uni["symbol"], uni["company"]))
    boxes = load_boxes()

    # 1. NSE announcements (cached per finished day; today re-fetched)
    client = NSEClient()
    sessions_all = cal.trading_days(last_done - timedelta(days=args.ann_days * 2 + 4), last_done)
    sessions = sessions_all[-args.ann_days:]
    rows = ann.load_range(client, sessions[0], today if now.time() >= cal.close_t or today > last_done else last_done, REP / "cache", today)
    events = ann.rows_to_events(rows, IST)
    for r in rows:
        if r.get("symbol") and r.get("smIndustry") and r["symbol"] not in industry:
            industry[r["symbol"]] = r["smIndustry"]
    cutoff = datetime.combine(target, datetime.min.time(), tzinfo=IST).replace(hour=8, minute=45) if target > today else now
    events = [e for e in events if e.ts <= max(cutoff, now)]
    ann_df = ann.score_events(events, sessions)
    print(f"announcements: {len(rows)} rows, {len(events)} classified, {int((ann_df['ann_points'] > 0).sum())} stocks with a live positive filing, "
          f"{int(ann_df['ann_veto'].sum())} vetoed")

    # 2. daily price + volume for the universe (+ every stock with a positive filing + today's boxes)
    syms = list(dict.fromkeys(list(uni["symbol"]) + [s for _, b in boxes.values() for s in b] + list(ann_df.index[ann_df["ann_points"] > 0])))
    frames = load_daily(syms, REP / "daily_cache.pkl", max_age_hours=args.max_age_hours)
    p = tech.panels(frames)
    p = {k: v.loc[: pd.Timestamp(last_done)] for k, v in p.items()}          # never score a session that is still running
    D = p["C"].index[-1]
    if D.date() != last_done and not args.allow_stale:
        print(f"ABORT: the newest complete daily bar is {D.date()} but the last session was {last_done} (the data source has not finished that day). "
              f"Retry later, or pass --allow-stale to score the older bar knowingly.")
        return 2
    comp = tech.component_points(p)
    ok = tech.tradable(p).loc[D]
    idx = load_indices(REP / "index_cache.pkl", max_age_hours=args.max_age_hours)
    cols = list(p["C"].columns)
    sec, glb, sec1d = tech.sector_points(idx, industry, cols, D)

    # 3. news (Marketaux, else the NewsAPI tier file) and the score table
    token = nws.load_token(ROOT.parent / "env.txt")
    if token:
        try:
            arts = nws.fetch_india_news(token, datetime.now(timezone.utc) - timedelta(hours=30), max_requests=args.news_requests)
            news_df = nws.entity_sentiment(arts, set(cols), names)
            print(f"Marketaux: {len(arts)} articles -> {len(news_df)} stocks with sentiment")
        except nws.MarketauxError as exc:
            print(f"Marketaux unavailable ({exc}); falling back to the NewsAPI tier file")
            news_df = nws.newsapi_fallback(ROOT / "reports", target.isoformat())
    else:
        print("Marketaux: no token (add `marketaux=<key>` to env.txt); falling back to the NewsAPI tier file")
        news_df = nws.newsapi_fallback(ROOT / "reports", target.isoformat())

    tab = pd.DataFrame({k: comp[k].loc[D] for k in ("momentum", "volume", "atr", "trend", "breakout")})
    tab["sector"], tab["global"] = sec.reindex(cols), glb.reindex(cols)
    tab = tab.join(ann_df, how="left")
    tab["ann_points"] = tab["ann_points"].fillna(0.0)
    tab["ann_veto"] = tab["ann_veto"].fillna(False).astype(bool)
    tab = tab.join(news_df, how="left")
    tab["news_points"] = [nws.news_points(s, n) if pd.notna(s) else 0.0 for s, n in zip(tab["news_sentiment"], tab["news_n"].fillna(0))]
    tab["score"] = tab[["momentum", "volume", "atr", "trend", "breakout", "sector", "global", "ann_points", "news_points"]].sum(axis=1).round(2)
    tab["tradable"] = ok.reindex(tab.index).fillna(False)
    tab["ret1%"] = (comp["ret1"].loc[D] * 100).round(2)
    tab["rvol"] = comp["rvol"].loc[D].round(2)
    tab["atr%"] = (comp["atrp"].loc[D] * 100).round(2)
    tab["rsi"] = comp["rsi"].loc[D].round(1)
    tab["close"] = p["C"].loc[D]
    tab["industry"] = pd.Series(industry).reindex(tab.index)
    tab["in_box"] = tab.index.isin([s for _, b in boxes.values() for s in b])
    tab["news_veto"] = tab["news_sentiment"].fillna(0.0) <= -0.5                      # clearly negative news keeps a stock out, like a negative filing
    pool_ok = tab[tab["tradable"] & ~tab["ann_veto"] & ~tab["news_veto"] & tab["score"].notna()].sort_values("score", ascending=False)
    for k in [x.strip().upper() for x in args.explain.split(",") if x.strip()]:
        if k not in tab.index:
            print(f"EXPLAIN {k}: no daily data")
            continue
        r = tab.loc[k]
        rank = int((pool_ok["score"] > r["score"]).sum()) + 1 if (bool(r["tradable"]) and not bool(r["ann_veto"]) and not bool(r["news_veto"])) else None
        gates = [n for n, bad in (("not tradable (price/turnover/range/limit)", not bool(r["tradable"])), ("negative filing", bool(r["ann_veto"])), ("negative news", bool(r["news_veto"]))) if bad]
        blocked = ("BLOCKED: " + ", ".join(gates)) if gates else ""
        print(f"EXPLAIN {k}: score {r['score']:.1f}  rank {rank if rank else '-'} of {len(pool_ok)}  {blocked}")
        print(f"   momentum {r['momentum']:.1f} volume {r['volume']:.1f} atr {r['atr']:.1f} trend {r['trend']:.1f} breakout {r['breakout']:.1f} sector {r['sector']:.1f} "
              f"global {r['global']:.1f} ann {r['ann_points']:.1f} ({r['ann_class']}) news {r['news_points']:.1f}  | ret1 {r['ret1%']}% rvol {r['rvol']} atr% {r['atr%']} rsi {r['rsi']}  {r['industry']}")
        print(f"   filing: {str(r['ann_text'])[:160]}")
    drops = {x.strip().upper() for x in args.drop.split(",") if x.strip()}
    keeps = [k for k in dict.fromkeys(x.strip().upper() for x in args.keep.split(",") if x.strip())
             if k in tab.index and bool(tab.loc[k, "tradable"]) and not bool(tab.loc[k, "ann_veto"]) and not bool(tab.loc[k, "news_veto"])]
    picked, per = [], {}
    for sym, row in pool_ok.iterrows():                       # engine picks fill whatever room the forced keeps leave
        if sym in drops or sym in keeps:
            continue
        ind = row["industry"] if isinstance(row["industry"], str) else "?"
        if per.get(ind, 0) >= args.max_per_industry:
            continue
        per[ind] = per.get(ind, 0) + 1
        picked.append(sym)
        if len(picked) >= args.top - len(keeps):
            break
    pool = pd.concat([pool_ok.loc[picked], tab.loc[keeps]]) if keeps else pool_ok.loc[picked].copy()
    pool = pool.sort_values("score", ascending=False)
    pool.insert(0, "rank", range(1, len(pool) + 1))
    pool["forced_keep"] = pool.index.isin(keeps)
    out = REP / f"pool_for_{target}.csv"
    pool.to_csv(out, encoding="utf-8-sig")
    (REP / f"pool_for_{target}.json").write_text(json.dumps({"for": str(target), "built": now.isoformat(timespec="seconds"), "symbols": list(pool.index)}), encoding="utf-8")
    pool_ok.head(120).to_csv(REP / f"ranking_for_{target}.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    show = ["rank", "score", "momentum", "volume", "atr", "trend", "breakout", "sector", "global", "ann_points", "news_points", "ann_class", "ret1%", "rvol", "in_box"]
    print(pool[show].round(1).to_string())
    print("\nPOOL:", ",".join(pool.index), f"\nsaved {out}")

    if args.apply:
        apply_pool(list(pool.index), target, boxes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
