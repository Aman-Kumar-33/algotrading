"""Collect what every news / filing source says about each listed stock and save it per source and per stock (read-only; changes nothing live).

    python scripts/collect_news_sources.py                  # last ~2 days, writes reports/news_sources_<today>/
    python scripts/collect_news_sources.py --no-gdelt --no-yahoo

Sources (each is tried on its own; a failure is recorded in run_status.json and the others carry on):
  NSE        corporate announcements, board meetings, event calendar, insider trades, corporate actions   (exact symbols)
  Marketaux  Indian-entity news with a sentiment score per stock - Free plan = 25 requests / 3 articles each a day  (exact symbols)
  RSS        Economic Times, Mint, Business Standard, BusinessLine, Hindustan Times, Times of India, Investing.com, SEBI and RBI press releases
             (company NAMES only - matched with backend/selection/mentions.py, approximate)
  Google News  10 general queries, then one search per candidate stock (box, open positions, most-mentioned, every Nifty 100 name)
  Yahoo      per-ticker headline feed (sparse);  GDELT  (often answers HTTP 429 from one IP)
Known dead ends (kept out of the list): Moneycontrol RSS (stale since 2024), Financial Express (HTML, not RSS), BSE api.bseindia.com (403).

Output folder:  pool_all_covered.csv (one row per covered stock) | by_stock/<SYMBOL>.json | by_source/<source>.json + _raw_*.json | run_status.json | README.md
Coverage means "mentioned": a stock inside a "stocks to watch" list counts, and the news is not necessarily positive.  Name-matched rows are marked
`name-only (verify)`.  Times are IST; NSE filing times carry no zone and are IST.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd

from _bootstrap import init

from backend.core.clock import IST
from backend.core.config import ROOT, load_settings
from backend.data import watchlist
from backend.data.nse_client import NSEClient
from backend.selection import news as nws
from backend.selection.mentions import Matcher

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
NSE = "https://www.nseindia.com"
NSE_REF = NSE + "/companies-listing/corporate-filings-announcements"
SYSTEM_FILES = ("settings.yaml", "settings_sys3_exit4tf.yaml", "settings_sys5_mfi_bounce.yaml")
FEEDS = {
    "et_markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "et_stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "et_industry": "https://economictimes.indiatimes.com/industry/rssfeeds/13352306.cms",
    "et_latest": "https://economictimes.indiatimes.com/rssfeedsdefault.cms",
    "mint_markets": "https://www.livemint.com/rss/markets",
    "mint_companies": "https://www.livemint.com/rss/companies",
    "mint_news": "https://www.livemint.com/rss/news",
    "businessstandard_markets": "https://www.business-standard.com/rss/markets-106.rss",
    "businessstandard_companies": "https://www.business-standard.com/rss/companies-101.rss",
    "businessline_markets": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
    "businessline_companies": "https://www.thehindubusinessline.com/companies/feeder/default.rss",
    "hindustantimes_business": "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml",
    "toi_business": "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms",
    "investing_india_stocks": "https://in.investing.com/rss/news_25.rss",
    "sebi_press": "https://www.sebi.gov.in/sebirss.xml",
    "rbi_press": "https://rbi.org.in/pressreleases_rss.xml",
}
PUBLISHER_PREFIX = ("et_", "mint_", "businessline_", "businessstandard_")          # the feeds of one publisher overlap: an article is stored once
GENERAL_GOOGLE = ["stocks to watch", "shares surge NSE", "shares jump order win", "shares fall NSE", "block deal stake sale", "Q3 results profit shares",
                  "stock upgrade target price brokerage", "SEBI order company", "IPO listing NSE", "acquisition deal listed company India"]
# names the registered NSE name does not give: symbol -> (search phrase, regex a headline must match)
EVERYDAY = {"AMBUJACEM": ("Ambuja Cements", r"ambuja"), "CIPLA": ("Cipla", r"\bcipla\b"), "DRREDDY": ("Dr Reddy's", r"reddy"), "IRFC": ("IRFC", r"\birfc\b"),
            "JINDALSTEL": ("Jindal Steel", r"jindal steel"), "M&M": ("Mahindra & Mahindra", r"mahindra & mahindra|\bm&m\b|mahindra and mahindra"),
            "SIEMENS": ("Siemens Ltd", r"siemens(?! energy)"), "SOLARINDS": ("Solar Industries", r"solar industries"), "SUNPHARMA": ("Sun Pharma", r"sun pharma"),
            "TMCV": ("Tata Motors Commercial Vehicles", r"tmcv|commercial vehicle"), "VEDL": ("Vedanta", r"vedanta")}
NSE_PLAIN = ("nse_board_meetings", "nse_event_calendar", "nse_insider_trading", "nse_corporate_actions")       # event rows, not news


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-days", type=int, default=1, help="keep items from this many days before today's midnight (default 1 = yesterday onward)")
    ap.add_argument("--marketaux-requests", type=int, default=22, help="Marketaux request budget (Free plan = 25 a day; a saved response of the same day is reused)")
    ap.add_argument("--per-stock-max", type=int, default=130, help="per-stock Google / Yahoo searches for the box, positions and most-mentioned stocks, at most this many")
    ap.add_argument("--no-yahoo", action="store_true")
    ap.add_argument("--no-gdelt", action="store_true")
    ap.add_argument("--no-nifty100", action="store_true", help="do not add every Nifty 100 stock to the per-stock Google search")
    ap.add_argument("--out", default="", help="output folder (default reports/news_sources_<today>)")
    return ap.parse_args(argv)


def clean(t: str, n: int = 600) -> str:
    t = re.sub(r"<!\[CDATA\[|\]\]>", "", t or "")
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t)).strip()[:n]


def to_ist(ts) -> str | None:
    """'YYYY-MM-DD HH:MM' in IST.  A time with no zone (NSE filings) is IST; anything with a zone is converted."""
    try:
        t = pd.to_datetime(ts) if not isinstance(ts, pd.Timestamp) else ts
        t = t.tz_localize("Asia/Kolkata") if t.tzinfo is None else t.tz_convert("Asia/Kolkata")
        return t.strftime("%Y-%m-%d %H:%M")
    except Exception:  # noqa: BLE001
        return None


def http(url: str, headers: dict | None = None, timeout: float = 25) -> bytes:
    """GET with one retry: Google News and others answer 429 / 503 now and then when queried quickly."""
    for attempt in (0, 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})}), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if attempt or e.code not in (429, 503):
                raise
            time.sleep(4)
    raise RuntimeError("unreachable")


def parse_feed(raw: bytes):
    """(title, link, pubDate, description, outlet) of every <item>; falls back to a regex when the XML is not well formed."""
    try:
        root = ET.fromstring(raw)
        for it in root.iter("item"):
            src = it.find("source")
            yield (it.findtext("title") or "", it.findtext("link") or "", it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date") or "",
                   it.findtext("description") or "", src.text if src is not None and src.text else "")
        return
    except ET.ParseError:
        pass
    text = raw.decode("utf-8", "replace")
    for blk in re.findall(r"<item[ >].*?</item>", text, flags=re.S):
        def g(tag):
            m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", blk, flags=re.S)
            return m.group(1) if m else ""
        yield g("title"), g("link"), g("pubDate"), g("description"), g("source")


class Run:
    def __init__(self, args):
        self.args = args
        self.now = datetime.now(IST)
        self.day = self.now.date().isoformat()
        self.window_start = datetime(self.now.year, self.now.month, self.now.day, tzinfo=IST) - timedelta(days=args.window_days)
        self.out = Path(args.out) if args.out else ROOT / "reports" / f"news_sources_{self.day}"
        (self.out / "by_source").mkdir(parents=True, exist_ok=True)
        (self.out / "by_stock").mkdir(parents=True, exist_ok=True)
        self.items: dict[str, list[dict]] = defaultdict(list)
        self.status: dict[str, dict] = {}
        self.seen_links: dict[str, str] = {}
        self.nse = NSEClient()
        eq = self.nse.equity_list()
        self.names = dict(zip(eq["symbol"].astype(str), eq["name_of_company"].astype(str)))
        self.matcher = Matcher(self.names)

    # ---------------------------------------------------------------- helpers
    def log(self, *a):
        print(datetime.now(IST).strftime("%H:%M:%S"), *a, flush=True)

    def put(self, source, title, url="", published=None, summary="", symbols=None, outlet="", extra=None, match=None):
        self.items[source].append({"source": source, "title": clean(title, 300), "summary": clean(summary), "url": url,
                                   "published_ist": to_ist(published) if published else None, "outlet": outlet,
                                   "symbols": sorted(symbols or []), "match": match or {}, "extra": extra or {}})

    def done(self, source, ok, note=""):
        self.status[source] = {"ok": ok, "items": len(self.items.get(source, [])), "note": note}
        self.log("OK  " if ok else "FAIL", source, len(self.items.get(source, [])), note[:110])

    def recent(self, published_ist: str | None) -> bool:
        if not published_ist:
            return True
        return pd.Timestamp(published_ist).tz_localize("Asia/Kolkata") >= pd.Timestamp(self.window_start)

    def raw_dump(self, name: str, data) -> None:
        (self.out / "by_source" / f"_raw_{name}.json").write_text(json.dumps(data, ensure_ascii=False)[:20_000_000], encoding="utf-8")

    # ---------------------------------------------------------------- NSE
    def collect_nse(self):
        d0, d1 = self.window_start.date(), self.now.date()
        try:
            rows = self.nse.corporate_announcements(d0, d1)
            self.raw_dump("nse_announcements", rows)
            for r in rows:
                sym = str(r.get("symbol", "")).strip()
                if sym:
                    self.put("nse_announcements", f"{r.get('desc', '')}: {r.get('attchmntText', '')}", r.get("attchmntFile", ""), r.get("sort_date") or r.get("an_dt"),
                             r.get("voiceSummary") or "", [sym], "NSE", {"category": r.get("desc"), "industry": r.get("smIndustry"), "company": r.get("sm_name") or r.get("comp")},
                             {sym: "exact"})
            self.done("nse_announcements", True, f"{d0} to {d1}")
        except Exception as e:  # noqa: BLE001
            self.done("nse_announcements", False, repr(e))
        f, t = d0.strftime("%d-%m-%Y"), d1.strftime("%d-%m-%Y")
        for name, path, sym_keys, title_keys, date_keys in (
                ("nse_board_meetings", "/api/corporate-board-meetings?index=equities", ["bm_symbol", "symbol"], ["purpose", "bm_purpose", "bm_desc", "bm_date"], ["bm_date", "date"]),
                ("nse_event_calendar", "/api/event-calendar", ["symbol"], ["purpose", "bm_desc", "date"], ["date"]),
                ("nse_insider_trading", f"/api/corporates-pit?index=equities&from_date={f}&to_date={t}", ["symbol"], ["personCategory", "acqName", "tdpTransactionType", "secType", "secAcq", "secVal"], ["date", "acqfromDt"]),
                ("nse_corporate_actions", f"/api/corporates-corporateActions?index=equities&from_date={f}&to_date={t}", ["symbol"], ["subject", "series"], ["exDate", "recDate"])):
            try:
                data = self.nse._get(NSE + path, nse_api=True, referer=NSE_REF).json()
                rows = data if isinstance(data, list) else (data.get("data") or data.get("Table") or [])
                self.raw_dump(name, data)
                for r in rows:
                    if not isinstance(r, dict):
                        continue
                    sym = next((str(r[k]).strip() for k in sym_keys if r.get(k)), "")
                    if not sym:
                        continue
                    pub = next((r[k] for k in date_keys if r.get(k)), None)
                    try:
                        pub = pd.to_datetime(pub, dayfirst=True).strftime("%Y-%m-%d") if pub else None       # a date only: upcoming events, kept as they are
                    except Exception:  # noqa: BLE001
                        pass
                    self.items[name].append({"source": name, "title": clean(f"{sym}: " + " | ".join(str(r[k]) for k in title_keys if r.get(k)), 300), "summary": "", "url": "",
                                             "published_ist": pub, "outlet": "NSE", "symbols": [sym], "match": {sym: "exact"}, "extra": {k: r[k] for k in list(r)[:14]}})
                self.done(name, True)
            except Exception as e:  # noqa: BLE001
                self.done(name, False, repr(e))

    # ---------------------------------------------------------------- Marketaux
    def collect_marketaux(self):
        tok = nws.load_token(ROOT.parent / "env.txt")
        if not tok:
            return self.done("marketaux", False, "no token in env.txt (marketaux= / marketauxapi=) or MARKETAUX_API_TOKEN")
        cache = self.out / "by_source" / "_raw_marketaux_articles.json"
        if cache.exists():                                       # a rerun must not spend the daily quota again
            arts = json.loads(cache.read_text(encoding="utf-8"))
            self.log("marketaux: reusing the response saved earlier today", len(arts))
        else:
            try:
                arts = nws.fetch_india_news(tok, self.window_start, max_requests=self.args.marketaux_requests, pause=0.5)
            except Exception as e:  # noqa: BLE001
                return self.done("marketaux", False, repr(e)[:150])
            cache.write_text(json.dumps(arts, ensure_ascii=False), encoding="utf-8")
        for a in arts:
            syms, match, ents = [], {}, []
            for e in a.get("entities") or []:
                if (e.get("country") or "").lower() not in ("in", "india"):
                    continue
                s, kind = nws.normalise_symbol(e.get("symbol", "")), "exact"
                if s not in self.names:
                    s, kind = next(iter(self.matcher.match(e.get("name") or "")), ""), "name"
                if not s:
                    continue
                syms.append(s)
                match[s] = kind
                ents.append({"symbol": s, "name": e.get("name"), "sentiment": e.get("sentiment_score"), "match_score": e.get("match_score"),
                             "highlights": [clean(h.get("highlight", ""), 200) for h in (e.get("highlights") or [])[:2]]})
            self.put("marketaux", a.get("title", ""), a.get("url", ""), a.get("published_at"), a.get("description") or a.get("snippet") or "", syms, a.get("source", ""),
                     {"entities": ents, "sentiment_by_symbol": {x["symbol"]: x["sentiment"] for x in ents}}, match)
        self.done("marketaux", True, f"{len(arts)} articles (Free plan: 3 per request)")

    # ---------------------------------------------------------------- RSS / Google / Yahoo / GDELT
    def add_feed(self, source, raw, symbol_force=None, assume=None, accept=None):
        """Store the items of one feed.  symbol_force: keep only items whose text names that stock; assume: the feed is that stock's; accept: regex for the headline."""
        for title, link, pub, desc, outlet in parse_feed(raw):
            title = clean(title, 300)
            if not title or (accept and not re.search(accept, title, re.I)):
                continue
            when = to_ist(clean(pub, 80)) if pub else None
            if not self.recent(when):
                continue
            key = link or title
            if key in self.seen_links and self.seen_links[key] != source and source.startswith(PUBLISHER_PREFIX):
                continue
            self.seen_links[key] = source
            if assume:
                m = {assume: "exact"}
            elif accept:
                m = {symbol_force: "query-term"}
            else:
                m = self.matcher.match(title + ". " + clean(desc, 300))
                if symbol_force:
                    if symbol_force not in m:
                        continue
                    m = {symbol_force: m[symbol_force]}
            self.put(source, title, link, pub, desc, list(m), clean(outlet, 60), None, m)

    def collect_feeds(self):
        for name, url in FEEDS.items():
            try:
                self.add_feed(name, http(url))
                self.done(name, True)
            except Exception as e:  # noqa: BLE001
                self.done(name, False, f"{type(e).__name__}: {str(e)[:80]}")
            time.sleep(0.4)
        for q in GENERAL_GOOGLE:
            try:
                self.add_feed("google_news_general", http(f"https://news.google.com/rss/search?q={quote_plus(q + ' when:2d')}&hl=en-IN&gl=IN&ceid=IN:en"))
            except Exception as e:  # noqa: BLE001
                self.log("google general fail", q, type(e).__name__)
            time.sleep(1.0)
        self.done("google_news_general", bool(self.items["google_news_general"]), f"{len(GENERAL_GOOGLE)} queries")

    def candidates(self) -> list[str]:
        """Box + open positions first, then the most-mentioned stocks, then every Nifty 100 stock."""
        keep: list[str] = []
        for f in SYSTEM_FILES:
            try:
                s = load_settings(ROOT / "config" / f)
                keep += watchlist.load(s, "paper") or []
                raw = json.loads((s.paths.live_data / "state" / "open_positions_paper.json").read_text(encoding="utf-8"))
                keep += [p["symbol"] for p in (raw if isinstance(raw, list) else raw.get("positions", [])) if p.get("symbol")]
            except (OSError, ValueError, KeyError):
                pass
        weight: dict[str, int] = defaultdict(int)
        for src, its in self.items.items():
            for it in its:
                for s in it["symbols"]:
                    weight[s] += 1 if src == "nse_announcements" else 3
        top = [s for s, _ in sorted(weight.items(), key=lambda kv: -kv[1])]
        out = [s for s in dict.fromkeys(keep + top) if s in self.names][: self.args.per_stock_max]
        if not self.args.no_nifty100:
            try:
                out += [s for s in self.nse.index_constituents("ind_nifty100list.csv")["symbol"] if s in self.names and s not in out]
            except Exception as e:  # noqa: BLE001
                self.log("nifty100 list unavailable", repr(e)[:80])
        return list(dict.fromkeys(out + [s for s in EVERYDAY if s in self.names]))

    def collect_per_stock(self, cands: list[str]):
        self.log("per-stock candidates", len(cands))
        for s in cands:
            if s in EVERYDAY:
                phrase, accept = EVERYDAY[s]
            else:
                phrase, accept = " ".join(self.matcher.words[s][:3]) or s, None
            q = f'"{phrase}" (shares OR stock OR results OR order) when:2d'
            try:
                self.add_feed("google_news_stock", http(f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"), symbol_force=s, accept=accept)
            except Exception as e:  # noqa: BLE001
                self.log("google fail", s, type(e).__name__)
            time.sleep(1.0)
        seen, uniq = set(), []                                   # the same headline can come from several queries
        for it in self.items["google_news_stock"]:
            k = (tuple(it["symbols"]), it["title"])
            if k not in seen:
                seen.add(k)
                uniq.append(it)
        self.items["google_news_stock"] = uniq
        self.done("google_news_stock", bool(uniq), f"{len(cands)} stocks searched")
        if self.args.no_yahoo:
            return
        for s in cands[: self.args.per_stock_max]:
            try:
                self.add_feed("yahoo_finance", http(f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(s)}.NS&region=IN&lang=en-IN"), assume=s)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.4)
        self.done("yahoo_finance", True, "per-ticker feed; only items inside the window are kept")

    def collect_gdelt(self, cands: list[str]):
        ok_q, fails = 0, 0
        for s in cands[:25]:
            nm = " ".join(self.matcher.words[s][:3])
            url = f"https://api.gdeltproject.org/api/v2/doc/doc?query={quote_plus(chr(34) + nm + chr(34) + ' sourcecountry:IN')}&mode=artlist&format=json&maxrecords=8&timespan=2d"
            try:
                j = json.loads(http(url))
                ok_q += 1
                fails = 0
                for a in j.get("articles", []):
                    m = self.matcher.match(a.get("title", ""))
                    if s in m:
                        self.put("gdelt", a.get("title", ""), a.get("url", ""), pd.to_datetime(a.get("seendate"), format="%Y%m%dT%H%M%SZ", utc=True), "", [s], a.get("domain", ""), None, {s: m[s]})
            except Exception as e:  # noqa: BLE001
                fails += 1
                self.log("gdelt", s, type(e).__name__, str(e)[:50])
                if fails >= 3:
                    break
                time.sleep(15)
            time.sleep(6.5)
        self.done("gdelt", ok_q > 0, f"{ok_q} queries answered" + ("" if ok_q else " (HTTP 429: rate limited from this IP)"))

    # ---------------------------------------------------------------- output
    def write(self):
        held = set()
        for f in SYSTEM_FILES:
            try:
                s = load_settings(ROOT / "config" / f)
                held |= set(watchlist.load(s, "paper") or [])
                raw = json.loads((s.paths.live_data / "state" / "open_positions_paper.json").read_text(encoding="utf-8"))
                held |= {p["symbol"] for p in (raw if isinstance(raw, list) else raw.get("positions", []))}
            except (OSError, ValueError, KeyError):
                pass
        pool: dict[str, dict] = defaultdict(lambda: defaultdict(list))
        for src, its in self.items.items():
            (self.out / "by_source" / f"{src}.json").write_text(json.dumps({"source": src, "status": self.status.get(src), "count": len(its), "items": its}, ensure_ascii=False, indent=1), encoding="utf-8")
            for it in its:
                for s in it["symbols"]:
                    x = {k: v for k, v in it.items() if k not in ("symbols", "match")}
                    x["matched_as"] = it["match"].get(s, "exact")
                    if "sentiment_by_symbol" in (it.get("extra") or {}):
                        x["sentiment_for_this_stock"] = it["extra"]["sentiment_by_symbol"].get(s)
                    pool[s][src].append(x)
        srcs = sorted(self.items)
        news_kinds = [s for s in srcs if s not in NSE_PLAIN]
        rows = []
        for s, by in pool.items():
            (self.out / "by_stock" / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', s)}.json").write_text(json.dumps({"symbol": s, "company": self.names.get(s, ""), "sources": by}, ensure_ascii=False, indent=1), encoding="utf-8")
            allit = [i for v in by.values() for i in v]
            mx = [i["sentiment_for_this_stock"] for i in by.get("marketaux", []) if i.get("sentiment_for_this_stock") is not None]
            head = next((i["title"] for k in news_kinds if k != "nse_announcements" for i in sorted(by.get(k, []), key=lambda z: z.get("published_ist") or "", reverse=True)), "")
            if not head and by.get("nse_announcements"):
                head = by["nse_announcements"][0]["title"]
            row = {"symbol": s, "company": self.names.get(s, ""), "in_box_or_held": "Y" if s in held else "", "n_sources": len(by), "n_news_sources": sum(1 for k in by if k in news_kinds),
                   "n_items": len(allit), "sources": ";".join(sorted(by)), "match_quality": "name-only (verify)" if all(i["matched_as"] == "name" for i in allit) else "exact/ticker",
                   "marketaux_sentiment_mean": round(sum(mx) / len(mx), 3) if mx else "", "newest_item_ist": max((i["published_ist"] for i in allit if i.get("published_ist")), default=""),
                   "headline": head[:200]}
            for k in srcs:
                row[f"n_{k}"] = len(by.get(k, []))
            rows.append(row)
        rows.sort(key=lambda r: (-r["n_news_sources"], -r["n_sources"], -r["n_items"]))
        if rows:
            with (self.out / "pool_all_covered.csv").open("w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        for src, st in self.status.items():
            st["items"] = len(self.items.get(src, []))
        (self.out / "run_status.json").write_text(json.dumps({"run_at": self.now.isoformat(), "window_start": self.window_start.isoformat(), "status": self.status,
                                                              "items_without_a_stock": {s: sum(1 for i in its if not i["symbols"]) for s, its in self.items.items()},
                                                              "stocks_covered": len(rows)}, indent=1), encoding="utf-8")
        lines = [f"# News and filing coverage by stock - {self.day}\n", f"Run at {self.now:%Y-%m-%d %H:%M} IST; items published from {self.window_start:%Y-%m-%d} onward.  {len(rows)} stocks covered.\n",
                 "See the docstring of scripts/collect_news_sources.py for the method, the match rules and the limits.  Coverage = 'mentioned', not 'positive'.\n",
                 "| Source | Status | Items | Note |\n|---|---|---|---|"]
        lines += [f"| {k} | {'OK' if v['ok'] else 'NO DATA'} | {v['items']} | {v.get('note', '')[:140]} |" for k, v in sorted(self.status.items())]
        (self.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.log("DONE", len(rows), "stocks covered ->", self.out)


def main(argv=None) -> int:
    args = parse_args(argv)
    init("collect_news_sources")
    run = Run(args)
    run.collect_nse()
    run.collect_marketaux()
    run.collect_feeds()
    cands = run.candidates()
    run.collect_per_stock(cands)
    if not args.no_gdelt:
        run.collect_gdelt(cands)
    run.write()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
