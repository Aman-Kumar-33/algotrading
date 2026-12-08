"""News pool for the next trading session: pull Indian market news from NewsAPI, map every article to the NSE-listed company it is about
(whole NSE equity list, not just NIFTY 500), score the catalyst, and write a ranked pool.

Research tool only: it writes to reports/ and never touches the live fleet state (data/state/*).

NewsAPI Developer plan facts this is built around (https://newsapi.org/docs, /pricing, confirmed against the live key):
  * 100 requests / day, articles are delayed ~24 h, history 1 month, max 100 results PER QUERY (page 2 -> maximumResultsReached).
  * so it is impossible to query company by company (2,000+ names).  Instead: a handful of broad "event" queries on Indian business domains,
    time windows split until each returns <= 100 articles, then companies are matched locally against the full NSE list.
  * Developer plan is licensed for development / testing only, not production - a live deployment needs the paid plan.

Usage:  python scripts/news_pool.py [--for 2026-12-07] [--days 6] [--max-requests 70] [--offline]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]                 # second-system
REP = ROOT / "reports"
CACHE = REP / "news_cache"
ENV_FILE = ROOT.parent / "env.txt"
API = "https://newsapi.org/v2/everything"
EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
IST = timezone(timedelta(hours=5, minutes=30))
HARD_CAP = 90                                              # never go past this many requests per UTC day (plan limit is 100)

DOMAINS = ",".join([
    "economictimes.com", "economictimes.indiatimes.com", "moneycontrol.com", "business-standard.com", "livemint.com", "thehindubusinessline.com",
    "financialexpress.com", "ndtvprofit.com", "cnbctv18.com", "zeebiz.com", "businesstoday.in", "indiatoday.in", "news18.com",
    "hindustantimes.com", "timesofindia.indiatimes.com", "thehindu.com", "indianexpress.com", "theprint.in", "reuters.com",
    "tradebrains.in", "investing.com", "marketscreener.com", "scanx.trade", "equitypandit.com"])

# broad event buckets (each <= 500 chars).  A company is found from the TEXT of the hit, not from the query.
BUCKETS = {
    "results": '(shares OR stock OR stocks) AND (profit OR "net loss" OR earnings OR results OR "Q2" OR "Q3" OR revenue OR EBITDA OR PAT)',
    "orders": '(shares OR stock OR stocks) AND ("order win" OR "bags order" OR "wins order" OR "secures order" OR "order worth" OR contract OR "letter of award" OR "work order")',
    "deals": '(shares OR stock OR stocks) AND ("block deal" OR "bulk deal" OR "stake" OR acquisition OR acquire OR merger OR "open offer" OR demerger OR "buyback" OR "preferential")',
    "brokerage": '(shares OR stock OR stocks) AND (upgrade OR downgrade OR "target price" OR "buy rating" OR "sell rating" OR brokerage OR "initiates coverage" OR Jefferies OR Motilal OR Nomura OR Macquarie)',
    "corp": '(shares OR stock OR stocks) AND (dividend OR bonus OR "stock split" OR "rights issue" OR QIP OR IPO OR "record date" OR "ex-date" OR listing OR "fund raise")',
    "regulatory": '(shares OR stock OR stocks) AND (SEBI OR "ED raid" OR fraud OR penalty OR probe OR NCLT OR insolvency OR default OR resigns OR "USFDA" OR "Form 483" OR approval)',
    "movers": '(shares OR stock OR stocks) AND ("upper circuit" OR "lower circuit" OR "52-week high" OR "52-week low" OR surge OR plunge OR jumps OR tumbles OR rally OR "stocks to watch" OR "stocks in news")',
    # no domain restriction: the Developer index carries Economic Times / Times of India under other domains, noise is removed by the NSE-name match
    "wide_events": ('(NSE OR BSE OR Sensex OR Nifty OR "Dalal Street" OR "crore") AND (shares OR stock) AND (order OR profit OR approval OR upgrade OR stake OR acquisition OR surge OR plunge OR results OR dividend OR IPO)', False),
    "wide_crore": ('("NSE-listed" OR "BSE-listed" OR "Rs crore" OR "crore order" OR "stock in focus" OR "stocks in focus" OR "stocks to buy" OR "stocks to watch") AND (shares OR stock OR order OR profit)', False),
    "smallmid": '(smallcap OR midcap OR "small-cap" OR "mid-cap" OR microcap OR penny) AND (shares OR stock OR stocks) AND (surge OR jump OR order OR profit OR upper)',
}

# ------------------------------------------------------------------ scoring vocabulary (title + description, lower case)
POS = [(r"order win|bags? (an )?order|wins? (an )?order|secures? (an )?order|order worth|bags? contract|wins? contract|letter of (award|intent)|work order|order inflow", 3.0, "order"),
       (r"record (profit|revenue|sales|quarter)|profit (jumps?|surges?|soars?|rises?|climbs?|up |grows?|doubles?)|net profit (rises?|jumps?|up|grows?)|pat (rises?|jumps?|up)|"
        r"revenue (jumps?|rises?|grows?|surges?)|turns? (profitable|to profit)|swings? to profit|beats? (street )?estimates|above estimates|ahead of estimates|strong (q[1-4]|results|numbers)", 2.5, "results+"),
       (r"upgrade[sd]?|buy rating|raises? (the )?target|target (price )?(raised|hiked)|initiates? coverage with (a )?buy|outperform|overweight|top pick", 2.0, "brokerage+"),
       (r"(usfda|fda|dcgi|cci|sebi|rbi|cdsco|ema) (approval|nod|clearance)|(receives?|gets?|secures?|wins?) (\w+ )?(approval|nod|clearance)|clears? (usfda|inspection)|\beir\b", 2.0, "approval"),
       (r"dividend|bonus (issue|shares)|stock split|buy ?back", 1.5, "corp action"),
       (r"acquires?|acquisition of|to acquire|stake (buy|acquisition)|open offer|strategic investment|partnership|tie-?up|joint venture", 1.0, "deal"),
       (r"upper circuit|52-week high|all-time high|record high|hits? (new )?high|surges?|jumps?|soars?|rall(y|ies)|gains?", 0.0, "price+")]     # a price move already happened: tagged, not counted as a catalyst
NEG = [(r"net loss|loss widens|losses widen|slips? to (a )?loss|swings? to (a )?loss|profit (falls?|drops?|declines?|slumps?|plunges?|dips?|down )|net profit (falls?|drops?|declines?|down)|"
        r"revenue (falls?|declines?|drops?)|misses? (street )?estimates|below estimates|weak (q[1-4]|results|numbers)|disappoint", -2.5, "results-"),
       (r"downgrade[sd]?|sell rating|cuts? (the )?target|target (price )?(cut|slashed|lowered)|underperform|underweight|reduce rating", -2.0, "brokerage-"),
       (r"sebi (order|probe|notice|bans?|penal)|ed (raid|probe|searches)|income tax (raid|search)|fraud|penalty|fined|default(s|ed)?|insolvency|nclt|bankruptcy|"
        r"resigns?|resignation|auditor|pledge|show[- ]cause|usfda (warning|observations?)|form 483|import alert|recall|shutdown|fire at|plant (closure|shut)|probe", -3.0, "regulatory/risk"),
       (r"lower circuit|52-week low|plunges?|tumbles?|slumps?|crash(es)?|sinks?|falls?|drops?|declines?|slips?", 0.0, "price-")]
NEUTRAL_EVENTS = [(r"block deal|bulk deal", "block/bulk deal"), (r"\bipo\b|listing|rights issue|qip|fund ?raise", "issue/listing"), (r"stocks? to watch|stocks? in news|stocks? in focus", "listicle")]

# words that look like a company but are not (single-token aliases and ALL-CAPS symbols)
ALIAS_STOP = set("""india indian bank power steel global gold sun star rain sky time hind bharat national nation vision pearl apex omega alpha delta eagle spice sigma orient prime royal grand super
century universal reliable shakti sagar excel emerge action ganesh sanghi surya shree sri new first one all asia asian union united general standard premier ideal modern classic
crown diamond silver metro city west east north south central indo euro intl international industries industry industrial limited ltd company corporation enterprises ventures
trading services technologies systems solutions finance financial capital investments holdings infra infrastructure energy foods pharma labs chemicals cement textiles motors auto
paper plastics healthcare health media entertainment securities insurance housing realty developers projects engineering""".split())
ALIAS_STOP |= {"persistent", "reliable", "take", "central"}
SYM_STOP = set("""NSE BSE IPO GDP RBI SEBI ETF FII DII USA CEO CFO AGM EPS PAT NIFTY SENSEX FMCG GST INDIA BANK GOLD POWER STEEL NEW ONE ALL FOR THE AND ARE NOT BUY SELL HOLD CALL PUT LTD INR USD
EBITDA IRDAI UPI EV AI LNG LPG FDI FPI NPA NCLT QIP MSME PSU CPSE OPEC FOMC CPI WPI PMI IIP RERA ITR TDS MAN TOP NET GAIN HIGH LOW LIFE TIME GAS OIL MID BIG ACE AIR SKY SUN TECH MAX""".split())
TRAIL = set("""limited ltd industries industry technologies technology solutions services corporation corp company enterprises india private pvt infra infrastructure projects systems global
laboratories labs pharmaceuticals pharmaceutical pharma lifesciences life sciences healthcare finance financial finserv holdings investments international intl ventures trading chemicals
engineering and the of""".split())
SYM3_OK = {"TCS", "SBI", "ITC", "BEL", "HAL", "IOC", "LIC", "NTPC", "ONGC", "BHEL", "SAIL", "DLF", "GAIL", "NMDC", "IRCTC", "IRFC", "PFC", "REC", "HUL", "L&T", "M&M"}
MANUAL = {"tcs": "TCS", "sbi": "SBIN", "state bank of india": "SBIN", "l&t": "LT", "larsen and toubro": "LT", "m&m": "M&M", "mahindra and mahindra": "M&M", "hul": "HINDUNILVR",
          "hindustan unilever": "HINDUNILVR", "zomato": "ETERNAL", "eternal": "ETERNAL", "maruti suzuki": "MARUTI", "sun pharma": "SUNPHARMA", "sun pharmaceutical": "SUNPHARMA",
          "bajaj finance": "BAJFINANCE", "bajaj finserv": "BAJAJFINSV", "bajaj auto": "BAJAJ-AUTO", "hdfc bank": "HDFCBANK", "icici bank": "ICICIBANK", "axis bank": "AXISBANK",
          "kotak mahindra bank": "KOTAKBANK", "kotak bank": "KOTAKBANK", "reliance industries": "RELIANCE", "ril": "RELIANCE", "infosys": "INFY", "tata consultancy services": "TCS",
          "oil and natural gas corporation": "ONGC", "power grid": "POWERGRID", "indusind bank": "INDUSINDBK", "dr reddys": "DRREDDY", "dr reddy": "DRREDDY", "hero motocorp": "HEROMOTOCO",
          "tata motors": "TATAMOTORS", "adani enterprises": "ADANIENT", "adani ports": "ADANIPORTS", "jsw steel": "JSWSTEEL", "tata steel": "TATASTEEL", "wipro": "WIPRO",
          "hcl tech": "HCLTECH", "hcltech": "HCLTECH", "tech mahindra": "TECHM", "nestle india": "NESTLEIND", "asian paints": "ASIANPAINT", "ultratech cement": "ULTRACEMCO",
          "eicher motors": "EICHERMOT", "indigo": "INDIGO", "interglobe aviation": "INDIGO", "paytm": "PAYTM", "one 97 communications": "PAYTM", "lic": "LICI", "life insurance corporation": "LICI"}


# ------------------------------------------------------------------ key + request budget
def load_key() -> str:
    for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\s*newsapi\s*[=:]\s*\"?([^\"\s]+)", line, re.I)
        if m:
            return m.group(1)
    raise SystemExit("no 'newsapi' entry in env.txt")


def _usage_path() -> Path:
    return CACHE / "_usage.json"


def used_today() -> int:
    try:
        u = json.loads(_usage_path().read_text())
        return int(u.get("n", 0)) if u.get("utc_date") == datetime.now(timezone.utc).date().isoformat() else 0
    except (OSError, ValueError):
        return 0


def _bump():
    CACHE.mkdir(parents=True, exist_ok=True)
    _usage_path().write_text(json.dumps({"utc_date": datetime.now(timezone.utc).date().isoformat(), "n": used_today() + 1}))


class Budget(Exception):
    pass


def fetch(key: str, params: dict, offline: bool, max_requests: int) -> dict:
    """One NewsAPI call, cached on disk by its parameters (a repeat costs nothing)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    f = CACHE / f"q_{h}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    if offline:
        raise Budget("offline: not cached")
    if used_today() >= min(max_requests, HARD_CAP):
        raise Budget(f"request budget reached ({used_today()})")
    r = requests.get(API, params=params, headers={"X-Api-Key": key, "User-Agent": "algo-research"}, timeout=40)
    _bump()
    j = r.json()
    if j.get("status") != "ok":
        if j.get("code") in ("rateLimited", "apiKeyExhausted"):
            raise Budget(f"{j.get('code')}: {j.get('message')}")
        raise RuntimeError(f"NewsAPI {r.status_code} {j.get('code')}: {j.get('message')}")
    j["_params"] = {k: v for k, v in params.items()}
    f.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    return j


def fetch_window(key, q, t0, t1, offline, max_requests, depth=0, min_hours=4.0, use_domains=True):
    """Fetch [t0, t1) for a bucket; if the plan's 100-result ceiling is hit, split the window in half and recurse so nothing is silently cut."""
    p = {"q": q, "language": "en", "sortBy": "publishedAt", "pageSize": 100, "from": t0.strftime("%Y-%m-%dT%H:%M:%S"), "to": t1.strftime("%Y-%m-%dT%H:%M:%S")}
    if use_domains:
        p["domains"] = DOMAINS
    j = fetch(key, p, offline, max_requests)
    got = j.get("articles", [])
    hours = (t1 - t0).total_seconds() / 3600
    if j.get("totalResults", 0) > len(got) and hours > min_hours:
        mid = t0 + (t1 - t0) / 2
        return (fetch_window(key, q, t0, mid, offline, max_requests, depth + 1, min_hours, use_domains)
                + fetch_window(key, q, mid, t1, offline, max_requests, depth + 1, min_hours, use_domains))
    return [(got, j.get("totalResults", 0), p)]


# ------------------------------------------------------------------ universe + matching
def norm(s: str) -> str:
    s = s.lower().replace("’", "").replace("'", "").replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_universe() -> pd.DataFrame:
    f = CACHE / "EQUITY_L.csv"
    if not f.exists() or time.time() - f.stat().st_mtime > 7 * 86400:
        r = requests.get(EQUITY_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=40)
        r.raise_for_status()
        f.write_bytes(r.content)
    u = pd.read_csv(f)
    u.columns = [c.strip() for c in u.columns]
    u["SERIES"] = u["SERIES"].astype(str).str.strip()
    u["SYMBOL"] = u["SYMBOL"].astype(str).str.strip()
    return u


MANUAL_N = None


def build_aliases(u: pd.DataFrame):
    global MANUAL_N
    MANUAL_N = {norm(a) for a in MANUAL}
    alias_to_sym: dict[str, set] = defaultdict(set)
    for sym, name in zip(u["SYMBOL"], u["NAME OF COMPANY"]):
        n = norm(re.sub(r"\b(limited|ltd\.?)\s*$", "", str(name), flags=re.I))
        n = re.sub(r"^the ", "", n)
        if len(n) >= 4 and n not in ALIAS_STOP:
            alias_to_sym[n].add(sym)
        # news uses short names ("Happiest Minds", "Divi's Labs"): also register the name with trailing generic words removed, while it is still specific
        toks = n.split()
        while len(toks) > 1 and toks[-1] in TRAIL:
            toks = toks[:-1]
            short = " ".join(toks)
            if len(short) >= 7 and short not in ALIAS_STOP and (len(toks) >= 2 or len(short) >= 8):
                alias_to_sym[short].add(sym)
    for a, s in MANUAL.items():
        if s in set(u["SYMBOL"]):
            alias_to_sym[norm(a) if a not in ("l&t", "m&m") else norm(a)].add(s)
    # a name that maps to several symbols (share classes) is kept only for the EQ-series symbol if unique, else dropped
    series = dict(zip(u["SYMBOL"], u["SERIES"]))
    out = {}
    for bad in ("reserve bank of india", "securities and exchange board of india", "national stock exchange of india", "national stock exchange", "central bank of india"):
        alias_to_sym.pop(bad, None)
    generic = ALIAS_STOP | TRAIL | {"take", "central", "bank", "banks", "of"}
    for a, ss in alias_to_sym.items():
        if a not in MANUAL_N and all(t in generic for t in a.split()):
            continue                                       # "central bank", "take" ... carry no company identity on their own
        if len(ss) > 1:
            eq = [s for s in ss if series.get(s) == "EQ"]
            if len(eq) != 1:
                continue
            ss = set(eq)
        out[a] = next(iter(ss))
    return out


class Matcher:
    def __init__(self, u: pd.DataFrame):
        self.alias = build_aliases(u)
        self.skip = re.compile(r"reserve bank of india|securities and exchange board of india|national stock exchange of india|national stock exchange|state bank of india|central bank of india")
        self.re_alias = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(a) for a in sorted(self.alias, key=len, reverse=True)) + r")(?![a-z0-9])")
        self.syms = set(u["SYMBOL"])
        self.sym_re = re.compile(r"(?<![A-Za-z0-9&-])([A-Z][A-Z0-9&-]{2,19})(?![A-Za-z0-9&-])")

    def find(self, title: str, desc: str, content: str) -> dict[str, tuple[str, bool]]:
        """{symbol: (how, in_title)}.  Names are matched case-insensitively on title+description+content; bare ticker symbols only as ALL-CAPS tokens."""
        title, desc, content = (re.sub(r"\bITC (Infotech)\b", r"ITCgroup ", x or "") for x in (title, desc, content))   # unlisted/other entities, not ITC Ltd
        text = " ".join(x for x in (title, desc, content) if x)
        found: dict[str, tuple[str, bool]] = {}
        nt = norm(title)
        ntext = norm(text)
        if "state bank of india" in ntext and "SBIN" in self.syms:
            found["SBIN"] = ("name", "state bank of india" in nt)
        ntext = self.skip.sub(" ", ntext)                  # RBI / SEBI / NSE-the-exchange / SBI are not "Bank of India" etc.
        for m in self.re_alias.finditer(ntext):
            sym = self.alias[m.group(1)]
            found.setdefault(sym, ("name", re.search(r"(?<![a-z0-9])" + re.escape(m.group(1)) + r"(?![a-z0-9])", nt) is not None))
        for m in self.sym_re.finditer(text):
            t = m.group(1)
            if t in self.syms and t not in SYM_STOP and (len(t) >= 5 or t in SYM3_OK) and not re.match(r"\s+(infotech|hotels|agrotech|life)\b", text[m.end():].lower()):
                found.setdefault(t, ("ticker", t in re.findall(r"(?<![A-Za-z0-9&-])[A-Z][A-Z0-9&-]{2,19}(?![A-Za-z0-9&-])", title)))
        return found


def classify(text: str):
    t = text.lower()
    score, tags = 0.0, []
    for pat, w, tag in POS + NEG:
        if re.search(pat, t):
            score += w
            tags.append(tag)
    for pat, tag in NEUTRAL_EVENTS:
        if re.search(pat, t):
            tags.append(tag)
    return max(-4.0, min(4.0, score)), tags


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--for", dest="for_date", default=None, help="trading session the pool is for (default: next weekday)")
    ap.add_argument("--days", type=int, default=6, help="look-back window in days (plan allows 30)")
    ap.add_argument("--max-requests", type=int, default=70)
    ap.add_argument("--offline", action="store_true", help="use only cached responses")
    ap.add_argument("--merge-cache", type=int, default=0, metavar="DAYS", help="also use cached articles published up to DAYS before the window start (no requests)")
    a = ap.parse_args()
    now = datetime.now(timezone.utc)
    if a.for_date:
        for_date = datetime.strptime(a.for_date, "%Y-%m-%d").date()
    else:
        d = datetime.now(IST).date() + timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        for_date = d
    key = "" if a.offline else load_key()
    # the plan holds back ~24 h of articles, so ask up to "now"; the API just returns what it has
    t1 = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    t0 = t1 - timedelta(days=a.days)
    wf = CACHE / "_last_window.json"
    if a.offline and wf.exists():                          # replay the last online run exactly (the hourly window would otherwise miss the cache)
        w = json.loads(wf.read_text())
        t0, t1, now = (datetime.fromisoformat(w[k]) for k in ("t0", "t1", "asof"))
    elif not a.offline:
        CACHE.mkdir(parents=True, exist_ok=True)
        wf.write_text(json.dumps({"t0": t0.isoformat(), "t1": t1.isoformat(), "asof": now.isoformat()}))
    arts, log = {}, []
    stopped = None
    for name, q in BUCKETS.items():
        q, use_dom = q if isinstance(q, tuple) else (q, True)
        try:
            for got, tot, p in fetch_window(key, q, t0, t1, a.offline, a.max_requests, use_domains=use_dom):
                log.append((name, p["from"], p["to"], tot, len(got)))
                for x in got:
                    if x.get("url") and x.get("title") and x["title"] != "[Removed]":
                        arts.setdefault(x["url"], {**x, "buckets": set()})["buckets"].add(name)
        except Budget as e:
            stopped = f"{name}: {e}"
            break
    if a.merge_cache:                                      # earlier runs' cached answers cost nothing: union them in (decay still discounts the old ones)
        oldest = (t0 - timedelta(days=a.merge_cache)).isoformat().replace("+00:00", "Z")
        n0 = len(arts)
        for f in CACHE.glob("q_*.json"):
            try:
                for x in json.loads(f.read_text(encoding="utf-8")).get("articles", []):
                    if x.get("url") and x.get("title") and x["title"] != "[Removed]" and x.get("publishedAt", "") >= oldest:
                        arts.setdefault(x["url"], {**x, "buckets": set()})["buckets"].add("cache")
            except (OSError, ValueError):
                continue
        print(f"merged {len(arts) - n0} older articles from the cache (published since {oldest[:10]})")
    print(f"requests used today: {used_today()}  | windows fetched: {len(log)}  | unique articles: {len(arts)}" + (f"  | STOPPED: {stopped}" if stopped else ""))
    capped = [(n, f, t, tot, g) for n, f, t, tot, g in log if tot > g]
    if capped:
        print(f"  windows still over the 100-result cap (min window reached): {len(capped)}")

    u = load_universe()
    series = dict(zip(u["SYMBOL"], u["SERIES"]))
    names = dict(zip(u["SYMBOL"], u["NAME OF COMPANY"]))
    mt = Matcher(u)
    print(f"NSE universe: {len(u)} symbols ({(u['SERIES'] == 'EQ').sum()} in EQ series); name aliases: {len(mt.alias)}")

    asof = now
    rows, per = [], defaultdict(lambda: {"score": 0.0, "arts": [], "sources": set(), "tags": defaultdict(int), "n_title": 0})
    n_matched = 0
    for x in arts.values():
        title, desc, cont = x.get("title") or "", x.get("description") or "", x.get("content") or ""
        hits = mt.find(title, desc, cont)
        if not hits:
            continue
        n_matched += 1
        base, tags = classify(title + ". " + desc)
        listicle = "listicle" in tags or len(hits) >= 5
        share = 1.0 / math.sqrt(len(hits))
        pub = datetime.fromisoformat(x["publishedAt"].replace("Z", "+00:00"))
        age_h = max(0.0, (asof - pub).total_seconds() / 3600)
        decay = 0.5 ** (age_h / 24.0)                        # half-life 24 h (the plan already holds back ~24 h)
        for sym, (how, in_title) in hits.items():
            w = 0.0 if listicle else base * share * decay * (1.0 if in_title else 0.6)
            d = per[sym]
            d["score"] += w
            d["sources"].add(x["source"]["name"])
            d["n_title"] += int(in_title)
            for tg in tags:
                d["tags"][tg] += 1
            d["arts"].append({"title": title, "source": x["source"]["name"], "published": x["publishedAt"], "url": x["url"], "how": how, "article_score": round(base, 1), "age_h": round(age_h, 1), "in_title": in_title,
                              "tags": tags, "listicle": listicle, "n_companies": len(hits)})
    print(f"articles matched to >=1 NSE company: {n_matched} of {len(arts)}  | companies with news: {len(per)}")

    for sym, d in per.items():
        n_ar = len(d["arts"])
        rows.append({"symbol": sym, "company": names.get(sym, ""), "series": series.get(sym, ""), "score": round(d["score"], 2), "articles": n_ar,
                     "in_title": d["n_title"], "sources": len(d["sources"]), "tags": ", ".join(f"{k}x{v}" for k, v in sorted(d["tags"].items(), key=lambda kv: -kv[1])),
                     "latest": max(a["published"] for a in d["arts"]), "top_headline": max(d["arts"], key=lambda a: (abs(a["article_score"]) * (not a["listicle"]), a["published"]))["title"]})
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    elig = df[df["series"] == "EQ"]                          # BE/BZ/SM etc. are trade-to-trade / illiquid: no intraday
    # a company enters the pool only on a FRESH, company-specific catalyst: a non-listicle article, name in the headline, <= 96 h old, direction score >= 2 (or <= -2)
    def fresh(sym, sign):
        return max((sign * a["article_score"] for a in per[sym]["arts"] if a["in_title"] and not a["listicle"] and a["age_h"] <= 96 and a["n_companies"] <= 3), default=0.0)
    df["fresh_pos"] = [fresh(s_, 1) for s_ in df["symbol"]]
    df["fresh_neg"] = [fresh(s_, -1) for s_ in df["symbol"]]
    elig = df[df["series"] == "EQ"]
    # rank score = decayed net catalyst weight, scaled up for independent confirmation (more distinct outlets); no cap on the pool size
    df["rank_score"] = (df["score"] * (1 + 0.25 * (df["sources"].clip(upper=4) - 1))).round(3)
    def move_pct(sym):
        best = max((a for a in per[sym]["arts"] if a["in_title"] and not a["listicle"] and a["article_score"] > 0), key=lambda a: a["article_score"], default=None)
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|per cent)", best["title"]) if best else None
        return float(m.group(1)) if m and re.search(r"shares?|stock|jump|surge|rall|soar|gain|spike|zoom|hit", best["title"], re.I) else None
    df["move_in_headline_pct"] = [move_pct(s_) for s_ in df["symbol"]]
    # heuristic (untested): a catalyst whose headline already shows a >= 8% move is more likely priced in, so it ranks lower than one the price has not reacted to yet
    df["rank_score"] = (df["rank_score"] * [0.6 if (m or 0) >= 8 else 1.0 for m in df["move_in_headline_pct"]]).round(3)
    elig = df[df["series"] == "EQ"]
    pos = elig[(elig.score > 0.03) & ((elig.in_title >= 1) | (elig.sources >= 2))].sort_values("rank_score", ascending=False)
    long_pool = pos[pos.fresh_pos >= 2.0]                    # tier A: fresh, company-specific catalyst
    watch = pos[pos.fresh_pos < 2.0]                         # tier B: positive news without a strong fresh catalyst
    # tier C: names in the news only because the price already rose (no order / result / rating / approval behind it) - ranked below every catalyst name
    tc = elig[~elig.symbol.isin(pos.symbol) & elig.tags.str.contains("price+", regex=False) & ~elig.tags.str.contains("price-", regex=False)
              & (elig.score >= -0.03) & ((elig.in_title >= 1) | (elig.sources >= 2))].sort_values(["sources", "articles"], ascending=False)
    avoid = elig[(elig.score < -0.03) & ((elig.in_title >= 1) | (elig.sources >= 2))].sort_values("rank_score")
    mention = elig[~elig.symbol.isin(set(pos.symbol) | set(avoid.symbol)) & (elig.articles >= 2)].sort_values("articles", ascending=False).head(60)
    nonEQ = df[(df["series"] != "EQ") & ((df.fresh_pos >= 2.0) | (df.fresh_neg >= 2.0))].head(20)

    stamp = for_date.isoformat()
    out = {"for_session": stamp, "made_at": datetime.now(IST).isoformat(timespec="seconds"), "source": "NewsAPI everything (Developer plan, ~24h delayed)",
           "window_utc": [t0.isoformat(), t1.isoformat()], "articles_fetched": len(arts), "articles_matched": n_matched, "requests_used_today": used_today(),
           "newest_article": max((x["publishedAt"] for x in arts.values()), default=None),
           "long_pool": [{**r, "evidence": sorted(per[r["symbol"]]["arts"], key=lambda a: -abs(a["article_score"]))[:4]} for r in long_pool.to_dict("records")],
           "watch_tier_B": watch.to_dict("records"), "ranked_positive": pos.to_dict("records"), "tier_C_price_only": tc.to_dict("records"),
           "avoid": [{**r, "evidence": sorted(per[r["symbol"]]["arts"], key=lambda a: -abs(a["article_score"]))[:3]} for r in avoid.to_dict("records")],
           "in_news_no_direction": mention.to_dict("records"), "non_EQ_series_with_catalyst": nonEQ.to_dict("records")}
    REP.mkdir(exist_ok=True)
    (REP / f"news_pool_for_{stamp}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    df.to_csv(REP / f"news_all_companies_for_{stamp}.csv", index=False, encoding="utf-8-sig")
    pool_csv = pd.concat([pos.assign(tier=["A  fresh catalyst" if f >= 2 else "B  positive news" for f in pos.fresh_pos]), tc.assign(tier="C  price move only"),
                          avoid.assign(tier="AVOID  negative")])
    pool_csv.insert(0, "rank", list(range(1, len(pos) + len(tc) + 1)) + [None] * len(avoid))
    pool_csv[["rank", "tier", "symbol", "company", "rank_score", "score", "fresh_pos", "fresh_neg", "move_in_headline_pct", "articles", "sources", "tags", "latest", "top_headline"]].to_csv(
        REP / f"news_pool_for_{stamp}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"article": x["title"], "source": x["source"]["name"], "published_utc": x["publishedAt"], "buckets": ",".join(sorted(x["buckets"])), "url": x["url"]} for x in arts.values()]
                 ).to_csv(REP / f"news_articles_for_{stamp}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    print("\nnewest article (UTC):", out["newest_article"], "| window:", t0.strftime("%d %b %H:%M"), "->", t1.strftime("%d %b %H:%M"))
    print(f"\nLONG POOL for {stamp} ({len(long_pool)}):")
    print(long_pool[["symbol", "score", "articles", "sources", "tags", "top_headline"]].to_string(index=False))
    print(f"\nWATCH tier B ({len(watch)}):")
    print(watch[["symbol", "rank_score", "articles", "sources", "move_in_headline_pct", "top_headline"]].to_string(index=False))
    print(f"\nAVOID ({len(avoid)}):")
    print(avoid[["symbol", "score", "articles", "tags", "top_headline"]].to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
