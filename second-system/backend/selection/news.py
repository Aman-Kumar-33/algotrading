"""News sentiment and impact -> 0-10 points per stock (the 10-point news row of the pre-market score).

Primary source: Marketaux (https://www.marketaux.com/documentation).  Built to that page:
  GET https://api.marketaux.com/v1/news/all   auth = `api_token` query parameter; `countries=in` keeps entities whose exchange country is India;
  `filter_entities=true` + `must_have_entities=true` return only identified entities; `published_after` = Y-m-dTH:i (UTC); `limit` / `page`
  (limit max = the plan's articles-per-request: Free 3, Basic 20, Standard 50, Pro 100; daily requests Free 25 / Basic 2,500 / Standard 10,000).
  Each article has entities[] {symbol, name, exchange, country, type, match_score, sentiment_score (-1..+1), highlights[]}.
  Errors come back as JSON {"error": {"code", "message"}} with HTTP 401 invalid_api_token / 402 usage_limit_reached / 429 rate_limit_reached.
The docs do NOT show how an Indian symbol is spelled (NSE ticker, "RELIANCE.NS", ...), so symbols are normalised (suffix after "." dropped) and
checked against the NSE list, with a company-name fallback.  NOT yet verified against a live key - there is none in env.txt (see tests/test_selection.py
for the parsing, which uses the documented response shape).

Fallback when there is no token: the NewsAPI pool that scripts/news_pool.py wrote (tier A = clearly positive, B = positive), labelled as such.

Token: env var MARKETAUX_API_TOKEN, or a `marketaux=` / `marketauxapi=` / `MARKETAUX_API_TOKEN=` line in env.txt (gitignored).  Never printed or logged.
Verified live on 2026-12-10 (Free plan): HTTP 200, `meta` = {found, returned, limit: 3, page}; an entity symbol looks like `HERITGFOOD.NS`.
"""
from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.marketaux.com/v1"
MAX_POINTS = 10.0
_SUFFIX = re.compile(r"\.(?:NS|NSE|BO|BSE)$", re.I)


class MarketauxError(RuntimeError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"Marketaux HTTP {status} {code}: {message}")
        self.status, self.code = status, code


def load_token(env_file: Path | None = None) -> str | None:
    tok = os.environ.get("MARKETAUX_API_TOKEN", "").strip()
    if tok:
        return tok
    if env_file and env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            k, _, v = line.partition("=")
            if k.strip().lower() in ("marketaux", "marketaux_api_token", "marketauxapi") and v.strip():
                return v.strip().strip("'\"")
    return None


def fetch_india_news(token: str, since: datetime, *, max_requests: int = 20, limit: int | None = None, session=None, pause: float = 0.3) -> list[dict]:
    """Newest-first Indian-entity articles since `since` (UTC).  Stops at the request budget, the end of results, or a usage / rate-limit reply."""
    http = session or requests
    out: list[dict] = []
    page = 1
    for _ in range(max_requests):
        params = {"api_token": token, "countries": "in", "language": "en", "filter_entities": "true", "must_have_entities": "true",
                  "published_after": since.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M"), "page": page}
        if limit:
            params["limit"] = limit
        r = http.get(f"{BASE}/news/all", params=params, timeout=30)
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200:
            err = body.get("error", {}) if isinstance(body, dict) else {}
            if r.status_code in (402, 429) and out:           # budget used up mid-run: keep what we have
                break
            raise MarketauxError(r.status_code, err.get("code", "unknown"), err.get("message", r.text[:120]))
        data = body.get("data") or []
        out += data
        meta = body.get("meta") or {}
        if not data or int(meta.get("returned", len(data))) < int(meta.get("limit", len(data) or 1)):
            break
        page += 1
        time.sleep(pause)
    return out


def normalise_symbol(raw: str) -> str:
    return _SUFFIX.sub("", (raw or "").strip().upper())


def entity_sentiment(articles: list[dict], known: set[str], names: dict[str, str] | None = None) -> pd.DataFrame:
    """Per NSE symbol: match-score-weighted mean sentiment (-1..+1), article count, strongest headline.  Only Indian entities (country 'in')."""
    by_name = {re.sub(r"[^a-z0-9]", "", n.lower()): s for s, n in (names or {}).items()}
    acc: dict[str, list] = defaultdict(list)
    for a in articles:
        for e in a.get("entities") or []:
            if (e.get("country") or "").lower() not in ("in", "india"):
                continue
            sent = e.get("sentiment_score")
            if sent is None:
                continue
            sym = normalise_symbol(e.get("symbol", ""))
            if sym not in known:
                sym = by_name.get(re.sub(r"[^a-z0-9]", "", (e.get("name") or "").lower()), "")
            if not sym:
                continue
            w = float(e.get("match_score") or 1.0)
            acc[sym].append((float(sent), max(w, 0.01), a.get("title", ""), a.get("url", ""), a.get("published_at", "")))
    rows = []
    for sym, items in acc.items():
        wsum = sum(w for _, w, *_ in items)
        mean = sum(s * w for s, w, *_ in items) / wsum
        best = max(items, key=lambda x: abs(x[0]) * x[1])
        rows.append({"symbol": sym, "news_sentiment": round(mean, 3), "news_n": len(items), "news_headline": best[2], "news_url": best[3], "news_source": "marketaux"})
    return pd.DataFrame(rows, columns=["symbol", "news_sentiment", "news_n", "news_headline", "news_url", "news_source"]).set_index("symbol")


def newsapi_fallback(reports_dir: Path, for_day: str) -> pd.DataFrame:
    """Tier A / B / AVOID from scripts/news_pool.py as a rough sentiment (+0.8 / +0.5 / -0.8).  Delayed ~24 h (NewsAPI Developer plan, testing-only licence)."""
    f = reports_dir / f"news_pool_for_{for_day}.csv"
    if not f.exists():
        return pd.DataFrame(columns=["news_sentiment", "news_n", "news_headline", "news_url", "news_source"])
    d = pd.read_csv(f)
    t = d["tier"].astype(str).str.strip().str.upper()
    d["t"] = t.str[0].where(~t.str.startswith("AVOID"), "V")           # "AVOID  negative" starts with an A: check it first
    d = d[d["t"].isin(["A", "B", "V"])]
    return pd.DataFrame({"symbol": d["symbol"], "news_sentiment": d["t"].map({"A": 0.8, "B": 0.5, "V": -0.8}), "news_n": 1,
                         "news_headline": d.get("top_headline", ""), "news_url": "", "news_source": "newsapi(tier)"}).set_index("symbol")


def news_points(sentiment: float, n: int) -> float:
    """Positive sentiment earns points, more independent articles raise confidence (1 article = 60%, 3+ = 100%); negative or none = 0."""
    if n <= 0 or sentiment is None or sentiment <= 0:
        return 0.0
    return round(MAX_POINTS * min(1.0, sentiment) * min(1.0, 0.4 + 0.3 * n), 2)
