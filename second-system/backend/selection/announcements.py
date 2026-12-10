"""NSE corporate announcements -> a 0-20 point "announcement score" per stock (the 20-point row of the pre-market score).

Source: the same JSON the NSE page https://www.nseindia.in/companies-listing/corporate-filings-announcements calls
(`/api/corporate-announcements?index=equities&from_date=DD-MM-YYYY&to_date=DD-MM-YYYY`, needs the homepage cookie, see backend/data/nse_client.py).
Each row carries symbol, `desc` (NSE's own category), `attchmntText` (one generic sentence - the real content is in the PDF/XBRL) and, for some
recent rows, `voiceSummary` (NSE's short summary of the PDF).  So the classifier works on category + sentence + summary; it does NOT read PDFs.

Impact table = prior belief, checked against a 10-week event study (Oct-Dec 2026, filings made after the close / before the open, next-day excess
return over the liquid-universe median): order wins +1.1% (t 2.4, almost all of it in the opening gap), press releases +0.4%, credit-rating and
allotment notices +0.3%, results / dividends / record dates / resignations negative.  The points below follow that ordering; they are NOT fitted.

Timing: a filing made after the 15:30 close has not been traded yet (weight 1.0); one made during the last session is partly priced (0.5);
older ones fade.  A "veto" (default, insolvency, fraud, SEBI action, auditor / CFO resignation, rating downgrade ...) scores 0 and keeps the stock out.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

MAX_POINTS = 20.0

# --------------------------------------------------------------------------------------------- classification
_RS = r"(?:rs\.?|inr|₹|&#8377;)\s*(?:approx\.?|appx\.?|~|of)?\s*"
_SIZE = re.compile(_RS + r"([\d,]+(?:\.\d+)?)\s*(crore|crores|cr\b|lakh|lakhs|million|mn\b|billion|bn\b)", re.I)
_SIZE_UNIT_CRORE = {"crore": 1.0, "crores": 1.0, "cr": 1.0, "lakh": 0.01, "lakhs": 0.01, "million": 0.1, "mn": 0.1, "billion": 100.0, "bn": 100.0}

_ORDER_WORDS = re.compile(r"\border\b|\bcontract\b|letter of (?:award|acceptance|intent)|\bloa\b|\bawarded\b|\bbags?\b|\bwins?\b|work order|empanel", re.I)
_REGULATOR = r"(?:usfda|u\.s\. fda|\bfda\b|dcgi|cdsco|drug controller|\bcci\b|\bsebi\b|\brbi\b|irdai|dgca|\bmnre\b|moef|nhai|\bcerc\b|\bnclt\b|ministry|government)"
_APPROVAL = re.compile(r"usfda|u\.s\. fda|\beir\b|establishment inspection report|\bcdsco\b|drug controller|\bdcgi\b|\banda\b|marketing authori[sz]ation|"
                       r"patent (?:has been |was )?(?:granted|issued)|"
                       r"(?:receiv|obtain|secur|grant)\w*[^.]{0,50}(?:approval|clearance|licen[cs]e|nod)[^.]{0,60}" + _REGULATOR, re.I)
_BUYBACK = re.compile(r"approv\w*[^.]{0,80}buy-?\s?back|buy-?\s?back[^.]{0,60}approv", re.I)
_UPGRADE = re.compile(r"upgrad|outlook (?:revised )?(?:to )?positive|revised (?:up|upwards)", re.I)
# Only phrases that are unambiguous bad news for THIS company.  Boilerplate ("Regulation 30 of SEBI (LODR)", "default in compliance with Regulation 30",
# GST / tax assessment orders, a subsidiary's resolution plan, a court-convened shareholder meeting) must not veto - a first version did and blocked
# ADANIPORTS and BHARTIARTL on routine filings.
_VETO = re.compile(
    r"(?:admitted|initiat\w+|commenc\w+|filed against)[^.]{0,60}(?:corporate insolvency resolution process|cirp|insolvency (?:petition|application|proceedings))|"
    r"(?:corporate insolvency resolution process|cirp|insolvency (?:petition|application|proceedings))[^.]{0,60}(?:admitted|initiated|commenced|filed against)|"
    r"loan default|defaulted on|default (?:in|on) (?:the )?(?:payment|repayment)|\bfraud\b|forensic audit|search and seizure|enforcement directorate|\bcbi\b|"
    r"income[- ]tax (?:raid|search)|sebi (?:has )?(?:passed|issued|imposed)[^.]{0,60}(?:order|penalty|ban)|(?<!any )(?<!no )sebi (?:order|penalty)|"
    r"(?:order|penalty|ban)[^.]{0,20}(?:of|by|from) (?:the )?sebi|downgrad|outlook (?:revised )?(?:to )?negative|"
    r"suspension of trading|qualified opinion|adverse opinion|disclaimer of opinion|resignation of (?:the )?(?:statutory )?auditors?|"
    r"(?:chief financial officer|cfo|managing director|ceo)[^.]{0,30}resign|resign\w*[^.]{0,30}(?:chief financial officer|cfo|managing director|ceo)|"
    r"plant (?:shut|closure)|winding up|pledge invoked|invocation of pledge", re.I)
_POS_WORDS = re.compile(r"\b(?:rose|increased?|growth|grew|record|highest|higher|surged?|jumped?|profit (?:of|after)|approval|approved|secured|bagged|won|awarded|upgraded)\b", re.I)
_NEG_WORDS = re.compile(r"\b(?:loss|declined?|fell|dropped|lower|weak|decrease[ds]?|penalty|fine[ds]?|default|resigned|cancel+ed|terminated|delay(?:ed)?)\b", re.I)

# category (NSE `desc`) -> (class, base points).  Classes with 0 points still count as "seen" for the report.
_BASE = {
    "order_win": 12.0, "pr_order": 10.0, "approval": 10.0, "buyback": 9.0, "capacity": 6.0, "credit_upgrade": 8.0,
    "press_release": 4.0, "credit_rating": 3.0, "acquisition": 4.0, "allotment": 3.0, "analyst_call": 3.0, "spurt_in_volume": 2.0,
    "agreement": 3.0, "dividend": 1.0, "results": 0.0, "other": 0.0, "negative": 0.0,
}
_SIZE_BUMP = ((1000.0, 8.0), (500.0, 5.0), (100.0, 3.0), (25.0, 1.0))        # extra points by order size in crore


def order_size_crore(text: str) -> float | None:
    """Largest rupee amount in the text, in crore (None if it only gives dollars or no amount)."""
    best = None
    for m in _SIZE.finditer(text or ""):
        try:
            v = float(m.group(1).replace(",", "")) * _SIZE_UNIT_CRORE[m.group(2).lower()]
        except (ValueError, KeyError):
            continue
        best = v if best is None else max(best, v)
    return best


_PLAIN_RUPEES = re.compile(_RS + r"(\d[\d,]{7,})(?!\d|,?\d|\s*(?:crore|crores|cr\b|lakh|lakhs|million|mn\b|billion|bn\b))", re.I)
_USD = re.compile(r"(?:usd|us\$|\$)\s?([\d,]+(?:\.\d+)?)\s?(million|mn|billion|bn)\b", re.I)
_BUYBACK_PRICE = re.compile(r"at\s+(?:an?\s+)?(?:price\s+of\s+)?" + _RS + r"([\d,]+(?:\.\d+)?)\s+per\s+(?:equity\s+)?share", re.I)
USD_INR = 88.0                                                  # only to size dollar-denominated orders; a rough figure, not a quote


def plain_rupees_crore(text: str) -> float | None:
    """Largest rupee amount written in full ('Rs. 11,91,50,000' = Rs 11.9 crore); None if there is none."""
    best = None
    for m in _PLAIN_RUPEES.finditer(text or ""):
        try:
            v = float(m.group(1).replace(",", "")) / 1e7
        except ValueError:
            continue
        best = v if best is None else max(best, v)
    return best


def usd_crore(text: str) -> float | None:
    """Largest dollar amount in the text, in crore rupees at a rough USD_INR."""
    best = None
    for m in _USD.finditer(text or ""):
        v = float(m.group(1).replace(",", "")) * (1e9 if m.group(2).lower() in ("billion", "bn") else 1e6)
        best = v if best is None else max(best, v)
    return None if best is None else best * USD_INR / 1e7


def event_size_crore(text: str) -> float | None:
    """The biggest amount a filing states, in crore rupees: '... crore / lakh', a rupee figure written in full, or dollars."""
    vals = [v for v in (order_size_crore(text), plain_rupees_crore(text), usd_crore(text)) if v is not None]
    return max(vals) if vals else None


def buyback_price(text: str) -> float | None:
    """The per-share price of a buyback ('... at Rs. 61 per share'), None if the text has none."""
    m = _BUYBACK_PRICE.search(text or "")
    return float(m.group(1).replace(",", "")) if m else None


@dataclass(frozen=True)
class Event:
    symbol: str
    ts: datetime
    desc: str
    text: str
    cls: str
    points: float          # base impact before the timing weight (0-20)
    veto: bool
    size_crore: float | None = None


def classify(symbol: str, ts: datetime, desc: str, text: str, summary: str | None = None) -> Event:
    desc = (desc or "").strip()
    body = " ".join(x for x in (text or "", summary or "") if x)
    low = body.lower()
    size = order_size_crore(body)
    veto = bool(_VETO.search(body))
    if desc == "Change in Auditors" and re.search(r"resign", low):
        veto = True
    if desc.startswith("Action(s)") and size is not None and size >= 100.0 and re.search(r"penalt|demand|fine of|order", low):
        veto = True                                        # a Rs 100 cr+ penalty / tax demand is material; routine GST orders are not
    cls = "other"
    if desc == "Bagging/Receiving of orders/contracts":
        cls = "order_win"
    elif desc == "Press Release":
        cls = "pr_order" if _ORDER_WORDS.search(body) else "press_release"
    elif desc in ("Outcome of Board Meeting", "Integrated Filing- Financial", "Financial Results") and re.search(r"financial results|results for|quarter|half year", low):
        cls = "results"
    elif _BUYBACK.search(body):
        cls = "buyback"
    elif _APPROVAL.search(body) and desc not in ("Analysts/Institutional Investor Meet/Con. Call Updates",):
        cls = "approval"
    elif desc.startswith("Credit Rating"):
        cls = "credit_upgrade" if _UPGRADE.search(body) else "credit_rating"
    elif desc in ("Acquisition", "Amalgamation/Merger"):
        cls = "acquisition"
    elif desc == "Agreements":
        cls = "agreement"
    elif desc in ("Commencement of commercial production/operations", "Capacity addition"):
        cls = "capacity"
    elif desc == "Allotment of Securities":
        cls = "allotment"
    elif desc == "Analysts/Institutional Investor Meet/Con. Call Updates":
        cls = "analyst_call"
    elif desc == "Spurt in Volume":
        cls = "spurt_in_volume"
    elif desc in ("Dividend", "Record Date"):
        cls = "dividend"
    base = _BASE.get(cls, 0.0)
    if cls in ("order_win", "pr_order") and size:
        base += next((b for lim, b in _SIZE_BUMP if size >= lim), 0.0)
    if summary:                                           # NSE's own summary of the PDF: lean on its tone a little
        pos, neg = len(_POS_WORDS.findall(summary)), len(_NEG_WORDS.findall(summary))
        if cls == "results":
            base = 8.0 if pos > neg + 1 else 0.0          # results are judged only when the summary says so; otherwise unknown = 0
        elif neg > pos + 1:
            base *= 0.5
    if veto:
        base = 0.0
    return Event(symbol, ts, desc, (text or "")[:300], cls, min(base, MAX_POINTS), veto, size)


# --------------------------------------------------------------------------------------------- timing weight
SESSION_OPEN, SESSION_CLOSE = time(9, 15), time(15, 30)


def timing_weight(ts: datetime, sessions: list[date]) -> float:
    """How much of the filing's effect is still ahead for the NEXT session.  `sessions` = completed trading days, ascending; the last one is L."""
    if not sessions:
        return 0.0
    last = sessions[-1]
    d, t = ts.date(), ts.time()
    if d > last or (d == last and t >= SESSION_CLOSE):
        return 1.0                                        # filed after the last close (or over the weekend): not traded yet
    if d == last and t >= SESSION_OPEN:
        return 0.5                                        # filed during the last session: partly priced
    older = [s for s in sessions if s <= d]
    if not older:
        return 0.0
    ago = (len(sessions) - 1) - sessions.index(older[-1])          # sessions between the filing's day and the last one
    w = 0.35 * (0.55 ** ago)
    return w if w >= 0.04 else 0.0


# --------------------------------------------------------------------------------------------- aggregate
def score_events(events: list[Event], sessions: list[date]) -> pd.DataFrame:
    """One row per symbol: points (0-20), best class, headline, event count, veto."""
    rows: dict[str, dict] = {}
    for ev in events:
        w = timing_weight(ev.ts, sessions)
        r = rows.setdefault(ev.symbol, {"symbol": ev.symbol, "vals": [], "veto": False, "veto_text": "", "n": 0, "best": None})
        r["n"] += 1
        if ev.veto and w > 0:
            r["veto"] = True
            r["veto_text"] = r["veto_text"] or f"{ev.desc}: {ev.text[:120]}"
        v = ev.points * w
        r["vals"].append(v)
        if v > 0 and (r["best"] is None or v > r["best"][0]):
            r["best"] = (v, ev)
    out = []
    for sym, r in rows.items():
        vals = sorted(r["vals"], reverse=True)
        pts = (vals[0] + min(4.0, 0.25 * sum(vals[1:]))) if vals else 0.0
        pts = 0.0 if r["veto"] else min(MAX_POINTS, pts)
        best = r["best"][1] if r["best"] else None
        out.append({"symbol": sym, "ann_points": round(pts, 2), "ann_class": best.cls if best else "", "ann_text": best.text if best else "",
                    "ann_size_cr": best.size_crore if best else None, "ann_n": r["n"], "ann_veto": r["veto"], "ann_veto_text": r["veto_text"]})
    return pd.DataFrame(out, columns=["symbol", "ann_points", "ann_class", "ann_text", "ann_size_cr", "ann_n", "ann_veto", "ann_veto_text"]).set_index("symbol")


# --------------------------------------------------------------------------------------------- fetch + cache
def rows_to_events(rows: list[dict], tz) -> list[Event]:
    evs = []
    for r in rows:
        sym = (r.get("symbol") or "").strip()
        stamp = r.get("sort_date") or r.get("an_dt")
        if not sym or not stamp:
            continue
        try:
            ts = pd.Timestamp(stamp)
            ts = ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)
        except (ValueError, TypeError):
            continue
        evs.append(classify(sym, ts.to_pydatetime(), r.get("desc") or "", r.get("attchmntText") or "", r.get("voiceSummary")))
    return evs


def load_range(client, start: date, end: date, cache_dir: Path, today: date) -> list[dict]:
    """Rows for [start, end].  Finished days are cached as <cache_dir>/ann_YYYY-MM-DD.json; today and later are always re-fetched."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    d = start
    while d <= end:
        f = cache_dir / f"ann_{d}.json"
        if d < today and f.exists():
            rows += json.loads(f.read_text(encoding="utf-8"))
        elif d.weekday() < 5 or d == end:
            got = client.corporate_announcements(d, d)
            if d < today:
                f.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
            rows += got
        d += timedelta(days=1)
    return rows
