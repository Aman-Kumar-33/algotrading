"""Which listed stocks does a headline name?  (used by scripts/collect_news_sources.py for feeds that carry company names, not tickers)

Each NSE company name is cut to its shortest *unique* leading phrase ("Hindustan Aeronautics Limited" -> "hindustan aeronautics"; "Hindustan" alone
is not unique).  A headline names a stock when that phrase appears in it, or an all-capitals ticker (HAL, SAIL, GAIL) does.  It is a heuristic: precision
matters more than recall, and a hand check of about 30 matches found roughly one in ten wrong before the rules below were added.  The rules:

* a one-word alias must be Capitalised in the headline and (unless it is a hand-written alias) needs market wording near it (shares, stake, IPO ...);
* words that are common English / places / macro terms are never aliases on their own (Federal, Chennai, India ...);
* a leading "The" is dropped from names (else "The Federal Bank" becomes the alias "the federal", i.e. "the Federal Reserve");
* "Reserve / State / Central / Union Bank of India" are not "Bank of India"; "central bank" alone is not Central Bank of India; SBI Life / SBI MF are not SBI;
* IPO-allotment headlines name the registrar (KFin Technologies) without being about it.
"""
from __future__ import annotations

import re
from collections import defaultdict

SUFFIX = {"limited", "ltd", "corporation", "corp", "company", "co", "inc", "private", "pvt"}
GENERIC = set("""india indian bharat global national united general central state western eastern power energy steel motors capital finance bank metals
textiles industries international chemicals pharma sun star max new first royal premier oriental universal modern real blue green gold golden silver prime super
grand standard century diamond delta apex alpha omega sigma vision unique pioneer sterling imperial empire excel focus genesis nexus mercury orient oasis indus
asian american british german japan china dollar hindustan associated advanced allied applied integrated innovative jindal adani tata
infra housing realty tech technologies systems services solutions enterprises ventures holdings investments trading exports imports foods cement paints
paper plastics rubber electric electricals engineering engineers projects construction logistics media entertainment hotels hospitals healthcare labs laboratories
life insurance securities financial finserv microfinance gas oil petroleum coal mining minerals shipping ports airlines aviation auto automotive tyres tubes
fertilizers fertilisers agro agri seeds sugar sugars spinning mills textile fabrics garments leather jewellery jewels gems diamonds watches
federal european eurozone american british canadian australian chennai mumbai delhi kolkata gujarat punjab kerala hyderabad bangalore bengaluru pune
asian investment precision pacific atlantic continental digital advertising northern southern reserve""".split())
TICKER_STOP = set("THE AND FOR ALL ONE NEW NOW WHY HOW CEO IPO FII DII GST RBI SEBI NSE BSE ETF AGM EPS FPO FDI GDP CPI WPI PSU MSME USA UAE USD INR EUR GBP AI IT MCX".split())
CONTEXT = re.compile(r"\b(shares?|stocks?|stake|ipo|results?|profit|block deal|target price|brokerage|upgrades?|downgrades?|dividend|listing|bonus|buyback|"
                     r"rally|surge[sd]?|slump|plunge[sd]?|order win|bags?|wins?|q[1-4]|fy\d\d)\b", re.I)
SBI_NOT = {"life", "mf", "mutual", "cards", "card", "general", "funds", "fund", "amc", "securities", "pension"}
# everyday names the registered name does not give; each maps to an NSE symbol that must exist in the universe
MANUAL = {"sbi": "SBIN", "hul": "HINDUNILVR", "airtel": "BHARTIARTL", "bharti airtel": "BHARTIARTL", "l&t": "LT", "larsen": "LT", "hdfc bank": "HDFCBANK",
          "icici bank": "ICICIBANK", "kotak bank": "KOTAKBANK", "kotak mahindra bank": "KOTAKBANK", "bajaj finance": "BAJFINANCE", "maruti": "MARUTI",
          "maruti suzuki": "MARUTI", "tata motors": "TATAMOTORS", "tata steel": "TATASTEEL", "tata power": "TATAPOWER", "adani enterprises": "ADANIENT",
          "adani ports": "ADANIPORTS", "adani power": "ADANIPOWER", "adani green": "ADANIGREEN", "adani total gas": "ATGL", "jsw steel": "JSWSTEEL",
          "jio financial": "JIOFIN", "vodafone idea": "IDEA", "zomato": "ETERNAL", "eternal": "ETERNAL", "paytm": "PAYTM", "lic": "LICI", "hal": "HAL",
          "sun pharma": "SUNPHARMA", "dr reddys": "DRREDDY", "dr reddy": "DRREDDY", "cipla": "CIPLA", "m&m": "M&M", "vedanta": "VEDL", "irfc": "IRFC"}


def words(name: str) -> list[str]:
    """A company name as lower-case words: no brackets, '&' spelled out, legal suffix and a leading 'The' removed."""
    s = re.sub(r"\(.*?\)", " ", name).replace("&", " and ")
    ws = [w.lower() for w in re.sub(r"[^A-Za-z0-9 ]", " ", s).split()]
    while ws and ws[-1] in SUFFIX:
        ws.pop()
    if len(ws) > 1 and ws[0] == "the":
        ws = ws[1:]
    return ws


class Matcher:
    def __init__(self, names: dict[str, str]):
        """`names`: NSE symbol -> registered company name."""
        self.symbols = set(names)
        self.words = {s: words(n) for s, n in names.items()}
        prefix: dict[tuple, set] = defaultdict(set)
        for s, ws in self.words.items():
            for k in range(1, len(ws) + 1):
                prefix[tuple(ws[:k])].add(s)
        self.alias: dict[str, str] = {}
        for s, ws in self.words.items():
            for k in range(1, len(ws) + 1):
                pre = tuple(ws[:k])
                if len(prefix[pre]) != 1:
                    continue
                phrase = " ".join(pre)
                if k == 1 and (len(phrase) < 6 or phrase in GENERIC):
                    continue
                if k >= 2 and len(phrase) < 7:
                    continue
                self.alias[phrase] = s
                break
        for a, s in MANUAL.items():
            if s in self.symbols:
                self.alias[a] = s

    def match(self, text: str) -> dict[str, str]:
        """Symbols named in `text` -> 'name' | 'ticker'."""
        toks = re.findall(r"[A-Za-z0-9&]+", text or "")
        low = [t.lower() for t in toks]
        ctx = bool(CONTEXT.search(text or ""))
        out: dict[str, str] = {}
        for n in (1, 2, 3, 4, 5):
            for i in range(len(toks) - n + 1):
                ph = " ".join(low[i:i + n])
                s = self.alias.get(ph)
                if not s:
                    continue
                if n == 1:
                    if not toks[i][:1].isupper():
                        continue                                   # a single word must be Capitalised / UPPER in the headline
                    if ph not in MANUAL and not ctx:
                        continue                                   # ... and a coined one needs market wording in the headline
                    if ph == "sbi" and i + 1 < len(low) and low[i + 1] in SBI_NOT:
                        continue
                if ph == "bank of india" and i > 0 and low[i - 1] in ("reserve", "state", "central", "union"):
                    continue                                       # Reserve / State / Central / Union Bank of India are other banks
                if ph == "central bank" and not (i + 2 < len(low) and low[i + 2] == "of"):
                    continue
                out.setdefault(s, "name")
        if "allotment" in (text or "").lower():
            out.pop("KFINTECH", None)
        for t in toks:
            if t.isupper() and len(t) >= 3 and t in self.symbols and t not in TICKER_STOP:
                out[t] = "ticker"
        return out
