"""Small client for public NSE / niftyindices.com files.

Used for: trading holidays, index constituents (NIFTY 50/100/200/500), the daily F&O ban list,
circuit price bands and the full equity list. All free, public CSV/JSON endpoints.

NSE's website expects browser-like requests (the API needs cookies from the homepage first), so we use
curl_cffi's Chrome impersonation, keep a session, and rate-limit ourselves politely.
"""
from __future__ import annotations

import io
import logging
import time
from datetime import date, datetime
from typing import Any

import pandas as pd
from curl_cffi import requests

from backend.backtest_data_pipeline.rate_limiter import TokenBucket

log = logging.getLogger(__name__)

NSE = "https://www.nseindia.com"
NSE_ARCHIVES = "https://nsearchives.nseindia.com"
NIFTY_INDICES = "https://www.niftyindices.com/IndexConstituent"


class NSEError(RuntimeError):
    pass


class NSEClient:
    def __init__(self, requests_per_minute: float = 20, timeout: float = 20, retries: int = 3,
                 session: Any | None = None):
        self.session = session or requests.Session(impersonate="chrome")
        self.limiter = TokenBucket(requests_per_minute, burst=2)
        self.timeout = timeout
        self.retries = retries
        self._warm = False

    def _warm_up(self) -> None:
        if not self._warm:
            self.limiter.acquire()
            self.session.get(NSE + "/", timeout=self.timeout)
            self._warm = True

    def _get(self, url: str, *, nse_api: bool = False, referer: str | None = None) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                if nse_api:
                    self._warm_up()
                self.limiter.acquire()
                headers = {"Referer": referer} if referer else None
                resp = self.session.get(url, timeout=self.timeout, headers=headers)
                if resp.status_code == 200:
                    return resp
                if resp.status_code in (401, 403):
                    self._warm = False   # cookies expired - re-warm on next try
                last_exc = NSEError(f"HTTP {resp.status_code} for {url}")
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
            time.sleep(2 * (2 ** attempt))
        raise NSEError(f"failed to fetch {url}: {last_exc!r}")

    # ------------------------------------------------------------------ endpoints
    def holidays(self, segment: str = "CM") -> list[dict[str, str]]:
        """Trading holidays for the equity segment: [{'date': 'YYYY-MM-DD', 'description': ...}]"""
        resp = self._get(f"{NSE}/api/holiday-master?type=trading", nse_api=True,
                         referer=f"{NSE}/resources/exchange-communication-holidays")
        data = resp.json()
        out = []
        for h in data.get(segment, []):
            d = datetime.strptime(h["tradingDate"], "%d-%b-%Y").date()
            out.append({"date": d.isoformat(), "description": h.get("description", "").strip()})
        return sorted(out, key=lambda x: x["date"])

    def index_constituents(self, filename: str) -> pd.DataFrame:
        """e.g. filename='ind_nifty500list.csv' -> columns: company, industry, symbol, series, isin"""
        resp = self._get(f"{NIFTY_INDICES}/{filename}")
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df.rename(columns={"company_name": "company", "isin_code": "isin"})
        df["symbol"] = df["symbol"].astype(str).str.strip()
        return df

    def corporate_announcements(self, start: date, end: date, index: str = "equities") -> list[dict[str, Any]]:
        """Corporate filings between two dates (the JSON behind https://www.nseindia.in/companies-listing/corporate-filings-announcements).
        Rows carry symbol, desc (NSE's category), attchmntText, an_dt / sort_date, smIndustry, attchmntFile and, for some, voiceSummary."""
        resp = self._get(f"{NSE}/api/corporate-announcements?index={index}&from_date={start:%d-%m-%Y}&to_date={end:%d-%m-%Y}", nse_api=True,
                         referer=f"{NSE}/companies-listing/corporate-filings-announcements")
        data = resp.json()
        return data if isinstance(data, list) else []

    def fo_ban_list(self) -> tuple[str | None, list[str]]:
        """Securities in F&O ban for the next trade date. Returns (trade_date_text, symbols)."""
        resp = self._get(f"{NSE_ARCHIVES}/content/fo/fo_secban.csv")
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        header = lines[0] if lines else ""
        trade_date = header.split("Date", 1)[-1].strip(" :") if "Date" in header else None
        symbols = [ln.split(",", 1)[1].strip() for ln in lines[1:] if "," in ln]
        return trade_date, symbols

    def price_bands(self) -> pd.DataFrame:
        """Circuit price band per security: columns symbol, series, name, band."""
        resp = self._get(f"{NSE_ARCHIVES}/content/equities/sec_list.csv")
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df.rename(columns={"security_name": "name"})
        return df[["symbol", "series", "name", "band"]]

    def equity_list(self) -> pd.DataFrame:
        resp = self._get(f"{NSE_ARCHIVES}/content/equities/EQUITY_L.csv")
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        return df
