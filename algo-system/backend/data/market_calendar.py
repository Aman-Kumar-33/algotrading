"""NSE market calendar: trading days, holidays, special sessions and session times.

Holidays come from config/nse_holidays.yaml, which `refresh_holidays_file()` keeps in sync with NSE's
official holiday API. For historical years not in that file, the data cleaner uses the NIFTY 50 daily
bars as the source of truth for which days traded.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import yaml

from backend.core.clock import IST
from backend.core.config import Settings

log = logging.getLogger(__name__)


def _t(s: str) -> time:
    h, m = map(int, s.split(":"))
    return time(h, m)


@dataclass(frozen=True)
class SessionTimes:
    trading_date: date
    pre_open: datetime
    open: datetime
    square_off: datetime
    close: datetime
    special: bool = False


class MarketCalendar:
    def __init__(self, market_cfg: dict[str, Any], holidays: dict[date, str],
                 special_sessions: dict[date, tuple[time, time, str]] | None = None):
        self.pre_open_t = _t(market_cfg.get("pre_open", "09:00"))
        self.open_t = _t(market_cfg.get("open", "09:15"))
        self.square_off_t = _t(market_cfg.get("intraday_square_off", "15:15"))
        self.close_t = _t(market_cfg.get("close", "15:30"))
        self.holidays = dict(holidays)
        self.special_sessions = dict(special_sessions or {})
        self.covered_years = {d.year for d in self.holidays}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_settings(cls, settings: Settings) -> "MarketCalendar":
        market = settings.section("market")
        path = settings.resolve(market.get("holidays_file", "config/nse_holidays.yaml"))
        holidays, special = load_holidays_file(path)
        return cls(market, holidays, special)

    # ------------------------------------------------------------------ queries
    def is_holiday(self, d: date) -> bool:
        return d in self.holidays

    def is_trading_day(self, d: date) -> bool:
        if d in self.special_sessions:
            return True
        if d.weekday() >= 5:
            return False
        if d.year not in self.covered_years:
            log.debug("holiday list does not cover this year; assuming weekday is a trading day",
                      extra={"data": {"date": d.isoformat()}})
        return d not in self.holidays

    def session_times(self, d: date) -> SessionTimes | None:
        if not self.is_trading_day(d):
            return None
        if d in self.special_sessions:
            o, c, _ = self.special_sessions[d]
            open_dt, close_dt = _at(d, o), _at(d, c)
            return SessionTimes(d, open_dt, open_dt, close_dt - timedelta(minutes=15), close_dt, special=True)
        return SessionTimes(d, _at(d, self.pre_open_t), _at(d, self.open_t), _at(d, self.square_off_t),
                            _at(d, self.close_t))

    def next_trading_day(self, d: date) -> date:
        n = d + timedelta(days=1)
        while not self.is_trading_day(n):
            n += timedelta(days=1)
        return n

    def previous_trading_day(self, d: date) -> date:
        p = d - timedelta(days=1)
        while not self.is_trading_day(p):
            p -= timedelta(days=1)
        return p

    def trading_days(self, start: date, end: date) -> list[date]:
        out, d = [], start
        while d <= end:
            if self.is_trading_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out

    def holiday_set(self) -> set[date]:
        return set(self.holidays)


def _at(d: date, t: time) -> datetime:
    return datetime.combine(d, t, tzinfo=IST)


# ---------------------------------------------------------------------- holiday file
def load_holidays_file(path: Path) -> tuple[dict[date, str], dict[date, tuple[time, time, str]]]:
    if not Path(path).exists():
        log.warning("holiday file missing", extra={"data": {"path": str(path)}})
        return {}, {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    holidays: dict[date, str] = {}
    for _year, items in (data.get("holidays") or {}).items():
        for h in items or []:
            holidays[date.fromisoformat(str(h["date"]))] = str(h.get("description", ""))
    special: dict[date, tuple[time, time, str]] = {}
    for s in data.get("special_sessions") or []:
        special[date.fromisoformat(str(s["date"]))] = (_t(s["open"]), _t(s["close"]), str(s.get("description", "")))
    return holidays, special


def refresh_holidays_file(path: Path, fetched: list[dict[str, str]]) -> int:
    """Merge freshly fetched holidays into the YAML file (keeps other years and special sessions).
    Returns the number of holidays written for the fetched years."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    data = data or {}
    by_year: dict[int, list[dict[str, str]]] = {int(k): v for k, v in (data.get("holidays") or {}).items()}
    new_years: dict[int, list[dict[str, str]]] = {}
    for h in fetched:
        new_years.setdefault(int(h["date"][:4]), []).append({"date": h["date"], "description": h["description"]})
    by_year.update(new_years)   # NSE's list for a year replaces our copy of that year
    data["holidays"] = {y: sorted(v, key=lambda x: x["date"]) for y, v in sorted(by_year.items())}
    data["fetched_at"] = date.today().isoformat()
    data.setdefault("source", "https://www.nseindia.com/api/holiday-master?type=trading")
    data.setdefault("special_sessions", [])
    header = ("# NSE equity (CM segment) trading holidays - refreshed automatically from NSE.\n"
              "# special_sessions (e.g. Muhurat trading) are maintained manually:\n"
              "#   - {date: \"YYYY-MM-DD\", open: \"18:00\", close: \"19:00\", description: \"Muhurat trading\"}\n")
    body = yaml.safe_dump({"source": data["source"], "fetched_at": data["fetched_at"], "holidays": data["holidays"],
                           "special_sessions": data["special_sessions"]}, sort_keys=False, allow_unicode=True)
    path.write_text(header + body, encoding="utf-8")
    return sum(len(v) for v in new_years.values())
