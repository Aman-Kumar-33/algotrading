from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from backend.backtest_data_pipeline.manifest import Manifest
from backend.backtest_data_pipeline.rate_limiter import RateLimitGuard, TokenBucket
from backend.backtest_data_pipeline.yf_downloader import YFDownloader
from backend.core.clock import IST
from backend.storage import parquet_store
from tests.conftest import make_raw_daily, make_raw_intraday

YAHOO_COLS = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "adj_close": "Adj Close",
              "volume": "Volume", "dividends": "Dividends", "stock_splits": "Stock Splits"}


def to_yahoo(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.set_index("ts").rename(columns=YAHOO_COLS)
    df.index.name = "Datetime" if df.index.tz is not None else "Date"
    return df


class FakeYahoo:
    """Mimics yf.download(group_by='ticker') + yfinance's per-ticker error dict."""

    def __init__(self, data: dict[str, pd.DataFrame]):
        self.data = {k: to_yahoo(v) for k, v in data.items()}
        self.calls: list[tuple[list[str], dict]] = []
        self.plan: list[str | None] = []

    def __call__(self, tickers, **kw):
        self.calls.append((list(tickers), kw))
        action = self.plan.pop(0) if self.plan else None
        if action == "raise_rl":
            raise Exception("YFRateLimitError('Too Many Requests. Rate limited. Try after a while.')")
        errors, frames = {}, {}
        for i, t in enumerate(tickers):
            if action == "rl_first" and i == 0:
                errors[t] = "YFRateLimitError('Too Many Requests. Rate limited.')"
                continue
            if t not in self.data:
                errors[t] = "YFPricesMissingError('possibly delisted; no price data found')"
                continue
            df = self.data[t]
            if "start" in kw:
                d = df.index.tz_convert(IST).date if df.index.tz is not None else df.index.date
                s, e = date.fromisoformat(kw["start"]), date.fromisoformat(kw["end"])
                df = df.loc[(d >= s) & (d < e)]
            frames[t] = df
        if not frames:
            return pd.DataFrame(), errors
        return pd.concat(frames, axis=1), errors


def trading_days(n: int, end: date) -> list[date]:
    return list(pd.bdate_range(end=end, periods=n).date)


def make_downloader(settings, fake, now: datetime):
    manifest = Manifest(settings.paths.manifest / "manifest.db")
    guard = RateLimitGuard(backoff_base=1, backoff_max=2, breaker_threshold=3, breaker_pause=5, sleep=lambda s: None)
    dl = YFDownloader(settings, manifest, limiter=TokenBucket(1e6, burst=10_000), guard=guard, fetch_fn=fake,
                      now_fn=lambda: now)
    return dl, manifest


SUNDAY = datetime(2026, 9, 27, 12, 0, tzinfo=IST)


def test_first_download_writes_raw_and_manifest(settings):
    days = trading_days(300, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days, seed=1), "BBB.NS": make_raw_daily(days, seed=2)})
    dl, manifest = make_downloader(settings, fake, SUNDAY)
    report = dl.run(["AAA.NS", "BBB.NS"], ["1d"])
    assert report.ok == {"AAA.NS", "BBB.NS"} and report.requests == 2
    assert fake.calls[0][1]["period"] == "max"
    raw = parquet_store.read(settings.paths.raw / "1d" / "AAA.parquet")
    assert len(raw) == 300 and list(raw.columns)[:5] == ["ts", "open", "high", "low", "close"]
    st = manifest.get("AAA.NS", "1d")
    assert st.status == "ok" and st.rows == 300 and st.last_bar.startswith("2026-09-25")


def test_rerun_skips_recently_updated_symbols(settings):
    days = trading_days(50, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days)})
    dl, _ = make_downloader(settings, fake, SUNDAY)
    dl.run(["AAA.NS"], ["1d"])
    fake.calls.clear()
    report = dl.run(["AAA.NS"], ["1d"])
    assert fake.calls == [] and report.skipped_fresh == 1 and report.requests == 0


def test_incremental_update_starts_at_last_bar_minus_overlap(settings):
    days = trading_days(50, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days)})
    dl, manifest = make_downloader(settings, fake, SUNDAY)
    dl.run(["AAA.NS"], ["1d"])
    later = SUNDAY + timedelta(days=2)
    dl2 = YFDownloader(settings, manifest, limiter=dl.limiter, guard=dl.guard, fetch_fn=fake, now_fn=lambda: later)
    jobs = dl2.plan_jobs(["AAA.NS"], "1d")
    assert len(jobs) == 1 and jobs[0].start == date(2026, 9, 25) - timedelta(days=7)
    assert jobs[0].end == later.date() + timedelta(days=1)


def test_rate_limit_exception_backs_off_and_retries(settings):
    days = trading_days(20, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days)})
    fake.plan = ["raise_rl"]
    dl, manifest = make_downloader(settings, fake, SUNDAY)
    report = dl.run(["AAA.NS"], ["1d"])
    assert len(fake.calls) == 2 and report.ok == {"AAA.NS"} and report.rate_limit_hits == 1
    assert manifest.get("AAA.NS", "1d").status == "ok"


def test_only_rate_limited_tickers_are_retried(settings):
    days = trading_days(20, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days, seed=1), "BBB.NS": make_raw_daily(days, seed=2)})
    fake.plan = ["rl_first"]
    dl, _ = make_downloader(settings, fake, SUNDAY)
    report = dl.run(["AAA.NS", "BBB.NS"], ["1d"])
    assert fake.calls[1][0] == ["AAA.NS"]
    assert report.ok == {"AAA.NS", "BBB.NS"}


def test_circuit_breaker_trips_on_repeated_rate_limits(settings):
    days = trading_days(20, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days)})
    fake.plan = ["raise_rl", "raise_rl", "raise_rl"]
    dl, _ = make_downloader(settings, fake, SUNDAY)
    report = dl.run(["AAA.NS"], ["1d"])
    assert report.breaker_trips == 1 and report.ok == {"AAA.NS"}


def test_retries_exhausted_marks_rate_limited_and_next_run_retries(settings):
    settings["yfinance"]["max_retries"] = 1
    days = trading_days(20, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days)})
    fake.plan = ["raise_rl", "raise_rl"]
    dl, manifest = make_downloader(settings, fake, SUNDAY)
    dl.run(["AAA.NS"], ["1d"])
    assert manifest.get("AAA.NS", "1d").status == "rate_limited"
    report = dl.run(["AAA.NS"], ["1d"])          # resumes: not skipped, succeeds now
    assert report.ok == {"AAA.NS"}


def test_missing_symbol_marked_no_data_and_not_retried_immediately(settings):
    fake = FakeYahoo({})
    dl, manifest = make_downloader(settings, fake, SUNDAY)
    report = dl.run(["GONE.NS"], ["1d"])
    assert report.no_data == {"GONE.NS"} and manifest.get("GONE.NS", "1d").status == "no_data"
    fake.calls.clear()
    dl.run(["GONE.NS"], ["1d"])
    assert fake.calls == []


def test_still_forming_intraday_bar_is_dropped(settings):
    d = date(2026, 9, 25)
    raw = make_raw_intraday([d])
    raw = raw.loc[raw["ts"] <= pd.Timestamp(datetime(2026, 9, 25, 10, 0, tzinfo=IST))]  # up to the 10:00 bar
    fake = FakeYahoo({"AAA.NS": raw})
    now = datetime(2026, 9, 25, 10, 0, 30, tzinfo=IST)   # 10:00 bar is still forming
    dl, _ = make_downloader(settings, fake, now)
    dl.run(["AAA.NS"], ["1m"])
    stored = parquet_store.read(settings.paths.raw / "1m" / "AAA.parquet")
    assert stored["ts"].max().tz_convert(IST).strftime("%H:%M") == "09:59"


def test_todays_daily_bar_dropped_until_after_close(settings):
    days = trading_days(10, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days)})
    dl, _ = make_downloader(settings, fake, datetime(2026, 9, 25, 14, 0, tzinfo=IST))
    dl.run(["AAA.NS"], ["1d"])
    stored = parquet_store.read(settings.paths.raw / "1d" / "AAA.parquet")
    assert stored["ts"].max().date() == date(2026, 9, 24)


def test_1m_history_is_paged_in_7_day_windows_skipping_weekend_only_windows(settings):
    dl, _ = make_downloader(settings, FakeYahoo({}), SUNDAY)
    jobs = dl.plan_jobs(["AAA.NS"], "1m")
    # 29-day lookback -> 5 windows of <=7 days; the last one (Sat 26 - Sun 27 Sep) has no trading day
    assert len(jobs) == 4
    assert all((j.end - j.start).days <= 7 for j in jobs)
    assert jobs[0].start == SUNDAY.date() - timedelta(days=29)
    assert jobs[-1].end == date(2026, 9, 26)


def test_5m_history_is_a_single_request(settings):
    dl, _ = make_downloader(settings, FakeYahoo({}), SUNDAY)
    jobs = dl.plan_jobs(["AAA.NS"], "5m")
    assert len(jobs) == 1 and jobs[0].start == SUNDAY.date() - timedelta(days=59)


def test_no_price_data_for_window_of_stored_symbol_is_not_delisted(settings):
    days = trading_days(30, date(2026, 9, 25))
    fake = FakeYahoo({"AAA.NS": make_raw_daily(days)})
    dl, manifest = make_downloader(settings, fake, SUNDAY)
    dl.run(["AAA.NS"], ["1d"])
    fake.data.clear()                       # Yahoo now answers "possibly delisted; no price data found"
    report = dl.run(["AAA.NS"], ["1d"], force=True)
    st = manifest.get("AAA.NS", "1d")
    assert st.status == "ok" and st.rows == 30 and report.no_data == set()


def test_gap_is_noted_when_update_is_too_late(settings):
    dl, manifest = make_downloader(settings, FakeYahoo({}), SUNDAY)
    manifest.record_success("AAA.NS", "5m", "2026-06-01T03:45:00+00:00", "2026-07-01T09:55:00+00:00", 100)
    jobs = dl.plan_jobs(["AAA.NS"], "5m", force=True)
    assert jobs[0].start == SUNDAY.date() - timedelta(days=59)
    assert "gap" in jobs[0].notes["AAA.NS"]


def test_chunks_respect_chunk_size(settings):
    dl, _ = make_downloader(settings, FakeYahoo({}), SUNDAY)
    syms = [f"S{i}.NS" for i in range(12)]
    jobs = dl.plan_jobs(syms, "1d")
    assert [len(j.symbols) for j in jobs] == [5, 5, 2]
