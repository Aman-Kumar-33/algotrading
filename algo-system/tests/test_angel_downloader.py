from datetime import date, datetime

import pandas as pd
import pytest

from backend.backtest_data_pipeline.angel_downloader import AngelDownloader, is_range_too_large_error
from backend.backtest_data_pipeline.manifest import Manifest
from backend.backtest_data_pipeline.rate_limiter import RateLimitGuard, TokenBucket
from backend.core.clock import IST

NOW = datetime(2026, 9, 29, 12, 0, tzinfo=IST)
SYMBOLS = {"RELIANCE": {"token": "2885", "exchange": "NSE"}, "^NSEI": {"token": "99926000", "exchange": "NSE"}}


def make_fake_df(start, n=3):
    ts = pd.date_range(start, periods=n, freq="1D", tz=IST)
    return pd.DataFrame({"ts": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 100})


def make_downloader(settings, fetch_fn, manifest_name="angel_manifest.db"):
    manifest = Manifest(settings.paths.manifest / manifest_name)
    guard = RateLimitGuard(backoff_base=0.001, backoff_max=0.002, breaker_threshold=3, breaker_pause=0.005,
                           sleep=lambda s: None)
    dl = AngelDownloader(settings, manifest, fetch_fn, limiter=TokenBucket(1e6, burst=10_000), guard=guard,
                         now_fn=lambda: NOW)
    return dl, manifest


def test_is_range_too_large_error_detects_common_phrasings():
    assert is_range_too_large_error("Total number of days for ONE_MINUTE should be less than or equal to 30")
    assert is_range_too_large_error("Invalid dateRange")
    assert not is_range_too_large_error("Access denied because of exceeding access rate")
    assert not is_range_too_large_error("Invalid Client ID")


def test_first_download_writes_raw_and_manifest(settings):
    calls = []

    def fetch(info, interval, start, end):
        calls.append((info["token"], start, end))
        return make_fake_df(start, 5), None

    dl, manifest = make_downloader(settings, fetch)
    report = dl.run(SYMBOLS, ["1d"], default_start=date(2023, 9, 29))
    assert report.ok == {"RELIANCE", "^NSEI"} and report.requests == 2
    raw = pd.read_parquet(settings.paths.backtest_data / "raw" / "angelone" / "1d" / "RELIANCE.parquet")
    assert len(raw) == 5 and list(raw.columns) == ["ts", "open", "high", "low", "close", "volume"]
    idx = pd.read_parquet(settings.paths.backtest_data / "raw" / "angelone" / "1d" / "IDX_NSEI.parquet")
    assert len(idx) == 5
    st = manifest.get("RELIANCE", "1d")
    assert st.status == "ok" and st.rows == 5


def test_rerun_skips_recently_updated_symbols(settings):
    calls = []

    def fetch(info, interval, start, end):
        calls.append(1)
        return make_fake_df(start), None

    dl, _ = make_downloader(settings, fetch)
    dl.run(SYMBOLS, ["1d"], default_start=date(2023, 9, 29))
    calls.clear()
    report = dl.run(SYMBOLS, ["1d"], default_start=date(2023, 9, 29))
    assert calls == [] and report.skipped_fresh == 2 and report.requests == 0


def test_incremental_update_starts_from_last_bar(settings):
    def fetch(info, interval, start, end):
        return make_fake_df(start, 5), None

    dl, manifest = make_downloader(settings, fetch)
    dl.run({"RELIANCE": SYMBOLS["RELIANCE"]}, ["1d"], default_start=date(2023, 9, 29))
    st = manifest.get("RELIANCE", "1d")
    last_bar_date = pd.Timestamp(st.last_bar).date()

    jobs = dl.plan_jobs({"RELIANCE": SYMBOLS["RELIANCE"]}, "1d", default_start=date(2023, 9, 29), force=True)
    assert jobs[0].start == last_bar_date - pd.Timedelta(days=1)


def test_range_too_large_splits_and_shrinks_learned_window(settings):
    settings["angelone"]["intervals"]["1m"] = {"window_days": 30, "refresh_hours": 12}
    calls = []

    def fetch(info, interval, start, end):
        calls.append((start, end))
        if (end - start).days > 10:
            return None, "Total number of days for ONE_MINUTE should be less than or equal to 10"
        return make_fake_df(start), None

    dl, _ = make_downloader(settings, fetch)
    report = dl.run({"RELIANCE": SYMBOLS["RELIANCE"]}, ["1m"], default_start=date(2026, 9, 1))
    assert report.window_shrinks > 0 and report.ok == {"RELIANCE"}
    assert dl._window_days["1m"] <= 10   # the learned window has shrunk to fit the (simulated) real limit
    leaf_calls = [c for c in calls if (c[1] - c[0]).days <= 10]
    assert len(leaf_calls) >= 2 and all((e - s).days <= 10 for s, e in leaf_calls)


def test_rate_limited_response_retries_then_succeeds(settings):
    attempts = {"n": 0}

    def fetch(info, interval, start, end):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return None, "Access denied because of exceeding access rate"
        return make_fake_df(start), None

    dl, manifest = make_downloader(settings, fetch)
    report = dl.run({"RELIANCE": SYMBOLS["RELIANCE"]}, ["1d"], default_start=date(2026, 9, 20))
    assert report.ok == {"RELIANCE"} and report.rate_limit_hits == 1
    assert manifest.get("RELIANCE", "1d").status == "ok"


def test_rate_limit_exception_backs_off_and_retries(settings):
    def fetch(info, interval, start, end):
        if not hasattr(fetch, "called"):
            fetch.called = True
            raise Exception("YFRateLimitError-like: Too Many Requests")
        return make_fake_df(start), None

    dl, manifest = make_downloader(settings, fetch)
    report = dl.run({"RELIANCE": SYMBOLS["RELIANCE"]}, ["1d"], default_start=date(2026, 9, 20))
    assert report.ok == {"RELIANCE"} and report.rate_limit_hits == 1


def test_persistent_error_is_recorded_and_not_retried_forever(settings):
    settings["angelone"]["max_retries"] = 1

    def fetch(info, interval, start, end):
        return None, "Invalid Client ID"

    dl, manifest = make_downloader(settings, fetch)
    report = dl.run({"RELIANCE": SYMBOLS["RELIANCE"]}, ["1d"], default_start=date(2026, 9, 20))
    assert "RELIANCE" in report.errors
    assert manifest.get("RELIANCE", "1d").status == "error"


def test_empty_response_for_already_stored_symbol_is_not_an_error(settings):
    def fetch(info, interval, start, end):
        return make_fake_df(start, 5), None

    dl, manifest = make_downloader(settings, fetch)
    dl.run({"RELIANCE": SYMBOLS["RELIANCE"]}, ["1d"], default_start=date(2023, 9, 29))

    def empty_fetch(info, interval, start, end):
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"]), None

    dl2 = AngelDownloader(settings, manifest, empty_fetch, limiter=dl.limiter, guard=dl.guard, now_fn=lambda: NOW)
    report = dl2.run({"RELIANCE": SYMBOLS["RELIANCE"]}, ["1d"], default_start=date(2023, 9, 29), force=True)
    assert report.ok == {"RELIANCE"} and report.errors == {}
