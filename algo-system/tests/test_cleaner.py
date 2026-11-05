from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from backend.backtest_data_pipeline.cleaner import DataCleaner, trading_days_from_reference
from backend.backtest_data_pipeline.corporate_actions import extract_actions, split_factor_after
from backend.backtest_data_pipeline.quality_report import quality_score
from backend.core.clock import IST
from tests.conftest import make_raw_daily, make_raw_intraday

D1, D2 = date(2026, 9, 24), date(2026, 9, 25)


@pytest.fixture
def cleaner(settings):
    """Generic cleaner over the full 09:15-15:30 session (source-independent rules)."""
    cfg = dict(settings.section("cleaning"), intraday_data_end="15:30")
    return DataCleaner(cfg, settings.section("market"))


@pytest.fixture
def yahoo_cleaner(settings):
    """Cleaner with the real settings, including Yahoo's 15:15 intraday data end."""
    return DataCleaner(settings.section("cleaning"), settings.section("market"))


def utc(y, m, d, hh, mm):
    return pd.Timestamp(datetime(y, m, d, hh, mm, tzinfo=IST)).tz_convert("UTC")


def test_clean_intraday_happy_path(cleaner):
    days = list(pd.bdate_range(end=D2, periods=5).date)
    raw = make_raw_intraday(days)
    res = cleaner.clean(raw, "1m", trading_days=set(days))
    df = res.df
    assert len(df) == 5 * 375 and str(df["ts"].dt.tz) == "Asia/Kolkata"
    assert df["ts"].iloc[0].strftime("%H:%M") == "09:15" and df["ts"].iloc[-1].strftime("%H:%M") == "15:29"
    assert df["day_ok"].all() and df["volume"].dtype == "int64"
    score, _ = quality_score(res.issues, "1m")
    assert score >= 95


def test_duplicates_nan_and_out_of_session_removed(cleaner):
    raw = make_raw_intraday([D2])
    dup = raw.iloc[[10]]
    extra = raw.iloc[[0]].copy()
    extra["ts"] = utc(2026, 9, 25, 15, 45)             # after close
    nan_row = raw.iloc[[20]].copy()
    nan_row["ts"] = utc(2026, 9, 25, 9, 14)            # pre-open
    raw = pd.concat([raw, dup, extra, nan_row], ignore_index=True)
    raw.loc[5, ["open", "high", "low", "close"]] = np.nan
    res = cleaner.clean(raw, "1m", trading_days={D2})
    assert res.issues["duplicates_dropped"] == 1
    assert res.issues["nan_rows_dropped"] == 1
    assert res.issues["out_of_session_dropped"] == 2
    assert len(res.df) == 374


def test_weekend_and_holiday_bars_dropped(cleaner):
    sat = date(2026, 9, 26)
    raw = make_raw_intraday([D2, sat])
    res = cleaner.clean(raw, "1m", trading_days={D2}, holidays=set())
    assert set(res.df["ts"].dt.date) == {D2}
    assert res.issues["non_trading_day_dropped"] == 375
    hol = date(2026, 10, 2)
    raw = make_raw_intraday([D2, hol])
    res = cleaner.clean(raw, "1m", trading_days={D2}, holidays={hol})
    assert set(res.df["ts"].dt.date) == {D2}


def test_unverified_day_with_volume_is_kept(cleaner):
    raw = make_raw_intraday([D1, D2])
    # D1 lies inside the reference range but is missing from it - the stock traded volume, so keep it
    res = cleaner.clean(raw, "1m", trading_days={date(2026, 9, 23), D2})
    assert D1 in set(res.df["ts"].dt.date) and res.issues["unverified_day_rows"] == 375


def test_ohlc_small_violation_repaired_big_dropped(cleaner):
    raw = make_raw_intraday([D2])
    i, j = 50, 60
    raw.loc[i, "high"] = max(raw.loc[i, "open"], raw.loc[i, "close"]) * 0.9995   # 0.05% below body -> repair
    raw.loc[j, "high"] = max(raw.loc[j, "open"], raw.loc[j, "close"]) * 0.95     # 5% below body -> drop
    res = cleaner.clean(raw, "1m", trading_days={D2})
    assert res.issues["ohlc_repaired"] == 1 and res.issues["ohlc_dropped"] == 1
    df = res.df
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()


def test_bad_ticks_wick_clipped_and_close_spike_dropped(cleaner):
    raw = make_raw_intraday([D2])
    raw.loc[100, "high"] = raw.loc[100, "high"] * 1.20            # 20% wick spike
    raw.loc[200, ["open", "high", "low", "close"]] = raw.loc[199, "close"] * 1.25   # one-bar jump & back
    res = cleaner.clean(raw, "1m", trading_days={D2})
    assert res.issues["wick_spikes_repaired"] >= 1
    assert res.issues["close_spikes_dropped"] == 1
    assert res.df["high"].max() < raw["high"].max() / 1.1


def test_real_trend_is_not_flagged_as_spike(cleaner):
    raw = make_raw_intraday([D2])
    # a genuine breakout: price steps up 3% and stays there
    raw.loc[200:, ["open", "high", "low", "close", "adj_close"]] *= 1.03
    res = cleaner.clean(raw, "1m", trading_days={D2})
    assert res.issues["close_spikes_dropped"] == 0


def test_stale_run_flagged(cleaner):
    raw = make_raw_intraday([D2])
    frozen = raw.loc[100, ["open", "high", "low", "close"]].to_numpy()
    for k in range(100, 115):
        raw.loc[k, ["open", "high", "low", "close"]] = frozen
        raw.loc[k, "volume"] = 0.0
    res = cleaner.clean(raw, "1m", trading_days={D2})
    assert res.issues["stale_rows"] == 15


def test_incomplete_day_marked_unusable_but_not_filled(cleaner):
    raw = make_raw_intraday([D1, D2])
    d2 = raw["ts"].dt.tz_convert(IST).dt.date == D2
    raw = raw.drop(raw.index[d2][:100])                   # D2 loses 100 of 375 bars (27%)
    res = cleaner.clean(raw, "1m", trading_days={D1, D2})
    ok = res.df.groupby(res.df["ts"].dt.date)["day_ok"].first()
    assert ok[D1] and not ok[D2]
    assert len(res.df) == 650                            # nothing invented
    assert res.issues["incomplete_days"] == 1


def test_intraday_crosschecked_against_daily(cleaner):
    raw = make_raw_intraday([D1, D2])
    first = cleaner.clean(raw, "1m", trading_days={D1, D2}).df
    daily = first.groupby(first["ts"].dt.date).agg(high=("high", "max"), low=("low", "min")).reset_index()
    daily["ts"] = pd.to_datetime(daily["ts"]).dt.tz_localize(IST)
    daily.loc[daily["ts"].dt.date == D2, "high"] *= 1.10   # daily says the high was 10% higher
    res = cleaner.clean(raw, "1m", trading_days={D1, D2}, daily_ref=daily)
    assert res.issues["daily_mismatch_days"] == 1
    assert not res.df.loc[res.df["ts"].dt.date == D2, "day_ok"].any()


def test_daily_adjustments_and_unadjusted_prices(cleaner):
    days = list(pd.bdate_range(end=D2, periods=300).date)
    raw = make_raw_daily(days)
    split_day = days[200]
    raw.loc[200, "stock_splits"] = 2.0          # 2:1 split
    raw.loc[250, "dividends"] = 5.0
    raw["adj_close"] = raw["close"] * np.where(np.arange(300) < 250, 0.98, 1.0)
    actions = extract_actions(raw)
    assert len(actions) == 2
    res = cleaner.clean(raw, "1d", trading_days=set(days), actions=actions)
    df = res.df
    before = df.loc[df["ts"].dt.date < split_day].iloc[-1]
    after = df.loc[df["ts"].dt.date >= split_day].iloc[0]
    assert before["close_unadj"] == pytest.approx(before["close"] * 2)
    assert after["close_unadj"] == pytest.approx(after["close"])
    assert df["adj_factor"].iloc[0] == pytest.approx(0.98)
    assert df["close_adj"].iloc[-1] == pytest.approx(df["close"].iloc[-1])


def test_daily_missing_days_counted(cleaner):
    days = list(pd.bdate_range(end=D2, periods=300).date)
    raw = make_raw_daily(days).drop(index=[100, 101, 102]).reset_index(drop=True)
    res = cleaner.clean(raw, "1d", trading_days=set(days))
    assert res.issues["missing_days"] == 3


def test_split_factor_after():
    actions = pd.DataFrame({"date": pd.to_datetime(["2020-01-10", "2022-06-01"]), "dividend": [0, 0],
                            "split_ratio": [2.0, 5.0]})
    dates = pd.Series(pd.to_datetime(["2019-12-31", "2020-01-10", "2021-01-01", "2023-01-01"]))
    assert split_factor_after(dates, actions).tolist() == [10.0, 5.0, 5.0, 1.0]


def test_trading_days_from_reference_extends_with_calendar():
    ref = make_raw_daily([date(2026, 9, 21), date(2026, 9, 22)])
    days = trading_days_from_reference(ref, holidays={date(2026, 9, 24)}, extend_to=date(2026, 9, 25))
    assert date(2026, 9, 23) in days and date(2026, 9, 24) not in days and date(2026, 9, 25) in days


def test_quality_score_penalises_bad_data():
    good = {"raw_rows": 1000, "clean_rows": 1000, "days": 20, "avg_missing_bar_frac": 0.0, "unusable_days": 0}
    bad = {"raw_rows": 1000, "clean_rows": 800, "nan_rows_dropped": 150, "stale_rows": 100, "days": 20,
           "avg_missing_bar_frac": 0.2, "unusable_days": 8}
    assert quality_score(good, "5m")[0] == 100
    s, reasons = quality_score(bad, "5m")
    assert s < 70 and reasons


def test_bars_after_yahoo_data_end_dropped_and_not_gaps(yahoo_cleaner):
    cleaner = yahoo_cleaner
    days = list(pd.bdate_range(end=D2, periods=5).date)
    raw = make_raw_intraday(days)
    t = raw["ts"].dt.tz_convert(IST)
    late = (t.dt.hour * 60 + t.dt.minute) >= 15 * 60 + 15
    frozen = raw.loc[late].groupby(t[late].dt.date)["open"].transform("first")
    for c in ("open", "high", "low", "close"):
        raw.loc[late, c] = frozen                               # like Yahoo index bars after 15:15
    res = cleaner.clean(raw, "1m", trading_days=set(days), is_index=True)
    assert res.issues["after_data_end_dropped"] == 5 * 15
    assert res.df["ts"].dt.strftime("%H:%M").max() == "15:14"
    assert res.df["day_ok"].all() and res.issues["expected_bars_per_day"] == 360 and res.issues["stale_rows"] == 0


def test_hourly_expected_bars_end_at_1415_bucket(yahoo_cleaner):
    cleaner = yahoo_cleaner
    days = list(pd.bdate_range(end=D2, periods=5).date)
    from backend.data.resample import resample_bars
    clean_1m = cleaner.clean(make_raw_intraday(days), "1m", trading_days=set(days)).df
    hourly = resample_bars(clean_1m, "1h").assign(adj_close=lambda x: x["close"], dividends=0.0, stock_splits=0.0)
    hourly["ts"] = hourly["ts"].dt.tz_convert("UTC")
    res = cleaner.clean(hourly, "1h", trading_days=set(days))
    assert res.df["day_ok"].all() and res.issues["expected_bars_per_day"] == 6
    assert res.df["ts"].dt.strftime("%H:%M").max() == "14:15"


def test_unverified_days_only_counted_inside_reference_range(cleaner):
    early = [date(2005, 1, 3), date(2005, 1, 4)]
    raw = make_raw_daily(early + [D1, D2])
    res = cleaner.clean(raw, "1d", trading_days={D1, D2})
    assert res.issues["unverified_day_rows"] == 0 and len(res.df) == 4
