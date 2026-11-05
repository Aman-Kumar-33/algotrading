"""Feature pipeline tests: runs without error on real data, produces the expected columns, and - the
most important property - never looks ahead: truncating the input must not change any earlier value."""
import warnings

import pandas as pd
import pytest

from backend.features.pipeline import align_higher_timeframe, build_features


@pytest.fixture
def daily_reliance():
    return pd.read_parquet("../backtest_data/clean/1d/RELIANCE.parquet").tail(600).reset_index(drop=True)


@pytest.fixture
def intraday_reliance():
    path = "../backtest_data/clean/5m/RELIANCE.parquet"
    import os
    if not os.path.exists(path):
        pytest.skip("no 5m data downloaded - run scripts/download_history.py --intervals 5m + clean_data.py")
    return pd.read_parquet(path).tail(2000).reset_index(drop=True)


def test_build_features_runs_without_warnings_and_adds_expected_columns(daily_reliance):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        feat = build_features(daily_reliance, "1d")
    assert len(feat) == len(daily_reliance)
    for col in ("ema_20", "rsi_14", "atr_14", "adx_14", "supertrend_dir", "cdl_hammer", "cdl_engulfing",
               "struct_trend", "struct_bos", "nearest_support", "nearest_resistance", "chart_double",
               "chart_pattern", "regime", "avg_volume", "prior_trend"):
        assert col in feat.columns, col


def test_intraday_features_add_vwap_and_opening_range(intraday_reliance):
    feat = build_features(intraday_reliance, "5m")
    assert {"vwap", "or_high", "or_low", "or_established"} <= set(feat.columns)


def test_build_features_has_no_lookahead(daily_reliance):
    full = build_features(daily_reliance, "1d")
    truncated = build_features(daily_reliance.iloc[:500].copy(), "1d")
    check_at = 498
    for col in full.columns:
        if col == "chart_pattern":   # object dtype label, compared separately below
            continue
        a, b = full[col].iloc[check_at], truncated[col].iloc[check_at]
        assert (a == b) or (pd.isna(a) and pd.isna(b)), col
    assert full["chart_pattern"].iloc[check_at] == truncated["chart_pattern"].iloc[check_at] or \
        (pd.isna(full["chart_pattern"].iloc[check_at]) and pd.isna(truncated["chart_pattern"].iloc[check_at]))


def test_align_higher_timeframe_uses_only_closed_bars():
    """A lower-timeframe bar must only see the higher-timeframe bar that had already *closed* by then,
    never the one still forming around it."""
    higher_ts = pd.to_datetime(["2026-09-25 09:15", "2026-09-25 10:15", "2026-09-25 11:15"])
    higher_df = pd.DataFrame({"supertrend_dir": [1, -1, 1]})
    lower_ts = pd.Series(pd.to_datetime(["2026-09-25 09:20", "2026-09-25 10:14", "2026-09-25 10:16",
                                        "2026-09-25 11:20"]))
    out = align_higher_timeframe(higher_df, lower_ts.index, higher_ts, lower_ts)
    # 09:20 -> only the 09:15 bar has closed (value 1)
    # 10:14 -> still only the 09:15 bar has closed (the 10:15 bar hasn't happened yet)
    # 10:16 -> the 10:15 bar just closed (value -1)
    # 11:20 -> the 11:15 bar has closed (value 1)
    assert out.tolist() == [1, 1, -1, 1]


def test_align_higher_timeframe_before_first_bar_is_nan():
    higher_ts = pd.to_datetime(["2026-09-25 10:15"])
    higher_df = pd.DataFrame({"supertrend_dir": [1]})
    lower_ts = pd.Series(pd.to_datetime(["2026-09-25 09:20"]))
    out = align_higher_timeframe(higher_df, lower_ts.index, higher_ts, lower_ts)
    assert pd.isna(out.iloc[0])
