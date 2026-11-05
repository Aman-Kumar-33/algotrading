"""Tests for backend.backtest_data_pipeline.pipeline.merge_raw_sources - the function that lets
Angel One's deeper intraday history and yfinance's raw bars for the same symbol/interval be cleaned
as one combined frame, instead of Angel's fetch sitting unused on disk."""
import pandas as pd
import pytest

from backend.backtest_data_pipeline.pipeline import merge_raw_sources


def _df(ts, closes):
    return pd.DataFrame({"ts": ts, "open": closes, "high": closes, "low": closes, "close": closes,
                         "volume": [1000] * len(closes)})


def test_none_and_empty_inputs_are_ignored():
    assert merge_raw_sources(None, None) is None
    assert merge_raw_sources(None) is None
    empty = pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    assert merge_raw_sources(None, empty) is None


def test_single_source_is_returned_normalized_to_utc():
    naive = pd.to_datetime(["2024-01-01 09:15", "2024-01-01 09:20"])
    out = merge_raw_sources(_df(naive, [100, 101]))
    assert out is not None
    assert str(out["ts"].dt.tz) == "UTC"
    assert len(out) == 2


def test_naive_yfinance_and_tz_aware_angel_concatenate_without_error():
    naive = pd.to_datetime(["2024-01-01 03:45"])            # yfinance-style, assumed UTC (09:15 IST)
    aware = pd.to_datetime(["2024-01-02 09:15"]).tz_localize("Asia/Kolkata")   # Angel-style
    out = merge_raw_sources(_df(naive, [100]), _df(aware, [200]))
    assert len(out) == 2
    assert out["close"].tolist() == [100, 200]   # sorted by ts, both kept (different real instants)


def test_overlapping_timestamp_prefers_the_later_argument():
    ts = pd.to_datetime(["2024-01-01 09:15"]).tz_localize("UTC")
    yfinance_df = _df(ts, [100])
    angel_df = _df(ts, [999])   # same instant, different source
    out = merge_raw_sources(yfinance_df, angel_df)
    assert len(out) == 1 and out["close"].iloc[0] == 999   # angel_df passed last, wins


def test_result_is_sorted_by_timestamp_regardless_of_input_order():
    early = pd.to_datetime(["2024-01-01 09:15"]).tz_localize("UTC")
    late = pd.to_datetime(["2024-06-01 09:15"]).tz_localize("UTC")
    out = merge_raw_sources(_df(late, [2]), _df(early, [1]))
    assert out["close"].tolist() == [1, 2]
