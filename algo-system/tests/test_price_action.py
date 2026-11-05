import numpy as np
import pandas as pd
import pytest

from backend.features import price_action as pa


# ---------------------------------------------------------------------- swings
def test_swings_detect_zigzag_pivots():
    close = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2]
    high = pd.Series([c + 0.5 for c in close])
    low = pd.Series([c - 0.5 for c in close])
    sw = pa.swings(high, low, left=2, right=2)
    assert list(sw.index[sw.swing_high]) == [5, 15]
    assert list(sw.index[sw.swing_low]) == [10]
    assert sw["swing_high_price"].iloc[5] == pytest.approx(6.5)


def test_confirmed_at_shifts_forward_and_has_no_lookahead():
    mark = pd.Series([False, False, True, False, False])
    conf = pa.confirmed_at(mark, right=2)
    assert conf.tolist() == [False, False, False, False, True]


# ---------------------------------------------------------------------- inside/outside bars
def test_inside_and_outside_bars():
    high = pd.Series([10, 9, 12])
    low = pd.Series([5, 6, 4])
    out = pa.inside_outside_bars(high, low)
    assert out["inside_bar"].tolist() == [False, True, False]
    assert out["outside_bar"].tolist() == [False, False, True]


def test_identical_bar_is_neither_inside_nor_outside():
    high = pd.Series([10, 10])
    low = pd.Series([5, 5])
    out = pa.inside_outside_bars(high, low)
    assert not out["outside_bar"].iloc[1]   # equal range: "inside" (<=/>=), not "outside" (strictly bigger)
    assert out["inside_bar"].iloc[1]


# ---------------------------------------------------------------------- pin bars
def test_bullish_pin_bar_hammer_shape():
    o, h, l, c = pd.Series([100]), pd.Series([100.2]), pd.Series([95.0]), pd.Series([99.8])
    assert pa.pin_bar(o, h, l, c).iloc[0] == 1


def test_bearish_pin_bar_shooting_star_shape():
    o, h, l, c = pd.Series([100.0]), pd.Series([105.0]), pd.Series([99.8]), pd.Series([100.3])
    assert pa.pin_bar(o, h, l, c).iloc[0] == -1


def test_normal_candle_is_not_a_pin_bar():
    o, h, l, c = pd.Series([100.0]), pd.Series([102.0]), pd.Series([98.0]), pd.Series([101.5])
    assert pa.pin_bar(o, h, l, c).iloc[0] == 0


# ---------------------------------------------------------------------- fair value gaps
def test_bullish_fair_value_gap():
    high = pd.Series([10.0, 10.5, 13.0])
    low = pd.Series([9.0, 10.2, 12.0])
    fvg = pa.fair_value_gaps(high, low)
    assert fvg["bullish_fvg"].tolist() == [False, False, True]
    assert (fvg["fvg_bottom"].iloc[2], fvg["fvg_top"].iloc[2]) == (10.0, 12.0)


def test_bearish_fair_value_gap():
    high = pd.Series([10.0, 9.5, 7.0])
    low = pd.Series([9.0, 8.5, 6.5])
    fvg = pa.fair_value_gaps(high, low)
    assert fvg["bearish_fvg"].tolist() == [False, False, True]
    assert (fvg["fvg_bottom"].iloc[2], fvg["fvg_top"].iloc[2]) == (7.0, 9.0)


def test_no_gap_when_candles_overlap():
    high = pd.Series([10.0, 10.5, 10.8])
    low = pd.Series([9.0, 9.5, 9.8])
    fvg = pa.fair_value_gaps(high, low)
    assert not fvg["bullish_fvg"].any() and not fvg["bearish_fvg"].any()


# ---------------------------------------------------------------------- support/resistance
def test_cluster_zones_groups_nearby_prices_and_drops_singletons():
    prices = pd.Series([100.0, 100.2, 100.1, 150.0, 99.9])
    zones = pa.cluster_zones(prices, atr_at_prices=1.0, cluster_atr_mult=0.5, min_touches=2)
    assert len(zones) == 1
    assert zones[0].touches == 4 and zones[0].level == pytest.approx(100.05, abs=0.01)


def test_rolling_nearest_levels_uses_only_confirmed_swings_and_updates_forward():
    close = pd.Series([100, 101, 102, 103, 104, 105])
    shc = pd.Series([False, True, False, False, False, False])
    slc = pd.Series([False, False, False, True, False, False])
    shp = pd.Series([np.nan, 110, np.nan, np.nan, np.nan, np.nan])
    slp = pd.Series([np.nan, np.nan, np.nan, 95, np.nan, np.nan])
    out = pa.rolling_nearest_levels(close, shc, slc, shp, slp)
    assert pd.isna(out["nearest_resistance"].iloc[0])
    assert out["nearest_resistance"].iloc[1:].tolist() == [110, 110, 110, 110, 110]
    assert pd.isna(out["nearest_support"].iloc[0]) and pd.isna(out["nearest_support"].iloc[2])
    assert out["nearest_support"].iloc[3:].tolist() == [95, 95, 95]


def test_rolling_nearest_levels_picks_the_closest_of_several():
    close = pd.Series([100])
    shc = pd.Series([False])
    slc = pd.Series([False])
    shp = pd.Series([np.nan])
    slp = pd.Series([np.nan])
    # feed two confirmed highs via a longer series and check only the nearer one is picked
    close = pd.Series([100, 100, 100])
    shc = pd.Series([True, True, False])
    slc = pd.Series([False, False, False])
    shp = pd.Series([120.0, 105.0, np.nan])
    slp = pd.Series([np.nan, np.nan, np.nan])
    out = pa.rolling_nearest_levels(close, shc, slc, shp, slp)
    assert out["nearest_resistance"].iloc[-1] == 105.0


# ---------------------------------------------------------------------- market structure
@pytest.fixture
def trend_reversal_scenario():
    rng = np.random.default_rng(7)
    closes = []
    closes += list(np.linspace(100, 120, 11))
    closes += list(np.linspace(120, 110, 7))[1:]
    closes += list(np.linspace(110, 135, 11))[1:]
    closes += list(np.linspace(135, 122, 7))[1:]
    closes += list(np.linspace(122, 140, 5))[1:]
    closes += [138, 100, 95]
    closes += list(np.linspace(95, 90, 4))[1:]
    close = pd.Series(closes) + rng.normal(0, 0.05, len(closes))
    n = len(close)
    open_ = close.shift(1).fillna(close.iloc[0])
    wick = rng.uniform(0.2, 0.5, n)
    high = pd.concat([open_, close], axis=1).max(axis=1) + wick
    low = pd.concat([open_, close], axis=1).min(axis=1) - wick
    open_.iloc[38], close.iloc[38] = 138.0, 100.0    # sharp bearish displacement candle
    high.iloc[38], low.iloc[38] = 139.0, 99.0
    return open_, high, low, close


def test_structure_establishes_uptrend_with_bos(trend_reversal_scenario):
    o, h, l, c = trend_reversal_scenario
    res = pa.analyze_structure(o, h, l, c, left=2, right=2, impulse_atr_mult=1.5)
    assert res["trend"].iloc[21] == 1 and res["bos"].iloc[21]         # first break of structure -> bullish
    assert res["trend"].iloc[35] == 1 and res["bos"].iloc[35]         # continuation break, still bullish
    assert not res["choch"].iloc[21] and not res["choch"].iloc[35]


def test_structure_detects_choch_and_sweep_on_reversal(trend_reversal_scenario):
    o, h, l, c = trend_reversal_scenario
    res = pa.analyze_structure(o, h, l, c, left=2, right=2, impulse_atr_mult=1.5)
    assert res["trend"].iloc[38] == -1 and res["choch"].iloc[38]      # breaks the higher-low -> reversal
    assert res["sweep_high"].iloc[38]                                 # the big red candle wicks above a recent high
    assert res["trend"].iloc[42] == -1                                # downtrend persists afterwards


def test_order_block_created_and_mitigated():
    open_ = pd.Series([100.0, 98.0, 110.0, 115.0, 97.0, 96.0])
    close = pd.Series([98.0, 110.0, 115.0, 99.0, 96.0, 95.0])
    high = pd.Series([101.0, 111.0, 116.0, 116.0, 98.0, 97.0])
    low = pd.Series([97.0, 97.5, 109.0, 98.5, 95.0, 94.0])
    atr = pd.Series([2.0] * 6)
    res = pa.analyze_structure(open_, high, low, close, left=1, right=1, impulse_atr_mult=1.5, atr=atr)

    # bar1: big bullish displacement after bar0's down candle -> bullish OB = bar0's body, not wiped
    # out by its own bar's wick even though that wick dips below the zone
    assert (res["bull_ob_low"].iloc[1], res["bull_ob_high"].iloc[1]) == (98.0, 100.0)
    assert (res["bull_ob_low"].iloc[2], res["bull_ob_high"].iloc[2]) == (98.0, 100.0)   # still unmitigated

    # bar3: big bearish displacement after bar2's up candle -> bearish OB = bar2's body
    assert (res["bear_ob_low"].iloc[3], res["bear_ob_high"].iloc[3]) == (110.0, 115.0)
    assert (res["bull_ob_low"].iloc[3], res["bull_ob_high"].iloc[3]) == (98.0, 100.0)   # both active at once

    # bar4: price trades back below 98 -> bullish OB mitigated (consumed); bearish OB untouched
    assert pd.isna(res["bull_ob_low"].iloc[4])
    assert (res["bear_ob_low"].iloc[4], res["bear_ob_high"].iloc[4]) == (110.0, 115.0)


def test_no_impulse_means_no_order_block():
    open_ = pd.Series([100.0, 99.0, 100.0, 99.0])
    close = pd.Series([99.0, 100.0, 99.0, 100.0])
    high = pd.Series([100.2, 100.2, 100.2, 100.2])
    low = pd.Series([98.8, 98.8, 98.8, 98.8])
    atr = pd.Series([2.0] * 4)
    res = pa.analyze_structure(open_, high, low, close, left=1, right=1, impulse_atr_mult=1.5, atr=atr)
    assert res["bull_ob_low"].isna().all() and res["bear_ob_low"].isna().all()
