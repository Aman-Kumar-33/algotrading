"""Chart pattern tests - hand-built swing sequences matching each pattern's textbook definition,
verified by construction (not by trusting the code's own output).

Some detectors (triangles/wedges/channels, cup & handle) re-evaluate a sliding window at every new
pivot, so the same real breakout can be reported from more than one overlapping window a bar or two
apart - tests for those check "the signal appears in the expected small range", not an exact single bar.
"""
import numpy as np
import pandas as pd
import pytest

from backend.features import price_action as pa
from backend.features.patterns import chart_patterns as ch


def build(prices, atr_val=1.0):
    close = pd.Series(prices, dtype=float)
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.concat([open_, close], axis=1).max(axis=1) + 0.05
    low = pd.concat([open_, close], axis=1).min(axis=1) - 0.05
    atr = pd.Series(atr_val, index=close.index)
    return open_, high, low, close, atr


def pivots_of(high, low, left=2, right=2):
    sw = pa.swings(high, low, left=left, right=right)
    hi_conf = pa.confirmed_at(sw.swing_high, right)
    lo_conf = pa.confirmed_at(sw.swing_low, right)
    hp_conf = sw.swing_high_price.shift(right)
    lp_conf = sw.swing_low_price.shift(right)
    return ch.zigzag_pivots(hi_conf, lo_conf, hp_conf, lp_conf)


# ---------------------------------------------------------------------- zigzag pivots
def test_zigzag_merges_consecutive_same_type_pivots_keeping_the_extreme():
    hi_conf = pd.Series([False, True, True, False])
    lo_conf = pd.Series([False, False, False, False])
    hp = pd.Series([np.nan, 100.0, 105.0, np.nan])
    lp = pd.Series([np.nan, np.nan, np.nan, np.nan])
    piv = ch.zigzag_pivots(hi_conf, lo_conf, hp, lp)
    assert len(piv) == 1 and piv[0].idx == 2 and piv[0].price == 105.0   # higher high wins


def test_zigzag_alternates_and_ignores_less_extreme_repeats():
    hi_conf = pd.Series([True, False, False, True])
    lo_conf = pd.Series([False, True, True, False])
    hp = pd.Series([100.0, np.nan, np.nan, 98.0])
    lp = pd.Series([np.nan, 90.0, 95.0, np.nan])   # second low (95) is less extreme than first (90)
    piv = ch.zigzag_pivots(hi_conf, lo_conf, hp, lp)
    assert [(p.idx, p.kind) for p in piv] == [(0, "H"), (1, "L"), (3, "H")]
    assert piv[1].price == 90.0   # kept the more extreme (lower) low, ignored the less extreme repeat


# ---------------------------------------------------------------------- double / triple tops & bottoms
def test_double_top_breaks_below_the_valley():
    prices = (list(np.linspace(100, 120, 6)) + list(np.linspace(120, 110, 5))[1:] +
             list(np.linspace(110, 120.3, 5))[1:] + list(np.linspace(120.3, 105, 8))[1:])
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    sig = ch.double_top_bottom(piv, c, atr, c.index, tol_atr=1.0)
    assert sig.iloc[18] == ch.BEARISH and (sig != 0).sum() == 1


def test_double_bottom_breaks_above_the_peak():
    prices = (list(np.linspace(120, 100, 6)) + list(np.linspace(100, 110, 5))[1:] +
             list(np.linspace(110, 99.7, 5))[1:] + list(np.linspace(99.7, 115, 8))[1:])
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    sig = ch.double_top_bottom(piv, c, atr, c.index, tol_atr=1.0)
    assert sig.iloc[18] == ch.BULLISH


def test_double_top_requires_the_second_peak_to_match_the_first():
    """A second peak far above the first isn't a double top - it's just a new high."""
    prices = (list(np.linspace(100, 120, 6)) + list(np.linspace(120, 110, 5))[1:] +
             list(np.linspace(110, 140, 5))[1:] + list(np.linspace(140, 105, 8))[1:])
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    sig = ch.double_top_bottom(piv, c, atr, c.index, tol_atr=1.0)
    assert (sig == ch.BEARISH).sum() == 0


def test_triple_top_breaks_below_the_lower_valley():
    prices = (list(np.linspace(100, 120, 5)) + list(np.linspace(120, 110, 4))[1:] +
             list(np.linspace(110, 120.2, 4))[1:] + list(np.linspace(120.2, 109.8, 4))[1:] +
             list(np.linspace(109.8, 120.1, 4))[1:] + list(np.linspace(120.1, 102, 6))[1:])
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    sig = ch.triple_top_bottom(piv, c, atr, c.index, tol_atr=1.0)
    assert sig.iloc[20] == ch.BEARISH


# ---------------------------------------------------------------------- head & shoulders
def test_head_and_shoulders_breaks_the_neckline():
    prices = (list(np.linspace(100, 110, 4)) + list(np.linspace(110, 103, 4))[1:] +
             list(np.linspace(103, 120, 4))[1:] + list(np.linspace(120, 103.5, 4))[1:] +
             list(np.linspace(103.5, 110.2, 4))[1:] + list(np.linspace(110.2, 95, 6))[1:])
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    sig = ch.head_shoulders(piv, c, atr, c.index, shoulder_tol_atr=1.0, min_head_atr=0.5)
    assert sig.iloc[19] == ch.BEARISH


def test_no_head_and_shoulders_when_head_is_not_taller():
    """Three roughly-equal peaks is a triple top, not a head & shoulders - the head must be higher."""
    prices = (list(np.linspace(100, 110, 4)) + list(np.linspace(110, 103, 4))[1:] +
             list(np.linspace(103, 110.3, 4))[1:] + list(np.linspace(110.3, 103.5, 4))[1:] +
             list(np.linspace(103.5, 110.1, 4))[1:] + list(np.linspace(110.1, 95, 6))[1:])
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    sig = ch.head_shoulders(piv, c, atr, c.index, shoulder_tol_atr=1.0, min_head_atr=0.5)
    assert (sig == ch.BEARISH).sum() == 0


# ---------------------------------------------------------------------- rectangle
def test_rectangle_breaks_out_upward():
    prices = (list(np.linspace(100, 120, 4)) + list(np.linspace(120, 110, 4))[1:] +
             list(np.linspace(110, 120.1, 4))[1:] + list(np.linspace(120.1, 109.9, 4))[1:] +
             list(np.linspace(109.9, 128, 6))[1:])
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    sig = ch.rectangle(piv, c, atr, c.index, tol_atr=0.5, min_touches_each_side=2)
    assert sig.iloc[16] == ch.BULLISH


# ---------------------------------------------------------------------- triangles / wedges / channels
def _triangle_case(prices, **kw):
    o, h, l, c, atr = build(prices)
    piv = pivots_of(h, l)
    return ch.triangles_wedges_channels(piv, c, atr, c.index, **kw)


def test_ascending_triangle_flat_top_rising_bottom():
    prices = (list(np.linspace(100, 120, 4)) + list(np.linspace(120, 100, 4))[1:] +
             list(np.linspace(100, 120.1, 4))[1:] + list(np.linspace(120.1, 105, 4))[1:] +
             list(np.linspace(105, 119.9, 4))[1:] + list(np.linspace(119.9, 110, 4))[1:] +
             list(np.linspace(110, 130, 6))[1:])
    df = _triangle_case(prices, n_pivots=4, flat_slope_atr=0.15)
    hits = df[df.signal != 0]
    assert not hits.empty and (hits["pattern"] == "ascending").all() and (hits["signal"] == ch.BULLISH).all()


def test_descending_triangle_flat_bottom_falling_top():
    prices = (list(np.linspace(80, 120, 4)) + list(np.linspace(120, 100, 4))[1:] +
             list(np.linspace(100, 115, 4))[1:] + list(np.linspace(115, 100.1, 4))[1:] +
             list(np.linspace(100.1, 110, 4))[1:] + list(np.linspace(110, 99.9, 4))[1:] +
             list(np.linspace(99.9, 85, 6))[1:])
    df = _triangle_case(prices, n_pivots=4, flat_slope_atr=0.15)
    hits = df[df.signal != 0]
    assert not hits.empty and (hits["pattern"] == "descending").all() and (hits["signal"] == ch.BEARISH).all()


def test_symmetrical_triangle_converging_both_sides():
    prices = (list(np.linspace(95, 120, 4)) + list(np.linspace(120, 95, 4))[1:] +
             list(np.linspace(95, 115, 4))[1:] + list(np.linspace(115, 100, 4))[1:] +
             list(np.linspace(100, 110, 4))[1:] + list(np.linspace(110, 105, 4))[1:] +
             list(np.linspace(105, 130, 6))[1:])
    df = _triangle_case(prices, n_pivots=4, flat_slope_atr=0.15)
    hits = df[df.signal != 0]
    assert not hits.empty and (hits["pattern"] == "symmetrical").all()


def test_rising_wedge_is_bearish():
    prices = (list(np.linspace(90, 120, 4)) + list(np.linspace(120, 100, 4))[1:] +
             list(np.linspace(100, 124, 4))[1:] + list(np.linspace(124, 108, 4))[1:] +
             list(np.linspace(108, 127, 4))[1:] + list(np.linspace(127, 115, 4))[1:] +
             list(np.linspace(115, 95, 6))[1:])
    df = _triangle_case(prices, n_pivots=4, flat_slope_atr=0.1)
    hits = df[df.signal != 0]
    assert not hits.empty and (hits["pattern"] == "rising_wedge").all() and (hits["signal"] == ch.BEARISH).all()


def test_falling_wedge_is_bullish():
    prices = (list(np.linspace(130, 100, 4)) + list(np.linspace(100, 120, 4))[1:] +
             list(np.linspace(120, 96, 4))[1:] + list(np.linspace(96, 112, 4))[1:] +
             list(np.linspace(112, 93, 4))[1:] + list(np.linspace(93, 105, 4))[1:] +
             list(np.linspace(105, 125, 6))[1:])
    df = _triangle_case(prices, n_pivots=4, flat_slope_atr=0.1)
    hits = df[df.signal != 0]
    assert not hits.empty and (hits["pattern"] == "falling_wedge").all() and (hits["signal"] == ch.BULLISH).all()


def test_channel_breakout():
    prices = (list(np.linspace(100, 120, 4)) + list(np.linspace(120, 110, 4))[1:] +
             list(np.linspace(110, 130, 4))[1:] + list(np.linspace(130, 120, 4))[1:] +
             list(np.linspace(120, 140, 4))[1:] + list(np.linspace(140, 130, 4))[1:] +
             list(np.linspace(130, 160, 6))[1:])
    df = _triangle_case(prices, n_pivots=4, flat_slope_atr=0.1)
    hits = df[df.signal != 0]
    assert not hits.empty and (hits["pattern"] == "channel").all() and (hits["signal"] == ch.BULLISH).all()


# ---------------------------------------------------------------------- flags / pennants
def test_bull_flag_after_a_sharp_pole():
    close = [100, 103, 106, 109, 112, 115, 113.5, 112.8, 113.2, 112.5, 113.0, 112.7, 113.3, 112.9, 116, 119, 122]
    open_ = [100, 100, 103, 106, 109, 112, 113.7, 113.5, 112.8, 113.2, 112.5, 113.0, 112.7, 113.3, 112.9, 116, 119]
    high = [max(o, c) + 0.1 for o, c in zip(open_, close)]
    low = [min(o, c) - 0.1 for o, c in zip(open_, close)]
    c, o, h, l = pd.Series(close), pd.Series(open_), pd.Series(high), pd.Series(low)
    atr = pd.Series(1.0, index=c.index)
    sig = ch.flag_pennant(o, h, l, c, atr, pole_bars=5, pole_atr_min=3.0, flag_bars=8, flag_max_range_atr=2.5,
                         max_breakout_bars=10)
    assert sig.iloc[14] == ch.BULLISH


def test_no_flag_when_consolidation_is_too_wide():
    close = [100, 103, 106, 109, 112, 115] + [108, 118, 105, 116, 107, 117, 106, 119] + [122, 125, 128]
    o = pd.Series(close, dtype=float).shift(1).fillna(close[0])
    c = pd.Series(close, dtype=float)
    h = pd.concat([o, c], axis=1).max(axis=1) + 0.1
    l = pd.concat([o, c], axis=1).min(axis=1) - 0.1
    atr = pd.Series(1.0, index=c.index)
    sig = ch.flag_pennant(o, h, l, c, atr, pole_bars=5, pole_atr_min=3.0, flag_bars=8, flag_max_range_atr=2.5)
    assert (sig != 0).sum() == 0


# ---------------------------------------------------------------------- cup & handle
def test_cup_and_handle_breaks_the_rim():
    t = np.linspace(-1, 1, 31)
    cup_close = 100 - 20 * (1 - t ** 2)
    handle_close = list(np.linspace(cup_close[-1], cup_close[-1] - 5, 6)) + \
                   list(np.linspace(cup_close[-1] - 5, cup_close[-1] - 2, 5))[1:]
    breakout_close = list(np.linspace(handle_close[-1], 115, 6))[1:]
    close = pd.Series(list(cup_close) + handle_close + breakout_close)
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.concat([open_, close], axis=1).max(axis=1) + 0.1
    low = pd.concat([open_, close], axis=1).min(axis=1) - 0.1
    atr = pd.Series(1.0, index=close.index)
    sig = ch.cup_handle(close, high, low, atr, cup_min_bars=20, cup_max_bars=40, rim_tol_atr=2.0,
                        min_depth_atr=5.0, handle_max_bars=15, handle_max_retrace=0.6, max_breakout_bars=15)
    hits = sig[sig != 0]
    assert not hits.empty and hits.index.min() in range(39, 43) and (hits == ch.BULLISH).all()


def test_no_cup_and_handle_on_a_v_shaped_spike():
    """A sharp V (not rounded) shouldn't qualify - the bottom must sit roughly in the middle of the cup."""
    close = pd.Series(list(np.linspace(100, 80, 5)) + list(np.linspace(80, 100, 25))[1:] +
                      list(np.linspace(100, 98, 6))[1:] + list(np.linspace(98, 115, 6))[1:])
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.concat([open_, close], axis=1).max(axis=1) + 0.1
    low = pd.concat([open_, close], axis=1).min(axis=1) - 0.1
    atr = pd.Series(1.0, index=close.index)
    sig = ch.cup_handle(close, high, low, atr, cup_min_bars=20, cup_max_bars=40, rim_tol_atr=2.0,
                        min_depth_atr=5.0, handle_max_bars=15, handle_max_retrace=0.6)
    assert (sig != 0).sum() == 0
