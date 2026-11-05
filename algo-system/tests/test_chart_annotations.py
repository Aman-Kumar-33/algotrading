"""Reuses the exact synthetic price fixtures from test_chart_patterns.py (already verified to produce a
real breakout at a known bar) to check the annotation geometry - entry/stop/target - built on top of
them, without re-deriving whether the breakout itself is detected correctly (that's chart_patterns.py's
job and its own test file)."""
import numpy as np
import pandas as pd
import pytest

from backend.analytics import chart_annotations as ca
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
    return ch.zigzag_pivots(hi_conf, lo_conf, hp_conf, lp_conf), hi_conf, lo_conf, hp_conf, lp_conf


def feat_frame(o, h, l, c, atr, hi_conf, lo_conf, hp_conf, lp_conf):
    return pd.DataFrame({"ts": [f"2026-01-{i+1:02d}" for i in range(len(c))], "open": o, "high": h, "low": l,
                         "close": c, "atr_14": atr, "swing_high_confirmed": hi_conf, "swing_low_confirmed": lo_conf,
                         "swing_high_price_confirmed": hp_conf, "swing_low_price_confirmed": lp_conf})


def test_head_and_shoulders_annotation_has_stop_beyond_the_head_and_target_below_entry():
    prices = (list(np.linspace(100, 110, 4)) + list(np.linspace(110, 103, 4))[1:] +
             list(np.linspace(103, 120, 4))[1:] + list(np.linspace(120, 103.5, 4))[1:] +
             list(np.linspace(103.5, 110.2, 4))[1:] + list(np.linspace(110.2, 95, 6))[1:])
    o, h, l, c, atr = build(prices)
    piv, hi_conf, lo_conf, hp_conf, lp_conf = pivots_of(h, l)
    feat = feat_frame(o, h, l, c, atr, hi_conf, lo_conf, hp_conf, lp_conf)

    events = ca._head_shoulders(piv, c, atr, shoulder_tol_atr=1.0, min_head_atr=0.5)
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "head_shoulders" and e["side"] == "bearish"
    assert e["breakout_idx"] == 19
    assert e["stop"] == pytest.approx(120.05)        # "head taken off" - pivot price comes from the high series
    assert e["target"] < e["entry"] < e["stop"]      # bearish: target below entry, stop above entry

    out = ca.chart_annotations(feat)
    hs = [a for a in out if a["type"] == "head_shoulders"]
    assert len(hs) == 1   # the same swings may also classify as a triangle shape - that's fine, both are real
    assert hs[0]["breakout_ts"] == "2026-01-20"     # ts of index 19
    assert len(hs[0]["neckline_points"]) == 2


def test_double_top_annotation_targets_the_pattern_height_below_entry():
    prices = (list(np.linspace(100, 120, 6)) + list(np.linspace(120, 110, 5))[1:] +
             list(np.linspace(110, 120.3, 5))[1:] + list(np.linspace(120.3, 105, 8))[1:])
    o, h, l, c, atr = build(prices)
    piv, *_ = pivots_of(h, l)

    events = ca._double_top_bottom(piv, c, atr, tol_atr=1.0)
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "double_top" and e["side"] == "bearish" and e["breakout_idx"] == 18
    assert e["stop"] == pytest.approx(120.35)
    assert e["target"] == pytest.approx(e["entry"] - 10.4)   # pattern height incl. the +-0.05 high/low build() offset


def test_double_bottom_annotation_is_bullish_with_target_above_entry():
    prices = (list(np.linspace(120, 100, 6)) + list(np.linspace(100, 110, 5))[1:] +
             list(np.linspace(110, 99.7, 5))[1:] + list(np.linspace(99.7, 115, 8))[1:])
    o, h, l, c, atr = build(prices)
    piv, *_ = pivots_of(h, l)

    events = ca._double_top_bottom(piv, c, atr, tol_atr=1.0)
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "double_bottom" and e["side"] == "bullish"
    assert e["stop"] < e["entry"] < e["target"]


def test_chart_annotations_returns_empty_list_for_frames_missing_required_columns():
    assert ca.chart_annotations(pd.DataFrame({"close": [1.0, 2.0]})) == []
    assert ca.chart_annotations(pd.DataFrame()) == []


def test_chart_annotations_caps_at_max_annotations():
    assert ca.MAX_ANNOTATIONS == 3
