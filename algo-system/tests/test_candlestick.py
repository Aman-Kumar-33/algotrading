"""Candlestick pattern tests.

Each pattern gets a hand-built, minimal OHLC scenario matching its textbook definition, verified by hand
(not just by running the code and copying its output). `test_talib_cross_check` is the "TA-Lib as
cross-check" the plan calls for: on real historical data, wherever TA-Lib fires strongly, our detector
should broadly agree on direction (not bar-for-bar - ours uses ATR-normalized, tunable thresholds,
TA-Lib's are fixed, so exact numeric agreement isn't expected or desired).
"""
import numpy as np
import pandas as pd
import pytest
import talib

from backend.features.patterns import candlestick as cdl


def geo(o, h, l, c, atr, trend=None):
    o, h, l, c = (pd.Series(x, dtype=float) for x in (o, h, l, c))
    g = cdl.compute_geometry(o, h, l, c, atr=pd.Series(atr, dtype=float))
    if trend is not None:
        g = cdl.Geometry(g.open, g.high, g.low, g.close, g.body, g.top, g.bot, g.upper, g.lower,
                         g.range_, g.is_bull, g.is_bear, g.atr, pd.Series(trend))
    return g


# ---------------------------------------------------------------------- single-candle
def test_hammer_only_after_downtrend():
    o, h, l, c = [100, 99], [100.2, 99.3], [99, 95], [99.8, 98.8]
    assert cdl.hammer(geo(o, h, l, c, [2, 2], trend=[0, -1])).tolist() == [0, 100]
    assert cdl.hammer(geo(o, h, l, c, [2, 2], trend=[0, 1])).tolist() == [0, 0]     # same shape, uptrend -> not a hammer


def test_hanging_man_only_after_uptrend():
    o, h, l, c = [100, 99], [100.2, 99.3], [99, 95], [99.8, 98.8]
    assert cdl.hanging_man(geo(o, h, l, c, [2, 2], trend=[0, 1])).tolist() == [0, -100]
    assert cdl.hanging_man(geo(o, h, l, c, [2, 2], trend=[0, -1])).tolist() == [0, 0]


def test_inverted_hammer_and_shooting_star_share_shape_opposite_context():
    o, h, l, c = [100, 99], [100.2, 103], [99, 98.8], [99.8, 99.3]
    assert cdl.inverted_hammer(geo(o, h, l, c, [2, 2], trend=[0, -1])).tolist() == [0, 100]
    assert cdl.shooting_star(geo(o, h, l, c, [2, 2], trend=[0, 1])).tolist() == [0, -100]


def test_doji_variants():
    assert cdl.doji_dragonfly(geo([100], [100.1], [95], [100.05], [2])).tolist() == [100]
    assert cdl.doji_gravestone(geo([100], [105], [99.95], [100.05], [2])).tolist() == [-100]
    assert cdl.doji_long_legged(geo([100], [105], [95], [100.05], [2])).tolist() == [True]


def test_marubozu_bull_and_bear():
    assert cdl.marubozu(geo([100], [110.1], [99.9], [110], [2])).tolist() == [100]
    assert cdl.marubozu(geo([110], [110.1], [99.9], [100], [2])).tolist() == [-100]


def test_spinning_top():
    g = geo([100], [102.5], [97.5], [100.3], [2])
    assert bool(cdl.spinning_top(g).iloc[0])


def test_belt_hold_bull_and_bear():
    assert cdl.belt_hold(geo([100.05], [110], [100], [109.5], [2])).tolist() == [100]
    assert cdl.belt_hold(geo([109.95], [110], [100], [100.5], [2])).tolist() == [-100]


def test_neutral_candle_triggers_nothing():
    """A plain, unremarkable candle shouldn't fire any single-candle pattern."""
    g = geo([100], [102], [98.5], [101], [2], trend=[1])
    for name in ("hammer", "hanging_man", "inverted_hammer", "shooting_star", "marubozu", "belt_hold"):
        assert getattr(cdl, name)(g).iloc[0] == 0
    assert not cdl.doji_dragonfly(g).iloc[0] and not bool(cdl.spinning_top(g).iloc[0])


# ---------------------------------------------------------------------- two-candle
def test_engulfing_bull_and_bear():
    g = geo([100, 96.5], [100.2, 101.2], [96.8, 96.3], [97, 101], [2, 2])
    assert cdl.engulfing(g).tolist() == [0, 100]
    g = geo([97, 101], [97.2, 101.2], [96.3, 100.8], [100.5, 96.5], [2, 2])
    assert cdl.engulfing(g).tolist() == [0, -100]


def test_harami_and_harami_cross():
    g = geo([100, 92], [100.2, 94.2], [89.8, 91.8], [90, 94], [3, 3])
    assert cdl.harami(g).tolist() == [0, 100]
    g = geo([100, 92], [100.2, 95], [89.8, 88.5], [90, 92.05], [3, 3])
    assert cdl.harami_cross(g).tolist() == [0, 100]


def test_piercing_line_and_dark_cloud_cover():
    g = geo([100, 95.3], [100.2, 99], [95.5, 95.1], [96, 98.5], [3, 3])
    assert cdl.piercing_line(g).tolist() == [0, 100]
    g = geo([96, 101], [100.2, 101.3], [95.8, 97], [100, 97.5], [3, 3])
    assert cdl.dark_cloud_cover(g).tolist() == [0, -100]


def test_tweezer_top_and_bottom():
    g = geo([100, 105], [110, 110.05], [99, 104], [105, 104], [2, 2], trend=[0, 1])
    assert cdl.tweezer(g).tolist() == [0, -100]
    g = geo([105, 100], [106, 101], [95, 95.02], [100, 101], [2, 2], trend=[0, -1])
    assert cdl.tweezer(g).tolist() == [0, 100]


def test_kicker_bull():
    g = geo([100, 101], [100.2, 105], [96.8, 100.9], [97, 104], [2, 2])
    assert cdl.kicker(g).tolist() == [0, 100]


def test_on_neck_and_in_neck_are_bearish_continuation():
    g = geo([100, 96.7], [100.2, 96.95], [96.8, 96.6], [97, 96.85], [2, 2], trend=[0, -1])
    assert cdl.on_neck(g).tolist() == [0, -100]
    g = geo([100, 96.6], [100.2, 97.2], [96.8, 96.5], [97, 96.95], [2, 2], trend=[0, -1])
    assert cdl.in_neck(g).tolist() == [0, -100]


def test_matching_low_is_bullish_in_downtrend():
    g = geo([100, 99], [100.2, 99.2], [96.8, 96.7], [97, 97.02], [2, 2], trend=[0, -1])
    assert cdl.matching_low(g).tolist() == [0, 100]


# ---------------------------------------------------------------------- three(+)-candle
def test_morning_and_evening_star():
    g = geo([100, 89, 91], [100.2, 89.8, 98], [89.8, 88.5, 90.8], [90, 89.3, 97], [3, 3, 3])
    assert cdl.morning_evening_star(g).tolist() == [0, 0, 100]
    g = geo([90, 101, 99], [100.2, 101.5, 99.2], [89.8, 100.2, 91], [100, 100.7, 93], [3, 3, 3])
    assert cdl.morning_evening_star(g).tolist() == [0, 0, -100]


def test_three_white_soldiers_and_black_crows():
    o = [100, 101, 102.5]; c = [102, 103.5, 105]
    h = [102.1, 103.6, 105.1]; l = [99.9, 100.9, 102.4]
    assert cdl.three_soldiers_crows(geo(o, h, l, c, [2, 2, 2])).tolist() == [0, 0, 100]
    o = [105, 104, 102.6]; c = [103, 102.5, 100]
    h = [105.1, 104.1, 102.7]; l = [102.9, 102.4, 99.9]
    assert cdl.three_soldiers_crows(geo(o, h, l, c, [2, 2, 2])).tolist() == [0, 0, -100]


def test_three_inside_up():
    o = [100, 92, 93]; c = [90, 94, 101]
    h = [100.2, 94.2, 101.2]; l = [89.8, 91.8, 92.8]
    assert cdl.three_inside(geo(o, h, l, c, [3, 3, 3])).tolist() == [0, 0, 100]


def test_three_outside_up():
    o = [100, 96.5, 101.5]; c = [97, 101, 103]
    h = [100.2, 101.2, 103.2]; l = [96.8, 96.3, 101.3]
    assert cdl.three_outside(geo(o, h, l, c, [2, 2, 2])).tolist() == [0, 0, 100]


def test_abandoned_baby_bullish():
    o = [100, 87, 90]; c = [90, 86.7, 96]
    h = [100.2, 87.3, 96.2]; l = [89.8, 86.4, 89.9]
    assert cdl.abandoned_baby(geo(o, h, l, c, [3, 3, 3])).tolist() == [0, 0, 100]


def test_rising_and_falling_three_methods():
    o = [100, 108.5, 107.8, 107.0, 106.5]; c = [110, 107.8, 107.0, 106.3, 112]
    h = [110.2, 108.6, 107.9, 107.1, 112.2]; l = [99.8, 107.7, 106.9, 106.2, 106.3]
    assert cdl.rising_falling_three_methods(geo(o, h, l, c, [2] * 5)).tolist() == [0, 0, 0, 0, 100]
    o = [110, 101.5, 102.2, 103.0, 103.5]; c = [100, 102.2, 103.0, 103.7, 98]
    h = [110.2, 102.3, 103.1, 103.8, 103.6]; l = [99.8, 101.4, 102.1, 102.9, 97.8]
    assert cdl.rising_falling_three_methods(geo(o, h, l, c, [2] * 5)).tolist() == [0, 0, 0, 0, -100]


def test_tri_star_bullish():
    o = [100, 95, 100]; c = [100.05, 95.05, 100.05]
    h = [100.1, 95.1, 100.1]; l = [99.9, 94.9, 99.9]
    assert cdl.tri_star(geo(o, h, l, c, [1, 1, 1])).tolist() == [0, 0, 100]


# ---------------------------------------------------------------------- integration
def test_detect_all_runs_every_pattern_without_error(settings):
    from tests.conftest import make_raw_daily
    days = pd.bdate_range(end="2026-09-25", periods=300).date
    raw = make_raw_daily(list(days), seed=42)
    out = cdl.detect_all(raw["open"], raw["high"], raw["low"], raw["close"])
    assert set(out.columns) == set(cdl.PATTERNS)
    assert len(out) == len(raw)
    assert not out.isna().all().any()   # every column produced at least some non-NaN output


def test_no_lookahead_in_detect_all():
    from tests.conftest import make_raw_daily
    days = pd.bdate_range(end="2026-09-25", periods=200).date
    raw = make_raw_daily(list(days), seed=3)
    full = cdl.detect_all(raw["open"], raw["high"], raw["low"], raw["close"])
    truncated = cdl.detect_all(raw["open"].iloc[:150], raw["high"].iloc[:150], raw["low"].iloc[:150],
                               raw["close"].iloc[:150])
    for col in full.columns:
        a, b = full[col].iloc[149], truncated[col].iloc[149]
        assert (a == b) or (pd.isna(a) and pd.isna(b)), col


# ---------------------------------------------------------------------- TA-Lib cross-check (real data)
TALIB_MAP = {
    "hammer": ("CDLHAMMER", 1), "hanging_man": ("CDLHANGINGMAN", -1),
    "inverted_hammer": ("CDLINVERTEDHAMMER", 1), "shooting_star": ("CDLSHOOTINGSTAR", -1),
    "marubozu": ("CDLMARUBOZU", 0), "belt_hold": ("CDLBELTHOLD", 0),
    "engulfing": ("CDLENGULFING", 0), "harami": ("CDLHARAMI", 0),
    "piercing_line": ("CDLPIERCING", 1), "dark_cloud_cover": ("CDLDARKCLOUDCOVER", -1),
    "on_neck": ("CDLONNECK", -1), "matching_low": ("CDLMATCHINGLOW", 1),
    "three_soldiers_crows": ("CDL3WHITESOLDIERS", 1),   # also compared against CDL3BLACKCROWS below
    "three_inside": ("CDL3INSIDE", 0), "three_outside": ("CDL3OUTSIDE", 0),
    "rising_falling_three_methods": ("CDLRISEFALL3METHODS", 0), "tri_star": ("CDLTRISTAR", 0),
}


def test_talib_cross_check_on_real_data():
    """For patterns with a direct TA-Lib equivalent, check directional agreement on real data: when
    TA-Lib fires, our detector should agree far more often than it disagrees (not a bar-for-bar match -
    see module docstring). This is run over several real NSE stocks for a robust sample size."""
    stems = ["RELIANCE", "TCS", "INFY"]
    frames = []
    for stem in stems:
        df = pd.read_parquet(f"../backtest_data/clean/1d/{stem}.parquet").tail(2000).reset_index(drop=True)
        if len(df) > 100:
            frames.append(df)
    if not frames:
        pytest.skip("no real historical data available - run scripts/download_history.py + clean_data.py first")

    agree_total, oppose_total, fired_total = 0, 0, 0
    for df in frames:
        o, h, l, c = df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        ours = cdl.detect_all(df["open"], df["high"], df["low"], df["close"])
        for name, (ta_name, _) in TALIB_MAP.items():
            ta = getattr(talib, ta_name)(o, h, l, c)
            ta_sign = np.sign(ta)
            fired = ta_sign != 0
            if name == "three_soldiers_crows":
                crows = np.sign(talib.CDL3BLACKCROWS(o, h, l, c))
                ta_sign = np.where(fired, ta_sign, np.where(crows != 0, crows, 0))
                fired = ta_sign != 0
            mine_sign = np.sign(ours[name].to_numpy())
            both_fired = fired & (mine_sign != 0)
            fired_total += both_fired.sum()
            agree_total += (both_fired & (mine_sign == ta_sign)).sum()
            oppose_total += (both_fired & (mine_sign == -ta_sign)).sum()

    assert fired_total >= 20, f"too few overlapping detections to judge agreement ({fired_total})"
    assert oppose_total <= agree_total, f"disagreed more than agreed: agree={agree_total} oppose={oppose_total}"
    assert oppose_total / fired_total < 0.15, "our detectors disagree on direction with TA-Lib too often"
