import numpy as np
import pandas as pd
import pytest

from backend.features.patterns import context_score as cs


def test_location_score_decays_with_distance_and_picks_best_reference():
    close = pd.Series([100.0, 100.0, 100.0])
    direction = pd.Series([1, 1, -1])
    atr = pd.Series([2.0, 2.0, 2.0])
    support = pd.Series([100.0, 98.0, np.nan])
    resistance = pd.Series([np.nan, np.nan, 100.5])
    loc = cs.location_score(close, direction, atr, nearest_support=support, nearest_resistance=resistance,
                            proximity_atr=1.0)
    assert loc.tolist() == pytest.approx([1.0, 0.0, 0.75])


def test_location_score_zero_with_no_reference_levels():
    close, direction, atr = pd.Series([100.0]), pd.Series([1]), pd.Series([2.0])
    assert cs.location_score(close, direction, atr).iloc[0] == 0.0


def test_trend_score_aligned_fighting_neutral():
    trend = cs.trend_score(pd.Series([-1, 1, 0]), pd.Series([1, 1, 1]))
    assert trend.tolist() == [1.0, 0.0, 0.5]


def test_volume_score_scales_and_caps():
    vol = cs.volume_score(pd.Series([100, 125, 150, 300]), pd.Series([100] * 4), strong_ratio=1.5)
    assert vol.tolist() == pytest.approx([0.0, 0.5, 1.0, 1.0])


def test_higher_tf_score_agree_disagree_neutral():
    htf = cs.higher_tf_score(pd.Series([1, -1, 0]), pd.Series([1, 1, 1]))
    assert htf.tolist() == [1.0, 0.0, 0.5]


def test_regime_score_favorable_unfavorable_unknown():
    reg = cs.regime_score(pd.Series(["trending_up", "trending_down", "unknown"]), pd.Series([1, 1, 1]))
    assert reg.tolist() == [1.0, 0.0, 0.5]


def _ctx(**overrides) -> cs.ContextInputs:
    n = 3
    defaults = dict(
        close=pd.Series([100.0] * n), atr=pd.Series([2.0] * n),
        prior_trend=pd.Series([-1, 1, 0]), volume=pd.Series([150, 100, 100]), avg_volume=pd.Series([100] * n),
        higher_tf_trend=pd.Series([1, -1, 0]), regime=pd.Series(["trending_up", "trending_down", "unknown"]),
        nearest_support=pd.Series([100.0, np.nan, np.nan]), nearest_resistance=pd.Series([np.nan, 100.0, np.nan]),
    )
    defaults.update(overrides)
    return cs.ContextInputs(**defaults)


def test_score_direction_composite_matches_weighted_sum():
    direction = pd.Series([1, -1, 0])
    out = cs.score_direction(direction, _ctx())
    assert out["score"].iloc[0] == pytest.approx(100.0)   # every component maxes out
    assert out["score"].iloc[1] == pytest.approx(80.0)    # every component maxes out except volume (0)
    assert out.iloc[2].isna().all()                       # no pattern that bar -> no score


def test_score_direction_custom_weights_change_result():
    direction = pd.Series([-1])
    ctx = _ctx(close=pd.Series([100.0]), atr=pd.Series([2.0]), prior_trend=pd.Series([1]),
              volume=pd.Series([100]), avg_volume=pd.Series([100]), higher_tf_trend=pd.Series([-1]),
              regime=pd.Series(["trending_down"]), nearest_support=pd.Series([np.nan]),
              nearest_resistance=pd.Series([100.0]))
    default = cs.score_direction(direction, ctx)["score"].iloc[0]
    heavier_volume = cs.score_direction(direction, ctx, weights={"volume": 0.6})["score"].iloc[0]
    assert heavier_volume < default   # volume scored 0 here, so weighting it more pulls the score down


def test_score_patterns_skips_boolean_columns_and_picks_best():
    ctx = _ctx()
    patterns = pd.DataFrame({"hammer": [100, 0, 0], "shooting_star": [0, -100, 0],
                            "spinning_top": [True, False, False]})
    scored = cs.score_patterns(patterns, ctx, min_score=50)
    assert "spinning_top_score" not in scored.columns
    assert scored["best_pattern"].iloc[0] == "hammer" and scored["best_pattern"].iloc[1] == "shooting_star"
    assert pd.isna(scored["best_pattern"].iloc[2])
    assert scored["best_score"].iloc[0] == pytest.approx(100.0)
    assert scored["actionable"].tolist() == [True, True, False]


def test_score_patterns_actionable_threshold():
    ctx = _ctx(volume=pd.Series([100, 100, 100]))   # weaker volume everywhere -> lower composite scores (80, not 100)
    patterns = pd.DataFrame({"hammer": [100, 0, 0], "shooting_star": [0, -100, 0]})
    lenient = cs.score_patterns(patterns, ctx, min_score=75)
    strict = cs.score_patterns(patterns, ctx, min_score=95)
    assert lenient["actionable"].tolist() == [True, True, False]     # both score 80 -> pass a 75 bar
    assert strict["actionable"].tolist() == [False, False, False]   # ...but not a 95 bar


def test_score_patterns_no_directional_columns_returns_empty_scores():
    ctx = _ctx()
    patterns = pd.DataFrame({"spinning_top": [True, False, False]})
    scored = cs.score_patterns(patterns, ctx)
    assert scored["best_pattern"].isna().all()
    assert "actionable" in scored.columns and not scored["actionable"].any()
