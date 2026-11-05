import pytest

from backend.ensemble.performance_tracker import PerformanceTracker


def test_probation_weight_with_no_history():
    assert PerformanceTracker(neutral_weight=0.25).weight("orb", "trending_up") == 0.25


def test_probation_weight_below_the_min_trades_floor():
    pt = PerformanceTracker(min_trades_for_weighting=10)
    for _ in range(5):
        pt.record("orb", "trending_up", -1.0)   # losing, but not enough samples to act on yet
    assert pt.weight("orb", "trending_up") == pt.neutral_weight


def test_weight_scales_with_mean_net_r():
    pt = PerformanceTracker(min_trades_for_weighting=4, full_weight_r=0.25)
    for r in [0.5, -0.3, 0.2, 0.0]:   # mean 0.1R
        pt.record("s", "trending_up", r)
    assert pt.weight("s", "trending_up") == pytest.approx(0.1 / 0.25)


def test_weight_saturates_at_one():
    pt = PerformanceTracker(min_trades_for_weighting=3, full_weight_r=0.25)
    for r in [2.0, 1.5, 3.0]:
        pt.record("s", "ranging", r)
    assert pt.weight("s", "ranging") == 1.0


def test_risk_adjusted_not_win_rate():
    """A low-win-rate strategy with big winners must outweigh a high-win-rate one that barely nets
    anything - exactly the case a win-rate weight got backwards."""
    pt = PerformanceTracker(min_trades_for_weighting=10, full_weight_r=0.5)
    for r in [3.0, 3.0, 3.0] + [-1.0] * 7:          # 30% wins, mean +0.2R
        pt.record("big_winners", "ranging", r)
    for r in [0.1] * 6 + [-0.12] * 4:               # 60% wins, mean +0.012R
        pt.record("small_winners", "ranging", r)
    assert pt.weight("big_winners", "ranging") > pt.weight("small_winners", "ranging")


def test_proven_winner_outweighs_an_untested_strategy():
    pt = PerformanceTracker(min_trades_for_weighting=3, neutral_weight=0.25, full_weight_r=0.25)
    for r in [0.4, 0.3, 0.5]:
        pt.record("proven", "ranging", r)
    assert pt.weight("proven", "ranging") > pt.weight("untested", "ranging")


def test_non_positive_expectancy_is_floored():
    pt = PerformanceTracker(min_trades_for_weighting=5, floor=0.0)
    for r in [1.0, -1.0, -1.0, -1.0, 1.0]:
        pt.record("candlestick_at_level", "ranging", r)
    assert pt.weight("candlestick_at_level", "ranging") == 0.0


def test_custom_floor_is_respected():
    pt = PerformanceTracker(min_trades_for_weighting=3, floor=0.2)
    for r in [-0.5, -0.5, -0.5]:
        pt.record("s", "ranging", r)
    assert pt.weight("s", "ranging") == 0.2


def test_regimes_are_tracked_independently_for_the_same_strategy():
    pt = PerformanceTracker(min_trades_for_weighting=3, floor=0.0)
    for r in [1.0, 1.0, 1.0]:
        pt.record("vwap_reversion", "ranging", r)
    for r in [-1.0, -1.0, -1.0]:
        pt.record("vwap_reversion", "trending_up", r)
    assert pt.weight("vwap_reversion", "ranging") == 1.0
    assert pt.weight("vwap_reversion", "trending_up") == 0.0


def test_thin_regime_falls_back_to_the_strategys_pooled_record():
    pt = PerformanceTracker(min_trades_for_weighting=4, full_weight_r=0.25, floor=0.0)
    for r in [0.5, 0.5, 0.5, 0.5]:
        pt.record("quality_momentum_rank", "ranging", r)
    pt.record("quality_momentum_rank", "high_vol", 0.1)   # only 1 sample in this regime
    # high_vol uses the pooled 5 samples (mean 0.42R -> full weight), not probation
    assert pt.weight("quality_momentum_rank", "high_vol") == 1.0
    # a regime with its own sufficient evidence still uses only that evidence
    for r in [-0.5, -0.5, -0.5, -0.5]:
        pt.record("quality_momentum_rank", "trending_up", r)
    assert pt.weight("quality_momentum_rank", "trending_up") == 0.0


def test_window_drops_old_trades_so_a_strategy_can_recover():
    pt = PerformanceTracker(window=3, min_trades_for_weighting=3)
    pt.record("s", "ranging", -5.0)   # falls out once 3 newer samples arrive
    for r in [0.5, 0.5, 0.5]:
        pt.record("s", "ranging", r)
    assert pt.weight("s", "ranging") == 1.0


def test_save_and_load_round_trip(tmp_path):
    pt = PerformanceTracker(window=20, min_trades_for_weighting=3, neutral_weight=0.3, full_weight_r=0.4)
    for r in [0.4, 0.2, 0.6]:
        pt.record("quality_momentum_rank", "trending_up", r)
    pt.record("orb", None, -1.0)
    path = tmp_path / "tracker.json"
    pt.save(path)
    loaded = PerformanceTracker.load(path)
    assert loaded.weight("quality_momentum_rank", "trending_up") == pt.weight("quality_momentum_rank", "trending_up")
    assert loaded.neutral_weight == 0.3 and loaded.window == 20
    assert list(loaded._history[("orb", "unknown")]) == [-1.0]


def test_stats_reports_count_mean_and_weight():
    pt = PerformanceTracker(min_trades_for_weighting=2, full_weight_r=0.5)
    pt.record("s", "ranging", 0.2)
    pt.record("s", "ranging", 0.4)
    st = pt.stats()["s|ranging"]
    assert st["n"] == 2 and st["mean_r"] == pytest.approx(0.3) and st["weight"] == pytest.approx(0.6)
