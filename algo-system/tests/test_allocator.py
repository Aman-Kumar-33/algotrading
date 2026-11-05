import pytest

from backend.core.models import Horizon, Side, Signal
from backend.ensemble.allocator import Allocator
from backend.ensemble.performance_tracker import PerformanceTracker


def _sig(strategy_id, side=Side.BUY, regime="trending_up"):
    return Signal(symbol="RELIANCE", side=side, horizon=Horizon.INTRADAY, stop_loss=95.0,
                 strategy_id=strategy_id, strategy_version="v1", entry=100.0, regime=regime)


def _tracker_with(**r_history):
    """PerformanceTracker that already has the given net-R history per strategy (regime trending_up)."""
    t = PerformanceTracker(min_trades_for_weighting=1, full_weight_r=0.25)
    for sid, rs in r_history.items():
        for r in rs:
            t.record(sid, "trending_up", r)
    return t


def test_empty_input_returns_empty():
    assert Allocator().decide([]) == []


def test_single_untested_signal_passes_through_at_probation_weight():
    tracker = PerformanceTracker(neutral_weight=0.25)
    out = Allocator(tracker=tracker).decide([_sig("orb")])
    assert len(out) == 1 and out[0].signal.strategy_id == "orb"
    assert out[0].weight == 0.25


def test_muted_strategy_is_dropped_and_the_reason_recorded():
    tracker = PerformanceTracker(min_trades_for_weighting=1, full_weight_r=0.25, floor=0.0)
    tracker.record("candlestick_at_level", "trending_up", -1.0)
    tracker.record("candlestick_at_level", "trending_up", -1.0)
    tracker.record("candlestick_at_level", "trending_up", -1.0)
    allocator = Allocator(tracker=tracker, min_weight=0.05)
    assert allocator.decide([_sig("candlestick_at_level")]) == []
    assert allocator.last_drop_reason == "muted"


def test_default_floor_gives_a_muted_strategy_a_small_live_chance_instead_of_zero():
    allocator = Allocator(tracker=_tracker_with(candlestick_at_level=[-1.0, -1.0, -1.0]), min_weight=0.05)
    out = allocator.decide([_sig("candlestick_at_level")])
    assert len(out) == 1 and out[0].weight == pytest.approx(0.1)


def test_agreeing_signals_merge_into_one_with_combined_weight():
    out = Allocator(tracker=PerformanceTracker(neutral_weight=0.25)).decide([_sig("orb"), _sig("supertrend_adx")])
    assert len(out) == 1
    assert out[0].weight == pytest.approx(0.5)   # two probation-weight strategies agreeing -> 0.25 + 0.25


def test_dominant_side_wins_a_conflict():
    tracker = _tracker_with(strong_buy=[0.5, 0.5], weak_sell=[0.05, 0.05])   # weights 1.0 vs 0.2
    out = Allocator(tracker=tracker, dominance_ratio=1.5).decide([
        _sig("strong_buy", side=Side.BUY), _sig("weak_sell", side=Side.SELL)])
    assert len(out) == 1 and out[0].signal.side == Side.BUY


def test_near_tied_conflict_stands_aside_with_conflict_reason():
    allocator = Allocator(tracker=PerformanceTracker(), dominance_ratio=1.5)   # both probation weight
    assert allocator.decide([_sig("buy_strat", side=Side.BUY), _sig("sell_strat", side=Side.SELL)]) == []
    assert allocator.last_drop_reason == "conflict"


def test_a_proven_losing_side_is_floored_out_before_conflict_resolution():
    tracker = _tracker_with(buy_strat=[0.5, 0.5, 0.5], sell_strat=[-1.0, -1.0, 0.5])
    out = Allocator(tracker=tracker).decide([_sig("buy_strat", side=Side.BUY), _sig("sell_strat", side=Side.SELL)])
    assert len(out) == 1 and out[0].signal.strategy_id == "buy_strat"


def test_last_drop_reason_resets_on_a_successful_decision():
    allocator = Allocator(tracker=PerformanceTracker())
    allocator.decide([_sig("a", side=Side.BUY), _sig("b", side=Side.SELL)])
    assert allocator.last_drop_reason == "conflict"
    allocator.decide([_sig("a")])
    assert allocator.last_drop_reason is None
