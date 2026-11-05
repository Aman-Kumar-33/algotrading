import pytest

from backend.risk.position_sizing import risk_based_qty


def test_basic_sizing_matches_hand_calculation():
    # 1% of 100000 = 1000 rupees of risk; stop is 5 rupees away -> 200 shares
    assert risk_based_qty(100_000, 0.01, entry=100.0, stop_loss=95.0) == 200


def test_rounds_down_to_whole_lots():
    # 200 shares at lot_size=30 -> floor(200/30)*30 = 180
    assert risk_based_qty(100_000, 0.01, entry=100.0, stop_loss=95.0, lot_size=30) == 180


def test_works_for_a_short_where_stop_is_above_entry():
    assert risk_based_qty(100_000, 0.01, entry=100.0, stop_loss=105.0) == 200


def test_zero_risk_distance_returns_zero_not_a_crash():
    assert risk_based_qty(100_000, 0.01, entry=100.0, stop_loss=100.0) == 0


@pytest.mark.parametrize("capital", [0, -50_000])
def test_non_positive_capital_returns_zero(capital):
    assert risk_based_qty(capital, 0.01, entry=100.0, stop_loss=95.0) == 0


def test_non_positive_lot_size_returns_zero():
    assert risk_based_qty(100_000, 0.01, entry=100.0, stop_loss=95.0, lot_size=0) == 0
