import pytest

from backend.core.models import Horizon, Side
from backend.execution import cost_model as cm


def test_brokerage_is_capped_and_floored():
    assert cm._brokerage(1_000_000) == cm.BROKERAGE_CAP      # 0.1% of 10L = 1000, capped at 20
    assert cm._brokerage(100) == cm.BROKERAGE_MIN             # 0.1% of 100 = 0.1, floored at 5
    assert cm._brokerage(0) == 0.0


def test_intraday_round_trip_matches_hand_calculation():
    c = cm.round_trip_cost(100.0, 105.0, 100, Side.BUY, Horizon.INTRADAY)
    buy_turnover, sell_turnover = 100 * 100, 105 * 100
    expected_brokerage = (min(20, max(5, buy_turnover * 0.001)) + min(20, max(5, sell_turnover * 0.001)))
    expected_stt = sell_turnover * 0.00025       # intraday: sell side only
    expected_exch = (buy_turnover + sell_turnover) * 0.000030699
    expected_sebi = (buy_turnover + sell_turnover) * (10 / 1e7)
    expected_gst = (expected_brokerage + expected_exch + expected_sebi) * 0.18
    expected_stamp = buy_turnover * 0.00003      # intraday: buy side only

    assert c.brokerage == pytest.approx(expected_brokerage)
    assert c.stt == pytest.approx(expected_stt)
    assert c.exchange_txn == pytest.approx(expected_exch)
    assert c.sebi_fee == pytest.approx(expected_sebi)
    assert c.gst == pytest.approx(expected_gst)
    assert c.stamp_duty == pytest.approx(expected_stamp)
    assert c.total == pytest.approx(expected_brokerage + expected_stt + expected_exch + expected_sebi +
                                    expected_gst + expected_stamp)


def test_delivery_stt_applies_both_sides_and_is_higher_than_intraday():
    intraday = cm.round_trip_cost(100.0, 105.0, 100, Side.BUY, Horizon.INTRADAY)
    delivery = cm.round_trip_cost(100.0, 105.0, 100, Side.BUY, Horizon.LONG_TERM)
    buy_turnover, sell_turnover = 100 * 100, 105 * 100
    assert delivery.stt == pytest.approx((buy_turnover + sell_turnover) * 0.001)
    assert delivery.stt > intraday.stt
    assert delivery.stamp_duty > intraday.stamp_duty   # delivery stamp duty rate is higher too


def test_short_trade_stt_still_charged_on_the_sell_leg():
    """A short (sell first, buy to cover) still pays intraday STT on its sell leg, regardless of which
    leg happened first."""
    c = cm.round_trip_cost(100.0, 95.0, 100, Side.SELL, Horizon.INTRADAY)
    assert c.stt == pytest.approx(100 * 100 * 0.00025)   # the SELL leg (the entry here) pays STT
    assert c.stamp_duty == pytest.approx(95 * 100 * 0.00003)   # the BUY leg (the exit here) pays stamp duty


def test_leg_cost_gst_excludes_stt_and_stamp_duty():
    leg = cm.leg_cost(100.0, 100, Side.BUY, Horizon.INTRADAY)
    assert leg.gst == pytest.approx((leg.brokerage + leg.exchange_txn + leg.sebi_fee) * 0.18)


def test_dp_charge_applies_once_per_delivery_sell_only():
    delivery_long = cm.round_trip_cost(100.0, 105.0, 100, Side.BUY, Horizon.LONG_TERM)
    assert delivery_long.dp_charge == pytest.approx(20 * 1.18)   # exit leg is the sell
    intraday = cm.round_trip_cost(100.0, 105.0, 100, Side.BUY, Horizon.INTRADAY)
    assert intraday.dp_charge == 0.0                               # no DP on intraday at all
    assert cm.leg_cost(100.0, 100, Side.BUY, Horizon.LONG_TERM).dp_charge == 0.0   # buys never pay DP


def test_dp_charge_is_included_in_the_total():
    c = cm.round_trip_cost(100.0, 105.0, 100, Side.BUY, Horizon.LONG_TERM)
    assert c.total == pytest.approx(c.brokerage + c.stt + c.exchange_txn + c.sebi_fee + c.gst + c.stamp_duty
                                    + c.dp_charge)


def test_slippage_scales_with_atr_and_quantity():
    assert cm.slippage(100.0, atr=2.0, qty=50, atr_frac=0.05) == pytest.approx(2.0 * 0.05 * 50)
    assert cm.slippage(100.0, atr=0.0, qty=50) == 0.0


def test_costs_are_never_negative():
    for side in (Side.BUY, Side.SELL):
        for horizon in (Horizon.INTRADAY, Horizon.LONG_TERM):
            c = cm.round_trip_cost(50.0, 51.0, 10, side, horizon)
            assert c.total > 0 and all(v >= 0 for v in (c.brokerage, c.stt, c.exchange_txn, c.sebi_fee,
                                                        c.gst, c.stamp_duty))
