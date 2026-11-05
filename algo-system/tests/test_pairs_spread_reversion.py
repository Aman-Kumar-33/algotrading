"""Minimal coverage for the pair-leg stop/target math - this strategy has never been backtested or
promoted (status RESEARCH), so this is the first correctness check it's had."""
from datetime import datetime

from backend.core.models import Horizon, Side
from backend.strategies.intraday.pairs_spread_reversion import PairsSpreadReversion


def test_both_legs_get_a_stop_on_the_correct_side_of_their_own_entry():
    strat = PairsSpreadReversion(params=PairsSpreadReversion.default_params, version="v1")
    sigs = strat._pair_signals("Y", "X", Side.BUY, datetime(2026, 1, 1, 10, 0), "5m",
                               y_close=100.0, x_now=50.0, hedge=2.0, intercept=0.0,
                               mean=0.0, std=5.0, stop_z=3.5, exit_z=-0.5)
    y_sig, x_sig = sigs
    assert y_sig.symbol == "Y" and y_sig.side == Side.BUY and y_sig.stop_loss < y_close_entry_check(y_sig)
    assert x_sig.symbol == "X" and x_sig.side == Side.SELL
    assert x_sig.stop_loss > x_sig.entry   # SELL - adverse move is UP, stop must be above entry
    assert y_sig.stop_loss < y_sig.entry   # BUY - adverse move is DOWN, stop must be below entry


def y_close_entry_check(sig):
    return sig.entry


def test_sell_side_mirrors_correctly():
    strat = PairsSpreadReversion(params=PairsSpreadReversion.default_params, version="v1")
    y_sig, x_sig = strat._pair_signals("Y", "X", Side.SELL, datetime(2026, 1, 1, 10, 0), "5m",
                                       y_close=100.0, x_now=50.0, hedge=2.0, intercept=0.0,
                                       mean=0.0, std=5.0, stop_z=3.5, exit_z=0.5)
    assert y_sig.side == Side.SELL and y_sig.stop_loss > y_sig.entry
    assert x_sig.side == Side.BUY and x_sig.stop_loss < x_sig.entry   # BUY - stop below entry
