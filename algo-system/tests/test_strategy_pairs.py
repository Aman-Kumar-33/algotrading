import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.pairs_spread_reversion import PairsSpreadReversion


def _scenario(entry_z=2.0, exit_z=0.5, stop_z=3.5, window=5):
    n = 20
    ts = pd.to_datetime([f"2026-09-25 09:{15 + i:02d}" for i in range(n)])
    y = pd.Series([100.0] * 8 + [90.0] * 4 + [100.0] * 8)   # a clean dip (spread stretches) and recovery
    x = pd.Series([50.0] * n)                               # constant partner -> spread tracks y directly
    df = pd.DataFrame({"ts": ts, "close": y})
    partner_df = pd.DataFrame({"ts": ts, "close": x})
    strat = PairsSpreadReversion(params={"entry_z": entry_z, "exit_z": exit_z, "stop_z": stop_z,
                                        "zscore_window": window})
    ctx = StrategyContext(symbol="Y", timeframe="1m", df=df, extra={
        "partner_symbol": "X", "partner_df": partner_df, "hedge_ratio": 1.0, "intercept": 50.0})
    return strat.run(ctx)


def test_dip_triggers_a_two_leg_buy_spread_entry():
    out = _scenario()
    first_two = out[:2]
    assert [s.symbol for s in first_two] == ["Y", "X"]
    assert first_two[0].side.value == "BUY" and first_two[1].side.value == "SELL"
    assert first_two[0].entry == 90.0 and first_two[0].stop_loss == pytest.approx(84.0)
    assert first_two[0].targets == pytest.approx([96.0])


def test_x_leg_stop_and_target_are_on_the_economically_correct_side_of_its_own_entry():
    """X is SELL here (mirroring Y's BUY) - its stop (adverse = price rising) must be ABOVE its entry and
    its target (favorable = price falling) must be BELOW it. The old formula reused Y's stop/entry delta
    verbatim and landed X's stop on the WRONG side (a bug - every X leg fill was instantly "stop already
    breached"), which is exactly why this strategy never traded in backtesting until it was fixed."""
    out = _scenario()
    y_leg, x_leg = out[0], out[1]
    assert x_leg.entry == 50.0
    assert x_leg.stop_loss == pytest.approx(56.0) and x_leg.stop_loss > x_leg.entry
    assert x_leg.targets[0] == pytest.approx(44.0) and x_leg.targets[0] < x_leg.entry


def test_recovery_flips_to_a_sell_spread_entry_after_reverting():
    out = _scenario()
    assert len(out) == 4   # one BUY-spread entry (2 legs) on the dip, one SELL-spread entry (2 legs) on the rebound
    third, fourth = out[2], out[3]
    assert third.symbol == "Y" and third.side.value == "SELL" and third.entry == 100.0
    assert third.stop_loss == pytest.approx(106.0) and third.targets == pytest.approx([94.0])
    assert fourth.symbol == "X" and fourth.side.value == "BUY"


def test_no_reentry_while_still_in_position():
    """Between the entry (z <= -entry_z) and the exit (z back above -exit_z), no duplicate entries fire
    even though z stays beyond less extreme thresholds for several bars."""
    out = _scenario(exit_z=0.1)   # a stricter exit threshold means more bars spent "in position"
    y_symbol_entries = [s for s in out if s.symbol == "Y"]
    assert len(y_symbol_entries) == 2   # still exactly one entry per leg of the dip and one for the rebound


def test_no_signal_without_enough_history_for_the_rolling_window():
    out = _scenario(window=50)   # only 20 bars of data - the rolling window never fills
    assert out == []
