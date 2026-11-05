from datetime import date, datetime

import pytest

from backend.core.models import Horizon, Side, Signal
from backend.risk.risk_manager import RiskLimits, RiskManager, not_executable_reason


def _signal(horizon=Horizon.INTRADAY, side=Side.BUY, entry=None, stop_loss=95.0):
    return Signal(symbol="RELIANCE", side=side, horizon=horizon, stop_loss=stop_loss,
                 strategy_id="s", strategy_version="v1", entry=entry)


def _rm(**overrides):
    capital = overrides.pop("capital", 100_000.0)
    return RiskManager(RiskLimits(capital=capital, **overrides))


MIDDAY = datetime(2026, 9, 25, 11, 0)


def test_approves_a_valid_signal_with_risk_based_qty():
    decision = _rm().evaluate(_signal(stop_loss=95.0), MIDDAY, current_price=100.0)
    # intraday bucket = 80% of 100000 = 80000; 1% risk = 800; stop distance 5 -> qty 160
    assert decision.approved and decision.qty == 160
    assert decision.notional == pytest.approx(16_000) and decision.est_cost > 0


def test_sizes_off_the_expected_fill_price_not_the_strategys_reference_entry():
    rm = _rm()
    by_fill = rm.evaluate(_signal(entry=None, stop_loss=90.0), MIDDAY, current_price=100.0)
    stale_ref = rm.evaluate(_signal(entry=120.0, stop_loss=90.0), MIDDAY, current_price=100.0)
    assert by_fill.qty == stale_ref.qty   # a market order fills at 100 either way


def test_weight_scales_the_risk_taken():
    rm = _rm()
    full = rm.evaluate(_signal(stop_loss=95.0), MIDDAY, current_price=100.0, weight=1.0)
    half = rm.evaluate(_signal(stop_loss=95.0), MIDDAY, current_price=100.0, weight=0.5)
    assert half.qty == full.qty // 2


def test_zero_weight_is_rejected():
    d = _rm().evaluate(_signal(), MIDDAY, current_price=100.0, weight=0.0)
    assert not d.approved and "weight" in d.reject_reason


def test_rejects_when_kill_switch_is_tripped():
    rm = _rm()
    rm.state.kill_switch.trip("daily loss limit")
    decision = rm.evaluate(_signal(), MIDDAY, current_price=100.0)
    assert not decision.approved and "kill switch" in decision.reject_reason


def test_rejects_when_max_concurrent_positions_reached():
    rm = _rm(max_concurrent_positions=2)
    rm.on_position_opened(Horizon.INTRADAY, 1_000.0)
    rm.on_position_opened(Horizon.INTRADAY, 1_000.0)
    decision = rm.evaluate(_signal(), MIDDAY, current_price=100.0)
    assert not decision.approved and "max concurrent positions" in decision.reject_reason


def test_rejects_intraday_signal_in_the_opening_no_entry_window():
    decision = _rm().evaluate(_signal(), datetime(2026, 9, 25, 9, 17), current_price=100.0)
    assert not decision.approved and "session open" in decision.reject_reason


def test_rejects_intraday_signal_after_the_square_off_cutoff():
    decision = _rm().evaluate(_signal(), datetime(2026, 9, 25, 14, 50), current_price=100.0)
    assert not decision.approved and "square-off" in decision.reject_reason


def test_long_term_signal_ignores_the_intraday_no_entry_windows():
    rm = _rm(capital=1_000_000.0)
    decision = rm.evaluate(_signal(horizon=Horizon.LONG_TERM, stop_loss=90.0),
                           datetime(2026, 9, 25, 9, 16), current_price=100.0)
    assert decision.approved


def test_delivery_short_selling_is_rejected_but_intraday_shorts_are_fine():
    rm = _rm(capital=1_000_000.0)
    long_term_short = _signal(horizon=Horizon.LONG_TERM, side=Side.SELL, stop_loss=110.0)
    d = rm.evaluate(long_term_short, MIDDAY, current_price=100.0)
    assert not d.approved and "short selling" in d.reject_reason
    assert not_executable_reason(long_term_short) is not None
    intraday_short = _signal(horizon=Horizon.INTRADAY, side=Side.SELL, stop_loss=105.0)
    assert rm.evaluate(intraday_short, MIDDAY, current_price=100.0).approved


def test_delivery_shorts_allowed_only_when_explicitly_enabled():
    rm = _rm(capital=1_000_000.0, allow_delivery_shorts=True)
    d = rm.evaluate(_signal(horizon=Horizon.LONG_TERM, side=Side.SELL, stop_loss=110.0), MIDDAY, current_price=100.0)
    assert d.approved


def test_stop_already_breached_at_the_fill_price_is_rejected():
    d = _rm().evaluate(_signal(side=Side.BUY, stop_loss=101.0), MIDDAY, current_price=100.0)   # gapped through
    assert not d.approved and "stop already breached" in d.reject_reason


def test_tight_stop_is_capped_at_the_per_position_notional_limit():
    rm = _rm(capital=1_000_000.0)   # intraday bucket 800k, max_position_pct 0.25 -> 200k per position
    d = rm.evaluate(_signal(stop_loss=99.0), MIDDAY, current_price=100.0)   # risk qty would be 8000 = 800k notional
    assert d.approved and d.notional <= 200_000 + 1e-6 and d.qty == 2000


def test_intraday_leverage_raises_the_cap():
    rm = _rm(capital=1_000_000.0, intraday_leverage=2.0)
    d = rm.evaluate(_signal(stop_loss=99.0), MIDDAY, current_price=100.0)
    assert d.qty == 4000   # 800k x 2 x 0.25 / 100


def test_open_exposure_limits_new_positions_in_the_same_bucket():
    rm = _rm(capital=1_000_000.0, max_position_pct=1.0)
    rm.on_position_opened(Horizon.INTRADAY, 790_000.0)   # 10k of the 800k intraday bucket left
    d = rm.evaluate(_signal(stop_loss=96.0), MIDDAY, current_price=100.0)   # 4% stop keeps fees under the 10% intraday hurdle
    assert d.approved and d.qty == 100
    rm.on_position_opened(Horizon.INTRADAY, 10_000.0)
    full = rm.evaluate(_signal(stop_loss=96.0), MIDDAY, current_price=100.0)
    assert not full.approved and "no capital left" in full.reject_reason
    # the long-term bucket is separate - the 80/20 split
    assert rm.evaluate(_signal(horizon=Horizon.LONG_TERM, stop_loss=90.0), MIDDAY, current_price=100.0).approved


def test_volume_participation_caps_quantity():
    d = _rm(capital=1_000_000.0).evaluate(_signal(stop_loss=95.0), MIDDAY, current_price=100.0, bar_volume=1_000)
    assert d.qty == 50   # 5% of 1000 shares


def test_fee_filter_widens_a_too_tight_stop_instead_of_rejecting_outright():
    rm = _rm(capital=1_000_000.0)
    # 0.1% stop at a 200k ticket: fees would eat far more than the limit - rather than wasting the
    # signal, the stop is pushed out until costs clear the floor (see widen_stop_for_cost_floor).
    tight = rm.evaluate(_signal(stop_loss=99.9), MIDDAY, current_price=100.0, atr=0.3)
    assert tight.approved
    assert tight.stop_loss < 99.9   # widened further from entry (BUY -> lower stop)
    assert tight.est_cost <= 0.10 * tight.qty * (100.0 - tight.stop_loss)
    wide = rm.evaluate(_signal(stop_loss=99.0), MIDDAY, current_price=100.0, atr=0.3)
    assert wide.approved and wide.stop_loss == 99.0   # already fine - left untouched


def test_fee_filter_still_rejects_when_widening_cannot_fix_it():
    # a target too close to entry caps how far the stop can widen (so it can't end up riskier than the
    # reward) - if even the capped widening doesn't clear the cost floor, this stays a real rejection.
    rm = _rm(capital=1_000_000.0)
    sig = _signal(stop_loss=99.9)
    sig.targets = [100.05]
    d = rm.evaluate(sig, MIDDAY, current_price=100.0, atr=0.3)
    assert not d.approved and "fees would eat" in d.reject_reason


def test_nominal_qty_ignores_whats_already_open():
    rm = _rm(capital=1_000_000.0)
    rm.on_position_opened(Horizon.INTRADAY, 800_000.0)   # bucket fully used
    assert rm.nominal_qty(_signal(stop_loss=95.0), 100.0) > 0


def test_on_position_closed_releases_the_notional():
    rm = _rm()
    rm.on_position_opened(Horizon.INTRADAY, 5_000.0)
    rm.on_position_closed(Horizon.INTRADAY, 5_000.0)
    assert rm.state.open_positions == 0 and rm.state.open_notional["INTRADAY"] == 0.0


def test_rejects_degenerate_zero_quantity():
    d = _rm(capital=10.0).evaluate(_signal(stop_loss=95.0), MIDDAY, current_price=100.0)   # risk 0.08 rupees
    assert not d.approved and "zero" in d.reject_reason


def test_on_trade_closed_tracks_pnl_and_resets_streak_on_a_win():
    rm = _rm()
    rm.on_trade_closed(-100.0)
    rm.on_trade_closed(-100.0)
    rm.on_trade_closed(500.0)
    assert rm.state.consecutive_losses == 0
    assert rm.state.realized_pnl_today == pytest.approx(300.0)


def test_daily_loss_limit_trips_the_kill_switch():
    rm = _rm(daily_loss_limit_pct=0.03)   # 3% of 100000 = 3000
    rm.on_trade_closed(-3100.0)
    assert rm.state.kill_switch.tripped
    assert rm.evaluate(_signal(), MIDDAY, current_price=100.0).approved is False


def test_max_consecutive_losses_trips_the_kill_switch():
    rm = _rm(max_consecutive_losses=3)
    for _ in range(3):
        rm.on_trade_closed(-10.0)   # too small to hit the daily loss limit on its own
    assert rm.state.kill_switch.tripped
    assert rm.state.kill_switch.reason == "max consecutive losses"


def test_reset_for_new_day_clears_daily_counters_but_not_open_positions():
    rm = _rm()
    rm.on_position_opened(Horizon.LONG_TERM, 10_000.0)
    rm.on_trade_closed(-100.0)
    rm.state.kill_switch.trip("test")
    rm.state.reset_for_new_day(date(2026, 9, 26))
    assert rm.state.realized_pnl_today == 0.0
    assert rm.state.consecutive_losses == 0
    assert rm.state.kill_switch.tripped is False
    assert rm.state.open_positions == 1   # unchanged - a long-term position can span days
    assert rm.state.open_notional["LONG_TERM"] == 10_000.0
