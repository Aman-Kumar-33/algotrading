from datetime import time as dtime

import pandas as pd
import pytest

from backend.core.models import Horizon, Side, Signal
from backend.research.simple_backtester import BacktestResult, SimTrade, simulate_signals


def intraday_df():
    ts = pd.to_datetime([f"2026-09-25 09:{15 + 5 * i:02d}" for i in range(6)])
    return pd.DataFrame({"ts": ts, "open": [100, 101, 100, 97, 96, 95], "high": [100.5, 101.5, 100.5, 97.5, 96.5, 95.5],
                        "low": [99.5, 100.5, 99, 96.5, 95.5, 94.5], "close": [100, 101, 100, 97, 96, 95]})


def make_signal(ts, side=Side.BUY, stop=98.0, entry=101.0, targets=(110.0,), horizon=Horizon.INTRADAY):
    return Signal(symbol="X", side=side, horizon=horizon, stop_loss=stop, strategy_id="s1", strategy_version="v1",
                 ts=ts, entry=entry, targets=list(targets))


def test_stop_loss_exit_gives_exactly_minus_one_r_when_price_trades_through_the_stop():
    df = intraday_df()
    sig = make_signal(df["ts"].iloc[1], stop=99.2)   # bar 2 opens at 100 and trades down to 99 - no gap
    res = simulate_signals(df, [sig], capital_per_trade=10_000)
    t = res.trades[0]
    assert t.exit_reason == "STOP" and t.exit_price == 99.2 and t.r_multiple == pytest.approx(-1.0)
    assert t.qty == 99   # floor(10000 / 101)
    assert t.pnl_gross == pytest.approx((99.2 - 101.0) * 99)
    assert t.pnl_net == pytest.approx(t.pnl_gross - t.costs) and t.costs > 0


def test_a_gap_through_the_stop_fills_at_the_worse_open_not_the_stop():
    df = intraday_df()
    sig = make_signal(df["ts"].iloc[1], stop=98.0)   # bar 2 low 99 holds; bar 3 OPENS at 97, below the stop
    t = simulate_signals(df, [sig], capital_per_trade=10_000).trades[0]
    assert t.exit_reason == "STOP" and t.exit_price == 97.0
    assert t.r_multiple < -1.0   # a gap costs more than the planned 1R


def test_next_open_fill_enters_at_the_following_bars_open():
    df = intraday_df()
    sig = make_signal(df["ts"].iloc[1], stop=95.0, entry=101.0, targets=(200.0,))
    t = simulate_signals(df, [sig], capital_per_trade=10_000, entry_fill_mode="next_open").trades[0]
    assert t.entry_price == 100.0   # bar 2's open, not the signal bar's 101 reference price


def test_next_open_fill_skips_an_intraday_signal_on_the_days_last_bar():
    ts = pd.to_datetime(["2026-09-25 15:05", "2026-09-25 15:10", "2026-09-26 09:15", "2026-09-26 09:20"])
    df = pd.DataFrame({"ts": ts, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0})
    sig = make_signal(ts[1], stop=95.0, entry=100.0)
    assert simulate_signals(df, [sig], entry_fill_mode="next_open").trades == []


def test_summary_gross_pnl_is_before_costs():
    df = intraday_df()
    res = simulate_signals(df, [make_signal(df["ts"].iloc[1], targets=(100.4,))], capital_per_trade=10_000)
    s = res.summary()
    assert s["gross_pnl"] == pytest.approx(s["net_pnl"] + s["total_costs"])
    assert s["gross_pnl"] > s["net_pnl"]


def test_target_exit_before_stop_when_target_is_closer():
    df = intraday_df()
    sig = make_signal(df["ts"].iloc[1], targets=(100.4,))
    res = simulate_signals(df, [sig], capital_per_trade=10_000)
    t = res.trades[0]
    assert t.exit_reason == "TARGET" and t.exit_price == 100.4
    assert t.exit_ts == df["ts"].iloc[2]   # hits a bar earlier than the stop would


def test_intraday_square_off_when_neither_hits():
    ts = pd.to_datetime(["2026-09-25 15:05", "2026-09-25 15:10", "2026-09-25 15:15", "2026-09-26 09:15"])
    df = pd.DataFrame({"ts": ts, "open": [100, 100.2, 100.3, 100.4], "high": [100.3, 100.4, 100.5, 100.6],
                      "low": [99.8, 100.0, 100.1, 100.2], "close": [100.2, 100.3, 100.4, 100.5]})
    sig = make_signal(ts[0], stop=95.0, entry=100.0, targets=(200.0,))
    res = simulate_signals(df, [sig], capital_per_trade=10_000, square_off_time=dtime(15, 15))
    t = res.trades[0]
    assert t.exit_reason == "SQUARE_OFF" and t.exit_ts == ts[2] and t.exit_price == 100.4


def test_intraday_forced_closed_if_data_ends_mid_day_without_square_off_bar():
    ts = pd.to_datetime(["2026-09-25 09:15", "2026-09-25 09:20", "2026-09-26 09:15"])
    df = pd.DataFrame({"ts": ts, "open": [100, 100.2, 101], "high": [100.3, 100.4, 101.2],
                      "low": [99.8, 100.0, 100.8], "close": [100.2, 100.3, 101.0]})
    sig = make_signal(ts[0], stop=95.0, entry=100.0, targets=(200.0,))
    res = simulate_signals(df, [sig], capital_per_trade=10_000, square_off_time=dtime(15, 15))
    t = res.trades[0]
    assert t.exit_reason == "END_OF_DATA" and t.exit_ts == ts[1]   # last bar of the same day


def test_short_sell_stop_and_target_directions_are_inverted():
    ts = pd.to_datetime([f"2026-09-25 09:{15 + 5 * i:02d}" for i in range(4)])
    df = pd.DataFrame({"ts": ts, "open": [100, 99, 102, 98], "high": [100.5, 99.5, 103, 98.5],
                      "low": [99.5, 98.5, 101.5, 97.5], "close": [100, 99, 102, 98]})
    sig = make_signal(ts[0], side=Side.SELL, stop=103.0, entry=100.0, targets=(97.0,))
    res = simulate_signals(df, [sig], capital_per_trade=10_000)
    t = res.trades[0]
    assert t.exit_reason == "STOP" and t.exit_price == 103.0   # high >= stop for a short
    assert t.pnl_gross < 0   # price rose against a short


def test_no_reentry_while_a_position_is_open_for_the_same_symbol():
    df = intraday_df()
    sig1 = make_signal(df["ts"].iloc[1])            # stops out at bar 3 (09:30)
    sig2 = make_signal(df["ts"].iloc[2], targets=(102.0,))   # would-be second signal while still in trade 1
    res = simulate_signals(df, [sig1, sig2], capital_per_trade=10_000)
    assert len(res.trades) == 1   # sig2 skipped - still in the position opened by sig1


def test_long_term_timeout_after_max_holding_days():
    days = pd.bdate_range("2026-01-01", periods=100)
    df = pd.DataFrame({"ts": days, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0})
    sig = make_signal(days[0], stop=50.0, entry=100.0, targets=(500.0,), horizon=Horizon.LONG_TERM)
    res = simulate_signals(df, [sig], capital_per_trade=10_000, max_holding_days=30)
    t = res.trades[0]
    assert t.exit_reason == "TIMEOUT"
    assert (t.exit_ts.date() - t.entry_ts.date()).days <= 31


def test_summary_and_equity_curve_aggregate_multiple_trades():
    result = BacktestResult(trades=[
        SimTrade("s", "v1", "X", "INTRADAY", "BUY", pd.Timestamp("2026-01-01"), 100, pd.Timestamp("2026-01-02"), 110,
                10, 95, 110, "TARGET", 100, 5, 95, 2.0),
        SimTrade("s", "v1", "X", "INTRADAY", "BUY", pd.Timestamp("2026-01-03"), 100, pd.Timestamp("2026-01-04"), 90,
                10, 90, 120, "STOP", -100, 5, -105, -1.0),
    ])
    s = result.summary()
    assert s["trades"] == 2 and s["wins"] == 1 and s["losses"] == 1 and s["win_rate"] == 0.5
    assert s["net_pnl"] == pytest.approx(95 - 105)
    assert s["profit_factor"] == pytest.approx(95 / 105)
    curve = result.equity_curve()
    assert curve["equity"].tolist() == pytest.approx([95.0, -10.0])


def test_summary_of_no_trades_reports_zero():
    assert BacktestResult().summary() == {"trades": 0}


def test_no_signals_returns_empty_result():
    df = intraday_df()
    res = simulate_signals(df, [])
    assert res.trades == [] and res.summary() == {"trades": 0}


def test_slippage_is_added_to_costs_when_atr_present():
    df = intraday_df()
    df["atr_14"] = 1.0
    sig = make_signal(df["ts"].iloc[1])
    res_with_atr = simulate_signals(df, [sig], capital_per_trade=10_000)

    df_no_atr = intraday_df()
    res_without_atr = simulate_signals(df_no_atr, [make_signal(df_no_atr["ts"].iloc[1])], capital_per_trade=10_000)

    assert res_with_atr.trades[0].costs > res_without_atr.trades[0].costs
