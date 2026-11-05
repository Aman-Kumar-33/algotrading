from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import pytest

from backend.analytics.metrics import benchmark_daily_returns, compute_metrics


@dataclass
class _Trade:
    """Minimal stand-in with a SimTrade-shaped exit_ts - proves compute_metrics works by duck typing,
    not by requiring a shared base class with SimTrade/ClosedTrade."""
    pnl_gross: float
    costs: float
    pnl_net: float
    exit_ts: datetime


@dataclass
class _LiveTrade:
    """ClosedTrade-shaped: closed_at instead of exit_ts."""
    pnl_gross: float
    costs: float
    pnl_net: float
    closed_at: datetime


def test_empty_trades_returns_zeroed_metrics():
    m = compute_metrics([])
    assert m.trades == 0 and m.sharpe is None and m.alpha is None


def test_basic_aggregates_match_hand_calculation():
    trades = [
        _Trade(pnl_gross=120, costs=20, pnl_net=100, exit_ts=datetime(2026, 1, 1)),
        _Trade(pnl_gross=-80, costs=20, pnl_net=-100, exit_ts=datetime(2026, 1, 2)),
    ]
    m = compute_metrics(trades)
    assert m.trades == 2 and m.win_rate == 0.5
    assert m.gross_pnl == 40 and m.total_costs == 40 and m.net_pnl == 0
    assert m.profit_factor == pytest.approx(1.0)
    assert m.expectancy == 0.0
    assert m.cost_drag_pct == pytest.approx(40 / 40 * 100)


def test_closed_trade_shaped_objects_work_too():
    trades = [_LiveTrade(pnl_gross=50, costs=10, pnl_net=40, closed_at=datetime(2026, 1, 1))]
    m = compute_metrics(trades)
    assert m.trades == 1 and m.net_pnl == 40


def test_all_wins_profit_factor_is_none_and_all_losses_is_zero():
    # None, not inf - inf isn't valid JSON and silently breaks any client doing response.json()
    wins = [_Trade(100, 0, 100, datetime(2026, 1, i + 1)) for i in range(3)]
    assert compute_metrics(wins).profit_factor is None
    losses = [_Trade(-100, 0, -100, datetime(2026, 1, i + 1)) for i in range(3)]
    assert compute_metrics(losses).profit_factor == 0.0


def test_max_drawdown_is_negative_and_reflects_the_worst_peak_to_trough_drop():
    trades = [
        _Trade(1000, 0, 1000, datetime(2026, 1, 1)),   # equity 1000 above start
        _Trade(-1500, 0, -1500, datetime(2026, 1, 2)),  # equity drops 1500 from the peak
        _Trade(200, 0, 200, datetime(2026, 1, 3)),
    ]
    m = compute_metrics(trades, starting_capital=10_000)
    assert m.max_drawdown == pytest.approx(-1500)


def test_sharpe_and_sortino_are_none_with_fewer_than_two_days():
    m = compute_metrics([_Trade(100, 0, 100, datetime(2026, 1, 1))], starting_capital=10_000)
    assert m.sharpe is None and m.sortino is None


def test_sharpe_positive_for_a_steadily_rising_equity_curve():
    trades = [_Trade(100, 0, 100, datetime(2026, 1, i + 1)) for i in range(10)]
    m = compute_metrics(trades, starting_capital=10_000)
    assert m.sharpe is not None and m.sharpe > 0
    assert m.sortino is None   # no down days at all - sortino is undefined, not infinite


def test_trades_on_the_same_exit_day_are_pooled_before_computing_daily_return():
    trades = [_Trade(50, 0, 50, datetime(2026, 1, 1, 10, 0)), _Trade(50, 0, 50, datetime(2026, 1, 1, 14, 0)),
             _Trade(-30, 0, -30, datetime(2026, 1, 2, 10, 0))]
    m = compute_metrics(trades, starting_capital=10_000)
    assert m.net_pnl == 70
    assert m.max_drawdown == pytest.approx(-30)   # one combined +100 day, then a -30 day


def test_cagr_requires_a_positive_total_return_and_elapsed_time():
    trades = [_Trade(1000, 0, 1000, datetime(2026, 1, 1)), _Trade(1000, 0, 1000, datetime(2027, 1, 1))]
    m = compute_metrics(trades, starting_capital=10_000)
    assert m.cagr is not None and m.cagr > 0
    losing = [_Trade(-20_000, 0, -20_000, datetime(2026, 1, 1)), _Trade(0, 0, 0, datetime(2027, 1, 1))]
    assert compute_metrics(losing, starting_capital=10_000).cagr is None   # wiped out - no valid CAGR


def test_benchmark_daily_returns_handles_tz_and_duplicates():
    df = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01 09:15", "2026-01-01 15:30", "2026-01-02 09:15"]),
                       "close": [100.0, 101.0, 103.0]})
    r = benchmark_daily_returns(df)
    assert len(r) == 1 and r.iloc[0] == pytest.approx(103.0 / 101.0 - 1)   # duplicate day collapsed to last close


def test_alpha_beta_work_with_real_tz_aware_exit_timestamps():
    """Regression: real trades carry tz-aware IST exit timestamps; benchmark_daily_returns strips tz.
    Mixing the two used to crash with 'Cannot compare tz-naive and tz-aware timestamps'."""
    dates = pd.date_range("2026-01-01", periods=8, freq="D", tz="Asia/Kolkata")
    trades = [_Trade(100 if i % 2 == 0 else -40, 0, 100 if i % 2 == 0 else -40, d) for i, d in enumerate(dates)]
    bench = pd.Series([0.01 if i % 2 == 0 else -0.01 for i in range(8)],
                      index=pd.DatetimeIndex([d.tz_localize(None) for d in dates]))
    m = compute_metrics(trades, starting_capital=10_000, benchmark_returns=bench)
    assert m.alpha is not None and m.beta is not None


def test_alpha_beta_are_none_without_a_benchmark():
    trades = [_Trade(100, 0, 100, datetime(2026, 1, i + 1)) for i in range(5)]
    m = compute_metrics(trades, starting_capital=10_000)
    assert m.alpha is None and m.beta is None


def test_alpha_beta_computed_when_benchmark_moves_with_the_strategy():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    trades = [_Trade(100 if i % 2 == 0 else -40, 0, 100 if i % 2 == 0 else -40, d) for i, d in enumerate(dates)]
    bench = pd.Series([0.01 if i % 2 == 0 else -0.01 for i in range(10)], index=dates)
    m = compute_metrics(trades, starting_capital=10_000, benchmark_returns=bench)
    assert m.beta is not None and m.beta > 0   # moves in the same direction as the benchmark
    assert m.alpha is not None
