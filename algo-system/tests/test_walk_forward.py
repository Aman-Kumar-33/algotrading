"""Tests for backend.research.walk_forward - fold generation/slicing, and that the sweep-then-OOS-test
cycle actually keeps train and test data separate and aggregates correctly.

Same trick as test_param_sweep.py: a flat synthetic price series (every bar's close is 100) with a fake
strategy whose entry price is a deterministic function of its own `threshold` param, and a stop that's
never hit / no target, so every trade's outcome is exactly known in advance - this isolates the
walk-forward *machinery* (fold boundaries, train/test separation, aggregation, WFE) from strategy-
specific trading behavior.
"""
import pandas as pd
import pytest

from backend.core.models import Horizon, Side, Signal
from backend.research.walk_forward import Fold, _slice, generate_folds, run_walk_forward
from backend.strategies.base import Strategy, StrategyContext

FLAT_CLOSE = 100.0


def _multi_day_flat_df(start="2024-01-01", n_days=60, tz=None):
    days = pd.date_range(start, periods=n_days, freq="D")
    rows = []
    for d in days:
        for minute in (15, 20, 25):
            rows.append(pd.Timestamp(d.date()) + pd.Timedelta(hours=9, minutes=minute))
    ts = pd.Series(rows)
    if tz:
        ts = ts.dt.tz_localize(tz)
    return pd.DataFrame({"ts": ts, "open": FLAT_CLOSE, "high": FLAT_CLOSE, "low": FLAT_CLOSE, "close": FLAT_CLOSE})


class _DailyMonotonicStrategy(Strategy):
    """One BUY signal per calendar day present in ctx.df. Higher `threshold` -> lower entry -> bigger
    win against the flat close=100 exit, so a sweep always has one unambiguous best combo."""
    strategy_id = "wf_test_daily"
    horizon = Horizon.INTRADAY
    default_params = {"threshold": 0.0}

    def generate_signals(self, ctx):
        entry = FLAT_CLOSE - self.params["threshold"]
        out = []
        for _day, group in ctx.df.groupby(ctx.df["ts"].dt.date):
            out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=Horizon.INTRADAY, stop_loss=1.0,
                              strategy_id="", strategy_version="", ts=group["ts"].iloc[0], entry=entry, targets=[]))
        return out


def test_generate_folds_produces_expected_rolling_windows():
    folds = generate_folds(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-01"), train_days=20, test_days=10)
    assert len(folds) > 0
    f0 = folds[0]
    assert f0.train_start == pd.Timestamp("2024-01-01")
    assert f0.train_end == pd.Timestamp("2024-01-21")
    assert f0.test_start == pd.Timestamp("2024-01-21")
    assert f0.test_end == pd.Timestamp("2024-01-31")
    # step defaults to test_days (10) -> non-overlapping test windows, each fold starts 10 days later
    assert folds[1].train_start == pd.Timestamp("2024-01-11")


def test_generate_folds_stops_before_running_past_the_data():
    folds = generate_folds(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"), train_days=20, test_days=10)
    assert folds[-1].test_end <= pd.Timestamp("2024-02-01")


def test_slice_respects_start_inclusive_end_exclusive_and_timezone():
    df = _multi_day_flat_df(n_days=5, tz="Asia/Kolkata")
    sl = _slice(df, pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04"))
    assert sl["ts"].dt.date.nunique() == 2   # Jan 2 and Jan 3 only, Jan 4 excluded (end is exclusive)


def test_slice_accepts_already_tz_aware_fold_boundaries():
    """Real data (yfinance/Angel One) has tz-aware timestamps, so generate_folds' min/max-derived
    boundaries are tz-aware too - unlike naive synthetic/test timestamps. _slice must handle both."""
    df = _multi_day_flat_df(n_days=5, tz="Asia/Kolkata")
    aware_start = pd.Timestamp("2024-01-02").tz_localize("Asia/Kolkata")
    aware_end = pd.Timestamp("2024-01-04").tz_localize("Asia/Kolkata")
    sl = _slice(df, aware_start, aware_end)
    assert sl["ts"].dt.date.nunique() == 2


def test_generate_folds_and_slice_work_together_on_real_tz_aware_timestamps():
    df = _multi_day_flat_df(n_days=60, tz="Asia/Kolkata")
    folds = generate_folds(df["ts"].min(), df["ts"].max(), train_days=20, test_days=10)
    assert folds
    sl = _slice(df, folds[0].train_start, folds[0].train_end)
    assert not sl.empty


def test_walk_forward_picks_best_train_params_and_evaluates_them_out_of_sample():
    feature_by_symbol = {"SYM0": _multi_day_flat_df(n_days=60), "SYM1": _multi_day_flat_df(n_days=60)}
    folds = generate_folds(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-01"), train_days=20, test_days=10)
    grid = {"threshold": [0.0, 5.0]}
    report = run_walk_forward(_DailyMonotonicStrategy, "v1", grid, feature_by_symbol, "5m", folds,
                              capital_per_trade=10_000.0, min_trades=5, entry_fill_mode="signal")

    assert len(report.folds) == len(folds)
    for fr in report.folds:
        assert fr.chosen_params == {"threshold": 5.0}          # always the better of the two, deterministically
        assert fr.out_of_sample_summary["trades"] == 10 * 2    # 10 test days x 2 symbols
        assert fr.out_of_sample_summary["net_pnl"] > 0
        # threshold=0 (its only neighbor in this 2-value grid) breaks exactly even before costs, so it's
        # a net loser after them - not a real plateau in a grid this small, and the check should say so.
        assert fr.plateau_fraction == 0.0

    combined = report.combined_out_of_sample_summary()
    assert combined["trades"] == len(folds) * 20
    wfe = report.walk_forward_efficiency()
    assert wfe == pytest.approx(1.0, abs=1e-6)   # identical flat data every fold -> IS and OOS expectancy match


def test_walk_forward_records_a_fold_with_no_chosen_params_when_train_window_is_empty():
    feature_by_symbol = {"SYM0": _multi_day_flat_df(n_days=5)}   # far too short for the fold below
    folds = [Fold(pd.Timestamp("2030-01-01"), pd.Timestamp("2030-01-21"),
                 pd.Timestamp("2030-01-21"), pd.Timestamp("2030-01-31"))]
    report = run_walk_forward(_DailyMonotonicStrategy, "v1", {"threshold": [0.0, 5.0]}, feature_by_symbol,
                              "5m", folds, min_trades=1)
    assert len(report.folds) == 1
    assert report.folds[0].chosen_params is None
    assert report.folds[0].out_of_sample_trades == []
    assert report.combined_out_of_sample_summary() == {"trades": 0}
