"""The Sys3 month backtest (scripts/backtest_native_predicted_exit.py): delivery costs, no-future-data alignment, the 15:15 fill, and the
delivery-hold rule. Synthetic candles only - nothing here reads the research cache or talks to Angel."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import backtest_native_predicted_exit as bt  # noqa: E402

from backend.core.models import Horizon, Side  # noqa: E402
from backend.execution import cost_model as cm  # noqa: E402

IST = "Asia/Kolkata"


def _session_index(days: int) -> pd.DatetimeIndex:
    out = []
    d = pd.Timestamp("2026-11-02", tz=IST)
    for k in range(days):
        day = d + pd.Timedelta(days=k)
        out += [day + pd.Timedelta(hours=9, minutes=15 + 15 * j) for j in range(25)]        # 09:15 .. 15:15, 25 bars
    return pd.DatetimeIndex(out)


def _bars(closes: np.ndarray) -> pd.DataFrame:
    ts = _session_index(len(closes) // 25)
    c = pd.Series(closes, dtype=float)
    o = c.shift(1).fillna(c.iloc[0]) + 0.01
    df = pd.DataFrame({"ts": ts, "open": o.to_numpy(), "high": np.maximum(o, c).to_numpy() + 0.05, "low": np.minimum(o, c).to_numpy() - 0.05, "close": c.to_numpy(), "volume": 1000})
    last = df["ts"].dt.hour * 60 + df["ts"].dt.minute == 15 * 60 + 15                        # the stored history's settled closing bar: flat, at the closing price
    for col in ("open", "high", "low"):
        df.loc[last, col] = df.loc[last, "close"]
    return df


def _wavy(days: int) -> np.ndarray:
    n = days * 25
    x = np.arange(n)
    return 100 + 4 * np.sin(x / 7.0) + 0.02 * x


def _run(days: int = 4):
    df15 = _bars(_wavy(days))
    all_days = sorted(set(df15["ts"].dt.date))
    window = set(all_days[1:])
    aligned = pd.DataFrame({"i": np.arange(len(df15)), "close_ts": df15["ts"] + pd.Timedelta(minutes=15), **{tf: True for tf in bt.FAST_TFS}})
    bt.INVEST = 30_000.0
    return df15, bt.simulate("TEST", df15, aligned, window, set(all_days))


def test_every_trade_is_charged_delivery_rates_even_when_sold_the_same_day():
    c = bt.trip_cost(100.0, 101.0, 300)
    assert c.total == pytest.approx(cm.actual_trade_cost(100.0, 101.0, 300, Side.BUY, Horizon.INTRADAY, True).total)
    assert c.total > cm.round_trip_cost(100.0, 101.0, 300, Side.BUY, Horizon.INTRADAY).total       # intraday would be cheaper
    assert c.stt == pytest.approx(0.001 * 100 * 300 + 0.001 * 101 * 300) and c.dp_charge > 0


def test_a_fast_bar_closing_at_the_decision_instant_is_used_only_when_not_strict():
    df15 = _bars(_wavy(2)).iloc[:3].reset_index(drop=True)                                     # bars 09:15, 09:30, 09:45 -> decision instants 09:30, 09:45, 10:00
    st = {"1m": pd.DataFrame({"close_ts": [df15["ts"].iloc[1] + pd.Timedelta(minutes=15)], "bull": [True]})}      # one 1m bar that closes at 09:45 exactly
    inclusive = bt.align(df15, st, strict=False)
    strict = bt.align(df15, st, strict=True)
    row = 1                                                                                   # the 09:30 bar closes at 09:45
    assert bool(inclusive.loc[row, "1m"]) is True
    assert pd.isna(strict.loc[row, "1m"])                                                      # nothing that closes at the decision instant is known yet
    assert bool(strict.loc[2, "1m"]) is True                                                   # one bar later it is


def test_a_fill_on_the_settled_1515_bar_uses_the_last_price_known_at_1515_not_the_1530_close():
    df15, (forced, base, live, skipped, dec, hold_f, hold_b) = _run(6)
    seen = 0
    for t in base + forced:
        for ts, px in ((t.entry_fill_ts, t.entry_price), (t.exit_fill_ts, t.exit_price)):
            if ts.hour == 15 and ts.minute == 15 and not t.is_open:
                prev_close = float(df15.loc[df15["ts"] == ts - pd.Timedelta(minutes=15), "close"].iloc[0])
                assert px == pytest.approx(prev_close)
                assert px != pytest.approx(float(df15.loc[df15["ts"] == ts, "close"].iloc[0]))
                seen += 1
    assert seen > 0, "the synthetic series should produce at least one fill on a 15:15 bar"


def test_delivery_hold_never_sells_on_the_day_of_purchase_but_the_plain_rule_sometimes_does():
    _, (forced, base, live, skipped, dec, hold_f, hold_b) = _run(8)
    assert any(t.nights_held == 0 for t in base if not t.is_open), "the plain rule should have same-day round trips on this series"
    assert hold_b and all(t.nights_held >= 1 for t in hold_b if not t.is_open)
    assert all(t.exit_fill_ts.date() > t.entry_fill_ts.date() for t in hold_b + hold_f if not t.is_open)


def test_no_trade_is_bigger_than_the_invest_limit_and_nothing_is_squared_off_at_the_close():
    _, (forced, base, live, skipped, dec, hold_f, hold_b) = _run(8)
    for t in forced + base + hold_f:
        assert t.invested <= 30_000.0 and t.qty >= 1
    assert any(t.nights_held >= 1 for t in base), "a position must be able to stay open overnight"
