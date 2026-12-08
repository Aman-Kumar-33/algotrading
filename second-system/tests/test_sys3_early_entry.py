"""Sys3 entry `mtf_entry_mode: forming15_at_5m` - the forming 15m candle read at every 5m close, bought when MACD is more than max(0.02, k x ATR14) above the
signal line after being at/below it (the `early k` rule of scripts/research_sys3_early_k.py).  The exit (all four fast timeframes bearish) is untouched.

Run from second-system/:  python -m pytest tests/test_sys3_early_entry.py -q
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.brokers.paper import PaperBroker
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.models import Candle, Mode, Side
from backend.execution.order_manager import OrderManager
from backend.execution.strategy_runner import SimpleRunner, _LiveMacd
from backend.notify import telegram as tg
from backend.risk.risk_manager import RiskLimits, RiskManager

EXIT_TFS = ["1m", "3m", "5m", "10m"]
DAY = (2026, 11, 2)                                   # a Monday


@pytest.fixture(autouse=True)
def _no_telegram(monkeypatch):
    monkeypatch.setattr(tg, "notify", lambda *_: None)


def _runner(mode="forming15_at_5m", k=0.09, floor=0.02):
    bus = EventBus()
    paper = PaperBroker(bus, starting_cash=1_000_000)
    om = OrderManager(paper, RiskManager(RiskLimits(capital=1_000_000)), mode=Mode.PAPER, profit_lock_stop=False, trail_stop=False)
    log: list[tuple] = []
    r = SimpleRunner(bus, {"15m": []}, {}, om, capital=1_000_000, signal_mode="mtf_confirmed", require_history=False, unlimited_cash=True,
                     signal_sink=lambda sig, status, why: log.append((sig.side.value, status, why, sig.reason)),
                     mtf_entry_tfs=None, mtf_exit_tfs=EXIT_TFS, mtf_decision_tf="15m", mtf_strategy_id="sys3", mtf_exit_rule="all_bearish",
                     mtf_exit_instant=True, mtf_entry_mode=mode, tolerance=floor, tolerance_atr=k)
    paper.set_price("TEST", 1000.0)
    return paper, om, r, log


def _t(h, m, day=0):
    return datetime(DAY[0], DAY[1], DAY[2] + day, h, m, tzinfo=IST)


def _base(r, bar_start, gap=-0.1, atr=1.0, day=0):
    """The EMAs after the closed 15m bar that STARTS at bar_start.  e12 = e26 = 1000 and signal 0, so a forming candle closing at 1000 + d has
    MACD - signal = 0.0638 x d  (a12 - a26 = 0.0798 of the move, x 0.8 after the signal's 0.2 share)."""
    r._base15["TEST"][bar_start] = _LiveMacd(last_start=bar_start, e12=1000.0, e26=1000.0, sig=0.0, gap=gap, atr=atr, state=None)


def _read(r, end_h, end_m, d, day=0):
    """The 5m bar closing at end_h:end_m, closing d points above the base EMAs (gap = 0.0638 x d)."""
    end = _t(end_h, end_m, day)
    c = Candle("TEST", "5m", end - timedelta(minutes=5), end, 1000.0 + d, 1000.0 + d, 1000.0 + d, 1000.0 + d, volume=1, closed=True)
    asyncio.run(r._early_entry(c))


def test_buys_at_the_first_5m_reading_beyond_k_atr_and_not_again_until_a_dip():
    paper, om, r, log = _runner()
    _base(r, _t(9, 15))
    _read(r, 9, 35, 1.0)                                   # forming bar 09:30-09:45 (base = the 09:15 bar): gap 0.064 <= tolerance 0.09 -> no buy
    assert not om.has_position("TEST", "sys3")
    _read(r, 9, 40, 1.6)                                   # gap 0.102 > 0.09 -> buy
    assert om.has_position("TEST", "sys3")
    assert "early entry" in [x[3] for x in log if x[0] == "BUY"][0]
    om_closed = len(om.closed_trades)
    asyncio.run(om.close_on_signal("TEST", Side.SELL, _t(9, 41), strategy_id="sys3"))
    assert len(om.closed_trades) == om_closed + 1
    _read(r, 9, 45, 2.0)                                   # still above, not re-armed -> no second buy
    assert not om.has_position("TEST", "sys3")
    _base(r, _t(9, 30))
    _read(r, 9, 50, -1.0)                                  # gap <= 0 re-arms
    _read(r, 9, 55, 2.0)
    assert om.has_position("TEST", "sys3")


def test_a_reading_inside_the_tolerance_band_waits_for_a_later_one():
    paper, om, r, log = _runner()
    _base(r, _t(9, 15))
    _read(r, 9, 35, 1.0)                                   # 0 < gap 0.064 <= 0.09 : no buy, still armed
    assert not om.has_position("TEST", "sys3")
    _read(r, 9, 40, 1.5)                                   # 0.096 > 0.09 : buys now
    assert om.has_position("TEST", "sys3")


def test_tolerance_is_the_larger_of_the_floor_and_k_times_atr():
    paper, om, r, log = _runner(k=0.09, floor=0.02)
    _base(r, _t(9, 15), atr=0.1)                           # k x ATR = 0.009 < floor 0.02 -> tolerance 0.02
    _read(r, 9, 35, 0.4)                                   # gap 0.0255 > 0.02 -> buys
    assert om.has_position("TEST", "sys3")
    paper2, om2, r2, _ = _runner(k=0.09, floor=0.02)
    _base(r2, _t(9, 15), atr=10.0)                         # k x ATR = 0.9 -> a gap of 0.0255 is nothing
    _read(r2, 9, 35, 0.4)
    assert not om2.has_position("TEST", "sys3")


def test_a_new_day_arms_only_if_the_last_close_was_at_or_below_the_signal_line():
    paper, om, r, log = _runner()
    _base(r, _t(15, 15, day=-1), gap=+0.5)                  # yesterday closed ABOVE the signal: the cross is not ours
    _read(r, 9, 20, 3.0, day=0)                             # first reading of the day is already far above -> no buy
    assert not om.has_position("TEST", "sys3")
    paper2, om2, r2, _ = _runner()
    _base(r2, _t(15, 15, day=-1), gap=-0.5)                 # yesterday closed below: armed
    _read(r2, 9, 20, 3.0, day=0)
    assert om2.has_position("TEST", "sys3")


def test_the_first_bucket_of_a_day_uses_the_previous_sessions_last_bar():
    paper, om, r, log = _runner()
    _base(r, _t(15, 15, day=-1), gap=-0.5)
    assert r._early_base("TEST", _t(9, 15)) is r._base15["TEST"][_t(15, 15, day=-1)]
    _base(r, _t(9, 15), gap=-0.1)
    assert r._early_base("TEST", _t(9, 30)) is r._base15["TEST"][_t(9, 15)]
    assert r._early_base("TEST", _t(9, 45)) is None        # the 09:30 bar has not closed (and no history to rebuild from)


def test_no_buy_from_a_15m_bar_closing_at_or_after_15_00():
    paper, om, r, log = _runner()
    _base(r, _t(14, 15), gap=-0.1)
    _read(r, 14, 40, 3.0)                                   # forming bar 14:30-14:45 -> closes 14:45 -> allowed
    assert om.has_position("TEST", "sys3")
    paper2, om2, r2, _ = _runner()
    _base(r2, _t(14, 30), gap=-0.1)
    _read(r2, 14, 50, 3.0)                                  # forming bar 14:45-15:00 -> closes 15:00 -> no buy
    assert not om2.has_position("TEST", "sys3")
    _base(r2, _t(14, 45), gap=+0.1)
    _read(r2, 15, 5, 3.0)                                   # and the armed flag was consumed by the blocked reading
    assert not om2.has_position("TEST", "sys3")


def test_native_cross_never_buys_in_early_mode_and_native_mode_still_does():
    from backend.execution import sizing
    feat = pd.DataFrame({"ts": [pd.Timestamp(_t(9, 15)), pd.Timestamp(_t(9, 30))], "macd": [0.4, 1.0], "macd_signal": [0.5, 0.5], "close": [1000.0, 1001.0],
                         "atr_14": [1.0, 1.0]})
    candle = Candle("TEST", "15m", _t(9, 30), _t(9, 45), 1001.0, 1001.0, 1001.0, 1001.0, volume=1, closed=True)
    ctx = sizing.SizeContext(hist_jump=None, atr=1.0, trend_score=None)
    for mode, expect in (("forming15_at_5m", False), ("native", True)):
        paper, om, r, log = _runner(mode)
        for tf in EXIT_TFS:
            r._fast_bull[("TEST", tf)] = True
        asyncio.run(r._mtf_candle(candle, "15m", feat, {"macd": 1.0, "signal": 0.5}, ctx))
        assert om.has_position("TEST", "sys3") is expect, mode


def test_an_early_buy_is_not_sold_by_the_15m_forced_check_at_the_same_instant():
    from backend.execution import sizing
    paper, om, r, log = _runner()
    _base(r, _t(9, 15), gap=-0.1)
    _read(r, 9, 45, 3.0)                                    # the 5m close at 09:45 (forming 09:30 bar) buys
    assert om.has_position("TEST", "sys3")
    for tf in EXIT_TFS:
        r._fast_bull[("TEST", tf)] = False                  # all four fast timeframes bearish
    feat = pd.DataFrame({"ts": [pd.Timestamp(_t(9, 15)), pd.Timestamp(_t(9, 30))], "macd": [0.4, 1.0], "macd_signal": [0.5, 0.5], "close": [1000.0, 1001.0],
                         "atr_14": [1.0, 1.0]})
    ctx = sizing.SizeContext(hist_jump=None, atr=1.0, trend_score=None)
    same_instant = Candle("TEST", "15m", _t(9, 30), _t(9, 45), 1.0, 1.0, 1.0, 1.0, volume=1, closed=True)
    asyncio.run(r._mtf_candle(same_instant, "15m", feat, {"macd": 1.0, "signal": 0.5}, ctx))
    assert om.has_position("TEST", "sys3"), "a position opened at this bar's close is judged from the next bar on"
    later = Candle("TEST", "15m", _t(9, 45), _t(10, 0), 1.0, 1.0, 1.0, 1.0, volume=1, closed=True)
    asyncio.run(r._mtf_candle(later, "15m", feat, {"macd": 1.0, "signal": 0.5}, ctx))
    assert not om.has_position("TEST", "sys3"), "the next bar's forced check sells it"


def _read10(r, end_h, end_m, d, day=0):
    """The 10m bar closing at end_h:end_m, closing d points above the base EMAs."""
    end = _t(end_h, end_m, day)
    c = Candle("TEST", "10m", end - timedelta(minutes=10), end, 1000.0 + d, 1000.0 + d, 1000.0 + d, 1000.0 + d, volume=1, closed=True)
    asyncio.run(r._early_entry(c))


def test_a_10m_bar_that_straddles_two_15m_bars_belongs_to_the_one_it_closes_in():
    paper, om, r, log = _runner("forming15_at_10m")
    _base(r, _t(9, 15))                                     # the closed 09:15 bar: the base of the forming 09:30 bar
    _read10(r, 9, 35, 3.0)                                  # the 09:25-09:35 bar starts in the 09:15 bar but closes inside 09:30-09:45
    assert om.has_position("TEST", "sys3")
    assert "10m close" in [x[3] for x in log if x[0] == "BUY"][0]


def test_10m_mode_reads_only_10m_bars_and_5m_mode_only_5m_bars():
    from backend.execution import sizing
    ctx = sizing.SizeContext(hist_jump=None, atr=1.0, trend_score=None)
    feat = pd.DataFrame({"ts": [pd.Timestamp(_t(9, 15)), pd.Timestamp(_t(9, 30))], "macd": [0.4, 1.0], "macd_signal": [0.5, 0.5], "close": [1000.0, 1001.0],
                         "atr_14": [1.0, 1.0]})
    for mode, tf, expect in (("forming15_at_10m", "5m", False), ("forming15_at_10m", "10m", True),
                             ("forming15_at_5m", "10m", False), ("forming15_at_5m", "5m", True)):
        paper, om, r, log = _runner(mode)
        _base(r, _t(9, 15))
        end = _t(9, 35)
        candle = Candle("TEST", tf, end - timedelta(minutes=int(tf[:-1])), end, 1003.0, 1003.0, 1003.0, 1003.0, volume=1, closed=True)
        asyncio.run(r._mtf_candle(candle, tf, feat, {"macd": 1.0, "signal": 0.5}, ctx))
        assert om.has_position("TEST", "sys3") is expect, (mode, tf)


def test_bad_configuration_is_refused():
    with pytest.raises(ValueError):
        _runner(mode="nonsense")
    with pytest.raises(ValueError):
        SimpleRunner(EventBus(), {"15m": []}, {}, _runner()[1], signal_mode="mtf_confirmed", require_history=False, mtf_entry_tfs=["1m", "3m"],
                     mtf_exit_tfs=EXIT_TFS, mtf_decision_tf="15m", mtf_entry_mode="forming15_at_5m")
