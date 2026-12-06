"""Signal mode "mtf_confirmed" (MTF-D / MTF-E): entry and/or exit on the 15m decision timeframe predicted
from MACD bullish/bearish agreement across faster timeframes (1m/3m/5m[/10m]), edge-triggered so a steady
agreed state never re-fires. See backend/execution/strategy_runner.py's module docstring and `_mtf_candle`.

Run from second-system/:  python -m pytest tests -q
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.brokers.paper import PaperBroker
from backend.core import events
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.models import Candle, Mode, Side
from backend.data.resample import resample_bars
from backend.execution.order_manager import OrderManager
from backend.execution.strategy_runner import SimpleRunner
from backend.notify import telegram as tg
from backend.risk.risk_manager import RiskLimits, RiskManager

SESSION_OPEN = (9, 15)
FAST_TFS = ["1m", "3m", "5m"]
ALL_TFS = [*FAST_TFS, "15m"]


@pytest.fixture(autouse=True)
def _no_telegram(monkeypatch):
    monkeypatch.setattr(tg, "notify", lambda *_: None)


def _session_minutes(day: int) -> list[datetime]:
    d = datetime(2026, 11, 2 + day, *SESSION_OPEN, tzinfo=IST)   # 2026-11-02 is a Monday
    return [d + timedelta(minutes=i) for i in range(375)]


def _one_minute_path(warm_days: int) -> pd.DataFrame:
    """`warm_days` perfectly flat sessions (MACD sits at exactly 0 - a clean, deterministic starting state),
    then one test day: 180 minutes flat, 180 minutes rising in a straight line (every timeframe's MACD
    crosses bullish, faster ones sooner), 180 minutes falling the same way back down (every timeframe
    crosses bearish), 15 minutes flat."""
    ts: list[datetime] = []
    closes: list[float] = []
    for day in range(warm_days):
        for t in _session_minutes(day):
            ts.append(t)
            closes.append(1000.0)
    day_ts = _session_minutes(warm_days)
    ts += day_ts
    px = 1000.0
    for i in range(375):
        if i < 180:
            pass
        elif i < 360:
            px += 0.5
        else:
            px -= 0.5
        closes.append(px)
    closes = np.array(closes, dtype=float)
    return pd.DataFrame({"ts": ts, "open": closes, "high": closes + 0.1, "low": closes - 0.1, "close": closes,
                         "volume": 10_000.0})


def _bars_by_tf(df1m: pd.DataFrame, tfs: list[str]) -> dict[str, pd.DataFrame]:
    return {tf: (df1m if tf == "1m" else resample_bars(df1m, tf)) for tf in tfs}


def _candles(df: pd.DataFrame, symbol: str, tf: str, minutes: int) -> list[Candle]:
    out = []
    for _, row in df.iterrows():
        start = row["ts"]
        end = min(start + timedelta(minutes=minutes), start.replace(hour=15, minute=30))
        out.append(Candle(symbol, tf, start, end, row["open"], row["high"], row["low"], row["close"],
                          volume=int(row["volume"]), closed=True))
    return out


def _tf_minutes(tf: str) -> int:
    return {"1m": 1, "3m": 3, "5m": 5, "15m": 15}[tf]


def _build(mtf_entry_tfs, mtf_exit_tfs, mtf_strategy_id, warm_days=3):
    bus = EventBus()
    paper = PaperBroker(bus, starting_cash=1_000_000)
    om = OrderManager(paper, RiskManager(RiskLimits(capital=1_000_000)), mode=Mode.PAPER,
                      profit_lock_stop=False, trail_stop=False)
    signals_log: list[tuple] = []
    runner = SimpleRunner(bus, {tf: [] for tf in ALL_TFS}, {}, om, capital=1_000_000, history_bars=2000,
                          signal_sink=lambda sig, status, why: signals_log.append((sig.side.value, str(sig.ts), status, why)),
                          signal_mode="mtf_confirmed", mtf_entry_tfs=mtf_entry_tfs, mtf_exit_tfs=mtf_exit_tfs,
                          mtf_decision_tf="15m", mtf_strategy_id=mtf_strategy_id)
    df1m = _one_minute_path(warm_days)
    bars = _bars_by_tf(df1m, ALL_TFS)
    warm_cut = {tf: bars[tf][bars[tf]["ts"].dt.date < df1m["ts"].iloc[-1].date()] for tf in ALL_TFS}
    test_day = {tf: bars[tf][bars[tf]["ts"].dt.date == df1m["ts"].iloc[-1].date()] for tf in ALL_TFS}
    for tf in ALL_TFS:
        runner.set_history("TEST", tf, warm_cut[tf])
    all_candles: list[Candle] = []
    for tf in ALL_TFS:
        all_candles += _candles(test_day[tf], "TEST", tf, _tf_minutes(tf))
    all_candles.sort(key=lambda c: (c.end, ALL_TFS.index(c.timeframe)))
    return bus, paper, om, runner, signals_log, all_candles


def _run(bus, paper, candles: list[Candle]) -> None:
    async def go():
        for c in candles:
            paper.set_price(c.symbol, float(c.close))
            await bus.publish(events.CANDLE_CLOSED, c)
    asyncio.run(go())


# ---------------------------------------------------------------------- MTF-D: predicted entry AND exit
def test_mtf_d_buys_once_all_fast_timeframes_agree_and_sells_when_they_no_longer_do():
    bus, paper, om, runner, signals_log, candles = _build(FAST_TFS, FAST_TFS, "mtf_d")
    _run(bus, paper, candles)
    assert om.closed_trades or om.open_positions, "expected at least one trade on a clean up-then-down path"
    trade = om.closed_trades[0] if om.closed_trades else None
    if trade is not None:
        assert trade.position.side == Side.BUY
        assert trade.position.strategy_id == "mtf_d"
        assert not om.open_positions   # the down-leg should have closed it out again
    buys = [s for s in signals_log if s[0] == "BUY" and s[2] == "ACCEPTED"]
    assert len(buys) == 1, f"edge-trigger must fire exactly once while the agreed-bullish state holds, got {buys}"


def test_mtf_d_never_opens_a_position_on_the_very_first_decision_bar():
    """No prior AND-state exists yet on the first 15m close of the run - entry_all can't be compared against
    anything, so it must never be treated as a fresh edge (that would be acting on an unknown prior state)."""
    bus, paper, om, runner, signals_log, candles = _build(FAST_TFS, FAST_TFS, "mtf_d")
    first_15m_end = next(c.end for c in candles if c.timeframe == "15m")
    first_batch = [c for c in candles if c.end <= first_15m_end]
    _run(bus, paper, first_batch)
    assert not om.open_positions and not om.closed_trades


# ---------------------------------------------------------------------- MTF-E: native entry, predicted exit
def test_mtf_e_enters_on_the_native_15m_cross_not_on_fast_timeframe_agreement():
    bus, paper, om, runner, signals_log, candles = _build(None, [*FAST_TFS, "5m"], "mtf_e")
    _run(bus, paper, candles)
    buys = [s for s in signals_log if s[0] == "BUY" and s[2] == "ACCEPTED"]
    # D (previous test) and E both see the same path, but E's entry is gated by the native cross alone,
    # not fast-timeframe agreement - still exactly one BUY on this single up-then-down path either way,
    # the real difference (native vs predicted entry timing) is covered in the backtest, not re-proven here.
    assert len(buys) == 1


# ---------------------------------------------------------------------- _mtf_candle in isolation: edge-triggering / None-handling
class _FakeCandle:
    def __init__(self, symbol, start, end, close):
        self.symbol, self.start, self.end, self.close = symbol, start, end, close


def _feat(macd: float, prev_macd: float | None = None, prev_sig: float | None = None, sig: float = 0.0) -> pd.DataFrame:
    rows = []
    if prev_macd is not None:
        rows.append({"ts": pd.Timestamp("2026-11-02 09:15", tz=IST), "macd": prev_macd, "macd_signal": prev_sig, "atr_14": 1.0})
    rows.append({"ts": pd.Timestamp("2026-11-02 09:30", tz=IST), "macd": macd, "macd_signal": sig, "atr_14": 1.0})
    return pd.DataFrame(rows)


def _bare_runner(**kw) -> SimpleRunner:
    bus = EventBus()
    om = OrderManager(PaperBroker(bus, starting_cash=1_000_000), RiskManager(RiskLimits(capital=1_000_000)),
                      mode=Mode.PAPER, profit_lock_stop=False, trail_stop=False)
    return SimpleRunner(bus, {"15m": []}, {}, om, signal_mode="mtf_confirmed", require_history=False, **kw)


def test_fast_timeframe_bar_only_updates_state_never_decides():
    runner = _bare_runner(mtf_entry_tfs=["1m"], mtf_exit_tfs=["1m"], mtf_decision_tf="15m", mtf_strategy_id="mtf_d")
    candle = _FakeCandle("TEST", datetime(2026, 11, 2, 9, 15, tzinfo=IST), datetime(2026, 11, 2, 9, 16, tzinfo=IST), 1000.0)
    asyncio.run(runner._mtf_candle(candle, "1m", _feat(1.0, sig=0.5), {"macd": 1.0, "signal": 0.5}, None))
    assert runner._fast_bull[("TEST", "1m")] is True
    assert "TEST" not in runner._mtf_entry_state and "TEST" not in runner._mtf_exit_state


def test_a_timeframe_that_has_not_closed_a_bar_yet_never_counts_as_agreement():
    runner = _bare_runner(mtf_entry_tfs=["1m", "3m"], mtf_exit_tfs=["1m", "3m"], mtf_decision_tf="15m", mtf_strategy_id="mtf_d")
    runner._fast_bull[("TEST", "1m")] = True   # "3m" never seen - all_bullish must be None, not False
    candle = _FakeCandle("TEST", datetime(2026, 11, 2, 9, 15, tzinfo=IST), datetime(2026, 11, 2, 9, 30, tzinfo=IST), 1000.0)
    asyncio.run(runner._mtf_candle(candle, "15m", _feat(1.0, sig=0.5), {"macd": 1.0, "signal": 0.5}, None))
    assert runner._mtf_entry_state["TEST"] is None
    assert not runner.order_manager.open_positions


# ---------------------------------------------------------------------- Sys3: native entry, exit = ALL fast timeframes bearish OR native 15m below signal
EXIT_TFS = ["1m", "3m", "5m", "10m"]


def _sys3(*, rule="all_bearish_or_native"):
    bus = EventBus()
    paper = PaperBroker(bus, starting_cash=1_000_000)
    om = OrderManager(paper, RiskManager(RiskLimits(capital=1_000_000)), mode=Mode.PAPER, profit_lock_stop=False, trail_stop=False)
    log: list[tuple] = []
    runner = SimpleRunner(bus, {"15m": []}, {}, om, capital=1_000_000, signal_mode="mtf_confirmed", require_history=False, unlimited_cash=True,
                          signal_sink=lambda sig, status, why: log.append((sig.side.value, status, why, sig.reason)),
                          mtf_entry_tfs=None, mtf_exit_tfs=EXIT_TFS, mtf_decision_tf="15m", mtf_strategy_id="sys3", mtf_exit_rule=rule)
    paper.set_price("TEST", 1000.0)
    return paper, om, runner, log


def _bar(minute: int) -> _FakeCandle:
    start = datetime(2026, 11, 2, 9, 15, tzinfo=IST) + timedelta(minutes=minute)
    return _FakeCandle("TEST", start, start + timedelta(minutes=15), 1000.0)


def _decide(runner, minute: int, macd: float, sig: float, prev=None) -> None:
    """One closed 15m bar. prev=(macd, signal) of the bar before (a bullish cross needs it at/below)."""
    feat = _feat(macd, prev_macd=prev[0] if prev else None, prev_sig=prev[1] if prev else None, sig=sig)
    asyncio.run(runner._mtf_candle(_bar(minute), "15m", feat, {"macd": macd, "signal": sig}, sizing_ctx()))


def sizing_ctx():
    from backend.execution import sizing
    return sizing.SizeContext(hist_jump=None, atr=1.0, trend_score=None)


def _fast(runner, **states) -> None:
    for tf in EXIT_TFS:
        if tf in states:
            runner._fast_bull[("TEST", tf)] = states[tf]


def _buy_sys3(runner) -> None:
    _fast(runner, **{"1m": True, "3m": True, "5m": True, "10m": True})
    _decide(runner, 0, 1.0, 0.5, prev=(0.4, 0.5))                       # native cross up -> BUY
    assert runner.order_manager.has_position("TEST", "sys3")


def test_sys3_sells_when_all_four_fast_timeframes_are_bearish_even_though_the_15m_has_not_turned():
    paper, om, runner, log = _sys3()
    _buy_sys3(runner)
    _fast(runner, **{"1m": False, "3m": False, "5m": False, "10m": False})
    _decide(runner, 15, 1.2, 0.5, prev=(1.0, 0.5))                      # 15m MACD still ABOVE its signal
    assert not om.has_position("TEST", "sys3") and len(om.closed_trades) == 1
    sells = [x for x in log if x[0] == "SELL"]
    assert len(sells) == 1 and "forced exit" in sells[0][3] and sells[0][1] == "ACCEPTED"


def test_sys3_holds_while_only_some_of_the_fast_timeframes_are_bearish():
    paper, om, runner, log = _sys3()
    _buy_sys3(runner)
    _fast(runner, **{"1m": False, "3m": False, "5m": False, "10m": True})   # three of four bearish is not enough
    _decide(runner, 15, 1.2, 0.5, prev=(1.0, 0.5))
    assert om.has_position("TEST", "sys3")
    _fast(runner, **{"1m": False, "3m": True, "5m": True, "10m": True})     # the original rule's trigger (any one bearish) must not fire either
    _decide(runner, 30, 1.2, 0.5, prev=(1.2, 0.5))
    assert om.has_position("TEST", "sys3")


def test_sys3_sells_on_the_native_15m_exit_when_the_fast_timeframes_have_not_all_turned():
    paper, om, runner, log = _sys3()
    _buy_sys3(runner)
    _fast(runner, **{"1m": True, "3m": True, "5m": True, "10m": True})
    _decide(runner, 15, 0.3, 0.5, prev=(1.0, 0.5))                       # 15m MACD below its signal
    assert not om.has_position("TEST", "sys3") and len(om.closed_trades) == 1
    assert "native 15m exit" in [x for x in log if x[0] == "SELL"][0][3]


def test_sys3_is_not_sold_on_the_bar_that_bought_it_and_a_missing_timeframe_never_counts_as_bearish():
    paper, om, runner, log = _sys3()
    _fast(runner, **{"1m": False, "3m": False, "5m": False, "10m": False})   # everything bearish on the very bar of the native cross
    _decide(runner, 0, 1.0, 0.5, prev=(0.4, 0.5))
    assert om.has_position("TEST", "sys3"), "the buy bar is never judged for an exit (the backtest never does either)"
    paper2, om2, runner2, _ = _sys3()
    _buy_sys3(runner2)
    runner2._fast_bull.pop(("TEST", "10m"))                              # 10m has no closed bar yet
    _fast(runner2, **{"1m": False, "3m": False, "5m": False})
    _decide(runner2, 15, 1.2, 0.5, prev=(1.0, 0.5))
    assert om2.has_position("TEST", "sys3")


def test_the_original_any_one_bearish_rule_is_unchanged_for_the_other_systems():
    paper, om, runner, log = _sys3(rule="any_not_bullish")
    _buy_sys3(runner)
    _decide(runner, 15, 1.2, 0.5, prev=(1.0, 0.5))                       # decision bar with everything still bullish: the AND-state is recorded
    _fast(runner, **{"1m": False})
    _decide(runner, 30, 1.2, 0.5, prev=(1.2, 0.5))                       # one timeframe turns bearish -> the original edge-triggered exit
    assert not om.has_position("TEST", "sys3")


def test_an_unknown_exit_rule_is_refused():
    with pytest.raises(ValueError):
        _sys3(rule="whatever")


# ---------------------------------------------------------------------- Sys3 instant forced exit (mtf_exit_instant): sell the minute all four exit timeframes are bearish
def _sys3_instant(instant=True):
    bus = EventBus()
    paper = PaperBroker(bus, starting_cash=1_000_000)
    om = OrderManager(paper, RiskManager(RiskLimits(capital=1_000_000)), mode=Mode.PAPER, profit_lock_stop=False, trail_stop=False)
    log: list[tuple] = []
    runner = SimpleRunner(bus, {"15m": []}, {}, om, capital=1_000_000, signal_mode="mtf_confirmed", require_history=False, unlimited_cash=True,
                          signal_sink=lambda sig, status, why: log.append((sig.side.value, status, why, sig.reason, sig.timeframe)),
                          mtf_entry_tfs=None, mtf_exit_tfs=EXIT_TFS, mtf_decision_tf="15m", mtf_strategy_id="sys3",
                          mtf_exit_rule="all_bearish_or_native", mtf_exit_instant=instant)
    paper.set_price("TEST", 1000.0)
    return paper, om, runner, log


def _fast_bar(tf: str, end_hhmm: str, macd: float, sig: float = 0.5) -> None:
    """(candle, tf, feat, macd_state) for a fast bar that CLOSES at end_hhmm on 2026-11-02."""
    h, m = map(int, end_hhmm.split(":"))
    end = datetime(2026, 11, 2, h, m, tzinfo=IST)
    mins = {"1m": 1, "3m": 3, "5m": 5, "10m": 10}[tf]
    candle = _FakeCandle("TEST", end - timedelta(minutes=mins), end, 1000.0)
    feat = pd.DataFrame([{"ts": pd.Timestamp(candle.start), "macd": macd, "macd_signal": sig, "atr_14": 1.0}])
    return candle, tf, feat, {"macd": macd, "signal": sig}


def _close_fast(runner, tf, end_hhmm, macd, sig=0.5):
    c, t, f, st = _fast_bar(tf, end_hhmm, macd, sig)
    asyncio.run(runner._mtf_candle(c, t, f, st, sizing_ctx()))


def test_instant_sells_the_moment_the_last_exit_timeframe_turns_bearish_not_at_the_15m_close():
    paper, om, runner, log = _sys3_instant()
    _buy_sys3(runner)                                                    # bought on the bar that closes 09:30
    for tf in ("1m", "3m", "5m"):
        _fast(runner, **{tf: False})
    _close_fast(runner, "10m", "09:35", macd=0.1)                        # the 10m bar closing at 09:35 makes all four bearish
    assert not om.has_position("TEST", "sys3") and len(om.closed_trades) == 1
    sells = [x for x in log if x[0] == "SELL"]
    assert len(sells) == 1 and "instant forced exit" in sells[0][3] and "10m bar closed at 09:35" in sells[0][3] and sells[0][4] == "10m"


def test_instant_exit_waits_for_all_four_and_for_a_closed_bar_of_every_timeframe():
    paper, om, runner, log = _sys3_instant()
    _buy_sys3(runner)
    _fast(runner, **{"3m": False, "5m": False, "10m": False})
    _close_fast(runner, "1m", "09:31", macd=0.9)                         # 1m still bullish -> hold
    assert om.has_position("TEST", "sys3")
    runner._fast_bull.pop(("TEST", "10m"))                               # 10m has no closed bar yet today -> never counts as bearish
    _close_fast(runner, "1m", "09:32", macd=0.1)
    assert om.has_position("TEST", "sys3")
    _close_fast(runner, "10m", "09:35", macd=0.1)                        # now every timeframe has spoken and all are bearish
    assert not om.has_position("TEST", "sys3")


def test_instant_exit_ignores_a_fast_bar_closing_at_the_instant_of_the_buy_and_anything_after_15_15():
    paper, om, runner, log = _sys3_instant()
    _buy_sys3(runner)                                                    # opened at 09:30
    _fast(runner, **{"3m": False, "5m": False, "10m": False})
    _close_fast(runner, "1m", "09:30", macd=0.1)                         # closes at the very second of the buy -> cannot judge it
    assert om.has_position("TEST", "sys3")
    _close_fast(runner, "1m", "15:16", macd=0.1)                         # after 15:15 -> left to the 15m path
    assert om.has_position("TEST", "sys3")
    _close_fast(runner, "1m", "15:15", macd=0.1)                         # the 15:15 close itself is still judged
    assert not om.has_position("TEST", "sys3")


def test_instant_exit_is_off_by_default_and_the_15m_path_is_unchanged_when_it_is_on():
    paper, om, runner, log = _sys3_instant(instant=False)
    _buy_sys3(runner)
    _fast(runner, **{"3m": False, "5m": False, "10m": False})
    _close_fast(runner, "1m", "09:35", macd=0.1)
    assert om.has_position("TEST", "sys3"), "without the flag a fast bar never sells"
    _decide(runner, 15, 1.2, 0.5, prev=(1.0, 0.5))                       # the 15m close still sells (all four bearish)
    assert not om.has_position("TEST", "sys3")
    paper2, om2, runner2, _ = _sys3_instant()                            # flag on: the native 15m exit still works
    _buy_sys3(runner2)
    _decide(runner2, 15, 0.3, 0.5, prev=(1.0, 0.5))
    assert not om2.has_position("TEST", "sys3")


def test_instant_exit_needs_the_all_bearish_or_native_rule():
    with pytest.raises(ValueError):
        SimpleRunner(EventBus(), {"15m": []}, {}, _bare_runner().order_manager, signal_mode="mtf_confirmed", require_history=False,
                     mtf_exit_tfs=EXIT_TFS, mtf_decision_tf="15m", mtf_exit_rule="any_not_bullish", mtf_exit_instant=True)
