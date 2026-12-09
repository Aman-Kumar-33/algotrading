"""2026-11-29: Sys3 exit rule "all_bearish" (forced exit only), the per-system stock box (`stock_box_only`: empty box = nothing is bought) and
the manual start (`manual_start`: the process connects by itself but places no order until the user presses Start).

Run from second-system/:  python -m pytest tests -q
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_chart_history import ROOT  # noqa: E402

from backend.brokers.paper import PaperBroker  # noqa: E402
from backend.core.clock import IST  # noqa: E402
from backend.core.config import load_settings  # noqa: E402
from backend.core.events import EventBus  # noqa: E402
from backend.core.models import Mode  # noqa: E402
from backend.data import watchlist  # noqa: E402
from backend.execution import process_control as pc  # noqa: E402
from backend.execution.order_manager import OrderManager  # noqa: E402
from backend.execution.strategy_runner import SimpleRunner  # noqa: E402
from backend.notify import telegram as tg  # noqa: E402
from backend.risk.risk_manager import RiskLimits, RiskManager  # noqa: E402

EXIT_TFS = ["1m", "3m", "5m", "10m"]


@pytest.fixture(autouse=True)
def _no_telegram(monkeypatch):
    monkeypatch.setattr(tg, "notify", lambda *_: None)


def _settings(tmp_path, name="sys", extra_trading=""):
    p = tmp_path / f"{name}.yaml"
    nl = chr(10)
    text = nl.join([f"extends: {(ROOT / 'config' / 'settings.yaml').as_posix()}", "instance:", f"  name: {name}", "  history_peers: []",
                    "trading:", "  universe: nifty50", extra_trading.rstrip(nl), "paths:", f"  live_data: {(tmp_path / ('data_' + name)).as_posix()}",
                    f"  logs: {(tmp_path / 'logs').as_posix()}", ""])
    p.write_text(text, encoding="utf-8")
    return load_settings(p)


# ---------------------------------------------------------------------------------------------------------- the real configs
def test_the_three_systems_are_configured_as_requested():
    base = load_settings(ROOT / "config" / "settings.yaml")
    sys3 = load_settings(ROOT / "config" / "settings_sys3_exit4tf.yaml")
    sys5 = load_settings(ROOT / "config" / "settings_sys5_mfi_bounce.yaml")
    for s in (base, sys3, sys5):
        t = s.section("trading")
        assert t["manual_start"] is False                         # 2026-11-30: the 09:10 process trades by itself from 09:15 (no Start press)
        assert t["auto_start_time"] == "09:10" and t["trade_start"] == "09:15"
    assert watchlist.box_only(base) and watchlist.box_only(sys3) and not watchlist.box_only(sys5)
    assert not base.section("instance").get("follow") and not sys3.section("instance").get("follow")     # each has its OWN box
    t3 = sys3.section("trading")
    assert t3["signal_mode"] == "mtf_confirmed" and t3["mtf_exit_rule"] == "all_bearish_or_native" and t3["mtf_exit_instant"] is True
    assert t3["mtf_exit_tfs"] == EXIT_TFS and not t3.get("mtf_entry_tfs")                                 # entry = the native 15m cross


# ---------------------------------------------------------------------------------------------------------- stock box
def test_an_empty_or_unsaved_box_means_nothing_is_traded(tmp_path):
    s = _settings(tmp_path)
    assert watchlist.box_only(s)
    assert watchlist.active_symbols(s, "paper")[0] == []                  # never saved
    assert not watchlist.is_auto_mode(s, "paper") and not watchlist.ranks_stocks(s, "paper")
    watchlist.save(s, "paper", [])
    assert watchlist.active_symbols(s, "paper")[0] == []                  # saved empty: still nothing (not "the whole index")


def test_only_the_stocks_in_the_box_are_traded_and_trading_symbols_is_ignored(tmp_path):
    s = _settings(tmp_path)
    watchlist.save(s, "paper", watchlist.parse("tcs, reliance infy"))
    assert watchlist.active_symbols(s, "paper")[0] == ["TCS", "RELIANCE", "INFY"]
    (tmp_path / "x").mkdir()
    s2 = _settings(tmp_path / "x", extra_trading="  symbols: [SBIN]\n")
    assert watchlist.active_symbols(s2, "paper")[0] == []                 # the settings list does not feed a box-only system


def test_the_two_boxes_are_separate_and_sys5_still_trades_the_whole_universe(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    a, b = _settings(tmp_path / "a", "a"), _settings(tmp_path / "b", "b")
    watchlist.save(a, "paper", ["TCS"])
    assert watchlist.active_symbols(a, "paper")[0] == ["TCS"] and watchlist.active_symbols(b, "paper")[0] == []
    sys5 = load_settings(ROOT / "config" / "settings_sys5_mfi_bounce.yaml")
    real_load = watchlist.load                                            # the live fleet may have a saved pool in Sys5's box: test the config, not that file
    monkeypatch.setattr(watchlist, "load", lambda s, mode: None if s.paths.live_data == sys5.paths.live_data else real_load(s, mode))
    assert len(watchlist.active_symbols(sys5, "paper")[0]) >= 50


# ---------------------------------------------------------------------------------------------------------- manual start
def test_manual_start_arms_only_on_the_users_start_and_only_for_today(tmp_path, monkeypatch):
    s = _settings(tmp_path, extra_trading="  manual_start: true\n")      # the standby mode is still available; the real config has it off
    assert pc.manual_start(s, "paper") and not pc.manual_start(s, "live")
    assert not pc.is_armed(s, "paper") and pc.is_armed(s, "live")
    launched = []
    monkeypatch.setattr(pc, "_launch", lambda settings, mode, args: launched.append(args) or {"running": True})
    pc.start(s, "paper")                                                   # the automatic start (09:10): connects, does NOT arm
    assert launched and not pc.is_armed(s, "paper")
    assert pc.status(s, "paper")["armed"] is False and pc.status(s, "paper")["manual_start"] is True
    pc.start(s, "paper", arm_now=True)                                     # the user's Start button
    assert pc.is_armed(s, "paper") and pc.status(s, "paper")["armed"] is True
    path = pc._armed_path(s, "paper")
    path.write_text(json.dumps({"date": (datetime.now(IST) - timedelta(days=1)).date().isoformat()}), encoding="utf-8")
    assert not pc.is_armed(s, "paper")                                     # yesterday's Start does not count
    pc.arm(s, "paper")
    pc.stop(s, "paper")
    assert not pc.is_armed(s, "paper")                                     # Stop disarms


def test_with_manual_start_off_everything_is_armed(tmp_path):
    (tmp_path / "m").mkdir()
    s = _settings(tmp_path / "m", extra_trading="  manual_start: false\n")
    assert pc.is_armed(s, "paper")


# ---------------------------------------------------------------------------------------------------------- the runner
def _runner(rule="all_bearish", instant=True, armed=None):
    bus = EventBus()
    paper = PaperBroker(bus, starting_cash=1_000_000)
    om = OrderManager(paper, RiskManager(RiskLimits(capital=1_000_000)), mode=Mode.PAPER, profit_lock_stop=False, trail_stop=False)
    log: list[tuple] = []
    runner = SimpleRunner(bus, {"15m": []}, {}, om, capital=1_000_000, signal_mode="mtf_confirmed", require_history=False, unlimited_cash=True,
                          signal_sink=lambda sig, status, why: log.append((sig.side.value, status, why, sig.reason)),
                          mtf_entry_tfs=None, mtf_exit_tfs=EXIT_TFS, mtf_decision_tf="15m", mtf_strategy_id="sys3",
                          mtf_exit_rule=rule, mtf_exit_instant=instant, armed=armed)
    paper.set_price("TEST", 1000.0)
    return om, runner, log


class _C:
    def __init__(self, start, end, close=1000.0):
        self.symbol, self.start, self.end, self.close, self.timeframe = "TEST", start, end, close, "15m"


def _feat(macd, sig, prev_macd=None, prev_sig=None):
    rows = ([{"ts": pd.Timestamp("2026-11-02 09:15", tz=IST), "macd": prev_macd, "macd_signal": prev_sig, "atr_14": 1.0}] if prev_macd is not None else [])
    rows.append({"ts": pd.Timestamp("2026-11-02 09:30", tz=IST), "macd": macd, "macd_signal": sig, "atr_14": 1.0})
    return pd.DataFrame(rows)


def _ctx():
    from backend.execution import sizing
    return sizing.SizeContext(hist_jump=None, atr=1.0, trend_score=None)


def _bar15(minute):
    start = datetime(2026, 11, 2, 9, 15, tzinfo=IST) + timedelta(minutes=minute)
    return _C(start, start + timedelta(minutes=15))


def _decide(runner, minute, macd, sig, prev=None):
    f = _feat(macd, sig, *(prev or (None, None)))
    asyncio.run(runner._mtf_candle(_bar15(minute), "15m", f, {"macd": macd, "signal": sig}, _ctx()))


def _fast(runner, **st):
    for tf in EXIT_TFS:
        if tf in st:
            runner._fast_bull[("TEST", tf)] = st[tf]


def _buy(runner):
    _fast(runner, **{"1m": True, "3m": True, "5m": True, "10m": True})
    _decide(runner, 0, 1.0, 0.5, prev=(0.4, 0.5))


def test_all_bearish_never_sells_on_the_15m_macd_alone():
    om, runner, log = _runner()
    _buy(runner)
    assert om.has_position("TEST", "sys3")
    _decide(runner, 15, 0.3, 0.5, prev=(1.0, 0.5))                         # the 15m MACD is below its signal ...
    _decide(runner, 30, 0.2, 0.5, prev=(0.3, 0.5))
    assert om.has_position("TEST", "sys3"), "the native 15m exit must be gone: fast timeframes are still bullish"
    assert not [x for x in log if x[0] == "SELL"]


def test_all_bearish_still_sells_when_all_four_fast_timeframes_are_bearish_on_a_15m_bar():
    om, runner, log = _runner(instant=False)
    _buy(runner)
    _fast(runner, **{"1m": False, "3m": False, "5m": False, "10m": False})
    _decide(runner, 15, 1.2, 0.5, prev=(1.0, 0.5))
    assert not om.has_position("TEST", "sys3")
    assert "forced exit" in [x for x in log if x[0] == "SELL"][0][3]


def test_all_bearish_sells_instantly_on_the_last_fast_bar_and_not_before_it():
    om, runner, log = _runner()
    _buy(runner)
    for tf in ("1m", "3m", "5m"):
        _fast(runner, **{tf: False})

    def close_fast(tf, hh, mm, macd, sig=0.5):
        end = datetime(2026, 11, 2, hh, mm, tzinfo=IST)
        mins = {"1m": 1, "3m": 3, "5m": 5, "10m": 10}[tf]
        c = _C(end - timedelta(minutes=mins), end)
        f = pd.DataFrame([{"ts": pd.Timestamp(c.start), "macd": macd, "macd_signal": sig, "atr_14": 1.0}])
        asyncio.run(runner._mtf_candle(c, tf, f, {"macd": macd, "signal": sig}, _ctx()))

    close_fast("10m", 9, 40, macd=0.9)                                     # 10m still bullish -> hold
    assert om.has_position("TEST", "sys3")
    close_fast("10m", 9, 50, macd=0.1)                                     # the last of the four turns bearish -> sold at once, mid-15m-bar
    assert not om.has_position("TEST", "sys3")
    assert "instant forced exit" in [x for x in log if x[0] == "SELL"][0][3]


def test_a_timeframe_without_a_closed_bar_never_counts_as_bearish_under_all_bearish():
    om, runner, _ = _runner(instant=False)
    _buy(runner)
    runner._fast_bull.pop(("TEST", "10m"))
    _fast(runner, **{"1m": False, "3m": False, "5m": False})
    _decide(runner, 15, 1.2, 0.5, prev=(1.0, 0.5))
    assert om.has_position("TEST", "sys3")


def test_instant_exit_is_allowed_with_all_bearish_and_the_unknown_rule_is_still_refused():
    _runner(rule="all_bearish", instant=True)
    with pytest.raises(ValueError):
        _runner(rule="any_not_bullish", instant=True)
    with pytest.raises(ValueError):
        _runner(rule="nonsense")


def test_standby_places_no_order_then_trades_once_started():
    state = {"armed": False}
    om, runner, log = _runner(armed=lambda: state["armed"])
    _buy(runner)
    assert not om.has_position("TEST", "sys3")                              # the cross was seen but Start was not pressed
    assert log and log[-1][0] == "BUY" and log[-1][1] == "REJECTED" and "standby" in log[-1][2]
    state["armed"] = True
    runner._armed_at = float("-inf")                                       # (the 1 s read cache)
    _decide(runner, 30, 1.0, 0.5, prev=(0.4, 0.5))
    assert om.has_position("TEST", "sys3")


def test_standby_also_holds_back_exits_and_resumes_them_after_start():
    state = {"armed": True}
    om, runner, log = _runner(armed=lambda: state["armed"])
    _buy(runner)
    assert om.has_position("TEST", "sys3")
    state["armed"] = False
    runner._armed_at = float("-inf")
    _fast(runner, **{"1m": False, "3m": False, "5m": False, "10m": False})
    _decide(runner, 15, 1.2, 0.5, prev=(1.0, 0.5))
    assert om.has_position("TEST", "sys3")                                  # forced exit seen, but no order while on standby
    state["armed"] = True
    runner._armed_at = float("-inf")
    _decide(runner, 30, 1.2, 0.5, prev=(1.2, 0.5))                          # level check: the next bar after Start sells
    assert not om.has_position("TEST", "sys3")


def test_an_unreadable_armed_state_is_treated_as_standby_never_as_trading():
    def boom():
        raise OSError("disk")
    om, runner, _ = _runner(armed=boom)
    assert runner.is_armed() is False
