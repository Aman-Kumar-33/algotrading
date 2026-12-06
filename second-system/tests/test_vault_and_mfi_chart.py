"""The MFI chart of the mflow system, the Strategy Vault / Stocks analytics, and the retried Angel login."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.analytics import dashboard_data as dd
from backend.analytics import vault
from backend.brokers.angel import AngelLoginError, AngelOneAdapter
from backend.core.config import ROOT, load_settings
from backend.core.models import Side
from backend.strategies.intraday.mfi_bounce import MfiBounce, mfi_bounce_triggers, mfi_tolerance


def _bars(n=300, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 + 12 * np.sin(np.arange(n) / 7.0) + rng.normal(0, 0.4, n)      # swings, so the MFI really crosses 20 and 80
    ts = pd.date_range("2026-10-01 09:15", periods=n, freq="15min", tz="Asia/Kolkata").astype(str)
    return pd.DataFrame({"ts": ts, "open": close, "high": close + 1, "low": close - 1, "close": close,
                         "volume": rng.integers(1_000, 50_000, n)})


def test_only_the_mflow_system_draws_the_mfi_and_the_others_keep_their_macd():
    cfg = lambda name: load_settings(ROOT / "config" / name)
    assert dd.chart_indicator(cfg("settings_sys5_mfi_bounce.yaml")) == "mfi"
    for name in ("settings.yaml", "settings_sys3_exit4tf.yaml"):
        assert dd.chart_indicator(cfg(name)) == "macd"


def test_the_mfi_overlay_carries_mfi_values_and_the_signals_the_strategy_trades_on():
    df = _bars()
    out = dd.mfi_overlay(df, 200)
    assert len(out["candles"]) == 200 and out["levels"] == {"oversold": 20.0, "overbought": 80.0}
    assert all(0 <= r["mfi"] <= 100 for r in out["mfi"]) and "macd" not in out
    from backend.features.indicators import mfi
    values = mfi(df["high"], df["low"], df["close"], df["volume"], 14).to_numpy()
    want = mfi_bounce_triggers(values, mfi_tolerance(pd.Series(values), 20), 20.0, 80.0, include_last_bar=True)
    start = len(df) - 200
    assert [(s["ts"], s["side"]) for s in out["signals"]] == [(df["ts"].iloc[i], side.value) for i, side, _x in want if i >= start]
    assert out["signals"], "the synthetic series should fire at least one MFI signal"
    sides = [s["side"] for s in out["signals"]]
    assert sides[0] == "BUY" and all(a != b for a, b in zip(sides, sides[1:]))      # long only: BUY, SELL, BUY ...


def test_the_strategys_orders_are_the_chart_signals_one_candle_later():
    df = _bars(seed=5)
    from backend.features.indicators import mfi
    df = df.assign(mfi_14=mfi(df["high"], df["low"], df["close"], df["volume"], 14), atr_14=1.0)
    df["ts"] = pd.to_datetime(df["ts"])
    from backend.strategies.base import StrategyContext
    sigs = MfiBounce().generate_signals(StrategyContext(symbol="X", timeframe="15m", df=df))
    trig = mfi_bounce_triggers(df["mfi_14"].to_numpy(), mfi_tolerance(df["mfi_14"], 20), 20.0, 80.0)
    assert [s.ts for s in sigs] == [df["ts"].iloc[i + 1] for i, _s, _e in trig] and sigs


def test_trade_analytics_curves_and_drawdown():
    df = pd.DataFrame({"symbol": ["A", "B", "A", "C"], "strategy_id": "s", "horizon": "INTRADAY", "side": "BUY", "qty": 10,
                       "entry_ts": "2026-11-20T10:00:00+05:30", "entry_price": 100.0, "exit_ts": ["2026-11-20T11:00:00+05:30", "2026-11-20T12:00:00+05:30",
                                                                                              "2026-11-23T10:00:00+05:30", "2026-11-23T11:00:00+05:30"],
                       "exit_price": 101.0, "stop_loss": 90.0, "pnl_gross": [100.0, -50.0, -200.0, 30.0], "costs": 10.0,
                       "pnl_net": [90.0, -60.0, -210.0, 20.0], "r_multiple": 0.5, "exit_reason": "SIGNAL"})
    out = vault.analyze(vault._enrich(df), 1_000_000.0)
    assert out["summary"]["trades"] == 4 and out["summary"]["net_pnl"] == pytest.approx(-160.0)
    assert out["summary"]["max_drawdown"] == pytest.approx(-270.0)          # +90 peak -> -180 after the third trade = a 270 fall
    assert [e["net"] for e in out["equity"]] == pytest.approx([90, 30, -180, -160])
    assert [d["day"] for d in out["daily"]] == ["2026-11-20", "2026-11-23"] and out["daily"][-1]["cumulative"] == pytest.approx(-160.0)
    assert {r["symbol"]: r["trades"] for r in out["by_symbol"]} == {"A": 2, "B": 1, "C": 1}
    assert out["extra"]["wins"] == 2 and out["extra"]["max_loss_streak"] == 2 and sum(h["count"] for h in out["hist"]) == 4
    import json
    json.dumps(vault._clean(out), allow_nan=False)                           # strict JSON: no NaN/inf reaches the browser


def test_analytics_of_a_system_without_trades_is_empty_but_well_formed():
    out = vault.analyze(vault._enrich(pd.DataFrame(columns=["symbol", "strategy_id", "horizon", "side", "qty", "entry_ts", "entry_price", "exit_ts",
                                                            "exit_price", "stop_loss", "pnl_gross", "costs", "pnl_net", "r_multiple", "exit_reason"])), 1e6)
    assert out["equity"] == [] and out["trades"] == [] and out["summary"]["trades"] == 0


class _FakeClient:
    def __init__(self, fail_times):
        self.fail_times, self.calls = fail_times, 0

    def generateSession(self, *_a):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("Access denied because of exceeding access rate")
        return {"status": True, "data": {"jwtToken": "j"}}


def _adapter(client):
    from backend.core.events import EventBus
    return AngelOneAdapter(EventBus(), "k", "c", "p", "JBSWY3DPEHPK3PXP", client=client)


def test_login_is_retried_when_angels_rate_limiter_refuses():
    waits = []
    client = _FakeClient(fail_times=2)
    assert _adapter(client).login_with_retry(sleep=waits.append) == {"jwtToken": "j"}
    assert client.calls == 3 and len(waits) == 2 and waits[0] < waits[1]


def test_login_gives_up_after_the_last_retry():
    client = _FakeClient(fail_times=99)
    with pytest.raises(RuntimeError):
        _adapter(client).login_with_retry(delays=(0.0, 0.0), sleep=lambda _s: None)
    assert client.calls == 3
