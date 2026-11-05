import math

import pandas as pd
import pytest

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, atr_stop, r_multiple_targets


class _Dummy(Strategy):
    strategy_id = "dummy"
    horizon = Horizon.INTRADAY

    def __init__(self, signals, **kw):
        super().__init__(**kw)
        self._signals = signals

    def generate_signals(self, ctx):
        return self._signals


def _sig(**kw) -> Signal:
    base = dict(symbol="RELIANCE", side=Side.BUY, horizon=Horizon.INTRADAY, stop_loss=95.0,
               strategy_id="", strategy_version="")
    base.update(kw)
    return Signal(**base)


def _ctx() -> StrategyContext:
    return StrategyContext(symbol="RELIANCE", timeframe="5m", df=pd.DataFrame({"close": [100.0]}))


def test_valid_signal_is_accepted_and_tagged_with_strategy_identity():
    strat = _Dummy([_sig()], version="v3")
    out = strat.run(_ctx())
    assert len(out) == 1
    assert out[0].status == "ACCEPTED"
    assert out[0].strategy_id == "dummy" and out[0].strategy_version == "v3" and out[0].horizon == Horizon.INTRADAY


def test_signal_without_stop_loss_is_rejected():
    strat = _Dummy([_sig(stop_loss=None)])
    out = strat.run(_ctx())
    assert out == []


def test_signal_with_nan_stop_loss_is_rejected():
    strat = _Dummy([_sig(stop_loss=float("nan"))])
    out = strat.run(_ctx())
    assert out == []


def test_mixed_valid_and_invalid_signals_only_keeps_valid_ones():
    strat = _Dummy([_sig(stop_loss=95.0), _sig(stop_loss=None), _sig(stop_loss=94.0)])
    out = strat.run(_ctx())
    assert len(out) == 2 and all(s.status == "ACCEPTED" for s in out)


def test_params_merge_with_defaults():
    class WithDefaults(_Dummy):
        default_params = {"a": 1, "b": 2}

    strat = WithDefaults([], params={"b": 99, "c": 3})
    assert strat.params == {"a": 1, "b": 99, "c": 3}


def test_config_hash_stable_and_sensitive_to_params():
    s1 = _Dummy([], params={"x": 1})
    s2 = _Dummy([], params={"x": 1})
    s3 = _Dummy([], params={"x": 2})
    assert s1.config_hash() == s2.config_hash()
    assert s1.config_hash() != s3.config_hash()


def test_regime_gate_rejects_signal_outside_allowed_regimes():
    strat = _Dummy([_sig(regime="ranging")], params={"allowed_regimes": ["trending_up", "trending_down"]})
    out = strat.run(_ctx())
    assert out == []


def test_regime_gate_accepts_signal_inside_allowed_regimes():
    strat = _Dummy([_sig(regime="trending_up")], params={"allowed_regimes": ["trending_up", "trending_down"]})
    out = strat.run(_ctx())
    assert len(out) == 1 and out[0].status == "ACCEPTED"


def test_regime_gate_is_a_noop_when_not_configured_or_signal_has_no_regime():
    strat = _Dummy([_sig(regime="ranging")])   # no allowed_regimes in params - untouched
    assert len(strat.run(_ctx())) == 1
    strat2 = _Dummy([_sig(regime=None)], params={"allowed_regimes": ["trending_up"]})   # signal doesn't set regime
    assert len(strat2.run(_ctx())) == 1


def test_min_confidence_gate_rejects_low_confidence_signal():
    strat = _Dummy([_sig(confidence=40.0)], params={"min_confidence": 70.0})
    assert strat.run(_ctx()) == []
    strat2 = _Dummy([_sig(confidence=80.0)], params={"min_confidence": 70.0})
    assert len(strat2.run(_ctx())) == 1


def test_atr_stop_direction():
    assert atr_stop(100.0, 2.0, "BUY", mult=1.5) == pytest.approx(97.0)
    assert atr_stop(100.0, 2.0, "SELL", mult=1.5) == pytest.approx(103.0)


def test_r_multiple_targets_buy_and_sell():
    assert r_multiple_targets(100.0, 95.0, (1.0, 2.0)) == pytest.approx([105.0, 110.0])
    assert r_multiple_targets(100.0, 105.0, (1.0, 2.0)) == pytest.approx([95.0, 90.0])
