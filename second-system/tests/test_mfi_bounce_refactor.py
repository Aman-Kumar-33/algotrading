"""mfi_bounce_triggers() (shared by the strategy and the chart) must give exactly the signals the original inline loop did."""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.mfi_bounce import MfiBounce

OLD = pathlib.Path(__file__).parent / "data_mfi_bounce_original.py"


def _ctx(seed: int, n: int = 600):
    rng = np.random.default_rng(seed)
    mfi = np.clip(50 + np.cumsum(rng.normal(0, 7, n)), 0, 100)
    mfi[:14] = np.nan
    df = pd.DataFrame({"ts": pd.date_range("2026-01-01 09:15", periods=n, freq="15min", tz="Asia/Kolkata"),
                       "open": 100 + rng.normal(0, 1, n), "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000,
                       "mfi_14": mfi, "atr_14": 1.0})
    import inspect
    params = inspect.signature(StrategyContext).parameters
    kw = {k: v for k, v in dict(symbol="AAA", timeframe="15m", df=df).items() if k in params}
    return StrategyContext(**kw)


@pytest.mark.skipif(not OLD.exists(), reason="reference copy of the original loop not present")
@pytest.mark.parametrize("seed", range(12))
def test_same_signals_as_the_original_loop(seed):
    spec = importlib.util.spec_from_file_location("mfi_old", OLD)
    mod = importlib.util.module_from_spec(spec); sys.modules["mfi_old"] = mod; spec.loader.exec_module(mod)
    ctx = _ctx(seed)
    old = mod.MfiBounce().generate_signals(ctx)
    new = MfiBounce().generate_signals(ctx)
    assert [(s.side, s.ts, s.entry, s.stop_loss, s.reason) for s in new] == [(s.side, s.ts, s.entry, s.stop_loss, s.reason) for s in old]
    assert len(new) >= 0
