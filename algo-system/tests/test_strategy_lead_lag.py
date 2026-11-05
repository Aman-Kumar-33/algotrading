import pandas as pd
import pytest

from backend.strategies.base import StrategyContext
from backend.strategies.intraday.lead_lag import LeadLag


def ts(n):
    return pd.to_datetime([f"2026-09-25 09:{15 + i:02d}" for i in range(n)])


def _ctx(leader_close, follower_close, lag=2):
    n = len(leader_close)
    df = pd.DataFrame({"ts": ts(n), "close": follower_close, "atr_14": [1.0] * n})
    leader_df = pd.DataFrame({"ts": ts(n), "close": leader_close, "atr_14": [1.0] * n})
    return StrategyContext(symbol="Y", timeframe="5m", df=df,
                           extra={"leader_symbol": "NIFTY", "leader_df": leader_df, "lag": lag})


def test_fires_once_when_follower_has_not_caught_up_to_a_leader_jump():
    leader = [100, 100, 100, 110, 110, 110, 110, 110]
    follower = [50] * 8
    strat = LeadLag(params={"leader_move_atr_mult": 1.5, "catch_up_frac_max": 0.5, "stop_atr_mult": 1.5})
    out = strat.run(_ctx(leader, follower))
    assert len(out) == 1
    assert out[0].ts.time() == pd.Timestamp("09:18").time()
    assert out[0].side.value == "BUY" and out[0].entry == 50.0 and out[0].stop_loss == pytest.approx(48.5)


def test_no_signal_when_follower_already_caught_up():
    leader = [100, 100, 100, 110, 110, 110, 110, 110]
    follower = [50, 50, 50, 60, 60, 60, 60, 60]   # follower already matched the move
    strat = LeadLag(params={"leader_move_atr_mult": 1.5, "catch_up_frac_max": 0.5})
    assert strat.run(_ctx(leader, follower)) == []


def test_no_signal_when_leader_move_too_small():
    leader = [100, 100, 100, 100.5, 100.5, 100.5, 100.5, 100.5]
    follower = [50] * 8
    strat = LeadLag(params={"leader_move_atr_mult": 1.5})
    assert strat.run(_ctx(leader, follower)) == []


def test_bearish_leader_move_gives_a_sell():
    leader = [100, 100, 100, 90, 90, 90, 90, 90]
    follower = [50] * 8
    strat = LeadLag(params={"leader_move_atr_mult": 1.5, "catch_up_frac_max": 0.5, "stop_atr_mult": 1.5})
    out = strat.run(_ctx(leader, follower))
    assert len(out) == 1 and out[0].side.value == "SELL" and out[0].stop_loss == pytest.approx(51.5)


def test_lag_zero_returns_no_signals():
    strat = LeadLag()
    out = strat.run(_ctx([100] * 5, [50] * 5, lag=0))
    assert out == []
