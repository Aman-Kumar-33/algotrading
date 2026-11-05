"""Phase 2 end-to-end integration test: build features for real historical data and run every strategy
in the pool against it, exactly as the (Phase 3) backtester and live engine will. Confirms the whole
chain - indicators, patterns, price action, regime, pairs, strategies, registry/vault - works together
on real NSE data, not just in isolated unit tests.
"""
import warnings
from pathlib import Path

import pandas as pd
import pytest

from backend.features import pairs as pr
from backend.features.pipeline import build_features
from backend.strategies import ALL_STRATEGIES, INTRADAY_STRATEGIES, LONGTERM_STRATEGIES
from backend.strategies.base import StrategyContext
from backend.strategies.intraday.lead_lag import LeadLag
from backend.strategies.intraday.news_catalyst_momentum import NewsCatalystMomentum
from backend.strategies.intraday.pairs_spread_reversion import PairsSpreadReversion
from backend.strategies.longterm.pairs_multiday import PairsMultiDay
from backend.strategies.registry import build_strategy, load_params

DATA = Path("../backtest_data/clean")
NEEDS_PARTNER = {PairsSpreadReversion.strategy_id, PairsMultiDay.strategy_id}
NEEDS_LEADER = {LeadLag.strategy_id}


def _skip_if_missing(*paths: Path) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"real historical data not available: {missing[0]} - run scripts/download_history.py "
                   f"and scripts/clean_data.py first")


@pytest.fixture(scope="module")
def daily_features():
    _skip_if_missing(DATA / "1d" / "RELIANCE.parquet", DATA / "1d" / "TCS.parquet")
    out = {}
    for stem in ("RELIANCE", "TCS", "INFY"):
        path = DATA / "1d" / f"{stem}.parquet"
        if path.exists():
            raw = pd.read_parquet(path).tail(1500).reset_index(drop=True)
            out[stem] = build_features(raw, "1d")
    return out


@pytest.fixture(scope="module")
def intraday_features():
    path = DATA / "5m" / "RELIANCE.parquet"
    if not path.exists():
        pytest.skip("no 5m data - run scripts/download_history.py --intervals 5m + clean_data.py")
    raw = pd.read_parquet(path).tail(3000).reset_index(drop=True)
    return {"RELIANCE": build_features(raw, "5m")}


def _run_single_symbol_strategies(strategies, feature_by_symbol, timeframe) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cls in strategies:
        if cls.strategy_id in NEEDS_PARTNER or cls.strategy_id in NEEDS_LEADER:
            continue
        strat = build_strategy(cls, "v1")
        total = 0
        for symbol, feat in feature_by_symbol.items():
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                signals = strat.run(StrategyContext(symbol, timeframe, feat))
            assert all(s.stop_loss is not None and s.status == "ACCEPTED" for s in signals), cls.strategy_id
            assert all(s.strategy_id == cls.strategy_id and s.strategy_version == "v1" for s in signals)
            total += len(signals)
        counts[cls.strategy_id] = total
    return counts


def test_every_intraday_strategy_runs_on_real_data(intraday_features):
    counts = _run_single_symbol_strategies(INTRADAY_STRATEGIES, intraday_features, "5m")
    assert counts   # at least one strategy was actually run
    for strategy_id, n in counts.items():
        assert n >= 0   # just confirms no exception occurred; some strategies legitimately fire 0 times


def test_every_longterm_strategy_runs_on_real_data(daily_features):
    counts = _run_single_symbol_strategies(LONGTERM_STRATEGIES, daily_features, "1d")
    assert counts


def test_lead_lag_runs_with_a_real_index_as_leader(daily_features):
    _skip_if_missing(DATA / "1d" / "IDX_NSEI.parquet")
    index_raw = pd.read_parquet(DATA / "1d" / "IDX_NSEI.parquet").tail(1500).reset_index(drop=True)
    index_feat = build_features(index_raw, "1d")
    strat = build_strategy(LeadLag, "v1", overrides={"leader_move_atr_mult": 1.0})
    ctx = StrategyContext("RELIANCE", "1d", daily_features["RELIANCE"],
                         extra={"leader_symbol": "NIFTY", "leader_df": index_feat, "lag": 2})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = strat.run(ctx)
    assert all(s.stop_loss is not None for s in out)


def test_pairs_strategies_run_with_a_real_partner(daily_features):
    if "TCS" not in daily_features:
        pytest.skip("TCS data not available")
    y, x = daily_features["RELIANCE"], daily_features["TCS"]
    merged = pd.merge(y[["ts", "close"]], x[["ts", "close"]], on="ts", suffixes=("_y", "_x"))
    result = pr.engle_granger(merged["close_y"], merged["close_x"])
    for cls in (PairsSpreadReversion, PairsMultiDay):
        strat = build_strategy(cls, "v1", overrides={"zscore_window": 30})
        ctx = StrategyContext("RELIANCE", "1d", y, extra={"partner_symbol": "TCS", "partner_df": x,
                                                          "hedge_ratio": result.hedge_ratio,
                                                          "intercept": result.intercept})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = strat.run(ctx)
        assert all(s.stop_loss is not None for s in out)
        if out:
            symbols = {s.symbol for s in out}
            assert symbols == {"RELIANCE", "TCS"}


def test_news_catalyst_momentum_runs_without_a_news_service(intraday_features):
    strat = build_strategy(NewsCatalystMomentum, "v1")
    ctx = StrategyContext("RELIANCE", "5m", intraday_features["RELIANCE"])
    out = strat.run(ctx)
    assert all(s.stop_loss is not None for s in out)


def test_every_registered_strategy_has_a_loadable_v1_config():
    for cls in ALL_STRATEGIES:
        params = load_params(cls.strategy_id, "v1")
        assert params, f"{cls.strategy_id} has no v1 config - run scripts/init_strategy_vault.py"
        strat = build_strategy(cls, "v1")
        assert strat.params == params
