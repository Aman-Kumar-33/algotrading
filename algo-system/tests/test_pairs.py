import numpy as np
import pandas as pd
import pytest

from backend.features import pairs as pr


@pytest.fixture
def cointegrated_pair():
    rng = np.random.default_rng(0)
    n = 500
    x = pd.Series(np.cumsum(rng.normal(0, 1, n))) + 100
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 1)   # stationary AR(1) -> mean-reverting spread
    y = x + noise
    return y, x


@pytest.fixture
def independent_walks():
    rng = np.random.default_rng(1)
    n = 500
    x = pd.Series(np.cumsum(rng.normal(0, 1, n))) + 100
    y = pd.Series(np.cumsum(rng.normal(0, 1, n))) + 100
    return y, x


def test_hedge_ratio_recovers_known_relationship():
    x = pd.Series(np.linspace(1, 100, 100))
    y = 2.5 * x + 10.0
    slope, intercept = pr.hedge_ratio(y, x)
    assert slope == pytest.approx(2.5, abs=1e-6) and intercept == pytest.approx(10.0, abs=1e-6)


def test_engle_granger_detects_cointegrated_pair(cointegrated_pair):
    y, x = cointegrated_pair
    result = pr.engle_granger(y, x)
    assert result.is_cointegrated and result.p_value < 0.01
    assert result.hedge_ratio == pytest.approx(1.0, abs=0.1)


def test_engle_granger_rejects_independent_walks(independent_walks):
    y, x = independent_walks
    result = pr.engle_granger(y, x, significance=0.05)
    assert not result.is_cointegrated and result.p_value > 0.05


def test_spread_and_zscore_of_cointegrated_pair_is_stationary_and_mean_reverting(cointegrated_pair):
    y, x = cointegrated_pair
    result = pr.engle_granger(y, x)
    sp = pr.spread(y, x, result.hedge_ratio, result.intercept)
    z = pr.rolling_zscore(sp, window=60)
    valid = z.dropna()
    assert valid.abs().mean() < 1.5           # z-score oscillates around 0, not drifting away
    assert (valid.abs() > 2).mean() < 0.15     # extremes are relatively rare, as expected for mean reversion


def test_rolling_zscore_no_lookahead():
    s = pd.Series(np.random.default_rng(2).normal(0, 1, 100))
    full = pr.rolling_zscore(s, window=20)
    truncated = pr.rolling_zscore(s.iloc[:60], window=20)
    assert full.iloc[59] == pytest.approx(truncated.iloc[59])


def test_half_life_detects_mean_reversion(cointegrated_pair):
    y, x = cointegrated_pair
    result = pr.engle_granger(y, x)
    sp = pr.spread(y, x, result.hedge_ratio, result.intercept)
    hl = pr.half_life(sp)
    assert 1.0 < hl < 6.0   # AR(1) coefficient 0.7 implies a theoretical half-life of ~1.94 bars


def test_half_life_is_infinite_for_a_trending_series():
    trend = pd.Series(np.arange(200, dtype=float))   # pure random walk / trend, no mean reversion
    assert pr.half_life(trend) == float("inf")


def test_lead_lag_correlation_detects_known_lag():
    rng = np.random.default_rng(3)
    leader = pd.Series(np.cumsum(rng.normal(0, 1, 300))) + 50
    follower = leader.shift(3).bfill() + rng.normal(0, 0.01, 300)
    lag, corr = pr.best_lead_lag(leader, follower, max_lag=6)
    assert lag == 3 and corr > 0.99


def test_lead_lag_correlation_symmetric_when_no_relationship():
    rng = np.random.default_rng(4)
    a = pd.Series(np.cumsum(rng.normal(0, 1, 200)))
    b = pd.Series(np.cumsum(rng.normal(0, 1, 200)))
    table = pr.lead_lag_correlation(a, b, max_lag=5)
    assert table["correlation"].abs().max() < 0.5   # no genuine lead-lag relationship -> weak everywhere


def test_scan_pairs_finds_the_cointegrated_pair_and_skips_others(cointegrated_pair, independent_walks):
    y, x = cointegrated_pair
    y2, x2 = independent_walks
    prices = {"Y": y, "X": x, "Y2": y2, "X2": x2}
    result = pr.scan_pairs(prices, significance=0.05, min_half_life=0.5, max_half_life=60)
    pairs_found = set(zip(result["symbol_y"], result["symbol_x"]))
    assert ("Y", "X") in pairs_found
    assert not any(y_ in ("Y2", "X2") and x_ in ("Y2", "X2") for y_, x_ in pairs_found)


def test_scan_pairs_empty_when_nothing_cointegrates(independent_walks):
    y2, x2 = independent_walks
    result = pr.scan_pairs({"A": y2, "B": x2}, significance=0.01)
    assert result.empty
