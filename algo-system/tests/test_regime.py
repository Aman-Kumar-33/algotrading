import numpy as np
import pandas as pd
import pytest

from backend.features import regime as rg


def test_atr_percentile_rank_within_window():
    atr = pd.Series([1.0, 2.0, 3.0, 4.0, 9.0, 3.0])
    pct = rg.atr_percentile(atr, lookback=5)
    assert pct.iloc[:4].isna().all()                 # fewer than min_periods bars seen yet
    assert pct.iloc[4] == pytest.approx(1.0)          # 9.0 is the max of the first full window
    assert pct.iloc[5] == pytest.approx(0.6)          # 3.0 ranks 3rd of 5 (1,2,3,4,9 <=3 -> three values)


def test_atr_percentile_no_lookahead():
    atr = pd.Series(np.linspace(1, 10, 30))
    full = rg.atr_percentile(atr, lookback=10)
    truncated = rg.atr_percentile(atr.iloc[:20], lookback=10)
    assert full.iloc[19] == pytest.approx(truncated.iloc[19])


def test_classify_regime_trending_up_and_down():
    adx = pd.Series([30.0, 30.0])
    plus_di = pd.Series([25.0, 10.0])
    minus_di = pd.Series([10.0, 25.0])
    atr_pct = pd.Series([0.5, 0.5])
    labels = rg.classify_regime(adx, plus_di, minus_di, atr_pct, trend_adx_min=25, high_vol_pct=0.85)
    assert labels.tolist() == [rg.TRENDING_UP, rg.TRENDING_DOWN]


def test_classify_regime_ranging_when_adx_low():
    adx = pd.Series([15.0])
    labels = rg.classify_regime(adx, pd.Series([20.0]), pd.Series([15.0]), pd.Series([0.5]), trend_adx_min=25)
    assert labels.tolist() == [rg.RANGING]


def test_classify_regime_high_vol_overrides_trend():
    """Even a clear uptrend is labelled high_vol when volatility is extreme - trend strength doesn't
    matter if the bar is a volatility outlier."""
    adx = pd.Series([35.0])
    labels = rg.classify_regime(adx, pd.Series([30.0]), pd.Series([5.0]), pd.Series([0.9]),
                                trend_adx_min=25, high_vol_pct=0.85)
    assert labels.tolist() == [rg.HIGH_VOL]


def test_classify_regime_nan_input_is_unlabelled():
    adx = pd.Series([np.nan, 30.0])
    labels = rg.classify_regime(adx, pd.Series([25.0, 25.0]), pd.Series([10.0, 10.0]), pd.Series([0.5, np.nan]))
    assert labels.iloc[0] is None and labels.iloc[1] is None


def test_vix_regime_flags_high_percentile_as_risk_off():
    rng = np.random.default_rng(1)
    vix = pd.Series(np.concatenate([12 + rng.normal(0, 0.3, 20), [30.0]]))   # noisy baseline, spike at the end
    out = rg.vix_regime(vix, high_percentile=0.9, lookback=21)
    assert out.iloc[-1] == "risk_off"
    assert out.iloc[10] == "normal"


def test_statistical_regime_returns_known_labels_and_respects_min_history():
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))))
    out = rg.statistical_regime(close, window=20, refit_every=20, n_states=3, min_history=250)
    assert out.iloc[:250].isna().all()
    labelled = out.iloc[250:].dropna()
    assert not labelled.empty
    assert set(labelled.unique()) <= {"low_vol", "mid_vol", "high_vol"}


def test_statistical_regime_no_lookahead(settings):
    from tests.conftest import make_raw_daily
    days = pd.bdate_range(end="2026-09-25", periods=400).date
    raw = make_raw_daily(list(days), seed=11)
    full = rg.statistical_regime(raw["close"], window=20, refit_every=20, n_states=3, min_history=250)
    truncated = rg.statistical_regime(raw["close"].iloc[:390], window=20, refit_every=20, n_states=3, min_history=250)
    agree = (full.iloc[:380].fillna("NA") == truncated.iloc[:380].fillna("NA"))
    assert agree.all()
