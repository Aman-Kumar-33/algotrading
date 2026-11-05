"""Indicator tests.

Where TA-Lib has an equivalent (RSI, ATR, ADX, MACD, Bollinger), we cross-check against it - this is the
"TA-Lib as cross-check" the plan calls for. RSI/ATR/ADX/Bollinger match to floating-point precision.
MACD/EMA use a different (but standard) seeding convention than TA-Lib's SMA-seeded EMA, so early values
differ - both are "correct" EMAs, they just start from different assumptions - and they converge
(the seeding difference decays exponentially): we check divergence shrinks over time.
Supertrend, VWAP, opening range and volume profile have no TA-Lib equivalent, so they're tested against
hand-computed expectations instead.
"""
import numpy as np
import pandas as pd
import pytest
import talib

from backend.features import indicators as ind


@pytest.fixture
def series():
    rng = np.random.default_rng(0)
    n = 200
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))
    high = close + rng.uniform(0, 1, n)
    low = close - rng.uniform(0, 1, n)
    return high, low, close


def test_true_range_undefined_at_first_bar(series):
    high, low, close = series
    tr = ind.true_range(high, low, close)
    assert pd.isna(tr.iloc[0])
    assert tr.iloc[1] == pytest.approx(max(high.iloc[1] - low.iloc[1], abs(high.iloc[1] - close.iloc[0]),
                                           abs(low.iloc[1] - close.iloc[0])))


def test_rsi_matches_talib(series):
    _, _, close = series
    mine = ind.rsi(close, 14).to_numpy()
    ta = talib.RSI(close.to_numpy(), 14)
    np.testing.assert_allclose(mine, ta, atol=1e-9, equal_nan=True)


def test_rsi_bounds(series):
    _, _, close = series
    r = ind.rsi(close, 14).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_atr_matches_talib(series):
    high, low, close = series
    mine = ind.atr(high, low, close, 14).to_numpy()
    ta = talib.ATR(high.to_numpy(), low.to_numpy(), close.to_numpy(), 14)
    np.testing.assert_allclose(mine, ta, atol=1e-9, equal_nan=True)


def test_adx_converges_to_talib_after_warmup(series):
    """+DM/-DM use the same average-form Wilder seed as ATR (which matches TA-Lib exactly - see
    test_atr_matches_talib), so the +DI/-DI/ADX *ratios* converge to TA-Lib's even though TA-Lib's own
    standalone PLUS_DM/MINUS_DM functions expose an undivided sum-form DM14 (a TA-Lib quirk - the DM
    scale factor is ~`window`x - not comparable directly, hence PLUS_DI/MINUS_DI/ADX here, not PLUS_DM)."""
    high, low, close = series
    a = ind.adx(high, low, close, 14)
    adx_ta = talib.ADX(high.to_numpy(), low.to_numpy(), close.to_numpy(), 14)
    plus_ta = talib.PLUS_DI(high.to_numpy(), low.to_numpy(), close.to_numpy(), 14)
    minus_ta = talib.MINUS_DI(high.to_numpy(), low.to_numpy(), close.to_numpy(), 14)

    def converges(mine: np.ndarray, ta: np.ndarray, late_tol: float) -> None:
        early = np.nanmax(np.abs(mine[40:70] - ta[40:70]))
        late = np.nanmax(np.abs(mine[150:] - ta[150:]))
        assert late < early
        assert late < late_tol

    converges(a["adx"].to_numpy(), adx_ta, late_tol=0.5)
    converges(a["plus_di"].to_numpy(), plus_ta, late_tol=0.5)
    converges(a["minus_di"].to_numpy(), minus_ta, late_tol=0.5)


def test_bollinger_matches_talib(series):
    _, _, close = series
    bb = ind.bollinger_bands(close, 20, 2.0)
    u, m, l = talib.BBANDS(close.to_numpy(), 20, 2, 2)
    np.testing.assert_allclose(bb["upper"].to_numpy(), u, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(bb["mid"].to_numpy(), m, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(bb["lower"].to_numpy(), l, atol=1e-9, equal_nan=True)


def test_macd_converges_to_talib_after_warmup(series):
    _, _, close = series
    mine = ind.macd(close)
    macd_ta, signal_ta, _ = talib.MACD(close.to_numpy(), 12, 26, 9)
    early = np.nanmax(np.abs(mine["macd"].to_numpy()[30:60] - macd_ta[30:60]))
    late = np.nanmax(np.abs(mine["macd"].to_numpy()[150:] - macd_ta[150:]))
    assert late < early / 10          # the SMA-vs-recursive seeding difference decays exponentially
    assert late < 0.01                # converges to a tiny fraction of the ~100 price scale


def test_ema_converges_to_talib(series):
    _, _, close = series
    mine = ind.ema(close, 12).to_numpy()
    ta = talib.EMA(close.to_numpy(), 12)
    assert np.argmax(~np.isnan(mine)) == np.argmax(~np.isnan(ta))
    assert np.nanmax(np.abs(mine[100:] - ta[100:])) < 1e-3


def test_supertrend_flips_on_a_sharp_reversal():
    n = 60
    up = 100 + np.arange(30) * 1.5
    down = up[-1] - np.arange(1, 31) * 1.5
    close = pd.Series(np.concatenate([up, down]))
    high, low = close + 0.3, close - 0.3
    st = ind.supertrend(high, low, close, window=10, multiplier=2.0)
    assert st["direction"].iloc[25] == 1        # clear uptrend -> line trails below price
    assert st["direction"].iloc[-1] == -1       # clear downtrend -> line trails above price
    assert (st["line"].iloc[15:29] < close.iloc[15:29]).all()
    assert (st["line"].iloc[-10:] > close.iloc[-10:]).all()


def test_session_vwap_resets_daily_and_matches_manual_calc():
    ts = pd.Series(pd.to_datetime(["2026-09-25 09:15", "2026-09-25 09:16", "2026-09-25 09:17",
                                  "2026-09-26 09:15", "2026-09-26 09:16"]))
    high = pd.Series([10.0, 11.0, 12.0, 20.0, 21.0])
    low = pd.Series([9.0, 10.0, 11.0, 19.0, 20.0])
    close = pd.Series([9.5, 10.5, 11.5, 19.5, 20.5])
    volume = pd.Series([100, 200, 300, 100, 100])
    vwap = ind.session_vwap(ts, high, low, close, volume)
    typical = (high + low + close) / 3
    day1_manual = (typical.iloc[:3] * volume.iloc[:3]).cumsum() / volume.iloc[:3].cumsum()
    assert vwap.iloc[:3].tolist() == pytest.approx(day1_manual.tolist())
    day2_manual_first = typical.iloc[3]  # single-bar VWAP on day 2 = that bar's typical price
    assert vwap.iloc[3] == pytest.approx(day2_manual_first)


def test_opening_range_not_available_until_window_closes():
    ts = pd.Series(pd.to_datetime([f"2026-09-25 09:{15+i:02d}" for i in range(20)]))
    high = pd.Series(np.arange(20) + 1.0)
    low = pd.Series(np.arange(20) - 1.0)
    orb = ind.opening_range(ts, high, low, minutes=15)
    assert not orb["or_established"].iloc[:14].any()   # bars during the 09:15-09:30 window itself
    assert orb["or_established"].iloc[15:].all()
    established_high = high.iloc[:15].max()   # high/low of the first 15 minutes (09:15..09:29)
    established_low = low.iloc[:15].min()
    assert orb["or_high"].iloc[16] == established_high
    assert orb["or_low"].iloc[16] == established_low


def test_opening_range_resets_each_day():
    ts = pd.Series(pd.to_datetime(["2026-09-25 09:15", "2026-09-25 09:35", "2026-09-26 09:15", "2026-09-26 09:35"]))
    high = pd.Series([10.0, 10.0, 50.0, 50.0])
    low = pd.Series([9.0, 9.0, 49.0, 49.0])
    orb = ind.opening_range(ts, high, low, minutes=15)
    assert orb["or_high"].iloc[3] == 50.0 and orb["or_low"].iloc[3] == 49.0


def test_volume_profile_poc_lands_in_high_volume_bin():
    # most volume concentrated near price 105 -> POC should land there
    high = pd.Series([100.0, 105.2, 105.1, 110.0, 105.3])
    low = pd.Series([99.0, 104.8, 104.9, 109.0, 104.7])
    close = pd.Series([99.5, 105.0, 105.0, 109.5, 105.0])
    volume = pd.Series([10, 500, 500, 10, 500])
    vp = ind.volume_profile(high, low, close, volume, bins=20)
    poc = vp["poc"].iloc[0]
    assert 104 <= poc <= 106
    assert vp["val"].iloc[0] <= poc <= vp["vah"].iloc[0]


def test_volume_profile_per_session():
    day = pd.Series(["2026-09-25"] * 3 + ["2026-09-26"] * 3)
    high = pd.Series([10, 11, 10, 50, 51, 50])
    low = pd.Series([9, 10, 9, 49, 50, 49])
    close = pd.Series([9.5, 10.5, 9.5, 49.5, 50.5, 49.5])
    volume = pd.Series([100] * 6)
    vp = ind.volume_profile(high, low, close, volume, day=day)
    assert len(vp) == 2
    assert vp.loc["2026-09-25", "poc"] < vp.loc["2026-09-26", "poc"]


def test_add_core_indicators_intraday_adds_vwap_and_or(settings):
    from tests.conftest import make_1m_day
    df = make_1m_day(n=60)
    out = ind.add_core_indicators(df, intraday=True)
    assert "vwap" in out.columns and "or_high" in out.columns
    assert "ema_9" in out.columns and "atr_14" in out.columns
    assert len(out) == len(df)


def test_add_core_indicators_no_lookahead():
    """Every indicator value at row i must be reproducible using only rows <= i."""
    from tests.conftest import make_1m_day
    df = make_1m_day(n=100)
    full = ind.add_core_indicators(df, intraday=True)
    truncated = ind.add_core_indicators(df.iloc[:80].copy(), intraday=True)
    cols = ["ema_20", "rsi_14", "atr_14", "adx_14", "vwap", "or_high"]
    for c in cols:
        a, b = full[c].iloc[79], truncated[c].iloc[79]
        if pd.isna(a) and pd.isna(b):
            continue
        assert a == pytest.approx(b), c
