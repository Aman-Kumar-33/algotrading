"""Price / volume / indicator part of the pre-market score (60 of the 100 points) plus sector and global strength (10).

Every function works on whole panels (rows = dates, columns = symbols) so the same code scores one morning or a whole backtest.
Weights are the user's table:  previous-day momentum 15 | volume strength 15 | volatility (ATR) 10 | MACD / RSI / EMA 15 | breakout 5 |
sector and global strength 10   (announcements 20 and news 10 come from announcements.py / news.py).

Shapes chosen on purpose (documented, not fitted):
  * momentum   - the previous day's return (tanh-squashed, so +5% is nearly full marks and +12% is not better) blended with where the day closed
                 inside its range; a +10% day is cut in half (chasing / circuit risk).
  * volume     - relative volume vs the prior 20-day mean: full marks 1.3x-3x, nothing for a 5x+ blow-off (those fell 0.3% the next day, t -4, in 235
                 sessions of Nifty-500 data); a high-volume DROP earns little.
  * ATR        - the stock must be able to move: 14-day ATR as % of price is worth 0 below 1.2%, full from 2.5% to 5%, fading to 0 at 9%.
  * MACD/RSI/EMA - daily MACD(12,26,9): a fresh cross-up or a histogram about to turn up scores most (the fleet trades FRESH crosses; a stock that
                 is already far above its signal line cannot give a new entry); RSI(14) 50-68 is full marks; price above EMA20 and EMA20 above EMA50.
  * breakout   - closing within 5% of the prior 20-day high, full marks above it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

W_MOMENTUM, W_VOLUME, W_ATR, W_TREND, W_BREAKOUT, W_SECTOR, W_GLOBAL = 15.0, 15.0, 10.0, 15.0, 5.0, 6.0, 4.0

# NSE industry name (nifty500.csv / announcement `smIndustry`) -> Yahoo sector index; anything else -> the broad Nifty
SECTOR_INDEX = {
    "Information Technology": "^CNXIT", "Financial Services": "^NSEBANK", "Healthcare": "^CNXPHARMA", "Automobile and Auto Components": "^CNXAUTO",
    "Metals & Mining": "^CNXMETAL", "Fast Moving Consumer Goods": "^CNXFMCG", "Oil Gas & Consumable Fuels": "^CNXENERGY", "Power": "^CNXENERGY",
    "Realty": "^CNXREALTY", "Construction": "^CNXINFRA", "Capital Goods": "^CNXINFRA", "Construction Materials": "^CNXINFRA",
}
GLOBAL_TICKERS = ["^GSPC", "^IXIC", "^N225", "^HSI"]
MARKET_INDEX = "^NSEI"


def panels(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """OHLCV dict -> panels, cleaned: split/bonus breaks (|1-day move| > 25% in unadjusted bars) and dead prices become NaN."""
    fr = {s: f[~f.index.duplicated()] for s, f in frames.items() if len(f) >= 60}
    O, H, L, C, V = [pd.DataFrame({s: f[c] for s, f in fr.items()}).sort_index() for c in ("open", "high", "low", "close", "volume")]
    bad = C.pct_change().abs() > 0.25
    bad = bad | bad.shift(-1, fill_value=False)
    for x in (O, H, L, C, V):
        x[bad] = np.nan
    cov = C.notna().sum(axis=1)                     # Yahoo writes the newest daily bar in pieces (OHLV first, close later): drop a half-filled last day
    while len(C) > 2 and cov.iloc[-1] < 0.5 * cov.iloc[-2]:
        O, H, L, C, V = (x.iloc[:-1] for x in (O, H, L, C, V))
        cov = cov.iloc[:-1]
    return {"O": O, "H": H, "L": L, "C": C, "V": V}


def _ema(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def _clip01(x):
    return x.clip(lower=0.0, upper=1.0)


def tradable(p: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Data-quality / tradability gate: price >= 30, 20-day turnover >= Rs 5 cr, 20-day average range >= 1.2% (can beat ~0.27% costs), not at a limit."""
    C, H, L, V = p["C"], p["H"], p["L"], p["V"]
    ret = C.pct_change()
    circuit = (ret.abs() >= 0.195) | (((H - L) / C) < 0.001)
    turn = (C * V).rolling(20).mean()
    rng = ((H - L) / C).rolling(20).mean()
    return (turn >= 5e7) & (C >= 30) & (rng >= 0.012) & ~circuit & C.notna()


def component_points(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Points panels for momentum, volume, atr, trend (MACD/RSI/EMA) and breakout, plus the raw numbers worth reporting."""
    O, H, L, C, V = p["O"], p["H"], p["L"], p["C"], p["V"]
    ret1 = C.pct_change()
    clv = ((C - L) / (H - L).replace(0, np.nan)).clip(0, 1)
    mom = (0.65 * (0.5 + 0.5 * np.tanh(ret1 / 0.03)) + 0.35 * clv.fillna(0.5))
    mom = mom.where(ret1 <= 0.10, mom * 0.5)
    mom = mom.where(ret1 > -0.05, 0.0)                    # fell 5%+ : keeps falling (worse by 0.3% next day in both halves of 2026)
    momentum = W_MOMENTUM * _clip01(mom)

    rvol = V / V.rolling(20).mean().shift(1)
    vol = np.minimum(_clip01((rvol - 0.7) / (1.3 - 0.7)), _clip01((5.0 - rvol) / (5.0 - 3.0)))   # full 1.3x-3x; a 5x+ blow-off is worth 0
    vol = vol.where(ret1 >= -0.01, vol * 0.4)
    volume = W_VOLUME * vol

    pc = C.shift(1)
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    atrp = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / C
    up = _clip01((atrp - 0.012) / (0.025 - 0.012))
    down = _clip01((0.09 - atrp) / (0.09 - 0.05))
    atr = W_ATR * np.minimum(up, down)

    macd = _ema(C, 12) - _ema(C, 26)
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    hist = macd - sig
    rising = hist > hist.shift(1)
    crossed = (hist > 0) & ((hist.shift(1) <= 0) | (hist.shift(2) <= 0) | (hist.shift(3) <= 0))
    scale = hist.rolling(20).std()
    near = (hist < 0) & rising & (hist.abs() < 0.35 * scale)
    m_pts = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    m_pts = m_pts.mask((hist > 0) & rising, 4.0)
    m_pts = m_pts.mask((hist < 0) & rising, 2.0)
    m_pts = m_pts.mask(near, 5.0)
    m_pts = m_pts.mask(crossed & rising, 7.0)
    m_pts = m_pts.where(hist.notna(), 0.0)
    d = C.diff()
    gain, loss = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    r_pts = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    r_pts = r_pts.mask((rsi >= 40) & (rsi < 50), 2.0).mask((rsi > 68) & (rsi <= 78), 2.0).mask((rsi >= 50) & (rsi <= 68), 4.0)
    e20, e50 = _ema(C, 20), _ema(C, 50)
    e_pts = (C > e20).astype(float) * 2.0 + (e20 > e50).astype(float) * 2.0
    trend = m_pts + r_pts + e_pts

    hi20 = H.rolling(20).max().shift(1)
    ratio = C / hi20
    brk = _clip01((ratio - 0.95) / 0.05)
    brk = brk.where(rvol >= 1.0, brk * 0.7)
    breakout = W_BREAKOUT * brk

    return {"momentum": momentum, "volume": volume, "atr": atr, "trend": trend, "breakout": breakout,
            "ret1": ret1, "clv": clv, "rvol": rvol, "atrp": atrp, "rsi": rsi, "hist": hist, "near52h": C / C.rolling(250, min_periods=120).max(), "ratio20": ratio}


def sector_points(frames_idx: dict[str, pd.Series], industry: dict[str, str], symbols: list[str], day) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(sector points of 6, global points of 4, sector 1-day % ) per symbol for `day`.  `frames_idx` = close series of the index tickers.
    Sector: the sector index's 1-day and 5-day return relative to the broad Nifty (+/-1.5% = the full range).  Global: average 1-day move of S&P, Nasdaq,
    Nikkei, Hang Seng (+/-1% = full range) - the same for every stock, so it lifts the whole pool on a strong overnight, it does not rank within it."""
    def r(tk, n):
        s = frames_idx.get(tk)
        if s is None:
            return np.nan
        s = s.loc[:day].dropna()
        return float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else np.nan
    mk1, mk5 = r(MARKET_INDEX, 1), r(MARKET_INDEX, 5)
    per_index = {}
    for tk in set(SECTOR_INDEX.values()) | {MARKET_INDEX}:
        a1, a5 = r(tk, 1), r(tk, 5)
        rel = 0.6 * (a1 - mk1) + 0.4 * (a5 - mk5) if not (np.isnan(a1) or np.isnan(a5) or np.isnan(mk1) or np.isnan(mk5)) else np.nan
        per_index[tk] = (rel, a1)
    sec_pts, sec_1d = {}, {}
    for s in symbols:
        tk = SECTOR_INDEX.get(industry.get(s, ""), MARKET_INDEX)
        rel, a1 = per_index.get(tk, (np.nan, np.nan))
        sec_pts[s] = W_SECTOR * (0.5 if np.isnan(rel) else float(np.clip(0.5 + rel / 0.03, 0, 1)))
        sec_1d[s] = np.nan if np.isnan(a1) else a1 * 100
    g = [r(t, 1) for t in GLOBAL_TICKERS]
    g = [x for x in g if not np.isnan(x)]
    gl = W_GLOBAL * (0.5 if not g else float(np.clip(0.5 + np.mean(g) / 0.02, 0, 1)))
    return pd.Series(sec_pts), pd.Series({s: gl for s in symbols}), pd.Series(sec_1d)
