"""Mechanical chart-pattern detectors on 15-minute bars (research only).  CAUSAL: a signal at bar t uses bars 0..t only (proved by replay_check in research_patterns.py).

detect(O, H, L, C, ATR) -> list of (t, name, stop, target)    BULLISH patterns; the signal is the CLOSE of bar t, the order fills at the open of bar t+1.
The bearish counterparts are the same detectors run on the mirrored series (price -> -price), reported with BEAR names (forward-return check only: long-only fleet).

Pivots: a swing high/low is the extreme of 2w+1 bars (w=4) and is only KNOWN w bars later (confirmation lag).  Tolerances are in ATR14 units of the confirmation bar.
Patterns that need judgement (diamond, bump-and-run, broadening, harmonic patterns, rounding bottom) are NOT coded: see the report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as sw

W = 4                      # pivot half-width (bars)
HOLD = 75                  # time stop, bars (3 sessions)

BULL = ["Hammer", "Inverted hammer", "Dragonfly doji", "Bullish marubozu", "Bullish engulfing", "Piercing line", "Bullish harami", "Bullish harami cross",
        "Tweezer bottom", "Morning star", "Morning doji star", "Three white soldiers", "Three inside up", "Three outside up", "Rising three methods",
        "Bullish belt hold", "Three-line strike (bull)", "Bullish kicker", "Matching low", "Homing pigeon", "Bullish abandoned baby",
        "Double bottom", "Triple bottom", "Inverse head & shoulders", "Ascending triangle", "Symmetrical triangle (up)", "Falling wedge", "Rectangle (up)",
        "Cup & handle", "Bull flag / pennant", "Range breakout 50", "Range breakout 100", "Gap up"]
BEAR_OF = {"Hammer": "Shooting star", "Inverted hammer": "Hanging man", "Dragonfly doji": "Gravestone doji", "Bullish marubozu": "Bearish marubozu",
           "Bullish engulfing": "Bearish engulfing", "Piercing line": "Dark cloud cover", "Bullish harami": "Bearish harami", "Bullish harami cross": "Bearish harami cross",
           "Tweezer bottom": "Tweezer top", "Morning star": "Evening star", "Morning doji star": "Evening doji star", "Three white soldiers": "Three black crows",
           "Three inside up": "Three inside down", "Three outside up": "Three outside down", "Rising three methods": "Falling three methods",
           "Bullish belt hold": "Bearish belt hold", "Three-line strike (bull)": "Three-line strike (bear)", "Bullish kicker": "Bearish kicker", "Matching low": "Matching high",
           "Homing pigeon": "Descending hawk", "Bullish abandoned baby": "Bearish abandoned baby", "Double bottom": "Double top", "Triple bottom": "Triple top",
           "Inverse head & shoulders": "Head & shoulders", "Ascending triangle": "Descending triangle", "Symmetrical triangle (up)": "Symmetrical triangle (down)",
           "Falling wedge": "Rising wedge", "Rectangle (up)": "Rectangle (down)", "Cup & handle": "Inverted cup & handle", "Bull flag / pennant": "Bear flag / pennant",
           "Range breakout 50": "Range breakdown 50", "Range breakout 100": "Range breakdown 100", "Gap up": "Gap down"}
KIND = {n: ("Candlestick" if i < 21 else "Chart pattern") for i, n in enumerate(BULL)}
KIND.update({BEAR_OF[n]: KIND[n] for n in BULL})
EXPECT = {n: "up" for n in BULL}
EXPECT.update({BEAR_OF[n]: "down" for n in BULL})


def sh(x, k):
    """x shifted k bars into the future (value of bar t-k at index t)."""
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def pivots(H, L, w=W):
    n = len(H)
    if n < 2 * w + 1:
        return np.array([], int), np.array([], int)
    Hw, Lw = sw(H, 2 * w + 1), sw(L, 2 * w + 1)
    ch, cl = H[w:n - w], L[w:n - w]
    hi = (ch >= Hw.max(1)) & (ch > Hw[:, :w].max(1))
    lo = (cl <= Lw.min(1)) & (cl < Lw[:, :w].min(1))
    return np.flatnonzero(hi) + w, np.flatnonzero(lo) + w


# ------------------------------------------------------------------------------------------------------------------ candlesticks
def candles(O, H, L, C, A):
    n = len(C)
    body, rng = np.abs(C - O), H - L
    rng = np.where(rng <= 0, np.nan, rng)
    up_w, lo_w = H - np.maximum(O, C), np.minimum(O, C) - L
    bull, bear = C > O, C < O
    dn = sh(C, 1) < sh(C, 6)                                      # a down-move leads into the pattern (closes at t-1 below t-5)
    big = body >= 0.5 * A                                         # a "long" body
    small = body <= 0.3 * A
    doji = body <= 0.1 * rng
    O1, C1, H1, L1, B1 = sh(O, 1), sh(C, 1), sh(H, 1), sh(L, 1), sh(body, 1)
    O2, C2, H2, L2, B2 = sh(O, 2), sh(C, 2), sh(H, 2), sh(L, 2), sh(body, 2)
    O3, C3 = sh(O, 3), sh(C, 3)
    O4, C4, H4, L4 = sh(O, 4), sh(C, 4), sh(H, 4), sh(L, 4)
    bull1, bear1, bull2, bear2 = sh(bull.astype(float), 1) > 0, sh(bear.astype(float), 1) > 0, sh(bull.astype(float), 2) > 0, sh(bear.astype(float), 2) > 0
    big1, big2, small1, doji1 = sh(big.astype(float), 1) > 0, sh(big.astype(float), 2) > 0, sh(small.astype(float), 1) > 0, sh(doji.astype(float), 1) > 0
    dn2, dn3 = sh(C, 2) < sh(C, 7), sh(C, 3) < sh(C, 8)
    with np.errstate(invalid="ignore"):
        p = {}
        p["Hammer"] = dn & (lo_w >= 2 * body) & (up_w <= 0.1 * rng) & (body >= 0.05 * rng) & (rng >= 0.8 * A)
        p["Inverted hammer"] = dn & (up_w >= 2 * body) & (lo_w <= 0.1 * rng) & (body >= 0.05 * rng) & (rng >= 0.8 * A)
        p["Dragonfly doji"] = dn & doji & (lo_w >= 0.6 * rng) & (up_w <= 0.1 * rng) & (rng >= 0.8 * A)
        p["Bullish marubozu"] = bull & (body >= 0.9 * rng) & (rng >= 1.0 * A)
        p["Bullish engulfing"] = dn & bear1 & bull & (O <= C1) & (C >= O1) & (body > B1)
        p["Piercing line"] = dn & bear1 & big1 & bull & (O < C1) & (C > (O1 + C1) / 2) & (C < O1)
        p["Bullish harami"] = dn & bear1 & big1 & bull & (O > C1) & (C < O1) & (body < 0.6 * B1)
        p["Bullish harami cross"] = dn & bear1 & big1 & doji & (np.maximum(O, C) < O1) & (np.minimum(O, C) > C1)
        p["Tweezer bottom"] = dn & bear1 & bull & (np.abs(L - L1) <= 0.1 * A)
        ms = dn2 & bear2 & big2 & small1 & (np.maximum(O1, C1) < C2 + 0.2 * A) & bull & (C > (O2 + C2) / 2)
        p["Morning star"] = ms
        p["Morning doji star"] = dn2 & bear2 & big2 & doji1 & (np.maximum(O1, C1) < C2 + 0.2 * A) & bull & (C > (O2 + C2) / 2)
        p["Three white soldiers"] = (bull & bull1 & bull2 & (C > C1) & (C1 > C2) & (O > O1) & (O < C1) & (O1 > O2) & (O1 < C2) & (up_w <= 0.3 * body) &
                                     (sh(up_w, 1) <= 0.3 * B1) & (body >= 0.4 * A) & (B1 >= 0.4 * A) & (B2 >= 0.4 * A))
        p["Three inside up"] = dn2 & bear2 & big2 & bull1 & (sh(O, 1) > C2) & (sh(C, 1) < O2) & bull & (C > O2)
        p["Three outside up"] = dn2 & bear2 & bull1 & (O1 <= C2) & (C1 >= O2) & (B1 > B2) & bull & (C > C1)
        lb4 = sh((bull & (body >= 0.5 * A)).astype(float), 4) > 0
        p["Rising three methods"] = bull & (body >= 0.5 * A) & lb4 & bear1 & bear2 & (sh(bear.astype(float), 3) > 0)
        p["Rising three methods"] &= (np.maximum.reduce([H1, H2, sh(H, 3)]) < H4) & (np.minimum.reduce([L1, L2, sh(L, 3)]) > L4) & (C > C4)
        p["Bullish belt hold"] = dn & bull & (lo_w <= 0.05 * rng) & (body >= 0.6 * rng) & (rng >= 1.0 * A)
        p["Three-line strike (bull)"] = dn3 & (sh(bear.astype(float), 3) > 0)
        p["Three-line strike (bull)"] &= bear2 & bear1 & (C1 < C2) & (C2 < C3) & bull & (O <= C1) & (C >= O3)
        p["Bullish kicker"] = bear1 & big1 & bull & (O >= O1) & (body >= 0.8 * rng) & (body >= 0.8 * A)
        p["Matching low"] = dn & bear1 & bear & (np.abs(C - C1) <= 0.05 * A)
        p["Homing pigeon"] = dn & bear1 & big1 & bear & (O < O1) & (O > C1) & (C > C1) & (C < O1) & (body < B1)
        p["Bullish abandoned baby"] = dn2 & bear2 & big2 & doji1 & (H1 < L2) & bull & (L > H1)
    return {k: np.nan_to_num(v.astype(float)) > 0 for k, v in p.items()}


def candle_signals(O, H, L, C, A):
    out = []
    n = len(C)
    P = candles(O, H, L, C, A)
    span = {"Morning star": 3, "Morning doji star": 3, "Three white soldiers": 3, "Three inside up": 3, "Three outside up": 3, "Rising three methods": 5, "Three-line strike (bull)": 4,
            "Bullish engulfing": 2, "Piercing line": 2, "Bullish harami": 2, "Bullish harami cross": 2, "Tweezer bottom": 2, "Bullish kicker": 2, "Matching low": 2, "Homing pigeon": 2,
            "Bullish abandoned baby": 3}
    for name, m in P.items():
        k = span.get(name, 1)
        lowpat = pd.Series(L).rolling(k, min_periods=k).min().to_numpy()
        for t in np.flatnonzero(m & np.isfinite(A) & np.isfinite(lowpat)):
            stop = lowpat[t] - 0.1 * A[t]
            risk = max(C[t] - stop, 0.5 * A[t])
            stop = C[t] - risk
            out.append((int(t), name, float(stop), float(C[t] + 2 * risk)))
    return out


# ------------------------------------------------------------------------------------------------------------------ chart patterns
def _first_break(C, t0, t1, level, inval):
    """First bar in (t0, t1] with close above level(t); None if a close below `inval` comes first.  level is a callable of the bar index."""
    n = len(C)
    t1 = min(t1, n - 1)
    for t in range(t0 + 1, t1 + 1):
        if C[t] < inval:
            return None
        if C[t] > level(t):
            return t
    return None


def chart_signals(O, H, L, C, A):
    n = len(C)
    phi, plo = pivots(H, L)
    ev = sorted([(i + W, 1, i) for i in phi] + [(i + W, 0, i) for i in plo])        # (confirm bar, is_high, pivot bar)
    his, los = [], []
    found = {}

    def add(name, t, stop, target):
        if t is None or not (stop < C[t] < target):
            return
        found.setdefault((name, t), (int(t), name, float(stop), float(target)))

    for c, is_hi, i in ev:
        (his if is_hi else los).append((i, float(H[i] if is_hi else L[i])))
        a = A[c]
        if not np.isfinite(a) or a <= 0:
            continue
        # keep the structure of recent pivots only
        hs = [p for p in his[-12:] if c - p[0] <= 140][-4:]
        ls = [p for p in los[-12:] if c - p[0] <= 140][-4:]
        if not is_hi and len(ls) >= 2:
            (i1, p1), (i2, p2) = ls[-2], ls[-1]
            neck = H[i1:i2 + 1].max()
            hgt = neck - min(p1, p2)
            # double bottom
            if 8 <= i2 - i1 <= 100 and abs(p2 - p1) <= 0.5 * a and hgt >= 2.5 * a and L[i1:i2 + 1].min() >= min(p1, p2) - 0.1 * a and C[c] <= neck:
                stop = min(p1, p2) - 0.25 * a
                add("Double bottom", _first_break(C, c, c + 60, lambda t: neck, stop), stop, neck + hgt)
            # triple bottom
            if len(ls) >= 3:
                (i0, p0) = ls[-3]
                lows3 = [p0, p1, p2]
                neck3 = H[i0:i2 + 1].max()
                h3 = neck3 - min(lows3)
                if i1 - i0 >= 6 and i2 - i1 >= 6 and i2 - i0 <= 140 and max(lows3) - min(lows3) <= 0.6 * a and h3 >= 2.5 * a and C[c] <= neck3:
                    stop = min(lows3) - 0.25 * a
                    add("Triple bottom", _first_break(C, c, c + 60, lambda t: neck3, stop), stop, neck3 + h3)
                # inverse head & shoulders: LS=p0, Head=p1, RS=p2
                if p1 < min(p0, p2) - 1.0 * a and abs(p0 - p2) <= 1.0 * a and i1 - i0 >= 6 and i2 - i1 >= 6:
                    j1 = i0 + int(np.argmax(H[i0:i1 + 1]))
                    j2 = i1 + int(np.argmax(H[i1:i2 + 1]))
                    if j2 > j1:
                        sl = (H[j2] - H[j1]) / (j2 - j1)
                        line = lambda t, j1=j1, sl=sl: H[j1] + sl * (t - j1)      # noqa: E731
                        hh = line(i1) - p1
                        if hh >= 2.5 * a and C[c] <= line(c):
                            stop = p2 - 0.25 * a
                            tb = _first_break(C, c, c + 60, line, stop)
                            if tb is not None:
                                add("Inverse head & shoulders", tb, stop, line(tb) + hh)
            # ascending triangle: flat top (last two highs) + rising lows
            if len(hs) >= 2 and p2 > p1 + 0.3 * a:
                (h1i, h1), (h2i, h2) = hs[-2], hs[-1]
                res = max(h1, h2)
                if abs(h1 - h2) <= 0.5 * a and min(h1i, i1) >= c - 120 and c - min(h1i, i1) >= 16 and C[c] <= res and res - p1 >= 2.5 * a:
                    stop = p2 - 0.25 * a
                    add("Ascending triangle", _first_break(C, c, c + 50, lambda t: res, stop), stop, res + (res - p1))
            # rectangle: flat top and flat bottom
            if len(hs) >= 2 and abs(p2 - p1) <= 0.5 * a:
                (h1i, h1), (h2i, h2) = hs[-2], hs[-1]
                res = max(h1, h2)
                if abs(h1 - h2) <= 0.5 * a and c - min(h1i, i1) >= 16 and res - max(p1, p2) >= 2.5 * a and C[c] <= res:
                    stop = min(p1, p2) - 0.25 * a
                    add("Rectangle (up)", _first_break(C, c, c + 50, lambda t: res, stop), stop, res + (res - min(p1, p2)))
            # symmetrical triangle / falling wedge need two highs and two lows
            if len(hs) >= 2:
                (h1i, h1), (h2i, h2) = hs[-2], hs[-1]
                if h2i > h1i and i2 > i1 and c - min(h1i, i1) >= 16 and max(h1i, h2i, i1, i2) - min(h1i, i1) <= 120:
                    s_hi = (h2 - h1) / (h2i - h1i)
                    s_lo = (p2 - p1) / (i2 - i1)
                    line = lambda t, h1i=h1i, h1=h1, s_hi=s_hi: h1 + s_hi * (t - h1i)      # noqa: E731
                    start_h = line(min(h1i, i1)) - (p1 + s_lo * (min(h1i, i1) - i1))
                    if start_h >= 2.5 * a and C[c] <= line(c):
                        stop = p2 - 0.25 * a
                        if s_hi < -0.01 * a and s_lo > 0.01 * a:                      # converging: falling highs, rising lows
                            tb = _first_break(C, c, c + 50, line, stop)
                            if tb is not None:
                                add("Symmetrical triangle (up)", tb, stop, line(tb) + start_h)
                        elif s_hi < -0.01 * a and s_lo < -0.01 * a and s_lo > s_hi:    # both falling, lows less steeply -> falling wedge
                            tb = _first_break(C, c, c + 50, line, stop)
                            if tb is not None:
                                add("Falling wedge", tb, stop, line(tb) + start_h)
        # cup & handle: event = new low pivot (handle low); rims = the last two high pivots before it
        if not is_hi and len(hs) >= 2 and len(ls) >= 1:
            (r1i, r1), (r2i, r2) = hs[-2], hs[-1]
            hl_i, hl = los[-1]
            if hl_i > r2i and 30 <= r2i - r1i <= 140:
                bottom = L[r1i:r2i + 1].min()
                depth = min(r1, r2) - bottom
                bi = r1i + int(np.argmin(L[r1i:r2i + 1]))
                if (depth >= 6 * a and abs(r1 - r2) <= 0.3 * depth and 0.25 <= (bi - r1i) / (r2i - r1i) <= 0.75 and 0.1 * depth <= r2 - hl <= 0.5 * depth
                        and hl > bottom + 0.5 * depth):
                    rim = max(r1, r2)
                    stop = hl - 0.25 * a
                    if C[c] <= rim:
                        add("Cup & handle", _first_break(C, c, c + 40, lambda t: rim, stop), stop, rim + depth)
    return list(found.values())


def flag_range_signals(O, H, L, C, A):
    out = []
    n = len(C)
    s = lambda x: pd.Series(x)       # noqa: E731
    with np.errstate(invalid="ignore"):
        for f in (6, 10, 14):
            fh = s(H).shift(1).rolling(f).max().to_numpy()                  # highest high of the f bars BEFORE t
            fl = s(L).shift(1).rolling(f).min().to_numpy()
            pole_low = s(L).shift(f + 1).rolling(12).min().to_numpy()      # lowest low of the 12 bars before the flag
            pole = fh - pole_low
            fh_prev = s(H).shift(2).rolling(f).max().to_numpy()
            brk = (C > fh) & ~(sh(C, 1) > fh_prev)
            ok = brk & (pole >= 5 * A) & ((fh - fl) <= 0.5 * pole) & (sh(C, 1) <= sh(C, f) + 0.5 * A)
            for t in np.flatnonzero(ok & np.isfinite(A)):
                stop = fl[t] - 0.25 * A[t]
                if stop < C[t] < C[t] + pole[t]:
                    out.append((int(t), "Bull flag / pennant", float(stop), float(C[t] + pole[t])))
        for N, name in ((50, "Range breakout 50"), (100, "Range breakout 100")):
            hh = s(H).shift(1).rolling(N).max().to_numpy()
            hh_prev = s(H).shift(2).rolling(N).max().to_numpy()
            ok = (C > hh) & ~(sh(C, 1) > hh_prev) & np.isfinite(A)
            for t in np.flatnonzero(ok):
                out.append((int(t), name, float(C[t] - 2 * A[t]), float(C[t] + 4 * A[t])))
    return out


def gap_signals(O, H, L, C, A, first_of_day):
    out = []
    prevH = sh(H, 1)
    prevC = sh(C, 1)
    with np.errstate(invalid="ignore"):
        ok = first_of_day & (O > prevH) & ((O - prevC) >= 1.0 * sh(A, 1)) & (C > O)
    for t in np.flatnonzero(ok & np.isfinite(A)):
        stop = L[t] - 0.1 * A[t]
        risk = max(C[t] - stop, 0.5 * A[t])
        out.append((int(t), "Gap up", float(C[t] - risk), float(C[t] + 2 * risk)))
    return out


def detect(O, H, L, C, A, first_of_day):
    sigs = candle_signals(O, H, L, C, A) + chart_signals(O, H, L, C, A) + flag_range_signals(O, H, L, C, A) + gap_signals(O, H, L, C, A, first_of_day)
    return sigs


def detect_both(O, H, L, C, A, first_of_day):
    """-> (bullish signals on the real series, bearish signals = bullish detector on the mirrored series, renamed)."""
    bull = detect(O, H, L, C, A, first_of_day)
    bear = [(t, BEAR_OF[nm], stop, tgt) for t, nm, stop, tgt in detect(-O, -L, -H, -C, A, first_of_day)]
    # mirrored stop/target are in mirrored units -> map back
    bear = [(t, nm, -stop, -tgt) for t, nm, stop, tgt in bear]
    return bull, bear
