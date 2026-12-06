"""Causal 'turning point' signals for the early-entry / early-exit MACD strategies (RESEARCH ONLY).

Every signal at bar i uses bars <= i only (a swing low "confirmed k bars later" is only visible k bars after the low); the engine fills it at the next bar's open
(or the 15:00 close).  A signal-line turn-up is IDENTICAL to the MACD bull cross for a 9-EMA signal line (checked: 34,586 / 34,586 bars), so strategy 2 is built from
the signal line's LEVEL (stochastic position inside its own recent range) plus the MACD line's own turn.

entry kinds   h_turn   histogram rising for `ek` bars while below the signal line (hist < 0)
              m_turn   MACD line rising for `ek` bars while the MACD is below its signal
              p_turn   close `ek` bars ago was the lowest close of the last `ew` bars and the MACD is below its signal  (a confirmed swing low)
              pred     histogram < 0 and rising and projected to reach 0 within `em` bars
              s_low    signal line in the bottom `elo` of its last `ew` bars AND the MACD line rose for `ek` bars
exit kinds    h_peak / m_peak / p_peak / s_high  the mirror images (only while the MACD is above its signal)  |  xdn  = the MACD bear-cross EVENT
Each entry fires at most once per bear phase (and per day for intraday) unless cfg["once"] is False.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import research_swing as rs

ENTRY_KINDS = ("h_turn", "m_turn", "p_turn", "pred", "s_low")
EXIT_KINDS = ("h_peak", "m_peak", "p_peak", "s_high", "xdn")
_cache: dict = {}


def _mac(S):
    k = ("mac", S.sym)
    if k not in _cache:
        mac, sig, bull, below, cross = rs.macd_arrays(S.c)
        valid = ~(np.isnan(mac) | np.isnan(sig))
        _cache[k] = (mac, sig, np.where(valid, mac - sig, np.nan), valid, np.cumsum(cross))
    return _cache[k]


def _run(d: np.ndarray, k: int, sign: int) -> np.ndarray:
    """True on the bar where d has moved in `sign` direction for k consecutive bars for the FIRST time (a run reaching length k)."""
    ok = (d * sign > 0) & ~np.isnan(d)
    run = ok.copy()
    for j in range(1, k):
        run &= np.r_[np.zeros(j, bool), ok[:-j]]
    prev = np.r_[False, run[:-1]]
    return run & ~prev


def _swing(c: np.ndarray, w: int, k: int, low: bool) -> np.ndarray:
    """close[i-k] is the lowest (highest) close of [i-k-w, i]; the extreme is confirmed at bar i (no bar after i is used)."""
    s = pd.Series(c)
    r = s.rolling(w + k + 1)
    ext = (r.min() if low else r.max()).to_numpy()
    out = np.zeros(len(c), bool)
    out[k:] = c[:-k] == ext[k:] if k > 0 else c == ext
    # the swing must be a strict move away: the confirming bar is on the right side of the extreme
    out[k:] &= (c[k:] > c[:-k]) if low else (c[k:] < c[:-k])
    return out & ~np.isnan(ext)


def _stoch(sig: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(sig)
    lo, hi = s.rolling(w).min().to_numpy(), s.rolling(w).max().to_numpy()
    return (sig - lo) / np.where(hi - lo > 0, hi - lo, np.nan)


def depth(S: rs.Stock, d: float) -> np.ndarray:
    k = ("depth", S.sym)
    if k not in _cache:
        _cache[k] = (pd.Series(S.c).rolling(26, min_periods=1).max().to_numpy() - S.c) / np.maximum(S.atr, 1e-9)
    return _cache[k] >= d


def _once(fire: np.ndarray, phase: np.ndarray, day_id: np.ndarray | None) -> np.ndarray:
    idx = np.flatnonzero(fire)
    if len(idx) == 0:
        return fire
    key = phase[idx].astype(np.int64) * 100000 + (day_id[idx] if day_id is not None else 0)
    _, first = np.unique(key, return_index=True)
    out = np.zeros(len(fire), bool)
    out[idx[first]] = True
    return out


def entry(S: rs.Stock, x, cfg: dict) -> np.ndarray:
    kind = cfg["entry"]
    ek, ew, elo, em = int(cfg.get("ek", 1)), int(cfg.get("ew", 12)), float(cfg.get("elo", 0.1)), float(cfg.get("em", 3))
    mac, sig, hist, valid, phase = _mac(S)
    below = valid & (hist < 0)
    if kind == "h_turn":
        f = _run(np.diff(hist, prepend=np.nan), ek, +1) & below
    elif kind == "m_turn":
        f = _run(np.diff(mac, prepend=np.nan), ek, +1) & below
    elif kind == "p_turn":
        f = _swing(S.c, ew, ek, True) & below
    elif kind == "pred":
        dh = np.diff(hist, prepend=np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            eta = -hist / dh
        f = below & (dh > 0) & (eta <= em)
        f = f & ~np.r_[False, f[:-1]]
    elif kind == "s_low":
        z = _stoch(sig, ew)
        f = (z <= elo) & _run(np.diff(mac, prepend=np.nan), ek, +1)
    else:
        raise ValueError(kind)
    f = f & valid
    if cfg.get("once", True):
        f = _once(f, phase, x.day_id if cfg["mode"] == "intra" else None)
    return f


def exit(S: rs.Stock, cfg: dict) -> np.ndarray:
    kind = cfg["exit"]
    xk, xw, xhi = int(cfg.get("xk", 1)), int(cfg.get("xw", 12)), float(cfg.get("xhi", 0.9))
    mac, sig, hist, valid, phase = _mac(S)
    above = valid & (hist > 0)
    if kind == "h_peak":
        f = _run(np.diff(hist, prepend=np.nan), xk, -1) & above
    elif kind == "m_peak":
        f = _run(np.diff(mac, prepend=np.nan), xk, -1) & above
    elif kind == "p_peak":
        f = _swing(S.c, xw, xk, False) & above
    elif kind == "s_high":
        z = _stoch(sig, xw)
        f = (z >= xhi) & _run(np.diff(mac, prepend=np.nan), xk, -1)
    elif kind == "xdn":
        below = valid & (hist < 0)
        f = below & np.r_[False, ~below[:-1] & valid[:-1]]
    else:
        raise ValueError(kind)
    return f & valid
