"""Trend-following EMA 50/200 with an ATR trail: the classic golden-cross (EMA50 crosses above EMA200)
/ death-cross (EMA50 crosses below EMA200) system. Initial stop is an ATR multiple below (long) or
above (short) entry; meant to trail as the trend develops (trailing itself is a Phase 4 execution
concern - this layer only sets the initial protective stop).
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext


class TrendEmaCross(Strategy):
    strategy_id = "trend_ema_cross"
    horizon = Horizon.LONG_TERM
    default_params = {
        "fast_col": "ema_50",
        "slow_col": "ema_200",
        "stop_atr_mult": 3.0,
        "allow_short": False,       # delivery shorts aren't placeable in the NSE cash segment anyway
        "cross_band_pct": 0.01,     # Brock et al. 1992: a 1% band raised edge per signal and cut whipsaw
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        fast, slow = df[p["fast_col"]], df[p["slow_col"]]
        band = p["cross_band_pct"]
        # Hysteresis: the trend state only flips once fast clears slow by `band` - wiggles inside the band
        # around the crossover don't count, which is where most of the fee-burning flip-flops were.
        state = 0
        out: list[Signal] = []
        for i in range(len(df)):
            f, s = fast.iloc[i], slow.iloc[i]
            if pd.isna(f) or pd.isna(s):
                continue
            new_state = 1 if f > s * (1 + band) else -1 if f < s * (1 - band) else state
            flipped = new_state != state and state != 0
            first = state == 0
            state = new_state
            if first or not flipped:
                continue
            row = df.iloc[i]
            if pd.isna(row["atr_14"]):
                continue
            golden = state == 1
            if not golden and not p["allow_short"]:
                continue
            side = Side.BUY if golden else Side.SELL
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * row["atr_14"] if side == Side.BUY else \
                   entry + p["stop_atr_mult"] * row["atr_14"]
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=[],
                              reason=f"{'golden' if golden else 'death'} cross ({p['fast_col']}/{p['slow_col']})",
                              regime=row.get("regime")))
        return out
