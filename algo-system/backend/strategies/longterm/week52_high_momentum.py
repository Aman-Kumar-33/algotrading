"""52-week-high momentum: a classic momentum factor - stocks making new 52-week highs tend to keep
outperforming for months afterward (the "52-week high effect"). Buy on a new high; initial stop is an
ATR multiple below entry, meant to be trailed up as the position runs (trailing management itself is a
Phase 4 execution concern, not this signal-generation layer).
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext


class Week52HighMomentum(Strategy):
    strategy_id = "week52_high_momentum"
    horizon = Horizon.LONG_TERM
    default_params = {
        "lookback_days": 252,
        "min_days_since_last_signal": 20,   # don't re-signal on every fresh tick at the top of a strong run
        "stop_atr_mult": 3.0,
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        lookback = p["lookback_days"]
        prior_high = df["high"].rolling(lookback, min_periods=lookback).max().shift(1)
        new_high = df["close"] > prior_high
        out: list[Signal] = []
        last_signal_i = -10 ** 9
        for i in range(len(df)):
            if not new_high.iloc[i] or pd.isna(df["atr_14"].iloc[i]):
                continue
            if i - last_signal_i < p["min_days_since_last_signal"]:
                continue
            row = df.iloc[i]
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * row["atr_14"]
            out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=[], reason=f"new {lookback}-day high", regime=row.get("regime")))
            last_signal_i = i
        return out
