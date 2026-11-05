"""Time-series momentum (Moskowitz, Ooi & Pedersen 2012 style, per the research sample chart): if an
instrument's trailing return over the lookback is positive, go long; if negative, go short. Signals only
on a direction *flip* (not every bar the trend persists), sized by inverse volatility in spirit (ATR-based
stop reflects that here; true inverse-vol position sizing is a Phase 4 concern).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext


class TimeSeriesMomentum(Strategy):
    strategy_id = "time_series_momentum"
    horizon = Horizon.LONG_TERM
    default_params = {
        "lookback_days": 252,
        "stop_atr_mult": 3.0,
        "allow_short": False,   # delivery shorts aren't placeable in the NSE cash segment
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        lookback = p["lookback_days"]
        trailing_return = df["close"] / df["close"].shift(lookback) - 1
        direction = pd.Series(np.sign(trailing_return.to_numpy()), index=df.index)  # NaN stays NaN (sign(nan)=nan)
        prev_direction = direction.shift(1)
        flip = (direction != prev_direction) & direction.notna() & prev_direction.notna()
        out: list[Signal] = []
        for i in range(lookback, len(df)):
            if not flip.iloc[i] or direction.iloc[i] == 0 or pd.isna(df["atr_14"].iloc[i]):
                continue
            row = df.iloc[i]
            side = Side.BUY if direction.iloc[i] == 1 else Side.SELL
            if side == Side.SELL and not p["allow_short"]:
                continue
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * row["atr_14"] if side == Side.BUY else \
                   entry + p["stop_atr_mult"] * row["atr_14"]
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=[],
                              reason=f"{lookback}-day momentum turned {'positive' if side == Side.BUY else 'negative'}",
                              regime=row.get("regime")))
        return out
