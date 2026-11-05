"""Gap fill / gap-and-go: evaluated on each session's opening bar. A moderate gap that reverses on the
opening bar tends to "fill" back toward the prior close - fade it. A large gap that keeps pushing in its
own direction on the opening bar ("gap and go") tends to run - follow it. The size of the gap (relative
to ATR) decides which regime applies; whichever way the opening bar actually breaks decides the trade.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class GapFillAndGo(Strategy):
    strategy_id = "gap_fill_and_go"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "min_gap_atr": 0.5,           # smaller gaps aren't worth trading either way
        "large_gap_atr": 2.0,         # at/above this, treat it as a "gap and go" candidate instead of a fade
        "stop_atr_buffer": 1.0,
        "target_r_multiples": (1.0, 2.0),
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        day = df["ts"].dt.date
        first_of_day = day != day.shift(1)
        out: list[Signal] = []
        for i in range(1, len(df)):
            if not first_of_day.iloc[i]:
                continue
            row = df.iloc[i]
            prior_close = df["close"].iloc[i - 1]
            atr = row["atr_14"]
            if pd.isna(atr) or atr == 0 or pd.isna(prior_close):
                continue
            gap = row["open"] - prior_close
            gap_atr = gap / atr
            if abs(gap_atr) < p["min_gap_atr"]:
                continue
            continuing = (row["close"] > row["open"]) if gap > 0 else (row["close"] < row["open"])
            entry = float(row["close"])
            if abs(gap_atr) >= p["large_gap_atr"] and continuing:
                side = Side.BUY if gap > 0 else Side.SELL
                reason = f"gap-and-go ({gap_atr:.1f} ATR gap, continuing)"
                stop = row["low"] - p["stop_atr_buffer"] * atr if side == Side.BUY else \
                       row["high"] + p["stop_atr_buffer"] * atr
            elif not continuing:
                side = Side.SELL if gap > 0 else Side.BUY   # fade back toward the prior close
                reason = f"gap fill ({gap_atr:.1f} ATR gap, reversing)"
                stop = row["high"] + p["stop_atr_buffer"] * atr if side == Side.SELL else \
                       row["low"] - p["stop_atr_buffer"] * atr
            else:
                continue   # a moderate gap that's still continuing - neither setup is confirmed yet
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=reason, regime=row.get("regime")))
        return out
