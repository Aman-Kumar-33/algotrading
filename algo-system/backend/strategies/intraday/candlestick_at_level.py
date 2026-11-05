"""Candlestick pattern at a key level: any directional candlestick pattern (hammer, engulfing, harami,
stars, ...) is scored by backend.features.patterns.context_score - location at support/resistance/VWAP,
prior trend, volume, higher-timeframe agreement, regime - and only the highest-scoring, actionable
pattern on a bar becomes a signal. This is the "a pattern alone is weak, context makes it tradeable"
strategy from the plan.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.features.patterns import context_score as cs
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class CandlestickAtLevel(Strategy):
    strategy_id = "candlestick_at_level"
    horizon = Horizon.INTRADAY
    default_params = {
        "min_score": 65.0,
        "stop_atr_buffer": 0.3,        # added beyond the pattern candle's own extreme
        "target_r_multiples": (1.0, 2.0),
        "proximity_atr": 1.0,
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        patterns = df[[c for c in df.columns if c.startswith("cdl_")]].rename(columns=lambda c: c[4:])
        directional = patterns.loc[:, [c for c in patterns.columns if patterns[c].dtype != bool]]
        ctx_inputs = cs.ContextInputs(
            close=df["close"], atr=df["atr_14"], prior_trend=df["prior_trend"], volume=df["volume"],
            avg_volume=df["avg_volume"], regime=df["regime"], nearest_support=df["nearest_support"],
            nearest_resistance=df["nearest_resistance"], vwap=df.get("vwap"))
        scored = cs.score_patterns(directional, ctx_inputs, min_score=p["min_score"], proximity_atr=p["proximity_atr"])

        out: list[Signal] = []
        for i in range(len(df)):
            row = df.iloc[i]
            if not scored["actionable"].iloc[i] or row["ts"].time() > cutoff:
                continue
            pattern_name = scored["best_pattern"].iloc[i]
            direction = directional[pattern_name].iloc[i]
            side = Side.BUY if direction > 0 else Side.SELL
            entry = float(row["close"])
            atr = row["atr_14"]
            if pd.isna(atr):
                continue
            stop = (row["low"] - p["stop_atr_buffer"] * atr) if side == Side.BUY else \
                   (row["high"] + p["stop_atr_buffer"] * atr)
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              confidence=float(scored["best_score"].iloc[i]), patterns=[pattern_name],
                              reason=f"{pattern_name} at level (score {scored['best_score'].iloc[i]:.0f})",
                              regime=row.get("regime")))
        return out
