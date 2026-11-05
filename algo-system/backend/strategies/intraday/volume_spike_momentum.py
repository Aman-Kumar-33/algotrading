"""Volume-spike momentum: a sudden burst of volume (multiple times the recent average) alongside a
strong directional candle usually means something changed (news, a large order, a level giving way) -
trade the breakout in the candle's direction, expecting follow-through.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class VolumeSpikeMomentum(Strategy):
    strategy_id = "volume_spike_momentum"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "volume_spike_ratio": 3.0,     # volume must be at least this multiple of the recent average
        "min_body_atr": 0.8,           # the candle's body must be a real move, not a spike on a doji
        "stop_atr_buffer": 0.3,
        "target_r_multiples": (1.0, 2.5),
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        out: list[Signal] = []
        for i in range(len(df)):
            row = df.iloc[i]
            if pd.isna(row.get("avg_volume")) or pd.isna(row.get("atr_14")) or row["atr_14"] == 0:
                continue
            if row["ts"].time() > cutoff or row["avg_volume"] == 0:
                continue
            spike = row["volume"] >= p["volume_spike_ratio"] * row["avg_volume"]
            body = abs(row["close"] - row["open"])
            strong_body = body >= p["min_body_atr"] * row["atr_14"]
            if not (spike and strong_body):
                continue
            side = Side.BUY if row["close"] > row["open"] else Side.SELL
            entry = float(row["close"])
            stop = (row["low"] - p["stop_atr_buffer"] * row["atr_14"]) if side == Side.BUY else \
                   (row["high"] + p["stop_atr_buffer"] * row["atr_14"])
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=f"volume spike {row['volume'] / row['avg_volume']:.1f}x average",
                              regime=row.get("regime")))
        return out
