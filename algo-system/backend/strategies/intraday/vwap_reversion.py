"""VWAP reversion: when price stretches far from the session VWAP and then prints a turning candle
back toward it, fade the move. Target is VWAP itself (the mean it's reverting to); stop is just beyond
the extreme of the stretch.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext


class VwapReversion(Strategy):
    strategy_id = "vwap_reversion"
    horizon = Horizon.INTRADAY
    default_params = {
        "entry_atr_mult": 2.0,      # how many ATRs away from VWAP counts as "stretched"
        "stop_atr_buffer": 0.3,
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        out: list[Signal] = []
        for i in range(1, len(df)):
            row = df.iloc[i]
            if pd.isna(row.get("vwap")) or pd.isna(row["atr_14"]) or row["atr_14"] == 0:
                continue
            if row["ts"].time() > cutoff:
                continue
            distance = (row["close"] - row["vwap"]) / row["atr_14"]
            # a green candle while still stretched (not "close > prior close", which would fight the
            # distance condition itself - a strong same-bar recovery pulls the close back toward VWAP)
            turning_up = row["close"] > row["open"]
            turning_down = row["close"] < row["open"]
            if distance <= -p["entry_atr_mult"] and turning_up:
                stop = row["low"] - p["stop_atr_buffer"] * row["atr_14"]
                out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=stop,
                                  strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                                  entry=float(row["close"]), targets=[float(row["vwap"])],
                                  reason=f"VWAP reversion long ({distance:.1f} ATR below VWAP)",
                                  regime=row.get("regime")))
            elif distance >= p["entry_atr_mult"] and turning_down:
                stop = row["high"] + p["stop_atr_buffer"] * row["atr_14"]
                out.append(Signal(symbol=ctx.symbol, side=Side.SELL, horizon=self.horizon, stop_loss=stop,
                                  strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                                  entry=float(row["close"]), targets=[float(row["vwap"])],
                                  reason=f"VWAP reversion short ({distance:.1f} ATR above VWAP)",
                                  regime=row.get("regime")))
        return out
