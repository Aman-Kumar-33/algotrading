"""RSI divergence reversal: price makes a new extreme but RSI doesn't confirm it - momentum is fading
even though price is still pushing further. Bullish divergence: a lower price low with a higher RSI low.
Bearish divergence: a higher price high with a lower RSI low high. Built on the same confirmed swing
sequence as the chart patterns (backend.features.patterns.chart_patterns.zigzag_pivots).
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.features.patterns.chart_patterns import zigzag_pivots
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class RsiDivergence(Strategy):
    strategy_id = "rsi_divergence"
    horizon = Horizon.INTRADAY
    default_params = {
        "min_price_diff_atr": 0.2,   # the two swings must actually differ in price by this much (in ATR)
        "min_rsi_diff": 3.0,         # ...and in RSI by at least this many points, or it's noise
        "stop_atr_buffer": 0.3,
        "target_r_multiples": (1.0, 2.0),
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        pivots = zigzag_pivots(df["swing_high_confirmed"], df["swing_low_confirmed"],
                              df["swing_high_price_confirmed"], df["swing_low_price_confirmed"])
        out: list[Signal] = []
        last_low = last_high = None   # (idx, price, rsi)
        for piv in pivots:
            rsi = df["rsi_14"].iloc[piv.idx]
            atr = df["atr_14"].iloc[piv.idx]
            if pd.isna(rsi) or pd.isna(atr):
                continue
            if piv.kind == "L":
                if last_low is not None and piv.price < last_low[1] - p["min_price_diff_atr"] * atr and \
                        rsi > last_low[2] + p["min_rsi_diff"]:
                    row = df.iloc[piv.idx]
                    if row["ts"].time() <= cutoff:
                        entry = float(row["close"])
                        stop = piv.price - p["stop_atr_buffer"] * atr
                        out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon,
                                          stop_loss=stop, strategy_id="", strategy_version="", ts=row["ts"],
                                          timeframe=ctx.timeframe, entry=entry,
                                          targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                                          reason="bullish RSI divergence", regime=row.get("regime")))
                last_low = (piv.idx, piv.price, rsi)
            else:
                if last_high is not None and piv.price > last_high[1] + p["min_price_diff_atr"] * atr and \
                        rsi < last_high[2] - p["min_rsi_diff"]:
                    row = df.iloc[piv.idx]
                    if row["ts"].time() <= cutoff:
                        entry = float(row["close"])
                        stop = piv.price + p["stop_atr_buffer"] * atr
                        out.append(Signal(symbol=ctx.symbol, side=Side.SELL, horizon=self.horizon,
                                          stop_loss=stop, strategy_id="", strategy_version="", ts=row["ts"],
                                          timeframe=ctx.timeframe, entry=entry,
                                          targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                                          reason="bearish RSI divergence", regime=row.get("regime")))
                last_high = (piv.idx, piv.price, rsi)
        return out
