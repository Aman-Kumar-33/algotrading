"""Price-action structure trading (GainzAlgo-style): trade Break of Structure (continuation, in the
direction the trend was already going) and Change of Character (the first sign of a reversal), using
the market-structure analysis from backend.features.price_action.analyze_structure. Stop goes beyond
the nearest order block on the entry side if one is active, else an ATR buffer.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class PriceActionStructure(Strategy):
    strategy_id = "price_action_structure"
    horizon = Horizon.INTRADAY
    default_params = {
        "trade_choch": True,
        "trade_bos": True,
        "stop_atr_mult": 1.0,
        "target_r_multiples": (1.5, 3.0),
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        out: list[Signal] = []
        for i in range(len(df)):
            row = df.iloc[i]
            fires = (p["trade_bos"] and row.get("struct_bos")) or (p["trade_choch"] and row.get("struct_choch"))
            if not fires or pd.isna(row.get("atr_14")) or row["ts"].time() > cutoff:
                continue
            side = Side.BUY if row["struct_trend"] == 1 else Side.SELL
            entry = float(row["close"])
            if side == Side.BUY:
                ob_stop = row.get("struct_bull_ob_low")
                stop = float(ob_stop) if pd.notna(ob_stop) else entry - p["stop_atr_mult"] * row["atr_14"]
            else:
                ob_stop = row.get("struct_bear_ob_high")
                stop = float(ob_stop) if pd.notna(ob_stop) else entry + p["stop_atr_mult"] * row["atr_14"]
            kind = "BOS (continuation)" if row.get("struct_bos") else "CHoCH (reversal)"
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=f"structure {kind}", regime=row.get("regime")))
        return out
