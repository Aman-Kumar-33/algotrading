"""Supertrend + ADX trend following: enter when Supertrend flips direction *and* ADX confirms the move
has real strength (not a whipsaw in a dead market). Stop at the Supertrend line itself, which trails as
the trade runs.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class SupertrendAdxTrend(Strategy):
    strategy_id = "supertrend_adx"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "adx_min": 20.0,
        "target_r_multiples": (1.5, 3.0),
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        out: list[Signal] = []
        flip = df["supertrend_dir"] != df["supertrend_dir"].shift(1)
        for i in range(1, len(df)):
            row = df.iloc[i]
            if not flip.iloc[i] or pd.isna(row.get("adx_14")) or pd.isna(row.get("supertrend")):
                continue
            if row["adx_14"] < p["adx_min"] or row["ts"].time() > cutoff:
                continue
            entry = float(row["close"])
            stop = float(row["supertrend"])
            side = Side.BUY if row["supertrend_dir"] == 1 else Side.SELL
            if (side == Side.BUY and stop >= entry) or (side == Side.SELL and stop <= entry):
                continue   # the flip bar's own line hasn't cleared the entry yet - wait for the next bar
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=f"Supertrend flip {'up' if side == Side.BUY else 'down'}, ADX {row['adx_14']:.0f}",
                              regime=row.get("regime")))
        return out
