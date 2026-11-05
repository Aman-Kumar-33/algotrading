"""9/21 EMA crossover: 9-EMA crossing above the 21-EMA is treated as a fresh bullish trend start (buy),
crossing below as bearish (sell). A standalone trend-following signal, deliberately simple (2 params) -
see the reference trading guide discussed 2026-11-05 on keeping edges to ~4-6 parameters.
"""
from __future__ import annotations

from backend.core.models import Horizon, Side, Signal
from backend.features.indicators import ema
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class EmaCrossover(Strategy):
    strategy_id = "ema_crossover"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "fast": 9,
        "slow": 21,
        "stop_atr_mult": 1.5,
        "target_r_multiples": (1.5, 3.0),
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        fast = ema(df["close"], p["fast"])
        slow = ema(df["close"], p["slow"])
        out: list[Signal] = []
        for i in range(1, len(df)):
            row = df.iloc[i]
            atr = row["atr_14"]
            if atr is None or atr != atr or atr <= 0:
                continue
            prev_diff, diff = fast.iloc[i - 1] - slow.iloc[i - 1], fast.iloc[i] - slow.iloc[i]
            if prev_diff <= 0 < diff:
                side, reason = Side.BUY, f"{p['fast']}/{p['slow']} EMA bullish cross"
            elif prev_diff >= 0 > diff:
                side, reason = Side.SELL, f"{p['fast']}/{p['slow']} EMA bearish cross"
            else:
                continue
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * atr if side == Side.BUY else entry + p["stop_atr_mult"] * atr
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=reason, regime=row.get("regime")))
        return out
