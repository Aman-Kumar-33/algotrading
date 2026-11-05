"""Pullback-in-uptrend mean reversion: buy a short-term oversold dip (RSI(2) very low) in a stock whose
daily close is still above its 200-day moving average (`daily_trend` from build_features). Expected to
behave opposite to the trend/momentum strategies in this pool (higher win rate, smaller winners) - see
the reference trading guide discussed 2026-11-05: "pullback in an uptrend" is one of the two edge
families called out as holding up in Indian large/mid caps.
"""
from __future__ import annotations

from backend.core.models import Horizon, Side, Signal
from backend.features.indicators import rsi
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class MeanReversionPullback(Strategy):
    strategy_id = "mean_reversion_pullback"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "rsi_window": 2,
        "rsi_oversold": 10.0,
        "stop_atr_mult": 1.5,
        "target_r_multiples": (1.0,),   # smaller winners by design - take profit quickly
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        if "daily_trend" not in df.columns:
            return []
        r2 = rsi(df["close"], p["rsi_window"])
        out: list[Signal] = []
        for i in range(1, len(df)):
            row = df.iloc[i]
            trend = row["daily_trend"]
            atr = row["atr_14"]
            if trend != 1.0 or atr is None or atr != atr or atr <= 0:
                continue
            if r2.iloc[i] >= p["rsi_oversold"] or r2.iloc[i - 1] < p["rsi_oversold"]:
                continue   # only the bar RSI first drops below the threshold - not every bar it stays low
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * atr
            out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=f"RSI({p['rsi_window']})={r2.iloc[i]:.1f} oversold, above 200DMA",
                              regime=row.get("regime")))
        return out
