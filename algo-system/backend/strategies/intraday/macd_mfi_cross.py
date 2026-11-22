"""MACD/MFI intersection: MACD line crossing its signal line while the Money Flow Index is rising out of
oversold (or falling out of overbought, for sells) - momentum crossover confirmed by volume-weighted
money flow, not price alone. Deliberately simple (4 params).
"""
from __future__ import annotations

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class MacdMfiCross(Strategy):
    strategy_id = "macd_mfi_cross"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "mfi_oversold": 20.0,
        "mfi_overbought": 80.0,
        "mfi_lookback": 3,          # MFI must have crossed the threshold within this many bars
        "stop_atr_mult": 1.5,
        "target_r_multiples": (1.5, 3.0),
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        look = p["mfi_lookback"]
        out: list[Signal] = []
        for i in range(look, len(df)):
            row = df.iloc[i]
            atr, macd, macd_sig, mfi = row["atr_14"], row["macd"], row["macd_signal"], row["mfi_14"]
            prev_macd, prev_sig = df["macd"].iloc[i - 1], df["macd_signal"].iloc[i - 1]
            if any(v is None or v != v for v in (atr, macd, macd_sig, mfi, prev_macd, prev_sig)) or atr <= 0:
                continue
            mfi_window = df["mfi_14"].iloc[i - look:i + 1]
            macd_bull_cross = prev_macd <= prev_sig and macd > macd_sig
            macd_bear_cross = prev_macd >= prev_sig and macd < macd_sig
            mfi_rising_from_oversold = (mfi_window.iloc[:-1] <= p["mfi_oversold"]).any() and mfi > p["mfi_oversold"]
            mfi_falling_from_overbought = (mfi_window.iloc[:-1] >= p["mfi_overbought"]).any() and mfi < p["mfi_overbought"]
            if macd_bull_cross and mfi_rising_from_oversold:
                side, reason = Side.BUY, "MACD bull cross + MFI out of oversold"
            elif macd_bear_cross and mfi_falling_from_overbought:
                side, reason = Side.SELL, "MACD bear cross + MFI out of overbought"
            else:
                continue
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * atr if side == Side.BUY else entry + p["stop_atr_mult"] * atr
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=reason, regime=row.get("regime")))
        return out
