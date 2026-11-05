"""Scalping candidate: opening-range breakout filtered by VWAP side and relative volume, held a few
bars (not end-of-day like `orb`). Per the scalping reference guide this project is working from, the
guide's preferred edge family (order-flow imbalance) needs tick-level bid/ask/depth data this system
does not have - this is the guide's other, OHLCV-compatible family instead: ORB + VWAP, 1-15 min hold,
tight ATR stop, modest target (no real time-stop - this system's Signal/exit model has no "N minutes
after entry" exit primitive; square-off/stop/target is the only exit vocabulary available).
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class OrbVwapScalp(Strategy):
    strategy_id = "orb_vwap_scalp"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "stop_atr_mult": 1.2,            # tight: 1-1.5x short-timeframe ATR per the scalping guide
        "target_r_multiples": (1.0,),    # modest target - scalps don't run far
        "min_rel_volume": 1.3,           # today's bar volume vs its rolling average
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        out: list[Signal] = []
        established = df["or_established"].fillna(False).astype(bool)
        prev_established = established.shift(1).fillna(False).astype(bool)
        first_bar_after = established & ~prev_established
        for i in range(1, len(df)):
            if not established.iloc[i] or df["ts"].iloc[i].time() > cutoff:
                continue
            row = df.iloc[i]
            if pd.isna(row["or_high"]) or pd.isna(row["atr_14"]) or pd.isna(row.get("vwap")):
                continue
            rel_vol = row["volume"] / row["avg_volume"] if pd.notna(row.get("avg_volume")) and row["avg_volume"] else 0
            vol_ok = rel_vol >= p["min_rel_volume"]
            prev_close = df["close"].iloc[i - 1]
            long_break = (prev_close <= df["or_high"].iloc[i - 1] and row["close"] > row["or_high"]) \
                if not first_bar_after.iloc[i] else row["close"] > row["or_high"]
            short_break = (prev_close >= df["or_low"].iloc[i - 1] and row["close"] < row["or_low"]) \
                if not first_bar_after.iloc[i] else row["close"] < row["or_low"]
            # VWAP filter: only take the breakout in the direction VWAP already agrees with
            if long_break and vol_ok and row["close"] > row["vwap"]:
                out.append(self._signal(ctx, row, Side.BUY))
            elif short_break and vol_ok and row["close"] < row["vwap"]:
                out.append(self._signal(ctx, row, Side.SELL))
        return out

    def _signal(self, ctx: StrategyContext, row: pd.Series, side: Side) -> Signal:
        p = self.params
        entry = float(row["close"])
        stop = entry - p["stop_atr_mult"] * row["atr_14"] if side == Side.BUY \
            else entry + p["stop_atr_mult"] * row["atr_14"]
        return Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop, strategy_id="",
                     strategy_version="", ts=row["ts"], timeframe=ctx.timeframe, entry=entry,
                     targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                     reason=f"ORB+VWAP scalp ({'long' if side == Side.BUY else 'short'}, "
                            f"rel_vol={row['volume'] / row['avg_volume']:.1f}x)" if pd.notna(row.get("avg_volume")) and row["avg_volume"] else "ORB+VWAP scalp",
                     regime=row.get("regime"))
