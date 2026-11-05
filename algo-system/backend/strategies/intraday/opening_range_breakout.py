"""Opening Range Breakout: once the first N minutes of the session have printed, trade a close beyond
that range. Long above the range high, short below the range low. Stop at the opposite side of the
range (or an ATR buffer if the range is unusually tight); targets at fixed R-multiples.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class OpeningRangeBreakout(Strategy):
    strategy_id = "orb"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {
        "min_atr_buffer_mult": 0.5,     # stop is at least this many ATRs from entry, even if the range is tighter
        "volume_confirm_ratio": 1.2,    # breakout bar's volume must be at least this multiple of the recent average
        "target_r_multiples": (1.0, 2.0),
        "no_entry_after": "14:45",      # skip breakouts too close to square-off
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        out: list[Signal] = []
        established = df["or_established"].fillna(False).astype(bool)
        prev_established = established.shift(1).fillna(False).astype(bool)
        # only the *first* bar after the range is established, and only its first breakout, counts as
        # "the" ORB signal - later closes back inside and out again are a different setup (not this one)
        first_bar_after = established & ~prev_established
        for i in range(1, len(df)):
            if not established.iloc[i] or df["ts"].iloc[i].time() > cutoff:
                continue
            row = df.iloc[i]
            if pd.isna(row["or_high"]) or pd.isna(row["atr_14"]):
                continue
            vol_ok = row["volume"] >= p["volume_confirm_ratio"] * row["avg_volume"] if pd.notna(row["avg_volume"]) else True
            prev_close = df["close"].iloc[i - 1]
            long_break = prev_close <= df["or_high"].iloc[i - 1] and row["close"] > row["or_high"] if not first_bar_after.iloc[i] \
                else row["close"] > row["or_high"]
            short_break = prev_close >= df["or_low"].iloc[i - 1] and row["close"] < row["or_low"] if not first_bar_after.iloc[i] \
                else row["close"] < row["or_low"]
            if long_break and vol_ok:
                out.append(self._signal(ctx, row, Side.BUY, row["or_low"]))
            elif short_break and vol_ok:
                out.append(self._signal(ctx, row, Side.SELL, row["or_high"]))
        return out

    def _signal(self, ctx: StrategyContext, row: pd.Series, side: Side, range_edge: float) -> Signal:
        p = self.params
        entry = float(row["close"])
        buffer_stop = entry - p["min_atr_buffer_mult"] * row["atr_14"] if side == Side.BUY \
            else entry + p["min_atr_buffer_mult"] * row["atr_14"]
        stop = min(range_edge, buffer_stop) if side == Side.BUY else max(range_edge, buffer_stop)
        return Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop, strategy_id="",
                     strategy_version="", ts=row["ts"], timeframe=ctx.timeframe, entry=entry,
                     targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                     reason=f"opening range breakout ({'up' if side == Side.BUY else 'down'})",
                     regime=row.get("regime"))
