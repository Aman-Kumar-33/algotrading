"""News-catalyst momentum: a sustained multi-bar surge in both price and volume usually means a real
catalyst (an order, a headline, a block deal) rather than routine noise - trade the continuation.

The news service itself is Phase 6 (not built yet). Until then this strategy runs on the mechanical
proxy alone (price + volume), with a pluggable `news_score` hook: pass a 0-1 Series in `ctx.extra` and
it's used as an extra filter; omit it and every mechanically-qualifying move passes (score defaults to
a neutral 0.5, and `news_score_min` defaults low enough to not block on it). Phase 6 only needs to start
populating `ctx.extra["news_score"]` - this strategy doesn't change.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class NewsCatalystMomentum(Strategy):
    strategy_id = "news_catalyst_momentum"
    horizon = Horizon.INTRADAY
    default_params = {
        "lookback_bars": 3,        # the surge is measured over this many bars, not a single candle
        "min_move_atr": 2.5,       # must be a genuinely large move, well beyond normal single-bar noise
        "min_volume_ratio": 2.0,   # average volume over the surge vs the recent baseline average
        "news_score_min": 0.4,     # neutral (no news service yet) passes this by default
        "stop_atr_mult": 1.0,
        "target_r_multiples": (1.5, 3.0),
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        lookback = p["lookback_bars"]
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        news_score = ctx.extra.get("news_score")   # Phase 6 hook - None until the news service exists
        out: list[Signal] = []
        for i in range(lookback, len(df)):
            row = df.iloc[i]
            atr = row["atr_14"]
            if pd.isna(atr) or atr == 0 or pd.isna(row.get("avg_volume")) or row["ts"].time() > cutoff:
                continue
            move = row["close"] - df["close"].iloc[i - lookback]
            move_atr = move / atr
            if abs(move_atr) < p["min_move_atr"]:
                continue
            surge_volume = df["volume"].iloc[i - lookback + 1: i + 1].mean()
            if row["avg_volume"] == 0 or surge_volume < p["min_volume_ratio"] * row["avg_volume"]:
                continue
            score = float(news_score.iloc[i]) if news_score is not None and pd.notna(news_score.iloc[i]) else 0.5
            if score < p["news_score_min"]:
                continue
            side = Side.BUY if move > 0 else Side.SELL
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * atr if side == Side.BUY else entry + p["stop_atr_mult"] * atr
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              confidence=score * 100,
                              reason=f"catalyst move {move_atr:.1f} ATR over {lookback} bars, "
                                    f"{surge_volume / row['avg_volume']:.1f}x volume",
                              regime=row.get("regime")))
        return out
