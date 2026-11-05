"""Quality + momentum factor rank: buy stocks with strong momentum *and* low recent volatility (a
price-based "quality" proxy - we don't have fundamentals yet, so stability of returns stands in for
balance-sheet quality). Ranks are the stock's own rolling percentile in each factor over its own
history; if `ctx.extra["momentum_percentile"]`/`["quality_percentile"]` are supplied (a true
cross-sectional rank across the whole universe, computed offline in Phase 3's research pipeline), those
are used instead - same pluggable-hook pattern as the news score in news_catalyst_momentum.py.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.features.regime import atr_percentile as rolling_percentile   # generic rolling-percentile-rank helper
from backend.strategies.base import Strategy, StrategyContext


class QualityMomentumRank(Strategy):
    strategy_id = "quality_momentum_rank"
    horizon = Horizon.LONG_TERM
    default_params = {
        "momentum_lookback": 126,     # ~6 months of trading days
        "volatility_lookback": 63,    # ~3 months
        "rank_history": 252,          # how much history the own-symbol percentile rank is computed over
        "top_pct": 0.8,               # composite rank must clear this percentile to buy
        "min_days_since_last_signal": 20,
        "stop_atr_mult": 3.0,
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        momentum = df["close"] / df["close"].shift(p["momentum_lookback"]) - 1
        daily_return = df["close"].pct_change()
        volatility = daily_return.rolling(p["volatility_lookback"], min_periods=p["volatility_lookback"]).std(ddof=0)

        momentum_pct = ctx.extra.get("momentum_percentile")
        quality_pct = ctx.extra.get("quality_percentile")
        if momentum_pct is None:
            momentum_pct = rolling_percentile(momentum, p["rank_history"])
        if quality_pct is None:
            quality_pct = 1.0 - rolling_percentile(volatility, p["rank_history"])   # lower vol -> higher quality

        composite = 0.5 * momentum_pct + 0.5 * quality_pct
        above = composite >= p["top_pct"]
        enters = above & ~above.shift(1).fillna(False).astype(bool)

        out: list[Signal] = []
        last_signal_i = -10 ** 9
        for i in range(len(df)):
            if not enters.iloc[i] or pd.isna(df["atr_14"].iloc[i]) or momentum.iloc[i] <= 0:
                continue
            if i - last_signal_i < p["min_days_since_last_signal"]:
                continue
            row = df.iloc[i]
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * row["atr_14"]
            out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=[], confidence=float(composite.iloc[i]) * 100,
                              reason=f"quality+momentum rank {composite.iloc[i]:.2f}", regime=row.get("regime")))
            last_signal_i = i
        return out
