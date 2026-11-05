"""VWAP trend pullback: in a clear intraday trend (Supertrend direction agrees with price above/below
VWAP), buy dips to VWAP in an uptrend / sell rallies to VWAP in a downtrend, rather than fading it. The
opposite philosophy to vwap_reversion.py - this is a continuation strategy, that one is a reversal
strategy - both compete in the strategy pool and the ensemble learns which regime favours which.
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class VwapTrendPullback(Strategy):
    strategy_id = "vwap_trend_pullback"
    horizon = Horizon.INTRADAY
    default_params = {
        "touch_atr_tolerance": 0.3,   # how close to VWAP counts as "touching" it
        "stop_atr_buffer": 0.5,
        "target_r_multiples": (1.0, 2.0),
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        out: list[Signal] = []
        for i in range(1, len(df)):
            row = df.iloc[i]
            if pd.isna(row.get("vwap")) or pd.isna(row.get("supertrend_dir")) or pd.isna(row["atr_14"]):
                continue
            if row["atr_14"] == 0 or row["ts"].time() > cutoff:
                continue
            near_vwap = abs(row["low"] - row["vwap"]) <= p["touch_atr_tolerance"] * row["atr_14"] or \
                       abs(row["high"] - row["vwap"]) <= p["touch_atr_tolerance"] * row["atr_14"]
            uptrend = row["supertrend_dir"] == 1 and row["close"] > row["vwap"]
            downtrend = row["supertrend_dir"] == -1 and row["close"] < row["vwap"]
            if uptrend and near_vwap and row["close"] > row["open"]:
                entry = float(row["close"])
                stop = row["vwap"] - p["stop_atr_buffer"] * row["atr_14"]
                out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon, stop_loss=stop,
                                  strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                                  entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                                  reason="uptrend pullback to VWAP", regime=row.get("regime")))
            elif downtrend and near_vwap and row["close"] < row["open"]:
                entry = float(row["close"])
                stop = row["vwap"] + p["stop_atr_buffer"] * row["atr_14"]
                out.append(Signal(symbol=ctx.symbol, side=Side.SELL, horizon=self.horizon, stop_loss=stop,
                                  strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                                  entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                                  reason="downtrend rally to VWAP", regime=row.get("regime")))
        return out
