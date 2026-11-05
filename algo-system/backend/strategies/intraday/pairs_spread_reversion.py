"""Pairs spread reversion: trade the mean-reverting spread of a cointegrated pair (found by a nightly
scan - backend.features.pairs.scan_pairs - not recomputed live). When the spread's z-score stretches
beyond `entry_z`, sell the expensive leg and buy the cheap one, expecting the spread to revert.

Needs `ctx.extra`:
    partner_symbol   the other leg's symbol
    partner_df       the partner's feature-enriched DataFrame, same `ts` index as ctx.df
    hedge_ratio, intercept   from pairs.engle_granger(y=ctx symbol, x=partner), done offline

Emits *two* signals per trigger (one for each leg) with opposite sides - a pairs trade is only a trade
if both legs are taken together. Target/stop prices are the spread's implied price for this leg assuming
the partner leg stays near its current price (a reasonable short-horizon approximation - the two legs'
actual joint exit is properly managed by real-time spread z-score in execution, not a fixed price).
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.features import pairs as pr
from backend.strategies.base import Strategy, StrategyContext


class PairsSpreadReversion(Strategy):
    strategy_id = "pairs_spread_reversion"
    horizon = Horizon.INTRADAY
    default_params = {
        "entry_z": 2.0,
        "exit_z": 0.5,
        "stop_z": 3.5,
        "zscore_window": 60,
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        partner_df = ctx.extra["partner_df"]
        partner_symbol = ctx.extra["partner_symbol"]
        hedge, intercept = ctx.extra["hedge_ratio"], ctx.extra.get("intercept", 0.0)
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()

        aligned = pd.concat([df[["ts", "close"]].rename(columns={"close": "y"}).set_index("ts"),
                            partner_df[["ts", "close"]].rename(columns={"close": "x"}).set_index("ts")],
                           axis=1, join="inner")
        spread = pr.spread(aligned["y"], aligned["x"], hedge, intercept)
        mean = spread.rolling(p["zscore_window"], min_periods=p["zscore_window"]).mean()
        std = spread.rolling(p["zscore_window"], min_periods=p["zscore_window"]).std(ddof=0)
        z = (spread - mean) / std.replace(0, float("nan"))

        out: list[Signal] = []
        in_position = 0   # +1 long-spread (long Y / short X), -1 short-spread, 0 flat
        for i in range(len(z)):
            zi = z.iloc[i]
            if pd.isna(zi):
                continue
            ts_i = z.index[i]
            if ts_i.time() > cutoff:
                continue
            x_now = aligned["x"].iloc[i]
            # exit check first (not elif) so a bar that both closes the old position and blows straight
            # through the opposite entry threshold can do both in the same bar, not lose the entry to
            # the next bar (or miss it entirely if z never revisits the threshold discretely)
            if (in_position == 1 and zi >= -p["exit_z"]) or (in_position == -1 and zi <= p["exit_z"]):
                in_position = 0   # reverted - flat again, free to re-enter this same bar if warranted
            if in_position == 0:
                if zi <= -p["entry_z"]:
                    # target = the same -exit_z level the state machine above will actually exit at
                    out.extend(self._pair_signals(ctx.symbol, partner_symbol, Side.BUY, ts_i, ctx.timeframe,
                                                  aligned["y"].iloc[i], x_now, hedge, intercept, mean.iloc[i],
                                                  std.iloc[i], p["stop_z"], -p["exit_z"]))
                    in_position = 1
                elif zi >= p["entry_z"]:
                    out.extend(self._pair_signals(ctx.symbol, partner_symbol, Side.SELL, ts_i, ctx.timeframe,
                                                  aligned["y"].iloc[i], x_now, hedge, intercept, mean.iloc[i],
                                                  std.iloc[i], p["stop_z"], p["exit_z"]))
                    in_position = -1
        return out

    def _pair_signals(self, symbol: str, partner_symbol: str, y_side: Side, ts, timeframe: str,
                      y_close: float, x_now: float, hedge: float, intercept: float, mean: float, std: float,
                      stop_z: float, exit_z: float) -> list[Signal]:
        # implied Y price at a given spread z-score, holding X at its current price - and the mirror,
        # implied X price holding Y at its current price (NOT the same line reused with an offset: solving
        # spread = y - hedge*x - intercept = mean + z*std for x directly, since X moves independently of Y).
        def y_at(z: float) -> float:
            return mean + z * std + hedge * x_now + intercept

        def x_at(z: float) -> float:
            return (y_close - intercept - mean - z * std) / hedge if hedge else x_now

        # BUY means we bought the spread when it was very negative - the adverse move is the spread
        # going *more* negative still; SELL is the mirror.
        stop_z_signed = -stop_z if y_side == Side.BUY else stop_z
        y_stop = y_at(stop_z_signed)
        y_target = y_at(exit_z)
        x_side = Side.SELL if y_side == Side.BUY else Side.BUY
        x_stop = x_at(stop_z_signed)
        x_target = x_at(exit_z)
        return [
            Signal(symbol=symbol, side=y_side, horizon=self.horizon, stop_loss=y_stop, strategy_id="",
                  strategy_version="", ts=ts, timeframe=timeframe, entry=y_close, targets=[y_target],
                  reason=f"pairs spread reversion (leg 1 of 2 with {partner_symbol})"),
            Signal(symbol=partner_symbol, side=x_side, horizon=self.horizon, stop_loss=x_stop, strategy_id="",
                  strategy_version="", ts=ts, timeframe=timeframe, entry=x_now, targets=[x_target],
                  reason=f"pairs spread reversion (leg 2 of 2 with {symbol})"),
        ]
