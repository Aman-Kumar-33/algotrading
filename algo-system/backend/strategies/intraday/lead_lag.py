"""Lead-lag: trade a stock off a leading instrument's move (usually the index or its sector index) when
an offline scan (backend.features.pairs.best_lead_lag) has found the stock reliably follows the leader
by a known number of bars. If the leader made a strong move over the last `lag` bars and the follower
hasn't caught up yet, expect it to.

Needs `ctx.extra`:
    leader_symbol, leader_df   the leading instrument's feature-enriched DataFrame (same `ts` grid)
    lag                        bars the follower lags the leader by (from the offline scan, >= 1)
"""
from __future__ import annotations

import pandas as pd

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets


class LeadLag(Strategy):
    strategy_id = "lead_lag"
    horizon = Horizon.INTRADAY
    default_params = {
        "leader_move_atr_mult": 1.5,     # leader's move over the lag window must be at least this many (leader) ATRs
        "catch_up_frac_max": 0.5,        # follower must have moved less than this fraction of the leader's move so far
        "stop_atr_mult": 1.5,
        "target_r_multiples": (1.0, 2.0),
        "no_entry_after": "14:45",
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        leader_df = ctx.extra["leader_df"]
        leader_symbol = ctx.extra["leader_symbol"]
        lag = int(ctx.extra["lag"])
        p = self.params
        cutoff = pd.to_datetime(p["no_entry_after"]).time()
        if lag < 1:
            return []

        aligned = pd.concat([df[["ts", "close", "atr_14"]].set_index("ts"),
                            leader_df[["ts", "close", "atr_14"]].set_index("ts").add_prefix("leader_")],
                           axis=1, join="inner")
        out: list[Signal] = []
        armed = True   # re-armed once the trailing window no longer holds a qualifying leader move, so a
                       # single sustained jump fires once, not once per bar it stays inside the window
        for i in range(lag, len(aligned)):
            row = aligned.iloc[i]
            prior = aligned.iloc[i - lag]
            if pd.isna(row["leader_atr_14"]) or row["leader_atr_14"] == 0 or pd.isna(row["atr_14"]):
                continue
            ts_i = aligned.index[i]
            leader_move = row["leader_close"] - prior["leader_close"]
            leader_move_atr = leader_move / row["leader_atr_14"]
            qualifies = abs(leader_move_atr) >= p["leader_move_atr_mult"]
            if not qualifies:
                armed = True
                continue
            if not armed or ts_i.time() > cutoff:
                continue
            follower_move = row["close"] - prior["close"]
            # has the follower already made most of the expected move? then it's too late to chase
            already_caught_up = abs(follower_move) >= p["catch_up_frac_max"] * abs(leader_move)
            if already_caught_up:
                continue
            armed = False
            side = Side.BUY if leader_move_atr > 0 else Side.SELL
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * row["atr_14"] if side == Side.BUY else \
                   entry + p["stop_atr_mult"] * row["atr_14"]
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=ts_i, timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=f"{leader_symbol} moved {leader_move_atr:.1f} ATR {lag} bars ago, "
                                    f"{ctx.symbol} hasn't caught up yet"))
        return out
