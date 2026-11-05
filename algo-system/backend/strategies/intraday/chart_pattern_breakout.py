"""Trades the breakout-confirmed classic chart patterns already detected by
backend.features.patterns.chart_patterns (wired into build_features's full feature set, not core_only):
double/triple top & bottom, head & shoulders (+ inverse), rectangles, triangles/wedges/channels,
flag/pennant, cup & handle. Each `chart_*` column is BULLISH(100)/BEARISH(-100)/0 at the breakout bar
only - this strategy just turns that breakout into a Signal with an ATR stop. No new pattern-detection
logic is added here; this only reuses what already exists.
"""
from __future__ import annotations

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext, r_multiple_targets

PATTERN_COLUMNS = ("chart_double", "chart_triple", "chart_head_shoulders", "chart_rectangle",
                   "chart_signal", "chart_flag_pennant", "chart_cup_handle")


class ChartPatternBreakout(Strategy):
    strategy_id = "chart_pattern_breakout"
    horizon = Horizon.INTRADAY
    needs_full_features = True   # needs the full (non-core_only) feature set for chart_* columns
    default_params = {
        "stop_atr_mult": 1.5,
        "target_r_multiples": (1.0, 2.0),
    }

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        cols = [c for c in PATTERN_COLUMNS if c in df.columns]
        if not cols:
            return []
        out: list[Signal] = []
        for i in range(len(df)):
            row = df.iloc[i]
            atr = row["atr_14"]
            if atr is None or atr != atr or atr <= 0:
                continue
            fired = [c for c in cols if row[c] == 100 or row[c] == -100]
            if not fired:
                continue
            val = row[fired[0]]
            side = Side.BUY if val == 100 else Side.SELL
            entry = float(row["close"])
            stop = entry - p["stop_atr_mult"] * atr if side == Side.BUY else entry + p["stop_atr_mult"] * atr
            out.append(Signal(symbol=ctx.symbol, side=side, horizon=self.horizon, stop_loss=stop,
                              strategy_id="", strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                              entry=entry, targets=r_multiple_targets(entry, stop, p["target_r_multiples"]),
                              reason=f"{fired[0]} breakout", patterns=list(fired), regime=row.get("regime")))
        return out
