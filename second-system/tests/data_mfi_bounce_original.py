"""MFI bounce ("mflow"): after MFI dives below 20, track its running minimum; BUY on the first bar where the
bounce off that minimum exceeds MFI's own recent bar-to-bar volatility (a reversal AT the trough, not the
slower recross back above 20). Mirror image at 80 for the exit: track the running maximum, SELL once the
pullback off the peak exceeds that same tolerance. Ported from the validated
scripts/backtest_new_strategies.py::simulate_mfi_bounce (see data/research/mtf_backtest_v2 for the backtest).
"""
from __future__ import annotations

import numpy as np

from backend.core.models import Horizon, Side, Signal
from backend.strategies.base import Strategy, StrategyContext


class MfiBounce(Strategy):
    strategy_id = "mfi_bounce"
    horizon = Horizon.INTRADAY
    needs_full_features = False
    default_params = {"oversold": 20.0, "overbought": 80.0, "tol_window": 20, "wide_stop_atr_mult": 10.0}

    def generate_signals(self, ctx: StrategyContext) -> list[Signal]:
        df = ctx.df
        p = self.params
        mfi = df["mfi_14"].to_numpy(dtype=float)
        tol = df["mfi_14"].diff().rolling(int(p["tol_window"]), min_periods=int(p["tol_window"])).std().to_numpy()
        opens = df["open"].to_numpy(dtype=float)
        n = len(df)
        out: list[Signal] = []
        in_pos = watching_os = watching_ob = False
        running_min = running_max = None
        for i in range(1, n - 1):
            if mfi[i] != mfi[i] or mfi[i - 1] != mfi[i - 1]:
                continue
            if not in_pos:
                if not watching_os and mfi[i - 1] >= p["oversold"] > mfi[i]:
                    watching_os, running_min = True, mfi[i]
                elif watching_os:
                    if mfi[i] >= p["oversold"]:
                        watching_os = False
                    else:
                        running_min = min(running_min, mfi[i])
                        if tol[i] == tol[i] and (mfi[i] - running_min) > tol[i] and i + 1 < n:
                            row = df.iloc[i + 1]
                            entry = float(opens[i + 1])
                            atr = row.get("atr_14")
                            atr = entry * 0.02 if atr is None or atr != atr else float(atr)
                            out.append(Signal(symbol=ctx.symbol, side=Side.BUY, horizon=self.horizon,
                                              stop_loss=entry - p["wide_stop_atr_mult"] * atr, strategy_id="",
                                              strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                                              entry=entry, reason=f"MFI bounced off oversold trough ({running_min:.1f})"))
                            in_pos, watching_os = True, False
            else:
                if not watching_ob and mfi[i - 1] <= p["overbought"] < mfi[i]:
                    watching_ob, running_max = True, mfi[i]
                elif watching_ob:
                    if mfi[i] <= p["overbought"]:
                        watching_ob = False
                    else:
                        running_max = max(running_max, mfi[i])
                        if tol[i] == tol[i] and (running_max - mfi[i]) > tol[i] and i + 1 < n:
                            row = df.iloc[i + 1]
                            entry = float(opens[i + 1])
                            atr = row.get("atr_14")
                            atr = entry * 0.02 if atr is None or atr != atr else float(atr)
                            out.append(Signal(symbol=ctx.symbol, side=Side.SELL, horizon=self.horizon,
                                              stop_loss=entry + p["wide_stop_atr_mult"] * atr, strategy_id="",
                                              strategy_version="", ts=row["ts"], timeframe=ctx.timeframe,
                                              entry=entry, reason=f"MFI pulled back off overbought peak ({running_max:.1f})"))
                            in_pos, watching_ob = False, False
        return out
