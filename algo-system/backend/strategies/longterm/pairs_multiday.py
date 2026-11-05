"""Pairs (multi-day): the same cointegrated-spread mean reversion as
backend.strategies.intraday.pairs_spread_reversion, but on daily bars with a longer lookback and wider
z-score thresholds appropriate for swing-holding a pair for days rather than exiting same-day.
"""
from __future__ import annotations

from backend.core.models import Horizon
from backend.strategies.intraday.pairs_spread_reversion import PairsSpreadReversion


class PairsMultiDay(PairsSpreadReversion):
    strategy_id = "pairs_multiday"
    horizon = Horizon.LONG_TERM
    default_params = {
        "entry_z": 2.5,
        "exit_z": 0.5,
        "stop_z": 4.0,
        "zscore_window": 60,      # ~3 months of daily bars
        "no_entry_after": "23:59",   # daily bars have no intraday cutoff - never blocks
    }
