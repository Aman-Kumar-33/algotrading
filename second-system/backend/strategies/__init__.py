"""Second (sandbox) system's strategy pool. ALL_STRATEGIES is the DEFAULT pool (used when an instance's
config sets no trading.strategy_ids) - MACD only, no allocator/risk-manager gating. Other strategies
(MfiBounce, and the paused MfiOnly/MacdMfiHybrid) are registered in STRATEGY_BY_ID so a per-instance
config can select them by id (trading.strategy_ids: [mfi_bounce]) without running on every instance.
See backend/execution/strategy_runner.py for the simplified live wiring."""
from __future__ import annotations

from backend.strategies.base import Strategy
# from backend.strategies.intraday.macd_mfi_hybrid import MacdMfiHybrid   # MFI paused - MACD only for now
from backend.strategies.intraday.macd_only import MacdOnly
from backend.strategies.intraday.mfi_bounce import MfiBounce
# from backend.strategies.intraday.mfi_only import MfiOnly                # MFI paused - MACD only for now

INTRADAY_STRATEGIES: list[type[Strategy]] = [MacdOnly]   # was [MacdOnly, MfiOnly, MacdMfiHybrid]
LONGTERM_STRATEGIES: list[type[Strategy]] = []
ALL_STRATEGIES: list[type[Strategy]] = INTRADAY_STRATEGIES + LONGTERM_STRATEGIES
REGISTERED_STRATEGIES: list[type[Strategy]] = ALL_STRATEGIES + [MfiBounce]   # selectable via trading.strategy_ids
STRATEGY_BY_ID: dict[str, type[Strategy]] = {cls.strategy_id: cls for cls in REGISTERED_STRATEGIES}

__all__ = ["Strategy", "INTRADAY_STRATEGIES", "LONGTERM_STRATEGIES", "ALL_STRATEGIES", "REGISTERED_STRATEGIES",
          "STRATEGY_BY_ID"]
