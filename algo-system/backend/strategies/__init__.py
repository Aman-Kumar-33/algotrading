"""The strategy pool: every strategy class in one place, so scripts/tests/the (future) backtester and
ensemble don't need to know the package layout. Add a new strategy by writing the class under
intraday/ or longterm/ and adding one line here.
"""
from __future__ import annotations

from backend.strategies.base import Strategy
from backend.strategies.intraday.candlestick_at_level import CandlestickAtLevel
from backend.strategies.intraday.chart_pattern_breakout import ChartPatternBreakout
from backend.strategies.intraday.ema_crossover import EmaCrossover
from backend.strategies.intraday.gap_fill_and_go import GapFillAndGo
from backend.strategies.intraday.mean_reversion_pullback import MeanReversionPullback
from backend.strategies.intraday.lead_lag import LeadLag
from backend.strategies.intraday.macd_mfi_cross import MacdMfiCross
from backend.strategies.intraday.news_catalyst_momentum import NewsCatalystMomentum
from backend.strategies.intraday.opening_range_breakout import OpeningRangeBreakout
from backend.strategies.intraday.orb_vwap_scalp import OrbVwapScalp
from backend.strategies.intraday.pairs_spread_reversion import PairsSpreadReversion
from backend.strategies.intraday.price_action_structure import PriceActionStructure
from backend.strategies.intraday.rsi_divergence import RsiDivergence
from backend.strategies.intraday.supertrend_adx_trend import SupertrendAdxTrend
from backend.strategies.intraday.volume_spike_momentum import VolumeSpikeMomentum
from backend.strategies.intraday.vwap_reversion import VwapReversion
from backend.strategies.intraday.vwap_trend_pullback import VwapTrendPullback
from backend.strategies.longterm.pairs_multiday import PairsMultiDay
from backend.strategies.longterm.quality_momentum_rank import QualityMomentumRank
from backend.strategies.longterm.time_series_momentum import TimeSeriesMomentum
from backend.strategies.longterm.trend_ema_cross import TrendEmaCross
from backend.strategies.longterm.week52_high_momentum import Week52HighMomentum

INTRADAY_STRATEGIES: list[type[Strategy]] = [
    OpeningRangeBreakout, VwapReversion, VwapTrendPullback, SupertrendAdxTrend, PriceActionStructure,
    CandlestickAtLevel, ChartPatternBreakout, RsiDivergence, VolumeSpikeMomentum, PairsSpreadReversion,
    LeadLag, GapFillAndGo, NewsCatalystMomentum, OrbVwapScalp, EmaCrossover, MeanReversionPullback,
    MacdMfiCross,
]

LONGTERM_STRATEGIES: list[type[Strategy]] = [
    Week52HighMomentum, TimeSeriesMomentum, TrendEmaCross, QualityMomentumRank, PairsMultiDay,
]

ALL_STRATEGIES: list[type[Strategy]] = INTRADAY_STRATEGIES + LONGTERM_STRATEGIES

STRATEGY_BY_ID: dict[str, type[Strategy]] = {cls.strategy_id: cls for cls in ALL_STRATEGIES}

__all__ = ["Strategy", "INTRADAY_STRATEGIES", "LONGTERM_STRATEGIES", "ALL_STRATEGIES", "STRATEGY_BY_ID"]
