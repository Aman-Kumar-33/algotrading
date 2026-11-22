"""The live wiring: on every closed candle, StrategyRunner rebuilds features for that symbol/timeframe
(prior clean history + today's candles so far), runs every strategy configured for that timeframe, and
feeds any signal at the newest bar through Allocator -> RiskManager -> OrderManager. Also forwards every
tick to OrderManager and the ShadowBook (stops/targets intra-candle, square-off, long-term timeout), and
resets the risk manager's daily counters (kill switch, day P&L) when a new trading day opens.

Promotion gate: `allowed_strategy_ids` is checked here, not inside the strategies themselves. EVERY
strategy's signals are shadow-tracked (so RESEARCH strategies build a real forward-test record and muted
ones can recover), but only strategies promoted to PAPER/LIVE ever reach the allocator/risk
manager/order manager. See scripts/promote_strategies.py for how that set gets decided.

Same rules as backend/research/full_system_backtest.py: one open position per symbol, size scaled by the
allocator's ensemble weight, fills at the next tick after the candle that produced the signal.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, time

import pandas as pd

from backend.core import events
from backend.core.events import EventBus
from backend.core.models import Candle, SessionEvent, SessionState, Side, Tick
from backend.ensemble.allocator import Allocator
from backend.ensemble.shadow_book import ShadowBook
from backend.execution.order_manager import OrderManager
from backend.features.pipeline import build_features
from backend.risk.risk_manager import RiskManager
from backend.strategies.base import Strategy, StrategyContext

log = logging.getLogger(__name__)

MIN_BARS_TO_RUN = 60
SESSION_OPEN, SESSION_CLOSE = time(9, 15), time(15, 30)
# Backtested on 50 real NIFTY symbols: buying while the broader market is already falling turned +884
# net into -44,713 across just 38 trades - the single biggest loss driver found in the whole audit. The
# live proxy for "broader market" is breadth across our own tracked universe (today's close vs today's
# open), not a separate NIFTY index feed, since that isn't wired into the live tick subscription.
BREADTH_DOWN_THRESHOLD = 0.6
MIN_SYMBOLS_FOR_BREADTH = 5
# Nifty50-only BUY quality gate (2026-11-05 backtest): top-35% trend+relative-strength names improved
# net -47,942 -> -13,427; a >=3% prior-day drop (a thin, promising sample - 18 trades, 67% win, +14,034)
# also allows entry, bypassing the trend requirement, since that cohort is a deliberate contrarian bet.
NIFTY50_TREND_TOP_PCT = 0.50       # raised from 0.35: more power to the trend-strength side of the gate
NIFTY50_LOSER_DROP_PCT = 0.05      # raised from 0.03: fewer names qualify as a contrarian "loser" bypass
NIFTY50_RS_LOOKBACK_DAYS = 126


def _in_session(ts: datetime) -> bool:
    return ts.weekday() < 5 and SESSION_OPEN <= ts.time() < SESSION_CLOSE


def _can_enter(ts: datetime, risk_manager) -> bool:
    return _in_session(ts) and ts.time() >= risk_manager.limits.no_entry_before


class StrategyRunner:
    def __init__(self, bus: EventBus, strategies_by_timeframe: dict[str, list[Strategy]],
                allowed_strategy_ids: set[str], history_by_symbol_tf: dict[tuple[str, str], pd.DataFrame],
                allocator: Allocator, risk_manager: RiskManager, order_manager: OrderManager,
                shadow_book: ShadowBook, history_bars: int = 3000, nifty50_symbols: set[str] | None = None):
        self.bus = bus
        self.strategies_by_timeframe = strategies_by_timeframe
        self.allowed_strategy_ids = allowed_strategy_ids
        self.history_by_symbol_tf = history_by_symbol_tf
        self.allocator = allocator
        self.risk_manager = risk_manager
        self.order_manager = order_manager
        self.shadow_book = shadow_book
        self.history_bars = history_bars
        self.nifty50_symbols = nifty50_symbols or set()
        self._today_bars: dict[tuple[str, str], list[Candle]] = defaultdict(list)
        self._pending: dict[str, list] = {}          # symbol -> signals waiting for the next session
        self._pending_atr: dict[str, float | None] = {}
        self._nifty50_cache_date: date | None = None
        self._nifty50_trending: set[str] = set()
        self._nifty50_losers: set[str] = set()
        bus.subscribe(events.CANDLE_CLOSED, self.on_candle_closed)
        bus.subscribe(events.TICK, self.on_tick)
        bus.subscribe(events.SESSION, self.on_session)

    async def on_session(self, ev: SessionEvent) -> None:
        if ev.state == SessionState.OPEN and ev.trading_date:
            self.risk_manager.state.reset_for_new_day(date.fromisoformat(ev.trading_date))

    async def on_tick(self, tick: Tick) -> None:
        await self.order_manager.on_tick(tick)
        await self.order_manager.on_time(tick.ts)
        self.shadow_book.on_tick(tick)
        self.shadow_book.on_time(tick.ts)
        pending = self._pending.get(tick.symbol)
        if pending and _can_enter(tick.ts, self.risk_manager):
            del self._pending[tick.symbol]
            await self._act(tick.symbol, pending, tick.ts, tick.ltp, None, self._pending_atr.pop(tick.symbol, None))

    async def on_candle_closed(self, candle: Candle) -> None:
        if candle.timeframe not in self.strategies_by_timeframe:
            return
        key = (candle.symbol, candle.timeframe)
        self._today_bars[key].append(candle)
        df = self._build_df(key)
        if len(df) < MIN_BARS_TO_RUN:
            return

        daily = self.history_by_symbol_tf.get((candle.symbol, "1d")) if candle.timeframe != "1d" else None
        core_only = not any(s.needs_full_features for s in self.strategies_by_timeframe[candle.timeframe])
        feat = build_features(df, candle.timeframe, daily=daily, core_only=core_only)
        latest_ts = feat["ts"].iloc[-1]
        atr = feat["atr_14"].iloc[-1] if "atr_14" in feat.columns else None
        atr = float(atr) if atr is not None and pd.notna(atr) else None
        new_signals = []
        for strat in self.strategies_by_timeframe[candle.timeframe]:
            for sig in strat.run(StrategyContext(candle.symbol, candle.timeframe, feat)):
                if sig.ts != latest_ts:
                    continue
                self.shadow_book.open(sig, candle.end, atr=atr)   # every strategy, promoted or not
                if sig.strategy_id in self.allowed_strategy_ids:
                    new_signals.append(sig)
        if not new_signals:
            return
        if not _in_session(candle.end):
            # e.g. a daily candle closing after 15:30 - act at the next session's first tick, the same
            # "fill at the next open" the backtests assume
            self._pending[candle.symbol] = new_signals
            self._pending_atr[candle.symbol] = atr
            return
        await self._act(candle.symbol, new_signals, candle.end, candle.close, candle.volume, atr)

    def _breadth_down(self, today: date) -> float | None:
        """Fraction of today's tracked symbols currently below their own day's open - None if too few
        symbols have bars yet today to mean anything (early in the session)."""
        down = total = 0
        for bars in self._today_bars.values():
            todays = [c for c in bars if c.start.date() == today]
            if len(todays) < 1:
                continue
            total += 1
            if todays[-1].close < todays[0].open:
                down += 1
        return (down / total) if total >= MIN_SYMBOLS_FOR_BREADTH else None

    def _refresh_nifty50_gate(self, today: date) -> None:
        """Once per trading day: which nifty50 names are (a) trend-aligned + top relative-strength, or
        (b) fell sharply yesterday (a deliberate contrarian bet - see NIFTY50_LOSER_DROP_PCT's note)."""
        if self._nifty50_cache_date == today or not self.nifty50_symbols:
            return
        self._nifty50_cache_date = today
        scored: list[tuple[str, float]] = []
        losers: set[str] = set()
        for symbol in self.nifty50_symbols:
            daily = self.history_by_symbol_tf.get((symbol, "1d"))
            if daily is None or len(daily) < 200:
                continue
            closes = daily["close"]
            latest = float(closes.iloc[-1])
            sma50, sma100, sma200 = (closes.tail(n).mean() for n in (50, 100, 200))
            trend_aligned = latest > sma50 > sma100 > sma200
            lookback = min(NIFTY50_RS_LOOKBACK_DAYS, len(closes) - 1)
            rel_return = latest / float(closes.iloc[-1 - lookback]) - 1 if lookback > 0 else 0.0
            scored.append((symbol, rel_return if trend_aligned else float("-inf")))
            if float(closes.iloc[-1]) / float(closes.iloc[-2]) - 1 <= -NIFTY50_LOSER_DROP_PCT:
                losers.add(symbol)
        scored.sort(key=lambda sr: sr[1], reverse=True)
        top_n = max(1, round(len(self.nifty50_symbols) * NIFTY50_TREND_TOP_PCT))
        self._nifty50_trending = {s for s, score in scored[:top_n] if score != float("-inf")}
        self._nifty50_losers = losers

    def _nifty50_buy_blocked(self, symbol: str, today: date) -> bool:
        if symbol not in self.nifty50_symbols:
            return False
        self._refresh_nifty50_gate(today)
        return symbol not in self._nifty50_trending and symbol not in self._nifty50_losers

    async def _act(self, symbol: str, signals: list, now: datetime, price: float, bar_volume: float | None,
                   atr: float | None) -> None:
        if self.order_manager.has_position(symbol):
            # an opposite signal is the exit signal (also for a long carried over from a previous day)
            for sig in signals:
                await self.order_manager.close_on_signal(symbol, sig.side, now)
            return
        breadth = self._breadth_down(now.date())
        if breadth is not None and breadth >= BREADTH_DOWN_THRESHOLD:
            skipped = [s for s in signals if s.side == Side.BUY]
            signals = [s for s in signals if s.side != Side.BUY]
            for s in skipped:
                log.info("signal skipped - broad market down", extra={"data": {
                    "symbol": s.symbol, "strategy": s.strategy_id, "breadth_down": round(breadth, 2)}})
            if not signals:
                return
        if any(s.side == Side.BUY for s in signals) and self._nifty50_buy_blocked(symbol, now.date()):
            skipped = [s for s in signals if s.side == Side.BUY]
            signals = [s for s in signals if s.side != Side.BUY]
            for s in skipped:
                log.info("signal skipped - nifty50 not trending or a recent loser", extra={
                    "data": {"symbol": s.symbol, "strategy": s.strategy_id}})
            if not signals:
                return
        for allocated in self.allocator.decide(signals):
            decision = self.risk_manager.evaluate(allocated.signal, now, current_price=price,
                                                  weight=allocated.weight, bar_volume=bar_volume, atr=atr)
            if decision.approved:
                log.info("signal approved by risk manager", extra={"data": {
                    "symbol": allocated.signal.symbol, "strategy": allocated.signal.strategy_id,
                    "qty": decision.qty, "weight": round(allocated.weight, 3)}})
                sized_signal = replace(allocated.signal, stop_loss=decision.stop_loss)
                await self.order_manager.open(sized_signal, decision.qty, now)
            else:
                log.info("signal rejected by risk manager", extra={"data": {
                    "symbol": allocated.signal.symbol, "strategy": allocated.signal.strategy_id,
                    "reason": decision.reject_reason}})

    def _build_df(self, key: tuple[str, str]) -> pd.DataFrame:
        history = self.history_by_symbol_tf.get(key)
        today_rows = [{"ts": c.start, "open": c.open, "high": c.high, "low": c.low, "close": c.close,
                      "volume": c.volume} for c in self._today_bars[key]]
        today_df = pd.DataFrame(today_rows)
        if history is not None and not history.empty:
            combined = pd.concat([history, today_df], ignore_index=True)
        else:
            combined = today_df
        # history's ts is read from parquet (ns resolution); today's rows are built from plain python
        # datetimes (us resolution) - pd.concat silently falls back to dtype=object on the mismatch,
        # which breaks any later .dt accessor (e.g. session_vwap) with no obvious error at this line
        if not combined.empty:
            combined["ts"] = pd.to_datetime(combined["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
        return combined.tail(self.history_bars).reset_index(drop=True)
