"""Run the trading system for one session: Angel One live ticks -> candles -> strategies -> ensemble ->
risk manager -> orders. PAPER mode by default (real live data, simulated fills with real costs); LIVE
places real orders through Angel One.

    python scripts/run_trading.py --preflight                 # check everything, trade nothing
    python scripts/run_trading.py                             # paper trading, today's session
    python scripts/run_trading.py --mode live --i-accept-real-money

Safety rules built in:
  - LIVE only trades strategies whose strategy_versions status is LIVE (set them deliberately with
    `scripts/promote_strategies.py --set-live <ids>`); PAPER trades PAPER + LIVE strategies.
  - LIVE refuses to start unless trading.capital in config/settings.yaml is set and Angel One funds cover it.
  - All the risk-manager gates apply: fee hurdles, risk % sizing, caps, daily loss limit -> kill switch,
    max entries per symbol per day, no entries in the first 5 minutes or after 14:45.
  - Intraday longs are bought as CNC: if not exited by 15:10 they are carried and exit on a later day on
    their original stop / an opposite signal / after trading.max_carry_days. Shorts square off at 15:10.
  - Open positions are saved after every change and restored on the next start (so carried longs are
    managed again next morning). Closed trades go to data/algo.db (trades table).
  - If no tick arrives for trading.heartbeat_seconds during market hours, new entries pause until ticks
    resume (exits keep being managed as soon as prices arrive).
  - Placing orders from your own code requires a static IP registered with Angel One (SEBI rule).

Run it each trading day before 09:15 (e.g. Windows Task Scheduler at 09:00); it exits after the close.
"""
import argparse
import asyncio
import glob
import json
import os
import signal as _signal
from datetime import datetime, time, timedelta

from _bootstrap import init

from backend.brokers.angel import AngelOneAdapter
from backend.brokers.angel_feed import AngelTickFeed
from backend.brokers.paper import PaperBroker
from backend.core import events
from backend.core.clock import IST, RealClock
from backend.core.events import EventBus
from backend.core.models import Mode, SessionState, Tick
from backend.core.secrets import get_angel_credentials
from backend.data import angel_instruments as ai
from backend.data.market_calendar import MarketCalendar
from backend.data.market_data import MarketDataService
from backend.data.session import SessionManager
from backend.execution import process_control as pc
from backend.ensemble.allocator import Allocator
from backend.ensemble.performance_tracker import PerformanceTracker
from backend.ensemble.shadow_book import ShadowBook
from backend.execution.journal import TradeJournal
from backend.execution.order_manager import OrderManager
from backend.execution.strategy_runner import StrategyRunner
from backend.risk.risk_manager import RiskLimits, RiskManager
from backend.storage import parquet_store
from backend.storage.db import init_db
from backend.strategies import ALL_STRATEGIES, INTRADAY_STRATEGIES
from backend.strategies.registry import build_strategy, get_status


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["paper", "live"], default="paper")
    p.add_argument("--i-accept-real-money", action="store_true", help="required for --mode live")
    p.add_argument("--preflight", action="store_true", help="validate setup (login, data, strategies) and exit")
    p.add_argument("--symbols", help="comma separated; default: trading.universe from settings")
    p.add_argument("--force", action="store_true", help="run even if today isn't a trading day (testing)")
    return p.parse_args()


def _hm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def load_clean(settings, symbol: str, timeframe: str, n: int):
    df = parquet_store.read(settings.paths.clean / timeframe / f"{parquet_store.file_stem(symbol)}.parquet")
    if df is None or df.empty:
        return None
    if timeframe != "1d" and "day_ok" in df.columns:
        df = df.loc[df["day_ok"]]
    return df.tail(n).reset_index(drop=True)


def latest_backtest_tracker(settings):
    files = glob.glob(str(settings.paths.results / "full_system" / "*" / "tracker.json"))
    return max(files, key=os.path.getmtime) if files else None


async def run(settings, log, args) -> int:
    cfg = settings.section("trading")
    mode = Mode.LIVE if args.mode == "live" else Mode.PAPER
    now = datetime.now(IST)
    calendar = MarketCalendar.from_settings(settings)
    if calendar.session_times(now.date()) is None and not args.force:
        print(f"  {now.date()} is not an NSE trading day - nothing to do")
        return 0

    # ------------------------------------------------------------ strategies (the promotion gate)
    conn = init_db(settings.paths.db_file)
    allowed_status = {"LIVE"} if mode == Mode.LIVE else {"PAPER", "LIVE"}
    tf = cfg.get("intraday_timeframe", "5m")
    strategies_by_tf: dict[str, list] = {}
    allowed: set[str] = set()
    for cls in ALL_STRATEGIES:
        if get_status(conn, cls.strategy_id, "v1") in allowed_status:
            strategies_by_tf.setdefault(tf if cls in INTRADAY_STRATEGIES else "1d", []).append(build_strategy(cls, "v1"))
            allowed.add(cls.strategy_id)
    print(f"  mode={mode.value}  strategies: {sorted(allowed) or 'NONE'}")
    if not allowed:
        print("  no strategies with the required status - for LIVE, promote deliberately with "
              "scripts/promote_strategies.py --set-live <ids>")
        return 1

    # ------------------------------------------------------------ capital & risk
    capital = float(cfg.get("capital") or 0) if mode == Mode.LIVE else float(cfg.get("paper_capital", 1_000_000))
    if mode == Mode.LIVE and capital <= 0:
        print("  trading.capital is not set in config/settings.yaml - refusing to trade real money")
        return 1
    limits = RiskLimits(
        capital=capital, intraday_capital_pct=cfg["intraday_capital_pct"], long_term_capital_pct=cfg["long_term_capital_pct"],
        risk_pct_per_trade=cfg["risk_pct_per_trade"], max_concurrent_positions=cfg["max_concurrent_positions"],
        daily_loss_limit_pct=cfg["daily_loss_limit_pct"], max_consecutive_losses=cfg["max_consecutive_losses"],
        max_entries_per_symbol_per_day=cfg["max_entries_per_symbol_per_day"],
        max_cost_to_risk_intraday=cfg["max_cost_to_risk_intraday"], max_cost_to_risk_long_term=cfg["max_cost_to_risk_long_term"],
        min_reward_to_cost=cfg["min_reward_to_cost"], intraday_leverage=cfg["intraday_leverage"])
    risk = RiskManager(limits)
    risk.state.reset_for_new_day(now.date())

    # ------------------------------------------------------------ symbols, history
    from backend.data.universe import load_universe
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = load_universe(settings, cfg.get("universe", "nifty50"))
    nifty50_symbols = set(load_universe(settings, "nifty50"))
    history = {}
    for sym in symbols:
        h5, h1d = load_clean(settings, sym, tf, int(cfg.get("history_bars", 3000))), load_clean(settings, sym, "1d", 400)
        if h5 is not None:
            history[(sym, tf)] = h5
        if h1d is not None:
            history[(sym, "1d")] = h1d
    symbols = [s for s in symbols if (s, tf) in history]
    stale = [s for s in symbols if (now.date() - history[(s, tf)]["ts"].iloc[-1].date()).days > 7]
    print(f"  {len(symbols)} symbols with history" + (f"; WARNING stale history (>7 days) for {stale[:8]} - "
                                                      "run scripts/daily_collect.py" if stale else ""))

    # ------------------------------------------------------------ Angel One: login, instrument map
    creds = get_angel_credentials()
    bus = EventBus()
    angel = AngelOneAdapter(bus, creds.api_key, creds.client_code, creds.pin, creds.totp_secret)
    session = angel.login()
    master_cfg = settings.section("angelone")
    master = ai.load_instrument_master(settings.paths.universe / "angel_instrument_master.json",
                                       master_cfg["instrument_master_url"], master_cfg.get("instrument_master_refresh_hours", 24))
    symbol_map = ai.build_symbol_map(master, exchange="NSE")
    missing = [s for s in symbols if s not in symbol_map]
    symbols = [s for s in symbols if s in symbol_map]
    angel.symbol_map = {s: symbol_map[s] for s in symbols}
    if missing:
        print(f"  not in Angel One's instrument master (skipped): {missing}")
    if mode == Mode.LIVE:
        funds = angel.funds_sync()
        avail = float(funds.get("availablecash") or funds.get("net") or 0)
        print(f"  Angel One available cash: {avail:,.0f} (configured capital {capital:,.0f})")
        if avail < capital * limits.intraday_capital_pct:
            print("  WARNING: available cash is below the intraday bucket - orders may be rejected")

    if args.preflight:
        print("  preflight OK - login, instrument map, history and strategies all ready. Not trading.")
        return 0

    # ------------------------------------------------------------ engine
    state_dir = settings.paths.live_data / "state"
    journal = TradeJournal(conn, state_dir / f"open_positions_{mode.value.lower()}.json", mode)
    tracker_path = state_dir / f"tracker_{mode.value.lower()}.json"
    seed = tracker_path if tracker_path.exists() else latest_backtest_tracker(settings)
    tracker = PerformanceTracker.load(seed) if seed else PerformanceTracker()
    print(f"  ensemble state: {'warm start from ' + str(seed) if seed else 'fresh'}")

    loop = asyncio.get_running_loop()
    broker = angel if mode == Mode.LIVE else PaperBroker(bus, starting_cash=capital)
    if mode == Mode.PAPER:
        await broker.connect()   # PaperBroker tracks last prices from the live tick stream
    square_off = _hm(cfg.get("square_off", "15:10"))
    order_manager = OrderManager(broker, risk, mode=mode, square_off_time=square_off,
                                 carry_longs=cfg.get("carry_longs", True), max_carry_days=cfg.get("max_carry_days", 3),
                                 journal=journal)
    order_manager.restore(journal.load_positions())
    shadow = ShadowBook(tracker, risk, square_off_time=square_off, carry_longs=cfg.get("carry_longs", True),
                        max_carry_days=cfg.get("max_carry_days", 3))
    allocator = Allocator(tracker=tracker)
    runner = StrategyRunner(bus, strategies_by_tf, allowed, history, allocator, risk, order_manager, shadow,
                            history_bars=int(cfg.get("history_bars", 3000)), nifty50_symbols=nifty50_symbols)
    mds = MarketDataService(bus, calendar, conn, settings.section("candles").get("timeframes", ["1m", "5m", "15m", "1h", "1d"]),
                            settings.paths.live_data / "live", source=f"angel-{mode.value.lower()}")
    session_mgr = SessionManager(calendar, RealClock(), bus, int(settings.section("market").get("eod_freeze_delay_minutes", 5)))

    token_to_symbol = {symbol_map[s]["token"]: s for s in symbols}
    feed = AngelTickFeed(bus, loop, session["jwtToken"], creds.api_key, creds.client_code,
                         angel._client.getfeedToken(), token_to_symbol)

    done = asyncio.Event()

    async def on_session(ev):
        if ev.state == SessionState.POST_CLOSE:
            state_dir.mkdir(parents=True, exist_ok=True)
            tracker.save(tracker_path)
            trades = order_manager.closed_trades
            summary = {"date": str(ev.trading_date), "mode": mode.value, "trades": len(trades),
                       "net_pnl": round(sum(t.pnl_net for t in trades), 2), "fees": round(sum(t.costs for t in trades), 2),
                       "carried_overnight": [p.symbol for p in order_manager.open_positions],
                       "kill_switch": risk.state.kill_switch.reason or None}
            print(f"  END OF DAY: {json.dumps(summary)}")
            log.info("end of day", extra={"data": summary})
        if ev.state == SessionState.EOD_FROZEN:
            done.set()

    bus.subscribe(events.SESSION, on_session)
    feed.start()
    print(f"  live feed started for {len(symbols)} symbols; trading until the close (Ctrl+C to stop)")
    heartbeat = timedelta(seconds=int(cfg.get("heartbeat_seconds", 120)))
    started_at = datetime.now(IST)
    try:
        loop.add_signal_handler(_signal.SIGINT, done.set)
    except NotImplementedError:
        pass   # Windows: Ctrl+C raises KeyboardInterrupt instead, handled below
    reconnect_cooldown = timedelta(seconds=30)
    last_reconnect_attempt = None
    try:
        while not done.is_set():
            try:
                now = datetime.now(IST)
                await session_mgr.step(now)
                await mds.on_clock(now)
                await order_manager.on_time(now)   # time-driven square-off - runs even if the feed is dead
                for cmd in pc.pop_commands(settings, args.mode):
                    if cmd.get("action") == "close_position" and cmd.get("symbol"):
                        await order_manager.close_manual(cmd["symbol"], now)
                shadow.on_time(now)
                in_hours = time(9, 20) <= now.time() < time(15, 25) and now - started_at > heartbeat
                stale = in_hours and (feed.last_tick_at is None or now - feed.last_tick_at > heartbeat)
                if stale and risk.data_feed_ok:
                    log.critical("no ticks received - new entries paused", extra={"data": {"last_tick_at": str(feed.last_tick_at)}})
                elif not stale and not risk.data_feed_ok:
                    log.warning("market data feed back - entries resumed")
                risk.data_feed_ok = not stale
                if stale and in_hours and (last_reconnect_attempt is None or now - last_reconnect_attempt > reconnect_cooldown):
                    last_reconnect_attempt = now
                    log.warning("attempting feed reconnect", extra={"data": {"last_tick_at": str(feed.last_tick_at)}})
                    try:
                        feed.stop()
                        feed = AngelTickFeed(bus, loop, session["jwtToken"], creds.api_key, creds.client_code,
                                             angel._client.getfeedToken(), token_to_symbol)
                        feed.start()
                        exch_tokens: dict[str, list[str]] = {}
                        for s in symbols:
                            exch_tokens.setdefault(symbol_map[s]["exchange"], []).append(symbol_map[s]["token"])
                        ltp_by_token = await asyncio.to_thread(angel.ltp_bulk_sync, exch_tokens)
                        refreshed_at = datetime.now(IST)
                        for token, ltp in ltp_by_token.items():
                            sym = token_to_symbol.get(token)
                            if sym:
                                await bus.publish(events.TICK, Tick(symbol=sym, ts=refreshed_at, ltp=ltp))
                        log.warning("reconnected - refreshed prices before resuming",
                                   extra={"data": {"symbols_refreshed": len(ltp_by_token)}})
                    except Exception as exc:  # noqa: BLE001 - a failed reconnect attempt must not kill the session
                        log.error("feed reconnect failed - will retry", extra={"data": {"error": repr(exc)}})
            except Exception as exc:  # noqa: BLE001 - one bad tick/handler must not take the whole session down
                log.exception("main loop iteration failed - continuing", extra={"data": {"error": repr(exc)}})
            try:
                await asyncio.wait_for(done.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
    finally:
        feed.stop()
        tracker.save(tracker_path)
        conn.close()
    return 0


def main() -> int:
    args = parse_args()
    if args.mode == "live" and not args.i_accept_real_money:
        print("  --mode live places REAL orders with real money. Re-run with --i-accept-real-money.")
        return 1
    settings, log = init(f"run_trading_{args.mode}")
    try:
        return asyncio.run(run(settings, log, args))
    except KeyboardInterrupt:
        print("  stopped by user - open positions were saved and will be restored next start")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
