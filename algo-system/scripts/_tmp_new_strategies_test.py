import warnings
from collections import defaultdict

from _bootstrap import init
from backend.data.universe import load_universe
from backend.features.pipeline import build_features
from backend.research.simple_backtester import simulate_signals
from backend.risk.risk_manager import RiskLimits
from backend.storage import parquet_store
from backend.strategies.base import StrategyContext
from backend.strategies.intraday.chart_pattern_breakout import ChartPatternBreakout
from backend.strategies.intraday.ema_crossover import EmaCrossover
from backend.strategies.intraday.mean_reversion_pullback import MeanReversionPullback

settings, log = init("new_strategies_test")
symbols = load_universe(settings, "nifty200")[:70]
limits = RiskLimits(capital=1.0)
strategies = [MeanReversionPullback(), EmaCrossover(), ChartPatternBreakout()]

trades_by_strat = defaultdict(list)
for sym in symbols:
    path = settings.paths.clean / "5m" / f"{parquet_store.file_stem(sym)}.parquet"
    raw = parquet_store.read(path)
    if raw is None or raw.empty:
        continue
    raw = raw.loc[raw["day_ok"]].tail(5000).reset_index(drop=True) if "day_ok" in raw.columns else raw.tail(5000).reset_index(drop=True)
    if len(raw) < 60:
        continue
    daily_path = settings.paths.clean / "1d" / f"{parquet_store.file_stem(sym)}.parquet"
    daily = parquet_store.read(daily_path)
    daily = daily.tail(1500).reset_index(drop=True) if daily is not None else None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            feat = build_features(raw, "5m", daily=daily)   # full features (chart_* needed) + daily_trend
    except Exception as exc:
        log.warning("feature build failed", extra={"data": {"symbol": sym, "error": repr(exc)}})
        continue
    for strat in strategies:
        try:
            signals = strat.run(StrategyContext(sym, "5m", feat))
            res = simulate_signals(feat, signals, capital_per_trade=200_000.0, entry_fill_mode="next_open", limits=limits)
        except Exception as exc:
            log.warning("strategy failed", extra={"data": {"strategy": strat.strategy_id, "symbol": sym, "error": repr(exc)}})
            continue
        trades_by_strat[strat.strategy_id] += res.trades

for sid, trades in trades_by_strat.items():
    n = len(trades)
    gross = sum(t.pnl_gross for t in trades)
    fees = sum(t.costs for t in trades)
    net = sum(t.pnl_net for t in trades)
    wins = sum(1 for t in trades if t.pnl_net > 0)
    print(f"{sid:28s} trades={n:4d} win%={100*wins/n if n else 0:5.1f} gross={gross:12,.0f} fees={fees:10,.0f} net={net:12,.0f}")
