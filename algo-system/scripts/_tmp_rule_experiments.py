import warnings
from datetime import time
from collections import defaultdict

from _bootstrap import init
from backend.data.universe import load_universe
from backend.features.pipeline import build_features
from backend.research.simple_backtester import simulate_signals, scan_exit
from backend.risk.risk_manager import RiskLimits, pre_trade_check
from backend.storage import parquet_store
from backend.strategies import INTRADAY_STRATEGIES
from backend.strategies.base import StrategyContext
from backend.strategies.registry import build_strategy
from backend.core.models import Side
from backend.execution import cost_model as cm

settings, log = init("rule_experiments")
symbols = load_universe(settings, "nifty50")[:40]
limits = RiskLimits(capital=1.0)
PROMOTED = {"orb", "supertrend_adx", "volume_spike_momentum", "gap_fill_and_go",
            "week52_high_momentum", "time_series_momentum", "quality_momentum_rank"}
strategies = [build_strategy(c, "v1") for c in INTRADAY_STRATEGIES if c.strategy_id in PROMOTED]

per_symbol = {}  # symbol -> (feat_df, {strategy_id: signals})
for sym in symbols:
    path = settings.paths.clean / "5m" / f"{parquet_store.file_stem(sym)}.parquet"
    raw = parquet_store.read(path)
    if raw is None or raw.empty:
        continue
    raw = raw.loc[raw["day_ok"]].tail(4000).reset_index(drop=True) if "day_ok" in raw.columns else raw.tail(4000).reset_index(drop=True)
    if len(raw) < 60:
        continue
    daily = parquet_store.read(settings.paths.clean / "1d" / f"{parquet_store.file_stem(sym)}.parquet")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            feat = build_features(raw, "5m", daily=daily)
    except Exception:
        continue
    sigs = {}
    for strat in strategies:
        sigs[strat.strategy_id] = strat.run(StrategyContext(sym, "5m", feat))
    per_symbol[sym] = (feat, sigs)

print(f"{len(per_symbol)} symbols loaded")


def report(name, trades):
    n = len(trades)
    net = sum(t.pnl_net for t in trades)
    gross = sum(t.pnl_gross for t in trades)
    wins = sum(1 for t in trades if t.pnl_net > 0)
    print(f"{name:28s} trades={n:4d} win%={100*wins/n if n else 0:5.1f} gross={gross:12,.0f} net={net:12,.0f}")


# ---- baseline + entry-delay experiments (1) ----
for label, cutoff, sq in (("baseline (9:20 start)", None, time(15, 10)),
                          ("delay entries to 10:00", time(10, 0), time(15, 10)),
                          ("delay entries to 10:30", time(10, 30), time(15, 10))):
    all_trades = []
    for sym, (feat, sigs) in per_symbol.items():
        for sid, signals in sigs.items():
            use = [s for s in signals if cutoff is None or s.ts.time() >= cutoff]
            res = simulate_signals(feat, use, capital_per_trade=200_000.0, entry_fill_mode="next_open",
                                   limits=limits, square_off_time=sq)
            all_trades += res.trades
    report(label, all_trades)

# ---- square-off experiment (2) ----
for label, sq in (("square-off 15:10 (current)", time(15, 10)), ("square-off 15:00", time(15, 0))):
    all_trades = []
    for sym, (feat, sigs) in per_symbol.items():
        for sid, signals in sigs.items():
            res = simulate_signals(feat, signals, capital_per_trade=200_000.0, entry_fill_mode="next_open",
                                   limits=limits, square_off_time=sq)
            all_trades += res.trades
    report(label, all_trades)


# ---- chandelier exit experiment (3) ----
def chandelier_trades(mult, sq=time(15, 10)):
    trades = []
    for sym, (feat, sigs) in per_symbol.items():
        if "atr_14" not in feat.columns:
            continue
        ts_to_pos = {t: i for i, t in enumerate(feat["ts"])}
        highs, lows, closes = feat["high"].to_numpy(), feat["low"].to_numpy(), feat["close"].to_numpy()
        opens = feat["open"].to_numpy()
        atr = feat["atr_14"].to_numpy()
        for sid, signals in sigs.items():
            busy_until = None
            for sig in sorted(signals, key=lambda s: s.ts):
                if busy_until is not None and sig.ts <= busy_until:
                    continue
                i = ts_to_pos.get(sig.ts)
                if i is None or i + 1 >= len(feat):
                    continue
                entry_price = float(opens[i + 1])
                qty = max(1, int(200_000.0 // entry_price))
                a = float(atr[i]) if atr[i] == atr[i] else None
                if a is None or a <= 0:
                    continue
                if pre_trade_check(sig, entry_price, qty, limits, a)[0]:
                    continue
                side = sig.side
                extreme = entry_price
                exit_price = exit_reason = exit_ts = None
                entry_day = feat["ts"].iloc[i + 1].date()
                for j in range(i + 1, len(feat)):
                    tj = feat["ts"].iloc[j]
                    if tj.date() != entry_day:
                        exit_ts, exit_price, exit_reason = feat["ts"].iloc[j - 1], float(closes[j - 1]), "END_OF_DATA"
                        break
                    if tj.time() >= sq:
                        exit_ts, exit_price, exit_reason = tj, float(closes[j]), "SQUARE_OFF"
                        break
                    if side == Side.BUY:
                        extreme = max(extreme, float(highs[j]))
                        stop = extreme - mult * a
                        if lows[j] <= stop:
                            fill = min(stop, float(opens[j]))
                            exit_ts, exit_price, exit_reason = tj, fill, "STOP"
                            break
                    else:
                        extreme = min(extreme, float(lows[j]))
                        stop = extreme + mult * a
                        if highs[j] >= stop:
                            fill = max(stop, float(opens[j]))
                            exit_ts, exit_price, exit_reason = tj, fill, "STOP"
                            break
                if exit_price is None:
                    exit_ts, exit_price, exit_reason = feat["ts"].iloc[-1], float(closes[-1]), "END_OF_DATA"
                direction = 1 if side == Side.BUY else -1
                pnl_gross = direction * (exit_price - entry_price) * qty
                overnight = exit_ts.date() != feat["ts"].iloc[i + 1].date()
                costs = cm.actual_trade_cost(entry_price, exit_price, qty, side, sig.horizon, overnight).total
                costs += cm.slippage(entry_price, a, qty)
                pnl_net = pnl_gross - costs
                busy_until = exit_ts

                class T: pass
                t = T(); t.pnl_net = pnl_net; t.pnl_gross = pnl_gross
                trades.append(t)
    return trades


for mult in (2.5, 3.0):
    report(f"chandelier exit {mult}x ATR", chandelier_trades(mult))
