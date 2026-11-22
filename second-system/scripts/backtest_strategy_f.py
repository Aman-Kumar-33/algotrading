"""Strategy F: isolates whether D/E's edge comes from the predicted EXIT or the predicted ENTRY.

Entry: plain native 15m MACD bullish crossover (same as baseline - no fast-timeframe prediction).
Exit: the same 1m+3m+5m+10m AND-confirmed predicted bearish state D/E's Strategy E uses.

Same NIFTY50/15m/3-day window (2026-11-18/19/20) as backtest_mtf_v2.py, reusing its data loader,
fast-timeframe alignment, cost model and reporting helpers unchanged.

    python scripts/backtest_strategy_f.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _bootstrap import init

from backend.data.resample import resample_bars
from backend.data.universe import load_universe

from backtest_new_strategies import Trade, _make_trade, add_indicators, raw_macd_crosses, summarize
from backtest_new_strategies_v2 import day_table
from backtest_mtf_v2 import align_to_15m, bullish_state, load_api_only, realized_split

MTF_TFS = ["1m", "3m", "5m", "10m"]


def simulate_native_entry_mtf_exit(symbol: str, df15: pd.DataFrame, aligned: pd.DataFrame,
                                   tfs: list[str], label: str) -> list[Trade]:
    bull15, bear15 = raw_macd_crosses(df15)
    bear_idx = np.flatnonzero(bear15)
    cols = [f"bull_{tf}" for tf in tfs]
    valid = ~aligned[cols].isna().any(axis=1).to_numpy()
    bear_all = (~aligned[cols].fillna(True)).all(axis=1).to_numpy() & valid

    opens, closes = df15["open"].to_numpy(), df15["close"].to_numpy()
    n = len(df15)
    trades, in_pos = [], False
    entry_i = entry_price = None

    def nearest_signed(idx_arr: np.ndarray, j: int) -> int | None:
        if len(idx_arr) == 0:
            return None
        k = int(idx_arr[np.argmin(np.abs(idx_arr - j))])
        return k - j

    for i in range(1, n - 1):
        if not in_pos:
            if bull15[i] and i + 1 < n:
                entry_i, entry_price, in_pos = i + 1, opens[i + 1], True
        else:
            if not valid[i] or not valid[i - 1]:
                continue
            if bear_all[i] and not bear_all[i - 1]:
                exit_j, exit_price = i + 1, opens[i + 1]
                exit_lead = nearest_signed(bear_idx, i)
                t = _make_trade(label, "15m", symbol, df15, entry_i, entry_price, exit_j, exit_price, "MTF_PREDICTED_SELL")
                t.bars_saved_vs_macd_sell = exit_lead
                trades.append(t)
                in_pos = False
    if in_pos:
        trades.append(_make_trade(label, "15m", symbol, df15, entry_i, entry_price, n - 1, closes[-1], "END_OF_DATA"))
    return trades


def load_saved(out_dir, name: str) -> list[Trade]:
    path = out_dir / name
    if not path.exists():
        return []
    df = pd.read_parquet(path)
    return [Trade(**{k: v for k, v in row.items() if k in Trade.__dataclass_fields__})
            for row in df.to_dict("records")]


def report_row(strat: str, trades: list[Trade]) -> str:
    s = summarize(trades)
    if s["trades"] == 0:
        return f"{strat:<28}{0:>7}"
    real, unreal, nr, nu = realized_split(trades)
    exit_leads = [t.bars_saved_vs_macd_sell for t in trades
                 if t.bars_saved_vs_macd_sell is not None and pd.notna(t.bars_saved_vs_macd_sell)]
    lead_str = f"{np.mean(exit_leads):>8.2f}" if exit_leads else f"{'n/a':>8}"
    realized_pct = real / s["net_pnl"] * 100 if s["net_pnl"] else float("nan")
    return (f"{strat:<28}{s['trades']:>7}{s['win_rate']*100:>6.1f}%{s['net_pnl']:>14,.0f}{s['profit_factor']:>7.2f}"
           f"{s['avg_bars_held']:>9.1f}{lead_str}   realized={real:,.0f}(n={nr}) unrealized={unreal:,.0f}(n={nu}) "
           f"realized%={realized_pct:.0f}%")


def main() -> int:
    settings, log = init("backtest_strategy_f")
    api_dir = settings.paths.live_data / "research" / "api_fetch"
    existing_dir = settings.paths.live_data / "research" / "mtf_backtest_v2"
    out_dir = settings.paths.live_data / "research" / "strategy_f_backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    nifty50 = set(load_universe(settings, "nifty50"))

    f_trades: list[Trade] = []
    used = skipped = 0
    for sym in sorted(nifty50):
        df15 = load_api_only(sym, "15m", api_dir)
        df1 = load_api_only(sym, "1m", api_dir)
        df5 = load_api_only(sym, "5m", api_dir)
        if df15 is None or df1 is None or df5 is None:
            skipped += 1
            continue
        df3 = resample_bars(df1, "3m")
        df10 = resample_bars(df5, "10m")
        if len(df3) < 20 or len(df10) < 10:
            skipped += 1
            continue
        df15 = add_indicators(df15)
        states = {
            "1m": bullish_state(df1, 1), "3m": bullish_state(df3, 3),
            "5m": bullish_state(df5, 5), "10m": bullish_state(df10, 10),
        }
        aligned = align_to_15m(df15, states)
        used += 1
        f_trades += simulate_native_entry_mtf_exit(sym, df15, aligned, MTF_TFS, "strategy_f")
    print(f"[nifty50/15m, Strategy F] symbols used={used} skipped={skipped}")
    if f_trades:
        pd.DataFrame([t.__dict__ for t in f_trades]).to_parquet(out_dir / "strategy_f_15m_nifty50.parquet")

    d_trades = load_saved(existing_dir, "macd_mtf_d_15m_nifty50.parquet")
    e_trades = load_saved(existing_dir, "macd_mtf_e_15m_nifty50.parquet")
    baseline_trades = load_saved(existing_dir, "baseline_15m_nifty50.parquet")

    print("\n=== COMPARISON: strategy_f vs macd_mtf_d vs macd_mtf_e vs baseline (nifty50, 15m, 3-day window) ===")
    header = (f"{'strategy':<28}{'trades':>7}{'win%':>7}{'net_pnl':>14}{'PF':>7}{'avg_bars':>9}"
             f"{'exit_lead':>9}  realized/unrealized")
    print(header)
    for strat, trades in (("strategy_f", f_trades), ("macd_mtf_d", d_trades),
                          ("macd_mtf_e", e_trades), ("baseline", baseline_trades)):
        print(report_row(strat, trades))

    print("\n=== DAY x STRATEGY (strategy_f vs D vs E vs baseline, nifty50, 15m) ===")
    bucket = {("strategy_f", "15m"): f_trades, ("macd_mtf_d", "15m"): d_trades,
             ("macd_mtf_e", "15m"): e_trades, ("baseline", "15m"): baseline_trades}
    dt = day_table(bucket)
    if not dt.empty:
        dt = dt.sort_values(["strategy", "day"])
        with pd.option_context("display.max_rows", None, "display.width", 160):
            print(dt.to_string(index=False, formatters={
                "net_pnl": lambda v: f"{v:,.0f}", "cum_pnl": lambda v: f"{v:,.0f}", "win_rate": lambda v: f"{v*100:.0f}%"}))
        dt.to_csv(out_dir / "day_strategy_f_vs_d_e_baseline.csv", index=False)

    log.info("backtest_strategy_f complete", extra={"data": {"trades": len(f_trades)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
