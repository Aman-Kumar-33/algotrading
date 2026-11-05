# Algo Trading System

Python backend for NSE algo trading: 80% intraday / 20% long-term. The full plan is in
`../Algo_Trading_System_Plan.docx`.

**No servers to install.** Storage is SQLite (one file, `data/algo.db`) plus Parquet files. Components
talk through an in-process event bus. There is no Docker, TimescaleDB or Redis.

## Setup (once)

```powershell
cd "D:\Business\algo trading\v17 anthropic\algo-system"
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest            # all tests should pass
```

Every command below is run from `algo-system/` with `.venv\Scripts\python`.

## Phase 1: data

| Step | Command | What it does |
|---|---|---|
| 1 | `scripts/build_universe.py` | NIFTY 50/100/200/500 lists, F&O ban list, circuit price bands, and the instruments table |
| 2 | `scripts/download_history.py --dry-run` | Shows how many requests a download needs and how long it will take |
| 3 | `scripts/download_history.py` | Downloads history from Yahoo into `../backtest_data/raw/`. Rate-limited and resumable, so Ctrl+C is safe |
| 4 | `scripts/clean_data.py` | raw → `../backtest_data/clean/` plus quality reports |
| 5 | `scripts/data_status.py` | What's downloaded and how good it is |
| 6 | `scripts/replay_day.py --date 2026-09-25 --symbols RELIANCE,TCS` | Replays a real day through the live pipeline and checks parity |
| daily | `scripts/daily_collect.py` | Run after every close: refresh lists, then incremental download, then clean |
| rare | `scripts/update_holidays.py` | Refreshes the NSE holiday list (daily_collect already does this) |

A useful subset: `download_history.py --universe nifty50 --intervals 1d,5m`, or
`--symbols RELIANCE,TCS --intervals 1m`.

### Schedule the daily collector (Windows Task Scheduler)

Run once in PowerShell. It runs Monday to Friday at 16:30:

```powershell
schtasks /Create /TN "AlgoDailyCollect" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 16:30 `
  /TR "\"D:\Business\algo trading\v17 anthropic\algo-system\.venv\Scripts\python.exe\" \"D:\Business\algo trading\v17 anthropic\algo-system\scripts\daily_collect.py\""
```

Yahoo keeps only about 30 days of 1m bars and about 60 days of 5m/15m bars. Running this every day is how
our own long intraday history builds up.

## Phase 2: features & strategies

| What | Where |
|---|---|
| Indicators (EMA/RSI/MACD/ATR/ADX/Bollinger/Supertrend/VWAP/opening range/volume profile) | `backend/features/indicators.py` |
| Price-action structure (swings, BOS/CHoCH, order blocks, FVGs, liquidity sweeps, S/R zones) | `backend/features/price_action.py` |
| Candlestick patterns (~35, ATR-normalized, TA-Lib cross-checked) | `backend/features/patterns/candlestick.py` |
| Chart patterns (double/triple tops, H&S, triangles/wedges/channels, flags, cup & handle) | `backend/features/patterns/chart_patterns.py` |
| Context scoring (location/trend/volume/higher-TF/regime → 0-100 score) | `backend/features/patterns/context_score.py` |
| Regime classifier (trending/ranging/high-vol, + India VIX risk-off) | `backend/features/regime.py` |
| Pairs & lead-lag (cointegration, spread z-score, half-life, lead-lag correlation) | `backend/features/pairs.py` |
| One-call feature pipeline combining all of the above | `backend/features/pipeline.py` (`build_features`) |
| Strategy base class + Signal model (stop-loss mandatory or rejected) | `backend/strategies/base.py` |
| Versioned configs + immutable strategy_vault snapshots | `backend/strategies/registry.py` |
| The 18 strategies (13 intraday + 5 long-term) | `backend/strategies/intraday/`, `backend/strategies/longterm/`, listed in `backend/strategies/__init__.py` |

Seed (or re-seed after adding a new strategy) the v1 configs + vault snapshots + DB registration:

    python scripts/init_strategy_vault.py

Try a strategy on real data:

```python
from backend.features.pipeline import build_features
from backend.strategies.base import StrategyContext
from backend.strategies.registry import build_strategy
from backend.strategies.intraday.opening_range_breakout import OpeningRangeBreakout
import pandas as pd

raw = pd.read_parquet("../backtest_data/clean/5m/RELIANCE.parquet").tail(3000).reset_index(drop=True)
feat = build_features(raw, "5m")
strat = build_strategy(OpeningRangeBreakout, "v1")   # loads backend/strategies/configs/orb.yaml
signals = strat.run(StrategyContext("RELIANCE", "5m", feat))
```

Every strategy's `generate_signals` is vectorized (scans the whole DataFrame) and lookahead-safe - the
same call backtests years of history or drives live trading one new candle at a time. Pair-based
strategies (`pairs_spread_reversion`, `pairs_multiday`) and `lead_lag` need a second instrument's
feature DataFrame passed via `StrategyContext(..., extra={...})` - see `tests/test_integration_phase2.py`
for worked examples with real data.

All 18 strategies are `RESEARCH` status in `strategy_vault/` - none are backtested yet (Phase 3) or
approved for paper trading (Phase 4).

## Phase 3 (first slice): Angel One data + backtesting every strategy

**Angel One SmartAPI setup:** see the plan's "Angel One SmartAPI setup" section for exactly what to put
in each field when creating the app on Angel One's site, and why (static IP isn't needed yet - it's only
required for order placement, not historical data). Once you have an app, copy `.env.example` to `.env`
and fill in `ANGEL_API_KEY`, `ANGEL_CLIENT_CODE`, `ANGEL_PIN`, `ANGEL_TOTP_SECRET`.

| Step | Command | What it does |
|---|---|---|
| 1 | `scripts/fetch_angel_history.py --dry-run` | Shows the request plan and time estimate, no login, no requests |
| 2 | `scripts/fetch_angel_history.py` | Downloads NIFTY100 + key indices, 5m/15m/1h, 3 years, into `backtest_data/raw/angelone/`. Rate-limited far below Angel's documented limit (their historical API has documented, unresolved false-rate-limit-rejection reports - see the plan) |
| 3 | `scripts/backtest_strategies.py --symbols RELIANCE,TCS,INFY` | Runs every strategy (except the pair/lead-lag ones, which need a second instrument wired up - see `tests/test_integration_phase2.py`) against real clean data, simulates trades with real Indian costs (`backend/execution/cost_model.py`), and proves no signal could have "cheated" by seeing future data (`backend/research/validation.py`) |
| 4 | `scripts/backtest_report.py` | Turns `backtest_data/results/` into one self-contained `backtest_report.html` - equity curves, win rates, a pattern win-rate table, vs. NIFTY buy & hold |

Both scripts 2 and 3 are designed to run for a while over a big universe (that's expected, not a
problem) - use `--symbols`/`--limit` for a quick check, and let a full run go in the background rather
than watching it turn by turn. Results from a first v1 (unoptimized-defaults) pass are expected to show
mixed/negative P&L for several strategies - that's the point of Phase 3's parameter sweeps and
walk-forward optimization (not built yet), not a sign anything is broken.

**Angel One raw data isn't cleaned by `scripts/clean_data.py` yet** (that currently only sweeps
`raw/yfinance/`) - a small follow-up once real Angel data exists, extending
`backend/backtest_data_pipeline/pipeline.py` to also sweep `raw/angelone/`.

## Dashboard (GUI)

A local web dashboard - no cloud, no account, nothing leaves your machine.

    python scripts/dashboard.py              # opens http://127.0.0.1:8765 in your browser
    Dashboard.exe                             # same thing, no Python install needed - double-click it

It's one Python process (stdlib `http.server`, no new framework) serving a plain HTML/JS/CSS page.
All the maths (gross vs net P&L, win rate, profit factor, max drawdown, Sharpe, Sortino, CAGR, alpha,
beta vs NIFTY 50) lives in `backend/analytics/metrics.py` - computed once, centrally, from whatever
trades a mode produced; no strategy computes its own performance numbers.

**Tabs:**
- **Overview** - paper vs live aggregate performance, gross and net, side by side.
- **Strategies** - every registered strategy (all 18, not just the promoted ones - RESEARCH/REJECTED
  strategies still show their backtest numbers so you can see why they're not trading), with
  backtest/paper/live columns and its current status badge.
- **Paper Trading** - Start/Stop button (launches `scripts/run_trading.py --mode paper` as a background
  process), open positions, status.
- **Live Trading** - same, but Start is deliberately not a single click: type the confirmation phrase,
  then a browser confirm dialog, then it checks `trading.capital` is actually set before it will launch
  `--mode live --i-accept-real-money`. Only strategies you've explicitly set to LIVE status ever place
  real orders - see `scripts/promote_strategies.py --set-live`.
- **Logs** - tails the relevant `logs/*.jsonl` file.

Rebuild the exe after any code change: `python scripts/build_dashboard_exe.py` (needs
`pip install pyinstaller`, already in requirements.txt). Run the exe from inside `algo-system/` (next to
`config/`, `data/`, `scripts/`) - it resolves paths the same way every CLI script does; only the
frontend's HTML/JS/CSS are bundled into the exe itself.

**How this feeds strategy decisions:** the ensemble (`backend/ensemble/performance_tracker.py`) already
weights every strategy by its own rolling net-R (profit per unit of risk, after costs) and mutes it
below a small positive margin - that's the "only if profitable" gate, enforced automatically, the same
in backtests and live. The dashboard's richer metrics (alpha, beta, Sharpe, CAGR) are for *you* to review
a strategy's quality in more depth than net-R alone shows - they don't change position sizing themselves,
so a human (or a future automated layer) always has the full picture before promoting a strategy.

## Running the system every trading day (paper first, live when you decide)

All settings live in the `trading:` section of `config/settings.yaml`. The defaults are deliberately
conservative: 0.5% risk per trade, 2% daily loss limit, max 5 positions, no leverage.

| When | Command | What it does |
|---|---|---|
| once | set `trading.capital` in `config/settings.yaml` | your real capital - live refuses to start at 0 |
| after each close | `scripts/daily_collect.py` | keeps history fresh (the runner warns if it's >7 days old) |
| before 09:15 | `scripts/run_trading.py --preflight` | logs in, checks instruments/history/strategies, trades nothing |
| 09:00 daily | `scripts/run_trading.py` | **paper trading** on live Angel One ticks: real prices, simulated fills, real costs |
| when ready | `scripts/promote_strategies.py --set-live orb,quality_momentum_rank` | your decision, after reviewing paper results in `data/algo.db` (trades table) |
| 09:00 daily | `scripts/run_trading.py --mode live --i-accept-real-money` | real orders - only LIVE-status strategies trade |

How a day runs:
- Ticks become 5m candles. Promoted strategies are evaluated on each closed candle, then pass the
  ensemble and the risk gates: fee hurdles, risk sizing and caps, a daily loss kill switch, max 2 entries
  per stock per day, and no entries before 09:20 or after 14:45.
- **Intraday longs are bought as CNC.** If not exited by 15:10 they're carried overnight and sold on a
  later day: on their original stop (from the buy price), an opposite signal, or after 3 days.
  Same-day round trips are charged intraday costs; carried ones are charged delivery costs (STT both
  sides, DP charge).
- **Intraday shorts are MIS** and always square off at 15:10, ahead of Angel One's own 15:15.
- **Long-term signals** come from the daily candle after the close and execute at the next session (from
  09:20).
- **Open positions are saved** in `data/state/` and restored on the next start.
- **If the feed goes silent** for 2 minutes, new entries pause until ticks resume.
- **At the close** the ensemble's learned state is saved and an end-of-day summary is printed.

Placing orders from your own code requires a **static IP registered with Angel One** (SEBI rule).
Paper mode doesn't need one. Schedule it with Windows Task Scheduler like `daily_collect.py`.

**What the backtests say:** the promoted intraday strategies showed a positive *gross* edge in both
test periods, and trade only in the strongest condition found (volume >5x average). But their average
edge per trade was below Indian costs in backtests. Treat paper trading as the real test, and only move
a strategy to LIVE if its paper results are positive after costs.

## Phase 4.5: full-system backtest (Phase 2 + Phase 4 together)

**Status: BUILT (2026-10-01).** `scripts/backtest_strategies.py` tests each strategy in isolation (no
allocator, no risk manager, fixed capital-per-trade sizing); `scripts/paper_trade_replay.py` proves the
full live chain but only one real day at a time (too slow for a multi-month run). This is the missing
middle: every strategy's signals, across every symbol, flowing through the SAME `Allocator`/`RiskManager`
Phase 4 built, over a real multi-month period - risk-manager state (kill switch, daily P&L, concurrent
positions) and allocator weighting stay genuinely continuous across the whole run, not reset per symbol.

| Step | Command | What it does |
|---|---|---|
| 1 | `python scripts/backtest_full_system.py --symbols RELIANCE,TCS,INFY,HDFCBANK,ICICIBANK` | Quick check, all 15 wired-up strategies interacting through the allocator |
| 2 | `python scripts/backtest_full_system.py --universe nifty50 --limit 30` | Bigger run |
| 3 | `python scripts/backtest_full_system.py --strategies promoted --symbols RELIANCE,TCS` | Only `PAPER`/`LIVE`-status strategies - what would actually trade today |

`--strategies all` (default) deliberately includes the 11 already-rejected strategies too, since the
point is seeing how the *whole pool* interacts with the allocator/risk manager, not just the one
promoted strategy. `--capital` is a placeholder (default 1,000,000) - pass your real number if you want
the risk-manager sizing/limits to mean anything. Each run writes its own folder,
`backtest_data/results/full_system/<run-name>/{trades.parquet, summary.json, tracker.json}` -
`tracker.json` is the ensemble's learned state, which live trading can warm-start from.

Live-parity defaults (see the plan's Phase 4.6 for why each matters): fills at the next bar's open
(`--entry-fill signal` for the old same-bar fill), every Angel One charge incl. DP on delivery sells,
delivery shorts rejected, size = risk % x ensemble weight capped per position / per bucket / by bar
volume, and trades skipped when fees would exceed 25% of their risk (`--max-cost-to-risk`). Other knobs:
`--long-term-capital-pct` (default 0.2, i.e. the 80/20 split), `--intraday-leverage` (default 1 = none),
`--max-position-pct`.

Cost-hurdle flags (2026-10-02): `--max-cost-to-risk-intraday` (default 0.10), `--max-cost-to-risk-long-term`
(0.25), `--min-reward-to-cost` (3.0), `--max-entries-per-symbol-per-day` (2). Intraday strategies only
trade with the daily trend (`daily_trend_filter: true` in their configs). The pre-change system is backed up
in `../backups/algo-system_2026-10-02_before-cost-improvements/`.

**After a new Angel One fetch, always re-run `scripts/clean_data.py --intervals 5m,15m,1h`** - the raw
history isn't used until it's cleaned (this is how 104 of 107 symbols sat at 57 days of 5m data until
2026-10-01).

## Phase 4: ensemble, risk manager, paper trading engine

**Status: BUILT (2026-10-01).** Only `quality_momentum_rank` is promoted to `PAPER` status right now -
Phase 3's walk-forward validation (`scripts/walk_forward_strategies.py`) found it was the one strategy
with a genuine out-of-sample edge; all 11 intraday strategies tested were rejected (zero profitable
parameter combination in 15 independent 3-year windows), and 3 long-term strategies need a rerun with
more symbols before a call can be made. See `scripts/promote_strategies.py` for the exact evidence behind
each status.

| Piece | Where | What it does |
|---|---|---|
| Risk manager | `backend/risk/` | Hard gate: ATR/risk-% position sizing, max positions, daily loss limit → kill switch, consecutive-loss limit, no-entry windows. `RiskLimits.capital` is a placeholder you must set to your real number. |
| Meta-allocator | `backend/ensemble/` | Weights each strategy by its own rolling real (not backtest) regime-conditioned win rate; losing strategies fade toward zero automatically. Merges/resolves conflicting signals for the same symbol. |
| Order manager + paper broker | `backend/execution/order_manager.py`, `backend/brokers/paper.py` | Tick-level stop/target/square-off, same cost model as the backtester, same `broker.place_order()` path a real broker would use. |
| Live wiring | `backend/execution/strategy_runner.py` | Subscribes to closed candles, runs strategies, enforces the promotion gate (only `PAPER`/`LIVE` strategies reach the allocator). |
| End-to-end proof | `scripts/paper_trade_replay.py` | Replays a real historical day through the whole chain - ticks to a closed, costed trade. |

**Known gap, deferred on purpose:** genuine live (not replayed) paper trading needs Angel One's WebSocket
tick stream, which isn't built - `backend/brokers/angel.py` only has REST historical data and order
placement so far. Everything in Phase 4 is broker-agnostic, so this is a clean follow-up adapter method
later, not a redesign.

## Yahoo Finance facts (verified on real data, 2026-09-27)

- **One HTTP request per symbol.** Passing many tickers to `yf.download()` doesn't reduce requests, so
  the rate limiter counts symbols. The default is 30 per minute, which puts a full NIFTY 500 download
  (all intervals) at about 4,000 requests, or roughly 2¼ hours the first time.
- **Intraday data is only reliable until 15:15 IST.** Stock bars stop at 15:15. Index bars after 15:15
  are frozen copies of the 15:15 price. The cleaner drops everything from 15:15 onward. This doesn't
  matter for us, because intraday positions square off at 15:15.
- **Most sector indices have no history on Yahoo.** ^CNXAUTO, ^CNXFMCG, ^CNXMETAL and others return only
  the latest bar. Sector indices will be built from constituent stocks instead.
- **Yahoo's 5m bars equal its 1m bars resampled** (100% match), so 15m/1h can be rebuilt from our own archive.
- History depth: 1d is full (RELIANCE back to 1996), 1h about 730 days, 5m/15m about 60 days, 1m about 30 days.

## Layout

```
algo-system/
  config/settings.yaml        all tunables: rate limits, session times, cleaning thresholds, universe
  config/nse_holidays.yaml    NSE holidays (auto-refreshed from NSE)
  backend/core/               config, JSON logging, event bus, models, clock, timeframes
  backend/storage/            SQLite schema (db.py), atomic Parquet helpers
  backend/backtest_data_pipeline/
      rate_limiter.py         token bucket, backoff + circuit breaker, single-process lock
      manifest.py             what's been downloaded (resume / incremental)
      yf_downloader.py        Yahoo downloader
      cleaner.py              cleaning rules
      corporate_actions.py    splits/bonuses/dividends, adjusted and unadjusted prices
      quality_report.py       0-100 quality score per symbol and interval
      pipeline.py             raw -> clean orchestration
  backend/data/
      market_calendar.py      trading days, holidays, session times
      session.py              session state machine (pre-open, open, square-off, close, EOD freeze)
      candle_builder.py       ticks -> 1m/5m/15m/1h/1d candles
      market_data.py          live pipeline: ticks -> candles -> SQLite + end-of-day snapshot
      universe.py             index lists, liquidity filter, gap scan, instruments sync
      nse_client.py           NSE / niftyindices public files
      resample.py             session-aligned resampling
  backend/brokers/            BrokerAdapter interface, ReplayAdapter, AngelOneAdapter (angel.py), PaperBroker (Phase 4)
  backend/features/           indicators, price_action, regime, pairs, patterns/, pipeline.py (Phase 2)
  backend/strategies/         base.py, registry.py, intraday/*.py, longterm/*.py, configs/*.yaml (Phase 2)
  backend/execution/          cost_model.py (Phase 3), order_manager.py, strategy_runner.py (Phase 4)
  backend/research/           simple_backtester.py, validation.py, report.py (Phase 3), param_sweep.py, walk_forward.py (Phase 3 tuning)
  backend/risk/               position_sizing.py, kill_switch.py, risk_manager.py (Phase 4 hard gate)
  backend/ensemble/           performance_tracker.py, allocator.py (Phase 4 meta-allocator)
  backend/core/secrets.py     .env loading, Angel One credential helper
  scripts/                    command-line entry points
  tests/                      pytest suite (offline: fake Yahoo, synthetic market days, real historical data)
  data/                       algo.db, live/ and replay/ day snapshots   (git-ignored)
  logs/                       *.jsonl structured logs                    (git-ignored)
../backtest_data/             historical data lake                       (outside the repo)
../strategy_vault/            immutable per-version strategy snapshots   (outside the repo)
```
