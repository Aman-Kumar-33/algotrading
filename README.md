# Algo Trading System (NSE, Angel One)

A Python algo-trading system for NSE India via Angel One's SmartAPI: strategy pool, ensemble
allocator with performance-based weighting, risk manager, paper/live execution engine, backtesting
(single-strategy, full-system, walk-forward), and a React dashboard.

No external server infrastructure - SQLite + Parquet + an in-process event bus, no Docker/Redis.

## The paper-trading fleet (`second-system/`)

`second-system/` is the active sandbox: three MACD-based paper systems that run side by side on Angel One data.
`algo-system/` (below) is the original multi-strategy system and is kept for reference.

| System | Dashboard | Rule in one line |
|---|---|---|
| MACD Baseline | `:8766` | 15m MACD cross, long only, intraday |
| Sys3 (`sys3_exit4tf`) | `:8769` | entry = forming 15m MACD read at each 10m close (ATR tolerance); exit = 1m/3m/5m/10m all bearish OR 15m MACD below signal; CNC, carried overnight |
| Sys5 MFlow (`sys5_mfi_bounce`) | `:8771` | MFI bounce off oversold, long only |

- Each system trades only its own stock box (`<data dir>/state/watchlist_paper.json`); an empty box buys nothing, open positions still get their exits.
- Angel allows three websockets per client, so the systems share three feed hubs (`:8781-8783`, `scripts/feed_hub.py`).
- Dashboards run from the frozen `all3systems.exe` (build with `build_one/all3systems.spec`); the trading processes run from source via the supervisor (history warm-up 09:10, trading from 09:15).
- Credentials: copy `second-system/.env.example` to `second-system/.env` (or keep a root `env.txt`, also gitignored). **Never commit them.**
- Settings: `second-system/config/settings.yaml` (fleet) and `config/settings_sys3_exit4tf.yaml`, `config/settings_sys5_mfi_bounce.yaml` (per system).
- Stock pool for the next session: `scripts/build_pool.py` (100-point score from NSE announcements, Marketaux news and price data; `--from-file config/pools/pool_<day>.json` applies a hand-curated catalyst pool), `scripts/collect_news_sources.py` (what every news / filing source says about every stock), `scripts/screen_catalysts.py` (filings sized against the company; see `docs/pool_engine.md`), `scripts/prepare_box_history.py` (warms history for a box), `scripts/news_pool.py` (NewsAPI research). Generated reports go to `second-system/reports/` (gitignored).
- Tests: `cd second-system && pytest`.
- Versions and what changed: see `CHANGELOG.md`.

**Status, stated plainly:** this is paper trading. Backtests and paper results so far show costs (about 0.27% a round trip on delivery trades) outweigh the signal edge; nothing here is proven profitable. Do not point it at real money.

## Layout (`algo-system/`)

- `algo-system/backend/` - strategies, risk manager, ensemble allocator, execution engine, Angel One broker adapter, analytics
- `algo-system/scripts/` - CLI entry points (run trading, backtest, promote strategies, build the dashboard .exe)
- `algo-system/frontend/dashboard-react/` - the dashboard UI (Vite + React)
- `algo-system/tests/` - pytest suite
- `algo-system/config/settings.yaml` - all tunable settings (capital split, risk limits, universe, etc.)
- `strategy_vault/` - immutable per-version snapshots of every strategy's params (audit trail)
- `backtest_data/` - historical OHLCV cache (gitignored - regenerate locally, see below)

## Setup

1. **Python**: 3.12+. From `algo-system/`:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```

2. **Frontend** (only needed if you're changing the dashboard UI):
   ```
   cd frontend/dashboard-react
   npm install
   npm run build
   ```

3. **Credentials**: copy `algo-system/.env.example` to `algo-system/.env` and fill in your real
   Angel One SmartAPI values (`ANGEL_API_KEY`, `ANGEL_CLIENT_CODE`, `ANGEL_PIN`, `ANGEL_TOTP_SECRET`).
   **Never commit `.env`** - it's gitignored for a reason.

4. **Settings**: review `algo-system/config/settings.yaml` before running anything live - in
   particular `trading.capital` (real capital; live mode refuses to start at 0) and
   `trading.universe`.

5. **Historical data** (needed for backtesting, not for live/paper trading): download it with the
   pipeline under `backend/backtest_data_pipeline/` - it populates `backtest_data/`, which is
   gitignored since it's large and fully regenerable.

## Running it

From `algo-system/`:

```
python scripts/run_trading.py --mode paper          # paper trading (no real orders)
python scripts/run_trading.py --mode live --i-accept-real-money   # real orders - real capital at risk
python scripts/dashboard.py                         # web dashboard (serves frontend/dashboard-react/dist)
python scripts/backtest_strategies.py --universe nifty50          # backtest every strategy
python scripts/backtest_full_system.py --universe nifty50 --strategies promoted   # integrated backtest
python scripts/promote_strategies.py --dry-run      # see current PAPER/LIVE/REJECTED status
```

Or build a standalone dashboard executable (bundles the frontend, no Python/Node needed to run it):
```
python scripts/build_dashboard_exe.py
```
This produces `algo-system/dist/Dashboard.exe` - copy it next to `config/`, `data/`, `scripts/` and
run it from there.

## Tests

```
cd algo-system
pytest
```

## Safety notes

- **Paper mode never risks real money** and auto-starts at market open by default.
- **Live mode requires `--i-accept-real-money`** plus a typed confirmation phrase in the dashboard,
  and refuses to start if `trading.capital` is 0.
- A strategy only reaches live execution after being promoted via `scripts/promote_strategies.py`,
  with the evidence for that decision recorded in the script itself and in `strategy_vault/`.
