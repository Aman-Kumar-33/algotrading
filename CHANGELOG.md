# Changelog

One entry per tagged version (`git tag`). Newest first.

## v8 - 2026-12-10
Pool engine, news-source collector and a curated "catalyst pool" for next-day trading. Nothing in the trading rules (entries, exits, sizing) changed.
- **Pre-market stock-pool engine** (`second-system/scripts/build_pool.py`, `second-system/backend/selection/`): 100-point score from NSE corporate announcements,
  Marketaux news, price / volume / MACD / RSI / ATR / EMA / RVOL, sector and global strength, breakout. See `docs/pool_engine.md` for the method, the data sources and
  what the backtests found (no statistically significant next-day edge). `NSEClient.corporate_announcements`.
- **Marketaux verified live** (Free plan: 3 articles a request, 25 requests a day; symbols look like `HERITGFOOD.NS`). `news.load_token` now also accepts the `marketauxapi=` line
  name the key was saved under (before, the engine would not have found it).
- **News-source collector** `scripts/collect_news_sources.py`: NSE announcements / board meetings / event calendar / insider trades / corporate actions, Marketaux, 16 RSS feeds
  (ET, Mint, Business Standard, BusinessLine, HT, TOI, Investing.com, SEBI, RBI), Google News (general + one search per box / position / most-mentioned / Nifty 100 stock),
  Yahoo, GDELT. Writes `reports/news_sources_<day>/` (per stock, per source, one CSV). `backend/selection/mentions.py` matches company names and tickers in headlines
  (rules for Federal Reserve vs Federal Bank, Reserve / Central / Union Bank of India, SBI Life, MCX the exchange, IPO registrars, one-word names).
  Dead ends found and left out: Moneycontrol RSS (stale since 2024), Financial Express (HTML), BSE `api.bseindia.com` (403), GDELT (HTTP 429 from one IP).
- **Catalyst screen + curated pool**: `scripts/screen_catalysts.py` sizes each filing against the company (order / deal / buyback as % of market cap, buyback premium,
  today's reaction); `build_pool.py --from-file config/pools/pool_<day>.json --apply` applies a hand-curated pool (reasons and rejections are in the file).
  `announcements.py` now also reads rupee amounts written in full ("Rs. 108,07,77,777"), dollar amounts and buyback prices.
- **Pool for Fri 11 Dec 2026** (`config/pools/pool_2026-12-11.json`): 4 stocks - ORICONENT, SIGNATURE (tier A), DCBBANK, GLAND (tier B). Only 4 of about 750 covered stocks had a fresh,
  sized, not-yet-priced catalyst; 19 near-misses are listed with the reason. Saved into the boxes of all 3 systems; previous boxes are in `second-system/backups_pool/`.
- Tests: `tests/test_selection.py`, `tests/test_pool_catalysts.py` (matcher, amount parsing, applying a pool file, time zones).
- Found and fixed while building it: NSE filing times carry no zone (they are IST) and were first read as UTC (5.5 h late); Yahoo's newest daily bar can be half written.

Known issues (not fixed in this version)
- **A dead trading process can look alive.** `process_control._windows_pid_alive` counts Windows "access denied" as "running". On 2026-12-10 the Baseline's stale PID 4044 gave
  "access denied", so neither the dashboard auto-start nor the supervisor started it and it traded nothing that day (its 18 carried positions were not watched either). The stale
  `trading_process_paper.json` was moved aside by hand on 2026-12-10 (copy in `backups_pool/`). A real fix = check the process name and start time, and have the supervisor
  look for fresh candles; it also needs a rebuild of the frozen dashboard exe.
- Sys3 restarts mid-session lose crosses that happened before the restart; a boxed stock already above its signal at the last close cannot fire (arming rule).
- The login errors in `logs/<day>/app.log` print the Angel client code, password and TOTP in clear text (the logs are git-ignored).

## v7 - 2026-12-09
- Repo hygiene: `*.pid` and `*.log` ignored, pid files untracked, README documents the `second-system` fleet, this changelog added.
- Test fix: `test_the_two_boxes_are_separate...` no longer depends on the live Sys5 box file (it failed once Sys5's box held a saved pool). Full suite: 434 passed.
- Baseline before the pre-market stock-pool engine work (next version).

## v6 - 2026-12-09
- Sys3 exit: sell when 1m+3m+5m+10m are all MACD-bearish (instant) OR the 15m MACD is below its signal at a closed 15m bar, whichever comes first (`mtf_exit_rule: all_bearish_or_native`).
- Sys3 entry tolerance factor `macd_cross_tolerance_atr` 0.080 -> 0.040.

## v5 - 2026-12-09
- 10m chart timeframe, IN/OUT fill markers on every chart, "P&L before costs" column in completed trades.

## v4 - 2026-12-08
- Sys3 early entry read at the 10m closes (`forming15_at_10m`), news-pool cache merge, 10m / selection research.
- Note: the v4 tag lacks `*/backend/data/*` (a bare `data/` ignore rule hid it); fixed on `main` in 572db07.

## v3 - 2026-12-06
- Three-system fleet, shared feed hubs, manual/auto start, research suite.

## v2 - 2026-11-22
- `second-system` sandbox fork, `macd_mfi_cross` strategy.

## v1 - 2026-11-05
- Initial commit: strategies, risk/allocator, execution engine, dashboard.
