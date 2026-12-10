# Pre-market stock pool engine

`second-system/scripts/build_pool.py` builds the stock pool for the next session (20-30 stocks) from NSE announcements, news and price data,
ranked by a 100-point score. It changes nothing live unless `--apply` is given (then it saves the pool into the stock boxes of all three systems
and backs the old boxes up first).

```
NSE announcements ┐
Marketaux news    ├─> collection / cleaning / validation ─> technical analysis + news analysis ─> 100-point ranking ─> pool of 20-30
Daily price+volume┘                                          (MACD RSI ATR EMA RVOL)  (sentiment, event impact)
```

## Score (100 points)

| Component | Points | Where |
|---|---|---|
| Previous-day price momentum | 15 | `backend/selection/technicals.py` |
| Volume strength | 15 | technicals |
| Volatility (ATR) | 10 | technicals |
| MACD, RSI and EMA | 15 | technicals |
| Corporate announcements | 20 | `backend/selection/announcements.py` |
| News sentiment and impact | 10 | `backend/selection/news.py` |
| Sector and global market strength | 10 | technicals (sector index vs Nifty 6, overnight US/Asia indices 4) |
| Breakout potential | 5 | technicals |

Gates before ranking: price >= Rs 30, 20-day turnover >= Rs 5 cr, 20-day average range >= 1.2%, not locked at a circuit limit, no clearly negative
filing (insolvency admitted, loan default, fraud, ED/CBI action, SEBI order, rating downgrade, auditor / CFO / MD / CEO resignation, adverse audit opinion)
and no clearly negative news. At most N stocks per industry (default 5; 3 for the Dec 10 pool).

## Data sources

* **NSE announcements** - the JSON the page https://www.nseindia.in/companies-listing/corporate-filings-announcements itself calls:
  `/api/corporate-announcements?index=equities&from_date=DD-MM-YYYY&to_date=DD-MM-YYYY` (homepage cookie first; `NSEClient.corporate_announcements`).
  Fields used: `symbol`, `desc` (NSE's category), `attchmntText` (one generic sentence), `sort_date`, `smIndustry`, and `voiceSummary` (NSE's summary of the
  PDF, present on only about 3% of rows). The PDF / XBRL itself is **not** read, so e.g. the size of a results beat is unknown. The RSS feed
  (`nsearchives.nseindia.com/content/RSS/Online_announcements.xml`) works too but carries company names, not tickers.
* **Marketaux** - `GET https://api.marketaux.com/v1/news/all?countries=in&filter_entities=true&must_have_entities=true&published_after=...&api_token=...`
  (built to https://www.marketaux.com/documentation). Token: `marketaux=<key>` line in `env.txt` (gitignored) or env var `MARKETAUX_API_TOKEN`.
  Plan limits (pricing page): Free 25 requests/day and 3 articles per request; Basic 2,500 and 20; Standard 10,000 and 50. The free plan therefore reads
  at most about 75 articles a day - not enough to cover the market. **Not yet verified against a live key** (none existed when this was written); the
  parser is tested against the documented response shape only, and the docs do not show how an Indian symbol is spelled, so symbols are normalised and
  matched against the NSE list with a company-name fallback. Without a token the pool falls back to the NewsAPI tier file from `scripts/news_pool.py`
  (about 35 stocks a day, 24 h delayed, Developer-plan testing licence).
* **Prices** - two years of daily bars from Yahoo in batches (about a minute for 1,800 stocks; Angel's candle API is about 4.4 s per symbol). Yahoo writes the
  newest bar in pieces (OHLV first, close later); `technicals.panels` drops a half-filled last day and the builder aborts if the newest complete bar is
  not the last session.

## What the checks found (be sceptical of the score)

45 sessions (1 Oct - 8 Dec 2026), top 30 each day vs the tradable-universe average, next session, excess return:

| Pool method | close-to-close | open-to-close |
|---|---|---|
| New 100-point score (no news history exists) | +0.04% /day (t 0.4) | -0.09% (t -0.9) |
| Previous composite (near 52-week high + weak close + drop) | -0.19% (t -1.8) | -0.07% (t -0.7) |

Neither is statistically different from zero, and the universe itself fell 0.16% a day open-to-close in this window, so a long-only intraday book starts
behind. Two years of Nifty-500 data, components alone (top 30, excess close-to-close, first half / second half of the sample): momentum -0.01 / -0.13
(t -2.7), breakout 0.00 / -0.12 (t -2.6), volume +0.08 / -0.05, ATR +0.01 / +0.02, MACD-RSI-EMA -0.02 / -0.07. In the last six months the previous day's
winners, strong closes and breakouts gave back some of it the next day. Two effects held in both halves and are built in as guards: a volume blow-off
(relative volume of 5x or more) fell about 0.3% the next day (t -4), and a stock down 5% or more kept falling.

Announcements (10 weeks, filings made after the close / before the open, next-day excess close-to-close): large order wins +1.1% (t 2.4, n 35), almost all
of it in the opening gap (+1.5%) - open-to-close it was -0.35%; press releases +0.4% (n 393); credit-rating and allotment notices +0.3%; results,
dividends / record dates and resignations negative. The effect of a filing is mostly in the gap, which the fleet (it enters after the open on a MACD cross)
cannot capture.

Dec 9 outcome of the two methods, one day only: the previous pool (+0.92% close-to-close, 18 of 30 up) vs the new score run as of Dec 8 (+0.60%,
16 of 30 up); zero names in common; the tradable universe averaged +0.10%.

## Catalyst pool (curated) and the news-source collector

The 100-point pool is a broad screen. For a *next-day-only* bet there is a stricter, hand-judged mode:

```
python scripts/collect_news_sources.py                      # what every source says about every stock -> reports/news_sources_<day>/
python scripts/screen_catalysts.py --since "2026-12-10 11:00"   # size each filing against the company, check today's reaction -> reports/pool/catalyst_screen_<day>.csv
# judgment -> config/pools/pool_<day>.json   (picks with reasons, plus the near-misses and why they were rejected)
python scripts/build_pool.py --from-file config/pools/pool_<day>.json --apply
python scripts/prepare_box_history.py <settings file>        # warm the history of the new box for each system, then re-check it is usable at 09:10
```

A stock goes in only if the news is a **fact** (NSE filing or several outlets), **fresh** (filed after the close or in the last hour, so the price has not reacted),
**immediate and sized** (a buyback price, an order / land win that is a large part of the company, a regulatory approval - not a multi-year capex plan or an MoU) and the price
has **not already run** (no gain above ~3%, no 3x volume spike, no circuit), and it is **tradable** (price >= Rs 30, 20-day turnover >= Rs 3 cr, no negative filing).
Tier A = clearest; tier B = positive but smaller or partly priced. The first run (pool for 11 Dec 2026) kept 4 of about 750 covered stocks.

Things the collector taught us (all handled in code, kept here so they are not rediscovered):
* NSE filing times have no zone - they are IST (reading them as UTC made every filing look 5.5 h later and "after the close" when it was not).
* A rupee figure can be written in full ("Rs. 108,07,77,777" = Rs 108 cr) - without that, a Rs 108 cr order looked like "size unknown".
* Name matching is approximate. "Federal Reserve" is not Federal Bank, "Reserve / Central / Union Bank of India" are not Bank of India, "SBI Life" is not SBI, MCX is also an exchange.
  `backend/selection/mentions.py` carries the rules and `tests/test_pool_catalysts.py` pins them; rows where every match is by name are flagged `name-only (verify)`.
* Marketaux Free = 3 articles a request, 25 requests a day: about 70 articles, not the market. A same-day rerun reuses the saved response.
* A buyback announced for a minority of the shares is worth less than its headline premium: the blended value is roughly premium x share of equity bought back.

## Known limits

* Weights are the user's; the shapes inside them are documented priors plus the two guards above. Nothing is fitted beyond that.
* The news row is empty in the backtest (no history), so the backtest scores 90 of 100 points.
* Order size is compared in absolute rupees, not against market cap (share counts are not in the data).
* Sector strength uses Yahoo index tickers (`^CNXIT`, `^NSEBANK`, ...); stocks whose NSE industry is not mapped use the broad Nifty.
