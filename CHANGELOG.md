# Changelog

One entry per tagged version (`git tag`). Newest first.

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
