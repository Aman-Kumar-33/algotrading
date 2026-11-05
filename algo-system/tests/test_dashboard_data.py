import json

import pandas as pd
import pytest

from backend.analytics import dashboard_data as dd
from backend.core.config import Settings
from backend.storage.db import init_db


@pytest.fixture
def settings(tmp_path):
    return Settings({"trading": {"capital": 500_000, "paper_capital": 1_000_000, "intraday_capital_pct": 0.8,
                                "long_term_capital_pct": 0.2},
                     "paths": {"backtest_data": str(tmp_path / "backtest_data"), "live_data": str(tmp_path / "data"),
                              "logs": str(tmp_path / "logs")}},
                    root=tmp_path)


@pytest.fixture
def conn(settings):
    c = init_db(settings.paths.db_file)
    yield c
    c.close()


def _insert_trade(conn, mode, strategy_id, pnl_gross, costs, pnl_net, exit_ts, symbol="RELIANCE"):
    conn.execute("""insert into trades (mode, strategy_id, strategy_version, symbol, side, horizon, qty,
                                        entry_ts, entry_price, exit_ts, exit_price, stop_loss, pnl_gross,
                                        costs, pnl_net)
                   values (?, ?, 'v1', ?, 'BUY', 'INTRADAY', 10, ?, 100, ?, 101, 95, ?, ?, ?)""",
                (mode, strategy_id, symbol, exit_ts, exit_ts, pnl_gross, costs, pnl_net))


def test_load_capital_reads_the_trading_section(settings):
    cap = dd.load_capital(settings)
    assert cap == {"capital": 500_000.0, "paper_capital": 1_000_000.0, "intraday_pct": 0.8, "long_term_pct": 0.2}


def test_db_trades_filters_by_mode_and_strategy(conn):
    _insert_trade(conn, "PAPER", "orb", 100, 10, 90, "2026-01-01T10:00:00")
    _insert_trade(conn, "LIVE", "orb", 50, 5, 45, "2026-01-02T10:00:00")
    _insert_trade(conn, "PAPER", "supertrend_adx", 20, 2, 18, "2026-01-03T10:00:00")

    assert len(dd.db_trades(conn, "paper", "orb")) == 1
    assert len(dd.db_trades(conn, "paper")) == 2
    assert len(dd.db_trades(conn, "live", "orb")) == 1
    assert dd.db_trades(conn, "live", "supertrend_adx") == []


def test_db_trades_skips_rows_with_no_exit_ts(conn):
    conn.execute("""insert into trades (mode, strategy_id, strategy_version, symbol, side, horizon, qty,
                                        entry_ts, entry_price, stop_loss)
                   values ('PAPER', 'orb', 'v1', 'RELIANCE', 'BUY', 'INTRADAY', 10, '2026-01-01T10:00:00', 100, 95)""")
    assert dd.db_trades(conn, "paper", "orb") == []   # still open - not a closed trade yet


def test_latest_backtest_trades_prefers_the_newest_full_system_run(settings, tmp_path):
    old_dir = settings.paths.results / "full_system" / "run_old"
    new_dir = settings.paths.results / "full_system" / "run_new"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    pd.DataFrame({"strategy_id": ["orb"], "pnl_gross": [1.0], "costs": [0.0], "pnl_net": [1.0],
                 "exit_ts": ["2026-01-01"]}).to_parquet(old_dir / "trades.parquet")
    pd.DataFrame({"strategy_id": ["orb", "supertrend_adx"], "pnl_gross": [2.0, 9.0], "costs": [0.0, 0.0],
                 "pnl_net": [2.0, 9.0], "exit_ts": ["2026-01-02", "2026-01-02"]}).to_parquet(new_dir / "trades.parquet")
    import os
    os.utime(new_dir / "trades.parquet", None)   # ensure a distinct, later mtime than old_dir's file

    trades = dd.latest_backtest_trades(settings, "orb")
    assert len(trades) == 1 and trades[0].pnl_net == 2.0   # from run_new, not run_old


def test_latest_backtest_trades_falls_back_to_per_strategy_backtest(settings):
    out_dir = settings.paths.results / "orb" / "v1"
    out_dir.mkdir(parents=True)
    pd.DataFrame({"pnl_gross": [5.0], "costs": [1.0], "pnl_net": [4.0], "exit_ts": ["2026-01-01"]}).to_parquet(
        out_dir / "trades.parquet")
    trades = dd.latest_backtest_trades(settings, "orb")
    assert len(trades) == 1 and trades[0].pnl_net == 4.0


def test_latest_backtest_trades_empty_when_nothing_on_disk(settings):
    assert dd.latest_backtest_trades(settings, "orb") == []


def test_strategy_rows_covers_every_registered_strategy_with_its_status(settings, conn):
    from backend.strategies.registry import register_version, load_params
    from backend.strategies import ALL_STRATEGIES
    cls = ALL_STRATEGIES[0]
    strat = cls(params=load_params(cls.strategy_id, "v1"), version="v1")
    register_version(conn, strat, status="PAPER")

    rows = dd.strategy_rows(settings, conn)
    assert len(rows) == len(ALL_STRATEGIES)
    by_id = {r["id"]: r for r in rows}
    assert by_id[cls.strategy_id]["status"] == "PAPER"
    other = [r for r in rows if r["id"] != cls.strategy_id][0]
    assert other["status"] == "RESEARCH"   # default when never registered
    assert "sharpe" in by_id[cls.strategy_id]["backtest"]


def test_overview_aggregates_paper_and_live_separately(settings, conn):
    _insert_trade(conn, "PAPER", "orb", 100, 10, 90, "2026-01-01T10:00:00")
    _insert_trade(conn, "LIVE", "orb", -50, 5, -55, "2026-01-02T10:00:00")
    ov = dd.overview(settings, conn)
    assert ov["paper"]["net_pnl"] == 90 and ov["live"]["net_pnl"] == -55
    assert ov["capital"]["capital"] == 500_000.0


def test_overview_includes_a_today_only_block_that_excludes_older_trades(settings, conn):
    _insert_trade(conn, "PAPER", "orb", 100, 10, 90, "2026-01-01T10:00:00")
    ov = dd.overview(settings, conn)
    assert ov["paper"]["net_pnl"] == 90            # all-time still includes it
    assert ov["paper_today"]["net_pnl"] == 0.0     # but "today" (real wall-clock date) doesn't
    assert ov["paper_today"]["trades"] == 0


def test_db_trades_since_filters_to_trades_on_or_after_that_date(conn):
    _insert_trade(conn, "PAPER", "orb", 100, 10, 90, "2026-01-01T10:00:00")
    _insert_trade(conn, "PAPER", "orb", 50, 5, 45, "2026-01-03T10:00:00", symbol="TCS")
    assert len(dd.db_trades(conn, "paper", since="2026-01-03")) == 1
    assert len(dd.db_trades(conn, "paper", since="2026-01-01")) == 2


def test_daily_pnl_groups_by_calendar_day_newest_last(conn):
    _insert_trade(conn, "PAPER", "orb", 100, 10, 90, "2026-01-01T10:00:00")
    _insert_trade(conn, "PAPER", "orb", 50, 5, 45, "2026-01-01T13:00:00", symbol="TCS")
    _insert_trade(conn, "PAPER", "orb", -20, 2, -22, "2026-01-02T10:00:00")
    rows = dd.daily_pnl(conn, "paper", days=30)
    assert [r["day"] for r in rows] == ["2026-01-01", "2026-01-02"]
    assert rows[0]["net"] == 135 and rows[0]["trades"] == 2
    assert rows[1]["net"] == -22


def test_ensemble_weights_parses_the_saved_tracker(settings):
    state_dir = settings.paths.live_data / "state"
    state_dir.mkdir(parents=True)
    payload = {"config": {}, "history": {"orb|trending_up": [0.5, 0.3], "orb|ranging": [-0.1]}}
    (state_dir / "tracker_paper.json").write_text(json.dumps(payload), encoding="utf-8")
    w = dd.ensemble_weights(settings, "paper")
    assert w["orb"]["trending_up"]["n"] == 2 and w["orb"]["trending_up"]["mean_r"] == pytest.approx(0.4)
    assert w["orb"]["ranging"]["mean_r"] == pytest.approx(-0.1)


def test_ensemble_weights_empty_when_no_tracker_yet(settings):
    assert dd.ensemble_weights(settings, "live") == {}


def test_process_status_defaults_to_not_running(settings):
    st = dd.process_status(settings)
    assert st == {"paper": {"running": False}, "live": {"running": False}}


def test_open_positions_reads_the_saved_state_file(settings):
    state_dir = settings.paths.live_data / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "open_positions_paper.json").write_text(json.dumps([{"symbol": "RELIANCE", "qty": 10}]),
                                                         encoding="utf-8")
    assert dd.open_positions(settings, "paper") == [{"symbol": "RELIANCE", "qty": 10}]
    assert dd.open_positions(settings, "live") == []


def test_positions_with_pnl_adds_ltp_and_unrealized_pnl_from_the_candles_table(settings, conn):
    state_dir = settings.paths.live_data / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "open_positions_paper.json").write_text(json.dumps(
        [{"symbol": "RELIANCE", "side": "BUY", "qty": 10, "entry_price": 100.0}]), encoding="utf-8")
    conn.execute("""insert into candles (symbol, timeframe, ts_start, ts_end, open, high, low, close, volume,
                                        tick_count, source) values ('RELIANCE','5m','t1','t2',100,105,99,104,
                                        1000,10,'live')""")
    conn.commit()
    rows = dd.positions_with_pnl(settings, conn, "paper")
    assert rows[0]["ltp"] == 104.0 and rows[0]["unrealized_pnl"] == 40.0


def test_positions_with_pnl_is_none_when_no_candle_data_exists(settings, conn):
    state_dir = settings.paths.live_data / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "open_positions_paper.json").write_text(json.dumps(
        [{"symbol": "NOPE", "side": "BUY", "qty": 10, "entry_price": 100.0}]), encoding="utf-8")
    rows = dd.positions_with_pnl(settings, conn, "paper")
    assert rows[0]["ltp"] is None and rows[0]["unrealized_pnl"] is None


def test_tail_log_returns_the_last_n_lines_parsed(settings):
    settings.paths.logs.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"ts": f"2026-01-01T10:0{i}:00", "level": "INFO", "logger": "x", "msg": f"line{i}",
                        "data": {}}) for i in range(10)]
    (settings.paths.logs / "run_trading_paper.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = dd.tail_log(settings, "run_trading_paper", n=3)
    assert [r["msg"] for r in out] == ["line7", "line8", "line9"]
    assert dd.tail_log(settings, "does_not_exist") == []


def test_tail_log_classifies_intraday_and_long_term_and_leaves_system_lines_unclassified(settings):
    settings.paths.logs.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"ts": "t1", "level": "INFO", "logger": "x", "msg": "position opened",
                   "data": {"strategy": "orb", "symbol": "RELIANCE"}}),
        json.dumps({"ts": "t2", "level": "INFO", "logger": "x", "msg": "position opened",
                   "data": {"strategy": "quality_momentum_rank", "symbol": "TCS"}}),
        json.dumps({"ts": "t3", "level": "INFO", "logger": "x", "msg": "dashboard started", "data": {}}),
    ]
    (settings.paths.logs / "run_trading_paper.jsonl").write_text("\n".join(lines), encoding="utf-8")
    out = dd.tail_log(settings, "run_trading_paper")
    assert [r["horizon"] for r in out] == ["INTRADAY", "LONG_TERM", None]


def test_tail_log_keeps_unparsable_lines_as_raw_instead_of_dropping_them(settings):
    settings.paths.logs.mkdir(parents=True, exist_ok=True)
    (settings.paths.logs / "run_trading_paper.jsonl").write_text("not json\n", encoding="utf-8")
    out = dd.tail_log(settings, "run_trading_paper")
    assert out == [{"raw": "not json"}]


def test_pipeline_events_filters_to_entries_newer_than_since(settings):
    settings.paths.logs.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"ts": f"2026-01-01T10:0{i}:00", "level": "INFO", "logger": "x", "msg": f"line{i}",
                        "data": {}}) for i in range(5)]
    (settings.paths.logs / "run_trading_paper.jsonl").write_text("\n".join(lines), encoding="utf-8")
    out = dd.pipeline_events(settings, "run_trading_paper", since="2026-01-01T10:02:00")
    assert [e["msg"] for e in out] == ["line3", "line4"]
    assert [e["msg"] for e in dd.pipeline_events(settings, "run_trading_paper")] == [f"line{i}" for i in range(5)]


def test_market_status_returns_a_known_state_and_is_open_flag(settings):
    status = dd.market_status(settings)
    assert status["state"] in {"CLOSED", "PRE_OPEN", "OPEN", "SQUARE_OFF", "POST_CLOSE", "EOD_FROZEN"}
    assert status["is_open"] == (status["state"] in {"OPEN", "SQUARE_OFF"})
    assert "ts" in status


def test_db_trade_rows_returns_closed_trades_for_the_mode_newest_first(conn):
    _insert_trade(conn, "PAPER", "orb", 100, 10, 90, "2026-01-01T10:00:00")
    _insert_trade(conn, "PAPER", "orb", 50, 5, 45, "2026-01-03T10:00:00", symbol="TCS")
    _insert_trade(conn, "LIVE", "orb", -20, 2, -22, "2026-01-02T10:00:00")

    rows = dd.db_trade_rows(conn, "paper")
    assert [r["symbol"] for r in rows] == ["TCS", "RELIANCE"]
    assert rows[0]["pnl_net"] == 45
    assert dd.db_trade_rows(conn, "live")[0]["symbol"] == "RELIANCE"


def test_db_trade_rows_filters_by_symbol_when_given(conn):
    _insert_trade(conn, "PAPER", "orb", 100, 10, 90, "2026-01-01T10:00:00", symbol="RELIANCE")
    _insert_trade(conn, "PAPER", "orb", 50, 5, 45, "2026-01-02T10:00:00", symbol="TCS")
    rows = dd.db_trade_rows(conn, "paper", symbol="TCS")
    assert len(rows) == 1 and rows[0]["symbol"] == "TCS"


def test_symbol_candles_merges_historical_clean_data_with_more_recent_live_rows(settings, conn):
    clean_dir = settings.paths.clean / "5m"
    clean_dir.mkdir(parents=True)
    pd.DataFrame({"ts": ["2026-01-01T09:15:00", "2026-01-01T09:20:00"], "open": [100.0, 101.0],
                 "high": [101.0, 102.0], "low": [99.5, 100.5], "close": [100.5, 101.5],
                 "volume": [1000, 1100]}).to_parquet(clean_dir / "RELIANCE.parquet")
    conn.execute("""insert into candles (symbol, timeframe, ts_start, ts_end, open, high, low, close, volume,
                                        tick_count, source)
                   values ('RELIANCE', '5m', '2026-01-01T09:25:00', '2026-01-01T09:30:00', 101.5, 103, 101, 102.5,
                           1200, 50, 'live')""")
    conn.commit()
    out = dd.symbol_candles(settings, conn, "RELIANCE", "5m", limit=10)
    assert list(out["ts"]) == ["2026-01-01T09:15:00", "2026-01-01T09:20:00", "2026-01-01T09:25:00"]
    assert out.iloc[-1]["close"] == 102.5
    assert out["volume"].dtype.kind in "iu"


def test_symbol_candles_empty_when_no_historical_or_live_data(settings, conn):
    out = dd.symbol_candles(settings, conn, "NOPE", "5m")
    assert out.empty
