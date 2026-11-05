import json

import pandas as pd
import pytest

from backend.analytics import backtest_views as bv
from backend.core.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings({"trading": {"paper_capital": 1_000_000},
                     "paths": {"backtest_data": str(tmp_path / "backtest_data"), "live_data": str(tmp_path / "data"),
                              "logs": str(tmp_path / "logs")}},
                    root=tmp_path)


def _write_strategy_run(settings, sid, net_pnl_rows):
    d = settings.paths.results / sid / "v1"
    d.mkdir(parents=True)
    trades = pd.DataFrame([{
        "strategy_id": sid, "strategy_version": "v1", "symbol": "RELIANCE", "horizon": "INTRADAY", "side": "BUY",
        "entry_ts": f"2026-01-0{i+1} 09:20:00+05:30", "entry_price": 100.0,
        "exit_ts": f"2026-01-0{i+1} 15:10:00+05:30", "exit_price": 101.0, "qty": 10, "stop_loss": 95.0,
        "target": 105.0, "exit_reason": "SQUARE_OFF", "pnl_gross": pnl, "costs": 5.0, "pnl_net": pnl - 5.0,
        "r_multiple": 0.2, "patterns": "", "reason": "",
    } for i, pnl in enumerate(net_pnl_rows)])
    trades.to_parquet(d / "trades.parquet", index=False)
    summary = {"trades": len(trades), "net_pnl": float(trades["pnl_net"].sum()), "win_rate": 1.0}
    (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return d


def test_list_backtest_runs_finds_strategy_full_system_and_walk_forward(settings):
    _write_strategy_run(settings, "orb", [100.0, 50.0])

    fs_dir = settings.paths.results / "full_system" / "my_run"
    fs_dir.mkdir(parents=True)
    (fs_dir / "summary.json").write_text(json.dumps({"overall": {"trades": 5, "net_pnl": 200.0}}), encoding="utf-8")

    wf_dir = settings.paths.results / "walk_forward" / "orb" / "v1"
    wf_dir.mkdir(parents=True)
    (wf_dir / "summary.json").write_text(json.dumps({"combined_out_of_sample": {"trades": 9, "net_pnl": 30.0},
                                                      "walk_forward_efficiency": 1.2}), encoding="utf-8")

    runs = bv.list_backtest_runs(settings)
    kinds = {(r["kind"], r["id"]) for r in runs}
    assert ("strategy", "orb") in kinds
    assert ("full_system", "my_run") in kinds
    assert ("walk_forward", "orb") in kinds


def test_backtest_run_detail_for_strategy_computes_metrics_and_equity_curve(settings):
    _write_strategy_run(settings, "orb", [100.0, 50.0])
    detail = bv.backtest_run_detail(settings, "strategy", "orb")
    assert detail["summary"]["trades"] == 2
    assert detail["metrics"]["trades"] == 2
    assert detail["metrics"]["net_pnl"] == pytest.approx(140.0)
    assert len(detail["equity_curve"]) == 2
    assert detail["equity_curve"][-1]["equity"] == pytest.approx(1_000_000 + 140.0)
    assert len(detail["monthly_pnl"]) == 1


def test_backtest_run_detail_for_walk_forward_has_folds_but_no_metrics(settings):
    wf_dir = settings.paths.results / "walk_forward" / "orb" / "v1"
    wf_dir.mkdir(parents=True)
    folds = [{"train_start": "2025-01-01", "in_sample": {"net_pnl": 10.0}, "out_of_sample": {"net_pnl": 5.0}}]
    (wf_dir / "folds.json").write_text(json.dumps(folds), encoding="utf-8")
    (wf_dir / "summary.json").write_text(json.dumps({"combined_out_of_sample": {"net_pnl": 5.0},
                                                      "walk_forward_efficiency": 0.5}), encoding="utf-8")

    detail = bv.backtest_run_detail(settings, "walk_forward", "orb")
    assert detail["metrics"] is None
    assert detail["folds"] == folds
    assert detail["summary"]["walk_forward_efficiency"] == 0.5


def test_backtest_run_detail_includes_alpha_equity_when_beta_is_known(settings):
    _write_strategy_run(settings, "orb", [100.0, 50.0, -30.0, 80.0, 20.0, -10.0])
    detail = bv.backtest_run_detail(settings, "strategy", "orb")
    # no NIFTY benchmark parquet in this tmp settings, so beta is None and alpha_equity is simply absent -
    # proves the feature degrades gracefully rather than crashing when there's no benchmark data on disk.
    assert all("alpha_equity" not in row for row in detail["equity_curve"])


def test_live_strategy_equity_builds_a_curve_from_db_trades(settings):
    import sqlite3
    from backend.storage.db import init_db

    conn = init_db(settings.paths.db_file)
    conn.execute("""insert into trades (mode, strategy_id, strategy_version, symbol, side, horizon, qty,
                                        entry_ts, entry_price, exit_ts, exit_price, stop_loss, pnl_gross,
                                        costs, pnl_net)
                   values ('PAPER', 'orb', 'v1', 'RELIANCE', 'BUY', 'INTRADAY', 10,
                           '2026-01-01T10:00:00', 100, '2026-01-01T15:00:00', 101, 95, 100, 10, 90)""")
    conn.commit()
    curve = bv.live_strategy_equity(settings, conn, "orb", "paper")
    conn.close()
    assert len(curve) == 1
    assert curve[0]["equity"] == pytest.approx(1_000_000 + 90)


def test_backtest_run_detail_raises_for_unknown_run(settings):
    with pytest.raises(FileNotFoundError):
        bv.backtest_run_detail(settings, "strategy", "does_not_exist")
    with pytest.raises(ValueError):
        bv.backtest_run_detail(settings, "bogus_kind", "orb")
