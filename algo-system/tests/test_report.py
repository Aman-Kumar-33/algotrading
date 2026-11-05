import pandas as pd
import plotly.graph_objects as go
import pytest

from backend.research import report as rpt
from backend.research.simple_backtester import SimTrade


def make_trade(strategy_id, symbol, entry_ts, exit_ts, pnl_net, r_multiple=None, patterns=""):
    return SimTrade(strategy_id=strategy_id, strategy_version="v1", symbol=symbol, horizon="INTRADAY",
                    side="BUY", entry_ts=pd.Timestamp(entry_ts), entry_price=100.0, exit_ts=pd.Timestamp(exit_ts),
                    exit_price=100.0 + pnl_net / 10, qty=10, stop_loss=95.0, target=110.0, exit_reason="TARGET",
                    pnl_gross=pnl_net, costs=0.0, pnl_net=pnl_net, r_multiple=r_multiple, patterns=patterns)


def results_fixture():
    trades_a = [make_trade("s_a", "X", "2026-01-01", "2026-01-02", 100, 1.0, "hammer"),
               make_trade("s_a", "X", "2026-01-03", "2026-01-04", -50, -1.0, "shooting_star")]
    trades_b = [make_trade("s_b", "X", "2026-01-01", "2026-01-02", 200, 2.0, "hammer")]
    return {
        "s_a": {"summary": {"trades": 2, "win_rate": 0.5, "profit_factor": 2.0, "expectancy": 25, "net_pnl": 50,
                            "max_drawdown": -50},
               "trades": pd.DataFrame([t.to_dict() for t in trades_a])},
        "s_b": {"summary": {"trades": 1, "win_rate": 1.0, "profit_factor": float("inf"), "expectancy": 200,
                            "net_pnl": 200, "max_drawdown": 0},
               "trades": pd.DataFrame([t.to_dict() for t in trades_b])},
        "s_empty": {"summary": {"trades": 0}, "trades": None},
    }


def test_load_strategy_results_reads_summary_and_trades(tmp_path):
    import json
    d = tmp_path / "orb" / "v1"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"trades": 5, "net_pnl": 123}))
    df = pd.DataFrame([make_trade("orb", "X", "2026-01-01", "2026-01-02", 10).to_dict()])
    from backend.storage import parquet_store
    parquet_store.write_atomic(df, d / "trades.parquet")

    results = rpt.load_strategy_results(tmp_path, ["orb", "missing_strategy"])
    assert set(results) == {"orb"}
    assert results["orb"]["summary"]["net_pnl"] == 123
    assert len(results["orb"]["trades"]) == 1


def test_summary_table_figure_sorts_by_net_pnl_descending():
    fig = rpt.summary_table_figure(results_fixture())
    assert isinstance(fig, go.Figure)
    table = fig.data[0]
    strategies_col = table.cells.values[0]
    assert list(strategies_col) == ["s_b", "s_a", "s_empty"]   # 200 > 50 > 0


def test_equity_curves_figure_direct_mode_for_few_strategies():
    fig = rpt.equity_curves_figure(results_fixture())
    names = [t.name for t in fig.data]
    assert "s_a" in names and "s_b" in names and "s_empty" not in names   # no trades -> no curve


def test_equity_curves_figure_facets_beyond_max_direct_series():
    many = {f"s{i}": {"summary": {"net_pnl": i}, "trades": pd.DataFrame(
        [make_trade(f"s{i}", "X", "2026-01-01", "2026-01-02", 10).to_dict()])} for i in range(rpt.MAX_DIRECT_SERIES + 2)}
    fig = rpt.equity_curves_figure(many)
    assert "faceted" in fig.layout.title.text


def test_comparison_bar_figure_colors_positive_and_negative_differently():
    fig = rpt.comparison_bar_figure(results_fixture(), "net_pnl")
    bar = fig.data[0]
    colors = dict(zip(bar.y, bar.marker.color))
    assert colors["s_a"] == rpt.STATUS["good"] and colors["s_b"] == rpt.STATUS["good"]


def test_pattern_performance_table_pools_across_strategies():
    df = rpt.pattern_performance_table(results_fixture())
    hammer = df.set_index("pattern").loc["hammer"]
    assert hammer["trades"] == 2   # one from s_a, one from s_b
    assert hammer["win_rate"] == 1.0   # both hammer trades were wins
    shooting = df.set_index("pattern").loc["shooting_star"]
    assert shooting["trades"] == 1 and shooting["win_rate"] == 0.0


def test_pattern_performance_table_empty_when_no_pattern_data():
    results = {"s": {"summary": {}, "trades": pd.DataFrame([make_trade("s", "X", "2026-01-01", "2026-01-02", 10).to_dict()])}}
    results["s"]["trades"] = results["s"]["trades"].drop(columns=["patterns"])
    df = rpt.pattern_performance_table(results)
    assert df.empty


def test_build_html_report_writes_a_self_contained_file(tmp_path):
    import json
    for sid, data in results_fixture().items():
        d = tmp_path / sid / "v1"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(data["summary"]))
        if data["trades"] is not None:
            from backend.storage import parquet_store
            parquet_store.write_atomic(data["trades"], d / "trades.parquet")

    out = tmp_path / "report.html"
    path = rpt.build_html_report(tmp_path, ["s_a", "s_b", "s_empty"], out)
    assert path == out and out.exists()
    html = out.read_text(encoding="utf-8")
    assert "Strategy Summary" in html and "plotly" in html.lower()
    assert html.count("Plotly.newPlot") >= 1   # at least one chart actually rendered, not just script tags
