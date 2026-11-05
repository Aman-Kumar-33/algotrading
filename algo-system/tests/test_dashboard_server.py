"""End-to-end tests against a real running dashboard server instance (random free port, background
thread) - not just the handler functions in isolation, so routing/serialization are proven for real."""
import json
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from backend.api.dashboard_server import LIVE_CONFIRM_PHRASE, make_server
from backend.core.config import Settings
from backend.execution import process_control as pc
from backend.storage.db import init_db


@pytest.fixture
def settings(tmp_path):
    (tmp_path / "scripts").mkdir()
    return Settings({"trading": {"capital": 0, "paper_capital": 1_000_000, "intraday_capital_pct": 0.8,
                                "long_term_capital_pct": 0.2},
                     "paths": {"backtest_data": str(tmp_path / "backtest_data"), "live_data": str(tmp_path / "data"),
                              "logs": str(tmp_path / "logs")}},
                    root=tmp_path)


@pytest.fixture
def server(settings, tmp_path):
    settings.paths.ensure()
    init_db(settings.paths.db_file).close()
    srv = make_server(settings, port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, port, settings
    srv.shutdown()
    srv.server_close()


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return r.status, json.loads(r.read())


def _post(port, path, body=None):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_index_serves_the_real_frontend_html(server):
    _, port, _ = server
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
        body = r.read().decode()
    assert r.status == 200 and "<html" in body.lower()


def test_unknown_static_path_falls_back_to_the_spa_shell(server):
    # no client-side router yet, but an unknown path (e.g. a refresh on a future deep link) should still
    # get the app shell, not a 404 - only unknown /api/ paths are real 404s.
    _, port, _ = server
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=5) as r:
        body = r.read().decode()
    assert r.status == 200 and "<html" in body.lower()


def test_unknown_api_path_is_404(server):
    _, port, _ = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/nope", timeout=5)
    assert exc.value.code == 404


def test_overview_endpoint_returns_paper_and_live_sections(server):
    _, port, _ = server
    status, body = _get(port, "/api/overview")
    assert status == 200 and "paper" in body and "live" in body and "capital" in body


def test_strategies_endpoint_lists_every_registered_strategy(server):
    from backend.strategies import ALL_STRATEGIES
    _, port, _ = server
    status, body = _get(port, "/api/strategies")
    assert status == 200 and len(body) == len(ALL_STRATEGIES)
    assert all("backtest" in r and "paper" in r and "live" in r for r in body)


def test_status_endpoint_reports_not_running_initially(server):
    _, port, _ = server
    status, body = _get(port, "/api/status")
    assert status == 200 and body["paper"]["running"] is False and body["live"]["running"] is False


def test_logs_endpoint_returns_a_list(server):
    _, port, _ = server
    status, body = _get(port, "/api/logs?source=run_trading_paper&lines=50")
    assert status == 200 and body == []


def test_live_start_without_confirmation_phrase_is_rejected(server):
    _, port, _ = server
    status, body = _post(port, "/api/live/start", {})
    assert status == 400 and "error" in body


def test_live_start_with_confirmation_but_zero_capital_is_rejected(server):
    _, port, _ = server
    status, body = _post(port, "/api/live/start", {"confirm": LIVE_CONFIRM_PHRASE})
    assert status == 400 and "capital" in body["error"]


def test_paper_start_and_stop_via_http(server, tmp_path):
    _, port, settings = server
    (settings.paths.root / "scripts" / "run_trading.py").write_text(
        "import time\ntime.sleep(5)\n", encoding="utf-8")
    status, body = _post(port, "/api/paper/start")
    assert status == 200 and body["running"] is True
    status, body = _get(port, "/api/status")
    assert body["paper"]["running"] is True
    status, body = _post(port, "/api/paper/stop")
    assert status == 200 and body["running"] is False


def test_positions_endpoint_defaults_to_empty_list(server):
    _, port, _ = server
    status, body = _get(port, "/api/positions?mode=paper")
    assert status == 200 and body == []


def test_market_status_endpoint_returns_state_and_is_open(server):
    _, port, _ = server
    status, body = _get(port, "/api/market_status")
    assert status == 200 and "state" in body and "is_open" in body


def test_trades_endpoint_defaults_to_empty_list(server):
    _, port, _ = server
    status, body = _get(port, "/api/trades?mode=paper")
    assert status == 200 and body == []


def test_backtests_endpoint_defaults_to_empty_list_with_no_results_on_disk(server):
    _, port, _ = server
    status, body = _get(port, "/api/backtests")
    assert status == 200 and body == []


def test_backtests_detail_endpoint_404s_for_unknown_run(server):
    _, port, _ = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/backtests/strategy/does_not_exist", timeout=5)
    assert exc.value.code == 404


def test_candles_endpoint_requires_a_symbol(server):
    _, port, _ = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/candles", timeout=5)
    assert exc.value.code == 400


def test_candles_endpoint_returns_empty_shape_when_no_data_exists(server):
    _, port, _ = server
    status, body = _get(port, "/api/candles?symbol=RELIANCE&timeframe=5m")
    assert status == 200 and body == {"candles": [], "patterns": [], "trades": []}


def test_events_endpoint_returns_a_list(server):
    _, port, _ = server
    status, body = _get(port, "/api/events?mode=paper")
    assert status == 200 and body == []
