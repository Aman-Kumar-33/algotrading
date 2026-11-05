"""Tests the real process lifecycle (spawn, detect running, stop cleanly, detect stopped) against a
harmless stand-in script - not the real scripts/run_trading.py, which needs Angel One credentials."""
import sys
import time

import pytest

from backend.core.config import Settings
from backend.execution import process_control as pc


@pytest.fixture
def settings(tmp_path):
    (tmp_path / "scripts").mkdir()
    s = Settings({"paths": {"backtest_data": str(tmp_path / "backtest_data"), "live_data": str(tmp_path / "data"),
                           "logs": str(tmp_path / "logs")}}, root=tmp_path)
    return s


def _wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_status_before_anything_started_is_not_running(settings):
    assert pc.status(settings, "paper") == {"running": False}


def test_maybe_auto_start_paper_does_nothing_when_market_is_closed(settings, monkeypatch):
    import backend.analytics.dashboard_data as dd
    monkeypatch.setattr(dd, "market_status", lambda s: {"is_open": False, "ts": "2026-10-14T08:00:00+05:30"})
    pc.maybe_auto_start_paper(settings)
    assert pc.status(settings, "paper") == {"running": False}


def test_maybe_auto_start_paper_starts_once_when_market_opens(settings, monkeypatch):
    import backend.analytics.dashboard_data as dd
    monkeypatch.setattr(dd, "market_status", lambda s: {"is_open": True, "ts": "2026-10-14T09:15:00+05:30"})
    (settings.paths.root / "scripts" / "run_trading.py").write_text("import time\ntime.sleep(5)\n", encoding="utf-8")

    pc.maybe_auto_start_paper(settings)
    assert pc.status(settings, "paper")["running"] is True

    pc.stop(settings, "paper")
    pc.maybe_auto_start_paper(settings)   # same day again - marker already written, must not restart it
    assert pc.status(settings, "paper")["running"] is False


def test_python_for_scripts_is_sys_executable_when_not_frozen(settings):
    assert pc._python_for_scripts(settings) == sys.executable


def test_python_for_scripts_prefers_the_project_venv_when_frozen(settings, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    venv_py = settings.paths.root / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")
    assert pc._python_for_scripts(settings) == str(venv_py)


def test_launch_runs_a_real_process_and_status_reflects_it(settings):
    info = pc._launch(settings, "paper", [sys.executable, "-c", "import time; time.sleep(5)"])
    assert info["running"] is True and info["pid"] > 0
    assert pc.status(settings, "paper")["running"] is True
    pc.stop(settings, "paper")


def test_launch_is_a_noop_if_already_running(settings):
    first = pc._launch(settings, "paper", [sys.executable, "-c", "import time; time.sleep(5)"])
    second = pc._launch(settings, "paper", [sys.executable, "-c", "import time; time.sleep(5)"])
    assert first["pid"] == second["pid"]   # didn't spawn a second process
    pc.stop(settings, "paper")


def test_stop_terminates_the_process_and_persists_not_running(settings):
    pc._launch(settings, "paper", [sys.executable, "-c", "import time; time.sleep(30)"])
    result = pc.stop(settings, "paper")
    assert result["running"] is False
    assert _wait_until(lambda: not pc._is_running(result["pid"]))
    assert pc.status(settings, "paper")["running"] is False


def test_stop_when_nothing_is_running_is_a_noop(settings):
    assert pc.stop(settings, "paper") == {"running": False}


def test_paper_and_live_are_tracked_independently(settings):
    paper = pc._launch(settings, "paper", [sys.executable, "-c", "import time; time.sleep(5)"])
    live = pc._launch(settings, "live", [sys.executable, "-c", "import time; time.sleep(5)"])
    assert paper["pid"] != live["pid"]
    assert pc.status(settings, "paper")["running"] and pc.status(settings, "live")["running"]
    pc.stop(settings, "paper")
    assert not pc.status(settings, "paper")["running"]
    assert pc.status(settings, "live")["running"]   # stopping one doesn't affect the other
    pc.stop(settings, "live")


def test_a_stale_pid_file_from_a_process_that_already_exited_reports_not_running(settings, tmp_path):
    info = pc._launch(settings, "paper", [sys.executable, "-c", "pass"])   # exits almost immediately
    assert _wait_until(lambda: not pc._is_running(info["pid"]))
    assert pc.status(settings, "paper")["running"] is False


def test_start_builds_the_real_run_trading_command(settings, tmp_path):
    (tmp_path / "scripts" / "run_trading.py").write_text(
        "import time\ntime.sleep(5)\n", encoding="utf-8")
    info = pc.start(settings, "paper")
    assert info["running"] is True
    pc.stop(settings, "paper")


def test_live_mode_passes_the_required_confirmation_flag(settings, tmp_path):
    marker = tmp_path / "argv.json"
    (tmp_path / "scripts" / "run_trading.py").write_text(
        f"import sys, json, time\n"
        f"json.dump(sys.argv, open(r'{marker}', 'w'))\n"
        f"time.sleep(5)\n", encoding="utf-8")
    pc.start(settings, "live")
    assert _wait_until(marker.exists)
    import json
    argv = json.loads(marker.read_text())
    assert "--i-accept-real-money" in argv
    pc.stop(settings, "live")
