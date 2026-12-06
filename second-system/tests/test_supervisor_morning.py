"""both_systems.exe's 09:10 morning start: feed hubs first, then every system's trading process, one at a time."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "both_systems.py"


@pytest.fixture()
def bs(monkeypatch, tmp_path):
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("both_systems_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "LOG", tmp_path / "supervisor.log")
    return mod


def _world(monkeypatch, bs, *, state="PRE_OPEN", ts="2026-11-24T09:11:00+05:30", status=None, hubs_up=()):
    from backend.analytics import dashboard_data
    from backend.brokers import feed_hub
    monkeypatch.setattr(dashboard_data, "market_status", lambda _s: {"state": state, "ts": ts, "is_open": False})
    ensured = []
    monkeypatch.setattr(feed_hub, "ensure_hub_running", lambda s, g, wait_seconds=0: ensured.append(g) or True)
    monkeypatch.setattr(feed_hub, "port_open", lambda port, host="127.0.0.1": port in hubs_up)
    monkeypatch.setattr(bs, "port_open", lambda port: True)
    calls = []

    def http(port, path, body=None, timeout=0):
        if path == "/api/status":
            return {"paper": (status or {}).get(port, {"running": False})}
        calls.append((port, path))
        return {}
    monkeypatch.setattr(bs, "_http_json", http)
    return ensured, calls


def test_at_0911_the_three_hubs_then_every_system_are_started(monkeypatch, bs):
    ensured, calls = _world(monkeypatch, bs)
    did = bs._morning_start_once({}, pause=0)
    assert ensured == ["baseline", "mtf", "mflow"]                                   # 3 feeds, each its own port
    assert [c for c in calls] == [(info["port"], "/api/paper/start") for info in bs.SYSTEMS.values()]
    assert did[:3] == ["hub:baseline", "hub:mtf", "hub:mflow"] and len(did) == 3 + 3


def test_nothing_before_0910_or_after_the_close(monkeypatch, bs):
    for ts, state in (("2026-11-24T09:05:00+05:30", "PRE_OPEN"), ("2026-11-24T15:40:00+05:30", "POST_CLOSE"), ("2026-11-24T10:00:00+05:30", "CLOSED")):
        ensured, calls = _world(monkeypatch, bs, state=state, ts=ts)
        assert bs._morning_start_once({}, pause=0) == [] and not ensured and not calls


def test_running_hubs_and_running_or_hand_stopped_systems_are_left_alone(monkeypatch, bs):
    ports = {k: i["port"] for k, i in bs.SYSTEMS.items()}
    status = {ports["macd_baseline"]: {"running": True}, ports["sys3_exit4tf"]: {"running": False, "stopped_at": "2026-11-24T09:30:00"}}
    ensured, calls = _world(monkeypatch, bs, status=status, hubs_up=(8781, 8782, 8783))
    did = bs._morning_start_once({}, pause=0)
    assert not ensured
    assert did == [f"start:{k}" for k in bs.SYSTEMS if k not in ("macd_baseline", "sys3_exit4tf")]


def test_a_system_that_keeps_dying_is_not_restarted_every_pass(monkeypatch, bs):
    _world(monkeypatch, bs, hubs_up=(8781, 8782, 8783))
    last = {}
    assert len(bs._morning_start_once(last, pause=0)) == 3
    assert bs._morning_start_once(last, pause=0) == []                               # the next pass, 30 s later: too soon


def test_autostart_file_is_written_and_removed(monkeypatch, bs, tmp_path, capsys):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "win32")
    (tmp_path / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup").mkdir(parents=True)
    assert bs.install_autostart() == 0
    f = bs._startup_file()
    text = f.read_text(encoding="utf-8")
    # the autostart opens a terminal and a browser tab per system (build 11), so it must NOT pass --no-browser; it starts minimised
    assert f.exists() and "--no-browser" not in text and 'start "" /min' in text
    assert bs.remove_autostart() == 0 and not f.exists()


def test_a_second_launch_keeps_its_window_open_while_the_real_supervisor_lives(monkeypatch, bs, capsys):
    """Double-clicking the exe while a supervisor is already running used to open the tabs and close the window at once (it looked
    like the program had died). Now the window stays until that supervisor is gone."""
    answers = iter([True, True, True, False])
    monkeypatch.setattr(bs, "another_running", lambda: next(answers))
    monkeypatch.setattr(bs, "supervisor_pid", lambda: 4242)
    opened, sleeps = [], []
    monkeypatch.setattr(bs, "open_tabs", lambda: opened.append("tabs"))
    monkeypatch.setattr(bs.time, "sleep", lambda s: sleeps.append(s))
    assert bs.supervise(open_browser=True) == 0
    assert opened == ["tabs"] and len(sleeps) == 2                                   # it waited, polling, until the supervisor went
    out = capsys.readouterr().out
    assert "stays open" in out and "4242" in out


def test_a_trade_log_open_in_excel_does_not_stop_tomorrows_history_refresh(monkeypatch, bs, tmp_path, capsys):
    """The Excel export raised Permission denied (the file was open) and, being first in the same try, kept the history refresh from
    running at all - tomorrow's start would have had to fetch it. They are independent now."""
    import types
    ran = []
    export = types.ModuleType("export_trade_log_excel")
    export.main = lambda: (_ for _ in ()).throw(PermissionError(13, "Permission denied"))
    prep = types.ModuleType("prepare_next_day")
    prep.main = lambda: ran.append("history")
    monkeypatch.setitem(sys.modules, "export_trade_log_excel", export)
    monkeypatch.setitem(sys.modules, "prepare_next_day", prep)
    monkeypatch.setattr(bs, "NEXT_DAY_PREP_MARKER", tmp_path / "next_day_prep.done")
    assert bs._end_of_day_once("2026-11-23") is True
    assert ran == ["history"] and (tmp_path / "next_day_prep.done").read_text(encoding="utf-8") == "2026-11-23"
    assert "Excel trade log was not written" in capsys.readouterr().out
    # a failing history refresh is the one thing that leaves the day "not done", so it is retried
    prep.main = lambda: (_ for _ in ()).throw(RuntimeError("angel down"))
    (tmp_path / "next_day_prep.done").unlink()
    assert bs._end_of_day_once("2026-11-23") is False and not (tmp_path / "next_day_prep.done").exists()


def test_the_excel_export_falls_back_to_a_dated_file_when_the_workbook_is_open(monkeypatch, tmp_path):
    import logging
    import pathlib
    sys.path.insert(0, str(SCRIPT.parent))
    import export_trade_log_excel as ex
    from backend.core.config import Settings
    settings = Settings({"paths": {"live_data": "data", "logs": "logs", "backtest_data": "bt"}}, root=tmp_path)
    monkeypatch.setattr(ex, "init", lambda name: (settings, logging.getLogger("t")))
    monkeypatch.setattr(ex, "SYSTEMS", [("MACD Baseline", "settings.yaml")])
    real_replace = pathlib.Path.replace

    def locked(self, target):
        if pathlib.Path(target).name == "trade_log.xlsx":
            raise PermissionError(13, "Permission denied")
        return real_replace(self, target)
    monkeypatch.setattr(pathlib.Path, "replace", locked)
    assert ex.main() == 0
    names = sorted(p.name for p in (tmp_path / "logs_excel").iterdir())
    assert len(names) == 1 and names[0].startswith("trade_log_") and names[0].endswith(".xlsx")      # kept, not lost
    monkeypatch.setattr(pathlib.Path, "replace", real_replace)
    assert ex.main() == 0 and (tmp_path / "logs_excel" / "trade_log.xlsx").exists()                  # the normal case


def test_prepare_next_day_finds_the_project_folder_the_way_the_packaged_exe_does():
    """The supervisor runs prepare_next_day inside all3systems.exe, where __file__ points into the exe's own folder: a root taken from
    __file__ made it refresh the first system, then fail to find config/settings_sys3_exit4tf.yaml, every five minutes all night."""
    sys.path.insert(0, str(SCRIPT.parent))
    import prepare_next_day
    from backend.core.config import ROOT
    assert prepare_next_day.ROOT == ROOT
    assert all((ROOT / "config" / name).exists() for name in prepare_next_day.SETTINGS_FILES)
