"""The per-system terminal windows of all3systems.exe: they only VIEW a log, never own a system."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import both_systems as bs  # noqa: E402


def test_view_line_formats_and_drops_noise():
    row = {"ts": "2026-11-27T09:30:01.5+05:30", "level": "INFO", "msg": "position opened", "data": {"symbol": "AZAD", "qty": 12}}
    assert bs._view_line(json.dumps(row)) == "09:30:01 INFO position opened  symbol=AZAD, qty=12"
    assert bs._view_line(json.dumps({"ts": "x", "level": "INFO", "msg": "warm-up history loaded", "data": {}})) is None
    assert bs._view_line("plain text line") == "plain text line"


def test_every_system_has_a_log_folder_and_a_terminal(monkeypatch, tmp_path):
    assert set(bs.LOG_DIR) == set(bs.SYSTEMS)
    monkeypatch.setattr(bs, "HERE", tmp_path)
    (tmp_path / "viewer_sys3_exit4tf.pid").write_text(str(os.getpid()))          # this one is "already open"
    opened = []
    monkeypatch.setattr(bs.subprocess, "Popen", lambda cmd, **kw: opened.append(cmd[-1]))
    monkeypatch.setattr(bs.time, "sleep", lambda s: None)
    bs.open_terminals()
    assert sorted(opened) == ["macd_baseline", "sys5_mfi_bounce"]               # an open window is not opened twice
