"""Start/stop scripts/run_trading.py as a subprocess for the dashboard's Paper/Live pages. Tracked via
data/state/trading_process_<mode>.json so a dashboard restart or browser refresh still shows the real
state - the source of truth is the OS process (checked by PID), not anything held in server memory.

Stopping asks nicely first (SIGINT on POSIX, CTRL_BREAK_EVENT on Windows - run_trading.py already catches
KeyboardInterrupt and saves state before exiting), and falls back to a hard kill if the process ignores
that within `grace_seconds`.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from backend.core.config import Settings

_launch_lock = threading.Lock()   # the dashboard server is threaded - two near-simultaneous start
                                   # requests could both see "not running" before either writes state


def _state_path(settings: Settings, mode: str) -> Path:
    return settings.paths.live_data / "state" / f"trading_process_{mode}.json"


def _is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def status(settings: Settings, mode: str) -> dict:
    path = _state_path(settings, mode)
    if not path.exists():
        return {"running": False}
    info = json.loads(path.read_text(encoding="utf-8"))
    info["running"] = _is_running(info.get("pid", -1))
    return info


def _launch(settings: Settings, mode: str, args: list[str]) -> dict:
    """The actual subprocess launch, with `args` fully formed by the caller - split out so tests can
    launch a harmless stand-in script instead of the real trading process."""
    with _launch_lock:
        current = status(settings, mode)
        if current.get("running"):
            return current
        kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {}
        proc = subprocess.Popen(args, cwd=str(settings.paths.root), **kwargs)
        info = {"running": True, "pid": proc.pid, "mode": mode, "started_at": datetime.now().isoformat()}
        path = _state_path(settings, mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info), encoding="utf-8")
        return info


def _python_for_scripts(settings: Settings) -> str:
    """sys.executable IS Dashboard.exe when frozen (PyInstaller) - scripts/run_trading.py isn't bundled
    into it, so launching `[sys.executable, "run_trading.py", ...]` just re-runs the dashboard exe with
    nonsense args, which exits immediately (the "starts, errors, stops" bug). Use the project's own venv
    interpreter instead, next to the exe - it already has every dependency run_trading.py needs."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    venv_py = settings.paths.root / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if venv_py.exists():
        return str(venv_py)
    import shutil
    return shutil.which("python") or shutil.which("python3") or sys.executable


def start(settings: Settings, mode: str, symbols: str | None = None) -> dict:
    args = [_python_for_scripts(settings), str(settings.paths.root / "scripts" / "run_trading.py"), "--mode", mode]
    if mode == "live":
        args.append("--i-accept-real-money")
    if symbols:
        args += ["--symbols", symbols]
    return _launch(settings, mode, args)


def stop(settings: Settings, mode: str, grace_seconds: float = 5.0) -> dict:
    current = status(settings, mode)
    if not current.get("running"):
        return current
    pid = current["pid"]
    try:
        if sys.platform == "win32":
            os.kill(pid, signal.CTRL_BREAK_EVENT)
        else:
            os.kill(pid, signal.SIGINT)
    except OSError:
        pass
    deadline = time.time() + grace_seconds
    while time.time() < deadline and _is_running(pid):
        time.sleep(0.2)
    if _is_running(pid):
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            os.kill(pid, signal.SIGKILL)
    info = {"running": False, "pid": pid, "mode": mode, "stopped_at": datetime.now().isoformat()}
    _state_path(settings, mode).write_text(json.dumps(info), encoding="utf-8")
    return info


def _commands_path(settings: Settings, mode: str) -> Path:
    return settings.paths.live_data / "state" / f"commands_{mode}.json"


def queue_close_position(settings: Settings, mode: str, symbol: str) -> None:
    """Queues a manual force-exit for the next running trading process of this mode to pick up (it polls
    this file once a second in its main loop - the only command channel that exists today; start/stop are
    OS-process level, this is the first in-process command, kept as a plain JSON file rather than new
    infra per this project's no-Docker/no-Redis convention)."""
    path = _commands_path(settings, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    pending.append({"action": "close_position", "symbol": symbol})
    path.write_text(json.dumps(pending), encoding="utf-8")


def pop_commands(settings: Settings, mode: str) -> list[dict]:
    path = _commands_path(settings, mode)
    if not path.exists():
        return []
    pending = json.loads(path.read_text(encoding="utf-8"))
    path.write_text("[]", encoding="utf-8")
    return pending


def _auto_start_marker(settings: Settings) -> Path:
    return settings.paths.live_data / "state" / "auto_start_paper.json"


def maybe_auto_start_paper(settings: Settings) -> None:
    """Called repeatedly (see auto_start_loop) while the dashboard is running: starts PAPER trading once
    per trading day, as soon as the market opens - so it no longer depends on someone remembering to
    click Start by 9:15. Deliberately PAPER only - LIVE keeps requiring its explicit confirmation phrase
    and capital check, never auto-started, real money is never this automatic."""
    from backend.analytics.dashboard_data import market_status   # local import - avoids a server->analytics
                                                                 # import cycle at module load time
    try:
        ms = market_status(settings)
    except Exception:  # noqa: BLE001 - a transient data/calendar hiccup must not kill the polling loop
        return
    if not ms.get("is_open"):
        return
    today = ms["ts"][:10]
    marker = _auto_start_marker(settings)
    if marker.exists():
        try:
            if json.loads(marker.read_text(encoding="utf-8")).get("date") == today:
                return   # already handled today - don't fight a deliberate manual stop
        except (json.JSONDecodeError, OSError):
            pass
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"date": today}), encoding="utf-8")
    if not status(settings, "paper").get("running"):
        start(settings, "paper")


def auto_start_loop(settings: Settings, stop_event, poll_seconds: float = 60.0) -> None:
    """Run in a daemon thread for the dashboard process's whole lifetime (see scripts/dashboard.py)."""
    while not stop_event.is_set():
        try:
            maybe_auto_start_paper(settings)
        except Exception:  # noqa: BLE001 - this loop must never take the dashboard down
            pass
        stop_event.wait(poll_seconds)
