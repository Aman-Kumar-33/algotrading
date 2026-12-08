"""all3systems.exe - ONE program for all 3 systems: the MACD Baseline 15m system (dashboard on port 8766), Sys3 (native 15m MACD entry,
exit predicted from 1m/3m/5m/10m, port 8769) and Sys5 (MFI bounce, port 8771). Each keeps its own settings, database, logs and
trading process; this program only starts every dashboard, opens them each in their own browser tab and keeps
them running. The dashboards do the rest by themselves every trading day:

    after 15:35   the Excel trade log is exported and the warm-up history of EVERY NIFTY 50 stock is refreshed for every system, ready for the next morning
    09:10         this program starts the 3 Angel feeds (baseline 8781, mtf 8782, mflow 8783 - one per system) and then every system's trading
                  process, one after the other (logged in and listening before the open); orders are allowed from 09:15
                  (a trading process that dies during the day is started again; one you stopped by hand is left alone)
    (delivery)    no square-off: a position is held - also over nights - until the MACD sell (or the predicted exit)

    all3systems.exe                 start every system (if not running yet), open each in its own TERMINAL window (it follows that
                                    system's trading log - only a view, closing it stops nothing) and its own browser tab, keep them alive
    all3systems.exe --no-terminals  the same without the terminal windows
    all3systems.exe --no-browser    the same without any window (no tabs, no terminals)
    all3systems.exe --stop          stop every dashboard (a trading process that is running keeps running)
    all3systems.exe --install-autostart   start this program by itself whenever you log in to Windows (--remove-autostart undoes it)

Running it again while it is already running just opens the tabs again.
Internally it starts itself once per system (`--only macd_baseline` / `--only sys3_exit4tf` / ...), hidden,
so closing this window does not stop them.
"""
import argparse
import datetime as dt
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
if not FROZEN:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.core.config import ROOT as HERE   # the project folder: next to the exe, or the `second-system` folder beside/above it
EXE_NAME = "all3systems.exe"     # the packaged program (build_one/all3systems.spec); only the dashboards carry this image name
SYSTEMS = {
    "macd_baseline": {"name": "MACD Baseline (15m)", "port": 8766},
    "sys3_exit4tf": {"name": "Sys3: early 10m entry, exit 1/3/5/10m", "port": 8769},
    "sys5_mfi_bounce": {"name": "Sys5: MFI bounce", "port": 8771},
}
# key -> the ALGO_SETTINGS_FILE this system's dashboard/trading process runs under; "macd_baseline" is the
# default (get_settings() with no env var set) and is deliberately absent from this map.
SETTINGS_FILE = {
    "sys3_exit4tf": "settings_sys3_exit4tf.yaml", "sys5_mfi_bounce": "settings_sys5_mfi_bounce.yaml",
}


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def child_command(key: str) -> list[str]:
    own = [sys.executable] if FROZEN else [sys.executable, str(Path(__file__).resolve())]
    return own + ["--only", key, "--no-browser"]


def spawn(key: str) -> None:
    env = {k: v for k, v in os.environ.items() if k != "ALGO_SETTINGS_FILE"}
    # a hidden console of its own (CREATE_NO_WINDOW), NOT "no console" (DETACHED_PROCESS): with no console every program the
    # dashboard starts - and it starts the trading process and checks on it all day - would open its own visible window
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else 0
    subprocess.Popen(child_command(key), cwd=str(HERE), env=env, creationflags=flags, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)


def run_one(key: str) -> int:
    """This process IS one system's dashboard (what each `--only` child runs)."""
    if key in SETTINGS_FILE:
        os.environ["ALGO_SETTINGS_FILE"] = SETTINGS_FILE[key]      # before anything reads the settings; the trading process inherits it
    else:
        os.environ.pop("ALGO_SETTINGS_FILE", None)
    sys.argv = [sys.argv[0], "--no-browser"]
    if not FROZEN:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dashboard import main as dashboard_main
    return dashboard_main()


def stop_all() -> int:
    if sys.platform != "win32":
        print("  --stop is for Windows; stop the processes by hand elsewhere")
        return 1
    # only the dashboards are called all3systems.exe: a trading process (python) is left alone and keeps trading
    r = subprocess.run(["taskkill", "/F", "/IM", EXE_NAME, "/FI", f"PID ne {os.getpid()}"], capture_output=True, text=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    print("  " + (r.stdout.strip() or r.stderr.strip() or "nothing to stop"))
    return 0


LOCK = HERE / "both_systems.lock"
NEXT_DAY_PREP_MARKER = HERE / "next_day_prep.done"   # the calendar date (ISO) the end-of-day jobs last ran, so a
                                                       # supervisor restart mid-day doesn't repeat them


def _end_of_day_once(today: str) -> bool:
    """One attempt at the end-of-day jobs for `today`: the Excel trade log, then tomorrow's warm-up history. They are INDEPENDENT -
    the Excel export used to come first in the same try, so a trade log open in Excel (Permission denied) kept the history refresh
    from ever running and tomorrow's start would have had to fetch it. Only the history refresh decides whether the day is done."""
    try:
        print("  end of day: exporting the Excel trade log ...")
        import export_trade_log_excel
        export_trade_log_excel.main()
    except Exception as exc:  # noqa: BLE001 - not important enough to hold anything else up
        print(f"  end of day: the Excel trade log was not written ({exc!r}) - close it in Excel; the history refresh goes on")
    try:
        print("  end of day: refreshing tomorrow's warm-up history (NIFTY50, every system) ...")
        import prepare_next_day
        prepare_next_day.main()
        NEXT_DAY_PREP_MARKER.write_text(today, encoding="utf-8")
        print("  end of day jobs done")
        return True
    except Exception as exc:  # noqa: BLE001 - a failed end-of-day job must not take the supervisor down
        print(f"  end of day: the history refresh failed: {exc!r} - will retry on the next check")
        return False


def _run_end_of_day_jobs_once() -> None:
    """Runs in its own background thread for as long as the supervisor is alive: once per calendar day, after
    15:35 (trades are finalized 5 minutes after the 15:30 close), exports every system's Excel trade log and
    refreshes every system's warm-up history cache for tomorrow's 09:10 auto-start. Plain in-process calls
    (not subprocesses) so this works identically running from source or from the frozen exe - a subprocess
    would have to be another all3systems.exe, which has no way to run an arbitrary script by path."""
    while True:
        now = dt.datetime.now()
        done_for = NEXT_DAY_PREP_MARKER.read_text(encoding="utf-8").strip() if NEXT_DAY_PREP_MARKER.exists() else ""
        today = now.date().isoformat()
        if now.time() >= dt.time(15, 35) and done_for != today:
            _end_of_day_once(today)
        time.sleep(60)


LOG = HERE / "logs" / "supervisor.log"
MORNING_RETRY_SECONDS = 120          # a system whose trading process keeps dying is started again at most this often


def _note(text: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {text}"
    print("  " + line)
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _http_json(port: int, path: str, body: dict | None = None, timeout: float = 20.0):
    import json
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode("utf-8") if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _morning_start_once(last_try: dict[str, float], pause: float = 6.0) -> list[str]:
    """One pass of the morning start (see `_morning_start_loop`). Returns what it did, e.g. ["hub:mtf", "start:sys3_exit4tf"]."""
    from backend.analytics.dashboard_data import market_status
    from backend.brokers.feed_hub import ensure_hub_running, hub_port, port_open as hub_port_open
    from backend.core.config import get_settings
    from backend.execution import process_control as pc
    did: list[str] = []
    settings = get_settings()
    ms = market_status(settings)
    cfg = settings.section("trading")
    clock = dt.datetime.fromisoformat(ms["ts"]).time()
    start_at = pc._hhmm(cfg.get("auto_start_time", "09:10"))
    close = pc._hhmm(settings.section("market").get("close", "15:30"))
    if not (ms.get("state") in ("PRE_OPEN", "OPEN", "SQUARE_OFF") and start_at <= clock < close):
        return did
    for group in (settings.section("feed").get("hubs") or {}):
        if not hub_port_open(hub_port(settings, group)):
            _note(f"starting the '{group}' feed hub (port {hub_port(settings, group)})")
            ensure_hub_running(settings, group, wait_seconds=20)
            did.append(f"hub:{group}")
    for key, info in SYSTEMS.items():
        if not port_open(info["port"]):
            continue                              # its dashboard is not up (the main loop restarts it)
        try:
            status = _http_json(info["port"], "/api/status")["paper"]
        except Exception as exc:  # noqa: BLE001 - try again next round
            _note(f"{info['name']}: status not readable ({exc!r})")
            continue
        if status.get("running") or "stopped_at" in status:
            continue
        if time.monotonic() - last_try.get(key, -1e9) < MORNING_RETRY_SECONDS:
            continue
        last_try[key] = time.monotonic()
        try:
            _http_json(info["port"], "/api/paper/start", {"auto": True})      # connect + load history; orders wait for the user's Start (trading.manual_start)
            _note(f"started the trading process of {info['name']}")
            did.append(f"start:{key}")
        except Exception as exc:  # noqa: BLE001
            _note(f"{info['name']}: could not start trading ({exc!r})")
        time.sleep(pause)                         # one login at a time
    return did


def _morning_start_loop() -> None:
    """From `trading.auto_start_time` (09:10) on every trading day until the close: keep the 3 shared Angel feeds and every
    system's PAPER trading process up. The hubs come first (each holds ONE Angel websocket - Angel allows only 3), then the three
    trading processes are started one after the other, a few seconds apart, so their Angel logins do not arrive at once; each
    is logged in and subscribed well before the 09:15 open. A process that is already running is left alone, one that was
    stopped by hand (the state file says so) too, one that died is started again. The dashboards' own auto-start does the same
    job independently, so if this program is ever closed they still start the day; starting twice is harmless."""
    last_try: dict[str, float] = {}
    while True:
        try:
            _morning_start_once(last_try)
        except Exception as exc:  # noqa: BLE001 - this loop must never take the supervisor down
            _note(f"morning start check failed: {exc!r}")
        time.sleep(30)


STARTUP_NAME = "both_systems_autostart.cmd"


def _startup_file() -> Path:
    return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / STARTUP_NAME


def install_autostart() -> int:
    """A small .cmd in the Windows Startup folder that launches this program, hidden, whenever you log in - so the systems are
    supervised (and start at 09:10) without you opening anything."""
    if sys.platform != "win32":
        print("  --install-autostart is for Windows")
        return 1
    exe = Path(sys.executable) if FROZEN else Path(__file__).resolve()
    target = f'"{exe}"' if FROZEN else f'"{sys.executable}" "{exe}"'
    f = _startup_file()
    f.write_text(f'@echo off\r\ncd /d "{HERE}"\r\nstart "" /min {target}\r\n', encoding="utf-8")
    print(f"  installed: {f}\n  both_systems starts by itself at every Windows login (--remove-autostart undoes it)")
    return 0


def remove_autostart() -> int:
    f = _startup_file() if sys.platform == "win32" else None
    if f is not None and f.exists():
        f.unlink()
        print(f"  removed {f}")
    else:
        print("  no autostart was installed")
    return 0


def open_tabs() -> None:
    """Every running system, each in its own tab of the same browser window - main first."""
    webbrowser.open(f"http://127.0.0.1:{SYSTEMS['macd_baseline']['port']}/")
    for key, info in SYSTEMS.items():
        if key == "macd_baseline":
            continue
        time.sleep(0.8)
        webbrowser.open_new_tab(f"http://127.0.0.1:{info['port']}/")


# ------------------------------------------------------------------------------------ one terminal window per system
LOG_DIR = {"macd_baseline": "logs", "sys3_exit4tf": "logs_sys3_exit4tf", "sys5_mfi_bounce": "logs_sys5_mfi_bounce"}   # each system's paths.logs
VIEW_NOISE = ("warm-up history loaded",)       # one line per stock and timeframe at the start - not worth a screen of its own
VIEW_BACKLOG = 30                              # lines of today's log shown when the window opens


def _viewer_pid_file(key: str) -> Path:
    return HERE / f"viewer_{key}.pid"


def _viewer_alive(key: str) -> bool:
    from backend.execution.process_control import _is_running
    try:
        return _is_running(int(_viewer_pid_file(key).read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        return False


def open_terminals() -> None:
    """One visible terminal window per system, titled with the system's name, that follows that system's trading log live. It is only a
    VIEW (a separate process reading the log file): closing a window never stops the system, and a window that is already open is not
    opened a second time."""
    flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
    own = [sys.executable] if FROZEN else [sys.executable, str(Path(__file__).resolve())]
    for key in SYSTEMS:
        if _viewer_alive(key):
            continue
        subprocess.Popen(own + ["--view", key], cwd=str(HERE), creationflags=flags)
        time.sleep(0.4)


def open_windows(terminals: bool = True) -> None:
    """Every system gets its terminal and its browser tab."""
    try:
        if terminals:
            open_terminals()
    except Exception as exc:  # noqa: BLE001 - the windows are a convenience; they must never keep the systems from running
        print(f"  could not open the terminal windows: {exc!r}")
    open_tabs()


def _view_line(raw: str) -> str | None:
    import json
    try:
        r = json.loads(raw)
    except ValueError:
        return raw.rstrip() or None
    msg = str(r.get("msg", ""))
    if any(n in msg for n in VIEW_NOISE):
        return None
    data = r.get("data")
    extra = ""
    if data:
        extra = "  " + ", ".join(f"{k}={v}" for k, v in data.items())[:200] if isinstance(data, dict) else f"  {data}"[:200]
    lvl = str(r.get("level", ""))
    return f"{str(r.get('ts', ''))[11:19]} {lvl[:4]:4} {msg}{extra}"


def view_one(key: str) -> int:
    """This process IS a terminal window that follows one system's trading log (what `--view` runs)."""
    info = SYSTEMS[key]
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(f"{info['name']} - port {info['port']}")
        except Exception:  # noqa: BLE001 - a title is cosmetic
            pass
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
    try:
        _viewer_pid_file(key).write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    path = HERE / LOG_DIR[key] / "run_trading_paper.jsonl"
    print(f"  {info['name']}   dashboard http://127.0.0.1:{info['port']}/")
    print(f"  following {path}")
    print("  this window only SHOWS the system - closing it does not stop trading.\n")
    pos = None
    try:
        while True:
            try:
                size = path.stat().st_size
            except OSError:
                size = None
            if size is None:
                time.sleep(2)
                continue
            if pos is None:                                   # first time: the last few lines, then follow
                with open(path, "rb") as f:
                    f.seek(max(0, size - 200_000))
                    tail = f.read().decode("utf-8", "replace").splitlines()[-400:]
                today = f'"ts": "{dt.date.today().isoformat()}'            # the file holds several days; show today's lines only
                for line in [x for x in (_view_line(t) for t in tail if today in t[:40]) if x][-VIEW_BACKLOG:]:
                    print(line)
                pos = size
            elif size < pos:                                  # the log was rotated
                pos = 0
            elif size > pos:
                with open(path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                pos += len(chunk)
                for t in chunk.decode("utf-8", "replace").splitlines():
                    line = _view_line(t)
                    if line:
                        print(line, flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        try:
            _viewer_pid_file(key).unlink()
        except OSError:
            pass


def another_running() -> bool:
    """True if a supervisor (another all3systems.exe, not a dashboard child) is already alive - then this one only opens the tabs."""
    from backend.execution.process_control import _is_running
    try:
        pid = int(LOCK.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    return pid != os.getpid() and _is_running(pid)


def supervisor_pid() -> int | None:
    try:
        return int(LOCK.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def supervise(open_browser: bool, stay_open: bool = True, terminals: bool = True) -> int:
    if another_running():
        print(f"  the 3 systems are already kept running by another all3systems window (process {supervisor_pid()}) - opening their tabs")
        if open_browser:
            open_windows(terminals)
        if stay_open:
            # this window used to close at once, which looked like the program had died. Stay open for as long as the supervisor
            # is alive; the systems do not depend on this window (closing it changes nothing).
            print("  this window stays open while the systems are supervised - closing it does not stop them. Ctrl+C or the X closes it.")
            try:
                while another_running():
                    time.sleep(5)
                print("  the supervisor is gone - start all3systems.exe again to keep the systems supervised")
            except KeyboardInterrupt:
                pass
        return 0
    try:
        LOCK.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    threading.Thread(target=_run_end_of_day_jobs_once, daemon=True).start()
    threading.Thread(target=_morning_start_loop, daemon=True).start()
    print("  all 3 systems - they start by themselves every trading day (history of all 50 NIFTY50 stocks refreshed after 15:35, trading from 09:15, delivery - no square-off)")
    first = True
    try:
        while True:
            for key, info in SYSTEMS.items():
                if not port_open(info["port"]):
                    print(f"  starting the {info['name']} (dashboard on http://127.0.0.1:{info['port']}/) ...")
                    spawn(key)
                    for _ in range(60):
                        if port_open(info["port"]):
                            break
                        time.sleep(0.5)
                    else:
                        print(f"  the {info['name']} did not come up - will try again")
            if first:
                first = False
                up = [i["name"] for i in SYSTEMS.values() if port_open(i["port"])]
                urls = "   ".join(f"{i['name']}: http://127.0.0.1:{i['port']}/" for i in SYSTEMS.values())
                print(f"  running: {', '.join(up) or 'nothing'}.  {urls}")
                print("  Keep this window open to have a dashboard restarted automatically if it ever stops. "
                      "Closing it leaves them running; `all3systems.exe --stop` stops them.")
                if open_browser:
                    open_windows(terminals)
            time.sleep(15)
    except KeyboardInterrupt:
        print("\n  left running in the background - `all3systems.exe --stop` stops them")
        return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=list(SYSTEMS), help="(internal) run just this system's dashboard in this process")
    p.add_argument("--view", choices=list(SYSTEMS), help="(internal) a terminal window that follows this system's trading log")
    p.add_argument("--no-browser", action="store_true", help="open no browser tabs and no terminal windows")
    p.add_argument("--no-terminals", action="store_true", help="open the browser tabs but not the terminal windows")
    p.add_argument("--stop", action="store_true", help="stop both dashboards")
    p.add_argument("--install-autostart", action="store_true", help="start this program at every Windows login")
    p.add_argument("--remove-autostart", action="store_true", help="undo --install-autostart")
    args = p.parse_args()
    if args.install_autostart:
        return install_autostart()
    if args.remove_autostart:
        return remove_autostart()
    if args.stop:
        return stop_all()
    if args.only:
        return run_one(args.only)
    if args.view:
        return view_one(args.view)
    return supervise(open_browser=not args.no_browser, terminals=not args.no_terminals)


if __name__ == "__main__":
    raise SystemExit(main())
