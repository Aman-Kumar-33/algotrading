"""Launch the dashboard: starts the local HTTP server (backend/api/dashboard_server.py) and opens it in
your default browser. This is also the entry point packaged into Dashboard.exe - see
scripts/build_dashboard_exe.py. Run it from inside algo-system/ (same as every other script) so it finds
config/settings.yaml, data/, logs/ and backtest_data/.

    python scripts/dashboard.py              # http://127.0.0.1:8765, opens your browser
    python scripts/dashboard.py --port 9000 --no-browser
"""
import argparse
import threading
import webbrowser

from _bootstrap import init

from backend.api.dashboard_server import make_server
from backend.execution import process_control as pc
from backend.storage.db import init_db


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--no-auto-start", action="store_true",
                   help="don't auto-start paper trading at market open while this dashboard runs")
    args = p.parse_args()
    settings, log = init("dashboard")
    settings.paths.ensure()
    init_db(settings.paths.db_file).close()   # make sure the trades/strategy_versions tables exist

    stop_event = threading.Event()
    if not args.no_auto_start:
        threading.Thread(target=pc.auto_start_loop, args=(settings, stop_event), daemon=True).start()

    server = make_server(settings, port=args.port)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"  dashboard running at {url}  (Ctrl+C to stop)")
    log.info("dashboard started", extra={"data": {"url": url}})
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")
    finally:
        stop_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
