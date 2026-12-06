"""Shared Angel One tick feed: ONE websocket per feed group, fanned out to every trading process of that group.

Angel allows only 3 concurrent SmartWebSocketV2 connections per client code ("Connection Limit Exceeded", HTTP 429). Several
trading processes each opening their own socket therefore starved three of them. Now the fleet is split into three feed
groups - each owns exactly ONE Angel socket, held by a small hub process on its own local port:

    group "baseline"  port 8781   MACD Baseline
    group "mtf"       port 8782   Sys3 (native 15m MACD entry, exit predicted from 1m/3m/5m/10m)
    group "mflow"     port 8783   Sys5 (MFI bounce)

Protocol (127.0.0.1 only, one JSON object per line):
    client -> hub   {"op": "sub", "tokens": {"2885": "RELIANCE", ...}}      what this client wants ticks for (can be repeated)
    hub -> client   {"op": "tick", "s": "RELIANCE", "p": 2850.5, "t": 1763880000000, "v": 123456}

`FeedHub` is the server (it owns the Angel feed, restarts it with backoff when it goes silent, and exits after the close).
`HubTickFeed` is the client: the same interface as `AngelTickFeed` (start / stop / subscribe_more / last_tick_at / ticks), so a
trading process does not care which one it has. A client whose hub is gone reconnects on its own - and starts the hub again.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import socket
import subprocess
import sys
import threading
import time as _time
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable

from backend.core import events
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.models import Tick

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
RECONNECT_MIN = timedelta(seconds=30)
RECONNECT_MAX = timedelta(seconds=300)
SPAWN_WAIT_SECONDS = 25
SPAWN_RETRY_SECONDS = 20
MAX_CLIENT_BACKLOG_BYTES = 8 * 1024 * 1024      # a client that stopped reading is dropped, it must not hold the hub's memory


def hub_port(settings, group: str) -> int:
    """The local port of a feed group (settings `feed.hubs`)."""
    hubs = settings.section("feed").get("hubs") or {}
    if group not in hubs:
        raise KeyError(f"feed group {group!r} is not in settings feed.hubs ({sorted(hubs)})")
    return int(hubs[group])


def feed_group(settings) -> str | None:
    """The feed group a system belongs to (settings instance.feed_group), or None = it opens its own Angel socket."""
    return settings.section("instance").get("feed_group") or None


def port_open(port: int, host: str = HOST) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def spawn_hub(settings, group: str, python: str | None = None) -> None:
    """Start the hub of `group` as its own hidden process (it outlives the trading process that started it - its siblings
    use it too). A second hub for the same port finds the port taken and exits at once, so racing starters are harmless."""
    from backend.execution import process_control as pc
    script = settings.paths.root / "scripts" / "feed_hub.py"
    args = [python or pc._python_for_scripts(settings), str(script), "--group", group]
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    import os
    env = {k: v for k, v in os.environ.items() if k != "ALGO_SETTINGS_FILE"}
    subprocess.Popen(args, cwd=str(settings.paths.root), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     stdin=subprocess.DEVNULL, **kwargs)
    log.info("feed hub started", extra={"data": {"group": group}})


def ensure_hub_running(settings, group: str, wait_seconds: float = SPAWN_WAIT_SECONDS) -> bool:
    """True once the hub of `group` accepts connections - starting it first if nothing listens on its port."""
    port = hub_port(settings, group)
    if port_open(port):
        return True
    spawn_hub(settings, group)
    deadline = _time.monotonic() + wait_seconds
    while _time.monotonic() < deadline:
        if port_open(port):
            return True
        _time.sleep(0.5)
    return port_open(port)


# ====================================================================================== server
class FeedHub:
    """Owns one Angel feed and serves its ticks to local clients.

    `feed_factory(bus, loop, token_to_symbol)` builds AND starts a feed (logs in, opens the socket) and returns it; it is
    called in a worker thread and may raise (the hub retries with backoff). The feed publishes `events.TICK` on `bus`."""

    def __init__(self, name: str, port: int, feed_factory: Callable[[EventBus, asyncio.AbstractEventLoop, dict], Any],
                 host: str = HOST, heartbeat_seconds: float = 120.0, exit_after: time = time(15, 35),
                 now: Callable[[], datetime] | None = None, restart_grace_seconds: float = 3.0, idle_exit_seconds: float = 60.0):
        self.name = name
        self.port = port
        self.host = host
        self.feed_factory = feed_factory
        self.heartbeat = heartbeat_seconds
        self.exit_after = exit_after
        self.restart_grace = restart_grace_seconds
        self.idle_exit = idle_exit_seconds
        self.now = now or (lambda: datetime.now(IST))
        self.bus = EventBus()
        self.bus.subscribe(events.TICK, self._on_tick)
        self.clients: dict[asyncio.StreamWriter, set[str]] = {}
        self.token_to_symbol: dict[str, str] = {}
        self.last_tick: dict[str, dict] = {}
        self.feed: Any = None
        self.ticks = 0
        self.stopped = asyncio.Event()
        self._last_tick_mono = _time.monotonic()
        self._feed_started_mono = 0.0
        self._cooldown = RECONNECT_MIN
        self._next_attempt = 0.0
        self._no_clients_since: float | None = None

    # ---- clients
    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.clients[writer] = set()
        log.info("hub client connected", extra={"data": {"group": self.name, "clients": len(self.clients)}})
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("op") == "sub" and isinstance(msg.get("tokens"), dict):
                    self._subscribe(writer, {str(t): str(s) for t, s in msg["tokens"].items()})
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self.clients.pop(writer, None)
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
            log.info("hub client left", extra={"data": {"group": self.name, "clients": len(self.clients)}})

    def _subscribe(self, writer: asyncio.StreamWriter, tokens: dict[str, str]) -> None:
        wanted = self.clients.setdefault(writer, set())
        wanted.update(tokens.values())
        fresh = {t: s for t, s in tokens.items() if t not in self.token_to_symbol}
        self.token_to_symbol.update(tokens)
        if fresh and self.feed is not None:
            try:
                self.feed.subscribe_more(fresh)
            except Exception as exc:  # noqa: BLE001 - the feed re-subscribes everything on its next (re)start anyway
                log.error("hub: subscribing more symbols failed", extra={"data": {"error": repr(exc)}})
        for sym in tokens.values():          # the newest price of what the client just asked for, so it need not wait for a trade
            snap = self.last_tick.get(sym)
            if snap is not None:
                self._write(writer, snap)

    def _write(self, writer: asyncio.StreamWriter, payload: dict) -> None:
        try:
            transport = writer.transport
            if transport.is_closing():
                return
            if transport.get_write_buffer_size() > MAX_CLIENT_BACKLOG_BYTES:
                log.error("hub: dropping a client that is not reading", extra={"data": {"group": self.name}})
                transport.abort()
                return
            writer.write((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
        except Exception:  # noqa: BLE001 - one bad client must not stop the others
            pass

    def _on_tick(self, tick: Tick) -> None:
        self.ticks += 1
        self._last_tick_mono = _time.monotonic()
        payload = {"op": "tick", "s": tick.symbol, "p": tick.ltp, "t": int(tick.ts.timestamp() * 1000), "v": tick.cum_volume}
        self.last_tick[tick.symbol] = payload
        for writer, wanted in list(self.clients.items()):
            if tick.symbol in wanted:
                self._write(writer, payload)

    # ---- the Angel feed
    def _market_hours(self, now: datetime) -> bool:
        return time(9, 15) <= now.time() < time(15, 25)

    async def _start_feed(self, loop: asyncio.AbstractEventLoop) -> None:
        feed = await asyncio.to_thread(self.feed_factory, self.bus, loop, dict(self.token_to_symbol))
        self.feed = feed
        self._feed_started_mono = self._last_tick_mono = _time.monotonic()
        log.info("hub: angel feed up", extra={"data": {"group": self.name, "symbols": len(self.token_to_symbol)}})

    async def _restart_feed(self, loop: asyncio.AbstractEventLoop, why: str) -> None:
        log.warning("hub: (re)starting the angel feed", extra={"data": {"group": self.name, "why": why,
                                                                       "cooldown_s": self._cooldown.total_seconds()}})
        old, self.feed = self.feed, None
        if old is not None:
            try:
                old.stop()
            except Exception:  # noqa: BLE001
                log.exception("hub: error closing the old feed")
            await asyncio.sleep(self.restart_grace)   # give Angel a moment to free the old connection's slot - there are only 3 in all
        try:
            await self._start_feed(loop)
            self._cooldown = RECONNECT_MIN
        except Exception as exc:  # noqa: BLE001 - keep serving clients; try again later, slower
            log.error("hub: angel feed failed to start - will retry", extra={"data": {"error": repr(exc)}})
            self._next_attempt = _time.monotonic() + self._cooldown.total_seconds() + random.uniform(0, 10)
            self._cooldown = min(self._cooldown * 2, RECONNECT_MAX)

    async def _supervise(self) -> None:
        loop = asyncio.get_running_loop()
        while not self.stopped.is_set():
            now, mono = self.now(), _time.monotonic()
            if self.clients:
                self._no_clients_since = None
            elif self._no_clients_since is None:
                self._no_clients_since = mono
            if now.time() >= self.exit_after and (mono - (self._no_clients_since or mono)) >= self.idle_exit:
                log.info("hub: the session is over and nobody is connected - exiting", extra={"data": {"group": self.name}})
                self.stopped.set()
                break
            if self.token_to_symbol and mono >= self._next_attempt:
                if self.feed is None:
                    await self._restart_feed(loop, "first start" if not self._feed_started_mono else "no feed")
                elif self._market_hours(now) and mono - max(self._last_tick_mono, self._feed_started_mono) > self.heartbeat:
                    await self._restart_feed(loop, f"no tick for {self.heartbeat:.0f}s")
            try:
                await asyncio.wait_for(self.stopped.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass

    async def run(self) -> int:
        try:
            server = await asyncio.start_server(self._handle_client, self.host, self.port)
        except OSError as exc:
            log.warning("hub: port taken - another hub for this group is running", extra={"data": {"port": self.port, "error": repr(exc)}})
            return 0
        log.info("hub listening", extra={"data": {"group": self.name, "port": self.port}})
        try:
            await self._supervise()
        finally:
            server.close()
            if self.feed is not None:
                try:
                    self.feed.stop()
                except Exception:  # noqa: BLE001
                    pass
            for writer in list(self.clients):
                writer.close()
        return 0


# ====================================================================================== client
class HubTickFeed:
    """Same interface as AngelTickFeed, but the ticks come from the feed group's hub. Reconnects by itself and, when
    nothing listens on the hub's port, calls `start_hub()` (once every SPAWN_RETRY_SECONDS) to bring it up."""

    def __init__(self, bus: EventBus, loop: asyncio.AbstractEventLoop, port: int, token_to_symbol: dict[str, str],
                 host: str = HOST, start_hub: Callable[[], Any] | None = None):
        self.bus = bus
        self.loop = loop
        self.port = port
        self.host = host
        self.token_to_symbol = token_to_symbol
        self.start_hub = start_hub
        self.last_tick_at: datetime | None = None
        self.ticks = 0
        self.connected = False
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_spawn = 0.0

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"hub-feed-{self.port}", daemon=True)
        self._thread.start()
        log.info("hub feed started", extra={"data": {"port": self.port, "symbols": len(self.token_to_symbol)}})

    def stop(self) -> None:
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def subscribe_more(self, new_tokens: dict[str, str]) -> None:
        fresh = {t: s for t, s in new_tokens.items() if t not in self.token_to_symbol}
        self.token_to_symbol.update(new_tokens)
        if fresh:
            self._send({"op": "sub", "tokens": fresh})
            log.info("hub feed: subscribed to more symbols", extra={"data": {"count": len(fresh)}})

    def _send(self, payload: dict) -> None:
        sock = self._sock
        if sock is None:
            return        # not connected: everything in token_to_symbol is sent when the connection comes back
        try:
            with self._send_lock:
                sock.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
        except OSError:
            pass

    def _run(self) -> None:
        delay = 1.0
        while not self._stop.is_set():
            try:
                sock = socket.create_connection((self.host, self.port), timeout=3)
            except OSError:
                if self.start_hub is not None and _time.monotonic() - self._last_spawn > SPAWN_RETRY_SECONDS:
                    self._last_spawn = _time.monotonic()
                    try:
                        self.start_hub()
                    except Exception as exc:  # noqa: BLE001 - try again on the next round
                        log.error("could not start the feed hub", extra={"data": {"error": repr(exc)}})
                self._stop.wait(delay)
                delay = min(delay * 2, 10.0)
                continue
            delay = 1.0
            sock.settimeout(None)
            self._sock = sock
            self.connected = True
            log.info("hub feed connected", extra={"data": {"port": self.port}})
            try:
                self._send({"op": "sub", "tokens": dict(self.token_to_symbol)})
                with sock.makefile("r", encoding="utf-8", newline="\n") as lines:
                    for line in lines:
                        if self._stop.is_set():
                            break
                        self._on_line(line)
            except (OSError, ValueError):
                pass
            finally:
                self.connected = False
                self._sock = None
                try:
                    sock.close()
                except OSError:
                    pass
            if not self._stop.is_set():
                log.warning("hub feed disconnected - reconnecting", extra={"data": {"port": self.port}})
                self._stop.wait(1.0)

    def _on_line(self, line: str) -> None:
        try:
            msg = json.loads(line)
        except ValueError:
            return
        if msg.get("op") != "tick":
            return
        tick = Tick(symbol=msg["s"], ts=datetime.fromtimestamp(msg["t"] / 1000, IST), ltp=float(msg["p"]),
                    cum_volume=msg.get("v"))
        self.last_tick_at = tick.ts
        self.ticks += 1
        asyncio.run_coroutine_threadsafe(self.bus.publish(events.TICK, tick), self.loop)
