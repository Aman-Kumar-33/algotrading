"""The shared Angel feed: one hub per feed group serving many trading processes over a local port
(backend/brokers/feed_hub.py). No Angel, no network - the Angel feed is a fake the test pushes ticks through."""
from __future__ import annotations

import asyncio
import socket
from datetime import datetime

from backend.brokers.feed_hub import FeedHub, HubTickFeed
from backend.core import events
from backend.core.clock import IST
from backend.core.events import EventBus
from backend.core.models import Tick

MARKET = datetime(2026, 11, 23, 10, 0, tzinfo=IST)
AFTER_CLOSE = datetime(2026, 11, 23, 15, 40, tzinfo=IST)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeAngelFeed:
    """Stands in for AngelTickFeed: remembers what it was asked to subscribe to."""
    made: list["FakeAngelFeed"] = []

    def __init__(self, token_to_symbol):
        self.token_to_symbol = dict(token_to_symbol)
        self.more: list[dict] = []
        self.stopped = False
        FakeAngelFeed.made.append(self)

    def subscribe_more(self, new_tokens):
        self.more.append(dict(new_tokens))
        self.token_to_symbol.update(new_tokens)

    def stop(self):
        self.stopped = True


def factory(bus, loop, token_to_symbol):
    return FakeAngelFeed(token_to_symbol)


def tick(sym: str, ltp: float) -> Tick:
    return Tick(symbol=sym, ts=MARKET, ltp=ltp, cum_volume=1000)


async def until(cond, timeout=5.0):
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > end:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.02)


class Collector:
    def __init__(self, loop, port, tokens, **kw):
        self.bus = EventBus()
        self.got: list[Tick] = []
        self.bus.subscribe(events.TICK, self.got.append)
        self.feed = HubTickFeed(self.bus, loop, port, tokens, **kw)


def test_ticks_reach_only_the_clients_that_asked_for_the_symbol():
    async def scenario():
        FakeAngelFeed.made.clear()
        port = free_port()
        hub = FeedHub("t", port, factory, now=lambda: MARKET)
        task = asyncio.create_task(hub.run())
        loop = asyncio.get_running_loop()
        a = Collector(loop, port, {"1": "AAA", "2": "BBB"})
        b = Collector(loop, port, {"2": "BBB", "3": "CCC"})
        await until(lambda: hub.server_ready if hasattr(hub, "server_ready") else True)
        await asyncio.sleep(0.2)
        a.feed.start()
        b.feed.start()
        await until(lambda: len(hub.clients) == 2 and FakeAngelFeed.made)
        # ONE Angel feed for both clients, subscribed to the union of what they asked for
        assert len(FakeAngelFeed.made) == 1
        assert set(FakeAngelFeed.made[0].token_to_symbol.values()) == {"AAA", "BBB", "CCC"} or \
            set(FakeAngelFeed.made[0].token_to_symbol.values()) | {s for m in FakeAngelFeed.made[0].more for s in m.values()} == {"AAA", "BBB", "CCC"}
        for sym, px in (("AAA", 10.0), ("BBB", 20.0), ("CCC", 30.0)):
            await hub.bus.publish(events.TICK, tick(sym, px))
        await until(lambda: len(a.got) == 2 and len(b.got) == 2)
        assert {t.symbol: t.ltp for t in a.got} == {"AAA": 10.0, "BBB": 20.0}
        assert {t.symbol: t.ltp for t in b.got} == {"BBB": 20.0, "CCC": 30.0}
        assert a.got[0].ts == MARKET and a.got[0].cum_volume == 1000          # the exchange time and volume survive the trip
        assert a.feed.last_tick_at == MARKET and a.feed.ticks == 2
        a.feed.stop(); b.feed.stop()
        hub.stopped.set()
        await task
    asyncio.run(scenario())


def test_a_late_client_extends_the_angel_subscription_and_gets_the_latest_price_at_once():
    async def scenario():
        FakeAngelFeed.made.clear()
        port = free_port()
        hub = FeedHub("t", port, factory, now=lambda: MARKET)
        task = asyncio.create_task(hub.run())
        loop = asyncio.get_running_loop()
        await asyncio.sleep(0.2)
        a = Collector(loop, port, {"1": "AAA"})
        a.feed.start()
        await until(lambda: FakeAngelFeed.made)
        await hub.bus.publish(events.TICK, tick("AAA", 11.0))
        await until(lambda: len(a.got) == 1)
        b = Collector(loop, port, {"1": "AAA", "9": "ZZZ"})
        b.feed.start()
        await until(lambda: FakeAngelFeed.made[0].more)                         # only the NEW token was added on the open socket
        assert FakeAngelFeed.made[0].more == [{"9": "ZZZ"}]
        await until(lambda: len(b.got) == 1)                                    # AAA's last price, without waiting for a trade
        assert b.got[0].symbol == "AAA" and b.got[0].ltp == 11.0
        # a symbol added later on a running client (the stock list changed) reaches the hub as well
        b.feed.subscribe_more({"7": "YYY"})
        await until(lambda: {"7": "YYY"} in FakeAngelFeed.made[0].more)
        await hub.bus.publish(events.TICK, tick("YYY", 5.0))
        await until(lambda: any(t.symbol == "YYY" for t in b.got))
        a.feed.stop(); b.feed.stop()
        hub.stopped.set()
        await task
    asyncio.run(scenario())


def test_a_silent_feed_is_restarted_by_the_hub_but_only_in_market_hours():
    async def scenario():
        FakeAngelFeed.made.clear()
        port = free_port()
        clock = {"now": MARKET}
        hub = FeedHub("t", port, factory, now=lambda: clock["now"], heartbeat_seconds=0.4, restart_grace_seconds=0.05)
        task = asyncio.create_task(hub.run())
        loop = asyncio.get_running_loop()
        await asyncio.sleep(0.2)
        a = Collector(loop, port, {"1": "AAA"})
        a.feed.start()
        await until(lambda: len(FakeAngelFeed.made) == 1)
        await until(lambda: len(FakeAngelFeed.made) == 2, timeout=6)              # no tick for 0.4 s in market hours -> a new feed
        assert FakeAngelFeed.made[0].stopped and not FakeAngelFeed.made[1].stopped
        assert set(FakeAngelFeed.made[1].token_to_symbol.values()) == {"AAA"}      # and it was given everything again
        clock["now"] = datetime(2026, 11, 23, 8, 0, tzinfo=IST)                    # pre-open: silence is normal
        await asyncio.sleep(1.5)
        assert len(FakeAngelFeed.made) == 2
        a.feed.stop()
        hub.stopped.set()
        await task
    asyncio.run(scenario())


def test_a_failing_login_is_retried_with_backoff_and_does_not_kill_the_hub():
    async def scenario():
        FakeAngelFeed.made.clear()
        port = free_port()
        calls = []

        def flaky(bus, loop, t2s):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("Access denied because of exceeding access rate")
            return FakeAngelFeed(t2s)
        hub = FeedHub("t", port, flaky, now=lambda: MARKET, restart_grace_seconds=0.0)
        hub._cooldown = hub._cooldown.__class__(seconds=0.2)                      # keep the test fast
        task = asyncio.create_task(hub.run())
        loop = asyncio.get_running_loop()
        await asyncio.sleep(0.2)
        a = Collector(loop, port, {"1": "AAA"})
        a.feed.start()
        await until(lambda: len(calls) >= 1)
        assert not FakeAngelFeed.made                                              # the first attempt failed
        assert hub.clients                                                         # the client is still connected to a living hub
        await until(lambda: hub._next_attempt > 0)                                 # the failure has been noted and a backoff set ...
        hub._next_attempt = 0.0                                                    # ... skip that production wait
        await until(lambda: FakeAngelFeed.made, timeout=6)
        a.feed.stop()
        hub.stopped.set()
        await task
    asyncio.run(scenario())


def test_a_client_whose_hub_is_gone_asks_for_it_to_be_started_and_reconnects():
    async def scenario():
        FakeAngelFeed.made.clear()
        port = free_port()
        loop = asyncio.get_running_loop()
        started = []
        hubs: list[asyncio.Task] = []

        def start_hub():
            started.append(1)

            def go():
                hubs.append(asyncio.run_coroutine_threadsafe(_boot(), loop))
            loop.call_soon_threadsafe(go)

        async def _boot():
            hub = FeedHub("t", port, factory, now=lambda: MARKET)
            hubs.append(hub)
            await hub.run()

        a = Collector(loop, port, {"1": "AAA"}, start_hub=start_hub)
        a.feed.start()                                                             # nothing listens on the port yet
        await until(lambda: started, timeout=5)
        await until(lambda: a.feed.connected, timeout=8)
        hub = next(h for h in hubs if isinstance(h, FeedHub))
        await until(lambda: FakeAngelFeed.made)
        await hub.bus.publish(events.TICK, tick("AAA", 1.5))
        await until(lambda: len(a.got) == 1)
        a.feed.stop()
        hub.stopped.set()
        await asyncio.sleep(0.2)
    asyncio.run(scenario())


def test_the_hub_exits_after_the_close_once_nobody_is_connected():
    async def scenario():
        port = free_port()
        hub = FeedHub("t", port, factory, now=lambda: AFTER_CLOSE, idle_exit_seconds=0.3)
        assert await asyncio.wait_for(hub.run(), timeout=6) == 0
    asyncio.run(scenario())


def test_a_second_hub_for_the_same_port_steps_aside():
    async def scenario():
        port = free_port()
        first = FeedHub("t", port, factory, now=lambda: MARKET)
        task = asyncio.create_task(first.run())
        await asyncio.sleep(0.3)
        second = FeedHub("t", port, factory, now=lambda: MARKET)
        assert await asyncio.wait_for(second.run(), timeout=3) == 0              # port taken: returns at once, no feed opened
        first.stopped.set()
        await task
    asyncio.run(scenario())
