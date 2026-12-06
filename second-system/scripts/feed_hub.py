"""One Angel One websocket for a whole feed group, served to its trading processes on a local port.

    python scripts/feed_hub.py --group mtf          # port from settings feed.hubs (baseline 8781, mtf 8782, mflow 8783)

Angel allows 3 websocket connections per client code, so each of the three systems holds exactly one feed (see backend/brokers/feed_hub.py).
You normally never start this yourself: the first trading process of a group starts its hub, and the hub ends by itself after
the close. A second copy for the same group finds the port taken and exits.
"""
import argparse
import asyncio

from _bootstrap import init

from backend.brokers.angel import AngelOneAdapter
from backend.brokers.angel_feed import AngelTickFeed
from backend.brokers.feed_hub import FeedHub, hub_port
from backend.core.secrets import get_angel_credentials


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True, help="feed group: one of settings feed.hubs")
    args = p.parse_args()
    settings, log = init(f"feed_hub_{args.group}")
    port = hub_port(settings, args.group)
    heartbeat = float(settings.section("trading").get("heartbeat_seconds", 120))

    def make_feed(bus, loop, token_to_symbol):
        """Log in (fresh feed token) and open the group's ONE Angel socket for every symbol its clients asked for so far."""
        creds = get_angel_credentials()
        angel = AngelOneAdapter(bus, creds.api_key, creds.client_code, creds.pin, creds.totp_secret)
        session = angel.login_with_retry()
        feed = AngelTickFeed(bus, loop, session["jwtToken"], creds.api_key, creds.client_code,
                             angel._client.getfeedToken(), token_to_symbol)
        feed.start()
        return feed

    log.info("feed hub starting", extra={"data": {"group": args.group, "port": port}})
    try:
        return asyncio.run(FeedHub(args.group, port, make_feed, heartbeat_seconds=heartbeat).run())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
