"""Angel One instrument master: the public OpenAPIScripMaster.json file that maps a trading symbol to
the `symboltoken` Angel's APIs need. One plain HTTP GET (no auth, no rate limit) - cache it locally and
refresh at most daily, never fetch it per-symbol.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

# NSE equity symbols in the master file end with "-EQ" (e.g. "RELIANCE-EQ"); indices use exch_seg "NSE"
# too but with instrumenttype "AMXIDX"/blank and no "-EQ" suffix - callers filter by what they need.
EQ_SUFFIX = "-EQ"


def download_instrument_master(url: str, dest: Path, timeout: float = 60.0, max_retries: int = 3) -> Path:
    """Download the master file to `dest` (atomic write). Retries on transient network errors only -
    this endpoint isn't rate-limited, so no backoff/circuit-breaker machinery is needed here."""
    import os
    import tempfile

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".instmaster.", suffix=".tmp")
            os.close(fd)
            try:
                with open(tmp, "wb") as fh:
                    fh.write(resp.content)
                os.replace(tmp, dest)
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
            return dest
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log.warning("instrument master download failed, retrying", extra={"data": {"attempt": attempt, "error": repr(exc)}})
            time.sleep(2 * (2 ** attempt))
    raise RuntimeError(f"could not download instrument master from {url}: {last_exc!r}")


def load_instrument_master(path: Path, url: str, refresh_hours: float = 24.0, force: bool = False) -> pd.DataFrame:
    """Load the cached master file, refreshing it first if it's missing or stale. Columns (as published):
    token, symbol, name, expiry, strike, lotsize, instrumenttype, exch_seg, tick_size."""
    stale = force or not path.exists() or (time.time() - path.stat().st_mtime) > refresh_hours * 3600
    if stale:
        download_instrument_master(url, path)
    df = pd.read_json(path)
    df.columns = [c.lower() for c in df.columns]
    return df


def build_symbol_map(master: pd.DataFrame, exchange: str = "NSE") -> dict[str, dict[str, str]]:
    """{NSE_SYMBOL (without -EQ): {"token": ..., "exchange": ..., "tradingsymbol": ...}} for cash equity.
    e.g. build_symbol_map(master)["RELIANCE"] -> {"token": "2885", "exchange": "NSE", "tradingsymbol": "RELIANCE-EQ"}
    """
    eq = master.loc[(master["exch_seg"] == exchange) & master["symbol"].astype(str).str.endswith(EQ_SUFFIX)]
    out: dict[str, dict[str, str]] = {}
    for row in eq.itertuples(index=False):
        nse_symbol = str(row.symbol)[: -len(EQ_SUFFIX)]
        out[nse_symbol] = {"token": str(row.token), "exchange": exchange, "tradingsymbol": str(row.symbol)}
    return out


def build_index_map(master: pd.DataFrame, names: dict[str, str]) -> dict[str, dict[str, str]]:
    """Map our index names (e.g. "^NSEI") to Angel's index token/exchange, given an explicit
    {our_name: angel_symbol_in_master} table - index naming in the master file doesn't follow a single
    convention, so this is looked up by exact symbol rather than pattern-matched."""
    by_symbol = {str(r.symbol): r for r in master.loc[master["exch_seg"] == "NSE"].itertuples(index=False)}
    out: dict[str, dict[str, str]] = {}
    for our_name, angel_symbol in names.items():
        row = by_symbol.get(angel_symbol)
        if row is not None:
            out[our_name] = {"token": str(row.token), "exchange": "NSE", "tradingsymbol": angel_symbol}
        else:
            log.warning("index symbol not found in instrument master", extra={"data": {"symbol": angel_symbol}})
    return out
