"""Trading universe: which symbols we download, backtest and trade.

  * index constituent lists (NIFTY 50/100/200/500) from niftyindices.com, saved to backtest_data/universe/
    with dated snapshots in universe/history/ - over time this builds our own record of index membership,
    which reduces survivorship bias in future backtests
  * F&O ban list and circuit price bands (refreshed daily)
  * liquidity filter for the intraday universe (average turnover from clean daily data)
  * pre-market gap scan
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from backend.core.config import Settings
from backend.data.nse_client import NSEClient
from backend.storage import parquet_store

log = logging.getLogger(__name__)


def yf_symbol(nse_symbol: str) -> str:
    return nse_symbol if nse_symbol.startswith("^") or "." in nse_symbol else f"{nse_symbol}.NS"


# ---------------------------------------------------------------------- index lists
def refresh_index_lists(settings: Settings, client: NSEClient, names: list[str] | None = None) -> dict[str, int]:
    ucfg = settings.section("universe")
    lists: dict[str, str] = ucfg.get("index_lists", {})
    out_dir = settings.paths.universe
    hist_dir = out_dir / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name, filename in lists.items():
        if names and name not in names:
            continue
        try:
            df = client.index_constituents(filename)
        except Exception as exc:  # noqa: BLE001
            log.error("index list download failed", extra={"data": {"index": name, "error": repr(exc)}})
            continue
        current = out_dir / f"{name}.csv"
        changed = True
        if current.exists():
            old = pd.read_csv(current)
            changed = set(old["symbol"].astype(str)) != set(df["symbol"])
            if changed:
                added = sorted(set(df["symbol"]) - set(old["symbol"].astype(str)))
                removed = sorted(set(old["symbol"].astype(str)) - set(df["symbol"]))
                log.info("index membership changed", extra={"data": {"index": name, "added": added, "removed": removed}})
        df.to_csv(current, index=False)
        if changed:
            df.to_csv(hist_dir / f"{name}_{date.today().isoformat()}.csv", index=False)
        counts[name] = len(df)
    return counts


def load_universe(settings: Settings, name: str | None = None) -> list[str]:
    """NSE symbols (without .NS) of a stored index list."""
    name = name or settings.section("universe").get("default", "nifty500")
    path = settings.paths.universe / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"universe list {path} not found - run scripts/build_universe.py first")
    return sorted(pd.read_csv(path)["symbol"].astype(str).str.strip())


def download_symbols(settings: Settings, name: str | None = None, include_indices: bool = True) -> list[str]:
    """Yahoo symbols to download: the universe's stocks plus configured index tickers."""
    syms = [yf_symbol(s) for s in load_universe(settings, name)]
    if include_indices:
        syms = list(settings.section("universe").get("indices", [])) + syms
    seen: set[str] = set()
    return [s for s in syms if not (s in seen or seen.add(s))]


# ---------------------------------------------------------------------- daily market lists
def refresh_market_lists(settings: Settings, client: NSEClient) -> dict[str, int]:
    out_dir = settings.paths.universe
    out: dict[str, int] = {}
    try:
        trade_date, banned = client.fo_ban_list()
        pd.DataFrame({"symbol": banned, "trade_date": trade_date}).to_csv(out_dir / "fo_ban.csv", index=False)
        out["fo_ban"] = len(banned)
    except Exception as exc:  # noqa: BLE001
        log.error("F&O ban list download failed", extra={"data": {"error": repr(exc)}})
    try:
        bands = client.price_bands()
        bands.to_csv(out_dir / "price_bands.csv", index=False)
        out["price_bands"] = len(bands)
    except Exception as exc:  # noqa: BLE001
        log.error("price band download failed", extra={"data": {"error": repr(exc)}})
    return out


def load_fo_ban(settings: Settings) -> set[str]:
    path = settings.paths.universe / "fo_ban.csv"
    return set(pd.read_csv(path)["symbol"].astype(str)) if path.exists() else set()


def load_price_bands(settings: Settings) -> dict[str, str]:
    path = settings.paths.universe / "price_bands.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df.loc[df["series"].astype(str).str.strip() == "EQ"]
    return dict(zip(df["symbol"].astype(str).str.strip(), df["band"].astype(str).str.strip()))


# ---------------------------------------------------------------------- filters / scans
def liquid_intraday_universe(settings: Settings, symbols: list[str], as_of: date | None = None) -> pd.DataFrame:
    """Symbols whose average daily turnover (Rs crore) over the lookback passes the intraday threshold.
    Uses clean daily data; turnover is computed on unadjusted (actually traded) prices."""
    ucfg = settings.section("universe")
    lookback = int(ucfg.get("liquidity_lookback_days", 20))
    min_cr = float(ucfg.get("intraday_min_avg_turnover_cr", 10))
    rows = []
    for sym in symbols:
        df = parquet_store.read(settings.paths.clean / "1d" / f"{parquet_store.file_stem(yf_symbol(sym))}.parquet")
        if df is None or df.empty:
            continue
        if as_of:
            df = df.loc[df["ts"].dt.date <= as_of]
        tail = df.tail(lookback)
        if len(tail) < max(5, lookback // 2):
            continue
        turnover_cr = float((tail["close_unadj"] * tail["volume"]).mean() / 1e7)
        rows.append({"symbol": sym, "avg_turnover_cr": round(turnover_cr, 2), "liquid": turnover_cr >= min_cr})
    return pd.DataFrame(rows, columns=["symbol", "avg_turnover_cr", "liquid"]).sort_values(
        "avg_turnover_cr", ascending=False).reset_index(drop=True)


def gap_scan(prev_close: dict[str, float], open_price: dict[str, float], min_gap_pct: float = 1.0) -> pd.DataFrame:
    """Pre-market / opening gap scan. Returns symbols with |gap| >= min_gap_pct, biggest first."""
    rows = []
    for sym, o in open_price.items():
        pc = prev_close.get(sym)
        if not pc or not o:
            continue
        gap = (o - pc) / pc * 100
        if abs(gap) >= min_gap_pct:
            rows.append({"symbol": sym, "prev_close": pc, "open": o, "gap_pct": round(gap, 2)})
    df = pd.DataFrame(rows, columns=["symbol", "prev_close", "open", "gap_pct"])
    return df.reindex(df["gap_pct"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ---------------------------------------------------------------------- instruments table
def sync_instruments(conn: sqlite3.Connection, settings: Settings, name: str | None = None) -> int:
    """Upsert the instruments table from the stored universe list, price bands and F&O ban list."""
    name = name or settings.section("universe").get("default", "nifty500")
    path = settings.paths.universe / f"{name}.csv"
    if not path.exists():
        return 0
    df = pd.read_csv(path)
    bands = load_price_bands(settings)
    banned = load_fo_ban(settings)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [(str(r.symbol), str(getattr(r, "company", "")), str(getattr(r, "isin", "")), str(getattr(r, "industry", "")),
             str(getattr(r, "series", "EQ")), yf_symbol(str(r.symbol)), bands.get(str(r.symbol)),
             int(str(r.symbol) in banned), now) for r in df.itertuples()]
    conn.executemany(
        """INSERT INTO instruments (symbol, name, isin, industry, series, yf_symbol, price_band, in_fo_ban, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(symbol) DO UPDATE SET name=excluded.name, isin=excluded.isin, industry=excluded.industry,
               series=excluded.series, yf_symbol=excluded.yf_symbol, price_band=excluded.price_band,
               in_fo_ban=excluded.in_fo_ban, active=1, updated_at=excluded.updated_at""", rows)
    return len(rows)
