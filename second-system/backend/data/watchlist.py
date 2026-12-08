"""The stock list the MACD system is allowed to look at - typed into the Paper/Live Trading page.

Stored per mode in data/state/watchlist_<mode>.json so the dashboard (which writes it) and the trading
process (which reads it, and re-reads it while running) share one source of truth. Only symbols on this list
get MACD-checked and traded; every other stock is ignored.

Resolution order for a run: `--symbols` on the command line, then the saved dashboard list (once one has been
saved - even an empty one is respected), then `trading.symbols` in settings.yaml. There is deliberately no
"whole index" fallback: no list means no stocks are checked.

`trading.stock_box_only: true` (Baseline and Sys3, from 2026-11-29): the box is the ONLY source of stocks. An empty (or never saved) box means
nothing is bought - no auto mode, no trending picks, no whole index - and `trading.symbols` is ignored. Open positions still get their exits.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from backend.core.config import Settings

_known_cache: tuple[float, frozenset[str]] | None = None


def watchlist_path(settings: Settings, mode: str) -> Path:
    return settings.paths.live_data / "state" / f"watchlist_{mode.lower()}.json"


def parse(raw: str | list[str] | None) -> list[str]:
    """'reliance, tcs  hdfcbank.NS\\nINFY-EQ' -> ['RELIANCE', 'TCS', 'HDFCBANK', 'INFY'] (upper-cased, de-duplicated,
    NSE / -EQ suffixes stripped, order kept)."""
    if raw is None:
        return []
    parts = re.split(r"[\s,;]+", raw) if isinstance(raw, str) else [str(p) for p in raw]
    out: list[str] = []
    for p in parts:
        s = re.sub(r"(\.NS|-EQ)$", "", p.strip().upper())
        if s and s not in out:
            out.append(s)
    return out


def load(settings: Settings, mode: str) -> list[str] | None:
    """The saved list, or None if the dashboard has never saved one."""
    path = watchlist_path(settings, mode)
    if not path.exists():
        return None
    try:
        return parse(json.loads(path.read_text(encoding="utf-8")).get("symbols", []))
    except (json.JSONDecodeError, OSError):
        return None


def save(settings: Settings, mode: str, symbols: list[str]) -> list[str]:
    symbols = parse(symbols)
    path = watchlist_path(settings, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"symbols": symbols, "updated_at": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
    tmp.replace(path)
    return symbols


def updated_at(settings: Settings, mode: str) -> str | None:
    path = watchlist_path(settings, mode)
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("updated_at")
    except (OSError, json.JSONDecodeError):
        return None


def known_symbols(settings: Settings) -> frozenset[str] | None:
    """Every NSE cash-equity symbol Angel One can trade, from the cached instrument master - used to catch typos
    before they reach the trading process. None if the master file isn't on disk (then nothing is validated)."""
    global _known_cache
    path = settings.paths.universe / "angel_instrument_master.json"
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _known_cache is None or _known_cache[0] != mtime:
        rows = json.loads(path.read_text(encoding="utf-8"))
        names = frozenset(str(r["symbol"])[:-3] for r in rows
                          if r.get("exch_seg") == "NSE" and str(r.get("symbol", "")).endswith("-EQ"))
        _known_cache = (mtime, names)
    return _known_cache[1]


def split_known(settings: Settings, symbols: list[str]) -> tuple[list[str], list[str]]:
    """(valid, unknown). With no master file everything is treated as valid."""
    known = known_symbols(settings)
    if known is None:
        return symbols, []
    return [s for s in symbols if s in known], [s for s in symbols if s not in known]


def box_only(settings: Settings) -> bool:
    """`trading.stock_box_only`: trade ONLY the stocks typed into this system's box (empty box = trade nothing)."""
    return bool(settings.section("trading").get("stock_box_only", False))


def follow_settings(settings: Settings) -> Settings | None:
    """The settings of the system this one follows (`instance.follow`), or None for a normal system. The 5 minute
    system trades exactly the stocks the main system trades - its hand-given list, or today's trending picks."""
    name = settings.section("instance").get("follow")
    if not name:
        return None
    from backend.core.config import ROOT, load_settings
    p = Path(name)
    return load_settings(p if p.is_absolute() else ROOT / "config" / p)


def change_stamp(settings: Settings, mode: str) -> tuple:
    """Changes whenever the stock list the run should use may have changed (this system's or the followed one's
    list file, or the followed one's trending picks) - the trading loop compares it once a second."""
    from backend.data import trending
    def mtime(path: Path):
        try:
            return path.stat().st_mtime
        except OSError:
            return None
    out = [mtime(watchlist_path(settings, mode))]
    src = follow_settings(settings)
    if src is not None:
        out += [mtime(watchlist_path(src, mode)), mtime(trending.trending_path(src, mode))]
    return tuple(out)


def resolve_symbols(settings: Settings, mode: str, cli_symbols: str | None = None) -> tuple[list[str], str]:
    """(symbols, where they came from) for a trading run - the HAND-GIVEN list only. An empty result means auto
    mode (see is_auto_mode), where today's trending picks are used instead."""
    if cli_symbols:
        return parse(cli_symbols), "--symbols"
    src = follow_settings(settings)
    if src is not None:
        return resolve_symbols(src, mode)
    saved = load(settings, mode)
    if box_only(settings):
        return (saved or []), "the stock box" if saved else "the stock box (empty - nothing is traded)"
    if saved is not None:
        return saved, "the Trading page stock list"
    configured = parse(settings.section("trading").get("symbols") or [])
    return configured, "trading.symbols in settings.yaml"


def is_auto_mode(settings: Settings, mode: str, cli_symbols: str | None = None) -> bool:
    """No stock list was given anywhere -> the system picks today's trending stocks itself."""
    if follow_settings(settings) is not None:
        return False   # follows the main system - it never picks stocks itself
    if box_only(settings):
        return False   # the box is the only source: an empty box is "nothing", never "pick for me"
    return not resolve_symbols(settings, mode, cli_symbols)[0]


def trades_whole_index(settings: Settings) -> bool:
    """`trading.trade_universe: all` - with no hand-given list every stock of the index is monitored and traded (nothing is
    ranked and there is no top-N list)."""
    return str(settings.section("trading").get("trade_universe", "")).strip().lower() in ("all", "index", "whole")


def ranks_stocks(settings: Settings, mode: str, cli_symbols: str | None = None) -> bool:
    """Auto mode that really picks a top-N list (the old behaviour) - False when the whole index is traded."""
    return is_auto_mode(settings, mode, cli_symbols) and not trades_whole_index(settings)


def active_symbols(settings: Settings, mode: str, cli_symbols: str | None = None) -> tuple[list[str], str]:
    """The stocks allowed to be bought right now: the hand-given list, or - in auto mode - the whole index
    (`trade_universe: all`) or today's trending picks (empty until they are picked)."""
    src = follow_settings(settings)
    if src is not None and not cli_symbols:
        symbols, source = active_symbols(src, mode)
        return symbols, f"the main system's list ({source})"
    given, source = resolve_symbols(settings, mode, cli_symbols)
    if given:
        return given, source
    if box_only(settings):
        return [], source
    from backend.data import trending   # local import: trending pulls in the strategy/feature stack
    if trades_whole_index(settings):
        return trending.universe_symbols(settings), f"the whole {str(settings.section('trading').get('universe', 'nifty50')).upper()}"
    return trending.symbols_of(trending.load_today(settings, mode)), "today's trending stocks (auto)"
