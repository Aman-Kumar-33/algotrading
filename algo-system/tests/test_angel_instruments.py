"""Offline tests using a small fixture shaped like the real OpenAPIScripMaster.json (verified against
the real file 2026-09-29: columns token/symbol/name/expiry/strike/lotsize/instrumenttype/exch_seg/
tick_size; NSE equities are named "<SYMBOL>-EQ"; indices have instrumenttype AMXIDX)."""
import json
import time

import pandas as pd
import pytest

from backend.data.angel_instruments import build_index_map, build_symbol_map, download_instrument_master, load_instrument_master

FIXTURE = [
    {"token": "2885", "symbol": "RELIANCE-EQ", "name": "RELIANCE", "expiry": "", "strike": -1, "lotsize": 1,
     "instrumenttype": "", "exch_seg": "NSE", "tick_size": 5},
    {"token": "11536", "symbol": "TCS-EQ", "name": "TCS", "expiry": "", "strike": -1, "lotsize": 1,
     "instrumenttype": "", "exch_seg": "NSE", "tick_size": 5},
    {"token": "99926000", "symbol": "Nifty 50", "name": "NIFTY", "expiry": "", "strike": 0, "lotsize": 1,
     "instrumenttype": "AMXIDX", "exch_seg": "NSE", "tick_size": 0},
    {"token": "99926009", "symbol": "Nifty Bank", "name": "BANKNIFTY", "expiry": "", "strike": 0, "lotsize": 1,
     "instrumenttype": "AMXIDX", "exch_seg": "NSE", "tick_size": 0},
    {"token": "3045", "symbol": "RELIANCE-BE", "name": "RELIANCE", "expiry": "", "strike": -1, "lotsize": 1,
     "instrumenttype": "", "exch_seg": "NSE", "tick_size": 5},   # different series - must not collide with -EQ
    {"token": "500", "symbol": "TCS-EQ", "name": "TCS", "expiry": "", "strike": -1, "lotsize": 1,
     "instrumenttype": "", "exch_seg": "BSE", "tick_size": 5},   # same symbol, different exchange
]


@pytest.fixture
def master_path(tmp_path):
    path = tmp_path / "master.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return path


def test_load_instrument_master_parses_fixture(master_path):
    df = load_instrument_master(master_path, url="unused://", refresh_hours=24)
    assert len(df) == len(FIXTURE)
    assert set(df.columns) >= {"token", "symbol", "name", "exch_seg", "instrumenttype"}


def test_load_instrument_master_does_not_redownload_when_fresh(master_path, monkeypatch):
    calls = []
    monkeypatch.setattr("backend.data.angel_instruments.download_instrument_master",
                        lambda *a, **k: calls.append(1))
    load_instrument_master(master_path, url="unused://", refresh_hours=24)
    assert calls == []


def test_load_instrument_master_redownloads_when_stale(master_path, monkeypatch):
    old = time.time() - 100 * 3600
    import os
    os.utime(master_path, (old, old))
    calls = []
    monkeypatch.setattr("backend.data.angel_instruments.download_instrument_master",
                        lambda *a, **k: calls.append(1))
    load_instrument_master(master_path, url="unused://", refresh_hours=24)
    assert calls == [1]


def test_build_symbol_map_only_nse_eq_series(master_path):
    df = load_instrument_master(master_path, url="unused://")
    smap = build_symbol_map(df, exchange="NSE")
    assert smap["RELIANCE"] == {"token": "2885", "exchange": "NSE", "tradingsymbol": "RELIANCE-EQ"}
    assert smap["TCS"]["token"] == "11536"                 # NSE TCS-EQ, not the BSE one (token 500)
    assert "RELIANCE-BE" not in smap and len(smap) == 2    # -BE series excluded, only 2 genuine NSE EQ rows


def test_build_index_map_looks_up_by_exact_symbol(master_path):
    df = load_instrument_master(master_path, url="unused://")
    imap = build_index_map(df, {"^NSEI": "Nifty 50", "^NSEBANK": "Nifty Bank", "^MISSING": "Not There"})
    assert imap["^NSEI"] == {"token": "99926000", "exchange": "NSE", "tradingsymbol": "Nifty 50"}
    assert imap["^NSEBANK"]["token"] == "99926009"
    assert "^MISSING" not in imap


def test_download_instrument_master_writes_atomically(tmp_path, monkeypatch):
    class FakeResponse:
        content = b'[{"token": "1", "symbol": "X-EQ"}]'
        def raise_for_status(self): pass

    monkeypatch.setattr("backend.data.angel_instruments.requests.get", lambda *a, **k: FakeResponse())
    dest = tmp_path / "sub" / "master.json"
    download_instrument_master("http://example", dest)
    assert dest.exists() and json.loads(dest.read_text())[0]["symbol"] == "X-EQ"
    assert list(dest.parent.glob(".instmaster.*.tmp")) == []   # temp file cleaned up


def test_download_instrument_master_retries_then_raises(tmp_path, monkeypatch):
    attempts = []
    def fail(*a, **k):
        attempts.append(1)
        raise ConnectionError("network down")
    monkeypatch.setattr("backend.data.angel_instruments.requests.get", fail)
    monkeypatch.setattr("backend.data.angel_instruments.time.sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        download_instrument_master("http://example", tmp_path / "master.json", max_retries=3)
    assert len(attempts) == 3
