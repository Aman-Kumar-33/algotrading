"""Headline -> stock matching, filing amount parsing, the curated-pool apply path and the collector's time handling."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from backend.selection import announcements as ann  # noqa: E402
from backend.selection import mentions  # noqa: E402

NAMES = {
    "HAL": "Hindustan Aeronautics Limited", "HINDUNILVR": "Hindustan Unilever Limited", "FEDERALBNK": "The Federal Bank Limited",
    "FMGOETZE": "Federal-Mogul Goetze (India) Limited", "BANKINDIA": "Bank of India", "SBIN": "State Bank of India", "CENTRALBK": "Central Bank of India",
    "KFINTECH": "KFin Technologies Limited", "SBILIFE": "SBI Life Insurance Company Limited", "CHENNPETRO": "Chennai Petroleum Corporation Limited",
    "MCX": "Multi Commodity Exchange of India Limited", "INFY": "Infosys Limited", "SAIL": "Steel Authority of India Limited", "CIPLA": "Cipla Limited",
    "BANKBARODA": "Bank of Baroda", "MAHABANK": "Bank of Maharashtra",                       # make "bank of india" (not "bank of") the unique alias, as in the real list
}


@pytest.fixture(scope="module")
def m():
    return mentions.Matcher(NAMES)


def test_names_are_cut_to_words_without_the_and_legal_suffix():
    assert mentions.words("The Federal Bank Limited") == ["federal", "bank"]
    assert mentions.words("Federal-Mogul Goetze (India) Limited") == ["federal", "mogul", "goetze"]


def test_company_name_and_ticker_are_found(m):
    assert m.match("Hindustan Aeronautics wins Rs 650 crore order") == {"HAL": "name"}
    assert m.match("HAL bags order") == {"HAL": "ticker"}
    assert "HINDUNILVR" in m.match("Hindustan Unilever shares slip") and "HAL" not in m.match("Hindustan Unilever shares slip")


def test_federal_reserve_is_not_a_bank(m):
    assert m.match("US stocks fall as US Federal Reserve signals two more rate hikes") == {}
    assert m.match("Federal Bank shares rise 3% on strong Q2") == {"FEDERALBNK": "name"}


def test_reserve_bank_state_bank_and_central_bank_are_told_apart(m):
    assert m.match("Reserve Bank of India keeps repo rate unchanged") == {}
    assert m.match("Bank of India shares jump 4%") == {"BANKINDIA": "name"}
    assert set(m.match("State Bank of India Q2 results beat estimates")) == {"SBIN"}
    assert m.match("Central bank policy in focus as RBI meets") == {}
    assert m.match("Central Bank of India shares rally 6%") == {"CENTRALBK": "name"}


def test_sbi_life_and_sbi_mf_are_not_sbi(m):
    assert "SBIN" not in m.match("SBI Life shares fall 2%") and "SBIN" not in m.match("SBI MF raises holding in Anthem Biosciences")
    assert m.match("SBI shares rise 1%") == {"SBIN": "name"}


def test_places_and_exchanges_are_not_companies(m):
    assert m.match("Gold rate today: prices steady in Delhi, Mumbai, Chennai") == {}
    assert m.match("Gold prices fall on MCX after the Fed hike") == {}                       # MCX the exchange, not the company
    assert m.match("Chennai Petroleum shares jump 5%") == {"CHENNPETRO": "name"}


def test_ipo_allotment_headlines_do_not_name_the_registrar(m):
    assert m.match("Milestone Gears IPO Allotment Status: Check Online on KFin Technologies, NSE & BSE") == {}
    assert m.match("KFin Technologies shares jump on strong quarter") == {"KFINTECH": "name"}


def test_a_coined_one_word_name_needs_market_wording(m):
    assert m.match("Infosys shares fall 2% as IT stocks slide") == {"INFY": "name"}
    assert m.match("Infosys hosts a developer meet in Bengaluru") == {}
    assert m.match("infosys shares") == {}                                                   # must be capitalised


def test_everyday_aliases_resolve_only_when_the_symbol_exists(m):
    assert m.match("Cipla shares in focus") == {"CIPLA": "name"}
    assert "HDFCBANK" not in m.match("HDFC Bank shares fall")                                # not in this universe


def test_filing_amounts_in_every_form():
    assert ann.plain_rupees_crore("contract valued at Rs. 108,07,77,777 from AUDA") == pytest.approx(108.08, abs=0.01)
    assert ann.plain_rupees_crore("order value is Rs. 11,91,50,000, excluding GST") == pytest.approx(11.915, abs=0.001)
    assert ann.plain_rupees_crore("buyback at Rs. 61 per share") is None
    assert ann.usd_crore("order value is over USD 6.7 million") == pytest.approx(59.0, abs=0.5)
    assert ann.event_size_crore("the aggregate buyback size does not exceed Rs. 167,75,00,000") == pytest.approx(167.75, abs=0.01)
    assert ann.event_size_crore("bagged an order worth Rs.755 Crore") == 755.0
    assert ann.event_size_crore("no amount here") is None


def test_buyback_price_is_read_from_the_summary():
    t = "board approved a proposal to buyback up to 2,75,00,000 fully paid-up equity shares at Rs. 61 per share. The aggregate size does not exceed Rs. 167,75,00,000."
    assert ann.buyback_price(t) == 61.0
    assert ann.buyback_price("a dividend of Rs. 5 per share") is None


def test_curated_pool_file_is_applied_to_every_box_and_old_boxes_are_backed_up(tmp_path, monkeypatch):
    import build_pool as bp
    monkeypatch.setattr(bp, "REP", tmp_path / "rep")
    monkeypatch.setattr(bp, "ROOT", tmp_path)
    saved = {}
    monkeypatch.setattr(bp.watchlist, "save", lambda s, mode, syms: saved.setdefault(s, list(syms)))
    monkeypatch.setattr(bp, "load_boxes", lambda: {"MACD Baseline": ("settings_a", ["OLD1", "OLD2"]), "Sys3": ("settings_b", [])})
    f = tmp_path / "pool.json"
    f.write_text(json.dumps({"for": "2026-12-11", "picks": [{"symbol": "ORICONENT", "tier": "A", "catalyst": "buyback"}, {"symbol": "gland", "tier": "B"}, {"symbol": "ORICONENT"}]}), encoding="utf-8")
    assert bp.pool_from_file(bp.parse_args(["--from-file", str(f), "--apply"])) == 0
    assert saved == {"settings_a": ["ORICONENT", "GLAND"], "settings_b": ["ORICONENT", "GLAND"]}          # upper-cased, de-duplicated, in the file's order
    assert json.loads((tmp_path / "backups_pool" / "macd_baseline_watchlist_before_pool_2026-12-11.json").read_text(encoding="utf-8")) == {"symbols": ["OLD1", "OLD2"]}
    assert json.loads((tmp_path / "rep" / "pool_for_2026-12-11.json").read_text(encoding="utf-8"))["symbols"] == ["ORICONENT", "GLAND"]


def test_curated_pool_without_apply_changes_no_box(tmp_path, monkeypatch):
    import build_pool as bp
    monkeypatch.setattr(bp, "REP", tmp_path / "rep")
    monkeypatch.setattr(bp.watchlist, "save", lambda *a, **k: pytest.fail("the box must not be written without --apply"))
    monkeypatch.setattr(bp, "load_boxes", lambda: pytest.fail("boxes must not even be loaded without --apply"))
    f = tmp_path / "pool.json"
    f.write_text(json.dumps({"for": "2026-12-11", "picks": [{"symbol": "ORICONENT"}]}), encoding="utf-8")
    assert bp.pool_from_file(bp.parse_args(["--from-file", str(f)])) == 0


def test_collector_times_a_zoneless_time_is_ist_and_a_zoned_time_is_converted():
    import collect_news_sources as c
    assert c.to_ist("2026-12-10 18:25:00") == "2026-12-10 18:25"                              # NSE filings carry no zone: they are IST
    assert c.to_ist("2026-12-10T15:16:40.000000Z") == "2026-12-10 20:46"                      # Marketaux is UTC
    assert c.to_ist("Thu, 10 Dec 2026 19:57:00 +0530") == "2026-12-10 19:57"
    assert c.to_ist("not a date") is None


def test_collector_reads_feeds_even_when_the_xml_is_not_well_formed():
    import collect_news_sources as c
    good = b"<rss><channel><item><title>A &amp; B shares jump</title><link>u</link><pubDate>Thu, 10 Dec 2026 19:57:00 +0530</pubDate><description>d</description></item></channel></rss>"
    assert [t[0] for t in c.parse_feed(good)] == ["A & B shares jump"]
    bad = b"<rss><item><title><![CDATA[Broken feed headline]]></title><link>u</link><description>x & y</description></item>"      # unescaped '&', unclosed tags
    assert [c.clean(t[0]) for t in c.parse_feed(bad)] == ["Broken feed headline"]
