"""Pre-market pool engine: announcement classifier + timing, Marketaux client (documented response shape, mocked HTTP), technical points, score caps."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from backend.selection import announcements as ann
from backend.selection import news as nws
from backend.selection import technicals as tech

IST = timezone(timedelta(hours=5, minutes=30))


def _ts(d: str, hm: str = "17:00") -> datetime:
    return datetime.fromisoformat(f"{d}T{hm}:00").replace(tzinfo=IST)


SESSIONS = [date(2026, 12, 4), date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9)]


# ------------------------------------------------------------------ announcements
def test_order_size_in_crore_handles_units_and_entities():
    assert ann.order_size_crore('press release titled "Hirect receives a letter of acceptance for Appx. &#8377;133.38 Crore Order"') == pytest.approx(133.38)
    assert ann.order_size_crore("order worth Rs. 25 lakh") == pytest.approx(0.25)
    assert ann.order_size_crore("contract of Rs 1,250 crore and Rs 300 crore") == pytest.approx(1250)
    assert ann.order_size_crore("order worth USD 40 million") is None


def test_order_win_scores_more_for_a_bigger_order_and_never_exceeds_20():
    small = ann.classify("AAA", _ts("2026-12-09"), "Bagging/Receiving of orders/contracts", "AAA has bagged an order worth Rs 10 crore")
    big = ann.classify("BBB", _ts("2026-12-09"), "Bagging/Receiving of orders/contracts", "BBB has bagged an order worth Rs 2,400 crore")
    assert small.cls == big.cls == "order_win"
    assert big.points > small.points
    assert big.points <= ann.MAX_POINTS


@pytest.mark.parametrize("desc,text", [
    ("Outcome of Board Meeting", "Intimation of resignation of the Chief Financial Officer"),
    ("Updates", "SEBI order imposing penalty on the company"),
    ("Credit Rating", "Rating downgraded to BB from BBB"),
    ("Updates", "Initiation of corporate insolvency resolution process by NCLT"),
    ("Updates", "Resignation of the statutory auditors"),
])
def test_severe_negative_filings_veto_and_score_zero(desc, text):
    ev = ann.classify("ZZZ", _ts("2026-12-09"), desc, text)
    assert ev.veto and ev.points == 0.0


def test_results_without_a_summary_are_unknown_not_positive():
    ev = ann.classify("RES", _ts("2026-12-09"), "Outcome of Board Meeting", "Unaudited Financial Results for the quarter ended 30th September 2026")
    assert ev.cls == "results" and ev.points == 0.0 and not ev.veto


def test_timing_weight_after_close_beats_intraday_beats_old():
    after_close = ann.timing_weight(_ts("2026-12-09", "16:30"), SESSIONS)
    intraday = ann.timing_weight(_ts("2026-12-09", "11:00"), SESSIONS)
    pre_open_next_morning = ann.timing_weight(_ts("2026-12-10", "08:30"), SESSIONS)
    two_days = ann.timing_weight(_ts("2026-12-07", "11:00"), SESSIONS)
    assert after_close == pre_open_next_morning == 1.0
    assert 0 < two_days < intraday < after_close


def test_score_events_caps_at_20_and_a_veto_zeroes_the_stock():
    evs = [ann.classify("AAA", _ts("2026-12-09"), "Bagging/Receiving of orders/contracts", "bagged an order worth Rs 5,000 crore")] * 6
    df = ann.score_events(evs, SESSIONS)
    assert 0 < df.loc["AAA", "ann_points"] <= ann.MAX_POINTS
    evs.append(ann.classify("AAA", _ts("2026-12-09"), "Updates", "forensic audit ordered, fraud alleged"))
    df = ann.score_events(evs, SESSIONS)
    assert df.loc["AAA", "ann_points"] == 0.0 and bool(df.loc["AAA", "ann_veto"])


# ------------------------------------------------------------------ Marketaux (documented response shape; no live key was available)
def _article(sym="RELIANCE", sent=0.6, match=80.0, country="in", name="Reliance Industries Limited"):
    return {"uuid": "u1", "title": "Reliance wins big", "url": "https://x/y", "published_at": "2026-12-09T10:00:00.000000Z",
            "entities": [{"symbol": sym, "name": name, "exchange": "NSE", "country": country, "type": "equity", "match_score": match, "sentiment_score": sent}]}


def test_entity_sentiment_filters_to_indian_and_known_symbols():
    arts = [_article("RELIANCE.NS", 0.6), _article("RELIANCE", 0.2, 20.0), _article("TSLA", 0.9, country="us"), _article("NOPE", 0.9)]
    df = nws.entity_sentiment(arts, {"RELIANCE"})
    assert list(df.index) == ["RELIANCE"] and df.loc["RELIANCE", "news_n"] == 2
    assert df.loc["RELIANCE", "news_sentiment"] == pytest.approx((0.6 * 80 + 0.2 * 20) / 100, abs=1e-3)


def test_entity_sentiment_falls_back_to_company_name():
    df = nws.entity_sentiment([_article("RIL", 0.5, name="Reliance Industries Ltd.")], {"RELIANCE"}, {"RELIANCE": "Reliance Industries Ltd."})
    assert list(df.index) == ["RELIANCE"]


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._b, self.text = status, body, str(body)

    def json(self):
        return self._b


class _Http:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params)))
        return self.pages.pop(0)


def test_fetch_uses_documented_parameters_and_pages_until_short_page():
    page1 = _Resp(200, {"meta": {"found": 5, "returned": 3, "limit": 3, "page": 1}, "data": [_article()] * 3})
    page2 = _Resp(200, {"meta": {"found": 5, "returned": 2, "limit": 3, "page": 2}, "data": [_article()] * 2})
    http = _Http([page1, page2])
    out = nws.fetch_india_news("TOKEN", datetime(2026, 12, 9, 4, 0, tzinfo=timezone.utc), max_requests=10, session=http, pause=0)
    assert len(out) == 5 and len(http.calls) == 2
    url, params = http.calls[0]
    assert url == "https://api.marketaux.com/v1/news/all"
    assert params["countries"] == "in" and params["filter_entities"] == "true" and params["must_have_entities"] == "true"
    assert params["api_token"] == "TOKEN" and params["published_after"] == "2026-12-09T04:00" and params["page"] == 1
    assert http.calls[1][1]["page"] == 2


def test_fetch_raises_on_bad_token_but_keeps_results_when_the_budget_runs_out():
    with pytest.raises(nws.MarketauxError) as ei:
        nws.fetch_india_news("BAD", datetime.now(timezone.utc), session=_Http([_Resp(401, {"error": {"code": "invalid_api_token", "message": "bad"}})]), pause=0)
    assert ei.value.status == 401 and ei.value.code == "invalid_api_token"
    full = _Resp(200, {"meta": {"returned": 3, "limit": 3}, "data": [_article()] * 3})
    out = nws.fetch_india_news("T", datetime.now(timezone.utc), session=_Http([full, _Resp(402, {"error": {"code": "usage_limit_reached", "message": "x"}})]), pause=0)
    assert len(out) == 3


def test_token_is_read_from_env_file_without_exposing_other_lines(tmp_path, monkeypatch):
    monkeypatch.delenv("MARKETAUX_API_TOKEN", raising=False)
    f = tmp_path / "env.txt"
    f.write_text("ANGEL_PIN=1234\nmarketaux = abc123\nnewsapi=zzz\n", encoding="utf-8")
    assert nws.load_token(f) == "abc123"
    f.write_text("ANGEL_PIN=1234\n", encoding="utf-8")
    assert nws.load_token(f) is None
    f.write_text("ANGEL_PIN=1234\nmarketauxapi=xyz789\n", encoding="utf-8")      # the name the key was actually saved under on 2026-12-10
    assert nws.load_token(f) == "xyz789"


def test_news_points_need_positive_sentiment_and_grow_with_articles():
    assert nws.news_points(-0.5, 3) == 0 and nws.news_points(0.0, 3) == 0 and nws.news_points(0.9, 0) == 0
    assert nws.news_points(0.8, 1) < nws.news_points(0.8, 3) <= nws.MAX_POINTS


# ------------------------------------------------------------------ technicals
def _frames(n=300, seed=1, k=6):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    out = {}
    for i in range(k):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.018, n)))
        o = c * (1 + rng.normal(0, 0.004, n))
        h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.006, n)))
        l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.006, n)))
        out[f"S{i}"] = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": rng.integers(2e6, 6e6, n)}, index=idx)
    return out


def test_component_points_stay_inside_their_caps():
    p = tech.panels(_frames())
    c = tech.component_points(p)
    caps = {"momentum": tech.W_MOMENTUM, "volume": tech.W_VOLUME, "atr": tech.W_ATR, "trend": tech.W_TREND, "breakout": tech.W_BREAKOUT}
    for k, cap in caps.items():
        v = c[k].stack()
        assert v.min() >= -1e-9 and v.max() <= cap + 1e-9, k


def test_split_breaks_become_nan_and_tradable_gate_blocks_cheap_and_dead_names():
    fr = _frames()
    fr["S0"].iloc[200:, :4] *= 0.5                       # an unadjusted 2:1 break
    fr["S1"][["open", "high", "low", "close"]] = 20.0     # a Rs 20 stock
    p = tech.panels(fr)
    assert np.isnan(p["C"]["S0"].iloc[200]) and np.isnan(p["C"]["S0"].iloc[199])
    ok = tech.tradable(p)
    assert not ok["S1"].iloc[-1]


def test_sector_and_global_points_are_bounded_and_move_with_the_data():
    idx = pd.bdate_range("2026-11-01", periods=30)
    up = pd.Series(np.linspace(100, 110, 30), index=idx)
    flat = pd.Series(100.0, index=idx)
    series = {tech.MARKET_INDEX: flat, "^CNXIT": up, "^GSPC": up, "^IXIC": up, "^N225": up, "^HSI": up}
    sec, glb, _ = tech.sector_points(series, {"INFY": "Information Technology", "XYZ": "Unknown"}, ["INFY", "XYZ"], idx[-1])
    assert 0 <= sec.min() and sec.max() <= tech.W_SECTOR and 0 <= glb.min() and glb.max() <= tech.W_GLOBAL
    assert sec["INFY"] > sec["XYZ"]
    assert glb["INFY"] > tech.W_GLOBAL / 2


def test_weights_add_up_to_100():
    assert tech.W_MOMENTUM + tech.W_VOLUME + tech.W_ATR + tech.W_TREND + tech.W_BREAKOUT + tech.W_SECTOR + tech.W_GLOBAL + ann.MAX_POINTS + nws.MAX_POINTS == 100.0


def test_board_approval_is_not_a_regulatory_approval_and_buyback_needs_an_approval():
    board = ann.classify("AAA", _ts("2026-12-09"), "Outcome of Board Meeting", "AAA board approved the appointment of directors and the re-appointment of auditors")
    fda = ann.classify("BBB", _ts("2026-12-09"), "Updates", "BBB has received USFDA approval for its ANDA for a generic tablet")
    bb = ann.classify("CCC", _ts("2026-12-09"), "Outcome of Board Meeting", "The Board approved a buyback of equity shares up to Rs 200 crore")
    assert board.cls == "other" and board.points == 0.0
    assert fda.cls == "approval" and fda.points > 0
    assert bb.cls == "buyback" and bb.points > 0


def test_routine_boilerplate_does_not_veto():
    appt = ann.classify("BEML", _ts("2026-12-09"), "Appointment", "Appointment of a Director. He is not debarred by any SEBI order and has no inter-se relationship with other directors.")
    lodr = ann.classify("IDEA", _ts("2026-12-09"), "Action(s) taken or orders passed", "Disclosure under Regulation 30 of the SEBI (Listing Obligations and Disclosure Requirements) Regulations, 2015")
    gst = ann.classify("UTCEM", _ts("2026-12-09"), "Action(s) taken or orders passed", "Order passed by Deputy Commissioner of Commercial Taxes imposing penalty of Rs 12 lakh")
    big = ann.classify("XYZ", _ts("2026-12-09"), "Action(s) taken or orders passed", "Demand order of Rs 450 crore and penalty received from the tax authority")
    assert not appt.veto and not lodr.veto and not gst.veto
    assert big.veto
