"""News backfill: one request per day for India, weekly pages for the US; only stocks that were
liquid are kept; routine filings are skipped; an interrupted run resumes; an empty archive stops it."""

import datetime as dt
import re

import pytest

from jineeei.collectors import news
from jineeei.web import live


@pytest.fixture
def pdb(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=8, start=dt.date(2021, 1, 4))
    return conn


def _liquid(conn, market):
    return sorted(r[0] for r in conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = %s", (f"{market}_LIQ",)))  # fmt: skip


class FakeNse:
    def __init__(self, symbol, empty=False):
        self.symbol, self.empty, self.urls = symbol, empty, []

    def get(self, url, api=False):
        self.urls.append(url)
        a = re.search(r"from_date=(\d\d)-(\d\d)-(\d{4})", url)
        d = f"{a[3]}-{a[2]}-{a[1]}"
        rows = [] if self.empty else [
            {"symbol": self.symbol, "desc": "Order win worth Rs 500 crore", "sort_date": f"{d} 10:00:00"},
            {"symbol": "NOTLIQUID", "desc": "Board meeting outcome", "sort_date": f"{d} 11:00:00"},
            {"symbol": self.symbol, "desc": "Loss of share certificate", "sort_date": f"{d} 12:00:00"},
        ]  # fmt: skip

        class R:
            def json(self_):
                return rows

        return R()


def test_india_backfill_keeps_liquid_stocks_and_resumes(pdb):
    sym = _liquid(pdb, "IN")[0]
    start, end = dt.date(2026, 9, 28), dt.date(2026, 10, 2)  # Mon..Fri
    c = FakeNse(sym)
    out = news.backfill_in(pdb, c, start, end)
    assert out["requests"] == 5 and out["rows"] == 5 and out["stopped"] is None
    rows = pdb.execute(
        "SELECT DISTINCT symbol, headline FROM news_items WHERE market = 'IN'"
    ).fetchall()
    assert rows == [(sym, "Order win worth Rs 500 crore")]  # not-liquid and routine rows dropped
    again = news.backfill_in(pdb, FakeNse(sym), start, end + dt.timedelta(days=3))
    assert again["skipped"] == 5 and again["requests"] == 3  # only the new days are fetched


def test_india_backfill_stops_when_the_archive_is_empty(pdb):
    c = FakeNse(_liquid(pdb, "IN")[0], empty=True)
    out = news.backfill_in(pdb, c, dt.date(2026, 6, 1), dt.date(2026, 9, 30))
    # 2026-06-01 is a Monday: ten weekdays plus the weekend between them = 12 requests
    assert out["stopped"] and out["requests"] == 12 and out["rows"] == 0


def test_us_backfill_pages_through_each_week(pdb, monkeypatch):
    sym = _liquid(pdb, "US")[0]
    calls = []

    def fake(url, params):
        calls.append(dict(params))
        a = {"id": 1, "headline": "Raises guidance", "summary": "", "url": "https://x.example/1",
             "created_at": f"{params['start']}T14:00:00+00:00", "symbols": [sym, "ZZZZ"], "source": "benzinga"}  # fmt: skip
        b = {**a, "id": 2, "headline": "Other company news", "symbols": ["ZZZZ"]}
        if "page_token" not in params:
            return {"news": [a, b], "next_page_token": "p2"}
        return {"news": [{**a, "id": 3, "headline": "Analyst upgrade"}], "next_page_token": None}

    monkeypatch.setattr(live, "_alpaca", fake)
    out = news.backfill_us(pdb, dt.date(2026, 9, 7), dt.date(2026, 9, 20), pause=0)
    assert out["windows"] == 2 and out["requests"] == 4 and out["articles"] == 6
    assert {c["sort"] for c in calls} == {"asc"} and calls[0]["start"] == "2026-09-07"
    kept = pdb.execute("SELECT DISTINCT symbol, headline FROM news_items WHERE market = 'US' "
                       "ORDER BY headline").fetchall()  # fmt: skip
    assert kept == [
        (sym, "Analyst upgrade"),
        (sym, "Raises guidance"),
    ]  # only the liquid symbol, no others


def test_us_backfill_waits_out_a_rate_limit(pdb, monkeypatch):
    n = {"k": 0}

    def fake(url, params):
        n["k"] += 1
        if n["k"] == 1:
            raise live.LiveError("Alpaca rate limit reached.", "Wait a minute and retry.", 429)
        return {"news": [], "next_page_token": None}

    slept = []
    monkeypatch.setattr(live, "_alpaca", fake)
    monkeypatch.setattr(news.time, "sleep", slept.append)
    news.backfill_us(pdb, dt.date(2026, 9, 7), dt.date(2026, 9, 10), pause=0)
    assert 60 in slept and n["k"] == 2


def test_cli_registers_news_backfill_and_us_quarters():
    from jineeei.cli import build_parser, cmd_news_backfill

    a = build_parser().parse_args(["news-backfill", "--market", "US", "--months", "12"])
    assert a.fn is cmd_news_backfill and a.months == 12 and a.market == "US"
    assert (
        build_parser().parse_args(["fundamentals", "--market", "US", "--history", "14"]).history
        == 14
    )
