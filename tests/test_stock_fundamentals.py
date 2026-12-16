"""Stock Overview "Results & valuation": 8 quarters with growth, EPS, P/E and where the P/E sits
against peers. Built from stored data only."""

import datetime as dt

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from jineeei.research import data
from jineeei.web import services
from jineeei.web.server import create_app

# ten quarters, newest first: (period_end, revenue, net_profit, eps)
QUARTERS = [
    (dt.date(2026, 6, 30), 1200.0, 240.0, 12.0), (dt.date(2026, 3, 31), 1100.0, 200.0, 10.0),
    (dt.date(2025, 12, 31), 1000.0, 180.0, 9.0), (dt.date(2025, 9, 30), 1000.0, 160.0, 8.0),
    (dt.date(2025, 6, 30), 1000.0, 120.0, 6.0), (dt.date(2025, 3, 31), 900.0, -30.0, -1.5),
    (dt.date(2024, 12, 31), 900.0, 100.0, 5.0), (dt.date(2024, 9, 30), 800.0, 90.0, 4.5),
    (dt.date(2024, 6, 30), 800.0, 80.0, 4.0), (dt.date(2024, 3, 31), 700.0, 70.0, 3.5),
]  # fmt: skip


def _svc(fdb, m, sym):
    """The service the way the app calls it: on the research connection (floats, read-only)."""
    with data.research_connection(fdb.test_url) as rc:
        return services.stock_fundamentals(rc, m, sym)


@pytest.fixture
def fdb(conn, monkeypatch, tmp_path):
    from synthetic import populate, populate_fundamentals

    from jineeei import cli
    from jineeei.web import jobs

    populate(conn, n_in=30, n_us=10, start=dt.date(2021, 1, 4))
    populate_fundamentals(conn)
    sym = conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 1"
    ).fetchone()[0]
    conn.execute("DELETE FROM quarterly_results WHERE market = 'IN' AND symbol = %s", (sym,))
    for pe_end, rev, npf, eps in QUARTERS:
        conn.execute(
            "INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, "
            "eps, available_on, source) VALUES ('IN', %s, %s, TRUE, %s, %s, %s, %s, 'test')",
            (sym, pe_end, rev, npf, eps, pe_end + dt.timedelta(days=40)),
        )
    conn.commit()
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setattr(jobs, "REPORT_DIR", tmp_path)
    assert cli.main(["marks", "--market", "IN"]) == 0
    services.CACHE.clear()
    conn.sym = sym
    return conn


def test_eight_quarters_with_growth_and_ttm_eps(fdb):
    d = _svc(fdb, "IN", fdb.sym)
    assert d["found"] and d["statement"] == "consolidated" and d["stored_quarters"] == 10
    q = d["quarters"]
    assert (
        len(q) == 8 and q[0]["period_end"] == "2026-06-30" and q[-1]["period_end"] == "2024-09-30"
    )
    top = q[0]
    assert top["rev_yoy"] == pytest.approx(0.2) and top["rev_qoq"] == pytest.approx(1200 / 1100 - 1)
    assert top["np_yoy"] == pytest.approx(1.0) and top["eps_yoy"] == pytest.approx(1.0)
    assert top["margin"] == pytest.approx(0.2)
    # growth off a loss is not shown (a % of a negative base misleads); off a profit it is
    jun, mar25 = q[4], q[5]
    assert jun["period_end"] == "2025-06-30" and jun["np_yoy"] == pytest.approx(0.5)
    assert jun["np_qoq"] is None and jun["np_qoq_why"] == "n/m: loss in the base quarter"  # the quarter before (Mar 2025) was a loss
    # a profit that turns into a loss is "n/m" too (the sign flips: -130% would mislead); the margin change is shown instead
    assert mar25["net_profit"] == -30.0 and mar25["np_qoq"] is None and mar25["np_qoq_why"] == "n/m: loss this quarter"
    assert mar25["margin_chg_qoq"] == pytest.approx(-30 / 900 - 100 / 900)
    # the year-ago quarter is looked up beyond the 8 shown (Mar 2024 is the 10th stored)
    assert mar25["rev_yoy"] == pytest.approx(900 / 700 - 1) and q[-1]["rev_yoy"] is None
    t = d["ttm"]
    assert t["eps"] == pytest.approx(12 + 10 + 9 + 8) and t["eps_prev"] == pytest.approx(
        6 - 1.5 + 5 + 4.5
    )
    assert t["eps_growth"] == pytest.approx(39 / 14 - 1) and t["to"] == "2026-06-30"
    assert t["profitable_quarters"] == 4 and t["margin"] == pytest.approx(780 / 4300)


def test_share_price_at_each_quarter_end_and_reaction_to_results(fdb):
    d = _svc(fdb, "IN", fdb.sym)
    q = d["quarters"]
    with data.research_connection(fdb.test_url) as rc:
        px = data.prices(
            "IN", dt.date(2025, 1, 1), dt.date(2026, 10, 30), symbols=[fdb.sym], conn=rc
        )
    px = px.set_index(pd.to_datetime(px["trade_date"]))["adj_close"].astype(float)
    last = lambda day: px[px.index <= pd.Timestamp(day)].iloc[-1]
    assert q[0]["price"] == pytest.approx(last(dt.date(2026, 6, 30)))
    assert q[1]["price_qoq"] == pytest.approx(q[1]["price"] / last(dt.date(2025, 12, 31)) - 1)
    after = px[
        px.index >= pd.Timestamp(dt.date(2026, 8, 9))
    ]  # filed 9 Aug 2026 (a Sunday): first session is Monday
    before = px[px.index < pd.Timestamp(dt.date(2026, 8, 9))].iloc[-1]
    assert q[0]["react_5d"] == pytest.approx(after.iloc[4] / before - 1)
    assert all(x["price"] is not None for x in q)


def test_pe_is_price_over_ttm_eps_and_compared_with_peers(fdb):
    d = _svc(fdb, "IN", fdb.sym)
    v, pr = d["valuation"], d["peers"]
    assert v["price"] and v["pe"] == pytest.approx(v["price"] / 39.0)
    assert v["pe_source"].startswith("price") and not v["loss_making"]
    assert pr is not None and pr["my_pe"] is not None and pr["group"]
    if pr["median_pe"]:
        assert pr["premium"] == pytest.approx(pr["my_pe"] / pr["median_pe"] - 1)
        assert 0 <= pr["cheaper_than"] <= 1
    assert d["marks"]["rank"] >= 1 and d["marks"]["of"] >= 20 and d["marks_as_of"]
    assert d["sector_peers"]["rows"] and d["holding"]["promoter"] == 50.0
    if pr["group"] != "whole market":  # "Same industry" lists the very peers the P/E comparison uses, not the broad sector
        assert d["sector_peers"]["sector"] == pr["group"]
    from pathlib import Path

    js = (Path(__file__).parent.parent / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    assert "1 - pr.cheaper_than" not in js and "pctPlain(pr.cheaper_than" in js  # cheaper_than is already the share of dearer peers


def test_loss_making_stock_has_no_pe(fdb):
    fdb.execute(
        "UPDATE quarterly_results SET eps = -2, net_profit = -20 WHERE market = 'IN' AND symbol = %s "
        "AND period_end >= '2025-09-30'", (fdb.sym,))  # fmt: skip
    fdb.commit()
    v = _svc(fdb, "IN", fdb.sym)["valuation"]
    assert v["loss_making"] and v["pe"] is None


def test_missing_quarter_gives_no_growth_and_few_quarters_still_work(fdb):
    fdb.execute("DELETE FROM quarterly_results WHERE market = 'IN' AND symbol = %s AND period_end = '2026-03-31'", (fdb.sym,))  # fmt: skip
    fdb.commit()
    d = _svc(fdb, "IN", fdb.sym)
    top = d["quarters"][0]
    assert top["rev_qoq"] is None and top["rev_yoy"] == pytest.approx(0.2)  # no quarter before it
    assert d["ttm"]["eps"] is None  # the last four stored quarters are not consecutive
    assert (
        d["valuation"]["pe"] is not None or d["valuation"]["quote_pe"] is None
    )  # falls back, no crash
    # a stock with no results at all still answers
    us = _svc(fdb, "US", "US000")
    assert us["found"] is True or us == {"found": False}


def test_endpoint(fdb):
    client = TestClient(create_app())
    r = client.get(f"/api/stock/IN/{fdb.sym}/fundamentals")
    assert r.status_code == 200 and len(r.json()["quarters"]) == 8
    assert isinstance(r.json()["quarters"][0]["net_profit"], float)
    assert client.get("/api/stock/IN/NOPE/fundamentals").status_code == 404
    assert client.get("/api/stock/XX/ABC/fundamentals").status_code == 404


def test_price_five_sessions_after_results_uses_the_release_date_the_results_card_shows(fdb):
    """The quarter table measured from `available_on` (period end + 40 days) while the results card used the real release date (PR C)."""
    real = dt.date(2026, 8, 5)  # a Wednesday, 36 days after the quarter ended; the stored available_on is only the 45-day deadline (14 Aug)
    fdb.execute("UPDATE quarterly_results SET available_on = period_end + 45 WHERE market = 'IN' AND symbol = %s AND period_end = '2026-06-30'", (fdb.sym,))
    fdb.execute("INSERT INTO event_dates (market, symbol, event_date, kind, source) VALUES ('IN', %s, %s, 'results', 'test')", (fdb.sym, real))
    fdb.commit()
    services.CACHE.clear()
    q = _svc(fdb, "IN", fdb.sym)["quarters"][0]
    with data.research_connection(fdb.test_url) as rc:
        qt, _ = services._results_quarter_table(rc, "IN", fdb.sym)
        px = data.prices("IN", dt.date(2025, 1, 1), dt.date(2026, 10, 30), symbols=[fdb.sym], conn=rc)
    row = qt.loc[qt["period_end"] == pd.Timestamp(dt.date(2026, 6, 30))].iloc[0]
    assert pd.Timestamp(row["filing_date"]).date() == real and bool(row["date_real"])  # what the results card shows
    assert q["released"] == real.isoformat() and q["released_real"] is True
    px = px.set_index(pd.to_datetime(px["trade_date"]))["adj_close"].astype(float)
    after = px[px.index >= pd.Timestamp(real)]
    before = px[px.index < pd.Timestamp(real)].iloc[-1]
    assert q["react_5d"] == pytest.approx(after.iloc[4] / before - 1)


def test_us_peers_come_from_the_four_digit_sic_industry_not_the_two_digit_sector(conn):
    """MongoDB (SIC 7372) was compared with Microsoft, Alphabet and Meta through the two-digit sector "SIC 73"."""
    from jineeei.research import marks

    rows = [("MDB", "SIC 73", "Services-Prepackaged Software"), ("CRM", "SIC 73", "Services-Prepackaged Software"),
            ("NOW", "SIC 73", "Services-Prepackaged Software"), ("PLTR", "SIC 73", "Services-Prepackaged Software"),
            ("META", "SIC 73", "Services-Computer Programming, Data Processing, Etc."), ("GOOGL", "SIC 73", "Services-Computer Programming, Data Processing, Etc."),
            ("ODD", "SIC 99", "Lone Industry")]  # fmt: skip
    for sym, sec, ind in rows:
        conn.execute("INSERT INTO fundamentals (market, symbol, as_of, sector, industry, source) VALUES ('US', %s, '2026-11-20', %s, %s, 'test')", (sym, sec, ind))
    conn.commit()
    assert marks.peer_level(conn, "US", "MDB") == ("industry", "Services-Prepackaged Software")
    assert marks.peer_level(conn, "US", "META") == ("sector", "SIC 73")  # only two share its industry: fall back to the sector
    assert marks.peer_level(conn, "US", "ODD") == ("sector", "SIC 99")
    assert marks.peer_level(conn, "US", "NOPE") is None


def test_the_peer_percentile_text_is_not_inverted():
    js = (__import__("pathlib").Path(__file__).parent.parent / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    assert "cheaper than ${fmt.pctPlain(pr.cheaper_than, 0)} of peers" in js and "1 - pr.cheaper_than" not in js


def test_a_cached_forward_pe_is_shown_next_to_the_gaap_pe_and_nothing_is_fetched(fdb):
    import json

    from jineeei.web import live

    us = fdb.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'US_LIQ' ORDER BY rank LIMIT 1").fetchone()[0]
    assert _svc(fdb, "US", us)["valuation"]["forward_pe"] is None  # nothing cached: no number, and no request (the key has 25 calls a day)
    p = live.CACHE_DIR / "av_overview" / f"{us}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"Symbol": us, "ForwardPE": "38.5", "PERatio": "440"}))
    v = _svc(fdb, "US", us)["valuation"]
    assert v["forward_pe"] == 38.5 and "Alpha Vantage" in v["forward_pe_source"]
    p.write_text(json.dumps({"Symbol": us, "ForwardPE": "-"}))
    assert _svc(fdb, "US", us)["valuation"]["forward_pe"] is None  # "-" or negative is not a P/E
    assert _svc(fdb, "IN", fdb.sym)["valuation"]["forward_pe"] is None  # India: not a US feed


def test_an_unusual_day_gets_the_stored_news_and_results_that_fit_it(fdb):
    """"Likely cause" was blank even where stored news existed (the CEO exit of 28 Sep, -18%): the live feed no longer lists it."""
    days = pd.bdate_range("2026-09-21", "2026-10-02")
    px = pd.DataFrame({"trade_date": days})
    mon = dt.date(2026, 9, 28)  # an unusual Monday
    for hh, mm, head, kind in ((4, 0, "CEO resigns with immediate effect", "news"),  # 09:30 IST on the day: before the close, moves it
                               (11, 0, "Board meeting intimation", "filing"),  # 16:30 IST on the Friday: after the previous close, moves Monday
                               (11, 30, "Analyst initiates coverage", "news"),  # 17:00 IST on the day: after the close, moves Tuesday
                               (10, 0, "Old story", "news")):  # fmt: skip
        day = mon - dt.timedelta(days=3) if head.startswith("Board") else mon if head != "Old story" else mon - dt.timedelta(days=9)
        fdb.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, url, source, kind) VALUES (%s, 'IN', %s, %s, %s, 'https://x.test/a', 'test', %s)",
                    (f"id-{head}", fdb.sym, dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=dt.UTC), head, kind))
    fdb.commit()
    rows = [{"date": mon.isoformat(), "ret": -0.18}, {"date": "2026-10-01", "ret": 0.01}]
    with data.research_connection(fdb.test_url) as rc:
        out = services.unusual_causes(rc, "IN", fdb.sym, rows, px)
    texts = [c["text"] for c in out[0]["causes"]]
    assert texts == ["Board meeting intimation", "CEO resigns with immediate effect"]  # filings before the other headlines, two at most
    assert all(c["url"] == "https://x.test/a" for c in out[0]["causes"])
    assert "Analyst initiates coverage" not in texts and "Old story" not in texts
    assert out[1]["causes"] == []  # a quiet day with nothing stored stays blank
    js = (__import__("pathlib").Path(__file__).parent.parent / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    assert "r.causes" in js and 'data-cause="${esc(r.date)}"' in js  # the page shows the stored causes and keeps the live-feed fallback


def test_a_results_release_is_a_cause_of_the_unusual_day_around_it(fdb):
    days = pd.bdate_range("2026-08-03", "2026-08-14")
    px = pd.DataFrame({"trade_date": days})
    rows = [{"date": "2026-08-10", "ret": 0.09}]  # the June quarter was filed on Sunday 9 Aug (stored available_on)
    with data.research_connection(fdb.test_url) as rc:
        out = services.unusual_causes(rc, "IN", fdb.sym, rows, px)
    c = out[0]["causes"]
    assert c and c[0]["kind"] == "results" and "Jun 2026" in c[0]["text"] and "09 Aug" in c[0]["text"]
