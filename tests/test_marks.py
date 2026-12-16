"""Marks engine, the new collectors' parsers, and the Prediction endpoints."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jineeei.collectors import news
from jineeei.collectors import nse_fundamentals as nf
from jineeei.collectors import sec_fundamentals as sec
from jineeei.research import data, marks


# ------------------------------------------------------------------ pure functions
def test_pct_and_peer_pct():
    assert marks.pct(pd.Series([3, 1, None, 2])).tolist()[:2] == [100.0, 0.0]
    v = pd.Series([1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 7], index=list("abcdefghijk"))
    g = pd.Series(["x"] * 5 + ["y"] * 5 + ["z"], index=v.index)
    p = marks.peer_pct(v, g)
    assert p["e"] == 100 and p["f"] == 0  # ranked within their own group
    assert 0 < p["k"] < 100  # group too small: ranked in the whole universe


def test_episodes_and_comeback():
    up = np.linspace(100, 120, 300)
    fall = np.linspace(120, 80, 60)  # -33%
    back = np.linspace(80, 130, 100)  # recovers the 120 peak
    slump = np.linspace(130, 90, 100)  # -31%, not recovered
    p = np.concatenate([up, fall, back, slump, np.full(100, 95.0)])
    eps = marks.episodes(p)
    assert len(eps) == 2 and eps[0]["recover_i"] is not None and eps[1]["recover_i"] is None
    v, seen = marks.comeback_at(p, eps, len(p) - 1)
    assert 0 < v < 1 and seen[0]["regained"] == 1.0 and 0 < seen[1]["regained"] < 0.2
    # point in time: before the second fall, the record is a single full recovery
    v_mid, seen_mid = marks.comeback_at(p, eps, 520)
    assert len(seen_mid) == 1 and v_mid == pytest.approx(1.0)
    assert marks.comeback_at(p, eps, 100) == (None, [])  # under 2 years of history
    assert marks.comeback_at(up.repeat(2), marks.episodes(up.repeat(2)), 599)[0] == 0.9


def test_prepare_handles_listing_gap():
    a = np.concatenate([np.full(50, np.nan), np.linspace(100, 70, 60), np.linspace(70, 110, 60)])
    _filled, first, eps = marks.prepare(a)
    assert first == 50 and eps[0]["peak_i"] >= 50 and eps[0]["recover_i"] is not None


def test_growth_guards():
    assert marks.growth(110, 100) == pytest.approx(0.1)
    assert marks.growth(50, -100) == pytest.approx(1.5)  # loss to profit counts as growth
    assert marks.growth(1000, 1) == 2.0  # capped
    assert marks.growth(5, 0) is None and marks.growth(None, 3) is None


# ------------------------------------------------------------------ parsers
def test_nse_quote_and_results_parsers():
    q = {"info": {"symbol": "ABC", "industry": "Refineries"},
         "metadata": {"pdSymbolPe": "24.5", "pdSectorPe": "18.1"},
         "securityInfo": {"issuedSize": 1000000},
         "priceInfo": {"lastPrice": 245.0},
         "industryInfo": {"macro": "Energy", "sector": "Oil Gas", "industry": "Petroleum",
                          "basicIndustry": "Refineries & Marketing"}}  # fmt: skip
    f = nf.parse_quote(q)
    assert (
        f["pe"] == 24.5
        and f["eps_ttm"] == pytest.approx(10.0)
        and f["basic_industry"].startswith("Refin")
    )
    r = nf.parse_results({"resCmpData": [
        {"re_to_dt": "30-SEP-2026", "re_from_dt": "01-JUL-2026", "re_net_sale": "1,200.5",
         "re_net_profit": "150", "re_dil_eps": "3.1", "re_broadcast_dt": "05-Nov-2026 17:01:00"},
        {"re_to_dt": "31-MAR-2026", "re_total_inc": "1000", "re_con_pro_loss": "-20"},
        {"re_to_dt": "bad"},
    ]})  # fmt: skip
    assert (
        len(r) == 2 and r[0]["revenue"] == 1200.5e5 and r[0]["available_on"] == dt.date(2026, 11, 5)
    )
    assert r[1]["net_profit"] == -20e5 and r[1]["available_on"] == dt.date(
        2026, 5, 30
    )  # year-end: +60 days


XBRL = """<?xml version="1.0"?>
<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
  xmlns:in-bse-shp="http://www.bseindia.com/xbrl/shp">
 <xbrli:context id="ShareholdingOfPromoterAndPromoterGroupI"><xbrli:entity><xbrli:segment>
   <xbrldi:explicitMember dimension="in-bse-shp:CategoryAxis">in-bse-shp:ShareholdingOfPromoterAndPromoterGroupMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity></xbrli:context>
 <xbrli:context id="InstitutionsForeignI"><xbrli:entity><xbrli:segment>
   <xbrldi:explicitMember dimension="in-bse-shp:CategoryAxis">in-bse-shp:InstitutionsForeignMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity></xbrli:context>
 <xbrli:context id="FPI1"><xbrli:entity><xbrli:segment>
   <xbrldi:explicitMember dimension="in-bse-shp:CategoryAxis">in-bse-shp:ForeignPortfolioInvestorCategoryOneMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity></xbrli:context>
 <xbrli:context id="InstitutionsDomesticI"><xbrli:entity><xbrli:segment>
   <xbrldi:explicitMember dimension="in-bse-shp:CategoryAxis">in-bse-shp:InstitutionsDomesticMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity></xbrli:context>
 <xbrli:context id="MutualFundsI"><xbrli:entity><xbrli:segment>
   <xbrldi:explicitMember dimension="in-bse-shp:CategoryAxis">in-bse-shp:MutualFundsOrUTIMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity></xbrli:context>
 <xbrli:context id="Holder1"><xbrli:entity><xbrli:segment>
   <xbrldi:explicitMember dimension="in-bse-shp:CategoryAxis">in-bse-shp:MutualFundsOrUTIMember</xbrldi:explicitMember>
   <xbrldi:typedMember dimension="in-bse-shp:DetailsOfShareholdersAxis">1</xbrldi:typedMember></xbrli:segment></xbrli:entity></xbrli:context>
 <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="ShareholdingOfPromoterAndPromoterGroupI">0.5012</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
 <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="InstitutionsForeignI">0.2210</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
 <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="FPI1">0.2100</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
 <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="InstitutionsDomesticI">0.1530</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
 <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="MutualFundsI">0.0910</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
 <in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares contextRef="Holder1">0.0400</in-bse-shp:ShareholdingAsAPercentageOfTotalNumberOfShares>
 <in-bse-shp:NumberOfSharesPledgedAsAPercentageOfTotalNumberOfShares contextRef="ShareholdingOfPromoterAndPromoterGroupI">0.9</in-bse-shp:NumberOfSharesPledgedAsAPercentageOfTotalNumberOfShares>
</xbrli:xbrl>"""


def test_shareholding_xbrl_and_master():
    c = nf.parse_shareholding_xbrl(XBRL)
    assert c["fii_pct"] == pytest.approx(22.10) and c["dii_pct"] == pytest.approx(15.30)
    assert c["mf_pct"] == pytest.approx(9.10) and c["promoter_pct"] == pytest.approx(50.12)
    m = nf.parse_holdings_master([
        {"date": "30-SEP-2026", "pr_and_prgrp": "50.12", "public_val": "49.88", "xbrl": "https://x/a.xml",
         "submissionDate": "15-OCT-2026"},
        {"date": "30-SEP-2026", "pr_and_prgrp": "50.10", "xbrl": "https://x/revised.xml", "submissionDate": "20-OCT-2026"},
        {"date": "30-JUN-2026", "pr_and_prgrp": "50.0"},
    ])  # fmt: skip
    assert [r["period_end"] for r in m] == [dt.date(2026, 9, 30), dt.date(2026, 6, 30)]
    assert m[0]["xbrl"].endswith("revised.xml")  # latest revision wins


def test_sec_quarter_helpers():
    assert sec.quarters_back(dt.date(2026, 10, 17), 3) == [(2026, 3), (2026, 2), (2026, 1)]
    assert sec.quarters_back(dt.date(2026, 2, 1), 2) == [(2025, 4), (2025, 3)]
    q = {(2025, i): {"val": 10.0 * i} for i in (1, 2, 3)}
    out = sec.build_quarters(q, {2025: {"val": 100.0}})
    assert out[(2025, 4)]["val"] == 40.0 and out[(2025, 4)]["derived"]
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        sec.SecClient("")


def test_a_january_year_end_company_keeps_its_own_quarter_ends_and_the_old_calendar_rows_are_replaced(conn):
    """MongoDB's year ends 31 January: its quarters end Apr / Jul / Oct / Jan, not Mar / Jun / Sep / Dec (PR C, 24 Nov 2026)."""
    frame = lambda end, start, v: {"val": v, "end": end, "start": start}
    q = {(2025, 1): frame("2025-04-30", "2025-02-01", 10.0), (2025, 2): frame("2025-07-31", "2025-05-01", 20.0), (2025, 3): frame("2025-10-31", "2025-08-01", 30.0)}
    annual = {2025: frame("2026-01-31", "2025-02-01", 100.0)}
    full = sec.build_quarters(dict(q), annual)
    assert full[(2025, 4)]["end"] == "2026-01-31" and full[(2025, 4)]["start"] == "2025-11-01" and full[(2025, 4)]["val"] == 40.0
    series = {"revenue": full, "net_profit": {}, "eps": {}}
    rows = sec.quarter_rows("MDB", series, sorted(full, reverse=True))
    assert [(r[2], r[4]) for r in rows] == [(dt.date(2026, 1, 31), dt.date(2025, 11, 1)), (dt.date(2025, 10, 31), dt.date(2025, 8, 1)),
                                           (dt.date(2025, 7, 31), dt.date(2025, 5, 1)), (dt.date(2025, 4, 30), dt.date(2025, 2, 1))]
    assert rows[0][8] == dt.date(2026, 1, 31) + dt.timedelta(days=75)  # the fourth quarter files within 75 days of its own end
    # a calendar-year company is unchanged
    cal = sec.quarter_rows("AAPL", {"revenue": {(2025, 1): {"val": 1.0}}, "net_profit": {}, "eps": {}}, [(2025, 1)])
    assert cal[0][2] == dt.date(2025, 3, 31) and cal[0][4] == dt.date(2025, 1, 1)
    # the earlier calendar-dated rows are removed once the right ones exist; a row nothing replaces stays
    old = [dt.date(2025, 3, 31), dt.date(2025, 6, 30), dt.date(2025, 9, 30), dt.date(2025, 12, 31), dt.date(2022, 6, 30)]
    assert sorted(sec.stale_calendar_dates(old, {r[2] for r in rows})) == sorted(old[:4])
    assert dt.date(2022, 6, 30) not in sec.stale_calendar_dates(old, {r[2] for r in rows})
    assert sec.stale_calendar_dates([dt.date(2025, 9, 30)], {dt.date(2025, 9, 30)}) == []


def test_news_store_skips_routine(conn):
    items = [{"time": "2026-10-15T11:00:00+05:30", "headline": "Closure of Trading Window", "symbol": "A"},
             {"time": "2026-10-15T12:00:00+05:30", "headline": "Order win worth Rs 500 crore", "symbol": "A"},
             {"time": "2026-10-15T12:00:00+05:30", "headline": "Order win worth Rs 500 crore", "symbol": "A"},
             {"time": "2026-10-15T13:00:00+00:00", "headline": "Beats estimates", "symbols": ["X", "Y"]}]  # fmt: skip
    assert news.store(conn, "IN", items[:3]) == 1  # routine filing skipped, duplicate merged
    assert news.store(conn, "US", items[3:], keep={"X"}) == 1


# ------------------------------------------------------------------ engine on synthetic data
@pytest.fixture
def mdb(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=30, n_us=30, start=dt.date(2021, 1, 4))
    populate_fundamentals(conn)
    return conn


def test_score_ranks_with_all_components(mdb):
    with data.research_connection(mdb.test_url) as rc:
        inp = marks.load(rc, "IN")
        r = marks.score(inp)
    n = len(inp["snap"])
    assert n >= 20 and len(r) == n and r["rank"].tolist() == list(range(1, n + 1))
    assert r["total"].between(0, 100).all() and r["coverage"].iloc[0] > 0.9
    assert set(r["scores"].iloc[0]) == set(marks.weights("IN"))
    losers = r.loc[r["detail"].map(lambda d: d["loss_making"])]
    assert len(losers) and (losers["scores"].map(lambda s: s["valuation"]) == 0).all()
    # weights matter: momentum alone ranks by momentum
    only = marks.score(inp, {"momentum": 1.0})
    mom = only["detail"].map(lambda d: d["momentum"])
    assert mom.iloc[0] == mom.max()
    with data.research_connection(mdb.test_url) as rc:
        us = marks.score(marks.load(rc, "US"))
    assert "fii" not in us["scores"].iloc[0]


def test_future_results_are_not_used(mdb):
    """A quarter whose results come out after the scoring date must not affect the score."""
    with data.research_connection(mdb.test_url) as rc:
        inp = marks.load(rc, "IN", dt.date(2026, 7, 15))  # Jun-2026 results available 9 Aug
    assert pd.to_datetime(inp["res"]["period_end"]).max() < pd.Timestamp("2026-06-30")


def test_backtest_and_store(mdb, monkeypatch, tmp_path):
    from jineeei import cli
    from jineeei.web import jobs

    with data.research_connection(mdb.test_url) as rc:
        px = data.prices("IN", dt.date(2022, 1, 1), dt.date(2026, 10, 16), universe="IN_LIQ",
                         history_days=400, conn=rc)  # fmt: skip
    bt = marks.backtest(px, marks.weights("IN"), reps=50)
    assert bt["ok"] and bt["months"] >= 12 and bt["band"][0] < bt["band"][1]
    assert set(bt["components"]) <= set(marks.PRICE_ONLY)
    monkeypatch.setenv("DATABASE_URL", mdb.test_url)
    monkeypatch.setattr(jobs, "REPORT_DIR", tmp_path)
    assert cli.main(["marks", "--market", "IN"]) == 0
    n = mdb.execute("SELECT count(*) FROM marks_daily WHERE market = 'IN'").fetchone()[0]
    assert n >= 20 and (tmp_path / "marks-backtest-IN.json").exists()


def test_prediction_endpoints(mdb, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", mdb.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    d = c.get("/api/prediction/IN").json()
    assert d["source"].startswith("computed now") and len(d["rows"]) >= 20
    assert {x["key"] for x in d["components"]} == set(marks.weights("IN"))
    top = d["rows"][0]["symbol"]
    s = c.get(f"/api/stock/IN/{top}/marks").json()
    assert s["rank"] == 1 and "sector_peers" in s and s["results"] and s["holdings"]
    r = c.get("/api/stock/IN/ZZZ/marks")
    assert r.status_code == 409 and r.json()["code"] == "no_data"


# ------------------------------------------------------------------ NSE refusals (Next.js site)
class _Resp:
    def __init__(self, payload=None, content=b"", status=200):
        self._p, self.content, self.status_code = payload, content or b"x", status
        self.text = content.decode() if isinstance(content, bytes) and content else ""

    def json(self):
        return self._p


def test_nse_client_gives_up_fast_on_refusal(monkeypatch):
    from jineeei import http

    calls = []

    class S:
        headers = None

        def get(self, url, timeout=None, headers=None):
            calls.append(url)
            return _Resp(status=403, content=b"<html>Access Denied</html>")

    c = http.NseClient(delay=0, retries=4)
    c.session = S()
    c._warm = True
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    with pytest.raises(http.NseForbidden):
        c.get("https://www.nseindia.com/api/quote-equity?symbol=X", api=True)
    api_calls = [u for u in calls if "/api/" in u]
    assert len(api_calls) == 2  # one refusal, a cookie refresh, one more try — not 4 with backoff


def test_parse_quote_nextapi_shape():
    j = {"equityResponse": [{"metaData": {"symbol": "ABC", "closePrice": 100.0},
                             "secInfo": {"pdSymbolPe": 20.0, "basicIndustry": "Cement"},
                             "tradeInfo": {"lastPrice": 101.0}}]}  # fmt: skip
    f = nf.parse_quote(j)
    assert f["pe"] == 20.0 and f["basic_industry"] == "Cement" and f["price"] in (100.0, 101.0)


def test_fundamentals_continue_when_quote_is_refused(conn):
    from jineeei.http import NseForbidden

    class FakeNse:
        def __init__(self):
            self.urls = []

        def get(self, url, api=False, xhr=False, referer=None):
            self.urls.append(url)
            if "GetQuoteApi" in url or "quote-equity" in url:
                raise NseForbidden("refused")
            if "results-comparision" in url:
                return _Resp({"resCmpData": [{"re_to_dt": "30-Jun-2026", "re_net_sale": "100",
                                              "re_net_profit": "10", "re_basic_eps": "1.5"}]})  # fmt: skip
            if "share-holdings-master" in url:
                return _Resp([{"date": "30-JUN-2026", "pr_and_prgrp": "55", "public_val": "45",
                               "xbrl": "https://nsearchives.nseindia.com/x.xml"}])  # fmt: skip
            if url.endswith(".xml"):
                return _Resp(content=XBRL.encode())
            return None  # industry lists: not published in this fake

    fake = FakeNse()
    syms = [f"S{i}" for i in range(12)]
    st = nf.collect(conn, fake, syms, history=1)
    assert st["pe"] == 0 and st["results"] == 12 and st["fii"] == 12
    quote_calls = sum("GetQuoteApi" in u or "quote-equity" in u for u in fake.urls)
    assert quote_calls == 10  # 5 tries per quote endpoint, then switched off for the run
    msg = conn.execute("SELECT message FROM ingest_runs WHERE collector = 'nse_fundamentals' "
                       "ORDER BY id DESC LIMIT 1").fetchone()[0]  # fmt: skip
    assert "switched off" in msg and "nse-probe" in msg


def test_ttm_eps_and_industry_fallback():
    res = pd.DataFrame({
        "symbol": ["A"] * 4 + ["B"] * 3, "consolidated": [False] * 7,
        "period_end": [dt.date(2026, 6, 30), dt.date(2026, 3, 31), dt.date(2025, 12, 31), dt.date(2025, 9, 30),
                       dt.date(2026, 6, 30), dt.date(2026, 3, 31), dt.date(2025, 12, 31)],
        "eps": [1.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0]})  # fmt: skip
    e = marks.ttm_eps_from_results(res, pd.Index(["A", "B"]))
    assert e["A"] == 10.0 and pd.isna(e["B"])
    syms = pd.Index([f"S{i}" for i in range(6)])
    g = marks._groups(pd.DataFrame(columns=["symbol", "industry", "sector", "basic_industry"]), syms, "IN",
                      pd.Series(["Banks"] * 5 + ["Cement"], index=syms))  # fmt: skip
    assert (g.iloc[:5] == "Banks").all() and g.iloc[5] == "whole market"


RESULTS_XBRL = """<?xml version="1.0"?>
<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
  xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/capmkt">
 <xbrli:context id="OneD"><xbrli:period><xbrli:startDate>2026-04-01</xbrli:startDate><xbrli:endDate>2026-06-30</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:context id="FourD"><xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:context id="OneD_Seg"><xbrli:entity><xbrli:segment><xbrldi:explicitMember dimension="x:SegAxis">x:RetailMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity>
   <xbrli:period><xbrli:startDate>2026-04-01</xbrli:startDate><xbrli:endDate>2026-06-30</xbrli:endDate></xbrli:period></xbrli:context>
 <in-capmkt:RevenueFromOperations contextRef="OneD_Seg">999</in-capmkt:RevenueFromOperations>
 <in-capmkt:RevenueFromOperations contextRef="OneD">2486000000000</in-capmkt:RevenueFromOperations>
 <in-capmkt:RevenueFromOperations contextRef="FourD">9000000000000</in-capmkt:RevenueFromOperations>
 <in-capmkt:ProfitLossForPeriod contextRef="OneD">300000000000</in-capmkt:ProfitLossForPeriod>
 <in-capmkt:ProfitOrLossAttributableToOwnersOfParent contextRef="OneD">265000000000</in-capmkt:ProfitOrLossAttributableToOwnersOfParent>
 <in-capmkt:BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations contextRef="OneD">19.6</in-capmkt:BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations>
 <in-capmkt:DilutedEarningsLossPerShareFromContinuingAndDiscontinuedOperations contextRef="OneD">19.5</in-capmkt:DilutedEarningsLossPerShareFromContinuingAndDiscontinuedOperations>
</xbrli:xbrl>"""


def test_results_filings_and_xbrl():
    fl = nf.parse_filings([
        {"consolidated": "Non-Consolidated", "cumulative": "Non-cumulative", "fromDate": "01-Apr-2026",
         "toDate": "30-Jun-2026", "broadCastDate": "18-Jul-2026 20:20:21", "xbrl": "https://x/INDAS_1.xml"},
        {"consolidated": "Consolidated", "cumulative": "Non-cumulative", "fromDate": "01-Apr-2026",
         "toDate": "30-Jun-2026", "broadCastDate": "18-Jul-2026 20:15:20", "xbrl": "https://x/INDAS_2.xml"},
        {"consolidated": "Consolidated", "cumulative": "Non-cumulative", "fromDate": "01-Jan-2026",
         "toDate": "31-Mar-2026", "broadCastDate": "25-Apr-2026 19:00:00", "xbrl": "https://x/INDAS_3.xml"},
        {"consolidated": "Consolidated", "cumulative": "Cumulative", "toDate": "31-Mar-2026", "xbrl": "https://x/4.xml"},
        {"consolidated": "Consolidated", "toDate": "31-Dec-2025", "xbrl": "-"},
    ])  # fmt: skip
    assert [(r["period_end"], r["consolidated"]) for r in fl] == [
        (dt.date(2026, 6, 30), False), (dt.date(2026, 6, 30), True), (dt.date(2026, 3, 31), True)]  # fmt: skip
    assert fl[1]["filed_on"] == dt.date(2026, 7, 18)
    q = nf.parse_results_xbrl(RESULTS_XBRL, dt.date(2026, 6, 30))
    assert q["revenue"] == 2486000000000 and q["net_profit"] == 265000000000  # owners' share
    assert q["eps"] == 19.5 and q["period_start"] == dt.date(2026, 4, 1)
    assert nf.parse_results_xbrl(RESULTS_XBRL, dt.date(2025, 12, 31)) == {}


def test_probe_runs_every_section():
    """nse-probe must never crash: it is the tool for diagnosing NSE changes."""
    from jineeei.http import NseForbidden

    class FakeNse:
        def get(self, url, api=False, xhr=False, referer=None):
            if "quote-equity" in url:
                raise NseForbidden("refused")
            if "GetQuoteApi" in url:
                return _Resp({"equityResponse": [{"secInfo": {"pdSymbolPe": "18.6", "basicIndustry": "Refineries"},
                                                  "metaData": {"closePrice": 1211.2}}]})  # fmt: skip
            if "corporates-financial-results" in url:
                return _Resp([{"consolidated": "Consolidated", "cumulative": "Non-cumulative",
                               "toDate": "30-Jun-2026", "fromDate": "01-Apr-2026",
                               "xbrl": "https://nsearchives.nseindia.com/INDAS_1.xml"}])  # fmt: skip
            if "INDAS_" in url:
                return _Resp(content=RESULTS_XBRL.encode())
            if "results-comparision" in url:
                return _Resp({"resCmpData": []})
            if "share-holdings-master" in url:
                return _Resp(
                    [{"date": "30-JUN-2026", "xbrl": "https://nsearchives.nseindia.com/SHP_1.xml"}]
                )
            if "SHP_" in url:
                return _Resp(content=XBRL.encode())
            return None

    out = nf.probe(FakeNse(), "RELIANCE")
    for section in (
        "quote 1",
        "quote 2",
        "integrated filing",
        "results filings",
        "results xbrl",
        "results (old)",
        "holdings",
        "xbrl",
    ):
        assert f"== {section}" in out, section
    assert (
        "FAILED: NseForbidden" in out
        and '"revenue": 2486000000000' in out
        and '"fii_pct": 22.1' in out
    )


def test_discover_lists_api_addresses_from_page_scripts():
    class R:
        def __init__(self, t):
            self.text, self.content = t, t.encode()

    class C:
        def get(self, url, api=False, **k):
            if url.endswith(".js"):
                return R('fetch("/api/integrated-filing-results?index=equities&symbol="+s)')
            return R(
                '<html><script src="/_next/static/chunks/app.js"></script>"/api/marketStatus"</html>'
            )

    out = nf.discover(C())
    assert "/api/integrated-filing-results?index=equities&symbol=" in out.split("all")[0]
    assert "/api/marketStatus" in out


# Integrated Filing list rows, shaped as NSE returned them for INFY (2026); the last two are made
# up to cover a revision and NSE's empty-XBRL placeholder.
INTEGRATED_LIST = {"data": [
    {"symbol": "INFY", "type": "Integrated Filing- Governance", "qe_Date": "30-JUN-2026",
     "consolidated": None, "broadcast_Date": "23-Jul-2026 20:30:01",
     "xbrl": "https://nsearchives.nseindia.com/corporate/xbrl/INTEGRATED_FILING_GOVERNANCE_1.xml"},
    {"symbol": "INFY", "type": "Integrated Filing- Financials", "type_Sub": "Original",
     "qe_Date": "30-JUN-2026", "consolidated": "Standalone", "audited": "Audited",
     "broadcast_Date": "23-Jul-2026 17:41:05", "creation_Date": "23-Jul-2026 17:41:19",
     "pdf_attach": "https://nsearchives.nseindia.com/corporate/null",
     "xbrl": "https://nsearchives.nseindia.com/corporate/xbrl/INTEGRATED_FILING_INDAS_S1.xml"},
    {"symbol": "INFY", "type": "Integrated Filing- Financials", "type_Sub": "Original",
     "qe_Date": "30-JUN-2026", "consolidated": "Consolidated", "audited": "Audited",
     "broadcast_Date": "23-Jul-2026 17:40:57", "creation_Date": "23-Jul-2026 17:44:46",
     "xbrl": "https://nsearchives.nseindia.com/corporate/xbrl/INTEGRATED_FILING_INDAS_C1.xml"},
    {"symbol": "INFY", "type": "Integrated Filing- Financials", "type_Sub": "Revised",
     "qe_Date": "30-JUN-2026", "consolidated": "Consolidated",
     "broadcast_Date": "29-Jul-2026 11:00:00", "creation_Date": "29-Jul-2026 11:00:00",
     "xbrl": "https://nsearchives.nseindia.com/corporate/xbrl/INTEGRATED_FILING_INDAS_C1R.xml"},
    {"symbol": "INFY", "type": "Integrated Filing- Financials", "qe_Date": "31-MAR-2026",
     "consolidated": "Consolidated", "broadcast_Date": "23-Apr-2026 20:47:44",
     "xbrl": "https://nsearchives.nseindia.com/corporate/xbrl/-"},
], "size": 5, "page": 1, "totalCount": 5}  # fmt: skip

FIXTURES = Path(__file__).parent / "fixtures" / "nse_integrated"


def test_integrated_filing_list():
    fl = nf.parse_integrated_filings(INTEGRATED_LIST)
    assert [(r["period_end"], r["consolidated"]) for r in fl] == [
        (dt.date(2026, 6, 30), True), (dt.date(2026, 6, 30), False)]  # fmt: skip
    cons = fl[0]
    assert cons["xbrl"].endswith("C1R.xml")  # the revision's figures...
    assert cons["filed_on"] == dt.date(2026, 7, 23)  # ...dated when the result first came out


@pytest.mark.parametrize(
    ("name", "revenue", "profit", "eps"),
    [
        # figures as filed; banks: interest earned and profit after minority interest;
        # insurers: premium (not investment income) and the shareholders' account profit
        ("INFY_Q1FY27_consolidated.xml", 482110000000, 77690000000, 19.17),
        ("HDFCBANK_Q1FY27_consolidated.xml", 905753300000, 192447100000, 12.47),
        ("SBILIFE_Q1FY27_standalone.xml", 200782091000, 7249331000, 7.22),
        ("ICICIGI_Q1FY27_standalone.xml", 59500400000, 4031700000, 8.08),
    ],
)
def test_results_xbrl_from_real_integrated_filings(name, revenue, profit, eps):
    q = nf.parse_results_xbrl((FIXTURES / name).read_bytes(), dt.date(2026, 6, 30))
    assert (q["revenue"], q["net_profit"], q["eps"]) == (revenue, profit, eps)
    assert q["period_start"] == dt.date(2026, 4, 1)


def test_zero_owners_share_does_not_hide_the_profit():
    """SSWL files the owners' share as 0 and the profit under ProfitLossForPeriod (Rs 116.9 cr)."""
    q = nf.parse_results_xbrl((FIXTURES / "SSWL_Q2FY27_consolidated.xml").read_bytes(), dt.date(2026, 9, 30))
    assert (q["revenue"], q["net_profit"], q["eps"]) == (19299215000, 1169467000, 7.42)
    # owners' share 0 with a minority share filed: total less minority
    facts = {"ProfitLossForPeriod": 100.0, "ProfitOrLossAttributableToOwnersOfParent": 0.0,
             "ProfitOrLossAttributableToNonControllingInterests": 10.0}  # fmt: skip
    assert nf._pick_profit(facts) == 90.0
    assert nf._pick_profit({"ProfitLossForPeriod": 0.0, "ProfitOrLossAttributableToOwnersOfParent": 0.0}) == 0.0
    assert nf._pick_profit({"Income": 5.0}) is None
    # the old results feed: a 0 under the first key must not hide the figure under the next
    row = nf.parse_results([{"re_to_dt": "30-SEP-2025", "re_net_sale": "100", "re_net_profit": "0.00",
                             "re_pro_loss_aft_tax": "35.2"}])[0]  # fmt: skip
    assert row["net_profit"] == 35.2 * nf.LAKH


def test_stored_zero_profit_is_read_again(conn):
    """Quarters stored with a 0 profit by the older parser are fetched again and corrected."""
    listing = {"data": [{"symbol": "SSWL", "qe_Date": "30-SEP-2026", "consolidated": "Consolidated",
                         "type": "Integrated Filing- Financials", "type_Sub": "Original",
                         "broadcast_Date": "23-Oct-2026 18:58:08", "xbrl": "https://x/SSWL_C.xml"}]}  # fmt: skip

    class FakeNse:
        def get(self, url, api=False, xhr=False, referer=None):
            if "integrated-filing-results" in url:
                return _Resp(listing)
            if url.endswith("SSWL_C.xml"):
                return _Resp(content=(FIXTURES / "SSWL_Q2FY27_consolidated.xml").read_bytes())
            if "corporates-financial-results" in url or "results-comparision" in url:
                return _Resp([])
            return None

    conn.execute(
        "INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, eps, "
        "available_on, source) VALUES ('IN', 'SSWL', '2026-09-30', true, 19299215000, 0, 7.42, "
        "'2026-10-23', 'nse_integrated')")  # fmt: skip
    nf.collect(conn, FakeNse(), ["SSWL"], history=1)
    assert conn.execute("SELECT net_profit FROM quarterly_results WHERE symbol = 'SSWL'").fetchone()[0] == 1169467000


def test_collect_reads_integrated_filing(conn):
    """Current quarters come from Integrated Filing; the old feeds are asked only for history."""

    class FakeNse:
        def __init__(self):
            self.urls, self.referers = [], {}

        def get(self, url, api=False, xhr=False, referer=None):
            self.urls.append(url)
            self.referers[url] = referer
            if "integrated-filing-results" in url:
                return _Resp(INTEGRATED_LIST)
            if url.endswith("C1R.xml"):
                return _Resp(content=(FIXTURES / "INFY_Q1FY27_consolidated.xml").read_bytes())
            if "corporates-financial-results" in url or "results-comparision" in url:
                return _Resp([])
            return None

    fake = FakeNse()
    nf.collect(conn, fake, ["INFY"], history=1)
    row = conn.execute(
        "SELECT period_end, consolidated, revenue, net_profit, eps::float, available_on, source "
        "FROM quarterly_results WHERE symbol = 'INFY'").fetchone()  # fmt: skip
    assert row == (dt.date(2026, 6, 30), True, 482110000000, 77690000000, 19.17,
                   dt.date(2026, 7, 23), "nse_integrated")  # fmt: skip
    integ = next(u for u in fake.urls if "integrated-filing-results" in u)
    assert "symbol=INFY" in integ and "Financials" in integ
    assert fake.referers[integ].endswith("corporate-integrated-filing")
    assert not any(u.endswith("C1.xml") for u in fake.urls)  # superseded by the revision


def test_client_fails_fast_once_nse_stops_answering(monkeypatch):
    import requests

    from jineeei import http

    c = http.NseClient(delay=0, retries=4)
    calls = []

    def timeout(url, **k):
        calls.append(url)
        raise requests.ReadTimeout("read timed out")

    monkeypatch.setattr(c.session, "get", timeout)
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    for n in (4, 4, 1, 1):  # full retries until two requests in a row got no answer
        before = len(calls)
        with pytest.raises(http.NseStalled):
            c.get("https://nsearchives.nseindia.com/x.xml")
        assert len(calls) - before == n
    assert c.stalled == 4
    c.reset()
    monkeypatch.setattr(c.session, "get", lambda url, **k: _Resp(content=b"ok"))
    assert c.get("https://nsearchives.nseindia.com/x.xml") is not None and c.stalled == 0


def test_collect_pauses_stops_and_resumes_when_nse_stalls(conn, monkeypatch):
    from jineeei.http import NseStalled

    syms = [f"S{i}" for i in range(6)]
    monkeypatch.setattr(nf, "liquid_symbols", lambda c, limit=None: syms)

    class FakeNse:
        def __init__(self, answer_for):
            self.stalled, self.resets, self.answer_for = 0, 0, answer_for

        def reset(self):
            self.resets += 1

        def get(self, url, api=False, xhr=False, referer=None):
            if not any(f"symbol={s}" in url for s in self.answer_for) and "symbol=" in url:
                self.stalled += 1
                raise NseStalled("no answer")
            self.stalled = 0
            if "GetQuoteApi" in url:
                return _Resp({"equityResponse": [{"secInfo": {"pdSymbolPe": "20", "basicIndustry": "Cement"},
                                                  "metaData": {"closePrice": 100}}]})  # fmt: skip
            return None

    first = FakeNse(answer_for=syms[:3])  # NSE stops answering at the 4th symbol
    st = nf.collect(conn, first, history=0, cool_down=0)
    assert st["done"] == 3 and st["pe"] == 3 and first.resets == 2  # two cool-downs, then stop
    msg = conn.execute("SELECT message FROM ingest_runs WHERE collector = 'nse_fundamentals' "
                       "ORDER BY id DESC LIMIT 1").fetchone()[0]  # fmt: skip
    assert msg.startswith("NSE stopped answering") and "after 3 of 6" in msg

    again = FakeNse(answer_for=syms)  # later: NSE answers again
    st = nf.collect(conn, again, history=0, cool_down=0)
    assert st["skipped_today"] == 3 and st["done"] == 3 and st["pe"] == 3


def test_alpaca_news_time_is_the_articles_own_time():
    from jineeei.web import live

    a = {"headline": "H", "created_at": "2026-11-20T14:31:05Z", "updated_at": "2026-11-20T18:02:00Z",
         "symbols": ["AAPL"], "url": "https://example.com/x"}
    assert live.alpaca_item(a)["time"].startswith("2026-11-20T14:31:05")  # a later update never moves it
    b = {"headline": "H", "created_at": "2026-11-20T18:02:00Z", "updated_at": "2026-11-20T14:31:05Z"}
    assert live.alpaca_item(b)["time"].startswith("2026-11-20T14:31:05")
    assert live.alpaca_item({"headline": "H"}) is None
    assert live.alpaca_item({"created_at": "2026-11-20T14:31:05Z"}) is None
