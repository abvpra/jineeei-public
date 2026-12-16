"""Good / bad news and day-before-event parts of the Marks: the keyword reader, event dates, the
deduction arithmetic, and that the test and the what-if panel treat them the same way."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import data, events, marks, news_sentiment, predict_eval

PRICE_W = {"valuation": 0, "fii": 0, "dii": 0, "results": 0, "quality": 0}


# ------------------------------------------------------------------ reading headlines
@pytest.mark.parametrize(
    ("headline", "sign"),
    [
        ("Company bags order worth Rs 500 crore", 1),
        ("Shares surge after record profit", 1),
        ("SEBI show cause notice issued to company", -1),
        ("Shares plunge after downgrade", -1),
        ("Resignation of CFO", -1),
        ("Outcome of Board Meeting", 0),
        ("Profit falls despite higher revenue", -1),
    ],
)
def test_headlines_are_read_as_good_bad_or_neutral(headline, sign):
    assert np.sign(news_sentiment.item_sentiment(headline)) == sign


def test_filing_text_counts_and_one_item_is_capped():
    assert news_sentiment.item_sentiment("Updates", "fraud default insolvency probe") == -3
    assert news_sentiment.item_sentiment("Updates", "the company wins an order") > 0


def test_recent_news_counts_more_and_no_news_is_not_a_zero_for_everyone():
    syms = pd.Index(["A", "B", "C"])
    day = dt.date(2026, 10, 16)
    news = pd.DataFrame({
        "symbol": ["A", "B"],
        "published_at": pd.to_datetime(["2026-10-15 10:00", "2026-09-28 10:00"]).tz_localize("Asia/Kolkata"),
        "headline": ["Fraud probe launched", "Fraud probe launched"], "summary": ["", ""]})  # fmt: skip
    p = news_sentiment.points(news, day, syms, "IN")
    assert p.at["A", "news_neg_pts"] > 3 * p.at["B", "news_neg_pts"] > 0
    assert np.isnan(p.at["C", "news_neg_pts"]) and p.at["A", "news_pos_pts"] == 0
    bad = news_sentiment.badness(p["news_neg_pts"], True)
    assert bad["C"] == 0 and 0 < bad["B"] < bad["A"] < 100
    assert (
        news_sentiment.badness(p["news_neg_pts"], False).isna().all()
    )  # no stored news: no signal


# ------------------------------------------------------------------ the deduction
def test_bad_news_takes_marks_off_and_optional_parts_do_not_hurt_coverage():
    sc = pd.DataFrame({"momentum": [80.0, 80.0, 80.0], "quality": [60.0, 60.0, 60.0],
                       "news_neg": [0.0, 50.0, 100.0],
                       "pre_event": [np.nan, np.nan, 90.0]}, index=["a", "b", "c"])  # fmt: skip
    w = pd.Series({"momentum": 60.0, "quality": 40.0, "news_neg": 10.0, "pre_event": 0.0})
    total, cov = marks.combine(sc, w)
    # base 72; 10 of 100 weight: bad news 50 -> 5 marks off, 100 -> 10 off
    assert total.round(2).tolist() == [72.0, 67.0, 62.0] and cov.tolist() == [1.0, 1.0, 1.0]
    w2 = pd.Series({"momentum": 60.0, "quality": 40.0, "news_neg": 0.0, "pre_event": 30.0})
    t2, c2 = marks.combine(sc, w2)
    assert c2.tolist() == [1.0, 1.0, 1.0]  # a stock with no event tomorrow isn't "missing data"
    assert (
        t2["a"] == pytest.approx(72.0) and t2["c"] > t2["a"]
    )  # only c has the part, and it is high
    w3 = pd.Series({"momentum": 60.0, "quality": 40.0, "news_neg": 500.0, "pre_event": 0.0})
    assert marks.combine(sc, w3)[0].min() == 0  # never below 0


def test_whatif_arithmetic_equals_the_engine():
    from jineeei.web import services

    rng = np.random.default_rng(5)
    keys = ["momentum", "quality", "news_pos", "news_neg", "pre_event"]
    scores = rng.uniform(0, 100, (200, 5))
    scores[rng.random((200, 5)) < 0.3] = np.nan
    scores[:, 0] = np.where(np.isnan(scores[:, 0]), 50, scores[:, 0])
    w = np.array([30.0, 20.0, 8.0, 12.0, 5.0])
    df = pd.DataFrame({"as_of": 1, "total": 0.0, "predicted_excess": 0.0, "actual_excess": 0.0,
                       "slope": 1.0}, index=range(200))  # fmt: skip
    got = services._whatif_score(df, scores, w, keys)["new_total"]
    ref, _ = marks.combine(pd.DataFrame(scores, columns=keys), pd.Series(w, index=keys))
    assert np.allclose(got.to_numpy(), ref.round(1).to_numpy(), equal_nan=True)


# ------------------------------------------------------------------ event days
def test_dates_are_found_in_board_meeting_notices():
    t = "Board meeting on Monday, October 20, 2026 to consider results; also 21/10/2026 and 22nd Oct 2026"
    assert events.dates_in(t) == [
        dt.date(2026, 10, 20),
        dt.date(2026, 10, 21),
        dt.date(2026, 10, 22),
    ]
    news = pd.DataFrame({"symbol": ["A", "B", "C"],
                         "published_at": pd.to_datetime(["2026-10-12 09:00"] * 3).tz_localize("Asia/Kolkata"),
                         "headline": ["Board Meeting Intimation", "Board Meeting Intimation", "Analyst meet"],
                         "summary": ["to consider financial results on 20 October 2026",
                                     "to consider dividend on 25 Oct 2026", "board meeting on 20 Oct 2026"]})  # fmt: skip
    ev = events.notice_events(news)
    assert sorted(zip(ev["symbol"], ev["kind"], strict=True)) == [
        ("A", "results"),
        ("B", "dividend"),
    ]
    assert events.next_session(dt.date(2026, 10, 16)) == dt.date(2026, 10, 19)  # Friday -> Monday


def test_day_before_an_event_uses_the_stocks_own_reactions():
    idx = pd.bdate_range("2026-01-01", periods=200)
    rng = np.random.default_rng(2)
    wide = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.003, (200, 6)), axis=0),
                        index=idx, columns=list("ABCDEF"))  # fmt: skip
    past = [idx[40], idx[90], idx[140]]
    for d in past:  # A jumps 6% in the session of each of its events, B drops 6%
        j = idx.get_loc(d)
        wide.iloc[j:, 0] *= 1.06
        wide.iloc[j:, 1] *= 0.94
    tomorrow = idx[185]
    ev = pd.DataFrame({"symbol": ["A"] * 3 + ["B"] * 3 + ["A", "B", "C"],
                       "event_date": [*past, *past, tomorrow, tomorrow, tomorrow],
                       "kind": ["results"] * 9})  # fmt: skip
    as_of = idx[184].date()
    out = events.pre_event(ev, wide.loc[: idx[184]], as_of, wide.columns)
    assert out.at["A", "pre_event_avg"] > 0.04 and out.at["B", "pre_event_avg"] < -0.04
    assert out.at["C", "pre_event_n"] == 0 and np.isnan(
        out.at["C", "pre_event_avg"]
    )  # no history: no read
    assert (
        out["pre_event_date"].notna().sum() == 3 and out.loc["D"].isna().all()
    )  # D: no event tomorrow
    comp = marks.pct(out["pre_event_avg"])
    assert comp["A"] > comp["B"]


# ------------------------------------------------------------------ through the test and the panel
@pytest.fixture
def pdb(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=45, n_us=8, start=dt.date(2021, 1, 4))
    populate_fundamentals(conn)
    return conn


def _seed_news_and_events(conn):
    syms = [r[0] for r in conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 15")]  # fmt: skip
    days = pd.bdate_range("2026-07-20", "2026-10-14")
    rows = []
    for k, s in enumerate(syms):
        for d in days[k % 7 :: 9]:
            bad = k % 2 == 0
            rows.append(("IN", s, f"{s}-{d.date()}", d.to_pydatetime().replace(hour=11),
                         "Penalty and show cause notice" if bad else "Company bags order worth Rs 90 crore",
                         "", "NSE filing", "filing"))  # fmt: skip
    for r in rows:
        conn.execute(
            "INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (f"t-{r[2]}", r[0], r[1], r[3], r[4], r[5], r[6], r[7]))  # fmt: skip
    for k, s in enumerate(syms[:10]):  # dividends every 5th week
        for d in days[2 + k % 3 :: 25]:
            conn.execute(
                "INSERT INTO corporate_actions (market, symbol, ex_date, kind, factor, subject, source) "
                "VALUES ('IN', %s, %s, 'dividend', NULL, 'Dividend - Rs 5', 'test') ON CONFLICT DO NOTHING",
                (s, d.date()))  # fmt: skip
    conn.commit()
    return syms


def test_test_stores_news_and_event_parts_and_the_panel_can_weigh_them(pdb, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.db import connect
    from jineeei.web import services
    from jineeei.web.server import create_app

    syms = _seed_news_and_events(pdb)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", pdb.test_url)
    services.CACHE.clear()
    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        res = predict_eval.run(
            rc, wc, "IN", months=3, horizons=(5,), weight_overrides=PRICE_W, reps=20
        )
        assert res["ok"] and set(res["params"]["extras"]) == {"news_pos", "news_neg", "pre_event"}
        assert "news_neg" not in res["weights"]  # weight 0: scored and stored, not in the mix
        assert res["params"]["extras"]["news_neg"] > 0.3  # stored news reaches the replay
        stored = wc.execute("SELECT components FROM prediction_marks WHERE symbol = %s AND as_of = "
                            "(SELECT max(as_of) FROM prediction_marks)", (syms[0],)).fetchone()[0]  # fmt: skip
        assert {"news_pos", "news_neg", "pre_event"} <= set(stored)
    c = TestClient(create_app())
    base = c.get("/api/prediction-test/IN/whatif?horizon=5").json()
    assert not base["custom"] and base["weights"]["news_neg"] == 0
    assert base["new"] == base["default"]
    pos = c.get("/api/prediction-test/IN/whatif?horizon=5&w=news_pos:15").json()
    neg = c.get("/api/prediction-test/IN/whatif?horizon=5&w=news_neg:20").json()
    ev = c.get("/api/prediction-test/IN/whatif?horizon=5&w=pre_event:15").json()
    assert pos["custom"] and neg["custom"] and ev["custom"]
    assert neg["new"]["rank_ic"] != base["new"]["rank_ic"]  # the deduction changed the ranking
    assert pos["new"]["rank_ic"] != base["new"]["rank_ic"]
    only_ded = c.get(
        "/api/prediction-test/IN/whatif?horizon=5&w="
        + ",".join(
            f"{k}:0"
            for k in (
                "momentum",
                "quality",
                "near_high",
                "low_vol",
                "comeback",
                "results",
                "fii",
                "dii",
                "valuation",
                "delivery",
            )
        )
        + ",news_neg:20"
    )
    assert only_ded.status_code == 409  # a deduction alone has nothing to deduct from
    sp = c.get(f"/api/stock/IN/{syms[0]}/prediction").json()
    assert sp["weights"]["news_neg"] == 0 and any(
        x["key"] == "news_neg" and x["deduct"] for x in sp["components"]
    )
    assert sp["extras"]["news_neg"] > 0.3
    # the live ranking carries the new parts, off by default, and tags headlines
    pr = c.get("/api/prediction/IN").json()
    assert {x["key"]: x["weight"] for x in pr["components"]}["news_neg"] == 0
    assert next(x for x in pr["components"] if x["key"] == "news_neg")["deduct"]
    # the page shows the last 21 days, so the check needs a headline that is recent whenever the test runs (the seeded ones end on 2026-10-14)
    pdb.execute(
        "INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) "
        "VALUES ('t-recent', 'IN', %s, now() - interval '2 days', 'Company bags order worth Rs 90 crore', '', 'NSE filing', 'filing')",
        (syms[0],))  # fmt: skip
    pdb.commit()
    sm = c.get(f"/api/stock/IN/{syms[0]}/marks").json()
    assert sm["news"] and all("sent" in n for n in sm["news"])


# ------------------------------------------------------------------ typed-in P/E
def _no_pe(conn, syms):
    """Take away every source of P/E for these stocks (the 'No data' card)."""
    conn.execute(
        "UPDATE fundamentals SET pe = NULL, eps_ttm = NULL WHERE market = 'IN' AND symbol = ANY(%s)",
        (syms,),
    )
    conn.execute("DELETE FROM quarterly_results WHERE market = 'IN' AND symbol = ANY(%s)", (syms,))
    conn.commit()


def test_a_typed_pe_fills_in_only_where_there_is_none_and_lower_pe_scores_higher(pdb):
    syms = [r[0] for r in pdb.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 3")]  # fmt: skip
    cheap, dear, plain = syms
    _no_pe(pdb, [cheap, dear])
    day = pdb.execute("SELECT max(trade_date) FROM ohlcv_daily").fetchone()[0]
    with data.research_connection(pdb.test_url) as rc:
        before = marks.score(marks.load(rc, "IN", day)).set_index("symbol")
        assert (
            pd.isna(before.at[cheap, "scores"]["valuation"])
            and before.at[plain, "scores"]["valuation"] is not None
        )
        pdb.execute("INSERT INTO manual_pe (market, symbol, entered_on, pe) VALUES ('IN', %s, %s, 6), ('IN', %s, %s, 90),"
                    " ('IN', %s, %s, 1)", (cheap, day, dear, day, plain, day))  # fmt: skip
        pdb.commit()
        after = marks.score(marks.load(rc, "IN", day)).set_index("symbol")
        s = after["scores"]
        assert s[cheap]["valuation"] > s[dear]["valuation"] is not None  # lower P/E, more marks
        assert after.at[cheap, "detail"]["pe_manual"] and after.at[cheap, "detail"]["pe"] == 6
        assert not after.at[plain, "detail"]["pe_manual"]  # real data wins over a typed value
        assert s[plain]["valuation"] == before.at[plain, "scores"]["valuation"]
        pdb.execute("INSERT INTO manual_pe (market, symbol, entered_on, pe) VALUES ('IN', %s, %s, NULL)",
                    (cheap, day + dt.timedelta(days=1)))  # fmt: skip
        pdb.commit()
        gone = marks.score(marks.load(rc, "IN", day + dt.timedelta(days=2))).set_index("symbol")
        assert pd.isna(gone.at[cheap, "scores"]["valuation"])  # removed again


def test_pe_can_be_saved_and_removed_from_the_stock_page(pdb, monkeypatch):
    import psycopg
    from fastapi.testclient import TestClient

    from jineeei import db as jdb
    from jineeei.web import services
    from jineeei.web.server import create_app

    sym = pdb.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT 1"
    ).fetchone()[0]
    _no_pe(pdb, [sym])
    monkeypatch.setenv("RESEARCH_DATABASE_URL", pdb.test_url)
    monkeypatch.setattr(jdb, "connect", lambda url=None: psycopg.connect(pdb.test_url))
    services.CACHE.clear()
    c = TestClient(create_app())
    hdr = {"X-Jineeei-Action": "1"}
    assert c.get(f"/api/stock/IN/{sym}/marks").json()["scores"]["valuation"] is None
    assert c.post(f"/api/stock/IN/{sym}/pe?value=12.5", headers=hdr).status_code == 200
    d = c.get(f"/api/stock/IN/{sym}/marks").json()
    assert (
        d["scores"]["valuation"] is not None
        and d["manual_pe"]["pe"] == 12.5
        and d["detail"]["pe_manual"]
    )
    assert c.post(f"/api/stock/IN/{sym}/pe?value=0", headers=hdr).status_code == 422
    assert c.post(f"/api/stock/IN/{sym}/pe", headers=hdr).status_code == 422
    assert c.post("/api/stock/IN/NOPE/pe?value=10", headers=hdr).status_code == 404
    assert c.post(f"/api/stock/IN/{sym}/pe?value=10").status_code == 403  # needs the action header
    assert c.post(f"/api/stock/IN/{sym}/pe?clear=1", headers=hdr).status_code == 200
    d = c.get(f"/api/stock/IN/{sym}/marks").json()
    assert d["scores"]["valuation"] is None and d["manual_pe"] is None


# ------------------------------------------------------------------ best mixes for one stock
def test_candidate_mixes_cover_the_basics_and_never_deduct_alone():
    from jineeei.web import services

    keys = ["momentum", "quality", "news_pos", "news_neg"]
    default = np.array([20.0, 15.0, 0.0, 0.0])
    mixes = services._candidate_mixes(keys, keys, default, 120, seed=1)
    assert 50 < len(mixes) <= 120 and np.array_equal(mixes[0], default)
    singles = [m for m in mixes if (m > 0).sum() == 1]
    assert len(singles) >= 3 and all(m[3] == 0 for m in singles)  # no mix is only a deduction
    assert all(m[:3].sum() > 0 for m in mixes) and all(m.max() <= 30 for m in mixes)
    assert len({tuple(m) for m in mixes}) == len(mixes)  # no duplicates


def test_stock_best_weights_picks_on_early_days_and_checks_on_later_ones(pdb, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.db import connect
    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", pdb.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        predict_eval.run(rc, wc, "IN", months=4, horizons=(1, 5), weight_overrides=PRICE_W, reps=20)
    sym = c.get("/api/prediction-test/IN?horizon=5").json()["latest"][0]["symbol"]
    r = c.get(f"/api/stock/IN/{sym}/best-weights?horizon=5").json()
    assert r["symbol"] == sym and r["horizon"] == 5 and r["tested"] > 100
    sp = r["split"]
    assert (
        sp["fit_days"] >= 30 and sp["check_days"] >= 5 and sp["fit_to"] < sp["check_from"]
    )  # later days only
    assert 1 <= len(r["top"]) <= 6 and r["verdict"] in ("holds", "no_hold", "luck")
    fit = [t["fit_hit"] for t in r["top"]]
    assert fit == sorted(fit, reverse=True) and all(t["fit_n"] >= 15 for t in r["top"])
    assert (
        set(r["top"][0]["weights"]) >= {"momentum", "news_neg"}
        and r["luck"]["best_p95"] >= r["luck"]["best_median"]
    )
    # the default mix scores what the stock's stored record says
    stored = c.get(f"/api/stock/IN/{sym}/prediction").json()["summary"]["5"]["hit_rate"]
    assert abs(r["default"]["all_hit"] - stored) < 0.02
    assert (
        c.get(f"/api/stock/IN/{sym}/best-weights?horizon=5").json() == r
    )  # same answer every time
    assert c.get("/api/stock/IN/ZZZ/best-weights").status_code == 409


# ------------------------------------------------------------------ US event dates
def test_us_event_sources_are_read():
    from jineeei.collectors import us_events as ue

    sub = {"filings": {"recent": {
        "form": ["8-K", "10-Q", "8-K", "8-K/A", "8-K"],
        "items": ["2.02,9.01", "", "5.02", "2.02", "7.01,2.02"],
        "filingDate": ["2026-07-30", "2026-07-31", "2026-08-02", "2026-08-05", "bad"]}}}  # fmt: skip
    assert ue.parse_sec_results(sub) == [dt.date(2026, 7, 30), dt.date(2026, 8, 5)]
    assert ue.parse_sec_results(None) == []
    csv_text = ("symbol,name,reportDate,fiscalDateEnding,estimate,currency\n"
                "BRK-B,Berkshire,2026-11-01,2026-09-30,,USD\nAAPL,Apple,2026-10-29,2026-09-30,1.2,USD\n"
                "BAD,Bad,not-a-date,,,\n")  # fmt: skip
    assert ue.parse_av_calendar(csv_text) == [
        ("BRK.B", dt.date(2026, 11, 1)),
        ("AAPL", dt.date(2026, 10, 29)),
    ]
    assert ue.parse_av_calendar('{"Information": "rate limit"}') == []
    div = {"corporate_actions": {"cash_dividends": [
        {"symbol": "KO", "ex_date": "2026-11-14", "rate": 0.5}, {"symbol": "X"}]}}  # fmt: skip
    assert ue.parse_alpaca_dividends(div) == [("KO", dt.date(2026, 11, 14))]
    assert ue.parse_alpaca_dividends({}) == []


def _seed_us_events(conn):
    syms = [r[0] for r in conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'US_LIQ' ORDER BY rank")]  # fmt: skip
    days = pd.bdate_range("2025-11-03", "2026-10-14")
    for k, s in enumerate(syms):
        for d in days[3 + k :: 42]:  # a "results" date every ~2 months, a dividend in between
            conn.execute("INSERT INTO event_dates (market, symbol, event_date, kind, source) "
                         "VALUES ('US', %s, %s, 'results', 'sec_8k') ON CONFLICT DO NOTHING", (s, d.date()))  # fmt: skip
        for d in days[20 + k :: 42]:
            conn.execute("INSERT INTO event_dates (market, symbol, event_date, kind, source) "
                         "VALUES ('US', %s, %s, 'dividend', 'alpaca') ON CONFLICT DO NOTHING", (s, d.date()))  # fmt: skip
    conn.commit()
    return syms


def test_us_events_are_loaded_and_the_slider_exists_for_us(pdb, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.db import connect
    from jineeei.web import services
    from jineeei.web.server import create_app

    syms = _seed_us_events(pdb)
    ev = events.load_events(pdb, "US", dt.date(2025, 11, 1), dt.date(2026, 10, 31))
    assert set(ev["kind"]) == {"results", "dividend"} and set(ev["symbol"]) <= set(syms)
    assert events.load_events(pdb, "US", dt.date(2020, 1, 1), dt.date(2020, 2, 1)).empty
    assert "US" in marks.COMPONENTS["pre_event"]["markets"]

    monkeypatch.setenv("RESEARCH_DATABASE_URL", pdb.test_url)
    services.CACHE.clear()
    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        res = predict_eval.run(
            rc, wc, "US", months=3, horizons=(5,), weight_overrides=PRICE_W, reps=20
        )
        assert res["ok"] and "pre_event" in res["params"]["extras"]
        assert res["params"]["extras"]["pre_event"] > 0  # the events reached the replay
    c = TestClient(create_app())
    base = c.get("/api/prediction-test/US/whatif?horizon=5").json()
    ev15 = c.get("/api/prediction-test/US/whatif?horizon=5&w=pre_event:15").json()
    assert ev15["custom"] and base["weights"]["pre_event"] == 0
    p = c.get("/api/prediction/US").json()
    assert "pre_event" in {x["key"] for x in p["components"]}
