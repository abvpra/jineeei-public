"""News catalysts on the database: the nightly extraction (planted filings, validation, release timing, point in time), materiality from stored
results and market cap, the Tomorrow's-catalysts card and its watchlist, Movers explained, and the lanes / verdict rows (propose only)."""

import datetime as dt

import pytest

from jineeei.research import lanes, movers_explained, news_catalyst, news_materiality, verdicts
from jineeei.research import news_extract as nx

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CFG = nx.load_config()
SYM = "ORDERCO"


def at(day, hh, mm=0):
    return dt.datetime.combine(day, dt.time(hh, mm), tzinfo=IST)


class FakeReader:
    """The local model, replaced: it 'reads' by looking for a planted marker in the text and copies what is written there."""
    model = "fake"

    def available(self):
        return True, ""

    def extract(self, text):
        if "lakh" in text:
            return {"type": "order_win", "amount": "250", "amount_unit": "lakh", "counterparty": "private"}
        if "INVENTED" in text:
            return {"type": "order_win", "amount": "7,777", "amount_unit": "crore"}  # a number that is not in the text
        if "order" in text.lower():
            return {"type": "order_win", "direction": 1, "amount": "450", "amount_unit": "crore", "counterparty": "govt", "period": "2 years"}
        return {"type": "other"}


def setup_market(conn):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', %s, 'EQ', 'INR', 'Stock')", (SYM,))
    iid = conn.execute("SELECT id FROM instruments WHERE symbol = %s", (SYM,)).fetchone()[0]
    d = dt.date(2026, 10, 1)
    for i in range(45):  # sessions: weekdays from 1 Oct
        day = d + dt.timedelta(days=i)
        if day.weekday() < 5:
            conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, volume, source) VALUES (%s,%s,500,505,495,500,1000000,'test')", (day, iid))
    conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES ('IN_LIQ', %s, %s, 1, 1e9)", (dt.date(2026, 10, 30), iid))
    for q, pe in enumerate(("2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30")):
        conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, available_on, source) VALUES ('IN', %s, %s, TRUE, 1e10, %s, 'test')",
                     (SYM, pe, dt.date.fromisoformat(pe) + dt.timedelta(days=30)))  # 1000 crore a quarter
    conn.execute("INSERT INTO fundamentals (market, symbol, as_of, shares_out, source) VALUES ('IN', %s, %s, 1e8, 'test')", (SYM, dt.date(2026, 10, 1)))  # x 500 = 5000 crore
    conn.commit()


def add_news(conn, nid, when, head, summary=""):
    conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) VALUES (%s,'IN',%s,%s,%s,%s,'nse','announcement')", (nid, SYM, when, head, summary))
    conn.commit()


@pytest.fixture
def market(conn):
    setup_market(conn)
    add_news(conn, "a", at(dt.date(2026, 11, 3), 16, 10), "ORDERCO bags order worth Rs 450 crore", "Order of Rs 450 crore from the Ministry for 2 years.")  # after the close
    add_news(conn, "b", at(dt.date(2026, 11, 3), 11, 0), "ORDERCO wins an order", "Order worth Rs 450 crore received.")  # in the session
    add_news(conn, "c", at(dt.date(2026, 11, 7), 11, 0), "ORDERCO secures order from a private client", "Order value 250 lakh.")  # a Saturday
    add_news(conn, "d", at(dt.date(2026, 11, 3), 12, 0), "Trading window closure", "Closed.")  # pre-filtered out
    add_news(conn, "e", at(dt.date(2026, 11, 3), 12, 5), "ORDERCO order INVENTED", "Order of Rs 450 crore, INVENTED number test.")
    return conn


def run(conn):
    return nx.run_extraction(conn, "IN", FakeReader(), None, limit=50, since=dt.date(2026, 10, 1), cfg=CFG, sleep=lambda s: None)


def items(conn):
    cur = conn.execute("SELECT news_id, type, amount, release_timing, first_session, ref_session, dropped, validated, text_source FROM news_catalyst_items ORDER BY news_id")
    return {r[0]: r for r in cur.fetchall()}


def test_extraction_stores_validated_catalysts_with_release_timing(market):
    out = run(market)
    got = items(market)
    assert out["extracted"] == 4 and "d" not in got  # the trading-window notice never reaches the model
    a = got["a"]
    assert a[1] == "order_win" and a[2] == pytest.approx(450) and a[3] == "after_close"
    assert a[4] == dt.date(2026, 11, 4) and a[5] == dt.date(2026, 11, 3)  # an after-close item does not enter its own day
    assert got["b"][3] == "market_hours" and got["b"][4] == dt.date(2026, 11, 4)
    assert got["c"][3] == "holiday" and got["c"][2] == pytest.approx(2.5) and got["c"][4] == dt.date(2026, 11, 9)  # 250 lakh = 2.5 crore
    assert got["e"][2] is None and "amount" in got["e"][6]  # an amount that is not in the filing is dropped, the item is kept


def test_a_second_run_reads_nothing_twice(market):
    run(market)
    again = run(market)
    assert again["read"] == 0 and again["pending_after"] == 0


def test_a_reader_that_is_off_ends_the_run_cleanly(market):
    class Off(FakeReader):
        def available(self):
            return False, "Ollama is not answering"

    out = nx.run_extraction(market, "IN", Off(), None, limit=5, since=dt.date(2026, 10, 1), cfg=CFG)
    assert out["read"] == 0 and "Ollama" in out["stopped"]


def test_materiality_is_filled_from_stored_revenue_and_market_cap(market):
    run(market)
    assert news_materiality.fill(market, "IN", CFG) == 4
    cur = market.execute("SELECT news_id, mat_rev_pct, mat_mcap_pct, bucket FROM news_catalyst_items ORDER BY news_id")
    rows = {r[0]: r for r in cur.fetchall()}
    assert rows["a"][1] == pytest.approx(450 / 4000) and rows["a"][2] == pytest.approx(450 / 5000)
    assert rows["a"][3] == "large"  # 11% of revenue (large), 9% of market cap (large)
    assert rows["c"][3] == "small"  # 2.5 crore
    assert rows["e"][3] == "unsized"  # no amount survived validation


def test_materiality_uses_only_results_known_on_the_day(market):
    market.execute("UPDATE quarterly_results SET available_on = %s WHERE period_end = '2026-09-30'", (dt.date(2026, 11, 20),))  # filed after the news
    market.commit()
    got = news_materiality.revenue_ttm(market, "IN", SYM, dt.date(2026, 11, 3))
    assert got is not None and got < 4001  # three known quarters are annualised (and the card says so); the late one is not used
    market.execute("DELETE FROM quarterly_results WHERE period_end > '2025-12-31'")
    market.commit()
    assert news_materiality.revenue_ttm(market, "IN", SYM, dt.date(2026, 11, 3)) is None  # one quarter is no base


def test_card_ranks_stage_and_marks_already_moved(market):
    run(market)
    news_materiality.fill(market, "IN", CFG)
    now = at(dt.date(2026, 11, 4), 8, 40)
    card = news_catalyst.build(market, "IN", now)
    assert card["target"] == "2026-11-04" and len(card["rows"]) == 1  # one row per stock
    r = card["rows"][0]
    assert r["symbol"] == SYM and r["bucket"] == "large" and r["n_items"] >= 1
    assert all(m["already_moved"] for m in card["moved"])  # news from inside the session sits apart, not in tomorrow's list
    text = news_catalyst.telegram_text(card)
    assert SYM in text and "catalyst" in text.lower()


def test_morning_run_stores_the_watchlist_and_sends_once(market):
    run(market)
    news_materiality.fill(market, "IN", CFG)
    sent = []
    r = news_catalyst.run_morning(market, "IN", at(dt.date(2026, 11, 4), 8, 40), send=lambda t: sent.append(t) or True)
    assert r["rows"] == 1 and r["watchlist"] == 1 and len(sent) == 1
    wl = market.execute("SELECT symbol, day, ref_close FROM news_intraday_watch").fetchall()
    assert wl == [(SYM, dt.date(2026, 11, 4), pytest.approx(500.0))]


def test_a_negative_item_is_not_watched(market):
    market.execute("INSERT INTO news_catalyst_items (news_id, model, prompt_version, market, symbol, published_at, release_timing, first_session, ref_session, type, direction, validated, dropped, bucket, text_source) "
                   "VALUES ('x', %s, 1, 'IN', %s, %s, 'pre_open', '2026-11-04', '2026-11-03', 'fund_raise', -1, TRUE, '{}', 'large', 'text_only')", (CFG["extract"]["model"], SYM, at(dt.date(2026, 11, 4), 8, 0)))
    market.commit()
    card = news_catalyst.build(market, "IN", at(dt.date(2026, 11, 4), 8, 40))
    news_catalyst.store_watchlist(market, "IN", dt.date(2026, 11, 4), card["rows"])
    assert market.execute("SELECT count(*) FROM news_intraday_watch").fetchone()[0] == 0


def test_movers_explained_labels_news_results_sector_and_none(market):
    for s, ret in (("MOVER1", 0.09), ("MOVER2", -0.08)):
        market.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', %s, 'EQ', 'INR', 'Stock')", (s,))
        iid = market.execute("SELECT id FROM instruments WHERE symbol = %s", (s,)).fetchone()[0]
        market.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES ('IN_LIQ', %s, %s, 2, 1e9)", (dt.date(2026, 11, 4), iid))
        for day, px in ((dt.date(2026, 11, 3), 100), (dt.date(2026, 11, 4), 100 * (1 + ret))):
            market.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, volume, source) VALUES (%s,%s,%s,%s,%s,%s,1000000,'test')", (day, iid, px, px, px, px))
    market.execute("INSERT INTO index_daily (trade_date, market, index_name, close, source) VALUES ('2026-11-03','IN','NIFTY 100',1000,'test'), ('2026-11-04','IN','NIFTY 100',1005,'test')")
    market.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) VALUES ('m1','IN','MOVER1',%s,'MOVER1 bags order worth Rs 100 crore','x','nse','announcement')", (at(dt.date(2026, 11, 3), 18, 0),))
    market.commit()
    r = movers_explained.explain(market, "IN", dt.date(2026, 11, 4), reader=None)
    rows = {x["symbol"]: x for x in (r["rows"] if isinstance(r["rows"], list) else [])}
    got = movers_explained.latest(market, "IN", dt.date(2026, 11, 4))
    by = {x["symbol"]: x for x in got["gain"] + got["loss"]}
    assert by["MOVER1"]["cause"] == "news" and by["MOVER2"]["cause"] == "none"
    assert by["MOVER2"]["big"] is True and rows is not None
    assert "no news found" in (movers_explained.weekly_line(market, "IN") or "")


# ----------------------------------------------------------------------------- lanes and verdicts
def test_the_two_lanes_exist_and_are_experimental_until_the_owner_says_otherwise(conn):
    reg = lanes.registry(conn)
    for lid in ("IN:news:catalyst", "US:news:catalyst", "IN:news:intraday"):
        assert lid in reg and reg[lid]["status"] == "experimental" and reg[lid]["approved_by_owner"] is False
    assert "US:news:intraday" not in reg
    assert lanes.rule_lane("news_catalyst_in") == "news:catalyst"


def test_verdict_rows_only_propose():
    rows = verdicts.rows_news_catalyst("IN", {"ok": False, "reason": "none yet"}, None, None)
    assert {r["lane"] for r in rows} == {"news:catalyst", "news:intraday", "news:intraday:minute", "news:intraday:study"}
    assert all(r["verdict"] == "too_few" and "nothing changed" in r["changed"] for r in rows)
    assert "news_catalyst" in verdicts.STUDIES
