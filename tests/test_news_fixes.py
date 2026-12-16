"""News catalysts, fixes of 26 Nov: sizing (the join that left every catalyst unsized, and the amount read from the NSE attachment PDF), the card's
ranking and its separate "already moved" list, Movers explained (the window, precedence, exchange queries, one-liners that name the item and are
checked, US company matching, no ETFs), the Evaluator mark that is "not computed" rather than 0, and the backlog progress the Research tab shows."""

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import pytest

from jineeei.research import evaluator, news_catalyst, news_study
from jineeei.research import movers_explained as me
from jineeei.research import news_extract as nx
from jineeei.research import news_materiality as nm

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NY = dt.timezone(dt.timedelta(hours=-4))
CFG = nx.load_config()
MODEL = CFG["extract"]["model"]


def at(day, hh, mm=0, tz=IST):
    return dt.datetime.combine(day, dt.time(hh, mm), tzinfo=tz)


def weekdays(start, n):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def instrument(conn, sym, market="IN", name=None, kind="Stock", industry=None):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type, name, industry) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                 (market, sym, "EQ" if market == "IN" else "", "INR" if market == "IN" else "USD", kind, name, industry))
    return conn.execute("SELECT id FROM instruments WHERE market = %s AND symbol = %s", (market, sym)).fetchone()[0]


def prices(conn, iid, closes: dict, volume=1_000_000):
    for day, px in closes.items():
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, volume, source) VALUES (%s,%s,%s,%s,%s,%s,%s,'test')",
                     (day, iid, px, px, px, px, volume))


def item(conn, nid, sym, when, typ="order_win", amount=None, bucket=None, timing="after_close", market="IN", **kw):
    cols = {"news_id": nid, "model": MODEL, "prompt_version": 1, "market": market, "symbol": sym, "published_at": when, "release_timing": timing,
            "type": typ, "direction": 1, "amount": amount, "amount_unit": "INR_cr" if market == "IN" else "USD_m", "validated": True, "text_source": "text_only",
            "bucket": bucket, "headline": f"{sym} headline"} | kw
    conn.execute(f"INSERT INTO news_catalyst_items ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})", list(cols.values()))
    conn.commit()


def quarter(conn, sym, pe, rev, profit=None, eps=None, cons=True, market="IN"):
    conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, eps, available_on, source) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'test')",
                 (market, sym, pe, cons, rev, profit, eps, dt.date.fromisoformat(pe) + dt.timedelta(days=30)))


# ============================================================================= 1a. sizing
@pytest.fixture
def sized(conn):
    """DIACABS: three quarters of results (100 crore each) and a shares snapshot dated AFTER the news (the trickle takes one a day, so the news of
    24 Nov has none on or before it). ATLANTAELE: four quarters of 300 crore, no shares snapshot at all, but profit and EPS in the results."""
    days = weekdays(dt.date(2026, 11, 2), 20)
    d = instrument(conn, "DIACABS", name="Dia Cabs Ltd")
    prices(conn, d, {x: 100 for x in days})
    for pe in ("2025-12-31", "2026-03-31", "2026-06-30"):
        quarter(conn, "DIACABS", pe, 1e9)
    conn.execute("INSERT INTO fundamentals (market, symbol, as_of, shares_out, source) VALUES ('IN','DIACABS',%s,5e6,'test')", (dt.date(2026, 11, 26),))
    a = instrument(conn, "ATLANTAELE", name="Atlanta Electricals Ltd")
    prices(conn, a, {x: 500 for x in days})
    for pe in ("2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"):
        quarter(conn, "ATLANTAELE", pe, 3e9, profit=2e8, eps=2)
    item(conn, "dia", "DIACABS", at(dt.date(2026, 11, 24), 17, 0), amount=488, bucket="unsized")
    item(conn, "atl", "ATLANTAELE", at(dt.date(2026, 11, 24), 17, 5), amount=523, bucket="unsized")
    conn.commit()
    return conn


def test_diacabs_and_atlantaele_are_sized_not_unsized(sized):
    r = nm.fill_detail(sized, "IN", CFG)
    assert r["sized"] == 2 and r["unsized"] == 0
    rows = {x[0]: x for x in sized.execute("SELECT symbol, bucket, mat_rev_pct, mat_mcap_pct, size_note FROM news_catalyst_items")}
    dia, atl = rows["DIACABS"], rows["ATLANTAELE"]
    assert dia[1] == "transformational" and dia[2] == pytest.approx(488 / 400) and dia[3] == pytest.approx(488 / 50)
    assert "annualised from 3 quarters" in dia[4] and "later shares snapshot" in dia[4]  # the card says how it got the bases
    assert atl[1] == "transformational" and atl[2] == pytest.approx(523 / 1200) and atl[3] == pytest.approx(523 / 5000)
    assert atl[4] == "market cap from profit / EPS"


def test_the_old_join_left_both_unsized(sized):
    """What the nightly run did before: shares only on or before the day, exactly four quarters."""
    day = dt.date(2026, 11, 24)
    old_shares = sized.execute("SELECT shares_out FROM fundamentals WHERE symbol = 'DIACABS' AND as_of <= %s", (day,)).fetchone()
    assert old_shares is None  # no snapshot on or before the news
    assert nm.revenue_base(sized, "IN", "DIACABS", day, min_quarters=4)[0] is None  # three quarters were no base


def test_a_stock_with_no_results_says_what_is_missing(conn):
    d = instrument(conn, "NODATA", name="No Data Ltd")
    prices(conn, d, {x: 50 for x in weekdays(dt.date(2026, 11, 2), 10)})
    item(conn, "n1", "NODATA", at(dt.date(2026, 11, 4), 17, 0), amount=100, bucket="unsized")
    item(conn, "n2", "NODATA", at(dt.date(2026, 11, 4), 17, 5), amount=None, bucket="unsized")
    r = nm.fill_detail(conn, "IN", CFG)
    assert r["unsized"] == 2
    assert any("no quarterly results stored" in k for k in r["why"]) and any("no shares outstanding" in k for k in r["why"])
    assert "no amount in the filing or its PDF" in r["why"]


def test_unsized_items_are_sized_when_their_bases_arrive_later(conn):
    d = instrument(conn, "LATECO", name="Late Co Ltd")
    prices(conn, d, {x: 100 for x in weekdays(dt.date(2026, 11, 2), 10)})
    item(conn, "l1", "LATECO", at(dt.date(2026, 11, 4), 17, 0), amount=50, bucket="unsized")
    assert nm.fill_detail(conn, "IN", CFG)["unsized"] == 1
    for pe in ("2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"):
        quarter(conn, "LATECO", pe, 1e9)
    conn.commit()
    r = nm.fill_detail(conn, "IN", CFG)  # no redo: an unsized row is looked at again
    assert r["sized"] == 1
    assert conn.execute("SELECT bucket FROM news_catalyst_items WHERE news_id = 'l1'").fetchone()[0] in ("meaningful", "large", "transformational")


def test_revenue_uses_only_quarters_that_run_on_from_each_other(conn):
    instrument(conn, "GAPCO", name="Gap Co")
    for pe in ("2025-03-31", "2025-06-30", "2026-03-31", "2026-06-30"):  # two quarters missing in the middle
        quarter(conn, "GAPCO", pe, 1e9)
    conn.commit()
    v, note, _ = nm.revenue_base(conn, "IN", "GAPCO", dt.date(2026, 11, 24))
    assert v == pytest.approx(400) and note == "revenue annualised from 2 quarters"  # the 2025 pair is not added to the 2026 pair


# ============================================================================= 1b. the amount from the NSE attachment
class Pdfs:
    """An NSE client that serves planted attachments; pdf_text is replaced by a lookup of the planted body."""

    def __init__(self, bodies):
        self.bodies, self.asked = bodies, []

    def get(self, url):
        self.asked.append(url)
        b = self.bodies.get(url)
        return None if b is None else SimpleNamespace(content=url.encode())


class PdfReader:
    """The local model, replaced: copies what the planted text says."""
    model = "fake"

    def available(self):
        return True, ""

    def extract(self, text):
        if "Ministry of Defence" in text:
            return {"type": "order_win", "amount": "488", "amount_unit": "crore", "counterparty": "govt", "counterparty_name": "Ministry of Defence", "period": "3 years"}
        if "9,999" not in text and "INVENT" in text:
            return {"type": "order_win", "amount": "9,999", "amount_unit": "crore", "counterparty_name": "Nobody Ltd"}  # not in the text
        return {"type": "order_win"}  # the cover letter says nothing about the value


@pytest.fixture
def nse(conn, monkeypatch):
    prices(conn, instrument(conn, "BAGCO", name="Bag Co"), {x: 100 for x in weekdays(dt.date(2026, 11, 2), 15)})  # inside the turnover scope
    for i, (sym, url) in enumerate((("BAGCO", "https://x/good.pdf"), ("BAGCO", "https://x/invent.pdf"), ("BAGCO", "https://x/scan.pdf"), ("BAGCO", "https://x/gone.pdf"))):
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, url, source, kind) VALUES (%s,'IN',%s,%s,%s,'',%s,'nse','announcement')",
                     (f"p{i}", sym, at(dt.date(2026, 11, 20 - i), 18, 0), "Bagging/Receiving of orders/contracts", url))
    conn.commit()
    texts = {"https://x/good.pdf": "Letter of Award from the Ministry of Defence worth Rs 488 crore for a period of 3 years.",
             "https://x/invent.pdf": "Order received. INVENT detail with value elsewhere.", "https://x/scan.pdf": ""}
    seen_pages = []

    def fake_pdf_text(content, pages=3):
        seen_pages.append(pages)
        return texts[content.decode()]

    monkeypatch.setattr(nx, "pdf_text", fake_pdf_text)
    return SimpleNamespace(conn=conn, texts=texts, pages=seen_pages)


def first_reading(conn, client):
    # the first reading, as the nightly run does it: the PDF is fetched when it can be
    return nx.run_extraction(conn, "IN", PdfReader(), client, limit=20, since=dt.date(2026, 10, 1), cfg=CFG, sleep=lambda s: None)


def test_the_pdf_pass_fills_amount_client_period_and_duration(nse):
    conn = nse.conn
    down = Pdfs({})  # the attachments could not be fetched the first time
    out = first_reading(conn, down)
    assert out["extracted"] == 4
    assert conn.execute("SELECT count(*) FROM news_catalyst_items WHERE amount IS NOT NULL").fetchone()[0] == 0
    assert {r[0] for r in conn.execute("SELECT pdf_status FROM news_catalyst_items")} == {"fetch_failed"}
    client = Pdfs({u: True for u in ("https://x/good.pdf", "https://x/invent.pdf", "https://x/scan.pdf")})  # gone.pdf stays missing
    r = nx.pdf_pass(conn, "IN", PdfReader(), client, cfg=CFG, sleep=lambda s: None)
    assert r["tried"] == 4 and r["filled"] == 1 and r["no_text_layer"] == 1 and r["fetch_failed"] == 1 and r["no_amount"] == 1
    rows = {x[0]: x for x in conn.execute("SELECT url, amount, amount_text, counterparty, counterparty_name, period_text, period_months, pdf_status, text_source, bucket FROM news_catalyst_items")}
    good = rows["https://x/good.pdf"]
    assert good[1] == pytest.approx(488) and good[3] == "govt" and good[4] == "Ministry of Defence"
    assert good[5] == "3 years" and good[6] == pytest.approx(36) and good[7] == "ok" and good[8] == "pdf" and good[9] is None  # to be sized again
    assert rows["https://x/invent.pdf"][1] is None and rows["https://x/invent.pdf"][7] == "ok"  # a number that is not in the PDF is dropped
    assert rows["https://x/scan.pdf"][7] == "no_text_layer" and rows["https://x/gone.pdf"][7] == "fetch_failed"
    assert max(nse.pages) == int(CFG["extract"]["pass_pages"])  # it reads more pages than the first reading did


def test_the_pdf_pass_never_asks_twice_for_a_settled_item_and_gives_up_on_a_missing_file(nse):
    conn = nse.conn
    first_reading(conn, Pdfs({}))
    client = Pdfs({u: True for u in ("https://x/good.pdf", "https://x/invent.pdf", "https://x/scan.pdf")})
    nx.pdf_pass(conn, "IN", PdfReader(), client, cfg=CFG, sleep=lambda s: None)
    client.asked.clear()
    for _ in range(4):
        nx.pdf_pass(conn, "IN", PdfReader(), client, cfg=CFG, sleep=lambda s: None)
    assert client.asked.count("https://x/good.pdf") == 0 and client.asked.count("https://x/scan.pdf") == 0
    assert client.asked.count("https://x/gone.pdf") <= int(CFG["extract"]["max_attempts"])  # tried a few times, then left


def test_a_pdf_amount_is_sized_by_the_next_fill(nse):
    conn = nse.conn
    for pe in ("2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"):
        quarter(conn, "BAGCO", pe, 1e9)  # 400 crore a year
    first_reading(conn, Pdfs({}))
    nx.pdf_pass(conn, "IN", PdfReader(), Pdfs({"https://x/good.pdf": True}), cfg=CFG, sleep=lambda s: None)
    nm.fill_detail(conn, "IN", CFG)
    b = conn.execute("SELECT bucket, mat_rev_pct FROM news_catalyst_items WHERE url = 'https://x/good.pdf'").fetchone()
    assert b[0] == "transformational" and b[1] == pytest.approx(488 / 400)


def test_unsized_items_rank_last_and_the_card_names_client_and_period():
    assert news_catalyst.score_of("unsized", 1.0) < news_catalyst.score_of("small", 0.0)
    r = {"symbol": "X", "type": "order_win", "bucket": "large", "amount": 488.0, "amount_unit": "INR_cr", "counterparty_name": "Ministry of Defence",
         "period_text": "3 years", "timing": "after_close", "already_moved": False, "mat_rev_pct": 0.5, "evaluator": {"computed": False}}
    txt = news_catalyst.line(1, r)
    assert "₹488 cr" in txt and "from Ministry of Defence" in txt and "over 3 years" in txt


# ============================================================================= 2. the card
@pytest.fixture
def card_market(conn):
    days = weekdays(dt.date(2026, 10, 12), 20)
    for sym, vol in (("SMALLLIQ", 9_000_000), ("BIGLOW", 10_000), ("UNSIZED", 20_000_000), ("MIDMOVED", 5_000_000)):
        prices(conn, instrument(conn, sym, name=sym.title()), {x: 100 for x in days}, volume=vol)
    first, ref = dt.date(2026, 11, 4), dt.date(2026, 11, 3)
    item(conn, "s", "SMALLLIQ", at(ref, 17, 0), bucket="small", amount=5, first_session=first, ref_session=ref)
    item(conn, "b", "BIGLOW", at(ref, 17, 5), bucket="large", amount=500, first_session=first, ref_session=ref)
    item(conn, "u", "UNSIZED", at(ref, 17, 10), bucket="unsized", first_session=first, ref_session=ref)
    item(conn, "m", "MIDMOVED", at(ref, 11, 0), bucket="large", amount=300, timing="market_hours", first_session=first, ref_session=ref)
    return conn


def test_the_card_ranks_bucket_first_then_liquidity_with_unsized_last_and_in_session_news_apart(card_market):
    card = news_catalyst.build(card_market, "IN", at(dt.date(2026, 11, 4), 8, 40))
    assert [r["symbol"] for r in card["rows"]] == ["BIGLOW", "SMALLLIQ", "UNSIZED"]  # large (barely traded) before small (very liquid); unsized last
    assert [r["symbol"] for r in card["moved"]] == ["MIDMOVED"] and card["moved"][0]["already_moved"] is True
    assert all(not r["already_moved"] for r in card["rows"])
    text = news_catalyst.telegram_text(card)
    assert "Already moved" in text and text.index("BIGLOW") < text.index("Already moved") < text.index("MIDMOVED")


def test_the_watchlist_takes_only_tomorrows_list(card_market):
    card = news_catalyst.build(card_market, "IN", at(dt.date(2026, 11, 4), 8, 40))
    news_catalyst.store_watchlist(card_market, "IN", dt.date(2026, 11, 4), card["rows"])
    got = {r[0] for r in card_market.execute("SELECT symbol FROM news_intraday_watch")}
    assert "MIDMOVED" not in got and "BIGLOW" in got


# ============================================================================= 4. the Evaluator mark
def test_an_old_evaluation_with_mark_0_is_not_shown_as_0(card_market, monkeypatch):
    """KPIGREEN: a stored version-3 evaluation says green / mark 0. It is not used; the stock is evaluated again and, when too few checks have
    data (v4 rule: mark None), the card says "not computed"."""
    old = evaluator.load_config()["version"] - 1
    card_market.execute(
        """INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks, evaluator_version)
           VALUES ('IN', '2026-11-03', 'BIGLOW', 'manual', 10, 'green', 0, 0, 0, 0, 14, '[]'::jsonb, %s)""", (old,))
    card_market.commit()
    asked = []

    def not_computable(conn, market, symbols, as_of=None, **kw):
        asked.append(list(symbols))
        return [{"symbol": s, "verdict": None, "mark": None, "text": "Too few checks have data"} for s in symbols]

    monkeypatch.setattr(evaluator, "evaluate", not_computable)
    card = news_catalyst.build(card_market, "IN", at(dt.date(2026, 11, 4), 8, 40))
    row = next(r for r in card["rows"] if r["symbol"] == "BIGLOW")
    assert any("BIGLOW" in a for a in asked)  # the stored old row was not trusted
    e = row["evaluator"]
    assert e["computed"] is False and e["mark"] is None and e["verdict"] is None
    assert "Evaluator not computed" in news_catalyst.line(1, row) and "mark 0" not in news_catalyst.line(1, row)


def test_a_live_evaluation_replaces_the_stale_zero(card_market):
    old = evaluator.load_config()["version"] - 1
    card_market.execute(
        """INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks, evaluator_version)
           VALUES ('IN', '2026-11-03', 'BIGLOW', 'manual', 10, 'green', 0, 0, 0, 0, 14, '[]'::jsonb, %s)""", (old,))
    card_market.commit()
    e = news_catalyst.evaluator_marks(card_market, "IN", ["BIGLOW"], dt.date(2026, 11, 3))["BIGLOW"]
    assert e["computed"] is False or e["mark"] != 0  # never the old 0


def test_a_current_version_mark_is_kept(card_market):
    cur = evaluator.load_config()["version"]
    card_market.execute(
        """INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks, evaluator_version)
           VALUES ('IN', '2026-11-03', 'SMALLLIQ', 'manual', 10, 'amber', 62, 0, 2, 3, 1, '[]'::jsonb, %s)""", (cur,))
    card_market.commit()
    m = news_catalyst.evaluator_marks(card_market, "IN", ["SMALLLIQ"], dt.date(2026, 11, 3))["SMALLLIQ"]
    assert m == {"verdict": "amber", "mark": 62.0, "computed": True, "text": None}


def test_the_page_shows_not_computed_and_no_raw_verdict_words():
    js = (Path(__file__).parents[1] / "src/jineeei/web/static/app.js").read_text()
    assert "not computed" in js[js.index("function ncEval"):][:300]
    assert 'too_few: ["warning", "Too few events to judge"]' in js and "ncVerdict(g.headline.verdict)" in js and "ncVerdict(i.headline.verdict)" in js


# ============================================================================= 3. Movers explained
MON, FRI = dt.date(2026, 6, 8), dt.date(2026, 6, 5)  # a weekend between them


@pytest.fixture
def movers(conn):
    """Nine chemical stocks (median +4%) and a few others, all in the liquid universe on Monday 8 June."""
    stocks = {  # symbol: (return, industry)
        **{f"CHEM{i}": (0.04, "Chemicals") for i in range(1, 6)},
        "SECTORONLY": (0.05, "Chemicals"), "TOOBIG": (0.09, "Chemicals"), "NEWSWINS": (0.05, "Chemicals"), "OPPOSITE": (-0.06, "Chemicals"),
        "EXCHQ": (0.07, "Textiles"), "GENERIC": (0.08, "Metals"), "OLDNEWS": (0.08, "Autos"), "WEEKEND": (0.07, "Paper"), "RESULTS": (0.06, "Banks"),
        "AFTERCLOSE": (-0.07, "Media"), "GDXU": (0.30, "Funds"),
    }
    for sym, (ret, ind) in stocks.items():
        iid = instrument(conn, sym, name="MicroSectors Gold 3X Leveraged ETN" if sym == "GDXU" else sym.title() + " Ltd", industry=ind)
        prices(conn, iid, {FRI: 100, MON: 100 * (1 + ret)})
        conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES ('IN_LIQ', %s, %s, 2, 1e9)", (MON, iid))
    conn.execute("INSERT INTO index_daily (trade_date, market, index_name, close, source) VALUES (%s,'IN','NIFTY 100',1000,'test'), (%s,'IN','NIFTY 100',1000,'test')", (FRI, MON))

    def news(nid, sym, when, head, summ=""):
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) VALUES (%s,'IN',%s,%s,%s,%s,'nse','announcement')", (nid, sym, when, head, summ))

    item(conn, "cat", "NEWSWINS", at(FRI, 18, 0), amount=488, bucket="large", counterparty_name="Ministry of Defence", period_text="3 years", first_session=MON, ref_session=FRI)
    news("q1", "EXCHQ", at(FRI, 17, 0), "Clarification on price movement")
    news("g1", "GENERIC", at(FRI, 17, 0), "Announcement under Regulation 30 (LODR)-Updates")
    news("o1", "OLDNEWS", at(dt.date(2026, 6, 4), 11, 0), "OLDNEWS bags order from a private client")  # Thursday: before Friday's close
    news("w1", "WEEKEND", at(dt.date(2026, 6, 6), 10, 0), "WEEKEND receives approval for a new plant")  # Saturday: covered
    news("r1", "RESULTS", at(FRI, 19, 0), "Financial Results for the quarter ended March 31, 2026")
    news("a1", "AFTERCLOSE", at(MON, 16, 0), "AFTERCLOSE bags order worth Rs 90 crore")  # after Monday's close: cannot explain Monday
    for pe, rev, prof in (("2026-03-31", 1.2e10, 1e9), ("2025-03-31", 1.0e10, 1.25e9)):
        conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, available_on, source) VALUES ('IN','RESULTS',%s,TRUE,%s,%s,%s,'test')",
                     (pe, rev, prof, FRI if pe == "2026-03-31" else dt.date(2025, 5, 1)))
    conn.commit()
    return conn


def explained(conn):
    me.explain(conn, "IN", MON, reader=None)
    got = me.latest(conn, "IN", MON)
    return {x["symbol"]: x for x in got["gain"] + got["loss"]}


def test_the_window_runs_from_the_previous_close_over_a_weekend(movers):
    by = explained(movers)
    assert by["WEEKEND"]["cause"] == "news" and "approval" in by["WEEKEND"]["cause_text"]  # Saturday's filing explains Monday
    assert by["NEWSWINS"]["cause"] == "news"  # Friday after the close
    assert by["OLDNEWS"]["cause"] == "none"  # Thursday's news is before the previous close
    assert by["AFTERCLOSE"]["cause"] == "none"  # news after Monday's close cannot explain Monday
    a, b = me.news_window(movers, "IN", MON)
    assert a == at(FRI, 15, 30) and b == at(MON, 15, 30)


def test_the_window_covers_a_holiday(movers):
    movers.execute("INSERT INTO market_holidays (market, holiday_date, description) VALUES ('IN', %s, 'test')", (MON,)) if False else None
    tue = dt.date(2026, 6, 9)
    movers.execute("INSERT INTO market_holidays (market, holiday_date) VALUES ('IN', %s)", (MON,))
    movers.commit()
    a, _ = me.news_window(movers, "IN", tue)
    assert a == at(dt.date(2026, 6, 5), 15, 30)  # Monday was a holiday: the window starts at Friday's close


def test_company_news_beats_a_sector_move_and_the_sector_needs_a_matching_move(movers):
    by = explained(movers)
    assert by["NEWSWINS"]["cause"] == "news"  # +5% in a +4% sector, but there is company news: the news wins
    assert by["SECTORONLY"]["cause"] == "sector" and "Chemicals median +4.0% across 9 stocks" in by["SECTORONLY"]["cause_text"]
    assert by["TOOBIG"]["cause"] == "none"  # +9% is more than 1.5 x the sector's +4%
    assert by["OPPOSITE"]["cause"] == "none"  # fell while the sector rose


def test_an_nse_clarification_on_price_or_volume_is_an_exchange_query_with_no_news(movers):
    by = explained(movers)
    assert by["EXCHQ"]["cause"] == "exchange_query" and "exchange query: no news" in by["EXCHQ"]["cause_text"]
    for h in ("Clarification on price movement", "Clarification sought from the company regarding increase in volume", "Clarification - Spurt in volume"):
        assert me.EXCHANGE_QUERY_RE.search(h)
    assert not me.EXCHANGE_QUERY_RE.search("Bagging of orders worth Rs 10 crore")
    assert by["GENERIC"]["cause"] == "none"  # an "Updates" notice explains nothing
    movers.execute("UPDATE movers_explained SET big = TRUE WHERE symbol = 'EXCHQ'")
    movers.commit()
    assert me.weekly_no_news(movers, "IN")[0]["no_news"] >= 1  # an exchange query counts as no news in the weekly tally


def test_results_name_their_figures_and_the_line_names_the_catalyst(movers):
    by = explained(movers)
    assert by["RESULTS"]["cause"] == "results"
    t = by["RESULTS"]["cause_text"]
    assert "quarter ended Mar 2026" in t and "revenue ₹1,200 cr (+20% y/y)" in t and "profit ₹100 cr (-20% y/y)" in t
    n = by["NEWSWINS"]["cause_text"]
    assert "order win ₹488 cr from Ministry of Defence over 3 years (large)" in n


def test_etfs_and_leveraged_products_are_not_movers(movers):
    me.explain(movers, "IN", MON, reader=None)
    assert movers.execute("SELECT count(*) FROM movers_explained WHERE symbol = 'GDXU'").fetchone()[0] == 0
    assert nx.is_fund_like("MicroSectors Gold 3X Leveraged ETN", "Stock") and nx.is_fund_like("Some Fund", "ETF") and not nx.is_fund_like("Oracle Corporation", "Stock")


# ----------------------------------------------------------------------------- the one-liner
CAT = {"type": "order_win", "amount": 488.0, "unit": "INR_cr", "bucket": "large", "client": "Ministry of Defence", "period": "3 years",
       "headline": "Bagging/Receiving of orders/contracts"}
C_NEWS = {"cause": "news", "facts": CAT["headline"], "catalyst": CAT}
FACTS = "The stock moved +5.0% on the day (+5.0% against the index). Item: Bagging/Receiving of orders/contracts. Stated value: 488 rupees crore. Client: Ministry of Defence. Period: 3 years."


def test_a_good_sentence_names_the_item_and_a_vacuous_or_wrong_one_is_refused():
    assert me.line_ok("Won a ₹488 crore order from the Ministry of Defence over 3 years.", C_NEWS, FACTS)
    assert not me.line_ok("The stock rose due to updates.", C_NEWS, FACTS)  # vacuous
    assert not me.line_ok("Results date was on record.", C_NEWS, FACTS)
    assert not me.line_ok("Won a ₹500 crore order from the Ministry of Defence.", C_NEWS, FACTS)  # a number that is not in the item
    assert not me.line_ok("Won a big order from the Ministry of Defence.", C_NEWS, FACTS)  # does not name the amount
    assert not me.line_ok("Won a ₹488 crore order from a private client.", C_NEWS, FACTS)  # does not name the client


def test_a_raised_target_is_never_written_as_lowered():
    facts = "The stock moved +2.0% on the day (+1.0% against the index). Item: Argus raises target price to 180 from 170."
    c = {"cause": "news", "facts": "Argus raises target price to 180 from 170"}
    assert me.facts_direction(c["facts"])[0] == 1
    assert not me.line_ok("Argus lowered its target price from 170 to 180.", c, facts)  # the Argus error
    assert me.line_ok("Argus raised its target price from 170 to 180.", c, facts)
    assert me.facts_direction("Broker cuts target price to 150 from 170")[0] == -1


def test_a_bad_model_sentence_falls_back_to_the_rule_line(movers):
    class Liar:
        def sentence(self, system, user):
            return "Shares moved due to updates and a ₹9,999 crore order."

    me.explain(movers, "IN", MON, reader=Liar())
    row = movers.execute("SELECT cause_text, llm FROM movers_explained WHERE symbol = 'NEWSWINS'").fetchone()
    assert row[1] is False and "order win ₹488 cr from Ministry of Defence" in row[0]


# ----------------------------------------------------------------------------- US: the right company, no funds
def test_us_news_is_matched_by_company_name_not_only_ticker(conn):
    instrument(conn, "ORCL", "US", "Oracle Corporation")
    instrument(conn, "ORCO", "US", "Oracle Commodity Holding Corp")
    instrument(conn, "PURR", "US", "Hyperliquid Strategies Inc")
    day = dt.date(2026, 6, 8)
    heads = {"o1": ("ORCL", "Oracle Commodity Holding Corp. wins supply contract in Texas"), "o2": ("ORCL", "Oracle wins $10 billion cloud contract"),
             "o3": ("ORCL", "Defiance launches 2x leveraged ETF on Oracle, wins listing"), "p1": ("PURR", "PURR token rallies as memecoin contract wins grow"),
             "p2": ("PURR", "Hyperliquid Strategies wins approval to buy back shares")}
    for nid, (sym, head) in heads.items():
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) VALUES (%s,'US',%s,%s,%s,'','alpaca','news')",
                     (nid, sym, at(dt.date(2026, 6, 5), 17, 0, NY), head))
    conn.commit()
    got = {i["news_id"] for i in nx.pending(conn, "US", MODEL, 1, day - dt.timedelta(days=30), {"ORCL", "PURR"}, 50, CFG)}
    assert got == {"o2", "p2"}  # another "Oracle", a fund launch and a token are not these companies
    assert {r[0] for r in conn.execute("SELECT news_id FROM news_catalyst_seen WHERE status = 'other_entity'")} == {"o1", "o3", "p1"}  # and are not looked at again
    assert nx.entity_ok("ORCL", "Oracle Corporation", "Stocks to watch", "Oracle (NYSE: ORCL) rises") and not nx.entity_ok("ORCL", "Oracle Corporation", "Foo (NASDAQ: XYZ) and oracle")


def test_us_movers_link_only_news_about_the_company(conn):
    instrument(conn, "ORCL", "US", "Oracle Corporation")
    instrument(conn, "ORCO", "US", "Oracle Commodity Holding Corp")
    for nid, head in (("o1", "Oracle Commodity Holding Corp. wins supply contract in Texas"), ("o2", "Oracle wins a cloud deal with a US bank")):
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, summary, source, kind) VALUES (%s,'US','ORCL',%s,%s,'','alpaca','news')",
                     (nid, at(dt.date(2026, 6, 5), 17, 0, NY), head))
    conn.commit()
    out = me.linked(conn, "US", ["ORCL"], dt.date(2026, 6, 8), me.load_config())
    assert [x["news_id"] for x in out["ORCL"]["other"]] == ["o2"]


# ============================================================================= 5. the backlog progress
def test_progress_counts_read_and_to_read_and_is_stored_for_the_tab(nse):
    conn = nse.conn
    conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) SELECT 'IN_LIQ', %s, id, 1, 1e9 FROM instruments WHERE symbol = 'BAGCO'", (dt.date.today(),))
    now = dt.datetime.now(IST)
    for i in range(4):  # move the planted news to recent days so it is inside the window
        conn.execute("UPDATE news_items SET published_at = %s WHERE id = %s", (now - dt.timedelta(days=i + 1), f"p{i}"))
    conn.commit()
    before = nx.progress(conn, "IN", CFG)
    assert before["total"] == 4 and before["read"] == 0 and before["to_read"] == 4
    nx.run_extraction(conn, "IN", PdfReader(), Pdfs({}), limit=2, cfg=CFG, sleep=lambda s: None)
    after = nx.progress(conn, "IN", CFG)
    assert after["read"] == 2 and after["to_read"] == 2 and after["nights_left"] == 1
    p = nx.store_progress(conn, "IN", {"unsized_why": {"x": 1}}, CFG)
    stored = news_study.latest(conn, "IN", "progress")
    assert stored["read"] == p["read"] == 2 and stored["unsized_why"] == {"x": 1}
    assert CFG["extract"]["since_days"] == 730 and CFG["extract"]["extra_by_turnover"] == 500  # two years, liquid + the next 500, newest first


def test_the_tab_view_shows_progress_even_before_any_study_has_run(conn):
    from jineeei.web import services

    with pytest.raises(services.NoData):
        services.news_study_view(conn, "IN")
    nx.store_progress(conn, "IN", None, CFG)
    d = services.news_study_view(conn, "IN")
    assert d["progress"]["total"] == 0 and d["intraday"] is None and d["study"] is None
