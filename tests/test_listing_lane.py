# ruff: noqa: F811  (the fixtures come from test_trades and are used by name)
"""Phase E of the Recommended hub: the New listings lane (pool source, wildcard on the page / Trades / Telegram, shadow), ADR results
dates (6-K), listing kind from SEC filings, when-issued stitching, the Stock-page chip."""

from __future__ import annotations

import datetime as dt

import pytest
from test_trades import (  # noqa: F401
    CLOSE,
    MON,
    RUN_AT,
    SYMS,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
    put_eval,
)

from jineeei.collectors import us_events
from jineeei.research import new_listings, pool, pool_eval, trade_messages, trade_record, trades
from jineeei.web import services

D = dt.date
LANE = ["IN030", "IN031", "IN032", "IN033"]  # new-listing pool entries: 030 has a lock-up in the hold, 031 is red


# ------------------------------------------------------------------ ADR results dates, listing kind
def test_a_foreign_issuers_results_6k_is_a_results_date_but_other_6ks_are_not():
    sub = {"filings": {"recent": {
        "form": ["6-K", "6-K", "6-K", "8-K", "20-F"],
        "primaryDocDescription": ["Press release: second quarter 2026 financial results", "Monthly notice of share repurchase",
                                  "Interim financial statements", "Press release: earnings", "Annual report"],
        "filingDate": ["2026-07-24", "2026-07-30", "2026-08-28", "2026-07-25", "2026-03-31"],
    }}}  # fmt: skip
    assert us_events.parse_sec_6k(sub) == [D(2026, 7, 24), D(2026, 8, 28)]
    assert us_events.parse_sec_6k(None) == []


def test_listing_kind_is_read_from_the_sec_filings():
    listed = D(2026, 7, 10)

    def j(forms, dates=None):
        return {"filings": {"recent": {"form": forms, "filingDate": dates or ["2026-06-20"] * len(forms)}}}

    assert us_events.listing_kind_from_filings(j(["F-1", "424B4", "6-K", "6-K"]), listed) == "adr_listing"  # a foreign issuer, as SK Hynix
    assert us_events.listing_kind_from_filings(j(["S-1", "424B4", "10-Q", "8-K"]), listed) == "ipo"
    assert us_events.listing_kind_from_filings(j(["S-1"], ["2025-01-05"]), listed) == "direct"  # prospectus far before the listing
    assert us_events.listing_kind_from_filings(j(["10-K", "8-K"]), listed) == "direct"
    assert us_events.listing_kind_from_filings({}, listed) is None  # SEC knows nothing: stay unknown


class FakeSec:
    def __init__(self, by_cik):
        self.by_cik = by_cik

    def get(self, url):
        if url == us_events.TICKERS:
            return {str(i): {"ticker": t, "cik_str": c} for i, (t, c) in enumerate([("NEWC", 1), ("OWNR", 2)])}
        return self.by_cik[int(url.split("CIK")[1][:10])]


def test_nightly_classifier_never_overrides_the_owner(conn):
    recent = dt.date.today() - dt.timedelta(days=60)
    for s in ("NEWC", "OWNR"):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type, listed_on) VALUES ('US', %s, '', 'USD', 'Stock', %s)", (s, recent))
    conn.commit()
    new_listings.set_kind(conn, "US", "OWNR", "unknown")  # the owner says: leave it unknown (and set)
    ipo = {"filings": {"recent": {"form": ["S-1", "424B4"], "filingDate": [(recent - dt.timedelta(days=20)).isoformat()] * 2}}}
    n = us_events.collect_listing_kinds(conn, FakeSec({1: ipo, 2: ipo}))
    kinds = dict(conn.execute("SELECT symbol, listing_kind FROM instruments WHERE market = 'US' AND symbol IN ('NEWC', 'OWNR')").fetchall())
    assert n == 1 and kinds == {"NEWC": "ipo", "OWNR": "unknown"}
    assert conn.execute("SELECT count(*) FROM lockups WHERE market = 'US' AND symbol = 'NEWC'").fetchone()[0] >= 1  # an IPO gets its lock-up estimate


# ------------------------------------------------------------------ when-issued stitching
def _bars(conn, sym, days, start_close=100.0):
    iid = conn.execute("SELECT id FROM instruments WHERE market = 'US' AND symbol = %s", (sym,)).fetchone()[0]
    for i, d in enumerate(days):
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, adj_close, volume, source) "
                     "VALUES (%s, %s, 1, 1, 1, %s, %s, 10, 'test')", (d, iid, start_close + i, start_close + i))  # fmt: skip


def test_when_issued_bars_move_to_the_real_ticker(conn):
    for s in ("SKHY", "SKHYV", "ADV", "AD"):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('US', %s, '', 'USD', 'Stock')", (s,))
    _bars(conn, "SKHYV", [D(2026, 7, 10)])  # day one, under the when-issued ticker
    _bars(conn, "SKHY", [D(2026, 7, 13), D(2026, 7, 14), D(2026, 7, 15)])
    _bars(conn, "ADV", [D(2026, 1, 5), D(2026, 1, 6)])  # an unrelated stock that merely ends in V
    _bars(conn, "AD", [D(2026, 6, 1), D(2026, 6, 2)])
    conn.commit()
    done = new_listings.stitch_when_issued(conn)
    assert done == [{"from": "SKHYV", "to": "SKHY", "bars_moved": 1, "first_day": D(2026, 7, 10)}]
    days = [r[0] for r in conn.execute("SELECT trade_date FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                                       "WHERE i.symbol = 'SKHY' ORDER BY 1").fetchall()]
    assert days == [D(2026, 7, 10), D(2026, 7, 13), D(2026, 7, 14), D(2026, 7, 15)]
    assert conn.execute("SELECT active FROM instruments WHERE symbol = 'SKHYV'").fetchone()[0] is False
    assert conn.execute("SELECT listed_on FROM instruments WHERE symbol = 'SKHY'").fetchone()[0] == D(2026, 7, 10)
    assert conn.execute("SELECT count(*) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.symbol = 'ADV'").fetchone()[0] == 2
    assert new_listings.stitch_when_issued(conn) == []  # nothing left to do


# ------------------------------------------------------------------ the pool source
def test_pool_source_takes_breakouts_first_then_momentum_without_repeats(mkt):
    ids = dict(mkt.execute("SELECT symbol, id FROM instruments WHERE market = 'IN'").fetchall())
    for sym, bo, mo in [("IN030", 1, None), ("IN031", 2, 1), ("IN032", None, 2), ("IN033", None, 3), ("IN034", None, 4), ("IN035", None, 5), ("IN036", None, 6)]:
        mkt.execute("INSERT INTO features_daily (market, as_of, symbol, instrument_id, rule_listing_breakout_rank, rule_listing_momentum_rank) "
                    "VALUES ('IN', %s, %s, %s, %s, %s)", (CLOSE, sym, ids[sym], bo, mo))  # fmt: skip
    mkt.commit()
    rows = pool._new_listing(mkt, "IN", CLOSE)
    assert [(r[1], r[3]) for r in rows] == [("IN030", "listing_breakout"), ("IN031", "listing_breakout"), ("IN032", "listing_momentum"),
                                           ("IN033", "listing_momentum"), ("IN034", "listing_momentum")]  # the lane's top 5
    assert pool._insert(mkt, rows) == 5
    assert "new_listing" in pool.SOURCES and pool.SOURCE_LABEL["new_listing"] == "New listings"


# ------------------------------------------------------------------ the wildcard: page, Trades, Telegram, shadow
@pytest.fixture
def lane(acct, mkt):
    for k, sym in enumerate(LANE, 1):
        mkt.execute("INSERT INTO recommended_pool (market, symbol, source, detail, added_on, rank, created_at) "
                    "VALUES ('IN', %s, 'new_listing', 'listing_breakout', %s, %s, %s)", (sym, CLOSE, k, RUN_AT))  # fmt: skip
        put_eval(mkt, sym, "red" if sym == "IN031" else "green")
    mkt.execute("INSERT INTO lockups (market, symbol, unlock_date, kind, estimated) VALUES ('IN', 'IN030', %s, 'in_anchor_30', TRUE)", (CLOSE + dt.timedelta(days=10),))
    mkt.commit()
    return mkt


def test_wildcard_is_the_first_lane_stock_that_is_not_red_held_or_locked_up(lane):
    rec = pool_eval.recommended_top(lane, "IN")
    assert [r["symbol"] for r in rec["rows"]] == SYMS[:10]  # the ranking itself is untouched by the lane
    assert [w["symbol"] for w in rec["wildcards"]] == LANE
    ev = {s: {"verdict": "red" if s == "IN031" else "green"} for s in LANE}
    assert [w["symbol"] for w in pool_eval.wildcard_pick(lane, "IN", CLOSE, rec["wildcards"], ev)] == ["IN032"]  # 030 locked up, 031 red
    assert [w["symbol"] for w in pool_eval.wildcard_pick(lane, "IN", CLOSE, rec["wildcards"], ev, held={"IN032"})] == ["IN033"]
    # a run frozen before the lane's entries existed does not know them
    assert pool_eval.recommended_top(lane, "IN", created_before=RUN_AT - dt.timedelta(hours=1))["wildcards"] == []


def test_buy_day_adds_the_wildcard_row_on_top_of_the_top_list_and_it_can_be_chosen(lane):
    bd = trades.build_buy_day(lane, "IN", MON)
    c = {x["symbol"]: x for x in bd["candidates"]}
    assert [x["symbol"] for x in bd["top"] if not x.get("wildcard")] == [x["symbol"] for x in bd["top"]][:-1]
    wild = [x for x in bd["top"] if x.get("wildcard")]
    assert [w["symbol"] for w in wild] == ["IN032"] and wild[0]["top_rank"] is None and wild[0]["lane"] == "new_listing"
    assert bd["top"][-1]["symbol"] == "IN032" and len([x for x in bd["top"] if not x.get("wildcard")]) == 5  # top 5 + 1
    assert "lock-up" in c["IN030"]["excluded"] and "red" in c["IN031"]["excluded"]
    assert not c["IN033"]["in_top"]  # one wildcard only
    out = trades.choose_buys(lane, "IN", bd["id"], ["IN032", bd["top"][0]["symbol"]])
    assert out["current_choice"]["symbols"][0] == "IN032"
    # the page shows the same wildcard
    page = next(x for x in services.lanes_view(lane, "IN") if x["key"] == "listings")
    assert [p["symbol"] for p in page["picks"] if p["wildcard"]] == ["IN032"] and page["status"] == "experimental"
    assert {"features", "lockups", "timing", "evaluation", "listing_kind"} <= set(page["picks"][0])
    # Telegram marks it
    text = trade_messages.buy_day_text(lane, "IN", bd)
    assert "★ new listing IN032" in text and "untested lane" in text


def test_wildcard_off_means_no_extra_row(lane, monkeypatch):
    monkeypatch.setattr(pool_eval, "wildcard_count", lambda: 0)
    bd = trades.build_buy_day(lane, "IN", MON)
    assert not any(x.get("wildcard") for x in bd["candidates"])
    assert pool_eval.recommended_top(lane, "IN")["wildcards"] == []


def test_wildcard_always_has_a_paper_shadow_with_a_control_and_stays_out_of_the_top_list_shadow(lane):
    bd = trades.build_buy_day(lane, "IN", MON)
    out = trade_record.ensure_shadows(lane, "IN")
    assert not out["errors"], out
    keys = {x["key"]: x for x in out["lists"]}
    wk = trade_record.shadow_key(MON, trade_record.WILD)
    assert keys[wk]["saved"] == 1
    kinds = dict(lane.execute("SELECT kind, count(*) FROM paper_picks WHERE market = 'IN' AND list_key = %s GROUP BY kind", (wk,)).fetchall())
    assert kinds == {"algo": 1, "control": 1}
    main = {r[0] for r in lane.execute("SELECT symbol FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = 'algo'",
                                       (trade_record.shadow_key(MON, trade_record.MAIN),)).fetchall()}
    # the main shadow follows the research list (the old rules, no lane or stage filter), not the buy list: a Falling stock is out of the buy list only
    assert "IN032" not in main and main == {x["symbol"] for x in bd["research_top"] if not x.get("wildcard")}
    assert trade_record.ensure_shadows(lane, "IN")["lists"][1]["reason"] == "unchanged"  # a second pass changes nothing
    page = next(x for x in services.lanes_view(lane, "IN") if x["key"] == "listings")
    assert page["shadow"]["lists"] >= 1


# ------------------------------------------------------------------ the Stock page chip
def test_stock_page_chip_for_a_stock_listed_less_than_a_year_ago(mkt):
    assert services.stock(mkt, "IN", "IN040")["listing"] is None  # listed long ago: no chip
    mkt.execute("UPDATE instruments SET listed_on = (SELECT max(trade_date) - 200 FROM ohlcv_daily WHERE instrument_id = instruments.id) "
                "WHERE market = 'IN' AND symbol = 'IN040'")
    mkt.commit()
    chip = services.stock(mkt, "IN", "IN040")["listing"]
    assert chip and chip["age"] < 252 and chip["high_since_listing"] and 0 < chip["near_high_l"] <= 1 and "lockups" in chip
