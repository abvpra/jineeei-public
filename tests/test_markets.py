"""US whole-market master, liquidity universes and per-market gap checks."""

import datetime as dt
from decimal import Decimal

from jineeei import universes
from jineeei.checks import gaps
from jineeei.collectors import us_eod, us_reference
from jineeei.db import InstrumentCache, upsert


def test_listing_classification(fixture_text):
    rows = {
        r["vendor_symbol"]: r
        for r in us_reference.parse_listing(fixture_text("av_listing_active.csv"))
    }
    assert rows["AAPL"]["asset_type"] == "Stock"
    assert rows["BRK-B"]["asset_type"] == "Stock" and rows["BRK-B"]["symbol"] == "BRK.B"
    assert rows["INFY"]["asset_type"] == "Stock"  # ADRs count as stocks
    assert rows["SPY"]["asset_type"] == "ETF"
    assert rows["AAAC"]["asset_type"] == "ETF"  # mislabelled "Stock" by vendor
    for junk in ("BAC-P-L", "AAC-U", "XYZW", "-P-HIZ", "AAOX"):  # pref, units, warrants, odd, 2x
        assert rows[junk]["asset_type"] != "Stock", junk
    assert rows["AAPL"]["listed_on"] == dt.date(1980, 12, 12) and rows["AAPL"]["active"]


def test_delisted_parse(fixture_text):
    rows = us_reference.parse_listing(fixture_text("av_listing_delisted.csv"))
    twtr = next(r for r in rows if r["symbol"] == "TWTR")
    assert twtr["delisted_on"] == dt.date(2022, 10, 28) and not twtr["active"]


def test_symbols_to_collect(conn, fixture_text):
    us_reference.store_listing(
        conn, us_reference.parse_listing(fixture_text("av_listing_active.csv"))
    )
    us_reference.store_listing(
        conn, us_reference.parse_listing(fixture_text("av_listing_delisted.csv"))
    )
    us_eod.sync_us_universe(conn)
    daily = us_eod.symbols_to_collect(conn, dt.date(2026, 10, 1))
    assert {"AAPL", "BRK.B", "MSFT", "INFY", "SPY", "XLK"} <= set(daily)
    assert "TWTR" not in daily and "AAC.U" not in daily and "AAA" not in daily
    backfill = us_eod.symbols_to_collect(conn, dt.date(2016, 1, 1), include_delisted=True)
    assert "TWTR" in backfill


def _seed_prices(conn, market, n_stocks, days, start=dt.date(2026, 9, 1)):
    """Stock k trades k*1000 shares at price 10 + k, every weekday."""
    cache = InstrumentCache(conn)
    ccy = "INR" if market == "IN" else "USD"
    series = "EQ" if market == "IN" else ""
    rows, d, sessions = [], start, []
    while len(sessions) < days:
        if d.weekday() < 5:
            sessions.append(d)
        d += dt.timedelta(days=1)
    for k in range(1, n_stocks + 1):
        iid = cache.get(market, f"S{k}", series, currency=ccy, asset_type="Stock")
        price = Decimal(10 + k)
        for s in sessions:
            rows.append((s, iid, price, price, price, price, 1000 * k, price * 1000 * k, "test"))
    upsert(
        conn,
        "ohlcv_daily",
        [
            "trade_date",
            "instrument_id",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "turnover",
            "source",
        ],
        ["instrument_id", "trade_date"],
        rows,
    )
    conn.commit()
    return sessions


def test_liquidity_universe_is_point_in_time(conn, monkeypatch):
    monkeypatch.setitem(
        universes.UNIVERSES,
        "US",
        universes.LiquidityUniverse(
            "US_LIQ", "US", 3, 12.0, eligibility_sql="i.asset_type = 'Stock'"
        ),
    )
    sessions = _seed_prices(conn, "US", 5, 25)
    n = universes.build(conn, "US", sessions[0], sessions[-1])
    # Needs 20 sessions of history: only the last 6 days qualify; top 3 by traded value each day.
    assert n == 6 * 3
    members = universes.members_as_of(conn, "US", sessions[-1])
    assert [sym for _, sym in members] == ["S5", "S4", "S3"]  # S1 fails the $12 minimum price
    assert universes.members_as_of(conn, "US", sessions[10]) == []  # nothing known that early
    assert universes.missing_dates(conn, "US", sessions[0], sessions[-1]) == sessions[:19]


def test_gap_check_flags_missing_liquid_member(conn, monkeypatch):
    monkeypatch.setitem(
        universes.UNIVERSES,
        "US",
        universes.LiquidityUniverse(
            "US_LIQ", "US", 3, 1.0, eligibility_sql="i.asset_type = 'Stock'"
        ),
    )
    sessions = _seed_prices(conn, "US", 5, 25)
    universes.build(conn, "US", sessions[0], sessions[-1])
    last = sessions[-1]
    conn.execute(
        "DELETE FROM ohlcv_daily o USING instruments i WHERE i.id = o.instrument_id "
        "AND i.symbol = 'S5' AND o.trade_date = %s",
        (last,),
    )
    conn.commit()
    rep = gaps.check(conn, "US", days=7, end=last)
    assert rep.events == {str(last): ["S5 (no bar)"]}  # halt/delisting, day itself is complete
    assert rep.ok, rep.summary()


def test_gap_check_flags_sparse_us_days_and_pinned(conn, monkeypatch):
    """The 2026 situation: only a handful of stocks per day while the master lists many."""
    sessions = _seed_prices(conn, "US", 5, 25)
    cache = InstrumentCache(conn)
    for k in range(6, 21):  # 15 more listed stocks that have no bars at all
        cache.get("US", f"S{k}", "", currency="USD", asset_type="Stock")
    us_eod.sync_us_universe(conn)  # pinned ETFs/ADRs: no bars either
    rep = gaps.check(conn, "US", days=7, end=sessions[-1])
    assert not rep.ok
    assert rep.partial_sessions and rep.partial_sessions[-1] == sessions[-1]
    assert "expected >=" in rep.summary()


def test_gap_check_in_series_move(conn, monkeypatch):
    monkeypatch.setitem(
        universes.UNIVERSES,
        "IN",
        universes.LiquidityUniverse("IN_LIQ", "IN", 500, 1.0, eligibility_sql="i.series = 'EQ'"),
    )
    sessions = _seed_prices(conn, "IN", 3, 25)
    upsert(
        conn,
        "index_daily",
        ["trade_date", "market", "index_name", "close", "source"],
        ["market", "index_name", "trade_date"],
        [(d, "IN", "NIFTY 100", 25000, "test") for d in sessions],
    )
    universes.build(conn, "IN", sessions[0], sessions[-1])
    last = sessions[-1]
    cache = InstrumentCache(conn)
    be = cache.get("IN", "S3", "BE", currency="INR", asset_type="Stock")
    conn.execute(
        "UPDATE ohlcv_daily o SET instrument_id = %s FROM instruments i "
        "WHERE i.id = o.instrument_id AND i.symbol = 'S3' AND i.series = 'EQ' "
        "AND o.trade_date = %s",
        (be, last),
    )
    conn.commit()
    rep = gaps.check(conn, "IN", days=7, end=last)
    assert rep.events == {str(last): ["S3 (traded as BE)"]}
    assert rep.ok, rep.summary()


def test_alpaca_end_is_always_a_past_timestamp():
    # 07:30 IST Sat = 22:00 ET Fri: the case that returned 403 with a bare date
    now = dt.datetime(2026, 10, 17, 2, 0, tzinfo=dt.UTC)
    assert us_eod.alpaca_end(dt.date(2026, 10, 16), now) == "2026-10-17T01:44:00Z"
    # Backfill chunk ending in the past: end of that New York day
    assert us_eod.alpaca_end(dt.date(2025, 12, 31), now) == "2026-01-01T04:59:59Z"  # EST
    assert us_eod.alpaca_end(dt.date(2025, 7, 1), now) == "2025-07-02T03:59:59Z"  # EDT


def test_complete_dates_needs_ok_run_and_coverage(conn):
    sessions = _seed_prices(conn, "US", 10, 6)
    a, b = sessions[0], sessions[-1]
    # Rows exist but no run recorded them -> not complete (e.g. a run that crashed mid-way).
    assert us_eod.complete_dates(conn, a, b) == set()
    conn.execute(
        "INSERT INTO ingest_runs (collector, range_from, target_date, status) "
        "VALUES ('us_eod', %s, %s, 'ok')",
        (a, b),
    )
    conn.commit()
    assert us_eod.complete_dates(conn, a, b) == set(sessions)
    # Old small symbol list: same run, but the master now lists far more stocks.
    cache = InstrumentCache(conn)
    for k in range(11, 41):
        cache.get("US", f"S{k}", "", currency="USD", asset_type="Stock")
    conn.commit()
    assert us_eod.complete_dates(conn, a, b) == set()


def test_gap_check_needs_benchmark_index(conn):
    sessions = _seed_prices(conn, "IN", 3, 5)
    rep = gaps.check(conn, "IN", days=7, end=sessions[-1])
    assert rep.missing_symbols[str(sessions[-1])] == ["NIFTY 100 (index)"]
    assert not rep.ok
