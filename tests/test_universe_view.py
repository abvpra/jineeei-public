"""v_universe_latest: the newest snapshot of each universe (migration 0069 made it fast; the rows are the same as before)."""

import datetime as dt


def test_the_view_returns_only_the_newest_snapshot_of_each_universe(conn):
    for i, sym in enumerate(("AAA", "BBB", "CCC"), 1):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', %s, 'EQ', 'INR', 'Stock')", (sym,))
    ids = {r[1]: r[0] for r in conn.execute("SELECT id, symbol FROM instruments").fetchall()}
    snap = lambda uni, day, sym, rank: conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES (%s, %s, %s, %s, 1)", (uni, day, ids[sym], rank))
    d1, d2, d3 = dt.date(2026, 11, 1), dt.date(2026, 11, 2), dt.date(2026, 11, 3)
    snap("IN_LIQ", d1, "AAA", 1)
    snap("IN_LIQ", d2, "AAA", 2)
    snap("IN_LIQ", d2, "BBB", 1)
    snap("US_LIQ", d1, "CCC", 1)  # a universe whose newest day is older than the other's
    snap("OTHER", d3, "CCC", 5)
    rows = conn.execute("SELECT universe, as_of, symbol, rank FROM v_universe_latest ORDER BY universe, rank").fetchall()
    assert rows == [("IN_LIQ", d2, "BBB", 1), ("IN_LIQ", d2, "AAA", 2), ("OTHER", d3, "CCC", 5), ("US_LIQ", d1, "CCC", 1)]
    assert conn.execute("SELECT count(*) FROM v_universe_latest WHERE universe = 'NOPE'").fetchone()[0] == 0
    assert "market" in [d.name for d in conn.execute("SELECT * FROM v_universe_latest LIMIT 0").description]  # the instrument's columns are still there
