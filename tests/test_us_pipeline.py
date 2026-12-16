"""End-to-end US daily path with stubbed Alpha Vantage and Alpaca: listing -> bars ->
universe -> gap check. Exercises the same code the daily-us job runs."""

import datetime as dt

from jineeei import universes
from jineeei.checks import gaps
from jineeei.collectors import us_eod, us_reference


class FakeAlpaca:
    """Serves a flat price series for every requested symbol, with pagination."""

    feed = "sip"

    def __init__(self, sessions):
        self.sessions = sessions
        self.calls = []

    def daily_bars(self, symbols, start, end, adjustment):
        self.calls.append((tuple(symbols), adjustment))
        out = {}
        for k, sym in enumerate(symbols, 1):
            out[sym] = [
                {
                    "t": f"{d.isoformat()}T04:00:00Z",
                    "o": 20 + k,
                    "h": 21 + k,
                    "l": 19 + k,
                    "c": 20 + k,
                    "v": 1000 * k,
                    "n": 10,
                    "vw": 20 + k,
                }
                for d in self.sessions
                if start <= d <= end
            ]
        return out


def test_us_daily_pipeline(conn, fixture_text, monkeypatch):
    listings = {
        "active": fixture_text("av_listing_active.csv"),
        "delisted": fixture_text("av_listing_delisted.csv"),
    }
    monkeypatch.setattr(us_reference, "fetch", lambda state: listings[state])
    monkeypatch.setattr(us_reference, "MIN_ACTIVE_ROWS", 10)  # fixture is a small sample

    us_eod.sync_us_universe(conn)
    us_reference.collect(conn)
    run = conn.execute(
        "SELECT status, message FROM ingest_runs WHERE collector='us_listing'"
    ).fetchone()
    assert run[0] == "ok", run

    sessions = [
        d
        for d in (dt.date(2026, 9, 1) + dt.timedelta(n) for n in range(45))
        if d.weekday() < 5 and d != dt.date(2026, 9, 7)
    ][:25]  # skip Labor Day
    fake = FakeAlpaca(sessions)
    n = us_eod.collect_range(conn, sessions[0], sessions[-1], client=fake)
    symbols = us_eod.symbols_to_collect(conn, sessions[0])
    assert n == len(symbols) * len(sessions)
    assert all(adj in ("raw", "all") for _, adj in fake.calls)
    adj = conn.execute("SELECT count(*) FROM ohlcv_daily WHERE adj_close IS NULL").fetchone()[0]
    assert adj == 0

    universes.build(conn, "US", sessions[0], sessions[-1])
    members = universes.members_as_of(conn, "US", sessions[-1])
    assert members and all(sym != "SPY" for _, sym in members)  # ETFs never in US_LIQ

    rep = gaps.check(conn, "US", days=10, end=sessions[-1])
    assert rep.ok, rep.summary()
