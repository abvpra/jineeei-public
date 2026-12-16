"""Phase D of the Recommended hub: the catalyst lane "Results in 10 sessions"."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.collectors import us_events
from jineeei.research import catalyst, pool_eval
from jineeei.research import mover_features as mf

CFG = catalyst.load_config()
AS_OF = dt.date(2026, 3, 6)  # a Friday; the 10th session after it is Friday 20 March
NOW = dt.datetime(2026, 3, 6, 12, tzinfo=dt.UTC)  # before the next open


def test_the_stored_us_earnings_date_is_the_release_not_a_later_10q():
    """Only an 8-K that carries item 2.02 is an earnings release; a 10-Q (filed weeks later) or any other 8-K is not."""
    sub = {"filings": {"recent": {
        "form": ["8-K", "10-Q", "8-K", "8-K/A", "10-K", "8-K"],
        "items": ["2.02,9.01", "", "5.02", "2.02", "", "7.01,9.01"],
        "filingDate": ["2026-01-29", "2026-02-20", "2026-02-02", "2026-02-05", "2026-02-27", "2026-03-01"],
    }}}  # fmt: skip
    assert us_events.parse_sec_results(sub) == [dt.date(2026, 1, 29), dt.date(2026, 2, 5)]
    assert us_events.parse_sec_results({"filings": {"recent": {"form": ["10-Q"], "items": [""], "filingDate": ["2026-02-20"]}}}) == []


def test_a_calendar_date_counts_only_if_it_fits_the_quarterly_cadence():
    d = dt.date(2026, 3, 20)
    assert catalyst.cadence_ok(dt.date(2025, 12, 18), d, CFG)  # 92 days after the last release
    assert not catalyst.cadence_ok(dt.date(2026, 2, 10), d, CFG)  # a projection that is too soon
    assert not catalyst.cadence_ok(dt.date(2025, 6, 1), d, CFG)  # too late: a quarter was skipped
    assert not catalyst.cadence_ok(None, d, CFG)  # no release on record, nothing to confirm it against


def _seed(conn, market: str, n: int = 50):
    """`n` stocks with a mover_daily row on AS_OF (momentum rises with the number) as `mover-features` would write it."""
    rows = []
    syms = [f"S{i}" for i in range(n)]
    for i, s in enumerate(syms):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES (%s, %s, 'EQ', %s, 'Stock') "
                     "ON CONFLICT DO NOTHING", (market, s, "USD" if market == "US" else "INR"))  # fmt: skip
        rows.append({"as_of": pd.Timestamp(AS_OF), "symbol": s, "close": 100.0 + i, "price": 100.0 + i, "eligible": 1.0,
                     "hist_n": 400.0, "mom12_1": i / 100})  # fmt: skip
    conn.commit()
    ids = dict(conn.execute("SELECT symbol, id FROM instruments WHERE market = %s", (market,)).fetchall())
    t = pd.DataFrame(rows)
    for c in mf.ALL_COLS:
        if c not in t:
            t[c] = np.nan
    t["instrument_id"] = t["symbol"].map(ids).astype(int)
    mf._store(conn, market, t[["as_of", "symbol", "instrument_id", "close", *mf.ALL_COLS]])
    conn.commit()


def _event(conn, sym: str, d: dt.date, source: str):
    conn.execute("INSERT INTO event_dates (market, symbol, event_date, kind, source) VALUES ('US', %s, %s, 'results', %s) "
                 "ON CONFLICT DO NOTHING", (sym, d, source))  # fmt: skip


@pytest.fixture
def us(conn):
    _seed(conn, "US")
    # (stock, results date, last release): the top-momentum names have a calendar date, S10 is not a leader
    for sym, d, prev in [
        ("S49", dt.date(2026, 3, 20), dt.date(2025, 12, 18)),  # 10th session, fits the cadence  -> picked
        ("S48", dt.date(2026, 3, 20), dt.date(2026, 2, 10)),   # last release only 38 days before -> unconfirmed
        ("S47", dt.date(2026, 3, 11), dt.date(2025, 12, 10)),  # 3rd session                      -> outside the window
        ("S46", dt.date(2026, 3, 23), dt.date(2025, 12, 22)),  # 11th session, fits               -> picked
        ("S45", dt.date(2026, 3, 21), dt.date(2025, 12, 20)),  # a Saturday                       -> outside
        ("S44", dt.date(2026, 3, 20), None),                   # no release on record             -> unconfirmed
        ("S10", dt.date(2026, 3, 20), dt.date(2025, 12, 18)),  # fits, but not a momentum leader
    ]:  # fmt: skip
        _event(conn, sym, d, "alphavantage_calendar")
        if prev:
            _event(conn, sym, prev, "sec_8k")
    conn.commit()
    return conn


def test_picks_are_confirmed_momentum_leaders_in_the_window(us):
    u = catalyst.upcoming(us, "US", None, CFG)
    assert u["as_of"] == AS_OF
    assert [r["symbol"] for r in u["rows"]] == ["S49", "S46"]  # best momentum first
    a = u["rows"][0]
    assert a["sessions_ahead"] == 10 and a["results_date"] == "2026-03-20" and a["exit_date"] == "2026-03-19"
    assert u["rows"][1]["sessions_ahead"] == 11 and u["rows"][1]["exit_date"] == "2026-03-20"
    assert u["skipped"] == {"leaders": 11, "dated": 6, "unconfirmed": 2, "outside_window": 2}


def test_a_date_stored_after_the_signal_day_is_not_used(us):
    """Point in time: a calendar date for a window stock is only ever the one already stored on the signal day."""
    u = catalyst.upcoming(us, "US", AS_OF - dt.timedelta(days=7), CFG)
    assert u["rows"] == []  # no mover features that day at all


def test_every_run_saves_paper_lists_that_sell_the_session_before_results(us):
    r = catalyst.run(us, "US", now=NOW)
    assert [p["symbol"] for p in r["picks"]] == ["S49", "S46"]
    got = us.execute("SELECT list_key, horizon, source, target, stop FROM paper_batches WHERE market = 'US' "
                     "AND list_key LIKE 'lane-catalyst_us-%' ORDER BY horizon").fetchall()  # fmt: skip
    assert [g[1] for g in got] == [9, 10]  # entry session + the sessions up to the one before results
    assert all(g[2] == "lane" and abs(g[4] - 0.08) < 1e-9 for g in got)
    for g in got:
        kinds = dict(us.execute("SELECT kind, count(*) FROM paper_picks WHERE market = 'US' AND list_key = %s GROUP BY kind",
                                (g[0],)).fetchall())  # fmt: skip
        assert kinds == {"algo": 1, "control": 1}
    again = catalyst.run(us, "US", now=NOW)  # a second run the same day changes nothing and does not fail
    assert again["ok"]


def test_lane_is_experimental_and_never_in_the_top_ten(us):
    from jineeei.web import services

    before = pool_eval.recommended_top(us, "US")
    catalyst.run(us, "US", now=NOW)
    assert pool_eval.recommended_top(us, "US") == before
    lane = next(x for x in services.lanes_view(us, "US") if x["key"] == "catalyst")
    assert lane["title"] == "Results in 10 sessions" and lane["status"] == "experimental" and lane["approved"] is False
    assert [p["symbol"] for p in lane["picks"]] == ["S49", "S46"] and lane["shadow"]["lists"] >= 1
    assert {"timing", "evaluation", "results_date", "exit_date"} <= set(lane["picks"][0])
    assert catalyst.approved(CFG | {"approved": {"catalyst_us": True}}, "catalyst_us") is True  # only the owner's switch


def test_lane_without_features_does_not_fail(conn):
    from jineeei.web import services

    lane = next(x for x in services.lanes_view(conn, "US") if x["key"] == "catalyst")
    assert lane["ok"] is False and lane["picks"] == [] and lane["status"] == "experimental"


def test_india_uses_board_meeting_notices_and_leaves_out_a_stock_with_two_dates(conn, monkeypatch):
    _seed(conn, "IN")
    ev = pd.DataFrame([
        ("S49", pd.Timestamp("2026-03-20"), "results", "notice"),
        ("S48", pd.Timestamp("2026-03-20"), "results", "notice"),
        ("S48", pd.Timestamp("2026-03-25"), "results", "notice"),  # two different dates in its notices
        ("S47", pd.Timestamp("2026-03-20"), "results", "filing"),  # not a notice: not a forward-known date
    ], columns=["symbol", "event_date", "kind", "source"])  # fmt: skip
    monkeypatch.setattr(catalyst.events, "load_events", lambda *_a, **_k: ev)
    conn.execute("INSERT INTO recommended_pool (market, symbol, source, added_on) VALUES ('IN', 'S49', 'nowcast', '2026-03-06')")
    conn.commit()
    u = catalyst.upcoming(conn, "IN", None, CFG)
    assert [r["symbol"] for r in u["rows"]] == ["S49"] and u["rows"][0]["nowcast_strong"] is True
    assert u["skipped"]["unconfirmed"] == 1


def test_cli_prints_the_picks_and_saves_the_lists(us, monkeypatch, capsys):
    monkeypatch.setenv("RESEARCH_DATABASE_URL", us.test_url)
    monkeypatch.setenv("DATABASE_URL", us.test_url)
    monkeypatch.setattr("jineeei.research.paper.now_utc", lambda: NOW)
    from jineeei.cli import main

    assert main(["catalyst", "--market", "US"]) == 0
    out = capsys.readouterr().out
    assert "S49" in out and "sell 2026-03-19" in out and "S48" not in out
    assert us.execute("SELECT count(*) FROM paper_batches WHERE list_key LIKE 'lane-catalyst_us-%'").fetchone()[0] == 2
