import datetime as dt
import json

from jineeei import runlog
from jineeei.calendars import expected_sessions
from jineeei.checks import gaps
from jineeei.collectors import nse_eod, nse_fii_dii, nse_reference, us_eod
from jineeei.db import migrate

D = dt.date(2026, 10, 16)


class FakeNse:
    def __init__(self, files):
        self.files = files

    def get(self, url, api=False):
        for key, text in self.files.items():
            if key in url:
                return type("R", (), {"text": text, "json": lambda s, t=text: json.loads(t)})()
        return None


def test_migrate_is_idempotent(conn):
    assert migrate(conn) == []


def test_nse_day_end_to_end(conn, fixture_text):
    client = FakeNse(
        {
            "sec_bhavdata_full_16102026": fixture_text("sec_bhavdata_full_16102026.csv"),
            "ind_close_all_16102026": fixture_text("ind_close_all_16102026.csv"),
            "ind_nifty100list": fixture_text("ind_nifty100list.csv"),
            "fiidii": fixture_text("fiidii.json"),
        }
    )
    nse_reference.sync_universe(
        conn,
        "NIFTY100",
        "IN",
        "INR",
        nse_reference.parse_index_constituents(fixture_text("ind_nifty100list.csv")),
        D,
    )
    conn.commit()
    ok = {"eod": ("ok", None), "index": ("ok", None)}
    assert nse_eod.collect_day(conn, client, D) == ok
    assert nse_eod.collect_day(conn, client, D) == ok  # upsert, no dupes
    res = nse_eod.collect_day(conn, client, dt.date(2026, 10, 15))
    assert res["eod"][0] == res["index"][0] == "not_published"
    nse_fii_dii.collect(conn, client)

    n = conn.execute("SELECT count(*) FROM ohlcv_daily").fetchone()[0]
    assert n == 4
    pct = conn.execute(
        "SELECT d.deliv_pct FROM nse_delivery_daily d JOIN instruments i "
        "ON i.id = d.instrument_id WHERE i.symbol = 'TCS'"
    ).fetchone()[0]
    assert float(pct) == 63.95
    statuses = conn.execute(
        "SELECT collector, status, target_date FROM ingest_runs ORDER BY id"
    ).fetchall()
    assert ("nse_fii_dii", "ok", D) in statuses
    assert ("nse_eod", "not_published", dt.date(2026, 10, 15)) in statuses

    # INFY is a Nifty 100 member but absent from the file: an exchange event, not a gap
    # (NSE files load all-or-nothing). The unpublished 15 Oct is a real gap.
    rep = gaps.check(conn, "IN", days=3, end=D)
    assert rep.missing_symbols == {}
    assert rep.events == {"2026-10-16": ["INFY (no trade)"]}
    assert dt.date(2026, 10, 15) in rep.missing_sessions
    assert not rep.ok
    gaps.save(conn, rep)


def test_error_rolls_back_and_is_logged(conn):
    try:
        with runlog.track(conn, "boom", D):
            conn.execute("INSERT INTO market_holidays VALUES ('IN', '2026-01-26', 'x')")
            raise RuntimeError("bad")
    except RuntimeError:
        pass
    assert conn.execute("SELECT count(*) FROM market_holidays").fetchone()[0] == 0
    assert (
        conn.execute("SELECT status FROM ingest_runs WHERE collector='boom'").fetchone()[0]
        == "error"
    )


def test_us_store_and_holiday_calendar(conn, fixture_text):
    raw = json.loads(fixture_text("alpaca_raw.json"))["bars"]
    adj = json.loads(fixture_text("alpaca_adj.json"))["bars"]
    assert us_eod.store(conn, us_eod.merge_bars(raw, adj), "alpaca_sip") == 3
    conn.commit()
    hol = nse_reference.parse_holidays(json.loads(fixture_text("holidays.json")))
    conn.cursor().executemany("INSERT INTO market_holidays VALUES ('IN', %s, %s)", hol)
    conn.commit()
    days = expected_sessions(conn, "IN", dt.date(2026, 10, 19), dt.date(2026, 10, 23))
    assert dt.date(2026, 10, 20) not in days and len(days) == 4
    us = expected_sessions(conn, "US", dt.date(2026, 11, 23), dt.date(2026, 11, 27))
    assert dt.date(2026, 11, 26) not in us  # Thanksgiving


class _Borrowed:
    """Lets CLI commands use the test connection without closing it."""

    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, *exc):
        return False


def test_cli_retries_only_the_failed_index_file(conn, fixture_text, monkeypatch):
    """Replays the 2023-04 backfill failure: prices stored, index file broken. The day must not
    be reported as a price failure, and the next run must fetch the index file only."""
    import argparse

    from jineeei import cli, http

    fetched = []
    index_ok = {"value": False}

    class Nse:
        def __init__(self, *a, **k):
            pass

        def get(self, url, api=False):
            fetched.append(url.rsplit("/", 1)[-1])
            if "sec_bhavdata_full_16102026" in url:
                text = fixture_text("sec_bhavdata_full_16102026.csv")
            elif "ind_close_all_16102026" in url:
                if not index_ok["value"]:
                    raise RuntimeError("NSE request failed after 4 attempts (HTTP 200, 0 bytes)")
                text = fixture_text("ind_close_all_16102026.csv")
            else:
                return None
            return type("R", (), {"text": text})()

    monkeypatch.setattr(http, "NseClient", Nse)
    monkeypatch.setattr(cli, "connect", lambda: _Borrowed(conn))
    args = argparse.Namespace(date=None, from_=D, to=D, force=False)

    assert cli.cmd_nse_eod(args) == 1
    assert conn.execute("SELECT count(*) FROM ohlcv_daily").fetchone()[0] == 4
    err = conn.execute(
        "SELECT message FROM ingest_runs WHERE collector = 'nse_index' AND status = 'error'"
    ).fetchone()[0]
    assert "0 bytes" in err

    fetched.clear()
    index_ok["value"] = True
    assert cli.cmd_nse_eod(args) == 0
    assert fetched == ["ind_close_all_16102026.csv"]  # prices not downloaded again
    assert cli.cmd_nse_eod(args) == 0 and fetched == ["ind_close_all_16102026.csv"]
