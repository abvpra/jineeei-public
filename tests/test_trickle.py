"""Slow, resumable India fundamentals: planning from stored data, slices, stopping and pausing."""

import datetime as dt
from pathlib import Path

import pytest

from jineeei.collectors import nse_trickle as tr
from jineeei.http import NseStalled

FIX = Path(__file__).parent / "fixtures"
TODAY = dt.date(2026, 10, 18)  # Sep-2026 quarter just ended; Jun-2026 results are past deadline
INFY_XML = (FIX / "nse_integrated" / "INFY_Q1FY27_consolidated.xml").read_bytes()


class _Resp:
    def __init__(self, payload=None, content=b"x", status=200):
        self._p, self.content, self.status_code, self.text = payload, content, status, ""

    def json(self):
        return self._p


class FakeNse:
    """Answers like NSE: quote, integrated-filing list, shareholding list, XBRL files."""

    def __init__(self, fail=False):
        self.urls, self.fail = [], fail

    def get(self, url, api=False, xhr=False, referer=None):
        self.urls.append(url)
        if self.fail:
            raise NseStalled("no answer")
        sym = url.split("symbol=")[1].split("&")[0] if "symbol=" in url else None
        if "GetQuoteApi" in url:
            return _Resp({"equityResponse": [{"secInfo": {"pdSymbolPe": "20", "basicIndustry": "IT"},
                                              "metaData": {"closePrice": 100.0}}]})  # fmt: skip
        if "integrated-filing-results" in url:
            return _Resp({"data": [{"symbol": sym, "qe_Date": "30-JUN-2026", "consolidated": "Consolidated",
                                    "type": "Integrated Filing- Financials", "broadcast_Date": "17-Jul-2026 18:00:00",
                                    "xbrl": f"https://nsearchives.nseindia.com/corporate/xbrl/R_{sym}.xml"}]})  # fmt: skip
        if "share-holdings-master" in url:
            return _Resp([{"date": "30-JUN-2026", "pr_and_prgrp": "50", "public_val": "50",
                           "submissionDate": "15-JUL-2026",
                           "xbrl": f"https://nsearchives.nseindia.com/corporate/xbrl/SHP_{sym}.xml"}])  # fmt: skip
        if "results-comparision" in url:
            return _Resp({"resCmpData": []})
        if "/R_" in url:
            return _Resp(content=INFY_XML)
        if "/SHP_" in url:
            from test_marks import XBRL

            return _Resp(content=XBRL.encode())
        return None


@pytest.fixture
def db(conn, monkeypatch):
    monkeypatch.setattr(tr.nf, "liquid_symbols", lambda c, limit=None: ["AAA", "BBB", "CCC"])
    return conn


def test_quarter_helpers():
    assert tr.quarter_ends(TODAY, 3) == [
        dt.date(2026, 9, 30),
        dt.date(2026, 6, 30),
        dt.date(2026, 3, 31),
    ]
    assert tr.quarter_ends(dt.date(2026, 9, 30), 1) == [dt.date(2026, 9, 30)]
    assert tr.results_deadline(dt.date(2026, 3, 31)) == dt.date(2026, 5, 30)
    assert tr.results_deadline(dt.date(2026, 6, 30)) == dt.date(2026, 8, 14)


def test_plan_uses_stored_data(db):
    # AAA: everything already downloaded -> nothing to fetch
    db.execute("INSERT INTO fundamentals (market, symbol, as_of, pe, source) VALUES ('IN','AAA',%s,20,'t')",
               (TODAY - dt.timedelta(days=5),))  # fmt: skip
    for q in tr.quarter_ends(TODAY, 5):  # five quarters: enough for growth vs a year ago
        db.execute("INSERT INTO quarterly_results (market, symbol, period_end, revenue, source) "
                   "VALUES ('IN','AAA',%s,1,'t')", (q,))  # fmt: skip
    for q in tr.quarter_ends(TODAY, 2):
        db.execute("INSERT INTO shareholding (market, symbol, period_end, fii_pct, source) "
                   "VALUES ('IN','AAA',%s,10,'t')", (q,))  # fmt: skip
    # BBB announced results this week (the news job already stored it)
    db.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, source, kind) VALUES "
               "('n1','IN','BBB',%s,'Integrated Filing (Financial)','NSE filing','filing')",
               (dt.datetime(2026, 10, 16, 18, 0, tzinfo=dt.UTC),))  # fmt: skip
    db.commit()
    tasks = tr.plan(db, TODAY)
    assert not [t for t in tasks if t.symbol == "AAA"]
    bbb = {t.kind: t for t in tasks if t.symbol == "BBB"}
    assert bbb["results"].priority == 10 and "announced" in bbb["results"].reason
    ccc = {t.kind: t for t in tasks if t.symbol == "CCC"}
    assert "deadline" in ccc["results"].reason  # Jun-2026 results overdue
    assert "Jun 2026" in ccc["holdings"].reason and set(ccc) == {"quote", "results", "holdings"}
    assert [t.priority for t in tasks] == sorted(t.priority for t in tasks)


def test_slices_resume_and_finish(db):
    fake = FakeNse()
    first = tr.run_slice(db, fake, budget=4, today=TODAY)
    assert first["status"] == "ok" and first["requests"] == 4 and first["remaining"] > 0
    # next slices pick up where it stopped: lists queue files, files get read, then nothing is due
    for _ in range(10):
        out = tr.run_slice(db, fake, budget=4, today=TODAY)
        if out["status"] == "idle":
            break
    assert out["status"] == "idle", out
    r = db.execute(
        "SELECT symbol, revenue, source FROM quarterly_results ORDER BY symbol"
    ).fetchall()
    assert (
        [x[0] for x in r] == ["AAA", "BBB", "CCC"]
        and r[0][1] == 482110000000
        and r[0][2] == "nse_integrated"
    )
    h = db.execute("SELECT symbol, fii_pct FROM shareholding ORDER BY symbol").fetchall()
    assert [round(float(x[1]), 2) for x in h] == [22.1, 22.1, 22.1]
    assert db.execute("SELECT count(*) FROM fundamentals").fetchone()[0] == 3
    n_requests = len(fake.urls)
    assert tr.run_slice(db, fake, budget=4, today=TODAY)["status"] == "idle"
    assert len(fake.urls) == n_requests  # nothing fetched twice
    s = tr.status(db, TODAY)
    assert s["stored"]["results_latest_q"] == 3 and s["due_total"] == 0


def test_two_failures_stop_two_failed_slices_pause(db, monkeypatch):
    sent = []
    monkeypatch.setattr(tr.notify, "send", lambda m: sent.append(m) or True)
    bad = FakeNse(fail=True)
    out = tr.run_slice(db, bad, budget=40, today=TODAY)
    assert (
        out["status"] == "failed" and out["requests"] == 2 and len(bad.urls) == 2
    )  # stops at once
    assert tr.state(db)["failed_runs"] == 1 and not sent
    out = tr.run_slice(db, bad, budget=40, today=TODAY)
    assert out["status"] == "paused" and tr.state(db)["paused"] and len(sent) == 1
    assert tr.run_slice(db, bad, budget=40, today=TODAY)["status"] == "paused"
    assert len(bad.urls) == 4  # paused: no more requests
    tr.resume(db)
    good = FakeNse()
    assert tr.run_slice(db, good, budget=3, today=TODAY)["status"] == "ok"
    assert tr.state(db)["failed_runs"] == 0


def test_a_success_between_failures_resets_the_count(db, monkeypatch):
    monkeypatch.setattr(tr.notify, "send", lambda m: True)
    assert tr.run_slice(db, FakeNse(fail=True), budget=10, today=TODAY)["status"] == "failed"
    assert tr.run_slice(db, FakeNse(), budget=2, today=TODAY)["status"] == "ok"
    assert tr.state(db)["failed_runs"] == 0
    assert tr.run_slice(db, FakeNse(fail=True), budget=10, today=TODAY)["status"] == "failed"
    assert not tr.state(db)["paused"]  # not two in a row


def test_bad_payload_is_not_counted_as_blocking(db):
    class Weird(FakeNse):
        def get(self, url, **kw):
            self.urls.append(url)
            return _Resp({"unexpected": True})

    out = tr.run_slice(db, Weird(), budget=6, today=TODAY)
    assert out["status"] == "ok" and out["requests"] == 6  # carried on through odd answers


def test_waits_while_daily_job_runs(db):
    db.execute("INSERT INTO ingest_runs (collector, target_date) VALUES ('nse_eod', %s)", (TODAY,))
    db.commit()
    fake = FakeNse()
    assert tr.run_slice(db, fake, today=TODAY)["status"] == "skipped" and not fake.urls


def test_status_text_mentions_pause(db, monkeypatch):
    monkeypatch.setattr(tr.notify, "send", lambda m: True)
    for _ in range(2):
        tr.run_slice(db, FakeNse(fail=True), today=TODAY)
    text = tr.status_text(tr.status(db, TODAY))
    assert "PAUSED" in text and "blocked" in text


def test_cli_status_and_resume(db, monkeypatch, capsys):
    from jineeei import cli

    monkeypatch.setenv("DATABASE_URL", db.test_url)
    assert cli.main(["fundamentals-trickle", "--status"]) == 0
    assert "India fundamentals (3 liquid stocks)" in capsys.readouterr().out
    assert cli.main(["fundamentals-trickle", "--resume"]) == 0
    assert "resumed" in capsys.readouterr().out


def test_current_files_before_history(db):
    for q, url in ((dt.date(2026, 6, 30), "new"), (dt.date(2024, 6, 30), "old")):
        db.execute("INSERT INTO pending_files (url, market, symbol, kind, period_end, source) "
                   "VALUES (%s, 'IN', 'AAA', 'holdings', %s, 't')", (url, q))  # fmt: skip
    db.commit()
    files = [t for t in tr.plan(db, TODAY) if t.kind == "file"]
    assert [t.file["url"] for t in files] == ["new", "old"]
    assert files[0].priority < 10 and files[1].priority > 90
    assert (
        "history" in files[1].reason
        and "file: holdings (history)" in tr.status(db, TODAY)["reasons"]
    )
