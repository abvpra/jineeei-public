"""Before a queued data job starts the runner asks whether it is needed (needed.py): data collected / processed after the last market close is not done again."""

import datetime as dt

from jineeei import catchup, jobqueue, needed, schedule_health

UTC = dt.UTC
NOW = dt.datetime(2026, 12, 6, 10, 0, tzinfo=UTC)  # a Sunday: the last India session is Fri 4 Dec, closed 15:30 IST = 10:00 UTC
SESS = dt.date(2026, 12, 4)
CLOSE = dt.datetime(2026, 12, 4, 10, 0, tzinfo=UTC)


def _run(conn, job, started, finished, status="ok", trigger="timer"):
    conn.execute("INSERT INTO job_runs (job, trigger, started_at, finished_at, status) VALUES (%s, %s, %s, %s, %s)", (job, trigger, started, finished, status))


def _prices(conn, market="IN", day=SESS, n=10, others=(dt.date(2026, 12, 3), dt.date(2026, 12, 2))):
    for i in range(10):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES (%s, %s, %s, 'INR', 'Stock') ON CONFLICT DO NOTHING", (market, f"S{i}", "EQ" if market == "IN" else ""))
    ids = [r[0] for r in conn.execute("SELECT id FROM instruments WHERE market = %s ORDER BY id", (market,)).fetchall()]
    for d, k in [(day, n)] + [(o, 10) for o in others]:
        for iid in ids[:k]:
            conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, close, source) VALUES (%s, %s, 1, 'test') ON CONFLICT DO NOTHING", (d, iid))


def _outputs(conn, market="IN", day=SESS):
    conn.execute("INSERT INTO marks_daily (market, as_of, symbol, components) VALUES (%s, %s, 'S0', '{}')", (market, day))
    conn.execute("INSERT INTO pool_runs (market, as_of, params, models, picks) VALUES (%s, %s, '{}', '{}', '[]')", (market, day))


def test_last_close_is_the_last_session_whose_close_has_passed(conn):
    assert needed.last_close(conn, "IN", NOW)[0] == SESS
    assert needed.last_close(conn, "IN", CLOSE - dt.timedelta(minutes=1))[0] == dt.date(2026, 12, 3)  # not closed yet at 15:29 IST


def test_collect_is_not_needed_when_the_close_is_in_and_a_run_finished_after_it(conn):
    assert needed.check(conn, "collect-in", NOW)["needed"]  # nothing ever ran
    _prices(conn)
    _run(conn, "in-collect", CLOSE + dt.timedelta(hours=1), CLOSE + dt.timedelta(hours=2))
    r = needed.check(conn, "collect-in", NOW)
    assert not r["needed"] and "collected" in r["reason"]


def test_collect_is_needed_when_the_prices_or_the_run_are_not_good_enough(conn):
    _prices(conn, n=4)  # 4 of the usual 10 stocks
    _run(conn, "in-collect", CLOSE + dt.timedelta(hours=1), CLOSE + dt.timedelta(hours=2))
    assert "only 4 stocks" in needed.check(conn, "collect-in", NOW)["reason"]
    conn.execute("DELETE FROM job_runs")
    _run(conn, "in-collect", CLOSE - dt.timedelta(hours=5), CLOSE - dt.timedelta(hours=4))  # before the close
    assert needed.check(conn, "collect-in", NOW)["needed"]
    _run(conn, "in-collect", CLOSE + dt.timedelta(hours=1), CLOSE + dt.timedelta(hours=2), status="partial")  # the newest run did not end fine
    assert needed.check(conn, "collect-in", NOW)["needed"]


def test_prices_missing_for_the_last_close_make_collect_needed(conn):
    _prices(conn, day=dt.date(2026, 12, 3), others=(dt.date(2026, 12, 2),))  # newest price day is Thursday
    _run(conn, "in-collect", CLOSE + dt.timedelta(hours=1), CLOSE + dt.timedelta(hours=2))
    r = needed.check(conn, "collect-in", NOW)
    assert r["needed"] and "not stored yet" in r["reason"]


def test_process_is_not_needed_when_it_saw_all_the_data_and_its_outputs_are_dated(conn):
    _prices(conn)
    _outputs(conn)
    _run(conn, "in-collect", CLOSE + dt.timedelta(hours=1), CLOSE + dt.timedelta(hours=2))
    _run(conn, "in-process", CLOSE + dt.timedelta(hours=3), CLOSE + dt.timedelta(hours=4))
    assert not needed.check(conn, "process-in", NOW)["needed"]


def test_process_is_needed_when_data_came_in_after_it_started_or_outputs_are_old(conn):
    _prices(conn)
    _outputs(conn)
    _run(conn, "in-process", CLOSE + dt.timedelta(hours=3), CLOSE + dt.timedelta(hours=4))
    _run(conn, "in-collect", CLOSE + dt.timedelta(hours=5), CLOSE + dt.timedelta(hours=6))  # a later collect
    r = needed.check(conn, "process-in", NOW)
    assert r["needed"] and "new data was collected" in r["reason"]
    conn.execute("DELETE FROM job_runs WHERE job = 'in-collect'")
    conn.execute("DELETE FROM marks_daily")
    conn.execute("INSERT INTO marks_daily (market, as_of, symbol, components) VALUES ('IN', %s, 'S0', '{}')", (dt.date(2026, 12, 3),))
    r = needed.check(conn, "process-in", NOW)
    assert r["needed"] and "Marks" in r["reason"]


def test_a_run_that_is_going_now_is_not_started_again(conn):
    _run(conn, "in-process", NOW - dt.timedelta(minutes=20), None, status="running")
    assert not needed.check(conn, "process-in", NOW)["needed"]


def test_fundamentals_follow_their_age_and_unknown_jobs_always_run(conn):
    assert needed.check(conn, "fundamentals-us", NOW)["needed"]
    _run(conn, "fundamentals", NOW - dt.timedelta(days=2), NOW - dt.timedelta(days=2) + dt.timedelta(minutes=5))
    assert not needed.check(conn, "fundamentals-us", NOW)["needed"]
    assert needed.check(conn, "fundamentals-us", NOW + dt.timedelta(days=10))["needed"]
    assert needed.check(conn, "check-gaps", NOW)["needed"] and needed.check(conn, "no-such-job", NOW)["needed"]


def test_the_runner_skips_a_chained_job_that_is_not_needed_but_never_a_single_run(conn, tmp_path, monkeypatch):
    monkeypatch.setattr(needed, "decide", lambda c, name, now=None, cfg=None: {"needed": name != "process-in", "reason": "already done after the close"})
    py = tmp_path / "fakepy.sh"
    py.write_text('#!/bin/sh\necho "ran $3"\n')
    py.chmod(0o755)
    ch = jobqueue.enqueue_chain(conn, ["collect-in", "process-in"])
    assert jobqueue.run_next(conn, str(py)) == "ok"  # collect-in is needed: it ran
    assert jobqueue.run_next(conn, str(py)) == "ok"  # process-in is not: marked done without running
    rows = {r["name"]: r for r in jobqueue.listing(conn)}
    assert not rows["collect-in"]["skipped"] and "ran collect-in" in " ".join(rows["collect-in"]["log"])
    assert rows["process-in"]["skipped"] and rows["process-in"]["status"] == "ok" and "already done" in rows["process-in"]["log"][0]
    c = next(x for x in jobqueue.chains(conn) if x["id"] == ch["id"])
    assert c["state"] == "done" and [d["skipped"] for d in c["done"]] == [False, True]
    jobqueue.enqueue(conn, "process-in")  # a single Run button is an order
    assert jobqueue.run_next(conn, str(py)) == "ok" and not next(r for r in jobqueue.listing(conn))["skipped"]


def test_an_error_while_checking_runs_the_job(conn, monkeypatch):
    monkeypatch.setattr(needed, "check", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    r = needed.decide(conn, "collect-in", NOW)
    assert r["needed"] and "could not check" in r["reason"]


def test_the_catch_up_does_not_queue_a_chain_when_everything_is_current(conn):
    _prices(conn)
    _outputs(conn)
    _run(conn, "in-collect", CLOSE + dt.timedelta(hours=1), CLOSE + dt.timedelta(hours=2))
    _run(conn, "in-process", CLOSE + dt.timedelta(hours=3), CLOSE + dt.timedelta(hours=4))
    cfg = schedule_health.load_config()
    problem = {"job": "in-collect", "status": "missed", "key": "in-collect|2026-12-04", "text": "in-collect missed", "at": "2026-12-04T04:00:00+00:00", "market": "IN"}
    res = {"problems": [problem], "jobs": {"in-collect": {"runs": []}}}
    d = catchup.decide(conn, NOW, cfg, res)
    assert d["action"] == "none" and d["reason"].startswith("nothing needs running")
    conn.execute("DELETE FROM job_runs WHERE job = 'in-process'")  # processing is owed again: the chain is queued
    assert catchup.decide(conn, NOW, cfg, res)["action"] == "queue"
