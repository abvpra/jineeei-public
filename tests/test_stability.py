"""Stability: catch-up after downtime, one run per collector step per window, the corp-actions window, the gap check, durations, the weekly chain."""

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from jineeei import catchup, cli, jobqueue, jobrun, windows
from jineeei import schedule_health as sh
from jineeei.checks import gaps
from jineeei.collectors import nse_corp_actions
from jineeei.db import connect

UTC = dt.UTC
ROOT = Path(__file__).parent.parent
CFG = sh.load_config()
NOW = dt.datetime(2026, 11, 3, 2, 0, tzinfo=UTC)  # Tue 07:30 IST: Monday 2 Nov's runs are all past


@pytest.fixture
def db(conn, monkeypatch):
    monkeypatch.setenv("JINEEEI_JOB_LOG", "1")
    monkeypatch.setattr(jobrun, "_db", lambda: connect(conn.test_url))
    jobrun._TAIL.clear()
    return conn


def _beats(conn, start, end):
    t = start
    while t <= end:
        conn.execute("INSERT INTO heartbeats (at) VALUES (%s) ON CONFLICT DO NOTHING", (t,))
        t += dt.timedelta(minutes=15)
    conn.commit()


def _ok_runs(conn, job, start, end):
    """A good run at every expected time of `job` (so only the other jobs have problems)."""
    for e in sh.expected_runs(conn, start, end, CFG):
        if e["job"] == job and e["expected"]:
            conn.execute("INSERT INTO job_runs (job, trigger, started_at, finished_at, status) VALUES (%s, 'timer', %s, %s, 'ok')", (job, e["at"], e["at"] + dt.timedelta(minutes=20)))
    conn.commit()


@pytest.fixture
def owed_in(db):
    """The machine was on all the time but the India jobs of Monday 2 Nov never ran; the US jobs are fine."""
    _beats(db, NOW - dt.timedelta(days=15), NOW)
    for job in ("us-collect", "us-process"):
        _ok_runs(db, job, NOW - dt.timedelta(days=14), NOW)
    return db


# ------------------------------------------------------------------ 3. catch-up
def test_catchup_queues_the_fix_chain_once_and_tells_telegram(owed_in):
    sent = []
    d = catchup.run(owed_in, sent.append, NOW, CFG)
    assert d["action"] == "queue" and d["jobs"] == ["collect-in", "process-in"], d
    rows = jobqueue.listing(owed_in)
    assert {r["name"] for r in rows} == {"collect-in", "process-in"} and {r["trigger"] for r in rows} == {"catchup"}
    assert len(sent) == 1 and "catch-up started" in sent[0] and "collect-in" in sent[0]
    again = catchup.run(owed_in, sent.append, NOW, CFG)  # the chain is queued: nothing more, however often it is called
    assert again["action"] == "none" and "queued or running" in again["reason"] and len(sent) == 1
    assert owed_in.execute("SELECT count(*) FROM catchup_runs").fetchone()[0] == 1


def test_two_catchups_at_the_same_moment_queue_one_chain(owed_in):
    import psycopg

    other = psycopg.connect(owed_in.test_url)
    try:
        assert other.execute("SELECT pg_try_advisory_lock(%s)", (catchup.LOCK_KEY,)).fetchone()[0]  # a second process is deciding
        d = catchup.run(owed_in, None, NOW, CFG)
        assert d["action"] == "none" and "another catch-up" in d["reason"]
    finally:
        other.close()
    assert jobqueue.listing(owed_in) == []


def test_catchup_leaves_a_job_that_is_running_alone(owed_in):
    owed_in.execute("INSERT INTO job_runs (job, trigger, started_at, status) VALUES ('in-collect', 'timer', %s, 'running')", (NOW - dt.timedelta(minutes=10),))
    owed_in.commit()
    d = catchup.decide(owed_in, NOW, CFG)
    assert d["action"] == "none" and "in-collect is running" in d["reason"]


def test_a_problem_is_tried_twice_and_not_again_soon(owed_in, monkeypatch):
    assert catchup.RETRY_AFTER == dt.timedelta(hours=6) and catchup.MAX_ATTEMPTS == 2
    monkeypatch.setattr(catchup, "RETRY_AFTER", dt.timedelta(hours=1))  # the same rules on a shorter clock, so Tuesday's own runs are not yet due

    def finish_chain(status):
        owed_in.execute("UPDATE job_queue SET status = %s, finished_at = now()", (status,))
        owed_in.commit()

    h = lambda n: NOW + dt.timedelta(hours=n)
    assert catchup.run(owed_in, None, NOW, CFG)["action"] == "queue"
    finish_chain("failed")  # it failed
    soon = catchup.run(owed_in, None, h(0.5), CFG)
    assert soon["action"] == "none" and "already tried" in soon["reason"]
    assert catchup.run(owed_in, None, h(2), CFG)["action"] == "queue"  # a second try
    finish_chain("failed")
    third = catchup.run(owed_in, None, h(5), CFG)
    assert third["action"] == "none" and "already tried" in third["reason"]  # never a third


def test_nothing_owed_nothing_queued(db):
    _beats(db, NOW - dt.timedelta(days=15), NOW)
    for job in ("in-collect", "in-process", "us-collect", "us-process"):
        _ok_runs(db, job, NOW - dt.timedelta(days=14), NOW)
    d = catchup.run(db, None, NOW, CFG)
    assert d["action"] == "none" and d["reason"] == "nothing is owed" and jobqueue.listing(db) == []


def test_a_later_good_run_closes_an_old_problem_and_the_chain_follows_the_market():
    res = {"problems": [{"job": "in-collect", "status": "missed", "at": "2026-11-02T12:30:00+00:00", "key": "a"},
                        {"job": "us-process", "status": "failed", "at": "2026-11-02T01:30:00+00:00", "key": "b"},
                        {"job": "world", "status": "failed", "at": "2026-11-02T01:30:00+00:00", "key": "c"}],
           "jobs": {"in-collect": {"runs": [{"status": "ok", "at": "2026-11-02T15:30:00+00:00"}]}, "us-process": {"runs": [{"status": "failed", "at": "2026-11-02T01:30:00+00:00"}]}}}  # fmt: skip
    got = catchup.owed(res)
    assert [p["key"] for p in got] == ["b"]  # the later good in-collect closes "a"; world is not a data job
    assert catchup.chain_for(got, CFG["run_order"]) == ["process-us"]  # only processing is owed for the US
    both = [{"job": "in-collect"}, {"job": "us-process", "blocked_by": "us-collect"}]
    assert catchup.chain_for(both, CFG["run_order"]) == ["collect-in", "process-in", "collect-us", "process-us"]


def test_catchup_command_and_timer(db, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", db.test_url)
    monkeypatch.setattr(jobqueue, "busy", lambda c: [])
    assert cli.main(["catchup", "--dry-run"]) == 0
    assert "catchup:" in capsys.readouterr().out
    t = (ROOT / "deploy/systemd/jineeei-catchup.timer").read_text()
    assert "OnBootSec=" in t and "OnUnitActiveSec=1h" in t
    assert "jineeei catchup" in (ROOT / "deploy/systemd/jineeei-catchup.service").read_text()


def test_the_runner_sends_a_summary_when_the_catchup_chain_ends(db, monkeypatch, tmp_path):
    sent = []
    from jineeei import notify

    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)
    jobqueue.enqueue_chain(db, ["check-gaps", "collect-in"], trigger="catchup")
    py = tmp_path / "py.sh"
    py.write_text("#!/bin/sh\necho done\n")
    py.chmod(0o755)
    jobqueue.run_next(db, str(py))
    assert sent == []  # one job is still queued
    jobqueue.run_next(db, str(py))
    assert len(sent) == 1 and "catch-up finished: 2 of 2 ok" in sent[0]


# ------------------------------------------------------------------ 4. one run per collector step per window
def test_window_keys_follow_the_markets_calendar():
    t = dt.datetime(2026, 11, 24, 12, 0, tzinfo=UTC)  # 17:30 IST, 07:00 New York
    assert windows.window_key("IN", now=t) == "IN 2026-11-24" and windows.window_key("US", now=t) == "US 2026-11-24"
    assert windows.window_key("IN", True, t) == "IN 2026-11-24-pm" and windows.window_key("US", True, t) == "US 2026-11-24-am"
    late = dt.datetime(2026, 11, 24, 20, 0, tzinfo=UTC)  # 01:30 IST on the 25th
    assert windows.window_key("IN", now=late) == "IN 2026-11-25" and windows.window_key("US", now=late) == "US 2026-11-24"


def test_a_step_runs_once_per_window_unless_forced_or_it_did_not_finish(db):
    c = lambda: connect(db.test_url)
    n = []
    ok = lambda: n.append(1) or 0
    assert windows.run_once(c, "news", "IN 2026-11-24-pm", ok, force=False) == (True, 0)
    assert windows.run_once(c, "news", "IN 2026-11-24-pm", ok, force=False) == (False, 0)  # the timer's repeat
    assert windows.run_once(c, "news", "IN 2026-11-24-pm", ok, force=True) == (True, 0)  # a button press
    assert windows.run_once(c, "news", "IN 2026-11-25-am", ok, force=False) == (True, 0)  # another window
    assert windows.run_once(c, "other", "IN 2026-11-24-pm", ok, force=False) == (True, 0)  # another step
    assert len(n) == 4
    assert windows.run_once(c, "x", "k", lambda: 1, force=False) == (True, 1)  # it returned a failure code
    assert windows.run_once(c, "x", "k", ok, force=False) == (True, 0)  # so the next run tries again
    with pytest.raises(RuntimeError):
        windows.run_once(c, "y", "k", lambda: (_ for _ in ()).throw(RuntimeError("boom")), force=False)
    assert windows.run_once(c, "y", "k", ok, force=False) == (True, 0)


def test_two_processes_never_run_the_same_window_together_and_a_dead_runs_row_expires(db):
    import psycopg

    c = lambda: connect(db.test_url)
    other = psycopg.connect(db.test_url)
    try:
        other.execute("SELECT pg_advisory_lock(%s)", (windows._lock_id("news", "k"),))
        assert windows.run_once(c, "news", "k", lambda: 0, force=False) == (False, 0)  # held by another process
    finally:
        other.close()
    db.execute("INSERT INTO collector_windows (step, window_key, status, started_at) VALUES ('old', 'k', 'running', now() - interval '5 hours')")
    db.commit()
    assert windows.run_once(c, "old", "k", lambda: 0, force=False) == (True, 0)  # a process that died hours ago


def test_a_database_problem_never_stops_the_step(monkeypatch):
    ran = []
    assert windows.run_once(lambda: (_ for _ in ()).throw(OSError("db down")), "s", "k", lambda: ran.append(1) or 0, force=False) == (True, 0) and ran


class _Conn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _collect_calls(monkeypatch, db, trigger):
    seen = []
    for name in ("cmd_reference_nifty", "cmd_nse_eod", "cmd_nse_fiidii", "cmd_nse_corp_actions", "cmd_universe", "cmd_news", "cmd_business_updates", "cmd_check_gaps",
                 "cmd_us_reference", "cmd_us_eod", "cmd_us_events", "cmd_us_vix", "cmd_new_listings"):  # fmt: skip
        monkeypatch.setattr(cli, name, lambda a, _n=name: seen.append(_n) or 0)
    monkeypatch.setattr(cli, "_us_listing_stale", lambda conn: False)
    monkeypatch.setenv("JINEEEI_TRIGGER", trigger)
    monkeypatch.setattr(cli, "connect", lambda *a, **k: connect(db.test_url))
    monkeypatch.setenv("JINEEEI_JOB_LOG", "0")
    return seen


@pytest.mark.parametrize("m", ["in", "us"])
def test_a_second_timer_run_skips_the_repeatable_steps_and_a_button_runs_them(db, monkeypatch, m):
    seen = _collect_calls(monkeypatch, db, "timer")
    args = argparse.Namespace(notify_ok=False)
    collect = getattr(cli, f"_collect_{m}")
    assert collect(args) == 0
    first = list(seen)
    seen.clear()
    assert collect(args) == 0  # the 21:00 retry, or a catch-up after a restart
    heavy = {"cmd_reference_nifty", "cmd_nse_corp_actions", "cmd_business_updates"} if m == "in" else {"cmd_us_events"}
    assert heavy <= set(first) and "cmd_news" in first
    assert not (heavy | {"cmd_news"}) & set(seen), seen  # all of those were done for this window
    assert "cmd_check_gaps" in seen  # the gap check and the price steps still run: they are the point of a retry
    seen.clear()
    monkeypatch.setenv("JINEEEI_TRIGGER", "manual")
    assert collect(args) == 0
    assert heavy <= set(seen) and "cmd_news" in seen  # a button press always runs


def test_the_skip_is_recorded_as_a_skipped_step(db, monkeypatch):
    seen = _collect_calls(monkeypatch, db, "timer")
    monkeypatch.setenv("JINEEEI_JOB_LOG", "1")
    monkeypatch.setattr(jobrun, "_db", lambda: connect(db.test_url))
    args = argparse.Namespace(notify_ok=False)
    cli.cmd_collect_in(args)
    cli.cmd_collect_in(args)
    rows = db.execute("SELECT step, status, message FROM job_runs WHERE step IS NOT NULL ORDER BY id").fetchall()
    sk = [r for r in rows if r[1] == "skipped"]
    assert {r[0] for r in sk} >= {"nifty100", "news", "nse-corp-actions"} and all("already done" in r[2] for r in sk), rows
    assert seen.count("cmd_reference_nifty") == 1
    job = db.execute("SELECT status FROM job_runs WHERE step IS NULL ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert job == "ok"


# ------------------------------------------------------------------ 4. corp actions window, world date, durations
def test_corp_action_windows_are_equal_and_never_one_day():
    a, b = dt.date(2026, 10, 25), dt.date(2027, 1, 23)  # today-30 .. today+60 on 24 Nov 2026: 91 days
    ch = nse_corp_actions.chunks(a, b)
    assert len(ch) == 2 and ch[0][0] == a and ch[-1][1] == b
    sizes = [(y - x).days + 1 for x, y in ch]
    assert sum(sizes) == 91 and min(sizes) >= 45 and ch[0][1] + dt.timedelta(days=1) == ch[1][0]
    assert nse_corp_actions.chunks(a, a + dt.timedelta(days=89)) == [(a, a + dt.timedelta(days=89))]
    assert nse_corp_actions.chunks(b, a) == []
    big = nse_corp_actions.chunks(dt.date(2020, 1, 1), dt.date(2026, 11, 24))
    assert all((y - x).days + 1 <= 90 for x, y in big) and big[0][0] == dt.date(2020, 1, 1) and big[-1][1] == dt.date(2026, 11, 24)


def test_a_corp_actions_run_is_logged_for_the_day_it_ran(conn):
    class Client:
        def get(self, url, api=False):
            class R:
                def json(self):
                    return []

            return R()

    today = dt.date(2026, 11, 24)
    nse_corp_actions.collect(conn, Client(), today - dt.timedelta(days=30), today + dt.timedelta(days=60), today)
    rows = conn.execute("SELECT target_date, range_from, message FROM ingest_runs WHERE collector = 'nse_corp_actions' ORDER BY id").fetchall()
    assert len(rows) == 2 and all(r[0] <= today for r in rows)  # never a date in January 2027
    assert rows[0][1] == dt.date(2026, 10, 25) and "ex-dates" in rows[1][2]


def test_world_runs_are_logged_for_their_newest_close(conn):
    from jineeei.collectors import world

    assert world._as_date("2026-11-23") == dt.date(2026, 11, 23)
    assert world._as_date(dt.datetime(2026, 11, 23, 21, 0)) == dt.date(2026, 11, 23)
    assert world._as_date(dt.date(2026, 11, 23)) == dt.date(2026, 11, 23)


def test_a_run_that_spans_downtime_shows_no_made_up_duration():
    at = pd.Timestamp("2026-11-18 19:00", tz="UTC")
    from jineeei.web import services

    runs = pd.DataFrame({"started_at": [at, at, at], "finished_at": [at + pd.Timedelta(seconds=492947), at + pd.Timedelta(seconds=300), at + pd.Timedelta(seconds=492947)],
                         "active_seconds": [float("nan"), float("nan"), 41.0]})  # fmt: skip
    s = services.run_seconds(runs)
    assert pd.isna(s[0]) and s[1] == 300 and s[2] == 41.0  # asleep: unknown; normal: wall clock; recorded by the process: its own clock


def test_the_process_clock_is_stored_with_the_run(conn):
    from jineeei import runlog

    with runlog.track(conn, "world") as run:
        run.rows = 1
    assert conn.execute("SELECT active_seconds FROM ingest_runs ORDER BY id DESC LIMIT 1").fetchone()[0] is not None


# ------------------------------------------------------------------ 4. news backfill US
def test_us_news_backfill_retries_and_skips_a_bad_week_then_stops_with_the_reason(conn, monkeypatch):
    from jineeei.collectors import news
    from jineeei.web import live

    monkeypatch.setattr(news.time, "sleep", lambda s: None)
    calls = []

    def fake(url, params):
        calls.append(params["start"])
        if params["start"] == "2026-09-07" and calls.count("2026-09-07") < 3:
            raise live.LiveError("Alpaca isn't reachable.")  # a temporary error: the retry succeeds
        return {"news": []}

    monkeypatch.setattr(live, "_alpaca", fake)
    out = news.backfill_us(conn, dt.date(2026, 9, 7), dt.date(2026, 9, 20), pause=0)
    assert out["windows"] >= 2 and not out["failed_windows"]
    monkeypatch.setattr(live, "_alpaca", lambda u, p: (_ for _ in ()).throw(live.LiveError("Alpaca error HTTP 500")))
    with pytest.raises(RuntimeError, match="failed 3 weeks in a row"):
        news.backfill_us(conn, dt.date(2026, 8, 1), dt.date(2026, 9, 20), pause=0)
    last = conn.execute("SELECT status, message FROM ingest_runs WHERE collector = 'news_backfill_us' ORDER BY id DESC LIMIT 1").fetchone()
    assert last[0] == "error" and "Alpaca error HTTP 500" in last[1]


def test_us_news_backfill_without_keys_is_a_note_not_an_error(conn, monkeypatch):
    from jineeei.collectors import news
    from jineeei.web import live

    monkeypatch.setattr(live, "_alpaca", lambda u, p: (_ for _ in ()).throw(live.LiveError("Alpaca keys aren't set, so US live data is unavailable.", "Set them", 503)))
    out = news.backfill_us(conn, dt.date(2026, 9, 7), dt.date(2026, 9, 20), pause=0)
    assert out["windows"] == 0
    st, msg = conn.execute("SELECT status, message FROM ingest_runs WHERE collector = 'news_backfill_us'").fetchone()
    assert st == "not_published" and "keys aren't set" in msg


# ------------------------------------------------------------------ 5. India gap check
def test_exchange_events_odd_be_prints_and_flow_gaps_never_block(conn):
    from synthetic import populate

    populate(conn, n_in=12, n_us=12)
    rep = gaps.check(conn, "IN", days=30, end=conn.execute("SELECT max(trade_date) FROM ohlcv_daily").fetchone()[0])
    assert not rep.blocking
    rep.events["2026-11-02"] = ["ABC (traded as BE)"]
    assert not rep.blocking and rep.level in ("clean", "notes")
    rep.flow_gaps = [dt.date(2026, 11, 2)]
    rep.anomalies = ["2026-11-02 XYZ o=1 h=1 l=1 c=2"]
    assert not rep.ok and not rep.blocking and rep.level == "notes"
    rep.missing_sessions = [dt.date(2026, 11, 2)]
    assert rep.blocking and rep.level == "blocking"
    rep.missing_sessions, rep.partial_sessions = [], [dt.date(2026, 11, 2)]
    assert rep.blocking


def test_an_odd_bar_on_a_non_equity_series_is_an_event_and_the_rest_is_stored(conn):
    from synthetic import populate

    populate(conn, n_in=12, n_us=0)
    iid, sym = conn.execute("SELECT id, symbol FROM instruments WHERE market = 'IN' ORDER BY id LIMIT 1").fetchone()
    day = conn.execute("SELECT max(trade_date) FROM ohlcv_daily").fetchone()[0]
    conn.execute("UPDATE instruments SET series = 'BE' WHERE id = %s", (iid,))
    conn.execute("UPDATE ohlcv_daily SET close = high * 1.05 WHERE instrument_id = %s AND trade_date = %s", (iid, day))
    conn.commit()
    rep = gaps.check(conn, "IN", days=30, end=day)
    assert not any(sym in a for a in rep.anomalies)  # not a data fault
    assert any(f"{sym} (BE series: odd bar)" in v for v in rep.events.get(str(day), []))
    gaps.save(conn, rep)
    row = conn.execute("SELECT anomalies, flow_gaps, events FROM gap_reports ORDER BY id DESC LIMIT 1").fetchone()
    assert row[0] == [] and str(day) in row[2]
    # the same odd bar on an EQ stock is an anomaly (reported, stored and shown) but still does not block
    conn.execute("UPDATE instruments SET series = 'EQ' WHERE id = %s", (iid,))
    conn.commit()
    rep = gaps.check(conn, "IN", days=30, end=day)
    assert any(sym in a for a in rep.anomalies) and not rep.blocking
    gaps.save(conn, rep)
    assert any(sym in a for a in conn.execute("SELECT anomalies FROM gap_reports ORDER BY id DESC LIMIT 1").fetchone()[0])


@pytest.mark.parametrize("blocking, rc", [(False, 0), (True, 2)])
def test_inside_a_collect_job_only_incomplete_prices_fail_the_gap_step(monkeypatch, blocking, rc):
    rep = gaps.GapReport("IN", dt.date(2026, 10, 1), dt.date(2026, 11, 1))
    rep.flow_gaps = [dt.date(2026, 10, 30)]
    rep.anomalies = ["2026-10-30 X o=1 h=1 l=1 c=2"]
    rep.events = {"2026-10-30": ["ABC (traded as BE)"]}
    if blocking:
        rep.missing_sessions = [dt.date(2026, 10, 29)]
    monkeypatch.setattr(cli.gaps, "check", lambda conn, m, days=30: rep)
    monkeypatch.setattr(cli.gaps, "save", lambda conn, r: None)
    monkeypatch.setattr(cli, "connect", lambda *a, **k: _Conn())
    sent = []
    monkeypatch.setattr(cli.notify, "send", lambda t: sent.append(t) or True)
    assert cli.cmd_check_gaps(argparse.Namespace(market="IN", days=30, notify_ok=False, blocking_only=True)) == rc
    assert sent  # it is still told
    assert cli.cmd_check_gaps(argparse.Namespace(market="IN", days=30, notify_ok=False)) == 2  # by hand it reports every finding


def test_the_collect_jobs_run_the_gap_step_blocking_only():
    src = (ROOT / "src/jineeei/cli.py").read_text()
    assert src.count('days=30, notify_ok=args.notify_ok, blocking_only=True') == 2


# ------------------------------------------------------------------ 6. the weekly chain
def test_the_weekly_chain_runs_one_at_a_time_continues_after_a_failure_and_is_tracked(db, monkeypatch, tmp_path, capsys):
    from jineeei import notify

    assert [j in __import__("jineeei.web.jobs", fromlist=["JOBS"]).JOBS for j in cli.WEEKLY_JOBS] == [True] * len(cli.WEEKLY_JOBS)
    assert cli.WEEKLY_JOBS[:6] == ["verdicts", "mover-model", "exit-study", "eve-rally", "results-study", "research-check"]
    assert cli.WEEKLY_JOBS[6:] == ["world-study", "entry-timing", "predict-eval-IN", "predict-eval-US", "market-direction", "intraday-study"]  # the existing order kept, the new studies appended
    assert not {"mybook-screen", "mybook-radar"} & set(cli.WEEKLY_JOBS)  # they run nightly now (process-in / process-us)
    chain = jobqueue.enqueue_chain(db, list(cli.WEEKLY_JOBS), trigger="weekly")
    py = tmp_path / "py.sh"
    py.write_text('#!/bin/sh\ncase "$3" in exit-study) echo broke; exit 1;; *) echo "ran $3";; esac\n')
    py.chmod(0o755)
    sent = []
    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)
    order = []
    while (st := jobqueue.run_next(db, str(py))) is not None:
        order.append(st)
    assert len(order) == len(cli.WEEKLY_JOBS) and order.count("failed") == 1  # the failure did not cancel the studies after it
    assert [r["name"] for r in sorted(jobqueue.listing(db), key=lambda r: int(r["id"]))] == cli.WEEKLY_JOBS
    assert len(sent) == 1 and "weekly studies finished" in sent[0] and "exit-study (failed)" in sent[0]
    assert chain["id"]


def test_weekly_command_waits_for_its_chain_and_logs_steps(db, monkeypatch):
    import threading

    monkeypatch.setattr(cli, "connect", lambda *a, **k: connect(db.test_url))

    def runner():  # the job runner, in a thread
        import time

        deadline = time.time() + 30
        while time.time() < deadline:
            with connect(db.test_url) as c:
                left = c.execute("SELECT count(*) FROM job_queue WHERE status IN ('queued', 'running')").fetchone()[0]
                if left:
                    c.execute("UPDATE job_queue SET status = CASE WHEN name = 'exit-study' THEN 'failed' ELSE 'ok' END, finished_at = now(), exit_code = CASE WHEN name = 'exit-study' THEN 1 ELSE 0 END")
                    c.commit()
                    return
            time.sleep(0.2)

    th = threading.Thread(target=runner)
    th.start()
    rc = cli.cmd_weekly(argparse.Namespace(poll=0.2, max_hours=0.01))
    th.join()
    assert rc == 1  # one study failed
    steps = dict(db.execute("SELECT step, status FROM job_runs WHERE step IS NOT NULL").fetchall())
    assert set(steps) == set(cli.WEEKLY_JOBS) and steps["exit-study"] == "failed" and steps["verdicts"] == "ok"
    job = db.execute("SELECT job, status FROM job_runs WHERE step IS NULL").fetchone()
    assert job == ("weekly", "partial")
    again = db.execute("SELECT count(DISTINCT queue_id) FROM job_queue WHERE trigger = 'weekly'").fetchone()[0]
    assert again == 1


def test_weekly_timer_is_on_sunday_and_schedule_health_tracks_it():
    t = (ROOT / "deploy/systemd/jineeei-weekly.timer").read_text()
    assert "OnCalendar=Sun " in t and "Persistent=true" in t
    assert "jineeei weekly" in (ROOT / "deploy/systemd/jineeei-weekly.service").read_text()
    timers = sh.timers()
    assert "weekly" in timers and timers["weekly"]["persistent"] and timers["catchup"]["interval"]
    assert "weekly" in CFG["jobs"] and CFG["steps"]["weekly"]["order"] == cli.WEEKLY_JOBS and "catchup" in CFG["general"]["untracked_timers"]
    assert not (ROOT / "deploy/systemd/jineeei-world-study.timer").exists()  # it is in the chain now
    for f in ("scripts/setup_server.sh", "scripts/update.sh"):
        s = (ROOT / f).read_text()
        assert "jineeei-weekly.timer" in s and "jineeei-catchup.timer" in s


def test_a_missed_weekly_run_shows_in_schedule_health(db):
    _beats(db, NOW - dt.timedelta(days=15), NOW + dt.timedelta(days=1))
    res = sh.evaluate(db, dt.datetime(2026, 11, 9, 12, 0, tzinfo=UTC), CFG)  # Monday after Sunday 8 Nov 13:00 IST
    runs = res["jobs"]["weekly"]["runs"]
    sunday = [c for c in runs if c["session"] == "2026-11-08"]
    assert sunday and sunday[0]["status"] in ("missed", "machine_off")
    db.execute("INSERT INTO job_runs (job, trigger, started_at, finished_at, status) VALUES ('weekly', 'timer', '2026-11-08 07:35+00', '2026-11-08 09:00+00', 'ok')")
    db.commit()
    res = sh.evaluate(db, dt.datetime(2026, 11, 9, 12, 0, tzinfo=UTC), CFG)
    assert [c["status"] for c in res["jobs"]["weekly"]["runs"] if c["session"] == "2026-11-08"] == ["ok"]
