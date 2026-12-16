"""Scheduled studies: the weekly list, the fortnightly chain (what is due, one run at a time, never together with the weekly one), the My Book screen and
radar as nightly steps, the bounce message, and the world lead-lag scored every night from the stored fitted models."""

import argparse
import datetime as dt
import threading
import time
from pathlib import Path

import pytest
from world_synth import world_frames

from jineeei import chains, cli, jobqueue, jobrun
from jineeei import schedule_health as sh
from jineeei.db import connect
from jineeei.research import mybook
from jineeei.research import world_leadlag as ll
from jineeei.web import jobs

UTC = dt.UTC
ROOT = Path(__file__).parent.parent
CFG = sh.load_config()


@pytest.fixture
def db(conn, monkeypatch):
    monkeypatch.setenv("JINEEEI_JOB_LOG", "1")
    monkeypatch.setattr(jobrun, "_db", lambda: connect(conn.test_url))
    monkeypatch.setattr(cli, "connect", lambda *a, **k: connect(conn.test_url))
    jobrun._TAIL.clear()
    return conn


# ------------------------------------------------------------------ the lists and the timers
def test_the_chains_are_real_jobs_in_the_order_the_owner_set():
    assert all(j in jobs.JOBS for j in chains.WEEKLY_JOBS + chains.FORTNIGHTLY_JOBS)
    assert cli.WEEKLY_JOBS is chains.WEEKLY_JOBS
    assert chains.WEEKLY_JOBS[:7] == ["verdicts", "mover-model", "exit-study", "eve-rally", "results-study", "research-check", "world-study"]
    assert chains.WEEKLY_JOBS[7:] == ["entry-timing", "predict-eval-IN", "predict-eval-US", "market-direction", "intraday-study"]
    assert not {"mybook-screen", "mybook-radar"} & set(chains.WEEKLY_JOBS) and not set(chains.WEEKLY_JOBS) & set(chains.FORTNIGHTLY_JOBS)
    assert chains.FORTNIGHTLY_JOBS == ["movers", "range-finder-study", "low-break", "pullback", "mybook-study", "mybook-radar-study", "pool-retest-IN", "pool-retest-US"]


def test_the_fortnightly_timer_service_and_health_config_agree():
    t = (ROOT / "deploy/systemd/jineeei-fortnightly.timer").read_text()
    assert "OnCalendar=Sat 13:00 Asia/Kolkata" in t and "Persistent=true" in t and "RandomizedDelaySec=120" in t
    svc = (ROOT / "deploy/systemd/jineeei-fortnightly.service").read_text()
    assert "jineeei weekly --set fortnightly" in svc and "TimeoutStartSec=11h" in svc
    desc = next(x for x in (ROOT / "deploy/systemd/jineeei-weekly.service").read_text().splitlines() if x.startswith("Description="))
    assert "entry timing" in desc and "prediction tests" in desc
    assert "jineeei-fortnightly.timer" in (ROOT / "scripts/update.sh").read_text()
    timers = sh.timers()
    assert "fortnightly" in timers and timers["fortnightly"]["persistent"]
    assert CFG["steps"]["weekly"]["order"] == cli.WEEKLY_JOBS and CFG["steps"]["fortnightly"]["order"] == chains.FORTNIGHTLY_JOBS
    assert CFG["jobs"]["fortnightly"]["critical"] is False and CFG["grace_minutes"]["fortnightly"] == 480 and "fortnightly" in CFG["persistent"]["true_for"]
    st = CFG["studies"]
    assert st["entry-timing"]["stale_days"] == 8
    for m, mins in (("IN", 15), ("US", 25)):
        assert st[f"predict-eval-{m}"]["stale_days"] == 8 and st[f"predict-eval-{m}"]["job"] == f"predict-eval-{m}" and st[f"predict-eval-{m}"]["minutes"] == mins
    by_job = {c.get("job") or n: c for n, c in st.items()}
    for name in chains.FORTNIGHTLY_JOBS:
        assert by_job[name]["stale_days"] == 16, name
    assert st["mybook-screen"]["stale_days"] == 2 and st["mybook-radar"]["stale_days"] == 3


# ------------------------------------------------------------------ what the fortnightly chain queues
def _queue_ok(conn, name, ago_days, status="ok", now=None):
    now = now or dt.datetime(2026, 11, 28, 7, 30, tzinfo=UTC)
    conn.execute(
        "INSERT INTO job_queue (name, status, trigger, finished_at, queue_id, seq) VALUES (%s, %s, 'manual', %s, 'x', 0)", (name, status, now - dt.timedelta(days=ago_days))
    )
    conn.commit()


def test_only_the_studies_whose_last_good_run_is_13_days_old_are_due(conn, monkeypatch):
    now = dt.datetime(2026, 11, 28, 7, 30, tzinfo=UTC)
    monkeypatch.setattr(chains, "movers_report_time", lambda job: None)
    monkeypatch.setitem(chains.STORED, "pullback", "SELECT '2026-11-20T00:00:00Z'::timestamptz")  # the study's own stored run, 8 days old
    _queue_ok(conn, "movers", 5)  # fresh
    _queue_ok(conn, "range-finder-study", 13)  # exactly due
    _queue_ok(conn, "low-break", 20, status="failed")  # a failed run is not a good run
    _queue_ok(conn, "mybook-study", 12.9)  # a hair under: not due
    due = chains.due(conn, now)
    names = [d["job"] for d in due]
    assert "movers" not in names and "pullback" not in names and "mybook-study" not in names
    assert names[0] == "range-finder-study" and "low-break" in names  # chain order kept
    assert next(d for d in due if d["job"] == "low-break")["last"] is None  # never run well
    assert set(names) == {"range-finder-study", "low-break", "mybook-radar-study", "pool-retest-IN", "pool-retest-US"}
    # a stored run newer than the queue's counts as well
    monkeypatch.setitem(chains.STORED, "low-break", "SELECT '2026-11-27T00:00:00Z'::timestamptz")
    assert "low-break" not in [d["job"] for d in chains.due(conn, now)]


def _runner(url, delay=0.0):
    """The job runner in a thread: finishes every open job (low-break fails) until the test ends it with `.stop.set()`."""
    stop = threading.Event()

    def run():
        time.sleep(delay)
        while not stop.is_set():
            with connect(url) as c:
                c.execute("UPDATE job_queue SET status = CASE WHEN name = 'low-break' THEN 'failed' ELSE 'ok' END, finished_at = now() WHERE status IN ('queued','running')")
                c.commit()
            time.sleep(0.05)

    th = threading.Thread(target=run)
    th.stop = stop
    th.start()
    return th


def _join(th):
    th.stop.set()
    th.join()


def test_the_fortnightly_command_queues_only_what_is_due_and_records_a_step_each(db, monkeypatch):
    monkeypatch.setattr(chains, "due", lambda conn, *a, **k: [{"job": "movers", "last": None, "age_days": None}, {"job": "low-break", "last": "x", "age_days": 20.0}, {"job": "pullback", "last": "x", "age_days": 14.0}])
    th = _runner(db.test_url)
    rc = cli.cmd_weekly(argparse.Namespace(poll=0.1, max_hours=0.01, set="fortnightly"))
    _join(th)
    assert rc == 1  # low-break failed
    assert [r[0] for r in db.execute("SELECT name FROM job_queue ORDER BY seq").fetchall()] == ["movers", "low-break", "pullback"]
    assert {r[0] for r in db.execute("SELECT trigger FROM job_queue").fetchall()} == {"fortnightly"}
    steps = dict(db.execute("SELECT step, status FROM job_runs WHERE step IS NOT NULL").fetchall())
    assert steps == {"movers": "ok", "low-break": "failed", "pullback": "ok"}  # a failure did not stop pullback
    assert db.execute("SELECT job, status FROM job_runs WHERE step IS NULL").fetchone() == ("fortnightly", "partial")


def test_nothing_due_is_recorded_ok_and_queues_nothing(db, monkeypatch):
    monkeypatch.setattr(chains, "due", lambda conn, *a, **k: [])
    assert cli.cmd_weekly(argparse.Namespace(poll=0.1, max_hours=0.01, set="fortnightly")) == 0
    assert db.execute("SELECT count(*) FROM job_queue").fetchone()[0] == 0
    assert db.execute("SELECT job, status, message FROM job_runs WHERE step IS NULL").fetchone() == ("fortnightly", "ok", "nothing due")


def test_a_chain_waits_for_the_other_kind_and_gives_up_after_its_limit(db, monkeypatch, capsys):
    monkeypatch.setattr(chains, "due", lambda conn, *a, **k: [{"job": "movers", "last": None, "age_days": None}])
    jobqueue.enqueue_chain(db, ["verdicts", "mover-model"], trigger="weekly")  # the weekly chain is open
    th = _runner(db.test_url, delay=0.6)  # finishes the weekly chain, later also the fortnightly job
    assert cli.cmd_weekly(argparse.Namespace(poll=0.1, max_hours=0.01, set="fortnightly")) == 0
    _join(th)
    out = capsys.readouterr().out
    assert "the weekly chain is still running; waiting for it" in out
    rows = db.execute("SELECT name, trigger, status FROM job_queue ORDER BY id").fetchall()
    assert rows[0][1] == "weekly" and rows[-1] == ("movers", "fortnightly", "ok")
    # and the weekly one waits for an open fortnightly chain; with no runner it gives up without queueing its own studies
    db.execute("DELETE FROM job_queue")
    db.commit()
    jobqueue.enqueue_chain(db, ["movers"], trigger="fortnightly")
    assert cli.cmd_weekly(argparse.Namespace(poll=0.05, max_hours=0.0001, set="weekly")) == 1
    assert db.execute("SELECT count(*) FROM job_queue WHERE trigger = 'weekly'").fetchone()[0] == 0


# ------------------------------------------------------------------ the nightly steps
def _run_process(monkeypatch, market, radar_due):
    calls = []
    monkeypatch.setattr(jobrun, "run_step", lambda name, fn, *a, **k: calls.append((name, a)) or 0)
    for f in ("_features_nightly", "_pool_nightly", "_movers_nightly", "_signals_nightly"):
        monkeypatch.setattr(cli, f, lambda m, f=f: calls.append((f, (m,))) or 0)
    monkeypatch.setattr(cli, "_guarded", lambda *a, **k: 0)
    monkeypatch.setattr(cli.notify, "heartbeat", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_radar_due", lambda *a, **k: radar_due)
    cli._process(market, argparse.Namespace())
    return calls


def test_the_my_book_screen_runs_per_market_after_the_pool_and_the_radar_only_for_india_when_due(monkeypatch):
    for m in ("IN", "US"):
        calls = _run_process(monkeypatch, m, radar_due=True)
        names = [c[0] for c in calls]
        assert ("mybook-screen", (m,)) in calls  # that market only
        assert names.index("_pool_nightly") < names.index("mybook-screen") < names.index("observe")
        assert ("mybook-radar" in names) == (m == "IN") and ("world-score" in names) == (m == "IN")
    assert "mybook-radar" not in [c[0] for c in _run_process(monkeypatch, "IN", radar_due=False)]
    i = [c[0] for c in _run_process(monkeypatch, "IN", radar_due=True)]
    assert i.index("mybook-screen") < i.index("mybook-radar") < i.index("observe") and i[-1] == "world-score" and i.index("catalyst") < i.index("world-score")


def test_the_radar_is_due_on_monday_wednesday_friday_sessions_and_never_twice_for_one_session(db, monkeypatch):
    from jineeei.research import paper

    def due(session, last_asof=None, last_at=None):
        db.execute("DELETE FROM mybook_runs")
        if last_asof:
            db.execute("INSERT INTO mybook_runs (market, kind, as_of, result, created_at) VALUES ('IN', 'radar', %s, '{}'::jsonb, %s)", (last_asof, last_at))
        db.commit()
        monkeypatch.setattr(paper, "last_session", lambda conn, m: session)
        return cli._radar_due(dt.datetime.combine(session, dt.time(15), UTC))  # the night of that session

    mon, tue, wed, thu, fri = (dt.date(2026, 11, d) for d in (23, 24, 25, 26, 27))
    stamp = lambda d: dt.datetime.combine(d, dt.time(15), UTC)
    assert due(mon, tue - dt.timedelta(days=9), stamp(tue - dt.timedelta(days=9))) and due(wed, mon, stamp(mon)) and due(fri, wed, stamp(wed))
    assert not due(tue, mon, stamp(mon)) and not due(thu, wed, stamp(wed))  # Tue / Thu: the last scan is 1 day old
    assert not due(wed, wed, stamp(wed))  # already scanned this session (a re-run of the night)
    assert due(thu, dt.date(2026, 11, 22), dt.datetime(2026, 11, 22, 15, tzinfo=UTC))  # last scan older than 3 days: scan anyway
    assert due(tue)  # never scanned


# ------------------------------------------------------------------ the bounce message
def _cand(sym, on, kind="reclaim"):
    return {"symbol": sym, "signal": {"signal": on, "kind": kind}, "panic_depth": -0.3, "from_high": -0.45, "price": 120.5}


def test_a_bounce_line_goes_out_once_when_the_signal_turns_on():
    off, on = {"candidates": {"panic_leader": [_cand("AAA", False)]}}, {"candidates": {"panic_leader": [_cand("AAA", True)]}}
    lines = mybook.bounce_lines("IN", off, on)
    assert len(lines) == 1 and "AAA" in lines[0] and "bounce signal on (reclaim)" in lines[0] and "-30% in a month" in lines[0] and "Advice only" in lines[0]
    assert mybook.bounce_lines("IN", on, on) == []  # stays on: nothing again
    assert mybook.bounce_lines("IN", on, off) == []  # turned off: nothing
    assert len(mybook.bounce_lines("IN", None, on)) == 1 and len(mybook.bounce_lines("IN", {"candidates": {"panic_leader": []}}, on)) == 1  # a new candidate already on


def test_screen_and_alert_stores_the_screen_and_sends_one_message(monkeypatch):
    prev = {"candidates": {"panic_leader": [_cand("AAA", False)]}}
    res = {"candidates": {"panic_leader": [_cand("AAA", True), _cand("BBB", True, "higher_low")]}}
    sent = []
    monkeypatch.setattr(mybook, "_stored", lambda conn, m, kind: prev)
    monkeypatch.setattr(mybook, "run_screens", lambda conn, m, as_of=None: res)
    out = mybook.screen_and_alert(None, "US", sent.append)
    assert len(sent) == 1 and "AAA" in sent[0] and "BBB" in sent[0] and len(out["bounce_alerts"]) == 2

    def boom(_):
        raise RuntimeError("telegram down")

    assert len(mybook.screen_and_alert(None, "US", boom)["bounce_alerts"]) == 2  # a failed message never loses the screen


# ------------------------------------------------------------------ study age for the nightly steps
def test_the_nightly_study_age_follows_the_steps_of_every_market(db):
    now = dt.datetime(2026, 11, 26, 12, 0, tzinfo=UTC)

    def step(job, name, ago_h, status="ok"):
        db.execute("INSERT INTO job_runs (job, step, status, trigger, started_at, finished_at) VALUES (%s, %s, %s, 'timer', %s, %s)", (job, name, status, now - dt.timedelta(hours=ago_h), now))
        db.commit()

    step("in-process", "mybook-screen", 10)
    age = {r["study"]: r for r in sh.study_age(db, now, CFG)}
    assert age["mybook-screen"]["stale"]  # the US night never ran the step
    step("us-process", "mybook-screen", 60)  # 2.5 days
    age = {r["study"]: r for r in sh.study_age(db, now, CFG)}
    assert age["mybook-screen"]["stale"] and age["mybook-screen"]["age_days"] == pytest.approx(2.5)  # the OLDEST market decides
    step("us-process", "mybook-screen", 5)
    assert not {r["study"]: r for r in sh.study_age(db, now, CFG)}["mybook-screen"]["stale"]
    step("in-process", "mybook-radar", 80)  # 3.3 days
    assert {r["study"]: r for r in sh.study_age(db, now, CFG)}["mybook-radar"]["stale"]


# ------------------------------------------------------------------ world lead-lag, scored every night
@pytest.fixture(scope="module")
def study():
    frames = world_frames(mode="lag", n=700)
    fitted: dict = {}
    res = ll.run(None, frames=frames, only=["open_close", "next_day"], flows=None, fitted_out=fitted, now=dt.datetime(2026, 11, 20, tzinfo=UTC))
    return frames, res, fitted


def _evening(frames, hours=4):
    """The night of the last stored Indian session: a few hours after its close (the US session of that date has not closed)."""
    return frames["nifty50"]["close_at"].iloc[-1].to_pydatetime() + dt.timedelta(hours=hours)


def _store(conn, res, fitted, now):
    rid = ll.save(conn, res)
    return rid, ll.save_models(conn, rid, res, fitted, now=now)


def test_the_study_keeps_only_the_passing_models(study, conn):
    _, res, fitted = study
    assert res["passing"] and all("_fitted" not in t for t in res["targets"].values())  # the fitted sets never reach the stored result
    _, n = _store(conn, res, fitted, dt.datetime(2026, 11, 22, 8, 0, tzinfo=UTC))
    stored = ll.load_models(conn)
    assert n == len(stored) and set(stored) == {p["target"] for p in res["passing"]}
    for key, rec in stored.items():
        passing = {p["model"] for p in res["passing"] if p["target"] == key}
        assert set(rec["passing"]) == passing and rec["fit_date"] == "2026-11-22"
        assert set(rec["fitted"]["models"]) <= passing and all(f"ols:{c}" in passing for c in rec["fitted"]["ols"])


def test_a_new_study_replaces_the_stored_models(study, conn):
    _, res, fitted = study
    _store(conn, res, fitted, dt.datetime(2026, 11, 22, 8, 0, tzinfo=UTC))
    _store(conn, res, fitted, dt.datetime(2026, 11, 29, 8, 0, tzinfo=UTC))
    assert conn.execute("SELECT count(DISTINCT run_id) FROM world_models").fetchone()[0] == 1
    assert {r["fit_date"] for r in ll.load_models(conn).values()} == {"2026-11-29"}


def test_nothing_stored_means_nothing_to_score_and_no_failure(conn):
    r = ll.score_nightly(None, conn, now=dt.datetime(2026, 11, 25, 15, 0, tzinfo=UTC), frames=world_frames(n=50))
    assert r["failed"] is False and r["predictions"] == [] and conn.execute("SELECT count(*) FROM world_scores").fetchone()[0] == 0


def test_the_nightly_score_uses_only_closes_known_that_evening(study, conn):
    frames, res, fitted = study
    now = _evening(frames)
    _store(conn, res, fitted, now)
    kept = ll.frames_known(frames, now)
    assert kept["nifty50"].index[-1] == frames["nifty50"].index[-1]  # the Indian close of the day is in
    assert kept["spx"].index[-1] < frames["spx"].index[-1]  # tonight's US close (01:30 IST) is not
    base = ll.score_nightly(None, conn, now=now, frames=frames)
    assert not base["failed"] and base["predictions"], base
    # nothing that closes after the evening can change a score: make tonight's US close absurd
    wild = {k: f.copy() for k, f in frames.items()}
    for k in ("spx", "ixic", "dji", "rut", "vix"):  # the US sessions of tonight
        wild[k].iloc[-1, wild[k].columns.get_loc("close")] *= 7
    again = ll.score_nightly(None, conn, now=now, frames=wild)
    sig = lambda r: sorted((p["target"], p["model"], round(p["signal"], 12)) for p in r["predictions"])
    assert sig(base) == sig(again)
    # and a later evening's rows added to the table do not matter either
    early = ll.score_nightly(None, conn, now=frames["nifty50"]["close_at"].iloc[-1].to_pydatetime() - dt.timedelta(hours=1), frames=frames)
    assert {p["closes_through"] for p in early["predictions"]} == {str(frames["nifty50"].index[-2])}  # today's Indian close had not happened yet


def test_tomorrows_open_models_wait_for_the_us_close_instead_of_reading_a_stale_one(study, conn):
    frames, res, fitted = study
    now = _evening(frames)
    _store(conn, res, fitted, now)
    r = ll.score_nightly(None, conn, now=now, frames=frames)
    assert any(p["target"] == "nifty50:open_close" and p["model"] == "ols:spx_ret" for p in res["passing"])  # planted: this one passes
    # the one-input model of an input that closes after tonight's scoring has nothing to score yet: waiting, not an error, not a stale reading
    assert any(w["target"] == "nifty50:open_close" and w["model"] == "ols:spx_ret" and w["waiting_for"] == ["spx"] for w in r["waiting"])
    assert not any(p["model"] == "ols:spx_ret" and p["target"] == "nifty50:open_close" for p in r["predictions"])
    assert not r["failed"] and "waiting for a close" in r["message"]
    open_preds = [p for p in r["predictions"] if p["target"].endswith(":open_close")]
    assert all("spx" in p["inputs_pending"] for p in open_preds)
    # in the morning after the US close, the same models score with it
    morning = frames["spx"]["close_at"].iloc[-1].to_pydatetime() + dt.timedelta(hours=1)
    m = ll.score_nightly(None, conn, now=morning, frames=frames)
    assert not m["waiting"] and any(p["model"] == "ols:spx_ret" for p in m["predictions"])


def test_the_score_is_stored_with_its_as_of_date_and_the_card_shows_prediction_and_fit_dates(study, conn):
    frames, res, fitted = study
    now = _evening(frames)
    fit_at = dt.datetime(2026, 11, 22, 8, 0, tzinfo=UTC)
    rid, _ = _store(conn, res, fitted, fit_at)
    out = ll.score_nightly(None, conn, now=now, frames=frames)
    row = conn.execute("SELECT as_of, run_id, result FROM world_scores").fetchone()
    assert str(row[0]) == str(now.astimezone(ll.IST).date()) == row[2]["as_of"] and row[1] == rid
    assert row[2]["closes_through"] == str(frames["nifty50"].index[-1]) and out["message"].startswith(f"{len(out['predictions'])} predictions as of")
    for p in row[2]["predictions"]:
        assert p["fit_date"] == "2026-11-22" and p["for_date"] > p["closes_through"] and p["trained_through"]
    # scoring the same evening again replaces that day's row
    ll.score_nightly(None, conn, now=now + dt.timedelta(minutes=30), frames=frames)
    assert conn.execute("SELECT count(*) FROM world_scores").fetchone()[0] == 1
    from jineeei.web import world_service

    card = world_service.leadlag_card(conn)
    assert card["nightly"]["as_of"] == row[2]["as_of"]
    scored = [p for p in card["passing"] if p["scored"]["source"] == "nightly"]
    assert scored and all(p["scored"]["as_of"] == row[2]["as_of"] and p["scored"]["fit_date"] == "2026-11-22" and p["live"]["for_date"] for p in scored)
    assert {p["scored"]["source"] for p in card["passing"]} <= {"nightly", "waiting", "study"}
    js = (ROOT / "src/jineeei/web/static/app.js").read_text()
    assert "model fitted" in js and "scored ${esc(fmt.date(p.scored.as_of))}" in js


def test_a_target_that_cannot_be_scored_fails_the_step_but_not_the_others(study, conn, monkeypatch):
    frames, res, fitted = study
    now = _evening(frames)
    _store(conn, res, fitted, now)
    real = ll.build
    monkeypatch.setattr(ll, "build", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad table")) if a[4] == "niftybank" else real(*a, **k))
    r = ll.score_nightly(None, conn, now=now, frames=frames)
    assert r["failed"] and "not scored" in r["message"] and any(p["target"].startswith("nifty50") for p in r["predictions"])
