"""Schedule health: the run log, the expected runs from the timers + market calendars, each status, freshness, what to run, alerts."""

import datetime as dt
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from jineeei import cli, jobrun
from jineeei import schedule_health as sh
from jineeei.db import connect

UTC = dt.UTC
ROOT = Path(__file__).parent.parent
CFG = sh.load_config()


def at(day: str, hm: str, tz=UTC):
    d = dt.date.fromisoformat(day)
    h, m = (int(x) for x in hm.split(":"))
    return dt.datetime(d.year, d.month, d.day, h, m, tzinfo=tz)


@pytest.fixture
def db(conn, monkeypatch):
    """The test database with the run log switched on (jobrun opens its own connection to the same database)."""
    monkeypatch.setenv("JINEEEI_JOB_LOG", "1")
    monkeypatch.setattr(jobrun, "_db", lambda: connect(conn.test_url))
    jobrun._TAIL.clear()
    return conn


def run(conn, job, started, status="ok", step=None, parent=None, finished=None, message=None, trig="timer", log_tail=None):
    rid = conn.execute(
        "INSERT INTO job_runs (job, step, parent_id, trigger, started_at, finished_at, status, message, log_tail) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (job, step, parent, trig, started, finished or started + dt.timedelta(minutes=20), status, message, log_tail),
    ).fetchone()[0]
    conn.commit()
    return rid


def beats(conn, start, end, every=15):
    t = start
    while t <= end:
        conn.execute("INSERT INTO heartbeats (at) VALUES (%s) ON CONFLICT DO NOTHING", (t,))
        t += dt.timedelta(minutes=every)
    conn.commit()


NOW = at("2026-11-03", "02:00")  # Tue 07:30 IST: Monday 2 Nov's runs are all past
MON = "2026-11-02"


def cells(res, job, session=MON):
    return [c for c in res["jobs"][job]["runs"] if c["session"] == session]


def check(conn, now=NOW):
    return sh.evaluate(conn, now, CFG)


# ------------------------------------------------------------------ timers -> expected runs
def test_oncalendar_forms_used_by_the_timers_expand_to_the_right_times():
    day = dt.date(2026, 10, 30)  # a Friday
    hm = lambda spec: [t.strftime("%H:%M:%S") for t in sh.Spec(spec).on(day)]
    assert hm("Mon..Fri 18:00 Asia/Kolkata") == ["18:00:00"]
    assert hm("Mon..Fri 09:15,30,45:00 Asia/Kolkata") == ["09:15:00", "09:30:00", "09:45:00"]
    assert hm("Mon..Fri 10..14:00/15:00 Asia/Kolkata")[:5] == ["10:00:00", "10:15:00", "10:30:00", "10:45:00", "11:00:00"]
    assert len(hm("Mon..Fri 10..14:00/15:00 Asia/Kolkata")) == 20
    assert hm("Mon..Fri 15:00,15,30:00 Asia/Kolkata") == ["15:00:00", "15:15:00", "15:30:00"]
    assert hm("Mon..Fri 15:20:05 Asia/Kolkata") == ["15:20:05"]
    assert hm("Tue..Sat 07:00 Asia/Kolkata") == ["07:00:00"]
    assert hm("Sat 06:30 Asia/Kolkata") == [] and hm("*-*-* 23:30 Asia/Kolkata") == ["23:30:00"]


def test_every_installed_timer_is_read_and_the_interval_timer_has_no_clock_times():
    t = sh.timers()
    assert {"in-collect", "in-process", "us-collect", "us-process", "trades-watch-in", "backup", "heartbeat", "trickle"} <= set(t)
    assert t["trickle"]["interval"] and not t["trickle"]["specs"]
    assert len(t["in-collect"]["specs"]) == 2  # 18:00 and the 21:00 retry


def test_expected_runs_skip_market_holidays_and_follow_the_us_session_day(conn):
    start, end = at("2026-09-28", "00:00"), at("2026-12-01", "00:00")
    exp = sh.expected_runs(conn, start, end, CFG)
    gandhi = [e for e in exp if e["job"] == "in-collect" and e["session"] == dt.date(2026, 10, 2)]  # NSE closed on Gandhi Jayanti
    assert gandhi and not any(e["expected"] for e in gandhi)
    assert all(e["expected"] for e in exp if e["job"] == "in-collect" and e["session"] == dt.date(2026, 10, 1))
    # Thanksgiving Thu 26 Nov: the Fri 27 06:00 IST run would collect a session that did not happen; Sat 28 collects the half day
    us = {e["at"].astimezone(dt.timezone(dt.timedelta(hours=5.5))).date().isoformat(): e for e in exp if e["job"] == "us-collect" and e["at"].astimezone(dt.timezone(dt.timedelta(hours=5.5))).hour == 6}
    assert not us["2026-11-27"]["expected"] and us["2026-11-28"]["expected"] and us["2026-11-24"]["session"] == dt.date(2026, 11, 23)


def test_us_timers_follow_new_york_time_through_the_daylight_saving_change(conn):
    exp = sh.expected_runs(conn, at("2026-10-26", "00:00"), at("2026-11-09", "00:00"), CFG)
    first: dict[str, dt.datetime] = {}
    for e in exp:
        if e["job"] == "trades-watch-us" and e["expected"]:
            first.setdefault(e["at"].date().isoformat(), e["at"])  # exp is sorted: the first run of each UTC day is the 09:30 New York one
    opens = {d: t.strftime("%H:%M") for d, t in first.items()}
    assert opens["2026-10-30"] == "13:30"  # EDT: 09:30 New York = 13:30 UTC
    assert opens["2026-11-06"] == "14:30"  # EST after 1 Nov


# ------------------------------------------------------------------ every status
def test_status_ok_and_the_unneeded_retry_is_not_a_miss(db):
    beats(db, at(MON, "00:00"), NOW)
    run(db, "in-collect", at(MON, "12:31"))
    c = cells(check(db), "in-collect")
    assert [x["status"] for x in c] == ["ok", "not_expected"] and "retry" in c[1]["detail"]
    assert not [p for p in check(db)["problems"] if p["job"] == "in-collect"]


def test_status_late_when_it_started_after_its_grace(db):
    beats(db, at(MON, "00:00"), NOW)
    run(db, "in-collect", at(MON, "13:45"))  # 75 minutes after 18:00 IST; grace is 45
    c = cells(check(db), "in-collect")[0]
    assert c["status"] == "late" and "75 min" in c["detail"] and "catch-up" in c["detail"]


def test_status_missed_when_nothing_started_and_the_machine_was_on(db):
    beats(db, at(MON, "00:00"), NOW)
    r = check(db)
    assert [x["status"] for x in cells(r, "in-collect")] == ["missed", "missed"]
    p = next(p for p in r["problems"] if p["job"] == "in-collect")
    assert p["status"] == "missed" and p["critical"]


def test_status_machine_off_from_a_heartbeat_gap(db):
    beats(db, at(MON, "00:00"), at(MON, "09:00"))
    beats(db, at(MON, "17:00"), NOW)  # nothing from 09:00 to 17:00 UTC: both 12:30 and 15:30 fall in the gap
    c = cells(check(db), "in-collect")
    assert [x["status"] for x in c] == ["machine_off", "machine_off"] and "off or asleep" in c[0]["detail"]


def test_a_missing_heartbeat_history_is_never_called_machine_off(db):
    assert cells(check(db), "in-collect")[0]["status"] == "not_expected"  # nothing was ever logged: the log has not started
    run(db, "verdicts", at("2026-10-25", "05:00"), trig="cli")  # logging started, but no heartbeat yet: cannot say the machine was off
    assert cells(check(db), "in-collect")[0]["status"] == "missed"


def test_status_failed_names_the_step_and_marks_the_later_chain_steps_blocked(db):
    beats(db, at(MON, "00:00"), NOW)
    run(db, "in-collect", at(MON, "12:31"))
    pid = run(db, "in-process", at(MON, "13:31"), "failed", message="features: MemoryError")
    for s, st in (("marks", "ok"), ("paper", "ok"), ("features", "failed"), ("pool", "failed"), ("signals", "failed"), ("trades", "ok")):
        run(db, "in-process", at(MON, "13:40"), st, step=s, parent=pid, message=None if st == "ok" else f"{s} broke", log_tail="x" if st != "ok" else None)
    r = check(db)
    c = cells(r, "in-process")[0]
    assert c["status"] == "failed" and c["step"] == "features" and "failed at features" in c["detail"]
    by = {s["step"]: s for s in c["steps"]}
    assert by["features"]["status"] == "failed" and by["pool"]["status"] == "blocked" and by["pool"]["blocked_by"] == "features"
    assert by["signals"]["blocked_by"] == "features" and by["marks"]["status"] == "ok" and by["trades"]["status"] == "ok"
    assert by["swing"]["status"] == "blocked" and by["swing"]["blocked_by"] == "features"  # never ran after features failed


def test_status_partial_and_killed(db):
    beats(db, at(MON, "00:00"), NOW)
    run(db, "in-collect", at(MON, "12:31"), "partial", message="nse-fiidii: timeout")
    run(db, "us-collect", at("2026-11-03", "00:31"), "killed", message="killed by the system")  # the 06:00 IST Tue run collects Monday's US session
    r = check(db)
    assert cells(r, "in-collect")[0]["status"] == "partial"
    k = cells(r, "us-collect")[0]
    assert k["status"] == "killed" and any(p["job"] == "us-collect" and p["status"] == "killed" for p in r["problems"])


def test_a_run_still_marked_running_after_the_hang_limit_counts_as_killed(db):
    beats(db, at(MON, "00:00"), NOW)
    rid = run(db, "in-collect", at(MON, "12:31"), "running")
    db.execute("UPDATE job_runs SET finished_at = NULL WHERE id = %s", (rid,))
    db.commit()
    c = cells(check(db), "in-collect")[0]
    assert c["status"] == "killed" and "never finished" in c["run"]["message"]


def test_status_blocked_downstream_job_when_the_collect_before_it_failed(db):
    beats(db, at(MON, "00:00"), NOW)
    run(db, "in-collect", at(MON, "12:31"), "failed", message="nse-eod: 503")
    run(db, "in-collect", at(MON, "15:31"), "failed", message="nse-eod: 503")  # the retry failed too
    r = check(db)
    p = cells(r, "in-process")
    assert [x["status"] for x in p] == ["blocked", "blocked"] and p[0]["blocked_by"] == "in-collect"
    assert {x["status"] for x in cells(r, "in-collect")} == {"failed"}


def test_a_good_retry_recovers_a_failed_first_run(db):
    beats(db, at(MON, "00:00"), NOW)
    run(db, "in-collect", at(MON, "12:31"), "failed", message="timeout")
    run(db, "in-collect", at(MON, "15:32"), "ok")
    c = cells(check(db), "in-collect")
    assert [x["status"] for x in c] == ["ok", "ok"] and "recovered" in c[0]["detail"]
    assert not [p for p in check(db)["problems"] if p["job"] == "in-collect"]


def test_a_past_slot_made_good_by_a_later_run_is_recovered_and_leaves_the_problems_and_the_count(db):
    now = at("2026-11-04", "02:00")
    beats(db, at("2026-10-30", "00:00"), now)
    run(db, "in-collect", at("2026-10-30", "12:31"))  # the timer has been running since Friday
    run(db, "in-collect", at(MON, "12:31"), "failed", message="timeout")
    run(db, "in-collect", at(MON, "15:32"), "failed", message="timeout")
    run(db, "in-collect", at("2026-11-03", "12:31"))  # Tuesday's session ran fine: a later session of the same job makes Monday good
    r = check(db, now)
    c = cells(r, "in-collect")
    assert [x["status"] for x in c] == ["recovered", "recovered"] and c[0]["was"] == "failed" and "recovered" in c[0]["detail"]
    assert not [p for p in r["problems"] if p["job"] == "in-collect"]
    assert r["recovered"] == 2 and "2 past slots missed" in r["summary"]
    assert r["open_problems"] == len(r["problems"]) + len([f for f in r["freshness"] if f["stale"]]) + len([x for x in r["studies"] if x["stale"]])


def test_a_slot_with_no_later_good_run_stays_a_problem_and_a_run_of_an_earlier_session_does_not_close_it(db):
    beats(db, at("2026-10-30", "00:00"), NOW)
    run(db, "in-collect", at("2026-10-30", "12:31"))
    run(db, "in-collect", at(MON, "12:31"), "failed", message="timeout")
    r = check(db)
    assert cells(r, "in-collect")[0]["status"] == "failed" and any(p["job"] == "in-collect" and p["session"] == MON for p in r["problems"])
    assert r["recovered"] == 0 and "open problem" in r["summary"] and "past slot" not in r["summary"]


def test_a_later_run_does_not_close_a_slot_of_a_later_session(db):
    sh._recovery_pass(cs := [
        {"at": "2026-11-02T12:30:00+00:00", "session": "2026-11-02", "market": "IN", "status": "ok"},
        {"at": "2026-11-03T12:30:00+00:00", "session": "2026-11-03", "market": "IN", "status": "failed"},
    ])
    assert [c["status"] for c in cs] == ["ok", "failed"]  # the good run is of an earlier session: it does not make the later slot good


def test_a_timer_is_not_expected_before_its_first_run_and_the_summary_says_open_problems_apart_from_past_slots(db):
    beats(db, at("2026-10-25", "00:00"), NOW)
    run(db, "in-collect", at("2026-10-26", "12:31"), trig="cli")  # logging has started
    run(db, "world", at("2026-11-01", "03:00"))  # the world timer's first run: installed about 1 Nov
    r = check(db)
    w = r["jobs"]["world"]["runs"]
    old = [c for c in w if at("2026-10-26", "00:00").isoformat() <= c["at"] < at("2026-10-31", "00:00").isoformat()]
    assert old and all(c["status"] == "not_expected" and "first run" in c["detail"] for c in old)
    assert not [p for p in r["problems"] if p["job"] == "world" and p["at"] < at("2026-11-01", "00:00").isoformat()]
    res = {"problems": [{"text": "a"}, {"text": "b"}], "freshness": [], "studies": [], "recovered": 5}
    assert sh.summary(res).startswith("2 open problems: a; b") and sh.summary(res).endswith("5 past slots missed (made good by a later run)")
    assert sh.summary({"problems": [], "freshness": [], "studies": [], "recovered": 1}) == "No open problems; 1 past slot missed (made good by a later run)"
    assert sh.summary({"problems": [], "freshness": [], "studies": [], "recovered": 0}) == "All scheduled runs OK"


def test_a_blocked_process_slot_is_recovered_by_a_later_good_process_run(db):
    beats(db, at("2026-10-30", "00:00"), NOW)
    run(db, "in-collect", at("2026-10-30", "12:31"))
    run(db, "in-process", at("2026-10-30", "13:31"))
    beats(db, at("2026-11-03", "00:00"), at("2026-11-04", "02:00"))
    run(db, "in-collect", at(MON, "12:31"), "failed", message="503")
    run(db, "in-collect", at(MON, "15:31"), "failed", message="503")
    run(db, "in-collect", at("2026-11-03", "12:31"))
    run(db, "in-process", at("2026-11-03", "13:31"))
    r = check(db, at("2026-11-04", "02:00"))
    assert {x["status"] for x in cells(r, "in-process")} == {"recovered"}
    assert not [p for p in r["problems"] if p["job"] in ("in-collect", "in-process")]


def test_the_page_shades_a_recovered_slot_and_counts_it_apart_from_not_completed():
    js = (ROOT / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    css = next((ROOT / "src" / "jineeei" / "web" / "static").glob("*.css")).read_text()
    assert "recovered:" in js and ".sh-cell.st-recovered" in css and "made good later" in js


def test_holiday_and_pending(db):
    db.execute("INSERT INTO market_holidays (market, holiday_date, description) VALUES ('IN', '2026-10-28', 'test holiday')")
    db.commit()
    beats(db, at("2026-10-25", "00:00"), NOW)
    r = check(db)
    hol = [c for c in r["jobs"]["in-collect"]["runs"] if c["session"] == "2026-10-28"]
    assert hol and {c["status"] for c in hol} == {"not_expected"} and hol[0]["detail"] == "market holiday"
    early = check(db, at(MON, "12:35"))  # 5 minutes after the 18:00 IST time: inside the grace
    assert cells(early, "in-collect")[0]["status"] == "pending" and not [p for p in early["problems"] if p["job"] == "in-collect" and p["session"] == MON]


def test_the_trickle_timer_is_healthy_while_its_last_run_is_recent(db):
    beats(db, at(MON, "00:00"), NOW)
    run(db, "trickle", NOW - dt.timedelta(minutes=20))
    assert check(db)["jobs"]["trickle"]["status"] == "ok"
    assert check(db, NOW + dt.timedelta(hours=3))["jobs"]["trickle"]["status"] in ("missed", "machine_off")


# ------------------------------------------------------------------ freshness and studies
def test_freshness_names_the_job_that_makes_each_stale_item(db):
    beats(db, at(MON, "00:00"), NOW)
    iid = db.execute("INSERT INTO instruments (market, symbol, series, currency) VALUES ('IN', 'AAA', 'EQ', 'INR') RETURNING id").fetchone()[0]
    for d in ("2026-10-30", "2026-11-02"):
        db.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, close, source) VALUES (%s, %s, 10, 't')", (d, iid))
    db.execute("INSERT INTO marks_daily (market, as_of, symbol, components) VALUES ('IN', '2026-10-28', 'AAA', '{}')")
    db.commit()
    f = {(x["item"], x["market"]): x for x in check(db)["freshness"]}
    assert not f[("prices", "IN")]["stale"]  # the 2 Nov close is stored
    m = f[("marks", "IN")]
    assert m["stale"] and m["latest"] == "2026-10-28" and m["produced_by"] == "process-in" and m["lag"] == "2 sessions"
    assert f[("prices", "US")]["stale"] and f[("prices", "US")]["lag"] == "never"
    assert f[("prices", "US")]["produced_by"] == "collect-us"


def test_a_study_past_its_limit_offers_a_run_button_and_a_recent_one_does_not(db):
    run(db, "verdicts", NOW - dt.timedelta(days=3), trig="cli")
    run(db, "mover-model", NOW - dt.timedelta(days=12), trig="cli")
    r = check(db)
    st = {s["study"]: s for s in r["studies"]}
    assert not st["verdicts"]["stale"] and st["mover-model"]["stale"] and st["eve-rally"]["stale"] and st["eve-rally"]["last"] is None
    a = next(x for x in r["actions"] if x["problem"] == "study|mover-model")
    assert a["jobs"] == ["mover-model"] and "about 10 minutes" in a["title"]


# ------------------------------------------------------------------ what to run
def test_what_to_run_goes_in_dependency_order_and_offers_a_single_step_rerun():
    probs = [
        {"key": "us-process|x|failed", "job": "us-process", "status": "failed", "market": "US", "step": "pool", "at": "x", "critical": True, "text": "t"},
        {"key": "in-collect|y|missed", "job": "in-collect", "status": "missed", "market": "IN", "step": None, "at": "y", "critical": True, "text": "t"},
        {"key": "in-process|y|blocked", "job": "in-process", "status": "blocked", "market": "IN", "step": None, "at": "y", "critical": True, "text": "t", "blocked_by": "in-collect"},
    ]
    acts = sh.what_to_run(CFG, probs, [], [])
    assert acts[0]["problem"] == "all" and acts[0]["jobs"] == ["collect-in", "process-in", "process-us"]  # India collect before India processing
    us = next(a for a in acts if a["problem"].startswith("us-process"))
    assert us["jobs"] == ["process-us"] and us["step_only"]["jobs"] == ["pool-US"] and "pool only" in us["step_only"]["title"]
    blocked = next(a for a in acts if a["problem"].startswith("in-process"))
    assert blocked["jobs"] == ["collect-in", "process-in"]
    assert all(j in __import__("jineeei.web.jobs", fromlist=["JOBS"]).JOBS for a in acts for j in a["jobs"] + a.get("step_only", {}).get("jobs", []))


def test_the_button_queues_jobs_one_after_the_other_and_stops_at_a_failure(monkeypatch):
    from jineeei.web import jobs

    order = []

    def fake_start(self, name):
        order.append(name)
        return jobs.Job("id", name, dt.datetime.now(), dt.datetime.now(), 1 if name == "process-in" else 0)

    monkeypatch.setattr(jobs.JobRunner, "start", fake_start)
    r = jobs.JobRunner()
    q = r.queue(["collect-in", "process-in", "collect-us"])
    for _ in range(50):
        if q["state"] != "running":
            break
        __import__("time").sleep(0.1)
    assert order == ["collect-in", "process-in"] and q["state"] == "stopped" and q["stopped_at"] == "process-in" and q["current"] is None
    with pytest.raises(KeyError):
        r.queue(["collect-in", "rm -rf"])
    order.clear()
    q = r.queue(["collect-in", "collect-us"])
    for _ in range(50):
        if q["state"] != "running":
            break
        __import__("time").sleep(0.1)
    assert order == ["collect-in", "collect-us"] and q["state"] == "done"


# ------------------------------------------------------------------ alerts
def test_a_problem_is_sent_to_telegram_once_and_not_again(db):
    beats(db, at(MON, "00:00"), NOW)
    sent = []
    first = sh.send_alerts(db, sent.append, NOW, CFG)
    assert first > 0 and any("in-collect" in m and "What to run" in m for m in sent)
    n = len(sent)
    assert sh.send_alerts(db, sent.append, NOW + dt.timedelta(minutes=15), CFG) == 0 and len(sent) == n  # the same problem is not told twice
    run(db, "in-collect", at(MON, "12:31"))  # fixed by hand later: that problem is gone and nothing new is sent about it
    later = [m for m in sent[n:] if "in-collect" in m]
    sh.send_alerts(db, sent.append, NOW + dt.timedelta(minutes=30), CFG)
    assert not [m for m in sent[n:] if "in-collect" in m and "missed" in m] and not later


def test_a_run_inside_its_grace_is_not_alerted(db):
    beats(db, at(MON, "00:00"), at(MON, "12:40"))
    sent = []
    sh.send_alerts(db, sent.append, at(MON, "12:40"), CFG)  # 10 minutes after 18:00 IST: inside the 45-minute grace
    assert not [m for m in sent if "in-collect" in m]


def test_the_morning_line_says_all_ok_or_counts_the_problems(db, monkeypatch):
    monkeypatch.setattr(sh, "evaluate", lambda conn, now=None, cfg=None: {"problems": [], "freshness": [], "studies": []})
    assert sh.morning_line(db) == "Schedule: all OK"
    monkeypatch.setattr(sh, "evaluate", lambda conn, now=None, cfg=None: {"problems": [{}, {}], "freshness": [{"stale": True}], "studies": [{"stale": False}]})
    assert sh.morning_line(db).startswith("Schedule: 3 open problems")


# ------------------------------------------------------------------ the run log itself
def test_log_tail_hides_tokens_keys_and_one_time_codes():
    raw = ("GROWW_TOTP_SECRET=JBSWY3DPEHPK3PXP token: abcd1234efgh5678 https://api.telegram.org/bot123456789:AAEhBP0av28ZZZZZZZZZZZZZZZZZZZZZZZZ/sendMessage "  # gitleaks:allow (fake value: tests that secrets are redacted)
           "?apikey=SECRETKEY99 Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abcdefghijkl.mnopqrstuvwx password=hunter2hunter2 totp 123456")  # fmt: skip
    out = jobrun.redact(raw)
    for secret in ("JBSWY3DPEHPK3PXP", "abcd1234efgh5678", "AAEhBP0av28Z", "SECRETKEY99", "eyJhbGciOiJIUzI1NiJ9", "hunter2hunter2", "123456"):  # gitleaks:allow (fake value: tests that secrets are redacted)
        assert secret not in out
    assert "sendMessage" in out and jobrun.redact("marks 2026-11-02: 2,214 stocks") == "marks 2026-11-02: 2,214 stocks"


def test_a_failed_job_stores_its_redacted_log_tail(db):
    jobrun._TAIL.extend(["step features started", "token=abcdef123456789 rejected"])  # gitleaks:allow (fake value: tests that secrets are redacted)
    with pytest.raises(RuntimeError), jobrun.job("in-process"):
        raise RuntimeError("password=hunter2hunter2 refused")
    row = db.execute("SELECT status, message, log_tail FROM job_runs WHERE job = 'in-process' AND step IS NULL").fetchone()
    assert row[0] == "failed" and "hunter2" not in row[1] and "abcdef123456789" not in row[2] and "step features started" in row[2]


def test_job_and_step_rows_with_status_ok_partial_and_failed(db):
    def steps(job, plan):
        with jobrun.job(job) as h:
            for name, fn in plan:
                try:
                    h.rc |= jobrun.run_step(name, fn)
                except Exception:  # noqa: BLE001
                    h.rc |= 1

    def boom():
        raise ValueError("bad data")

    steps("in-process", [("marks", lambda: 0), ("paper-in", lambda: 0)])
    steps("us-process", [("marks", lambda: 0), ("pool US", boom)])
    steps("in-collect", [("nse-eod", lambda: 1), ("nse-fiidii", boom)])
    jobs = {r[0]: r[1:] for r in db.execute("SELECT job, status, message FROM job_runs WHERE step IS NULL")}
    assert jobs["in-process"][0] == "ok" and jobs["us-process"][0] == "partial" and "pool: ValueError: bad data" in jobs["us-process"][1] and jobs["in-collect"][0] == "failed"
    st = {(r[0], r[1]): r[2] for r in db.execute("SELECT j.job, s.step, s.status FROM job_runs s JOIN job_runs j ON j.id = s.parent_id")}
    assert st[("in-process", "paper")] == "ok" and st[("us-process", "pool")] == "failed"  # market stripped from the step name


def test_a_step_that_catches_its_own_error_is_still_logged_as_failed(db):
    def swallowed():
        jobrun.failed("trades step IN failed: db down")
        return 0

    with jobrun.job("in-process") as h:
        h.rc = jobrun.run_step("marks", lambda: 0)
        h.rc |= jobrun.run_step("trades", swallowed)
    r = db.execute("SELECT status, message FROM job_runs WHERE step = 'trades'").fetchone()
    assert r == ("failed", "trades step IN failed: db down")
    assert db.execute("SELECT status FROM job_runs WHERE step IS NULL").fetchone()[0] == "partial"  # marks fine, trades failed


def test_a_heavy_step_killed_by_the_system_is_logged_as_killed(db, monkeypatch):
    monkeypatch.setenv("JINEEEI_STEP_PROCESSES", "1")
    monkeypatch.setattr(cli.notify, "send", lambda m: True)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=-9))
    with jobrun.job("in-process") as h:
        h.rc = cli._own_process("pool IN", lambda a: 0, None, ["pool"])
    assert db.execute("SELECT status FROM job_runs WHERE step = 'pool'").fetchone()[0] == "killed"
    assert db.execute("SELECT status FROM job_runs WHERE step IS NULL").fetchone()[0] == "killed"


def test_commands_get_the_job_name_the_timers_use(monkeypatch):
    ns = lambda **k: SimpleNamespace(**k)
    assert cli._job_name(ns(cmd="trades-watch", market="IN")) == "trades-watch-in"
    assert cli._job_name(ns(cmd="trades-morning", market="US")) == "trades-morning-us"
    assert cli._job_name(ns(cmd="fundamentals-trickle", status=False, resume=False)) == "trickle"
    assert cli._job_name(ns(cmd="fundamentals-trickle", status=True, resume=False)) is None
    assert cli._job_name(ns(cmd="fundamentals", market="US")) == "fundamentals"
    assert cli._job_name(ns(cmd="range-finder", study=True)) == "range-finder-study" and cli._job_name(ns(cmd="range-finder", study=False)) is None
    assert cli._job_name(ns(cmd="collect-in")) is None  # writes its own job row
    assert cli._job_name(ns(cmd="marks", market="IN")) is None  # a CLI run of a plain command is not a job ...
    monkeypatch.setenv("JINEEEI_TRIGGER", "manual")
    assert cli._job_name(ns(cmd="marks", market="IN")) == "marks-in"  # ... but a button press always is
    assert cli._job_name(ns(cmd="check-gaps")) == "check-gaps"


def test_the_heartbeat_command_writes_a_beat_and_sends_new_alerts_once(db, monkeypatch):
    monkeypatch.setattr(cli, "connect", lambda *a, **k: connect(db.test_url))
    sent = []
    monkeypatch.setattr(cli.notify, "send", lambda m: sent.append(m) or True)
    monkeypatch.setattr(sh, "evaluate", lambda conn, now=None, cfg=None: {"problems": [], "freshness": [], "studies": [], "actions": [], "jobs": {}})
    assert cli.cmd_heartbeat(SimpleNamespace()) == 0
    assert db.execute("SELECT count(*) FROM heartbeats").fetchone()[0] == 1


def test_run_logged_wraps_a_script_as_a_job(db):
    assert cli.cmd_run_logged(SimpleNamespace(job="backup", command=["--", "true"])) == 0
    assert cli.cmd_run_logged(SimpleNamespace(job="backup", command=["--", "false"])) == 1
    assert [r[0] for r in db.execute("SELECT status FROM job_runs WHERE job = 'backup' ORDER BY id")] == ["ok", "failed"]


# ------------------------------------------------------------------ the timers and the page
def test_persistent_review_matches_the_timer_files():
    t = sh.timers()
    for job in CFG["persistent"]["true_for"]:
        assert t[job]["persistent"], f"{job}.timer should be Persistent=true (a missed run is caught up after the machine starts)"
    for job in CFG["persistent"]["false_for"]:
        assert not t[job]["persistent"], f"{job}.timer should be Persistent=false"
    assert set(CFG["persistent"]["true_for"]) | set(CFG["persistent"]["false_for"]) == set(t)


def test_the_api_serves_the_card_and_queues_only_known_jobs(db, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import jobs
    from jineeei.web.server import create_app

    monkeypatch.setenv("DATABASE_URL", db.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", db.test_url)
    queued = []
    monkeypatch.setattr(jobs.QueueRunner, "queue", lambda self, names, trigger="manual": queued.append(names) or {"id": "q", "jobs": names})
    c = TestClient(create_app())
    h = {"x-jineeei-action": "1", "origin": "http://localhost:8080"}
    j = c.get("/api/schedule-health").json()
    assert {"summary", "jobs", "problems", "freshness", "studies", "actions", "manual_runs", "queues", "days"} <= set(j) and "in-collect" in j["jobs"]
    assert c.post("/api/schedule-health/run", json={"jobs": ["collect-in", "process-in"]}, headers=h).status_code == 200 and queued == [["collect-in", "process-in"]]
    monkeypatch.undo()
    bad = TestClient(create_app()).post("/api/schedule-health/run", json={"jobs": ["collect-in", "rm -rf /"]}, headers=h)
    assert bad.status_code == 422


def test_the_page_script_has_the_card_and_the_grid():
    from pathlib import Path

    js = (Path(__file__).parent.parent / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    assert "function scheduleCard" in js and "data-queue" in js and "sh-grid" in js and "/api/schedule-health/run" in js


def test_the_heartbeat_timer_is_not_expected_to_log_a_job_run(db):
    """The heartbeat proves the machine is on through its own table; counting its 15-minute slots as job runs showed 'heartbeat missed' forever."""
    beats(db, at(MON, "00:00"), NOW)
    r = check(db)
    assert "heartbeat" not in r["jobs"] and not [p for p in r["problems"] if p["job"] == "heartbeat"]
    assert not [e for e in sh.expected_runs(db, at(MON, "00:00"), NOW, CFG) if e["job"] == "heartbeat"]


# ----------------------------------------------------------------------------- progress and time left
def test_progress_counts_due_runs_that_completed_and_leaves_out_holidays_and_pending():
    now = at(MON, "12:00")
    cell = lambda st, hm="06:00": {"status": st, "at": at(MON, hm).isoformat()}
    jobs = {"a": {"runs": [cell("ok"), cell("late"), cell("missed"), cell("failed"), cell("not_expected"), cell("pending", "20:00")]},
            "b": {"runs": [{"status": "ok", "at": at("2026-11-01", "06:00").isoformat()}, cell("blocked")]},
            "c": {"interval": True}}  # fmt: skip
    p = sh.progress(jobs, now)
    assert p["due"] == 6 and p["completed"] == 3 and p["pct"] == 50.0  # holiday and not-yet-due are not counted
    assert p["counts"] == {"ok": 2, "late": 1, "missed": 1, "failed": 1, "blocked": 1}
    assert p["today_due"] == 5 and p["today_completed"] == 2 and p["today_pct"] == 40.0
    assert sh.progress({}, now)["pct"] is None  # nothing due: no percentage, never a made-up 100


def test_typical_minutes_is_the_median_of_the_last_ok_runs_and_ignores_failures(db):
    now = at(MON, "12:00")
    for i, mins in enumerate([4, 6, 40, 5, 7]):  # the 40 is an outlier: the median ignores it
        run(db, "world", at(MON, "06:00") - dt.timedelta(days=i + 1), finished=at(MON, "06:00") - dt.timedelta(days=i + 1) + dt.timedelta(minutes=mins))
    run(db, "world", at(MON, "06:00") - dt.timedelta(days=9), status="failed", finished=at(MON, "06:00") - dt.timedelta(days=9) + dt.timedelta(minutes=90))
    run(db, "verdicts", at(MON, "05:00"), finished=at(MON, "05:00") + dt.timedelta(minutes=10, seconds=30))
    t = sh.typical_minutes(db, now)
    assert t["world"] == {"minutes": 6.0, "runs": 5} and t["verdicts"]["minutes"] == 10.5 and "in-collect" not in t


def test_the_dashboard_gets_progress_and_a_time_for_each_job_from_the_log_else_the_label(db):
    from jineeei.web.jobs import job_minutes

    beats(db, at(MON, "00:00"), NOW)
    run(db, "in-collect", at(MON, "10:00"), finished=at(MON, "10:00") + dt.timedelta(minutes=8))
    r = check(db)
    assert r["progress"]["due"] >= 1 and r["typical"]["in-collect"]["minutes"] == 8.0
    jm = job_minutes(r["typical"])
    assert jm["collect-in"] == {"minutes": 8.0, "source": "history", "runs": 1}  # the button's key, the timer's log name
    assert jm["verdicts"]["source"] == "label" and jm["verdicts"]["minutes"] == 10.0  # "≈10 min" in the label
    assert jm["process-in"]["minutes"] is None  # no log, no estimate in the label: unknown, not zero


def test_the_schedule_card_shows_the_percentage_and_the_time_left():
    js = (ROOT / "src/jineeei/web/static/app.js").read_text()
    for needle in ("function shProgressBlock", "of scheduled runs completed", "To fix everything:", "Running now:", "shRemaining(sh, fixAll.jobs", "job_minutes"):
        assert needle in js, needle


# ------------------------------------------------------------------ a good run by hand closes an old problem; timers that are not switched on
def test_a_good_run_started_by_hand_after_the_slot_window_closes_the_problem(db):
    """The weekly fundamentals slot (Sat 06:30 IST) failed; a person ran it again on Sunday, after the slot's one-day window: it was left open for a week."""
    sat, sun = "2026-12-05", "2026-12-06"
    run(db, "fundamentals", at(sat, "01:00"), "failed", message="SEC request failed")
    now = at(sun, "15:00")
    assert any(p["job"] == "fundamentals" for p in check(db, now)["problems"])
    run(db, "fundamentals", at(sun, "11:00"), "ok", trig="manual")
    r = check(db, now)
    c = cells(r, "fundamentals", sat)[0]
    assert c["status"] == "recovered" and "manual run" in c["detail"]
    assert not any(p["job"] == "fundamentals" for p in r["problems"]) and r["recovered"] >= 1


def test_a_failed_manual_run_or_one_before_the_slot_closes_nothing():
    cell = lambda: {"at": "2026-11-02T12:30:00+00:00", "session": "2026-11-02", "market": "IN", "status": "failed", "run": {"id": 1}}
    mk = lambda i, t, st: {"id": i, "status": st, "trigger": "manual", "started_at": t, "finished_at": t + dt.timedelta(minutes=5)}
    for runs in ([mk(2, at("2026-11-02", "16:00"), "failed")], [mk(2, at("2026-11-02", "08:00"), "ok")], [mk(1, at("2026-11-02", "16:00"), "ok")]):
        sh._recovery_pass(cs := [cell()], runs)
        assert cs[0]["status"] == "failed"


def test_only_timers_enabled_on_the_machine_are_expected(tmp_path):
    units, wants = tmp_path / "units", tmp_path / "wants"
    units.mkdir()
    wants.mkdir()
    for job in ("in-collect", "manager-settle-in"):
        (units / f"jineeei-{job}.timer").write_text("[Timer]\nOnCalendar=Mon..Fri 18:00 Asia/Kolkata\n")
    (wants / "jineeei-in-collect.timer").write_text("")  # the link systemd makes on `enable`
    sh._parse_timers.cache_clear()
    assert set(sh.timers(units)) == {"in-collect", "manager-settle-in"}  # an explicit folder: every file (what the tests use)
    assert sh.enabled_timers(wants) == {"in-collect"}
    assert sh.enabled_timers(tmp_path / "no-such-folder") is None  # not a systemd machine: nothing is filtered
    (wants / "jineeei-in-collect.timer").unlink()
    assert sh.enabled_timers(wants) is None  # none of ours enabled: a development box, nothing is filtered


def test_a_timer_switched_on_only_today_has_no_missed_slots_from_before(db, tmp_path, monkeypatch):
    """The manager's settle timers were enabled on 6 Dec: 28 slots before that showed as "missed, nothing started"."""
    wants = tmp_path / "wants"
    wants.mkdir()
    link = wants / "jineeei-in-collect.timer"
    link.write_text("")
    import os

    os.utime(link, (at("2026-10-01", "00:00").timestamp(),) * 2)  # enabled long ago: its slots in the window all count
    (wants / "jineeei-manager-settle-in.timer").write_text("")  # enabled just now
    monkeypatch.setattr(sh, "SYSTEMD_WANTS", wants)
    t = sh.timers()
    assert set(t) == {"in-collect", "manager-settle-in"} and t["manager-settle-in"]["since"] > t["in-collect"]["since"]
    exp = sh.expected_runs(db, at("2026-10-20", "00:00"), at("2026-11-02", "00:00"), CFG)
    assert not [e for e in exp if e["job"] == "manager-settle-in"] and [e for e in exp if e["job"] == "in-collect"]
