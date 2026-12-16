"""The job queue: the dashboard's "Run" buttons put rows in job_queue, the separate `jineeei job-runner` process runs them, one at a time.

Nothing here runs inside the web process. The web side only inserts and reads rows (`enqueue`, `listing`, `chains`); the runner side claims the oldest
queued row (`claim`), runs its command as a child process (`run_job`) and records the result. Only commands in web/jobs.JOBS, and the stored studies
in web/studies.KINDS, can be queued; the runner checks the name again before it starts anything (`argv_for`)."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from collections import deque

from . import jobrun

log = logging.getLogger(__name__)

LOCK_KEY = 74_201_155  # pg_advisory_lock key: one job-runner at a time, so one job at a time
DONE = ("ok", "problems", "failed", "cancelled")
POLL_SECONDS = 5
SKIPPED = "Skipped, not needed: "  # the start of the log of a queued job that was not run because its data is already current (needed.py); the row ends "ok"


def argv_for(name: str, params: dict | None = None) -> list[str]:
    """The `jineeei` arguments for a queued name. KeyError for anything that is not whitelisted."""
    from .web import studies
    from .web.jobs import JOBS

    if name.startswith("study:"):
        kind = name.split(":", 1)[1]
        p = params or {}
        norm = studies.normalise(kind, p.get("market", ""), p.get("params"))  # raises UnknownStudy (a KeyError)
        return ["study-run", "--kind", kind, "--market", p["market"], "--params", json.dumps(norm, sort_keys=True)]
    if name.startswith("fill:"):
        from . import completeness

        try:
            return completeness.fill_argv(name.split(":", 1)[1], params)
        except ValueError as e:  # the contract is KeyError for anything that may not run
            raise KeyError(f"{name}: {e}") from e
    if name not in JOBS:
        raise KeyError(name)
    return list(JOBS[name]["argv"])


def label_of(name: str, params: dict | None = None) -> str:
    from .web import studies
    from .web.jobs import JOBS

    if name.startswith("fill:"):
        from . import completeness

        return completeness.fill_label(name.split(":", 1)[1], params)
    if name.startswith("study:"):
        kind = name.split(":", 1)[1]
        return f"{studies.KINDS[kind]['label']} {(params or {}).get('market', '')}".strip()
    return JOBS[name]["label"]


# ------------------------------------------------------------------ the web side: only inserts and reads
def enqueue(conn, name: str, params: dict | None = None, queue_id: str | None = None, seq: int = 0, trigger: str = "manual") -> dict:
    """Queue one job. An identical job that is already queued or running is returned instead of a second copy (the dashboard's old behaviour)."""
    argv_for(name, params)  # validates
    row = conn.execute("SELECT id FROM job_queue WHERE name = %s AND status IN ('queued', 'running') AND params IS NOT DISTINCT FROM %s::jsonb AND queue_id IS NULL ORDER BY id LIMIT 1",
                       (name, None if params is None else json.dumps(params, sort_keys=True))).fetchone()  # fmt: skip
    if row is not None and queue_id is None:
        conn.commit()
        return get(conn, row[0])
    rid = conn.execute("INSERT INTO job_queue (name, params, queue_id, seq, trigger) VALUES (%s, %s::jsonb, %s, %s, %s) RETURNING id",
                       (name, None if params is None else json.dumps(params, sort_keys=True), queue_id, seq, trigger)).fetchone()[0]  # fmt: skip
    conn.commit()
    return get(conn, rid)


def enqueue_chain(conn, names: list[str], trigger: str = "manual") -> dict:
    """Queue jobs that must run in this order; if one fails the rest are cancelled. Returns the chain summary (see `chains`)."""
    if not names:
        raise KeyError("no jobs")
    for n in names:
        argv_for(n)
    qid = uuid.uuid4().hex[:8]
    for i, n in enumerate(names):
        conn.execute("INSERT INTO job_queue (name, queue_id, seq, trigger) VALUES (%s, %s, %s, %s)", (n, qid, i, trigger))
    conn.commit()
    return next(c for c in chains(conn) if c["id"] == qid)


def _row(r) -> dict:
    (rid, name, params, qid, seq, status, trig, req, st, fin, code, tail) = r
    iso = lambda x: x.isoformat(timespec="seconds") if x else None
    try:
        label = label_of(name, params)
    except KeyError:
        label = name
    return {"id": str(rid), "name": name, "label": label, "queue_id": qid, "seq": seq, "status": status,
            "trigger": trig, "requested": iso(req), "started": iso(st), "finished": iso(fin), "exit_code": code,
            "skipped": status == "ok" and (tail or "").startswith(SKIPPED),
            "summary": _summary(status, tail, code), "log": (tail or "").splitlines()[-400:]}  # fmt: skip


def _summary(status: str, tail: str | None, code: int | None) -> str | None:
    if status != "failed":
        return None
    lines = [x.strip() for x in (tail or "").splitlines() if x.strip()]
    for x in reversed(lines):
        if not x.startswith(("File ", "^", "~")) and ("Error" in x or "Exception" in x or " ERROR " in x or "failed" in x.lower()):
            return x[-400:]
    if code is not None and code < 0:
        return f"stopped by signal {-code} (out of memory or shutdown?)"
    return lines[-1][-400:] if lines else f"exit code {code}, no output"


_COLS = "id, name, params, queue_id, seq, status, trigger, requested_at, started_at, finished_at, exit_code, log_tail"


def get(conn, rid: int) -> dict:
    return _row(conn.execute(f"SELECT {_COLS} FROM job_queue WHERE id = %s", (rid,)).fetchone())


def listing(conn, limit: int = 30) -> list[dict]:
    """The newest jobs first (what /api/jobs shows)."""
    return [_row(r) for r in conn.execute(f"SELECT {_COLS} FROM job_queue ORDER BY id DESC LIMIT %s", (limit,)).fetchall()]


def chains(conn, limit: int = 10) -> list[dict]:
    """Chains in the shape the schedule-health page already reads: {id, jobs, done:[{job,status,id}], current, current_started, state, stopped_at, started}."""
    ids = [r[0] for r in conn.execute("SELECT queue_id FROM job_queue WHERE queue_id IS NOT NULL GROUP BY queue_id ORDER BY max(id) DESC LIMIT %s", (limit,))]
    out = []
    for qid in ids:
        rows = conn.execute(f"SELECT {_COLS} FROM job_queue WHERE queue_id = %s ORDER BY seq, id", (qid,)).fetchall()
        done, cur, cur_start, state, stopped = [], None, None, "done", None
        for r in rows:
            (rid, name, _p, _q, _s, status, _t, _rq, st, _f, _c, _l) = r
            if status in ("ok", "problems", "failed"):
                done.append({"job": name, "status": status, "id": str(rid), "skipped": status == "ok" and (_l or "").startswith(SKIPPED)})
                if status == "failed" and stopped is None:
                    state, stopped = "stopped", name
            elif status == "running":
                cur, cur_start = name, st.astimezone(dt.UTC).isoformat(timespec="seconds") if st else None
        if state == "done" and any(r[5] in ("queued", "running") for r in rows):
            state = "running"
        out.append({"id": qid, "jobs": [r[1] for r in rows], "done": done, "current": cur, "current_started": cur_start, "state": state, "stopped_at": stopped,
                    "started": rows[0][7].isoformat(timespec="seconds"), "trigger": rows[0][6]})  # fmt: skip
    return out


def busy(conn) -> list[dict]:
    """Jobs that are queued or running right now."""
    return [_row(r) for r in conn.execute(f"SELECT {_COLS} FROM job_queue WHERE status IN ('queued', 'running') ORDER BY id").fetchall()]


def running(conn) -> list[dict]:
    """The jobs running right now with how many minutes each has run (what an update waits for before it restarts the runner)."""
    out = []
    for r in conn.execute("SELECT id, name, params, started_at FROM job_queue WHERE status = 'running' ORDER BY id").fetchall():
        try:
            label = label_of(r[1], r[2])
        except KeyError:
            label = r[1]
        mins = int((dt.datetime.now(dt.UTC) - r[3]).total_seconds() // 60) if r[3] else 0
        out.append({"id": r[0], "name": r[1], "label": label, "minutes": mins})
    return out


# ------------------------------------------------------------------ the runner side
def recover(conn) -> int:
    """At runner start: a row still 'running' belongs to a runner that was stopped (an update restarting it, a crash, out of memory).
    The first time it is put back in the queue (it runs again from the start, first in line); if it had already had its retry it is marked failed
    and the rest of its chain is cancelled. Returns how many rows were touched."""
    note = "\nthe job runner stopped while this was running"
    again = conn.execute("UPDATE job_queue SET status = 'queued', started_at = NULL, retried = TRUE, log_tail = coalesce(log_tail, '') || %s || ' - queued again once' "
                         "WHERE status = 'running' AND NOT retried RETURNING id", (note,)).fetchall()  # fmt: skip
    rows = conn.execute("UPDATE job_queue SET status = 'failed', finished_at = now(), exit_code = -9, log_tail = coalesce(log_tail, '') || %s || ' (already retried once)' "
                        "WHERE status = 'running' RETURNING id, queue_id", (note,)).fetchall()  # fmt: skip
    for _rid, qid in rows:
        if qid:
            conn.execute("UPDATE job_queue SET status = 'cancelled', finished_at = now() WHERE queue_id = %s AND status = 'queued'", (qid,))
    conn.commit()
    if again:
        log.warning("put %s job(s) from a stopped runner back in the queue", len(again))
    return len(again) + len(rows)


def claim(conn) -> tuple[int, str, dict | None, str | None] | None:
    """The oldest queued row, now marked running (one at a time: the caller holds the runner lock). None when the queue is empty."""
    r = conn.execute("UPDATE job_queue SET status = 'running', started_at = now() WHERE id = (SELECT id FROM job_queue WHERE status = 'queued' "
                     "ORDER BY requested_at, seq, id LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING id, name, params, queue_id").fetchone()  # fmt: skip
    conn.commit()
    return None if r is None else (r[0], r[1], r[2], r[3])


def finish(conn, rid: int, qid: str | None, exit_code: int, tail: str) -> str:
    """Record how a job ended. A failure cancels the rest of its chain, except in the weekly and fortnightly chains, whose studies do not depend on each other."""
    status = {0: "ok", 2: "problems"}.get(exit_code, "failed")
    conn.execute("UPDATE job_queue SET status = %s, finished_at = now(), exit_code = %s, log_tail = %s WHERE id = %s", (status, exit_code, jobrun.redact(tail)[-6000:], rid))
    if status == "failed" and qid and conn.execute("SELECT trigger FROM job_queue WHERE id = %s", (rid,)).fetchone()[0] not in ("weekly", "fortnightly"):
        conn.execute("UPDATE job_queue SET status = 'cancelled', finished_at = now() WHERE queue_id = %s AND status = 'queued'", (qid,))
    conn.commit()
    return status


def chain_summary(conn, qid: str) -> str | None:
    """A Telegram line for a finished catch-up, weekly or fortnightly chain (None while jobs of it are still queued or running, or for other chains)."""
    rows = conn.execute("SELECT name, status, trigger, log_tail FROM job_queue WHERE queue_id = %s ORDER BY seq, id", (qid,)).fetchall()
    if not rows or rows[0][2] not in ("catchup", "weekly", "fortnightly") or any(r[1] in ("queued", "running") for r in rows):
        return None
    ok = [r[0] + (" (skipped, not needed)" if r[1] == "ok" and (r[3] or "").startswith(SKIPPED) else "") for r in rows if r[1] in ("ok", "problems")]
    bad = [f"{r[0]} ({r[1]})" for r in rows if r[1] not in ("ok", "problems")]
    what = {"catchup": "Catch-up", "weekly": "Weekly studies", "fortnightly": "Fortnightly studies"}[rows[0][2]]
    return f"{'✅' if not bad else '⚠️'} Jineeei {what.lower()} finished: {len(ok)} of {len(rows)} ok" + (f"; not done: {', '.join(bad)}" if bad else f" ({', '.join(ok)})")


def run_job(conn, rid: int, name: str, params: dict | None, qid: str | None, python: str = sys.executable, trigger: str = "manual") -> str:
    """Run one claimed row as a child process, keep its log tail in the row while it runs, record the result. Returns the status."""
    try:
        argv = argv_for(name, params)
    except KeyError as e:
        return finish(conn, rid, qid, 1, f"refused: {name!r} is not a job that may run ({e})")
    tail: deque[str] = deque(maxlen=200)
    try:
        proc = subprocess.Popen([python, "-m", "jineeei.cli", *argv], env={**os.environ, "JINEEEI_TRIGGER": "manual" if trigger == "manual" else "timer"}, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)  # fmt: skip
    except OSError as e:
        return finish(conn, rid, qid, 1, f"could not start: {type(e).__name__}: {e}")
    last = time.monotonic()
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line.rstrip("\n"))
        if time.monotonic() - last > 5:  # a long job: the page shows its last lines
            conn.execute("UPDATE job_queue SET log_tail = %s WHERE id = %s", (jobrun.redact("\n".join(tail))[-6000:], rid))
            conn.commit()
            last = time.monotonic()
    return finish(conn, rid, qid, proc.wait(), "\n".join(tail))


def skip_reason(conn, name: str, qid: str | None, trig: str) -> str | None:
    """Why a claimed job need not run (needed.py), or None to run it. Only the data jobs of a chain started by a person's Fix / What-to-run button or by the
    catch-up are checked; a single Run button is an order and always runs, and so do the studies and everything else."""
    if qid is None or trig not in ("manual", "catchup"):
        return None
    from . import needed

    r = needed.decide(conn, name)
    return None if r["needed"] else r["reason"]


def run_next(conn, python: str = sys.executable) -> str | None:
    """Claim and run one job; None when nothing was queued. A chained data job whose data is already current is marked done without running."""
    c = claim(conn)
    if c is None:
        return None
    rid, name, params, qid = c
    trig = conn.execute("SELECT trigger FROM job_queue WHERE id = %s", (rid,)).fetchone()[0]
    why = skip_reason(conn, name, qid, trig)
    status = finish(conn, rid, qid, 0, SKIPPED + why) if why else run_job(conn, rid, name, params, qid, python, trig)
    if qid:
        try:
            line = chain_summary(conn, qid)
            if line:
                from . import notify

                notify.send(line)
        except Exception:
            log.exception("could not send the chain summary")
    return status


def serve(connect, once: bool = False, poll: float = POLL_SECONDS, python: str = sys.executable) -> int:
    """The job-runner loop. Holds an advisory lock for its whole life, so a second runner exits at once and two jobs never run together."""
    conn = connect()
    if not conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,)).fetchone()[0]:
        log.warning("another job runner is already running; exiting")
        return 1
    conn.commit()
    n = recover(conn)
    if n:
        log.warning("%s job(s) were running when the previous runner stopped (queued again once, or failed if already retried)", n)
    while True:
        try:
            ran = run_next(conn, python)
        except Exception:
            log.exception("job runner: error; reconnecting")
            with contextlib.suppress(Exception):
                conn.close()
            time.sleep(poll)
            conn = connect()
            if not conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,)).fetchone()[0]:
                return 1
            conn.commit()
            continue
        if once and ran is None:
            return 0
        if ran is None:
            time.sleep(poll)
