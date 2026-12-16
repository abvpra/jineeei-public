"""Catch-up after downtime. At boot (10 minutes after, so the Persistent timers go first) and every hour, `jineeei catchup` asks schedule health whether a
collect or process run of a session is still owed (blocked, missed, machine off, failed) and, if so, queues the "fix everything" chain once for the job runner.
The chain is the data jobs only (collect, then process, per market, in order): the studies have their own weekly timer.

It never runs twice: one process decides at a time (advisory lock), nothing is queued while anything is queued or running, a collect or process job
that is running now is left alone, the same problem is tried at most twice and not again within six hours. A Telegram summary is sent when the chain is
queued and when its last job ends (jobqueue.py). A problem caused by a network outage (network_events during the run) is retried by every hourly
run, up to 8 times, instead of waiting six hours."""

from __future__ import annotations

import datetime as dt
import json
import logging

from . import jobqueue, needed, schedule_health

log = logging.getLogger(__name__)

LOCK_KEY = 74_201_156
JOBS = ("in-collect", "in-process", "us-collect", "us-process")
OWED = ("missed", "blocked", "machine_off", "failed", "partial", "killed")
OK = ("ok", "late")
RETRY_AFTER = dt.timedelta(hours=6)
MAX_ATTEMPTS = 2
# a run that failed because the network was down (netpolicy wrote a network_events row during it) is not a bug to wait six hours on: the next hourly
# catch-up tries again, up to NETWORK_MAX_ATTEMPTS times in two days, so a failed collect is re-run within the hour of the network coming back
NETWORK_RETRY_AFTER = dt.timedelta(minutes=45)
NETWORK_MAX_ATTEMPTS = 8


def owed(res: dict) -> list[dict]:
    """The problems of the four data jobs that are still owed: no later run of the same job went fine (a collect that started again by itself closes
    the old problem; running it for a day that is long past would add nothing)."""
    out = []
    for p in res["problems"]:
        if p["job"] not in JOBS or p["status"] not in OWED:
            continue
        runs = res["jobs"].get(p["job"], {}).get("runs", [])
        if any(c["status"] in OK and c["at"] > (p["at"] or "") for c in runs):
            continue
        out.append(p)
    return out


def chain_for(problems: list[dict], run_order: dict[str, list[str]]) -> list[str]:
    """Collect then process for a market whose collect (or whose processing, blocked by it) is owed; just processing when only that is owed."""
    jobs: list[str] = []
    for m, mm in (("IN", "in"), ("US", "us")):
        coll = any(p["job"] == f"{mm}-collect" or (p["job"] == f"{mm}-process" and p.get("blocked_by")) for p in problems)
        proc = any(p["job"] == f"{mm}-process" for p in problems)
        jobs += list(run_order[m]) if coll else [run_order[m][-1]] if proc else []
    return jobs


def network_caused(conn, p: dict) -> bool:
    """True when the network failed (DNS / connection, from network_events) while the problem's job ran or after its slot: the failure was the machine's."""
    if not p.get("at"):
        return False
    try:
        at = dt.datetime.fromisoformat(p["at"])
        row = conn.execute("SELECT 1 FROM network_events WHERE kind IN ('dns', 'connect') AND at >= %s AND (job IS NULL OR job = %s) LIMIT 1", (at, p["job"])).fetchone()
        conn.commit()
        return row is not None
    except Exception:  # noqa: BLE001 - an old database without the table
        conn.rollback()
        return False


def decide(conn, now: dt.datetime | None = None, cfg: dict | None = None, res: dict | None = None) -> dict:
    """What a catch-up would do now, without doing it: {"action": "queue" | "none", "reason": str, "jobs": [...], "problems": [keys]}."""
    now = now or dt.datetime.now(dt.UTC)
    cfg = cfg or schedule_health.load_config()
    res = res or schedule_health.evaluate(conn, now, cfg)
    todo = owed(res)
    if not todo:
        return {"action": "none", "reason": "nothing is owed", "jobs": [], "problems": []}
    if jobqueue.busy(conn):
        return {"action": "none", "reason": "the job runner has jobs queued or running", "jobs": [], "problems": [p["key"] for p in todo]}
    running = conn.execute("SELECT job FROM job_runs WHERE step IS NULL AND status = 'running' AND started_at > %s", (now - dt.timedelta(hours=cfg["general"]["running_hang_hours"]),)).fetchall()
    if any(r[0] in JOBS for r in running):
        return {"action": "none", "reason": f"{running[0][0]} is running now", "jobs": [], "problems": [p["key"] for p in todo]}
    tried = {}
    for pk, at in conn.execute("SELECT p, started_at FROM catchup_runs, jsonb_array_elements_text(problems) AS p WHERE started_at > %s", (now - dt.timedelta(days=2),)).fetchall():
        n, last = tried.get(pk, (0, None))
        tried[pk] = (n + 1, max(at, last) if last else at)
    def due(p: dict) -> bool:
        n, last = tried.get(p["key"], (0, None))
        net = network_caused(conn, p)
        return n < (NETWORK_MAX_ATTEMPTS if net else MAX_ATTEMPTS) and (last is None or now - last >= (NETWORK_RETRY_AFTER if net else RETRY_AFTER))

    fresh = [p for p in todo if due(p)]
    if not fresh:
        return {"action": "none", "reason": "these problems were already tried (twice, or within 6 hours; a network outage is retried every hour)", "jobs": [], "problems": [p["key"] for p in todo]}
    jobs = chain_for(fresh, cfg["run_order"])
    if not jobs:
        return {"action": "none", "reason": "no job fixes these", "jobs": [], "problems": [p["key"] for p in todo]}
    current = needed.nothing_needed(conn, jobs, now, cfg)
    if current:  # everything the chain would run is already done after the last close: do not start it (the runner would skip each job anyway)
        return {"action": "none", "reason": f"nothing needs running: {current}", "jobs": [], "problems": [p["key"] for p in todo]}
    return {"action": "queue", "reason": "; ".join(p["text"] for p in fresh[:3]), "jobs": jobs, "problems": [p["key"] for p in fresh]}


def run(conn, notify_send=None, now: dt.datetime | None = None, cfg: dict | None = None, res: dict | None = None) -> dict:
    """Decide and, when something is owed, queue the chain. Safe to call from two processes at once: the second finds the first's chain queued."""
    if not conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,)).fetchone()[0]:
        conn.commit()
        return {"action": "none", "reason": "another catch-up is deciding right now", "jobs": [], "problems": []}
    conn.commit()
    now = now or dt.datetime.now(dt.UTC)
    try:
        d = decide(conn, now, cfg, res)
        conn.commit()
        if d["action"] != "queue":
            return d
        ch = jobqueue.enqueue_chain(conn, d["jobs"], trigger="catchup")
        conn.execute("INSERT INTO catchup_runs (started_at, problems, jobs, queue_id) VALUES (%s, %s::jsonb, %s::jsonb, %s)", (now, json.dumps(d["problems"]), json.dumps(d["jobs"]), ch["id"]))
        conn.commit()
        d["queue_id"] = ch["id"]
        if notify_send:
            notify_send(f"🔁 Jineeei catch-up started: {' → '.join(d['jobs'])}. Why: {d['reason']}"[:900])
        return d
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
        conn.commit()
