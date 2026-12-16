"""The study chains the job runner runs on a schedule: the weekly one (Sundays) and the fortnightly one (Saturdays).

Both are lists of keys of web/jobs.JOBS, queued as a chain (trigger 'weekly' / 'fortnightly') and run one at a time by the job runner; a failing study does
not stop the next. The weekly chain always runs everything. The fortnightly chain runs every Saturday but only queues the studies that are due: the
last successful run (a finished row in job_queue, or the study's own stored run) is 13 or more days old, so each study runs at least once every 14 days.
"""

from __future__ import annotations

import datetime as dt

WEEKLY_JOBS = ["verdicts", "mover-model", "exit-study", "eve-rally", "results-study", "research-check", "world-study", "entry-timing", "predict-eval-IN", "predict-eval-US", "market-direction", "intraday-study"]
FORTNIGHTLY_JOBS = ["movers", "range-finder-study", "low-break", "pullback", "mybook-study", "mybook-radar-study", "pool-retest-IN", "pool-retest-US"]
CHAINS = {"weekly": WEEKLY_JOBS, "fortnightly": FORTNIGHTLY_JOBS}
LABELS = {"weekly": "Weekly studies", "fortnightly": "Fortnightly studies"}
DUE_DAYS = 13  # a Saturday run finds a study due when its last good run is at least this old (the Saturday before was 7 days ago, two Saturdays ago 14)

# the study's own stored run, where it keeps one: the newest time it was stored (per job). A job without an entry here is judged by job_queue alone.
STORED = {
    "range-finder-study": "SELECT max(created_at) FROM range_runs WHERE kind = 'study'",
    "low-break": "SELECT max(created_at) FROM low_break_runs",
    "pullback": "SELECT max(created_at) FROM pullback_runs",
    "mybook-study": "SELECT max(created_at) FROM mybook_runs WHERE kind = 'study'",
    "mybook-radar-study": "SELECT max(created_at) FROM mybook_runs WHERE kind = 'radar_study'",
    "pool-retest-IN": "SELECT max(created_at) FROM pool_runs WHERE market = 'IN' AND COALESCE(params->>'history_reused', 'false') <> 'true'",
    "pool-retest-US": "SELECT max(created_at) FROM pool_runs WHERE market = 'US' AND COALESCE(params->>'history_reused', 'false') <> 'true'",
    "world-study": "SELECT max(created_at) FROM world_runs",
}


def _scalar(conn, sql: str, *params):
    try:
        return conn.execute(sql, params).fetchone()[0]
    except Exception:  # noqa: BLE001  (a table missing on an old database is "never stored")
        conn.rollback()
        return None


def queue_last_ok(conn, job: str) -> dt.datetime | None:
    """When the newest finished (ok, or finished with findings) queued run of this job ended."""
    return _scalar(conn, "SELECT max(finished_at) FROM job_queue WHERE name = %s AND status IN ('ok', 'problems')", job)


def movers_report_time(job: str) -> dt.datetime | None:
    """The movers study keeps its result as report files (movers-IN.json, movers-US.json) rather than in a table: the older of the two is its age."""
    if job != "movers":
        return None
    from .web import jobs

    times = []
    for m in ("IN", "US"):
        p = jobs.REPORT_DIR / f"movers-{m}.json"
        if not p.exists():
            return None
        times.append(dt.datetime.fromtimestamp(p.stat().st_mtime, dt.UTC))
    return min(times)


def last_ok(conn, job: str) -> dt.datetime | None:
    """The newest successful run of a study job: a finished job_queue row, or the study's own stored run, whichever is later."""
    found = [queue_last_ok(conn, job), movers_report_time(job)]
    if job in STORED:
        found.append(_scalar(conn, STORED[job]))
    found = [t for t in found if t is not None]
    return max(found) if found else None


def due(conn, now: dt.datetime | None = None, jobs: list[str] | None = None, days: int = DUE_DAYS) -> list[dict]:
    """The fortnightly studies that are due, in chain order: [{job, last, age_days}] (last None = never run)."""
    now = now or dt.datetime.now(dt.UTC)
    out = []
    for job in jobs or FORTNIGHTLY_JOBS:
        last = last_ok(conn, job)
        age = None if last is None else (now - last).total_seconds() / 86400
        if last is None or age >= days:
            out.append({"job": job, "last": last.isoformat() if last else None, "age_days": age})
    return out
