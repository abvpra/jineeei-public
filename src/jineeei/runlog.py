"""Records every collector run in ingest_runs (feeds Grafana and the gap checker)."""

from __future__ import annotations

import datetime as dt
import logging
import time
from contextlib import contextmanager

import psycopg

log = logging.getLogger(__name__)


class NotPublished(Exception):
    """Source has no file for this date yet (holiday, or published later in the day)."""


class Run:
    def __init__(self, target_date: dt.date | None = None):
        self.target_date = target_date
        self.range_from: dt.date | None = None  # first date covered, for multi-day runs
        self.rows = 0
        self.status = "ok"
        self.message: str | None = None
        self.active: float | None = None  # seconds the process actually ran


@contextmanager
def track(conn: psycopg.Connection, collector: str, target_date: dt.date | None = None):
    """Context manager: commits data + an ingest_runs row; rolls back data on error."""
    run_id = conn.execute(
        "INSERT INTO ingest_runs (collector, target_date) VALUES (%s, %s) RETURNING id",
        (collector, target_date),
    ).fetchone()[0]
    conn.commit()
    run = Run(target_date)
    t0 = time.monotonic()  # the machine may sleep mid-run: wall-clock finish - start then includes the sleep, this does not
    try:
        yield run
        conn.commit()
    except NotPublished as e:
        conn.rollback()
        run.status, run.message = "not_published", str(e)
    except Exception as e:
        conn.rollback()
        run.status, run.message = "error", f"{type(e).__name__}: {e}"[:2000]
        run.active = time.monotonic() - t0
        _finish(conn, run_id, run)
        log.exception("%s %s failed", collector, target_date)
        raise
    if run.status == "ok" and run.rows == 0:
        run.status = "empty"
    run.active = time.monotonic() - t0
    _finish(conn, run_id, run)
    log.info("%s %s -> %s (%d rows)", collector, run.target_date, run.status, run.rows)


def _finish(conn: psycopg.Connection, run_id: int, run: Run) -> None:
    conn.execute(
        "UPDATE ingest_runs SET finished_at = now(), status = %s, rows = %s, message = %s, "
        "target_date = %s, range_from = %s, active_seconds = %s WHERE id = %s",
        (run.status, run.rows, run.message, run.target_date, run.range_from, run.active, run_id),
    )
    conn.commit()
