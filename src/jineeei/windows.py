"""One run per collector step per window.

The timers (and the automatic catch-up) may start a collect job several times a day; a step that already finished for its window is skipped instead of
repeating 10-15 minutes of the same requests (news, corporate actions, the Nifty 100 list and the US events ran 4-5 times in a day). A window is the
market's calendar day (news: morning and afternoon). A button press (trigger "manual") or `JINEEEI_FORCE=1` always runs. A step that failed, or is
still marked running from a process that died, may run again; two processes never run the same step and window together (advisory lock)."""

from __future__ import annotations

import contextlib
import datetime as dt
import logging
import os
from zoneinfo import ZoneInfo

from . import jobrun

log = logging.getLogger(__name__)

TZ = {"IN": ZoneInfo("Asia/Kolkata"), "US": ZoneInfo("America/New_York")}
STALE_RUNNING = dt.timedelta(hours=3)  # a 'running' row older than this belongs to a process that died


def window_key(market: str, half_day: bool = False, now: dt.datetime | None = None) -> str:
    """'IN 2026-11-24' in the market's own calendar; with half_day 'IN 2026-11-24-am' or '-pm' (IN: split at 15:00, US: at 12:00 local)."""
    t = (now or dt.datetime.now(dt.UTC)).astimezone(TZ[market])
    key = f"{market} {t.date().isoformat()}"
    if half_day:
        key += "-am" if t.hour < (15 if market == "IN" else 12) else "-pm"
    return key


def forced() -> bool:
    return jobrun.trigger() in ("manual", "cli") or os.environ.get("JINEEEI_FORCE") == "1"


def _lock_id(step: str, key: str) -> int:
    import zlib

    return zlib.crc32(f"jineeei-window:{step}:{key}".encode()) & 0x7FFFFFFF


class Skipped(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _setup(connect, step: str, key: str, force: bool):
    """Open the window: returns (conn, got_lock). Raises Skipped when the step already ran or is running. Any other problem here (the table is missing on
    an old database, the database is down) raises too and the caller runs the step without a window: bookkeeping never stops a collect."""
    conn = connect()
    got_lock = False
    try:
        if not force:
            row = conn.execute("SELECT status, finished_at, started_at FROM collector_windows WHERE step = %s AND window_key = %s", (step, key)).fetchone()
            if row and row[0] == "ok":
                raise Skipped(f"already done for {key} (finished {row[1].astimezone(dt.UTC):%H:%M} UTC)")
            if row and row[0] == "running" and dt.datetime.now(dt.UTC) - row[2] < STALE_RUNNING:
                raise Skipped(f"already running for {key} (started {row[2].astimezone(dt.UTC):%H:%M} UTC)")
        got_lock = bool(conn.execute("SELECT pg_try_advisory_lock(%s)", (_lock_id(step, key),)).fetchone()[0])
        if not got_lock:
            if not force:
                raise Skipped(f"already running for {key}")
            log.warning("window %s %s: another process holds it; running anyway (forced)", step, key)
        conn.execute(
            "INSERT INTO collector_windows (step, window_key, status, started_at, finished_at) VALUES (%s, %s, 'running', now(), NULL) "
            "ON CONFLICT (step, window_key) DO UPDATE SET status = 'running', started_at = now(), finished_at = NULL", (step, key))
        conn.commit()
    except BaseException:
        _release(conn, step, key, got_lock)
        raise
    return conn, got_lock


def _release(conn, step: str, key: str, got_lock: bool) -> None:
    if got_lock:
        with contextlib.suppress(Exception):
            conn.execute("SELECT pg_advisory_unlock(%s)", (_lock_id(step, key),))
    with contextlib.suppress(Exception):
        conn.close()


@contextlib.contextmanager
def once(connect, step: str, key: str, force: bool | None = None):
    """Raises Skipped(reason) when the step already ran (or is running) for this window; otherwise holds the window while the block runs and records
    how it ended. `connect` opens a database connection (its own, so the step's connection and transactions are untouched)."""
    force = forced() if force is None else force
    try:
        conn, got_lock = _setup(connect, step, key, force)
    except Skipped:
        raise
    except Exception as e:  # noqa: BLE001
        log.warning("window %s %s not tracked (%s: %s); running the step anyway", step, key, type(e).__name__, e)
        yield
        return
    try:
        try:
            yield
        except BaseException:
            _close(conn, step, key, "failed")
            raise
        _close(conn, step, key, "ok")
    finally:
        _release(conn, step, key, got_lock)


def _close(conn, step: str, key: str, status: str) -> None:
    try:
        conn.execute("UPDATE collector_windows SET status = %s, finished_at = now() WHERE step = %s AND window_key = %s", (status, step, key))
        conn.commit()
    except Exception as e:  # noqa: BLE001
        log.warning("window %s %s: could not record %s (%s)", step, key, status, e)


class _Incomplete(Exception):
    def __init__(self, rc: int):
        super().__init__(f"returned {rc}")
        self.rc = rc


def run_once(connect, step: str, key: str, fn, force: bool | None = None) -> tuple[bool, int]:
    """Runs fn() (returns a result code) unless the step already ran for the window. Returns (ran, rc). A non-zero rc or an exception leaves the window open, so the next run retries."""
    try:
        with once(connect, step, key, force):
            rc = int(fn() or 0)
            if rc:
                raise _Incomplete(rc)
    except Skipped:
        return False, 0
    except _Incomplete as e:
        return True, e.rc
    return True, 0
