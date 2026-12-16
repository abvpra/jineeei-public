"""One run log for every scheduled job and every step in it (table job_runs).

A job row is written by the job command (`in-process`, `us-collect`, `trades-watch-in`, a study ...) whether the systemd timer, the
"Run a job now" button or a person at the CLI started it; a step row by `run_step` / `_guarded` / `record_step` inside it. The log tail
is the last 30 lines the process printed or logged, with secrets redacted. Writing the log must never break a job: every database
error here is logged and swallowed.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import datetime as dt
import io
import logging
import os
import re
import socket
import sys

log = logging.getLogger(__name__)

TAIL_LINES = 30
KILLED = (-9, 137)

_JOB: contextvars.ContextVar[tuple[int, str] | None] = contextvars.ContextVar("jineeei_job", default=None)
_NOTE: contextvars.ContextVar[str | None] = contextvars.ContextVar("jineeei_step_note", default=None)
_PARTIAL: contextvars.ContextVar[str | None] = contextvars.ContextVar("jineeei_job_partial", default=None)
_TAIL: collections.deque = collections.deque(maxlen=TAIL_LINES)

# ------------------------------------------------------------------ redaction
_SECRET = re.compile(
    r"(?i)((?:api[_-]?key|secret|token|password|passwd|totp|authorization|bearer|access[_-]?token|bot\d*:?|chat_id)[\"'\s:=]+)"
    r"[^\s\"',;&)}\]]{4,}"
)
_LONG = re.compile(r"\b(?:\d{8,10}:[A-Za-z0-9_-]{30,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_.-]{10,}|[A-Za-z0-9_-]{32,})\b")
_URLKEY = re.compile(r"(?i)([?&](?:apikey|api_key|key|token|access_token|secret)=)[^&\s]+")
_BOT = re.compile(r"(api\.telegram\.org/bot)[^/\s]+")
_BOT2 = re.compile(r"(/bot)\d{5,}:[A-Za-z0-9_-]{20,}")  # the token inside a requests error text: ...url: /bot123:AAH.../sendMessage
_TOTP = re.compile(r"(?i)(totp[^\n]{0,20}?)\b\d{6}\b")
_DSN = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]+:)[^@\s/]+@")  # postgresql://user:password@host -> user:***@host


def redact(text: str) -> str:
    """Remove tokens, keys, passwords and one-time codes from a line before it is stored or shown."""
    if not text:
        return text
    text = _BOT.sub(r"\1***", text)
    text = _BOT2.sub(r"\1***", text)
    text = _DSN.sub(r"\1***@", text)
    text = _URLKEY.sub(r"\1***", text)
    text = _SECRET.sub(r"\1***", text)
    text = _TOTP.sub(r"\1***", text)
    return _LONG.sub("***", text)


def tail_text() -> str:
    return redact("\n".join(_TAIL))[-6000:]


class _Tee(io.TextIOBase):
    """Passes writes through and remembers the last lines for the log tail."""

    def __init__(self, inner):
        self.inner, self._buf = inner, ""

    def write(self, s):
        with contextlib.suppress(Exception):  # the log tail must never break a print
            self._buf += s
            *lines, self._buf = self._buf.split("\n")
            for line in lines:
                if line.strip():
                    _TAIL.append(line[:400])
        return self.inner.write(s)

    def flush(self):
        self.inner.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _TailHandler(logging.Handler):
    def emit(self, record):
        with contextlib.suppress(Exception):
            _TAIL.append(self.format(record)[:400])


def capture() -> None:
    """Keep the last lines printed or logged by this process (called once from main())."""
    if not isinstance(sys.stdout, _Tee):
        sys.stdout = _Tee(sys.stdout)
        sys.stderr = _Tee(sys.stderr)
    root = logging.getLogger()
    if not any(isinstance(h, _TailHandler) for h in root.handlers):
        h = _TailHandler()
        h.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        h.setLevel(logging.INFO)
        root.addHandler(h)


# ------------------------------------------------------------------ the log itself
def trigger() -> str:
    """timer (systemd sets INVOCATION_ID), manual (the dashboard button sets JINEEEI_TRIGGER) or cli."""
    t = os.environ.get("JINEEEI_TRIGGER")
    if t in ("timer", "manual", "cli"):
        return t
    return "timer" if os.environ.get("INVOCATION_ID") else "cli"


def enabled() -> bool:
    """JINEEEI_JOB_LOG=0 switches the run log off (the tests do, unless they test it)."""
    return os.environ.get("JINEEEI_JOB_LOG", "1") != "0"


def _db():
    from .db import connect

    return connect()


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def start(job: str, step: str | None = None, parent: int | None = None, at: dt.datetime | None = None) -> int | None:
    if not enabled():
        return None
    try:
        with _db() as c:
            row = c.execute(
                "INSERT INTO job_runs (job, step, parent_id, trigger, started_at, host) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (job, step, parent, trigger(), at or _now(), socket.gethostname()),
            ).fetchone()
            c.commit()
            return row[0]
    except Exception as e:  # noqa: BLE001
        log.warning("job log: could not write %s/%s start: %s", job, step, e)
        return None


def finish(run_id: int | None, status: str, exit_code: int | None = None, message: str | None = None, tail: bool = True) -> None:
    if run_id is None:
        return
    try:
        with _db() as c:
            c.execute(
                "UPDATE job_runs SET finished_at = %s, status = %s, exit_code = %s, message = %s, log_tail = %s WHERE id = %s",
                (_now(), status, exit_code, redact(message or "")[:2000] or None, tail_text() if tail and status != "ok" else None, run_id),
            )
            c.commit()
    except Exception as e:  # noqa: BLE001
        log.warning("job log: could not write run %s result: %s", run_id, e)


def current() -> tuple[int, str] | None:
    """(job row id, job name) of the job this process is running, or the one a parent process started."""
    cur = _JOB.get()
    if cur:
        return cur
    pid, name = os.environ.get("JINEEEI_PARENT_RUN"), os.environ.get("JINEEEI_PARENT_JOB")
    return (int(pid), name) if pid and pid.isdigit() and name else None


def failed(message: str) -> None:
    """A step that catches its own errors calls this so the step is logged as failed although it returns normally."""
    _NOTE.set(redact(message)[:1000])


def partial(message: str) -> None:
    """A job that stopped cleanly before it was done (its time budget, a stop request, a reader that stopped answering) calls this: the job ends
    "partial" with the reason instead of "ok", and the rest is picked up by the next run. It is never "killed"."""
    _PARTIAL.set(redact(message)[:500])


def canon(name: str) -> str:
    """Step name without the market: 'paper-in' -> 'paper', 'us-eod' -> 'eod', 'pool US' -> 'pool'."""
    n = name.strip().lower()
    n = re.sub(r"[\s-]+(in|us)$", "", n)
    return re.sub(r"^(in|us)-", "", n)


def record_step(name: str, status: str, exit_code: int | None = None, message: str | None = None, started: dt.datetime | None = None, market_in_name: bool = False) -> None:
    """Write a finished step row under the current job (nothing is written when no job is running). The market is dropped from the name ('pool-IN' ->
    'pool') unless `market_in_name`: the study chains have a step per market ('predict-eval-IN' and '-US' must stay two steps)."""
    cur = current()
    if not cur:
        return
    sid = start(cur[1], name if market_in_name else canon(name), cur[0], started)
    finish(sid, status, exit_code, message)


def run_step(name: str, fn, *args, **kw) -> int:
    """Run fn(*args) as a logged step. Returns its result (0 when it returns nothing); an exception is logged and re-raised."""
    started = _now()
    _NOTE.set(None)
    try:
        rc = fn(*args, **kw)
    except Exception as e:
        record_step(name, "failed", 1, f"{type(e).__name__}: {e}", started)
        raise
    rc = int(rc or 0) if not isinstance(rc, bool) else int(rc)
    note = _NOTE.get()
    if note:
        record_step(name, "failed", rc or 1, note, started)
    elif rc:
        record_step(name, "failed", rc, f"returned {rc}", started)
    else:
        record_step(name, "ok", 0, None, started)
    return rc


@contextlib.contextmanager
def job(name: str):
    """A job row for the command inside the block. Yields a handle; set `h.rc` to the job's result (anything but 0 fails it)."""
    h = type("JobHandle", (), {"rc": 0, "id": None, "status": None, "message": None})()  # message: a note for an ok run ("nothing due")
    parent = current()
    h.id = start(name, None, parent[0] if parent else None)
    token = _JOB.set((h.id, name) if h.id else None)
    _PARTIAL.set(None)
    old = {k: os.environ.get(k) for k in ("JINEEEI_PARENT_RUN", "JINEEEI_PARENT_JOB")}
    if h.id:
        os.environ["JINEEEI_PARENT_RUN"], os.environ["JINEEEI_PARENT_JOB"] = str(h.id), name
    try:
        yield h
    except BaseException as e:
        finish(h.id, "failed", 1, f"{type(e).__name__}: {e}")
        raise
    else:
        st = _job_status(h.id, int(h.rc or 0))
        why = _PARTIAL.get()
        if st == "ok" and why:
            st, h.message = "partial", why
        finish(h.id, st, int(h.rc or 0), h.message if st in ("ok", "partial") and (h.message or st == "ok") else _first_failure(h.id))
    finally:
        _JOB.reset(token)
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _steps(run_id: int | None) -> list[tuple[str, str, str | None]]:
    if run_id is None or not enabled():
        return []
    try:
        with _db() as c:
            return c.execute(
                "SELECT step, status, message FROM job_runs WHERE parent_id = %s AND step IS NOT NULL ORDER BY id", (run_id,)
            ).fetchall()
    except Exception:  # noqa: BLE001
        return []


def _job_status(run_id: int | None, rc: int) -> str:
    steps = _steps(run_id)
    bad = [s for s in steps if s[1] in ("failed", "killed")]
    if any(s[1] == "killed" for s in bad) and rc:
        return "partial" if any(s[1] == "ok" for s in steps) else "killed"
    if not rc and not bad:
        return "ok"
    if bad and any(s[1] == "ok" for s in steps):
        return "partial"
    return "failed" if rc or bad else "ok"


def _first_failure(run_id: int | None) -> str | None:
    for step, status, msg in _steps(run_id):
        if status in ("failed", "killed"):
            return f"{step}: {msg or status}"[:500]
    return None


def heartbeat() -> None:
    if not enabled():
        return
    try:
        with _db() as c:
            c.execute("INSERT INTO heartbeats (at, host) VALUES (now(), %s) ON CONFLICT DO NOTHING", (socket.gethostname(),))
            c.execute("DELETE FROM heartbeats WHERE at < now() - interval '60 days'")
            c.execute("DELETE FROM job_runs WHERE started_at < now() - interval '120 days'")
            c.commit()
    except Exception as e:  # noqa: BLE001
        log.warning("heartbeat not written: %s", e)
