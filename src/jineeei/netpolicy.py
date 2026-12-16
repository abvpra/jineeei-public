"""One retry policy for every collector's network calls.

A DNS or connection failure ("Temporary failure in name resolution", "Connection refused") says the machine is cut off, not that the site said
no. The collectors used to give up after a few seconds; this waits, with backoff, for the network to come back: DEFAULT is 5 tries over about
9 minutes (30 s, 75 s, 150 s, 300 s between them). Rules:

  * only DNS and connection errors are retried here; a read timeout (the site answered slowly), an HTTP status or a bad body is the caller's
    business, as before;
  * when a host has used up the policy it is "down" for `down_for` seconds: calls to it fail at once (no waiting item after item), then one
    probe call decides whether it is back. A DNS failure is global (the resolver is broken, not the host), so while one host is down for DNS
    other hosts get one try, not five;
  * a failure raises NetworkDown (a requests.ConnectionError, so every existing `except` still catches it) whose text says what happened;
  * what happened is written to `network_events` for the Data page (at most one row per host and kind every few minutes), and a "recovered"
    row when a host answers again after failing. Telegram bot tokens and API keys never reach a message or a log line.

`call(fn, url)` wraps one request; `get(session, url, ...)` is the same for a requests session. Tests replace SLEEP, CLOCK and RECORD.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import socket
import threading
import time
from urllib.parse import urlsplit

import requests

log = logging.getLogger(__name__)

SLEEP = time.sleep
CLOCK = time.monotonic

DNS_MARKERS = ("name resolution", "name or service not known", "nodename nor servname", "getaddrinfo failed", "no address associated",
               "temporary failure in name", "errno -3", "errno -2", "errno 11001")  # fmt: skip
CONNECT_MARKERS = ("connection refused", "network is unreachable", "no route to host", "failed to establish a new connection")
HELP = "check the machine's DNS (WSL: see docs/builds/jineeei-data-gaps-build-2026-12-06.md, \"If DNS keeps failing\")"


@dataclasses.dataclass(frozen=True)
class Policy:
    tries: int = 5
    delays: tuple[float, ...] = (30.0, 75.0, 150.0, 300.0)  # between tries (len == tries - 1); the total is about 9 minutes
    down_for: float = 600.0  # seconds a host that used the policy up stays "down" (calls fail at once)

    def delay(self, attempt: int) -> float:
        """Seconds to wait after failed attempt number `attempt` (1-based)."""
        return self.delays[min(attempt - 1, len(self.delays) - 1)] if self.delays else 0.0

    def total(self) -> float:
        return sum(self.delay(a) for a in range(1, self.tries))


DEFAULT = Policy()
QUICK = Policy(tries=3, delays=(2.0, 6.0), down_for=120.0)  # alerts and anything a person waits for
ONCE = Policy(tries=1, delays=())


class NetworkDown(requests.ConnectionError):
    """The host could not be reached at all (DNS or connection), after the policy's tries. `kind` is "dns" or "connect"."""

    def __init__(self, message: str, host: str = "", kind: str = "connect", tries: int = 0):
        super().__init__(message)
        self.host, self.kind, self.tries = host, kind, tries


# ------------------------------------------------------------------ text hygiene
_BOT = re.compile(r"(/bot)\d{5,}:[A-Za-z0-9_-]{20,}")
_KEYQ = re.compile(r"(?i)([?&](?:api[_-]?key|apikey|key|token|access_token|secret)=)[^&\s')\"]+")


def scrub(text: object) -> str:
    """Remove Telegram bot tokens and API keys from a message before it is logged, stored or shown."""
    s = str(text)
    s = _BOT.sub(r"\1***", s)
    return _KEYQ.sub(r"\1***", s)


class ScrubFilter(logging.Filter):
    """A logging filter that scrubs bot tokens and API keys from every record (installed on the root handlers by cli.main)."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        clean = scrub(msg)
        if clean != msg:
            record.msg, record.args = clean, ()
        if record.exc_info and not record.exc_text:
            record.exc_text = scrub(logging.Formatter().formatException(record.exc_info))
        elif record.exc_text:
            record.exc_text = scrub(record.exc_text)
        return True


def host_of(url: str) -> str:
    try:
        return urlsplit(url).hostname or url[:60]
    except ValueError:
        return url[:60]


def kind_of(exc: BaseException) -> str | None:
    """"dns" for a failed name lookup, "connect" for a refused / unreachable connection, None for anything else (not retried here: a read timeout,
    a connection the site dropped, which is how NSE's bot protection stalls an IP, or any HTTP answer)."""
    seen: set[int] = set()
    e: BaseException | None = exc
    text = ""
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, socket.gaierror):
            return "dns"
        text += " " + str(e).lower()
        e = e.__cause__ or e.__context__
    if any(m in text for m in DNS_MARKERS):
        return "dns"
    if isinstance(exc, requests.Timeout):
        return None
    if isinstance(exc, requests.ConnectionError) and any(m in text for m in CONNECT_MARKERS):
        return "connect"
    return None


def looks_like_network(text: str | None) -> bool:
    """True when a job's failure message reads like a network outage (used by the catch-up to retry sooner)."""
    t = (text or "").lower()
    return any(m in t for m in (*DNS_MARKERS, "networkdown", "network down", "connection refused", "max retries exceeded", "nsestalled", "no answer from"))


# ------------------------------------------------------------------ state of this process
_LOCK = threading.Lock()
_DOWN: dict[str, tuple[float, str]] = {}  # host -> (down until (CLOCK), kind)
_DNS_DOWN_UNTIL = 0.0
_FAILED_ONCE: dict[str, float] = {}  # host -> CLOCK of the first failure of the current streak (for the "recovered" row)
_LAST_RECORD: dict[tuple[str, str], float] = {}
RECORD_EVERY = 300.0


def reset() -> None:
    """Forget what this process learnt about hosts being down (tests)."""
    global _DNS_DOWN_UNTIL
    with _LOCK:
        _DOWN.clear()
        _FAILED_ONCE.clear()
        _LAST_RECORD.clear()
        _DNS_DOWN_UNTIL = 0.0


def record_event(host: str, kind: str, tries: int | None = None, message: str | None = None) -> None:
    """One row in network_events (never raises: the database may be unreachable too)."""
    try:
        from . import jobrun
        from .db import connect

        cur = jobrun.current()
        with connect() as c:
            c.execute("INSERT INTO network_events (host, kind, tries, message, job) VALUES (%s, %s, %s, %s, %s)",
                      (host[:200], kind, tries, scrub(message or "")[:500] or None, cur[1] if cur else None))  # fmt: skip
            c.commit()
    except Exception as e:  # noqa: BLE001
        log.debug("network event not stored: %s", e)


RECORD = record_event


def _note(host: str, kind: str, tries: int, message: str) -> None:
    now = CLOCK()
    with _LOCK:
        if now - _LAST_RECORD.get((host, kind), -1e9) < RECORD_EVERY:
            return
        _LAST_RECORD[(host, kind)] = now
    RECORD(host, kind, tries, message)


def _message(host: str, kind: str, tries: int, spent: float, last: BaseException | str) -> str:
    what = "DNS lookup failed" if kind == "dns" else "could not connect"
    mins = f"{spent / 60:.0f} min" if spent >= 90 else f"{spent:.0f} s"
    detail = scrub(last)
    detail = detail if len(detail) <= 160 else detail[:157] + "..."
    return f"network down: {what} for {host} ({detail}); {tries} {'try' if tries == 1 else 'tries'} over {mins}; {HELP if kind == 'dns' else 'the site or the network refused the connection'}"


def _fail_fast(host: str) -> NetworkDown | None:
    now = CLOCK()
    with _LOCK:
        d = _DOWN.get(host)
        if d and now < d[0]:
            return NetworkDown(f"network down: {host} did not answer a moment ago ({d[1]}); not retrying for {int(d[0] - now)} s", host, d[1], 0)
    return None


def call(fn, url: str, policy: Policy = DEFAULT, sleep=None):
    """`fn()` (one HTTP request: returns a response) with this policy. Raises NetworkDown after the tries; any other exception is passed on at once."""
    global _DNS_DOWN_UNTIL
    sleep = sleep or SLEEP
    host = host_of(url)
    quick = _fail_fast(host)
    if quick is not None:
        raise quick
    with _LOCK:
        dns_global = CLOCK() < _DNS_DOWN_UNTIL
    tries = 1 if dns_global else policy.tries  # the resolver is broken for every host: one try, not five
    spent, last = 0.0, ""
    kind = "connect"
    for attempt in range(1, tries + 1):
        try:
            r = fn()
        except requests.RequestException as e:
            k = kind_of(e)
            if k is None:
                raise
            kind, last = k, e
            if attempt == 1:
                with _LOCK:
                    _FAILED_ONCE.setdefault(host, CLOCK())
            log.warning("network: %s %s failed (%s), try %d of %d", host, kind, scrub(e)[:120], attempt, tries)
            if attempt < tries:
                wait = policy.delay(attempt)
                spent += wait
                sleep(wait)
                continue
            break
        else:
            with _LOCK:
                since = _FAILED_ONCE.pop(host, None)
                _DOWN.pop(host, None)
            if since is not None:
                RECORD(host, "recovered", attempt, f"answered again after {CLOCK() - since:.0f} s")
            return r
    now = CLOCK()
    with _LOCK:
        _DOWN[host] = (now + policy.down_for, kind)
        if kind == "dns":
            _DNS_DOWN_UNTIL = max(_DNS_DOWN_UNTIL, now + policy.down_for)
    msg = _message(host, kind, tries, spent, last)
    _note(host, kind, tries, msg)
    raise NetworkDown(msg, host, kind, tries) from (last if isinstance(last, BaseException) else None)


def get(session, url: str, *, policy: Policy = DEFAULT, sleep=None, **kw):
    """session.get(url, **kw) (or requests.get when `session` is None) under `policy`."""
    getter = session.get if session is not None else requests.get
    return call(lambda: getter(url, **kw), url, policy, sleep)


def post(session, url: str, *, policy: Policy = DEFAULT, sleep=None, **kw):
    poster = session.post if session is not None else requests.post
    return call(lambda: poster(url, **kw), url, policy, sleep)


# ------------------------------------------------------------------ the Data page's network line
def health(conn, now=None, days: int = 7) -> dict:
    """{"ok", "text", "last": {...}, "hosts": [...], "failures_7d"}: when the network last failed, by host (from network_events)."""
    import datetime as dt

    now = now or dt.datetime.now(dt.UTC)
    since = now - dt.timedelta(days=days)
    try:
        rows = conn.execute("SELECT at, host, kind, tries, message, job FROM network_events WHERE at >= %s ORDER BY at DESC", (since,)).fetchall()
    except Exception:  # noqa: BLE001 - an old database without the table
        conn.rollback()
        rows = []
    fails = [r for r in rows if r[2] in ("dns", "connect")]
    if not fails:
        return {"ok": True, "text": f"No network failures in the last {days} days", "last": None, "hosts": [], "failures": 0}
    by: dict[str, dict] = {}
    for at, host, kind, _t, _m, _j in fails:
        h = by.setdefault(host, {"host": host, "failures": 0, "last": at, "kind": kind})
        h["failures"] += 1
    hosts = sorted(by.values(), key=lambda h: h["last"], reverse=True)
    at, host, kind, _t, msg, job = fails[0]
    dns = [r for r in fails if r[2] == "dns"]
    last_dns = dns[0] if dns else None
    rec = next((r for r in rows if r[2] == "recovered" and r[0] > at), None)
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    when = lambda t: t.astimezone(ist).strftime("%d %b %H:%M IST")
    text = (f"Last {'DNS failure' if last_dns else 'connection failure'}: {when((last_dns or fails[0])[0])} ({(last_dns or fails[0])[1]}"
            + (f", +{len(hosts) - 1} more host{'s' if len(hosts) > 2 else ''}" if len(hosts) > 1 else "") + f") · {len(fails)} failure event{'s' if len(fails) != 1 else ''} in {days} days"
            + (" · answering again" if rec else " · no answer since"))  # fmt: skip
    return {"ok": bool(rec), "text": text, "last": {"at": at.isoformat(), "host": host, "kind": kind, "message": msg, "job": job},
            "hosts": [{"host": h["host"], "failures": h["failures"], "last": h["last"].isoformat(), "kind": h["kind"]} for h in hosts[:8]],
            "failures": len(fails)}  # fmt: skip
