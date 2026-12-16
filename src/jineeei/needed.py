"""Is this job needed at all? Asked before a queued data job starts, so the big ones (collect, process, US fundamentals) do not run again over data
that is already current.

The questions, in plain words (all answered from the database, nothing is run):
  collect-in / collect-us   The prices of the last closed session are in (with about the usual number of stocks), and a collect run that ended fine finished
                            after that close. Nothing new can be fetched until the next close.
  process-in / process-us   A process run that ended fine finished after the last close, it started after the last good collect finished (so it saw all of
                            that data), and its Marks and pool are dated for the last closed session.
  fundamentals-us           The last good fundamentals run is younger than `fundamentals_max_age_days` (the SEC data moves with quarterly filings).

It only ever says "not needed" when every one of those holds; anything unclear (a missing table, an unknown job, an error) means "run it". Used by the job
runner for queued chains (the "Fix everything" and "What to run" buttons and the catch-up); a single Run button on its own is an order and always runs."""

from __future__ import annotations

import contextlib
import datetime as dt
import logging
from zoneinfo import ZoneInfo

from . import calendars

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
CLOSE = {"IN": (dt.time(15, 30), IST), "US": (dt.time(16, 0), ZoneInfo("America/New_York"))}
NAME = {"IN": "India", "US": "US"}
# queued name -> (market, what)
GATED = {
    "collect-in": ("IN", "collect"),
    "process-in": ("IN", "process"),
    "collect-us": ("US", "collect"),
    "process-us": ("US", "process"),
    "fundamentals-us": ("US", "fundamentals"),
}
DEFAULTS = {
    "enabled": True,
    "min_price_coverage": 0.9,
    "fundamentals_max_age_days": 6,
    "running_hang_hours": 6,
}


def settings(cfg: dict | None = None) -> dict:
    if cfg is None:
        from . import schedule_health

        cfg = schedule_health.load_config()
    return {
        **DEFAULTS,
        **cfg.get("skip_check", {}),
        "running_hang_hours": cfg.get("general", {}).get(
            "running_hang_hours", DEFAULTS["running_hang_hours"]
        ),
    }


def _ist(t: dt.datetime) -> str:
    return t.astimezone(IST).strftime("%a %d %b %H:%M IST")


def last_close(conn, market: str, now: dt.datetime) -> tuple[dt.date, dt.datetime] | None:
    """(session date, its close as a UTC time) of the newest session whose close has passed."""
    for s in reversed(
        calendars.expected_sessions(
            conn, market, now.date() - dt.timedelta(days=10), now.date() + dt.timedelta(days=1)
        )
    ):
        t, tz = CLOSE[market]
        close = dt.datetime.combine(s, t, tzinfo=tz).astimezone(dt.UTC)
        if close <= now:
            return s, close
    return None


def _last_run(conn, job: str):
    """(status, started, finished) of the newest finished run of the job (not a step), or None."""
    return conn.execute(
        "SELECT status, started_at, finished_at FROM job_runs WHERE job = %s AND step IS NULL AND status <> 'running' ORDER BY started_at DESC LIMIT 1",
        (job,),
    ).fetchone()


def _last_ok(conn, job: str):
    return conn.execute(
        "SELECT started_at, finished_at FROM job_runs WHERE job = %s AND step IS NULL AND status = 'ok' AND finished_at IS NOT NULL ORDER BY finished_at DESC LIMIT 1",
        (job,),
    ).fetchone()


def _prices(conn, market: str, sess: dt.date, min_cov: float) -> tuple[bool, str]:
    rows = conn.execute("SELECT o.trade_date, count(*) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND o.trade_date >= %s "
                        "GROUP BY o.trade_date ORDER BY o.trade_date DESC", (market, sess - dt.timedelta(days=21))).fetchall()  # fmt: skip
    if not rows or rows[0][0] < sess:
        return False, f"prices for {sess:%a %d %b} are not stored yet" + (
            f" (newest is {rows[0][0]:%d %b})" if rows else ""
        )
    prev = sorted(n for d, n in rows if d < sess)[-5:]
    if prev:
        base = prev[len(prev) // 2]
        got = next(n for d, n in rows if d == sess)
        if base and got < min_cov * base:
            return (
                False,
                f"only {got} stocks have a price for {sess:%a %d %b} (about {base} on a normal day)",
            )
    return True, f"prices for {sess:%a %d %b} are stored"


def _running(conn, job: str, now: dt.datetime, hang_hours: float) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM job_runs WHERE job = %s AND step IS NULL AND status = 'running' AND started_at > %s LIMIT 1",
            (job, now - dt.timedelta(hours=hang_hours)),
        ).fetchone()
        is not None
    )


def check(conn, name: str, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """{"needed": bool, "reason": str}. `needed` is False only when the answer to every question for this job is a clear "already done"."""
    now = now or dt.datetime.now(dt.UTC)
    s = settings(cfg)
    if not s["enabled"] or name not in GATED:
        return {"needed": True, "reason": "not checked"}
    market, what = GATED[name]
    if what == "fundamentals":
        ok = _last_ok(conn, "fundamentals")
        days = s["fundamentals_max_age_days"]
        if ok is None or now - ok[1] > dt.timedelta(days=days):
            return {"needed": True, "reason": f"no good fundamentals run in the last {days} days"}
        return {
            "needed": False,
            "reason": f"US fundamentals were refreshed {_ist(ok[1])} (they only change with new filings; re-checked after {days} days)",
        }
    mm = market.lower()
    lc = last_close(conn, market, now)
    if lc is None:
        return {"needed": True, "reason": "no market session found"}
    sess, close = lc
    where = f"{NAME[market]} close {sess:%a %d %b} ({_ist(close)})"
    if _running(conn, f"{mm}-{what}", now, s["running_hang_hours"]):
        return {"needed": False, "reason": f"{mm}-{what} is already running"}
    last = _last_run(conn, f"{mm}-{what}")
    if last is None or last[0] != "ok" or last[2] is None or last[2] <= close:
        why = (
            "never ran"
            if last is None
            else f"its last run {'ended ' + last[0] if last[0] != 'ok' else 'ended before'} the {where}"
        )
        return {"needed": True, "reason": f"{mm}-{what} {why}" if last is None else why}
    if what == "collect":
        okp, pr = _prices(conn, market, sess, s["min_price_coverage"])
        if not okp:
            return {"needed": True, "reason": pr}
        return {
            "needed": False,
            "reason": f"{NAME[market]} data was collected {_ist(last[2])}, after the {where}; {pr}",
        }
    # process: it must have seen all the collected data, and its outputs must be dated for the last close
    coll = _last_ok(conn, f"{mm}-collect")
    if coll is not None and coll[1] > last[1]:
        return {
            "needed": True,
            "reason": f"new data was collected {_ist(coll[1])}, after the last processing started",
        }
    for table, label in (("marks_daily", "Marks"), ("pool_runs", "the pool")):
        d = conn.execute(f"SELECT max(as_of) FROM {table} WHERE market = %s", (market,)).fetchone()[
            0
        ]
        if d is None or d < sess:
            return {
                "needed": True,
                "reason": f"{label} are not dated {sess:%a %d %b} yet"
                + (f" (newest {d:%d %b})" if d else ""),
            }
    return {
        "needed": False,
        "reason": f"{NAME[market]} data was processed {_ist(last[2])}, after the {where}, on all the collected data; Marks and pool are up to date",
    }


def decide(conn, name: str, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """check(), but never raises: an error means "run it"."""
    try:
        r = check(conn, name, now, cfg)
        conn.commit()
        return r
    except Exception as e:  # when in doubt the job runs
        log.exception("could not tell whether %s is needed", name)
        with contextlib.suppress(Exception):
            conn.rollback()
        return {"needed": True, "reason": f"could not check ({type(e).__name__})"}


def nothing_needed(
    conn, names: list[str], now: dt.datetime | None = None, cfg: dict | None = None
) -> str | None:
    """When every job of a chain is already done, the reasons joined; None when any of them has work to do."""
    reasons = []
    for n in names:
        r = decide(conn, n, now, cfg)
        if r["needed"]:
            return None
        reasons.append(f"{n}: {r['reason']}")
    return "; ".join(reasons) if reasons else None
