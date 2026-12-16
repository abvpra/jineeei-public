"""Schedule health: what should have run (the installed systemd timers + the market calendars), what did run (job_runs),
whether the machine was on (heartbeats), and whether the data it produces is fresh. Thresholds are in config/schedule_health.toml.

Statuses of one expected run:
  ok, late (started after its grace, or a catch-up run), recovered (a later good run of the same job made a past failure good: it stays in
  the grid, shaded, and is not a problem), missed (nothing started, machine on), machine_off (no heartbeat around it),
  failed, partial (some steps failed), killed (never finished: stopped by a timeout, a restart or the system), blocked (an upstream step or job failed first), running, pending
  (not due yet), not_expected (market holiday, or before the timer's first run)
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import tomllib
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from . import calendars
from .config import CONFIG_DIR, REPO_ROOT

log = logging.getLogger(__name__)

UNITS = REPO_ROOT / "deploy" / "systemd"
IST = ZoneInfo("Asia/Kolkata")
DOW = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
PROBLEM = ("failed", "partial", "killed", "missed", "blocked", "machine_off")
BAD = ("failed", "killed", "missed")
STATUS_RANK = {"failed": 9, "killed": 8, "blocked": 7, "missed": 6, "partial": 5, "machine_off": 4, "late": 3, "running": 2, "pending": 1, "recovered": 0.5, "ok": 0, "not_expected": -1}
RECOVERABLE = ("failed", "partial", "killed", "missed", "blocked", "machine_off")  # a later good run closes these (they stay in the grid, shaded)
# the button (web/jobs.py JOBS key) that runs a job again; jobs without one are explained in words
FIX_JOB = {"in-collect": "collect-in", "in-process": "process-in", "us-collect": "collect-us", "us-process": "process-us",
           "fundamentals": "fundamentals-us", "reference": "reference", "trickle": "fundamentals", "world": "world", "world-study": "world-study"}  # fmt: skip
FIX_TEXT = {"backup": "sudo systemctl start jineeei-backup", "weekly": "sudo systemctl start jineeei-weekly", "groww-snapshot": "jineeei groww-snapshot", "groww-feed": "jineeei groww-feed",
            "groww-bars": "jineeei groww-bars", "trades-morning-in": "jineeei trades-morning --market IN",
            "trades-morning-us": "jineeei trades-morning --market US", "news-extract-in": "jineeei news-extract --market IN --morning --collect",
            "news-morning-in": "jineeei news-morning --market IN", "catalyst-intraday-freeze-in": "jineeei catalyst-intraday-freeze --market IN",
            "catalyst-intraday-score-in": "jineeei catalyst-intraday-score --market IN"}  # fmt: skip


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "schedule_health.toml", "rb") as f:
        return tomllib.load(f)


# ------------------------------------------------------------------ OnCalendar
def _expand(field: str, lo: int, hi: int) -> list[int]:
    out: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        step = 1
        if "/" in part:
            part, s = part.split("/")
            step = int(s)
        if part in ("*", ""):
            a, b = lo, hi
        elif ".." in part:
            a, b = (int(x) for x in part.split(".."))
        else:
            a = int(part)
            b = hi if step != 1 or "/" in field else a
        out |= set(range(a, b + 1, step))
    return sorted(out)


class Spec:
    def __init__(self, text: str):
        toks = text.split()
        self.tz = ZoneInfo("UTC")
        if toks and ("/" in toks[-1] or toks[-1] == "UTC") and not re.match(r"^[\d*,.:/]+$", toks[-1]):
            self.tz = ZoneInfo(toks.pop())
        self.dows = set(range(7))
        if toks and re.match(r"^[A-Za-z]{3}", toks[0]):
            self.dows = set()
            for part in toks.pop(0).split(","):
                a, _, b = part.lower().partition("..")
                lo, hi = DOW[a[:3]], DOW[(b or a)[:3]]
                self.dows |= set(range(lo, hi + 1))
        if toks and re.match(r"^[\d*]+-[\d*]+-[\d*]+$", toks[0]):
            toks.pop(0)  # only "*-*-*" is used
        t = (toks[0] if toks else "00:00:00").split(":")
        t += ["0"] * (3 - len(t))
        self.hours, self.minutes, self.seconds = _expand(t[0], 0, 23), _expand(t[1], 0, 59), _expand(t[2], 0, 59)

    def on(self, day: dt.date) -> list[dt.datetime]:
        """The aware times on this local date."""
        if day.weekday() not in self.dows:
            return []
        out = []
        for h in self.hours:
            for m in self.minutes:
                for s in self.seconds:
                    out.append(dt.datetime(day.year, day.month, day.day, h, m, s, tzinfo=self.tz))
        return out


SYSTEMD_WANTS = Path("/etc/systemd/system/timers.target.wants")


def enabled_timers(wants: Path | None = None) -> set[str] | None:
    """The jobs whose timer is switched on in systemd here (the links in timers.target.wants), or None when that cannot be told (not a systemd machine, a
    test): then every timer file counts. A timer that is in the repo but was never enabled (the AI manager's, until its doctor passes; update.sh does not
    enable those) is not a missed run."""
    d = wants or SYSTEMD_WANTS
    try:
        if not d.is_dir():
            return None
        on = {f.name.removeprefix("jineeei-").removesuffix(".timer") for f in d.glob("jineeei-*.timer")}
        return on or None  # none of ours switched on at all: this is not the machine that runs them (a development box), so do not hide them all
    except OSError:
        return None


@lru_cache(maxsize=4)
def _parse_timers(units: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(units.glob("jineeei-*.timer")):
        job = f.stem.removeprefix("jineeei-")
        text = f.read_text()
        specs = [Spec(s) for s in re.findall(r"^OnCalendar=(.+)$", text, re.MULTILINE)]
        out[job] = {"specs": specs, "interval": not specs and bool(re.search(r"OnUnit\w*Sec=", text)),
                    "persistent": re.search(r"^Persistent=true", text, re.MULTILINE) is not None}  # fmt: skip
    return out


def enabled_since(wants: Path | None = None) -> dict[str, dt.datetime]:
    """When each timer was switched on here (the time of its link in timers.target.wants), for the timers that are enabled."""
    d = wants or SYSTEMD_WANTS
    out: dict[str, dt.datetime] = {}
    try:
        for f in d.glob("jineeei-*.timer"):
            out[f.name.removeprefix("jineeei-").removesuffix(".timer")] = dt.datetime.fromtimestamp(f.lstat().st_mtime, dt.UTC)
    except OSError:
        pass
    return out


def timers(units: Path | None = None, wants: Path | None = None) -> dict[str, dict]:
    """{job: {"specs": [Spec], "interval": bool}} from the installed timer files. With the repo's own unit files (the default) only the timers that are
    enabled on this machine (looked up every time: enabling one needs no restart); an explicit `units` folder (a test) lists every file in it."""
    out = _parse_timers(units or UNITS)
    on = enabled_timers(wants) if units is None else None
    if on is None:
        return out
    since = enabled_since(wants)
    return {job: {**t, "since": since.get(job)} for job, t in out.items() if job in on}


def _utc(d: dt.datetime) -> dt.datetime:
    return d.astimezone(dt.UTC)


def expected_runs(conn, start: dt.datetime, end: dt.datetime, cfg: dict | None = None, units: Path | None = None) -> list[dict]:
    """Every timer firing in [start, end] as {job, at (UTC), expected, market, session}. `expected` is False on a market holiday."""
    cfg = cfg or load_config()
    jc = cfg.get("jobs", {})
    sessions: dict[str, set[dt.date]] = {}
    for m in ("IN", "US"):
        sessions[m] = set(calendars.expected_sessions(conn, m, start.date() - dt.timedelta(days=3), end.date() + dt.timedelta(days=2)))
    out = []
    ever_ran = {r[0] for r in conn.execute("SELECT DISTINCT job FROM job_runs WHERE step IS NULL AND trigger = 'timer'").fetchall()}
    for job, t in timers(units).items():
        if job in cfg["general"].get("untracked_timers", []):
            continue
        since = t.get("since") if job not in ever_ran else None  # a timer that has never fired cannot have missed a slot from before it was switched on
        c = jc.get(job, {})
        market = c.get("market", "")
        sess_tz = ZoneInfo(c["session_tz"]) if c.get("session_tz") else None
        for spec in t["specs"]:
            tz = spec.tz
            d0, d1 = start.astimezone(tz).date() - dt.timedelta(days=1), end.astimezone(tz).date() + dt.timedelta(days=1)
            day = d0
            while day <= d1:
                for at in spec.on(day):
                    u = _utc(at)
                    if not (start <= u <= end) or (since and u < since):
                        continue
                    sdate = at.astimezone(sess_tz or tz).date()
                    ok = (not market) or sdate in sessions[market]
                    out.append({"job": job, "at": u, "expected": ok, "market": market, "session": sdate})
                day += dt.timedelta(days=1)
    out.sort(key=lambda r: (r["at"], r["job"]))
    return out


# ------------------------------------------------------------------ the check
def _grace(cfg: dict, job: str) -> dt.timedelta:
    g = cfg.get("grace_minutes", {})
    return dt.timedelta(minutes=g.get(job, g.get("default", 30)))


def _step_view(cfg: dict, job: str, rows: list) -> tuple[list[dict], str | None]:
    """The steps of one run in order with blocked marked; also the first failed step (the real cause)."""
    sc = cfg.get("steps", {}).get(job, {})
    order, chain = sc.get("order", []), sc.get("chain", [])
    by = {}
    for r in rows:
        by[r["step"]] = r  # the last row of a step wins
    seen = [s for s in order if s in by] + [s for s in by if s not in order]
    first_bad = next((s for s in chain if s in by and by[s]["status"] in ("failed", "killed")), None)
    steps = []
    for s in order + [x for x in by if x not in order]:
        r = by.get(s)
        if r is None:
            if first_bad and s in chain and order.index(s) > order.index(first_bad):
                steps.append({"step": s, "status": "blocked", "blocked_by": first_bad, "message": f"not run after {first_bad} failed"})
            continue
        st, blocked_by = r["status"], None
        if st in ("failed", "killed") and first_bad and s != first_bad and s in chain and chain.index(s) > chain.index(first_bad):
            st, blocked_by = "blocked", first_bad
        steps.append({"step": s, "status": st, "blocked_by": blocked_by, "message": r["message"], "log_tail": r["log_tail"],
                      "started": r["started_at"].isoformat(), "finished": r["finished_at"].isoformat() if r["finished_at"] else None})  # fmt: skip
    del seen
    return steps, first_bad


def evaluate(conn, now: dt.datetime | None = None, cfg: dict | None = None, units: Path | None = None) -> dict:
    cfg = cfg or load_config()
    g = cfg["general"]
    now = now or dt.datetime.now(dt.UTC)
    start = (now - dt.timedelta(days=g["days"])).replace(hour=0, minute=0, second=0, microsecond=0)
    exp = expected_runs(conn, start, now + dt.timedelta(days=1), cfg, units)
    runs = conn.execute(
        "SELECT id, job, trigger, started_at, finished_at, status, exit_code, message, log_tail FROM job_runs "
        "WHERE step IS NULL AND started_at >= %s ORDER BY started_at",
        (start - dt.timedelta(days=1),),
    ).fetchall()
    cols = ["id", "job", "trigger", "started_at", "finished_at", "status", "exit_code", "message", "log_tail"]
    runs = [dict(zip(cols, r, strict=True)) for r in runs]
    beats = [r[0] for r in conn.execute("SELECT at FROM heartbeats WHERE at >= %s ORDER BY at", (start - dt.timedelta(hours=2),)).fetchall()]
    gap = dt.timedelta(minutes=g["gap_minutes"])
    hang = dt.timedelta(hours=g["running_hang_hours"])
    by_job: dict[str, list[dict]] = {}
    for r in runs:
        by_job.setdefault(r["job"], []).append(r)
    steps_by_parent: dict[int, list[dict]] = {}
    ids = [r["id"] for r in runs]
    if ids:
        for row in conn.execute(
            "SELECT parent_id, step, status, message, log_tail, started_at, finished_at FROM job_runs WHERE parent_id = ANY(%s) AND step IS NOT NULL ORDER BY id",
            (ids,),
        ).fetchall():
            steps_by_parent.setdefault(row[0], []).append(dict(zip(["parent", "step", "status", "message", "log_tail", "started_at", "finished_at"], row, strict=True)))
    first_beat = beats[0] if beats else None
    # before the run log existed nothing was written, so nothing can be called missed (the first deploy would otherwise show two red weeks)
    starts = [x for x in (conn.execute("SELECT min(started_at) FROM job_runs").fetchone()[0], conn.execute("SELECT min(at) FROM heartbeats").fetchone()[0]) if x]
    log_start = min(starts) if starts else None
    # a timer cannot be expected before it existed: its first timer-started run is the start of its window (the world timer was installed
    # on 20 Nov, so nothing before that is a miss)
    first_timer_run = dict(conn.execute("SELECT job, min(started_at) FROM job_runs WHERE step IS NULL AND trigger = 'timer' GROUP BY job").fetchall())

    def machine_was_off(at: dt.datetime, grace: dt.timedelta) -> bool:
        if first_beat is None or at < first_beat:
            return False  # no heartbeat yet at that time: cannot say the machine was off
        lo, hi = at - dt.timedelta(minutes=5), min(now, at + max(grace, gap))
        return not any(lo <= b <= hi for b in beats)

    jobs: dict[str, dict] = {}
    by_key: dict[tuple[str, dt.date], dict] = {}
    for job in sorted({e["job"] for e in exp}):
        je = [e for e in exp if e["job"] == job]
        jr = by_job.get(job, [])
        grace = _grace(cfg, job)
        out = []
        for i, e in enumerate(je):
            at = e["at"]
            nxt = je[i + 1]["at"] if i + 1 < len(je) else at + dt.timedelta(days=1)
            win = [r for r in jr if at - dt.timedelta(minutes=5) <= r["started_at"] < nxt - dt.timedelta(minutes=5)]
            cell = {"job": job, "at": at.isoformat(), "session": e["session"].isoformat(), "market": e["market"], "run": None, "steps": [], "detail": ""}
            if not e["expected"]:
                cell["status"] = "not_expected"
                cell["detail"] = "market holiday"
            elif win:
                r = win[-1]
                st = r["status"]
                steps, bad = _step_view(cfg, job, steps_by_parent.get(r["id"], []))
                cell["steps"] = steps
                if st == "running" and now - r["started_at"] > hang:
                    st = "killed"
                    r = {**r, "message": "never finished (the process was probably killed)"}
                if st == "skipped":
                    st = "ok"
                if st == "ok" and r["started_at"] - at > grace:
                    st = "late"
                    cell["detail"] = f"started {int((r['started_at'] - at).total_seconds() // 60)} min after its time" + (" (catch-up)" if r["trigger"] == "timer" else f" ({r['trigger']} run)")
                cell["status"] = st
                cell["run"] = {"id": r["id"], "trigger": r["trigger"], "started": r["started_at"].isoformat(), "finished": r["finished_at"].isoformat() if r["finished_at"] else None, "message": r["message"], "log_tail": r["log_tail"]}  # fmt: skip
                if st in ("failed", "partial", "killed"):
                    cell["step"] = bad
                    cell["detail"] = f"{'failed at ' + bad if bad else (r['message'] or st)}"
            elif now < at + grace:
                cell["status"], cell["detail"] = "pending", "not due yet"
            elif log_start is None or at < log_start:
                cell["status"], cell["detail"] = "not_expected", "before the run log was started"
            elif job in first_timer_run and at < first_timer_run[job]:
                cell["status"], cell["detail"] = "not_expected", f"before this timer's first run ({first_timer_run[job].astimezone(IST):%d %b})"
            elif machine_was_off(at, grace):
                cell["status"], cell["detail"] = "machine_off", "no heartbeat around this time: the machine was off or asleep"
            else:
                cell["status"], cell["detail"] = "missed", "nothing started and the machine was on"
            out.append(cell)
            by_key[(job, e["session"])] = cell
        if job in g.get("retry_jobs", []):
            _retry_pass(out)
        jobs[job] = {"label": job, "critical": cfg.get("jobs", {}).get(job, {}).get("critical", False), "grace_minutes": int(grace.total_seconds() // 60), "runs": out}
    # a process job that did not succeed because its collect job failed or never ran is blocked, not failed
    for job, j in jobs.items():
        if not job.endswith("-process"):
            continue
        coll = job.replace("-process", "-collect")
        for c in j["runs"]:
            up = by_key.get((coll, dt.date.fromisoformat(c["session"])))
            if up and c["status"] in ("failed", "missed", "partial", "machine_off") and up["status"] in ("failed", "killed", "missed", "machine_off"):
                c["detail"] = f"blocked by {coll} ({up['status']})"
                c["status"], c["blocked_by"] = "blocked", coll
    for job, j in jobs.items():
        _recovery_pass(j["runs"], by_job.get(job, []))
    # intervals (trickle): healthy when the last run is recent
    for job, t in timers(units).items():
        if t["interval"] and job not in g.get("untracked_timers", []):
            mx = cfg.get("interval_jobs", {}).get(job, {}).get("max_age_minutes", 60)
            last = max((r["started_at"] for r in by_job.get(job, [])), default=None)
            age = (now - last).total_seconds() / 60 if last else None
            ok = age is not None and age <= mx
            jobs[job] = {"label": job, "critical": False, "interval": True, "grace_minutes": mx, "runs": [],
                         "last": last.isoformat() if last else None, "age_minutes": age,
                         "status": "ok" if ok else ("machine_off" if last and machine_was_off(now - dt.timedelta(minutes=mx), dt.timedelta(minutes=mx)) else "missed")}  # fmt: skip
    problems = _problems(cfg, jobs, now)
    fresh = freshness(conn, now, cfg, exp)
    studies = study_age(conn, now, cfg)
    actions = what_to_run(cfg, problems, fresh, studies)
    res = {"now": now.isoformat(), "days": g["days"], "jobs": jobs, "problems": problems, "freshness": fresh, "studies": studies, "actions": actions,
           "manual_runs": manual_runs(conn), "progress": progress(jobs, now), "typical": typical_minutes(conn, now)}  # fmt: skip
    res["recovered"] = sum(1 for j in jobs.values() for c in j.get("runs", []) if c["status"] == "recovered")
    try:  # the data headline: a failing query must not take the run grid down with it
        from . import completeness

        res["completeness"] = completeness.evaluate(conn, now, cfg, exp)
    except Exception:
        log.exception("data completeness could not be worked out")
        conn.rollback()
        res["completeness"] = None
    try:  # the network line: the last DNS / connection failure by host (netpolicy records them); a failing query never hides the grid
        from . import netpolicy

        res["network"] = netpolicy.health(conn, now)
    except Exception:
        log.exception("network health could not be worked out")
        conn.rollback()
        res["network"] = None
    res["open_problems"] = open_problems(res)
    res["summary"] = summary(res)
    return res


def progress(jobs: dict, now: dt.datetime) -> dict:
    """How much of the schedule has completed. Every expected run whose time has come counts as due (market holidays and runs not yet due
    are left out); a run completed when it ran to the end (ok, or late but ok). `today` is the same for the current India day."""
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    today = now.astimezone(ist).date()
    out = {"due": 0, "completed": 0, "counts": {}, "today_due": 0, "today_completed": 0}
    for j in jobs.values():
        for c in j.get("runs", []):
            st = c["status"]
            if st in ("not_expected", "pending"):
                continue
            done = st in ("ok", "late")
            out["due"] += 1
            out["completed"] += done
            out["counts"][st] = out["counts"].get(st, 0) + 1
            if dt.datetime.fromisoformat(c["at"]).astimezone(ist).date() == today:
                out["today_due"] += 1
                out["today_completed"] += done
    out["pct"] = round(100 * out["completed"] / out["due"], 1) if out["due"] else None
    out["on_time_pct"] = round(100 * out["counts"].get("ok", 0) / out["due"], 1) if out["due"] else None  # ran on time and to the end (late and recovered ones excluded)
    out["today_pct"] = round(100 * out["today_completed"] / out["today_due"], 1) if out["today_due"] else None
    return out


def typical_minutes(conn, now: dt.datetime, days: int = 60, last: int = 8) -> dict[str, dict]:
    """How long each job takes: the median of its last `last` finished runs that ended ok (by the job's name in job_runs)."""
    rows = conn.execute(
        "SELECT job, extract(epoch FROM finished_at - started_at) / 60 FROM job_runs "
        "WHERE step IS NULL AND status = 'ok' AND finished_at IS NOT NULL AND started_at >= %s ORDER BY started_at DESC",
        (now - dt.timedelta(days=days),),
    ).fetchall()
    by: dict[str, list[float]] = {}
    for job, m in rows:
        if m is not None and len(by.setdefault(job, [])) < last:
            by[job].append(float(m))
    out = {}
    for job, v in by.items():
        v.sort()
        mid = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
        out[job] = {"minutes": round(mid, 1), "runs": len(v)}
    return out


def _recovery_pass(cells: list[dict], runs: list[dict] | None = None) -> None:
    """A past slot that a later good run of the same job (same market, same or a later session) has made good is `recovered`: it stays in the grid,
    shaded, and leaves the problem list and the summary count. A job has one market, so the later run is always the same market's.
    `runs` are the job's own run rows: a good run started by a button or by hand after the slot (a Saturday or Sunday, when no slot of the job is due)
    makes it good too, so a problem does not stay open for days after it was fixed."""
    cells.sort(key=lambda c: c["at"])
    for i, c in enumerate(cells):
        if c["status"] not in RECOVERABLE:
            continue
        later = next((x for x in cells[i + 1 :] if x["status"] in ("ok", "late") and x["session"] >= c["session"] and x["market"] == c["market"]), None)
        if later:
            c["was"], c["recovered_by"] = c["status"], later["at"]
            c["detail"] = f"recovered: the run at {dt.datetime.fromisoformat(later['at']).astimezone(IST):%a %d %b %H:%M} IST went fine ({c['status']} before)"
            c["status"] = "recovered"
            continue
        at = dt.datetime.fromisoformat(c["at"])
        own = (c.get("run") or {}).get("id")
        by_hand = next((r for r in (runs or []) if r["id"] != own and r["status"] in ("ok", "skipped") and r["finished_at"] is not None and r["started_at"] > at), None)
        if by_hand:
            c["was"], c["recovered_by"] = c["status"], by_hand["started_at"].isoformat()
            c["detail"] = f"recovered: the {by_hand['trigger']} run at {by_hand['started_at'].astimezone(IST):%a %d %b %H:%M} IST went fine ({c['status']} before)"
            c["status"] = "recovered"


def _retry_pass(cells: list[dict]) -> None:
    """Cells of the same session for a job with a retry firing: recovered by a later good run, or the retry was not needed."""
    by: dict[str, list[dict]] = {}
    for c in cells:
        by.setdefault(c["session"], []).append(c)
    for group in by.values():
        group.sort(key=lambda c: c["at"])
        for i, c in enumerate(group):
            later_ok = next((x for x in group[i + 1 :] if x["status"] in ("ok", "late")), None)
            earlier_ok = next((x for x in group[:i] if x["status"] in ("ok", "late")), None)
            if c["status"] in ("failed", "partial", "killed", "missed", "machine_off") and later_ok:
                c["detail"] = f"recovered: the retry at {later_ok['at'][11:16]} UTC ran fine ({c['status']} before)"
                c["status"] = "ok"
            elif c["status"] in ("missed", "machine_off", "pending") and earlier_ok:
                c["status"], c["detail"] = "not_expected", "the first run succeeded, the retry was not needed"


def _problems(cfg: dict, jobs: dict, now: dt.datetime) -> list[dict]:
    out = []
    for job, j in jobs.items():
        if j.get("interval"):
            if j["status"] != "ok":
                out.append({"key": f"{job}|interval|{j['status']}", "job": job, "status": j["status"], "at": None, "critical": False,
                            "text": f"{job}: no run in the last {j['grace_minutes']} min", "step": None, "detail": ""})  # fmt: skip
            continue
        for c in j["runs"]:
            st = c["status"]
            if st not in PROBLEM:
                continue
            if st == "machine_off" and not j["critical"]:
                continue
            if st == "partial" or st in BAD or st in ("blocked", "machine_off"):
                pass
            at = dt.datetime.fromisoformat(c["at"])
            # a later run of the same job that went fine closes an old problem for the data jobs' catch-up
            out.append({"key": f"{job}|{c['at']}|{st}", "job": job, "status": st, "at": c["at"], "critical": j["critical"], "step": c.get("step"),
                        "session": c["session"], "market": c["market"], "detail": c["detail"], "blocked_by": c.get("blocked_by"),
                        "text": _problem_text(job, c, at)})  # fmt: skip
    out.sort(key=lambda p: (-STATUS_RANK.get(p["status"], 0), p["at"] or ""))
    return out


def _problem_text(job: str, c: dict, at: dt.datetime) -> str:
    when = at.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%a %d %b %H:%M IST")
    st = c["status"]
    if st == "missed":
        return f"{job} missed ({when}): nothing started"
    if st == "machine_off":
        return f"{job} ({when}): the machine was off"
    if st == "blocked":
        return f"{job} ({when}): {c['detail']}"
    if st in ("failed", "killed", "partial"):
        return f"{job} {st} ({when}){': ' + c['detail'] if c['detail'] else ''}"
    return f"{job} {st} ({when})"


def open_problems(res: dict) -> int:
    """What still has a data impact now: slots no later run made good, stale data and studies past their limit."""
    return len(res["problems"]) + len([f for f in res["freshness"] if f["stale"]]) + len([s for s in res["studies"] if s["stale"]])


def summary(res: dict) -> str:
    p = res["problems"]
    stale = [f for f in res["freshness"] if f["stale"]]
    n = open_problems(res)
    past = res.get("recovered", 0)
    past_text = f"{past} past slot{'s' if past != 1 else ''} missed (made good by a later run)"
    if not n:
        return f"No open problems; {past_text}" if past else "All scheduled runs OK"
    parts = [x["text"] for x in p[:3]] + [f"{f['item']} {f['market']} is {f['lag']} behind" for f in stale[:2]]
    more = n - len(parts)
    return f"{n} open problem{'s' if n != 1 else ''}: " + "; ".join(parts) + (f"; +{more} more" if more > 0 else "") + (f" · {past_text}" if past else "")


# ------------------------------------------------------------------ freshness
def _last_session_due(exp: list[dict], job: str, now: dt.datetime, cfg: dict) -> dt.date | None:
    """The session date of the newest expected run of `job` whose grace has passed."""
    g = _grace(cfg, job)
    done = [e for e in exp if e["job"] == job and e["expected"] and e["at"] + g <= now]
    return done[-1]["session"] if done else None


def freshness(conn, now: dt.datetime, cfg: dict, exp: list[dict] | None = None) -> list[dict]:
    fc = cfg["freshness"]
    exp = exp if exp is not None else expected_runs(conn, now - dt.timedelta(days=10), now, cfg)
    items = []

    def one(item, market, latest, due, slack, prod_key, produced):
        lag_n = 0
        if due is not None and latest is not None:
            sess = calendars.expected_sessions(conn, market, latest, due)
            lag_n = max(0, len([s for s in sess if s > latest]) - slack)
        stale = due is not None and (latest is None or lag_n > 0)
        items.append({"item": item, "market": market, "latest": latest.isoformat() if latest else None, "due": due.isoformat() if due else None,
                      "stale": stale, "lag": ("never" if latest is None else f"{lag_n} session{'s' if lag_n != 1 else ''}") if stale else "0",
                      "produced_by": cfg["freshness"]["produced_by"].get(prod_key, produced).format(m=market.lower())})  # fmt: skip

    for m in ("IN", "US"):
        mm = m.lower()
        due_c = _last_session_due(exp, f"{mm}-collect", now, cfg)
        due_p = _last_session_due(exp, f"{mm}-process", now, cfg)
        one("prices", m, _scalar(conn, "SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s", m), due_c, fc["price_slack_sessions"], "prices", f"{mm}-collect")  # fmt: skip
        one("marks", m, _scalar(conn, "SELECT max(as_of) FROM marks_daily WHERE market = %s", m), due_p, fc["marks_slack_sessions"], "marks", f"{mm}-process")
        one("pool / model run", m, _scalar(conn, "SELECT max(as_of) FROM pool_runs WHERE market = %s", m), due_p, fc["pool_slack_sessions"], "pool", f"{mm}-process")
        one("Evaluator", m, _scalar(conn, "SELECT max(as_of) FROM evaluations WHERE market = %s", m), due_p, fc["evaluator_slack_sessions"], "evaluator", f"{mm}-process")
        one("Trades advice", m, _scalar(conn, "SELECT max(advice_date) FROM exit_advice WHERE market = %s", m), due_p, fc["trades_slack_sessions"], "trades", f"{mm}-process")
    items.append(world_freshness(conn, now, fc))
    if fc.get("groww_enabled"):
        last = conn.execute("SELECT max(started_at) FROM groww_sync_runs").fetchone()[0]
        age = (now - last).total_seconds() / 3600 if last else None
        stale = age is None or age > fc["groww_max_age_hours"]
        items.append({"item": "Groww sync", "market": "IN", "latest": last.isoformat() if last else None, "due": None, "stale": stale,
                      "lag": "never" if last is None else f"{age:.0f} h", "produced_by": fc["produced_by"]["groww"]})  # fmt: skip
        feed = groww_feed_freshness(conn, now, fc)
        if feed:
            items.append(feed)
    return items


def groww_feed_freshness(conn, now: dt.datetime, fc: dict) -> dict | None:
    """With groww.live: the WebSocket feed during the session (stale when its newest tick is older than `live.feed_stale_min`)."""
    try:
        from .groww import client as gclient
        from .groww import live as glive

        gcfg = gclient.load_config()
        if not gclient.live_enabled(gcfg):
            return None
        f = glive.feed_state(conn, now, gcfg)
    except Exception:  # noqa: BLE001 - never break the health page
        conn.rollback()
        return None
    lag = "market closed" if not f["in_session"] else ("never" if f["age_min"] is None else f"{f['age_min']:.0f} min")
    return {"item": "Groww live feed", "market": "IN", "latest": f["last_tick"], "due": None, "stale": f["stale"], "lag": lag if f["stale"] else "0",
            "produced_by": fc["produced_by"].get("groww_feed", "groww-feed"), "job": "groww-feed"}  # fmt: skip


def world_freshness(conn, now: dt.datetime, fc: dict) -> dict:
    """World markets: how many stored series have a newest close older than `world_max_age_days` (never stored counts as stale)."""
    limit = dt.timedelta(days=fc.get("world_max_age_days", 5))
    try:
        rows = conn.execute("SELECT s.series, max(d.close_at) FROM world_series s LEFT JOIN world_daily d ON d.series = s.series GROUP BY s.series").fetchall()
    except Exception:  # noqa: BLE001  (an old database without the table: nothing collected yet)
        conn.rollback()
        rows = []
    old = sorted(k for k, t in rows if t is None or now.astimezone(t.tzinfo) - t > limit)
    latest = max((t for _, t in rows if t is not None), default=None)
    lag = "never" if not rows else (f"{len(old)} of {len(rows)} series: {', '.join(old[:6])}{'...' if len(old) > 6 else ''}" if old else "0")
    return {"item": "world markets", "market": "", "latest": latest.isoformat() if latest else None, "due": None, "stale": not rows or bool(old), "lag": lag,
            "produced_by": fc["produced_by"].get("world", "world"), "job": "world"}  # fmt: skip


def _scalar(conn, sql: str, *params):
    try:
        return conn.execute(sql, params).fetchone()[0]
    except Exception:  # noqa: BLE001  (a table missing on an old database is "never")
        conn.rollback()
        return None


def _study_last(conn, c: dict, job: str) -> dt.datetime | None:
    """When a study last ran well. A study that is a step of a nightly job (`step`, `step_jobs`) is as old as the OLDEST of those jobs' newest ok step, so
    one market going quiet shows. Any other study is the newest ok run in the run log or the newest finished run of its button job in the job queue
    (the weekly / fortnightly chains and the Run buttons all go through the queue)."""
    if c.get("step"):
        lasts = [conn.execute("SELECT max(started_at) FROM job_runs WHERE job = %s AND step = %s AND status = 'ok'", (j, c["step"])).fetchone()[0] for j in c.get("step_jobs", [])]
        return None if not lasts or any(x is None for x in lasts) else min(lasts)
    runs = conn.execute("SELECT max(started_at) FROM job_runs WHERE step IS NULL AND job = %s AND status IN ('ok', 'partial')", (job,)).fetchone()[0]
    queued = conn.execute("SELECT max(finished_at) FROM job_queue WHERE name = %s AND status IN ('ok', 'problems')", (job,)).fetchone()[0]
    found = [x for x in (runs, queued) if x is not None]
    return max(found) if found else None


def study_age(conn, now: dt.datetime, cfg: dict) -> list[dict]:
    out = []
    for name, c in cfg.get("studies", {}).items():
        job = c.get("job") or name
        last = _study_last(conn, c, job)
        age = (now - last).total_seconds() / 86400 if last else None
        out.append({"study": name, "job": job, "last": last.isoformat() if last else None, "age_days": age, "stale_days": c["stale_days"],
                    "stale": age is None or age > c["stale_days"], "minutes": c.get("minutes")})  # fmt: skip
    return out


def manual_runs(conn, limit: int = 20) -> list[dict]:
    rows = conn.execute(
        "SELECT id, job, started_at, finished_at, status, message FROM job_runs WHERE step IS NULL AND trigger = 'manual' ORDER BY started_at DESC LIMIT %s", (limit,)
    ).fetchall()
    return [{"id": r[0], "job": r[1], "started": r[2].isoformat(), "finished": r[3].isoformat() if r[3] else None, "status": r[4], "message": r[5]} for r in rows]


# ------------------------------------------------------------------ what to run
def what_to_run(cfg: dict, problems: list[dict], fresh: list[dict], studies: list[dict]) -> list[dict]:
    """Actions that fix the problems, each with the jobs to queue in dependency order. The first action, `all`, is everything in order."""
    run_order = cfg["run_order"]
    wanted: dict[str, list[str]] = {}  # market -> job keys
    acts = []
    seen_text = set()
    for p in problems:
        job = p["job"]
        key = FIX_JOB.get(job)
        m = p.get("market") or ("IN" if job.startswith("in-") else "US" if job.startswith("us-") else "")
        if key and m in run_order and job.endswith("-collect"):
            wanted.setdefault(m, [])
            for k in run_order[m]:
                if k not in wanted[m]:
                    wanted[m].append(k)  # collect, then its processing
            title = f"Run {'India' if m == 'IN' else 'US'} collect, then processing"
            acts.append({"problem": p["key"], "title": title, "jobs": list(run_order[m])})
        elif key and m in run_order and job.endswith("-process"):
            if p.get("blocked_by"):
                ks = list(run_order[m])  # blocked by collect: collect first
                title = f"Run {'India' if m == 'IN' else 'US'} collect, then processing"
            else:
                ks = [run_order[m][-1]]
                title = f"Run {'India' if m == 'IN' else 'US'} processing"
            wanted.setdefault(m, [])
            for k in ks:
                if k not in wanted[m]:
                    wanted[m].append(k)
            a = {"problem": p["key"], "title": title, "jobs": ks}
            step = p.get("step")
            rk = cfg.get("rerun_step", {}).get(step) if step else None
            if rk:
                a["step_only"] = {"title": f"Re-run step {step} only", "jobs": [rk.format(m=m)]}
            acts.append(a)
        elif key:
            wanted.setdefault("_", [])
            if key not in wanted["_"]:
                wanted["_"].append(key)
            acts.append({"problem": p["key"], "title": f"Run {job}", "jobs": [key]})
        elif job in FIX_TEXT:
            acts.append({"problem": p["key"], "title": f"Run {job} by hand: {FIX_TEXT[job]}", "jobs": [], "command": FIX_TEXT[job]})
        elif job.startswith("trades-watch"):
            acts.append({"problem": p["key"], "title": "The next 15-minute watch run picks up where this stopped", "jobs": []})
        seen_text.add(p["key"])
    for f in fresh:
        if f["stale"] and f["market"] in run_order:
            ks = [run_order[f["market"]][0]] if f["item"] == "prices" else [run_order[f["market"]][-1]]
            if f["item"] == "prices":
                ks = list(run_order[f["market"]])
            wanted.setdefault(f["market"], [])
            for k in ks:
                if k not in wanted[f["market"]]:
                    wanted[f["market"]].append(k)
            acts.append({"problem": f"fresh|{f['item']}|{f['market']}", "title": f"{f['item']} {f['market']} is stale: run {', then '.join(ks)}", "jobs": ks})
    for f in fresh:
        if f["stale"] and f.get("job") and f["market"] not in run_order:
            wanted.setdefault("_", [])
            if f["job"] not in wanted["_"]:
                wanted["_"].append(f["job"])
            acts.append({"problem": f"fresh|{f['item']}|", "title": f"{f['item']} is stale: run {f['job']}", "jobs": [f["job"]]})
    for s in studies:
        if s["stale"]:
            acts.append({"problem": f"study|{s['study']}", "title": f"Run {s['study']}" + (f" (about {s['minutes']} minutes)" if s.get("minutes") else ""), "jobs": [s["job"]]})
    allj: list[str] = []
    for m in ("IN", "US", "_"):
        for k in wanted.get(m, []):
            if k not in allj:
                allj.append(k)
    for a in acts:
        if a["problem"].startswith("study|"):
            for k in a["jobs"]:
                if k not in allj:
                    allj.append(k)
    if len(allj) > 1:
        acts.insert(0, {"problem": "all", "title": "Fix everything, in order", "jobs": allj})
    return acts


# ------------------------------------------------------------------ alerts
def alert_texts(res: dict, cfg: dict, now: dt.datetime) -> list[tuple[str, str]]:
    """(key, message) for each problem worth a Telegram message: critical, past its grace by `alert_after_minutes`."""
    after = dt.timedelta(minutes=cfg["general"]["alert_after_minutes"])
    out = []
    fix_by = {a["problem"]: a for a in res["actions"]}
    for p in res["problems"]:
        if not p["critical"] or p["status"] == "late":
            continue
        grace = dt.timedelta(minutes=res["jobs"][p["job"]]["grace_minutes"]) if p["job"] in res["jobs"] else dt.timedelta(0)
        if p["at"] and now < dt.datetime.fromisoformat(p["at"]) + grace + after:
            continue
        a = fix_by.get(p["key"])
        todo = f" What to run: {a['title']}." if a and a.get("jobs") else (f" What to run: {a['title']}" if a else "")
        out.append((p["key"], f"⚠ Jineeei schedule: {p['text']}.{todo}"[:900]))
    for f in res["freshness"]:
        if f["stale"]:
            out.append((f"fresh|{f['item']}|{f['market']}|{f['latest']}", f"⚠ Jineeei data: {f['item']} {f['market']} is {f['lag']} behind (latest {f['latest']}). Produced by {f['produced_by']}."))
    for s in res["studies"]:
        if s["stale"] and s["last"] is not None:
            out.append((f"study|{s['study']}|{s['last']}", f"ℹ Jineeei: {s['study']} was last run {s['age_days']:.0f} days ago (limit {s['stale_days']}). Run it on the Data page."))
    return out


def send_alerts(conn, notify_send, now: dt.datetime | None = None, cfg: dict | None = None, res: dict | None = None) -> int:
    """Sends each new problem once (schedule_alerts keeps what was sent). Returns how many were sent."""
    cfg = cfg or load_config()
    if not cfg["alerts"]["enabled"]:
        return 0
    now = now or dt.datetime.now(dt.UTC)
    res = res or evaluate(conn, now, cfg)
    sent = 0
    for key, msg in alert_texts(res, cfg, now):
        row = conn.execute("INSERT INTO schedule_alerts (key, kind, message) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING key", (key, key.split("|")[0], msg)).fetchone()
        conn.commit()
        if row:
            notify_send(msg)
            sent += 1
    return sent


def morning_line(conn, now: dt.datetime | None = None, cfg: dict | None = None) -> str | None:
    """'Schedule: all OK' or 'Schedule: N problems' for the morning reminder (None when switched off or the check fails)."""
    cfg = cfg or load_config()
    if not (cfg["alerts"]["enabled"] and cfg["alerts"]["morning_line"]):
        return None
    try:
        res = evaluate(conn, now, cfg)
    except Exception:  # noqa: BLE001
        return None
    n = open_problems(res)
    comp = res.get("completeness")
    if comp:
        worst = [m["worst"]["label"] + " " + m["name"] for m in comp["markets"].values() if m.get("worst")]
        line = comp["headline"] + (f"; weakest: {', '.join(worst[:2])}" if worst else "")
        return line + (f" · {n} open run problem{'s' if n != 1 else ''}: see Data > Schedule health" if n else "")
    return "Schedule: all OK" if not n else f"Schedule: {n} open problem{'s' if n != 1 else ''}: see Data > Schedule health"


def text_report(res: dict) -> str:
    lines = [res["summary"], ""]
    for p in res["problems"]:
        lines.append(f"  - {p['text']}")
    for f in res["freshness"]:
        if f["stale"]:
            lines.append(f"  - stale: {f['item']} {f['market']} latest {f['latest']} ({f['lag']} behind), produced by {f['produced_by']}")
    for s in res["studies"]:
        if s["stale"]:
            lines.append(f"  - study {s['study']}: " + ("never run" if s["last"] is None else f"{s['age_days']:.0f} days old (limit {s['stale_days']})"))
    if res["actions"]:
        lines += ["", "What to run:"] + [f"  {i}. {a['title']}" + (f"  [{' > '.join(a['jobs'])}]" if a.get("jobs") else "") for i, a in enumerate(res["actions"], 1)]
    return "\n".join(lines)
