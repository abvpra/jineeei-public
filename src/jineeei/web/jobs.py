"""Runs whitelisted `jineeei` commands in the background for the dashboard.

Only the commands in JOBS can be started, with fixed arguments: the web page can trigger
collection and checks but cannot run anything else. One instance per job at a time.
"""

from __future__ import annotations

import collections
import datetime as dt
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

REPORT_DIR = Path.home() / "reports"
RESEARCH_REPORT = REPORT_DIR / "research-check.txt"
RESEARCH_FINDINGS = RESEARCH_REPORT.with_suffix(".json")

JOBS: dict[str, dict] = {
    "collect-in": {
        "label": "India: collect data (prices, news, corporate actions)",
        "argv": ["collect-in"],
    },
    "process-in": {
        "label": "India: process data (Marks, features, pool, signals)",
        "argv": ["process-in"],
    },
    "collect-us": {
        "label": "US: collect data (prices, news, results dates)",
        "argv": ["collect-us"],
    },
    "process-us": {
        "label": "US: process data (Marks, features, pool, signals)",
        "argv": ["process-us"],
    },
    "daily-in": {"label": "India: collect + process (full refresh)", "argv": ["daily-in"]},
    "daily-us": {"label": "US: collect + process (full refresh)", "argv": ["daily-us"]},
    "check-gaps": {"label": "Gap check (both markets)", "argv": ["check-gaps"]},
    "universe": {"label": "Rebuild recent universes", "argv": ["universe"]},
    "nse-corp-actions": {"label": "India: corporate actions", "argv": ["nse-corp-actions"]},
    "reference": {"label": "Reference data (weekly job)", "argv": ["reference"]},
    "fundamentals": {
        "label": "India fundamentals: one slow slice now",
        "argv": ["fundamentals-trickle"],
    },
    "fundamentals-resume": {
        "label": "Resume India fundamentals",
        "argv": ["fundamentals-trickle", "--resume"],
    },
    "fundamentals-us": {
        "label": "US fundamentals (SEC)",
        "argv": ["fundamentals", "--market", "US"],
    },
    "nse-fiidii": {"label": "India: FII / DII flows (NSE serves only the latest day)", "argv": ["nse-fiidii"]},
    "us-vix": {"label": "US: VIX daily closes (reloads the whole history)", "argv": ["us-vix"]},
    "world": {
        "label": "World markets: daily closes (19 indices, rates, commodities)",
        "argv": ["world"],
    },
    "world-study": {
        "label": "World lead-lag study: does one market predict another? (≈5 minutes)",
        "argv": ["world-study"],
    },
    "news": {"label": "News and filings", "argv": ["news"]},
    "news-extract-in": {"label": "India: news catalysts, read new filings with the local model (≈20 min)", "argv": ["news-extract", "--market", "IN"]},
    "news-study": {"label": "News catalysts: gap, tradable variants and day-1 intraday studies (≈5 min)", "argv": ["news-study", "--market", "all"]},
    "intraday-study": {"label": "Intraday: catalysts on minute bars, ORB / VWAP vs luck (≈10 min)", "argv": ["intraday-study", "--market", "IN"]},
    "business-updates": {
        "label": "India: read monthly sales / business-update PDFs (≈4 min for 40)",
        "argv": ["business-updates"],
    },
    "us-events": {"label": "US results and dividend dates (≈5 min)", "argv": ["us-events"]},
    "marks": {"label": "Compute marks (≈1 min)", "argv": ["marks"]},
    "predict-eval-IN": {
        "label": "India: prediction test (12 months; first run ≈15 min, then ≈3)",
        "argv": ["predict-eval", "--market", "IN"],
    },
    "predict-eval-US": {
        "label": "US: prediction test (12 months; first run ≈25 min, then ≈5)",
        "argv": ["predict-eval", "--market", "US"],
    },
    "pool-IN": {
        "label": "India: refresh Recommended pool and rank it (≈1 min; ≈10 min when the history is retested)",
        "argv": ["pool", "--market", "IN"],
    },
    "pool-US": {
        "label": "US: refresh Recommended pool and rank it (≈1 min; ≈10 min when the history is retested)",
        "argv": ["pool", "--market", "US"],
    },
    "pool-retest-IN": {
        "label": "India: retest the models on history now (≈10 min)",
        "argv": ["pool", "--market", "IN", "--force-walk"],
    },
    "pool-retest-US": {
        "label": "US: retest the models on history now (≈10 min)",
        "argv": ["pool", "--market", "US", "--force-walk"],
    },
    "movers": {
        "label": "Movers study, both markets (≈1–3 min; report in ~/reports)",
        "argv": ["movers", "--save", str(REPORT_DIR)],
    },
    "verdicts": {"label": "Verdicts, all studies (≈10 min)", "argv": ["verdicts"]},
    "mover-model": {"label": "Mover model, both markets (≈10 min)", "argv": ["mover-model"]},
    "market-direction": {"label": "Market direction forecast, both markets (≈5 min)", "argv": ["market-direction"]},
    "entry-timing": {"label": "Entry timing study, both markets (≈5 min)", "argv": ["entry-timing"]},
    "observe": {"label": "Observation tracker, both markets (≈2 min; the first run: add --backfill on the server)", "argv": ["observe"]},
    "exit-study": {"label": "Exit study, both markets (≈5 min)", "argv": ["exit-study"]},
    "range-finder-study": {"label": "Range finder history study (slow)", "argv": ["range-finder", "--market", "all", "--study"]},
    "eve-rally": {"label": "Eve-of-results rally study (≈5 min)", "argv": ["eve-rally"]},
    "mybook-screen": {"label": "My Book candidates for buckets 1-3, both markets (≈2 min)", "argv": ["mybook", "screen"]},
    "mybook-study": {"label": "My Book history tests, buckets 1-3 (≈10 min)", "argv": ["mybook", "study"]},
    "mybook-radar": {"label": "Theme radar, both markets (≈2 min)", "argv": ["mybook", "radar"]},
    "mybook-radar-study": {"label": "Theme radar history test (≈15 min)", "argv": ["mybook", "radar-study"]},
    "low-break": {"label": "52-week-low break study (≈3 min)", "argv": ["low-break"]},
    "pullback": {"label": "Half pullback after strong results, both markets (≈15 min)", "argv": ["pullback"]},
    "results-study": {"label": "Results study (≈5 min)", "argv": ["results-study"]},
    "research-check": {
        "label": "Research check (≈1 min)",
        "argv": ["research-check", "--years", "3", "--save", str(RESEARCH_REPORT)],
    },
}


def job_minutes(typical: dict) -> dict[str, dict]:
    """Minutes each button job usually takes, by its key in JOBS. From the run log (median of the last ok runs) when there is one; otherwise
    the "≈N min" in the job's label; otherwise None (shown as unknown, never as zero). Timer jobs are logged under the timer's name."""
    import re

    from ..schedule_health import FIX_JOB

    log_name = {v: k for k, v in FIX_JOB.items()}  # collect-in -> in-collect
    out = {}
    for key, j in JOBS.items():
        t = typical.get(log_name.get(key, key))
        if t:
            out[key] = {"minutes": t["minutes"], "source": "history", "runs": t["runs"]}
            continue
        m = re.search(r"[≈~]\s*(\d+)(?:\s*[–-]\s*(\d+))?\s*min", j["label"])
        out[key] = {"minutes": float(m.group(2) or m.group(1)), "source": "label", "runs": 0} if m else {"minutes": None, "source": None, "runs": 0}
    return out


@dataclass
class Job:
    id: str
    name: str
    started: dt.datetime
    finished: dt.datetime | None = None
    exit_code: int | None = None
    log: collections.deque = field(default_factory=lambda: collections.deque(maxlen=400))

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "label": JOBS[self.name]["label"],
            "started": self.started.isoformat(timespec="seconds"),
            "finished": self.finished.isoformat(timespec="seconds") if self.finished else None,
            "exit_code": self.exit_code,
            "status": self.status,
            "summary": self.summary(),
            "log": list(self.log),
        }

    @property
    def status(self) -> str:
        if self.finished is None:
            return "running"
        return {0: "ok", 2: "problems"}.get(self.exit_code, "failed")

    def summary(self) -> str | None:
        """One line saying why a job failed: the exception at the end of a traceback, or
        the last ERROR line."""
        if self.status != "failed":
            return None
        lines = [x.strip() for x in self.log if x.strip()]
        for x in reversed(lines):
            if not x.startswith(("File ", "^", "~")) and (
                "Error" in x or "Exception" in x or " ERROR " in x or "failed" in x.lower()
            ):
                return x[-400:]
        if self.exit_code is not None and self.exit_code < 0:
            return f"stopped by signal {-self.exit_code} (out of memory or shutdown?)"
        return lines[-1][-400:] if lines else f"exit code {self.exit_code}, no output"


class JobRunner:
    def __init__(self, python: str = sys.executable):
        self.python = python
        self.jobs: collections.OrderedDict[str, Job] = collections.OrderedDict()
        self.queues: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self.lock = threading.Lock()

    def start(self, name: str) -> Job:
        if name not in JOBS:
            raise KeyError(name)
        with self.lock:
            for j in self.jobs.values():
                if j.name == name and j.finished is None:
                    return j  # already running: don't start a second copy
            job = Job(uuid.uuid4().hex[:8], name, dt.datetime.now())
            self.jobs[job.id] = job
            while len(self.jobs) > 30:
                self.jobs.popitem(last=False)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.Popen(
                [self.python, "-m", "jineeei.cli", *JOBS[name]["argv"]],
                env={**os.environ, "JINEEEI_TRIGGER": "manual"},  # the run log marks it as a button press
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as e:
            job.log.append(f"could not start: {type(e).__name__}: {e}")
            job.exit_code, job.finished = 1, dt.datetime.now()
            return job
        threading.Thread(target=self._follow, args=(job, proc), daemon=True).start()
        return job

    def _follow(self, job: Job, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            job.log.append(line.rstrip("\n"))
        job.exit_code = proc.wait()
        job.finished = dt.datetime.now()

    def list(self) -> list[dict]:
        with self.lock:
            return [j.as_dict() for j in reversed(self.jobs.values())]

    def queue(self, names: list[str]) -> dict:
        """Run the jobs one after the other, in the order given (dependency order). If one fails, the rest are not started."""
        bad = [n for n in names if n not in JOBS]
        if bad or not names:
            raise KeyError(", ".join(bad) or "no jobs")
        q = {"id": uuid.uuid4().hex[:8], "jobs": list(names), "done": [], "current": None, "current_started": None, "state": "running", "stopped_at": None,
             "started": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
        with self.lock:
            self.queues[q["id"]] = q
            while len(self.queues) > 10:
                self.queues.pop(next(iter(self.queues)))
        threading.Thread(target=self._run_queue, args=(q,), daemon=True).start()
        return q

    def _run_queue(self, q: dict) -> None:
        for name in q["jobs"]:
            q["current"] = name
            q["current_started"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
            job = self.start(name)
            while job.finished is None:
                time.sleep(1)
            q["done"].append({"job": name, "status": job.status, "id": job.id})
            if job.status == "failed":
                q["state"], q["stopped_at"] = "stopped", name
                break
        q["current"] = q["current_started"] = None
        if q["state"] == "running":
            q["state"] = "done"

    def queues_list(self) -> list[dict]:
        with self.lock:
            return list(reversed(self.queues.values()))


class QueueRunner(JobRunner):
    """What the dashboard uses: the same calls as JobRunner, but nothing runs in the web process. start() and queue() insert rows into job_queue; the
    separate job-runner process (jineeei-jobrunner.service) runs them one at a time. list() and queues_list() read the rows back."""

    def __init__(self, connect=None):
        super().__init__()
        self._connect = connect

    def _conn(self):
        if self._connect:
            return self._connect()
        from ..db import connect

        return connect()

    def start(self, name: str, params: dict | None = None, trigger: str = "manual") -> dict:
        from .. import jobqueue

        if name not in JOBS and not name.startswith(("study:", "fill:")):
            raise KeyError(name)
        with self._conn() as c:
            return jobqueue.enqueue(c, name, params, trigger=trigger)

    def queue(self, names: list[str], trigger: str = "manual") -> dict:
        from .. import jobqueue

        bad = [n for n in names if n not in JOBS]
        if bad or not names:
            raise KeyError(", ".join(bad) or "no jobs")
        with self._conn() as c:
            return jobqueue.enqueue_chain(c, list(names), trigger)

    def list(self) -> list[dict]:
        from .. import jobqueue

        with self._conn() as c:
            return jobqueue.listing(c)

    def queues_list(self) -> list[dict]:
        from .. import jobqueue

        with self._conn() as c:
            return jobqueue.chains(c)
