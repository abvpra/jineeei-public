#!/usr/bin/env python3
"""Runs Claude Code as the `jmanager` user. Stdlib only (installed to /opt/jineeei-manager by scripts/setup-manager-user.sh; no repo, no database,
no .env, no key). It is started by the root-owned wrapper with ONE argument: the run directory the root-side prepare step wrote:

    run.json    {run_id, market, api, token, argv, env, timeout_s}   (root-owned; the argv is built and tested in runner.py)
    transcript.jsonl, summary.json   written here

It starts the command exactly as given, reads its stream-json output line by line, uploads every line to the API as it arrives (the server needs the
run's real web search results to check cited sources while the run is still going), and writes the summary: exit code, duration, whether a usage
limit was hit, denied tool attempts, counts. If the API answers 423 (the manager was stopped) it stops the process. Nothing is retried after a
usage limit."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from jineeei.manager import transcript as T
except ImportError:  # installed beside transcript.py in /opt/jineeei-manager
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import transcript as T  # type: ignore[no-redef]

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STOPPED = 423


def _post(api: str, market: str, run_id: int, token: str, lines: list[str]) -> int:
    req = urllib.request.Request(f"{api.rstrip('/')}/api/manager/{market}/runs/{run_id}/events", data=json.dumps({"lines": lines}).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Jineeei-Action": "1", "X-Manager-Token": token})
    try:
        with _OPENER.open(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def run(run_dir: str | Path, trust_uid: int | None = 0, _post_fn=_post) -> dict:
    """Executes the run described by run_dir/run.json; returns (and writes) the summary. `trust_uid`: run.json must be owned by this uid (root),
    so a file the jmanager user could have rewritten is never run; None switches the check off (tests)."""
    d = Path(run_dir)
    spec_path = d / "run.json"
    if trust_uid is not None and os.stat(spec_path).st_uid != trust_uid:
        raise PermissionError(f"{spec_path} is not owned by uid {trust_uid}; refusing to run it")
    spec = json.loads(spec_path.read_text())
    argv, env = spec["argv"], {str(k): str(v) for k, v in spec["env"].items()}
    state = T.new_state()
    started = time.monotonic()
    summary: dict = {"run_id": spec["run_id"], "market": spec["market"], "exit_code": None, "killed": False, "timeout": False, "upload_failed": False,
                     "usage_limit": False, "stderr_tail": ""}  # fmt: skip
    err_path = d / "stderr.txt"
    with open(d / "transcript.jsonl", "w") as tf, open(err_path, "w") as ef:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=ef, env=env, text=True, bufsize=1, start_new_session=True,
                                cwd=str(d))  # fmt: skip

        def kill(why: str) -> None:
            summary[why] = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass

        timer = threading.Timer(float(spec.get("timeout_s", 1700)), kill, args=("timeout",))
        timer.daemon = True
        timer.start()
        try:
            for line in proc.stdout:
                line = T.strip_thinking(line.rstrip("\n")) + "\n"  # the model's thinking text never reaches the file, the upload, the page or Telegram
                tf.write(line if line.endswith("\n") else line + "\n")
                tf.flush()
                T.ingest(state, [line])
                code = _post_fn(spec["api"], spec["market"], spec["run_id"], spec["token"], [line])
                if code == STOPPED:
                    kill("killed")
                elif code != 200:
                    summary["upload_failed"] = True
            proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                kill("killed")
                proc.wait(timeout=20)
    summary["exit_code"] = proc.returncode
    tail = err_path.read_text(errors="replace")[-1500:]
    summary["stderr_tail"] = tail
    last_err = next((x for x in reversed(tail.strip().splitlines()) if x.strip()), "")
    summary["usage_limit"] = bool(state["limit_hit"] or (proc.returncode and not state.get("result") and T.is_limit(last_err)))
    tot = T.usage_totals(state)
    summary |= {"duration_s": round(time.monotonic() - started, 1), "turns": T.turns(state), "queries": state["queries"], "urls_n": len(state["urls"]),
                "denied": [{k: v for k, v in x.items() if k != "key"} for x in state["denied"]], "lines": state["lines"], "cost_usd": (state.get("result") or {}).get("total_cost_usd"),
                "result_subtype": (state.get("result") or {}).get("subtype"), "result_text": (state.get("result") or {}).get("text"), **tot}  # fmt: skip
    (d / "summary.json").write_text(json.dumps(summary, default=str))
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: exec_claude.py RUN_DIR")
    if not (Path(sys.argv[1]) / "run.json").exists():
        print("nothing to run: the prepare step blocked this run (see manager_runs)")
        sys.exit(0)
    out = run(sys.argv[1])
    sys.exit(0 if out["exit_code"] == 0 or out["usage_limit"] else 1)
