"""Server scripts must cope with a .env that systemd accepts but bash cannot `source`."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _envget(tmp_path, key, default=""):
    (tmp_path / "scripts").mkdir(exist_ok=True)
    (tmp_path / "scripts" / "lib_env.sh").write_text((ROOT / "scripts" / "lib_env.sh").read_text())
    out = subprocess.run(
        ["bash", "-c", f'APP_DIR="{tmp_path}"; . "$APP_DIR/scripts/lib_env.sh"; envget {key} {default}'],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout


def test_envget_reads_values_with_spaces_and_quotes(tmp_path):
    (tmp_path / ".env").write_text(
        "SEC_USER_AGENT=Jineeei research me@example.com\n"
        'BACKUP_COPY_TO="/mnt/c/Users/x y/OneDrive"\n'
        "BACKUP_KEEP_DAYS=7\nEMPTY=\n"
    )
    assert _envget(tmp_path, "BACKUP_COPY_TO") == "/mnt/c/Users/x y/OneDrive"
    assert _envget(tmp_path, "BACKUP_KEEP_DAYS", "14") == "7"
    assert _envget(tmp_path, "EMPTY", "fallback") == "fallback"
    assert _envget(tmp_path, "MISSING", "14") == "14"


def test_backup_scripts_do_not_source_env():
    for name in ("backup.sh", "backup_copy.sh", "research_access.sh"):
        text = (ROOT / "scripts" / name).read_text()
        assert '. "$APP_DIR/.env"' not in text, name


# ------------------------------------------------------------------ update.sh never restarts the job runner under a running job
def _wait(tmp_path, status_body, max_s=3, poll=1):
    """Runs scripts/wait_jobrunner.sh with a fake `jineeei jobs-running` (a shell snippet printing the running jobs, one per line)."""
    status = tmp_path / "status.sh"
    status.write_text("#!/bin/sh\n" + status_body + "\n")
    status.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin", "JOBRUNNER_STATUS_CMD": str(status), "WAIT_MAX_SECONDS": str(max_s), "WAIT_POLL_SECONDS": str(poll)}
    return subprocess.run(["bash", str(ROOT / "scripts" / "wait_jobrunner.sh")], capture_output=True, text=True, env=env, timeout=60, check=False)


def test_the_runner_is_restarted_at_once_when_idle(tmp_path):
    r = _wait(tmp_path, "true")
    assert r.returncode == 0 and "idle: restarting it now" in r.stdout


def test_the_wait_shows_what_runs_and_ends_when_the_job_finishes(tmp_path):
    flag = tmp_path / "count"
    flag.write_text("0")
    body = f'n=$(cat {flag}); echo $((n+1)) > {flag}; [ "$n" -lt 2 ] && echo "process-in (running 12 min)"; exit 0'
    r = _wait(tmp_path, body, max_s=30, poll=1)
    assert r.returncode == 0
    assert "waiting for the job runner to finish" in r.stdout and "process-in (running 12 min)" in r.stdout
    assert "job runner is idle now" in r.stdout and "for: process-in" in r.stdout  # it says what it waited for


def test_the_wait_gives_up_after_the_limit_and_says_the_job_is_queued_again(tmp_path):
    r = _wait(tmp_path, 'echo "pool-IN (running 3 min)"', max_s=2, poll=1)
    assert r.returncode == 0  # the script still lets update.sh restart the runner
    assert "gave up" in r.stdout and "pool-IN" in r.stdout and "queues that job again once" in r.stdout


def test_a_status_command_that_fails_is_treated_as_idle(tmp_path):
    r = _wait(tmp_path, "exit 1")
    assert r.returncode == 0 and "idle" in r.stdout


def test_update_sh_waits_before_it_restarts_the_runner():
    text = (ROOT / "scripts" / "update.sh").read_text()
    assert text.index("wait_jobrunner.sh") < text.index("systemctl restart jineeei-jobrunner.service")
    assert text.count("systemctl restart jineeei-jobrunner.service") == 1  # no other restart path that skips the wait
    assert "30 minutes" in text
