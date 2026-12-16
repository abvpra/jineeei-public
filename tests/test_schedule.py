"""Collection (data gathering) and processing run as separate jobs at separate times."""

import argparse
import re
from pathlib import Path

import pytest

from jineeei import cli

UNITS = Path(__file__).parent.parent / "deploy" / "systemd"
GATHER = {"cmd_reference_nifty", "cmd_nse_eod", "cmd_nse_fiidii", "cmd_nse_corp_actions", "cmd_universe",
          "cmd_news", "cmd_check_gaps", "cmd_us_reference", "cmd_us_eod", "cmd_us_events", "cmd_us_vix", "cmd_new_listings"}  # fmt: skip
PROCESS = {"cmd_marks", "cmd_paper", "cmd_predict_eval", "cmd_features", "cmd_pool", "cmd_signals",
           "cmd_baskets", "cmd_predictions_score", "_trades_nightly", "_groww_nightly"}  # fmt: skip


@pytest.fixture
def calls(monkeypatch):
    seen: list[str] = []
    for name in GATHER | PROCESS:
        monkeypatch.setattr(cli, name, lambda a, _n=name: seen.append(_n) or 0)
    monkeypatch.setattr(cli, "_us_listing_stale", lambda conn: True)
    monkeypatch.setattr(cli, "connect", lambda *a, **k: _Conn())
    return seen


class _Conn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("m", ["in", "us"])
def test_collect_only_gathers_process_only_processes(calls, m):
    args = argparse.Namespace(notify_ok=False)
    assert getattr(cli, f"cmd_collect_{m}")(args) == 0
    got, calls[:] = set(calls), []
    assert got and got <= GATHER and "cmd_check_gaps" in got and "cmd_news" in got
    assert getattr(cli, f"cmd_process_{m}")(args) == 0
    got, calls[:] = set(calls), []
    assert (
        got and got <= PROCESS and {"cmd_marks", "cmd_features", "cmd_pool", "cmd_signals"} <= got
    )
    getattr(cli, f"cmd_daily_{m}")(args)  # the full refresh does both halves
    assert {"cmd_nse_eod" if m == "in" else "cmd_us_eod", "cmd_marks", "cmd_pool"} <= set(calls)


def test_a_failing_half_reports_failure(calls, monkeypatch):
    monkeypatch.setattr(cli, "cmd_marks", lambda a: 1)
    assert cli.cmd_process_in(argparse.Namespace(notify_ok=False)) == 1


def test_commands_exist():
    p = cli.build_parser()
    for c in ("collect-in", "process-in", "collect-us", "process-us", "daily-in", "daily-us"):
        assert p.parse_args([c]).fn


def _times(name: str) -> list[str]:
    return re.findall(r"OnCalendar=(.+)", (UNITS / name).read_text())


def test_timers_run_at_the_agreed_ist_times():
    assert _times("jineeei-in-collect.timer")[0] == "Mon..Fri 18:00 Asia/Kolkata"
    assert _times("jineeei-in-process.timer")[0] == "Mon..Fri 19:00 Asia/Kolkata"
    assert _times("jineeei-us-collect.timer")[0] == "Tue..Sat 06:00 Asia/Kolkata"
    assert _times("jineeei-us-process.timer")[0] == "Tue..Sat 07:00 Asia/Kolkata"
    for m in ("in", "us"):  # same lock, so processing waits for a collection still running
        for kind in ("collect", "process"):
            svc = (UNITS / f"jineeei-{m}-{kind}.service").read_text()
            assert (
                f"flock /var/lib/jineeei/{m}.lock /opt/jineeei/.venv/bin/jineeei {kind}-{m}" in svc
            )
    assert not (UNITS / "jineeei-in.timer").exists() and not (UNITS / "jineeei-us.timer").exists()


def test_heavy_step_runs_in_its_own_process_and_a_kill_is_reported(monkeypatch, capsys):
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setenv("JINEEEI_STEP_PROCESSES", "1")
    sent = []
    monkeypatch.setattr(cli.notify, "send", lambda m: sent.append(m))
    ran = []
    assert cli._own_process("step", lambda a: ran.append(a) or 0, None, ["features", "--help"]) == 0
    assert not ran  # it did not run in this process
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=-9))
    assert cli._own_process("features US", lambda a: 0, None, ["features"]) == 1
    out = capsys.readouterr().out
    assert "out of memory" in out and "still run" in out and sent
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    assert cli._own_process("pool US", lambda a: 0, None, ["pool"]) == 0
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    assert cli._own_process("pool US", lambda a: 0, None, ["pool"]) == 1


def test_trades_step_is_last_and_never_fails_processing(calls, monkeypatch):
    for m in ("in", "us"):
        assert getattr(cli, f"cmd_process_{m}")(argparse.Namespace(notify_ok=False)) == 0
        assert calls[-1] == "_trades_nightly"  # after every data step
        calls[:] = []
    # a crash inside the trades step is reported but the processing result is untouched
    monkeypatch.undo()
    sent = []
    monkeypatch.setattr(cli.notify, "send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(
        cli, "connect", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db down"))
    )
    assert cli._trades_nightly("IN") == 0
    assert sent and "trades step IN failed" in sent[0]


def _times_on_friday(unit: str, tz: str) -> list[str]:
    """What systemd would run on Fri 30 Oct 2026, as local HH:MM (needs systemd-analyze). The base time is fixed so the test does not depend on today's date."""
    import os
    import shutil
    import subprocess

    if not shutil.which("systemd-analyze"):
        pytest.skip("systemd-analyze not installed")
    out = set()
    for spec in _times(unit):
        text = subprocess.run(["systemd-analyze", "calendar", "--base-time=2026-10-30", "--iterations=400", spec], capture_output=True, text=True,
                              env={**os.environ, "TZ": tz}, check=True).stdout  # fmt: skip
        out |= set(
            re.findall(r"(?:Next elapse|Iteration #\d+): Fri 2026-10-30 (\d\d:\d\d):00", text)
        )
    return sorted(out)


def test_trades_watch_runs_every_15_minutes_while_the_market_is_open():
    def quarter(a: str, b: str) -> list[str]:
        h, m = map(int, a.split(":"))
        end = tuple(map(int, b.split(":")))
        res = []
        while (h, m) <= end:
            res.append(f"{h:02d}:{m:02d}")
            m += 15
            h, m = h + m // 60, m % 60
        return res

    assert _times_on_friday("jineeei-trades-watch-in.timer", "Asia/Kolkata") == quarter(
        "09:15", "15:30"
    )
    # US: in New York time, so the daylight-saving switch moves nothing; the command exits at once when closed
    assert _times_on_friday("jineeei-trades-watch-us.timer", "America/New_York") == quarter(
        "09:30", "16:00"
    )


def test_trades_morning_reminders_and_unit_files():
    assert _times("jineeei-trades-morning-in.timer") == ["Mon..Fri 08:45 Asia/Kolkata"]
    assert _times("jineeei-trades-morning-us.timer") == [
        "Mon..Fri 08:30 America/New_York"
    ]  # an hour before 09:30
    for kind, cmd in (("watch", "trades-watch"), ("morning", "trades-morning")):
        for m in ("in", "us"):
            svc = (UNITS / f"jineeei-trades-{kind}-{m}.service").read_text()
            assert f"/opt/jineeei/.venv/bin/jineeei {cmd} --market {m.upper()}" in svc
            assert "flock" not in svc  # a price check never waits for a data job
            assert "Persistent=true" not in (UNITS / f"jineeei-trades-{kind}-{m}.timer").read_text()
    update = (UNITS.parent.parent / "scripts" / "update.sh").read_text()
    for m in ("in", "us"):
        for kind in ("watch", "morning"):
            assert f"jineeei-trades-{kind}-{m}.timer" in update


def test_trades_commands_exist():
    p = cli.build_parser()
    assert (
        p.parse_args(["trades"]).notify is True
        and p.parse_args(["trades", "--no-notify"]).notify is False
    )
    assert p.parse_args(["trades", "--market", "US"]).market == "US"
    assert (
        p.parse_args(["trades-watch", "--market", "IN"]).fn
        and p.parse_args(["trades-morning", "--market", "US"]).fn
    )
