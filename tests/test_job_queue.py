"""The dashboard never computes: Run queues a row, the separate job-runner process takes them one at a time; Research tabs read the last stored run."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jineeei import jobqueue
from jineeei.web import services, studies
from jineeei.web.jobs import QueueRunner
from jineeei.web.server import create_app

ROOT = Path(__file__).resolve().parent.parent


def _fake_python(tmp_path, body):
    """A stand-in for `python -m jineeei.cli <argv>`: the runner starts [python, '-m', 'jineeei.cli', *argv]."""
    script = tmp_path / "fakepy.sh"
    script.write_text("#!/bin/sh\n" + body + "\n")
    script.chmod(0o755)
    return str(script)


# ------------------------------------------------------------------ the queue
def test_enqueue_whitelist_and_dedupe(conn):
    with pytest.raises(KeyError):
        jobqueue.enqueue(conn, "rm -rf")
    with pytest.raises(KeyError):
        jobqueue.enqueue(conn, "study:nope", {"market": "IN"})
    with pytest.raises(KeyError):
        jobqueue.enqueue(conn, "study:nowcast", {"market": "US"})  # India only
    a = jobqueue.enqueue(conn, "check-gaps")
    b = jobqueue.enqueue(conn, "check-gaps")
    assert a["id"] == b["id"] and a["status"] == "queued"  # no second copy while one is queued
    s1 = jobqueue.enqueue(conn, "study:movers", {"market": "IN", "params": {"years": 3}})
    s2 = jobqueue.enqueue(conn, "study:movers", {"market": "IN", "params": {"years": 3}})
    s3 = jobqueue.enqueue(conn, "study:movers", {"market": "US", "params": {"years": 3}})
    assert s1["id"] == s2["id"] != s3["id"]


def test_claim_runs_in_order_one_at_a_time_and_a_failure_cancels_the_chain(conn, tmp_path):
    chain = jobqueue.enqueue_chain(conn, ["check-gaps", "collect-in", "process-in"])
    assert chain["state"] == "running" and chain["jobs"] == ["check-gaps", "collect-in", "process-in"]
    py = _fake_python(tmp_path, 'case "$3 $4" in *collect*) echo boom; exit 1;; *) echo "ran $3 $4";; esac')
    assert jobqueue.run_next(conn, py) == "ok"  # first
    assert jobqueue.run_next(conn, py) == "failed"  # second fails
    assert jobqueue.run_next(conn, py) is None  # the third was cancelled, nothing left
    c = next(x for x in jobqueue.chains(conn) if x["id"] == chain["id"])
    assert c["state"] == "stopped" and c["stopped_at"] == "collect-in"
    assert [d["status"] for d in c["done"]] == ["ok", "failed"]
    rows = {r["name"]: r for r in jobqueue.listing(conn)}
    assert rows["process-in"]["status"] == "cancelled" and "boom" in " ".join(rows["collect-in"]["log"])


def test_only_one_runs_at_a_time(conn):
    jobqueue.enqueue(conn, "check-gaps")
    jobqueue.enqueue(conn, "collect-in")
    first = jobqueue.claim(conn)
    assert first is not None
    # the runner holds the advisory lock and runs jobs in turn: until the first row is finished, claim() would hand out the next one, so serve() never claims twice
    # at once; a second runner process cannot start at all (see test_second_runner_exits)
    assert [r["status"] for r in jobqueue.busy(conn)] == ["running", "queued"]


def test_second_runner_exits(conn):
    import psycopg

    other = psycopg.connect(conn.test_url)
    try:
        assert other.execute("SELECT pg_try_advisory_lock(%s)", (jobqueue.LOCK_KEY,)).fetchone()[0]
        assert jobqueue.serve(lambda: psycopg.connect(conn.test_url), once=True) == 1
    finally:
        other.close()
    assert jobqueue.serve(lambda: psycopg.connect(conn.test_url), once=True) == 0  # lock free again, empty queue


def test_recover_puts_a_dead_runners_job_back_once_then_fails_it_and_cancels_its_chain(conn):
    jobqueue.enqueue_chain(conn, ["collect-in", "process-in"])
    jobqueue.claim(conn)  # the runner is stopped (an update) while it runs
    assert jobqueue.recover(conn) == 1
    st = [r["status"] for r in sorted(jobqueue.listing(conn), key=lambda r: r["seq"])]
    assert st == ["queued", "queued"]  # queued again once, the chain is untouched
    first = jobqueue.claim(conn)
    assert first[1] == "collect-in"  # first in line again
    assert jobqueue.recover(conn) == 1  # it dies a second time: no second retry
    st = [r["status"] for r in sorted(jobqueue.listing(conn), key=lambda r: r["seq"])]
    assert st == ["failed", "cancelled"]
    assert "stopped" in jobqueue.listing(conn)[1]["summary"]
    assert "already retried" in " ".join(jobqueue.get(conn, int(first[0]))["log"])


def test_refuses_a_name_that_is_no_longer_whitelisted(conn, tmp_path):
    conn.execute("INSERT INTO job_queue (name) VALUES ('rm -rf /')")
    conn.commit()
    assert jobqueue.run_next(conn, _fake_python(tmp_path, "echo should not run")) == "failed"
    assert "refused" in jobqueue.listing(conn)[0]["log"][0]


def test_log_has_no_secrets(conn, tmp_path):
    jobqueue.enqueue(conn, "check-gaps")
    py = _fake_python(tmp_path, "echo postgresql://u:hunter2secret@db/x")
    jobqueue.run_next(conn, py)
    assert "hunter2secret" not in " ".join(jobqueue.listing(conn)[0]["log"])


def test_queue_runner_only_inserts(conn):
    r = QueueRunner(connect=lambda: __import__("psycopg").connect(conn.test_url))
    j = r.start("check-gaps")
    assert j["status"] == "queued" and r.list()[0]["id"] == j["id"]
    with pytest.raises(KeyError):
        r.start("bogus")
    ch = r.queue(["collect-in", "process-in"])
    assert ch["state"] == "running" and r.queues_list()[0]["id"] == ch["id"]
    with pytest.raises(KeyError):
        r.queue(["collect-in", "study:movers"])


# ------------------------------------------------------------------ studies are stored, the page only reads
@pytest.fixture
def api(conn, monkeypatch):
    from synthetic import populate

    populate(conn, n_in=12, n_us=12)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    return TestClient(create_app())


H = {"x-jineeei-action": "1", "origin": "http://localhost:8080"}


def test_page_never_computes_and_run_queues(api, conn, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the web process computed a study")

    for fn in ("event_study", "movers_study", "entry_timing_study", "results_view", "strong_view", "nowcast_view"):
        monkeypatch.setattr(services, fn, boom)
    r = api.get("/api/research/event-study/US?years=2&vol=1.5&horizon=10")
    assert r.status_code == 409 and r.json()["code"] == "no_data"
    run = r.json()["run"]
    assert run["kind"] == "event-study" and run["market"] == "US" and run["params"]["years"] == 2
    j = api.post("/api/studies/run", json=run | {"kind": "event-study"}, headers=H).json()
    assert j["status"] == "queued" and j["name"] == "study:event-study"
    again = api.post("/api/studies/run", json=run, headers=H).json()
    assert again["id"] == j["id"]  # one copy at a time
    assert api.get(f"/api/jobs/{j['id']}").json()["status"] == "queued"
    assert api.post("/api/studies/run", json=run).status_code == 403  # the action header, like every write
    assert api.post("/api/studies/run", json={"kind": "bogus", "market": "US", "params": {}}, headers=H).status_code == 422
    assert api.post("/api/studies/run", json=run | {"params": {"nope": 1}}, headers=H).status_code == 422


def test_run_and_store_keeps_three_and_the_page_reads_the_latest(api, conn, monkeypatch):
    from studyhelp import store

    for _ in range(4):
        out = store(conn, "event-study", "US", years=2, vol=1, horizon=5)
        assert out["ok"]
    n = conn.execute("SELECT count(*) FROM study_runs WHERE kind = 'event-study'").fetchone()[0]
    assert n == 3
    d = api.get("/api/research/event-study/US?years=2&vol=1&horizon=5").json()
    assert d["status"] in ("ok", "too_few") and d["stored"]["computed_at"] and d["stored"]["seconds"] is not None
    # other parameters have no run
    assert api.get("/api/research/event-study/US?years=2&vol=1&horizon=6").status_code == 409


def test_a_run_that_found_nothing_is_stored_with_its_reason(api, conn):
    from studyhelp import store

    out = store(conn, "movers", "US", years=3)  # 12 stocks: too few start days
    assert not out["ok"] and "start days" in out["error"]
    r = api.get("/api/research/movers/US?years=3")
    assert r.status_code == 409 and "start days" in r.json()["error"] and r.json()["run"]["kind"] == "movers"


def test_normalise_gives_one_key_per_setting():
    a = studies.normalise("event-study", "IN", {"deliv": 30, "years": "2"})
    b = studies.normalise("event-study", "IN", {"years": 2.0, "deliv": 30.0})
    assert a == b and studies.key_of(a) == studies.key_of(b) and a["deliv"] == 30.0
    with pytest.raises(studies.UnknownStudy):
        studies.normalise("results", "IN", {"growth": 1})
    with pytest.raises(studies.UnknownStudy):
        studies.normalise("nowcast", "US", {})


def test_study_run_cli_stores(conn, monkeypatch, capsys):
    from synthetic import populate

    from jineeei.cli import main

    populate(conn, n_in=12, n_us=12)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    assert main(["study-run", "--kind", "event-study", "--market", "US", "--params", '{"years": 2, "vol": 1, "horizon": 5}']) == 0
    assert "event-study US" in capsys.readouterr().out
    assert conn.execute("SELECT count(*) FROM study_runs").fetchone()[0] == 1


# ------------------------------------------------------------------ caps and deployment text
def test_web_cache_is_lru_and_capped():
    c = services.Cache(max_items=3)
    for i in range(3):
        c.get((f"n{i}", 1), lambda i=i: i)
    c.get(("n0", 1), lambda: "rebuilt")  # touching n0 makes n1 the least recently used
    c.get(("n3", 1), lambda: 3)
    assert len(c) == 3
    assert c.get(("n0", 1), lambda: "rebuilt") == 0 and c.get(("n1", 1), lambda: "rebuilt") == "rebuilt"
    c.get(("n0", 2), lambda: "new key")  # a changed key replaces the old one of the same name
    assert sum(1 for k in c._d if k[0] == "n0") == 1


def test_systemd_and_compose_limits():
    web = (ROOT / "deploy/systemd/jineeei-web.service").read_text()
    assert re.search(r"^MemoryMax=3G$", web, re.MULTILINE) and re.search(r"^Restart=on-failure$", web, re.MULTILINE)
    runner = (ROOT / "deploy/systemd/jineeei-jobrunner.service").read_text()
    assert "job-runner" in runner and "Restart=" in runner
    compose = (ROOT / "docker-compose.yml").read_text()
    assert 'shm_size: "1g"' in compose and "max_parallel_workers_per_gather=1" in compose
    ps1 = (ROOT / "scripts/windows/setup-windows.ps1").read_text()
    assert '$WslMemory = "16GB"' in ps1 and '$WslSwap = "8GB"' in ps1
    assert "wslconfig" in (ROOT / "README.md").read_text().lower() and "swap" in (ROOT / "README.md").read_text()
    for f in ("scripts/setup_server.sh", "scripts/update.sh"):
        assert "jineeei-jobrunner" in (ROOT / f).read_text()


def test_web_process_imports_no_study_compute():
    """The web server module may import services (read endpoints) but must not call the study functions itself."""
    src = (ROOT / "src/jineeei/web/server.py").read_text()
    assert not re.search(r"services\.(event_study|movers_study|entry_timing_study|results_view|strong_view|nowcast_view)\(", src)


def test_send_movers_picks_to_paper_needs_a_stored_run(conn, monkeypatch):
    from synthetic import populate

    populate(conn, n_in=12, n_us=12)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setattr(services, "movers_study", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed in the web process")))
    r = TestClient(create_app()).post("/api/paper/IN/from-study", json={"years": 3}, headers=H)
    assert r.status_code == 409 and r.json()["code"] == "no_data" and r.json()["run"]["kind"] == "movers"


def test_frontend_guards_navigation_and_queues_runs():
    js = (ROOT / "src/jineeei/web/static/app.js").read_text()
    assert "newPage()" in js and "pageSignal" in js and "inflightGets" in js  # late answers are dropped, one request per page
    assert re.search(r"clearTimers\(\);[^\n]*charts\.clear\(\); newPage\(\);", js)  # live pages also bump window._liveGen in between
    assert "/api/studies/run" in js and js.count("readStudy(") >= 7  # the six tabs read the stored run; Run queues it
    assert not re.search(r"api\(`/api/research/(event-study|movers|entry-timing|results|strong-results|nowcast)/", js)  # none without readStudy


def test_running_lists_what_the_runner_is_busy_with(conn):
    jobqueue.enqueue(conn, "process-in")
    jobqueue.enqueue(conn, "check-gaps")
    assert jobqueue.running(conn) == []
    jobqueue.claim(conn)
    r = jobqueue.running(conn)
    assert [x["name"] for x in r] == ["process-in"] and r[0]["minutes"] == 0 and "India" in r[0]["label"]


def test_jobs_running_command_prints_one_line_per_running_job(conn, capsys, monkeypatch):
    from jineeei import cli

    monkeypatch.setattr(cli, "connect", lambda *a, **k: __import__("psycopg").connect(conn.test_url))
    assert cli.cmd_jobs_running(None) == 0 and capsys.readouterr().out == ""
    jobqueue.enqueue(conn, "process-us")
    jobqueue.claim(conn)
    assert cli.cmd_jobs_running(None) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("US: process data") and out.endswith("(running 0 min)")
