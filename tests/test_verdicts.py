"""Focus plan step 7: the verdict board. Each study's result becomes rows (verdict, numbers, what it changed); the studies run
in order, each in its own process; one that fails or is killed leaves a row and the others still run; the board shows the newest
good row per study and lane, warns when it is older than 30 days, and nothing is ever applied."""

import datetime as dt

import pytest
from fastapi.testclient import TestClient

from jineeei import cli, notify
from jineeei.research import verdicts
from jineeei.web import services
from jineeei.web.server import create_app

D = dt.date


@pytest.fixture
def db(conn, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    return conn


def fake_rows(study):
    def f(market, s):
        assert s == study
        return [verdicts.row(study, f"{study}:a", "Lane A", verdict="above", headline="h", numbers={"avg": 0.01}, changed="nothing changed"),
                verdicts.row(study, f"{study}:b", "Lane B", verdict="inside", headline="h2")]  # fmt: skip

    return f


# ----------------------------------------------------------------------------- the wording
def test_the_studies_own_wording_maps_to_four_verdicts():
    assert [verdicts.norm(x) for x in ("above luck", "below luck", "inside the luck band", "inside", "no clear effect", "risk", "too_few", None, "no verdict")] == [
        "above", "below", "inside", "inside", "inside", "below", "too_few", "too_few", "too_few"]  # fmt: skip
    assert verdicts.row("exit_study", "x", "X", verdict="above luck")["verdict"] == "above"
    assert verdicts.row("exit_study", "x", "X", verdict="confirmed")["verdict"] == "confirmed"
    assert list(verdicts.STUDIES) == verdicts.load_config()["steps"]  # the order of the board is the order of the config


# ----------------------------------------------------------------------------- study results to rows
def entry_result(variant="E0", ok=False):
    e0 = {"check": {"avg_trade": 0.004, "trades": 90, "verdict": "inside", "band": [-0.01, 0.0, 0.01]}}
    cells = {"E0": e0, "E1_3": {"check": {"avg_trade": 0.012, "trades": 80, "verdict": "above", "band": [-0.01, 0.0, 0.01]}}}
    pr = {"variant": variant, "candidate": "E1_3", "ok": ok, "reason": "beats E0 on the check period", "check": cells["E1_3"]["check"]}
    return {"ok": True, "check_window": ["2025-06-01", "2026-10-01"], "sets": [{"set": "ALL", "variants": cells}], "proposal": pr}


def test_entry_timing_row_says_what_it_would_change_and_that_it_needs_approval():
    (r,) = verdicts.rows_entry_timing("IN", entry_result("E1_3", ok=True))
    assert r["verdict"] == "above" and r["lane"] == "entry" and r["numbers"]["check_avg_trade"] == 0.012 and r["numbers"]["e0_check_avg_trade"] == 0.004
    assert "would set config/entry.toml to E1_3" in r["changed"] and "needs your approval" in r["changed"]
    (keep,) = verdicts.rows_entry_timing("IN", entry_result("E0", ok=False))
    assert keep["changed"].startswith("nothing") and keep["numbers"]["variant"] == "E1_3"
    (none,) = verdicts.rows_entry_timing("IN", {"ok": False, "reason": "no IN prices yet"})
    assert none["status"] == "skipped" and none["lane"] == "*" and "no IN prices" in none["headline"]


def pol(avg=0.01, monthly=0.01, n=60):
    return {"n": n, "avg": avg, "monthly": monthly, "hit": 0.5}


def hold_cell(monthly, n=40, p0=0.01, v0=0.02):
    return {"label": "sell at +5%, hold up to 6 months", "check": {"hold": {"n": n, "avg": 0.04, "hit": 0.8, "monthly": monthly, "worst5": -0.2, "under_avg": 9.0, "under_worst": 60, "still_under": 0.1},
                                                                  "p0": {"n": n, "monthly": p0}, "v0": {"n": n, "monthly": v0}}}  # fmt: skip


def exit_result(hold):
    return {"ok": True, "proposal": {"policy": None, "reason": "none"},
            "sets": {"pooled": {"bands": {"check": [-0.01, 0.0, 0.01]},
                                "policies": {"v0": {"verdict": "above", "check": pol()}, "p0": {"verdict": "inside", "check": pol(0.0, 0.005)}}, "hold": hold}}}  # fmt: skip


def test_exit_study_rows_include_p_hold_judged_against_p0_and_v0_on_the_same_entries():
    rows = verdicts.rows_exit_study("IN", exit_result({"phold_5_6m": hold_cell(0.03), "phold_2_3m": hold_cell(0.015)}), 30)
    by = {r["lane"]: r for r in rows}
    assert by["exits:v0"]["verdict"] == "above" and by["exits:v0"]["changed"].startswith("nothing")
    ph = by["exits:p_hold"]
    assert ph["verdict"] == "above" and ph["numbers"]["variant"] == "phold_5_6m" and ph["numbers"]["under_worst"] == 60  # the best variant, above both
    assert by["exits:p_hold"]["changed"].startswith("nothing: the thesis exit mode is your choice")
    mid = verdicts.rows_exit_study("IN", exit_result({"a": hold_cell(0.015)}), 30)[1]
    assert mid["verdict"] == "inside"  # between P0 and v0
    low = verdicts.rows_exit_study("IN", exit_result({"a": hold_cell(0.001)}), 30)[1]
    assert low["verdict"] == "below"
    few = verdicts.rows_exit_study("IN", exit_result({"a": hold_cell(0.05, n=12)}), 30)[1]
    assert few["verdict"] == "too_few" and "30" in few["headline"]


def test_exit_study_that_found_nothing_is_one_skipped_row():
    (r,) = verdicts.rows_exit_study("US", {"ok": False, "reason": "no US prices yet"}, 30)
    assert r["status"] == "skipped" and r["lane"] == "*"


def test_mover_model_row_carries_the_gate_and_never_approves():
    walk = {"ok": True, "best": "lgbm", "models": {"lgbm": {"hold": {"verdict": "above luck", "weeks": 30, "hit_rate": 0.4, "lift": 1.6, "net_mean": 0.01}}}}
    gate = {"passed": True, "checks": [{"name": "a", "ok": True}, {"name": "b", "ok": False}]}
    run = {"walk": walk, "gate": gate, "params": {"recipe": "mover_in_10"}}
    (r,) = verdicts.rows_mover_model("IN", {"ok": True, "recipe": "mover_in_10"}, run, approved=False)
    assert r["verdict"] == "above" and r["lane"] == "model:mover_in_10" and r["numbers"]["gate_passed"] and r["numbers"]["failed_checks"] == ["b"]
    assert "you can approve it in config/mover_model.toml (not applied)" in r["changed"]
    assert verdicts.rows_mover_model("IN", {"ok": True, "recipe": "mover_in_10"}, run, approved=True)[0]["changed"] == "already approved"
    failed = {"walk": {"ok": False, "reason": "not enough history"}, "gate": None, "params": {"recipe": "mover_in_10"}}
    (t,) = verdicts.rows_mover_model("IN", {"ok": True, "recipe": "mover_in_10"}, failed, approved=False)
    assert t["verdict"] == "too_few" and "not enough history" in t["headline"] and t["changed"].startswith("nothing")
    assert verdicts.rows_mover_model("IN", {"ok": False, "reason": "mover_daily is empty"}, None, approved=False)[0]["status"] == "skipped"


def cell(avg=0.02, n=60, verdict="above"):
    return {"check": {"n": n, "avg": avg, "win": 0.6, "band": [-0.01, 0, 0.01], "verdict": verdict}}


def test_results_study_rows_one_per_lane_plus_the_us_date_check():
    r = {"ok": True, "split": "2025-06-01", "runup": {"runup5": cell(), "runup10": cell(verdict="inside")},
         "after": {"drop": {"drifts": {"drift5": cell(verdict="below"), "drift20": cell()}}, "gain": {"drifts": {"drift5": cell(), "drift20": cell(verdict="inside")}}}}  # fmt: skip
    check = {"verdict": "not_confirmed", "headline": "too many look like the 10-Q", "n": 300, "earlier_share": 0.2}
    rows = verdicts.rows_results_study("US", r, check)
    lanes = {x["lane"]: x for x in rows}
    assert set(lanes) == {"results:runup5", "results:runup10", "results:drop:drift5", "results:drop:drift20", "results:gain:drift20", "results:us_date"}
    assert lanes["results:drop:drift5"]["verdict"] == "below" and lanes["results:gain:drift20"]["verdict"] == "inside"
    assert lanes["results:us_date"]["verdict"] == "not_confirmed" and "stays lead" in lanes["results:us_date"]["changed"]
    ok = verdicts.rows_results_study("US", r, {**check, "verdict": "confirmed"})[-1]
    assert "moved from lead to trusted by you" in ok["changed"] and "not applied" in ok["changed"]
    assert [x["lane"] for x in verdicts.rows_results_study("IN", r, None)][-1] != "results:us_date"


def test_new_listings_and_integrated_rows():
    r = {"rules": {"listing_breakout": {"events": 40, "check": {"n": 20, "avg": 0.03}, "band": [-0.02, 0, 0.02], "verdict": "above"}},
         "lockups": {"n": 50, "avg": -0.04, "share_down": 0.7, "verdict": "risk"}}  # fmt: skip
    rows = {x["lane"]: x for x in verdicts.rows_new_listings("IN", r)}
    assert rows["listing:listing_breakout"]["verdict"] == "above" and rows["listing:lockup"]["verdict"] == "below"
    (e,) = verdicts.rows_new_listings("IN", {"rules": {}, "lockups": {"n": 0}, "note": "No labelled new-listing days yet."})
    assert e["status"] == "skipped" and "No labelled" in e["headline"]
    g = {"status": "passed", "passed": True, "held_out_from": "2026-05-01", "checks": [{"name": "x", "ok": True}],
         "models": {"integrated": {"hold": {"verdict": "above luck", "weeks": 25, "hit_rate": 0.4, "net_mean": 0.01}}}}  # fmt: skip
    (i,) = verdicts.rows_integrated("IN", {"integrated": g})
    assert i["verdict"] == "above" and "waiting for your approval in config/recommended.toml" in i["changed"]
    assert verdicts.rows_integrated("IN", {})[0]["status"] == "skipped" and verdicts.rows_integrated("IN", None)[0]["status"] == "skipped"


# ----------------------------------------------------------------------------- the US earnings-date check
def put_us_quarters(conn, k, gap):
    """k stored quarters; each 10-Q is `gap` days after a stored results date (gap 0: the stored date is the 10-Q itself)."""
    for i in range(k):
        sym = f"S{i:03d}"
        pe = D(2025, 3, 31)
        avail = D(2025, 5, 12)
        conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, available_on, source) "
                     "VALUES ('US',%s,%s,TRUE,1,1,%s,'test')", (sym, pe, avail))  # fmt: skip
        conn.execute("INSERT INTO event_dates (market, symbol, event_date, kind, source) VALUES ('US',%s,%s,'results','sec_8k')", (sym, avail - dt.timedelta(days=gap)))
    conn.commit()


CFG = {"since_years": 3, "min_quarters": 100, "min_earlier_share": 0.6, "min_median_gap": 1}


def test_us_date_check_confirms_when_the_stored_dates_come_before_the_10q(conn):
    put_us_quarters(conn, 120, gap=14)
    r = verdicts.us_date_check(conn, CFG, today=D(2026, 11, 2))
    assert r["verdict"] == "confirmed" and r["n"] == 120 and r["earlier_share"] == 1.0 and r["median_gap_days"] == 14


def test_us_date_check_is_not_confirmed_when_the_dates_are_the_10q_and_too_few_below_the_minimum(conn):
    put_us_quarters(conn, 120, gap=0)
    r = verdicts.us_date_check(conn, CFG, today=D(2026, 11, 2))
    assert r["verdict"] == "not_confirmed" and r["same_day_share"] == 1.0 and "10-Q itself" in r["headline"]
    assert verdicts.us_date_check(conn, CFG | {"min_quarters": 500}, today=D(2026, 11, 2))["verdict"] == "too_few"
    assert verdicts.us_date_check(conn, CFG, today=D(2030, 1, 1))["verdict"] == "too_few"  # older than the window: not counted


# ----------------------------------------------------------------------------- running the board
def patch_steps(monkeypatch, fail=()):
    called = []

    def run_step(market, study):
        called.append(study)
        if study in fail:
            raise RuntimeError("boom")
        return fake_rows(study)(market, study)

    monkeypatch.setattr(verdicts, "run_step", run_step)
    return called


def test_run_goes_through_the_studies_in_order_and_stores_one_summary(db, monkeypatch):
    called = patch_steps(monkeypatch)
    lines = []
    res = verdicts.run("IN", own_process=False, out=lines.append)
    assert called == list(verdicts.STUDIES) and [s["study"] for s in res["steps"]] == called
    assert all(s["status"] == "ok" and s["rows"] == 2 for s in res["steps"]) and len(lines) == len(verdicts.STUDIES)
    n = db.execute("SELECT count(*) FROM verdict_rows WHERE run_id = %s", (res["run_id"],)).fetchone()[0]
    assert n == 2 * len(verdicts.STUDIES)
    steps, summary, fin = db.execute("SELECT steps, summary, finished_at FROM verdict_runs WHERE id = %s", (res["run_id"],)).fetchone()
    assert len(steps) == len(verdicts.STUDIES) and fin is not None and "Nothing here is applied" in summary
    assert "above" in summary and "entry_timing:a" in summary


def test_a_failing_study_leaves_a_failed_row_and_the_others_still_run(db, monkeypatch):
    called = patch_steps(monkeypatch, fail=("exit_study",))
    res = verdicts.run("IN", own_process=False, out=lambda *_: None)
    assert called == list(verdicts.STUDIES)
    st = {s["study"]: s["status"] for s in res["steps"]}
    assert st["exit_study"] == "failed" and st["mover_model"] == "ok" and st["integrated_gate"] == "ok"
    r = db.execute("SELECT status, headline FROM verdict_rows WHERE study = 'exit_study'").fetchall()
    assert r == [("failed", "RuntimeError: boom")]
    assert "Did not finish: Exit study" in res["summary"]


def test_a_study_killed_for_memory_is_recorded_and_notified_and_the_next_one_runs(db, monkeypatch):
    sent, procs = [], []
    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)

    class P:
        def __init__(self, code):
            self.returncode = code

    def fake(argv, check=False):
        procs.append(argv)
        study = argv[argv.index("--study") + 1]
        if study == "mover_model":
            return P(-9)
        if study == "results_study":
            return P(1)  # failed before it stored anything
        if study == "new_listings":  # a child stores its own rows
            with verdicts.connect() as c:
                verdicts.store(c, int(argv[argv.index("--run-id") + 1]), "IN", [verdicts.row(study, "listing:x", "X", verdict="inside")])
        return P(0)

    monkeypatch.setattr(verdicts.subprocess, "run", fake)
    res = verdicts.run("IN", own_process=True, out=lambda *_: None)
    assert len(procs) == len(verdicts.STUDIES) and procs[0][1:4] == ["-m", "jineeei.cli", "verdicts-step"] and "--run-id" in procs[0]
    got = dict(db.execute("SELECT study, status FROM verdict_rows").fetchall())
    assert got["mover_model"] == "killed" and got["results_study"] == "failed" and got["new_listings"] == "ok"
    assert len(sent) == 1 and "mover_model" in sent[0] and "out of memory" in sent[0]
    assert {s["study"]: s["status"] for s in res["steps"]}["mover_model"] == "failed"


def test_run_step_on_an_empty_database_gives_skipped_rows_not_errors(db):
    for study in ("entry_timing", "exit_study", "mover_model"):
        rows = verdicts.run_step("IN", study)
        assert rows and all(r["status"] == "skipped" and r["lane"] == "*" for r in rows), study
    (g,) = verdicts.run_step("IN", "integrated_gate")
    assert g["status"] == "skipped"


# ----------------------------------------------------------------------------- the board
def put_row(conn, study, lane, *, ran_at, status="ok", verdict="above", run_id=None, headline="h"):
    conn.execute("INSERT INTO verdict_rows (run_id, market, study, lane, label, status, verdict, headline, numbers, changed, link, ran_at) "
                 "VALUES (%s,'IN',%s,%s,%s,%s,%s,%s,'{}'::jsonb,'nothing','recommended:',%s)", (run_id, study, lane, lane.title(), status, verdict, headline, ran_at))  # fmt: skip
    conn.commit()


def at_day(d):
    return dt.datetime.combine(d, dt.time(8, 0), tzinfo=dt.UTC)


def test_the_board_shows_the_newest_good_run_per_study_and_marks_old_ones_stale(db):
    today = D(2026, 11, 2)
    rid = lambda: db.execute("INSERT INTO verdict_runs (market) VALUES ('IN') RETURNING id").fetchone()[0]
    old, new = rid(), rid()
    put_row(db, "entry_timing", "entry", ran_at=at_day(D(2026, 9, 1)), run_id=old, verdict="inside")
    put_row(db, "entry_timing", "entry", ran_at=at_day(D(2026, 10, 30)), run_id=new, verdict="above")
    put_row(db, "exit_study", "exits:v0", ran_at=at_day(D(2026, 9, 1)), run_id=old)
    put_row(db, "exit_study", "exits:p_hold", ran_at=at_day(D(2026, 9, 1)), run_id=old)
    b = verdicts.board(db, "IN", today)
    by = {s["study"]: s for s in b["studies"]}
    assert [s["study"] for s in b["studies"]] == list(verdicts.STUDIES)
    assert [(r["verdict"], r["age_days"], r["stale"]) for r in by["entry_timing"]["rows"]] == [("above", 3, False)]
    assert {r["lane"] for r in by["exit_study"]["rows"]} == {"exits:v0", "exits:p_hold"} and all(r["stale"] and r["age_days"] == 62 for r in by["exit_study"]["rows"])
    assert by["exit_study"]["stale"] and by["mover_model"]["never"] and by["mover_model"]["rows"] == []
    assert b["any_stale"] and b["stale_days"] == 30


def test_a_failed_attempt_after_a_good_run_is_shown_next_to_the_old_rows(db):
    put_row(db, "mover_model", "model:mover_in_10", ran_at=at_day(D(2026, 10, 20)), verdict="inside")
    put_row(db, "mover_model", "*", ran_at=at_day(D(2026, 10, 30)), status="killed", verdict=None, headline="killed by the system")
    s = {x["study"]: x for x in verdicts.board(db, "IN", D(2026, 11, 2))["studies"]}["mover_model"]
    assert [r["lane"] for r in s["rows"]] == ["model:mover_in_10"] and s["attempt"]["status"] == "killed" and s["attempt"]["age_days"] == 3
    # a good run after it clears the attempt
    put_row(db, "mover_model", "model:mover_in_10", ran_at=at_day(D(2026, 11, 1)), verdict="above")
    s = {x["study"]: x for x in verdicts.board(db, "IN", D(2026, 11, 2))["studies"]}["mover_model"]
    assert s["attempt"] is None and s["rows"][0]["verdict"] == "above"


def test_a_lane_that_the_newest_run_no_longer_produces_is_dropped(db):
    a, b = (db.execute("INSERT INTO verdict_runs (market) VALUES ('IN') RETURNING id").fetchone()[0] for _ in range(2))
    put_row(db, "results_study", "results:runup5", ran_at=at_day(D(2026, 10, 1)), run_id=a)
    put_row(db, "results_study", "results:runup10", ran_at=at_day(D(2026, 10, 1)), run_id=a)
    put_row(db, "results_study", "results:runup5", ran_at=at_day(D(2026, 10, 20)), run_id=b)
    s = {x["study"]: x for x in verdicts.board(db, "IN", D(2026, 11, 2))["studies"]}["results_study"]
    assert [r["lane"] for r in s["rows"]] == ["results:runup5"]


# ----------------------------------------------------------------------------- the CLI and the API
def test_cli_runs_the_board_prints_the_summary_and_a_failure_gives_exit_code_1(db, monkeypatch, capsys):
    patch_steps(monkeypatch, fail=("new_listings",))
    rc = cli.main(["verdicts", "--market", "IN"])
    out = capsys.readouterr().out
    assert rc == 1 and "Verdicts · IN" in out and "Did not finish: New listings" in out and "Entry timing" in out
    assert db.execute("SELECT count(*) FROM verdict_runs WHERE finished_at IS NOT NULL").fetchone()[0] == 1
    called = patch_steps(monkeypatch)
    assert cli.main(["verdicts", "--market", "US", "--study", "exit_study"]) == 0 and called == ["exit_study"]


def test_the_step_command_stores_rows_for_its_own_study(db, monkeypatch, capsys):
    patch_steps(monkeypatch)
    assert cli.main(["verdicts-step", "--market", "IN", "--study", "entry_timing"]) == 0
    assert "2 rows" in capsys.readouterr().out
    assert db.execute("SELECT count(*) FROM verdict_rows WHERE study = 'entry_timing' AND run_id IS NULL").fetchone()[0] == 2


def test_api_returns_the_board(db, monkeypatch):
    patch_steps(monkeypatch)
    verdicts.run("IN", own_process=False, out=lambda *_: None)
    api = TestClient(create_app())
    j = api.get("/api/research/verdicts/IN").json()
    assert [s["study"] for s in j["studies"]] == list(verdicts.STUDIES) and j["stale_days"] == 30 and not j["any_stale"]
    assert j["studies"][0]["rows"][0]["lane"] == "entry_timing:a" and j["studies"][0]["rows"][0]["age_days"] == 0
    us = api.get("/api/research/verdicts/US").json()
    assert us["any_stale"] and all(s["never"] for s in us["studies"])
