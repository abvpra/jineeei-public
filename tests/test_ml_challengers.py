"""ML challengers (step 5, part C1): TabICL / TabPFN judged on the mover model's walk-forward, REPORT ONLY.
Fake adapters stand in for the packages (no torch, no tabicl, no tabpfn); the real sampling, imputation, folds and verdicts run."""

import json
import logging
from typing import ClassVar

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_mover_model import _table

from jineeei.research import challengers as ch
from jineeei.research import mover_model as mm
from jineeei.research import pool_eval
from jineeei.web import services
from jineeei.web.server import create_app

TOKEN = "tpf-SECRET-4f9a1c"  # gitleaks:allow (fake value: tests that secrets are redacted)


def _cfg():
    cfg = mm.load_config()
    cfg["lgbm"] = cfg["lgbm"] | {"rounds": 60, "min_leaf": 50}
    cfg["challengers"] = cfg["challengers"] | {"tabicl_rows": 700, "tabpfn_rows": 300}
    return cfg


class FakeIcl(ch._Capped):
    """The real sampling and imputation around a logistic model; the batch each fit / predict really saw is kept for the tests."""

    name, cap_key = "tabicl", "tabicl_rows"
    seen: ClassVar[list] = []

    def _fit(self, X, y):
        assert np.isfinite(X).all()
        FakeIcl.seen.append(("fit", X.copy()))
        self.m = pool_eval.Logit().fit(X, y.astype(float))

    def _predict(self, X):
        assert np.isfinite(X).all()
        FakeIcl.seen.append(("predict", X.copy()))
        return self.m.predict(X)


class FakePfn(FakeIcl):
    name, cap_key = "tabpfn", "tabpfn_rows"


class BrokenPfn(FakeIcl):
    def _fit(self, X, y):
        raise RuntimeError(f"401 from the server for token {TOKEN}")


class FakeConn:
    """Enough of a connection for `challengers.run` (the table is monkeypatched in); keeps what was inserted."""

    def __init__(self):
        self.adapters = type("A", (), {"register_loader": staticmethod(lambda *a: None)})()
        self.inserted, self.commits = [], 0

    def execute(self, sql, params=()):
        assert sql.startswith("INSERT INTO ml_challenger_runs"), sql  # the only write there is
        self.inserted.append(params)
        return type("R", (), {"fetchone": staticmethod(lambda: (7,))})()

    def commit(self):
        self.commits += 1


@pytest.fixture
def table(monkeypatch):
    t = _table(weeks=200, n=40, seed=3)
    monkeypatch.setattr(mm, "load_table", lambda *a, **k: t)
    return t


@pytest.fixture
def fakes(monkeypatch):
    FakeIcl.seen = []
    monkeypatch.setattr(ch, "TabIcl", FakeIcl)
    monkeypatch.setattr(ch, "TabPfn", FakePfn)
    monkeypatch.setattr(ch, "_has_module", lambda name: True)
    monkeypatch.setenv(ch.TOKEN_ENV, TOKEN)


@pytest.fixture
def no_writes(monkeypatch):
    """Report only: nothing of the mover model's own output is written by a challenger run."""
    def boom(*a, **k):
        raise AssertionError("a challenger run wrote to signals / picks / the paper shadow")

    monkeypatch.setattr(mm.signals, "write", boom)
    for fn in ("score_latest", "paper_shadow", "evaluate_picks", "run"):
        if hasattr(mm, fn):
            monkeypatch.setattr(mm, fn, boom)


def test_mover_evaluate_is_the_same_with_and_without_challengers(table, fakes, no_writes):
    cfg = _cfg()
    before, _ = mm.evaluate(table, 10, cfg)
    r = ch.run(FakeConn(), "IN", 10, cfg=cfg)
    after, _ = mm.evaluate(table, 10, cfg)
    assert r["ok"] and set(r["record"]["models"]) >= {"logistic", "tabicl", "tabpfn"}
    assert before["best"] == after["best"] and before["gate"] == after["gate"]
    assert before["models"] == after["models"] and before["baselines"] == after["baselines"]
    assert set(after["models"]) == {*mm.factories(cfg), "ensemble"}  # no challenger joined the ensemble or the choice
    assert "best" not in r["record"] and "gate" not in r["record"] and r["record"]["report_only"] is True


def test_missing_package_and_missing_token_are_listed_and_the_run_completes(table, fakes, monkeypatch):
    cfg = _cfg()
    monkeypatch.setattr(ch, "_has_module", lambda name: name != "tabicl")
    monkeypatch.delenv(ch.TOKEN_ENV)
    av = ch.available(cfg)
    assert "tabicl package is not installed" in av["tabicl"] and av["tabicl"].startswith("not available")
    assert av["tabpfn"] == f"not available: {ch.TOKEN_ENV} is not set"
    r = ch.run(FakeConn(), "IN", 10, cfg=cfg)
    rec = r["record"]
    assert r["ok"] and "logistic" in rec["models"] and "tabicl" not in rec["models"] and "tabpfn" not in rec["models"]
    assert set(rec["unavailable"]) >= {"tabicl", "tabpfn"} and rec["errors"] == {}
    assert "not available" in ch.text_report(r)


def test_row_cap_and_median_imputation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 4)).astype(np.float32)
    X[::7, 1] = np.nan
    X[::11, 2] = np.inf
    X[:, 3] = np.nan  # a column with no data at all
    y = (rng.random(2000) < 0.1).astype(float)
    cfg = _cfg()["challengers"] | {"tabicl_rows": 500}
    FakeIcl.seen, stats = [], {}
    m = FakeIcl(cfg, stats).fit(X, y)
    Xs, _ = ch.sample_rows(X, y, 500, cfg["seed"])
    assert stats["rows_used"] == 500 and len(Xs) == 500
    assert np.all(np.diff(np.flatnonzero(np.isin(X[:, 0], Xs[:, 0]))) > 0)  # time order kept
    fit_X = FakeIcl.seen[0][1]
    assert fit_X.shape == (500, 4) and np.isfinite(fit_X).all()
    clean = np.where(np.isfinite(Xs), Xs, np.nan)
    med = np.nanmedian(clean[:, :3], axis=0)
    assert np.allclose(m.med[:3], med) and m.med[3] == 0.0  # medians from the SAMPLE
    m.predict(np.array([[0.3, np.nan, np.inf, np.nan]], np.float32))
    seen = FakeIcl.seen[-1][1][0]
    assert seen[1] == pytest.approx(med[1]) and seen[2] == pytest.approx(med[2]) and seen[3] == 0.0  # the same medians in predict
    again = ch.sample_rows(X, y, 500, cfg["seed"])[0]
    assert np.array_equal(again, Xs, equal_nan=True)  # seeded


def test_small_training_sets_are_not_cut():
    X, y = np.arange(40, dtype=np.float32).reshape(20, 2), np.zeros(20)
    assert ch.sample_rows(X, y, 500, 1)[0] is X


def test_every_model_is_judged_on_the_same_folds_and_rows_are_capped(table, fakes):
    cfg = _cfg()
    rec = ch.run(FakeConn(), "IN", 10, cfg=cfg)["record"]
    months = {tuple(m["fold_months"]) for m in rec["models"].values()}
    assert len(months) == 1 and next(iter(months)) == tuple(f["month"] for f in rec["folds"]) and len(rec["folds"]) >= 12
    assert rec["models"]["tabicl"]["rows_used"] <= 700 and rec["models"]["tabpfn"]["rows_used"] <= 300
    assert rec["models"]["tabicl"]["rows_used"] == 700 and rec["models"]["tabpfn"]["rows_used"] == 300  # the planted folds are bigger
    for m in rec["models"].values():
        assert {"dev", "hold", "all", "seconds", "rows_used"} <= set(m)
    # the same verdicts the mover model uses, on the same frame: logistic here == logistic in evaluate
    base, _ = mm.evaluate(table, 10, cfg)
    assert rec["models"]["logistic"]["hold"] == json.loads(json.dumps(base["models"]["logistic"]["hold"], default=str))
    if pool_eval.lightgbm_available():
        assert rec["models"]["lgbm_same_rows"]["rows_used"] == 300


def test_a_failing_challenger_costs_only_itself_and_the_token_never_leaks(table, fakes, monkeypatch, caplog):
    cfg = _cfg()
    monkeypatch.setattr(ch, "TabPfn", BrokenPfn)
    conn = FakeConn()
    with caplog.at_level(logging.DEBUG):
        r = ch.run(conn, "IN", 10, cfg=cfg)
    rec = r["record"]
    assert r["ok"] and "tabpfn" in rec["errors"] and "tabicl" in rec["models"] and "tabpfn" not in rec["models"]
    text = ch.text_report(r)
    assert "failed" in text and "***" in text
    for blob in (json.dumps(rec), text, caplog.text, conn.inserted[0][-1]):
        assert TOKEN not in blob
    assert ch._scrub(f"x {TOKEN} y") == "x *** y"


def test_text_report_shape(table, fakes):
    rep = ch.text_report(ch.run(FakeConn(), "IN", 10, cfg=_cfg()))
    lines = rep.splitlines()
    assert lines[0] == "Report only: challengers never change picks"
    head = next(x for x in lines if x.startswith("model"))
    for col in ("dev hit", "dev trade", "held hit", "held trade", "luck verdict", "seconds", "rows"):
        assert col in head
    assert any(x.startswith("TabICL") for x in lines) and any(x.startswith("TabPFN") for x in lines)
    assert "no challenger run yet" in ch.text_report(None).lower()


def test_run_stores_one_row_and_only_that(table, fakes):
    conn = FakeConn()
    r = ch.run(conn, "IN", 10, cfg=_cfg())
    assert len(conn.inserted) == 1 and conn.commits == 1
    market, recipe, horizon, as_of, rec = conn.inserted[0]
    assert (market, recipe, horizon) == ("IN", "mover_in_10", 10) and as_of == table["as_of"].max().date()
    assert json.loads(rec)["models"].keys() == r["record"]["models"].keys()


def test_unknown_recipe_and_empty_table(monkeypatch):
    assert ch.run(FakeConn(), "IN", 7, cfg=_cfg())["ok"] is False
    monkeypatch.setattr(mm, "load_table", lambda *a, **k: _table(weeks=2, n=3).head(0))
    assert "mover-features" in ch.run(FakeConn(), "IN", 10, cfg=_cfg())["reason"]


# ----------------------------------------------------------------------------- the stored run and the API (needs the test database)


def test_store_latest_and_the_api_shape(conn, table, fakes, monkeypatch):
    cfg = _cfg()
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    empty = c.get("/api/ml-challengers/IN").json()
    assert empty["runs"] == [] and empty["report_only"] is True and empty["headline"] == ch.HEADLINE
    first = ch.run(conn, "IN", 10, cfg=cfg)
    second = ch.run(conn, "IN", 10, cfg=cfg)
    ch.run(conn, "IN", 5, cfg=cfg)
    assert first["ok"] and second["id"] > first["id"]
    assert conn.execute("SELECT count(*) FROM ml_challenger_runs").fetchone()[0] == 3
    got = ch.latest(conn, "IN")
    assert set(got) == {5, 10} and got[10]["id"] == second["id"]
    body = c.get("/api/ml-challengers/in").json()
    assert [r["horizon"] for r in body["runs"]] == [10, 5] and body["names"]["tabicl"] == "TabICL"
    run = body["runs"][0]
    assert run["ok"] and {"tabicl", "tabpfn", "logistic"} <= set(run["models"])
    assert {"hit_rate", "net_mean", "verdict"} <= set(run["models"]["tabicl"]["hold"])
    assert TOKEN not in json.dumps(body)
    assert c.get("/api/ml-challengers/XX").status_code == 404
    assert c.get("/api/ml-challengers/US").json()["runs"] == []
    for t in ("signals_daily", "mover_model_runs"):
        assert conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] == 0  # nothing leaked into the mover model's tables


def test_the_page_block_is_lazy_and_escaped():
    from pathlib import Path

    js = (Path(ch.__file__).parents[1] / "web" / "static" / "js" / "20-research.js").read_text(encoding="utf-8")
    assert "Challengers (report only)" in js and "/api/ml-challengers/" in js
    block = js[js.index("function challengersTable"):js.index("document.addEventListener(\"toggle\"")]
    assert "esc(why)" in block and "${why}" not in block.replace("esc(why)", "")


def test_progress_reports_each_model_and_fold_without_changing_the_scores():
    """ml-challengers prints where it is (model, fold n of N, minutes); the scores are the same with or without it."""
    import pandas as pd

    from jineeei.research import pool_eval

    rng = np.random.default_rng(1)
    days = pd.bdate_range("2023-01-02", periods=420)
    rows = [{"as_of": d, "symbol": f"S{i}", "a": float(rng.normal()), "hit": float(rng.random() < 0.3)} for d in days for i in range(6)]
    table = pd.DataFrame(rows)
    facts = {"logistic": lambda: pool_eval.Logit()}
    seen = []
    t1, f1 = pool_eval.walk_forward(table, facts, 3, cols=["a"], horizon=2, min_train_days=60, on_fold=lambda i, n, m: seen.append((i, n, m)))
    t2, f2 = pool_eval.walk_forward(table, facts, 3, cols=["a"], horizon=2, min_train_days=60)
    assert [s[0] for s in seen] == list(range(1, len(f1) + 1)) and all(s[1] == 3 for s in seen)
    assert f1 == f2 and np.allclose(t1["logistic"].to_numpy(), t2["logistic"].to_numpy())


def test_the_cli_child_process_does_the_work_and_never_spawns_again(monkeypatch):
    """Regression: the child was started without --inner, so it spawned another child forever and never ran."""
    import subprocess
    import types

    from jineeei import cli

    monkeypatch.setenv("JINEEEI_STEP_PROCESSES", "1")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check=False: calls.append(argv) or types.SimpleNamespace(returncode=0))
    monkeypatch.setattr(cli.jobrun, "record_step", lambda *a, **k: None)
    ran = []
    monkeypatch.setattr(cli, "_ml_challengers_one", lambda args: ran.append((args.market, args.horizon)) or 0)
    assert cli.main(["ml-challengers", "--market", "IN", "--horizon", "10"]) == 0
    assert len(calls) == 1 and "--inner" in calls[0] and calls[0][-6:] == ["ml-challengers", "--market", "IN", "--horizon", "10", "--inner"]
    assert cli.main(calls[0][calls[0].index("ml-challengers"):]) == 0  # the child: runs the work, spawns nothing
    assert ran == [("IN", 10)] and len(calls) == 1
