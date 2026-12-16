"""Recommended pool: who adds what, ageing out; ML evaluation: labels, walk-forward without
peeking, luck bands, picking, and the whole run on a synthetic market."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from jineeei.db import connect
from jineeei.research import data, features, movers, paper, pool, pool_eval, predictions

NOW = dt.datetime(2026, 10, 12, 5, 30, tzinfo=dt.UTC)
D = dt.date


@pytest.fixture
def mkt(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=45, n_us=8, start=dt.date(2025, 1, 6))
    populate_fundamentals(conn)
    return paper.float_numeric(conn)


# ----------------------------------------------------------------------------- the pool
def test_pool_collects_every_source_and_ages_out(mkt):
    conn = mkt
    leg = {
        "kind": "touch_above",
        "window_start": D(2026, 10, 14),
        "window_end": D(2026, 10, 23),
        "level": 9999.0,
        "pct": None,
    }
    down = dict(leg, kind="touch_below", level=1.0)
    predictions.create(conn, "IN", "IN001", [leg], thesis="going up", now=NOW)
    predictions.create(conn, "IN", "IN002", [down], thesis="going down", now=NOW)
    res = pool.refresh(conn, "IN")
    assert res["as_of"] == D(2026, 10, 16)
    assert res["found"]["algo"] >= 3 and res["found"]["movers"] >= 5
    assert res["found"]["prediction"] == 1  # only the bullish forecast
    again = pool.refresh(conn, "IN")
    assert sum(again["added"].values()) == 0  # same signals are never added twice

    act = pool.active(conn, "IN", D(2026, 10, 16))
    by = {e["symbol"]: e for e in act}
    assert "IN001" in by and "prediction" in by["IN001"]["sources"]
    assert "IN002" not in by or "prediction" not in by["IN002"]["sources"]
    assert all(set(e["sources"]) <= set(pool.SOURCES) for e in act)
    assert [len(e["sources"]) for e in act] == sorted(
        (len(e["sources"]) for e in act), reverse=True
    )
    assert not pool.active(conn, "IN", D(2026, 11, 20))  # two weeks later nothing is left

    pool.add_manual(conn, "IN", "in003", "my idea")
    mine = {e["symbol"]: e for e in pool.active(conn, "IN", D(2026, 10, 16))}["IN003"]
    assert mine["entries"][0]["note"] == "my idea"
    with pytest.raises(predictions.Invalid, match="No stock called NOPE"):
        pool.add_manual(conn, "IN", "nope")
    assert pool.remove(conn, "IN", "in003") >= 1
    assert "IN003" not in {e["symbol"] for e in pool.active(conn, "IN", D(2026, 10, 16))}


def test_breakout_results_rule_flows_into_the_pool(mkt, monkeypatch):
    """The new Movers rule needs no pool code: any non-lead rule with a scorer is collected."""
    conn = mkt
    real = movers.rule_scores

    def fake(name, f, t, ids, combo=None):
        if name == "breakout_results":
            out = np.full(len(ids), np.nan)
            out[:2] = [2.0, 1.0]  # two eligible stocks today
            return out
        return real(name, f, t, ids, combo)

    monkeypatch.setattr(movers, "rule_scores", fake)
    res = pool.refresh(conn, "IN")
    assert res["found"]["movers"] >= 2
    got = conn.execute(
        "SELECT count(*) FROM recommended_pool WHERE market = 'IN' AND source = 'movers' "
        "AND detail = 'breakout_results'"
    ).fetchone()[0]
    assert got == 2


# ----------------------------------------------------------------------------- models
def test_logit_finds_a_planted_signal_and_handles_gaps():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, 6))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2 * X[:, 0] - 1)))).astype(float)
    X[rng.random(X.shape) < 0.1] = np.nan
    m = pool_eval.Logit().fit(X, y)
    p = m.predict(X)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    assert np.corrcoef(np.nan_to_num(X[:, 0]), p)[0, 1] > 0.5
    assert abs(m.w[1]) > 3 * abs(m.w[2:]).max() / 2
    assert m.explain(X[:3]).shape == (3, 6)


def test_lgbm_learns_an_interaction_when_installed():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(5000, 4)).astype(np.float32)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)  # XOR: a straight line cannot
    lg = pool_eval.Lgbm(7, 100, 0.1, 20).fit(X, y).predict(X)
    lin = pool_eval.Logit().fit(X, y).predict(X)
    acc = lambda p: ((p > 0.5) == (y > 0.5)).mean()
    assert acc(lg) > 0.9 > acc(lin) + 0.2


# ----------------------------------------------------------------------------- judging
def _frame(n_days=140, n_sym=60, signal=0.0, seed=4):
    """Labelled days where column `score` carries `signal` of the truth."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-03-03", periods=n_days)
    rows = []
    for d in days:
        edge = rng.random(n_sym)
        hit = (rng.random(n_sym) < 0.08 + signal * edge).astype(float)
        rows.append(pd.DataFrame({"as_of": d, "symbol": [f"S{i}" for i in range(n_sym)], "hit": hit,
                                  "net": np.where(hit > 0, 0.09, -0.02) + rng.normal(0, 0.01, n_sym),
                                  "score": edge, "noise": rng.random(n_sym)}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def test_judge_separates_skill_from_luck():
    good = pool_eval.judge(_frame(signal=0.5), "score")
    assert good["verdict"] == "above luck" and good["hit_rate"] > good["base_hit"] * 1.3
    assert (
        good["pays_after_costs"]
        and good["luck"]["hit"][0] < good["base_hit"] < good["luck"]["hit"][1]
    )
    flat = pool_eval.judge(_frame(signal=0.0), "noise")
    assert flat["verdict"] != "above luck"
    few = pool_eval.judge(_frame(n_days=40, signal=0.5), "score")
    assert "too few" in few["verdict"]
    assert pool_eval.judge(_frame().head(0), "score")["verdict"] == "no test weeks"


def _table(n_days=330, n_sym=40, seed=6, edge=1.5):
    """A feature table (every real column) whose hit depends on the stock's last-week return."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=n_days)
    n = n_days * n_sym
    t = pd.DataFrame(0.0, index=range(n), columns=pool_eval.INPUT_COLS, dtype="float32")
    t[:] = rng.normal(size=t.shape).astype("float32") * 0.1
    t.insert(0, "as_of", np.repeat(days, n_sym))
    t.insert(1, "symbol", np.tile([f"S{i}" for i in range(n_sym)], n_days))
    t.insert(2, "close", np.float32(100))
    z = t["ret5"].to_numpy()
    t["hit"] = (rng.random(n) < 1 / (1 + np.exp(-(edge * z / 0.1 - 2.5)))).astype(float)
    t["net"] = np.where(t["hit"] > 0, 0.095, -0.02)
    t["held"] = 10
    return t


def test_walk_forward_never_trains_on_unknown_outcomes_and_finds_the_signal():
    t = _table()
    test, folds = pool_eval.walk_forward(t, {"logistic": lambda: pool_eval.Logit()})
    assert len(folds) >= 6 and not test.empty
    days = pd.DatetimeIndex(sorted(t["as_of"].unique()))
    for f in folds:
        y, m = map(int, f["month"].split("-"))
        first = days.get_loc(days[(days.year == y) & (days.month == m)][0])
        assert f["train_days"] - 1 + pool_eval.HORIZON < first  # outcomes known before the month
    assert test["as_of"].min() > days[pool_eval.MIN_TRAIN_DAYS]
    h = pool_eval.history(t, {"logistic": lambda: pool_eval.Logit()})
    assert h["ok"] and h["models"]["logistic"]["verdict"] == "above luck"
    assert h["models"]["ensemble"]["voters"] == ["logistic"]
    assert h["random"]["verdict"] != "above luck"
    short = pool_eval.history(t[t["as_of"] < "2025-03-01"], {"logistic": lambda: pool_eval.Logit()})
    assert not short["ok"] and "6 months" in short["reason"]


def test_stored_json_never_holds_nan():
    got = pool_eval._dumps(
        {"a": float("nan"), "b": [np.float32("inf"), 1.5, np.int64(2)], "c": {"d": np.nan}}
    )
    assert json.loads(got) == {"a": None, "b": [None, 1.5, 2], "c": {"d": None}}


def test_choose_wants_agreement_and_fills_to_the_minimum_with_weak_ones():
    def row(sym, pct, agree, voters=3):
        return {
            "symbol": sym,
            "scored": True,
            "ensemble_pct": pct,
            "agree": agree,
            "voters": voters,
        }

    rows = [row(f"A{i}", 0.99 - i * 0.01, 3) for i in range(12)] + [
        row("LONE", 1.0, 1),
        {"symbol": "X", "scored": False},
    ]
    out = pool_eval.choose(rows)
    chosen = [r["symbol"] for r in out if r["chosen"]]
    assert len(chosen) == 10 and "LONE" not in chosen and "X" not in [r["symbol"] for r in out]
    few = pool_eval.choose(
        [row("B1", 0.9, 2), row("B2", 0.4, 0), row("B3", 0.3, 0)]
        + [row(f"C{i}", 0.2, 0) for i in range(4)]
    )
    assert sum(r["chosen"] for r in few) == 5 and sum(r["weak"] for r in few) == 4
    assert pool_eval.choose([]) == []


# ----------------------------------------------------------------------------- labels + whole run
def test_labels_follow_the_trade_rule_by_hand(mkt):
    lab = pool_eval.outcomes(mkt, "IN", D(2026, 8, 3), D(2026, 9, 11))
    assert set(lab["hit"].unique()) <= {0.0, 1.0} and lab["as_of"].min() >= pd.Timestamp(
        "2026-08-03"
    )
    assert lab["as_of"].max() <= pd.Timestamp("2026-09-11")
    px = data.prices(
        "IN", D(2026, 7, 20), D(2026, 10, 16), symbols=["IN004"], conn=mkt
    ).reset_index(drop=True)
    px["ao"] = px["open"] * px["adj_close"] / px["close"]
    day = pd.Timestamp("2026-08-10")
    t = int(px.index[px["trade_date"] == day][0])
    entry = px.loc[t + 1, "ao"]
    path = (px.loc[t + 1 : t + pool_eval.HORIZON, "adj_close"].to_numpy() / entry - 1).reshape(
        -1, 1
    )
    gross, _ = movers.trade_outcome(path, pool_eval.TARGET, pool_eval.STOP)
    got = lab[(lab["as_of"] == day) & (lab["symbol"] == "IN004")].iloc[0]
    assert got["hit"] == float(gross[0] >= pool_eval.TARGET)
    assert got["net"] == pytest.approx(gross[0] - movers.COSTS["IN"])
    # days too close to the end have no outcome yet
    late = pool_eval.outcomes(mkt, "IN", D(2026, 10, 1), D(2026, 10, 16))
    assert late.empty or late["as_of"].max() < pd.Timestamp("2026-10-16") - pd.Timedelta(days=20)


def test_run_end_to_end_stores_a_run_and_reuses_the_history(mkt):
    with data.research_connection(mkt.test_url) as rc, connect(mkt.test_url) as wc:
        built = features.run(rc, wc, "IN", start=D(2025, 9, 1))
    assert built["ok"], built
    res = pool_eval.run(mkt, "IN", now=dt.datetime(2026, 10, 17, tzinfo=dt.UTC))
    assert res["ok"] and res["pool"] >= 10, res
    row = mkt.execute(
        "SELECT as_of, params, models, picks, walk, note FROM pool_runs WHERE id = %s", (res["id"],)
    ).fetchone()
    picks = row[3]
    assert 5 <= sum(p["chosen"] for p in picks) <= 10
    p0 = next(p for p in picks if p["chosen"])
    assert (
        set(p0["p"]) >= {"logistic"}
        and 0 <= p0["ensemble_pct"] <= 1
        and p0["agree"] <= p0["voters"]
    )
    assert row[4]["ok"] and "logistic" in row[2] and row[1]["history_reused"] is False
    for k in ("verdict", "hit_rate", "base_hit", "weeks"):
        assert k in row[2]["logistic"]
    if not any(
        v.get("verdict") == "above luck"
        for k, v in row[2].items()
        if k in pool_eval.model_factories()
    ):
        assert "experimental" in row[5]
    sig = {
        r[0] for r in mkt.execute("SELECT DISTINCT signal FROM signals_daily WHERE market = 'IN'")
    }
    assert {"ml_logistic", "ml_ensemble"} <= sig  # the baskets evaluator can score the models
    assert (
        res["pool"]
        and mkt.execute(
            "SELECT count(*) FROM signals_daily WHERE signal = 'ml_ensemble'"
        ).fetchone()[0]
        > 5
    )
    second = pool_eval.run(mkt, "IN", now=dt.datetime(2026, 10, 18, tzinfo=dt.UTC))
    assert second["ok"]
    assert (
        mkt.execute("SELECT params FROM pool_runs WHERE id = %s", (second["id"],)).fetchone()[0][
            "history_reused"
        ]
        is True
    )
    forced = pool_eval.run(mkt, "IN", force_walk=True, now=dt.datetime(2026, 10, 18, tzinfo=dt.UTC))
    assert (
        mkt.execute("SELECT params FROM pool_runs WHERE id = %s", (forced["id"],)).fetchone()[0][
            "history_reused"
        ]
        is False
    )


def test_run_without_features_says_what_to_do(mkt):
    res = pool_eval.run(mkt, "IN")
    assert not res["ok"] and "features" in res["reason"]


# ----------------------------------------------------------------------------- CLI + API
def test_cli_and_api_with_a_short_history(mkt, monkeypatch, capsys):
    from fastapi.testclient import TestClient

    from jineeei import cli
    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    client, h = TestClient(create_app()), {"X-Jineeei-Action": "1"}
    monkeypatch.setattr(paper, "now_utc", lambda: dt.datetime(2026, 10, 17, 6, 30, tzinfo=dt.UTC))
    assert cli.main(["pool", "--market", "IN"]) == 1  # no features yet: says so, fails loudly
    assert "features" in capsys.readouterr().out
    early = client.post("/api/pool/IN/to-paper", json={}, headers=h)
    assert early.status_code == 409 and "hasn't been ranked" in early.json()["error"]
    with data.research_connection(mkt.test_url) as rc, connect(mkt.test_url) as wc:
        features.run(rc, wc, "IN", start=D(2026, 6, 1))
    assert cli.main(["pool", "--market", "IN"]) == 0
    out = capsys.readouterr().out
    assert "pool IN:" in out and "chosen" in out and "6 months" in out
    assert (
        "Paper test list rec-t10-s5-h20" in out
    )  # the nightly run saves the picks before the open

    d = client.get("/api/pool/IN").json()
    assert d["run"]["ok"] is False and "6 months" in d["run"]["note"] and d["target"] == 0.10
    chosen = [p for p in d["pool"] if p["chosen"]]
    assert 5 <= len(chosen) <= 10 and d["pool"][0]["chosen"]
    assert (
        "name" in chosen[0] and chosen[0]["why"] is not None and set(chosen[0]["p"]) >= {"logistic"}
    )
    assert client.get("/api/pool/IN").json()["labels"]["movers"] == "Movers study"
    top = d["top"]  # the whole-universe list: more than the pool, best first, pool membership shown
    assert len(top) == pool_eval.TOP_N and top[0]["ensemble_pct"] >= top[-1]["ensemble_pct"]
    assert all(set(t) >= {"symbol", "name", "sources", "chosen", "agree", "p", "why"} for t in top)
    assert {t["symbol"] for t in top} != {p["symbol"] for p in d["pool"]}
    assert d["paper"]["ok"] is True and d["paper"]["entry_date"] == "2026-10-19"
    assert client.get("/api/pool/US").status_code in (200, 409)
    # a ranking older than the latest prices is refused with the reason, not a silent failure
    mkt.execute("UPDATE pool_runs SET as_of = as_of - 3")
    mkt.commit()
    services.CACHE.clear()
    stale = client.get("/api/pool/IN").json()["paper"]
    assert stale["ok"] is False and "Rank again" in stale["why"]
    assert client.post("/api/pool/IN/to-paper", json={}, headers=h).status_code == 409
    mkt.execute("UPDATE pool_runs SET as_of = as_of + 3")
    mkt.commit()

    # chosen stocks go to the Paper test as a tracked list with a random control
    chosen_syms = [p["symbol"] for p in chosen]
    r = client.post("/api/pool/IN/to-paper", json={}, headers=h)
    assert r.status_code == 200, r.text
    r = r.json()
    assert (  # the nightly run (cli above) already made it; sending again adds nothing new
        not r["created"]
        and r["list_key"] == "rec-t10-s5-h20"
        and r["label"].startswith("Recommended stocks")
    )
    assert (
        r["algo"] == len(chosen_syms)
        and r["control"] == r["algo"]
        and r["entry_date"] == "2026-10-19"
    )
    again = client.post(
        "/api/pool/IN/to-paper", json={"symbols": chosen_syms[:2]}, headers=h
    ).json()
    assert not again["created"] and again["algo"] == len(chosen_syms)  # same list: nothing new
    assert (
        client.post("/api/pool/IN/to-paper", json={"symbols": ["NOPE"]}, headers=h).status_code
        == 409
    )
    paper_view = client.get("/api/paper/IN?date=2026-10-16&key=rec-t10-s5-h20").json()
    assert paper_view["selected"]["list_key"] == "rec-t10-s5-h20"
    assert {x["symbol"] for x in paper_view["detail"]["picks"] if x["kind"] == "algo"} == set(
        chosen_syms
    )
    assert paper_view["rules"]["recommended"]["label"].startswith("Recommended")

    # after the buying open the button says why instead of failing
    monkeypatch.setattr(paper, "now_utc", lambda: dt.datetime(2026, 10, 19, 6, 0, tzinfo=dt.UTC))
    late = client.get("/api/pool/IN").json()["paper"]
    assert late["ok"] is False and "19 Oct market open has passed" in late["why"]
    monkeypatch.setattr(paper, "now_utc", lambda: dt.datetime(2026, 10, 17, 6, 30, tzinfo=dt.UTC))

    assert client.post("/api/pool/IN/add", json={"symbol": "IN010"}).status_code == 403
    ok = client.post("/api/pool/IN/add", json={"symbol": "in010", "note": "tip"}, headers=h)
    assert ok.status_code == 200
    bad = client.post("/api/pool/IN/add", json={"symbol": "NOPE"}, headers=h)
    assert bad.status_code == 422 and "No stock called NOPE" in bad.json()["error"]
    row = next(p for p in client.get("/api/pool/IN").json()["pool"] if p["symbol"] == "IN010")
    assert "manual" in row["sources"]
    assert (
        client.post("/api/pool/IN/remove", json={"symbol": "IN010"}, headers=h).json()["removed"]
        >= 1
    )
    assert "IN010" not in [p["symbol"] for p in client.get("/api/pool/IN").json()["pool"]]
    assert client.post("/api/pool/IN/refresh", headers=h).status_code == 200
    assert "pool-IN" in client.get("/api/jobs").json()["available"]
