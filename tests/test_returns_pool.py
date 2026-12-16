"""The 2-week return objective in the Recommended pool (pool_eval): return models beside the hit-rate test, judged on held-out weeks; expected
returns with a 10-90 range stored on the picks; the integrated gate's basket checks; the stored history reused only for the same settings."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from jineeei.db import connect
from jineeei.research import data, features, paper, pool_eval, returns

D = dt.date
RCFG = returns.load_config()


def rcfg(**sections):
    out = json.loads(json.dumps(RCFG))
    for k, v in sections.items():
        out[k] |= v
    return out


FAST = rcfg(models={"kind": "numpy"}, walk={"test_months": 6, "min_train_days": 60}, judge={"min_weeks": 10, "reps": 150}, numpy={"max_rows": 20000})


@pytest.fixture
def mkt(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    populate_fundamentals(conn)
    return paper.float_numeric(conn)


def pool_table(skill=0.03, n_days=330, n_sym=40, seed=5, vol_driven=False) -> pd.DataFrame:
    """The pool's feature table: every input noise; the 10-session return depends on `mom12_1` (skill), or on volatility alone (vol_driven)."""
    rng = np.random.default_rng(seed)
    cols = list(pool_eval.INPUT_COLS)
    n = n_days * n_sym
    t = pd.DataFrame(rng.normal(size=(n, len(cols))).astype("float32"), columns=cols)
    t.insert(0, "as_of", np.repeat(pd.bdate_range("2025-01-06", periods=n_days), n_sym))
    t.insert(1, "symbol", np.tile([f"S{i}" for i in range(n_sym)], n_days))
    t.insert(2, "close", np.float32(100))
    feat = cols[0]
    y = skill * t[feat].to_numpy() + rng.normal(size=n) * 0.04
    if vol_driven:
        t["vol20"] = np.abs(t["vol20"]) + 0.3
        t["volat"] = t["vol20"]  # the baseline averages both volatility columns: both carry the signal
        y =0.04 * t["vol20"].to_numpy() + rng.normal(size=n) * 0.03
    t["ret10"] = y
    t["ret10_x"] = y
    t["hit"] = (y > 0.08).astype(float)
    t["net"] = y
    t["held"] = 10
    return t, feat


def test_the_return_models_are_judged_beside_the_hit_rate_test_and_only_when_asked():
    t, _feat = pool_table()
    f = pool_eval.model_factories()
    h, _test = pool_eval.history_with_test(t, f, None, FAST)
    r = h["returns"]
    assert r["ok"] and r["status"] == "passed", r.get("why") or r.get("reason")
    assert r["target"] == "ret10_x" and r["rank_by"] == "median" and r["ic"]["mean"] > 0.1 and r["deciles"]["rows"] and r["coverage"]["coverage"] is not None
    assert r["vs"]["volatility"]["beats"] and r["vs"]["current"] is not None and r["model"]["weeks"] >= 10
    assert h["ok"] and "ensemble" in h["models"]  # the classification verdicts are all still there
    json.dumps(h)  # storable
    h2, _ = pool_eval.history_with_test(t, f)
    assert "returns" not in h2  # no return settings: the old behaviour exactly


def test_no_skill_does_not_pass_and_volatility_alone_does_not_pass():
    t, _ = pool_table(skill=0.0)
    assert pool_eval.history_with_test(t, pool_eval.model_factories(), None, FAST)[0]["returns"]["status"] == "failed"
    tv, _ = pool_table(skill=0.0, vol_driven=True)
    r = pool_eval.history_with_test(tv, pool_eval.model_factories(), None, FAST)[0]["returns"]
    assert r["ic"]["mean"] > 0.05 and r["status"] == "failed"  # it ranks, but picking the most volatile stocks does as well: the trap


def test_the_baselines_are_the_most_volatile_stocks_and_the_current_ensemble():
    t, _ = pool_table()
    h, _ = pool_eval.history_with_test(t, pool_eval.model_factories(), None, FAST)
    r = h["returns"]
    assert {"volatility", "current", "random"} <= set(r) and r["volatility"]["weeks"] > 0 and r["current"]["weeks"] > 0
    assert set(r["vs"]) == {"random", "volatility", "current"}


def test_a_problem_in_the_return_models_is_stored_and_never_loses_the_classification_verdicts(monkeypatch):
    t, _ = pool_table(n_days=330)
    monkeypatch.setattr(returns, "evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    h, _ = pool_eval.history_with_test(t, pool_eval.model_factories(), None, FAST)
    assert h["ok"] and h["returns"] == {"ok": False, "status": "error", "reason": "RuntimeError: boom"}


def test_a_table_without_labels_skips_the_return_models_with_a_reason():
    t, _ = pool_table()
    h, _ = pool_eval.history_with_test(t.drop(columns=["ret10_x"]), pool_eval.model_factories(), None, FAST)
    assert h["returns"]["ok"] is False and h["returns"]["status"] == "too_few"


# ----------------------------------------------------------------------------- expected returns on the picks
def test_expected_returns_are_attached_to_pool_stocks_and_the_top_list():
    t, feat = pool_table()
    f = pool_eval.model_factories()
    hist, _ = pool_eval.history_with_test(t, f, None, FAST)
    last = t["as_of"].max()
    rows, day, top = pool_eval.score_pool(t, f, hist, [{"symbol": "S1"}, {"symbol": "S2"}], last)
    info = pool_eval.attach_expected(t, day, rows, top, hist["returns"], FAST)
    assert info["target"] == "ret10_x" and info["status"] == "passed" and info["scored"] == 40
    for e in (*rows, *top):
        x = e["exp"]
        assert x["q10"] <= x["q50"] <= x["q90"] and set(x) == {"mean", "q10", "q50", "q90", "score"} and x["score"] == pytest.approx(x["q50"])
    json.dumps(rows)
    best = day.sort_values(feat).tail(1)["symbol"].iloc[0]  # the stock with the highest signal input has the highest expected return
    allp = {e["symbol"]: e["exp"]["q50"] for e in top if "exp" in e}
    assert best not in allp or allp[best] >= np.median(list(allp.values()))


def test_expected_returns_say_why_they_are_missing():
    t, _ = pool_table(n_days=90)
    day = t[t["as_of"] == t["as_of"].max()].reset_index(drop=True)
    rows = [{"symbol": "S1"}]
    out = pool_eval.attach_expected(t, day, rows, [], {"ok": False, "status": "too_few", "reason": "not enough labelled history"}, FAST)
    assert "exp" not in rows[0] and out["note"] == "not enough labelled history" and out["scored"] == 0
    assert pool_eval.attach_expected(t, day, rows, [], None, FAST)["note"] == "no return model yet"


def test_the_return_model_ranks_by_per_risk_when_configured():
    t, _ = pool_table()
    cfg = rcfg(models={"kind": "numpy", "rank_by": "per_risk"}, walk={"test_months": 6}, judge={"min_weeks": 10, "reps": 100}, numpy={"max_rows": 20000})
    f = pool_eval.model_factories()
    hist, _ = pool_eval.history_with_test(t, f, None, cfg)
    rows, day, top = pool_eval.score_pool(t, f, hist, [{"symbol": "S1"}], t["as_of"].max())
    pool_eval.attach_expected(t, day, rows, top, hist["returns"], cfg)
    x = rows[0]["exp"]
    assert hist["returns"]["rank_by"] == "per_risk" and x["score"] == pytest.approx(x["q50"] / max(x["q90"] - x["q10"], cfg["models"]["min_spread"]), rel=1e-3)


# ----------------------------------------------------------------------------- the integrated gate's basket checks
def gate_frame(vol_hits, with_ret=True):
    days = pd.bdate_range("2025-01-06", periods=400)
    rng = np.random.default_rng(3)
    rows = []
    for d in days:
        hit = np.zeros(30)
        hit[:3] = 1
        s_int = rng.random(30) * 0.5
        s_int[:2] = 1.0
        s_vol = rng.random(30) * 0.5
        s_vol[:vol_hits] = 1.0
        rows.append(pd.DataFrame({"as_of": d, "symbol": [f"S{i}" for i in range(30)], "hit": hit, "net": np.where(hit > 0, 0.095, -0.02), "ensemble_int": s_int,
                                  "ensemble": rng.random(30), "rule_momentum": rng.random(30), "marks_total": rng.random(30), "vol_rule": s_vol}))
    f = pd.concat(rows, ignore_index=True)
    if with_ret:
        f["ret10"] = f["net"]
    return f


def test_the_integrated_gate_adds_basket_return_checks_when_the_frame_has_ret10():
    cfg = pool_eval.integrated_config() | {"approved": True, "held_out_months": 12, "min_weeks_held_out": 5}
    better = pool_eval.integrated_gate(gate_frame(vol_hits=0), cfg)
    names = {c["name"]: c for c in better["checks"]}
    basket = [n for n in names if "basket return after costs" in n]
    assert len(basket) == 5 and all(names[n]["ok"] for n in basket) and better["passed"] is True
    worse = pool_eval.integrated_gate(gate_frame(vol_hits=3), cfg)
    vol = {c["name"]: c for c in worse["checks"]}["held out: basket return after costs beats the most volatile stocks (mean and median)"]
    assert vol["ok"] is False and worse["passed"] is False


def test_frames_without_ret10_keep_the_old_gate_exactly():
    cfg = pool_eval.integrated_config() | {"approved": True, "held_out_months": 12, "min_weeks_held_out": 5}
    g = pool_eval.integrated_gate(gate_frame(vol_hits=0, with_ret=False), cfg)
    assert not any("basket return" in c["name"] for c in g["checks"])


def test_a_basket_that_only_matches_random_fails_the_return_checks():
    f = gate_frame(vol_hits=0)
    rng = np.random.default_rng(1)
    f["ret10"] = rng.normal(0, 0.03, len(f))  # returns carry no information about the challenger's picks
    g = pool_eval.integrated_gate(f, pool_eval.integrated_config() | {"approved": True, "held_out_months": 12, "min_weeks_held_out": 5})
    assert any(c["name"].startswith("held out: basket return") and not c["ok"] for c in g["checks"]) and g["passed"] is False


# ----------------------------------------------------------------------------- the whole run
def test_a_run_stores_the_return_judgement_expected_returns_and_reuses_them_for_the_same_settings(mkt, monkeypatch):
    with data.research_connection(mkt.test_url) as rc, connect(mkt.test_url) as wc:
        built = features.run(rc, wc, "IN", start=D(2025, 9, 1))
    assert built["ok"], built
    res = pool_eval.run(mkt, "IN", now=dt.datetime(2026, 10, 17, tzinfo=dt.UTC))
    assert res["ok"], res
    params, picks, top, walk = mkt.execute("SELECT params, picks, top, walk FROM pool_runs WHERE id = %s", (res["id"],)).fetchone()
    assert params["returns"]["target"] == "ret10_x" and params["returns"]["cost"] == pytest.approx(RCFG["cost"]["IN"]) and "expected_return" in params
    assert "returns" in walk and walk["returns"].get("status") in ("passed", "failed", "too_few", "error")
    if walk["returns"].get("ok"):
        scored = [p for p in picks if p.get("exp")]
        assert scored and all(p["exp"]["q10"] <= p["exp"]["q50"] <= p["exp"]["q90"] for p in scored) and params["expected_return"]["scored"] > 0
        assert all(t["exp"]["q10"] <= t["exp"]["q90"] for t in top if t.get("exp"))
    second = pool_eval.run(mkt, "IN", now=dt.datetime(2026, 10, 18, tzinfo=dt.UTC))
    assert mkt.execute("SELECT params FROM pool_runs WHERE id = %s", (second["id"],)).fetchone()[0]["history_reused"] is True
    other = RCFG | {"label": RCFG["label"] | {"target": "ret10"}}
    monkeypatch.setattr(returns, "load_config", lambda path=None: other)  # another target: the stored history is not the same test
    third = pool_eval.run(mkt, "IN", now=dt.datetime(2026, 10, 19, tzinfo=dt.UTC))
    p3, w3 = mkt.execute("SELECT params, walk FROM pool_runs WHERE id = %s", (third["id"],)).fetchone()
    assert p3["history_reused"] is False and p3["returns"]["target"] == "ret10" and w3["returns"].get("target", "ret10") == "ret10"


def test_recommended_top_carries_the_expected_return_of_each_row(mkt):
    picks = [{"symbol": "IN001", "scored": True, "chosen": True, "ensemble_pct": 0.97, "agree": 3, "voters": 3, "close": 100.0, "p": {"logistic": 0.3}, "days_to_event": None,
              "exp": {"mean": 0.011, "q10": -0.05, "q50": 0.012, "q90": 0.07, "score": 0.012}},
             {"symbol": "IN002", "scored": True, "chosen": True, "ensemble_pct": 0.95, "agree": 3, "voters": 3, "close": 100.0, "p": {"logistic": 0.3}, "days_to_event": None}]
    mkt.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, top, walk) VALUES ('IN', '2026-10-16', '{}', '{}', %s::jsonb, '[]'::jsonb, '{}'::jsonb)", (json.dumps(picks),))
    mkt.commit()
    rows = pool_eval.recommended_top(mkt, "IN", timing=False)["rows"]
    by = {r["symbol"]: r for r in rows}
    assert by["IN001"]["exp"]["q50"] == 0.012 and by["IN001"]["exp"]["q10"] == -0.05 and by["IN002"]["exp"] is None
