"""The 2-week return objective in the mover model: weekly-row settings, return models judged beside the hit-rate test on planted data (skill passes,
the volatility trap and noise do not), expected returns on the picks, the text report, and a stored run with no price labels."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from test_mover_model import _table  # the planted weekly table

from jineeei.research import mover_model as mm
from jineeei.research import returns

RCFG = returns.load_config()
CFG = mm.load_config() | {"test_months": 10, "min_train_weeks": 40}


def wcfg(**judge):
    r = json.loads(json.dumps(RCFG))
    r["models"] |= {"kind": "numpy"}
    r["numpy"] |= {"max_rows": 8000}
    r["judge"] |= {"min_weeks": 15, "reps": 150} | judge
    return mm.weekly_rcfg(r, CFG, 10)


def planted(kind: str, seed: int = 3) -> pd.DataFrame:
    """The planted mover table with a 10-session return: `skill` = a squeeze (low bbw_pct) pays, `volat` = volatility pays, `noise` = nothing does."""
    t = _table(weeks=120, n=110, kind="noise", seed=seed)
    rng = np.random.default_rng(seed + 100)
    if kind == "skill":
        y = 0.05 * (0.5 - t["bbw_pct"].to_numpy()) + rng.normal(size=len(t)) * 0.04
    elif kind == "volat":
        y = 0.05 * (t["volat"].to_numpy() - 0.7) + rng.normal(size=len(t)) * 0.03
    else:
        y = rng.normal(size=len(t)) * 0.04
    t["ret10"] = y
    t["ret10_x"] = y
    return t


def test_the_weekly_settings_count_rows_in_weeks_not_sessions():
    w = wcfg()
    assert w["walk"]["purge_sessions"] == int(np.ceil(11 / mm.STEP)) + 1 and w["walk"]["test_months"] == 10 and w["walk"]["min_train_days"] == 40
    assert w["judge"]["step"] == 1 and w["label"]["horizon"] == 10
    assert RCFG["walk"]["purge_sessions"] == 10 and RCFG["judge"]["step"] == 5  # the shared config is not touched


def test_a_squeeze_that_pays_passes_and_noise_does_not():
    t = planted("skill")
    r = mm.returns_eval(t, t.head(0), wcfg())
    assert r["ok"] and r["status"] == "passed", r.get("why") or r.get("reason")
    assert r["ic"]["mean"] > 0.1 and r["vs"]["volatility"]["beats"] and r["model"]["mean"] > r["random"]["mean"]
    json.dumps(r)
    n = mm.returns_eval(planted("noise", 9), t.head(0), wcfg())
    assert n["ok"] and n["status"] == "failed"


def test_when_volatility_is_the_whole_story_the_return_model_does_not_pass():
    t = planted("volat", 4)
    r = mm.returns_eval(t, t.head(0), wcfg())
    assert r["ok"] and r["ic"]["mean"] > 0.05 and r["status"] == "failed"  # it ranks, but the most volatile stocks do as well


def test_the_current_classification_ensemble_is_the_third_baseline():
    t = planted("skill")
    cur = t[["as_of", "symbol"]].assign(ensemble=np.random.default_rng(1).random(len(t)))
    r = mm.returns_eval(t, cur, wcfg())
    assert r["ok"] and r["current"]["weeks"] > 0 and "current" in r["vs"]


def test_no_labels_means_no_return_verdict_but_no_error():
    t = planted("skill").drop(columns=["ret10", "ret10_x"])
    r = mm.returns_eval(t, t.head(0), wcfg())
    assert r["ok"] is False and r["status"] in ("error", "too_few")


def test_a_problem_is_stored_and_never_raised(monkeypatch):
    monkeypatch.setattr(returns, "evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    t = planted("skill")
    assert mm.returns_eval(t, t.head(0), wcfg()) == {"ok": False, "status": "error", "reason": "RuntimeError: boom"}


def test_picks_get_an_expected_return_with_a_range_and_the_model_has_its_own_top_list():
    t = planted("skill")
    day = t[t["as_of"] == t["as_of"].max()].copy()
    picks = [{"symbol": s} for s in day["symbol"].head(5)]
    top = mm.attach_expected(picks, day, t, wcfg(), top=10)
    assert len(top) == 10 and all(p["exp"] and p["exp"]["q10"] <= p["exp"]["q50"] <= p["exp"]["q90"] for p in picks)
    scores = [x["exp"]["score"] for x in top]
    assert scores == sorted(scores, reverse=True)
    assert top[0]["exp"]["q50"] > top[-1]["exp"]["q50"] - 1e-9  # ranked by the predicted median
    # the best stocks by the return model are the squeezed ones (low bbw_pct)
    best = day.set_index("symbol").loc[[x["symbol"] for x in top[:3]], "bbw_pct"].mean()
    assert best < day["bbw_pct"].mean()


def test_the_text_report_shows_the_return_model_and_the_expected_range():
    t = planted("skill")
    res = mm.returns_eval(t, t.head(0), wcfg())
    run = {"as_of": "2026-11-13", "walk": {"ok": True, "from": "2025-01-01", "to": "2026-10-30", "held_out_from": "2026-05-01", "base_hit": 0.1,
           "locked_skipped": 0, "models": {}, "baselines": {}, "best": None, "returns": res},
           "params": {"recipe": "mover_in_10", "target": 0.1, "stop": 0.04, "horizon": 10, "top_k": 5,
                      "returns_top": [{"symbol": "AAA", "exp": {"q50": 0.031, "q10": -0.05, "q90": 0.11, "mean": 0.03, "score": 0.03}}]},
           "gate": {"passed": False, "checks": []},
           "picks": [{"symbol": "AAA", "p": 0.2, "why": [["Volatility", 0.1]], "exp": {"q50": 0.031, "q10": -0.05, "q90": 0.11, "mean": 0.03, "score": 0.03}}]}
    txt = mm.text_report(run, CFG)
    assert "2-week return model" in txt and "PASSED" in txt and "expected 2 weeks +3.1% (-5.0% to +11.0%)" in txt and "own top 5" in txt


def test_the_label_merge_leaves_unlabelled_rows_nan_and_keeps_the_hit_rate_columns(conn, monkeypatch):
    t = _table(weeks=6, n=8, seed=1)
    lab = pd.DataFrame({"as_of": t["as_of"].iloc[:8], "symbol": t["symbol"].iloc[:8], "ret10": 0.01, "bench10": 0.0, "ret10_x": 0.01})
    monkeypatch.setattr(returns, "label_frame", lambda *a, **k: lab)
    out = mm.attach_return_labels(conn, t, "IN", wcfg())
    assert len(out) == len(t) and out["ret10"].notna().sum() == 8 and {"hit", "net"} <= set(out.columns)
