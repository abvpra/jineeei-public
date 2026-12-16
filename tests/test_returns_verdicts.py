"""The verdict board's rows for the 2-week return models: above only when the model passed (beat random stocks and the most volatile stocks on the
basket mean and median after costs, on held-out weeks), the numbers it shows, the champion row by kind, and nothing ever applied."""

from __future__ import annotations

from jineeei.research import verdicts

PASSED = {"ok": True, "status": "passed", "why": "random: beats (mean +1.00%, median +0.80%, 97% of draws); volatility: beats (mean +0.50%, median +0.40%, 91% of draws)",
          "target": "ret10_x", "model": {"weeks": 40, "mean": 0.012, "median": 0.009, "worst10_mean": -0.06}, "random": {"mean": 0.002, "median": 0.001},
          "volatility": {"mean": 0.007, "median": 0.005}, "current": {"mean": 0.008, "median": 0.006}, "ic": {"mean": 0.04, "share_pos": 0.62, "days": 200},
          "deciles": {"slope": 0.7}, "coverage": {"coverage": 0.77}}
FAILED = PASSED | {"status": "failed", "why": "volatility: does not beat"}


def test_a_passed_return_model_is_above_and_never_applied():
    r = verdicts.returns_row("integrated_gate", "returns:pool", "Recommended: 2-week return model", PASSED)
    assert r["verdict"] == "above" and "not applied" in r["changed"] and "jineeei observe --approve returns" in r["changed"]
    n = r["numbers"]
    assert n["basket_mean"] == 0.012 and n["basket_median"] == 0.009 and n["random_mean"] == 0.002 and n["volatility_median"] == 0.005 and n["current_mean"] == 0.008
    assert n["ic_mean"] == 0.04 and n["decile_slope"] == 0.7 and n["coverage"] == 0.77 and n["weeks"] == 40 and "40" in r["headline"]


def test_a_failed_or_missing_return_model_changes_nothing():
    f = verdicts.returns_row("integrated_gate", "returns:pool", "x", FAILED)
    assert f["verdict"] == "inside" and f["changed"].startswith("nothing changed")
    for res in (None, {"ok": False, "status": "too_few", "reason": "fewer than 500 rows with a ret10_x label"}):
        t = verdicts.returns_row("integrated_gate", "returns:pool", "x", res)
        assert t["verdict"] == "too_few" and t["changed"].startswith("nothing changed")
    assert "fewer than 500" in t["headline"]
    assert verdicts.returns_row("integrated_gate", "returns:pool", "x", PASSED | {"status": "too_few"})["verdict"] == "too_few"


def test_the_pool_row_comes_with_the_integrated_gate_study_and_survives_a_missing_challenger():
    rows = verdicts.rows_integrated("IN", {"returns": PASSED})
    assert [r["lane"] for r in rows] == ["*", "returns:pool"] and rows[0]["status"] == "skipped" and rows[1]["verdict"] == "above"
    g = {"status": "none", "models": {"integrated": {"hold": {"verdict": "inside", "weeks": 30}}}, "checks": [{"name": "basket mean vs random", "ok": True}, {"name": "basket median vs random", "ok": False}, {"name": "x", "ok": True}]}
    rows = verdicts.rows_integrated("IN", {"integrated": g, "returns": FAILED})
    assert [r["lane"] for r in rows] == ["model:integrated", "returns:pool"]
    assert rows[0]["numbers"]["basket_checks"] == 2 and rows[0]["numbers"]["basket_checks_passed"] == 1
    assert [r["lane"] for r in verdicts.rows_integrated("IN", {"integrated": g})] == ["model:integrated"]  # an older stored run: the old rows only


def test_the_mover_model_gets_a_return_row_only_when_the_run_judged_returns():
    walk = {"ok": True, "best": "lgbm", "models": {"lgbm": {"hold": {"verdict": "above luck", "weeks": 30, "hit_rate": 0.4, "lift": 1.6, "net_mean": 0.01}}}}
    run = {"walk": walk, "gate": {"passed": False, "checks": []}, "params": {"recipe": "mover_in_10"}}
    assert len(verdicts.rows_mover_model("IN", {"ok": True, "recipe": "mover_in_10"}, run, approved=False)) == 1
    run["walk"] = walk | {"returns": PASSED}
    rows = verdicts.rows_mover_model("IN", {"ok": True, "recipe": "mover_in_10"}, run, approved=False)
    assert [r["lane"] for r in rows] == ["model:mover_in_10", "returns:mover_in_10"] and rows[1]["verdict"] == "above" and "nothing reorders" in rows[1]["changed"]


def test_the_champion_row_is_named_for_the_model_in_charge():
    h = {"kind": "returns", "metric": "ret10", "days": 25, "status": "revert_proposed", "why": "trails", "new": {"ret10": -0.02, "ret10_median": -0.01, "win": 0.1}, "old": {"ret10": 0.01, "ret10_median": 0.0, "win": 0.2},
         "baseline": {"ret10": 0.0, "ret10_median": 0.0}}
    r = verdicts._champion_row({"gate": {"open": True, "kind": "returns"}, "head2head": h})
    assert r["label"] == "Return model order vs old order" and r["verdict"] == "below" and "--revoke returns" in r["changed"] and "not applied" in r["changed"]
    assert r["numbers"]["new_ret10"] == -0.02 and r["numbers"]["old_ret10"] == 0.01 and r["numbers"]["random_ret10"] == 0.0 and r["numbers"]["metric"] == "ret10"
    m = verdicts._champion_row({"gate": {"open": False, "why": "off"}, "head2head": {"days": 0}})
    assert m["label"] == "Meta order vs old order" and m["verdict"] == "too_few"


def test_the_observation_meta_row_shows_the_return_numbers_when_the_objective_is_returns():
    a = {"n_rows": 400, "calibration": {}, "stages": {}, "widths": {}, "champion": None,
         "meta": {"status": "passed", "objective": "returns", "why": "ok", "proposal": "The return model beat ...", "compare": PASSED | {"days": 40}}}
    rows = {r["lane"]: r for r in verdicts.rows_observe("IN", a)}
    m = rows["observe:meta"]
    assert m["label"] == "Meta model: 2-week return" and m["verdict"] == "above" and m["numbers"]["basket_mean"] == 0.012 and m["numbers"]["days"] == 40
    assert "not applied" in m["changed"]
