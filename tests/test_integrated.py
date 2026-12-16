"""Hub plan phase F: the integrated challenger (pool inputs + the studies' columns) and its held-out gate."""

import numpy as np
import pandas as pd
import pytest

from jineeei.research import pool_eval, stage

pytestmark = pytest.mark.skipif(not pool_eval.lightgbm_available(), reason="needs LightGBM")


def _table(edge_study=3.0, n_days=330, n_sym=40, seed=6):
    """Pool columns are pure noise; the outcome depends on a STUDY column (bbw_pct), so only an integrated model can learn it."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=n_days)
    n = n_days * n_sym
    cols = [*pool_eval.INPUT_COLS, *pool_eval.study_cols()]
    t = pd.DataFrame(rng.normal(size=(n, len(cols))).astype("float32") * 0.1, columns=cols)
    t.insert(0, "as_of", np.repeat(days, n_sym))
    t.insert(1, "symbol", np.tile([f"S{i}" for i in range(n_sym)], n_days))
    t.insert(2, "close", np.float32(100))
    z = t["bbw_pct"].to_numpy()
    t["hit"] = (rng.random(n) < 1 / (1 + np.exp(-(edge_study * z / 0.1 - 2.5)))).astype(float)
    t["net"] = np.where(t["hit"] > 0, 0.095, -0.02)
    t["held"] = 10
    return t


def test_study_columns_are_the_ones_the_pool_lacks():
    extra = pool_eval.study_cols()
    assert "dist20" in extra and "hist_n" in extra and "bbw_pct" in extra
    assert not set(extra) & set(pool_eval.INPUT_COLS)
    assert not {"eligible", "price"} & set(extra)


def test_base_models_do_not_see_the_study_columns_but_integrated_ones_do():
    t = _table()
    f = pool_eval.model_factories(study=True)
    assert {"logistic", "lgbm_shallow", "lgbm_deep", "int_logistic", "int_lgbm"} == set(f)
    assert pool_eval._cols(t) == [*pool_eval.INPUT_COLS, *pool_eval.study_cols()]
    assert pool_eval._cols(t[pool_eval.INPUT_COLS]) == list(pool_eval.INPUT_COLS)
    cols = pool_eval._cols(t)
    X, y = pool_eval._fit_data(t, cols)
    base, integ = f["lgbm_shallow"]().fit(X, y), f["int_lgbm"]().fit(X, y)
    assert base.cols == list(pool_eval.INPUT_COLS) and integ.cols == cols
    assert base.explain(X[:5]).shape[1] == len(pool_eval.INPUT_COLS) and integ.explain(X[:5]).shape[1] == len(cols)


def test_integrated_challenger_wins_the_gate_when_the_edge_is_in_the_study_columns():
    t = _table()
    cfg = pool_eval.integrated_config() | {"approved": True}
    h, _test = pool_eval.history_with_test(t, pool_eval.model_factories(study=True), cfg)
    assert h["ok"] and h["integrated"]["passed"], h["integrated"]["checks"]
    assert h["integrated"]["status"] == "approved"
    assert h["voters"] == ["int_logistic", "int_lgbm"] and h["models"]["ensemble"]["voters"] == h["voters"]
    assert "ensemble_base" in h["models"]


def test_a_pass_does_not_take_over_while_the_switch_is_off():
    t = _table()
    cfg = pool_eval.integrated_config() | {"approved": False}
    h, _ = pool_eval.history_with_test(t, pool_eval.model_factories(study=True), cfg)
    assert h["integrated"]["passed"] and h["integrated"]["status"] == "passed"
    assert "int_lgbm" not in h["voters"] and "ensemble_base" not in h["models"]


def test_no_edge_means_experimental_and_the_old_ensemble_stays():
    t = _table(edge_study=0.0)
    cfg = pool_eval.integrated_config() | {"approved": True}
    h, _ = pool_eval.history_with_test(t, pool_eval.model_factories(study=True), cfg)
    assert not h["integrated"]["passed"] and h["integrated"]["status"] == "experimental"
    assert not any(n.startswith("int_") for n in h["voters"])


def test_a_short_window_cannot_pass():
    t = _table(n_days=330)
    cfg = pool_eval.integrated_config() | {"approved": True, "min_weeks_held_out": 500}
    h, _ = pool_eval.history_with_test(t, pool_eval.model_factories(study=True), cfg)
    assert h["integrated"]["status"] == "experimental"
    assert not h["integrated"]["checks"][0]["ok"]


def test_score_pool_uses_the_integrated_voters_when_taken_over():
    t = _table()
    cfg = pool_eval.integrated_config() | {"approved": True}
    f = pool_eval.model_factories(study=True)
    h, _ = pool_eval.history_with_test(t, f, cfg)
    last = t["as_of"].max()
    pool_rows = [{"symbol": "S1"}, {"symbol": "S2"}]
    rows, _day, top = pool_eval.score_pool(t, f, h, pool_rows, last)
    assert rows[0]["voters"] == 2 and set(rows[0]["p"]) == set(f)
    assert top and top[0]["voters"] == 2
    assert top[0]["why"]


def test_late_rule_is_explicit_in_the_entry_proposal_and_config():
    from jineeei.research import entry_timing as et

    assert et.LATE_RSI_MIN_RET5 == 0.08
    assert stage.load_config()["stage"]["late_rsi_min_ret5"] == 0.08


def test_approved_lanes_in_the_mover_config():
    from jineeei.research import mover_model

    cfg = mover_model.load_config()
    assert all(mover_model.approved(cfg, r) for r in cfg["recipes"])
