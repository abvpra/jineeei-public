"""The 2-week return objective (research/returns.py): labels that are point in time and after costs, the regression / quantile models, the ranking,
the judging (IC, deciles, coverage, weekly top-5 baskets vs random liquid stocks / the most volatile / the current model, paired bootstrap), the
volatility trap and the pass rule."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from test_observe import sessions_of
from test_trades import mkt  # noqa: F401  (a synthetic market database, used by name)

from jineeei.config import CONFIG_DIR
from jineeei.research import returns

D = dt.date
RCFG = returns.load_config()


def rcfg(**sections) -> dict:
    out = json.loads(json.dumps(RCFG))
    for k, v in sections.items():
        out[k] |= v
    return out


FAST = rcfg(models={"kind": "numpy", "max_rows": 40000}, walk={"test_months": 6, "min_train_days": 60}, judge={"min_weeks": 10, "reps": 200})


def planted(days=320, n=60, seed=1, signal=0.02, noise=0.05, vol_mean=0.0, vol_noise=0.0, start="2024-01-01"):
    """One row per stock and day: x (a real signal), vol, and the realised return y = signal*x + vol_mean*vol + noise (scaled by vol when vol_noise)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days)
    rows = []
    for d in dates:
        x = rng.normal(size=n)
        vol = np.abs(rng.normal(size=n)) + 0.5
        eps = rng.normal(size=n) * noise * (1 + vol_noise * (vol - 1))
        y = signal * x + vol_mean * vol + eps
        rows.append(pd.DataFrame({"as_of": d, "symbol": [f"S{i:03d}" for i in range(n)], "x": x, "vol": vol, "ret10": y, "ret10_x": y}))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- labels: point in time, after costs
def test_make_labels_takes_the_cost_and_the_benchmark_off():
    r = returns.make_labels(100.0, 110.0, 0.0035, 1000.0, 1020.0)
    # the same round-trip cost comes off both sides, so it cancels in the excess: ret10_x is the plain gap between the two gross returns
    assert r["ret10"] == pytest.approx(0.10 - 0.0035) and r["bench10"] == pytest.approx(0.02 - 0.0035) and r["ret10_x"] == pytest.approx(0.10 - 0.02)
    assert returns.make_labels(100.0, 110.0, 0.0035, 1000.0, 1020.0, bench_cost=0.0)["bench10"] == pytest.approx(0.02)  # an explicit benchmark cost
    assert np.isnan(returns.make_labels(100.0, 110.0, 0.0035)["ret10_x"])  # no benchmark: no excess label, never a guess
    assert np.isnan(returns.make_labels(0.0, 110.0, 0.0035, 1000.0, 1020.0)["ret10"]) and np.isnan(returns.make_labels(100.0, np.nan, 0.0035)["ret10"])
    assert returns.make_labels(100.0, 1e6, 0.0)["ret10"] == pytest.approx(returns.CLIP[1])  # a split nobody adjusted is clipped


def adj_open_close(conn, symbol, market="IN"):
    """(date, adjusted open, adjusted close) of one stock, from the same adjusted price frame the research code uses."""
    from jineeei.research import data

    px = data.prices(market, dt.date(2025, 1, 1), dt.date(2027, 1, 1), symbols=[symbol], conn=conn)
    px = px.dropna(subset=["open", "close", "adj_close"])
    return [(r.trade_date.date(), r.open * r.adj_close / r.close, r.adj_close) for r in px.itertuples()]


def test_the_labels_come_from_the_next_open_and_the_close_of_session_ten_after_costs(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day = s[-40]
    fr = returns.label_frame(mkt, "IN", s[-60], s[-25], RCFG)
    bars = adj_open_close(mkt, "IN001")
    i = [b[0] for b in bars].index(day)
    entry, close10 = bars[i + 1][1], bars[i + 10][2]  # entry session = the next session (session 1); session 10 = ten sessions after the decision day
    got = fr[(fr["as_of"] == pd.Timestamp(day)) & (fr["symbol"] == "IN001")].iloc[0]
    assert got["ret10"] == pytest.approx(close10 / entry - 1 - RCFG["cost"]["IN"], abs=1e-5)
    assert got["ret10_x"] == pytest.approx(got["ret10"] - got["bench10"], abs=1e-9) and np.isfinite(got["bench10"])
    assert fr["ret10_x"].notna().mean() > 0.9


def test_a_label_never_reads_the_decision_day_close_or_anything_after_session_ten(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day = s[-40]
    before = returns.label_frame(mkt, "IN", day, day, RCFG)
    before = before[before["symbol"] == "IN001"].iloc[0]
    iid = mkt.execute("SELECT id FROM instruments WHERE market = 'IN' AND symbol = 'IN001'").fetchone()[0]
    mkt.execute("UPDATE ohlcv_daily SET close = close * 3, adj_close = adj_close * 3, high = high * 3 WHERE instrument_id = %s AND trade_date = %s", (iid, day))  # the decision-day close
    after_day = [x for x in s if x > day][10]  # the first session after session 10
    mkt.execute("UPDATE ohlcv_daily SET close = close * 5, adj_close = adj_close * 5, open = open * 5 WHERE instrument_id = %s AND trade_date >= %s", (iid, after_day))
    mkt.commit()
    after = returns.label_frame(mkt, "IN", day, day, RCFG)
    after = after[after["symbol"] == "IN001"].iloc[0]
    assert after["ret10"] == pytest.approx(before["ret10"], abs=1e-9)
    assert returns.label_frame(mkt, "IN", s[-8], s[-1], RCFG).empty  # too close to the end of the data: no label yet


def test_the_label_of_a_split_day_is_adjusted(mkt):  # noqa: F811
    s = sessions_of(mkt)
    fr = returns.label_frame(mkt, "IN", s[-60], s[-25], RCFG)
    assert fr["ret10"].between(*returns.CLIP).all()


# ----------------------------------------------------------------------------- models: regression, quantiles, ranking
def design(df, cols=("x", "vol")):
    return df[list(cols)].to_numpy(float), df["ret10_x"].to_numpy(float)


@pytest.mark.parametrize("kind", ["numpy", "lgbm"])
def test_the_quantile_models_recover_a_planted_range(kind):
    if kind == "lgbm" and not returns.lightgbm_available():
        pytest.skip("lightgbm not installed")
    tr, te = planted(days=200, seed=3), planted(days=60, seed=4)
    cfg = rcfg(models={"kind": kind}, lgbm={"rounds": 120, "min_leaf": 100})
    m = returns.ReturnModel(cfg).fit(*design(tr))
    q = m.predict(te[["x", "vol"]].to_numpy(float))
    y = te["ret10_x"].to_numpy(float)
    assert abs(((y < q["q10"]).mean()) - 0.1) < 0.03 and abs(((y < q["q50"]).mean()) - 0.5) < 0.03 and abs(((y < q["q90"]).mean()) - 0.9) < 0.03
    assert (q["q10"] <= q["q50"]).all() and (q["q50"] <= q["q90"]).all()  # never crossing
    assert np.corrcoef(q["mean"], 0.02 * te["x"])[0, 1] > 0.9 and np.corrcoef(q["q50"], 0.02 * te["x"])[0, 1] > 0.9
    assert (q["q90"] - q["q10"]).mean() == pytest.approx(2 * 1.2816 * 0.05, rel=0.2)


def test_the_numpy_fallback_needs_no_scikit_learn_or_lightgbm(monkeypatch):
    monkeypatch.setattr(returns, "lightgbm_available", lambda: False)
    assert returns.model_kind(RCFG) == "numpy"
    assert returns.model_kind(rcfg(models={"kind": "lgbm"})) == "lgbm"
    src = (CONFIG_DIR.parent / "src/jineeei/research/returns.py").read_text()
    assert "sklearn" not in src


def test_missing_inputs_are_filled_not_fatal():
    tr = planted(days=120, seed=5)
    X, y = design(tr)
    X[::7, 0] = np.nan
    m = returns.ReturnModel(rcfg(models={"kind": "numpy"})).fit(X, y)
    X2 = X.copy()
    X2[:, 1] = np.nan
    assert np.isfinite(m.predict(X2)["q50"]).all()


def test_ranking_by_median_or_by_return_per_risk():
    q = {"q10": np.array([-0.05, -0.01, -0.20]), "q50": np.array([0.02, 0.015, 0.03]), "q90": np.array([0.09, 0.04, 0.25])}
    assert list(returns.rank_score(q, RCFG)) == [0.02, 0.015, 0.03]
    per = returns.rank_score(q, rcfg(models={"rank_by": "per_risk"}))
    assert per[1] == max(per) and per[2] == min(per)  # the narrow range wins per unit of risk, the wide one loses
    tiny = {"q10": np.array([0.0]), "q50": np.array([0.01]), "q90": np.array([0.0001])}
    assert returns.rank_score(tiny, rcfg(models={"rank_by": "per_risk"}))[0] == pytest.approx(0.01 / 0.005)  # the spread floor


def test_walk_forward_trains_only_on_rows_that_ended_before_the_purge_gap(monkeypatch):
    trained = []
    real_fit = returns.ReturnModel.fit

    def spy(self, X, y):
        trained.append(np.asarray(X)[:, 0].copy())  # the first input is the day number (see below)
        return real_fit(self, X, y)

    monkeypatch.setattr(returns.ReturnModel, "fit", spy)
    df = planted(days=260, seed=6)
    days = pd.DatetimeIndex(sorted(df["as_of"].unique()))
    df["day_no"] = df["as_of"].map({d: float(i) for i, d in enumerate(days)})
    test, folds = returns.walk_forward(df, ["day_no", "x", "vol"], FAST, "ret10_x")
    assert len(folds) >= 4 and test["as_of"].min() > df["as_of"].min() and len(trained) == len(folds)
    for f, day_nos in zip(folds, trained, strict=True):
        first = days[days.to_period("M").astype(str) == f["month"]][0]
        first_no = days.get_loc(first)
        assert day_nos.max() <= first_no - FAST["walk"]["purge_sessions"] - 1  # no training row from the gap, let alone from the month itself
        assert f["train_days"] == first_no - FAST["walk"]["purge_sessions"]


def test_a_longer_gap_trains_on_less():
    df = planted(days=260, seed=6)
    _, f10 = returns.walk_forward(df, ["x", "vol"], FAST, "ret10_x")
    _, f20 = returns.walk_forward(df, ["x", "vol"], rcfg(models={"kind": "numpy", "max_rows": 40000}, walk={"test_months": 6, "purge_sessions": 20}), "ret10_x")
    assert all(b["train_days"] == a["train_days"] - 10 for a, b in zip(f10, f20, strict=True))


# ----------------------------------------------------------------------------- judging: IC, deciles, coverage
def scored(df, cfg=FAST, cols=("x", "vol")):
    test, _ = returns.walk_forward(df, list(cols), cfg, "ret10_x")
    return test


def test_rank_correlation_and_its_share_of_positive_days_on_planted_data():
    test = scored(planted(days=260, seed=8, signal=0.02))
    s = returns.ic_summary(returns.daily_ic(test, "score", "ret10_x"))
    assert s["mean"] > 0.2 and s["share_pos"] > 0.9 and s["days"] > 100
    rnd = test.assign(r=np.random.default_rng(1).random(len(test)))
    n = returns.ic_summary(returns.daily_ic(rnd, "r", "ret10_x"))
    assert abs(n["mean"]) < 0.03 and 0.35 < n["share_pos"] < 0.65


def test_daily_ic_skips_thin_days_and_handles_ties():
    df = pd.DataFrame({"as_of": [1] * 4 + [2] * 20, "score": list(range(4)) + list(range(20)), "y": list(range(4)) + list(range(20))})
    ic = returns.daily_ic(df, "score", "y", min_rows=10)
    assert list(ic.index) == [2] and ic.iloc[0] == pytest.approx(1.0)
    const = pd.DataFrame({"as_of": [1] * 20, "score": [1.0] * 20, "y": range(20)})
    assert returns.daily_ic(const, "score", "y").empty  # no ranking, no correlation


def test_decile_calibration_is_monotone_with_slope_near_one_when_calibrated():
    test = scored(planted(days=300, seed=9, signal=0.02))
    d = returns.decile_table(test, "q50", "ret10_x")
    assert len(d["rows"]) == 10 and d["monotone"] and d["top_minus_bottom"] > 0.02
    assert 0.8 < d["slope"] < 1.2 and d["mean_abs_gap"] < 0.004
    over = returns.decile_table(test.assign(q50=test["q50"] * 3), "q50", "ret10_x")
    assert over["slope"] < 0.5  # over-confident predictions: realised moves less than predicted
    assert returns.decile_table(test.head(20), "q50", "ret10_x")["rows"] == []


def test_the_ten_ninety_range_covers_about_eighty_percent_and_flags_a_bad_one():
    test = scored(planted(days=300, seed=10))
    c = returns.interval_coverage(test, "q10", "q90", "ret10_x")
    assert 0.74 < c["coverage"] < 0.86 and c["verdict"] == "about right" and c["below"] == pytest.approx(0.1, abs=0.04)
    mid = test["q50"]
    narrow = returns.interval_coverage(test.assign(q10=mid - 0.01, q90=mid + 0.01), "q10", "q90", "ret10_x")
    wide = returns.interval_coverage(test.assign(q10=mid - 0.5, q90=mid + 0.5), "q10", "q90", "ret10_x")
    assert narrow["verdict"] == "too narrow" and wide["verdict"] == "too wide" and wide["coverage"] > 0.99


# ----------------------------------------------------------------------------- judging: baskets, bootstrap, the pass rule
def judged(df, cfg=FAST, cols=("x", "vol"), baselines=None, **kw):
    test = scored(df, cfg, cols)
    test["current"] = test["x"] * 0.0 + np.random.default_rng(3).random(len(test))  # a model with no skill as "the current model"
    return returns.judge(test, cfg, baselines=baselines if baselines is not None else {"volatility": "vol", "current": "current"}, **kw), test


def test_a_model_with_real_skill_passes_against_random_and_the_most_volatile():
    r, _ = judged(planted(days=320, seed=11, signal=0.02))
    assert r["status"] == "passed", r["why"]
    assert r["model"]["mean"] > r["random"]["mean"] > -0.001 and r["model"]["median"] > r["random"]["median"]
    assert r["model"]["mean"] > r["volatility"]["mean"] and r["vs"]["volatility"]["beats"] and r["vs"]["random"]["better"] >= 0.8
    assert r["model"]["worst10_mean"] is not None and r["model"]["p10"] is not None and r["model"]["weeks"] >= 10


def test_a_model_without_skill_fails_and_a_short_test_is_too_few():
    r, _ = judged(planted(days=320, seed=12, signal=0.0))
    assert r["status"] == "failed" and "does not beat" in r["why"]
    short, _ = judged(planted(days=320, seed=11), cfg=rcfg(models={"kind": "numpy"}, walk={"test_months": 6}, judge={"min_weeks": 200, "reps": 100}))
    assert short["status"] == "too_few" and "held-out weeks" in short["why"]


def test_the_volatility_trap_a_model_that_only_learned_volatility_does_not_pass():
    """Returns are driven by volatility alone (high-volatility stocks earn more, no other signal): the model finds it, but so does the plain
    'most volatile' pick, so it cannot beat that baseline and must not pass."""
    df = planted(days=320, seed=13, signal=0.0, vol_mean=0.02, vol_noise=1.0)
    r, _ = judged(df, cols=("vol",))
    assert r["ic"]["mean"] > 0.05  # it really does rank well ...
    assert r["vs"]["volatility"]["beats"] is False or (r["vs"]["volatility"]["better"] or 0) < 0.8  # ... and the volatility pick does as well
    assert r["status"] == "failed"
    ok, _ = judged(planted(days=320, seed=13, signal=0.03, vol_mean=0.02, vol_noise=1.0))  # a real signal on top of volatility does pass
    assert ok["status"] == "passed", ok["why"]


def test_passing_needs_the_median_basket_too_not_only_the_mean():
    """One enormous winner in a single week lifts the model's mean basket above the baseline's, but the median week is no better: not a pass."""
    rng = np.random.default_rng(14)
    days = pd.bdate_range("2024-01-01", periods=120)
    rows = []
    for k, d in enumerate(days):
        x = rng.normal(size=60)
        ret = rng.normal(size=60) * 0.03
        best = np.argsort(-x)[:5]
        if k % 5 == 0:
            ret[best] = rng.normal(size=5) * 0.03 - 0.02  # the model's weekly basket is slightly worse than random in the typical week
        if k == 60:
            ret[best[0]] = 5.0  # ... except for one gigantic week
        rows.append(pd.DataFrame({"as_of": d, "symbol": [f"S{i:03d}" for i in range(60)], "score": x, "vol": np.abs(rng.normal(size=60)), "ret10": ret, "ret10_x": ret,
                                  "q10": x - 1, "q50": x, "q90": x + 1}))  # fmt: skip
    t = pd.concat(rows, ignore_index=True)
    r = returns.judge(t, rcfg(judge={"min_weeks": 10, "reps": 200}), baselines={"volatility": "vol"})
    assert r["vs"]["random"]["beats_mean"] is True and r["vs"]["random"]["beats_median"] is False
    assert r["status"] == "failed" and r["vs"]["random"]["beats"] is False


def test_the_current_model_is_reported_and_only_required_when_asked():
    df = planted(days=320, seed=15, signal=0.02)
    r, test = judged(df)
    assert "current" in r["vs"] and r["vs"]["current"]["beats"] is True
    strict = returns.judge(test.assign(current=test["score"] + 1e-9), rcfg(judge={"min_weeks": 10, "reps": 200, "require_current": True}), baselines={"volatility": "vol", "current": "current"})
    assert strict["status"] == "failed"  # it cannot beat an identical order: the stricter rule is honoured
    assert returns.judge(test, FAST, baselines={})["status"] == "failed"  # no volatility baseline to compare with: closed, never open


def test_the_bootstrap_and_the_random_baseline_are_repeatable():
    df = planted(days=320, seed=16)
    a, _ = judged(df)
    b, _ = judged(df)
    assert a["vs"] == b["vs"] and a["random"] == b["random"]
    boot = returns.paired_bootstrap(np.array([0.01, 0.02, -0.005, 0.015, 0.0]), 500, 1)
    assert boot["better"] > boot["worse"] and boot["weeks"] == 5
    assert returns.paired_bootstrap(np.array([0.1]), 100, 1)["better"] is None


def test_basket_summary_reports_mean_median_and_the_worst_ten_percent():
    s = returns.basket_summary(np.array([-0.2, -0.1, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]))
    assert s["weeks"] == 10 and s["mean"] == pytest.approx(-0.002) and s["median"] == pytest.approx(0.025) and s["worst10_mean"] == pytest.approx(-0.2)
    assert s["share_pos"] == pytest.approx(0.7) and returns.basket_summary(np.array([]))["weeks"] == 0


def test_evaluate_runs_the_whole_chain_and_says_why_when_it_cannot():
    out, test = returns.evaluate(planted(days=320, seed=17), ["x", "vol"], FAST, baselines={"volatility": "vol"})
    assert out["ok"] and out["status"] == "passed" and out["kind"] == "numpy" and out["rank_by"] == "median" and out["folds"] and len(test) > 0
    assert out["ic"]["mean"] > 0.2 and out["deciles"]["rows"] and out["coverage"]["coverage"] > 0.7
    json.dumps(out)  # storable as it is
    none, _ = returns.evaluate(planted(days=40), ["x", "vol"], FAST)
    assert none["ok"] is False and none["status"] == "too_few" and none["reason"]
    unlabeled = planted(days=320).assign(ret10_x=np.nan)
    assert returns.evaluate(unlabeled, ["x", "vol"], FAST)[0]["ok"] is False


def test_the_target_can_be_ret10_or_ret10_x_and_nothing_else():
    assert returns.target_col(RCFG) == "ret10_x" and returns.target_col(rcfg(label={"target": "ret10"})) == "ret10"
    with pytest.raises(ValueError):
        returns.target_col(rcfg(label={"target": "win"}))
    df = planted(days=320, seed=18).assign(ret10_x=np.nan)
    out, _ = returns.evaluate(df, ["x", "vol"], rcfg(models={"kind": "numpy"}, label={"target": "ret10"}, walk={"test_months": 6}, judge={"min_weeks": 10, "reps": 100}), baselines={"volatility": "vol"})
    assert out["ok"] and out["target"] == "ret10"


def test_the_final_fit_scores_a_day_and_none_when_too_little_data():
    df = planted(days=200, seed=19)
    m = returns.fit_final(df, ["x", "vol"], FAST)
    day = df[df["as_of"] == df["as_of"].max()]
    p = returns.predict_frame(m, day, ["x", "vol"], FAST)
    assert list(p.columns) == ["symbol", "mean", "q10", "q50", "q90", "score"] and len(p) == 60 and (p["q10"] <= p["q90"]).all()
    assert returns.fit_final(df.head(50), ["x", "vol"], FAST) is None


def test_config_is_complete_and_the_approval_defaults_off():
    c = returns.load_config()
    assert c["approval"]["approved"] is False and c["label"]["horizon"] == 10 and c["label"]["target"] == "ret10_x" and c["walk"]["purge_sessions"] == 10
    assert c["models"]["quantiles"] == [0.1, 0.5, 0.9] and set(c["cost"]) == {"IN", "US"} and c["judge"]["required"] == ["random", "volatility"]
