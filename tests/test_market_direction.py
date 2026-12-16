"""Market direction (ML plan Step 4): the walk-forward finds a planted predictor, finds nothing in noise, never uses
future labels, and the stored result feeds the stock range only where a model beat luck."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from jineeei.research import data, regime
from jineeei.research import market_direction as md
from jineeei.web.server import create_app


def synth(signal: float, T=900, seed=2) -> pd.DataFrame:
    """Daily index whose next-day return follows the sign of idx_ret5 with strength `signal`."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 1, T)
    ret = np.zeros(T)
    ret[1:] = signal * 0.006 * np.sign(f[:-1]) + rng.normal(0.0003, 0.008, T - 1)
    close = 100 * np.cumprod(1 + ret)
    idx = pd.bdate_range("2021-01-04", periods=T)
    df = pd.DataFrame(np.nan, index=idx, columns=md.FEATURES)
    df["idx_ret5"] = f
    df["idx_ma200"] = pd.Series(close, index=idx).pipe(lambda s: s / s.rolling(200, min_periods=50).mean() - 1)
    df["idx_ret1"] = pd.Series(close, index=idx).pct_change()
    df["close"] = close
    return df


def test_winkler_scores_width_and_misses():
    z = np.array([0.0, 2.0, -3.0])
    s = md.winkler(z, np.array([-1.0] * 3), np.array([1.0] * 3), alpha=0.2)
    assert s == pytest.approx([2.0, 2.0 + 10.0, 2.0 + 20.0])


def test_walk_has_no_look_ahead_and_purges_unknown_labels():
    df = synth(1.0)
    a = md.walk(df, 5, ["base", "logit"], min_train=400, step=21)
    df2 = df.copy()
    df2.iloc[600:, df2.columns.get_loc("close")] *= 5  # a later price shock
    b = md.walk(df2, 5, ["base", "logit"], min_train=400, step=21)
    early = a.index[a.index < df.index[600 - 5 - 21]]  # predictions whose training labels end before the shock
    assert len(early) > 50
    pd.testing.assert_series_equal(a.loc[early, "p_logit"], b.loc[early, "p_logit"])
    assert a.index[0] == df.index[400] and a["p_base"].between(0, 1).all()


def test_planted_predictor_beats_luck_and_noise_does_not():
    good = synth(1.0)
    w = md.walk(good, 1, ["base", "trend", "logit"], 400, 21)
    j = md.judge(w, ["base", "trend", "logit"], 1, reps=200)
    assert j["models"]["logit"]["verdict"] == "above" and j["models"]["logit"]["auc"] > 0.65
    assert j["models"]["logit"]["range_verdict"] == "better"
    assert j["models"]["base"]["verdict"] == "base"
    assert md.pick(j["models"]) == "logit"
    noise = md.judge(md.walk(synth(0.0, seed=5), 1, ["base", "trend", "logit"], 400, 21), ["base", "trend", "logit"], 1, reps=200)
    assert all(v["verdict"] != "above" for v in noise["models"].values())
    assert md.pick(noise["models"]) is None


def test_judge_declines_with_few_check_days():
    df = synth(1.0, T=520)
    w = md.walk(df, 1, ["base", "logit"], 400, 21)
    j = md.judge(w, ["base", "logit"], 1, reps=20)
    assert j["models"] == {} and "under" in j["note"]


def test_calibration_bins_follow_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 2000)
    y = (rng.uniform(size=2000) < p).astype(float)
    cal = md._calibration(p, y)
    assert len(cal) == 5 and all(abs(c["p_mean"] - c["up_rate"]) < 0.08 for c in cal)
    assert md._calibration(np.full(100, 0.5), y[:100]) == []


def test_forecast_now_gives_probability_move_and_band():
    df = synth(1.0)
    now = md.forecast_now(df, 1, ["base", "logit"], {"base": "base", "logit": "above"})
    m = now["models"]["logit"]
    assert 0 < m["p_up"] < 1 and m["lo"] < m["expected_move"] < m["hi"] and m["verdict"] == "above"
    assert now["as_of"] == str(df.index[-1].date())


def test_stock_view_uses_only_models_that_beat_luck_and_scales_by_beta():
    res = {"ok": True, "as_of": "2026-10-30", "horizons": {
        "1 day": {"ok": True, "days": 1, "use": "logit", "now": {"models": {
            "logit": {"p_up": 0.7, "expected_move": 0.004}, "base": {"p_up": 0.55, "expected_move": 0.001}}}},
        "1 week": {"ok": True, "days": 5, "use": None, "now": {"models": {}}}}}  # fmt: skip
    v = md.stock_view(res, 1.5)
    assert len(v) == 1 and v[0]["horizon"] == "1 day" and v[0]["tilt"] == pytest.approx(0.003)
    assert v[0]["stock_shift"] == pytest.approx(0.0045)
    assert md.stock_view(res, None)[0]["stock_shift"] is None and md.stock_view(None, 1.0) == []


def put_market(conn, market="IN", T=620, signal=1.0):
    """Benchmark + regime rows in the database from the synthetic series."""
    df = synth(signal, T=T)
    for d, c in zip(df.index, df["close"], strict=True):
        conn.execute("INSERT INTO index_daily (trade_date, market, index_name, close, source) VALUES (%s,%s,'NIFTY 100',%s,'t')",
                     (d.date(), market, float(c)))  # fmt: skip
    reg = pd.DataFrame(np.nan, index=df.index, columns=regime.COLS)
    reg["idx_ret5"] = df["idx_ret5"]
    reg["idx_ma200"] = df["idx_ma200"]
    regime.store(conn, market, reg)
    conn.commit()


def test_run_stores_and_the_api_serves_it(conn, monkeypatch):
    put_market(conn)
    with data.research_connection(conn.test_url) as rc:
        r = md.run(rc, "IN", min_train=400, models=["base", "trend", "logit"], reps=100)
    assert r["ok"] and set(r["horizons"]) == {"1 day", "1 week", "1 month"}
    one = r["horizons"]["1 day"]
    assert one["ok"] and one["models"]["logit"]["verdict"] == "above" and one["use"] == "logit"
    assert "now" in md.text_report(r)
    md.store(conn, r)
    md.store(conn, r)  # same day: replaced
    assert conn.execute("SELECT count(*) FROM market_direction").fetchone()[0] == 1
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    c = TestClient(create_app())
    got = c.get("/api/research/market-direction/IN").json()
    assert got["horizons"]["1 day"]["use"] == "logit"
    assert c.get("/api/research/market-direction/US").status_code == 409  # nothing stored yet


def test_run_says_what_is_missing(conn):
    with data.research_connection(conn.test_url) as rc:
        r = md.run(rc, "US", end=dt.date(2026, 10, 30))
    assert not r["ok"] and "features --market US" in r["reason"]
    assert "features --market US" in md.text_report(r)


def test_lightgbm_model_runs_without_scikit_learn_and_is_deterministic():
    pytest.importorskip("lightgbm")
    df = synth(1.0, T=600)
    X = df[md.FEATURES].to_numpy(float)
    y = (np.arange(len(df)) % 3 == 0).astype(float)
    a = md._fit_predict("lgbm", X[:450], y[:450], X[450:], None, None)
    b = md._fit_predict("lgbm", X[:450], y[:450], X[450:], None, None)
    assert len(a) == 150 and np.all((a > 0) & (a < 1)) and np.allclose(a, b)
    assert "lgbm" in md.available_models()


def test_luck_band_keeps_the_overlap_of_long_windows():
    """On pure noise a 20-day window outcome repeats day to day; a plain shuffle gives a band far too narrow and calls
    noise 'above'. Time-shifting the outcomes keeps the overlap, so noise stays inside."""
    df = synth(0.0, seed=2)
    models = ["base", "trend", "logit"]
    w = md.walk(df, 20, models, 400, 21)
    j = md.judge(w, models, 20, reps=200)
    assert all(v["verdict"] != "above" for v in j["models"].values())
    assert md._shifted(np.arange(100), np.random.default_rng(0), 20).tolist() != list(range(100))
    s = md._shifted(np.arange(100), np.random.default_rng(1), 20)
    assert (np.diff(s) == 1).sum() >= 98  # neighbours stay neighbours except at the wrap
