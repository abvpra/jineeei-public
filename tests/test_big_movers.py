"""Big-movers study on a synthetic market with planted gradual, gap and circuit-locked moves."""

import numpy as np
import pandas as pd

from jineeei.research import big_movers as bm

T, N = 420, 40


def market(seed=1, mkt="IN"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=T)
    ret = rng.normal(0, 0.008, (T, N))
    close = 100 * np.cumprod(1 + ret, axis=0)
    open_ = close * (1 + rng.normal(0, 0.001, (T, N)))
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.001, (T - 1, N)))
    high = np.maximum(open_, close) * 1.002
    plan = {}

    def gradual(j, t):  # +4.5% a day for three days, opening near the previous close
        for k in range(1, 4):
            close[t + k :, j] *= 1.045
        for k in range(1, 4):
            open_[t + k, j] = close[t + k - 1, j] * 1.001
            high[t + k, j] = close[t + k, j] * 1.002
        plan[(t, j)] = "gradual"

    def gap(j, t):  # opens +8% and then drifts
        close[t + 1 :, j] *= 1.13
        open_[t + 1, j] = close[t, j] * 1.11
        high[t + 1, j] = close[t + 1, j] * 1.003
        plan[(t, j)] = "gap"

    def locked(j, t):  # +5% a day, open = high = close, for three days
        for k in range(1, 4):
            close[t + k :, j] *= 1.05
        for k in range(1, 4):
            open_[t + k, j] = high[t + k, j] = close[t + k, j]
        plan[(t, j)] = "circuit-locked"

    for n, t in enumerate(range(60, 340, 28)):
        [gradual, gap, locked][n % 3](n % 30, t)
    # open / high of the days after the planted ones follow the new levels
    open_ = np.minimum(open_, high)
    cols = np.arange(1, N + 1)
    mk = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    member = np.zeros((T, N), bool)
    member[:, :30] = True  # stocks 31-40 are outside the liquid universe
    turn = np.full((T, N), 5e7)
    return bm.Inputs(mkt, mk(close), mk(open_), mk(high), mk(turn), mk(member)), plan


def test_kinds_are_told_apart():
    inp, plan = market()
    r = bm.study(inp)
    assert r["ok"]
    k = {x["kind"]: x for x in r["kinds"]}
    want = pd.Series(list(plan.values())).value_counts()
    for kind in ("gradual", "gap", "circuit-locked"):
        assert k[kind]["episodes"] >= want[kind] - 1, (kind, k[kind]["episodes"], want[kind])
    assert k["gap"]["median_gap"] > 0.07
    assert k["gradual"]["next_open_touch10_5"] is not None
    assert r["verdict"]["episodes"] == sum(x["episodes"] for x in r["kinds"])


def test_us_has_no_circuit_locks():
    inp, _ = market(mkt="US")
    r = bm.study(inp)
    assert {x["kind"]: x for x in r["kinds"]}["circuit-locked"]["episodes"] == 0


def test_a_gap_cannot_be_caught_at_the_next_open_but_a_gradual_move_can():
    inp, _ = market()
    k = {x["kind"]: x for x in bm.study(inp)["kinds"]}
    assert (k["gradual"]["next_open_touch10_5"] or 0) > (k["gap"]["next_open_touch10_5"] or 0)


def test_coverage_inside_and_outside_and_stored_flag():
    inp, _ = market()
    # stock 35 (outside the liquid universe) gets a gradual move too
    inp.close.loc[inp.close.index[200] :, 35] *= 1.3  # a big step on an outside stock
    c = bm.study(inp)["coverage"]
    assert c["inside"] + c["outside"] == sum(b["episodes"] for b in c["bands"])
    inp.outside_stored = False
    r = bm.study(inp)
    assert r["coverage"]["per_1000_stock_days_outside"] is None


def test_no_lookahead_in_the_episode_flag():
    """The last sessions have no complete window: no episode can start in them."""
    inp, _ = market()
    t = len(inp.close) - 3
    inp.close.iloc[t:, 0] = inp.close.iloc[t - 1, 0] * np.array([1.1, 1.2, 1.3])
    r = bm.study(inp)
    assert r["to"] == str(inp.close.index[-1].date())
    e = bm.best_close(inp.close.to_numpy(float), 3)
    assert np.isnan(e[-3:]).all()


def test_base_rates_by_year_and_regime_and_labels_agree():
    inp, _ = market()
    idx = inp.close.index
    inp.regime = pd.DataFrame({"idx_ma200": np.where(np.arange(T) % 2, 0.02, -0.02),
                               "vix_pct252": np.linspace(0, 1, T)}, index=idx)  # fmt: skip
    first = bm.study(inp)
    assert set(first["base_rate"]["by_year"]) == {2023, 2024}
    assert set(first["base_rate"]["by_trend"]) == {"above 200d", "below 200d"}
    assert {"VIX low", "VIX mid", "VIX high"} <= set(first["base_rate"]["by_vix"])
    # stored labels equal to the price-derived ones: agreement 100%
    sel = bm._touch_arrays(inp, inp.member.to_numpy(bool), bm.Params())
    rows = np.argwhere(np.isfinite(sel["touch10_5"]))
    lab = pd.DataFrame({"instrument_id": inp.close.columns[rows[:, 1]], "as_of": idx[rows[:, 0]],
                        "touch10_5": sel["touch10_5"][rows[:, 0], rows[:, 1]],
                        "touch10_10": sel["touch10_10"][rows[:, 0], rows[:, 1]]})  # fmt: skip
    inp.labels = lab
    r = bm.study(inp)
    assert r["base_rate"]["label_agreement"] == 1.0
    assert r["base_rate"]["all"]["touch10_5"] == first["base_rate"]["all"]["touch10_5"]


def test_preceded_finds_a_planted_feature_and_news_and_text_report():
    inp, _ = market()
    idx, cols = inp.close.index, inp.close.columns
    base = bm.study(inp)
    assert base["preceded"] is None
    # a feature that is high before every episode start and random otherwise
    rng = np.random.default_rng(5)
    c_arr = inp.close.ffill().to_numpy(float)
    big = bm.best_close(c_arr, 3) >= 0.10
    rows = []
    for t in range(len(idx)):
        for j in range(30):
            v = 0.95 if big[t, j] else rng.random()
            rows.append((int(cols[j]), idx[t], v, rng.random(), 10 if big[t, j] else 50))
    inp.features = pd.DataFrame(rows, columns=["instrument_id", "as_of", "planted", "noise", "days_to_event"])
    inp.features["days_since_event"] = 40
    news = [(int(cols[j]), idx[t + 1]) for t in range(60, 340, 28) for j in [(t - 60) // 28 % 30]]
    inp.news = pd.DataFrame(news, columns=["instrument_id", "date"])
    r = bm.study(inp)
    feats = {x["feature"]: x for x in r["preceded"]["features"]}
    assert "planted" in feats and feats["planted"]["lift"] > 2
    assert "noise" not in feats or feats["noise"]["lift"] < 2
    assert r["kinds"][0]["news_near"] is not None and r["kinds_baseline_news"] is not None
    txt = bm.text_report(r)
    assert "VERDICT" in txt and "BASE RATE" in txt and "planted" in txt


def test_too_few_episodes_is_said():
    inp, _ = market()
    inp.close[:] = 100.0
    inp.open[:] = 100.0
    inp.high[:] = 100.1
    r = bm.study(inp)
    assert r["verdict"]["episodes"] == 0 and "No big-move" in r["verdict"]["text"]


# ------------------------------------------------------------------ the whole job on the synthetic database
def test_run_on_the_database_agrees_with_the_stored_labels(conn):
    import datetime as dt
    import json

    from synthetic import populate

    from jineeei.db import connect
    from jineeei.research import data, features

    populate(conn, n_in=40, n_us=8, start=dt.date(2024, 6, 3))
    with data.research_connection(conn.test_url) as rc, connect(conn.test_url) as wc:
        features.run(rc, wc, "IN", with_marks=False, start=dt.date(2026, 7, 1))
        r = bm.run(rc, "IN", dt.date(2026, 7, 1), dt.date(2026, 10, 2))
    assert r["ok"] and r["base_rate"]["all"]["stock_days"] > 0
    assert r["base_rate"]["label_agreement"] == 1.0  # the study's own entry / exit rule is the stored label's
    assert r["coverage"]["outside_prices_stored"] is False  # the synthetic market only stores the liquid stocks
    json.dumps(r, default=str)
    assert "VERDICT" in bm.text_report(r)
