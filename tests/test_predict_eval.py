"""Prediction evaluation: replayed marks match what the engine said on the day, predictions use
only outcomes known on the day, and the accuracy numbers tell a real signal from noise."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import data, marks, predict_eval

PRICE_W = {"valuation": 0, "fii": 0, "dii": 0, "results": 0, "quality": 0}  # price-only test


# ------------------------------------------------------------------ pure functions
def _market(n=60, days=260, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-01-01", periods=days)
    rets = rng.normal(0, 0.02, (days, n))
    wide = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=range(1, n + 1))
    return wide, rng


def _marks_from(wide, values_by_day, days):
    rows = []
    for d in days:
        v = values_by_day(d)
        for iid, total in v.items():
            rows.append({"as_of": d.date(), "symbol": f"S{iid}", "instrument_id": iid,
                         "total": float(total), "eligible": True})  # fmt: skip
    return pd.DataFrame(rows)


def test_planted_signal_is_found_and_noise_is_not():
    wide, rng = _market()
    h = 5
    days = wide.index[:-h]
    fwd = wide.shift(-h) / wide - 1

    def clairvoyant(d):  # marks that partly know the future: what a working model looks like
        f = fwd.loc[d]
        return marks.pct(f + rng.normal(0, f.std() * 1.5, len(f)))

    def noise(d):
        return pd.Series(rng.uniform(0, 100, wide.shape[1]), index=wide.columns)

    start = days[100].date()
    good = predict_eval.outcomes(_marks_from(wide, clairvoyant, days), wide, (h,))
    acc = predict_eval.daily_accuracy(good)
    s = predict_eval.summarise(good, acc, start, reps=100)[str(h)]
    assert s["rank_ic"] > 0.3 and s["hit_rate"] > 0.6 and s["verdict"] == "better than luck"
    assert s["spread"] > 0 and s["top10_excess"] > s["top10_band"][1]

    bad = predict_eval.outcomes(_marks_from(wide, noise, days), wide, (h,))
    s = predict_eval.summarise(bad, predict_eval.daily_accuracy(bad), start, reps=100)[str(h)]
    assert abs(s["rank_ic"]) < 0.05 and 0.45 < s["hit_rate"] < 0.55
    assert s["verdict"] == "inside the luck band: no evidence yet"


def test_predictions_use_only_outcomes_known_that_day():
    wide, rng = _market()
    days = wide.index[:-1]
    m = _marks_from(
        wide, lambda d: pd.Series(rng.uniform(0, 100, wide.shape[1]), index=wide.columns), days
    )
    d = days[150]
    before = predict_eval.outcomes(m, wide, (5,))
    later = wide.copy()
    later.loc[later.index > d] *= rng.uniform(
        0.5, 1.5, later.loc[later.index > d].shape
    )  # rewrite the future
    after = predict_eval.outcomes(m, later, (5,))
    key = lambda o: o.loc[o["as_of"] == d.date()].set_index("symbol")["predicted_excess"]
    pd.testing.assert_series_equal(key(before), key(after))
    assert key(before).notna().all()  # enough earlier outcomes to calibrate
    first = before.loc[before["as_of"] == days[3].date(), "predicted_excess"]
    assert first.isna().all()  # too early: nothing known yet, so no prediction
    tail = before.loc[before["as_of"] == days[-1].date()]
    assert tail["actual_return"].isna().all() and tail["target_date"].isna().all()  # future


# ------------------------------------------------------------------ against the database
@pytest.fixture
def pdb(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=45, n_us=8, start=dt.date(2021, 1, 4))
    populate_fundamentals(conn)
    return conn


def test_replayed_marks_match_the_engine_on_that_day(pdb):
    """No look-ahead: the evaluator's marks for a past day equal what `marks.load` + `score`
    give when run as of that day."""
    w = predict_eval.eval_weights("IN", PRICE_W)
    day = dt.date(2026, 8, 3)
    with data.research_connection(pdb.test_url) as rc:
        hist = predict_eval.History(rc, "IN", dt.date(2026, 6, 1), dt.date(2026, 10, 16))
        mine = predict_eval.score_day(hist, day, w).set_index("symbol")
        ref = marks.score(marks.load(rc, "IN", day), w).set_index("symbol")
    assert len(mine) >= 30 and set(mine.index) == set(ref.index)
    pd.testing.assert_series_equal(
        mine["total"], ref["total"].reindex(mine.index), check_names=False
    )


def test_run_stores_marks_outcomes_and_accuracy(pdb):
    from jineeei.db import connect

    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        res = predict_eval.run(
            rc, wc, "IN", months=3, horizons=(1, 5), weight_overrides=PRICE_W, reps=50
        )
        assert res["ok"] and "news" not in res["weights"] and res["weights"]["momentum"] == marks.weights("IN")["momentum"]  # the live config (30 since the owner-approved change)
        n_marks = wc.execute("SELECT count(DISTINCT as_of) FROM prediction_marks").fetchone()[0]
        acc = wc.execute("SELECT horizon, count(*), avg(hit_rate), avg(n) FROM prediction_accuracy "
                         "GROUP BY horizon ORDER BY 1").fetchall()  # fmt: skip
        open_ = wc.execute("SELECT count(*) FROM prediction_outcomes WHERE horizon = 5 "
                           "AND actual_return IS NULL").fetchone()[0]  # fmt: skip
        assert n_marks > 100 and [a[0] for a in acc] == [1, 5]
        assert all(
            0.35 < a[2] < 0.65 and a[3] >= 30 for a in acc
        )  # random prices: about a coin flip
        assert open_ > 0  # the last 5 sessions are still waiting for their outcome
        s = res["summary"]["5"]
        assert s["days"] > 30 and "luck" in s["verdict"] or "independent" in s["verdict"]
        assert "accuracy" in predict_eval.report(res)

        # the nightly re-run scores nothing again and keeps one row per stock/day/horizon
        before = wc.execute("SELECT count(*) FROM prediction_outcomes").fetchone()[0]
        again = predict_eval.run(
            rc, wc, "IN", months=3, horizons=(1, 5), weight_overrides=PRICE_W, reps=20
        )
        runs = wc.execute(
            "SELECT params->>'newly_scored' FROM prediction_runs ORDER BY id"
        ).fetchall()
        assert again["ok"] and runs[-1][0] == "0"
        assert wc.execute("SELECT count(*) FROM prediction_outcomes").fetchone()[0] == before


def test_prediction_test_page_data(pdb, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.db import connect
    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", pdb.test_url)
    services.CACHE.clear()
    c = TestClient(create_app())
    r = c.get("/api/prediction-test/IN")
    assert r.status_code == 409 and r.json()["code"] == "no_data"  # nothing tested yet: says how
    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        predict_eval.run(rc, wc, "IN", months=3, horizons=(1, 5), weight_overrides=PRICE_W, reps=20)
    d = c.get("/api/prediction-test/IN?horizon=20").json()  # not tested: falls back to a tested one
    assert d["horizon"] == 5 and d["horizons"] == [1, 5] and d["model"] == "marks"
    assert d["summary"]["days"] > 30 and len(d["daily"]) == d["summary"]["days"]
    assert [x["decile"] for x in d["deciles"]] == list(range(1, 11))
    assert d["growth"] and d["latest"] and d["pending"]["predictions"] > 0
    keys = {x["key"] for x in d["components"]}
    assert "total" in keys and "momentum" in keys and "valuation" not in keys
    day = d["daily"][10]["as_of"]
    dd = c.get(f"/api/prediction-test/IN/day/{day}?horizon=5").json()
    assert dd["as_of"] == day and len(dd["top"]) == 15 and dd["top"][0]["rank"] == 1
    assert dd["accuracy"]["n"] == d["daily"][10]["n"]
    sym = d["latest"][0]["symbol"]
    sp = c.get(f"/api/stock/IN/{sym}/prediction").json()
    assert sp["symbol"] == sym and sp["horizons"] == [1, 5] and len(sp["days"]["1"]) > 30
    one = sp["days"]["1"]
    assert {"as_of", "close", "total", "predicted_excess", "hit", "actual_excess"} <= set(one[0])
    sm = sp["summary"]["1"]
    assert sm["right"] + sm["wrong"] == sm["n"] and sm["band"][0] < 0.5 < sm["band"][1]
    assert any(x["hit"] is None and x["predicted_excess"] is not None for x in one[-2:])  # waiting
    assert c.get("/api/stock/IN/ZZZ/prediction").status_code == 409
    sec = c.get(f"/api/stock/IN/{sym}/marks").json()["sector_peers"]
    assert sec["by"] in ("market value", "traded value", None) and len(sec["rows"]) <= 5
    wi = c.get(f"/api/prediction-test/IN/whatif?horizon=5&symbol={sym}").json()
    ref = (
        d["summary"]
        if d["horizon"] == 5
        else c.get("/api/prediction-test/IN?horizon=5").json()["summary"]
    )
    assert not wi["custom"] and wi["new"] == wi["default"] and wi["new"]["days"] == ref["days"]
    assert abs(wi["new"]["hit_rate"] - ref["hit_rate"]) < 0.005  # same answer as the stored test
    assert abs(wi["new"]["rank_ic"] - ref["rank_ic"]) < 0.005
    assert abs(wi["new"]["top10_excess"] - ref["top10_excess"]) < 1e-4
    assert wi["stock"]["summary"]["n"] == sp["summary"]["5"]["n"] and wi["components"]
    assert abs(sum(wi["shares"].values()) - 1) < 1e-9
    other = c.get(
        f"/api/prediction-test/IN/whatif?horizon=5&symbol={sym}&w=momentum:30,near_high:0"
    ).json()
    assert other["custom"] and other["new"]["rank_ic"] != wi["new"]["rank_ic"]
    assert other["default"] == wi["default"] and other["weights"]["momentum"] == 30
    assert (
        c.get(
            "/api/prediction-test/IN/whatif?horizon=5&w=momentum:0,quality:0,near_high:0,low_vol:0,comeback:0,results:0,fii:0,dii:0,valuation:0,delivery:0"
        ).status_code
        == 409
    )
    assert c.get("/api/prediction-test/IN/whatif?w=momentum:abc").status_code == 422
    st = c.get("/api/prediction-test/IN/stocks?horizon=1").json()
    assert st["counts"]["stocks"] == len(st["stocks"]) > 20 and st["rules"]["worked"] == 0.6
    assert {x["status"] for x in st["stocks"]} <= {"worked", "failed", "mixed"}
    assert st["luck"]["worked"] > 0 and "profile" in st and st["window"]["start"]
    csv = c.get("/api/prediction-test/IN/stocks.csv?horizon=1")
    assert (
        csv.headers["content-type"].startswith("text/csv")
        and "attachment" in csv.headers["content-disposition"]
    )
    assert (
        csv.text.splitlines()[0].startswith("symbol,name,status")
        and "c_momentum" in csv.text.splitlines()[0]
    )
    assert c.get("/api/prediction-test/IN/day/2020-01-01").status_code == 409


# ------------------------------------------------------------------ per-stock scorecard
def _oc_for_stocks(n_days=60, h=1, seed=3):
    """30 stocks: A* always called right, B* always wrong, C* a coin flip."""
    rng = np.random.default_rng(seed)
    days = [d.date() for d in pd.bdate_range("2026-07-01", periods=n_days)]
    rows = []
    for d in days:
        for k in range(30):
            sym = ("A" if k < 10 else "B" if k < 20 else "C") + str(k)
            pred = rng.choice([-1, 1]) * 0.01
            act = (
                pred * 2
                if sym[0] == "A"
                else -pred * 2
                if sym[0] == "B"
                else rng.choice([-1, 1]) * 0.02
            )
            rows.append({"as_of": d, "symbol": sym, "horizon": h, "total": 50 + 50 * np.sign(pred),
                         "predicted_excess": pred, "actual_excess": act, "actual_return": act})  # fmt: skip
    return pd.DataFrame(rows), days[0]


def test_stock_scorecard_sorts_worked_from_failed_and_profiles_the_difference():
    oc, start = _oc_for_stocks()
    traits = pd.DataFrame({"vol": [0.2 if s[0] == "A" else 0.6 if s[0] == "B" else 0.4
                                   for s in sorted(oc["symbol"].unique())],
                           "sector": "Tech"}, index=sorted(oc["symbol"].unique()))  # fmt: skip
    sc = predict_eval.stock_scorecard(oc, traits, start, oc["as_of"].max())
    st = sc.set_index("symbol")["status"]
    assert (st[[s for s in st.index if s[0] == "A"]] == "worked").all()
    assert (st[[s for s in st.index if s[0] == "B"]] == "failed").all()
    assert (st[[s for s in st.index if s[0] == "C"]] == "mixed").sum() >= 8  # coin flips
    a = sc.set_index("symbol").loc["A0"]
    assert a["hit_rate"] == 1.0 and a["clear"] and a["edge"] > 0 and a["n_eff"] == 60
    assert sc.set_index("symbol").loc["B10", "edge"] < 0
    prof = predict_eval.failure_profile(sc)
    assert prof["enough"] and prof["traits"][0]["key"] == "vol" and prof["traits"][0]["notable"]
    assert prof["hints"] and "volatility" in prof["hints"][0]["text"]  # points at the real cause
    luck = predict_eval.luck_expectation(sc)
    assert 0 < luck["worked"] < 10 and luck["stocks"] == 30


def test_long_horizons_have_few_independent_periods_so_luck_explains_a_lot():
    oc, start = _oc_for_stocks(n_days=45, h=20)
    sc = predict_eval.stock_scorecard(oc, pd.DataFrame(index=sorted(oc["symbol"].unique())), start,
                                      oc["as_of"].max())  # fmt: skip
    luck = predict_eval.luck_expectation(sc)
    assert sc["n_eff"].max() < 3 and luck["worked"] > 0.25 * len(sc)  # luck alone fills a third


def test_run_stores_the_stock_scorecard(pdb):
    from jineeei.db import connect

    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        res = predict_eval.run(
            rc, wc, "IN", months=3, horizons=(1, 5), weight_overrides=PRICE_W, reps=20
        )
        rows = wc.execute(
            "SELECT horizon, status, count(*) FROM prediction_stocks GROUP BY 1, 2"
        ).fetchall()
        assert {r[0] for r in rows} == {1, 5} and {r[1] for r in rows} <= {
            "worked",
            "failed",
            "mixed",
        }
        one = wc.execute("SELECT symbol, hit_rate, n, traits FROM prediction_stocks WHERE horizon = 1 "
                         "LIMIT 1").fetchone()  # fmt: skip
        assert 0 <= one[1] <= 1 and one[2] >= 10
        assert {"vol", "beta", "size_pct", "c_momentum", "sector"} <= set(one[3])
        assert res["params"]["stocks"]["1"]["stocks"] > 20 and "by stock" in predict_eval.report(
            res
        )
        total = wc.execute("SELECT count(*) FROM prediction_stocks").fetchone()[0]
        predict_eval.run(rc, wc, "IN", months=3, horizons=(1, 5), weight_overrides=PRICE_W, reps=20)
        assert (
            wc.execute("SELECT count(*) FROM prediction_stocks").fetchone()[0] == total
        )  # rebuilt
