"""Stock > Ranking: one stock's place in Marks, each Movers rule, the models, the pool, the Evaluator and paper lists."""

import datetime as dt
import json

import pytest

from jineeei.research import features
from jineeei.web import services

D = dt.date
AS_OF = D(2026, 10, 16)


def put_feature(conn, symbol, iid, as_of, marks_rank, rules=None):
    rules = rules or {}
    cols = [
        "market",
        "as_of",
        "symbol",
        "instrument_id",
        "close",
        "marks_total",
        "marks_coverage",
        "marks_rank",
    ]
    vals = ["IN", as_of, symbol, iid, 100.0, 80.0 - marks_rank, 0.9, marks_rank]
    for k, (score, rank) in rules.items():
        cols += [f"rule_{k}", f"rule_{k}_rank"]
        vals += [score, rank]
    conn.execute(
        f"INSERT INTO features_daily ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})",
        vals,
    )


@pytest.fixture
def seeded(conn):
    conn.execute("DELETE FROM features_daily")
    syms = ["AAA", "BBB", "CCC", "DDD"]
    for i, s in enumerate(syms, 1):
        put_feature(conn, s, i, AS_OF, i, {"momentum": (2.0 - i / 10, i)} if s != "DDD" else None)
    for k in range(1, 6):  # five sessions earlier AAA was ranked lower
        d = AS_OF - dt.timedelta(days=k)
        put_feature(conn, "AAA", 1, d, 1 + k, {"momentum": (1.0, 1 + k)})
    conn.execute(
        "INSERT INTO signals_daily (market, as_of, signal, symbol, score, rank) VALUES ('IN', %s, 'ml_lgbm_shallow', 'AAA', 0.31, 4)",
        (AS_OF,),
    )
    conn.execute(
        "INSERT INTO signals_daily (market, as_of, signal, symbol, score, rank) VALUES ('IN', %s, 'ml_ensemble', 'AAA', 0.97, 2)",
        (AS_OF,),
    )
    picks = [
        {
            "symbol": "AAA",
            "scored": True,
            "chosen": True,
            "ensemble_pct": 0.97,
            "agree": 3,
            "voters": 4,
            "p": {"lgbm_shallow": 0.31, "logistic": 0.2},
            "pct": {"lgbm_shallow": 0.99, "logistic": 0.8},
            "why": [["Momentum", 0.4]],
        }
    ]
    conn.execute(
        "INSERT INTO pool_runs (market, as_of, params, models, picks, top) VALUES ('IN', %s, '{}', '{}', %s::jsonb, '[]'::jsonb)",
        (AS_OF, json.dumps(picks)),
    )
    conn.execute(
        "INSERT INTO recommended_pool (market, symbol, source, detail, added_on, rank) VALUES ('IN', 'AAA', 'movers', 'momentum', %s, 1)",
        (AS_OF,),
    )
    conn.execute(
        "INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks, evaluator_version) "
        "VALUES ('IN', %s, 'AAA', 'pool', 20, 'amber', 58, 0, 1, 0, 0, '[]'::jsonb, 1)", (AS_OF,))  # fmt: skip
    conn.commit()
    return conn


def test_ranking_collects_every_ranking_for_a_stock(seeded):
    r = services.stock_ranking(seeded, "IN", "AAA")
    assert r["as_of"] == AS_OF.isoformat() and r["universe"] == 4
    marks = next(a for a in r["algos"] if a["key"] == "marks_default")
    assert (
        marks["rank"] == 1
        and marks["of"] == 4
        and marks["pct"] == pytest.approx(100.0)
        and marks["prev_rank"] == 6
    )  # up five places
    mom = next(a for a in r["algos"] if a["key"] == "movers_momentum")
    assert mom["satisfied"] and mom["rank"] == 1 and mom["of"] == 3  # three stocks satisfy it today
    assert not next(a for a in r["algos"] if a["key"] == "movers_breakout_volume")["satisfied"]
    assert r["satisfied"] == 1 and set(r["rule_labels"]) >= {"momentum"}
    lg = next(x for x in r["models"] if x["key"] == "lgbm_shallow")
    assert (
        lg["pct"] == pytest.approx(99.0)
        and lg["top50"]["rank"] == 4
        and lg["p"] == pytest.approx(0.31)
    )
    e = r["ensemble"]
    assert e["chosen"] and e["agree"] == 3 and e["top50"]["rank"] == 2
    assert r["pool"][0]["source"] == "movers" and r["pool"][0]["detail"] == "momentum"
    assert r["evaluation"]["verdict"] == "amber"


def test_ranking_for_a_stock_that_satisfies_nothing_and_for_an_unknown_one(seeded):
    r = services.stock_ranking(seeded, "IN", "DDD")
    assert (
        r["satisfied"] == 0
        and r["models"] == []
        and r["ensemble"] is None
        and r["pool"] == []
        and r["evaluation"] is None
    )
    assert not any(a["satisfied"] for a in r["algos"] if a["kind"] == "rule")
    with pytest.raises(services.NoData):
        services.stock_ranking(seeded, "IN", "ZZZ")


def test_every_movers_rule_has_a_column(seeded):
    r = services.stock_ranking(seeded, "IN", "AAA")
    assert {a["key"] for a in r["algos"] if a["kind"] == "rule"} == {
        f"movers_{k}" for k in features.RULE_NAMES
    }


def test_a_stored_ensemble_without_votes_counts_them_from_the_models_and_never_shows_question_marks(seeded):
    # no pool pick: only the stored top-50 rows (ml_ensemble, ml_lgbm_shallow and the 2-week return model) exist for this stock
    seeded.execute("DELETE FROM pool_runs")
    seeded.execute(
        "INSERT INTO signals_daily (market, as_of, signal, symbol, score, rank) VALUES ('IN', %s, 'ml_returns', 'AAA', 0.034, 7)", (AS_OF,))  # fmt: skip
    seeded.commit()
    r = services.stock_ranking(seeded, "IN", "AAA")
    e = r["ensemble"]
    assert e["agree"] is None and e["voters"] is None  # no model gave a percentile: "not stored", not 0 of 0
    ret = next(x for x in r["models"] if x["key"] == "returns")
    assert ret["p"] is None and ret["expected"] == pytest.approx(0.034)  # an expected return, never a "chance of +10%"
    lg = next(x for x in r["models"] if x["key"] == "lgbm_shallow")
    assert lg["p"] == pytest.approx(0.31) and "expected" not in lg


def test_the_vote_is_counted_from_the_models_that_scored_the_stock(seeded):
    picks = [{"symbol": "AAA", "scored": True, "chosen": False, "ensemble_pct": 0.9, "agree": None, "voters": None,
              "p": {"lgbm_shallow": 0.3, "logistic": 0.2, "lgbm_deep": 0.1}, "pct": {"lgbm_shallow": 0.95, "logistic": 0.85, "lgbm_deep": 0.4}}]  # fmt: skip
    seeded.execute("UPDATE pool_runs SET picks = %s::jsonb", (json.dumps(picks),))
    seeded.commit()
    e = services.stock_ranking(seeded, "IN", "AAA")["ensemble"]
    assert (e["agree"], e["voters"]) == (2, 3)  # two of the three are in their top fifth


def test_the_ranking_tab_script_has_no_question_marks_and_a_return_column():
    from pathlib import Path

    js = (Path(__file__).parent.parent / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    assert '?? "?"' not in js.split("function renderStockRanking")[1].split("async function")[0]
    assert "Expected 2-week return" in js and "returns: " in js
