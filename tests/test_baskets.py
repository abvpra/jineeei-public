"""P5: signals registry and the weekly-basket evaluator."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.db import connect
from jineeei.research import baskets, data, features, signals


# ------------------------------------------------------------------ evaluator (pure)
def _fake(weeks=40, n=60, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    days = pd.date_range("2025-01-03", periods=weeks, freq="W-FRI")
    for d in days:
        for i in range(n):
            tr = rng.normal(0.0, 0.05)
            row = {"as_of": d, "symbol": f"S{i}", "ret5": rng.normal(0, 0.05)}
            for t in features.TOUCH_TARGETS:
                for h in features.TOUCH_H:
                    hit = 1 if tr >= t / 100 else -1 if tr <= -0.04 else 0
                    row[f"touch{t}_{h}"] = hit
                    row[f"trade{t}_{h}"] = tr
                    row[f"held{t}_{h}"] = 3 if hit else h
            rows.append(row)
    return pd.DataFrame(rows)


def _signal(lab, key):
    s = lab[["as_of", "symbol"]].assign(k=key(lab))
    s["rank"] = s.groupby("as_of")["k"].rank(ascending=False, method="first").astype(int)
    return s.loc[s["rank"] <= 20, ["as_of", "symbol", "rank"]]


def test_perfect_signal_is_above_luck_and_numbers_add_up():
    lab = _fake()
    good = _signal(lab, lambda d: d["trade10_15"])  # knows the future: must beat luck
    r = baskets.evaluate_signal(lab, good, cost=0.0035, top=5, target=10, h=15)
    assert r["trades"] == 200 and r["weeks"] == 40 and r["verdict"] == "above"
    top = lab.sort_values("trade10_15", ascending=False).groupby("as_of").head(5)
    assert r["avg_trade"] == pytest.approx(top["trade10_15"].mean() - 0.0035)
    assert r["touch"] == pytest.approx((top["touch10_15"] == 1).mean())
    assert r["base_trade"] == pytest.approx(lab["trade10_15"].mean() - 0.0035)
    assert r["luck_trade"][0] < r["base_trade"] < r["luck_trade"][2] < r["avg_trade"]
    assert set(r["grid"]) == {f"{t}_{h}" for t in (5, 10) for h in (5, 10, 15)}
    assert r["picks_per_week"] == 5 and 0 <= r["new_names"] <= 1 and r["by_year"]


def test_random_and_reversed_signals():
    lab = _fake(seed=2)
    rnd = _signal(lab, lambda d: np.random.default_rng(5).random(len(d)))
    assert baskets.evaluate_signal(lab, rnd, 0.0035, 5, 10, 15)["verdict"] == "inside"
    bad = _signal(lab, lambda d: -d["trade10_15"])
    assert baskets.evaluate_signal(lab, bad, 0.0035, 5, 10, 15)["verdict"] == "below"


def test_incomplete_weeks_skipped_filter_and_too_few():
    lab = _fake(weeks=5)
    lab.loc[lab["as_of"] == lab["as_of"].max(), "trade10_15"] = np.nan  # future not known yet
    s = _signal(lab, lambda d: d["trade10_15"].fillna(0))
    r = baskets.evaluate_signal(lab, s, 0.001, 5, 10, 15)
    assert r["weeks"] == 4 and r["trades"] == 20 and r["verdict"] == "too_few"
    f = baskets.evaluate_signal(lab, s, 0.001, 5, 10, 15, max_ret5=0.0)
    assert f["trades"] == 20 and f["avg_trade"] != r["avg_trade"]  # different stocks were taken


# ------------------------------------------------------------------ registry + job on the synthetic market
@pytest.fixture
def pdb(conn):
    from synthetic import populate

    populate(conn, n_in=40, n_us=8, start=dt.date(2024, 1, 1))
    with data.research_connection(conn.test_url) as rc, connect(conn.test_url) as wc:
        features.run(rc, wc, "IN", start=dt.date(2025, 9, 1), with_marks=False)
    return conn


def test_sync_copies_rules_with_ranks(pdb):
    done = signals.sync(pdb, "IN")
    assert done["movers_momentum"] > 0 and done["marks_default"] == 0  # marks left empty here
    s = data.query("SELECT * FROM signals_daily WHERE market = 'IN' AND signal = 'movers_momentum'",
                   conn=pdb)  # fmt: skip
    f = data.query("SELECT as_of, symbol, rule_momentum, rule_momentum_rank FROM features_daily "
                   "WHERE market = 'IN'", conn=pdb)  # fmt: skip
    m = s.merge(f, on=["as_of", "symbol"])
    assert len(m) == len(s) and (m["rank"] == m["rule_momentum_rank"]).all()
    assert s.groupby("as_of")["rank"].min().eq(1).all() and s["rank"].max() <= signals.TOP_KEEP
    again = signals.sync(pdb, "IN")  # only the last days are copied again; nothing doubles
    assert again["movers_momentum"] < done["movers_momentum"]
    n = pdb.execute(
        "SELECT count(*) FROM signals_daily WHERE signal = 'movers_momentum'"
    ).fetchone()[0]
    assert n == len(s)


def test_baskets_run_scores_every_signal_and_a_cheat_wins(pdb):
    signals.sync(pdb, "IN")
    lab = data.query("SELECT as_of, symbol, trade10_15 FROM labels_daily WHERE market = 'IN' "
                     "AND trade10_15 IS NOT NULL", conn=pdb)  # fmt: skip
    for d, g in lab.groupby("as_of"):  # a signal that peeks at the future
        signals.write(pdb, "IN", "cheat", d.date(), g.set_index("symbol")["trade10_15"])
    with data.research_connection(pdb.test_url) as rc, connect(pdb.test_url) as wc:
        res = baskets.run(rc, wc, "IN", reps=100)
    sg = res["signals"]
    assert {"cheat", "movers_momentum"} <= set(sg)
    assert sg["cheat"]["verdict"] == "above" and sg["cheat"]["trades"] >= 150
    assert sg["movers_momentum"]["weeks"] >= 30
    stored = pdb.execute("SELECT signal, verdict FROM signal_eval WHERE market = 'IN'").fetchall()
    assert ("cheat", "above") in stored
    text = baskets.text_report(res)
    assert "Weekly baskets IN" in text and "cheat" in text and "Grid for cheat" in text
    with pytest.raises(ValueError):
        baskets.run(None, None, "IN", target=7)


def test_cli_registered():
    from jineeei.cli import build_parser, cmd_baskets, cmd_signals

    a = build_parser().parse_args(["baskets", "--market", "IN", "--top", "3", "--target", "5",
                                   "--horizon", "10", "--max-ret5", "0.08"])  # fmt: skip
    assert a.fn is cmd_baskets and a.top == 3 and a.target == 5 and a.max_ret5 == 0.08
    assert build_parser().parse_args(["signals", "--rebuild"]).fn is cmd_signals
