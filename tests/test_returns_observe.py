"""The 2-week return objective in the Observation tracker: ret10 / ret10_x on the cohort rows (point in time, after costs, benchmark-adjusted), the
regression + quantile meta model (walk-forward with the purge gap, judged by basket return after costs against the volatility baseline and
random candidates), and the page numbers."""

from __future__ import annotations

import datetime as dt
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from test_observe import CFG, cfg_with, make_frame, put_pool, put_run, sessions_of
from test_returns import RCFG, adj_open_close
from test_trades import mkt  # noqa: F401

from jineeei.research import observe, observe_meta, observe_stats, returns

RET_CFG = cfg_with(meta={"objective": "returns", "min_days": 10, "reps": 150})


# ----------------------------------------------------------------------------- cohort labels
def run_cohort(conn, symbol="IN001", back=40):
    s = sessions_of(conn)
    day = s[-back]
    put_pool(conn, symbol, day)
    put_run(conn, day, chosen=[symbol], top=["IN002"])
    conn.commit()
    observe.run(conn, "IN", analyse=False, today=s[-1], cfg=CFG)
    return s, day


def row(conn, symbol, day, kind="cohort"):
    r = conn.execute("SELECT status, ret10, bench10, ret10_x, ret_d10 FROM observation_cohorts WHERE market = 'IN' AND symbol = %s AND entry_day = %s AND kind = %s", (symbol, day, kind)).fetchone()
    return None if r is None else {"status": r[0], "ret10": r[1], "bench10": r[2], "ret10_x": r[3], "ret_d10": r[4]}


def test_a_completed_row_gets_ret10_after_costs_and_ret10_x_minus_the_benchmark(mkt):  # noqa: F811
    _, day = run_cohort(mkt)
    r = row(mkt, "IN001", day)
    assert r["status"] == "complete" and r["ret10"] is not None and r["ret10_x"] is not None
    bars = adj_open_close(mkt, "IN001")
    i = [b[0] for b in bars].index(day)
    want = bars[i + 10][2] / bars[i + 1][1] - 1 - RCFG["cost"]["IN"]  # the next open, the close of session 10, the round trip off
    assert r["ret10"] == pytest.approx(want, abs=1e-4)
    assert r["ret10"] == pytest.approx(r["ret_d10"] - RCFG["cost"]["IN"], abs=1e-4)  # the same move the path stored, less the cost
    assert r["ret10_x"] == pytest.approx(r["ret10"] - r["bench10"], abs=1e-5) and np.isfinite(r["bench10"])


def bench_row(conn, d, name="NIFTY 500"):
    r = conn.execute("SELECT open, close FROM index_daily WHERE market = 'IN' AND index_name = %s AND trade_date = %s", (name, d)).fetchone()
    return float(r[0]), float(r[1])


def test_the_benchmark_runs_over_the_same_entry_date_and_exit_date_as_the_stock_with_the_same_cost(mkt):  # noqa: F811
    s, day = run_cohort(mkt)
    r = row(mkt, "IN001", day)
    sess = [x for x in s if x > day][:10]
    entry_day, exit_day = sess[0], sess[-1]  # the stock is bought at the open of sess[0] and valued at the close of sess[-1]
    want = bench_row(mkt, exit_day)[1] / bench_row(mkt, entry_day)[0] - 1 - RCFG["cost"]["IN"]  # the index's open of the SAME entry day, its close of the SAME exit day, the SAME cost
    assert r["bench10"] == pytest.approx(want, abs=1e-5)
    stored = mkt.execute("SELECT label_version, bench_entry_date, bench_exit_date, bench_ref FROM observation_cohorts WHERE symbol = 'IN001' AND entry_day = %s AND kind = 'cohort'", (day,)).fetchone()
    assert stored == (RCFG["label"]["version"], entry_day, exit_day, "open")  # the dates it used are stored, so a row can be audited
    # the stock and its benchmark carry the cost the same way: a stock that moves exactly like the index is "beyond the market" by exactly 0
    assert RCFG["cost"]["IN"] > 0 and r["ret10_x"] == pytest.approx(r["ret10"] - r["bench10"], abs=1e-5)


def test_the_benchmark_is_nifty_500_not_nifty_100(mkt):  # noqa: F811
    s, day = run_cohort(mkt)
    before = row(mkt, "IN001", day)["bench10"]
    mkt.execute("UPDATE index_daily SET close = close * 2, open = open * 2 WHERE index_name = 'NIFTY 100'")  # the old benchmark: must not matter
    mkt.commit()
    observe.relabel(mkt, "IN", CFG, s[-1], force=True)
    assert row(mkt, "IN001", day)["bench10"] == pytest.approx(before, abs=1e-6)
    exit_day = [x for x in s if x > day][9]
    mkt.execute("UPDATE index_daily SET close = close * 1.5 WHERE index_name = 'NIFTY 500' AND trade_date = %s", (exit_day,))
    mkt.commit()
    observe.relabel(mkt, "IN", CFG, s[-1], force=True)
    assert row(mkt, "IN001", day)["bench10"] != pytest.approx(before, abs=1e-3)  # NIFTY 500's own exit-day close moves it


def test_a_benchmark_day_that_is_missing_gives_no_benchmark_not_a_stale_close(mkt):  # noqa: F811
    s, day = run_cohort(mkt)
    exit_day = [x for x in s if x > day][9]
    mkt.execute("DELETE FROM index_daily WHERE index_name = 'NIFTY 500' AND trade_date = %s", (exit_day,))  # a gap exactly on the exit date
    mkt.commit()
    observe.relabel(mkt, "IN", CFG, s[-1], force=True)
    r = row(mkt, "IN001", day)
    assert r["ret10"] is not None and r["bench10"] is None and r["ret10_x"] is None  # the day before is NOT used in its place


def test_a_missing_entry_open_falls_back_to_the_previous_close_and_says_so(mkt):  # noqa: F811
    s, day = run_cohort(mkt)
    entry_day = next(x for x in s if x > day)
    mkt.execute("UPDATE index_daily SET open = NULL WHERE index_name = 'NIFTY 500' AND trade_date = %s", (entry_day,))
    mkt.commit()
    observe.relabel(mkt, "IN", CFG, s[-1], force=True)
    ref = mkt.execute("SELECT bench_ref, bench_entry_date FROM observation_cohorts WHERE symbol = 'IN001' AND entry_day = %s AND kind = 'cohort'", (day,)).fetchone()
    assert ref[0] == "prev_close" and ref[1] == day  # the close of the decision day, written down as such
    assert row(mkt, "IN001", day)["bench10"] is not None


def test_bench_window_helper_needs_exact_dates():
    bars = pd.DataFrame({"open": [100.0, 101.0, np.nan], "close": [100.5, 102.0, 103.0]}, index=pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]))
    w = returns.bench_window(bars, dt.date(2026, 1, 6), dt.date(2026, 1, 7))
    assert w["entry"] == 101.0 and w["exit"] == 103.0 and w["ref"] == "open"
    assert returns.bench_window(bars, dt.date(2026, 1, 6), dt.date(2026, 1, 8)) is None  # the exit date has no row
    assert returns.bench_window(bars, dt.date(2026, 1, 4), dt.date(2026, 1, 7)) is None  # nor the entry date
    w = returns.bench_window(bars, dt.date(2026, 1, 7), dt.date(2026, 1, 7))
    assert w["entry"] == 102.0 and w["ref"] == "prev_close" and w["entry_date"] == dt.date(2026, 1, 6)
    assert returns.bench_window(pd.DataFrame(columns=["open", "close"], dtype=float), dt.date(2026, 1, 6), dt.date(2026, 1, 7)) is None


def test_the_baseline_rows_are_labelled_the_same_way(mkt):  # noqa: F811
    run_cohort(mkt)
    n = mkt.execute("SELECT count(*), count(ret10), count(ret10_x) FROM observation_cohorts WHERE kind = 'baseline' AND status = 'complete'").fetchone()
    assert n[0] > 0 and n[1] == n[0] and n[2] == n[0]


def test_an_open_row_has_no_return_label_yet(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day = s[-5]  # only four sessions after the entry
    put_pool(mkt, "IN001", day)
    put_run(mkt, day, chosen=["IN001"], top=[])
    mkt.commit()
    observe.run(mkt, "IN", analyse=False, today=s[-1], cfg=CFG)
    r = row(mkt, "IN001", day)
    assert r["status"] == "open" and r["ret10"] is None and r["ret10_x"] is None


def test_relabel_recomputes_rows_of_an_older_label_version_once_and_leaves_current_ones_alone(mkt):  # noqa: F811
    s, day = run_cohort(mkt)
    want = row(mkt, "IN001", day)
    mkt.execute("UPDATE observation_cohorts SET ret10 = 0.5, bench10 = 0.4, ret10_x = 0.1, label_version = NULL, bench_entry_date = NULL, bench_exit_date = NULL, bench_ref = NULL WHERE kind = 'cohort'")  # a row labelled the old way
    mkt.commit()
    out = observe.relabel(mkt, "IN", CFG, s[-1])
    assert out["labelled"] >= 1 and out["todo"] >= 1
    got = row(mkt, "IN001", day)
    assert got["ret10"] == pytest.approx(want["ret10"], abs=1e-9) and got["bench10"] == pytest.approx(want["bench10"], abs=1e-9) and got["ret10_x"] == pytest.approx(want["ret10_x"], abs=1e-9)
    assert mkt.execute("SELECT count(*) FROM observation_cohorts WHERE status = 'complete' AND label_version IS DISTINCT FROM %s", (RCFG["label"]["version"],)).fetchone()[0] == 0
    mkt.execute("UPDATE observation_cohorts SET ret10 = 0.5 WHERE symbol = 'IN001' AND kind = 'cohort'")
    mkt.commit()
    assert observe.relabel(mkt, "IN", CFG, s[-1])["todo"] == 0  # already at the current version: not touched again
    assert row(mkt, "IN001", day)["ret10"] == pytest.approx(0.5)
    mkt.execute("UPDATE observation_cohorts SET ret10_x = NULL WHERE symbol = 'IN001' AND kind = 'cohort'")  # a missing excess label is filled in
    mkt.commit()
    assert observe.relabel(mkt, "IN", CFG, s[-1])["labelled"] >= 1 and row(mkt, "IN001", day)["ret10_x"] is not None


def test_without_a_benchmark_ret10_is_labelled_and_ret10_x_stays_empty(mkt):  # noqa: F811
    mkt.execute("DELETE FROM index_daily")
    mkt.commit()
    _, day = run_cohort(mkt)
    r = row(mkt, "IN001", day)
    assert r["ret10"] is not None and r["ret10_x"] is None and r["bench10"] is None  # never a guess


def test_the_old_touch_labels_are_still_filled(mkt):  # noqa: F811
    _, day = run_cohort(mkt)
    r = mkt.execute("SELECT win, best_gain, worst_drop, ret_d10, touch_up10 FROM observation_cohorts WHERE symbol = 'IN001' AND entry_day = %s AND kind = 'cohort'", (day,)).fetchone()
    assert r[0] is not None and r[1] is not None and r[2] is not None and r[3] is not None and r[4] is not None


# ----------------------------------------------------------------------------- the regression meta model
def ret_frame(n_days=90, per_day=6, seed=21, skill=0.8, vol_pull=0.0, flip_after=None, noise=0.03) -> pd.DataFrame:
    """Pool candidates. ret5 carries a real signal for the 2-week return (skill); vol20 pulls the return up when vol_pull > 0 (the volatility trap);
    ensemble_pct is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2026-01-05", periods=n_days):
        for j in range(per_day):
            ret5, ens, vol = float(rng.normal(0.0, 0.08)), float(rng.uniform(0.8, 1.0)), float(rng.uniform(0.01, 0.06))
            y = skill * ret5 + vol_pull * vol + float(rng.normal(0, noise))
            if flip_after is not None and d >= flip_after:
                y = -y
            rows.append({"symbol": f"S{j}", "entry_day": d, "win": int(y > 0.02), "ret5": ret5, "ensemble_pct": ens, "vol20": vol, "top_rank": j + 1, "ret10": y - 0.0035,
                         "ret10_x": y, "ret_d10": y, "features": {"ret5": ret5, "ensemble_pct": ens, "vol20": vol, "top_rank": j + 1, "src_algo": 1.0, "stage_early": float(j % 2)}})  # fmt: skip
    return make_frame(rows)


def test_the_return_model_only_learns_from_rows_that_ended_before_the_held_out_block():
    df = ret_frame()
    wf = observe_meta.walk_forward(df, RET_CFG)
    assert not wf["pred"].empty and wf["folds"] and wf["pred"]["fold"].min() >= 1  # block 0 is only ever training data
    purge = RET_CFG["meta"]["purge_sessions"]
    for f in wf["folds"]:
        if not f.get("skipped"):
            assert np.busday_count(f["train_before"], f["test_from"]) >= purge and f["n_train"] > 0
    assert {"q10", "q50", "q90", "score"} <= set(wf["pred"].columns)
    assert (wf["pred"]["q10"] <= wf["pred"]["q90"]).all()


def test_the_return_model_cannot_see_the_future():
    df = ret_frame()
    a = observe_meta.walk_forward(df, RET_CFG)
    cut = pd.Timestamp(next(f for f in a["folds"] if f["fold"] == 4)["test_from"])
    b = observe_meta.walk_forward(ret_frame(flip_after=cut), RET_CFG)  # every outcome from the fold-4 block on is turned around
    for fold in (3, 4):  # trained and predicted before any flipped row could be an input
        pa, pb = a["pred"][a["pred"]["fold"] == fold].sort_values("id"), b["pred"][b["pred"]["fold"] == fold].sort_values("id")
        assert len(pa) and np.allclose(pa["score"].to_numpy(), pb["score"].to_numpy())
    assert not np.allclose(a["pred"][a["pred"]["fold"] == 5].sort_values("id")["score"], b["pred"][b["pred"]["fold"] == 5].sort_values("id")["score"])


def test_a_real_signal_passes_against_the_volatility_baseline_and_random_candidates():
    res = observe_meta.run(ret_frame(), RET_CFG)
    assert res["status"] == "passed", res.get("why")
    assert res["objective"] == "returns" and res["target"] == "ret10_x" and res["reorders_recommended"] is False and res["approved"] is False
    c = res["compare"]
    assert c["model"]["mean"] > c["random"]["mean"] and c["model"]["median"] > c["random"]["median"]
    assert c["model"]["mean"] > c["volatility"]["mean"] and c["ic"]["mean"] > 0.2 and c["ic"]["share_pos"] > 0.7
    assert c["deciles"]["rows"] and c["coverage"]["coverage"] is not None and c["liquid_baseline"] is None  # no baseline rows in this frame
    assert res["fit"]["top"][0]["feature"] == "ret5" and "Not applied" in res["proposal"] and "jineeei observe --approve meta" in res["proposal"]


def test_the_random_liquid_stocks_of_the_same_days_are_reported_as_a_reference():
    df = ret_frame()
    base = ret_frame(seed=99, skill=0.0).assign(kind="baseline", in_pool=False)
    base["id"] = base["id"] + 10_000
    res = observe_meta.run(pd.concat([df, base], ignore_index=True), RET_CFG)
    lb = res["compare"]["liquid_baseline"]
    assert lb["days"] > 30 and abs(lb["mean"]) < 0.01 and res["status"] == "passed"  # baseline rows are never candidates; they only give the reference


def test_no_signal_fails_and_a_short_history_is_too_few():
    assert observe_meta.run(ret_frame(skill=0.0), RET_CFG)["status"] == "failed"
    short = observe_meta.run(ret_frame(n_days=10, per_day=5), RET_CFG)
    assert short["status"] == "too_few" and short["note"] and short["reorders_recommended"] is False
    few_days = observe_meta.run(ret_frame(n_days=90), cfg_with(meta={"objective": "returns", "min_days": 500, "reps": 100}))
    assert few_days["status"] == "too_few" and "held-out weeks" in few_days["why"]


def test_the_volatility_trap_in_the_cohort_table():
    """Returns driven only by volatility: the model finds it, but the plain 'highest vol20' picks the same stocks, so it cannot beat that baseline."""
    only_vol = cfg_with(meta={"objective": "returns", "min_days": 10, "reps": 150, "features": ["vol20"], "onehot": False})  # a model that sees nothing but volatility
    res = observe_meta.run(ret_frame(skill=0.0, vol_pull=2.0), only_vol)
    assert res["status"] == "failed" and res["compare"]["ic"]["mean"] > 0.3  # it ranks well, and the volatility pick does exactly as well
    assert res["compare"]["vs"]["volatility"]["beats"] is False and res["compare"]["vs"]["volatility"]["mean_diff"] == pytest.approx(0.0, abs=1e-9)
    assert observe_meta.run(ret_frame(skill=0.8, vol_pull=2.0), RET_CFG)["status"] == "passed"  # a real signal on top of volatility does pass


def test_the_target_can_be_ret10_or_ret10_x(monkeypatch):
    df = ret_frame().assign(ret10_x=np.nan)  # no benchmark labels at all
    assert observe_meta.run(df, RET_CFG)["status"] == "too_few"  # the default target is the excess return
    rcfg = returns.load_config()
    rcfg["label"]["target"] = "ret10"
    out = observe_meta.run(df, RET_CFG, rcfg)
    assert out["target"] == "ret10" and out["status"] == "passed"


def test_the_win_objective_is_still_there_as_the_secondary_label():
    res = observe_meta.run(ret_frame(), cfg_with(meta={"objective": "win", "min_days": 10, "reps": 100}))
    assert res["model"] == "logistic" and "win_meta" in res["compare"] and res.get("objective") is None
    with pytest.raises(ValueError):
        observe_meta.objective(cfg_with(meta={"objective": "profit"}))
    assert CFG["meta"]["objective"] == "win" and observe.load_config()["meta"]["objective"] == "returns"  # the shipped default is the return objective


def test_the_scorer_orders_by_the_predicted_median_and_needs_enough_rows():
    df = ret_frame()
    scorer = observe_meta.fit_scorer(df, RET_CFG)
    assert scorer is not None
    feats = {"UP": {"ret5": 0.15, "vol20": 0.03, "ensemble_pct": 0.9}, "DOWN": {"ret5": -0.15, "vol20": 0.03, "ensemble_pct": 0.9}, "NAN": {}}
    sc = observe_meta.score_features(scorer, feats)
    assert sc["UP"] > sc["NAN"] > sc["DOWN"] and all(np.isfinite(v) for v in sc.values())
    assert observe_meta.fit_scorer(ret_frame(n_days=10, per_day=5), RET_CFG) is None
    per_risk = returns.load_config()
    per_risk["models"]["rank_by"] = "per_risk"
    sc2 = observe_meta.score_features(observe_meta.fit_scorer(df, RET_CFG, per_risk), feats)
    assert sc2["UP"] > sc2["DOWN"]


def test_only_pool_candidates_with_a_label_are_ever_trained_on():
    df = ret_frame()
    df.loc[df.index[::2], "in_pool"] = False
    wf = observe_meta.walk_forward(df, RET_CFG)
    assert set(wf["pred"]["id"]) <= set(df.loc[df["in_pool"], "id"]) and wf["n"] == int(df["in_pool"].sum())
    unlabeled = ret_frame().assign(ret10_x=np.nan)
    assert observe_meta.walk_forward(unlabeled, RET_CFG)["pred"].empty


def test_the_page_numbers_include_the_return_distributions():
    df = ret_frame(n_days=30)
    s = observe_stats.summarize(df, 20)
    assert s["ret10"]["n"] == len(df) and s["ret10"]["q10"] < s["ret10"]["q50"] < s["ret10"]["q90"] and s["ret10_x"]["share_pos"] is not None
    thin = observe_stats.summarize(make_frame([{"ret_d10": 0.01}]), 20)  # an old row without the labels
    assert thin["ret10"] is None and thin["ret10_x"] is None
    a = observe_stats.analyse(df, CFG)
    assert a["baseline"]["cohort"]["ret10"]["n"] == len(df)


def test_the_stored_analysis_carries_the_return_judgement(mkt):  # noqa: F811
    s, _ = run_cohort(mkt)
    r = observe.run(mkt, "IN", analyse=True, today=s[-1])
    res = observe_stats.latest(mkt, "IN")
    assert res["meta"]["objective"] == "returns" and r["labels"]["todo"] == 0 and isinstance(res["meta"]["status"], str)


def test_labels_do_not_change_when_the_run_is_repeated(mkt):  # noqa: F811
    s, day = run_cohort(mkt)
    a = row(mkt, "IN001", day)
    observe.run(mkt, "IN", analyse=False, today=s[-1], cfg=CFG)
    observe.run(mkt, "IN", analyse=False, today=s[-1] + dt.timedelta(days=3), cfg=CFG)
    assert row(mkt, "IN001", day) == a


# ----------------------------------------------------------------------------- folds fitted to the data
FM = {"folds": 5, "min_train_rows": 150, "min_test_rows": 40, "purge_sessions": 10}


def entry_days(per_day: list[int], start="2026-10-01") -> list:
    """A list of entry days (one element per row) from rows-per-day counts on consecutive business days."""
    days = pd.bdate_range(start, periods=len(per_day))
    return [d for d, n in zip(days, per_day, strict=True) for _ in range(n)]


def test_a_short_history_made_every_old_fold_too_small_and_the_new_plan_fits_what_there_is():
    # 528 rows on 16 days (33 a day): enough rows to train (300 needed), but the old equal-day blocks started early, so the 10-session purge left each of them < 150 training rows
    ed = entry_days([33] * 16)
    fm = FM | {"min_test_rows": 30}
    old = observe_meta.legacy_folds(ed, fm)
    assert len(old) == 5 and all(f["skipped"] for f in old)  # which fold failed: all five
    assert [f["n_train"] for f in old] == [0, 0, 0, 66, 132] and max(f["n_train"] for f in old) < fm["min_train_rows"]
    plan = observe_meta.plan_folds(ed, fm)
    assert plan["folds"] and plan["reason"] == "" and plan["days"] == 16 and plan["rows"] == 528
    for f in plan["folds"]:
        assert f["n_train"] >= fm["min_train_rows"] and f["n_test"] >= fm["min_test_rows"]
        assert pd.Timestamp(f["train_before"]) < pd.Timestamp(f["test_from"])  # the purge gap: training ends before the held-out block starts
        assert f["n_purged"] > 0
    # the same rows with the default minimum test size (40) cannot be tested at all, and the plan says so instead of silently skipping
    assert observe_meta.plan_folds(ed, FM)["folds"] == [] and "at most 132 rows qualify" in observe_meta.plan_folds(ed, FM)["reason"]


def test_the_folds_are_an_expanding_window_that_never_overlaps_and_never_leaks():
    ed = entry_days([30] * 40)
    plan = observe_meta.plan_folds(ed, FM)
    fl = plan["folds"]
    assert 2 <= len(fl) <= FM["folds"]
    assert [f["n_train"] for f in fl] == sorted(f["n_train"] for f in fl) and fl[0]["n_train"] < fl[-1]["n_train"]  # the training set only grows
    for a, b in pairwise(fl):
        assert pd.Timestamp(a["test_to"]) < pd.Timestamp(b["test_from"])  # held-out blocks are consecutive and disjoint
    last = pd.Timestamp(fl[-1]["test_to"])
    assert last == pd.Timestamp(plan["last_day"])  # the newest rows are held out, not left over
    s = pd.Series(ed)
    assert sum(f["n_test"] for f in fl) == int((s >= pd.Timestamp(fl[0]["test_from"])).sum())  # every row from the first held-out day on is tested exactly once
    for f in fl:
        assert f["n_purged"] > 0  # the gap is real and shown


def test_the_number_of_folds_shrinks_to_what_the_rows_allow():
    few = observe_meta.plan_folds(entry_days([20] * 24), FM)  # 480 rows: the minimum test size caps the folds, not the configured 5
    assert 1 <= len(few["folds"]) <= 5
    assert all(f["n_test"] >= FM["min_test_rows"] for f in few["folds"])
    one = observe_meta.plan_folds(entry_days([20] * 24), FM | {"min_test_rows": 120})
    assert len(one["folds"]) == 1 and one["folds"][0]["n_test"] >= 120


def test_when_nothing_fits_the_plan_says_why_with_the_numbers():
    ed = entry_days([10] * 12)  # 120 rows: never 150 behind a 10-session gap
    plan = observe_meta.plan_folds(ed, FM)
    assert plan["folds"] == [] and "no fold" not in plan["reason"].lower() or plan["reason"]
    assert "12 entry days" in plan["reason"] and "120 rows" in plan["reason"] and "150 needed" in plan["reason"] and "10 sessions" in plan["reason"]
    assert observe_meta.plan_folds([], FM)["reason"]


def test_the_run_carries_the_plan_and_the_fold_sizes_and_explains_a_missing_judgement():
    df = ret_frame(n_days=14, per_day=25, skill=0.8)  # 350 rows: enough rows, but a 10-session gap leaves too few to train on
    res = observe_meta.run(df, RET_CFG)
    assert res["plan"]["rows"] == 350 and res["judged"] is False and res["status"] == "too_few"
    assert "no fold fits" in res["note"] and "need" in res["note"].lower()  # the page says which rule stopped it
    big = observe_meta.run(ret_frame(n_days=90, per_day=6), RET_CFG)
    assert big["judged"] is True and big["plan"]["folds"] and all({"n_train", "n_test", "n_purged", "test_from", "test_to"} <= set(f) for f in big["folds"])
    assert not any(f.get("skipped") for f in big["folds"])
    short = observe_meta.run(ret_frame(n_days=10, per_day=5), RET_CFG)
    assert short["judged"] is False and "300 needed" in short["note"]


# ----------------------------------------------------------------------------- the audit
def test_the_audit_recomputes_sample_rows_from_the_raw_bars_and_they_match_the_stored_labels(mkt):  # noqa: F811
    from jineeei.research import observe_audit

    _, day = run_cohort(mkt)
    a = observe_audit.audit(mkt, "IN", CFG, n=5)
    b = a["benchmark"]
    assert b["benchmark"] == "NIFTY 500" and b["rows"] > 0 and b["old_version_rows"] == 0 and b["samples"]
    assert {r["origin"] for r in a["partition"]["rows"]} <= {"live", "history"} and sum(r["n"] for r in a["partition"]["rows"]) > 0
    for s in b["samples"]:
        assert s["stored"]["ret10"] == pytest.approx(s["stock_ret10"], abs=1e-4) and s["stored"]["bench10"] == pytest.approx(s["bench10"], abs=1e-4)
        assert s["stored"]["ret10"] - s["stored"]["bench10"] == pytest.approx(s["stored"]["ret10_x"], abs=1e-4)
        assert s["bench_entry_date"] and s["bench_exit_date"] == s["stock_exit_date"] and s["stock_ret10"] == pytest.approx(s["stock_ret_gross"] - RCFG["cost"]["IN"])
        assert s["bench10"] == pytest.approx(s["bench_ret_gross"] - RCFG["cost"]["IN"])  # the same cost on both sides
    d = {x["entry_day"]: x for x in b["days"]}[str(day)]
    assert d["bench_spread"] == pytest.approx(0.0, abs=1e-6)  # every row of one entry day shares one benchmark return
    text = observe_audit.render(a)
    assert "NIFTY 500" in text and "sample rows" in text and "old plan" in text


def test_a_row_labelled_the_old_way_is_counted_by_the_audit_and_fixed_by_relabel(mkt):  # noqa: F811
    from jineeei.research import observe_audit

    s, _ = run_cohort(mkt)
    mkt.execute("UPDATE observation_cohorts SET label_version = 1, bench10 = 0.07, ret10_x = ret10 - 0.07 WHERE kind = 'cohort'")  # the old +7% "market"
    mkt.commit()
    assert observe_audit.benchmark_report(mkt, "IN", CFG)["old_version_rows"] >= 1
    observe.relabel(mkt, "IN", CFG, s[-1])
    assert observe_audit.benchmark_report(mkt, "IN", CFG)["old_version_rows"] == 0


def test_the_us_benchmark_is_spy_over_the_same_dates_with_the_us_cost(mkt):  # noqa: F811
    s = sessions_of(mkt, "US")
    sym = mkt.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'US_LIQ' ORDER BY rank LIMIT 1").fetchone()[0]
    day = s[-40]
    put_pool(mkt, sym, day, market="US")
    put_run(mkt, day, chosen=[sym], market="US")
    mkt.commit()
    observe.run(mkt, "US", analyse=False, today=s[-1], cfg=CFG)
    r = mkt.execute("SELECT status, ret10, bench10, ret10_x, bench_entry_date, bench_exit_date, bench_ref FROM observation_cohorts WHERE market = 'US' AND symbol = %s AND entry_day = %s AND kind = 'cohort'", (sym, day)).fetchone()
    assert r[0] == "complete" and r[1] is not None and r[2] is not None and r[3] == pytest.approx(r[1] - r[2], abs=1e-5)
    sess = [x for x in s if x > day][:10]
    assert (r[4], r[5], r[6]) == (sess[0], sess[-1], "open")  # SPY's open of the stock's entry date, its close of the stock's last date
    bars = returns.benchmark_bars(mkt, "US", s[0], s[-1], RCFG)
    want = bars.loc[pd.Timestamp(sess[-1]), "close"] / bars.loc[pd.Timestamp(sess[0]), "open"] - 1 - RCFG["cost"]["US"]
    assert r[2] == pytest.approx(want, abs=1e-5)
    assert returns.benchmark_name(RCFG, "US") == "SPY"


def test_relabel_then_the_stored_analysis_carries_the_market_column(mkt, monkeypatch):  # noqa: F811
    """`observe --relabel` ran nothing but the labels, so the page kept the older stored analysis and "Market, same windows" stayed empty."""
    from contextlib import contextmanager

    from jineeei import cli
    from jineeei.research import paper as paper_mod

    run_cohort(mkt)
    mkt.execute("UPDATE observation_cohorts SET bench10 = NULL, ret10_x = NULL, label_version = NULL WHERE market = 'IN'")  # the state before the fix
    mkt.commit()
    observe_stats.run(mkt, "IN", CFG)
    assert observe_stats.latest(mkt, "IN")["baseline"]["cohort"]["bench10"] is None  # the old analysis: no market figure

    @contextmanager
    def db():
        yield mkt

    monkeypatch.setattr(cli, "connect", lambda *a, **k: None)
    monkeypatch.setattr(paper_mod, "float_numeric", lambda c: db())  # the command's own connection is the test's, left open
    args = type("A", (), {"market": "IN", "audit": False, "relabel": True, "force": False, "approve": None, "revoke": None, "status": False})()
    assert cli.cmd_observe(args) == 0
    b = observe_stats.latest(mkt, "IN")["baseline"]["cohort"]
    assert b["bench10"] and b["bench10"]["n"] >= 1 and b["bench10"]["q50"] is not None


def test_the_market_figure_is_recovered_from_a_row_that_kept_only_ret10_and_ret10_x(mkt):  # noqa: F811
    run_cohort(mkt)
    mkt.execute("UPDATE observation_cohorts SET bench10 = NULL WHERE market = 'IN'")
    mkt.commit()
    df = observe_stats.load_frame(mkt, "IN")
    r = df[(df["symbol"] == "IN001") & (df["kind"] == "cohort")].iloc[0]
    assert r["bench10"] == pytest.approx(r["ret10"] - r["ret10_x"])
