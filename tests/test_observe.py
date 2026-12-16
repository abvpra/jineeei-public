"""Observation tracker (13 Nov 2026): cohorts with point-in-time entry features, 10-session paths, backfill marked history, the statistics, the
calibration fit / check, the meta model (walk-forward, purge gap, cannot see the future) and proposals that never apply themselves."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_trades import mkt  # noqa: F401  (a synthetic market database, used by name)

from jineeei import cli
from jineeei.config import CONFIG_DIR
from jineeei.research import (
    data,
    movers,
    observe,
    observe_meta,
    observe_stats,
    paper,
    pool_eval,
    stage,
    verdicts,
)

D = dt.date
CFG = observe.load_config()
CFG["meta"]["objective"] = "win"  # the first Observation tests are about the +10% before -5% label; the return objective has its own tests (test_returns_*.py)


def cfg_with(**sections) -> dict:
    out = json.loads(json.dumps(CFG))
    for k, v in sections.items():
        out[k] |= v
    return out


# ----------------------------------------------------------------------------- the path of one stock (pure)
def bars(*hlc):
    h, lo, c = zip(*hlc, strict=True)
    return list(h), list(lo), list(c)


def test_path_stats_on_a_hand_made_path():
    # entry 100; session 1 dips to 94 (-6%), session 2 reaches 112, session 3 falls to 96, 4..10 drift
    seq = [(101, 94, 99), (112, 98, 110), (111, 96, 100), *[(105, 99, 102)] * 7]
    h, lo, c = bars(*seq)
    s = observe.path_stats(100.0, h, lo, c, CFG)
    assert s["sessions"] == 10 and s["best_gain"] == pytest.approx(0.12) and s["worst_drop"] == pytest.approx(-0.06)
    assert (s["day_best"], s["day_worst"], s["first_extreme"]) == (2, 1, "down")  # the low came first
    assert s["ret_d5"] == pytest.approx(0.02) and s["ret_d10"] == pytest.approx(0.02)
    assert [s[k] for k in ("touch_up5", "touch_up10", "touch_up15")] == [True, True, False]
    assert [s[k] for k in ("touch_dn5", "touch_dn8")] == [True, False]
    assert s["dip_before_best"] == pytest.approx(-0.06)  # it fell 6% before the best point
    assert s["dd_before_best"] == pytest.approx(-0.06)
    assert s["win"] == 0  # -5% (session 1) came before +10% (session 2)


def test_win_needs_plus_10_on_an_earlier_day_than_minus_5_and_a_same_day_touch_is_a_loss():
    quiet = [(102, 99, 100)] * 8
    up_first = observe.path_stats(100.0, *bars((111, 99, 108), (109, 94, 95), *quiet), CFG)
    assert up_first["win"] == 1 and up_first["first_extreme"] == "up"
    same_day = observe.path_stats(100.0, *bars((111, 94, 100), *[(102, 99, 100)] * 9), CFG)
    assert same_day["win"] == 0 and same_day["first_extreme"] == "same_day"
    never = observe.path_stats(100.0, *bars(*[(104, 98, 101)] * 10), CFG)
    assert never["win"] == 0 and never["touch_up5"] is False and never["dip_before_best"] <= 0


def test_a_path_in_progress_has_no_label_and_no_day_10():
    s = observe.path_stats(100.0, *bars((103, 99, 101), (107, 100, 106), (109, 101, 108)), CFG)
    assert s["sessions"] == 3 and s["win"] is None and s["ret_d10"] is None and s["ret_d5"] is None
    assert s["best_gain"] == pytest.approx(0.09) and len(s["path"]) == 3
    assert observe.path_stats(100.0, [], [], [], CFG) == {}


def test_drawdown_before_the_best_point_is_peak_to_trough():
    # climbs to 110 (session 2), falls to 99 (session 3: -10% from the peak), then the best point 120 (session 4)
    s = observe.path_stats(100.0, *bars((105, 99, 104), (110, 103, 109), (108, 99, 100), (120, 101, 118), *[(119, 110, 115)] * 6), CFG)
    assert s["day_best"] == 4 and s["dd_before_best"] == pytest.approx(99 / 110 - 1)
    assert s["dip_before_best"] == pytest.approx(-0.01)


# ----------------------------------------------------------------------------- cohorts, point in time
def sessions_of(conn, market="IN") -> list[dt.date]:
    return [r[0] for r in conn.execute("SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s ORDER BY 1", (market,))]


def put_run(conn, day, chosen, top=(), pct=0.97, at=None, market="IN"):
    picks = [{"symbol": s, "scored": True, "chosen": True, "ensemble_pct": pct - 0.01 * k, "agree": 3, "voters": 3, "close": 100.0,
              "p": {"logistic": 0.30 + 0.01 * k, "lgbm_shallow": 0.34}, "pct": {"logistic": 0.95, "lgbm_shallow": 0.9}, "days_to_event": 12.0} for k, s in enumerate(chosen)]  # fmt: skip
    tops = [{"symbol": s, "ensemble_pct": 0.9 - 0.01 * k, "agree": 2, "voters": 3, "close": 100.0, "p": {"logistic": 0.2}, "days_to_event": None} for k, s in enumerate(top)]
    at = at or dt.datetime.combine(day, dt.time(14, 0), tzinfo=dt.UTC)
    conn.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, top, created_at) VALUES (%s,%s,'{}','{}',%s::jsonb,%s::jsonb,%s)",
                 (market, day, json.dumps(picks), json.dumps(tops), at))  # fmt: skip


def put_pool(conn, symbol, day, source="algo", detail=None, market="IN"):
    detail = detail or next(iter(movers.RULES))
    conn.execute("INSERT INTO recommended_pool (market, symbol, source, detail, added_on, rank) VALUES (%s,%s,%s,%s,%s,1)", (market, symbol, source, detail, day))


def put_eval(conn, symbol, day, mark, verdict="green", checks=None, market="IN"):
    conn.execute(
        "INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks, evaluator_version) "
        "VALUES (%s,%s,%s,'pool',20,%s,%s,0,0,0,0,%s::jsonb,1)", (market, day, symbol, verdict, mark, json.dumps(checks or [])))  # fmt: skip


def put_features(conn, symbol, day, vol20, dte, close=100.0, market="IN"):
    iid = conn.execute("SELECT id FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)).fetchone()[0]
    conn.execute("INSERT INTO features_daily (market, as_of, symbol, instrument_id, close, vol20, days_to_event) VALUES (%s,%s,%s,%s,%s,%s,%s)", (market, day, symbol, iid, close, vol20, dte))


def cohort(conn, symbol, day, kind="cohort"):
    r = conn.execute("SELECT * FROM observation_cohorts WHERE market = 'IN' AND symbol = %s AND entry_day = %s AND kind = %s", (symbol, day, kind))
    cols = [c.name for c in r.description]
    row = r.fetchone()
    return None if row is None else dict(zip(cols, row, strict=True))


def test_entry_features_are_point_in_time(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day = s[-40]
    rule = next(iter(movers.RULES))
    put_pool(mkt, "IN001", day, detail=rule)
    put_pool(mkt, "IN001", s[-37], source="event_rule", detail="x")  # added three sessions LATER: must not show
    put_pool(mkt, "IN002", s[-39])  # enters the pool the next day: no row on `day`
    put_run(mkt, day, chosen=["IN001"], top=["IN001", "IN003", "IN004"])
    put_run(mkt, s[-33], chosen=["IN001"], top=["IN005"], pct=0.5)  # a LATER run with other numbers: must not show
    put_eval(mkt, "IN001", day, 70.0, "green", [{"id": "A1", "status": "amber"}, {"id": "B2", "status": "green"}])
    put_eval(mkt, "IN001", s[-39], 10.0, "red", [{"id": "R9", "status": "red"}])  # made the next day
    put_eval(mkt, "IN003", day - dt.timedelta(days=30), 80.0)  # too old to count as "known at that close"
    put_features(mkt, "IN001", day, vol20=0.031, dte=12.0)
    put_features(mkt, "IN001", s[-39], vol20=0.9, dte=1.0)
    assert observe.collect_day(mkt, "IN", day, CFG) == 3 and cohort(mkt, "IN002", day) is None
    r = cohort(mkt, "IN001", day)
    assert r["origin"] == "live" and r["in_pool"] and r["in_top10"] and r["basis"] == "pool+top10" and r["top_rank"] == 1
    assert r["sources"] == [f"algo:{rule}"]  # only what had entered by that close
    assert r["eval_mark"] == 70.0 and r["eval_verdict"] == "green" and r["eval_flags"] == ["A1:amber"]
    assert r["vol20"] == pytest.approx(0.031) and r["days_to_results"] == 12.0
    assert r["ensemble_pct"] == pytest.approx(0.97) and r["agree"] == 3 and r["voters"] == 3
    assert r["scores"]["logistic"]["p"] == pytest.approx(0.30) and r["p_mean"] == pytest.approx((0.30 + 0.34) / 2)
    assert r["stage"] in (None, *stage.STAGES) and r["sector"] is None or isinstance(r["sector"], str)
    assert any(lane.endswith(f"rule:{rule}") for lane in r["lanes"]) and "IN:model:ensemble" in r["lanes"]
    assert r["features"]["ensemble_pct"] == pytest.approx(0.97) and r["features"]["src_algo"] == 1.0 and r["features"]["n_sources"] == 1.0
    assert cohort(mkt, "IN003", day)["eval_mark"] is None  # the only mark was a month old
    assert cohort(mkt, "IN003", day)["in_pool"] is False and cohort(mkt, "IN003", day)["basis"] == "top10"


def test_a_second_run_never_rewrites_frozen_features(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day = s[-40]
    put_run(mkt, day, chosen=["IN001"], top=["IN003"])
    observe.collect_day(mkt, "IN", day, CFG)
    before = cohort(mkt, "IN001", day)
    mkt.execute("UPDATE pool_runs SET picks = replace(picks::text, '0.97', '0.55')::jsonb WHERE market = 'IN'")
    put_pool(mkt, "IN001", day)  # a pool entry for the same night arrives later: membership may grow, features may not
    observe.collect_day(mkt, "IN", day, CFG)
    after = cohort(mkt, "IN001", day)
    assert after["ensemble_pct"] == before["ensemble_pct"] and after["features"] == before["features"] and after["sources"] == before["sources"]
    assert after["in_pool"] and after["basis"] == "pool+top10"
    assert mkt.execute("SELECT count(*) FROM observation_cohorts WHERE market = 'IN' AND entry_day = %s", (day,)).fetchone()[0] == 2


def test_only_stocks_that_enter_the_top_list_make_a_cohort_that_night(mkt):  # noqa: F811
    s = sessions_of(mkt)
    put_run(mkt, s[-41], chosen=["IN001", "IN002"], top=["IN003"])
    put_run(mkt, s[-40], chosen=["IN001", "IN002"], top=["IN004"])  # the same two stay, IN004 is new
    observe.collect_day(mkt, "IN", s[-41], CFG)
    observe.collect_day(mkt, "IN", s[-40], CFG)
    assert {r[0] for r in mkt.execute("SELECT symbol FROM observation_cohorts WHERE entry_day = %s", (s[-41],))} == {"IN001", "IN002", "IN003"}
    assert {r[0] for r in mkt.execute("SELECT symbol FROM observation_cohorts WHERE entry_day = %s", (s[-40],))} == {"IN004"}


def test_top_n_is_a_setting():
    run = {"picks": [{"symbol": f"A{k}", "scored": True, "chosen": True, "ensemble_pct": 0.99 - k / 100} for k in range(4)], "top": [{"symbol": "A0"}, {"symbol": "B"}, {"symbol": "C"}]}
    assert observe.top_list(run, 10) == ["A0", "A1", "A2", "A3", "B", "C"] and observe.top_list(run, 2) == ["A0", "A1"] and observe.top_list(None, 5) == []


# ----------------------------------------------------------------------------- paths from stored prices
def adj_bars(conn, symbol, after, n=10):
    px = data.prices("IN", after, after + dt.timedelta(days=40), symbols=[symbol], conn=conn)
    px = px[pd.to_datetime(px["trade_date"]).dt.date > after].head(n)
    f = px["adj_close"] / px["close"]
    return [pd.Timestamp(d).date() for d in px["trade_date"]], (px["open"] * f).to_numpy(), (px["high"] * f).to_numpy(), (px["low"] * f).to_numpy(), px["adj_close"].to_numpy()


def test_paths_are_filled_from_the_next_open_and_complete_after_ten_sessions(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day, late = s[-30], s[-4]
    put_run(mkt, day, chosen=["IN005"])
    put_run(mkt, late, chosen=["IN006"])
    observe.collect_day(mkt, "IN", day, CFG)
    observe.collect_day(mkt, "IN", late, CFG)
    r = observe.update_paths(mkt, "IN", CFG, today=s[-1])
    assert r["complete"] == 1 and r["updated"] == 2
    row = cohort(mkt, "IN005", day)
    dates, o, h, lo, c = adj_bars(mkt, "IN005", day)
    assert row["status"] == "complete" and row["sessions"] == 10 and row["entry_date"] == dates[0]
    assert row["entry_px"] == pytest.approx(o[0], rel=1e-4)  # the NEXT session's open, not the entry close
    assert row["best_gain"] == pytest.approx(h.max() / o[0] - 1, abs=1e-4) and row["worst_drop"] == pytest.approx(lo.min() / o[0] - 1, abs=1e-4)
    assert row["ret_d10"] == pytest.approx(c[9] / o[0] - 1, abs=1e-4) and row["ret_d5"] == pytest.approx(c[4] / o[0] - 1, abs=1e-4)
    assert row["day_best"] == int(h.argmax()) + 1 and row["win"] in (0, 1) and len(row["path"]) == 10
    part = cohort(mkt, "IN006", late)
    assert part["status"] == "open" and part["sessions"] == 3 and part["win"] is None and part["ret_d10"] is None  # in progress
    # a later night with more bars finishes it; the nightly run only touches open rows
    assert observe.update_paths(mkt, "IN", CFG, today=s[-1])["open"] == 1


def test_a_stock_with_no_later_bars_becomes_no_data_after_a_month(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day = s[-45]
    put_run(mkt, day, chosen=["IN007"])
    observe.collect_day(mkt, "IN", day, CFG)
    mkt.execute("DELETE FROM ohlcv_daily WHERE instrument_id = (SELECT id FROM instruments WHERE symbol = 'IN007' AND market = 'IN') AND trade_date > %s", (day,))
    assert observe.update_paths(mkt, "IN", CFG, today=s[-1])["no_data"] == 1
    assert cohort(mkt, "IN007", day)["status"] == "no_data"
    assert observe.update_paths(mkt, "IN", CFG, today=s[-1])["open"] == 0  # not retried


def test_fresh_flag_keeps_windows_from_overlapping(mkt):  # noqa: F811
    s = sessions_of(mkt)
    for k in (-60, -57, -45):  # day 0, 3 sessions later (overlaps), 15 sessions later (clear)
        put_run(mkt, s[k], chosen=["IN001"], top=["IN002"] if k == -60 else [])
        observe.collect_day(mkt, "IN", s[k], CFG)
    # IN001 is in the top list every night, so only the first night has a row; give the others explicit pool entries
    for k in (-57, -45):
        put_pool(mkt, "IN001", s[k])
        observe.collect_day(mkt, "IN", s[k], CFG)
    observe.mark_fresh(mkt, "IN", CFG)
    flags = [r[0] for r in mkt.execute("SELECT fresh FROM observation_cohorts WHERE symbol = 'IN001' ORDER BY entry_day")]
    assert flags == [True, False, True]


def test_baseline_is_random_liquid_stocks_on_the_same_days_and_repeatable(mkt):  # noqa: F811
    s = sessions_of(mkt)
    day = s[-30]
    put_run(mkt, day, chosen=["IN001", "IN002"])
    observe.collect_day(mkt, "IN", day, CFG)
    n = observe.add_baseline(mkt, "IN", CFG)
    names = sorted(r[0] for r in mkt.execute("SELECT symbol FROM observation_cohorts WHERE kind = 'baseline' AND entry_day = %s", (day,)))
    assert n == len(names) == CFG["cohort"]["baseline_per_day"] and not {"IN001", "IN002"} & set(names)
    assert observe.add_baseline(mkt, "IN", CFG) == 0  # a day with a baseline is not drawn again
    mkt.execute("DELETE FROM observation_cohorts WHERE kind = 'baseline'")
    observe.add_baseline(mkt, "IN", CFG)
    assert sorted(r[0] for r in mkt.execute("SELECT symbol FROM observation_cohorts WHERE kind = 'baseline' AND entry_day = %s", (day,))) == names  # same seed, same draw
    assert cohort(mkt, names[0], day, "baseline")["basis"] == "baseline"


# ----------------------------------------------------------------------------- backfill
def put_signal(conn, day, order, signal="ml_ensemble", market="IN"):
    for rank, sym in enumerate(order, 1):
        conn.execute("INSERT INTO signals_daily (market, as_of, signal, symbol, score, rank) VALUES (%s,%s,%s,%s,%s,%s)", (market, day, signal, sym, 1 - rank / 100, rank))


def test_backfill_marks_everything_it_rebuilds_as_history(mkt):  # noqa: F811
    s = sessions_of(mkt)
    put_run(mkt, s[-90], chosen=["IN001"], top=["IN002"])  # a stored pool run
    put_pool(mkt, "IN004", s[-85])  # a pool entry with no run that night
    names = [f"IN{k:03d}" for k in range(12)]
    put_signal(mkt, s[-95], names)  # the first weekly out-of-sample ranking, no run covers it: all ten entered
    put_signal(mkt, s[-90], names[::-1])  # a run covers this night: its own scores win, no signal rows
    put_signal(mkt, s[-70], names)  # the top 10 changed back: IN000 and IN001 came in
    put_signal(mkt, s[-65], names[2:] + names[:2])  # and two more names after that
    put_signal(mkt, s[-70], names, signal="ml_logistic")
    observe.run(mkt, "IN", do_backfill=True, analyse=False, today=s[-1])
    rows = mkt.execute("SELECT entry_day, symbol, origin, basis, in_top10, top_rank FROM observation_cohorts WHERE kind = 'cohort'").fetchall()
    assert rows and {r[2] for r in rows} == {"history"}
    d95 = {r[1]: r for r in rows if r[0] == s[-95]}
    assert len(d95) == 10 and all(r[3] == "signals" and r[4] for r in d95.values()) and d95["IN000"][5] == 1
    assert {r[1] for r in rows if r[0] == s[-70]} == {"IN000", "IN001"}  # only the names that ENTERED the weekly top 10
    assert {r[1] for r in rows if r[0] == s[-65]} == {"IN010", "IN011"}
    d90 = {r[1]: r for r in rows if r[0] == s[-90]}
    assert set(d90) == {"IN001", "IN002"} and d90["IN001"][3] == "top10"  # the stored run's names, not the signal rows
    assert {r[1] for r in rows if r[0] == s[-85]} == {"IN004"} and [r[3] for r in rows if r[0] == s[-85]] == ["pool"]
    n = mkt.execute("SELECT count(*) FROM observation_cohorts").fetchone()[0]
    observe.run(mkt, "IN", do_backfill=True, analyse=False, today=s[-1])
    assert mkt.execute("SELECT count(*) FROM observation_cohorts WHERE kind = 'cohort'").fetchone()[0] == len(rows)  # safe to repeat
    assert n >= len(rows)


def test_a_live_night_is_marked_live(mkt):  # noqa: F811
    s = sessions_of(mkt)
    put_run(mkt, s[-12], chosen=["IN001"])
    r = observe.run(mkt, "IN", analyse=False, today=s[-1])
    assert r["entered"] == 1 and cohort(mkt, "IN001", s[-12])["origin"] == "live"
    assert observe.counts(mkt, "IN")


# ----------------------------------------------------------------------------- statistics (hand-made rows)
def make_frame(rows: list[dict]) -> pd.DataFrame:
    base = {"symbol": "X", "kind": "cohort", "origin": "live", "basis": "pool", "in_pool": True, "in_top10": False, "fresh": True, "sources": [], "lanes": [], "scores": {},
            "p_mean": None, "ensemble_pct": None, "agree": None, "voters": None, "top_rank": None, "stage": None, "ret5": None, "eval_verdict": None, "eval_mark": None,
            "eval_flags": [], "sector": None, "vol20": None, "days_to_results": None, "features": {}, "best_gain": 0.05, "worst_drop": -0.03, "day_best": 3, "day_worst": 2,
            "first_extreme": "down", "ret_d5": 0.01, "ret_d10": 0.02, "touch_up5": True, "touch_up10": False, "touch_up15": False, "touch_dn5": False, "touch_dn8": False,
            "dd_before_best": -0.02, "dip_before_best": -0.02, "win": 0, "path": None, "entry_day": "2026-01-05"}  # fmt: skip
    df = pd.DataFrame([base | r for r in rows])
    df["id"] = range(1, len(df) + 1)
    df["entry_day"] = pd.to_datetime(df["entry_day"])
    return df


def test_distributions_by_lane_source_stage_band_and_thin_groups():
    rows = [{"lanes": ["IN:rule:a", "IN:model:ensemble"], "sources": ["algo:a"], "stage": "early", "eval_mark": 80, "ensemble_pct": 0.97, "best_gain": g, "win": int(g > 0.1)} for g in (0.02, 0.05, 0.12, 0.2)]
    rows += [{"lanes": ["IN:model:ensemble"], "sources": ["results:r", "algo:b"], "stage": "late", "eval_mark": 30, "ensemble_pct": 0.5, "best_gain": 0.01} for _ in range(2)]
    df = make_frame(rows)
    cfg = cfg_with(report={"min_n": 3})
    lane = {g["group"]: g for g in observe_stats.groups(df, "lane", cfg)}
    assert lane["IN:model:ensemble"]["n"] == 6 and lane["IN:rule:a"]["n"] == 4  # a stock counts in each of its lanes
    assert lane["IN:rule:a"]["thin"] is False and lane["IN:rule:a"]["win_rate"] == 0.5
    assert lane["IN:rule:a"]["best_gain"]["q50"] == pytest.approx(0.085) and lane["IN:rule:a"]["best_gain"]["q25"] < lane["IN:rule:a"]["best_gain"]["q75"]
    src = {g["group"]: g for g in observe_stats.groups(df, "source", cfg)}
    assert src["algo"]["n"] == 6 and src["results"]["n"] == 2 and src["results"]["thin"] is True
    assert {g["group"] for g in observe_stats.groups(df, "stage", cfg)} == {"early", "late"}
    assert {g["group"] for g in observe_stats.groups(df, "eval_band", cfg)} == {"70-101", "0-40"}
    assert {g["group"] for g in observe_stats.groups(df, "score_band", cfg)} == {"0.95-1.01", "0.00-0.80"}


def test_dip_before_rise_counts_winners_that_first_fell_five_percent():
    deep = [[0.01, -0.07, -0.05], [0.04, -0.06, 0.03], [0.12, 0.0, 0.10]]  # [high, low, close] vs entry: fell 7% first, then +12% on session 3
    shallow = [[0.02, -0.01, 0.0], [0.11, -0.02, 0.10]]  # fell 1%, then +11%
    flat = [[0.02, -0.01, 0.0], [0.03, -0.02, 0.0]]  # never reached +10%
    assert observe_stats.lowest_before_target(deep, 0.10) == pytest.approx(-0.07) and observe_stats.lowest_before_target(shallow, 0.10) == pytest.approx(-0.01)
    assert observe_stats.lowest_before_target(flat, 0.10) is None and observe_stats.lowest_before_target([[0.11, -0.10, 0.0]], 0.10) == 0.0  # the touch day's own low is not counted
    df = make_frame([{"path": deep, "stage": "early"}, {"path": shallow, "stage": "early"}, {"path": flat}])
    d = observe_stats.dip_stats(df, CFG)
    assert d["n_winners"] == 2 and d["share_dip"] == 0.5 and d["dip_q"]["q50"] == pytest.approx(-0.04)


def test_suggested_widths_are_quantiles_of_the_paths():
    rows = []
    for k in range(40):
        rows.append({"lanes": ["IN:rule:a"], "stage": "early", "best_gain": 0.04 + 0.001 * k, "worst_drop": -0.02, "path": [[0.0, -0.01 - 0.001 * (k % 4), 0.0], [0.11, 0.0, 0.10]]})
    w = observe_stats.widths(make_frame(rows), cfg_with(widths={"min_n": 30}))
    a = w["lane"]["IN:rule:a"]
    assert a["n"] == 40 and a["thin"] is False and a["target"] == pytest.approx(np.quantile([0.04 + 0.001 * k for k in range(40)], 0.5))
    assert a["n_reached"] == 40 and a["stop"] == pytest.approx(0.012, abs=0.001) and a["best_gain"]["q25"] < a["best_gain"]["q75"]
    assert w["stage"]["early"]["n"] == 40 and "IN:rule:a|early" in w["lane_stage"]
    assert observe_stats.widths(make_frame(rows[:5]), cfg_with(widths={"min_n": 30}))["lane"]["IN:rule:a"]["thin"] is True


def test_stage_threshold_suggestion_needs_every_higher_bin_to_be_worse():
    rows = []
    for ret5, n, wins in [(-0.07, 40, 16), (0.02, 40, 16), (0.07, 40, 15), (0.12, 40, 8), (0.20, 40, 6)]:
        rows += [{"ret5": ret5, "win": int(i < wins)} for i in range(n)]
    s = observe_stats.stage_thresholds(make_frame(rows), cfg_with(report={"min_n": 20}), {"late_ret5": 0.15})
    assert s["suggested_late_ret5"] == 0.10 and s["current_late_ret5"] == 0.15  # the bins from +10% up are below the base rate by the margin
    flat = observe_stats.stage_thresholds(make_frame([{"ret5": 0.02, "win": i % 3 == 0} for i in range(60)]), CFG)
    assert flat["suggested_late_ret5"] is None


def test_analyse_compares_with_the_baseline_and_uses_fresh_rows_only():
    rows = [{"win": 1, "fresh": True} for _ in range(30)] + [{"win": 0, "fresh": False} for _ in range(50)] + [{"kind": "baseline", "basis": "baseline", "win": 0, "fresh": True} for _ in range(30)]
    a = observe_stats.analyse(make_frame(rows), CFG)
    assert a["n_cohort"] == 80 and a["n_fresh"] == 30 and a["baseline"]["cohort"]["win_rate"] == 1.0 and a["baseline"]["baseline"]["win_rate"] == 0.0
    assert observe_stats.analyse(pd.DataFrame(), CFG)["note"]


# ----------------------------------------------------------------------------- calibration: fit on older cohorts, check on newer
def calib_frame(true_of, n_days=80, per_day=8, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-05", periods=n_days)
    rows = []
    for d in days:
        for _ in range(per_day):
            p = float(rng.uniform(0.05, 0.6))
            win = int(rng.random() < true_of(p))
            rows.append({"entry_day": d, "p_mean": p, "win": win, "touch_up10": bool(win)})
    return make_frame(rows)


def test_an_overconfident_score_gets_a_recalibration_proposal_checked_on_newer_cohorts():
    df = calib_frame(lambda p: 0.4 * p)
    c = observe_stats.calibration(df, CFG)
    assert c["status"] == "proposal" and c["brier_after"] < c["brier_before"] and c["gain"] >= CFG["calibration"]["min_gain"]
    assert c["n_train"] > 0 and c["n_test"] > 0 and c["proposal"]["map"] and "Not applied" in c["proposal"]["text"]
    train, test, _ = observe_stats.time_split(df, 0.6, 10)
    assert train["entry_day"].max() < test["entry_day"].min() and np.busday_count(train["entry_day"].max().date(), test["entry_day"].min().date()) >= 10  # a purge gap
    assert [t["n"] for t in c["table"]] and c["table"][-1]["predicted"] > c["table"][0]["predicted"] and c["table"][-1]["observed"] < c["table"][-1]["predicted"]


def test_an_honest_score_gets_no_proposal_and_platt_works_too():
    c = observe_stats.calibration(calib_frame(lambda p: p, seed=5), CFG)
    assert c["status"] == "no_gain" and c["proposal"] is None
    cp = observe_stats.calibration(calib_frame(lambda p: 0.4 * p), cfg_with(calibration={"method": "platt"}))
    assert cp["method"] == "platt" and cp["status"] == "proposal" and cp["brier_after"] < cp["brier_before"]
    f = observe_stats.fit_calibrator([0.1, 0.2, 0.3, 0.4] * 50, ([0, 0, 1, 1] * 50), "isotonic")
    assert list(np.round(f([0.1, 0.4]), 2)) == [0.0, 1.0] and observe_stats.brier([1, 0], [1, 0]) == 0.0


def test_calibration_is_not_judged_on_too_few_rows():
    c = observe_stats.calibration(calib_frame(lambda p: p, n_days=5, per_day=4), CFG)
    assert c["status"] == "too_few" and c["proposal"] is None and c["note"]


# ----------------------------------------------------------------------------- the meta model
def meta_frame(n_days=90, per_day=6, seed=11, flip_after=None) -> pd.DataFrame:
    """Pool candidates. `ret5` carries the signal (a stock that rose a lot loses more often); `ensemble_pct` is noise, `vol20` pulls the wrong way."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2026-01-05", periods=n_days):
        for j in range(per_day):
            ret5, ens, vol = float(rng.normal(0.03, 0.08)), float(rng.uniform(0.8, 1.0)), float(rng.uniform(0.01, 0.06))
            win = int(rng.random() < min(0.9, max(0.05, 0.35 - 2.5 * ret5)))
            if flip_after is not None and d >= flip_after:
                win = 1 - win
            rows.append({"symbol": f"S{j}", "entry_day": d, "win": win, "ret5": ret5, "ensemble_pct": ens, "vol20": vol, "top_rank": j + 1, "ret_d10": 0.05 if win else -0.03,
                         "features": {"ret5": ret5, "ensemble_pct": ens, "vol20": vol, "top_rank": j + 1, "src_algo": 1.0, "stage_early": float(j % 2)}})  # fmt: skip
    return make_frame(rows)


def test_the_meta_model_only_learns_from_rows_that_ended_before_the_held_out_block():
    df = meta_frame()
    wf = observe_meta.walk_forward(df, CFG)
    assert not wf["pred"].empty and wf["folds"] and wf["pred"]["fold"].min() >= 1  # block 0 is only ever training data
    purge = CFG["meta"]["purge_sessions"]
    day = dict(zip(df["id"], df["entry_day"], strict=True))
    for f in wf["folds"]:
        if f.get("skipped"):
            continue
        assert np.busday_count(f["train_before"], f["test_from"]) >= purge  # the purge gap
        assert f["train_before"] <= f["test_from"] and f["n_train"] > 0
    for fold, g in wf["pred"].groupby("fold"):
        info = next(f for f in wf["folds"] if f["fold"] == fold)
        assert all(str(day[i].date()) >= info["test_from"] and str(day[i].date()) <= info["test_to"] for i in g["id"])


def test_the_meta_model_cannot_see_the_future():
    df = meta_frame()
    a = observe_meta.walk_forward(df, CFG)
    cut = pd.Timestamp(next(f for f in a["folds"] if f["fold"] == 4)["test_from"])
    flipped = meta_frame(flip_after=cut)  # every outcome from the fold-4 block on is turned around
    b = observe_meta.walk_forward(flipped, CFG)
    for fold in (3,):  # that fold were trained and predicted before any flipped row existed
        pa, pb = a["pred"][a["pred"]["fold"] == fold].sort_values("id"), b["pred"][b["pred"]["fold"] == fold].sort_values("id")
        assert len(pa) and np.allclose(pa["score"].to_numpy(), pb["score"].to_numpy())
    p4a, p4b = a["pred"][a["pred"]["fold"] == 4].sort_values("id"), b["pred"][b["pred"]["fold"] == 4].sort_values("id")
    assert len(p4a) and np.allclose(p4a["score"].to_numpy(), p4b["score"].to_numpy())  # the block's OWN outcomes are never an input either
    assert not np.allclose(a["pred"][a["pred"]["fold"] == 5].sort_values("id")["score"], b["pred"][b["pred"]["fold"] == 5].sort_values("id")["score"])  # later folds do learn from fold 4


def test_the_meta_model_trains_on_pool_candidates_only():
    df = meta_frame()
    df.loc[df.index[::2], "in_pool"] = False  # half the rows are top-10-only entries
    wf = observe_meta.walk_forward(df, CFG)
    assert set(wf["pred"]["id"]) <= set(df.loc[df["in_pool"], "id"]) and wf["n"] == int(df["in_pool"].sum())
    df2 = meta_frame()
    df2["kind"] = "baseline"
    assert observe_meta.walk_forward(df2, CFG)["pred"].empty  # baseline rows are never candidates


def test_the_meta_model_needs_enough_rows_and_says_so():
    r = observe_meta.run(meta_frame(n_days=10, per_day=5), CFG)
    assert r["status"] == "too_few" and r["note"] and r["reorders_recommended"] is False


def test_the_meta_model_must_beat_both_the_current_ranking_and_the_volatility_baseline():
    c = {"days": 30, "diff_current": 0.05, "on_side_current": 0.95, "diff_vol": 0.05, "on_side_vol": 0.9}
    assert observe_meta.verdict(c, CFG)[0] == "passed"
    assert observe_meta.verdict(c | {"diff_vol": 0.01}, CFG)[0] == "failed"  # under the margin against one of them
    assert observe_meta.verdict(c | {"on_side_current": 0.6}, CFG)[0] == "failed"  # not confident enough
    assert observe_meta.verdict(c | {"days": 3}, CFG)[0] == "too_few"
    res = observe_meta.run(meta_frame(), cfg_with(meta={"min_days": 10, "reps": 100}))
    c2 = res["compare"]
    assert c2["win_meta"] > c2["win_current"] and c2["win_meta"] > c2["win_vol"] and c2["win_meta"] > c2["win_all"]  # ret5 is a real signal and the others are noise
    assert res["status"] in ("passed", "failed") and res["fit"]["top"][0]["feature"] == "ret5"


def test_even_a_passed_meta_model_reorders_nothing_and_waits_for_approval():
    res = observe_meta.run(meta_frame(), cfg_with(meta={"min_days": 10, "reps": 100, "margin": 0.0, "confidence": 0.5}))
    assert res["status"] == "passed" and res["approved"] is False and res["reorders_recommended"] is False and "Not applied" in res["proposal"]
    res2 = observe_meta.run(meta_frame(), cfg_with(meta={"min_days": 10, "reps": 100, "margin": 0.0, "confidence": 0.5, "approved": True}))
    assert res2["reorders_recommended"] is False  # this build never reorders, whatever the switch says
    assert CFG["meta"]["approved"] is False


# ----------------------------------------------------------------------------- proposals through the verdict board, never applied
def digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def test_the_analysis_is_stored_and_changes_no_config_and_no_recommended_list(mkt):  # noqa: F811
    s = sessions_of(mkt)
    put_run(mkt, s[-30], chosen=["IN001", "IN002"], top=["IN003"])
    mkt.commit()
    before_cfg = digest(CONFIG_DIR)
    top_before = [r["symbol"] for r in pool_eval.recommended_top(mkt, "IN", timing=False)["rows"]]
    r = observe.run(mkt, "IN", analyse=True, today=s[-1])
    assert r["paths"]["complete"] >= 3
    a = observe_stats.latest(mkt, "IN")
    assert a["n_cohort"] == 3 and a["n_rows"] > 3 and a["meta"]["status"] == "too_few" and a["meta"]["reorders_recommended"] is False and "dist" in a and "calibration" in a
    assert digest(CONFIG_DIR) == before_cfg  # no config file was written
    assert [r["symbol"] for r in pool_eval.recommended_top(mkt, "IN", timing=False)["rows"]] == top_before


def test_proposals_reach_the_verdict_board_marked_not_applied():
    assert "observe" in verdicts.STUDIES and "observe" in verdicts.load_config()["steps"]
    a = {"n_rows": 500,
         "calibration": {"status": "proposal", "n": 500, "brier_before": 0.2, "brier_after": 0.19, "gain": 0.01, "method": "isotonic", "proposal": {"text": "Recalibrate the models' score. Not applied."}},
         "meta": {"status": "passed", "why": "+4.0% vs the current ranking", "proposal": "It beat both. Not applied.", "compare": {"days": 30, "win_meta": 0.4, "win_current": 0.3, "win_vol": 0.28}},
         "stages": {"suggested_late_ret5": 0.1, "base_win_rate": 0.3, "current_late_ret5": 0.15},
         "widths": {"lane": {"IN:rule:a": {"n": 60, "thin": False, "target": 0.08, "stop": 0.045}, "IN:rule:thin": {"n": 3, "thin": True, "target": 0.1}}}}  # fmt: skip
    rows = verdicts.rows_observe("IN", a)
    by = {r["lane"]: r for r in rows}
    assert by["observe:calibration"]["verdict"] == "confirmed" and "not applied" in by["observe:calibration"]["changed"]
    assert by["observe:meta"]["verdict"] == "above" and "not applied" in by["observe:meta"]["changed"] and "approved = true" in by["observe:meta"]["changed"]
    assert by["observe:stage"]["verdict"] == "confirmed" and "not applied" in by["observe:stage"]["changed"]
    assert "observe:widths:IN:rule:a" in by and "observe:widths:IN:rule:thin" not in by and "suggestion" in by["observe:widths:IN:rule:a"]["headline"]
    assert all("not applied" in r["changed"] or r["changed"].startswith(("nothing", "a suggestion")) for r in rows)
    assert verdicts.rows_observe("IN", None)[0]["status"] == "skipped"
    none = verdicts.rows_observe("IN", {"n_rows": 5, "calibration": {"status": "no_gain"}, "meta": {"status": "failed", "why": "x"}, "stages": {}, "widths": {}})
    assert [r["changed"] for r in none if r["lane"] in ("observe:calibration", "observe:meta")] == ["nothing changed", "nothing changed: the current ranking stays"]


# ----------------------------------------------------------------------------- command and nightly step
def test_the_observe_command_and_the_nightly_step_are_wired_and_guarded(monkeypatch):
    ns = cli.build_parser().parse_args(["observe", "--market", "US", "--backfill"])
    assert ns.fn is cli.cmd_observe and ns.market == "US" and ns.backfill is True
    assert cli.build_parser().parse_args(["observe"]).backfill is False
    import inspect

    src = inspect.getsource(cli._process)
    assert src.index("_pool_nightly") < src.index("_observe_nightly") < src.index("_signals_nightly")
    notes = []
    monkeypatch.setattr(cli.jobrun, "failed", lambda m: notes.append(m))
    monkeypatch.setattr(cli, "cmd_observe", lambda a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert cli._observe_nightly("IN") == 0 and notes and "boom" in notes[0]  # a failure is logged and never fails the nightly job
    import tomllib

    sh = tomllib.loads((CONFIG_DIR / "schedule_health.toml").read_text())
    for m in ("in-process", "us-process"):
        o = sh["steps"][m]["order"]
        assert o.index("pool") < o.index("observe") < o.index("signals") and "observe" not in sh["steps"][m]["chain"]


def test_the_page_endpoint_and_research_tab_exist(mkt):  # noqa: F811
    from jineeei.web import services

    with pytest.raises(services.NoData):
        services.observe_view(mkt, "IN")
    s = sessions_of(mkt)
    put_run(mkt, s[-30], chosen=["IN001"])
    mkt.commit()
    observe.run(mkt, "IN", analyse=True, today=s[-1])
    v = services.observe_view(mkt, "IN")
    assert v["n_cohort"] == 1 and v["counts"] and "meta" in v
    js = (Path(__file__).parent.parent / "src/jineeei/web/static/app.js").read_text()
    assert '["observe", "Observation"]' in js and "async function pageObserve" in js and "/api/research/observe/" in js
    paper.float_numeric(mkt)


# ----------------------------------------------------------------------------- the server has no scikit-learn (13 Nov, HORCRUX)
def test_nothing_in_the_package_imports_scikit_learn():
    root = Path(__file__).parent.parent / "src" / "jineeei"
    assert [str(p) for p in root.rglob("*.py") if "sklearn" in p.read_text()] == []  # numpy, pandas and (optional) lightgbm only


def test_the_numpy_calibrators_and_logit_match_known_answers():
    _, ys = observe_stats.isotonic_fit([0.1, 0.2, 0.3, 0.4, 0.5], [0, 1, 0, 1, 1])  # 0.2 and 0.3 violate: pooled to 0.5
    assert list(np.round(ys, 2)) == [0.0, 0.5, 1.0, 1.0][: len(ys)] or list(np.round(ys, 2)) == [0.0, 0.5, 1.0]
    assert all(b >= a for a, b in pairwise(ys))
    f = observe_stats.fit_calibrator([0.1, 0.5, 0.9] * 100, [0, 1, 1] * 100, "platt")
    assert 0 <= f(0.1) < f(0.5) <= f(0.9) <= 1
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3))
    y = (rng.random(600) < 1 / (1 + np.exp(-(1.5 * X[:, 0] - 0.5)))).astype(int)
    X[::7, 1] = np.nan  # missing values are median-filled
    m = observe_meta.Logit().fit(X, y)
    p = m.predict_proba(X)[:, 1]
    assert np.corrcoef(p, X[:, 0])[0, 1] > 0.8 and m.coef_[0] > 1 and abs(m.coef_[2]) < 0.5 and np.isfinite(p).all()
    assert m.predict_proba(np.full((1, 3), np.nan)).shape == (1, 2)


def test_the_verdicts_command_accepts_every_study():
    for study in verdicts.STUDIES:
        assert cli.build_parser().parse_args(["verdicts", "--study", study]).study == study


# ----------------------------------------------------------------------------- the summary groups reconcile
def mixed_frame():
    """816 completed cohort rows: history 300 fresh + 139 repeats, live 177 fresh + 200 repeats; plus 50 random liquid stocks."""
    spec = [("history", True, 300), ("history", False, 139), ("live", True, 177), ("live", False, 200)]
    rows = [{"origin": o, "fresh": f, "ret10": 0.01 * k, "bench10": 0.004, "ret10_x": 0.01 * k - 0.004} for o, f, n in spec for k in range(n)]
    rows += [{"kind": "baseline", "origin": "history", "fresh": False, "in_pool": False, "ret10": 0.0, "bench10": 0.004, "ret10_x": -0.004} for _ in range(50)]
    return make_frame(rows)


def test_history_is_the_backfilled_rows_only_and_the_groups_add_up():
    df = mixed_frame()
    cfg = cfg_with(report={"fresh_only": True, "min_n": 20})
    a = observe_stats.analyse(df, cfg)
    b, pt = a["baseline"], a["partition"]
    assert a["n_cohort"] == 816 and a["n_fresh"] == 477 and b["cohort"]["n"] == 477  # the headline row is the fresh rows
    assert b["history"]["n"] == 439 and b["live"]["n"] == 377  # origin only: History is NOT the fresh rows
    assert b["history"]["n"] != b["cohort"]["n"] and b["history"]["n"] + b["live"]["n"] == b["all"]["n"] == 816  # history + live = cohort
    assert b["cohort"]["n"] + b["repeats"]["n"] == b["all"]["n"]  # fresh + repeats = cohort
    assert b["history_fresh"]["n"] == 300 and b["live_fresh"]["n"] == 177 and b["history_fresh"]["n"] + b["live_fresh"]["n"] == b["cohort"]["n"]
    assert pt["history"] + pt["live"] == pt["cohort"] == pt["fresh"] + pt["repeat"] == 816
    assert pt["matrix"] == {"history_fresh": 300, "history_repeat": 139, "live_fresh": 177, "live_repeat": 200} and sum(pt["matrix"].values()) == 816
    assert b["baseline"]["n"] == 50  # the random stocks are never cut by freshness or origin


def test_the_groups_do_not_depend_on_the_fresh_only_setting_except_the_headline():
    df = mixed_frame()
    on = observe_stats.analyse(df, cfg_with(report={"fresh_only": True, "min_n": 20}))["baseline"]
    off = observe_stats.analyse(df, cfg_with(report={"fresh_only": False, "min_n": 20}))["baseline"]
    assert on["history"]["n"] == off["history"]["n"] == 439 and on["live"]["n"] == off["live"]["n"] == 377 and on["all"]["n"] == off["all"]["n"]
    assert on["cohort"]["n"] == 477 and off["cohort"]["n"] == 816


def test_a_history_only_table_still_separates_history_from_fresh():
    # the situation of a young tracker: every completed row is a backfilled one, some of them repeats of a stock already watched
    rows = [{"origin": "history", "fresh": k < 477, "ret10": 0.01, "bench10": 0.0, "ret10_x": 0.01} for k in range(816)]
    b = observe_stats.analyse(make_frame(rows), cfg_with(report={"fresh_only": True, "min_n": 20}))["baseline"]
    assert b["cohort"]["n"] == 477 and b["history"]["n"] == 816 and b["repeats"]["n"] == 339 and b["live"]["n"] == 0
    assert b["history_fresh"]["n"] == 477


def test_the_summary_has_the_market_over_the_same_windows():
    s = observe_stats.summarize(make_frame([{"ret10": 0.03, "bench10": 0.01, "ret10_x": 0.02}] * 4), 3)
    assert s["bench10"]["q50"] == pytest.approx(0.01) and s["bench10"]["n"] == 4 and s["ret10_x"]["q50"] == pytest.approx(0.02)
