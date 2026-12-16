"""Lead-lag study: finds a planted lag-1 effect above the luck band, nothing on random data, nothing from a same-date (look-ahead) link."""

import datetime as dt

import numpy as np
import pytest
from world_synth import KINDS, META, world_frames

from jineeei.research import verdicts
from jineeei.research import world_leadlag as ll

ONLY = ["gap", "open_close", "next_day"]


@pytest.fixture(scope="module")
def planted():
    return ll.run(None, frames=world_frames(mode="lag"), only=ONLY, flows=None)


@pytest.fixture(scope="module")
def random_data():
    return ll.run(None, frames=world_frames(mode="none", seed=4), only=ONLY, flows=None)


@pytest.fixture(scope="module")
def lookahead():
    return ll.run(None, frames=world_frames(mode="same", seed=5), only=ONLY, flows=None)


def verdict(res, key, model):
    return next(m for m in res["targets"][key]["models"] if m["model"] == model)


def test_finds_a_planted_lag_one_effect_above_the_luck_band(planted):
    for x in ("nifty50", "niftybank"):
        oc = planted["targets"][f"{x}:open_close"]
        m = verdict(planted, f"{x}:open_close", "ols:spx_ret")
        assert (
            m["verdict"] == "passes" and m["hit"] > oc["band"]["hit"]["upper"] and m["edge"] > 0.05
        )
        assert (
            m["ic"] > oc["band"]["ic"]["upper"] and m["avg_trade"] > 0 and m["independent"] >= 100
        )
    assert {p["target"] for p in planted["passing"]} >= {
        "nifty50:open_close",
        "niftybank:open_close",
    }
    assert any(
        p["model"] in ("logistic", "lgbm") for p in planted["passing"]
    )  # the multi-input models find it too
    assert all(
        p["live"] and p["live"]["direction"] in ("up", "down") for p in planted["passing"]
    )  # and have a live prediction


def test_the_opening_gap_is_predictive_but_never_a_trading_pass(planted):
    g = planted["targets"]["nifty50:gap"]
    assert g["tradable"] is False
    m = verdict(planted, "nifty50:gap", "ols:spx_ret")
    assert m["verdict"] == "predictive" and "not tradable" in m["why"]
    assert not any(p["target"].endswith(":gap") for p in planted["passing"])
    assert "gap_only" not in m["baselines"]  # the gap is the target: it cannot be its own baseline
    assert any("opening gap is NOT tradable" in n for n in planted["notes"])


def test_nothing_is_found_in_random_data(random_data):
    assert random_data["passing"] == []
    for t in random_data["targets"].values():
        assert not any(m["verdict"] in ("passes", "predictive") for m in t["models"])
        for m in t["models"]:  # the best hit rate stays inside the best-of-all luck band
            if not m["baseline_model"] and m["hit"] is not None:
                assert m["hit"] <= t["band"]["hit"]["upper"] + 1e-9 or m["verdict"] != "passes"


def test_a_same_date_link_is_not_look_ahead(lookahead):
    """India follows the US session of the SAME date, which closes 12 hours after India: nothing known at the open can see it."""
    assert lookahead["passing"] == []
    for key in ("nifty50:gap", "nifty50:open_close"):
        assert verdict(lookahead, key, "ols:spx_ret")["verdict"] != "passes"
        assert (
            verdict(lookahead, key, "ols:spx_ret")["hit"]
            < lookahead["targets"][key]["band"]["hit"]["upper"] + 0.02
        )


def test_inputs_are_only_what_had_closed_by_the_decision_instant():
    fr = world_frames(n=300, mode="none")
    tb = ll.build(
        fr, KINDS, META, ll.load_config(), "nifty50", "nifty50", "open", ["spx"], ["n225"]
    )
    d = tb["dates"][100]
    row = tb["X"].loc[d]
    spx = fr["spx"]
    prev = spx.loc[: d - dt.timedelta(days=1)]  # the US session before this Indian date
    assert row["spx_ret"] == pytest.approx(prev["close"].iloc[-1] / prev["close"].iloc[-2] - 1)
    assert row["spx_ret"] != pytest.approx(
        spx.loc[d, "close"] / prev["close"].iloc[-1] - 1
    )  # NOT the same-date session (it closes after India opens)
    # Asia that morning enters as its open gap (Tokyo opens 05:30 IST, before NSE's 09:15)
    n225 = fr["n225"]
    assert row["n225_gap"] == pytest.approx(n225.loc[d, "open"] / n225["close"].shift().loc[d] - 1)
    # and at the Indian CLOSE the US session of the previous date is still the latest one
    tc = ll.build(fr, KINDS, META, ll.load_config(), "nifty50", "nifty50", "close", ["spx"], [])
    assert tc["X"].loc[d, "spx_ret"] == pytest.approx(row["spx_ret"])


def test_a_missing_reading_stays_empty_not_zero():
    fr = world_frames(n=300, mode="none")
    d = fr["spx"].index[150]
    fr["spx"] = fr["spx"].drop(d)  # a US holiday
    tb = ll.build(fr, KINDS, META, ll.load_config(), "nifty50", "nifty50", "open", ["spx"], [])
    nxt = fr["nifty50"].index[
        fr["nifty50"].index.get_loc(d) + 1
    ]  # India's day after: the holiday session is not there; the latest earlier one is used
    assert tb["X"].loc[nxt, "spx_ret"] == pytest.approx(
        fr["spx"]["close"].pct_change().loc[fr["spx"].index[fr["spx"].index < nxt][-1]]
    )
    stale = ll._asof(
        np.array([np.datetime64("2026-01-20", "ns")]),
        np.array([np.datetime64("2026-01-01", "ns")]),
        np.array([0.5]),
        6,
    )
    assert np.isnan(stale[0])  # a reading older than the limit is empty


def test_targets_and_the_us_reverse_direction():
    fr = world_frames(n=300, mode="none")
    cfg = ll.load_config()
    tb = ll.build(fr, KINDS, META, cfg, "nifty50", "nifty50", "open", ["spx"], [])
    y, _end = ll.targets_for("gap", tb, fr, "nifty50")
    f = fr["nifty50"]
    assert y[5] == pytest.approx(f["open"].iloc[5] / f["close"].iloc[4] - 1) and np.isnan(
        y[-1]
    )  # the live row has no target yet
    y2, _ = ll.targets_for("open_close", tb, fr, "nifty50")
    assert y2[7] == pytest.approx(f["close"].iloc[7] / f["open"].iloc[7] - 1)
    tc = ll.build(fr, KINDS, META, cfg, "nifty50", "nifty50", "close", ["spx"], [])
    y5, _ = ll.targets_for("next5", tc, fr, "nifty50")
    assert y5[10] == pytest.approx(f["close"].iloc[15] / f["close"].iloc[10] - 1) and np.isnan(
        y5[-1]
    )
    fr["spx"]["open"] = fr["spx"]["close"].shift(1).fillna(fr["spx"]["close"]) * 1.003  # a real overnight gap, so open != previous close
    tu = ll.build(fr, KINDS, META, cfg, "nifty50", "spx", "close", ["nifty50"], [])
    yu, endu = ll.targets_for("us_next", tu, fr, "spx")
    s = fr["spx"]
    assert yu[10] == pytest.approx(
        s["close"].iloc[10] / s["open"].iloc[10] - 1
    )  # the S&P session of the same date, OPEN to close: the gap before the open cannot be traded from the Indian close
    assert yu[10] != pytest.approx(s["close"].iloc[10] / s["close"].iloc[9] - 1)
    assert (endu[10] - tu["D"][10]) / np.timedelta64(1, "h") < 12.5


def test_no_verdict_below_100_independent_events():
    fr = world_frames(n=700, mode="lag")
    res = ll.run(None, frames=fr, only=["next21", "next5"], flows=None)
    for key in ("nifty50:next21", "nifty50:next5"):
        t = res["targets"][key]
        assert t["ok"]
        for m in t["models"]:
            if not m["baseline_model"]:
                assert (
                    m["independent"] < 100
                    and m["verdict"] == "too_few"
                    and "independent events" in m["why"]
                )


def test_costs_come_off_every_trade_and_baselines_are_reported(planted):
    m = verdict(planted, "nifty50:open_close", "ols:spx_ret")
    assert m["avg_trade"] == pytest.approx(
        m["avg_trade_gross"] - 0.0035, abs=1e-9
    )  # 0.35% India round trip
    assert set(m["baselines"]) == {"always_up", "yesterday", "gap_only"}
    assert m["calibration"] and len(m["calibration"]) == 5 and m["slope"] is not None
    assert planted["config"]["cost_in"] == 0.0035


def test_the_inverse_test_reports_both_directions_and_too_few_months():
    fr = world_frames(n=700, mode="none")
    inv = ll.inverse_test(fr, KINDS, None, ll.load_config())
    month, quarter = inv["periods"]["1M"], inv["periods"]["3M"]
    assert (
        month["n"] > 20
        and "us_strong_vs_weak" in month
        and "india_strong_vs_weak" in month
        and month["verdict"] == "too_few"
    )  # ~32 months < 100
    assert quarter["verdict"] == "too_few" and inv["fii_check"]["months_with_flow"] == 0
    assert (
        not month["us_strong_vs_weak"]["inverse"]
        or month["us_strong_vs_weak"]["difference"] < month["us_strong_vs_weak"]["luck"][0]
    )


def test_text_report_and_verdict_rows(planted, random_data):
    txt = ll.text_report(planted)
    assert "nifty50:open_close" in txt and "passes" in txt and "NOT tradable" in txt
    rows = verdicts.rows_world_leadlag("IN", planted, "experimental")
    byl = {r["label"].split(" (")[0]: r for r in rows}
    assert (
        byl["Open to close, same day"]["verdict"] == "above"
        and "experimental" in byl["Open to close, same day"]["changed"]
    )
    assert byl["Opening gap"]["verdict"] == "inside" and "not tradable" in byl["Opening gap"]["headline"]  # predictive is not an edge you can trade
    assert all("Stored run of" in r["headline"] for r in rows if r["numbers"])
    assert all(r["lane"] == "market:leadlag" and r["link"] == "markets:WORLD" for r in rows)
    none = verdicts.rows_world_leadlag("IN", random_data, "experimental")
    assert {r["verdict"] for r in none} <= {"inside", "too_few"} and all(
        r["changed"] == "nothing changed" for r in none
    )
    assert verdicts.rows_world_leadlag("IN", None)[0]["lane"] == "*"  # no run stored yet
    assert verdicts.rows_world_leadlag("US", planted) == []  # no us_next target in this run


def test_us_next_runs_and_shows_on_the_us_board():
    fr = world_frames(n=700, mode="none")
    res = ll.run(None, frames=fr, only=["us_next"], flows=None)
    t = res["targets"]["spx:us_next"]
    assert t["ok"] and t["horizon"] == 1 and any(not m["baseline_model"] for m in t["models"])
    rows = verdicts.rows_world_leadlag("US", res)
    assert len(rows) == 1 and "S&P 500 open to close" in rows[0]["label"]


def test_candidates_are_tradable_targets_only(planted):
    got = ll.best_candidates(planted, k=50)
    assert got and all(not r["target"].endswith(":gap") for r in got)
