# ruff: noqa: RUF059
"""News catalysts, intraday part 1: day-1 open -> close / high / low / close-vs-high on daily bars, after intraday costs, against random
stocks the same day; a planted slow-open-then-run is found above the band and noise is inside; small gap vs large gap; no look-ahead."""

import numpy as np
import pytest
from newshelp import panel_events

from jineeei.research import costs
from jineeei.research import news_intraday as ni
from jineeei.research import news_study as ns

CFG = ni.load_config()


def test_intraday_costs_come_from_the_intraday_model():
    c = ni.cost_of("IN")
    assert c == pytest.approx(costs.intraday_pct("IN"))
    assert 0.0015 < c < 0.0025  # brokerage + STT on the sell side + stamp + exchange + GST on Rs 30,000, about 0.19% round trip
    assert ni.cost_of("US") > c


def test_open_to_close_has_the_cost_taken_off_and_the_other_numbers_are_gross():
    px, items, plan, panel, ev, counts = panel_events(events=60, day1_run=0.02)
    icfg = ni.intraday_cfg(CFG)
    real = ni.real_day1(panel, ev, 0.002, icfg)
    k, t = ev["k"].to_numpy(), ev["t1"].to_numpy()
    gross = panel.C[t, k] / panel.O[t, k] - 1
    assert np.allclose(real["oc"], np.clip(gross - 0.002, -0.95, 3))
    assert np.allclose(real["oh"], panel.H[t, k] / panel.O[t, k] - 1)
    assert np.allclose(real["ol"], panel.L[t, k] / panel.O[t, k] - 1)
    assert np.allclose(real["ch"], panel.C[t, k] / panel.H[t, k] - 1)
    assert np.allclose(real["p3"], (gross > 0.03).astype(float)) and np.allclose(real["p5"], (gross > 0.05).astype(float))
    assert (real["oh"] >= real["oc"] - 0.0021).all() and (real["ch"] <= 1e-12).all()  # the high is never below the close


def test_planted_slow_open_and_run_is_above_the_band_in_both_periods():
    px, items, plan, panel, ev, counts = panel_events(events=240, day1_run=0.035, gap=0.005, seed=2)
    r = ni.study(panel, ev, counts, "IN", CFG, seed=1, reps=60)
    assert r["ok"]
    h = r["headline"]
    assert h["fit"]["verdict"] == "above" and h["check"]["verdict"] == "above" and h["verdict"] == "above"
    assert h["check"]["avg"] == pytest.approx(0.035 - r["cost"], abs=0.01)
    cell = next(c for c in r["cells"] if (c["type"], c["bucket"], c["timing"]) == ("order_win", "large", "after_close"))
    assert cell["outcomes"]["oh"]["all"]["avg"] > cell["outcomes"]["oc"]["all"]["avg"]  # the high is above where it ended
    assert cell["outcomes"]["p3"]["all"]["avg"] > 0.4  # most planted days closed more than 3% over the open
    assert r["cell_counts"]["above_both"] >= 1


def test_noise_is_inside_the_band():
    px, items, plan, panel, ev, counts = panel_events(events=240, day1_run=0.0, gap=0.005, seed=21)
    r = ni.study(panel, ev, counts, "IN", CFG, seed=1, reps=60)
    assert r["ok"] and r["headline"]["verdict"] in ("inside", "below")
    cc = r["cell_counts"]
    assert cc["above_both"] <= max(3, cc["with_both_periods"] * 0.1)


def test_a_small_gap_that_runs_more_is_found_and_shuffled_gaps_are_not():
    px, items, plan, panel, ev, counts = panel_events(events=240, day1_run=0.04, gap=0.005, big_gap_share=0.5, big_gap=0.07, big_gap_run=0.0, seed=4)
    r = ni.study(panel, ev, counts, "IN", CFG, seed=1, reps=60)
    e = r["gap_effect"]["all"]
    assert e["verdict"] == "small_gap_runs_more"
    assert e["check"]["avg_small"] > e["check"]["avg_large"] + 0.02 and e["check"]["corr"] < 0
    px, items, plan, panel, ev, counts = panel_events(events=240, day1_run=0.02, gap=0.005, big_gap_share=0.5, big_gap=0.07, big_gap_run=0.02, seed=4)
    r = ni.study(panel, ev, counts, "IN", CFG, seed=1, reps=60)
    assert r["gap_effect"]["all"]["verdict"] in ("no_difference", "mixed")  # same run whatever the gap


def test_gap_groups_cover_every_gap_once():
    groups = ni.gap_groups([0.0, 0.02, 0.05])
    assert [g[0] for g in groups] == ["gap below 0%", "gap 0% to 2%", "gap 2% to 5%", "gap 5% and above"]
    for g in (-0.1, 0.0, 0.01, 0.02, 0.049, 0.05, 0.3):
        assert sum(a <= g < b for _, a, b in groups) == 1


def test_gap_effect_needs_enough_events_in_both_groups():
    rng = np.random.default_rng(0)
    gap = np.concatenate([np.full(10, 0.01), np.full(100, 0.06)])
    oc = rng.normal(0, 0.01, 110)
    assert ni.gap_effect(gap, oc, 0.02, 30, rng, 50)["verdict"] == "too_few"


def test_no_look_ahead_a_price_after_day_1_changes_nothing():
    px, items, plan, panel, ev, counts = panel_events(events=60, seed=8, day1_run=0.02)
    cut_day = px["trade_date"].unique()[300]
    sub = items[items["first_session"] < cut_day.date()]
    ev1, _ = ns.events_from_items(panel, sub)
    px2 = px.copy()
    after = px2["trade_date"] > cut_day
    px2.loc[after, ["open", "high", "low", "close", "adj_close"]] *= 3
    panel2 = ns.NewsPanel(px2)
    ev2, _ = ns.events_from_items(panel2, sub)
    icfg = ni.intraday_cfg(CFG)
    a, b = ni.real_day1(panel, ev1, 0.002, icfg), ni.real_day1(panel2, ev2, 0.002, icfg)
    assert all(np.allclose(a[k], b[k], equal_nan=True) for k in ni.KEYS)


def test_too_few_events_no_verdict():
    px, items, plan, panel, ev, counts = panel_events(events=15)
    r = ni.study(panel, ev, counts, "IN", CFG, seed=1, reps=30)
    assert r["ok"] is False


def test_text_report_runs():
    px, items, plan, panel, ev, counts = panel_events(events=120, day1_run=0.03)
    r = ni.study(panel, ev, counts, "IN", CFG, seed=1, reps=30)
    txt = ni.text_report(r)
    assert "Headline cell" in txt and "Gap question" in txt
