# ruff: noqa: RUF059
"""News catalysts, part 5: the gap and tradable variants study finds a planted drift and nothing on noise; point in time; costs; no verdict
below 30 events. Synthetic prices (tests/newshelp.py)."""

import numpy as np
import pytest
from newshelp import panel_events

from jineeei.research import news_study as ns

CFG = ns.load_config()


def test_events_are_one_per_planted_item_and_day_1_is_the_session_after_the_item():
    px, items, plan, panel, ev, counts = panel_events(events=60)
    assert len(ev) == 60 and counts["events"] == 60
    for e in ev.itertuples():
        assert panel.index[e.t1].date() > panel.index[e.tr].date()
        assert e.gap == pytest.approx(0.01, abs=0.02)


def test_the_gap_is_open_over_the_reference_close():
    px, items, plan, panel, ev, counts = panel_events(events=60, gap=0.03)
    assert ev["gap"].median() == pytest.approx(0.03, abs=1e-6)


def test_planted_drift_is_found_above_the_luck_band_in_both_periods():
    px, items, plan, panel, ev, counts = panel_events(events=240, day1_run=0.01, drift_after=0.012, gap=0.01)
    r = ns.study(panel, ev, counts, "IN", CFG, seed=1, reps=60)
    assert r["ok"] and r["events"] >= 200
    h = r["headline"]
    assert h["fit"]["verdict"] == "above" and h["check"]["verdict"] == "above" and h["verdict"] == "above"
    assert h["check"]["avg"] > 0.04  # 5 sessions of drift after costs


def test_noise_is_inside_the_band():
    px, items, plan, panel, ev, counts = panel_events(events=240, day1_run=0.0, drift_after=0.0, gap=0.01, seed=11)
    r = ns.study(panel, ev, counts, "IN", CFG, seed=1, reps=60)
    assert r["ok"]
    assert r["headline"]["verdict"] in ("inside", "below")
    cc = r["cell_counts"]
    assert cc["above_both"] <= max(3, cc["with_both_periods"] * 0.1)  # chance alone, not a pattern


def test_big_gaps_are_skipped_by_the_skip_variant():
    px, items, plan, panel, ev, counts = panel_events(events=120, gap=0.15, day1_run=0.0)
    real = ns.real_outcomes(panel, ev, CFG["study"], 0.002)
    assert np.isfinite(real["o5"]).all()
    assert np.isnan(real["o5_skip10"]).all() and np.isnan(real["o5_skip5"]).all()  # the 15% gap is above both limits


def test_costs_come_off_every_trade():
    px, items, plan, panel, ev, counts = panel_events(events=60, gap=0.0, day1_run=0.0)
    a = ns.real_outcomes(panel, ev, CFG["study"], 0.0)["o1"]
    b = ns.real_outcomes(panel, ev, CFG["study"], 0.01)["o1"]
    assert np.allclose(a - b, 0.01, atol=1e-9)


def test_buy_open_hold_one_is_the_day_1_open_to_close():
    px, items, plan, panel, ev, counts = panel_events(events=60)
    real = ns.real_outcomes(panel, ev, CFG["study"], 0.0)
    exp = panel.C[ev["t1"], ev["k"]] / panel.O[ev["t1"], ev["k"]] - 1
    assert np.allclose(real["o1"], exp)


def test_a_price_after_day_1_cannot_change_the_gap_or_the_day_1_numbers():
    px, items, plan, panel, ev, counts = panel_events(events=60, seed=5)
    px2 = px.copy()
    cut = px2["trade_date"] > px2["trade_date"].unique()[300]
    px2.loc[cut, ["open", "high", "low", "close", "adj_close"]] *= 0.2
    panel2 = ns.NewsPanel(px2)
    ev2, _ = ns.events_from_items(panel2, items[items["first_session"] <= px["trade_date"].unique()[300].date()])
    a = ev[ev["published_at"].isin(ev2["published_at"])].reset_index(drop=True)
    b = ev2.reset_index(drop=True)
    assert len(a) == len(b) > 0 and np.allclose(a["gap"], b["gap"])
    assert np.allclose(ns.real_outcomes(panel, a, CFG["study"], 0.0)["o1"], ns.real_outcomes(panel2, b, CFG["study"], 0.0)["o1"])


def test_too_few_events_gives_no_verdict():
    px, items, plan, panel, ev, counts = panel_events(events=20)
    r = ns.study(panel, ev, counts, "IN", CFG, seed=1, reps=30)
    assert r["ok"] is False and "30" in r["reason"]


def test_a_cell_below_30_events_in_a_period_is_too_few():
    px, items, plan, panel, ev, counts = panel_events(events=45, day1_run=0.05, drift_after=0.02)
    r = ns.study(panel, ev, counts, "IN", CFG, seed=1, reps=30)
    assert r["ok"] and r["check_events"] < 30
    assert r["headline"]["check"]["verdict"] == "too_few" and r["headline"]["verdict"] == "too_few"
