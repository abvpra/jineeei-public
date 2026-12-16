"""My Book rules (pure): bucket screens, the add-ladder and its caps, the panic entry signal, the time-weighted return, supply as information."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from jineeei.research import mybook_rules as R

CFG = R.load_config()
D = dt.date


def qtab(rows):
    """rows: (period_end, revenue, profit) -> the quarters table."""
    q = pd.DataFrame(rows, columns=["period_end", "revenue", "net_profit"])
    q["period_end"] = pd.to_datetime(q["period_end"])
    return q


def eight(rev_growth=0.15, np_growth=0.2, base_rev=100.0, base_np=10.0):
    """Eight quarters: the year-ago four, then four growing by the given rates."""
    ends = [D(2024, 9, 30), D(2024, 12, 31), D(2025, 3, 31), D(2025, 6, 30), D(2025, 9, 30), D(2025, 12, 31), D(2026, 3, 31), D(2026, 6, 30)]
    rows = [(e, base_rev, base_np) for e in ends[:4]] + [(e, base_rev * (1 + rev_growth), base_np * (1 + np_growth)) for e in ends[4:]]
    return qtab(rows)


# ----------------------------------------------------------------------------- quarters, point in time
def test_quarters_public_only_counts_what_was_known_and_keeps_one_basis():
    rows = [(D(2026, 3, 31), True, 100, 10, D(2026, 5, 10)), (D(2026, 6, 30), True, 120, 12, D(2026, 8, 10)), (D(2026, 6, 30), False, 90, 9, D(2026, 8, 10))]
    assert len(R.quarters_public(rows, D(2026, 7, 1))) == 1
    q = R.quarters_public(rows, D(2026, 9, 1))
    assert list(q["revenue"]) == [100, 120]  # the consolidated basis of the latest quarter, not the standalone one


def test_yoy_table_matches_the_same_quarter_a_year_earlier():
    y = R.yoy_table(eight(0.2, 0.5))
    assert y.iloc[4:]["rev_yoy"].round(3).tolist() == [0.2] * 4
    assert y.iloc[4:]["np_yoy"].round(3).tolist() == [0.5] * 4
    assert y.iloc[:4]["rev_yoy"].isna().all()  # no year-earlier quarter stored


def test_ttm_profit_needs_four_consecutive_quarters():
    assert R.ttm_profit(eight()) == pytest.approx(sum(eight()["net_profit"].tail(4)))
    gap = eight().drop(index=6).reset_index(drop=True)
    assert R.ttm_profit(gap) is None


def test_growth_consistency_says_how_many_quarters_it_has():
    st, text, info = R.growth_consistency(eight(0.2, 0.3), CFG)
    assert st == "pass" and info["quarters"] == 4 and "4 quarters" in text and "8 wanted" in text
    st2, _, _ = R.growth_consistency(eight(0.02, 0.02), CFG)
    assert st2 == "fail"
    st3, text3, _ = R.growth_consistency(eight().head(5), CFG)
    assert st3 == "unknown" and "year-on-year quarters stored" in text3


# ----------------------------------------------------------------------------- bucket 1: quality on sale
def test_fall_explained_by_the_market_passes_and_a_stock_specific_fall_fails():
    ok, _ = R.fall_explained(-0.12, -0.10, CFG)  # the market and sector account for most of it
    assert ok is True
    ok2, text = R.fall_explained(-0.20, -0.03, CFG)  # only 15% of the fall is explained and 17 points are the stock's own
    assert ok2 is False and "own" in text
    ok3, _ = R.fall_explained(-0.04, -0.01, CFG)  # the unexplained part is small
    assert ok3 is True
    assert R.fall_explained(None, 0.0, CFG)[0] is None


def test_quality_price_needs_20pct_under_the_high_or_10pct_over_the_low():
    c = {x["id"]: x for x in R.quality_price(78.0, 100.0, 60.0, -0.05, -0.05, 1.0, CFG)}
    assert c["price"]["status"] == "pass"  # 22% under the high
    c = {x["id"]: x for x in R.quality_price(90.0, 100.0, 85.0, -0.05, -0.05, 1.0, CFG)}
    assert c["price"]["status"] == "pass"  # only 10% under the high but within 10% of the low (5.9% above)
    c = {x["id"]: x for x in R.quality_price(95.0, 100.0, 60.0, -0.05, -0.05, 1.0, CFG)}
    assert c["price"]["status"] == "fail"


def test_unknown_debt_does_not_block_but_a_failed_one_does():
    crit = R.quality_fundamentals(eight(), {}, 1e9, 5e7, CFG)
    v = R.verdict_of(crit, CFG["screen"]["unknown_ok"])
    assert v["ok"] and v["missing"] == ["debt"]
    crit = R.quality_fundamentals(eight(), {"debt_equity": 2.5}, 1e9, 5e7, CFG)
    assert R.verdict_of(crit, CFG["screen"]["unknown_ok"])["fails"] == ["debt"]


def test_loss_making_fails_the_profit_criterion():
    losing = qtab([(D(2025, 9, 30), 100, -5), (D(2025, 12, 31), 100, -4), (D(2026, 3, 31), 100, -3), (D(2026, 6, 30), 100, -2)])
    crit = {c["id"]: c for c in R.quality_fundamentals(losing, {"debt_equity": 0.1}, 1e9, 5e7, CFG)}
    assert crit["profit"]["status"] == "fail"


def test_evaluator_reds_and_risk_flags_fail_the_screen():
    checks = [{"id": "C1", "name": "News shock", "status": "red", "evidence": "fell 20%"}, {"id": "B2", "name": "Weak reaction", "status": "amber", "evidence": ""},
              {"id": "E4", "name": "Expensive", "status": "amber", "evidence": ""}]
    c = {x["id"]: x for x in R.evaluator_criteria(checks, CFG)}
    assert c["evaluator"]["status"] == "fail" and c["flags"]["status"] == "fail" and "C1" in c["flags"]["text"] and "B2" in c["flags"]["text"] and "E4" not in c["flags"]["text"]
    clean = R.evaluator_criteria([{"id": "E4", "name": "Expensive", "status": "amber", "evidence": ""}], CFG)
    assert all(x["status"] == "pass" for x in clean)
    assert all(x["status"] == "unknown" for x in R.evaluator_criteria(None, CFG))


# ----------------------------------------------------------------------------- the ladder
def test_ladder_levels_are_fixed_from_the_first_buy_and_scale_with_volatility():
    calm = R.ladder_plan(100.0, 0.08, CFG)
    assert [round(x["pct"], 4) for x in calm["levels"]] == [-0.08, -0.15, -0.25] and [x["price"] for x in calm["levels"]] == [92.0, 85.0, 75.0]
    wild = R.ladder_plan(100.0, 0.12, CFG)
    assert wild["scale"] == pytest.approx(1.5) and wild["levels"][0]["price"] == pytest.approx(88.0)
    capped = R.ladder_plan(100.0, 0.5, CFG)
    assert capped["scale"] == CFG["quality_sale"]["ladder"]["vol_max_scale"]
    assert R.ladder_plan(100.0, 0.01, CFG)["scale"] == CFG["quality_sale"]["ladder"]["vol_min_scale"]
    assert R.ladder_plan(100.0, None, CFG)["scale"] == 1.0


def test_ladder_state_shows_next_level_and_room_under_the_cap():
    plan = R.ladder_plan(100.0, 0.08, CFG)
    s = R.ladder_state(plan, 0, 95.0, 5000.0, 100000.0, {"ok": True, "text": ""})
    assert s["next"]["price"] == 92.0 and s["reached"] is False and s["room_value"] == pytest.approx(5000.0) and s["adds_left"] == 3
    s = R.ladder_state(plan, 0, 91.0, 5000.0, 100000.0, {"ok": True, "text": ""})
    assert s["reached"] is True
    s = R.ladder_state(plan, 3, 70.0, 12000.0, 100000.0, None)
    assert s["next"] is None and s["over_cap"] and any("All planned adds" in w for w in s["warnings"]) and s["room_value"] == 0.0


def test_an_add_beyond_the_plan_is_named():
    plan = R.ladder_plan(100.0, 0.08, CFG)
    ok = {"ok": True, "text": ""}
    st = R.ladder_state(plan, 0, 91.0, 5000.0, 100000.0, ok)
    assert R.add_check(st, 91.0, 2000.0, ok) == []  # at the first level, thesis fine, inside the cap room
    assert "above the next add level" in R.add_check(st, 97.0, 2000.0, ok)[0]
    assert any("cap" in w for w in R.add_check(st, 91.0, 9000.0, ok))
    assert "thesis check failed" in R.add_check(st, 91.0, 1000.0, {"ok": False, "text": "weak"})
    done = R.ladder_state(plan, 3, 60.0, 5000.0, 100000.0, ok)
    assert "all planned adds are used" in R.add_check(done, 60.0, 100.0, ok)


def test_thesis_check_blocks_on_weaker_results_or_a_risk_red():
    assert R.thesis_check(eight(0.1, 0.2), [], CFG)["ok"] is True
    assert R.thesis_check(eight(-0.05, 0.2), [], CFG)["ok"] is False  # revenue down on the year before
    reds = [{"id": "C1", "name": "News shock", "status": "red", "evidence": ""}]
    t = R.thesis_check(eight(0.1, 0.2), reds, CFG)
    assert t["ok"] is False and "C1" in t["text"]
    assert R.thesis_check(pd.DataFrame(columns=["period_end", "revenue", "net_profit"]), None, CFG)["ok"] is None


# ----------------------------------------------------------------------------- bucket 2: the panic entry signal
def px(closes, highs=None, lows=None):
    c = np.array(closes, float)
    return c, np.array(highs if highs is not None else c * 1.01, float), np.array(lows if lows is not None else c * 0.99, float)


def test_a_close_above_the_previous_high_is_the_bounce_signal():
    high, low = [101, 99, 97, 96, 97], [99, 97, 95, 94, 95]
    c, h, l = px([100, 98, 96, 95, 95.5], highs=high, lows=low)
    assert R.panic_signal(c, h, l, "US", 4)["signal"] is False  # 95.5 is under the previous high 96: still falling or flat
    c, h, l = px([100, 98, 96, 95, 96.5], highs=high, lows=low)
    s = R.panic_signal(c, h, l, "US", 4)
    assert s["signal"] is True and s["kind"] == "close above the previous high"


def test_still_locked_at_the_lower_circuit_is_not_a_signal_and_the_first_free_session_is():
    c = [100, 95, 90.25, 85.74, 81.45, 83.0]  # three 5% lower-circuit closes at the day's low, then a free session
    low = [99, 95, 90.25, 85.74, 81.45, 80.0]
    high = [101, 99, 94, 89, 85, 84.0]
    cc, hh, ll = px(c, high, low)
    s4 = R.panic_signal(cc, hh, ll, "IN", 4)
    assert s4["signal"] is False and s4.get("still_locked") is True  # selling has not stopped
    s5 = R.panic_signal(cc, hh, ll, "IN", 5)
    assert s5["signal"] is True and s5["kind"] == "first session off the lower circuit"


def test_a_lock_is_only_known_for_india():
    assert R.locked_lower(95.0, 100.0, 95.0, 100.0, "IN") is True
    assert R.locked_lower(95.0, 100.0, 95.0, 100.0, "US") is False
    assert R.locked_lower(96.0, 100.0, 95.0, 100.0, "IN") is False  # -4% is not a band


def test_panic_criteria_need_momentum_a_deep_fall_strong_results_and_no_company_news():
    res = ("pass", "strong", {})
    c = R.panic_criteria(0.95, -0.25, res, [], CFG)
    assert R.verdict_of(c, [])["ok"]
    assert "momentum" in R.verdict_of(R.panic_criteria(0.5, -0.25, res, [], CFG), [])["fails"]
    assert "panic" in R.verdict_of(R.panic_criteria(0.95, -0.10, res, [], CFG), [])["fails"]
    assert "results" in R.verdict_of(R.panic_criteria(0.95, -0.25, ("fail", "weak", {}), [], CFG), [])["fails"]
    news = [{"id": "C3", "name": "Negative filings", "status": "amber", "evidence": "SEBI order"}]
    assert "news" in R.verdict_of(R.panic_criteria(0.95, -0.25, res, news, CFG), [])["fails"]


# ----------------------------------------------------------------------------- bucket 3, 4, 5
def test_compounder_criteria_mark_what_the_data_cannot_say():
    c = R.compounder_criteria(eight(0.2, 0.3), {}, 0.2, None, CFG)
    v = R.verdict_of(c, CFG["screen"]["unknown_ok"])
    assert v["ok"] and set(v["missing"]) == {"roe", "debt", "dividend"}
    c = R.compounder_criteria(eight(0.2, 0.3), {"roe": 0.05, "debt_equity": 0.1}, 0.4, 5, CFG)
    assert set(R.verdict_of(c, [])["fails"]) == {"roe", "vol"}


def test_luck_flags_surveillance_pledge_losses_and_volume():
    losing = qtab([(D(2025, 3, 31), 100, -1), (D(2025, 6, 30), 100, -1), (D(2025, 9, 30), 100, -2), (D(2025, 12, 31), 100, -2), (D(2026, 3, 31), 100, -4), (D(2026, 6, 30), 100, -5),
                   (D(2026, 9, 30), 100, -6), (D(2026, 12, 31), 100, -7)])  # fmt: skip
    f = {x["id"]: x for x in R.luck_flags(losing, {"surveillance_text": "ASM", "pledged_pct": 0.4}, 1e6, 5, "IN", CFG)}
    assert [f[k]["status"] for k in ("surveillance", "pledged", "losses", "volume")] == ["fail"] * 4
    ok = {x["id"]: x for x in R.luck_flags(eight(), {"surveillance_text": "none", "pledged_pct": 0.0}, 5e7, 0, "IN", CFG)}
    assert all(v["status"] == "pass" for v in ok.values())
    unk = {x["id"]: x for x in R.luck_flags(eight(), {}, 5e7, 0, "IN", CFG)}
    assert unk["surveillance"]["status"] == "unknown" and unk["pledged"]["status"] == "unknown"


def test_caps_for_luck_and_themes():
    pos = [{"symbol": "A", "bucket": "luck", "value": 1500.0}, {"symbol": "B", "bucket": "luck", "value": 600.0}, {"symbol": "E", "bucket": "luck", "value": 3500.0}, {"symbol": "C", "bucket": "theme", "theme": "Defence", "value": 8000.0},
           {"symbol": "D", "bucket": "theme", "theme": "Defence", "value": 9000.0}]  # fmt: skip
    w = R.bucket_caps(pos, 100000.0, CFG)
    kinds = {(x["kind"], x.get("symbol") or x.get("theme")) for x in w}
    assert any(x["kind"] == "cap_total" for x in w) and ("cap_stock", "A") in kinds and ("cap_stock", "B") not in kinds and ("cap_stock", "E") in kinds
    assert ("cap_theme", "Defence") in kinds and ("cap_stock", "C") in kinds and ("cap_stock", "D") in kinds
    assert R.bucket_caps(pos, 0, CFG) == []


def test_averaging_down_is_found_in_the_log():
    ev = [{"id": 1, "kind": "open", "event_date": D(2026, 1, 1), "qty": 10, "price": 100}, {"id": 2, "kind": "add", "event_date": D(2026, 2, 1), "qty": 5, "price": 80},
          {"id": 3, "kind": "add", "event_date": D(2026, 3, 1), "qty": 5, "price": 120}]  # fmt: skip
    ad = R.averaging_down(ev)
    assert len(ad) == 1 and ad[0]["price"] == 80


# ----------------------------------------------------------------------------- supply is information; breaks come from the business
def test_supply_checks_are_information_only_and_never_a_risk_flag_in_the_buckets_that_ignore_them():
    checks = [{"id": "D1", "name": "Pending dilution", "status": "amber", "evidence": "QIP of 5% approved"}, {"id": "D3", "name": "Promoter selling", "status": "red", "evidence": "-2 points"},
              {"id": "E4", "name": "Expensive", "status": "amber", "evidence": ""}]  # fmt: skip
    info = R.supply_info(checks, CFG)
    assert {i["id"] for i in info} == {"D1", "D3"}
    c = R.compounder_criteria(eight(0.2, 0.3), {}, 0.2, 5, CFG)
    assert all(x["id"] not in ("D1", "D2", "D3") for x in c)  # no supply criterion in the compounder screen
    neg = R.negative_quarters(eight(0.2, 0.3))
    assert R.thesis_break(neg, 2)["break"] is False  # supply never enters a thesis break


def test_mps_gap_shows_forced_supply_above_the_limit_and_room_below_it():
    hi = R.mps_info(81.2, CFG)
    assert hi["forced_supply"] and hi["excess_points"] == pytest.approx(6.2) and "75%" in hi["text"] and "Information only" in hi["text"]
    lo = R.mps_info(62.0, CFG)
    assert not lo["forced_supply"] and lo["room_points"] == pytest.approx(13.0)
    assert R.mps_info(60.0, CFG, "US") is None and R.mps_info(None, CFG) is None


def test_thesis_break_needs_two_negative_business_quarters_in_a_row():
    # the last two quarters are down on the year before
    q = qtab([(D(2024, 12, 31), 100, 10), (D(2025, 3, 31), 100, 10), (D(2025, 6, 30), 100, 10), (D(2025, 9, 30), 100, 10), (D(2025, 12, 31), 90, 8), (D(2026, 3, 31), 92, 7)])
    neg = R.negative_quarters(q)
    assert [x["negative"] for x in neg] == [True, True]
    tb = R.thesis_break(neg, 2)
    assert tb["break"] is True and tb["negative_in_a_row"] == 2
    ok = R.thesis_break([{"negative": True}, {"negative": False}], 2)
    assert ok["break"] is False
    # profit down with the margin squeezed counts even when revenue grew
    sq = qtab([(D(2025, 3, 31), 100, 20), (D(2026, 3, 31), 110, 10)])
    n = R.negative_quarters(sq)
    assert n[-1]["negative"] and n[-1]["why"] == "profit down, margin squeezed"


# ----------------------------------------------------------------------------- time-weighted return
def test_twr_ignores_money_put_in_and_taken_out():
    idx = pd.bdate_range("2026-01-05", periods=5)
    # 100 invested on day 1; day 2 +10%; day 3: add 100 (value 210 after the add); day 4: -5% on 210; day 5: withdraw 100
    v = pd.Series([100, 110, 210, 199.5, 99.5], index=idx)
    f = pd.Series([100, 0, 100, 0, -100], index=idx)
    lv = R.twr_levels(v, f)
    assert lv.iloc[0] == 100 and lv.iloc[1] == pytest.approx(110)
    assert lv.iloc[2] == pytest.approx(110)  # the added money is a flow, not a gain
    assert lv.iloc[3] == pytest.approx(110 * 0.95)
    assert lv.iloc[4] == pytest.approx(110 * 0.95)  # the withdrawal is not a loss


def test_twr_starts_at_the_first_position_and_drawdown_is_peak_to_trough():
    idx = pd.bdate_range("2026-01-05", periods=6)
    lv = R.twr_levels(pd.Series([0, 0, 100, 120, 90, 99], index=idx), pd.Series([0, 0, 100, 0, 0, 0], index=idx))
    assert math.isnan(lv.iloc[0]) and lv.iloc[2] == 100
    dd = R.max_drawdown(lv)
    assert dd["max_dd"] == pytest.approx(90 / 120 - 1) and dd["from"] == idx[3].date().isoformat() and dd["to"] == idx[4].date().isoformat()
    assert R.total_return(lv) == pytest.approx(-0.01)
    assert R.window_return(lv, 2) == pytest.approx(99 / 120 - 1)
    assert R.window_return(lv, 20) is None
    assert R.rolling_mean(pd.Series(np.arange(100.0, 130.0)), 10) == pytest.approx(np.mean([(100 + i + 10) / (100 + i) - 1 for i in range(20)]))


# ----------------------------------------------------------------------------- scoreboard tiers
def _levels(r_daily, n=400, start="2025-01-01"):
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(100 * np.cumprod(1 + np.asarray(r_daily if hasattr(r_daily, "__len__") else np.full(n, r_daily))), index=idx)


def test_tiers_count_passes_in_a_row_and_each_check_says_why():
    cfg = R.load_config()
    idx = _levels(0.0003)
    me = _levels(0.0002)
    strong = _levels(0.0009)  # beats me, the index, no deeper fall, ahead every quarter
    card = R.tier_card(strong, me, idx, cfg, "IN", 0.0)
    assert [c["id"] for c in card["checks"]] == ["me", "index", "dd", "quarters"]
    assert card["tier"] == 4 and all(c["status"] == "pass" for c in card["checks"]) and "quarters" in card["checks"][3]["text"]
    weak = _levels(0.0001)  # behind me: tier 0 even though other checks are separate
    w = R.tier_card(weak, me, idx, cfg, "IN", 0.0)
    assert w["checks"][0]["status"] == "fail" and w["tier"] == 0


def test_the_index_test_uses_costs_tax_and_the_margin_over_the_same_days():
    cfg = R.load_config()
    idx = _levels(0.0003)
    s = _levels(0.00031)  # a hair ahead of the index: not enough for the margin
    near = R.tier_card(s, None, idx, cfg, "IN", 0.0)
    assert next(c for c in near["checks"] if c["id"] == "index")["status"] == "fail"
    ahead = _levels(0.0006)
    ok = R.tier_card(ahead, None, idx, cfg, "IN", 0.0)
    assert next(c for c in ok["checks"] if c["id"] == "index")["status"] == "pass"
    # the same strategy with a heavy trading cost no longer clears the margin
    dragged = R.tier_card(ahead, None, idx, cfg, "IN", 0.5)
    assert next(c for c in dragged["checks"] if c["id"] == "index")["status"] == "fail"
    # tax hits a bigger gain harder: the difference after tax is smaller than before tax
    c = next(c for c in ok["checks"] if c["id"] == "index")
    raw = R.total_return(ahead) - R.total_return(idx.reindex(ahead.index))
    assert c["value"] < raw


def test_drawdown_and_quarter_tiers():
    cfg = R.load_config()
    n = 400
    idx = _levels(0.0003, n)
    rough = np.full(n, 0.0009)
    rough[100:130] = -0.02  # a deep hole the index never had
    r = R.tier_card(_levels(rough, n), None, idx, cfg, "IN", 0.0)
    assert next(c for c in r["checks"] if c["id"] == "dd")["status"] == "fail"
    short = R.tier_card(_levels(0.0009, 120), None, _levels(0.0003, 120), cfg, "IN", 0.0)
    assert next(c for c in short["checks"] if c["id"] == "quarters")["status"] == "unknown"  # under four quarters
    wins, total = R.quarter_wins(_levels(0.0009, n), idx)
    assert total >= 4 and wins == total
    lose, total2 = R.quarter_wins(_levels(0.0001, n), idx)
    assert lose == 0 and total2 == total


def test_a_short_row_has_no_tiers_and_the_book_is_judged_on_the_index_only():
    cfg = R.load_config()
    idx = _levels(0.0003, 30)
    assert R.tier_card(_levels(0.001, 30), None, idx, cfg, "IN")["tier"] == 0
    full_idx = _levels(0.0003)
    book = _levels(0.0009)
    b = R.tier_card(book, book, full_idx, cfg, "IN", 0.0, is_me=True)
    assert b["checks"][0]["status"] == "unknown" and b["tier"] == 3  # the three tests it can take
