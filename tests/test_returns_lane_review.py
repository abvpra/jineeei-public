# ruff: noqa: F811
"""The live review of a lane on the 2-week return: the paper lists' baskets (hold 10 sessions, after costs) against the random control of the same
lists, mean AND median, and the most volatile stocks; only a proposal, and no verdict without enough lists."""

import datetime as dt
import json

import pytest
from test_lane_review import LANE, SYMS, acct, fixed_clock, mkt, no_diversify  # noqa: F401
from test_observe import sessions_of

from jineeei.research import data, lane_review, lanes, returns

CFG = {"every_closed": 30, "min_each": 20, "min_lists": 20, "objective": "returns", "use_volatility_baseline": True}
LEAD = {"status": "lead", "evidence": {}}


def hold(pm, pmed, cm, cmed, lists=30):
    return {"paper": {"lists": lists, "mean": pm, "median": pmed, "worst10_mean": -0.05}, "control": {"lists": lists, "mean": cm, "median": cmed, "worst10_mean": -0.06}}


VOL = {"mean": 0.004, "median": 0.002, "weeks": 40}


# ----------------------------------------------------------------------------- the judgement (pure)
def test_below_the_control_on_mean_and_median_and_below_zero_proposes_failed():
    j = lane_review.judge_returns({"status": "trusted", "evidence": {}}, hold(-0.01, -0.012, 0.005, 0.003), CFG, VOL)
    assert j["proposed"] == "failed" and "propose failed" in j["summary"] and j["numbers"]["paper_median"] == -0.012
    assert lane_review.judge_returns({"status": "trusted", "evidence": {}}, hold(0.003, -0.012, 0.005, 0.003), CFG, VOL)["proposed"] is None  # the mean is above zero
    assert lane_review.judge_returns({"status": "trusted", "evidence": {}}, hold(-0.01, 0.004, 0.005, 0.003), CFG, VOL)["proposed"] is None  # the median is above the control
    assert lane_review.judge_returns({"status": "failed", "evidence": {}}, hold(-0.01, -0.012, 0.005, 0.003), CFG, VOL)["proposed"] is None  # already failed


def test_trusted_needs_the_control_and_the_volatile_stocks_beaten_on_mean_and_median():
    assert lane_review.judge_returns(LEAD, hold(0.02, 0.015, 0.004, 0.002), CFG, VOL)["proposed"] == "trusted"
    assert lane_review.judge_returns(LEAD, hold(0.02, 0.0015, 0.001, 0.0005), CFG, VOL)["proposed"] is None  # the median does not beat the volatile stocks' 0.2%
    j = lane_review.judge_returns(LEAD, hold(0.003, 0.015, 0.001, 0.0005), CFG, VOL)
    assert j["proposed"] is None and "most volatile" in j["summary"]  # the mean does not beat the volatile stocks' 0.4%
    assert lane_review.judge_returns(LEAD, hold(0.02, 0.015, 0.004, 0.02), CFG, VOL)["proposed"] is None  # the median trails the control: a mean carried by a few big winners
    assert lane_review.judge_returns(LEAD, hold(0.003, 0.0015, 0.001, 0.0005), CFG, None)["proposed"] == "trusted"  # no stored baseline: not required
    assert lane_review.judge_returns(LEAD, hold(0.003, 0.0015, 0.001, 0.0005), CFG | {"use_volatility_baseline": False}, VOL)["proposed"] == "trusted"
    assert lane_review.judge_returns({"status": "experimental", "evidence": {}}, hold(0.02, 0.015, 0.004, 0.002), CFG, VOL)["proposed"] is None  # only a lead can become trusted


def test_too_few_lists_is_no_verdict_whatever_the_numbers_say():
    for h in (hold(-0.05, -0.05, 0.05, 0.05, lists=19), None, {"paper": {"lists": 0}, "control": {"lists": 0}}):
        j = lane_review.judge_returns({"status": "trusted", "evidence": {}}, h, CFG, VOL)
        assert j["proposed"] is None and "No verdict" in j["summary"] and "20 lists" in j["summary"]


# ----------------------------------------------------------------------------- from the stored lists and prices
def add_lists(conn, days, lane=LANE, k_pick=1):
    """One list per day: `k_pick` algo picks in `lane` (SYMS 0..) and as many random control picks (SYMS 6..), saved like the paper shadow does."""
    for k, d in enumerate(days):
        key = f"rv-{k}"
        conn.execute(
            "INSERT INTO paper_batches (market, signal_date, list_key, label, source, entry_date, lock_at, target, stop, horizon, cost, rules) "
            "VALUES ('IN', %s, %s, 't', 'test', %s, %s, 0.10, 0.05, 20, 0.0035, %s)",
            (d, key, d + dt.timedelta(days=1), dt.datetime.combine(d, dt.time(3, 45), tzinfo=dt.UTC), ["momentum"]))  # fmt: skip
        for j in range(k_pick):
            conn.execute("INSERT INTO paper_picks (market, signal_date, list_key, symbol, kind, rules, reasons, status) VALUES ('IN',%s,%s,%s,'algo',%s,%s,'open')",
                         (d, key, SYMS[(k + j) % 6], ["momentum"], json.dumps({"lanes": [lane]})))  # fmt: skip
            conn.execute("INSERT INTO paper_picks (market, signal_date, list_key, symbol, kind, status) VALUES ('IN',%s,%s,%s,'control','open')", (d, key, SYMS[6 + (k + j) % 6]))
    conn.commit()


def by_hand(conn, day, symbol):
    """close(session 10) / open(next session) - 1 - cost, from the adjusted bars of the stock's own calendar."""
    px = data.prices("IN", day - dt.timedelta(days=5), day + dt.timedelta(days=40), symbols=[symbol], conn=conn).sort_values("trade_date").reset_index(drop=True)
    t = px.index[px["trade_date"].dt.date == day][0] if hasattr(px["trade_date"], "dt") else px.index[px["trade_date"] == day][0]
    f = px["adj_close"] / px["close"]
    entry, close = px.loc[t + 1, "open"] * f[t + 1], px.loc[t + 10, "adj_close"]
    return float(close / entry - 1 - returns.cost_of(returns.load_config(), "IN"))


def test_the_paper_lists_are_judged_on_the_ten_session_return_after_costs(acct, mkt):
    days = sessions_of(mkt)[-80:-30:2][:25]
    add_lists(mkt, days)
    rec = lane_review.hold_records(mkt, "IN")[LANE]
    want_p = [by_hand(mkt, d, SYMS[k % 6]) for k, d in enumerate(days)]
    want_c = [by_hand(mkt, d, SYMS[6 + k % 6]) for k, d in enumerate(days)]
    assert rec["paper"]["lists"] == 25 and rec["control"]["lists"] == 25
    assert rec["paper"]["mean"] == pytest.approx(sum(want_p) / 25) and rec["control"]["mean"] == pytest.approx(sum(want_c) / 25)
    assert rec["paper"]["median"] == pytest.approx(sorted(want_p)[12]) and rec["control"]["median"] == pytest.approx(sorted(want_c)[12])


def test_lists_whose_ten_sessions_have_not_passed_have_no_result_yet(acct, mkt):
    days = sessions_of(mkt)[-5:]  # the data ends before session 10 of these
    add_lists(mkt, days)
    assert lane_review.hold_records(mkt, "IN") == {}


def test_a_picks_basket_is_the_mean_of_its_picks_and_the_control_is_the_same_lists(acct, mkt):
    days = sessions_of(mkt)[-80:-40:2][:20]
    add_lists(mkt, days, k_pick=2)
    rec = lane_review.hold_records(mkt, "IN")[LANE]
    want = [(by_hand(mkt, d, SYMS[k % 6]) + by_hand(mkt, d, SYMS[(k + 1) % 6])) / 2 for k, d in enumerate(days)]
    assert rec["paper"]["lists"] == 20 and rec["paper"]["mean"] == pytest.approx(sum(want) / 20)
    assert rec["control"]["lists"] == 20  # only the control picks of the lists the lane was in


def test_run_reviews_after_the_milestone_with_the_return_numbers_and_changes_nothing(acct, mkt, monkeypatch):
    days = sessions_of(mkt)[-90:-30:2][:30]
    add_lists(mkt, days)
    mkt.execute("UPDATE paper_picks SET status = 'closed', ret_net = 0.0, exit_reason = 'time'")  # 30 closed paper trades: the milestone
    mkt.commit()
    monkeypatch.setattr(lane_review, "settings", lambda: CFG)
    new = [r for r in lane_review.run(mkt, "IN") if r["lane"] == LANE]
    assert len(new) == 1 and new[0]["numbers"]["objective"] == "returns" and new[0]["numbers"]["hold_lists"] == 30
    assert new[0]["current_status"] == lanes.registry(mkt, "IN")[LANE]["status"] and mkt.execute("SELECT count(*) FROM lane_log").fetchone()[0] == 0  # a proposal at most
    assert "Hold 10 sessions after costs" in new[0]["summary"]


def test_the_volatility_baseline_is_the_latest_pool_runs_return_judgement(mkt):
    assert lane_review.volatility_hold(mkt, "IN") is None
    mkt.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, top, walk) VALUES ('IN', CURRENT_DATE, '{}', '{}', '[]', '[]', %s::jsonb)",
                (json.dumps({"returns": {"volatility": {"mean": 0.004, "median": 0.002, "weeks": 40}}}),))  # fmt: skip
    mkt.commit()
    assert lane_review.volatility_hold(mkt, "IN") == {"mean": 0.004, "median": 0.002, "weeks": 40}
    assert returns.label_frame.__defaults__ is not None
