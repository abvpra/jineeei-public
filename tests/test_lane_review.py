# ruff: noqa: F811
"""Focus plan step 4: the live review of a lane after every 30 closed trades. It compares the lane's paper result with the random
control on the same lists and with its luck band, and only PROPOSES: a status changes when the owner approves, never before."""

import datetime as dt
import json

import pytest
from fastapi.testclient import TestClient
from test_trades import (  # noqa: F401  (fixtures)
    SYMS,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
)

from jineeei import cli
from jineeei.research import lane_review, lanes, trade_run
from jineeei.web import services
from jineeei.web.server import create_app

D = dt.date
H = {"X-Jineeei-Action": "1"}


@pytest.fixture(autouse=True)
def touch_objective(monkeypatch):
    """These tests are about the exit-rule trade (the "touch" objective); the 2-week return review is in test_returns_lane_review.py."""
    real = lane_review.settings
    monkeypatch.setattr(lane_review, "settings", lambda: real() | {"objective": "touch"})
START = D(2026, 5, 4)
LANE = "IN:rule:momentum"  # trusted at the start; no luck band on file, so break-even is the line


def add_closed(conn, n, algo_ret, ctrl_ret, lane=LANE, start=START, tag="a"):
    """n lists of one day each: a closed algo pick in `lane` and a closed random control, with the given returns."""
    for k in range(n):
        d = start + dt.timedelta(days=k)
        conn.execute(
            "INSERT INTO paper_batches (market, signal_date, list_key, label, source, entry_date, lock_at, target, stop, horizon, cost, rules) "
            "VALUES ('IN', %s, %s, 't', 'test', %s, %s, 0.10, 0.05, 20, 0.0035, %s)",
            (d, f"rv-{tag}", d + dt.timedelta(days=1), dt.datetime.combine(d, dt.time(3, 45), tzinfo=dt.UTC), ["momentum"]))  # fmt: skip
        conn.execute(
            "INSERT INTO paper_picks (market, signal_date, list_key, symbol, kind, rules, reasons, status, ret_net, exit_reason) "
            "VALUES ('IN', %s, %s, %s, 'algo', %s, %s, 'closed', %s, 'time')",
            (d, f"rv-{tag}", SYMS[k % 12], ["momentum"], json.dumps({"lanes": [lane]}), algo_ret))  # fmt: skip
        conn.execute(
            "INSERT INTO paper_picks (market, signal_date, list_key, symbol, kind, status, ret_net, exit_reason) "
            "VALUES ('IN', %s, %s, %s, 'control', 'closed', %s, 'time')",
            (d, f"rv-{tag}", SYMS[(k + 6) % 12], ctrl_ret))  # fmt: skip
    conn.commit()


# ----------------------------------------------------------------------------- the judgment
def cell(n, avg):
    return {"n": n, "avg": avg, "win": None}


def rec(pa, ca, closed=30, trades=0):
    return {"paper": cell(*pa), "control": cell(*ca), "trades": cell(trades, None), "closed": closed}


CFG = {"every_closed": 30, "min_each": 20}


def test_below_the_control_and_below_the_band_proposes_failed():
    ln = {"status": "trusted", "evidence": {"luck_band": [0.002, 0.008], "check_avg_trade": 0.0116}}
    j = lane_review.judge(ln, rec((30, -0.004), (30, 0.005)), CFG)
    assert j["proposed"] == "failed" and "Below both" in j["summary"] and "study check +1.16%" in j["summary"]
    assert lane_review.judge(ln, rec((30, 0.003), (30, 0.005)), CFG)["proposed"] is None  # below the control, but inside the band
    assert lane_review.judge(ln, rec((30, -0.004), (30, -0.006)), CFG)["proposed"] is None  # below the band, but above the control


def test_above_both_proposes_trusted_for_a_lead_only():
    ln = {"status": "lead", "evidence": {"luck_band": [0.002, 0.008]}}
    assert lane_review.judge(ln, rec((30, 0.02), (30, 0.004)), CFG)["proposed"] == "trusted"
    assert lane_review.judge(ln, rec((30, 0.006), (30, 0.004)), CFG)["proposed"] is None  # inside the band
    assert lane_review.judge(ln | {"status": "experimental"}, rec((30, 0.02), (30, 0.004)), CFG)["proposed"] is None
    assert lane_review.judge(ln | {"status": "trusted"}, rec((30, 0.02), (30, 0.004)), CFG)["proposed"] is None


def test_no_band_means_break_even_and_too_few_trades_means_no_verdict():
    ln = {"status": "lead", "evidence": {}}
    j = lane_review.judge(ln, rec((30, -0.01), (30, 0.01)), CFG)
    assert j["proposed"] == "failed" and "no luck band on file" in j["summary"]
    j = lane_review.judge(ln, rec((12, -0.01), (30, 0.01), trades=18), CFG)
    assert j["proposed"] is None and "No verdict" in j["summary"] and "needs 20" in j["summary"]
    assert lane_review.judge(ln, rec((0, None), (0, None), trades=30), CFG)["proposed"] is None  # real trades only: no control to compare
    assert lane_review.judge({"status": "failed", "evidence": {}}, rec((30, -0.01), (30, 0.01)), CFG)["proposed"] is None


# ----------------------------------------------------------------------------- the review
def test_a_review_comes_after_thirty_closed_trades_and_changes_nothing(acct, mkt):
    add_closed(mkt, 29, -0.01, 0.01)
    assert lane_review.run(mkt, "IN") == []  # 29 are not 30
    assert lanes.records(mkt, "IN")[LANE]["progress"] == 29
    add_closed(mkt, 1, -0.01, 0.01, start=D(2026, 7, 1), tag="b")
    new = [r for r in lane_review.run(mkt, "IN") if r["lane"] == LANE]
    assert len(new) == 1 and new[0]["proposed_status"] == "failed" and new[0]["state"] == "open" and new[0]["milestone"] == 1
    assert new[0]["current_status"] == "trusted" and lanes.registry(mkt, "IN")[LANE]["status"] == "trusted"  # a proposal, not a change
    assert mkt.execute("SELECT count(*) FROM lane_log").fetchone()[0] == 0
    assert [r for r in lane_review.run(mkt, "IN") if r["lane"] == LANE] == []  # once per milestone
    assert lanes.records(mkt, "IN")[LANE]["reviews_done"] == 1


def test_a_lane_that_keeps_its_status_is_recorded_as_reviewed(acct, mkt):
    add_closed(mkt, 30, 0.01, 0.0)  # above the control, and the lane is already trusted
    new = [r for r in lane_review.run(mkt, "IN") if r["lane"] == LANE]
    assert len(new) == 1 and new[0]["state"] == "kept" and new[0]["proposed_status"] is None
    assert lane_review.listing(mkt, "IN", "open") == []


def test_a_lead_above_both_is_proposed_for_trusted(acct, mkt):
    lanes.set_status(mkt, LANE, "lead", "test")
    add_closed(mkt, 30, 0.02, 0.0)
    r = next(x for x in lane_review.run(mkt, "IN") if x["lane"] == LANE)
    assert r["proposed_status"] == "trusted" and r["current_status"] == "lead"


# ----------------------------------------------------------------------------- the owner decides
def test_approving_sets_the_status_and_logs_the_review(acct, mkt):
    add_closed(mkt, 30, -0.01, 0.01)
    r = next(x for x in lane_review.run(mkt, "IN") if x["lane"] == LANE)
    done = lane_review.decide(mkt, r["id"], True, "owner", "agreed", via="cli")
    assert done["state"] == "approved" and done["decided_by"] == "owner"
    assert lanes.registry(mkt, "IN")[LANE]["status"] == "failed"
    log = lanes.log_rows(mkt, LANE)[0]
    assert log["via"] == "cli" and log["proposal_id"] == r["id"] and "live review" in log["reason"] and "agreed" in log["reason"]
    with pytest.raises(lanes.Invalid, match="already approved"):
        lane_review.decide(mkt, r["id"], True, "owner")


def test_dismissing_needs_a_reason_and_keeps_the_status(acct, mkt):
    add_closed(mkt, 30, -0.01, 0.01)
    r = next(x for x in lane_review.run(mkt, "IN") if x["lane"] == LANE)
    with pytest.raises(lanes.Invalid, match="reason"):
        lane_review.decide(mkt, r["id"], False, "owner", " ")
    d = lane_review.decide(mkt, r["id"], False, "owner", "one bad month, keep watching")
    assert d["state"] == "dismissed" and d["decision_note"] == "one bad month, keep watching"
    assert lanes.registry(mkt, "IN")[LANE]["status"] == "trusted" and mkt.execute("SELECT count(*) FROM lane_log").fetchone()[0] == 0


def test_a_proposal_is_stale_once_the_owner_changed_the_lane(acct, mkt):
    add_closed(mkt, 30, -0.01, 0.01)
    r = next(x for x in lane_review.run(mkt, "IN") if x["lane"] == LANE)
    lanes.set_status(mkt, LANE, "lead", "my own call")
    with pytest.raises(lanes.Invalid, match="changed from trusted to lead"):
        lane_review.decide(mkt, r["id"], True, "owner")
    assert lanes.registry(mkt, "IN")[LANE]["status"] == "lead"


# ----------------------------------------------------------------------------- Telegram, nightly, page, command
def test_the_message_lists_proposals_only(acct, mkt, monkeypatch):
    add_closed(mkt, 30, -0.01, 0.01)
    sent = []
    monkeypatch.setattr("jineeei.notify.send", lambda t: sent.append(t) or True)
    out = lane_review.run_and_tell(mkt, "IN")
    assert out["proposals"] >= 1 and out.get("sent") and len(sent) == 1
    assert "nothing changed; you decide" in sent[0] and f"{LANE}: trusted → failed" in sent[0] and "--approve" in sent[0]
    again = lane_review.run_and_tell(mkt, "IN")
    assert again["new"] == 0 and len(sent) == 1  # no repeat
    assert lane_review.message([]) is None


def test_the_nightly_step_runs_the_review_even_without_a_trades_account(mkt, monkeypatch):
    add_closed(mkt, 30, -0.01, 0.01)
    monkeypatch.setattr("jineeei.notify.send", lambda t: True)
    out = trade_run.run(mkt, "IN")
    assert out["skipped"] == "no Trades account yet" and out["lane_review"]["proposals"] >= 1


def test_the_page_shows_the_proposal_and_the_answer_is_the_owners(acct, mkt, monkeypatch):
    add_closed(mkt, 30, -0.01, 0.01)
    lane_review.run(mkt, "IN")
    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    api = TestClient(create_app())
    v = api.get("/api/lanes/IN").json()
    p = next(x for x in v["proposals"] if x["lane"] == LANE)
    assert p["proposed_status"] == "failed" and v["review"] == {"every_closed": 30, "min_each": 20, "use_volatility_baseline": True, "objective": "touch", "min_lists": 20}
    assert api.post(f"/api/lanes/IN/review/{p['id']}", json={"decision": "dismiss", "note": ""}, headers=H).status_code == 422
    assert api.post(f"/api/lanes/IN/review/{p['id']}", json={"decision": "maybe"}, headers=H).status_code == 422
    ok = api.post(f"/api/lanes/IN/review/{p['id']}", json={"decision": "approve", "note": "fine", "by": "owner"}, headers=H)
    assert ok.status_code == 200 and ok.json()["proposals"] == []
    assert next(ln for ln in ok.json()["lanes"] if ln["id"] == LANE)["status"] == "failed"
    assert ok.json()["log"][0]["via"] == "page"
    json.dumps(ok.json())


def test_the_command_reviews_approves_and_dismisses(acct, mkt, monkeypatch, capsys):
    add_closed(mkt, 30, -0.01, 0.01)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    assert cli.main(["lanes", "--market", "IN", "--review"]) == 0
    assert "proposal(s)" in capsys.readouterr().out
    assert cli.main(["lanes", "--market", "IN"]) == 0
    out = capsys.readouterr().out
    assert "PROPOSAL #" in out and "nothing changes until you do" in out
    rid = next(r["id"] for r in lane_review.listing(mkt, "IN", "open") if r["lane"] == LANE)
    assert cli.main(["lanes", "--dismiss", str(rid)]) == 1  # a reason is needed
    assert cli.main(["lanes", "--approve", str(rid), "--by", "owner"]) == 0
    assert f"Review #{rid} approved" in capsys.readouterr().out
    assert lanes.registry(mkt, "IN")[LANE]["status"] == "failed"


# ----------------------------------------------------------------------------- review fixes C (24 Nov 2026)
def test_a_no_verdict_review_does_not_use_the_milestone_up(acct, mkt):
    """30 closed but too few paper trades: the first review says "no verdict"; once there are enough, the SAME milestone is judged again and the proposal appears."""
    add_closed(mkt, 12, -0.01, 0.01)
    # 12 paper trades of the lane + 18 real ones (closed = 30) -> too few paper trades to judge

    first = lane_review.judge({"status": "trusted", "evidence": {}}, rec((12, -0.01), (12, 0.01), closed=30, trades=18), CFG)
    assert first["proposed"] is None and first["numbers"]["no_verdict"] is True
    # the stored review, written as run() would, then more data arrives
    mkt.execute("INSERT INTO lane_reviews (lane, milestone, closed, current_status, summary, numbers, state) VALUES (%s, 1, 30, 'trusted', %s, %s::jsonb, 'kept')",
                (LANE, first["summary"], json.dumps(first["numbers"])))  # fmt: skip
    mkt.commit()
    add_closed(mkt, 20, -0.01, 0.01, start=D(2026, 7, 1), tag="c")
    new = [r for r in lane_review.run(mkt, "IN") if r["lane"] == LANE]
    assert len(new) == 1 and new[0]["milestone"] == 1 and new[0]["proposed_status"] == "failed" and new[0]["state"] == "open"
    assert mkt.execute("SELECT count(*) FROM lane_reviews WHERE lane = %s", (LANE,)).fetchone()[0] == 1  # updated in place, not a second row
    assert [r for r in lane_review.run(mkt, "IN") if r["lane"] == LANE] == []  # a real verdict is final for the milestone


def test_a_dismissed_or_kept_real_verdict_is_not_judged_again(acct, mkt):
    add_closed(mkt, 30, 0.01, 0.0)
    assert [r["state"] for r in lane_review.run(mkt, "IN") if r["lane"] == LANE] == ["kept"]
    assert [r for r in lane_review.run(mkt, "IN") if r["lane"] == LANE] == []


def test_a_config_proposal_is_one_open_review_and_goes_to_telegram_once(acct, mkt, monkeypatch):
    sent = []
    monkeypatch.setattr("jineeei.notify.send", lambda t, *a, **k: sent.append(t))
    out = lane_review.run_and_tell(mkt, "IN")
    props = lane_review.listing(mkt, "IN", "open")
    integ = [r for r in props if r["lane"] == "IN:model:integrated"]
    assert len(integ) == 1 and integ[0]["proposed_status"] == "lead" and integ[0]["milestone"] == 0 and out["sent"] is True
    assert "IN:model:integrated" in sent[0]
    assert lanes.registry(mkt, "IN")["IN:model:integrated"]["status"] == "experimental"  # a proposal, not a change
    again = lane_review.run_and_tell(mkt, "IN")
    assert again["proposals"] == 0 and len(sent) == 1
    lane_review.decide(mkt, integ[0]["id"], False, "owner", "wait for the shadow")
    assert lane_review.run_and_tell(mkt, "IN")["proposals"] == 0  # dismissed: not proposed again
    done = lane_review.listing(mkt, "IN", "dismissed")
    assert [r["lane"] for r in done] == ["IN:model:integrated"]


def test_the_catalyst_lane_reads_its_evidence_from_the_verdict_board(acct, mkt):
    reg = lanes.registry(mkt, "IN")
    assert reg["IN:lane:catalyst"]["evidence"].get("note") == "no India results run-up verdict exists yet"
    mkt.execute("INSERT INTO verdict_rows (market, study, lane, label, status, verdict, headline, numbers) VALUES ('IN', 'results_study', 'results:runup10', 'Buy 10 sessions before results', 'ok', 'inside', %s, %s::jsonb)",
                ("Check period from 2026-01-02: 412 filings, average +1.13%.", json.dumps({"n": 412, "avg": 0.0113, "win": 0.54, "band": [-0.004, 0.012]})))  # fmt: skip
    mkt.commit()
    ev = lanes.registry(mkt, "IN")["IN:lane:catalyst"]["evidence"]
    assert ev["verdict"] == "inside" and ev["check_avg_trade"] == 0.0113 and ev["luck_band"] == [-0.004, 0.012] and ev["trades"] == 412 and ev["verdict_lane"] == "results:runup10"
    assert lanes.registry(mkt, "US")["US:lane:catalyst"]["evidence"]["check_avg_trade"] == 0.0124  # the US lane keeps its own written evidence


def test_the_integrated_shadow_picks_the_top_of_the_challengers_ranks_and_saves_a_paper_list(acct, mkt):
    import pandas as pd

    from jineeei.research import integrated_shadow, paper

    latest = pd.DataFrame({"symbol": SYMS[:6], "r_int_a": [0.1, 0.9, 0.5, 0.8, 0.2, 0.7], "r_int_b": [0.2, 0.8, 0.4, 1.0, 0.1, 0.6], "r_other": [1, 0, 0, 0, 0, 0]})
    top = integrated_shadow.top_symbols(latest, ["int_a", "int_b"], 3)
    assert top == [SYMS[3], SYMS[1], SYMS[5]]  # r_other is not a voter
    assert integrated_shadow.top_symbols(latest.head(0), ["int_a"]) == [] and integrated_shadow.top_symbols(latest, ["nope"]) == []
    as_of = paper.last_session(mkt, "IN")
    r = integrated_shadow.save(mkt, "IN", as_of, top, now=dt.datetime.combine(as_of, dt.time(12, 0), tzinfo=dt.UTC))
    assert r.get("created") is True or r.get("added")
    n = mkt.execute("SELECT count(*) FROM paper_picks WHERE list_key LIKE 'lane-integrated-%%' AND kind = 'algo' AND rules @> ARRAY['integrated']").fetchone()[0]
    assert n == len(top) or n > 0
    assert lanes.rule_lane("integrated") == "model:integrated"
    assert integrated_shadow.save(mkt, "IN", as_of, [])["created"] is False


def test_a_muted_account_gets_no_lane_review_message(acct, mkt, monkeypatch):
    from jineeei.research import trades

    sent = []
    monkeypatch.setattr("jineeei.notify.send", lambda t, *a, **k: sent.append(t))
    trades.update_account(mkt, "IN", {"mute": True})
    out = trade_run.run(mkt, "IN", notify=True, now=dt.datetime(2026, 10, 16, 14, 0, tzinfo=dt.UTC))
    assert not [t for t in sent if t.startswith("🔎 Lane review")] and out["lane_review"]["proposals"] >= 1  # the proposal exists on the page, only the message is held back
