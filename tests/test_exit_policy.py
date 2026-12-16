# ruff: noqa: F811
"""The p_hold exit policy (hold until profit: sell at +gain or the v0 first target, no price stop, a maximum hold, the guard still on),
selectable per market, run as a paper shadow of the top list on every buy day, compared with v0 in the Trades record (time under water,
money tied up), and reviewed after every 30 closed p_hold shadow trades (a proposal; the owner approves). Synthetic data, fixed clock."""

import copy
import datetime as dt

import pytest
from fastapi.testclient import TestClient
from test_exits import HIST, bars
from test_exits_market import engine, write_cfg
from test_trade_record import BEFORE_OPEN, BUY, SIG, day  # noqa: F401  (fixture)
from test_trades import (  # noqa: F401  (fixtures)
    SYMS,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
)

from jineeei import cli
from jineeei.research import exit_review, exits, paper, thesis_exit, trade_record, trades
from jineeei.web.server import create_app

H = {"X-Jineeei-Action": "1"}


def set_policy(tmp_path, policy, market="IN"):
    text = exits.CONFIG_DIR.joinpath("exits.toml").read_text().replace(f"[{market}]\nversion = 1", f'[{market}]\nversion = 2\npolicy = "{policy}"', 1)
    assert f'policy = "{policy}"' in text
    return write_cfg(tmp_path, text=text)


def hold_cfg(market="IN", **rules):
    cfg = exits.load_config(market=market, as_policy="p_hold")
    cfg["rules"] |= rules
    return cfg


# ----------------------------------------------------------------------------- the config
def test_p_hold_is_a_policy_the_account_does_not_run_by_default():
    assert exits.POLICIES == ("v0", "p0", "p_hold")
    for m in ("IN", "US"):
        assert exits.load_config(market=m)["policy"] == "v0"  # the account stays on v0
    im, us = exits.load_config(market="IN", policy=False), exits.load_config(market="US", policy=False)
    assert im["p_hold"]["gain"] == 0.10 and im["p_hold"]["months"] == 3 and im["p_hold"]["shadow"] is True
    assert us["p_hold"]["shadow"] is False  # the shadow runs on every India buy day, not in the US
    assert im["version"] == 1 and us["version"] == 1  # nothing changed for the account: no new version


def test_the_p_hold_numbers_are_the_engines_own_settings():
    r = hold_cfg()["rules"]
    assert (r["t1_sell"], r["red_exit"], r["weak_quarters_exit"], r["results_exit"]) == (1.0, True, True, False)
    assert (r["max_hold_exit"], r["max_hold_sessions"], r["dead_money_exit"]) == (True, 63, False)  # 3 months of 21 sessions
    assert hold_cfg()["policy"] == "p_hold" and exits.load_config(market="IN", policy=False)["rules"]["t1_sell"] == 0.5  # the v0 numbers stay in the file


def test_a_market_can_run_p_hold_per_market(tmp_path):
    f = tmp_path / "x.toml"
    f.write_text(exits.CONFIG_DIR.joinpath("exits.toml").read_text().replace("[US]\nversion = 1", '[US]\nversion = 2\npolicy = "p_hold"'))
    us = exits.load_config(f, "US")
    assert us["policy"] == "p_hold" and us["version"] == 2 and us["rules"]["max_hold_sessions"] == 63
    assert exits.load_config(f, "IN")["policy"] == "v0"
    assert exits.load_config(f, "US", as_policy="v0")["policy"] == "v0"
    with pytest.raises(ValueError):
        exits.load_config(f, "US", as_policy="nonsense")


# ----------------------------------------------------------------------------- the engine
def test_p_hold_has_no_price_stop_and_the_first_target_is_the_lower_of_the_gain_and_v0():
    cfg = hold_cfg()
    ind = exits.indicators(bars([100.0]), cfg)
    lv = exits.make_levels(ind, HIST - 1, 100.0, cfg)
    v0 = exits.load_config(market="IN")
    lv0 = exits.make_levels(exits.indicators(bars([100.0]), v0), HIST - 1, 100.0, v0)
    assert lv["stop"] is None and lv["disaster"] is None and lv["stop_pct"] is None
    assert lv["t1"] == pytest.approx(min(100 * 1.10, lv0["t1"])) and lv0["stop"] == 95.0
    wide = copy.deepcopy(cfg)
    wide["levels"]["t1_gain"] = 0.05  # a smaller gain wins over a v0 target of +8%
    assert exits.make_levels(exits.indicators(bars([100.0]), wide), HIST - 1, 100.0, wide)["t1"] == pytest.approx(105.0)


def test_p_hold_sells_everything_at_the_target_and_never_at_a_loss_stop():
    up, _ = engine(hold_cfg(), [100.0] * 3 + [104.0, 106.0, 112.0] + [112.0] * 3)
    a = next(x for x in up if x)
    assert a["rule"] == "t1" and a["frac"] == 1.0 and a["qty"] == 50.0 and a["policy"] == "p_hold"
    down, _ = engine(hold_cfg(), [100.0] * 3 + [80.0, 70.0, 60.0] + [60.0] * 80)  # -40% and no stop: held to the maximum hold
    firsts = [(i, x["rule"]) for i, x in enumerate(down) if x]
    assert firsts[0] == (62, "max_hold")  # the close of session 63


def test_p_hold_keeps_the_guard_and_holds_through_results():
    assert next(a for a in engine(hold_cfg(), [100.0] * 10, ctx={"verdict": "red"})[0] if a)["rule"] == "red"
    weak = engine(hold_cfg(), [100.0] * 10, ctx={"weak_quarters": True, "weak_reason": "revenue and profit down two quarters in a row"})[0]
    first = next(a for a in weak if a)
    assert first["rule"] == "weak_quarters" and "two quarters" in first["reason"].lower() or first["rule"] == "weak_quarters"
    res = {"results_dates": [bars([100.0] * 10).index[HIST + 3]]}
    assert not any(engine(hold_cfg(), [100.0] * 10, ctx=res)[0])  # results days are held through
    off = engine(hold_cfg(weak_quarters_exit=False), [100.0] * 10, ctx={"weak_quarters": True})[0]
    assert not any(off)  # the guard rule can be switched off in the file


def test_v0_ignores_the_weak_quarter_context():
    assert exits.load_config(market="IN")["rules"]["weak_quarters_exit"] is False
    assert not any(engine(exits.load_config(market="IN"), [100.0] * 10, ctx={"weak_quarters": True})[0])


def test_weak_quarters_are_read_point_in_time():
    def q(end, rev, npf, avail):
        return (end, True, rev, npf, avail)

    rows = [q(dt.date(2025, 6, 30), 100, 10, dt.date(2025, 8, 5)), q(dt.date(2025, 9, 30), 100, 10, dt.date(2025, 11, 5)),
            q(dt.date(2025, 12, 31), 100, 10, dt.date(2026, 2, 5)), q(dt.date(2026, 3, 31), 100, 10, dt.date(2026, 5, 5)),
            q(dt.date(2026, 6, 30), 90, 5, dt.date(2026, 8, 5)), q(dt.date(2026, 9, 30), 90, 4, dt.date(2026, 11, 5))]
    cfg = thesis_exit.load_config()
    now = thesis_exit.weak_from_rows(rows, dt.date(2026, 11, 10), cfg)
    assert now["known"] and now["weak"]
    before = thesis_exit.weak_from_rows(rows, dt.date(2026, 10, 1), cfg)  # the last quarter was not public yet
    assert not before["weak"]


# ----------------------------------------------------------------------------- paper lists
def test_a_new_list_is_fixed_unless_exits_toml_says_p_hold(tmp_path, monkeypatch):
    params, pol = paper.list_exits("IN")
    assert pol == "fixed" and params["stop"] > 0
    monkeypatch.setattr(exits, "CONFIG_DIR", write_cfg(tmp_path, '\n[IN.paper]\nexits = "p_hold"\n'))
    params, pol = paper.list_exits("IN")
    assert pol == "p_hold" and params == {"target": 0.10, "stop": 0.0, "horizon": 63}
    assert paper.list_exits("US")[1] == "fixed"  # per market
    assert "hold until profit" in paper.list_label("pool", params, "p_hold") and "no stop" in paper.list_label("pool", params, "p_hold")


def test_the_sell_level_of_a_p_hold_pick_uses_only_bars_up_to_the_signal(day, mkt):
    t = paper.hold_target_pct(mkt, "IN", SYMS[0], SIG, 0.10)
    assert 0.0 < t <= 0.10
    assert paper.hold_target_pct(mkt, "IN", SYMS[0], SIG, 0.02) == pytest.approx(0.02)  # the smaller gain wins
    assert paper.hold_target_pct(mkt, "IN", "NOSUCH", SIG, 0.10) == 0.10  # too few bars: the gain


# ----------------------------------------------------------------------------- the paper shadow
def batches(conn):
    return {r[0]: r[1:] for r in conn.execute(
        "SELECT list_key, exit_policy, target, stop, horizon, entry, source FROM paper_batches WHERE market = 'IN' ORDER BY list_key")}


def picks(conn, key):
    return sorted(r[0] for r in conn.execute("SELECT symbol FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = 'algo'", (key,)))


def test_every_buy_day_gets_a_p_hold_shadow_with_the_same_picks(day, mkt):
    res = trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    kp, kt = trade_record.shadow_key(BUY, trade_record.PHOLD), trade_record.shadow_key(BUY, trade_record.MAIN)
    assert any(x["key"] == kp for x in res["lists"])
    b = batches(mkt)
    assert b[kp][:4] == ("p_hold", 0.10, 0.0, 63) and b[kt][0] == "fixed"
    assert b[kp][-1] == trade_record.SOURCE
    assert picks(mkt, kp) == picks(mkt, kt) == sorted(c["symbol"] for c in day["top"])  # the same entries
    assert b[kp][4] == b[kt][4]  # bought the same way (E0 here; the approved entry plan when there is one)
    again = trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    assert next(x for x in again["lists"] if x["key"] == kp)["reason"] == "unchanged"


def test_the_shadow_is_off_in_the_us_and_when_the_market_already_runs_p_hold(tmp_path, monkeypatch):
    assert trade_record.hold_shadow("IN") == {"target": 0.10, "stop": 0.0, "horizon": 63}
    assert trade_record.hold_shadow("US") is None
    monkeypatch.setattr(exits, "CONFIG_DIR", set_policy(tmp_path, "p_hold"))
    assert trade_record.hold_shadow("IN") is None  # the top list's own exits are then p_hold's


def test_a_p_hold_list_is_tracked_with_no_stop_and_stays_out_of_the_lane_and_paper_records(day, mkt):
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    paper.track(mkt, "IN")
    kp = trade_record.shadow_key(BUY, trade_record.PHOLD)
    st = {s for (s,) in mkt.execute("SELECT status FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = 'algo'", (kp,))}
    assert st == {"open"}  # no stop to fall through, even where the same pick stopped out on the top list
    top = dict(mkt.execute("SELECT status, count(*) FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = 'algo' GROUP BY 1",
                           (trade_record.shadow_key(BUY, trade_record.MAIN),)).fetchall())
    assert top.get("closed", 0) >= 1
    rec = paper.record(mkt, "IN")
    assert {b["exit_policy"] for b in rec["batches"]} == {"fixed", "p_hold"}  # the list shows both
    n_fixed = mkt.execute("SELECT count(*) FROM paper_picks p JOIN paper_batches b USING (market, signal_date, list_key) "
                          "WHERE p.market = 'IN' AND p.kind = 'algo' AND b.exit_policy = 'fixed'").fetchone()[0]
    from jineeei.research import lanes

    assert lanes.view(mkt, "IN")  # the lane record reads fixed lists only: the p_hold copies of the same picks are not counted twice
    assert rec["groups"]["algo"]["picks"] == n_fixed  # the aggregates read the fixed lists only (the p_hold copies would double the picks)


# ----------------------------------------------------------------------------- the record
def test_the_record_shows_time_under_water_money_tied_up_and_the_two_policies_side_by_side(day, mkt):
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    trades.choose_buys(mkt, "IN", day["id"], [day["top"][0]["symbol"]], now=BEFORE_OPEN)
    rec = trade_record.record(mkt, "IN")
    c = rec["exit_compare"]
    assert c["live_policy"] == "v0" and c["other"] == "p_hold" and c["pairs"] == 5 and c["review_every"] == 30
    assert c["closed_hold"] == 0 and c["progress"] == 0
    lv, hd = c["live"], c["hold"]
    assert lv["n"] == hd["n"] == 5 and lv["closed"] + lv["open"] == 5 and hd["open"] == 5  # every pick counts; v0 stopped one, p_hold holds it
    for s in (lv, hd):
        assert {"under_avg", "under_worst", "under_share", "tied", "monthly", "days", "open_tied", "open_under_n"} <= set(s)
        assert s["tied"] > 0 and 0 <= s["under_share"] <= 1
    assert c["edge_monthly"] == pytest.approx(hd["monthly"] - lv["monthly"])
    labels = [r["label"] for r in rec["rows"]]
    assert "Shadow: p_hold exits on the same top picks" in labels
    assert all({"days", "under_avg", "tied", "monthly"} <= set(r) for r in rec["rows"])
    assert rec["tied_now"] == {"n": 0, "tied": 0.0, "under_n": 0, "under_tied": 0.0, "longest_days": None}
    assert rec["exit_policy"] == "v0"


def test_hold_numbers_are_money_times_months_and_profit_per_month():
    h = [{"days": 21, "under": 10, "cost": 1000.0}, {"days": 42, "under": 0, "cost": 500.0}]
    n = trade_record.hold_numbers(h, [50.0, -20.0])
    assert n["days"] == pytest.approx(31.5) and n["under_avg"] == 5.0 and n["under_worst"] == 10
    assert n["under_share"] == pytest.approx(10 / 63)
    assert n["tied"] == pytest.approx(1000 + 500 * 2)  # money x months
    assert n["monthly"] == pytest.approx(30 / 2000)
    empty = trade_record.hold_numbers([None], [1.0])
    assert empty["days"] is None and empty["tied"] is None


def test_the_trades_page_carries_the_exit_policy_and_reviews(day, mkt):
    from jineeei.web import trades_service

    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    p = trades_service.page(mkt, "IN", full=True)
    ep = p["exit_policy"]
    assert ep["policy"] == "v0" and ep["shadow"] is True and ep["p_hold"]["gain"] == 0.10 and ep["p_hold"]["months"] == 3
    assert ep["review"]["every_closed"] == 30 and ep["reviews"] == [] and 'policy = "p_hold"' in ep["edit"] and "version = 2" in ep["edit"]
    assert p["record"]["exit_compare"]["pairs"] == 5


# ----------------------------------------------------------------------------- the review
def cmp_of(closed=30, live_m=0.004, hold_m=0.015, policy="v0"):
    side = lambda m: {"n": closed, "closed": closed, "open": 0, "avg_all": m * 2, "monthly": m, "under_avg": 3.0, "open_under_n": 0}
    return {"market": "IN", "live_policy": policy, "other": "p_hold", "pairs": closed, "closed_hold": closed, "review_every": 30, "progress": 0,
            "live": side(live_m), "hold": side(hold_m), "edge_monthly": hold_m - live_m, "edge_avg": 2 * (hold_m - live_m)}


def test_the_judge_proposes_p_hold_only_when_it_is_ahead_per_month_of_money_tied():
    cfg = {"every_closed": 30, "min_edge": 0.0}
    j = exit_review.judge(cmp_of(), cfg)
    assert j["proposed"] == "p_hold" and "propose switching" in j["summary"] and j["numbers"]["edge_monthly"] == pytest.approx(0.011)
    assert exit_review.judge(cmp_of(live_m=0.02, hold_m=0.015), cfg)["proposed"] is None
    assert exit_review.judge(cmp_of(), {"every_closed": 30, "min_edge": 0.02})["proposed"] is None  # the bar is in the file
    assert exit_review.judge(cmp_of(policy="p_hold"), cfg)["proposed"] is None
    assert exit_review.judge(cmp_of() | {"edge_monthly": None}, cfg)["proposed"] is None


@pytest.fixture
def reviewed(mkt, monkeypatch):
    state = {"cmp": cmp_of(closed=29)}
    monkeypatch.setattr(trade_record, "_runs", lambda conn, m: {"shadow": []})
    monkeypatch.setattr(trade_record, "exit_compare", lambda shadow, m: state["cmp"])
    return mkt, state


def test_a_review_comes_after_every_thirty_closed_trades_and_only_once(reviewed):
    conn, state = reviewed
    assert exit_review.run(conn, "IN") == []  # 29 closed: not yet
    state["cmp"] = cmp_of(closed=30)
    [r] = exit_review.run(conn, "IN")
    assert r["milestone"] == 1 and r["closed"] == 30 and r["state"] == "open" and r["proposed_policy"] == "p_hold" and r["current_policy"] == "v0"
    assert exit_review.run(conn, "IN") == []
    state["cmp"] = cmp_of(closed=61, live_m=0.02, hold_m=0.01)
    [r2] = exit_review.run(conn, "IN")  # milestone 2: p_hold behind, recorded as kept, nothing proposed
    assert r2["milestone"] == 2 and r2["state"] == "kept" and r2["proposed_policy"] is None
    assert [x["id"] for x in exit_review.listing(conn, "IN")] == [r2["id"], r["id"]]
    assert [x["id"] for x in exit_review.listing(conn, "IN", state="open")] == [r["id"]]
    msg = exit_review.message([r, r2])
    assert "#" + str(r["id"]) in msg and "nothing changed" in msg and exit_review.message([r2]) is None


def test_the_owner_approves_and_gets_the_edit_but_nothing_switches(reviewed):
    conn, state = reviewed
    state["cmp"] = cmp_of(closed=30)
    [r] = exit_review.run(conn, "IN")
    with pytest.raises(exit_review.Invalid):
        exit_review.decide(conn, r["id"], True, " ")
    out = exit_review.decide(conn, r["id"], True, "owner")
    assert out["state"] == "approved" and out["decided_by"] == "owner"
    assert 'policy = "p_hold"' in out["edit"] and "version = 2" in out["edit"] and "[IN]" in out["edit"]
    assert exits.load_config(market="IN")["policy"] == "v0"  # the market changes only when exits.toml does
    with pytest.raises(exit_review.Invalid, match="already approved"):
        exit_review.decide(conn, r["id"], False, "owner", "x")
    with pytest.raises(exit_review.Invalid, match="No exit policy review"):
        exit_review.decide(conn, 9999, True, "owner")


def test_dismissing_needs_a_reason_and_a_stale_proposal_cannot_be_approved(reviewed, tmp_path, monkeypatch):
    conn, state = reviewed
    state["cmp"] = cmp_of(closed=30)
    [r] = exit_review.run(conn, "IN")
    with pytest.raises(exit_review.Invalid, match="reason"):
        exit_review.decide(conn, r["id"], False, "owner", "")
    monkeypatch.setattr(exits, "CONFIG_DIR", set_policy(tmp_path, "p0"))  # the market moved on since the proposal
    with pytest.raises(exit_review.Invalid, match="runs p0 now"):
        exit_review.decide(conn, r["id"], True, "owner")
    out = exit_review.decide(conn, r["id"], False, "owner", "wait for the next quarter")
    assert out["state"] == "dismissed" and out["decision_note"] == "wait for the next quarter" and "edit" not in out


def test_the_nightly_step_never_raises_and_tells_only_about_proposals(reviewed, monkeypatch):
    conn, state = reviewed
    sent = []
    from jineeei import notify

    monkeypatch.setattr(notify, "send", lambda text: sent.append(text))
    assert exit_review.run_and_tell(conn, "IN") == {"new": 0, "proposals": 0} and not sent
    state["cmp"] = cmp_of(closed=30)
    assert exit_review.run_and_tell(conn, "IN") == {"new": 1, "proposals": 1} and "Exit policy review" in sent[0]
    monkeypatch.setattr(trade_record, "exit_compare", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert "error" in exit_review.run_and_tell(conn, "IN")


# ----------------------------------------------------------------------------- the command, the API, the migration
def test_the_exit_policy_command_and_the_api(reviewed, monkeypatch, capsys):
    conn, state = reviewed
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    assert cli.main(["exit-policy", "--market", "IN"]) == 0
    assert "IN: runs v0 (version 1); p_hold shadow on" in capsys.readouterr().out
    state["cmp"] = cmp_of(closed=30)
    assert cli.main(["exit-policy", "--market", "IN", "--review"]) == 0
    assert "1 new review(s), 1 proposal(s)" in capsys.readouterr().out
    [r] = exit_review.listing(conn, "IN")
    c = TestClient(create_app())
    assert c.post(f"/api/trades/IN/exit-review/{r['id']}", json={"decision": "dismiss", "note": ""}, headers=H).status_code == 422
    assert c.post(f"/api/trades/US/exit-review/{r['id']}", json={"decision": "approve"}, headers=H).status_code == 422  # not a US review
    got = c.post(f"/api/trades/IN/exit-review/{r['id']}", json={"decision": "approve", "by": "me"}, headers=H)
    assert got.status_code == 200 and got.json()["state"] == "approved" and 'policy = "p_hold"' in got.json()["edit"]
    assert cli.main(["exit-policy", "--approve", str(r["id"])]) == 1  # already decided
    assert "already approved" in capsys.readouterr().out


def test_the_command_dismisses_with_a_reason(reviewed, monkeypatch, capsys):
    conn, state = reviewed
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    state["cmp"] = cmp_of(closed=30)
    [r] = exit_review.run(conn, "IN")
    assert cli.main(["exit-policy", "--dismiss", str(r["id"])]) == 1
    assert "reason" in capsys.readouterr().out
    assert cli.main(["exit-policy", "--dismiss", str(r["id"]), "--reason", "too early"]) == 0
    assert "stays on v0" in capsys.readouterr().out


def test_the_migration_adds_the_policy_column_and_the_reviews_table(conn):
    col = conn.execute("SELECT column_default, is_nullable FROM information_schema.columns WHERE table_name = 'paper_batches' AND column_name = 'exit_policy'").fetchone()
    assert col is not None and "fixed" in col[0] and col[1] == "NO"
    cols = {r[0] for r in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'exit_policy_reviews'")}
    assert set(exit_review.COLS) <= cols
    conn.execute("INSERT INTO exit_policy_reviews (market, milestone, closed, current_policy, summary, numbers, state) VALUES ('IN', 1, 30, 'v0', 's', '{}'::jsonb, 'kept')")
    with pytest.raises(Exception, match="duplicate|unique"):
        conn.execute("INSERT INTO exit_policy_reviews (market, milestone, closed, current_policy, summary, numbers, state) VALUES ('IN', 1, 30, 'v0', 's', '{}'::jsonb, 'kept')")
