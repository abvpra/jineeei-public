# ruff: noqa: F811
"""Lane registry (focus plan 2026-11-02, section 1): the file loads and is complete, the starting statuses are the plan's,
only the owner's logged decision changes a status, Recommended rows and Trades candidates carry their lanes, paper picks store
theirs, the live record compares a lane with its random control, and the CLI and the page API show it all."""

import datetime as dt
import json

import psycopg
import pytest
from fastapi.testclient import TestClient
from test_trades import (  # noqa: F401  (fixtures)
    CLOSE,
    SYMS,
    UTC,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
    put_eval,
    put_run,
)

from jineeei import cli
from jineeei.research import lanes, paper, pool_eval, trades
from jineeei.web import services
from jineeei.web.server import create_app

D = dt.date
H = {"X-Jineeei-Action": "1"}
BEFORE_OPEN = dt.datetime(2026, 10, 18, 8, 0, tzinfo=UTC)
BUY, SIG = D(2026, 10, 19), D(2026, 10, 16)


def pool_add(conn, symbol, source, detail, added=CLOSE, rank=1):
    conn.execute("INSERT INTO recommended_pool (market, symbol, source, detail, added_on, rank, created_at) VALUES ('IN',%s,%s,%s,%s,%s,%s)",
                 (symbol, source, detail, added, rank, dt.datetime(2026, 10, 16, 13, 0, tzinfo=UTC)))  # fmt: skip
    conn.commit()


# ----------------------------------------------------------------------------- the file
def test_every_lane_the_code_has_is_in_the_file():
    reg = lanes.registry()
    assert [k for k, v in reg.items() if not v["registered"]] == []
    # every Movers rule that can pick, in both markets, plus the models, the catalyst lane and the wildcard
    assert {"IN:rule:momentum", "US:rule:momentum", "IN:lane:catalyst", "US:lane:new_listings", "IN:owner:own_picks",
            "IN:model:mover_in_10", "US:model:mover_us_5", "IN:model:integrated"} <= set(reg)  # fmt: skip
    assert "US:model:mover_in_10" not in reg  # a recipe belongs to its own market
    assert not any(k.endswith(("post_results_weak", "fingerprint")) for k in reg)  # the avoid list and the learned combo are no lanes


def test_starting_statuses_are_the_plans():
    reg = lanes.registry()
    want = {"IN:rule:momentum": "trusted", "IN:rule:post_event": "trusted", "US:lane:catalyst": "lead",
            "US:rule:post_drop_rebound": "lead", "IN:rule:reversal_dip": "failed", "IN:rule:rebound": "failed"}  # fmt: skip
    for k, st in want.items():
        assert reg[k]["status"] == st and reg[k]["approved_by_owner"], k
    others = {k: v["status"] for k, v in reg.items() if k not in want}
    assert set(others.values()) == {"experimental"}  # everything else, until its gate passes
    # the same rule is a different lane in the other market
    assert reg["US:rule:momentum"]["status"] == "experimental" and reg["IN:rule:oversold_uptrend"]["status"] == "experimental"
    ev = reg["IN:rule:momentum"]["evidence"]
    assert ev["check_avg_trade"] == pytest.approx(0.0116) and ev["trades"] == 445
    assert reg["IN:rule:post_event"]["evidence"]["trades"] == 183
    assert reg["US:lane:catalyst"]["evidence"]["luck_band"] == [0.0048, 0.0094]


def test_best_status_and_allowed():
    assert lanes.best_status(["failed", "experimental"]) == "experimental"
    assert lanes.best_status(["failed", "lead", "experimental"]) == "lead"
    assert lanes.best_status(["failed", "trusted"]) == "trusted"
    assert lanes.best_status([]) == "experimental"
    assert lanes.allowed_statuses({"lanes_allowed": ["trusted", "lead"]}) == ["trusted", "lead"]
    with pytest.raises(lanes.Invalid):
        lanes.allowed_statuses({"lanes_allowed": ["sure thing"]})


# ----------------------------------------------------------------------------- the owner's decision
def test_a_status_change_is_the_owners_and_is_logged(conn):
    with pytest.raises(lanes.Invalid, match="reason"):
        lanes.set_status(conn, "IN:rule:early_move", "lead", "  ")
    with pytest.raises(lanes.Invalid, match="No lane"):
        lanes.set_status(conn, "IN:rule:nothing", "lead", "x")
    with pytest.raises(lanes.Invalid, match="Did you mean"):
        lanes.set_status(conn, "rule:early_move", "lead", "x")
    with pytest.raises(lanes.Invalid, match="already"):
        lanes.set_status(conn, "IN:rule:momentum", "trusted", "x")
    with pytest.raises(lanes.Invalid, match="Status must be"):
        lanes.set_status(conn, "IN:rule:early_move", "sure", "x")
    assert lanes.registry(conn)["IN:rule:early_move"]["status"] == "experimental"  # nothing was changed by the refusals
    ln = lanes.set_status(conn, "IN:rule:early_move", "lead", "above the band on the check period", actor="owner", via="cli")
    assert ln["status"] == "lead" and ln["approved_by_owner"] and ln["changed"]["actor"] == "owner"
    assert lanes.registry(conn)["US:rule:early_move"]["status"] == "experimental"  # the other market is untouched
    lanes.set_status(conn, "IN:rule:early_move", "failed", "dropped", actor="owner")
    log = lanes.log_rows(conn, "IN:rule:early_move")
    assert [(r["old_status"], r["new_status"]) for r in log] == [("lead", "failed"), ("experimental", "lead")]
    assert log[1]["reason"] == "above the band on the check period" and log[1]["actor"] == "owner" and log[1]["at"] is not None
    with pytest.raises(psycopg.errors.RaiseException):  # the log cannot be rewritten
        conn.execute("UPDATE lane_log SET reason = 'edited'")
    conn.rollback()
    with pytest.raises(psycopg.errors.RaiseException):
        conn.execute("DELETE FROM lane_log")
    conn.rollback()


# ----------------------------------------------------------------------------- rows carry their lanes
def test_recommended_rows_carry_the_status_of_the_lanes_behind_them(acct, mkt):
    pool_add(mkt, SYMS[0], "algo", "momentum")  # trusted in India
    pool_add(mkt, SYMS[1], "movers", "reversal_dip")  # failed
    pool_add(mkt, SYMS[1], "event_rule", "breakout_volume")  # experimental
    rows = {r["symbol"]: r for r in pool_eval.recommended_top(mkt, "IN", timing=False)["rows"]}
    assert rows[SYMS[0]]["lanes"]["status"] == "trusted"
    assert set(rows[SYMS[0]]["lanes"]["ids"]) == {"IN:model:ensemble", "IN:rule:momentum"}
    assert rows[SYMS[1]]["lanes"]["status"] == "experimental"  # the best of failed and experimental
    assert {i["id"]: i["status"] for i in rows[SYMS[1]]["lanes"]["items"]}["IN:rule:reversal_dip"] == "failed"
    assert rows[SYMS[2]]["lanes"]["ids"] == ["IN:model:ensemble"] and rows[SYMS[2]]["lanes"]["status"] == "experimental"
    # the owner's decision shows at once, on the same rows
    lanes.set_status(mkt, "IN:model:ensemble", "lead", "test")
    again = {r["symbol"]: r for r in pool_eval.recommended_top(mkt, "IN", timing=False)["rows"]}
    assert again[SYMS[2]]["lanes"]["status"] == "lead" and again[SYMS[0]]["lanes"]["status"] == "trusted"


def test_a_pool_entry_that_is_too_old_or_was_removed_is_not_a_lane_of_the_row(acct, mkt):
    pool_add(mkt, SYMS[0], "algo", "momentum", added=D(2026, 9, 1))  # older than the 14 days a pick stays
    pool_add(mkt, SYMS[1], "algo", "momentum")
    mkt.execute("UPDATE recommended_pool SET removed_at = %s WHERE symbol = %s", (dt.datetime(2026, 10, 17, tzinfo=UTC), SYMS[1]))
    mkt.commit()
    now = {r["symbol"]: r["lanes"]["status"] for r in pool_eval.recommended_top(mkt, "IN", timing=False)["rows"]}
    assert now[SYMS[0]] == "experimental" and now[SYMS[1]] == "experimental"
    # a list frozen before the removal still saw the entry
    then = {r["symbol"]: r["lanes"]["status"] for r in pool_eval.recommended_top(
        mkt, "IN", timing=False, created_before=dt.datetime(2026, 10, 17, tzinfo=UTC))["rows"]}
    assert then[SYMS[1]] == "trusted"


def test_the_buy_day_freezes_the_lanes_with_the_candidates(acct, mkt):
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    pool_add(mkt, SYMS[0], "algo", "momentum")
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    first = next(c for c in day["candidates"] if c["symbol"] == SYMS[0])
    assert first["lanes"]["status"] == "trusted" and "IN:rule:momentum" in first["lanes"]["ids"]
    other = next(c for c in day["candidates"] if c["symbol"] == SYMS[1])
    assert other["lanes"]["status"] == "experimental"
    lanes.set_status(mkt, "IN:rule:momentum", "failed", "test")  # a later decision does not rewrite a frozen list
    again = trades.buy_day_view(mkt, "IN", day["id"], now=BEFORE_OPEN)
    assert next(c for c in again["candidates"] if c["symbol"] == SYMS[0])["lanes"]["status"] == "trusted"


def test_a_ranking_by_one_rule_has_that_rules_lane(acct, mkt):
    reg = lanes.registry(mkt, "IN")
    assert lanes.for_rule_source("IN", "post_event", reg)["status"] == "trusted"
    assert lanes.for_rule_source("IN", "rebound", reg)["status"] == "failed"
    sig = lanes.for_rule_source("IN", "ml_lgbm_shallow", reg)  # a stored signal is an unregistered model lane
    assert sig["status"] == "experimental" and sig["ids"] == ["IN:model:ml_lgbm_shallow"]


# ----------------------------------------------------------------------------- paper picks and the live record
SIGNAL = D(2026, 10, 9)


def save(conn, key, rules, symbols, signal=SIGNAL):
    picks = [{"symbol": s, "rules": rules, "ranks": {rules[0]: i + 1}, "close": 100.0, "reasons": {}} for i, s in enumerate(symbols)]
    elig = [f"IN{k:03d}" for k in range(40)]
    return paper.save_list(conn, "IN", signal, key, key, "test", dict(paper.PARAMS), picks, elig,
                           now=dt.datetime.combine(signal, dt.time(12), tzinfo=UTC))  # fmt: skip  (the signal day's evening)


def close_all(conn, rets: dict):
    """Marks every algo pick closed with the given return and every control pick with `ctrl`."""
    for kind, r in rets.items():
        conn.execute("UPDATE paper_picks SET status = 'closed', ret_net = %s, exit_reason = 'time' WHERE kind = %s", (r, kind))
    conn.commit()


def test_paper_picks_store_their_lanes_when_saved(acct, mkt):
    save(mkt, "weekly", ["momentum"], SYMS[:2])
    got = mkt.execute("SELECT reasons -> 'lanes' FROM paper_picks WHERE kind = 'algo' AND symbol = %s", (SYMS[0],)).fetchone()[0]
    assert got == ["IN:rule:momentum"]
    save(mkt, "wild", ["wildcard"], [SYMS[3]])
    save(mkt, "lane-mover_in_10-t10-s4-h10", ["mover_in_10"], [SYMS[4]])
    save(mkt, "lane-catalyst_in-t10-s8-h4", ["catalyst_in"], [SYMS[5]])
    lane_of = {s: r for s, r in mkt.execute("SELECT symbol, reasons -> 'lanes' FROM paper_picks WHERE kind = 'algo'")}
    assert lane_of[SYMS[3]] == ["IN:lane:new_listings"] and lane_of[SYMS[4]] == ["IN:model:mover_in_10"]
    assert lane_of[SYMS[5]] == ["IN:lane:catalyst"]
    # a Recommended-list pick takes the lanes of its pool entries and the model that ranked it
    pool_add(mkt, SYMS[6], "movers", "early_move", added=D(2026, 10, 9))
    pool_add(mkt, SYMS[6], "algo", "post_event", added=D(2026, 10, 16))  # after that signal day: not known then
    save(mkt, "rec", ["recommended"], [SYMS[6]])
    rec = mkt.execute("SELECT reasons -> 'lanes' FROM paper_picks WHERE kind = 'algo' AND symbol = %s", (SYMS[6],)).fetchone()[0]
    assert set(rec) == {"IN:model:ensemble", "IN:rule:early_move"}


def test_the_live_record_is_the_lane_against_its_control_on_the_same_lists(acct, mkt):
    save(mkt, "weekly", ["momentum"], SYMS[:3])
    save(mkt, "weekly2", ["momentum", "post_event"], SYMS[3:5], signal=D(2026, 10, 2))
    mkt.execute("UPDATE paper_picks SET status = 'closed', ret_net = 0.04, exit_reason = 'target' WHERE kind = 'algo' AND symbol = ANY(%s)", (SYMS[:3],))
    mkt.execute("UPDATE paper_picks SET status = 'closed', ret_net = -0.02, exit_reason = 'stop' WHERE kind = 'algo' AND symbol = ANY(%s)", (SYMS[3:5],))
    mkt.execute("UPDATE paper_picks SET status = 'closed', ret_net = 0.01, exit_reason = 'time' WHERE kind = 'control'")
    mkt.commit()
    rec = lanes.records(mkt, "IN")
    mom = rec["IN:rule:momentum"]
    assert mom["paper"]["n"] == 5 and mom["paper"]["avg"] == pytest.approx((3 * 0.04 - 2 * 0.02) / 5)
    assert mom["control"]["avg"] == pytest.approx(0.01) and mom["diff"] == pytest.approx(mom["paper"]["avg"] - 0.01)
    assert mom["closed"] == 5 and mom["progress"] == 5 and mom["reviews_done"] == 0
    pe = rec["IN:rule:post_event"]  # only the second list
    assert pe["paper"]["n"] == 2 and pe["paper"]["avg"] == pytest.approx(-0.02) and pe["closed"] == 2
    assert "IN:rule:early_move" not in rec or rec["IN:rule:early_move"]["closed"] == 0


def test_a_pick_in_two_lists_with_the_same_exits_counts_once(acct, mkt):
    save(mkt, "weekly", ["momentum"], [SYMS[0]])
    save(mkt, "tsh-copy", ["momentum"], [SYMS[0]])  # the same day, stock and exits in another list
    close_all(mkt, {"algo": 0.05, "control": 0.0})
    assert lanes.records(mkt, "IN")["IN:rule:momentum"]["paper"]["n"] == 1


def test_older_picks_without_stored_lanes_are_read_from_their_rule_names(acct, mkt):
    save(mkt, "weekly", ["post_event"], [SYMS[0]])
    mkt.execute("UPDATE paper_picks SET reasons = reasons - 'lanes'")  # a pick saved before the registry existed
    mkt.commit()
    close_all(mkt, {"algo": 0.03, "control": 0.0})
    assert lanes.records(mkt, "IN")["IN:rule:post_event"]["paper"]["n"] == 1


def test_real_trades_count_in_their_lane(acct, mkt):
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    pool_add(mkt, SYMS[0], "algo", "momentum")
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    buy_at = dt.datetime(2026, 10, 19, 4, 0, tzinfo=UTC)
    px = trades.last_close(mkt, "IN", SYMS[0], CLOSE)[1]
    trades.record_fill(mkt, "IN", symbol=SYMS[0], side="buy", qty=10, price=px, filled_at=buy_at, origin="system", buy_day_id=day["id"])
    trades.record_fill(mkt, "IN", symbol=SYMS[0], side="sell", qty=10, price=px * 1.10, filled_at=buy_at + dt.timedelta(days=3))
    rec = lanes.records(mkt, "IN")["IN:rule:momentum"]
    assert rec["trades"]["n"] == 1 and 0.05 < rec["trades"]["avg"] < 0.10  # +10% less costs
    assert rec["closed"] == 1  # no paper pick for it: the real trade is the observation
    # the owner's own stock is the owner's lane
    trades.record_fill(mkt, "IN", symbol=SYMS[7], side="buy", qty=10, price=100, filled_at=buy_at, origin="mine")
    trades.record_fill(mkt, "IN", symbol=SYMS[7], side="sell", qty=10, price=90, filled_at=buy_at + dt.timedelta(days=2))
    assert lanes.records(mkt, "IN")["IN:owner:own_picks"]["trades"]["n"] == 1


# ----------------------------------------------------------------------------- the command and the page
def test_the_command_prints_sets_and_logs(conn, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    assert cli.main(["lanes", "--market", "IN"]) == 0
    out = capsys.readouterr().out
    assert "IN:rule:momentum" in out and "trusted" in out and "US:rule:momentum" not in out
    assert cli.main(["lanes", "--set", "rule:early_move"]) == 1  # needs a market
    assert cli.main(["lanes", "--set", "IN:rule:early_move", "--status", "lead"]) == 1  # needs a reason
    assert "reason" in capsys.readouterr().out
    assert cli.main(["lanes", "--market", "IN", "--set", "rule:early_move", "--status", "lead", "--reason", "above the band", "--by", "owner"]) == 0
    assert "IN:rule:early_move: now lead" in capsys.readouterr().out
    assert cli.main(["lanes", "--log"]) == 0
    assert "owner: above the band" in capsys.readouterr().out
    assert cli.main(["lanes", "--market", "IN", "--set", "rule:nope", "--status", "lead", "--reason", "x"]) == 1


def test_the_page_gets_the_registry_and_a_change_needs_a_reason(acct, mkt, monkeypatch):
    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    api = TestClient(create_app())
    v = api.get("/api/lanes/IN").json()
    assert {ln["id"] for ln in v["lanes"]} >= {"IN:rule:momentum", "IN:lane:catalyst"} and all(ln["market"] == "IN" for ln in v["lanes"])
    assert v["allowed"] == ["trusted"] and v["statuses"] == ["trusted", "lead", "experimental", "failed"]
    mom = next(ln for ln in v["lanes"] if ln["id"] == "IN:rule:momentum")
    assert mom["status"] == "trusted" and mom["record"]["review_every"] == 30 and mom["evidence"]["trades"] == 445
    bad = api.post("/api/lanes/IN/status", json={"lane": "US:rule:momentum", "status": "lead", "reason": "x"}, headers=H)
    assert bad.status_code == 422  # a US lane on the India endpoint
    bad = api.post("/api/lanes/IN/status", json={"lane": "IN:rule:early_move", "status": "lead", "reason": " "}, headers=H)
    assert bad.status_code == 422
    ok = api.post("/api/lanes/IN/status", json={"lane": "IN:rule:early_move", "status": "lead", "reason": "checked", "by": "owner"}, headers=H)
    assert ok.status_code == 200
    got = next(ln for ln in ok.json()["lanes"] if ln["id"] == "IN:rule:early_move")
    assert got["status"] == "lead" and got["changed"]["actor"] == "owner (page)" and ok.json()["log"][0]["reason"] == "checked"
    json.dumps(ok.json())  # serialisable


def test_the_recommended_page_data_has_lane_chips_and_the_panel(acct, mkt):
    pool_add(mkt, SYMS[0], "algo", "momentum")
    page = services.pool_view(mkt, "IN")
    top = {t["symbol"]: t for t in page["top"]}
    assert page["lane_registry"]["market"] == "IN" and any(ln["id"] == "IN:rule:momentum" for ln in page["lane_registry"]["lanes"])
    chosen = {p["symbol"]: p for p in page["pool"]}
    assert chosen[SYMS[0]]["lanes"]["status"] == "trusted" if SYMS[0] in chosen else True
    assert all(t["lanes"]["status"] in lanes.STATUSES for t in top.values())
