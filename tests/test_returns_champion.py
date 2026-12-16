# ruff: noqa: F811
"""The 2-week return model as a champion: its own console switch (`returns`) and weekly gate (the pool's return verdict), the nightly shadow next to the
meta model's, precedence of the orders, the live head-to-head and the revert proposal on the basket's ret10 after costs, and the CLI switch."""

from __future__ import annotations

import datetime as dt
import json

import pytest
from test_observe import CFG, cfg_with, put_pool, put_run, sessions_of  # noqa: F401
from test_observe_champion import TODAY, listed, nights, put_night, rows_of, symbols  # noqa: F401
from test_trades import mkt  # noqa: F401

from jineeei.research import observe, pool_eval, returns, verdicts  # noqa: F401
from jineeei.research import observe_champion as oc

D = dt.date
RET = {"returns": {"approved": True, "approved_on": None}}


def put_walk(conn, at: dt.datetime, status: str, reused=False, market="IN"):
    conn.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, top, walk, created_at) VALUES (%s,%s,%s::jsonb,'{}','[]','[]',%s::jsonb,%s)",
                 (market, at.date(), json.dumps({"history_reused": reused}), json.dumps({"ok": True, "returns": {"status": status}}), at))  # fmt: skip
    conn.commit()


def weeks(conn, statuses, today=TODAY, market="IN"):
    for k, st in enumerate(reversed(statuses)):
        put_walk(conn, dt.datetime.combine(today - dt.timedelta(weeks=k), dt.time(21, 0), tzinfo=dt.UTC), st, market=market)


def weeks_on_run(conn, statuses, market="IN"):
    """The weekly verdicts for a database that already holds a model run (the `listed` fixture): the older weeks are extra runs, and the current
    week's verdict is written onto the listed run itself, which becomes the latest run (so the page still reads its picks)."""
    today = dt.date.today()
    for k, st in enumerate(reversed(statuses)):
        if k == 0:
            continue
        put_walk(conn, dt.datetime.combine(today - dt.timedelta(weeks=k), dt.time(21, 0), tzinfo=dt.UTC), st, market=market)
    conn.execute("UPDATE pool_runs SET walk = %s::jsonb, params = '{\"history_reused\": false}'::jsonb, created_at = now() WHERE id = (SELECT id FROM pool_runs WHERE market = %s AND picks <> '[]'::jsonb ORDER BY created_at DESC LIMIT 1)",
                 (json.dumps({"ok": True, "returns": {"status": statuses[-1]}}), market))  # fmt: skip
    conn.commit()


def cfg_ret(approved=True, **sections):
    c = cfg_with(**sections)
    c["returns"] = {"approved": approved, "approved_on": None}
    return c


# ----------------------------------------------------------------------------- the gate
def test_the_return_gate_needs_its_own_approval_and_three_consecutive_weekly_passes(mkt):
    weeks(mkt, ["passed"] * 4)
    off = oc.gate(mkt, "IN", cfg_ret(False), TODAY, kind="returns")
    assert off["open"] is False and off["kind"] == "returns" and "jineeei observe --approve returns" in off["why"]
    on = oc.gate(mkt, "IN", cfg_ret(True), TODAY, kind="returns")
    assert on["open"] is True and len(on["weeks"]) == 3 and "return model" in on["why"]
    assert oc.gate(mkt, "IN", cfg_with(meta={"approved": True}), TODAY, kind="returns")["open"] is False  # approving the meta model does not approve this one
    assert oc.gate(mkt, "IN", cfg_ret(True, meta={"approved": True}), TODAY, kind="meta")["open"] is False  # and the meta gate reads the observation analysis, not this


def test_a_failed_week_or_a_week_that_only_reused_the_old_history_does_not_count(mkt):
    weeks(mkt, ["passed", "failed", "passed"])
    assert oc.gate(mkt, "IN", cfg_ret(True), TODAY, kind="returns")["open"] is False
    put_walk(mkt, dt.datetime.combine(TODAY, dt.time(22, 0), tzinfo=dt.UTC), "passed", reused=True, market="US")  # a night that copied the stored history is not a new verdict
    weeks(mkt, ["passed", "passed"], market="US", today=TODAY - dt.timedelta(weeks=1))
    g = oc.gate(mkt, "US", cfg_ret(True), TODAY, kind="returns")
    assert g["open"] is False and "only 2" in g["why"]


def test_the_first_open_gate_decides_which_model_is_in_charge(mkt):
    weeks(mkt, ["passed"] * 3)
    assert oc.active_kind(mkt, "IN", cfg_ret(False), TODAY) is None
    assert oc.active_kind(mkt, "IN", cfg_ret(True), TODAY) == "returns"
    assert set(oc.gates(mkt, "IN", cfg_ret(True), TODAY)) == {"returns", "meta"}


def test_the_console_approval_overlays_the_return_switch(mkt):
    assert observe.effective_config(mkt)["returns"] == {"approved": False, "approved_on": None}
    observe.set_approval(mkt, "returns", True, today=D(2026, 11, 14))
    assert observe.effective_config(mkt)["returns"] == {"approved": True, "approved_on": "2026-11-14"}
    observe.set_approval(mkt, "returns", False)
    assert observe.effective_config(mkt)["returns"]["approved"] is False
    assert observe.effective_config(mkt)["meta"]["approved"] is False  # the other switches are untouched


# ----------------------------------------------------------------------------- the order
def stamp_exp(conn, scores: dict[str, float]):
    """The latest pool run's picks carry the return model's expected return (as pool_eval.attach_expected stores it)."""
    picks = conn.execute("SELECT id, picks FROM pool_runs WHERE market = 'IN' ORDER BY created_at DESC LIMIT 1").fetchone()
    new = [p | ({"exp": {"mean": v, "q10": v - 0.05, "q50": v, "q90": v + 0.05, "score": v}} if (v := scores.get(p["symbol"])) is not None else {}) for p in picks[1]]
    conn.execute("UPDATE pool_runs SET picks = %s::jsonb WHERE id = %s", (json.dumps(new), picks[0]))
    conn.commit()


def test_the_nightly_run_stores_the_return_order_next_to_the_meta_one(listed):
    conn, day = listed
    stamp_exp(conn, {"IN001": 0.01, "IN002": 0.04, "IN003": 0.02, "IN011": 0.9})
    r = oc.nightly(conn, "IN", CFG)
    assert r["stored"] and r["ret_scored"] == 3 and r["ret_live"] is False and r["ret_differs"] is True
    row = conn.execute("SELECT ret_has_model, ret_live, ret_scores, ret_order, old_order FROM observe_orders WHERE as_of = %s", (day,)).fetchone()
    assert row[0] is True and row[1] is False and set(row[2]) == {"IN001", "IN002", "IN003"}  # the pool candidates only, never IN011
    assert [e["symbol"] for e in row[3]] == ["IN002", "IN003", "IN001", "IN004", "IN005", "IN006"]  # candidates re-sorted in their own slots; the others stay
    assert [e["symbol"] for e in row[4]] == ["IN001", "IN002", "IN003", "IN004", "IN005", "IN006"]
    assert symbols(conn)[1]["order"] == "ensemble"  # stored scores alone change nothing


def test_with_no_return_scores_the_return_order_is_the_old_one(listed):
    conn, _ = listed
    r = oc.nightly(conn, "IN", CFG)
    assert r["ret_scored"] == 0 and r["ret_differs"] is False
    row = conn.execute("SELECT ret_has_model, ret_scores, old_order, ret_order FROM observe_orders").fetchone()
    assert row[0] is False and row[1] == {} and row[2] == row[3]


def test_the_return_order_is_in_force_only_with_the_approval_and_the_gate_and_beats_the_meta_order(listed, monkeypatch):
    conn, day = listed
    weeks_on_run(conn, ["passed"] * 3)
    put_night(conn, day, {"IN001": 0.9, "IN002": 0.5, "IN003": 0.1})  # the meta model prefers IN001
    conn.execute("UPDATE observe_orders SET ret_has_model = TRUE, ret_scores = %s::jsonb WHERE as_of = %s", (json.dumps({"IN001": 0.01, "IN002": 0.02, "IN003": 0.05}), day))
    conn.commit()
    monkeypatch.setattr(pool_eval, "diversify_config", lambda: {"enabled": False, "top5_per_sector": 2, "top10_per_sector": 3})
    old = symbols(conn)[0]
    assert old == ["IN001", "IN002", "IN003", "IN004", "IN005", "IN006"] and symbols(conn)[1]["order"] == "ensemble"
    monkeypatch.setattr(observe, "load_config", lambda path=None: cfg_with(meta={"approved": True}))
    assert symbols(conn)[1]["order"] == "ensemble"  # the meta switch alone needs its own weekly verdicts: none exist
    observe.set_approval(conn, "returns", True, today=D(2026, 1, 1))
    new, r = symbols(conn)
    assert r["order"] == "returns" and new == ["IN003", "IN002", "IN001", "IN004", "IN005", "IN006"] and sorted(new) == sorted(old)
    assert r["rows"][0]["order_score"] == 0.05
    assert symbols(conn, champion="meta")[0][:3] == ["IN001", "IN002", "IN003"] and symbols(conn, champion="returns")[0][:3] == ["IN003", "IN002", "IN001"]
    assert symbols(conn, champion=False)[0] == old  # the old ranking is always available
    observe.set_approval(conn, "returns", False)
    assert symbols(conn)[1]["order"] == "ensemble"  # revoked: the old ranking is back at once


def test_the_live_flags_tell_which_order_was_in_force_that_night(listed):
    conn, _ = listed
    weeks_on_run(conn, ["passed"] * 3)
    stamp_exp(conn, {"IN001": 0.01, "IN002": 0.04, "IN003": 0.02})
    observe.set_approval(conn, "returns", True, today=D(2026, 1, 1))
    r = oc.nightly(conn, "IN", observe.effective_config(conn))
    assert r["ret_live"] is True and r["live"] is False  # the meta shadow is not "live" while the return order has precedence
    assert conn.execute("SELECT ret_live, live FROM observe_orders").fetchone() == (True, False)


# ----------------------------------------------------------------------------- outcomes and the head-to-head
def test_the_stored_outcomes_carry_ret10_after_the_round_trip_cost(mkt):
    s = sessions_of(mkt)
    old, new = rows_of("IN005", "IN006"), rows_of("IN006", "IN007")
    put_night(mkt, s[-30], {"IN005": 0.1}, old=old, new=new)
    mkt.execute("UPDATE observe_orders SET ret_has_model = TRUE, ret_order = %s::jsonb, has_model = FALSE WHERE as_of = %s", (json.dumps(rows_of("IN007", "IN005")), s[-30]))
    mkt.commit()
    assert oc.update_outcomes(mkt, "IN", CFG, today=s[-1]) == {"open": 1, "complete": 1}  # a night with only the return model's scores is judged too
    out = mkt.execute("SELECT outcomes FROM observe_orders").fetchone()[0]
    assert set(out) == {"IN005", "IN006", "IN007"}  # the stocks of all three orders
    cost = returns.cost_of(returns.load_config(), "IN")
    for v in out.values():
        assert v["ret10"] == pytest.approx(max(-0.9, min(2.0, v["ret_d10"])) - cost)


def put_ret_pair(conn, day, n, new_ret, old_ret, live=True, k=5):
    old = [f"O{n}{i}" for i in range(k)]
    new = [f"N{n}{i}" for i in range(k)]
    out = {s: {"win": 0, "best_gain": 0.05, "worst_drop": -0.04, "ret_d10": old_ret + 0.0035, "ret10": old_ret} for s in old}
    out |= {s: {"win": 0, "best_gain": 0.05, "worst_drop": -0.04, "ret_d10": new_ret + 0.0035, "ret10": new_ret} for s in new}
    conn.execute("INSERT INTO observe_orders (market, as_of, has_model, live, ret_has_model, ret_live, old_order, ret_order, new_order, status, outcomes) "
                 "VALUES ('IN',%s,FALSE,FALSE,TRUE,%s,%s::jsonb,%s::jsonb,'[]','complete',%s::jsonb)", (day, live, json.dumps(rows_of(*old)), json.dumps(rows_of(*new)), json.dumps(out)))  # fmt: skip


def test_the_head_to_head_reads_the_basket_return_on_live_return_nights_only(mkt):
    days = nights(D(2026, 8, 3), 40)
    for d in days[:10]:
        put_ret_pair(mkt, d, d.toordinal(), 0.20, -0.20, live=False)  # shadow nights: not counted, however good
    for i, d in enumerate(days[10:40]):
        put_ret_pair(mkt, d, d.toordinal(), 0.03 + (0.01 if i % 2 else -0.01), 0.00)
    mkt.commit()
    cfg = cfg_ret(True)
    h = oc.head_to_head(mkt, "IN", cfg, kind="returns")
    assert h["kind"] == "returns" and h["metric"] == "ret10" and h["days"] == 30 and h["live_nights"] == 30
    assert h["new"]["ret10"] == pytest.approx(0.03) and h["old"]["ret10"] == pytest.approx(0.0) and h["new"]["ret10_median"] == pytest.approx(0.03, abs=0.011)
    assert h["diff"]["ret10"] == pytest.approx(0.03) and h["new_better_share"]["ret10"] > 0.99 and h["status"] == "ahead" and "mean basket return after costs" in h["why"]
    assert oc.head_to_head(mkt, "IN", cfg, kind="meta")["days"] == 0  # the meta model has its own nights


def test_the_revert_is_proposed_on_the_basket_return_never_applied(mkt, monkeypatch):
    for d in nights(D(2026, 8, 3), 25):
        put_ret_pair(mkt, d, d.toordinal(), new_ret=-0.02, old_ret=0.01)
    mkt.commit()
    cfg = cfg_ret(True)
    h = oc.head_to_head(mkt, "IN", cfg, kind="returns")
    assert h["status"] == "revert_proposed" and "jineeei observe --revoke returns" in h["why"] and "Not applied" in h["why"]
    sent = []
    monkeypatch.setattr("jineeei.notify.send", lambda text: sent.append(text) or True)
    assert oc.alert_if_needed(mkt, "IN", cfg, h) is True and "return model" in sent[0]
    assert oc.alert_if_needed(mkt, "IN", cfg, h) is False  # at most once a week
    assert cfg["returns"]["approved"] is True and oc.gate(mkt, "IN", cfg, TODAY, kind="returns")["approved"] is True  # nothing was switched off


def test_a_small_difference_is_level_and_the_margin_is_a_setting(mkt):
    for d in nights(D(2026, 8, 3), 25):
        put_ret_pair(mkt, d, d.toordinal(), new_ret=-0.003, old_ret=0.0)
    mkt.commit()
    assert oc.head_to_head(mkt, "IN", cfg_ret(True), kind="returns")["status"] == "level"
    tight = cfg_ret(True, champion={"revert_margin_ret": 0.002})
    assert oc.head_to_head(mkt, "IN", tight, kind="returns")["status"] == "revert_proposed"


def test_the_report_leads_with_the_return_model_when_the_meta_objective_is_returns(mkt):
    r = oc.report(mkt, "IN", cfg_ret(True, meta={"objective": "returns"}), TODAY)
    assert r["primary"] == "returns" and r["gate"]["kind"] == "returns" and r["head2head"]["kind"] == "returns" and set(r["head2head_by_kind"]) == {"returns", "meta"}
    old = oc.report(mkt, "IN", CFG, TODAY)
    assert old["primary"] == "meta" and old["gate"]["kind"] == "meta"  # the win objective keeps the old report
    assert oc.revert_metric(CFG, "meta") == "win" and oc.revert_metric(cfg_ret(True, meta={"objective": "returns"}), "meta") == "ret10"
    assert oc.revert_metric(cfg_ret(True, champion={"revert_metric": "win"}), "returns") == "win"


def test_the_cli_knows_the_returns_switch(mkt, capsys):
    from jineeei import cli

    assert "returns" in cli._OBSERVE_WHAT
    lines = cli._observe_status(mkt, ["IN"], observe.effective_config(mkt))
    text = "\n".join(lines)
    assert "returns: off" in text and "meta: off" in text and "head-to-head" in text and "old ranking in force" in text
    p = cli.build_parser() if hasattr(cli, "build_parser") else None
    if p is not None:
        assert p.parse_args(["observe", "--approve", "returns"]).approve == "returns"
