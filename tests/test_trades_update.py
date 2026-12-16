# ruff: noqa: F811
"""Update: a position set to the broker's numbers (total quantity and average) is an audited adjustment, not a trade. It changes quantity and
average only; cash, the record, realised profit and the sizing rules never see it; Undo last fill restores the previous numbers; pending advice
is withdrawn; an Existing holding gets a My Book correction event and the Groww sync keeps hand numbers and asks (see test_groww)."""

import datetime as dt
import json

import pytest
from test_trades_api import H, api, post, trades_close, trades_conn  # noqa: F401

from jineeei.research import mybook, paper, trade_advice, trade_record, trades

AT = "2026-10-14T10:00:00+05:30"


def fill(api, sym, side="buy", qty=3, price=None, **kw):
    price = price or trades_close(api, sym)
    r = post(api, "/api/trades/IN/fills", {"symbol": sym, "side": side, "qty": qty, "price": price, "filled_at": AT, "confirm_over": True, "force": True, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def adjust(api, sym, qty, avg, **kw):
    return post(api, "/api/trades/IN/adjust", {"symbol": sym, "qty": qty, "avg": avg, **kw})


@pytest.fixture
def acct(api):
    assert post(api, "/api/trades/IN/account", {}).status_code == 200
    return api


def holding(api, sym, qty=10, avg=None):
    r = post(api, "/api/trades/IN/holdings", {"symbol": sym, "qty": qty, "avg_price": avg or trades_close(api, sym) * 0.8, "buy_date": "2024-03-01"})
    assert r.status_code == 200, r.text
    return r.json()


def q1(api, sql, *a):
    c = trades_conn(api)
    try:
        return c.execute(sql, a).fetchall()
    finally:
        c.close()


# ----------------------------------------------------------------------------- a Trades position
def test_update_changes_quantity_and_average_only(acct):
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    before = acct.get("/api/trades/IN").json()
    r = adjust(acct, "IN000", 5, px * 1.1, note="bought 2 more in the app")
    assert r.status_code == 200, r.text
    p = r.json()["patch"]
    card = p["trades"][0]
    assert card["qty"] == 5 and abs(card["entry"] - px * 1.1) < 1e-6 and card["adjusted"] is True and card["over_slot"] is False and card["slot_ratio"] is None
    assert p["done"]["kind"] == "adjust" and p["done"]["undo"]["path"].startswith("/adjust/") and p["header"]["slots"]["used"] == 1
    assert p["header"]["account"]["cash"] == before["account"]["cash"]  # cash is unchanged
    t = q1(acct, "SELECT qty_open, entry_avg::float, adjusted, status FROM trades WHERE symbol = 'IN000'")[0]
    assert float(t[0]) == 5 and abs(t[1] - px * 1.1) < 1e-6 and t[2] is True and t[3] == "open"
    f = q1(acct, "SELECT side, qty::float, price::float, fees::float, adjust FROM fills WHERE side = 'adjust'")[0]
    assert f[1] == 5 and abs(f[2] - px * 1.1) < 1e-6 and f[3] == 0
    assert (f[4]["old_qty"], f[4]["new_qty"], f[4]["note"], f[4]["by"]) == (3, 5, "bought 2 more in the app", "owner")
    assert q1(acct, "SELECT count(*) FROM trade_audit WHERE table_name = 'fills' AND new LIKE %s", "%adjust%")[0][0] == 1
    ledger = [e for e in acct.get("/api/trades/IN").json()["ledger"] if e.get("adjust")]  # the ledger shows it as an adjustment with no cash
    assert len(ledger) == 1 and ledger[0]["amount"] == 0 and "IN000 set to 5" in ledger[0]["note"]


def test_update_is_not_a_buy_or_a_sale_in_the_record_realised_profit_or_the_ladder_sizing(acct):
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    c = trades_conn(acct)
    a = trades.get_account(c, "IN")
    rec0 = [(r["cost"], r["pnl"], r["closed"]) for r in trade_record._real_trades(c, "IN", a)]
    c.close()
    assert adjust(acct, "IN000", 6, px * 1.3).status_code == 200
    c = trades_conn(acct)
    rec1 = [(r["cost"], r["pnl"], r["closed"]) for r in trade_record._real_trades(trades_conn(acct), "IN", a)]
    assert rec1 == rec0  # the record judges the real buy of 3, not the 6 the broker shows
    assert c.execute("SELECT realised_pnl::float FROM trades WHERE symbol = 'IN000'").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM cash_ledger WHERE deleted_at IS NULL AND kind <> 'deposit'").fetchone()[0] == 0
    c.close()
    # a sale after the update is a real sale: it realises against the broker's average
    s = fill(acct, "IN000", "sell", qty=2, price=px * 1.5)
    t = s["patch"]["trades"][0]
    assert t["qty"] == 4
    realised = q1(acct, "SELECT realised_pnl::float FROM trades WHERE symbol = 'IN000'")[0][0]
    fee = q1(acct, "SELECT fees::float FROM fills WHERE side = 'sell'")[0][0]
    assert abs(realised - (2 * (px * 1.5 - px * 1.3) - fee)) < 1e-4  # against the set average, after the sale's fees; not against the first buy


def test_update_leaves_the_account_return_alone_and_moves_value_as_a_flow(acct, monkeypatch):
    assert post(acct, "/api/trades/IN/cash", {"kind": "deposit", "amount": 30000, "on": "2026-10-01"}).status_code == 200
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    c = trades_conn(acct)
    paper.float_numeric(c)
    last = paper.last_session(c, "IN")
    c0 = trades.account_curve(c, "IN")
    tid = c.execute("SELECT id FROM trades WHERE symbol = 'IN000'").fetchone()[0]
    when = dt.datetime.combine(last, dt.time(10, 0), tzinfo=trades._tz("IN"))
    trades.adjust_trade(c, "IN", tid, qty=8, avg=px, now=when)
    c1 = trades.account_curve(c, "IN")
    a, b = c0["days"][-1], c1["days"][-1]
    assert b["value"] > a["value"] + 1  # five more shares are worth something
    assert b["cash"] == a["cash"] and b["put_in"] == a["put_in"]
    assert abs(c1["twr"] - c0["twr"]) < 1e-9  # ... but the time-weighted return does not count them as a gain
    assert b["invested"] > a["invested"]  # the shares are in-kind money in: value minus invested is not a profit
    c.close()


def test_undo_last_fill_restores_the_previous_numbers_and_the_ladder(acct):
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    lv0 = q1(acct, "SELECT levels FROM trades WHERE symbol = 'IN000'")[0][0]
    assert adjust(acct, "IN000", 5, px * 1.2).status_code == 200
    assert q1(acct, "SELECT levels FROM trades WHERE symbol = 'IN000'")[0][0] != lv0  # the ladder is on the new average
    r = post(acct, "/api/trades/IN/fills/undo").json()
    t = q1(acct, "SELECT qty_open, entry_avg::float, adjusted, levels FROM trades WHERE symbol = 'IN000'")[0]
    assert float(t[0]) == 3 and abs(t[1] - px) < 1e-6 and t[2] is False and t[3] == lv0
    assert r["patch"]["trades"][0]["qty"] == 3 and r["patch"]["trades"][0]["adjusted"] is False
    assert q1(acct, "SELECT undone_at IS NOT NULL FROM position_adjustments")[0][0] is True
    assert not [e for e in acct.get("/api/trades/IN").json()["ledger"] if e.get("adjust")]


def test_the_toast_undo_path_takes_the_update_back(acct):
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    r = adjust(acct, "IN000", 4, px * 0.9).json()
    u = r["patch"]["done"]["undo"]
    back = post(acct, f"/api/trades/IN{u['path']}").json()
    assert back["patch"]["trades"][0]["qty"] == 3 and back["patch"]["done"]["kind"] == "undo_adjust"
    assert post(acct, f"/api/trades/IN{u['path']}").status_code == 422  # already undone


def test_a_fill_after_an_update_applies_on_top_of_it_and_undoing_the_update_checks_the_later_sells(acct):
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    assert adjust(acct, "IN000", 5, px).status_code == 200
    fill(acct, "IN000", "sell", qty=4)
    assert float(q1(acct, "SELECT qty_open FROM trades WHERE symbol = 'IN000'")[0][0]) == 1
    # taking the update back would leave 4 sold of 3 bought
    r = post(acct, "/api/trades/IN/fills/undo")  # the newest fill is the sale: that goes first
    assert r.status_code == 200 and float(q1(acct, "SELECT qty_open FROM trades WHERE symbol = 'IN000'")[0][0]) == 5
    fid = q1(acct, "SELECT id FROM fills WHERE side = 'adjust'")[0][0]
    fill(acct, "IN000", "sell", qty=4)
    bad = post(acct, f"/api/trades/IN/fills/{fid}/delete", {"reason": "x"})
    assert bad.status_code == 422 and "later sells" in bad.text
    assert post(acct, f"/api/trades/IN/fills/{fid}/edit", {"qty": 9}).status_code == 422  # an update can't be edited


def test_validation(acct):
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    assert adjust(acct, "IN000", 0, px).status_code == 422 and adjust(acct, "IN000", 3, 0).status_code == 422  # both required, more than zero
    assert post(acct, "/api/trades/IN/adjust", {"symbol": "IN000", "qty": 5}).status_code == 422
    r = adjust(acct, "IN000", 3, px)
    assert r.status_code == 422 and "already the numbers" in r.text
    r = adjust(acct, "IN000", 2.5, px)
    assert r.status_code == 422 and "whole" in r.text
    assert adjust(acct, "IN011", 5, px).status_code == 404  # not held
    fill(acct, "IN000", "sell", qty=3)
    r = adjust(acct, "IN000", 5, px)  # closed: use a purchase
    assert r.status_code == 404  # no open position any more
    assert q1(acct, "SELECT count(*) FROM position_adjustments")[0][0] == 0


def test_pending_advice_of_the_stock_is_withdrawn_right_away(acct):
    px = trades_close(acct, "IN000")
    fill(acct, "IN000", qty=3, price=px)
    c = trades_conn(acct)
    c.execute("UPDATE trades SET levels = levels || %s::jsonb WHERE status = 'open'", (json.dumps({"stop": 10_000.0}),))
    c.commit()
    c.close()
    assert post(acct, "/api/trades/IN/advice/run").status_code == 200
    assert acct.get("/api/trades/IN").json()["header" if False else "advice"], "needs a pending stop advice to start with"
    r = adjust(acct, "IN000", 4, px).json()
    assert r["patch"]["advice"] == []
    why = q1(acct, "SELECT reason FROM exit_advice_actions WHERE state = 'expired'")
    assert why and "you updated IN000 to 4" in why[0][0]


# ----------------------------------------------------------------------------- an Existing holding
def test_update_of_a_holding_sets_numbers_audits_undoes_and_needs_a_target_when_both(acct):
    px = trades_close(acct, "IN020")
    h = holding(acct, "IN020", qty=10, avg=px * 0.8)
    r = adjust(acct, "IN020", 12, px * 0.85, note="Groww after the bonus")
    assert r.status_code == 200, r.text
    p = r.json()["patch"]
    assert p["holdings"][0]["qty"] == 12 and abs(p["holdings"][0]["entry"] - px * 0.85) < 1e-6 and p["holdings"][0]["adjust"]["note"] == "Groww after the bonus"
    row = q1(acct, "SELECT qty::float, avg_price::float FROM holdings_existing WHERE id = %s", h["id"])[0]
    assert row[0] == 12 and abs(row[1] - px * 0.85) < 1e-6
    au = q1(acct, "SELECT field, old, new, reason FROM trade_audit WHERE table_name = 'holdings_existing' AND reason LIKE 'updated by hand%%'")
    assert {a[0] for a in au} == {"qty", "avg_price"} and "Groww after the bonus" in au[0][3]
    assert q1(acct, "SELECT count(*) FROM fills")[0][0] == 0  # not a trade: no fill, no cash
    u = p["done"]["undo"]
    back = post(acct, f"/api/trades/IN{u['path']}").json()
    assert back["patch"]["holdings"][0]["qty"] == 10
    # a stock that is both a position and a holding needs to say which
    fill(acct, "IN020", qty=2, price=px, confirm_over=True)
    r = adjust(acct, "IN020", 4, px)
    assert r.status_code == 422 and "which one" in r.text
    assert adjust(acct, "IN020", 4, px, target="holding").status_code == 200
    assert float(q1(acct, "SELECT qty FROM holdings_existing WHERE id = %s", h["id"])[0][0]) == 4
    assert float(q1(acct, "SELECT qty_open FROM trades WHERE symbol = 'IN020'")[0][0]) == 2  # the other one is untouched


def test_update_of_a_holding_gives_my_book_a_correction_event_that_is_not_a_decision(acct):
    px = trades_close(acct, "IN020")
    h = holding(acct, "IN020", qty=10, avg=px)
    c = trades_conn(acct)
    mybook.ensure_open_events(c, "IN")
    c.close()
    assert adjust(acct, "IN020", 14, px).status_code == 200
    ev = q1(acct, "SELECT kind, qty::float, system_view, reason FROM mybook_events WHERE holding_id = %s ORDER BY id", h["id"])
    assert {e[0] for e in ev} == {"open"} and ev[-1][1] == 4 and ev[-1][2]["adjustment"] is True and ev[-1][2]["assumed"] is False  # (an earlier assumed line, if any, is the fixture's split)
    c = trades_conn(acct)
    pos = [{"symbol": "IN020", "holding_id": h["id"], "holding": {"qty": 14}}]
    assert mybook.reconcile_warnings(c, "IN", pos) == []  # the log adds up to what is held
    assert mybook.log_view(c, "IN") == []  # not in the decision log
    assert c.execute("SELECT coalesce(sum(qty * price), 0) FROM mybook_events WHERE kind <> 'open' AND holding_id = %s", (h["id"],)).fetchone()[0] == 0  # nor in the cost drag
    c.close()
    undo = adjust(acct, "IN020", 9, px)  # a second update, then undo the first by id
    assert undo.status_code == 200
    first = q1(acct, "SELECT id FROM position_adjustments ORDER BY id")[0][0]
    assert post(acct, f"/api/trades/IN/adjust/{first}/undo").status_code == 422  # the holding changed after that update: edit instead


def test_the_adjust_columns_exist_and_the_side_check_allows_adjust(acct):
    assert q1(acct, "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'fills_side_check'")[0][0].count("adjust") == 1
    _ = trade_advice  # (imported for the module's side effects on the schema in older runs)
