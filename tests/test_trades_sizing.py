# ruff: noqa: F811
"""Focus plan step 5: equal, small positions. A buy above 1.2 times the slot, or one that takes cash below zero (more than the
money put in), needs a reason: it is stored with the trade, audited, and shown in the record with a sizing line. The planned
quantity is floor(slot / price); a share that costs more than 1.2 slots is "too expensive for a slot"."""

import datetime as dt
import math

import pytest
from fastapi.testclient import TestClient
from test_trades import (  # noqa: F401  (fixtures)
    CLOSE,
    MON,
    SYMS,
    acct,
    at,
    close_of,
    fixed_clock,
    mkt,
    no_diversify,
)

from jineeei.research import trade_record, trades
from jineeei.web import services
from jineeei.web.server import create_app

D = dt.date
H = {"X-Jineeei-Action": "1"}
BUY_AT, SELL_AT = at(D(2026, 10, 13), 10), at(D(2026, 10, 15), 10)


def buy(conn, sym, qty, **kw):
    return trades.record_fill(conn, "IN", symbol=sym, side="buy", qty=qty, price=close_of(conn, sym, D(2026, 10, 13)), filled_at=BUY_AT, **kw)


def sell(conn, sym, qty):
    return trades.record_fill(conn, "IN", symbol=sym, side="sell", qty=qty, price=close_of(conn, sym, D(2026, 10, 15)), filled_at=SELL_AT)


def qty_for(conn, sym, slots):
    return max(1, math.floor(slots * 5000 / close_of(conn, sym, D(2026, 10, 13))))


# ----------------------------------------------------------------------------- planned quantity
def test_planned_quantity_is_floor_of_slot_over_price_and_a_dear_share_is_too_expensive():
    assert trades.planned_qty("IN", 5000, 1200) == 4
    assert trades.planned_qty("IN", 5000, 5500) == 1  # one share inside 1.2 slots is still one share
    assert trades.planned_qty("IN", 5000, 6001) == 0  # more than 1.2 slots: too expensive
    assert trades.planned_qty("US", 1000, 30) == pytest.approx(33.3333)  # fractional shares in the US
    assert trades.sizing_tolerance() == 1.2


def test_a_share_dearer_than_one_point_two_slots_is_marked_too_expensive(acct, mkt):
    ref = sorted(close_of(mkt, s) for s in SYMS)
    slot = ref[len(ref) // 2]
    trades.update_account(mkt, "IN", {"slot_size": slot, "lanes_allowed": ["trusted", "lead", "experimental", "failed"], "exclude_stages": []})
    day = trades.build_buy_day(mkt, "IN", MON)
    dear = [c for c in day["candidates"] if c["close"] and c["close"] > slot * 1.2]
    assert dear and all("too expensive for a slot" in c["excluded"] and "1.2 times" in c["excluded"] for c in dear)
    between = [c for c in day["candidates"] if c["close"] and slot < c["close"] <= slot * 1.2]
    assert all(c["qty"] == 1 and c["excluded"] is None or c["excluded"] for c in between)  # one share, when nothing else rules it out


# ----------------------------------------------------------------------------- the reason
def test_a_buy_within_one_point_two_slots_needs_no_reason_and_is_measured(acct, mkt):
    q = qty_for(mkt, SYMS[0], 1.1)
    t = buy(mkt, SYMS[0], q)
    sz = t["sizing"]
    assert sz["over_slot"] is False and sz["over_budget"] is False and sz["reason"] is None
    assert sz["slot"] == 5000 and sz["tolerance"] == 1.2 and sz["ratio"] == pytest.approx(q * close_of(mkt, SYMS[0], D(2026, 10, 13)) / 5000, abs=1e-3)


def test_a_buy_above_the_tolerance_needs_a_stored_reason(acct, mkt):
    q = qty_for(mkt, SYMS[1], 1.6)
    with pytest.raises(trades.Oversize, match=r"times the 5,000 slot \(the limit is 1.2\)\. Give a reason"):
        buy(mkt, SYMS[1], q)
    assert mkt.execute("SELECT count(*) FROM trades").fetchone()[0] == 0  # nothing was recorded
    t = buy(mkt, SYMS[1], q, size_reason="  conviction after the results call  ")
    assert t["sizing"]["over_slot"] and t["sizing"]["reason"] == "conviction after the results call" and t["sizing"]["ratio"] > 1.2
    row = mkt.execute("SELECT field, reason FROM trade_audit WHERE table_name = 'trades' AND field = 'sizing'").fetchone()
    assert row and row[1] == "conviction after the results call"


def test_taking_cash_below_zero_needs_a_reason_even_inside_the_slot(acct, mkt):
    trades.update_account(mkt, "IN", {"slot_size": 100000})  # big slots, small account: the budget is the limit
    px = close_of(mkt, SYMS[2], D(2026, 10, 13))
    q = math.floor(35000 / px)  # more than the 30,000 put in
    with pytest.raises(trades.Oversize, match="more than the money put in"):
        buy(mkt, SYMS[2], q)
    t = buy(mkt, SYMS[2], q, size_reason="funded from a pending deposit")
    assert t["sizing"]["over_budget"] and not t["sizing"]["over_slot"] and t["sizing"]["cash_after"] < 0


def test_a_second_fill_the_same_day_counts_the_whole_position(acct, mkt):
    px = close_of(mkt, SYMS[3], D(2026, 10, 13))
    q1 = max(1, math.floor(0.7 * 5000 / px))
    buy(mkt, SYMS[3], q1)
    with pytest.raises(trades.Oversize):
        buy(mkt, SYMS[3], q1)  # 1.4 slots in all
    t = buy(mkt, SYMS[3], q1, size_reason="added on the dip")
    assert t["sizing"]["over_slot"] and t["sizing"]["cost"] == pytest.approx(2 * q1 * px, rel=1e-3)
    assert len(t["fills"]) == 2


def test_selling_never_needs_a_reason(acct, mkt):
    q = qty_for(mkt, SYMS[4], 1.0)
    buy(mkt, SYMS[4], q)
    assert sell(mkt, SYMS[4], q)["status"] == "closed"


# ----------------------------------------------------------------------------- the API
@pytest.fixture
def api(acct, mkt, monkeypatch):
    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    return TestClient(create_app())


def test_the_fill_api_asks_for_the_reason_with_its_own_code(api, mkt):
    q = qty_for(mkt, SYMS[5], 1.8)
    body = {"symbol": SYMS[5], "side": "buy", "qty": q, "price": close_of(mkt, SYMS[5], D(2026, 10, 13)), "filled_at": BUY_AT.isoformat()}
    r = api.post("/api/trades/IN/fills", json=body, headers=H)
    assert r.status_code == 409 and r.json()["code"] == "needs_reason" and "Give a reason" in r.json()["error"]
    ok = api.post("/api/trades/IN/fills", json=body | {"size_reason": "tested"}, headers=H)
    assert ok.status_code == 200 and ok.json()["sizing"]["reason"] == "tested"


# ----------------------------------------------------------------------------- the record
def test_the_record_has_a_sizing_line_with_the_share_from_big_positions(acct, mkt):
    small, big = SYMS[6], SYMS[7]
    buy(mkt, small, qty_for(mkt, small, 1.0))
    buy(mkt, big, qty_for(mkt, big, 1.7), size_reason="high conviction")
    sell(mkt, small, qty_for(mkt, small, 1.0))
    sell(mkt, big, qty_for(mkt, big, 1.7))
    trade_record._MEMO.clear()
    sz = trade_record.record(mkt, "IN")["sizing"]
    assert sz["tolerance"] == 1.2 and sz["closed"] == 2 and sz["above_n"] == 1 and sz["within_n"] == 1
    assert [x["symbol"] for x in sz["reasons"]] == [big] and sz["reasons"][0]["reason"] == "high conviction"
    assert sz["above_share"] == pytest.approx(sz["above_pnl"] / sz["total_pnl"]) if sz["total_pnl"] else sz["above_share"] is None
    assert sz["above_avg"] is not None and sz["within_avg"] is not None


def test_an_older_trade_without_stored_sizing_is_measured_against_the_slot(acct, mkt):
    sym = SYMS[8]
    buy(mkt, sym, qty_for(mkt, sym, 0.9))
    mkt.execute("UPDATE trades SET sizing = NULL")
    mkt.commit()
    sell(mkt, sym, qty_for(mkt, sym, 0.9))
    trade_record._MEMO.clear()
    sz = trade_record.record(mkt, "IN")["sizing"]
    assert sz["closed"] == 1 and sz["above_n"] == 0 and CLOSE
