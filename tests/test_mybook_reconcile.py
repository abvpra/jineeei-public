"""My Book's log against the broker: Groww order history after first sight becomes real events, what no trade explains is an assumed opening
balance, the page says "Me" is provisional until the log is in line, and the book's return is built from the corrected positions."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from jineeei.research import mybook, paper, trade_advice
from jineeei.research import mybook_reconcile as RC

D = dt.date


@pytest.fixture
def mkt(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    populate_fundamentals(conn)
    paper.float_numeric(conn)
    for name in ("NIFTY 50", "NIFTY 500"):
        conn.execute("INSERT INTO index_daily (trade_date, market, index_name, close, source) SELECT trade_date, market, %s, close, 'synthetic' FROM index_daily WHERE index_name = 'NIFTY 100' ON CONFLICT DO NOTHING", (name,))
    conn.commit()
    return conn


def last_day(conn, m="IN"):
    return paper.last_session(conn, m)


def close_on(conn, sym, d, m="IN"):
    return float(mybook.bars(conn, m, sym, d, n=5)["close"].iloc[-1])


def hold(conn, sym="IN001", qty=100, buy_back=120, m="IN"):
    d = last_day(conn, m)
    px = close_on(conn, sym, d - dt.timedelta(days=buy_back), m)
    return trade_advice.add_holding(conn, m, symbol=sym, qty=qty, avg_price=px, buy_date=d - dt.timedelta(days=buy_back), added_on=d - dt.timedelta(days=buy_back))


def broker_trade(conn, ext, sym, side, qty, price, day, status="outside"):
    conn.execute("INSERT INTO groww_trades (ext_id, order_id, symbol, side, qty, price, traded_at, status) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                 (ext, ext, sym, side, qty, price, dt.datetime.combine(day, dt.time(10, 30), tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))), status))
    conn.commit()


def sync_qty(conn, hid, new, at):
    """What the Groww sync does: sets the holding's quantity to the broker's and writes an audit row."""
    old = float(conn.execute("SELECT qty FROM holdings_existing WHERE id = %s", (hid,)).fetchone()[0])
    conn.execute("UPDATE holdings_existing SET qty = %s WHERE id = %s", (new, hid))
    conn.execute("INSERT INTO trade_audit (table_name, row_id, field, old, new, reason, at) VALUES ('holdings_existing', %s, 'qty', %s, %s, 'groww-sync', %s)", (hid, old, new, at))
    conn.commit()


def events(conn, hid):
    return conn.execute("SELECT kind, event_date, qty, price, reason, system_view, broker_ref FROM mybook_events WHERE holding_id = %s ORDER BY event_date, id", (hid,)).fetchall()


def test_a_sale_in_the_groww_history_becomes_a_dated_event_and_the_log_matches(mkt):
    d = last_day(mkt)
    h = hold(mkt, qty=100)
    mybook.ensure_open_events(mkt, "IN")
    day = d - dt.timedelta(days=30)
    px = close_on(mkt, "IN001", day)
    broker_trade(mkt, "T1", "IN001", "sell", 60, px, day)
    sync_qty(mkt, h["id"], 40, dt.datetime.combine(d - dt.timedelta(days=29), dt.time(18), tzinfo=dt.UTC))
    mybook.ensure_open_events(mkt, "IN")
    ev = events(mkt, h["id"])
    sells = [e for e in ev if e[0] == "sell"]
    assert len(sells) == 1 and sells[0][1] == day and float(sells[0][2]) == 60 and float(sells[0][3]) == pytest.approx(px) and sells[0][6] == "T1"
    assert not any(e[0] == "open" and (e[5] or {}).get("assumed") for e in ev)  # nothing had to be assumed
    assert RC.log_net(mkt, "IN", next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])) == pytest.approx(40)
    st = RC.status(mkt, "IN")
    assert st["reconciled"] and st["from_history"] == 1 and RC.summary(st) is None
    mybook.ensure_open_events(mkt, "IN")  # idempotent
    assert len(events(mkt, h["id"])) == len(ev)


def test_a_trade_you_also_logged_on_the_page_is_not_counted_twice(mkt):
    d = last_day(mkt)
    h = hold(mkt, qty=100)
    day = d - dt.timedelta(days=20)
    px = close_on(mkt, "IN001", day)
    mybook.log_event(mkt, "IN", h["id"], "sell", 10, px, reason="trim", on=day)  # unassigned holding: no plan to be beyond
    broker_trade(mkt, "T2", "IN001", "sell", 10, px, day)  # the same sale, as Groww has it
    mybook.ensure_open_events(mkt, "IN")
    assert len([e for e in events(mkt, h["id"]) if e[0] == "sell"]) == 1
    assert RC.status(mkt, "IN")["reconciled"]


def test_the_hdfcbank_case_without_history_is_an_assumed_opening_balance_and_the_page_says_so(mkt):
    d = last_day(mkt)
    h = hold(mkt, qty=95)
    mybook.ensure_open_events(mkt, "IN")
    when = dt.datetime.combine(d - dt.timedelta(days=15), dt.time(18), tzinfo=dt.UTC)
    sync_qty(mkt, h["id"], 30, when)  # Groww says 30; no trade in the history explains the 65
    page = mybook.build(mkt, "IN")
    ob = [e for e in events(mkt, h["id"]) if e[0] == "open" and (e[5] or {}).get("assumed")]
    assert len(ob) == 1 and float(ob[0][2]) == -65 and ob[0][1] == d - dt.timedelta(days=15)  # dated at the sync's quantity change
    rec = page["reconcile"]
    assert not rec["reconciled"] and rec["assumed"][0]["symbol"] == "IN001" and "assumed" in rec["warnings"][0]
    assert page["book"]["provisional"] and any(w["kind"] == "reconcile" and "provisional" in w["text"] for w in page["warnings"])
    assert "provisional" in page["scoreboard"]["provisional"]
    # the return is built from 30 shares from then on: the log adds up to the broker's quantity
    assert RC.log_net(mkt, "IN", next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])) == pytest.approx(30)
    assert "book" in mybook.book_curves(mkt, "IN")["levels"]
    json.dumps(page, default=str)
    # the owner confirms the assumption: the book is reconciled
    assert RC.accept(mkt, "IN", "in001") == 1
    after = mybook.build(mkt, "IN")
    assert after["reconcile"]["reconciled"] and not after["book"]["provisional"] and not any(w["kind"] == "reconcile" for w in after["warnings"])
    assert "provisional" not in after["scoreboard"]


def test_shares_the_log_never_knew_about_are_an_opening_balance_at_first_sight(mkt):
    h = hold(mkt, qty=40)
    mybook.ensure_open_events(mkt, "IN")
    mkt.execute("UPDATE holdings_existing SET qty = 100 WHERE id = %s", (h["id"],))  # typed over / bought elsewhere; no sync row, no history
    mkt.commit()
    mybook.ensure_open_events(mkt, "IN")
    ob = [e for e in events(mkt, h["id"]) if (e[5] or {}).get("assumed")]
    first = trade_advice.holdings(mkt, "IN")[0]["added_on"]
    assert len(ob) == 1 and float(ob[0][2]) == 60 and ob[0][1] == first and ob[0][0] == "open"
    assert not RC.status(mkt, "IN")["reconciled"]
    assert mkt.execute("SELECT count(*) FROM mybook_events WHERE kind <> 'open' AND holding_id = %s", (h["id"],)).fetchone()[0] == 0  # not a decision: out of the log and the cost drag


def test_us_holdings_have_no_broker_history_so_a_difference_is_assumed(mkt):
    sym = mkt.execute("SELECT symbol FROM instruments WHERE market = 'US' AND asset_type <> 'ETF' ORDER BY symbol LIMIT 1").fetchone()[0]
    d = last_day(mkt, "US")
    px = close_on(mkt, sym, d - dt.timedelta(days=100), "US")
    h = trade_advice.add_holding(mkt, "US", symbol=sym, qty=10, avg_price=px, buy_date=d - dt.timedelta(days=100), added_on=d - dt.timedelta(days=100))
    mybook.ensure_open_events(mkt, "US")
    mkt.execute("UPDATE holdings_existing SET qty = 25 WHERE id = %s", (h["id"],))
    mkt.commit()
    mybook.ensure_open_events(mkt, "US")
    st = RC.status(mkt, "US")
    assert not st["reconciled"] and st["assumed"][0]["broker"] == "INDmoney" and st["assumed"][0]["qty"] == 15
    assert "INDmoney" in RC.warnings(st)[0]


def test_a_broker_buy_after_first_sight_is_money_in_on_its_day(mkt):
    d = last_day(mkt)
    h = hold(mkt, qty=100)
    mybook.ensure_open_events(mkt, "IN")
    day = d - dt.timedelta(days=25)
    px = close_on(mkt, "IN001", day)
    broker_trade(mkt, "B1", "IN001", "buy", 20, px, day)
    sync_qty(mkt, h["id"], 120, dt.datetime.combine(d - dt.timedelta(days=24), dt.time(18), tzinfo=dt.UTC))
    mybook.ensure_open_events(mkt, "IN")
    buys = [e for e in events(mkt, h["id"]) if e[0] == "buy"]
    assert len(buys) == 1 and buys[0][1] == day and float(buys[0][2]) == 20
    assert RC.status(mkt, "IN")["reconciled"]


def test_trades_of_the_trades_test_and_other_brokers_are_not_pulled_into_the_book(mkt):
    d = last_day(mkt)
    h = hold(mkt, qty=100)
    mybook.ensure_open_events(mkt, "IN")
    day = d - dt.timedelta(days=30)
    broker_trade(mkt, "M1", "IN001", "sell", 5, close_on(mkt, "IN001", day), day, status="matched")  # belongs to a Trades-test fill
    mkt.execute("UPDATE holdings_existing SET broker = 'Zerodha' WHERE id = %s", (h["id"],))
    broker_trade(mkt, "M2", "IN001", "sell", 7, close_on(mkt, "IN001", day), day)  # a Groww trade, but this holding is at another broker
    mybook.ensure_open_events(mkt, "IN")
    assert not [e for e in events(mkt, h["id"]) if e[6]]
