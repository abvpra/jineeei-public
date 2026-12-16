# ruff: noqa: F811
"""Trades ledger and My Book fixes (PR B): the in-kind move keeps the test budget, the guard never reads a negative base,
holdings follow their exit mode, advice uses one cost basis and expires, demergers, US slots, My Book reconcile, US sector names."""

import datetime as dt
import pathlib

import pytest
from test_trades import (  # noqa: F401  (fixtures)
    CLOSE,
    SYMS,
    acct,
    at,
    close_of,
    fixed_clock,
    loose_sizing,
    mkt,
    no_diversify,
    put_eval,
)

from jineeei.research import trade_advice, trades

D = dt.date


def buy_n(conn, sym, qty, day=dt.date(2026, 10, 13)):
    px = close_of(conn, sym, day)
    t = trades.record_fill(conn, "IN", symbol=sym, side="buy", qty=qty, price=px, filled_at=at(day), fees=0)
    return t, px


def last_day(conn):
    return trades.account_curve(conn, "IN", CLOSE)["days"][-1]


# ----------------------------------------------------------------------------- B1 the ledger
def test_hand_ledger_with_a_move_and_a_rebuy_never_goes_negative(acct, mkt):
    dep = 30000.0  # the account's starting deposit
    (_, pa), (_, pb) = buy_n(mkt, SYMS[0], 20), buy_n(mkt, SYMS[1], 30)
    cost_a, cost_b = 20 * pa, 30 * pb
    day = last_day(mkt)
    assert day["cash"] == pytest.approx(dep - cost_a - cost_b) and day["invested"] == pytest.approx(dep)
    close_b = close_of(mkt, SYMS[1])
    trade_advice.move_trades(mkt, "IN", [SYMS[1]])
    day = last_day(mkt)
    # B left in kind; what it cost stays in the test; its gain or loss left with it
    assert day["cash"] == pytest.approx(dep - cost_a)
    assert day["positions"] == pytest.approx(20 * close_of(mkt, SYMS[0]))
    assert day["value"] == pytest.approx(dep - cost_a + 20 * close_of(mkt, SYMS[0]))
    assert day["put_in"] == pytest.approx(dep) and day["guard_base"] == pytest.approx(dep)
    assert day["invested"] == pytest.approx(dep - (30 * close_b - cost_b))
    # the slot is free and the budget is whole: buying five more slots in a row keeps every figure positive
    for s in SYMS[2:7]:
        buy_n(mkt, s, 25, D(2026, 10, 14))
    for s in SYMS[2:7]:
        trade_advice.move_trades(mkt, "IN", [s])
    day = last_day(mkt)
    assert day["value"] > 0 and day["cash"] > 0 and day["invested"] > 0 and day["put_in"] == pytest.approx(dep)
    gr = trades.guardrail(mkt, trades.get_account(mkt, "IN"), CLOSE)
    assert not gr["paused"] and gr["value"] == pytest.approx(day["value"]) and gr["invested"] == pytest.approx(dep)


def test_guard_uses_the_corrected_value_and_ignores_a_base_of_nothing(acct, mkt, monkeypatch):
    buy_n(mkt, SYMS[0], 20)
    a = trades.get_account(mkt, "IN")
    fake = {"days": [{"value": -8120.0, "invested": -6694.0, "guard_base": -6694.0}], "twr": 0.0}
    monkeypatch.setattr(trades, "account_curve", lambda *x, **k: fake)
    assert trades.guardrail(mkt, a, CLOSE)["paused"] is False  # the old maths: floor -5355 > value -8120 -> "paused"
    fake["days"][0] |= {"value": 20000.0, "guard_base": 30000.0}
    gr = trades.guardrail(mkt, a, CLOSE)
    assert gr["paused"] and gr["floor"] == pytest.approx(24000.0)  # a real 20% drop still pauses


def test_old_moves_are_corrected_without_a_repair_and_the_ui_sends_positive_withdrawals(acct, mkt):
    buy_n(mkt, SYMS[0], 20)
    trade_advice.move_trades(mkt, "IN", [SYMS[0]])
    ev = trades.cash_events(mkt, "IN")
    assert [e["kind"] for e in ev if e.get("returned")] == ["cost_returned"]  # derived from the old row's basis
    assert [e["ledger_id"] for e in ev if e.get("returned")] == [None]  # so the ledger list (rows with an id) does not show it
    trades.add_cash(mkt, "IN", "withdrawal", 500, on=CLOSE)  # the server applies the sign
    with pytest.raises(trades.Invalid):
        trades.add_cash(mkt, "IN", "withdrawal", -500, on=CLOSE)
    assert last_day(mkt)["put_in"] == pytest.approx(30000 - 500)
    js = pathlib.Path("src/jineeei/web/static/app.js").read_text()
    assert 'x.kind === "adjustment" ? +x.amount : Math.abs(+x.amount)' in js


# ----------------------------------------------------------------------------- B2 holdings are not v0
def _weak_holding(conn, sym, bucket):
    from test_holdings_thesis import hold, put_quarters

    h = hold(conn, sym, factor=0.97, bucket=bucket)
    put_quarters(conn, sym, weak=True)
    return h


def test_an_unassigned_holding_gets_a_review_not_a_sell_and_an_assigned_one_gets_the_thesis_rule(acct, mkt):
    free, booked = _weak_holding(mkt, SYMS[0], None), _weak_holding(mkt, SYMS[1], "luck")
    made = {a["symbol"]: a for a in trade_advice.run_advice(mkt, "IN")["created"] if a["kind"] == "holding"}
    assert made[SYMS[0]]["action"] == "hold" and made[SYMS[0]]["headline"].startswith("Review") and "not in a My Book bucket" in made[SYMS[0]]["reason"]
    assert made[SYMS[0]]["rule"] == "thesis_quarters" and made[SYMS[0]]["qty"] == 0
    assert made[SYMS[1]]["action"] == "sell" and made[SYMS[1]]["rule"] == "thesis_quarters"
    assert free["id"] != booked["id"]


def test_an_unassigned_holding_on_red_is_a_review_and_never_gets_profit_or_review_date_sales(acct, mkt):
    from test_holdings_thesis import hold

    sym = SYMS[2]
    hold(mkt, sym, factor=0.5, bucket=None)  # +100%: a profit sell for an assigned holding
    assert [a for a in trade_advice.run_advice(mkt, "IN")["created"] if a["symbol"] == sym] == []
    mkt.execute("DELETE FROM evaluations WHERE symbol = %s", (sym,))
    put_eval(mkt, sym, "red", checks=[{"id": "C3", "status": "red", "evidence": "Auditor resigned."}])
    mkt.commit()
    (a,) = [a for a in trade_advice.run_advice(mkt, "IN")["created"] if a["symbol"] == sym]
    assert a["rule"] == "thesis_red" and a["action"] == "hold" and a["headline"].startswith("Review")


def test_old_v0_holdings_are_stored_as_thesis_and_v0_is_refused_for_holdings(acct, mkt):
    h = trade_advice.add_holding(mkt, "IN", symbol=SYMS[3], qty=10, avg_price=close_of(mkt, SYMS[3]), added_on=CLOSE)
    assert h["exit_mode"] == "thesis"  # the default is thesis now
    mkt.execute("UPDATE holdings_existing SET exit_mode = 'v0' WHERE id = %s", (h["id"],))  # a row written before this rule
    mkt.commit()
    assert trade_advice.holdings(mkt, "IN")[0]["exit_mode"] == "thesis"
    trade_advice.run_advice(mkt, "IN")
    assert mkt.execute("SELECT exit_mode FROM holdings_existing WHERE id = %s", (h["id"],)).fetchone()[0] == "thesis"
    assert mkt.execute("SELECT count(*) FROM exit_advice WHERE holding_id = %s AND rule IN ('stop','t1','trail')", (h["id"],)).fetchone()[0] == 0
    with pytest.raises(trades.Invalid):
        trade_advice.update_holding(mkt, "IN", h["id"], {"exit_mode": "v0"})


# ----------------------------------------------------------------------------- B3 / B4 one cost basis, advice that expires
def _pending(conn, sym):
    return [a for a in trade_advice.pending_advice(conn, "IN") if a["symbol"] == sym]


def _put_advice(conn, holding_id, rule, day=CLOSE, action="sell", reason="r"):
    return conn.execute(
        "INSERT INTO exit_advice (holding_id, market, advice_date, rule, action, frac, qty, headline, reason, levels, exit_plan_version) "
        "VALUES (%s,'IN',%s,%s,%s,1,10,'h',%s,'{}'::jsonb,1) RETURNING id", (holding_id, day, rule, action, reason)).fetchone()[0]


def test_a_profit_advice_written_on_another_basis_expires_when_the_current_average_is_under_target(acct, mkt):
    from test_holdings_thesis import hold

    sym = SYMS[0]
    h = hold(mkt, sym, factor=1.3)  # bought 30% above the close: a loss on the CURRENT average (the Groww one)
    _put_advice(mkt, h["id"], "thesis_profit", reason="Back in profit: ... (your target is 20%)")
    mkt.commit()
    assert len(_pending(mkt, sym)) == 1
    res = trade_advice.run_advice(mkt, "IN")
    assert [e["rule"] for e in res["expired"]] == ["thesis_profit"] and "current average" in res["expired"][0]["why"]
    assert _pending(mkt, sym) == []  # the card and the advice no longer disagree
    assert trade_advice.advice_for_holding(mkt, h["id"])[0]["state"] == "expired"
    # the same advice on a basis that really is over target stays
    h2 = hold(mkt, SYMS[1], factor=0.7)
    _put_advice(mkt, h2["id"], "thesis_profit")
    mkt.commit()
    assert trade_advice.expire_stale(mkt, "IN", CLOSE) == [] and len(_pending(mkt, SYMS[1])) == 1


def test_v0_advice_on_a_holding_expires_but_a_trades_position_keeps_its_advice(acct, mkt):
    from test_holdings_thesis import hold

    h = hold(mkt, SYMS[2], factor=1.0)
    _put_advice(mkt, h["id"], "t1", reason="First target reached")
    t = buy_n(mkt, SYMS[3], 10)[0]
    mkt.execute("INSERT INTO exit_advice (trade_id, market, advice_date, rule, action, frac, qty, headline, reason, levels, exit_plan_version) "
                "VALUES (%s,'IN',%s,'t1','sell',0.5,5,'h','r','{}'::jsonb,1)", (t["id"], CLOSE))
    mkt.commit()
    out = trade_advice.expire_stale(mkt, "IN", CLOSE)
    assert [(e["symbol"], e["rule"]) for e in out] == [(SYMS[2], "t1")] and "Trades-slot engine" in out[0]["why"]
    assert len(_pending(mkt, SYMS[3])) == 1


def test_results_due_soon_expires_after_the_results_date(acct, mkt):
    from test_holdings_thesis import hold

    sym = SYMS[4]
    h = hold(mkt, sym, factor=1.0)
    mkt.execute("INSERT INTO exit_advice (holding_id, market, advice_date, rule, action, frac, qty, headline, reason, levels, exit_plan_version) "
                "VALUES (%s,'IN',%s,'results','sell',1,10,'Results soon','r','{}'::jsonb,1)", (h["id"], D(2026, 10, 9)))
    mkt.commit()
    # no results date on or after the evening: the trigger has passed
    assert [e["rule"] for e in trade_advice.expire_stale(mkt, "IN", CLOSE)] == ["results"]  # (a holding: the v0 rule goes first)
    assert _pending(mkt, sym) == []
    t, _ = buy_n(mkt, SYMS[5], 10)
    mkt.execute("INSERT INTO exit_advice (trade_id, market, advice_date, rule, action, frac, qty, headline, reason, levels, exit_plan_version) "
                "VALUES (%s,'IN',%s,'results','sell',1,10,'Results soon','r','{}'::jsonb,1)", (t["id"], D(2026, 10, 14)))
    mkt.commit()
    out = trade_advice.expire_stale(mkt, "IN", CLOSE)
    assert [(e["symbol"], e["rule"]) for e in out] == [(SYMS[5], "results")] and "results date has passed" in out[0]["why"]
    # with a results date still ahead it stays
    t2, _ = buy_n(mkt, SYMS[6], 10)
    mkt.execute("INSERT INTO exit_advice (trade_id, market, advice_date, rule, action, frac, qty, headline, reason, levels, exit_plan_version) "
                "VALUES (%s,'IN',%s,'results','sell',1,10,'Results soon','r','{}'::jsonb,1)", (t2["id"], D(2026, 10, 14)))
    mkt.execute("INSERT INTO event_dates (market, symbol, event_date, kind, source) VALUES ('IN',%s,%s,'results','test')", (SYMS[6], D(2026, 10, 19)))
    mkt.commit()
    assert trade_advice.expire_stale(mkt, "IN", CLOSE) == [] and len(_pending(mkt, SYMS[6])) == 1


# ----------------------------------------------------------------------------- B5 demergers
def test_a_demerger_splits_a_holdings_cost_between_the_children_once(acct, mkt, monkeypatch):
    from test_holdings_thesis import hold

    parent, c1, c2 = SYMS[0], SYMS[1], SYMS[2]
    h = hold(mkt, parent, factor=1.0, buy_date=D(2025, 3, 3))
    h = next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])
    rule = {"market": "IN", "symbol": parent, "ex_date": D(2025, 10, 14), "parent_keeps": False, "note": "test demerger",
            "children": [{"symbol": c1, "per_share": 1.0}, {"symbol": c2, "per_share": 2.0}]}
    monkeypatch.setattr(trade_advice, "demerger_rules", lambda m: [rule])
    first = {c: trades.load_bars(mkt, "IN", c, D(2025, 11, 30), n=2000) for c in (c1, c2)}
    p1 = float(first[c1][first[c1].index >= "2025-10-14"]["close"].iloc[0])
    p2 = 2.0 * float(first[c2][first[c2].index >= "2025-10-14"]["close"].iloc[0])
    notices = trade_advice.apply_corporate_actions(mkt, "IN", CLOSE)
    assert any("demerger" in n["text"] or "test demerger" in n["text"] for n in notices)
    hs = {x["symbol"]: x for x in trade_advice.holdings(mkt, "IN")}
    assert parent not in hs and set(hs) == {c1, c2}
    cost = h["qty"] * h["avg_price"]
    assert hs[c1]["qty"] == h["qty"] and hs[c2]["qty"] == 2 * h["qty"]
    assert hs[c1]["qty"] * hs[c1]["avg_price"] == pytest.approx(cost * p1 / (p1 + p2))
    assert hs[c2]["qty"] * hs[c2]["avg_price"] == pytest.approx(cost * p2 / (p1 + p2))
    assert hs[c1]["qty"] * hs[c1]["avg_price"] + hs[c2]["qty"] * hs[c2]["avg_price"] == pytest.approx(cost)  # no cost lost or made
    assert hs[c1]["buy_date"] == D(2025, 3, 3) and hs[c1]["exit_mode"] == "thesis"
    assert trade_advice.apply_corporate_actions(mkt, "IN", CLOSE) == []  # once


def test_a_demerger_with_an_explicit_split_and_a_parent_that_stays(acct, mkt, monkeypatch):
    from test_holdings_thesis import hold

    parent, kid = SYMS[3], SYMS[4]
    h = hold(mkt, parent, factor=1.0, buy_date=D(2025, 3, 3))
    cost = float(h["qty"]) * float(h["avg_price"])
    monkeypatch.setattr(trade_advice, "demerger_rules", lambda m: [{"market": "IN", "symbol": parent, "ex_date": D(2025, 10, 14), "parent_keeps": True,
                                                                    "cost_split": [0.25], "children": [{"symbol": kid, "per_share": 1.0}]}])
    trade_advice.apply_corporate_actions(mkt, "IN", CLOSE)
    hs = {x["symbol"]: x for x in trade_advice.holdings(mkt, "IN")}
    assert hs[kid]["qty"] * hs[kid]["avg_price"] == pytest.approx(cost * 0.25)
    assert hs[parent]["qty"] * hs[parent]["avg_price"] == pytest.approx(cost * 0.75)


def test_the_shipped_tata_motors_rule_is_valid():
    rules = trade_advice.demerger_rules("IN")
    r = next(x for x in rules if x["symbol"] == "TATAMOTORS")
    assert [k["symbol"] for k in r["children"]] == ["TMPV", "TMCV"] and r["ex_date"] == D(2025, 10, 14) and not r["parent_keeps"]


def test_an_unassigned_holdings_alert_shows_as_review_not_sell_on_the_card(acct, mkt):
    free, booked = _weak_holding(mkt, SYMS[0], None), _weak_holding(mkt, SYMS[1], "luck")
    trade_advice.run_advice(mkt, "IN")
    cards = {c["symbol"]: c for c in trade_advice.position_cards(mkt, "IN")["holdings"]}
    assert cards[SYMS[0]]["in_book"] is False and cards[SYMS[0]]["decision"]["action"] == "REVIEW"
    assert cards[SYMS[0]]["decision"]["label"] == "REVIEW" and cards[SYMS[0]]["decision"]["qty"] is None
    assert cards[SYMS[1]]["in_book"] is True and cards[SYMS[1]]["decision"]["action"] == "SELL"
    assert free["id"] != booked["id"]


# ----------------------------------------------------------------------------- B6 US slots from config
def test_the_us_account_follows_the_configs_slot_count_and_flags_oversized_positions(mkt, monkeypatch):
    a = trades.ensure_account(mkt, "US", today=D(2026, 10, 1))
    mkt.execute("UPDATE trade_accounts SET slots = 10, slot_size = 30 WHERE id = %s", (a["id"],))  # an account made when the config said 10
    mkt.commit()
    seen = trades.get_account(mkt, "US")
    assert (seen["slots"], seen["slot_size"]) == (6, 50.0) and (seen["stored_slots"], seen["stored_slot_size"]) == (10, 30.0)
    s = trades.summary(mkt, "US", None)
    assert s["slots"]["total"] == 6 and s["slot_size"] == 50.0  # the header: one number everywhere
    ch = trades.sync_slots(mkt, "US")
    assert ch["slots"] == (10, 6) and trades.sync_slots(mkt, "US") is None
    row = mkt.execute("SELECT slots, slot_size FROM trade_accounts WHERE id = %s", (a["id"],)).fetchone()
    assert (row[0], float(row[1])) == (6, 50.0)
    assert mkt.execute("SELECT count(*) FROM trade_audit WHERE table_name = 'trade_accounts' AND field = 'slots'").fetchone()[0] == 1


def test_a_position_over_one_point_two_slots_is_flagged_on_its_card(acct, mkt):
    ok, _ = buy_n(mkt, SYMS[0], 20)
    big, _ = buy_n(mkt, SYMS[1], 80)
    cards = {c["symbol"]: c for c in trade_advice.position_cards(mkt, "IN")["trades"]}
    slot = float(trades.get_account(mkt, "IN")["slot_size"])
    assert cards[SYMS[0]]["slot_ratio"] == pytest.approx(ok["entry_avg"] * 20 / slot, abs=1e-3)
    assert cards[SYMS[1]]["slot_ratio"] > 1.2 and cards[SYMS[1]]["over_slot"] is True
    assert cards[SYMS[0]]["over_slot"] is (cards[SYMS[0]]["slot_ratio"] > 1.2) and big["qty_bought"] == 80


# ----------------------------------------------------------------------------- B8 US sector names
def test_sic_codes_become_gics_like_names_and_indian_sectors_are_untouched():
    from jineeei.research import sic

    assert sic.sector_name("7372", "Services-Prepackaged Software") == "Information Technology"
    assert sic.sector_name("2834", "Pharmaceutical Preparations") == "Health Care"
    assert sic.sector_name("2810", "Industrial Inorganic Chemicals") == "Materials"
    assert sic.sector_name("6798", "Real Estate Investment Trusts") == "Real Estate"
    assert sic.sector_name("7311", "Services-Advertising") == "Communication Services"
    assert sic.sector_name("3674", "Semiconductors & Related Devices") == "Information Technology"
    assert sic.sector_name("4911", "Electric Services") == "Utilities" and sic.sector_name(None) is None and sic.sector_name("99") == "Other"
    assert sic.label("SIC 73", "Services-Prepackaged Software") == "Information Technology" and sic.label("SIC 28", "Pharmaceutical Preparations") == "Health Care"
    assert sic.label("Financial Services") == "Financial Services" and sic.label(None) is None  # an Indian sector text stays
    assert set(sic.GROUP.values()) <= {"Information Technology", "Health Care", "Financials", "Energy", "Industrials", "Consumer Discretionary",
                                      "Consumer Staples", "Materials", "Utilities", "Real Estate", "Communication Services", "Other"}


def test_stored_sic_sectors_are_rewritten_and_the_us_readers_show_names(mkt):
    from jineeei.research import sic

    us = [r[0] for r in mkt.execute("SELECT DISTINCT symbol FROM fundamentals WHERE market = 'US' LIMIT 2").fetchall()]
    assert us
    mkt.execute("UPDATE fundamentals SET sector = 'SIC 73', industry = 'Services-Prepackaged Software' WHERE market = 'US' AND symbol = %s", (us[0],))
    mkt.commit()
    assert trades.sector_of(mkt, "US", us[0]) == "Information Technology"  # readers convert even before the collector rewrites the row
    assert "Information Technology" in trades._sector_label(mkt, "US", us[0], "SIC 73")
    assert sic.fix_stored(mkt) >= 1
    assert mkt.execute("SELECT DISTINCT sector FROM fundamentals WHERE market = 'US' AND symbol = %s", (us[0],)).fetchall() == [("Information Technology",)]
    assert sic.fix_stored(mkt) == 0  # idempotent
    mkt.execute("UPDATE fundamentals SET sector = 'SIC 36' WHERE market = 'IN' AND symbol = 'IN001'")
    mkt.commit()
    assert trades.sector_of(mkt, "IN", "IN001") == "SIC 36"  # only the US feed has codes


# ----------------------------------------------------------------------------- B7 My Book log vs holdings, FD screens
def test_a_log_that_disagrees_with_groww_gets_an_opening_balance_and_the_return_is_rebuilt(acct, mkt):
    from jineeei.research import mybook

    px = close_of(mkt, SYMS[0], D(2026, 9, 1))
    h = trade_advice.add_holding(mkt, "IN", symbol=SYMS[0], qty=95, avg_price=px, buy_date=D(2026, 9, 1), added_on=D(2026, 9, 1))
    mybook.ensure_open_events(mkt, "IN")  # the log opens at 95
    before = mybook.book_curves(mkt, "IN")["levels"]["book"]
    mkt.execute("UPDATE holdings_existing SET qty = 30 WHERE id = %s", (h["id"],))  # Groww says 30 (65 left outside My Book)
    trades.audit(mkt, "holdings_existing", h["id"], "qty", 95, 30, "groww sync")
    mkt.commit()
    out = mybook.reconcile_log(mkt, "IN", CLOSE)
    assert [(o["symbol"], round(o["log"]), o["held"], o["delta"]) for o in out] == [(SYMS[0], 95, 30.0, -65.0)]
    assert mybook.log_net_qty(mkt, "IN", next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])) == pytest.approx(30)
    assert mybook.reconcile_log(mkt, "IN", CLOSE) == []  # idempotent
    assert mybook.reconcile_warnings(mkt, "IN", mybook.positions(mkt, "IN")) == []
    assert mybook.log_view(mkt, "IN") == []  # an opening balance is not a decision
    after = mybook.book_curves(mkt, "IN")["levels"]["book"]
    assert len(after) == len(before) and after.notna().sum() >= 2  # recomputed from the corrected positions, no break in the series
    ev = mkt.execute("SELECT event_date, qty, reason FROM mybook_events WHERE holding_id = %s AND system_view ? 'opening_balance'", (h["id"],)).fetchone()
    assert float(ev[1]) == -65 and "opening balance" in ev[2]


def test_the_compounder_screen_judges_growth_on_eight_quarters_and_debt_from_stored_finance_cost():
    import pandas as pd

    from jineeei.research import mybook_rules as R

    cfg = __import__("jineeei.research.mybook", fromlist=["load_config"]).load_config()
    pe = pd.date_range("2024-03-31", periods=8, freq="QE")
    q = pd.DataFrame({"period_end": pe, "revenue": [100, 100, 100, 100, 130, 130, 130, 130], "net_profit": [10, 10, 10, 10, 14, 14, 14, 14]})
    crit = {c["id"]: c for c in R.compounder_criteria(q, {}, 0.2, None, cfg, interest_share=0.02)}
    assert crit["growth"]["status"] == "pass" and "4 quarters" in crit["growth"]["text"] and "of the 8 wanted" in crit["growth"]["text"]
    assert crit["debt"]["status"] == "pass" and "Proxy from the stored quarters" in crit["debt"]["text"]
    assert R.compounder_criteria(q, {}, 0.2, None, cfg, interest_share=0.2)[2]["status"] == "fail"
    typed = {c["id"]: c for c in R.compounder_criteria(q, {"debt_equity": 0.9}, 0.2, None, cfg, interest_share=0.01)}
    assert typed["debt"]["status"] == "fail"  # a typed number always wins over the proxy
    none = {c["id"]: c for c in R.compounder_criteria(q, {}, 0.2, None, cfg)}
    assert none["debt"]["status"] == "unknown" and none["roe"]["status"] == "unknown" and "book value" in none["roe"]["text"]


def test_interest_share_reads_four_stored_quarters(mkt):
    from jineeei.research import mybook

    sym = SYMS[0]
    mkt.execute("DELETE FROM quarterly_results WHERE market = 'IN' AND symbol = %s", (sym,))
    for k, pe in enumerate([D(2025, 9, 30), D(2025, 12, 31), D(2026, 3, 31), D(2026, 6, 30)]):
        mkt.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, interest_expended, available_on, source) "
                    "VALUES ('IN',%s,%s,TRUE,100,10,3,%s,'t')", (sym, pe, pe + dt.timedelta(days=45)))
    mkt.commit()
    assert mybook.interest_share(mkt, "IN", sym, CLOSE) == pytest.approx(0.03)
    mkt.execute("UPDATE quarterly_results SET interest_expended = NULL WHERE symbol = %s AND period_end = %s", (sym, D(2026, 3, 31)))
    mkt.commit()
    assert mybook.interest_share(mkt, "IN", sym, CLOSE) is None
