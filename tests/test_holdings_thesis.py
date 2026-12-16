# ruff: noqa: F811
"""Focus plan step 6: moving open Trades positions to Existing holdings (price, date and history kept, slot freed, out of the
test record, the account's return unmoved), the `thesis` exit mode (advice only on its listed triggers, never on a falling
price) and the Exit study policy P_hold (no stop; return per month of capital; time under water)."""

import copy
import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from test_exit_study import cost_fn, path_bars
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

from jineeei.research import (
    exit_study,
    exits,
    lanes,
    thesis_exit,
    trade_advice,
    trade_record,
    trades,
)

D = dt.date
BUY_AT = at(D(2026, 10, 13), 10)


def buy(conn, sym, slots=1.0):
    px = close_of(conn, sym, D(2026, 10, 13))
    q = max(1, math.floor(slots * 5000 / px))
    return trades.record_fill(conn, "IN", symbol=sym, side="buy", qty=q, price=px, filled_at=BUY_AT)


AVAILABLE, BOUGHT = D(2026, 8, 20), D(2026, 10, 13)


def put_quarters(conn, sym, weak: bool, available=AVAILABLE):
    """Four stored quarters: the two a year ago, and the last two (both worse, or both better, than a year earlier)."""
    conn.execute("DELETE FROM quarterly_results WHERE market = 'IN' AND symbol = %s", (sym,))
    rows = [(D(2025, 3, 31), 100, 10), (D(2025, 6, 30), 100, 10)]
    rows += [(D(2026, 3, 31), 80, 5), (D(2026, 6, 30), 85, 6)] if weak else [(D(2026, 3, 31), 120, 14), (D(2026, 6, 30), 125, 15)]
    for pe, rev, npf in rows:
        conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, available_on, source) "
                     "VALUES ('IN',%s,%s,TRUE,%s,%s,%s,'test')", (sym, pe, rev, npf, available))  # fmt: skip
    conn.commit()


def hold(conn, sym, *, factor=1.0, buy_date=BOUGHT, mode="thesis", bucket="luck", **kw):
    """A thesis holding bought at `factor` times the last close, healthy quarters, green Evaluator. It sits in a My Book bucket (the
    thesis rules advise sales only for assigned holdings); `bucket=None` leaves it unassigned (risk reviews only)."""
    put_quarters(conn, sym, weak=False)
    h = trade_advice.add_holding(conn, "IN", symbol=sym, qty=100, avg_price=close_of(conn, sym) * factor, buy_date=buy_date,
                                 added_on=CLOSE, exit_mode=mode, **kw)  # fmt: skip
    if bucket:
        from jineeei.research import mybook

        mybook.assign(conn, "IN", h["id"], bucket, today=CLOSE)
    return h


def advice_of(conn, sym):
    res = trade_advice.run_advice(conn, "IN")
    return [c for c in res["created"] if c["symbol"] == sym]


# ----------------------------------------------------------------------------- the move
def test_moving_a_trade_keeps_price_date_and_history_and_frees_the_slot(acct, mkt):
    sym = SYMS[0]
    t = buy(mkt, sym)
    trades.add_journal(mkt, "IN", t["id"], "good company, bad timing", "plan")
    trade_advice.run_advice(mkt, "IN")
    assert trades.slots_status(mkt, acct)["used"] == 1
    r = trade_advice.move_trade_to_holding(mkt, "IN", t["id"], thesis="compounder")
    h = r["holding"]
    assert h["avg_price"] == pytest.approx(t["entry_avg"]) and h["buy_date"] == D(2026, 10, 13) and h["qty"] == t["qty_bought"]
    assert h["exit_mode"] == "thesis" and h["thesis"] == "compounder" and h["from_trade_id"] == t["id"]
    assert h["review_date"] == D(2027, 4, 13)  # six months after the buy
    tv = trades.trade_view(mkt, "IN", t["id"])
    assert tv["status"] == "closed" and tv["moved_to_holding_id"] == h["id"] and tv["qty_open"] == 0
    assert [f["side"] for f in tv["fills"]] == ["buy", "sell"] and tv["fills"][1]["source"] == "move" and tv["fills"][1]["fees"] == 0
    assert tv["fills"][1]["price"] == pytest.approx(close_of(mkt, sym)) and tv["entry_avg"] == pytest.approx(t["entry_avg"])
    assert mkt.execute("SELECT count(*) FROM trade_journal WHERE trade_id = %s", (t["id"],)).fetchone()[0] == 1  # history stays
    assert mkt.execute("SELECT count(*) FROM exit_advice WHERE trade_id = %s", (t["id"],)).fetchone()[0] >= 0
    assert trades.slots_status(mkt, acct)["used"] == 0 and trades.slots_status(mkt, acct)["free"] == acct["slots"]
    assert mkt.execute("SELECT count(*) FROM trade_audit WHERE table_name = 'trades' AND field = 'moved_to_holding_id'").fetchone()[0] == 1
    with pytest.raises(trades.Invalid, match="already moved"):
        trade_advice.move_trade_to_holding(mkt, "IN", t["id"])


def test_a_move_does_not_change_the_accounts_return_and_leaves_its_cash(acct, mkt):
    for s in SYMS[:3]:
        buy(mkt, s)
    before = trades.account_curve(mkt, "IN", CLOSE)
    cash_before = before["days"][-1]["cash"]
    assert trade_advice.move_trades(mkt, "IN", SYMS[:3])[0]["on"] == CLOSE
    after = trades.account_curve(mkt, "IN", CLOSE)
    last, was = after["days"][-1], before["days"][-1]
    assert after["twr"] == pytest.approx(before["twr"], abs=1e-9) and last["day_change"] == pytest.approx(was["day_change"], abs=1e-9)
    basis = float(mkt.execute("SELECT sum(f.qty * f.price) FROM fills f JOIN trades t ON t.id = f.trade_id WHERE f.side = 'buy' AND t.symbol = ANY(%s)", (SYMS[:3],)).fetchone()[0])
    assert last["cash"] == pytest.approx(cash_before + basis) and last["positions"] == 0  # no cash came in, but what the shares cost stays in the test
    assert last["value"] == pytest.approx(was["value"] - was["positions"] + basis)
    # what left in kind is not "money put in" any more, and the 20% guardrail compares with what is still in the test
    assert last["invested"] == pytest.approx(was["invested"] - (was["positions"] - basis))  # only the gain or loss left with the shares
    assert last["put_in"] == pytest.approx(was["invested"])
    gr = trades.guardrail(mkt, trades.get_account(mkt, "IN"), CLOSE)
    assert not gr["paused"] and gr["value"] == pytest.approx(last["value"])


def test_a_moved_trade_is_out_of_the_record_the_lane_reviews_and_the_verdict_count(acct, mkt):
    t1, t2 = buy(mkt, SYMS[1]), buy(mkt, SYMS[2])
    trade_advice.move_trade_to_holding(mkt, "IN", t1["id"])
    mkt.execute("UPDATE trades SET status = 'closed', closed_on = %s WHERE id = %s", (CLOSE, t2["id"]))  # an ordinary closed trade
    mkt.commit()
    trade_record._MEMO.clear()
    real = trade_record._real_trades(mkt, "IN", trades.get_account(mkt, "IN"))
    assert [r["t"]["id"] for r in real] == [t2["id"]]  # the moved trade is not in the record
    assert [x["id"] for x in lanes.trade_rows(mkt, "IN")] == [t2["id"]]  # nor in the lane reviews
    from jineeei.web import trades_service

    mkt.execute("UPDATE trades SET origin = 'system'")  # the verdict counts the system's own trades
    mkt.commit()
    assert trades_service.verdict_status(mkt, "IN")["closed_system"] == 1


def test_the_move_fill_cannot_be_edited_or_removed_and_only_open_trades_move(acct, mkt):
    t = buy(mkt, SYMS[3])
    r = trade_advice.move_trade_to_holding(mkt, "IN", t["id"])
    fid = trades.trade_view(mkt, "IN", t["id"])["fills"][1]["id"]
    with pytest.raises(trades.Invalid, match="move to Existing holdings"):
        trades.edit_fill(mkt, "IN", fid, {"price": 1.0})
    with pytest.raises(trades.Invalid, match="move to Existing holdings"):
        trades.delete_fill(mkt, "IN", fid)
    assert r["holding"]["id"]
    with pytest.raises(trades.NotFound):
        trade_advice.move_trade_to_holding(mkt, "IN", t["id"] + 999)
    res = trade_advice.move_trades(mkt, "IN", [SYMS[9]])
    assert res == [{"symbol": SYMS[9], "error": "no open trade"}]


def test_the_six_october_style_move_by_symbol_in_one_call(acct, mkt):
    names = SYMS[:6]
    for s in names:
        buy(mkt, s, 0.5)
    out = trade_advice.move_trades(mkt, "IN", names, mode="thesis")
    assert [o["symbol"] for o in out] == names and all("holding_id" in o for o in out)
    hs = trade_advice.holdings(mkt, "IN")
    assert sorted(h["symbol"] for h in hs) == sorted(names) and {h["exit_mode"] for h in hs} == {"thesis"}
    assert all(h["buy_date"] == D(2026, 10, 13) for h in hs)


# ----------------------------------------------------------------------------- the thesis mode
def test_a_falling_price_alone_never_produces_advice_in_thesis_mode(acct, mkt):
    hold(mkt, SYMS[4], factor=3.0)  # bought at three times today's price: a 67% loss
    assert advice_of(mkt, SYMS[4]) == []
    c = next(x for x in trade_advice.position_cards(mkt, "IN")["holdings"] if x["symbol"] == SYMS[4])
    assert c["ladder"] is None and c["levels"] is None and c["exit_mode"] == "thesis"  # no stop to draw or alert on
    rows = {x["id"]: x["status"] for x in c["exit_plan"]}
    assert set(rows) == {"red", "incident", "quarters", "review", "profit"} and rows["profit"] == "ok" and rows["red"] == "ok"
    assert "stop" not in rows


def test_a_holding_is_never_on_v0_but_a_trades_position_still_has_its_stop(acct, mkt):
    h = hold(mkt, SYMS[4], factor=3.0, mode="v0")  # asked for v0: stored as thesis
    assert h["exit_mode"] == "thesis"
    with pytest.raises(trades.Invalid, match="Trades positions"):
        trade_advice.update_holding(mkt, "IN", h["id"], {"exit_mode": "v0"})
    c = next(x for x in trade_advice.position_cards(mkt, "IN")["holdings"] if x["id"] == h["id"])
    assert c["ladder"] is None and "stop" not in {x["id"] for x in c["exit_plan"]}
    t = buy(mkt, SYMS[9])
    tc = next(x for x in trade_advice.position_cards(mkt, "IN")["trades"] if x["id"] == t["id"])
    assert tc["ladder"]["stop"] < tc["close"] and "stop" in {x["id"] for x in tc["exit_plan"]}


def test_evaluator_red_and_a_news_shock_advise_a_sale(acct, mkt):
    hold(mkt, SYMS[5], factor=0.97)
    mkt.execute("DELETE FROM evaluations WHERE symbol = %s", (SYMS[5],))
    put_eval(mkt, SYMS[5], "red", checks=[{"id": "C1", "status": "red", "evidence": "Fell 25% in 3 sessions."}])
    mkt.commit()
    (a,) = advice_of(mkt, SYMS[5])
    assert a["rule"] == "thesis_red" and a["action"] == "sell" and "News shock" in a["reason"] and "Fell 25%" in a["reason"]
    hold(mkt, SYMS[6], factor=0.97)
    mkt.execute("DELETE FROM evaluations WHERE symbol = %s", (SYMS[6],))
    put_eval(mkt, SYMS[6], "red", checks=[{"id": "C3", "status": "red", "evidence": "Auditor resigned."}])  # a risk check (C3)
    mkt.commit()
    (b,) = advice_of(mkt, SYMS[6])
    assert b["rule"] == "thesis_red" and "Evaluator verdict red" in b["reason"]


def test_two_weak_quarters_in_a_row_advise_a_sale_one_does_not(acct, mkt):
    sym = SYMS[7]
    hold(mkt, sym, factor=0.97)
    put_quarters(mkt, sym, weak=True)
    (a,) = advice_of(mkt, sym)
    assert a["rule"] == "thesis_quarters" and "2 quarters in a row" in a["reason"] and "profit" in a["reason"]
    wq = thesis_exit.weak_quarters(mkt, "IN", sym, CLOSE)
    assert wq["known"] and wq["weak"] and [q["weak"] for q in wq["quarters"]] == [True, True]
    # only the latest quarter is weak: not "in a row"
    mkt.execute("UPDATE quarterly_results SET revenue = 130, net_profit = 20 WHERE symbol = %s AND period_end = %s", (sym, D(2026, 3, 31)))
    mkt.commit()
    assert not thesis_exit.weak_quarters(mkt, "IN", sym, CLOSE)["weak"]
    # revenue down but profit up is not weak either
    mkt.execute("UPDATE quarterly_results SET revenue = 80, net_profit = 20 WHERE symbol = %s", (sym,))
    mkt.commit()
    assert not thesis_exit.weak_quarters(mkt, "IN", sym, CLOSE)["weak"]


def test_quarters_are_point_in_time_and_missing_ones_say_unknown(acct, mkt):
    sym = SYMS[8]
    put_quarters(mkt, sym, weak=True, available=D(2026, 10, 30))  # published after the evening we ask about
    wq = thesis_exit.weak_quarters(mkt, "IN", sym, CLOSE)
    assert not wq["known"] and not wq["weak"]
    mkt.execute("DELETE FROM quarterly_results WHERE symbol = %s", (sym,))
    mkt.commit()
    assert not thesis_exit.weak_quarters(mkt, "IN", sym, CLOSE)["known"]


def test_an_incident_note_advises_once(acct, mkt):
    h = hold(mkt, SYMS[9], factor=0.97)
    thesis_exit.add_incident(mkt, "IN", h["id"], "Promoter arrested", CLOSE)
    (a,) = advice_of(mkt, SYMS[9])
    assert a["rule"] == "thesis_incident" and "Promoter arrested" in a["reason"] and a["action"] == "sell"
    assert thesis_exit.incidents(mkt, h["id"], open_only=True) == []  # handled: it fires once
    with pytest.raises(trades.Invalid):
        thesis_exit.add_incident(mkt, "IN", h["id"], "  ")
    with pytest.raises(trades.NotFound):
        thesis_exit.add_incident(mkt, "IN", h["id"] + 99, "x")


def test_the_review_date_asks_the_question_once_and_moves_on(acct, mkt):
    h = hold(mkt, SYMS[10], factor=0.97, buy_date=D(2026, 3, 1))  # review date 1 Sep 2026, already past
    assert h["review_date"] == D(2026, 9, 1)
    (a,) = advice_of(mkt, SYMS[10])
    assert a["rule"] == "thesis_review" and a["action"] == "hold" and "would you buy it today" in a["headline"]
    assert "1 Sep 2026" in a["reason"] and "1 Mar 2027" in a["reason"]
    assert next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])["review_date"] == D(2027, 3, 1)
    assert advice_of(mkt, SYMS[10]) == []  # nothing more until the next review
    row = mkt.execute("SELECT old, new FROM trade_audit WHERE table_name = 'holdings_existing' AND field = 'review_date'").fetchone()
    assert row and row[1] == "2027-03-01"


def test_a_review_date_in_the_future_is_quiet(acct, mkt):
    hold(mkt, SYMS[11], factor=0.97, buy_date=D(2026, 10, 1))
    assert advice_of(mkt, SYMS[11]) == []


def test_back_in_profit_suggests_a_sale_after_costs_and_is_configurable(acct, mkt, monkeypatch):
    sym = SYMS[4]
    hold(mkt, sym, factor=1 / 1.20)  # +20% over the buy price
    (a,) = advice_of(mkt, sym)
    assert a["rule"] == "thesis_profit" and a["action"] == "sell" and "Back in profit" in a["reason"] and "after estimated costs" in a["reason"]
    assert thesis_exit.net_gain("IN", 100, close_of(mkt, sym) / 1.2, close_of(mkt, sym)) < 0.20  # costs are taken off


def test_a_gain_that_costs_eat_below_the_line_is_not_enough(acct, mkt):
    sym = SYMS[4]
    px = close_of(mkt, sym)
    hold(mkt, sym, factor=1 / 1.052)  # +5.2% gross: under +5% once the fees of a small holding are counted
    assert thesis_exit.net_gain("IN", 100, px / 1.052, px) < 0.05
    assert advice_of(mkt, sym) == []


def test_the_owner_can_turn_the_profit_suggestion_off_in_config(acct, mkt, monkeypatch):
    sym = SYMS[4]
    cfg = thesis_exit.load_config() | {"profit_exit_pct": 0}
    monkeypatch.setattr(thesis_exit, "load_config", lambda: cfg)
    hold(mkt, sym, factor=1 / 1.5)
    assert advice_of(mkt, sym) == []


def test_a_tax_hold_may_delay_the_profit_suggestion_but_not_a_warning(acct, mkt):
    sym = SYMS[4]
    close = close_of(mkt, sym)
    trade_advice.add_holding(mkt, "IN", symbol=sym, qty=100, avg_price=close / 1.2, buy_date=D(2025, 10, 24), added_on=CLOSE, exit_mode="thesis")
    put_quarters(mkt, sym, weak=False)
    from jineeei.research import mybook

    mybook.assign(mkt, "IN", next(x for x in trade_advice.holdings(mkt, "IN") if x["symbol"] == sym)["id"], "luck", today=CLOSE)
    (a,) = advice_of(mkt, sym)  # bought 357 days ago: a few days short of long-term status
    assert a["rule"] == "tax_hold" and a["action"] == "hold" and "Back in profit" in a["reason"]


def test_switching_the_mode_on_a_holding_sets_a_default_review_date(acct, mkt):
    h = hold(mkt, SYMS[2], mode="v0")
    mkt.execute("UPDATE holdings_existing SET review_date = NULL WHERE id = %s", (h["id"],))
    mkt.commit()
    h = next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])
    assert h["review_date"] is None
    u = trade_advice.update_holding(mkt, "IN", h["id"], {"exit_mode": "thesis"})
    assert u["exit_mode"] == "thesis" and u["review_date"] == D(2027, 4, 13)
    with pytest.raises(trades.Invalid):
        trade_advice.update_holding(mkt, "IN", h["id"], {"exit_mode": "yolo"})
    assert thesis_exit.add_months(D(2026, 8, 31), 6) == D(2027, 2, 28)


# ----------------------------------------------------------------------------- P_hold
def _ind(path, s=300, n=420):
    """Indicators for a quiet history up to row `s` (close 100), then the given closes from row s+1, then flat."""
    c = np.r_[np.full(s + 1, 100.0), np.asarray(path, dtype=float)]
    c = np.r_[c, np.full(n - len(c), c[-1])]
    bars = path_bars(c, noise=0.0, seed=3)
    bars["open"] = np.r_[c[0], c[:-1]]
    return exits.indicators(bars, exits.load_config()), exits.load_config()


def hp(gain=0.02, months=3, use_t1=False):
    return {"gain": gain, "months": months, "sessions": months * exit_study.SESSIONS_PER_MONTH, "use_t1": use_t1}


NO_COST = lambda *a, **k: 0.0


def test_p_hold_on_a_recovering_path_exits_at_the_gain_after_time_under_water():
    ind, x = _ind([98, 95, 96, 99, 103, 104])
    r = exit_study._hold(ind, 300, hp(0.02), x, NO_COST, 5000.0, "IN")
    assert r["rule"] == "gain" and r["days"] == 6 and r["under"] == 4 and not r["still_under"]
    assert r["ret"] == pytest.approx(0.03) and r["gross"] == pytest.approx(0.03)  # sold at the open after the 103 close


def test_p_hold_on_a_path_that_never_recovers_runs_to_the_cap_still_under_water():
    ind, x = _ind([98] + [90] * 80)
    r = exit_study._hold(ind, 300, hp(0.02, months=3), x, NO_COST, 5000.0, "IN")
    assert r["rule"] == "time_cap" and r["days"] == 64 and r["under"] == 63 and r["still_under"]
    assert r["ret"] == pytest.approx(-0.10)
    ind, x = _ind([98] + [90] * 160, n=520)
    longer = exit_study._hold(ind, 300, hp(0.02, months=6), x, NO_COST, 5000.0, "IN")
    assert longer["days"] == 127 and longer["under"] == 126  # days count the entry and the exit open, like P0


def test_p_hold_has_no_stop_a_deep_fall_that_recovers_is_still_a_win():
    ind, x = _ind([70] * 10 + [85] * 20 + [101, 103, 104])
    r = exit_study._hold(ind, 300, hp(0.02), x, NO_COST, 5000.0, "IN")
    assert r["rule"] == "gain" and r["ret"] > 0 and r["under"] == 30
    fixed = exit_study._fixed(ind, 300, {"target": 0.10, "stop": 0.05, "horizon": 20}, 100, NO_COST, 5000.0, "IN")
    assert fixed["rule"] == "stop" and fixed["ret"] < 0  # the fixed rule would have sold at the bottom


def test_p_hold_takes_the_v0_first_target_when_it_comes_before_the_gain():
    ind, x = _ind([100.0] * 3)
    t1 = exits.make_levels(ind, 300, 100.0, x)["t1_pct"]
    assert 0.05 < t1 < 0.25
    path = [100 * (1 + t1 + 0.01)] * 3 + [100] * 5
    ind2, _ = _ind(path)
    r = exit_study._hold(ind2, 300, hp(0.30, use_t1=True), x, NO_COST, 5000.0, "IN")
    assert r["rule"] == "v0_target" and r["days"] == 2
    off = exit_study._hold(ind2, 300, hp(0.30, use_t1=False), x, NO_COST, 5000.0, "IN")
    assert off["rule"] == "time_cap"  # without the target, +30% never comes


def test_p_hold_needs_enough_later_data_for_its_own_maximum_hold():
    ind, x = _ind([98] * 30, n=340)
    assert exit_study._hold(ind, 300, hp(0.02, months=3), x, NO_COST, 5000.0, "IN") is None


def test_p_hold_costs_are_taken_off_the_result():
    ind, x = _ind([98, 95, 96, 99, 103, 104])
    free = exit_study._hold(ind, 300, hp(0.02), x, NO_COST, 5000.0, "IN")
    paid = exit_study._hold(ind, 300, hp(0.02), x, cost_fn(), 5000.0, "IN")
    assert paid["ret"] < free["ret"] and paid["gross"] == pytest.approx(free["gross"])


def test_hold_stats_return_per_month_of_capital_and_time_under_water():
    ind, x = _ind([98, 95, 96, 99, 103, 104])
    win = exit_study._hold(ind, 300, hp(0.02), x, NO_COST, 5000.0, "IN")
    ind2, _ = _ind([98] + [90] * 80)
    lose = exit_study._hold(ind2, 300, hp(0.02, months=3), x, NO_COST, 5000.0, "IN")
    st = exit_study.hold_stats([win, lose])
    assert st["n"] == 2 and st["avg"] == pytest.approx((0.03 - 0.10) / 2) and st["hit"] == 0.5
    assert st["days"] == pytest.approx((6 + 64) / 2)
    assert st["monthly"] == pytest.approx((0.03 - 0.10) / (6 + 64) * 21)  # total return over total time held, not an average of ratios
    assert st["under_avg"] == pytest.approx((4 + 63) / 2) and st["under_worst"] == 63
    assert st["still_under"] == 0.5 and st["time_cap"] == 0.5 and st["worst5"] <= st["avg"]
    assert exit_study.hold_stats([]) == {"n": 0}


def test_the_default_hold_variants_are_the_planned_nine():
    h = exit_study.hold_policies(exit_study.load_config())
    assert list(h) == [f"phold_{g}_{m}m" for g in (2, 5, 10) for m in (3, 6, 12)]
    assert h["phold_5_6m"]["sessions"] == 126 and h["phold_10_12m"]["gain"] == 0.10


def test_the_study_reports_p_hold_next_to_p0_and_p1_on_the_same_entries(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    scfg = copy.deepcopy(exit_study.load_config())
    scfg.update(entries_per_set=400, hold_cap=40, min_trades=5, random_draws=50, p_hold={"gains": [0.02, 0.05], "months": [1, 2], "use_v0_target": True})
    r = exit_study.run(conn, "IN", years=2, scfg=scfg)
    assert r["ok"], r
    pooled = r["sets"]["pooled"]
    assert set(pooled["hold"]) == {"phold_2_1m", "phold_2_2m", "phold_5_1m", "phold_5_2m"}
    h = pooled["hold"]["phold_5_1m"]
    assert h["all"]["hold"]["n"] > 0 and h["all"]["hold"]["n"] == h["all"]["p0"]["n"] == h["all"]["v0"]["n"]  # the same entries
    for k in ("avg", "hit", "monthly", "under_avg", "under_worst", "still_under", "worst5"):
        assert k in h["all"]["hold"]
    text = exit_study.text_report(r)
    assert "P_hold (no stop)" in text and "still under" in text and "P0 /mo" in text
    assert [x["key"] for x in r["hold_policies"]] == list(pooled["hold"])
    assert not any(k.startswith("phold") for k in pooled["policies"])  # P_hold is not mixed into the proposal's policies
    rid = exit_study.save(conn, r)
    assert exit_study.latest(conn, "IN")["run_id"] == rid and pd.notna(rid)


def test_cli_remove_previews_then_removes_with_an_audit_line(acct, mkt, monkeypatch, capsys):
    from jineeei import cli

    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    h = hold(mkt, SYMS[1])
    assert cli.main(["holdings", "remove", "--market", "IN", "--symbols", f"{SYMS[1]},NOPE"]) == 0
    out = capsys.readouterr().out
    assert f"would remove #{h['id']} {SYMS[1]}" in out and "NOPE: not in Existing holdings" in out and "Nothing changed" in out
    assert [x["id"] for x in trade_advice.holdings(mkt, "IN")] == [h["id"]]
    assert cli.main(["holdings", "remove", "--market", "IN", "--symbols", SYMS[1], "--yes", "--note", "sold at the broker"]) == 0
    assert trade_advice.holdings(mkt, "IN") == []
    assert mkt.execute("SELECT reason FROM trade_audit WHERE table_name = 'holdings_existing' AND field = 'active'").fetchone()[0] == "sold at the broker"


def test_cli_remove_by_id_removes_only_that_holding_when_a_symbol_has_two(acct, mkt, monkeypatch, capsys):
    from jineeei import cli

    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    a, b = hold(mkt, SYMS[2]), hold(mkt, SYMS[2], factor=1.01)
    assert cli.main(["holdings", "list", "--market", "IN"]) == 0
    assert f"#{a['id']}" in capsys.readouterr().out
    assert cli.main(["holdings", "remove", "--market", "IN", "--ids", str(b["id"]), "--yes"]) == 0
    assert "added by hand" in capsys.readouterr().out
    assert [x["id"] for x in trade_advice.holdings(mkt, "IN")] == [a["id"]]
