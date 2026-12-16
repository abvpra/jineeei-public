# ruff: noqa: F811
"""Advice UX (12 Nov 2026): one decision per stock row. The resolver (research/resolver.py) turns the rules, the exit engine in
charge and the other engine's view into one action: SELL / SELL IF / HOLD / ADD / BUY / WAIT, with one line and a short why."""

import copy
import datetime as dt

import pytest
from test_holdings_thesis import hold, put_quarters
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

from jineeei.research import resolver, trade_advice, trade_messages, trades

D = dt.date
CFG = resolver.load_config()


def advice(rule, qty=90, id_=1, on="2026-10-16", left=None):
    return {"id": id_, "rule": rule, "action": "sell", "qty": qty, "qty_left": left if left is not None else qty, "advice_date": on,
            "headline": f"Sell {qty}", "reason": "r", "state": "new"}  # fmt: skip


def row(rid, status="ok", level=None, name=None, evidence="e"):
    return {"id": rid, "name": name or rid, "status": status, "evidence": evidence, "level": level}


def card(engine="v0", **kw):
    c = {"kind": "holding", "id": 7, "symbol": "ABC", "qty": 90.0, "entry": 62.28, "close": 68.30, "pnl_pct": 68.30 / 62.28 - 1, "value": 90 * 68.30,
         "close_date": "2026-10-16", "engine": engine, "pending": [], "history": [], "exit_plan": [], "ladder": None, "next_results": None,
         "exit_mode": "thesis" if engine == "thesis" else "v0", "review_date": None}  # fmt: skip
    if engine != "thesis":
        c["ladder"] = {"stop": 58.0, "entry": 62.28, "t1": 72.0, "trail": None, "disaster": 56.0, "best_close": 68.3, "t1_hit": False}
    return c | kw


def decide(c, **kw):
    return resolver.resolve_position(c, CFG, portfolio=kw.pop("portfolio", 100000.0))


# ----------------------------------------------------------------------------- priority inside an engine
@pytest.mark.parametrize("engine,rules,winner", [
    ("v0", ["t1", "stop", "results"], "stop"),
    ("v0", ["max_hold", "dead_money", "t1"], "t1"),
    ("v0", ["exhaustion", "red", "stop"], "red"),
    ("v0", ["trail", "results"], "trail"),
    ("p_hold", ["t1", "results"], "results"),
    ("p_hold", ["max_hold", "t1", "red"], "red"),
    ("p0", ["max_hold", "t1", "stop"], "stop"),
    ("thesis", ["thesis_profit", "thesis_quarters"], "thesis_quarters"),
    ("thesis", ["thesis_profit", "thesis_incident", "thesis_quarters"], "thesis_incident"),
    ("thesis", ["thesis_quarters", "thesis_red", "thesis_profit"], "thesis_red"),
])  # fmt: skip
def test_the_best_ranked_rule_of_the_engine_in_charge_wins(engine, rules, winner):
    c = card(engine, pending=[advice(r, id_=i + 1) for i, r in enumerate(rules)])
    d = decide(c)
    assert d["action"] == "SELL" and d["rule"] == winner and d["engine"] == engine and d["source"] == "advice"
    assert d["advice_id"] == rules.index(winner) + 1


def test_an_unknown_rule_ranks_last_and_a_tie_takes_the_newest_advice():
    d = decide(card(pending=[advice("mystery", id_=1), advice("max_hold", id_=2)]))
    assert d["rule"] == "max_hold"
    d = decide(card(pending=[advice("stop", id_=1, on="2026-10-14"), advice("stop", id_=2, on="2026-10-16")]))
    assert d["advice_id"] == 2


def test_the_priority_is_config(monkeypatch):
    cfg = copy.deepcopy(CFG)
    cfg["priority"]["v0"] = ["t1", "stop"]
    c = card(pending=[advice("stop", id_=1), advice("t1", id_=2)])
    assert resolver.resolve_position(c, cfg)["rule"] == "t1" and resolver.resolve_position(c, CFG)["rule"] == "stop"


def test_hold_type_advice_is_never_a_sell():
    c = card(pending=[{**advice("t1_trail"), "action": "hold"}])
    assert decide(c)["action"] == "HOLD"


# ----------------------------------------------------------------------------- one action per row, and its words
def test_every_card_gets_exactly_one_action_with_a_line_and_a_why():
    cases = [card(), card(pending=[advice("stop")]), card("thesis"), card("p_hold", ladder={**card()["ladder"], "stop": None}),
             card(ladder=None), card(suggest={"kind": "add", "why": ["Algo"]}), card(suggest={"kind": "late", "why": ["Algo"]})]  # fmt: skip
    for c in cases:
        d = decide(c)
        assert d["action"] in resolver.ACTIONS and d["label"] == resolver.LABEL[d["action"]] and d["tone"] in {"red", "green", "grey", "amber"}
        assert d["line"].split()[0] == d["label"].split()[0] and d["why"]
    out = resolver.attach({"trades": [card(kind="trade", id=1)], "holdings": [card(), card("thesis", id=8)]})
    assert all(isinstance(c["decision"]["action"], str) for c in out["trades"] + out["holdings"])


def test_sell_line_names_quantity_price_and_profit():
    d = decide(card(pending=[advice("t1", 90)]))
    assert d["line"] == "SELL 90 at open (~68.30, +9.7%)" and d["tone"] == "red" and d["qty"] == 90 and d["price"] == 68.30
    d = decide(card(pending=[advice("t1", 45)]))
    assert d["line"] == "SELL 45 of 90 at open (~68.30, +9.7%)"
    d = decide(card(pending=[advice("t1", 90, left=30)]))  # partly sold already: what is left
    assert d["qty"] == 30 and d["line"].startswith("SELL 30 of 90 at open")
    loss = decide(card(close=55.0, pnl_pct=55.0 / 62.28 - 1, pending=[advice("stop")]))
    assert loss["line"] == "SELL 90 at open (~55.00, -11.7%)" and "stop" in loss["why"]


def test_sell_if_is_a_stop_or_trail_close_under_the_price_and_not_hit(monkeypatch):
    c = card(ladder={**card()["ladder"], "stop": 66.5})  # 2.7% under the close
    d = decide(c)
    assert d["action"] == "SELL_IF" and d["line"] == "SELL IF closes below 66.50" and d["tone"] == "amber" and d["level"] == 66.5
    assert decide(card(ladder={**card()["ladder"], "stop": 60.0}))["action"] == "HOLD"  # 12% away
    trail = decide(card(ladder={**card()["ladder"], "stop": 55.0, "trail": 67.0, "t1_hit": True}))
    assert trail["action"] == "SELL_IF" and trail["line"] == "SELL IF closes below 67.00" and trail["rule"] == "trail"
    cfg = copy.deepcopy(CFG)
    cfg["sell_if"]["near_pct"] = 0.20
    assert resolver.resolve_position(card(), cfg, portfolio=1e5)["action"] == "SELL_IF"  # the threshold is config


def test_thesis_and_p_hold_have_no_price_stop_so_never_sell_if():
    assert decide(card("thesis"))["action"] == "HOLD"
    assert decide(card("p_hold", ladder={**card()["ladder"], "stop": None, "disaster": None}))["action"] == "HOLD"


def test_hold_line_shows_stop_target_and_review_date():
    d = decide(card(next_results="2026-11-18"))
    assert d["line"] == "HOLD · stop 58.00 · target 72.00 · results 18 Nov" and d["tone"] == "grey" and d["recheck"] == "2026-11-18"
    d = decide(card("thesis", review_date="2026-12-14", thesis_target=120.0))
    assert d["line"] == "HOLD · target 120.00 · review 14 Dec" and "58.00" not in d["line"]
    d = decide(card(ladder={**card()["ladder"], "trail": 66.0, "t1_hit": True}, history=[]))
    assert d["line"].startswith("HOLD · trail 66.00") and "target" not in d["line"]


def test_todays_hold_advice_is_the_why():
    h = {"id": 3, "advice_date": "2026-10-16", "rule": "tax_hold", "action": "hold", "headline": "Held for long-term tax until 5 Nov", "state": "info"}
    assert decide(card(history=[h]))["why"] == "Held for long-term tax until 5 Nov"


def test_a_position_with_no_plan_yet_waits_for_the_next_session():
    d = decide(card(ladder=None, next_session="2026-10-19"))
    assert d["action"] == "WAIT" and d["line"] == "WAIT · re-check Mon 19 Oct" and d["recheck"] == "2026-10-19" and d["tone"] == "amber"
    assert decide(card(ladder=None))["recheck"] == "2026-10-19"  # no calendar: the next weekday


def test_add_needs_a_research_list_the_weight_room_and_not_late():
    sg = {"kind": "add", "why": ["Algo", "AI ranking #2"]}
    c = card(suggest=sg)  # value 6,147 of 100,000: 6.1%; room to 20%: x = (20,000 - 6,147) / 0.8 = 17,316 -> 253 shares at 68.30
    d = decide(c)
    assert d["action"] == "ADD" and d["line"] == "ADD up to 253 below 68.98" and d["tone"] == "green" and "Algo" in d["why"]
    over = decide(card(suggest=sg), portfolio=20000.0)  # 31% of the positions: over the 20% cap
    assert over["action"] == "HOLD" and "cap" in over["why"] and "31%" in over["why"]
    late = decide(card(suggest={"kind": "late", "why": ["Algo"]}))
    assert late["action"] == "HOLD" and "Late" in late["why"]
    assert decide(card(suggest=sg, pending=[advice("stop")]))["action"] == "SELL"  # a sale always outranks an add
    cfg = copy.deepcopy(CFG)
    cfg["add"]["max_weight"] = 0.05
    assert resolver.resolve_position(card(suggest=sg), cfg, portfolio=1e5)["action"] == "HOLD"  # the cap is config


def test_an_ignored_or_done_advice_does_not_come_back_as_a_sale():
    hit = [row("stop", "hit", 70.0, evidence="68.30 is under the stop 70.00")]
    ignored = {"id": 5, "advice_date": "2026-10-16", "rule": "stop", "action": "sell", "state": "ignored", "headline": "Sell"}
    d = decide(card(exit_plan=hit, history=[ignored], ladder={**card()["ladder"], "stop": 70.0}))
    assert d["action"] != "SELL"
    # the engine has not spoken for this close yet: the plan says the rule is hit, so say so (and never twice)
    d = decide(card(exit_plan=hit, ladder={**card()["ladder"], "stop": 70.0}))
    assert d["action"] == "SELL" and d["source"] == "plan" and d["advice_id"] is None and d["qty"] == 90 and d["rule"] == "stop"
    old = {**ignored, "advice_date": "2026-10-09"}  # an older advice does not mean the engine answered this close
    assert decide(card(exit_plan=hit, history=[old]))["source"] == "plan"


# ----------------------------------------------------------------------------- popup data
def test_the_popup_data_has_every_rule_the_other_engine_and_the_history():
    plan = [row("red"), row("stop", "near", 66.5, "Stop", "66.50 · 2.7% below the close"), row("t1", "ok", 72.0, "First target")]
    other = {"engine": "thesis", "ladder": None, "rows": [row("red"), row("review", "near", name="Review date", evidence="14 Dec 2026 (20 days)")]}
    hist = [{"id": 1, "advice_date": D(2026, 10, 9), "rule": "t1", "name": "First target", "action": "sell", "qty": 40, "qty_done": 40, "headline": "Sell 40",
             "state": "done", "reason": "x"}]  # fmt: skip
    d = decide(card(exit_plan=plan, other_plan=other, history=hist, pending=[advice("stop", id_=9)]))
    assert d["action"] == "SELL" and d["advice_id"] == 9
    by = {r["id"]: r for r in d["rules"]}
    assert set(by) == {"red", "stop", "t1"} and by["stop"]["deciding"] and not by["t1"]["deciding"]
    assert by["stop"]["distance"] == pytest.approx(66.5 / 68.30 - 1) and by["red"]["distance"] is None and by["stop"]["status"] == "near"
    assert d["other"]["engine"] == "thesis" and d["other"]["status"] == "near" and "Review date" in d["other"]["text"] and len(d["other"]["rows"]) == 2
    assert d["history"][0]["state"] == "done" and d["history"][0]["advice_date"] == "2026-10-09"
    assert d["engine"] == "v0" and d["qty_open"] == 90 and d["pnl_pct"] == pytest.approx(68.30 / 62.28 - 1)
    # the other engine never changes the action
    hit_other = {"engine": "thesis", "rows": [row("red", "hit", evidence="Evaluator red")]}
    assert decide(card(other_plan=hit_other))["action"] == "HOLD" and decide(card(other_plan=hit_other))["other"]["status"] == "hit"


# ----------------------------------------------------------------------------- buy-day candidates and the Swing desk
def cand(**kw):
    return {"symbol": "XYZ", "rank": 2, "close": 68.30, "qty": 12.0, "in_top": True, "excluded": None, "excluded_kind": None, "held": None, "sector_skip": None,
            "entry": None, "timing": {"stage": "early", "action": "buy_open"}} | kw  # fmt: skip


def test_a_candidate_is_buy_with_a_limit_or_at_the_open_else_wait_with_the_reason():
    d = resolver.resolve_candidate(cand(entry={"limit": 66.0, "valid_sessions": 3, "expires": "2026-10-21"}), CFG, recheck="2026-10-19")
    assert d["action"] == "BUY" and d["line"] == "BUY 12 at limit 66.00 · valid till Wed 21 Oct" and d["tone"] == "green" and d["valid_till"] == "2026-10-21"
    d = resolver.resolve_candidate(cand(), CFG)
    assert d["line"] == "BUY 12 at open (~68.30)"
    d = resolver.resolve_candidate(cand(excluded="stage Falling: falling knife, not bought", excluded_kind="stage"), CFG, recheck="2026-10-22")
    assert d["action"] == "WAIT" and d["line"] == "WAIT · re-check Thu 22 Oct" and d["why"].startswith("Stage Falling") and d["tone"] == "amber"
    d = resolver.resolve_candidate(cand(in_top=False, rank=9), CFG, top_n=5)
    assert d["action"] == "WAIT" and "9" in d["why"] and "5" in d["why"]
    assert resolver.resolve_candidate(cand(held="slot"), CFG)["action"] == "WAIT"
    assert resolver.resolve_candidate(cand(timing={"stage": "falling", "action": "knife"}), CFG)["action"] == "WAIT"
    full = {"stage": "late", "hint": {"action": "skip", "text": "Skip: it has already run"}}  # the full chip, as the list stores it
    d = resolver.resolve_candidate(cand(timing=full), CFG)
    assert d["action"] == "WAIT" and d["why"] == "Stage Late: it has already run."


def test_a_swing_row_is_one_action():
    def w(sig, **kw):
        return {"symbol": "S", "ref_price": 100.0, "stop": None, "signal": {"signal": sig, "reason": "why", "price": 107.0, "trigger_price": 105.0, "as_of": "2026-10-16", "warnings": []} | kw}  # fmt: skip

    d = resolver.resolve_swing(w("sell"), CFG)
    assert d["action"] == "SELL" and d["line"] == "SELL at open (~107.00, +7.0% on the last buy)"
    assert resolver.resolve_swing(w("stop"), CFG)["action"] == "SELL" and resolver.resolve_swing(w("time"), CFG)["action"] == "SELL"
    assert resolver.resolve_swing(w("buy"), CFG)["line"] == "BUY at open (~107.00)"
    assert resolver.resolve_swing(w("hold"), CFG)["line"] == "HOLD · target 105.00"
    d = resolver.resolve_swing(w("wait"), CFG)
    assert d["action"] == "WAIT" and d["line"] == "WAIT · re-check Mon 19 Oct"
    assert resolver.resolve_swing(w("break_down"), CFG)["action"] == "WAIT" and resolver.resolve_swing(w("break_up"), CFG)["action"] == "WAIT"
    d = resolver.resolve_swing(w("wait", warnings=["results on 18 Oct (1 sessions)"]), CFG)
    assert "⚠ results on 18 Oct" in d["why"]
    assert resolver.resolve_swing({"symbol": "S", "signal": None}, CFG)["action"] == "WAIT"


# ----------------------------------------------------------------------------- the real cards (database)
def _holding(mkt, sym, mode, checks, verdict="green"):
    """A holding of the engine `mode`; a v0 plan starts the evening after the holding was added, so it was added earlier."""
    if mode == "thesis":
        hold(mkt, sym, factor=0.97, mode=mode)
    else:
        put_quarters(mkt, sym, weak=False)
        trade_advice.add_holding(mkt, "IN", symbol=sym, qty=100, avg_price=close_of(mkt, sym) * 0.97, buy_date=D(2026, 10, 1),
                                 added_on=D(2026, 10, 9), exit_mode="v0")
    mkt.execute("DELETE FROM evaluations WHERE symbol = %s", (sym,))
    put_eval(mkt, sym, "red" if checks else verdict, checks=checks)
    mkt.commit()


def _cards(mkt):
    return trade_advice.position_cards(mkt, "IN")


def test_the_same_falling_stock_sells_on_its_stop_as_a_trade_and_holds_as_a_holding(acct, mkt):
    a, b = SYMS[3], SYMS[4]
    px = close_of(mkt, a, D(2026, 10, 13))
    t = trades.record_fill(mkt, "IN", symbol=a, side="buy", qty=3, price=px * 1.5, filled_at=at(D(2026, 10, 13)), fees=0)  # bought 1.5x the close: far under its stop
    _holding(mkt, b, "thesis", [])
    mkt.execute("UPDATE holdings_existing SET avg_price = %s WHERE symbol = %s", (close_of(mkt, b) * 1.5, b))
    mkt.commit()
    trade_advice.run_advice(mkt, "IN")
    cards = _cards(mkt)
    tr = next(c for c in cards["trades"] if c["id"] == t["id"])
    th = next(c for c in cards["holdings"] if c["symbol"] == b)
    assert tr["engine"] != "thesis" and th["engine"] == "thesis"
    assert tr["decision"]["action"] == "SELL" and tr["decision"]["rule"] == "stop" and tr["decision"]["advice_id"]
    assert th["decision"]["action"] in ("HOLD", "SELL") and th["decision"]["rule"] != "stop"
    assert th["decision"]["action"] == "HOLD" or th["decision"]["rule"].startswith("thesis_")  # a falling price alone never sells in thesis mode
    assert th["decision"]["other"]["engine"] == "v0"
    assert {r["id"] for r in th["other_plan"]["rows"]} >= {"stop", "t1"}  # the holding keeps the v0 plan as information
    assert th["decision"]["other"]["status"] in ("ok", "near", "hit") and th["decision"]["other"]["label"] == "stops and targets (v0)"
    ids = [r["id"] for r in th["decision"]["rules"]]
    assert "stop" not in ids and "review" in ids  # its own rules only
    assert tr["ladder"] is not None and th["ladder"] is None and th["levels"] is None


def test_a_thesis_break_is_a_sell_with_the_thesis_rule_and_a_clean_holding_is_hold_with_a_review_date(acct, mkt):
    sick, fine = SYMS[5], SYMS[6]
    _holding(mkt, sick, "thesis", [{"id": "C1", "status": "red", "evidence": "Fell 25% in 3 sessions."}])
    _holding(mkt, fine, "thesis", [])
    trade_advice.run_advice(mkt, "IN")
    cs = {c["symbol"]: c for c in _cards(mkt)["holdings"]}
    assert cs[sick]["decision"]["action"] == "SELL" and cs[sick]["decision"]["rule"] == "thesis_red"
    d = cs[fine]["decision"]
    assert d["action"] == "HOLD" and "review" in d["line"] and d["line"].startswith("HOLD") and "stop" not in d["line"]


def test_an_ignored_sale_does_not_come_back_the_next_time_the_page_loads(acct, mkt):
    sym = SYMS[3]
    _holding(mkt, sym, "thesis", [{"id": "C3", "status": "red", "evidence": "Auditor resigned."}])
    trade_advice.run_advice(mkt, "IN")
    c = next(x for x in _cards(mkt)["holdings"] if x["symbol"] == sym)
    assert c["decision"]["action"] == "SELL"
    trade_advice.resolve_advice(mkt, "IN", c["decision"]["advice_id"], "ignored", reason="I disagree with the rule")
    c = next(x for x in _cards(mkt)["holdings"] if x["symbol"] == sym)
    assert c["decision"]["action"] != "SELL"
    assert any(h["state"] == "ignored" for h in c["decision"]["history"])


def test_telegram_prints_the_decision_line_not_the_rule_names(acct, mkt, monkeypatch):
    sym = SYMS[3]
    _holding(mkt, sym, "thesis", [{"id": "C3", "status": "red", "evidence": "Auditor resigned."}])
    trade_advice.run_advice(mkt, "IN")
    c = next(x for x in _cards(mkt)["holdings"] if x["symbol"] == sym)
    line = c["decision"]["line"]
    text = trade_messages.nightly_text(mkt, "IN", {})
    assert line in text and f"• {sym} — {line}" in text
    for old in ("Take some profit", "Move looks tired", "Exit plan", "Stop hit"):
        assert old not in text
    sent = []
    monkeypatch.setattr(trade_messages, "_send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(trade_messages, "_muted", lambda *a: False)
    trade_messages.morning(mkt, "IN", now=at(D(2026, 10, 19), 8))
    assert any(f"• {sym} — {line}" in t for t in sent)
    swing_text = __import__("jineeei.research.swing", fromlist=["x"]).message("IN", [{"symbol": "S", "signal": "sell", "reason": "up 8%", "price": 107.0, "ref_price": 100.0,
                                                                                     "warnings": [], "params": {}}])  # fmt: skip
    assert "• S — SELL at open (~107.00, +7.0% on the last buy)" in swing_text and "up 8%" in swing_text


def test_the_page_and_the_popup_carry_the_decision(acct, mkt):
    from jineeei.web import trades_service

    sym = SYMS[3]
    _holding(mkt, sym, "thesis", [{"id": "C3", "status": "red", "evidence": "Auditor resigned."}])
    trade_advice.run_advice(mkt, "IN")
    pg = trades_service.page(mkt, "IN")
    h = next(x for x in pg["holdings"] if x["symbol"] == sym)
    assert h["decision"]["action"] == "SELL" and h["weight"] is not None
    pos = trades_service.position(mkt, "IN", "holding", h["id"])
    d = pos["card"]["decision"]
    assert d["action"] == "SELL" and d["rules"] and d["history"] and d["other"] and pos["card"]["ladder"] is None
    assert pg["ignore_reasons"][0] == "I disagree with the rule"  # the "I disagree" button uses the first reason


def test_buy_day_candidates_get_a_decision(acct, mkt):
    row = {"buy_session": D(2026, 10, 19), "candidates": [cand(symbol="A"), cand(symbol="B", in_top=False, rank=8)]}
    trades.decide_candidates(mkt, "IN", row)
    a, b = (c["decision"] for c in row["candidates"])
    assert a["action"] == "BUY" and b["action"] == "WAIT" and b["recheck"] and b["line"].startswith("WAIT · re-check")
