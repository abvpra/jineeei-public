"""Stock > Chat verdict engine: one action per stock from fixed rules (cap, results near, low break / falling, thesis break), what it lists, and how
stored verdicts are scored (10 / 20 / 60 sessions against the index, never early, never tuned)."""

from __future__ import annotations

import datetime as dt

import pytest

from jineeei.research import observe, paper
from jineeei.research import stock_brief as B
from jineeei.research import stock_verdict as V

D = dt.date
CFG = B.load_config()


def pack(held=False, market="IN", **over):
    """A hand-made fact pack: a quiet stock (no rule fires) with the pieces the rules read, overridden per group."""
    g = {
        "price": {"close_px": 100.0, "prev_high_px": 98.0, "lo_52w_px": 80.0, "hi_52w_px": 130.0, "sma50_px": 95.0, "sma200_px": 90.0, "new_52w_low_flag": False, "turn_signal_flag": False},
        "stage": {"falling_flag": False},
        "results": {"quarters_n": 6, "weak_quarters_in_a_row_n": 0, "thesis_break_flag": False},
        "flags": {},
        "system": {"in_pool_flag": False, "in_top_flag": False, "evaluator_red_flag": False},
        "owner": {"held_flag": False},
    }
    if held:
        g["owner"] = {"held_flag": True, "qty_n": 100.0, "avg_px": 90.0, "share_market_book_pct": 0.10, "cap_pct": 0.20, "resolver_action_txt": "HOLD", "resolver_line_txt": "HOLD: trail 92.00",
                      "resolver_engine_txt": "v0", "stop_px": 88.0, "trail_px": 92.0, "ladder_next_px": 94.0, "ladder_next_reached_flag": False}
    for k, v in over.items():
        g.setdefault(k, {}).update(v)
    groups = [B.group(k, k, "test", "2026-10-16", items) for k, items in g.items()]
    return {"v": 1, "market": market, "symbol": "T001", "name": "Test", "as_of": "2026-10-16", "last_bar": "2026-10-16", "currency": "₹" if market == "IN" else "$", "groups": groups, "gaps": []}


def ids(v):
    return [r["id"] for r in v["rules"]]


def test_a_quiet_holding_is_a_hold_and_the_verdict_is_deterministic():
    p = pack(held=True)
    v = V.decide(p, CFG)
    assert v["action"] == "Hold" and v["rules"] == [] and v["held"]
    assert V.decide(p, CFG) == v and V.verdict_hash(v) == V.verdict_hash(V.decide(p, CFG))
    assert v["action"] in V.ACTIONS


def test_a_position_above_its_cap_is_trimmed_to_the_cap():
    v = V.decide(pack(held=True, owner={"share_market_book_pct": 0.26}), CFG)
    assert v["action"] == "Trim" and "over_cap" in ids(v)
    r = next(x for x in v["rules"] if x["id"] == "over_cap")
    assert r["numbers"] == {"share": 0.26, "cap": 0.20} and "20%" in v["line"] and "26.0%" in r["text"]


def test_a_position_at_its_cap_gets_no_add_even_when_the_ladder_says_add():
    v = V.decide(pack(held=True, owner={"share_market_book_pct": 0.195, "resolver_action_txt": "ADD", "resolver_level_px": 99.0, "ladder_next_reached_flag": True}), CFG)
    assert "at_cap" in ids(v) and v["action"] == "Hold, don't add yet"
    under = V.decide(pack(held=True, owner={"share_market_book_pct": 0.10, "resolver_action_txt": "ADD", "resolver_level_px": 99.0, "ladder_next_reached_flag": True}), CFG)
    assert under["action"] == "Add" and "99.00" in under["line"]


@pytest.mark.parametrize(("n", "fires"), [(1, True), (10, True), (11, False), (None, False), (0, False)])
def test_results_within_ten_sessions_block_a_new_add_and_show_the_plan(n, fires):
    rows = [{"period_end": "2026-06-30", "rev_yoy_pct": 0.12, "profit_yoy_pct": 0.08}]
    p = pack(held=True, owner={"resolver_action_txt": "ADD", "resolver_level_px": 99.0}, results={"next_results_sessions_n": n, "next_results_date": "2026-10-30"})
    p["groups"][[g["id"] for g in p["groups"]].index("results")]["rows"] = rows
    v = V.decide(p, CFG)
    assert ("results_near" in ids(v)) is fires
    if fires:
        assert v["action"] == "Hold, don't add yet" and v["plan_after_results"] and "30 Oct" in v["plan_after_results"] or "2026-10-30" in v["plan_after_results"]
        assert "+12.0%" in v["plan_after_results"] and any("Results on" in t for t in v["triggers_up"])
    else:
        assert v["action"] == "Add" and v["plan_after_results"] is None


@pytest.mark.parametrize("piece", [{"price": {"new_52w_low_flag": True}}, {"stage": {"falling_flag": True, "stage_why_txt": "below a falling 50-day average"}}])
def test_a_52_week_low_break_or_a_falling_stage_waits_for_the_turn_signal(piece):
    v = V.decide(pack(held=True, owner={"resolver_action_txt": "ADD", "resolver_level_px": 99.0}, **piece), CFG)
    assert "wait_turn" in ids(v) and v["action"] == "Hold, don't add yet"
    assert any("98.00" in t for t in v["triggers_up"])  # the previous day's high is the turn signal
    turned = V.decide(pack(held=True, owner={"resolver_action_txt": "ADD", "resolver_level_px": 99.0}, price={"turn_signal_flag": True, **next(iter(piece.values()))} if "price" in piece else {"turn_signal_flag": True}, **({"stage": piece["stage"]} if "stage" in piece else {})), CFG)
    assert "wait_turn" not in ids(turned) and "turn_signal" in ids(turned) and turned["action"] == "Add"


@pytest.mark.parametrize(("over", "rule"), [
    ({"results": {"thesis_break_flag": True, "weak_quarters_in_a_row_n": 2, "latest_period_end_date": "2026-06-30"}}, "weak_quarters"),
    ({"flags": {"guidance_cut_flag": True, "guidance_cut_date": "2026-09-01"}}, "guidance_cut"),
    ({"flags": {"target_cut_flag": True, "target_cut_date": "2026-09-01"}}, "target_cut"),
    ({"system": {"evaluator_red_flag": True, "evaluator_red_ids": ["R4"], "evaluator_reasons_txt": "cash flow", "evaluator_mark_n": 12.0}}, "evaluator_red"),
])
def test_a_thesis_break_is_a_sell_and_an_avoid_when_not_held(over, rule):
    held = V.decide(pack(held=True, **over), CFG)
    assert held["action"] == "Sell" and rule in ids(held) and held["rules"][0]["effect"] == "break"
    free = V.decide(pack(held=False, **over), CFG)
    assert free["action"] == "Avoid" and rule in ids(free)


def test_one_weak_quarter_is_not_a_thesis_break_and_the_trigger_says_what_a_second_would_do():
    v = V.decide(pack(held=True, results={"weak_quarters_in_a_row_n": 1, "quarters_n": 5}), CFG)
    assert v["action"] == "Hold" and any("second weak quarter" in t for t in v["triggers_down"])


def test_the_exit_plan_decides_sell_and_a_stop_close_by_is_only_a_condition():
    sell = V.decide(pack(held=True, owner={"resolver_action_txt": "SELL", "resolver_line_txt": "SELL 100: stop hit", "resolver_why_txt": "closed under the stop", "resolver_rule_txt": "stop"}), CFG)
    assert sell["action"] == "Sell" and "resolver_sell" in ids(sell) and sell["line"] == "SELL 100: stop hit"
    near = V.decide(pack(held=True, owner={"resolver_action_txt": "SELL_IF", "resolver_line_txt": "SELL IF close < 91", "resolver_level_px": 91.0}), CFG)
    assert near["action"] == "Hold" and "resolver_sell_if" in ids(near)


def test_a_stock_you_do_not_hold():
    buy = V.decide(pack(system={"in_pool_flag": True, "pool_txt": "Recommended pool"}, stage={"entry_hint_txt": "buy on a pullback"}), CFG)
    assert buy["action"] == "Buy" and not buy["held"] and "Recommended pool" in buy["line"]
    wait = V.decide(pack(system={"in_pool_flag": True}, results={"next_results_sessions_n": 3, "next_results_date": "2026-10-21"}), CFG)
    assert wait["action"] == "Hold, don't add yet" and wait["line"].startswith("Don't buy yet")
    nothing = V.decide(pack(), CFG)
    assert nothing["action"] == "Avoid" and "no research list" in nothing["line"]
    red = V.decide(pack(system={"in_pool_flag": True, "evaluator_red_flag": True, "evaluator_red_ids": ["R1"], "evaluator_reasons_txt": "x"}), CFG)
    assert red["action"] == "Avoid"


def test_valuation_and_the_markets_drawdown_are_context_only():
    base = V.decide(pack(held=True), CFG)
    ctx = V.decide(pack(held=True, valuation={"pe_trailing_n": 95.0, "sector_pe_n": 20.0, "pe_3y_median_n": 30.0}, index={"dd_from_peak_pct": -0.35, "index_txt": "NIFTY 500"}, regime={"vix_n": 38.0}), CFG)
    assert ctx["action"] == base["action"] == "Hold" and ctx["rules"] == []
    assert any("Valuation (context only)" in c and "95" in c for c in ctx["context"]) and any("Market (context only)" in c and "35.0%" in c for c in ctx["context"])


def test_levels_triggers_and_the_text_block():
    v = V.decide(pack(held=True), CFG)
    px = [x["px"] for x in v["levels"]]
    assert px == sorted(px, reverse=True) and 88.0 in px and 92.0 in px and 98.0 in px and len(px) <= CFG["verdict"]["levels_max"]
    assert any("88.00" in t or "92.00" in t for t in v["triggers_down"]) and any("Evaluator turning red" in t for t in v["triggers_down"])
    txt = V.block_text(v)
    assert txt.startswith("VERDICT (rules, fixed): Hold") and "What would worsen it:" in txt and "Levels:" in txt
    assert set(V.compact(v)) >= {"action", "line", "rules", "levels", "triggers_up", "triggers_down"}


def test_rules_stack_and_the_strongest_one_names_the_action():
    v = V.decide(pack(held=True, owner={"share_market_book_pct": 0.30}, results={"next_results_sessions_n": 2, "next_results_date": "2026-10-20"}, price={"new_52w_low_flag": True}), CFG)
    assert v["action"] == "Trim" and {"over_cap", "results_near", "wait_turn"} <= set(ids(v))
    brk = V.decide(pack(held=True, owner={"share_market_book_pct": 0.30}, results={"thesis_break_flag": True, "weak_quarters_in_a_row_n": 2}), CFG)
    assert brk["action"] == "Sell"  # a thesis break outranks a trim


def test_what_makes_a_verdict_right():
    assert V.hit("Buy", 0.02, CFG) and not V.hit("Buy", -0.01, CFG) and V.hit("Sell", -0.03, CFG) and not V.hit("Sell", 0.03, CFG) and V.hit("Avoid", -0.001, CFG)
    assert V.hit("Hold", -0.04, CFG) and not V.hit("Hold", -0.06, CFG)
    assert V.hit("Hold, don't add yet", 0.04, CFG) and not V.hit("Hold, don't add yet", 0.08, CFG)
    assert V.action_value("Sell", 0.10) == -0.10 and V.action_value("Buy", 0.10) == 0.10 and V.action_value("Hold", 0.10) == 0.0 and V.action_value("Trim", 0.10) == -0.05


@pytest.fixture
def mkt(conn):
    from synthetic import populate

    populate(conn, n_in=12, n_us=4, start=D(2025, 1, 6))
    paper.float_numeric(conn)
    for name in ("NIFTY 50", "NIFTY 500"):
        conn.execute("INSERT INTO index_daily (trade_date, market, index_name, close, source) SELECT trade_date, market, %s, close, 'synthetic' FROM index_daily WHERE index_name = 'NIFTY 100' ON CONFLICT DO NOTHING", (name,))
    conn.commit()
    return conn


def sessions(conn):
    return [r[0] for r in conn.execute("SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = 'IN' ORDER BY 1")]


def stored(conn, d, action="Buy", sym="IN001", extra=None):
    v = V.decide(pack(system={"in_pool_flag": True}), CFG) | {"market": "IN", "symbol": sym, "as_of": d, "action": action, "price": 100.0, "held": False}
    v["rules"] = [{"id": "x", "numbers": extra or {}}]
    return V.store(conn, v, "hash")


def test_a_verdict_is_stored_once_per_day_and_content(mkt):
    d = sessions(mkt)[-30]
    assert stored(mkt, d) is not None and stored(mkt, d) is None
    assert stored(mkt, d, action="Sell") is not None
    assert stored(mkt, d, extra={"n": 2}) is not None  # other numbers: another verdict
    assert len(V.history(mkt, "IN", "in001")) == 3 and V.history(mkt, "IN", "IN001")[0]["as_of"] == d.isoformat()


def test_scoring_waits_for_the_sessions_and_never_changes_a_scored_verdict(mkt):
    ss = sessions(mkt)
    old, mid, new = ss[-70], ss[-25], ss[-5]
    for d in (old, mid, new):
        stored(mkt, d)
    cohorts = mkt.execute("SELECT count(*) FROM observation_cohorts").fetchone()[0]
    r = V.score(mkt, "IN", cfg=CFG)
    assert r["scored"] > 0 and mkt.execute("SELECT count(*) FROM observation_cohorts").fetchone()[0] == cohorts  # the observe tracker's cohorts are not written
    rows = {x["as_of"]: x for x in V.history(mkt, "IN", "IN001")}
    assert set(rows[old.isoformat()]["outcomes"]) == {"10", "20", "60"}  # 70 sessions: all three horizons
    assert set(rows[mid.isoformat()]["outcomes"]) == {"10", "20"}  # 25 sessions: not the 60
    assert rows[new.isoformat()]["outcomes"] == {}  # 5 sessions: nothing yet
    o = rows[old.isoformat()]["outcomes"]["10"]
    assert o["excess"] == pytest.approx(o["ret"] - o["index"], abs=1e-4) and o["hit"] == (o["excess"] > 0) and o["date"] > old.isoformat()
    before = dict(rows)
    V.score(mkt, "IN", cfg=CFG)  # a second run changes nothing
    assert {x["as_of"]: x["outcomes"] for x in V.history(mkt, "IN", "IN001")} == {k: v["outcomes"] for k, v in before.items()}


def test_the_hit_rate_needs_enough_scored_verdicts(mkt):
    ss = sessions(mkt)
    for i in range(3):
        stored(mkt, ss[-80 + i], extra={"i": i})
    V.score(mkt, "IN", cfg=CFG)
    s = V.summary(mkt, "IN", CFG)
    h = s["horizons"]["10"]
    assert s["cohort"] == "chat:verdict" and h["n"] == 3 and not h["enough"] and h["hit_rate"] is None and h["mean_excess"] is not None
    big = dict(CFG, score=dict(CFG["score"], min_n=3))
    assert V.summary(mkt, "IN", big)["horizons"]["10"]["hit_rate"] is not None
    assert observe is not None


def test_the_cli_command_scores_and_the_nightly_step_never_fails_the_job(mkt, monkeypatch, capsys):
    from jineeei import cli

    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    ss = sessions(mkt)
    stored(mkt, ss[-40])
    ns = cli.build_parser().parse_args(["stock-verdicts", "--market", "IN"])
    assert ns.fn is cli.cmd_stock_verdicts and cli.cmd_stock_verdicts(ns) == 0
    out = capsys.readouterr().out
    assert "stock-verdicts IN:" in out and "after 10 sessions: 1 scored" in out and "too few (1 of 20)" in out
    monkeypatch.setattr(V, "nightly", lambda conn, m: (_ for _ in ()).throw(RuntimeError("boom")))
    assert cli._stock_verdicts_nightly("IN") == 0  # guarded


# ----------------------------------------------------------------------------- 4b item 3 (24 Nov 2026)
def test_a_stop_the_close_is_already_under_is_broken_not_a_future_trigger():
    v = V.decide(pack(held=True, owner={"stop_px": 105.0, "trail_px": 92.0}), CFG)  # close is 100
    assert "stop_broken" in ids(v) and "trail_broken" not in ids(v)
    assert not any("105" in t for t in v["triggers_down"]) and any("92.00" in t for t in v["triggers_down"])  # only the live trail is a trigger
    lv = {x["label"]: x for x in v["levels"]}
    assert lv["Stop (already broken)"]["status"] == "broken" and "Trailing stop" in lv
    ok = V.decide(pack(held=True), CFG)
    assert "stop_broken" not in ids(ok) and any("88.00" in t or "92.00" in t for t in ok["triggers_down"])


def test_a_52_week_low_above_the_close_is_not_listed_as_a_future_gate():
    v = V.decide(pack(held=True, price={"lo_52w_px": 104.0}), CFG)
    assert not any("52-week low" in t for t in v["triggers_down"])


def test_a_turn_signal_that_fired_in_the_last_sessions_ends_the_wait():
    v = V.decide(pack(held=True, price={"new_52w_low_flag": True, "turn_signal_flag": False, "turn_fired_recent_flag": True, "turn_fired_date": "2026-10-14", "turn_fired_px": 97.0}), CFG)
    assert "wait_turn" not in ids(v) and "turn_signal" in ids(v) and "already fired" in next(r for r in v["rules"] if r["id"] == "turn_signal")["label"]
    still = V.decide(pack(held=True, price={"new_52w_low_flag": True, "turn_signal_flag": False}), CFG)
    assert "wait_turn" in ids(still)  # no turn yet: the wait stands


def test_a_price_crash_alone_on_a_thesis_holding_is_a_review_not_a_sell():
    base = {"evaluator_red_flag": True, "evaluator_red_ids": ["C1"], "evaluator_reasons_txt": "C1 red: fell 30% in a month"}
    for owner in ({"bucket_txt": "quality_sale"}, {"bucket_txt": "panic_leader"}, {"exit_mode_txt": "thesis"}):
        v = V.decide(pack(held=True, system=base, owner=owner), CFG)
        assert v["action"] == "Review" and "price_crash_review" in ids(v) and "evaluator_red" not in ids(v), owner
    plain = V.decide(pack(held=True, system=base, owner={"bucket_txt": "luck"}), CFG)
    assert plain["action"] == "Sell" and "evaluator_red" in ids(plain)  # a luck holding has no thesis to review
    mixed = V.decide(pack(held=True, system=base | {"evaluator_red_ids": ["C1", "B2"]}, owner={"bucket_txt": "quality_sale"}), CFG)
    assert mixed["action"] == "Sell"  # a crash plus another red is still a break
    notheld = V.decide(pack(system=base), CFG)
    assert notheld["action"] == "Avoid"


def test_review_is_scored_like_a_hold():
    assert V.hit("Review", -0.02, CFG) and not V.hit("Review", -0.2, CFG)


def test_the_pack_finds_a_turn_that_fired_in_the_last_sessions(monkeypatch):
    import pandas as pd

    from jineeei.research import stock_brief as B2

    n = 80
    idx = pd.bdate_range("2026-07-01", periods=n)
    close = pd.Series([100.0 - i * 0.2 for i in range(n)], index=idx)  # a slow slide
    high, low = close + 1.0, close - 1.0
    close.iloc[-3] = high.iloc[-4] + 0.5  # three sessions ago: a close above the previous high
    high.iloc[-3], low.iloc[-3] = close.iloc[-3] + 0.2, close.iloc[-3] - 0.5
    close.iloc[-2], close.iloc[-1] = close.iloc[-3] - 0.1, close.iloc[-3] - 0.2  # since then: no new turn, but not below that day's low
    high.iloc[-2], high.iloc[-1] = close.iloc[-2] + 0.3, close.iloc[-1] + 0.3
    low.iloc[-2], low.iloc[-1] = close.iloc[-2] - 0.2, close.iloc[-1] - 0.2
    bars = pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": 1000.0})
    monkeypatch.setattr(B2, "_index", lambda ctx: None)
    ctx = {"bars": bars, "cfg": {"pack": {"beta_days": 60, "turn_lookback": 5}}, "pack": {"gaps": []}, "market": "IN"}
    g = B2._price(ctx)[0]["items"]
    assert g["turn_signal_flag"] is False and g["turn_fired_recent_flag"] is True and g["turn_fired_date"] == idx[-3].date().isoformat()
    ctx["cfg"]["pack"]["turn_lookback"] = 2  # too far back for a 2-session look
    assert "turn_fired_recent_flag" not in B2._price(ctx)[0]["items"]
