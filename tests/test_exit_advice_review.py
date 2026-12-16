# ruff: noqa: F811
"""Exit advice review (10 Nov 2026): a position too small to split at the first target trails instead of being sold (config per
market, both variants in the Exit study); the red exit reads risk checks only (entry-quality checks are information); the advice
scorecard (what the price did after each advice, following vs not following, per rule) and its weekly Telegram text."""

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from test_exits import CFG, HIST, bars, run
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

from jineeei.research import advice_scorecard as sc
from jineeei.research import exit_study, exits, trade_advice, trades

D = dt.date
SELL_CFG = {**CFG, "partial": {**CFG["partial"], "small_t1": "sell"}}
UP = [105, 108.5, 111, 112, 99]  # first target on day 2, then a fall through the buy price


def rules(out):
    return [(a["rule"], a["action"]) if a else None for a in out]


# ----------------------------------------------------------------------------- 1) small position at the first target
def test_a_small_position_trails_at_the_first_target_instead_of_selling_all():
    out, _, pos = run(UP, qty=30)
    assert rules(out)[1] == ("t1_trail", "hold")
    a = out[1]
    assert a["frac"] == 0 and a["qty"] == 0 and "keep all" in a["reason"] and "buy price" in a["reason"] and "trail" in a["reason"]
    assert pos.t1_advised
    assert rules(out)[4] == ("stop", "sell") and out[4]["qty"] == 30  # the stop is at the buy price: the fall sells all that was kept


def test_the_trail_advice_is_given_once():
    out, _, _ = run([105, 108.5, 108.6, 108.7, 108.8], qty=30)
    assert [a["rule"] for a in out if a] == ["t1_trail"]


def test_a_big_position_still_splits_and_the_old_rule_is_one_config_line_away():
    out, _, _ = run(UP, qty=1000.0)
    assert rules(out)[1] == ("t1", "sell") and out[1]["frac"] == 0.5 and out[1]["qty"] == 500
    out, _, _ = run(UP, qty=30, cfg=SELL_CFG)
    assert rules(out)[1] == ("t1", "sell") and out[1]["frac"] == 1 and "too small to split" in out[1]["reason"]


def test_small_t1_can_differ_per_market_with_a_market_table(tmp_path):
    f = tmp_path / "exits.toml"
    f.write_text((exits.CONFIG_DIR / "exits.toml").read_text() + '\n[IN.partial]\nsmall_t1 = "sell"\n')
    assert exits.load_config(f, market="IN")["partial"]["small_t1"] == "sell"
    assert exits.load_config(f, market="US")["partial"]["small_t1"] == "trail"
    assert exits.load_config(market="IN")["partial"]["small_t1"] == "trail"  # the shipped default


def test_a_trailing_small_position_keeps_running_in_the_replay_and_beats_selling_on_a_rising_path():
    path = [105, 108.5, 112, 118, 125, 131, 135, 134, 133, 132, 131]
    ind = exits.indicators(bars(path), CFG)
    kw = {"market": "IN", "capital": 3000.0}  # 30 shares: too small to split (under 5000 at the first target)
    trail = exits.replay(ind, HIST - 1, CFG, **kw)
    sell = exits.replay(ind, HIST - 1, SELL_CFG, **kw)
    assert trail["events"][0]["rule"] == "t1_trail" and trail["fills"][0]["side"] == "buy"
    assert sell["events"][0]["rule"] == "t1" and sell["closed"] and sell["days"] < trail["days"]
    assert trail["ret"] > sell["ret"] + 0.05
    # and on a path that falls back through the buy price the trailing position is sold all at the stop, not held
    down = exits.replay(exits.indicators(bars(UP + [98]), CFG), HIST - 1, CFG, **kw)  # one more evening: the sale is filled
    assert down["closed"] and down["fills"][-1]["rule"] == "stop" and down["open_qty"] == 0


def test_the_exit_study_has_both_variants_and_names_the_winner():
    scfg = exit_study.load_config()
    base = exits.load_config()
    keys = list(exit_study.policies(base, scfg))
    assert "small_sell" in keys and "small_trail" not in keys
    sell_base = {**base, "partial": {**base["partial"], "small_t1": "sell"}}
    assert "small_trail" in exit_study.policies(sell_base, scfg) and "small_sell" not in exit_study.policies(sell_base, scfg)
    assert exit_study.policies(base, scfg)["small_sell"]["overrides"] == [("partial", "small_t1", "sell")]

    def cell(monthly, avg):
        return {"n": 60, "avg": avg, "median": avg, "hit": 0.5, "worst5": -0.1, "days": 12, "monthly": monthly}

    pooled = {"policies": {"v0": {"fit": cell(0.02, 0.01), "check": cell(0.03, 0.012)}, "small_sell": {"fit": cell(0.01, 0.005), "check": cell(0.02, 0.008)}}}
    r = exit_study.small_position(pooled, base)
    assert r["winner"] == {"fit": "trail", "check": "trail"} and r["agree"] and "keep all and trail" in r["text"] and r["live"] == "trail"
    pooled["policies"]["small_sell"]["check"] = cell(0.05, 0.02)  # sell wins the check period only
    r = exit_study.small_position(pooled, base)
    assert r["winner"] == {"fit": "trail", "check": "sell"} and not r["agree"]
    assert exit_study.small_position({"policies": {"v0": pooled["policies"]["v0"]}}, base) is None  # an older run without the variant


# ----------------------------------------------------------------------------- 2) red only on risk checks
CHK_G1 = {"id": "G1", "name": "Source tested", "status": "red", "evidence": "The picking rule tested below luck."}
CHK_C3 = {"id": "C3", "name": "Governance", "status": "red", "evidence": "Auditor resigned."}


def test_split_checks_and_the_risk_verdict():
    sp = exits.split_checks([CHK_G1, {"id": "E2", "status": "amber", "evidence": "x"}, {"id": "B2", "status": "amber", "evidence": "y"}], CFG)
    assert sp["risk_red"] == [] and [c["id"] for c in sp["entry_info"]] == ["G1", "E2"]  # an amber risk check is neither
    assert [c["id"] for c in exits.split_checks([CHK_G1, CHK_C3], CFG)["risk_red"]] == ["C3"]
    assert exits.risk_verdict({"verdict": "red", "checks": [CHK_G1]}, CFG) == "amber"
    assert exits.risk_verdict({"verdict": "red", "checks": [CHK_G1, CHK_C3]}, CFG) == "red"
    assert exits.risk_verdict({"verdict": "red", "checks": []}, CFG) == "red"  # nothing stored to split: its own verdict
    assert exits.risk_verdict({"verdict": "green", "checks": [CHK_G1]}, CFG) == "green" and exits.risk_verdict(None, CFG) is None
    assert exits.risk_check_ids(CFG) >= {"B2", "B3", "C1", "C2", "C3", "C4", "C5", "D1", "D2", "D3", "E1", "F1"}
    assert not exits.risk_check_ids(CFG) & {"G1", "G2", "G3", "E2", "E3", "E4"}


def test_the_risk_list_is_config_and_an_unknown_check_is_information():
    cfg = {**CFG, "red": {"risk_checks": ["Z9"]}}
    assert exits.risk_verdict({"verdict": "red", "checks": [CHK_C3]}, cfg) == "amber"
    assert exits.risk_verdict({"verdict": "red", "checks": [{"id": "Z9", "status": "red", "evidence": "z"}]}, cfg) == "red"


def test_build_ctx_gives_no_red_for_g1_only_and_lists_it_as_info():
    ctx = trade_advice.build_ctx({"verdict": "red", "mark": 20, "checks": [CHK_G1]}, [], [], xcfg=CFG)
    assert ctx["verdict"] == "amber" and ctx["evaluator_verdict"] == "red" and [c["id"] for c in ctx["entry_info"]] == ["G1"]
    ctx = trade_advice.build_ctx({"verdict": "red", "mark": 20, "checks": [CHK_G1, CHK_C3]}, [], [], xcfg=CFG)
    assert ctx["verdict"] == "red" and ctx["reason"] == "Auditor resigned."
    # the engine: a red verdict sells, an amber one does not
    out, _, _ = run([100.5, 100.2], qty=50, ctx={**ctx})
    assert rules(out)[0] == ("red", "sell")
    ctx = trade_advice.build_ctx({"verdict": "red", "mark": 20, "checks": [CHK_G1]}, [], [], xcfg=CFG)
    out, _, _ = run([100.5, 100.2], qty=50, ctx=ctx)
    assert all(a is None for a in out)


def test_the_exit_plan_shows_entry_quality_as_info_and_the_red_row_stays_ok():
    ev = {"verdict": "red", "mark": 20, "checks": [CHK_G1]}
    rows = trade_advice.exit_checklist(101.0, 100.0, 3, None, ev, None, D(2026, 10, 16), "IN", CFG)
    red = next(r for r in rows if r["id"] == "red")
    info = next(r for r in rows if r["id"] == "entry_quality")
    assert red["status"] == "ok" and info["status"] == "info" and "G1" in info["evidence"] and "never a sell" in info["evidence"]
    rows = trade_advice.exit_checklist(101.0, 100.0, 3, None, {**ev, "checks": [CHK_G1, CHK_C3]}, None, D(2026, 10, 16), "IN", CFG)
    assert next(r for r in rows if r["id"] == "red")["status"] == "hit"


def _holding(mkt, sym, mode, checks):
    if mode == "thesis":
        hold(mkt, sym, factor=0.97, mode=mode)
    else:  # a v0 plan starts the evening after the holding was added, so it was added earlier
        put_quarters(mkt, sym, weak=False)
        trade_advice.add_holding(mkt, "IN", symbol=sym, qty=100, avg_price=close_of(mkt, sym) * 0.97, buy_date=D(2026, 10, 1),
                                 added_on=D(2026, 10, 9), exit_mode="v0")
    mkt.execute("DELETE FROM evaluations WHERE symbol = %s", (sym,))
    put_eval(mkt, sym, "red", checks=checks)
    mkt.commit()


@pytest.mark.parametrize("mode,red_rule", [("thesis", "thesis_red")])
def test_a_holding_whose_only_red_is_the_source_test_gets_no_red_sell(acct, mkt, mode, red_rule):
    only_g1, with_risk = SYMS[3], SYMS[8]
    _holding(mkt, only_g1, mode, [CHK_G1])
    _holding(mkt, with_risk, mode, [CHK_G1, CHK_C3])  # a real risk next to it: the sale stays
    made = trade_advice.run_advice(mkt, "IN")["created"]  # one evening, both holdings
    assert red_rule not in [a["rule"] for a in made if a["symbol"] == only_g1]
    (b,) = [a for a in made if a["symbol"] == with_risk]
    assert b["rule"] == red_rule and b["action"] == "sell" and "Auditor resigned" in b["reason"]


def test_a_stored_trail_advice_counts_as_the_first_target_taken(acct, mkt):
    sym = SYMS[4]
    h = hold(mkt, sym, factor=0.97, mode="v0")
    mkt.execute(
        "INSERT INTO exit_advice (holding_id, market, advice_date, rule, action, frac, qty, headline, reason, levels, exit_plan_version) "
        "VALUES (%s,'IN',%s,'t1_trail','hold',0,0,'h','r','{}'::jsonb,1)", (h["id"], CLOSE))
    mkt.commit()
    row = next(x for x in trade_advice.holdings(mkt, "IN") if x["symbol"] == sym)
    ind = exits.indicators(trades.load_bars(mkt, "IN", sym, CLOSE, adjust=True), CFG)
    assert trade_advice.holding_position(mkt, "IN", row, ind).t1_advised


# ----------------------------------------------------------------------------- 3) the advice scorecard
LEG = 0.001
H = [5, 10, 20]


def made_bars(n=40, start_close=100.0, step=1.0):
    """Close k = start + step*k, open = the previous close, so the numbers are easy to do by hand."""
    c = start_close + step * np.arange(n)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": c + 1, "low": o - 1, "close": c, "volume": 1e6}, index=pd.bdate_range("2026-01-05", periods=n))


def test_the_reference_is_the_next_sessions_open_and_the_next_session_counts_as_one():
    b = made_bars()
    adv_day = b.index[9].date()  # advised on the evening of session 9 (close 109)
    a = sc.after_advice(b, adv_day, H, LEG)
    assert a["date"] == b.index[10].date().isoformat() and a["open"] == 109.0  # open of session 10 = close of session 9
    assert math.isclose(a["ret"][5], float(b["close"].iloc[14] / 109.0 - 1))  # the 5th session's close is session 14
    assert math.isclose(a["ret"][10], float(b["close"].iloc[19] / 109.0 - 1))
    assert a["ret"][20] == float(b["close"].iloc[29] / 109.0 - 1)
    assert sc.after_advice(b, b.index[-1].date(), H, LEG) is None  # nothing after the advice yet
    late = sc.after_advice(b, b.index[-8].date(), H, LEG)  # 7 sessions after it: 5 matured, 10 and 20 pending
    assert late["ret"][5] is not None and late["ret"][10] is None and late["ret"][20] is None


def test_following_a_sell_and_not_following_it_on_a_hand_made_path():
    b = made_bars()
    a = {"id": 1, "date": b.index[9].date(), "rule": "t1", "action": "sell", "frac": 0.5, "qty": 10.0, "headline": "h", "symbol": "X", "state": None}
    r = sc.score_one(a, sc.after_advice(b, a["date"], H, LEG), H, LEG)
    stay5 = 114.0 / 109.0 - 1
    h5 = r["h"][5]
    assert math.isclose(h5["stay"], stay5) and math.isclose(h5["followed"], -LEG) and math.isclose(h5["not_followed"], stay5)
    assert math.isclose(h5["gain"], -LEG - stay5) and h5["gain"] < 0  # the stock kept rising: following the sell cost money
    # a sell before a fall: following paid
    fall = made_bars(step=-1.0)
    r = sc.score_one(a, sc.after_advice(fall, a["date"], H, LEG), H, LEG)
    assert r["h"][5]["gain"] > 0 and math.isclose(r["h"][5]["gain"], -LEG - (fall["close"].iloc[14] / fall["open"].iloc[10] - 1))


def test_a_hold_advice_is_scored_the_other_way_round_and_pending_is_never_filled_in():
    b = made_bars()
    a = {"id": 2, "date": b.index[9].date(), "rule": "t1_trail", "action": "hold", "frac": 0.0, "qty": 0.0, "headline": "h", "symbol": "X", "state": None}
    r = sc.score_one(a, sc.after_advice(b, a["date"], H, LEG), H, LEG)
    s = r["h"][10]["stay"]
    assert math.isclose(r["h"][10]["followed"], s) and math.isclose(r["h"][10]["not_followed"], -LEG) and r["h"][10]["gain"] > 0
    late = {**a, "date": b.index[-8].date()}
    r = sc.score_one(late, sc.after_advice(b, late["date"], H, LEG), H, LEG)
    assert r["h"][5] is not None and r["h"][10] is None and r["h"][20] is None
    agg = sc._agg([r], 10)
    assert agg == {"n": 0, "pending": 1}
    none = sc.score_one(a, None, H, LEG)
    assert none["h"] == {5: None, 10: None, 20: None} and none["next_open"] is None


def test_the_totals_average_the_matured_advice_only():
    b = made_bars()
    items = []
    for k, rule, act in ((9, "t1", "sell"), (12, "stop", "sell"), (35, "trail", "sell")):  # the last one has no 5 sessions yet
        a = {"id": k, "date": b.index[k].date(), "rule": rule, "action": act, "frac": 1.0, "qty": 1.0, "headline": "", "symbol": "X", "state": None}
        items.append(sc.score_one(a, sc.after_advice(b, a["date"], H, LEG), H, LEG))
    g = sc._agg(items, 5)
    assert g["n"] == 2 and g["pending"] == 1
    exp = np.mean([items[0]["h"][5]["gain"], items[1]["h"][5]["gain"]])
    assert math.isclose(g["gain"], exp) and g["helped"] == 0.0  # the path only rises: no sell helped


def put_advice(conn, trade_id, d, rule, action, frac=1.0, qty=1.0, state=None):
    aid = conn.execute(
        "INSERT INTO exit_advice (trade_id, market, advice_date, rule, action, frac, qty, headline, reason, levels, exit_plan_version) "
        "VALUES (%s,'IN',%s,%s,%s,%s,%s,'h','r','{}'::jsonb,1) RETURNING id", (trade_id, d, rule, action, frac, qty)).fetchone()[0]  # fmt: skip
    if state:
        conn.execute("INSERT INTO exit_advice_actions (advice_id, state) VALUES (%s,%s)", (aid, state))
    return aid


def raw(conn, sym):
    rows = conn.execute("SELECT o.trade_date, o.open, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                        "WHERE i.market = 'IN' AND i.symbol = %s ORDER BY o.trade_date", (sym,)).fetchall()  # fmt: skip
    return [(r[0], float(r[1]), float(r[2])) for r in rows]


def test_the_scorecard_per_rule_matches_the_stored_prices_and_leaves_advice_untouched(acct, mkt):
    sym = next(s for s in SYMS if (("IN", s) not in mkt.planted or not mkt.planted[("IN", s)]))  # no split / bonus: raw = adjusted
    px = close_of(mkt, sym, D(2026, 10, 1))
    t = trades.record_fill(mkt, "IN", symbol=sym, side="buy", qty=5, price=px, filled_at=at(D(2026, 10, 1), 10))
    rows = raw(mkt, sym)
    days = [r[0] for r in rows]
    d1, d2, d3 = days[-30], days[-12], days[-3]  # an old one (all matured), a middle one (5 and 10), a recent one (none)
    a1 = put_advice(mkt, t["id"], d1, "t1", "sell", 0.5, 2, "done")
    a2 = put_advice(mkt, t["id"], d2, "trail", "sell")
    a3 = put_advice(mkt, t["id"], d3, "t1_trail", "hold", 0, 0)
    mkt.commit()
    before = mkt.execute("SELECT id, advice_date, rule, action, frac, qty, headline, reason FROM exit_advice ORDER BY id").fetchall()
    card = sc.scorecard(mkt, "IN", asof=CLOSE, cfg=sc.load_config())
    assert mkt.execute("SELECT id, advice_date, rule, action, frac, qty, headline, reason FROM exit_advice ORDER BY id").fetchall() == before
    assert card["advice"] == 3 and card["sell_advice"] == 2 and card["horizons"] == [5, 10, 20]
    by = {r["rule"]: r for r in card["rules"]}
    assert list(by) == ["t1", "t1_trail", "trail"] and by["t1"]["states"] == {"done": 1} and by["trail"]["states"] == {"new": 1}
    # t1: advised on days[-30]; reference = the open of days[-29]; 5th session = days[-25]
    i = days.index(d1) + 1
    o = rows[i][1]
    leg = card["sell_cost_leg"]
    stay5, stay20 = rows[i + 4][2] / o - 1, rows[i + 19][2] / o - 1
    t5, t20 = by["t1"]["h"][5], by["t1"]["h"][20]
    assert t5["n"] == 1 and math.isclose(t5["stay"], stay5) and math.isclose(t5["gain"], -leg - stay5)
    assert t20["n"] == 1 and math.isclose(t20["not_followed"], stay20)
    # trail advised on days[-12]: 5 and 10 sessions matured, 20 pending; the recent hold advice has nothing yet
    assert by["trail"]["h"][10]["n"] == 1 and by["trail"]["h"][20] == {"n": 0, "pending": 1}
    assert by["t1_trail"]["h"][5] == {"n": 0, "pending": 1}
    assert card["total"]["h"][5]["n"] == 2 and card["total"]["h"][5]["pending"] == 1 and card["sells"]["h"][5]["n"] == 2
    assert [x["id"] for x in card["recent"]] == [a3, a2, a1] and card["recent"][0]["h"][5] is None
    # point in time: asking as of an earlier day ignores later advice and later prices
    early = sc.scorecard(mkt, "IN", asof=days[-15], cfg=sc.load_config())
    assert early["advice"] == 1 and early["total"]["h"][20]["pending"] == 1


def test_an_empty_market_gives_an_empty_card_and_no_telegram(acct, mkt, monkeypatch):
    card = sc.scorecard(mkt, "IN", asof=CLOSE, cfg=sc.load_config())
    assert card["advice"] == 0 and card["rules"] == [] and card["recent"] == []
    sent = []
    from jineeei import notify

    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)
    r = sc.send_weekly(mkt, ["IN"], asof=CLOSE)
    assert r["sent"] is False and sent == [] and sc.weekly_text({"IN": card}) is None


def test_the_weekly_text_and_send(acct, mkt, monkeypatch):
    sym = SYMS[0]
    t = trades.record_fill(mkt, "IN", symbol=sym, side="buy", qty=5, price=close_of(mkt, sym, D(2026, 10, 1)), filled_at=at(D(2026, 10, 1), 10))
    days = [r[0] for r in raw(mkt, sym)]
    put_advice(mkt, t["id"], days[-30], "t1", "sell", 0.5, 2)
    put_advice(mkt, t["id"], days[-4], "stop", "sell")
    mkt.commit()
    sent = []
    from jineeei import notify

    monkeypatch.setattr(notify, "send", lambda txt: sent.append(txt) or True)
    cfg = sc.load_config()
    r = sc.send_weekly(mkt, ["IN", "US"], asof=CLOSE, cfg=cfg)
    assert r["sent"] and len(sent) == 1 and sent[0] == r["text"]
    t = sent[0]
    assert t.startswith("Weekly advice scorecard") and "IN: 2 advice (2 sell)" in t and "US:" not in t
    assert "After 10 sessions" in t
    assert "1 matured, following" in t and "none matured yet" in t and "only 2 advice so far" in t
    # the text also reads a card that went through JSON (string horizon keys)
    import json

    card = json.loads(json.dumps(sc.scorecard(mkt, "IN", asof=CLOSE, cfg=cfg), default=str))
    assert sc.weekly_text({"IN": card}, cfg) == r["text"]


def test_the_api_and_the_cli_serve_the_scorecard(acct, mkt, monkeypatch, capsys):
    from jineeei import cli

    sym = SYMS[0]
    t = trades.record_fill(mkt, "IN", symbol=sym, side="buy", qty=5, price=close_of(mkt, sym, D(2026, 10, 1)), filled_at=at(D(2026, 10, 1), 10))
    days = [r[0] for r in raw(mkt, sym)]
    put_advice(mkt, t["id"], days[-30], "t1", "sell", 0.5, 2)
    mkt.commit()
    from contextlib import contextmanager

    @contextmanager
    def db():
        yield mkt

    monkeypatch.setattr(cli, "connect", db)
    real = sc.scorecard
    monkeypatch.setattr(sc, "scorecard", lambda conn, m, asof=None, cfg=None: real(conn, m, asof=CLOSE, cfg=cfg))
    out = cli.cmd_advice_scorecard(type("A", (), {"market": "IN", "send": False, "json": False})())
    assert out == 0 and "IN: 1 advice (1 sell)" in capsys.readouterr().out
    from jineeei.web import services

    with pytest.raises(services.NoData):  # the page reads the stored result; nothing stored yet = a plain "not stored" answer
        services.advice_scorecard_view(mkt, "IN")
    out = cli.cmd_advice_scorecard(type("A", (), {"market": "IN", "send": False, "json": False, "store": True})())
    assert out == 0 and "IN: stored the scorecard of 1 advice" in capsys.readouterr().out
    d = services.advice_scorecard_view(mkt, "IN")
    assert d["advice"] == 1 and d["rules"][0]["rule"] == "t1" and d["horizons"] == [5, 10, 20]
    assert d["computed_at"] and d["follow"]["states"]["open"] == 1 and d["follow"]["rate"] == 0.0
    assert "advice-scorecard" in cli._JOBS


def test_the_route_the_page_script_and_the_weekly_timer_exist():
    from pathlib import Path

    from jineeei.web.server import create_app

    root = Path(__file__).parent.parent
    assert "/api/trades/{m}/advice-scorecard" in {r.path for r in create_app().routes}
    js = (root / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    assert "function trAdviceLoad" in js and "/advice-scorecard" in js and 'id="adv-sc"' in js
    svc = (root / "deploy" / "systemd" / "jineeei-advice-scorecard.service").read_text()
    assert "jineeei advice-scorecard --send" in svc and "OnCalendar=Sat" in (root / "deploy" / "systemd" / "jineeei-advice-scorecard.timer").read_text()
    for f in ("scripts/update.sh", "scripts/setup_server.sh"):
        assert "jineeei-advice-scorecard.timer" in (root / f).read_text()


def test_follow_counts_open_unfollowed_advice_in_the_base():
    f = sc.follow_counts(["done", "partly", "ignored", None, "new", "undone", "superseded"])
    assert f["states"] == {"done": 1, "partly": 1, "ignored": 1, "open": 3, "superseded": 1}
    assert f["base"] == 6 and f["rate"] == pytest.approx(2 / 6)  # open advice that was not followed counts
    assert f["rate_decided"] == pytest.approx(2 / 3)  # the old figure, kept beside it
    assert sc.follow_counts([])["rate"] is None


def test_store_replaces_the_stored_result_and_the_page_script_survives_a_redraw(mkt):
    c1 = sc.store(mkt, "IN", asof=CLOSE)
    c2 = sc.store(mkt, "IN", asof=CLOSE)
    assert c1["advice"] == c2["advice"]
    assert mkt.execute("SELECT count(*) FROM study_runs WHERE kind = 'advice-scorecard' AND market = 'IN'").fetchone()[0] == 1
    assert sc.stored(mkt, "IN")["market"] == "IN"
    from pathlib import Path

    js = (Path(__file__).parent.parent / "src" / "jineeei" / "web" / "static" / "app.js").read_text()
    body = js[js.index("function trAdviceLoad") : js.index("function trAdviceDraw")]
    assert "global: true" in body and 'advScore[m]' in body and '$("#adv-sc")' in body  # not cancelled by a redraw; draws into the live element
