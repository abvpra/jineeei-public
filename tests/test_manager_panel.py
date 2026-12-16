# ruff: noqa: F811
"""The "Jineeei trades" panel: its own sidebar page and route, the Trades-style tiles and cards from real fills, live prices that move only numbers, the owner
overrides (reason required, tagged, scored separately, audited), the record by exit reason / lane / stage, searches counted from the transcript, the notifier
interface, the brief's exit evidence and optional context, and the reason trimming. Paper money only; the no-broker test in test_manager.py is the guard."""

import csv
import datetime as dt
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_manager_api import H as HDR
from test_manager_api import a_symbol, new_run, post_orders
from test_manager_api import buy as api_buy
from test_manager_book import (  # noqa: F401  (fixtures and helpers)
    CFG,
    SESSIONS,
    START,
    SYM,
    book,
    flat,
    held_position,
    order,
    panel_api,
    rapi,
    set_bar,
    settle,
)
from test_trades import acct, fixed_clock, mkt, no_diversify  # noqa: F401  (fixtures)

from jineeei.manager import accounting as A
from jineeei.manager import alerts, brief, export, notifier, overrides, panel, state
from jineeei.manager import transcript as T
from jineeei.manager.accounts import AccountError

ROOT = Path(__file__).parents[1]
STATIC = ROOT / "src/jineeei/web/static"
JS = (STATIC / "app.js").read_text()
HTML = (STATIC / "index.html").read_text()
UTC = dt.UTC
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def node(tmp_path, data: dict, expr: str):
    """Evaluates `expr` (with `d` = the panel data, `live` = d.__live) inside the real app.js, in a stubbed browser."""
    f = tmp_path / "d.json"
    f.write_text(json.dumps(data))
    r = subprocess.run(["node", str(ROOT / "tests/jt_harness.js"), str(STATIC / "app.js"), str(f), expr], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def sections(tmp_path, data):
    return dict(node(tmp_path, data, 'jtSections("IN", d, live)'))


# ----------------------------------------------------------------------------- the route and the sidebar
def test_jineeei_trades_is_its_own_panel_between_my_book_and_trades():
    nav = re.findall(r'<a href="#/(\w+)" data-page="(\w+)"', HTML)
    pages = [p for _, p in nav]
    assert pages.index("mybook") + 1 == pages.index("jineeei") and pages.index("jineeei") + 1 == pages.index("trades")
    assert "Jineeei trades</a>" in HTML
    assert "jineeei: pageJineeei" in JS and "async function pageJineeei(" in JS
    assert '["jineeei", "Jineeei trades"]' not in JS  # the My Book tab is gone


def test_the_old_my_book_link_redirects_to_the_new_panel():
    assert re.search(r'page === "mybook" && args\[1\] === "jineeei".*location\.replace\(`#/jineeei/', JS)  # in route(), before any page code runs
    assert 'if (view === "jineeei") view = "book"' in JS  # a remembered tab never reopens it


def test_the_page_reuses_the_trades_components_and_no_broker_client_is_added():
    page = JS[JS.index("async function pageJineeei("):JS.index("function mbHoldingRow(")]
    for part in ("trDonut(", "lineChart(", "trDialog(", "evalDialog(", "IntersectionObserver", "pageTimers.push"):
        assert part in page, part
    assert "liveUpdate" in page and "/prices" in page and page.count("jtSections(m, d, {}") == 1  # the key never holds a live price: a tick re-renders no card
    assert "https://" not in page and "http://" not in page and "fetch(" not in page  # every call goes to our own /api/manager-book endpoints: no broker client in the page


# ----------------------------------------------------------------------------- tiles and cards from planted fills
@pytest.fixture
def settled(panel_api):
    """A held stock with a plan, a closed trade, a waiting order and a plan with a lane and a stage; settled to the third session."""
    book = panel_api.conn
    order(book, money=10000.0, plan={"target": 10, "stop": 5, "max_hold_days": 20})
    book.execute("UPDATE manager_plans SET reason = %s, sources = %s::jsonb, context = %s::jsonb WHERE symbol = %s",
                 ("Stage rising.\nEvaluator green.\nThird line is cut.", '["https://example.com/a"]', json.dumps({"lane": "Eve rally", "stage": "rising"}), SYM))
    order(book, sym="IN001", money=5000.0, plan={"thesis": "Order book", "max_hold_days": 30})
    book.execute("UPDATE manager_plans SET context = %s::jsonb WHERE symbol = 'IN001'", (json.dumps({"lane": "Breakout", "stage": "falling"}),))
    set_bar(book, "IN001", SESSIONS[2], 100.0, 106.0, 99.0, 104.0)
    order(book, "sell", sym="IN001", money=None, full=True, now=dt.datetime(2026, 10, 6, 2, 0, tzinfo=UTC), exit_reason="manager_sell")
    order(book, sym="IN002", money=3000.0, now=dt.datetime(2026, 10, 7, 8, 0, tzinfo=UTC))
    flat(book, "IN002")
    book.commit()
    settle(book, SESSIONS[2])
    return panel_api


@needs_node
def test_header_tiles_and_cards_are_built_from_the_fills(settled, tmp_path):
    j = settled.get("/api/manager-book/IN").json()
    h = j["header"]
    assert h["open"] == 1 and h["max_open"] >= 1 and h["value"] == j["account"]["nav"] and h["cash"] > 0 and h["reserved"] == 3000.0 and h["verdict"]["status"] == "too_early"
    s = sections(tmp_path, j)
    top = s["header"]
    for label in ("Account value", "Return since the start", "Total profit", "Today", "Current value", "Invested", "Positions", "vs rules-only shadow", "vs random control", "vs Me", "Verdict", "Cash", "Fees paid"):
        assert label in top, label
    assert "1 of" in top and "closed" in top and "reserved for waiting buys" in top
    pos = s["positions"]
    assert pos.count("<tr data-hid=") == 1 and f'data-hid="{SYM}"' in pos and "52w range" in pos and "Current (invested)" in pos and "Force sell" in pos and "target <b>110" in pos and "stop <b>95" in pos
    assert "Stage rising." in pos and "Third line" not in pos  # the two-line reason
    wait = s["waiting"]
    assert "IN002" in wait and "valid until" in wait and "3,000" in wait and "cash reserved" in wait and "Cancel waiting order" in wait
    assert "Where the money is" in s["header"] and "sectors" not in s and "Record" in s["record"] and "Run diary" in s["runs"]
    no_stop = dict(j, positions=[dict(j["positions"][0], plan=dict(j["positions"][0]["plan"], stop_px=None, to_stop_pct=None, thesis="Order book"))])
    assert "thesis: no stop" in sections(tmp_path, no_stop)["positions"]


@needs_node
def test_decisions_show_what_the_model_did_with_its_run_and_status(rapi, tmp_path):
    sym = a_symbol(rapi.conn)
    rid, out = sub_orders(rapi, [api_buy(sym, reason=LONG_REASON)])
    assert out["accepted"]
    j = rapi.get("/api/manager-book/IN").json()
    (x,) = j["decisions"]["rows"]
    assert x["symbol"] == sym and x["side"] == "buy" and x["status"] == "waiting" and x["run_id"] == rid and x["can_cancel"] and x["confidence"] == 60
    assert x["reason_full"] == LONG_REASON and len(x["reason"]) < len(x["reason_full"]) and x["reason"].count("\n") <= 1
    html = sections(tmp_path, j)["decisions"]
    assert "Today's decisions" in html and f"run #{rid}" in html and "waiting" in html and "data-jt-why" in html and "Cancel waiting order" in html
    assert "Record" not in html and "Disagree" not in html and "data-sell" not in html  # no Record / Disagree buttons
    bad = sub_orders(rapi, [api_buy(sym, money=999999.0)])[1]
    assert bad["rejected"]
    rows = rapi.get("/api/manager-book/IN").json()["decisions"]["rows"]
    rej = next(r for r in rows if r["status"] == "rejected")
    assert rej["codes"] and "rejected" in sections(tmp_path, rapi.get("/api/manager-book/IN").json())["decisions"]


LONG_REASON = ("Stage rising since the September quarter results beat estimates, Evaluator green, the order book grew by a third and the balance sheet is clean now.\n"
               "Margins are widening on pricing power; the next quarterly result is a month away and the sector is leading, so I want the full position size now.")


def sub_orders(api, orders):
    rid, tok = new_run(api.conn)
    r = post_orders(api, tok, orders)
    assert r.status_code == 200, r.text
    return rid, r.json()


# ----------------------------------------------------------------------------- live prices move numbers only
@needs_node
def test_a_live_price_changes_the_numbers_not_the_row(settled, tmp_path):
    j = settled.get("/api/manager-book/IN").json()
    expr = ("(() => { const m = jtMoney(d); "
            f'const close = jtPositions("IN", d, {{}}, m, {{}}), lv = jtPositions("IN", d, {{"{SYM}": {{price: 130, source: "groww", label: "live 10:42"}}}}, m, {{}}); return [close, lv]; }})()')
    close, lv = node(tmp_path, j, expr)
    cells = lambda h: re.findall(r'data-lv="(\w+)"', h)
    assert cells(lv) == cells(close) == ["px", "range", "val", "pnl", "fval", "fpnl"]  # the same cells either way: a tick patches them, nothing is rebuilt
    assert "130" in lv and "130" not in close
    row = lambda h: re.sub(r'<td class="n" data-lv.*?</td>|<td class="rng-cell".*?</td>', "", h.split("<tbody>")[1].split("</tbody>")[0], flags=re.DOTALL)
    assert row(lv) == row(close)  # everything outside the live cells is identical
    page = JS[JS.index("async function pageJineeei("):JS.index("function mbHoldingRow(")]
    live_fn = page[page.index("const liveUpdate"):page.index("const poll")]
    assert "innerHTML" in live_fn and "[data-lv]" in page and "outerHTML" not in live_fn and "insertAdjacentHTML" not in live_fn  # only the data-lv fields are written
    assert f'data-hid="{SYM}"' in lv and "Force sell" in lv


def test_the_live_price_endpoint_follows_what_is_held_and_waiting(settled, monkeypatch):
    from jineeei.web import trades_service

    seen = {}
    monkeypatch.setattr(trades_service, "prices", lambda conn, market, syms, now=None: seen.update(syms=list(syms)) or {"market": market, "hours": {"open": True}, "prices": {s: {"price": 1.0, "source": "groww", "label": "live"} for s in syms}})
    r = settled.get("/api/manager-book/IN/prices")
    assert r.status_code == 200 and sorted(seen["syms"]) == sorted([SYM, "IN002"]) and r.json()["hours"]["open"] is True
    assert settled.get("/api/manager-book/IN/prices", headers={"X-Manager-Token": "abc"}).status_code == 403  # never reachable with a run token


# ----------------------------------------------------------------------------- the owner overrides
def waiting_buy(rapi):
    sym = a_symbol(rapi.conn)
    _rid, out = sub_orders(rapi, [api_buy(sym)])
    eid = rapi.conn.execute("SELECT id FROM manager_exec_orders WHERE symbol = %s AND side = 'buy'", (sym,)).fetchone()[0]
    return sym, eid, out


def test_cancelling_a_waiting_order_needs_a_reason_is_audited_and_frees_the_cash(rapi):
    sym, eid, _ = waiting_buy(rapi)
    r = rapi.post("/api/manager-book/IN/override/cancel", json={"order_id": eid, "reason": "  "}, headers=HDR)
    assert r.status_code == 400 and r.json()["code"] == "reason_required"
    assert rapi.post("/api/manager-book/IN/override/cancel", json={"order_id": eid, "reason": "x" * 400}, headers=HDR).json()["code"] == "reason_long"
    assert rapi.post("/api/manager-book/IN/override/cancel", json={"order_id": eid, "reason": "no"}).status_code in (400, 403)  # needs the owner header
    r = rapi.post("/api/manager-book/IN/override/cancel", json={"order_id": eid, "reason": "Results due tomorrow, too risky"}, headers=HDR)
    assert r.status_code == 200 and r.json()["state"] == "cancelled"
    assert rapi.conn.execute("SELECT state, override_reason FROM manager_exec_orders WHERE id = %s", (eid,)).fetchone() == ("cancelled", "Results due tomorrow, too risky")
    assert rapi.conn.execute("SELECT state FROM manager_plans WHERE symbol = %s", (sym,)).fetchone()[0] == "void"
    assert A.account(rapi.conn, "IN", None, "manager", CFG).reserved == 0.0
    a = rapi.conn.execute("SELECT action, by, detail FROM manager_audit WHERE action = 'override_cancel'").fetchone()
    assert a[1] == "owner" and a[2]["reason"] == "Results due tomorrow, too risky" and a[2]["symbol"] == sym
    assert rapi.post("/api/manager-book/IN/override/cancel", json={"order_id": eid, "reason": "again"}, headers=HDR).json()["code"] == "not_waiting"
    row = next(x for x in rapi.get("/api/manager-book/IN").json()["decisions"]["rows"] if x["symbol"] == sym)
    assert row["status"] == "cancelled" and row["can_cancel"] is False


def test_a_run_token_can_not_override(rapi):
    sym, eid, _ = waiting_buy(rapi)
    _, tok = new_run(rapi.conn)
    from test_manager_api import hdr

    assert rapi.post("/api/manager-book/IN/override/cancel", json={"order_id": eid, "reason": "x"}, headers=hdr(tok)).status_code == 403
    assert rapi.post("/api/manager-book/IN/override/sell", json={"symbol": sym, "reason": "x"}, headers=hdr(tok)).status_code == 403
    assert rapi.post("/api/manager-book/IN/mute", json={"mute": True}, headers=hdr(tok)).status_code == 403


def test_force_sell_needs_a_reason_and_a_held_stock_and_waits_for_the_open_without_a_live_print(rapi):
    sym = held_position(rapi)
    assert rapi.post("/api/manager-book/IN/override/sell", json={"symbol": sym, "reason": ""}, headers=HDR).json()["code"] == "reason_required"
    assert rapi.post("/api/manager-book/IN/override/sell", json={"symbol": "NOPE", "reason": "x"}, headers=HDR).json()["code"] == "not_held"
    out = overrides.force_sell(rapi.conn, "IN", sym, "Results due, getting out", CFG, live={})
    assert out["mode"] == "next_open" and out["price"] is None
    o = rapi.conn.execute("SELECT origin, state, exit_reason, override_reason, sell_all FROM manager_exec_orders WHERE id = %s", (out["order_id"],)).fetchone()
    assert o == ("owner_override", "accepted", "owner_override", "Results due, getting out", True)
    with pytest.raises(AccountError) as e:
        overrides.force_sell(rapi.conn, "IN", sym, "twice", CFG, live={})
    assert e.value.code == "sell_waiting"
    assert rapi.conn.execute("SELECT by, detail FROM manager_audit WHERE action = 'override_force_sell'").fetchone()[1]["mode"] == "next_open"


def test_force_sell_at_a_live_print_fills_at_once_at_that_price(rapi):
    sym = held_position(rapi)
    out = overrides.force_sell(rapi.conn, "IN", sym, "Taking the money", CFG, live={sym: 107.5})
    assert out["mode"] == "live_print" and out["price"] == 107.5
    f = rapi.conn.execute("SELECT side, price, source FROM manager_fills WHERE order_id = %s", (out["order_id"],)).fetchone()
    assert f == ("sell", 107.5, "live")
    assert not A.account(rapi.conn, "IN", None, "manager", CFG).holdings


def test_an_override_trade_is_tagged_scored_separately_and_kept_out_of_the_record_and_the_verdict(rapi):
    from jineeei.manager import baselines

    sym = held_position(rapi)
    out = overrides.force_sell(rapi.conn, "IN", sym, "Owner choice", CFG, now=dt.datetime(2026, 10, 8, 6, 0, tzinfo=UTC), live={sym: 90.0})
    assert out["mode"] == "live_print"
    flat(rapi.conn, sym, 90.0, days=SESSIONS[3:])
    rapi.conn.commit()
    settle(rapi.conn, SESSIONS[4])
    a = A.account(rapi.conn, "IN", SESSIONS[4], "manager", CFG)
    (t,) = a.closed
    assert t.exit_reason == A.OVERRIDE and t.pnl < 0
    assert A.model_trades(a.closed) == [] and A.override_trades(a.closed) == [t]
    m = baselines.metrics(a, baselines._series(rapi.conn, "IN", "manager"))
    assert m["closed_trades"] == 0 and m["win_rate_pct"] is None  # the verdict counts the model's trades only
    j = rapi.get("/api/manager-book/IN").json()
    rec = j["record"]
    assert rec["all"]["n"] == 0 and rec["by_exit"] == [] and rec["owner_override"]["n"] == 1 and rec["owner_override"]["separate"] is True
    assert rec["owner_override"]["trades"][0]["symbol"] == sym
    assert j["sells"][0]["exit"] == "owner override" and j["sells"][0]["override"] is True


# ----------------------------------------------------------------------------- the record by exit reason, lane and stage
def test_the_record_groups_the_models_trades_by_exit_reason_lane_and_stage(settled):
    book = settled.conn
    flat(book, SYM, 111.0, days=SESSIONS[3:])
    book.commit()
    settle(book, SESSIONS[4])
    j = settled.get("/api/manager-book/IN").json()
    rec = j["record"]
    assert rec["all"]["n"] == 2 and rec["owner_override"]["n"] == 0
    by_exit = {r["label"]: r for r in rec["by_exit"]}
    assert set(by_exit) == {"target", "model sell"} and by_exit["target"]["n"] == 1 and by_exit["target"]["win_rate_pct"] == 100.0 and by_exit["target"]["avg_days"] >= 1
    assert {r["label"] for r in rec["by_lane"]} == {"Eve rally", "Breakout"} and {r["label"] for r in rec["by_stage"]} == {"rising", "falling"}
    for g in (rec["by_exit"], rec["by_lane"], rec["by_stage"]):
        assert sum(r["n"] for r in g) == 2 and all({"avg_pct", "median_pct", "win_rate_pct", "avg_days"} <= set(r) for r in g)


def test_a_buy_stores_the_lane_and_stage_it_was_shown(rapi):
    sym = a_symbol(rapi.conn)
    rid, tok = new_run(rapi.conn)
    state.record_served(rapi.conn, rid, "brief", "IN", {"recommended": {"rows": [{"symbol": sym, "lanes": [{"lane": "Eve rally", "status": "pass"}, {"lane": "Breakout"}], "stage": "rising"}]}})
    assert post_orders(rapi, tok, [api_buy(sym)]).status_code == 200
    assert rapi.conn.execute("SELECT context FROM manager_plans WHERE symbol = %s", (sym,)).fetchone()[0] == {"lane": "Eve rally", "stage": "rising"}
    rid2, _tok2 = new_run(rapi.conn)
    other = next(s for s in ("IN001", "IN002", "IN003") if s != sym)
    state.record_served(rapi.conn, rid2, "stock", other, {"stage": {"stage": "falling"}})
    from jineeei.manager import engine

    assert engine.entry_context(rapi.conn, rid2, other) == {"stage": "falling"} and engine.entry_context(rapi.conn, None, other) == {} and engine.entry_context(rapi.conn, rid2, "NOPE") == {}


# ----------------------------------------------------------------------------- the run diary: searches from the transcript
def plant_run(conn, n_search, **cols):
    rid = state.create_run(conn, "IN", "test", "opus")
    lines = [json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Checking."}] + [{"type": "tool_use", "name": "WebSearch", "input": {"query": f"q{i}"}} for i in range(n_search)] +
                                                      [{"type": "tool_use", "name": "Read", "input": {"file_path": "x"}}]}})]
    conn.execute("UPDATE manager_runs SET status = 'done', turns = 5, transcript = %s, web_queries = '[]'::jsonb, tokens_in = 1200, tokens_out = 300, cost_usd = 0.42 WHERE id = %s", ("\n".join(lines) + "\n", rid))
    conn.commit()
    return rid


def test_searches_are_counted_from_the_transcript(book):
    rid = plant_run(book, 3)
    (r,) = [x for x in panel.runs(book, "IN", 10) if x["id"] == rid]
    assert r["searches"] == 3 and r["queries"] == 3 and r["turns"] == 5 and r["tokens_in"] == 1200 and r["cost_usd"] == 0.42
    assert T.search_count({"queries": ["a", "b"], "tool_calls": {"WebSearch": 5}}) == 5 and T.search_count({"queries": ["a", "b"]}) == 2 and T.search_count({}) == 0
    zero = plant_run(book, 0)
    assert [x["searches"] for x in panel.runs(book, "IN", 10) if x["id"] == zero] == [0]


@needs_node
def test_the_run_diary_shows_the_gate_searches_tokens_cost_review_note_and_a_transcript_button(book, tmp_path):
    rid = plant_run(book, 2)
    book.execute("INSERT INTO manager_notes (market, run_id, kind, text) VALUES ('IN', %s, 'review', 'Held up well.')", (rid,))
    book.commit()
    runs = panel.runs(book, "IN", 10)
    html = node(tmp_path, {"runs": runs}, "String(jtRuns('IN', d))")
    for part in ("Gate", "Searches", "Tokens", "Cost-equiv.", "passed", "Review note", f'data-jt-tr="{rid}"', "Held up well."):
        assert part in html, part
    assert re.search(rf"<td>#{rid}</td>.*?<td class=\"n\">5</td><td class=\"n\">2</td>", html, re.DOTALL)  # turns 5, searches 2


# ----------------------------------------------------------------------------- the notifier interface
def test_the_fake_and_telegram_adapters_share_one_interface_and_the_channel_can_be_swapped(monkeypatch):
    from jineeei import notify

    sent = []
    monkeypatch.setattr(notify, "send", lambda text, *a, **k: sent.append(text) or True)
    tg = notifier.TelegramNotifier()
    assert tg.send("hello", "fill") is True and sent == ["hello"]
    fake = notifier.FakeNotifier()
    old = notifier.use(fake)
    try:
        assert notifier.get() is fake
        assert alerts.send("security: denied tool Bash") is True
        assert [(k, "denied tool Bash" in t) for k, t in fake.sent] == [("security", True)]
    finally:
        notifier.use(old)
    assert notifier.get() is old
    for n in (tg, fake):
        assert callable(n.send)


def test_messages_are_built_apart_from_the_channel_and_mute_drops_everything_but_security():
    fake = notifier.FakeNotifier()
    old = notifier.use(fake)
    try:
        fill = {"symbol": "INFY", "side": "buy", "units": 10, "price": 100.0, "gross": 1000.0, "fees": 1.0, "trade_date": "2026-10-06"}
        order_ = {"exit_reason": None, "reason": "Stage rising"}
        alerts.order_placed("IN", {"symbol": "INFY", "side": "buy", "money": 1000.0, "reason": "Stage rising"}, muted=False)
        alerts.fill("IN", fill, order_, muted=False)
        sell = fill | {"side": "sell", "realised": 50.0}
        alerts.fill("IN", sell, {"exit_reason": "target", "reason": "x"}, muted=False)
        kinds = [k for k, _ in fake.sent]
        assert kinds == ["order", "fill", "exit"] and "INFY" in fake.sent[1][1] and "target" in fake.sent[2][1].lower()
        before = len(fake.sent)
        alerts.order_placed("IN", {"symbol": "INFY", "side": "buy", "money": 1.0, "reason": "x"}, muted=True)
        alerts.fill("IN", fill, order_, muted=True)
        alerts.fill("IN", sell, {"exit_reason": "stop", "reason": "x"}, muted=True)
        assert len(fake.sent) == before  # muted: dropped
        assert alerts.send("kill switch changed", muted=True) is True and fake.sent[-1][0] == "security"  # a security alert is never muted
        assert notifier.deliver("nav line", "nav", muted=True) is False and notifier.deliver("nav line", "nav", muted=False) is True
    finally:
        notifier.use(old)


def test_the_mute_toggle_is_saved_audited_and_owner_only(rapi):
    assert rapi.post("/api/manager-book/IN/mute", json={"mute": True}, headers=HDR).json() == {"muted": True}
    assert rapi.get("/api/manager-book/IN").json()["muted"] is True
    assert rapi.conn.execute("SELECT count(*) FROM manager_audit WHERE action = 'mute'").fetchone()[0] == 1
    assert rapi.post("/api/manager-book/IN/mute", json={"mute": False}, headers=HDR).json() == {"muted": False}
    assert rapi.post("/api/manager-book/IN/mute", json={"mute": True}).status_code in (400, 403)


# ----------------------------------------------------------------------------- the brief
def test_the_brief_carries_exit_evidence_as_facts_and_optional_catalysts_and_movers(rapi, monkeypatch):
    from jineeei.manager import evidence
    from jineeei.research import exit_study, observe_stats

    monkeypatch.setattr(exit_study, "latest", lambda conn, m: {"ok": True, "window": "2024-2026", "stored_at": "2026-12-01", "exit_policy": "v0", "sets": {"pooled": {
        "policies": {"p0": {"check": {"n": 80, "avg": 0.004, "monthly": 0.011, "hit": 0.48}}, "v0": {"check": {"n": 80, "avg": 0.006, "monthly": 0.02, "hit": 0.5}}},
        "hold": {"h20": {"label": "hold 20d", "check": {"hold": {"n": 80, "avg": 0.03, "monthly": 0.05, "hit": 0.6, "under_avg": 4.0, "worst5": -0.12}}}}}}})
    monkeypatch.setattr(observe_stats, "latest", lambda conn, m: {"ran_at": "2026-12-02", "baseline": {"top10": {"n": 120, "ret10": {"mean": 0.021, "share_pos": 0.57}}}})
    ev = evidence.exit_evidence(rapi.conn, "IN")
    assert ev["exit_study"]["available"] and ev["observation"]["available"]
    text = " ".join(ev["facts"])
    assert "P_hold" in text and "+5.00%" in text and "v0" in text and "+2.00%" in text and "top 10 held two weeks with no stop" in text and "+2.10%" in text
    assert "evidence, not instructions" in ev["note"] and "stays your choice" in ev["note"]
    b = brief.build(rapi.conn, "IN", CFG)
    assert "exit_evidence" in b and b["exit_evidence"]["facts"]
    cat = b["catalysts"]
    assert "OPTIONAL" in cat["optional_context"] and "movers_explained" in cat and "tomorrow" in cat
    prompt = (ROOT / "config/manager").rglob("*")  # the prompt gets no push to use them
    for p in prompt:
        if p.is_file() and p.suffix in (".md", ".txt"):
            body = p.read_text().lower()
            assert not re.search(r"(must|always|should) (use|check|read|consult) (the )?(tomorrow|catalyst|mover)", body), p


def test_a_missing_study_is_said_so_not_invented(rapi, monkeypatch):
    from jineeei.manager import evidence
    from jineeei.research import exit_study, observe_stats

    monkeypatch.setattr(exit_study, "latest", lambda conn, m: None)
    monkeypatch.setattr(observe_stats, "latest", lambda conn, m: None)
    ev = evidence.exit_evidence(rapi.conn, "IN")
    assert ev["exit_study"]["available"] is False and ev["observation"]["available"] is False
    assert not [f for f in ev["facts"] if "Exit study" in f or "Observation" in f]


def test_evaluator_not_computed_is_none_in_the_catalysts_not_red_mark_zero():
    v = brief._evaluator_view
    assert v({"verdict": "red", "mark": 0}) == {"verdict": None, "mark": None, "note": "not computed"}
    assert v({"verdict": "red", "mark": None}) == {"verdict": None, "mark": None, "note": "not computed"}
    assert v({"verdict": None, "mark": None}) == {"verdict": None, "mark": None, "note": "not computed"}
    assert v({"computed": False, "verdict": "green", "mark": 70}) == {"verdict": None, "mark": None, "note": "not computed"}
    assert v({"verdict": "red", "mark": 12}) == {"verdict": "red", "mark": 12}
    assert v({"verdict": "green", "mark": 81}) == {"verdict": "green", "mark": 81}


def test_a_stored_zero_mark_is_re_evaluated_not_trusted(mkt, monkeypatch):
    from jineeei.research import evaluator, news_catalyst

    cur = evaluator.load_config()["version"]
    monkeypatch.setattr(evaluator, "latest", lambda conn, m, syms: {"AAA": {"version": cur, "mark": 0, "verdict": "red"}, "BBB": {"version": cur, "mark": 64, "verdict": "green"}})
    redone = []
    monkeypatch.setattr(evaluator, "evaluate", lambda conn, m, syms, as_of: redone.extend(syms) or [{"symbol": s, "mark": None, "verdict": None, "text": "Not computed"} for s in syms])
    out = news_catalyst.evaluator_marks(mkt, "IN", ["AAA", "BBB"], None)
    assert redone == ["AAA"]  # the stored 0 is made again, the stored 64 is trusted
    assert out["BBB"]["mark"] == 64 and out["AAA"]["mark"] is None and out["AAA"]["verdict"] is None and out["AAA"]["computed"] is False


# ----------------------------------------------------------------------------- the reasons
@pytest.mark.parametrize("text", [
    "Stage rising since the September quarter results beat estimates and the order book grew by a third over the year.",
    "A very long unbroken reason that goes on and on about margins, demand, pricing power and the balance sheet strength seen in Sep 2026 quarterly numbers.",
    "Short.",
    "One sentence ends here. Then a second long sentence follows that would otherwise be cut mid-word in the middle of Sep 2026 qu",
])
def test_the_two_line_display_cuts_at_word_or_sentence_boundaries(text):
    full = text
    out = panel.two_lines(full, 60)
    assert len(out.split("\n")) <= 2
    for line in out.split("\n"):
        assert len(line) <= 61
        if line.endswith("…"):
            body = line[:-1].rstrip()
            assert body == "" or any(w == body.split()[-1] for w in full.split()) or body[-1] in ".!?"  # ends on a whole word
    assert "qu…" not in out and not re.search(r"\bSep 2026 qu\b", out)


def test_the_full_reason_is_stored_and_trimming_never_changes_it(rapi):
    sym = a_symbol(rapi.conn)
    sub_orders(rapi, [api_buy(sym, reason=LONG_REASON)])
    assert rapi.conn.execute("SELECT reason FROM manager_exec_orders WHERE symbol = %s AND side = 'buy'", (sym,)).fetchone()[0] == LONG_REASON
    (x,) = rapi.get("/api/manager-book/IN").json()["decisions"]["rows"]
    assert x["reason_full"] == LONG_REASON and x["reason"] != x["reason_full"]
    words = set(LONG_REASON.replace("\n", " ").split())
    for line in x["reason"].split("\n"):
        assert len(line) <= 111
        last = line.rstrip("…").rstrip().split()[-1].strip(".,;")
        assert last in {w.strip(".,;") for w in words}, line  # every line ends on a whole word


# ----------------------------------------------------------------------------- the export
def test_the_csv_export_has_every_table_skips_simulated_rows_and_is_formula_safe(settled):
    book = settled.conn
    for what in export.WHAT:
        r = settled.get(f"/api/manager-book/IN/export?what={what}")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv") and "attachment" in r.headers.get("content-disposition", "")
        assert next(csv.reader(io.StringIO(r.text)))  # a header row at least
    assert settled.get("/api/manager-book/IN/export?what=secrets").status_code == 400
    assert settled.get("/api/manager-book/IN/export?what=orders", headers={"X-Manager-Token": "abc"}).status_code == 403
    book.execute("UPDATE manager_exec_orders SET reason = '=HYPERLINK(\"http://x\")' WHERE symbol = %s", (SYM,))
    book.commit()
    rows = list(csv.DictReader(io.StringIO(settled.get("/api/manager-book/IN/export?what=orders").text)))
    assert rows and all(not (r["reason"] or "").startswith("=") for r in rows) and any((r["reason"] or "").startswith("'=") for r in rows)
    assert export._safe(5.0) == 5.0 and export._safe("-3.5") == "-3.5" and export._safe("+cmd") == "'+cmd" and export._safe("@x") == "'@x"


# ============================================================================= round 2: minimise, the live run card, always-on tiles and chart, the simulated section
from test_manager_api import hdr

from jineeei.manager import accounts, engine, runner
from jineeei.manager import config as mcfg
from jineeei.manager import progress as P
from jineeei.manager.accounts import AccountError as AcctError
from jineeei.research import paper

TOKEN_SAMPLE = "v1.7.IN.1999999999.abcdef0123.0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"  # gitleaks:allow (fake value: tests that secrets are redacted)


def stream(*events):
    return [json.dumps(e) for e in events]


def tool_use(tid, name, **inp):
    return {"type": "assistant", "message": {"id": "m" + tid, "content": [{"type": "tool_use", "id": tid, "name": name, "input": inp}]}}


def tool_result(tid, text="ok", is_error=False):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": tid, "content": [{"type": "text", "text": text}], "is_error": is_error}]}}


def say(text):
    return {"type": "assistant", "message": {"id": "t", "content": [{"type": "text", "text": text}]}}


@needs_node
def test_the_heading_is_account_india_and_account_us(tmp_path):
    ctl = {"exists": True, "status": "active", "mode": "paper", "requests": [], "audit": [], "models": [], "modes": {"options": [{"enabled": False, "locked_reason": "real money is locked"}]}, "guardrails": {}}
    for m, name, want in (("IN", "My India paper account", "Account: India"), ("US", "My US paper account", "Account: US"), ("IN", "India", "Account: India"), ("US", None, "Account: US")):
        html = node(tmp_path, {"account_ctl": dict(ctl, name=name)}, f'String(jtShortName(d.account_ctl.name, "{m}"))')
        assert want == f"Account: {html}", (m, name, html)
    src = JS[JS.index("function jtAccount("):JS.index("function jtAccount(") + 3000]
    assert "`Account: ${esc(jtShortName(" in src and "paper (fake money)" in src and "real money: locked" in src  # the badges stay


@needs_node
def test_every_section_minimises_and_the_state_survives_an_update_and_a_tick(settled, tmp_path):
    j = settled.get("/api/manager-book/IN").json()
    names = [n for n, _ in node(tmp_path, j, 'jtSections("IN", d, live)') if n not in ("banners", "progress", "progress-full")]  # the run tile is not a minimisable section
    assert {"header", "chart", "account", "decisions", "positions", "waiting", "record", "buys", "sells", "test", "money", "ledger", "audit", "export", "runs", "notes", "settings"} >= set(names) and len(names) >= 14
    # defaults: the account, run diary, buys, sells, money in and out, ledger, audit log, record, notes and settings are closed; tiles, chart, holdings, waiting orders and decisions are open
    closed = {"account", "runs", "buys", "sells", "money", "ledger", "audit", "record", "notes", "settings"}
    dflt = json.loads(node(tmp_path, j, 'JSON.stringify(Object.fromEntries(' + json.dumps(sorted(closed | {"header", "chart", "decisions", "positions", "waiting", "export"})) + '.map((k) => [k, !!jtMinState("IN")[k]])))'))
    assert all(dflt[k] for k in closed) and not any(v for k, v in dflt.items() if k not in closed), dflt
    assert all(f"sim-{k}" in node(tmp_path, j, "Object.keys(JT_MIN_DEFAULT).join()") for k in ("record", "buys", "sells", "money", "ledger"))  # the simulated section has its own keys
    allmin = {n: True for n in names}
    secs = dict(node(tmp_path, j, f'jtSections("IN", d, live, {json.dumps(allmin)})'))
    for n in names:
        html = secs[n]
        assert f'data-jt-min="{n}"' in html and 'role="button"' in html and 'tabindex="0"' in html and 'aria-expanded="false"' in html and "jt-chev" in html and "jt-mini" in html, n
        assert 'class="jt-body"' not in html, n  # a minimised section renders no body at all
    assert "last run #" in secs["runs"] or "no runs yet" in secs["runs"]
    assert "active" in secs["account"] and "₹" in secs["account"]
    assert re.search(r"Buys: \d+ · (₹[\d,]+ invested|none filled yet)( · \d{1,2} \w{3})?<", secs["buys"]), secs["buys"][-200:]  # "Buys: 3 · ₹23,716 invested · 6 Dec"
    assert re.search(r"Sells: (nothing sold yet|\d+ · [+−]₹[\d,]+)<", secs["sells"]), secs["sells"][-200:]
    # an open section has its body and aria-expanded true
    opened = dict(node(tmp_path, j, 'jtSections("IN", d, live, {})'))
    assert all('aria-expanded="true"' in opened[n] and 'class="jt-body"' in opened[n] for n in names)
    # the choice is remembered per market and section, and a live tick (live prices) leaves every section but the number fields untouched
    st = node(tmp_path, j, '(jtSetMin("IN", "positions", true), jtSetMin("US", "positions", false), [jtMinState("IN").positions, jtMinState("US").positions, null])')
    assert st[:2] == [True, False] and st[2] is None  # per market and section
    tick = {"IN000": {"px": 123.0, "chg": 1.0}}
    a = dict(node(tmp_path, j, 'jtSections("IN", d, {})'))
    b = dict(node(tmp_path, dict(j, __live=tick), 'jtSections("IN", d, {})'))
    assert a == b  # the key never holds a live price: a price tick re-renders no section


@needs_node
def test_a_minimised_lazy_section_has_no_chart_donut_or_test_canvas_to_draw_or_fetch(settled, tmp_path):
    j = with_test(settled.get("/api/manager-book/IN").json())
    closed = dict(node(tmp_path, j, 'jtSections("IN", d, {}, {chart: true, header: true, "sim-chart": true, "sim-header": true})'))
    opened = dict(node(tmp_path, j, 'jtSections("IN", d, {}, {})'))
    assert 'id="jt-chart"' in opened["chart"] and 'id="jt-donut"' in opened["header"] and 'id="jt-simchart"' in opened["sim-chart"] and 'id="jt-simdonut"' in opened["sim-header"]
    for k, el in (("chart", "jt-chart"), ("header", "jt-donut"), ("sim-chart", "jt-simchart"), ("sim-header", "jt-simdonut")):
        assert el not in closed[k]
    page = JS[JS.index("async function pageJineeei("):JS.index("function mbHoldingRow(")]
    assert "$(`#jt-${ns}chart`, body)" in page and "$(`#jt-${ns}donut`, body)" in page  # draw() needs the element: nothing is drawn for a section that has no body
    # a test master that is minimised takes the simulated sections with it
    gone = [n for n, _ in node(tmp_path, j, 'jtSections("IN", d, {}, {test: true})')]
    assert "test" in gone and not [n for n in gone if n.startswith("sim-")]



def with_test(j):
    """The same account as a simulated test: the shared renderers read d.test in the shape of the real data (series named account / index like the server does)."""
    ch = j["chart"] or {"dates": [], "series": {}}
    series = {"account": ch["series"].get("manager", []), "index": ch["series"].get("index", [])} if ch.get("series") else {}
    t = dict(j, badge="simulated", exists=True, runs=1, note="Throwaway account.", chart=dict(ch, series=series), live_symbols=[], holdings=j["positions"])
    return dict(j, test=t)


@needs_node
def test_the_simulated_section_is_the_same_renderers_as_the_real_one(settled, tmp_path):
    """Parity: every component the simulated section shows is drawn by the same code as the real section, so the columns, order and formats cannot drift apart."""
    j = with_test(settled.get("/api/manager-book/IN").json())
    s = sections(tmp_path, j)
    real = [n for n, _ in node(tmp_path, j, 'jtSections("IN", d, live)') if not n.startswith("sim-") and n not in ("banners", "progress", "progress-full", "test")]
    sim = [n[4:] for n in s if n.startswith("sim-")]
    assert sim and [n for n in real if n in sim] == sim  # the simulated sections are the real ones, in the same order
    order = [n for n, _ in node(tmp_path, j, 'jtSections("IN", d, live)')]
    assert order.index("account") + 1 == order.index("progress") == order.index("progress-full") - 1 and order.index("chart") < order.index("account") < order.index("decisions")  # Account and the run tile are one row, the full list sits below it
    assert set(real) - set(sim) == {"account", "runs", "audit", "export", "settings", "notes"} & set(real)  # only the owner's controls and the diary are left out
    th = lambda h: [re.sub(r"<[^>]+>", "", x) for x in re.findall(r"<th(?: [^>]*)?>(.*?)</th>", h, flags=re.DOTALL)]
    for k in ("positions", "buys", "sells", "ledger", "money", "record"):
        assert th(s[k]) == th(s["sim-" + k]), k  # the same columns in the same order
    assert th(s["positions"]) == ["Stock", "Qty", "Average", "Market price (1d%)", "52w range", "Current (invested)", "Profit", "Days held (of max, sessions)", "Stop / target", "Why"]
    lv = lambda h: re.findall(r'data-lv="(\w+)"', h)
    assert lv(s["positions"]) == lv(s["sim-positions"])  # the same live-patched cells
    label = lambda h: re.findall(r'<div class="label">(.*?)</div>', h)
    assert label(s["sim-header"]) == label(s["header"])[:len(label(s["sim-header"]))] and len(label(s["header"])) > len(label(s["sim-header"]))  # the same tiles, minus the manager's own
    strip = lambda h: re.sub(r"<button[^>]*data-jt-(force|cancel)[^>]*>.*?</button>", "", h.replace("sim-", "").replace("jt-sim", "jt-").replace('data-jt-ns="sim"', 'data-jt-ns=""'), flags=re.DOTALL)
    for k in ("waiting", "record", "money"):
        a, b = strip(s[k]), strip(s["sim-" + k])
        assert re.sub(r'<span class="chip[^>]*>simulated test</span>\s*', "", b) == a or th(a) == th(b), k
    src = JS[JS.index("function jtParts("):JS.index("function jtRuns(")]
    assert src.count("jtPositions(") == 1 and src.count("jtBuys(") == 1 and "function jtSimTiles" not in JS and "function jtHoldings" not in JS  # one renderer per component


@needs_node
def test_positions_use_the_trades_renderer_with_the_52w_range_the_value_and_the_manager_columns(settled, tmp_path):
    j = settled.get("/api/manager-book/IN").json()
    p = j["positions"][0]
    assert p["low_52w"] is not None and p["high_52w"] is not None and p["low_52w"] <= p["high_52w"]
    pos = sections(tmp_path, j)["positions"]
    assert "rng-track" in pos and "of range" in pos and 'class="rng-l">L<' in pos and 'class="rng-h">H<' in pos  # the L-H bar with the marker and "NN% of range"
    assert re.search(r"invested ₹[\d,]+\.\d\d", pos)  # "Current (invested)": the value with what was invested under it
    assert "of " in pos and "sessions" in pos  # days held of the max hold, in sessions
    assert "<tfoot>" in pos and "thesis: no stop" not in pos
    # the marker and the percentage move with the live price (no re-render): a price above the high moves the high up, so the marker sits at 100%
    out = node(tmp_path, j, '(() => { const m = jtMoney(d), h = jtAsHolding(d.positions[0]); const x = jtHoldCtx("IN", {}, {}); const hi = d.positions[0].high_52w;'
                           ' return [rangePos(h, hi + 50), rangePos(h, d.positions[0].low_52w - 10), rangePos(h, (h.low_52w + h.high_52w) / 2), rangeBar(h, hi + 50, "IN"), x.px(h) === d.positions[0].last_px]; })()')
    assert out[0] == 1 and out[1] == 0 and abs(out[2] - 0.5) < 1e-9 and "100% of range" in out[3] and out[4] is True
    # sorting: a header click changes the order key, not the data
    asc = node(tmp_path, dict(j, positions=[j["positions"][0], dict(j["positions"][0], symbol="ZZZ")]), 'jtPositions("IN", d, {}, jtMoney(d), {ui: {hs: {"": {k: "symbol", dir: "desc"}}}})')
    assert asc.index("ZZZ") < asc.index(SYM) and 'sorted-desc' in asc
    no_stop = dict(j, positions=[dict(p, plan=dict(p["plan"], stop_px=None, to_stop_pct=None, thesis="Order book"))])
    assert "thesis: no stop" in sections(tmp_path, no_stop)["positions"]


def test_the_panel_positions_carry_the_52_week_range_from_the_last_252_stored_sessions(rapi):
    sym = a_symbol(rapi.conn)
    iid = rapi.conn.execute("SELECT id FROM instruments WHERE market = 'IN' AND symbol = %s ORDER BY (series = 'EQ') DESC LIMIT 1", (sym,)).fetchone()[0]
    base = dt.date(1990, 1, 1)
    for i in range(300):  # 300 sessions older than everything stored; the oldest 40 carry absurd extremes and are older than the last 252 stored sessions
        px, hi_ = (10.0, 1000000.0) if i < 40 else (100.0 + (i % 7), 101.0 + (i % 7))
        extra = {"instrument_id": iid, "trade_date": base + dt.timedelta(days=i), "open": px, "high": hi_, "low": px - 1, "close": px, "adj_close": px, "volume": 1000, "source": "test"}
        rapi.conn.execute(f"INSERT INTO ohlcv_daily ({', '.join(extra)}) VALUES ({', '.join(['%s'] * len(extra))}) ON CONFLICT DO NOTHING", list(extra.values()))
    set_bar(rapi.conn, sym, SESSIONS[-1], 150.0, 190.0, 149.0, 160.0)  # today's high is in the range
    rapi.conn.commit()
    rows = rapi.conn.execute("SELECT low, high, close FROM ohlcv_daily WHERE instrument_id = %s AND close IS NOT NULL ORDER BY trade_date DESC LIMIT 252", (iid,)).fetchall()
    want = (min(float(r[0] if r[0] is not None else r[2]) for r in rows), max(float(r[1] if r[1] is not None else r[2]) for r in rows))
    got = panel.range_252(rapi.conn, "IN", [sym])[sym]
    assert got == want and got[1] < 1000000.0 and got[1] >= 190.0  # the last 252 stored sessions, today's high included, the older extremes out
    assert panel.RANGE_SESSIONS == 252 and panel.range_252(rapi.conn, "IN", []) == {}


@needs_node
def test_the_run_tile_is_compact_and_the_full_list_opens_below_the_row(tmp_path):
    steps = [{"key": f"s{i}", "label": f"Step {i}", "detail": f"detail {i}" if i == 6 else "", "state": "done" if i < 6 else "active" if i == 6 else "waiting", "kind": "step", "depth": 0, "at": None} for i in range(10)]
    card = {"run_id": 7, "open": True, "status": "running", "pct": 55, "title": "Run #7 · normal", "elapsed_s": 40, "started_at": "2026-12-07T04:00:00Z", "steps": steps, "stoppable": True}
    d = {"progress": card, "account_ctl": {"exists": True}}
    tile = node(tmp_path, d, 'jtRunTile("IN", d, false)')
    assert "Run in progress" in tile and "55%" in tile and "started" in tile and 'role="progressbar"' in tile and "Show all 10 steps" in tile
    shown = re.findall(r'data-k="(s\d+)"', tile)
    assert shown == ["s3", "s4", "s5", "s6"]  # the last 3 steps above the current one, which is the newest in view
    assert tile.count("fade f") == 3 and "detail 6" in tile and "Step 7" not in tile  # waiting steps are not shown
    assert node(tmp_path, d, 'jtRunFullCard("IN", d)') is None  # compact by default
    full = node(tmp_path, d, '(jtSetRunView("IN", 7, true), jtRunFullCard("IN", d))')
    assert full.count('<li class="jt-step') == 10 and "Minimise" in full
    other = node(tmp_path, dict(d, progress=dict(card, run_id=8)), 'jtRunFullCard("IN", d)')
    assert other is None  # a new run starts compact
    done = node(tmp_path, {"progress": dict(card, open=False, stoppable=False, status="done", pct=100, steps=[dict(x, state="done") for x in steps])}, 'jtRunTile("IN", d, false)')
    assert re.findall(r'data-k="(s\d+)"', done) == ["s6", "s7", "s8", "s9"] and "Last run #7" in done and "Stop this run" not in done  # the final step stands in the tile
    none = node(tmp_path, {"progress": None}, 'jtRunTile("IN", d, false)')
    assert "No run yet" in none
    css = (STATIC / "app.css").read_text()
    assert 'data-sec="progress"] > .card { position: absolute; inset: 0' in css and "overflow: hidden" in css  # the tile never makes the row taller


# ----------------------------------------------------------------------------- the steps parser
def planted_run():
    return stream(
        {"type": "system", "subtype": "init", "tools": ["mcp__jineeei__get_brief", "mcp__jineeei__get_stock", "mcp__jineeei__submit_paper_orders", "WebSearch"], "model": "opus"},
        say("I will read the panel first. Then I will look at the best names. A third sentence follows."),
        {"type": "assistant", "message": {"id": "x", "content": [{"type": "thinking", "thinking": "SECRET INNER THOUGHTS about " + TOKEN_SAMPLE}]}},
        tool_use("b1", "mcp__jineeei__get_brief"), tool_result("b1", "brief text"),
        say("INFY looks interesting because the lane is Eve rally and the evaluator is green " + "x" * 400),
        tool_use("s1", "mcp__jineeei__get_stock", symbol="infy", token=TOKEN_SAMPLE, secret="do-not-show"), tool_result("s1", "facts"),
        tool_use("w1", "WebSearch", query="Infosys results guidance " + TOKEN_SAMPLE, domains=["x"]),
        tool_result("w1", "Results: <script>alert(1)</script> https://example.com/a https://example.org/b"),
        tool_use("o1", "mcp__jineeei__submit_paper_orders", orders=[{"symbol": "INFY", "token": TOKEN_SAMPLE}]), tool_result("o1", "accepted"),
        {"type": "result", "subtype": "success", "num_turns": 6, "usage": {"input_tokens": 1000, "output_tokens": 200}, "total_cost_usd": 0.42, "duration_ms": 61000},
    )


def test_steps_from_a_planted_stream_gives_the_steps_in_order_with_trimmed_notes_and_no_secrets():
    st = P.new_progress("manual", "normal")
    rows = P.steps_from(planted_run(), st)
    keys = [r["key"] for r in rows]
    for k in ("model", "brief", "stock:INFY", "orders"):
        assert k in keys, k
    assert keys.index("model") < keys.index("brief") < keys.index("stock:INFY") < keys.index("orders") and keys[-1] in ("done", "result") or rows[-1]["label"].startswith("Done")
    notes = [r for r in rows if r["kind"] == "note"]
    assert len(notes) == 2 and notes[0]["label"] == "I will read the panel first."  # one sentence only
    assert all(len(n["label"]) <= P.NOTE_MAX for n in notes) and notes[1]["label"].endswith("…")  # trimmed to 160 characters
    blob = json.dumps(rows)
    assert "SECRET INNER THOUGHTS" not in blob  # the model's thinking is never shown
    assert TOKEN_SAMPLE not in blob and "v1.7.IN" not in blob and "0123456789abcdef0123456789abcdef" not in blob  # the run token never reaches a step
    assert "do-not-show" not in blob  # tool inputs other than the symbol and the query are never shown
    assert any(r["label"].startswith("News: 'Infosys results guidance") for r in rows)
    pcts = [r["pct"] for r in rows if r["pct"] is not None]
    assert pcts == sorted(pcts) and pcts[-1] == 100  # the estimate only moves forward
    assert P.WEIGHTS["model"] == 25 and P.WEIGHTS["brief"] == 40 and P.WEIGHTS["stocks_to"] == 80 and P.WEIGHTS["orders"] == 90


def test_steps_text_from_a_search_result_is_escaped_by_the_page(tmp_path):
    st = P.new_progress("manual", "normal")
    rows = P.steps_from(stream(tool_use("w1", "WebSearch", query="<script>alert(1)</script>"), tool_result("w1", "x")), st)
    card = {"run_id": 1, "open": False, "status": "done", "pct": 100, "title": "Run #1 · normal", "elapsed_s": 5, "started_at": "2026-12-06T12:00:00Z", "steps":
            [{"key": r["key"], "label": r["label"], "detail": r["detail"], "state": r["state"], "kind": r["kind"], "depth": 0, "at": None} for r in rows]}
    if shutil.which("node"):
        html = node(tmp_path, {"progress": card, "account_ctl": {"exists": True}}, 'jtRunTile("IN", d, false) + jtRunFullCard("IN", Object.assign(d, {})) + (jtSetRunView("IN", 1, true), jtRunFullCard("IN", d))')
        assert "<script>" not in html and "&lt;script&gt;" in html


# ----------------------------------------------------------------------------- the data step, the gate, the endpoint, polling
def test_the_gate_data_step_carries_the_per_area_figures_and_a_blocked_gate_ends_the_card_with_the_reason(rapi, tmp_path, monkeypatch):
    areas = [{"label": "Prices", "pct": 100.0}, {"label": "News", "pct": 95.0}, {"label": "Fundamentals", "pct": 92.0}]
    monkeypatch.setattr(brief, "data_section", lambda *a, **k: {"blocked": None, "pct": 95.7, "areas": areas})
    accounts.request_run(rapi.conn, "IN", "normal", CFG)
    prep = runner.prepare(rapi.conn, "IN", tmp_path / "ok", trigger="manual")
    assert prep["blocked"] is None
    card = P.card(rapi.conn, prep["run_id"], "IN")
    by = {s["key"]: s for s in card["steps"]}
    assert by["wait"]["state"] == "done" and "picked up" in by["wait"]["detail"] and by["checks"]["state"] == "done"
    assert by["data"]["state"] == "done" and "prices 100%" in by["data"]["detail"] and "news 95%" in by["data"]["detail"] and "fundamentals 92%" in by["data"]["detail"] and "passed" in by["data"]["detail"]
    assert by["model"]["state"] == "active" and card["open"] is True and 0 < card["pct"] < 100
    rapi.conn.execute("UPDATE manager_runs SET status = 'done' WHERE id = %s", (prep["run_id"],))
    rapi.conn.commit()
    # a blocked data gate: the card ends with the reason and the bar stops below the data milestone
    monkeypatch.setattr(brief, "data_section", lambda *a, **k: {"blocked": "news coverage 40% is under the 90% floor", "pct": 40.0, "areas": [{"label": "News", "pct": 40.0}]})
    accounts.request_run(rapi.conn, "IN", "normal", CFG)
    out = runner.prepare(rapi.conn, "IN", tmp_path / "bad", trigger="manual")
    assert out["blocked"]
    c2 = P.card(rapi.conn, out["run_id"], "IN") if out.get("run_id") else P.latest(rapi.conn, "IN", CFG)
    assert c2 and c2["open"] is False and c2["failed"] and "news 40%" in json.dumps(c2["steps"]) and c2["pct"] < P.WEIGHTS["data"] + 1
    assert [s["state"] for s in c2["steps"] if s["key"] == "data"] == ["failed"]


def test_the_progress_endpoint_is_local_only_cheap_and_reads_no_transcript(panel_api):
    rid = state.create_run(panel_api.conn, "IN", "manual", "opus")
    panel_api.conn.execute("UPDATE manager_runs SET transcript = %s, state = %s::jsonb WHERE id = %s", ("SECRET TRANSCRIPT " + TOKEN_SAMPLE, json.dumps({"note": "STATE SECRET"}), rid))
    P.add(panel_api.conn, rid, [P._step("model", "Starting the sandboxed model", "x", "done", 25)])
    r = panel_api.get(f"/api/manager-book/IN/run/{rid}/progress")
    assert r.status_code == 200 and r.json()["run_id"] == rid and r.json()["pct_note"] == "estimate"
    assert "SECRET" not in r.text and TOKEN_SAMPLE not in r.text
    assert panel_api.get("/api/manager-book/IN/run/99999/progress").status_code == 404 and panel_api.get(f"/api/manager-book/US/run/{rid}/progress").status_code == 404
    assert panel_api.get(f"/api/manager-book/IN/run/{rid}/progress", headers={"X-Manager-Token": "x"}).status_code == 403  # a run token never reads the panel
    assert panel_api.get("/api/manager-book/IN/progress").json()["card"]["run_id"] == rid
    src = Path(P.__file__).read_text()
    card_src = src[src.index("def card("):src.index("def data_detail(")]
    assert "transcript" not in card_src.replace("never the transcript", "") and "FROM manager_runs" in card_src and "manager_run_steps" in src


@needs_node
def test_polling_stops_when_the_run_ends_and_pauses_when_the_tab_is_hidden(tmp_path):
    for expr, want in (('jtPollWanted({open: true}, true)', True), ('jtPollWanted({open: true}, false)', False), ('jtPollWanted({open: false}, true)', False), ('jtPollWanted(null, true)', False)):
        assert node(tmp_path, {}, expr) is want, expr
    page = JS[JS.index("async function pageJineeei("):JS.index("function mbHoldingRow(")]
    assert "setInterval(progFetch, 2000)" in page and "clearInterval(progTimer)" in page and "was.sig !== r.sig" in page  # every 2 s, stops when closed, replaces nothing when the steps are the same


# ----------------------------------------------------------------------------- Stop this run
def test_stop_this_run_needs_a_reason_is_audited_returns_423_for_that_run_only_and_leaves_the_kill_switch_alone(rapi):
    sym = a_symbol(rapi.conn)
    rid, tok = new_run(rapi.conn, trigger="manual")
    rid2, tok2 = new_run(rapi.conn, trigger="timer")
    rapi.conn.execute("UPDATE manager_runs SET status = 'running' WHERE id IN (%s, %s)", (rid, rid2))
    rapi.conn.commit()
    assert rapi.post(f"/api/manager-book/IN/run/{rid}/stop", json={"reason": ""}, headers=HDR).status_code in (400, 422)
    assert rapi.post(f"/api/manager-book/IN/run/{rid}/stop", json={"reason": "  "}, headers=HDR).status_code in (400, 422)
    assert rapi.post(f"/api/manager-book/IN/run/{rid}/stop", json={"reason": "Stopping it while testing the page."}, headers={"X-Manager-Token": tok} | HDR).status_code == 403  # never with a run token
    ok = rapi.post(f"/api/manager-book/IN/run/{rid}/stop", json={"reason": "Stopping it while testing the page."}, headers=HDR)
    assert ok.status_code == 200 and ok.json()["stopping"] is True
    assert rapi.conn.execute("SELECT action, detail FROM manager_audit WHERE action = 'run_stop'").fetchone()[1]["run"] == rid
    ev = rapi.post(f"/api/manager/IN/runs/{rid}/events", json={"lines": []}, headers=hdr(tok))
    assert ev.status_code == 423 and ev.json()["code"] == "run_stopped"
    assert post_orders(rapi, tok, [api_buy(sym)]).status_code == 423
    assert rapi.get("/api/manager/IN/brief", headers=hdr(tok)).status_code == 423
    assert rapi.post(f"/api/manager/IN/runs/{rid2}/events", json={"lines": []}, headers=hdr(tok2)).status_code == 200  # another run is untouched
    assert state.killed(rapi.conn, CFG) is None  # the global kill switch is not set
    assert rapi.post(f"/api/manager-book/IN/run/{rid}/stop", json={"reason": "Again, to be sure."}, headers=HDR).status_code == 409  # already stopping
    with pytest.raises(AcctError):
        accounts.stop_run(rapi.conn, "IN", 987654, "no such run")
    c = P.card(rapi.conn, rid, "IN")
    assert c["stop"]["reason"].startswith("Stopping it") and c["stoppable"] is False


# ----------------------------------------------------------------------------- tiles and chart before the first settle
def fresh_account(book):
    A.ensure_account(book, "IN", "manager", CFG, today=START)
    book.commit()


TILE_KEYS = ["value", "twr", "profit", "today", "cur", "inv", "cash", "risk", "pos", "vs-shadow", "vs-control", "vs-me", "verdict", "fees"]


@needs_node
def test_every_tile_and_the_chart_frame_exist_before_the_first_settle_and_say_so(panel_api, tmp_path):
    fresh_account(panel_api.conn)
    j = panel_api.get("/api/manager-book/IN").json()
    assert j["header"] and j["header"]["settled"] is False and j["chart"]["pre_settle"] is True
    s = sections(tmp_path, j)
    for key in TILE_KEYS:
        assert f'data-tile="{key}"' in s["header"], key
    assert "not settled yet" in s["header"]
    assert "100000" in json.dumps(j["header"]) or j["header"]["value"] == 100000.0
    for line in ("account", "index", "shadow", "control", "Me"):
        assert line.lower() in s["chart"].lower(), line
    assert "first point after the close on" in s["chart"]
    for r in ("since the start", "1M", "all"):
        assert r in s["chart"], r
    gaps = [k for k in TILE_KEYS if k.startswith("vs-")]
    for k in gaps:  # a tile with no data says why
        tile = s["header"][s["header"].index(f'data-tile="{k}"'):]
        assert "needs" in tile[:600] or "no line" in tile[:600] or "settled" in tile[:600] or "My Book" in tile[:600]


@needs_node
def test_the_chart_data_starts_every_line_at_100_and_the_legend_toggles_lines(settled, tmp_path):
    j = settled.get("/api/manager-book/IN").json()
    ch = j["chart"]
    assert set(ch["series"]) >= {"manager", "index"}
    for line, vals in ch["series"].items():
        first = next((v for v in vals if v is not None), None)
        assert first in (None, 100, 100.0), line  # every line starts at 100
    data = node(tmp_path, j, 'jtChartData(d.chart, {})')
    assert data["dates"] and "manager" in data["keys"] and any(s["key"] == "manager" for s in data["series"])
    off = node(tmp_path, j, 'jtChartData(d.chart, {hidden: ["index"]})')
    assert [s["key"] for s in off["series"]] == [k for k in data["keys"] if k != "index"]
    for rng in ("1m", "all", "start"):
        assert node(tmp_path, j, f'jtChartData(d.chart, {{range: "{rng}"}})')["dates"]
    assert node(tmp_path, j, "JT_RANGES.map((r) => r[1])") == ["since the start", "1M", "all"]


# ----------------------------------------------------------------------------- the simulated section
def replay_buy(api, sym, at=None, **kw):
    last = at or paper.last_session(api.conn, "IN")
    if at is not None:
        import pytest as _p

        mp = _p.MonkeyPatch()
        mp.setattr(paper, "last_session", lambda *a, **k: at)
        api._mp = mp
    set_bar(api.conn, sym, last, 120.0, 130.0, 118.0, 123.45)
    api.conn.commit()
    rid = state.create_run(api.conn, "IN", "manual", "opus", mode="replay")
    from jineeei.manager import tokens

    tok, t = tokens.issue(mcfg.token_key(), rid, "IN", 5400)
    state.set_token(api.conn, rid, t.nonce, t.expires)
    r = post_orders(api, tok, [api_buy(sym, money=5000.0, target=10, stop=5, max_hold_days=20, **kw)])
    assert r.status_code == 200, r.text
    api.conn.execute("UPDATE manager_runs SET status = 'done' WHERE id = %s", (rid,))
    api.conn.commit()
    return rid, last


@needs_node
def test_simulated_tiles_and_chart_live_only_in_the_simulated_section(rapi, tmp_path):
    sym = a_symbol(rapi.conn)
    replay_buy(rapi, sym)
    from jineeei.web.server import create_app  # noqa: F401

    j = rapi.get("/api/manager-book/IN").json()
    t = j["test"]
    assert t["exists"] and t["badge"] == "simulated" and t["header"] and t["chart"] and t["header"]["from_date"]
    assert {"why", "basis", "as_of", "waiting"} <= set(t["header"])  # the same header keys the shared tiles read
    s = sections(tmp_path, j)
    sim = s["sim-header"]
    for label in ("Account value", "Return since the start", "Total profit", "Today", "Current value", "Invested", "Cash", "Open risk"):
        assert label in sim, label
    for gone in ("vs rules-only shadow", "vs random control", "vs Me", "Verdict"):
        assert gone not in sim, gone
    assert "simulated" in sim and "jt-simchart" in s["sim-chart"]
    for k in ("header", "chart", "positions", "record"):
        assert "simulated" not in s.get(k, "").lower().replace("not simulated", ""), k  # none of the real sections carries the badge
    for k in ("sim-account", "sim-progress", "sim-runs", "sim-audit", "sim-export", "sim-settings", "sim-notes"):
        assert k not in s, k  # the simulated section has no controls, run tile, run diary, audit, export or settings
    real = j["header"]
    assert real["invested"] == 0 and real["open"] == 0  # the simulated holding is in none of the real tiles
    assert A.account(rapi.conn, "IN", None, "manager", CFG).cash == 100000.0
    csv_all = "".join(export.csv_for(rapi.conn, "IN", w) for w in ("orders", "fills", "positions", "ledger", "runs")) if hasattr(export, "csv_for") else ""
    assert sym not in csv_all or csv_all == ""
    assert j["compare"] is None or j["compare"]["verdict"]["closed_trades"] == 0  # the verdict counts the real world only


def test_a_simulated_plan_exit_is_applied_at_the_settle_step_and_tagged_simulated(rapi):
    sym = a_symbol(rapi.conn)
    _rid, _last = replay_buy(rapi, sym, at=SESSIONS[1])
    rapi._mp.undo()
    row = A.account_row(rapi.conn, "IN", A.TEST)
    assert A.account(rapi.conn, "IN", None, A.TEST, CFG).holdings.get(sym) is not None
    set_bar(rapi.conn, sym, SESSIONS[2], 124.0, 150.0, 123.0, 148.0)  # the high is past the +10 percent target of the plan
    rapi.conn.commit()
    res = engine.settle(rapi.conn, "IN", kinds=A.SETTLED, upto=SESSIONS[2], cfg=CFG, notify=False)
    assert A.TEST in res["accounts"] and "manager" in res["accounts"]
    sells = rapi.conn.execute("SELECT f.simulated, f.price FROM manager_fills f WHERE f.account_id = %s AND f.side = 'sell'", (row["id"],)).fetchall()
    assert len(sells) == 1 and sells[0][0] is True  # tagged simulated by the database
    assert rapi.conn.execute("SELECT state FROM manager_plans WHERE account_id = %s", (row["id"],)).fetchone()[0] != "open"
    assert A.account(rapi.conn, "IN", None, A.TEST, CFG).holdings.get(sym) is None
    assert rapi.conn.execute("SELECT count(*) FROM manager_fills f JOIN manager_accounts a ON a.id = f.account_id WHERE a.kind <> 'test'").fetchone()[0] == 0  # nothing real
    assert rapi.get("/api/manager-book/IN").json()["header"]["open"] == 0 and A.account(rapi.conn, "IN", None, "manager", CFG).cash == 100000.0
    # the same day's bar never exits a buy that was filled at that day's close
    _rid2, _ = replay_buy(rapi, sym, at=SESSIONS[3])
    rapi._mp.undo()
    set_bar(rapi.conn, sym, SESSIONS[3], 100.0, 200.0, 50.0, 150.0)
    rapi.conn.commit()
    engine.settle(rapi.conn, "IN", kinds=A.SETTLED, upto=SESSIONS[3], cfg=CFG, notify=False)
    assert rapi.conn.execute("SELECT count(*) FROM manager_fills WHERE account_id = %s AND side = 'sell'", (row["id"],)).fetchone()[0] == 1


def test_clear_simulated_test_also_clears_its_steps_tiles_and_chart(rapi):
    sym = a_symbol(rapi.conn)
    rid, _ = replay_buy(rapi, sym)
    P.add(rapi.conn, rid, [P._step("model", "Starting the sandboxed model", "x", "done", 25)])
    assert rapi.conn.execute("SELECT count(*) FROM manager_run_steps WHERE run_id = %s", (rid,)).fetchone()[0] >= 1
    accounts.clear_simulated(rapi.conn, "IN")
    assert rapi.conn.execute("SELECT count(*) FROM manager_run_steps WHERE run_id = %s", (rid,)).fetchone()[0] == 0
    t = rapi.get("/api/manager-book/IN").json()["test"]
    assert not t["exists"] and not t.get("header") and not t.get("chart")


# ----------------------------------------------------------------------------- 7 Dec page fixes: the money ring, the as-of day, the index base, the flat axis
def DRAW_ONE():
    i = JS.index("const drawOne = (sim, dd) => {")
    return JS[i:JS.index("const draw = () => {", i)]


def test_an_account_not_settled_yet_still_shows_its_cash_in_where_the_money_is(panel_api):
    A.ensure_account(panel_api.conn, "IN", "manager", CFG)
    panel_api.conn.commit()
    j = panel_api.get("/api/manager-book/IN").json()
    assert j["header"]["settled"] is False
    assert [(x["label"], x["pct"]) for x in j["sectors"]] == [("Cash", 100.0)] and j["sectors"][0]["value"] > 0


@needs_node
def test_the_ring_centre_says_all_cash_or_account_value_never_in_stocks_for_cash(tmp_path):
    src = DRAW_ONE()
    assert 'allCash ? "all cash" : "account value"' in src and 'x.label === "Cash"' in src
    assert 'function trDonut(host, slices, centre, onSlice, sub = "in stocks")' in JS and "= sub;" in JS  # the Trades page keeps "in stocks"
    assert "Nothing held and no cash to show" in src  # only for an account with neither


@needs_node
def test_the_glance_card_puts_the_ring_first_and_one_caption_under_it(settled, tmp_path):
    j = with_test(settled.get("/api/manager-book/IN").json())
    s = sections(tmp_path, j)
    for k in ("header", "sim-header"):
        h = s[k]
        assert h.index('id="jt-' + ("sim" if k.startswith("sim") else "") + 'donut"') < h.index("jt-glance-cap") < h.index("jt-glance-tiles")
        assert h.count("Where the money is") == 1 and "<h3>Where the money is</h3>" not in h
    css = (STATIC / "app.css").read_text()
    assert re.search(r"\.jt-glance-donut \{[^}]*align-items: center", css) and re.search(r"\.jt-glance-cap \{[^}]*text-align: center", css)


@needs_node
def test_a_flat_or_tiny_range_gets_enough_decimals_for_every_axis_label_to_differ(tmp_path):
    ok = lambda lo, hi: node(tmp_path, {}, f"(() => {{ const t = niceTicks({lo}, {hi}); const dp = axisDecimals(t); return [dp, t.map((x) => x.toFixed(dp))]; }})()")
    dp, labels = ok(100, 100)
    assert len(set(labels)) == len(labels) and dp >= 1  # a flat line at 100: no more "100.0 100.0 100.0"
    dp, labels = ok(99.99, 100.01)
    assert len(set(labels)) == len(labels) and dp >= 2
    dp, labels = ok(95, 130)
    assert dp == 1 and len(set(labels)) == len(labels)  # a normal range keeps one decimal
    assert "yDecimals: true" in DRAW_ONE()


def test_the_simulated_header_reads_the_last_stored_close_and_the_index_starts_at_zero(rapi):
    from jineeei.research import paper

    book = rapi.conn
    last = paper.last_session(book, "IN")
    A.ensure_test_account(book, "IN", CFG)
    book.commit()
    from jineeei.manager import engine

    engine.settle(book, "IN", kinds=(A.TEST,), upto=SESSIONS[0], cfg=CFG, notify=False)
    t = panel.test_view(book, "IN", CFG)
    h = t["header"]
    assert t["exists"] and h["as_of"][:10] == last.isoformat()  # never a day that has not closed: the account is valued today, the close is the last stored one
    assert h["as_of"][:10] < A.local_today("IN").isoformat()
    if h.get("index_pct") is not None:
        assert h["index_pct"] == 0.0  # one day of history and no fill: no later close exists, so the index has not moved


# ----------------------------------------------------------------------------- jineeei trades glitches (12 Dec)
def _tile_data():
    steps = [{"key": f"s{i}", "label": f"Step {i}", "detail": "", "state": "done" if i < 6 else "active" if i == 6 else "waiting", "kind": "step", "depth": 0, "at": None} for i in range(10)]
    card = {"run_id": 7, "open": True, "status": "running", "pct": 55, "title": "Run #7 · normal", "elapsed_s": 40, "started_at": "2026-12-07T04:00:00Z", "steps": steps, "stoppable": True}
    return {"progress": card, "account_ctl": {"exists": True}}


@needs_node
def test_account_minimised_makes_the_run_tile_a_strip_with_the_same_head(tmp_path):
    d = _tile_data()
    strip = node(tmp_path, d, 'jtRunTile("IN", d, true)')
    assert "jt-mini" in strip and "jt-strip" in strip and "Run in progress" in strip and 'role="progressbar"' in strip and "Step 6" in strip
    assert "jt-run-foot" not in strip and "<ul" not in strip  # one line, no body
    acc = node(tmp_path, dict(d, account_ctl={"exists": True}), 'jtShell("account", {title: "Account", sub: "", body: "x", cls: ""}, true, "s")')
    head = lambda h: re.search(r'<div class="card-head jt-head"', h) is not None  # noqa: E731
    assert head(strip) and head(acc) and "jt-mini" in acc  # both minimised cards use the one head
    css = (STATIC / "app.css").read_text()
    assert "jt-acc-min" in css and "min-height: 260px" not in css
    assert 'jtRunTile(m, d, !!mins.account)' in (STATIC / "js/61-mybook.js").read_text()  # the section list hands the tile Account's minimised state


@needs_node
def test_full_list_open_turns_the_button_into_hide_steps_and_trims_the_tile(tmp_path):
    d = _tile_data()
    tile = node(tmp_path, d, '(jtSetRunView("IN", 7, true), jtRunTile("IN", d, false))')
    assert "Hide steps" in tile and 'aria-expanded="true"' in tile and 'data-jt-runfull="0"' in tile and "Show all" not in tile
    assert re.findall(r'data-k="(s\d+)"', tile) == ["s6"] and 'role="progressbar"' in tile  # header, bar, current step only
    closed = node(tmp_path, d, '(jtSetRunView("IN", 7, false), jtRunTile("IN", d, false))')
    assert "Show all 10 steps" in closed and 'aria-expanded="false"' in closed


@needs_node
def test_the_compact_tile_keeps_whole_rows_only(tmp_path):
    fit = lambda h, a: node(tmp_path, {}, f"jtFitRows({h}, {a})")  # noqa: E731
    assert fit([20, 20, 20, 20], 85) == 4 and fit([20, 20, 20, 20], 70) == 3 and fit([20, 20, 20, 20], 79) == 3  # an older row that would be cut is dropped whole
    assert fit([20, 20, 20, 20], 5) == 1 and fit([], 50) == 0  # the current row always stays
    js = (STATIC / "js/62-jineeei-trades.js").read_text()
    assert "jtFitTile(body)" in js and "x.hidden = i < lis.length - n" in js


@needs_node
def test_the_minimised_header_uses_jt_mini_and_reasons_have_no_forced_break(tmp_path):
    j = {"header": {"settled": True, "as_of": "2026-12-10", "value": 1000, "cash": 1, "free": 1, "reserved": 0, "invested": 0, "open": 0, "max_open": 5, "put_in": 1000, "fees": 0, "risk": {}, "today": {}, "current_value": 0, "profit": 0, "profit_pct": 0}, "account_ctl": {"exists": True}, "currency": "INR", "runs": []}
    secs = dict(node(tmp_path, j, '(jtAccount = jtSettings = jtRuns = () => jtCard("A", "", "x"), jtSections("IN", d, live, {header: true}))'))
    assert "jt-mini" in secs["header"] and "jt-sum" in secs["header"]
    css = (STATIC / "app.css").read_text()
    assert ".jt-bare:not(.jt-mini)" in css and "max-width: 80ch" in css and "34ch" not in css
    r = node(tmp_path, {}, 'jtReason("first line." + String.fromCharCode(10) + "second line.")')
    assert "<br>" not in r and "first line. second line." in r


@needs_node
def test_the_tiers_line_never_shows_a_question_mark(tmp_path):
    chk = lambda label, st: {"label": label, "status": st, "text": ""}  # noqa: E731
    none = node(tmp_path, {}, "jtTiersLine(null)")
    assert none == "My Book tiers: not computed yet"
    allq = node(tmp_path, {}, 'jtTiersLine({tier: 0, text: "", checks: [' + ",".join(f'{{label: "T{i}", status: "unknown", text: ""}}' for i in range(4)) + "]})")
    assert allq == "My Book tiers: not computed yet"
    some = node(tmp_path, {}, 'jtTiersLine({tier: 1, text: "", checks: [{label: "Beats Me", status: "pass", text: ""}, {label: "Wins most quarters", status: "unknown", text: ""}]})')
    assert "?" not in some and "Beats Me" in some and "Wins most" not in some and "1/4" in some


# ----------------------------------------------------------------------------- live pages: the shared poller and what each page draws from planted prices
LIVE_OPEN = {"open": True}
LIVE_SHUT = {"open": False}


@needs_node
def test_live_prices_batches_polls_while_open_and_stops_on_navigation(tmp_path):
    out = node(tmp_path, {}, """(async () => {
      const calls = [], q = [], ups = [];
      window._liveGen = 1;
      api = async (u) => { calls.push(decodeURIComponent(u).split("symbols=")[1].split(",").length); return { prices: { A: { price: 1, close: 1, source: "x" } }, hours: { open: true } }; };
      setTimeout = (f, ms) => { if (ms === 60000) q.push(f); return 1; };  // only the poller's minute timer
      await livePrices("IN", Array.from({ length: 900 }, (_, i) => "S" + i).concat(["S1", "s2", ""]), (p, h) => ups.push(h.open));
      const first = { calls: calls.slice(), timers: q.length, ups: ups.length };
      await q.shift()();                       // a minute later, same page: polls again
      const second = { calls: calls.length, ups: ups.length, timers: q.length };
      window._liveGen = 2;                     // the route changed
      await q.shift()();
      return { first, second, after: calls.length, ups: ups.length, timers: q.length };
    })()""")
    assert out["first"] == {"calls": [400, 400, 100], "timers": 1, "ups": 1}  # 900 distinct symbols: three requests, duplicates and blanks dropped
    assert out["second"] == {"calls": 6, "ups": 2, "timers": 1}
    assert out["after"] == 6 and out["ups"] == 2 and out["timers"] == 0  # nothing was fetched or drawn after the navigation, and no timer was left


@needs_node
def test_live_prices_asks_once_when_closed_and_the_router_bumps_the_token(tmp_path):
    out = node(tmp_path, {}, """(async () => {
      const q = []; let n = 0, ups = [];
      window._liveGen = 5;
      api = async () => { n++; return { prices: {}, hours: { open: false } }; };
      setTimeout = (f, ms) => { if (ms === 60000) q.push(f); return 1; };  // only the poller's minute timer
      await livePrices("US", ["AAPL"], (p, h) => ups.push(h.open));
      return { n, ups, timers: q.length };
    })()""")
    assert out == {"n": 1, "ups": [False], "timers": 0}
    assert re.search(r"clearTimers\(\); window\._liveGen = \(window\._liveGen \|\| 0\) \+ 1;", JS)  # route() invalidates every running poller


@needs_node
def test_live_prices_survive_a_failing_feed_without_drawing(tmp_path):
    out = node(tmp_path, {}, """(async () => {
      const q = []; let n = 0, ups = 0;
      window._liveGen = 1;
      api = async () => { n++; throw new Error("down"); };
      setTimeout = (f, ms) => { if (ms === 60000) q.push(f); return 1; };  // only the poller's minute timer
      await livePrices("IN", ["A"], () => ups++);
      while (q.length) await q.shift()();
      return { n, ups };
    })()""")
    assert out == {"n": 3, "ups": 0}  # three tries, then it gives up; the page keeps its last close


@needs_node
def test_overview_tiles_show_the_live_change_and_closed_outside_hours(tmp_path):
    books = {"mybook": [{"symbol": "A", "qty": 10, "close": 100, "prev_close": 98}], "trades": [], "jineeei": [{"symbol": "B", "qty": 5, "close": 200, "prev_close": 210}]}
    prices = {"A": {"price": 110, "close": 100, "source": "groww"}, "B": {"price": 190, "close": 200, "source": "groww"}}
    d = {"books": books, "prices": prices}
    live = node(tmp_path, d, f'ovLiveHtml(d.books, d.prices, {json.dumps(LIVE_OPEN)}, "IN")')
    assert "My Book · today, live" in live and "+₹100" in live  # 10 × (110 − 100)
    assert "Jineeei trades · today, live" in live and "−₹50" in live  # 5 × (190 − 200)
    assert "nothing held" in live  # Trades has no positions
    shut = node(tmp_path, {"books": books, "prices": {"A": {"price": 100, "close": 100, "source": "close"}, "B": {"price": 200, "close": 200, "source": "close"}}}, f'ovLiveHtml(d.books, d.prices, {json.dumps(LIVE_SHUT)}, "IN")')
    assert "market closed · last session +₹20" in shut and "market closed · last session −₹50" in shut  # 10 × (100 − 98) and 5 × (200 − 210)
    assert "today, live" not in shut


@needs_node
def test_overview_tile_ignores_symbols_without_a_live_print(tmp_path):
    rows = [{"symbol": "A", "qty": 10, "close": 100, "prev_close": 99}, {"symbol": "B", "qty": 10, "close": 50, "prev_close": 50}]
    prices = {"A": {"price": 101, "close": 100, "source": "groww"}, "B": {"price": 50, "close": 50, "source": "close"}}
    html = node(tmp_path, {"rows": rows, "prices": prices}, f'ovLiveTile("My Book", d.rows, d.prices, {json.dumps(LIVE_OPEN)}, "IN")')
    assert "+₹10" in html and "1 of 2 priced live" in html


@needs_node
def test_recommended_today_column_is_live_for_the_top_20_and_closed_outside_hours(tmp_path):
    cell = node(tmp_path, {}, '[recTodayCell({ symbol: "ABC" }, 0), recTodayCell({ symbol: "ABC" }, 19), recTodayCell({ symbol: "ABC" }, 20), recTodayCell({ symbol: "ABC" }, -1)]')
    assert 'data-today="ABC"' in cell[0] and 'data-today="ABC"' in cell[1]
    assert "data-today" not in cell[2] and "data-today" not in cell[3]  # only the top 20 are priced
    up = node(tmp_path, {}, f'recTodayHtml({{ price: 105, close: 100, source: "groww" }}, {json.dumps(LIVE_OPEN)})')
    assert "+5.00%" in up
    assert "closed" in node(tmp_path, {}, f'recTodayHtml({{ price: 100, close: 100, source: "close" }}, {json.dumps(LIVE_SHUT)})')
    assert "closed" not in node(tmp_path, {}, f'recTodayHtml(null, {json.dumps(LIVE_OPEN)})')  # open but no print: a dash, not "closed"


@needs_node
def test_paper_test_open_trades_show_live_pnl_from_the_entry_and_closed_outside_hours(tmp_path):
    slot = node(tmp_path, {}, '[nbLiveSlot("XYZ", 100), nbLiveSlot("XYZ", null)]')
    assert 'data-nblive="XYZ"' in slot[0] and 'data-entry="100"' in slot[0] and slot[1] == ""
    up = node(tmp_path, {}, f'nbLiveHtml({{ price: 103, close: 101, source: "groww" }}, 100, {json.dumps(LIVE_OPEN)}, "IN")')
    assert "+3.00%" in up and "₹103" in up  # against the entry (100), not the last close
    assert "market closed" in node(tmp_path, {}, f'nbLiveHtml({{ price: 101, close: 101, source: "close" }}, 100, {json.dumps(LIVE_SHUT)}, "IN")')


@needs_node
def test_catalyst_cards_get_the_today_and_opening_range_columns(tmp_path):
    cols = node(tmp_path, {}, '[ncCols("IN").map((c) => c.h), ncCols("US").map((c) => c.h), catLiveCols("IN", (r) => r.symbol)[1].f({ symbol: "AB" })]')
    assert cols[0][-2:] == ["Today", "First 15 min"] and cols[1][-1] == "Today" and "First 15 min" not in cols[1]  # the range is India only (minute bars)
    assert 'data-ncr="AB"' in cols[2]
    up = node(tmp_path, {}, f'catTodayHtml({{ price: 97, close: 100, source: "groww" }}, {json.dumps(LIVE_OPEN)})')
    assert "−3.00%" in up or "-3.00%" in up
    states = node(tmp_path, {}, f'["above", "inside", "below", "forming"].map((s) => catRangeHtml({{ state: s, low: 98, high: 102, last: 100 }}, {json.dumps(LIVE_OPEN)}))')
    assert [("above range" in x, "inside range" in x, "below range" in x, "range forming" in x) for x in states] == [(True, False, False, False), (False, True, False, False), (False, False, True, False), (False, False, False, True)]
    assert "closed" in node(tmp_path, {}, f'catRangeHtml({{ state: "above" }}, {json.dumps(LIVE_SHUT)})') and "closed" in node(tmp_path, {}, f'catTodayHtml(null, {json.dumps(LIVE_SHUT)})')


@needs_node
def test_the_intraday_paper_test_card_and_the_recommended_page_use_the_shared_poller():
    assert "...catLiveCols(" in (STATIC / "js/60-recommended-papertest.js").read_text(encoding="utf-8") and "catLive(root" in (STATIC / "js/60-recommended-papertest.js").read_text(encoding="utf-8")
    for f in ("10-overview.js", "30-nextbuy.js", "33-pool-fundamentals.js", "22-research-swing-verdicts.js"):
        assert "livePrices(" in (STATIC / "js" / f).read_text(encoding="utf-8")
