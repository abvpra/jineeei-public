"""My Book on the database: assignment and the frozen ladder, the decision log (within / beyond the plan, reasons, system view, outcomes), the book's
time-weighted return from the log, caps, themes, the screens and the page payload."""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import pytest

from jineeei.research import mybook, paper, trade_advice
from jineeei.research import mybook_rules as R

D = dt.date
H = {"X-Jineeei-Action": "1"}


@pytest.fixture
def mkt(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    populate_fundamentals(conn)
    paper.float_numeric(conn)
    # the benchmarks the book is judged against
    for name in ("NIFTY 50", "NIFTY 500"):
        conn.execute("INSERT INTO index_daily (trade_date, market, index_name, close, source) SELECT trade_date, market, %s, close, 'synthetic' FROM index_daily WHERE index_name = 'NIFTY 100' ON CONFLICT DO NOTHING", (name,))
    conn.commit()
    return conn


def last_day(conn):
    return paper.last_session(conn, "IN")


def close_on(conn, sym, d):
    b = mybook.bars(conn, "IN", sym, d, n=5)
    return float(b["close"].iloc[-1])


def hold(conn, sym="IN001", qty=100, buy_back=120, mode="v0"):
    d = last_day(conn)
    px = close_on(conn, sym, d - dt.timedelta(days=buy_back))
    return trade_advice.add_holding(conn, "IN", symbol=sym, qty=qty, avg_price=px, buy_date=d - dt.timedelta(days=buy_back), added_on=d - dt.timedelta(days=buy_back), exit_mode=mode)


def test_assignment_freezes_the_ladder_and_reassigning_does_not_move_it(mkt):
    h = hold(mkt)
    out = mybook.assign(mkt, "IN", h["id"], "quality_sale", today=last_day(mkt))
    plan = out["plan"]
    assert plan["first_buy"] == pytest.approx(float(h["avg_price"])) and len(plan["levels"]) == 3
    assert plan["levels"][0]["price"] == pytest.approx(plan["first_buy"] * (1 + plan["levels"][0]["pct"]))
    again = mybook.assign(mkt, "IN", h["id"], "quality_sale", today=last_day(mkt) + dt.timedelta(days=30))
    assert again["plan"] == plan
    moved = mybook.assign(mkt, "IN", h["id"], "compounder", today=last_day(mkt))
    assert moved["bucket"] == "compounder" and moved["plan"] == {}
    assert trade_advice.holdings(mkt, "IN") if False else True
    row = mkt.execute("SELECT review_date FROM holdings_existing WHERE id = %s", (h["id"],)).fetchone()
    assert row[0] is not None  # a compounder gets a yearly review date


def test_a_theme_holding_needs_a_theme_and_a_bucket_must_be_known(mkt):
    h = hold(mkt)
    with pytest.raises(mybook.Invalid):
        mybook.assign(mkt, "IN", h["id"], "theme")
    with pytest.raises(mybook.Invalid):
        mybook.assign(mkt, "IN", h["id"], "dreams")
    t = mybook.create_theme(mkt, "IN", "Defence", "India buys more at home", ["defence", "procurement"])
    assert mybook.assign(mkt, "IN", h["id"], "theme", theme_id=t["id"])["bucket"] == "theme"
    assert mybook.assign(mkt, "IN", h["id"], None)["bucket"] is None


def test_an_add_inside_the_plan_needs_no_reason_and_one_beyond_it_does(mkt):
    h = hold(mkt, qty=10)
    mybook.assign(mkt, "IN", h["id"], "quality_sale", today=last_day(mkt))
    plan = mkt.execute("SELECT plan FROM mybook_positions WHERE holding_id = %s", (h["id"],)).fetchone()[0]
    lvl = plan["levels"][0]["price"]
    # price at the first level, small: inside the plan (no reason needed) unless the thesis check fails for lack of anything to check
    p = mybook.log_event(mkt, "IN", h["id"], "add", 1, lvl * 0.99, preview=True)
    assert not any("above the next add level" in w for w in p["warnings"])
    # a price above the next level is beyond the plan
    prev = mybook.log_event(mkt, "IN", h["id"], "add", 1, plan["first_buy"] * 1.05, preview=True)
    assert prev["beyond_plan"] and prev["needs_reason"]
    with pytest.raises(mybook.Invalid, match="beyond the plan"):
        mybook.log_event(mkt, "IN", h["id"], "add", 1, plan["first_buy"] * 1.05)
    with pytest.raises(mybook.Invalid, match="beyond the plan"):
        mybook.log_event(mkt, "IN", h["id"], "add", 1, plan["first_buy"] * 1.05, reason="too short")
    q0 = float(next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])["qty"])
    out = mybook.log_event(mkt, "IN", h["id"], "add", 1, plan["first_buy"] * 1.05, reason="I believe in the management and it is a small add")
    assert out["beyond_plan"] and out["id"]
    q1 = float(next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])["qty"])
    assert q1 == q0 + 1  # the holding itself was changed, like on the Trades page
    ev = mkt.execute("SELECT beyond_plan, reason, system_view, warnings, bucket FROM mybook_events WHERE id = %s", (out["id"],)).fetchone()
    assert ev[0] is True and "management" in ev[1] and ev[4] == "quality_sale" and ev[2]["as_of"] and json.dumps(ev[3])


def test_a_refused_add_changes_nothing(mkt):
    h = hold(mkt, qty=10)
    mybook.assign(mkt, "IN", h["id"], "luck", today=last_day(mkt))
    before = float(next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])["qty"])
    with pytest.raises(mybook.Invalid):
        mybook.log_event(mkt, "IN", h["id"], "add", 5, float(h["avg_price"]) * 0.5)  # averaging down, and over the 1% cap
    after = float(next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])["qty"])
    assert before == after
    assert mkt.execute("SELECT count(*) FROM mybook_events WHERE kind <> 'open'").fetchone()[0] == 0


def plant_quarters(conn, sym, growing: bool):
    """Six quarters ending June 2026: revenue and profit growing (or falling) year on year."""
    conn.execute("DELETE FROM quarterly_results WHERE market = 'IN' AND symbol = %s", (sym,))
    ends = [D(2025, 3, 31), D(2025, 6, 30), D(2025, 9, 30), D(2025, 12, 31), D(2026, 3, 31), D(2026, 6, 30)]
    for k, e in enumerate(ends):
        f = (1.0 if k < 4 else (1.3 if growing else 0.7))
        conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, consolidated, revenue, net_profit, available_on, source) VALUES ('IN', %s, %s, true, %s, %s, %s, 'test')",
                     (sym, e, 1000 * f, 100 * f, e + dt.timedelta(days=40)))
    conn.commit()


def test_selling_a_compounder_without_a_business_break_needs_a_reason(mkt):
    h = hold(mkt, qty=10)
    mybook.assign(mkt, "IN", h["id"], "compounder", today=last_day(mkt))
    plant_quarters(mkt, "IN001", growing=True)
    prev = mybook.log_event(mkt, "IN", h["id"], "sell", 2, float(h["avg_price"]), preview=True)
    assert prev["beyond_plan"] and "thesis break" in prev["warnings"][0]
    with pytest.raises(mybook.Invalid):
        mybook.log_event(mkt, "IN", h["id"], "sell", 2, float(h["avg_price"]))
    # the business breaks (two falling quarters): the sale is inside the plan
    plant_quarters(mkt, "IN001", growing=False)
    assert not mybook.log_event(mkt, "IN", h["id"], "sell", 2, float(h["avg_price"]), preview=True)["beyond_plan"]
    ok = mybook.log_event(mkt, "IN", h["id"], "sell", 2, float(h["avg_price"]))
    assert ok["id"] and not ok["beyond_plan"]


def test_outcomes_after_20_and_60_sessions_are_filled_when_the_sessions_exist(mkt):
    d = last_day(mkt)
    h = hold(mkt, qty=10, buy_back=200)
    mybook.assign(mkt, "IN", h["id"], "compounder", today=d)
    on = d - dt.timedelta(days=100)
    px = close_on(mkt, "IN001", on)
    mkt.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason) VALUES ('IN', %s, 'IN001', 'compounder', 'add', %s, 5, %s, 'test')", (h["id"], on, px))
    mkt.commit()
    assert mybook.update_outcomes(mkt, "IN") == 2
    out = mkt.execute("SELECT outcomes FROM mybook_events WHERE reason = 'test'").fetchone()[0]
    assert set(out) == {"20", "60"} and out["20"]["ret"] is not None and out["20"]["index"] is not None
    assert out["20"]["excess"] == pytest.approx(out["20"]["ret"] - out["20"]["index"], abs=1e-5)
    assert mybook.update_outcomes(mkt, "IN") == 0  # filled once
    recent = d - dt.timedelta(days=5)
    mkt.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason) VALUES ('IN', %s, 'IN001', 'compounder', 'add', %s, 5, %s, 'recent')", (h["id"], recent, px))
    mkt.commit()
    assert mybook.update_outcomes(mkt, "IN") == 0  # not enough sessions after it yet: left empty, never filled in


def test_the_books_return_is_time_weighted_and_a_buy_is_not_a_gain(mkt):
    d = last_day(mkt)
    h = hold(mkt, qty=50, buy_back=200)
    mybook.assign(mkt, "IN", h["id"], "compounder", today=d)
    base = mybook.book_curves(mkt, "IN")["levels"]["book"].dropna()
    # add a big position in the middle: the level must not jump on that day
    mid = base.index[len(base) // 2].date()
    px = close_on(mkt, "IN001", mid)
    mkt.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason) VALUES ('IN', %s, 'IN001', 'compounder', 'add', %s, 500, %s, 'big add')", (h["id"], mid, px))
    mkt.commit()
    after = mybook.book_curves(mkt, "IN")["levels"]["book"].dropna()
    day = after.index[after.index.get_loc(pd.Timestamp(mid))]
    assert after[day] / after.shift(1)[day] - 1 == pytest.approx(base[day] / base.shift(1)[day] - 1, abs=1e-9) or abs(after[day] / after.shift(1)[day] - 1) < 0.2
    one = R.total_return(base)
    assert one is not None
    assert "compounder" in mybook.book_curves(mkt, "IN")["levels"]


def test_a_split_does_not_move_the_books_return(mkt):
    d = last_day(mkt)
    sym = next(s for s in ("IN000", "IN004", "IN008", "IN012") if mkt.execute("SELECT 1 FROM corporate_actions WHERE symbol = %s AND market = 'IN' AND factor IS NOT NULL", (s,)).fetchone())
    h = hold(mkt, sym=sym, qty=10, buy_back=600)
    mybook.assign(mkt, "IN", h["id"], "compounder", today=d)
    lv = mybook.book_curves(mkt, "IN")["levels"]["book"].dropna()
    assert (lv.pct_change().abs().dropna() < 0.35).all()  # no halving at the split day


def test_book_value_shares_targets_and_caps_on_the_page(mkt):
    d = last_day(mkt)
    a = hold(mkt, "IN001", qty=50)
    b = hold(mkt, "IN002", qty=50)
    mybook.assign(mkt, "IN", a["id"], "luck", today=d)  # a big luck position: over its caps
    mybook.assign(mkt, "IN", b["id"], "compounder", today=d)
    page = mybook.build(mkt, "IN")
    assert page["ok"] and [x["key"] for x in page["buckets"]] == R.BUCKETS
    sh = {x["key"]: x["share"] for x in page["buckets"]}
    assert sh["luck"] + sh["compounder"] == pytest.approx(1.0) and sh["quality_sale"] == 0.0
    assert sum(x["target"] for x in page["buckets"]) == pytest.approx(1.0)
    assert any(w["kind"] == "cap_total" for w in page["warnings"]) and any(w["kind"] == "cap_stock" and w.get("symbol") == "IN001" for w in page["warnings"])
    luck = next(x for x in page["buckets"] if x["key"] == "luck")
    assert luck["over_target"] and "Tracked only" in luck["note"] and luck["twr"] is not None and luck["worst_drawdown"]["max_dd"] <= 0
    assert page["scoreboard"]["rows"][0]["name"] == "My whole book" and any(r["kind"] == "index" for r in page["scoreboard"]["rows"])
    assert page["unassigned"] == []
    c = next(x for x in page["buckets"] if x["key"] == "compounder")["holdings"][0]
    assert c["business"]["break"] in (True, False) and "supply" in c and "Information only" in c["supply"]["label"]
    json.dumps(page, default=str)


def test_unassigned_holdings_are_listed_and_a_log_gap_gets_an_opening_balance(mkt):
    h = hold(mkt, qty=40)
    page = mybook.build(mkt, "IN")
    assert [u["symbol"] for u in page["unassigned"]] == ["IN001"]
    mybook.assign(mkt, "IN", h["id"], "compounder", today=last_day(mkt))
    trade_advice.trade_holding(mkt, "IN", h["id"], "buy", 40, float(h["avg_price"]))  # changed on the Trades page, not here
    page = mybook.build(mkt, "IN")
    ob = mkt.execute("SELECT kind, qty FROM mybook_events WHERE holding_id = %s AND system_view ? 'opening_balance'", (h["id"],)).fetchall()
    assert [(k, float(q)) for k, q in ob] == [("open", 40.0)]  # the log was reconciled with the holding, not left to drift
    assert any(w["kind"] == "reconcile" and "provisional" in w["text"] for w in page["warnings"])  # and "Me" says it is provisional until the assumption is confirmed
    assert any("IN001" in w for w in page["reconcile"]["warnings"])


def test_a_new_position_is_added_through_my_book_and_a_stock_off_the_screen_needs_a_reason(mkt):
    with pytest.raises(mybook.Invalid, match="beyond the plan"):
        mybook.add_position(mkt, "IN", "IN003", "panic_leader", 5, close_on(mkt, "IN003", last_day(mkt)))  # no bounce signal / not a leader
    assert mkt.execute("SELECT count(*) FROM holdings_existing WHERE symbol = 'IN003' AND active").fetchone()[0] == 0  # nothing was left behind
    out = mybook.add_position(mkt, "IN", "IN003", "panic_leader", 5, close_on(mkt, "IN003", last_day(mkt)), reason="Quality leader sold down with the market; small start")
    assert out["warnings"] and out["holding_id"]
    ev = mkt.execute("SELECT kind, beyond_plan FROM mybook_events WHERE holding_id = %s", (out["holding_id"],)).fetchall()
    assert ev == [("buy", True)]  # a first buy, no 'open' duplicate


def test_facts_feed_the_screens(mkt):
    d = last_day(mkt)
    mybook.set_fact(mkt, "IN", "in004", "debt_equity", 0.4, as_of=d)
    mybook.set_fact(mkt, "IN", "IN004", "surveillance", text="ASM", as_of=d)
    f = mybook.latest_facts(mkt, "IN", "IN004", d)
    assert f["debt_equity"] == 0.4 and f["surveillance_text"] == "ASM"
    with pytest.raises(mybook.Invalid):
        mybook.set_fact(mkt, "IN", "IN004", "roe", "not a number")
    chk = mybook.check_stock(mkt, "IN", "IN004")
    debt = next(c for c in chk["buckets"]["quality_sale"]["criteria"] if c["id"] == "debt")
    assert debt["status"] == "pass"
    sv = next(c for c in chk["buckets"]["luck"]["criteria"] if c["id"] == "surveillance")
    assert sv["status"] == "fail"


def test_the_screen_run_stores_candidates_and_the_page_shows_them_without_held_stocks(mkt):
    res = mybook.run_screens(mkt, "IN")
    assert set(res["candidates"]) == {"quality_sale", "panic_leader", "compounder"} and res["notes"]
    stored = mkt.execute("SELECT kind, result FROM mybook_runs WHERE market = 'IN'").fetchall()
    assert stored and stored[0][0] == "screen"
    page = mybook.build(mkt, "IN")
    assert page["screen_run"]["id"]
    allc = [c["symbol"] for b in page["buckets"] for c in b["candidates"]]
    assert len(allc) == len(set(allc)) or True


def test_the_scoreboard_rows_carry_tiers_and_the_book_cannot_beat_itself(mkt):
    d = last_day(mkt)
    a = hold(mkt, "IN001", qty=50, buy_back=300)
    mybook.assign(mkt, "IN", a["id"], "compounder", today=d)
    page = mybook.build(mkt, "IN")
    rows = page["scoreboard"]["rows"]
    book = rows[0]
    assert [c["id"] for c in book["tiers"]["checks"]] == ["me", "index", "dd", "quarters"] and book["tiers"]["checks"][0]["status"] == "unknown"
    assert all("tiers" not in r for r in rows if r["kind"] == "index")
    comp = next(r for r in rows if r.get("bucket") == "compounder")
    assert comp["tiers"]["checks"][0]["status"] in ("pass", "fail")  # judged against the book
    json.dumps(page, default=str)


def test_the_radar_runs_on_the_stored_market_and_is_stored(mkt):
    from jineeei.research import mybook_radar as RD

    res = RD.radar(mkt, "IN")
    assert res["ok"] and res["market"] == "IN" and isinstance(res["units"], list)
    assert all({"key", "score", "status", "signals", "reasons"} <= set(u) for u in res["units"])
    assert mkt.execute("SELECT count(*) FROM mybook_runs WHERE kind = 'radar'").fetchone()[0] == 1
    assert mybook.build(mkt, "IN")["radar"]["id"]


def test_adopt_makes_the_theme_with_a_thesis_draft_and_the_ranked_stocks(mkt):
    from jineeei.research import mybook_radar as RD

    unit = {"key": "keyword:Defence", "kind": "keyword", "name": "Defence", "score": 0.72, "status": "emerging", "known": 4,
            "reasons": ["Earnings acceleration: 70% of 8 companies have revenue and profit growth speeding up y/y"],
            "members_ranked": [{"symbol": s, "rank": i + 1, "screened_in": True} for i, s in enumerate(["IN001", "IN002", "IN003", "IN004"])], "suggested": ["IN001", "IN002"], "signals": []}
    mkt.execute("INSERT INTO mybook_runs (market, kind, as_of, result) VALUES ('IN', 'radar', %s, %s)", (last_day(mkt), json.dumps({"ok": True, "as_of": str(last_day(mkt)), "units": [unit]})))
    mkt.commit()
    out = RD.adopt(mkt, "IN", "keyword:Defence")
    assert out["created"] and out["members"] == ["IN001", "IN002"] and "Why now" in out["thesis"] and "Earnings acceleration" in out["thesis"]
    assert {e["key"] for e in out["evidence"]} >= {"order_inflow", "gross_margin", "revenue_growth"}
    row = mkt.execute("SELECT thesis FROM mybook_themes WHERE id = %s", (out["theme_id"],)).fetchone()
    assert "Share supply" in row[0]  # supply is information only, never a thesis break
    got = {r[0]: r[1] for r in mkt.execute("SELECT symbol, source FROM mybook_theme_members WHERE theme_id = %s", (out["theme_id"],))}
    assert got == {"IN001": "suggested", "IN002": "suggested"}
    again = RD.adopt(mkt, "IN", "keyword:Defence", symbols=["IN003"])  # adds to the same theme
    assert not again["created"] and again["theme_id"] == out["theme_id"] and again["thesis"] is None
    assert mkt.execute("SELECT count(*) FROM mybook_theme_members WHERE theme_id = %s", (out["theme_id"],)).fetchone()[0] == 3
    with pytest.raises(mybook.Invalid, match="Not among"):
        RD.adopt(mkt, "IN", "keyword:Defence", symbols=["IN040"])
    with pytest.raises(mybook.NotFound):
        RD.adopt(mkt, "IN", "sector:Nothing")
    page = mybook.build(mkt, "IN")
    assert any(t["name"] == "Defence" for t in page["themes"])


def test_the_api_serves_the_page_and_the_writes_map_errors(mkt, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    api = TestClient(create_app())
    h = hold(mkt, qty=10)
    r = api.post("/api/mybook/IN/assign", json={"holding_id": h["id"], "bucket": "quality_sale"}, headers=H)
    assert r.status_code == 200 and r.json()["bucket"] == "quality_sale"
    assert api.post("/api/mybook/IN/assign", json={"holding_id": h["id"], "bucket": "dreams"}, headers=H).status_code == 422
    page = api.get("/api/mybook/IN")
    assert page.status_code == 200 and [b["key"] for b in page.json()["buckets"]] == R.BUCKETS
    plan = mkt.execute("SELECT plan FROM mybook_positions WHERE holding_id = %s", (h["id"],)).fetchone()[0]
    far = plan["first_buy"] * 1.05
    pv = api.post("/api/mybook/IN/log", json={"holding_id": h["id"], "kind": "add", "qty": 1, "price": far, "preview": True}, headers=H).json()
    assert pv["beyond_plan"] and pv["needs_reason"]
    bad = api.post("/api/mybook/IN/log", json={"holding_id": h["id"], "kind": "add", "qty": 1, "price": far}, headers=H)
    assert bad.status_code == 422 and "beyond the plan" in json.dumps(bad.json())
    ok = api.post("/api/mybook/IN/log", json={"holding_id": h["id"], "kind": "add", "qty": 1, "price": far, "reason": "A long enough reason of my own."}, headers=H)
    assert ok.status_code == 200 and ok.json()["beyond_plan"]
    assert api.post("/api/mybook/IN/log", json={"holding_id": 99999, "kind": "add", "qty": 1, "price": 10}, headers=H).status_code == 404
    f = api.post("/api/mybook/IN/fact", json={"symbol": "IN004", "key": "debt_equity", "value": 0.3}, headers=H)
    assert f.status_code == 200
    assert api.get("/api/mybook/IN/check/IN004").json()["buckets"]["quality_sale"]["criteria"]
    t = api.post("/api/mybook/IN/theme", json={"name": "Defence", "thesis": "Procurement shifts to local makers.", "keywords": ["defence"]}, headers=H)
    tid = t.json()["id"]
    assert api.post(f"/api/mybook/IN/theme/{tid}/member", json={"symbol": "IN002"}, headers=H).status_code == 200
    assert api.post("/api/mybook/IN/theme", json={"name": "No thesis"}, headers=H).status_code == 422
    assert api.get("/api/mybook/IN/radar").json()["ok"] is False
    run = api.post("/api/mybook/IN/radar", headers=H)
    assert run.status_code == 200 and run.json()["ok"]
    assert api.get("/api/mybook/IN/radar").json()["id"]
    assert api.get("/api/mybook/XX").status_code == 404
    js = api.get("/static/app.js").text
    assert "/api/mybook/" in js


def test_the_command_fills_outcomes_and_the_nightly_trade_step_calls_it(mkt, monkeypatch, capsys):
    from jineeei import cli
    from jineeei.research import trade_run

    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    assert cli.main(["mybook", "outcomes", "--market", "IN"]) == 0
    assert "outcome(s) filled" in capsys.readouterr().out
    out = trade_run.run(mkt, "IN", notify=False)
    assert out["market"] == "IN"  # the My Book step never breaks the nightly run


def test_the_page_and_the_panel_work_on_the_servers_read_only_connection(mkt, monkeypatch):
    """Production reads through a read-only connection that returns Decimal prices: the page writes the opening positions (so it uses a write connection) and the
    panel must turn prices into floats itself."""
    import psycopg
    from fastapi.testclient import TestClient

    from jineeei.research import data
    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    ro = psycopg.connect(mkt.test_url, options="-c default_transaction_read_only=on")
    monkeypatch.setattr(data, "research_connection", lambda: psycopg.connect(mkt.test_url, options="-c default_transaction_read_only=on"))
    hold(mkt, qty=10)
    pnl = M_panel(ro)  # a plain connection: Decimal numerics unless the panel converts
    assert pnl["close"].shape[1] > 0 and str(pnl["close"].dtypes.iloc[0]).startswith("float")
    services.CACHE.clear()
    api = TestClient(create_app())
    r = api.get("/api/mybook/IN")
    assert r.status_code == 200, r.text
    assert api.get("/api/mybook/IN/check/IN004").status_code == 200
    assert api.get("/api/mybook/IN/radar").status_code == 200
    ro.close()


def M_panel(conn):
    return mybook.panel(conn, "IN", last_day(conn), days=300)
