"""Trades API: the whole flow through HTTP on a synthetic market (account, buy day, fill, advice, holdings, export)."""

import datetime as dt
import json

import pytest
from fastapi.testclient import TestClient

from jineeei.research import paper, trades
from jineeei.web import services
from jineeei.web.server import create_app

D = dt.date
FIXED = dt.datetime(2026, 10, 17, 6, 30, tzinfo=dt.UTC)  # Sat 17 Oct, before the Mon 19 Oct open
RUN_AT = dt.datetime(2026, 10, 16, 14, 0, tzinfo=dt.UTC)
H = {"X-Jineeei-Action": "1"}


@pytest.fixture
def api(conn, monkeypatch):
    from synthetic import populate, populate_fundamentals

    monkeypatch.setattr(paper, "now_utc", lambda: FIXED)
    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    populate_fundamentals(conn)
    syms = [f"IN{k:03d}" for k in range(12)]
    picks = [{"symbol": s, "scored": True, "chosen": True, "ensemble_pct": 0.99 - 0.01 * k, "agree": 3, "voters": 3, "close": 100.0}
             for k, s in enumerate(syms[:3])]  # fmt: skip
    top = [
        {"symbol": s, "ensemble_pct": 0.9 - 0.01 * k, "agree": 2, "voters": 3, "close": 100.0}
        for k, s in enumerate(syms[3:])
    ]
    conn.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, top, created_at) VALUES ('IN',%s,'{}','{}',%s::jsonb,%s::jsonb,%s)",
                 (D(2026, 10, 16), json.dumps(picks), json.dumps(top), RUN_AT))  # fmt: skip
    for s in syms:
        conn.execute(
            "INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, checks, "
            "evaluator_version, created_at) VALUES ('IN',%s,%s,'pool',20,'green',85,0,0,0,0,'[]'::jsonb,1,%s)", (D(2026, 10, 16), s, RUN_AT))  # fmt: skip
    conn.commit()
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    return TestClient(create_app())


def post(api, url, body=None):
    return api.post(url, json=body or {}, headers=H)


def test_whole_flow(api):
    # no account yet: the page says so and offers the defaults
    r = api.get("/api/trades/IN").json()
    assert r["account"] is None and r["defaults"]["start_capital"] == 30000
    # writes need the action header
    assert api.post("/api/trades/IN/account", json={}).status_code == 403
    r = post(api, "/api/trades/IN/account", {})
    assert (
        r.status_code == 200
        and r.json()["start_capital"] == 30000
        and r.json()["slots"]["total"] == 6
    )
    page = api.get("/api/trades/IN").json()
    assert page["account"]["value"] == 30000 and page["cards"] == [] and page["advice"] == []
    assert page["config"]["buys"] == 3 and page["verdict"]["closed_system"] == 0
    assert page["buy_day"] is None

    # settings and slot size are logged
    r = post(api, "/api/trades/IN/account", {"slot_size": 6000, "settings": {"mute": True, "lanes_allowed": ["trusted", "lead", "experimental", "failed"], "exclude_stages": []}})
    assert (
        r.status_code == 200
        and r.json()["settings"]["mute"] is True
        and r.json()["slot_size"] == 6000
    )
    assert post(api, "/api/trades/IN/account", {"settings": {"nonsense": 1}}).status_code == 422

    # a buy day for Monday, frozen from Friday's run
    r = post(api, "/api/trades/IN/buy-day/build", {})
    assert r.status_code == 200
    bd = r.json()
    assert (
        bd["buy_session"] == "2026-10-19"
        and bd["signal_date"] == "2026-10-16"
        and len(bd["top"]) <= 5
    )
    top = [x["symbol"] for x in bd["top"]]
    assert top and bd["buys"] == min(3, len(top))
    cur = api.get("/api/trades/IN/buy-day").json()
    assert cur["buy_day"]["id"] == bd["id"]
    ch = post(api, "/api/trades/IN/buy-day/choose", {"buy_day_id": bd["id"], "symbols": top[:1]})
    assert ch.status_code == 200 and ch.json()["current_choice"]["symbols"] == top[:1]
    assert (
        post(
            api, "/api/trades/IN/buy-day/choose", {"buy_day_id": bd["id"], "symbols": ["IN040"]}
        ).status_code
        == 422
    )

    # a fill from the chosen stock
    px = bd["top"][0]["close"]
    f = post(
        api,
        "/api/trades/IN/fills",
        {
            "symbol": top[0],
            "side": "buy",
            "qty": 3,
            "price": px,
            "filled_at": "2026-10-14T10:00:00+05:30",
        },
    )
    assert f.status_code == 200, f.text
    t = f.json()
    assert t["status"] == "open" and t["fills"][0]["fees"] > 0
    bad = post(
        api, "/api/trades/IN/fills", {"symbol": top[0], "side": "sell", "qty": 99, "price": px}
    )
    assert bad.status_code == 422 and "Only 3" in bad.json()["error"]
    unknown = post(
        api, "/api/trades/IN/fills", {"symbol": "NOPE", "side": "buy", "qty": 1, "price": 5}
    )
    assert unknown.status_code == 404

    page = api.get("/api/trades/IN?full=1").json()
    assert (
        len(page["cards"]) == 1
        and page["cards"][0]["symbol"] == top[0]
        and page["cards"][0]["ladder"]["stop"] < px
    )
    assert (
        page["account"]["slots"]["used"] == 1
        and page["risk"]["open_risk"] >= 0
        and page["curve"]["series"]["account"]
    )
    pos = api.get(f"/api/trades/IN/position/trade/{t['id']}").json()
    assert (
        pos["candles"]
        and pos["marks"][0]["side"] == "buy"
        and pos["levels"]["stop"] == t["levels"]["stop"]
    )

    # tonight's step: force a stop and see the advice on the page
    conn = trades_conn(api)
    conn.execute("UPDATE trades SET levels = levels || %s::jsonb", (json.dumps({"stop": px * 3}),))
    conn.commit()
    conn.close()
    run = post(api, "/api/trades/IN/run").json()
    assert [c["rule"] for c in run["advice"]["created"]] == ["stop"]
    adv = api.get("/api/trades/IN").json()["advice"]
    assert len(adv) == 1 and adv[0]["state"] == "new"
    assert (
        post(api, f"/api/trades/IN/advice/{adv[0]['id']}", {"state": "ignored"}).status_code == 422
    )
    ok = post(api, f"/api/trades/IN/advice/{adv[0]['id']}", {"state": "ignored", "reason": "Other"})
    assert ok.json()["state"] == "ignored" and api.get("/api/trades/IN").json()["advice"] == []

    # fills can be corrected, with an audit row, and undone
    fid = t["fills"][0]["id"]
    e = post(api, f"/api/trades/IN/fills/{fid}/edit", {"fees": 9.99, "reason": "contract note"})
    assert e.status_code == 200 and e.json()["fills"][0]["fees"] == 9.99
    u = post(api, "/api/trades/IN/fills/undo")
    assert u.status_code == 200 and u.json()["status"] == "closed"

    # exports
    csv_text = api.get("/api/trades/IN/export?what=fills").text
    assert csv_text.splitlines()[0].startswith("id,symbol,side") and top[0] in csv_text
    assert api.get("/api/trades/IN/export?what=bogus").status_code == 422


def trades_conn(api):

    from jineeei.db import connect

    return connect()


def test_holdings_and_cash_and_prices(api):
    post(api, "/api/trades/IN/account", {})
    px = trades_close(api, "IN011")
    h = post(
        api,
        "/api/trades/IN/holdings",
        {
            "symbol": "IN011",
            "qty": 10,
            "avg_price": px / 2,
            "buy_date": "2024-03-01",
            "added_on": "2026-10-16",
        },
    )
    assert h.status_code == 200 and h.json()["levels"]["entry"] == pytest.approx(px)
    page = api.get("/api/trades/IN").json()
    assert len(page["holdings"]) == 1 and page["holdings"][0]["pnl_pct"] == pytest.approx(
        1.0, abs=0.01
    )
    assert page["account"]["slots"]["used"] == 0  # holdings are outside the test budget
    up = post(
        api,
        "/api/trades/IN/holdings/parse",
        {
            "filename": "h.csv",
            "content": "U3RvY2sgTmFtZSxRdWFudGl0eSxBdmVyYWdlIGJ1eSBwcmljZQpJTjAwMSwxMCwxMDA=",
        },
    )
    assert up.status_code == 200 and up.json()["rows"][0]["symbol"] == "IN001"
    imp = post(
        api,
        "/api/trades/IN/holdings/import",
        {
            "rows": [
                {"symbol": "IN001", "qty": 10, "avg_price": 100},
                {"symbol": "NOPE", "qty": 1, "avg_price": 1},
            ]
        },
    )
    assert imp.json()["added"] == ["IN001"] and imp.json()["failed"][0]["symbol"] == "NOPE"
    hid = h.json()["id"]
    assert post(api, f"/api/trades/IN/holdings/{hid}/edit", {"qty": 12}).json()["qty"] == 12
    assert post(api, f"/api/trades/IN/holdings/{hid}/remove", {"reason": "sold"}).json()["ok"] is True
    c = post(
        api,
        "/api/trades/IN/cash",
        {"kind": "deposit", "amount": 5000, "on": "2026-10-17", "note": "top up"},
    )
    assert c.status_code == 200
    assert api.get("/api/trades/IN").json()["account"]["value"] == pytest.approx(35000)
    assert post(api, f"/api/trades/IN/cash/{c.json()['id']}/delete", {"reason": "typo"}).json()["ok"] is True
    assert api.get("/api/trades/IN").json()["account"]["value"] == pytest.approx(30000)
    # prices outside market hours are the last close, labelled so
    p = api.get("/api/trades/IN/prices?symbols=IN011,IN001").json()
    assert (
        p["hours"]["open"] is False
        and p["prices"]["IN011"]["source"] == "close"
        and p["prices"]["IN011"]["label"] == "close"
    )
    assert p["prices"]["IN011"]["price"] == pytest.approx(px)


def trades_close(api, sym):
    conn = trades_conn(api)
    paper.float_numeric(conn)
    try:
        return trades.last_close(conn, "IN", sym)[1]
    finally:
        conn.close()
