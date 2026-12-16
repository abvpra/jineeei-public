# ruff: noqa: F811
"""The Trades page updates in place: what each write returns (the patch), the lazy sections, and their cache."""

import json

import pytest
from test_trades_api import H, api, post, trades_close, trades_conn  # noqa: F401

from jineeei.research import trades
from jineeei.web import trades_service

AT = "2026-10-14T10:00:00+05:30"


def fill(api, sym, side="buy", qty=3, price=None, **kw):
    price = price or trades_close(api, sym)
    r = post(api, "/api/trades/IN/fills", {"symbol": sym, "side": side, "qty": qty, "price": price, "filled_at": AT, "confirm_over": True, "force": True, **kw})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def acct(api):
    assert post(api, "/api/trades/IN/account", {}).status_code == 200
    return api


def holding(api, sym, qty=10):
    r = post(api, "/api/trades/IN/holdings", {"symbol": sym, "qty": qty, "avg_price": trades_close(api, sym) * 0.8, "buy_date": "2024-03-01"})
    assert r.status_code == 200, r.text
    return r.json()


def force_stop_advice(api):
    conn = trades_conn(api)
    conn.execute("UPDATE trades SET levels = levels || %s::jsonb WHERE status = 'open'", (json.dumps({"stop": 10_000.0}),))
    conn.commit()
    conn.close()
    assert post(api, "/api/trades/IN/advice/run").status_code == 200


# ----------------------------------------------------------------------------- the patch, per write type
def test_a_buy_returns_that_stocks_card_the_advice_and_the_header(acct):
    holding(acct, "IN020")  # a second position, so the weight depends on the whole portfolio
    r = fill(acct, "IN000")
    p = r["patch"]
    assert p["symbol"] == "IN000" and p["removed"] is False and p["holdings"] == [] and [c["symbol"] for c in p["trades"]] == ["IN000"]
    card = p["trades"][0]
    assert card["qty"] == 3 and card["ladder"]["stop"] < card["close"] and card["decision"]["action"] and 0 < card["weight"] < 1
    h = p["header"]
    assert h["slots"]["used"] == 1 and h["account"]["value"] and h["account"]["cash"] is not None and "paused" in h["guardrail"]
    assert h["to_sell"] == 0 and "closed_system" in h["verdict"]
    assert p["stale"] == ["chart", "allocation", "record", "tax"] and p["advice"] == []
    assert p["done"]["kind"] == "fill" and p["done"]["side"] == "buy" and p["done"]["undo"]["path"] == f"/fills/{r['fills'][0]['id']}/delete"
    assert not {"record", "curve", "risk", "shadows", "scorecard"} & set(p)  # nothing heavy rides along
    full = acct.get("/api/trades/IN").json()  # the patch card is the page card, weight and decision included
    assert next(c for c in full["cards"] if c["symbol"] == "IN000") == card
    assert full["account"] == h["account"]


def test_a_partial_sale_updates_the_card_and_a_full_sale_removes_it(acct):
    fill(acct, "IN000", qty=3)
    p = fill(acct, "IN000", "sell", qty=1)["patch"]
    assert p["trades"][0]["qty"] == 2 and p["removed"] is False and p["done"]["side"] == "sell"
    p = fill(acct, "IN000", "sell", qty=2)["patch"]
    assert p["removed"] is True and p["trades"] == [] and p["header"]["slots"]["used"] == 0


def test_undo_restores_the_card(acct):
    fill(acct, "IN000", qty=3)
    fill(acct, "IN000", "sell", qty=3)
    r = post(acct, "/api/trades/IN/fills/undo").json()
    p = r["patch"]
    assert p["done"]["kind"] == "undo" and p["removed"] is False and p["trades"][0]["qty"] == 3 and p["header"]["slots"]["used"] == 1
    full = acct.get("/api/trades/IN").json()
    assert next(c for c in full["cards"] if c["symbol"] == "IN000") == p["trades"][0]


def test_the_toasts_undo_removes_that_very_fill(acct):
    a = fill(acct, "IN000", qty=3)
    b = fill(acct, "IN001", qty=2)  # a later fill: "Undo last fill" would take this one, the toast of the first must not
    u = a["patch"]["done"]["undo"]
    p = post(acct, "/api/trades" + "/IN" + u["path"], u["body"]).json()["patch"]
    assert p["symbol"] == "IN000" and p["removed"] is True
    assert [c["symbol"] for c in acct.get("/api/trades/IN").json()["cards"]] == ["IN001"] and b["patch"]["trades"][0]["qty"] == 2


def test_an_edit_and_a_delete_return_patches(acct):
    t = fill(acct, "IN000", qty=3)
    fid = t["fills"][0]["id"]
    e = post(acct, f"/api/trades/IN/fills/{fid}/edit", {"fees": 9.99, "reason": "contract note"}).json()
    assert e["patch"]["symbol"] == "IN000" and e["patch"]["trades"][0]["qty"] == 3
    d = post(acct, f"/api/trades/IN/fills/{fid}/delete", {"reason": "typo"}).json()
    assert d["patch"]["removed"] is True


def test_answering_advice_returns_that_symbols_advice_rows(acct):
    fill(acct, "IN000", qty=3)
    force_stop_advice(acct)
    page = acct.get("/api/trades/IN").json()
    adv = page["advice"]
    assert len(adv) == 1 and next(c for c in page["cards"])["decision"]["action"] == "SELL"
    r = post(acct, f"/api/trades/IN/advice/{adv[0]['id']}", {"state": "ignored", "reason": "Other"}).json()
    p = r["patch"]
    assert r["state"] == "ignored" and p["symbol"] == "IN000" and p["advice"] == [] and p["header"]["to_sell"] == 0
    assert p["trades"][0]["decision"]["action"] != "SELL" or p["trades"][0]["decision"]["source"] != "advice"
    assert p["done"]["kind"] == "advice" and p["done"]["undo"]["body"] == {"state": "undone"}
    back = post(acct, "/api/trades/IN" + p["done"]["undo"]["path"], p["done"]["undo"]["body"]).json()["patch"]
    assert len(back["advice"]) == 1 and back["header"]["to_sell"] == 1 and back["done"]["undo"] is None
    assert back["trades"][0]["decision"]["action"] == "SELL"


def test_a_sale_made_from_advice_updates_the_card_and_clears_the_row(acct):
    fill(acct, "IN000", qty=3)
    force_stop_advice(acct)
    aid = acct.get("/api/trades/IN").json()["advice"][0]["id"]
    p = fill(acct, "IN000", "sell", qty=3, advice_id=aid)["patch"]
    assert p["removed"] is True and p["advice"] == [] and p["header"]["to_sell"] == 0


def test_cash_returns_the_header_and_the_ledger_only(acct):
    before = acct.get("/api/trades/IN").json()["account"]["cash"]
    r = post(acct, "/api/trades/IN/cash", {"kind": "deposit", "amount": 1000}).json()
    p = r["patch"]
    assert p["symbol"] is None and p["trades"] == [] and p["removed"] is False
    assert p["header"]["account"]["cash"] == pytest.approx(before + 1000) and p["ledger"][-1]["amount"] == 1000
    assert p["stale"] == ["chart", "allocation"] and p["done"]["undo"]["path"] == f"/cash/{r['id']}/delete"
    gone = post(acct, "/api/trades/IN" + p["done"]["undo"]["path"], p["done"]["undo"]["body"]).json()["patch"]
    assert gone["header"]["account"]["cash"] == pytest.approx(before) and all(e["amount"] != 1000 for e in gone["ledger"])


def test_holdings_writes_return_the_holdings_card(acct):
    p = holding(acct, "IN020")["patch"]
    h = p["holdings"][0]
    assert p["symbol"] == "IN020" and p["trades"] == [] and h["qty"] == 10 and h["decision"]["action"]
    hid = h["id"]
    s = post(acct, f"/api/trades/IN/holdings/{hid}/trade", {"side": "sell", "qty": 4, "price": h["close"]}).json()
    assert s["left"] == 6 and s["patch"]["holdings"][0]["qty"] == 6 and s["patch"]["done"]["left"] == 6
    b = post(acct, f"/api/trades/IN/holdings/{hid}/trade", {"side": "buy", "qty": 4, "price": h["close"]}).json()
    assert b["patch"]["holdings"][0]["qty"] == 10
    rm = post(acct, f"/api/trades/IN/holdings/{hid}/remove", {"reason": "sold elsewhere"}).json()
    assert rm["ok"] is True and rm["patch"]["removed"] is True and rm["patch"]["holdings"] == []


def test_moving_a_trade_to_a_holding_swaps_the_card(acct):
    t = fill(acct, "IN000", qty=3)
    r = post(acct, f"/api/trades/IN/trade/{t['id']}/move", {"mode": "thesis"})
    assert r.status_code == 200, r.text
    p = r.json()["patch"]
    assert p["symbol"] == "IN000" and p["trades"] == [] and [x["symbol"] for x in p["holdings"]] == ["IN000"] and p["removed"] is False


def test_the_patch_does_no_record_chart_or_shadow_work(acct, monkeypatch):
    from jineeei.research import trade_record

    fill(acct, "IN000", qty=3)

    def boom(*a, **k):
        raise AssertionError("heavy work in a write request")

    monkeypatch.setattr(trade_record, "record", boom)
    monkeypatch.setattr(trade_record, "shadow_curves", boom)
    monkeypatch.setattr(trades_service, "_curves", boom)
    monkeypatch.setattr(trades_service, "holdings_curve", boom)
    monkeypatch.setattr(trades_service, "_risk", boom)
    p = fill(acct, "IN001", qty=2)["patch"]
    assert p["symbol"] == "IN001" and p["trades"][0]["qty"] == 2
    assert post(acct, "/api/trades/IN/cash", {"kind": "deposit", "amount": 5}).json()["patch"]["header"]["account"]["cash"] is not None


def test_a_failing_patch_never_turns_a_committed_write_into_an_error(acct, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("patch failed")

    with monkeypatch.context() as mp:
        mp.setattr(trades_service, "patch", boom)
        r = post(acct, "/api/trades/IN/fills", {"symbol": "IN000", "side": "buy", "qty": 3, "price": trades_close(acct, "IN000"), "filled_at": AT})
    assert r.status_code == 200 and r.json()["patch"] is None  # the page reloads itself
    assert [c["symbol"] for c in acct.get("/api/trades/IN").json()["cards"]] == ["IN000"]


# ----------------------------------------------------------------------------- summary + lazy sections
def test_the_summary_is_light_and_the_sections_load_separately(acct):
    fill(acct, "IN000", qty=3)
    holding(acct, "IN020")
    s = acct.get("/api/trades/IN").json()
    assert not {"curve", "record", "exit_policy"} & set(s) and s["lazy"] == ["chart", "allocation", "record", "tax"]
    assert s["cards"] and s["holdings"] and s["advice"] == [] and s["risk"]["open_risk"] >= 0 and "donut" not in s["risk"]
    ch = acct.get("/api/trades/IN/section/chart").json()
    assert ch["curve"]["series"]["account"] and len(ch["curve"]["dates"]) > 1
    al = acct.get("/api/trades/IN/section/allocation").json()["risk"]
    assert al["donut"] and al["open_risk"] == pytest.approx(s["risk"]["open_risk"])
    rec = acct.get("/api/trades/IN/section/record").json()
    assert rec["exit_policy"]["policy"] and "closed_system" in rec["verdict"] and rec["record"] and "tax" not in rec["record"]
    assert "tax" in acct.get("/api/trades/IN/section/tax").json()
    full = acct.get("/api/trades/IN?full=1").json()  # the old one-call payload is the summary plus the sections
    assert full["curve"] == ch["curve"] and full["risk"]["donut"] == al["donut"] and full["record"]["exit_compare"] == rec["record"]["exit_compare"]
    assert acct.get("/api/trades/IN/section/nope").status_code == 404


def test_a_section_needs_the_account(api):
    assert api.get("/api/trades/IN/section/chart").status_code == 404


# ----------------------------------------------------------------------------- the cache
def test_sections_are_cached_until_a_write(acct, monkeypatch):
    from jineeei.research import trade_record

    fill(acct, "IN000", qty=3)
    n = {"record": 0}
    real = trade_record.record

    def counted(*a, **k):
        n["record"] += 1
        return real(*a, **k)

    monkeypatch.setattr(trade_record, "record", counted)
    for _ in range(3):
        assert acct.get("/api/trades/IN/section/record").status_code == 200
    acct.get("/api/trades/IN/section/tax")  # tax comes from the same cached record
    assert n["record"] == 1
    gen = trades_service._GEN["n"]
    fill(acct, "IN001", qty=2)  # any fill drops them
    assert trades_service._GEN["n"] > gen
    acct.get("/api/trades/IN/section/record")
    assert n["record"] == 2
    post(acct, "/api/trades/IN/cash", {"kind": "deposit", "amount": 100})  # so does cash
    acct.get("/api/trades/IN/section/record")
    assert n["record"] == 3
    acct.get("/api/trades/IN/section/record")
    assert n["record"] == 3


def test_a_change_made_elsewhere_changes_the_stamp(acct, monkeypatch):
    """The nightly run and the Groww sync are other processes: they cannot call invalidate(), the stamp notices them."""
    import datetime as dt

    from jineeei.research import trade_record

    fill(acct, "IN000", qty=3)
    n = {"record": 0}
    real = trade_record.record

    def counted(*a, **k):
        n["record"] += 1
        return real(*a, **k)

    monkeypatch.setattr(trade_record, "record", counted)
    acct.get("/api/trades/IN/section/record")
    acct.get("/api/trades/IN/section/record")
    assert n["record"] == 1
    conn = trades_conn(acct)
    trades.add_cash(conn, "IN", "deposit", 500, on=dt.date(2026, 10, 15))  # a write that bypasses the API (and invalidate())
    acct.get("/api/trades/IN/section/record")
    assert n["record"] == 2
    before = acct.get("/api/trades/IN/section/allocation").json()["risk"]["donut"]
    conn.execute("INSERT INTO holdings_existing (market, broker, symbol, qty, avg_price, added_on, ref_close, levels, active) VALUES ('IN','Groww','IN020',10,100,'2026-10-16',100,'{}'::jsonb,true)")
    conn.commit()
    conn.close()
    after = acct.get("/api/trades/IN/section/allocation").json()["risk"]["donut"]
    assert sum(x["value"] for x in after) > sum(x["value"] for x in before)


def test_each_caller_gets_its_own_copy_of_a_cached_section(acct):
    fill(acct, "IN000", qty=3)
    a = trades_service.lazy(trades_conn(acct), "IN", "chart")
    a["curve"]["dates"].clear()
    assert trades_service.lazy(trades_conn(acct), "IN", "chart")["curve"]["dates"]
