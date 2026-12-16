# ruff: noqa: F811
"""Recommended stocks, fix 1 (2 Nov 2026): at most 2 stocks per sector in the top 5 and 3 in the top 10, skipped stocks move down
with the reason "sector cap"; stocks you already hold keep their place with a chip and are not Trades buy-day candidates."""

import datetime as dt

from fastapi.testclient import TestClient
from test_trades import (  # noqa: F401  (fixtures)
    CLOSE,
    SYMS,
    acct,
    fixed_clock,
    mkt,
    put_eval,
    put_run,
)

from jineeei.research import pool_eval, trade_advice, trades
from jineeei.web import services
from jineeei.web.server import create_app

D = dt.date
CFG = {"enabled": True, "top5_per_sector": 2, "top10_per_sector": 3}
BUY = D(2026, 10, 19)
BEFORE_OPEN = dt.datetime(2026, 10, 17, 6, 30, tzinfo=dt.UTC)


def cands(symbols):
    return [{"rank": k + 1, "symbol": s} for k, s in enumerate(symbols)]


# ----------------------------------------------------------------------------- the rule itself
def test_no_sector_has_more_than_two_in_the_top_five_or_three_in_the_top_ten():
    sec = {s: "A" for s in "abcdefg"} | {s: "B" for s in "hijk"} | {"l": "C", "m": "C", "n": "C", "o": "D"}
    rows, _ = pool_eval.diversify(cands(list("abcdefghijklmno")), sec, CFG, 10)
    syms = [r["symbol"] for r in rows]
    assert syms[:5] == ["a", "b", "h", "i", "l"]  # c..g are all sector A: skipped, h and i (B) and l (C) come up
    for top in (5, 10):
        per: dict[str, int] = {}
        for s in syms[:top]:
            per[sec[s]] = per.get(sec[s], 0) + 1
        assert max(per.values()) <= (2 if top == 5 else 3), (top, per)
    assert [r["rank"] for r in rows] == list(range(1, 11))


def test_a_skipped_stock_moves_down_with_the_reason_and_its_old_rank():
    sec = {"a": "A", "b": "A", "c": "A", "d": "B", "e": "C", "f": "D", "g": "E"}
    rows, skipped = pool_eval.diversify(cands(list("abcdefg")), sec, CFG, 7)
    assert [r["symbol"] for r in rows] == ["a", "b", "d", "e", "f", "c", "g"]  # c waits for the sixth place (top 10 allows 3)
    by = {r["symbol"]: r for r in rows}
    assert by["c"]["skip_reason"] == "sector cap" and by["c"]["orig_rank"] == 3 and by["c"]["rank"] == 6
    assert by["a"]["skip_reason"] is None and by["d"]["skip_reason"] is None and by["d"]["orig_rank"] == 4
    assert skipped == []  # c made the list


def test_skipped_stocks_that_do_not_make_the_list_are_reported():
    sec = {s: "A" for s in "abcde"} | {"f": "B", "g": "C", "h": "D", "i": "E"}
    rows, skipped = pool_eval.diversify(cands(list("abcdefghi")), sec, CFG, 5)
    assert [r["symbol"] for r in rows] == ["a", "b", "f", "g", "h"]
    assert [(x["symbol"], x["orig_rank"], x["reason"]) for x in skipped] == [("c", 3, "sector cap"), ("d", 4, "sector cap"), ("e", 5, "sector cap")]


def test_stocks_without_a_sector_are_never_capped_and_a_list_is_never_shorter():
    rows, _ = pool_eval.diversify(cands(list("abcdef")), {}, CFG, 6)
    assert [r["symbol"] for r in rows] == list("abcdef") and not any(r["skip_reason"] for r in rows)
    one = {s: "A" for s in "abcdef"}  # nothing else to choose: the best one is taken anyway
    rows, _ = pool_eval.diversify(cands(list("abcdef")), one, CFG, 6)
    assert len(rows) == 6


def test_no_cap_below_the_tenth_place_and_the_list_is_cut_at_n():
    sec = {s: "A" for s in "abcdefghijklm"}
    rows, _ = pool_eval.diversify(cands(list("abcdefghijklm")), sec, CFG, 12)
    assert len(rows) == 12  # the cap cannot be met: they are taken in order
    short, _ = pool_eval.diversify(cands(list("abcdefghijklm")), {}, CFG, 4)
    assert [r["symbol"] for r in short] == list("abcd")


# ----------------------------------------------------------------------------- the real list
def set_sectors(conn, mapping):
    for sym, sec in mapping.items():
        conn.execute("UPDATE fundamentals SET sector = %s, industry = %s WHERE market = 'IN' AND symbol = %s", (sec, sec, sym))
    conn.commit()


def test_recommended_top_applies_the_caps_and_marks_the_reason(acct, mkt):
    set_sectors(mkt, {SYMS[0]: "Banks", SYMS[1]: "Banks", SYMS[2]: "Banks", SYMS[3]: "Autos", SYMS[4]: "Pharma", SYMS[5]: "Software"})
    rec = pool_eval.recommended_top(mkt, "IN", 10, timing=False)
    syms = [r["symbol"] for r in rec["rows"]]
    assert syms[:5] == [SYMS[0], SYMS[1], SYMS[3], SYMS[4], SYMS[5]]  # IN002 (a third bank) moved down
    by = {r["symbol"]: r for r in rec["rows"]}
    assert by[SYMS[2]]["skip_reason"] == "sector cap" and by[SYMS[2]]["orig_rank"] == 3 and by[SYMS[2]]["rank"] > 5
    assert by[SYMS[0]]["sector"] == "Banks" and [r["rank"] for r in rec["rows"]] == list(range(1, len(syms) + 1))


def test_the_switch_turns_the_caps_off(acct, mkt, monkeypatch):
    set_sectors(mkt, {SYMS[0]: "Banks", SYMS[1]: "Banks", SYMS[2]: "Banks"})
    monkeypatch.setattr(pool_eval, "diversify_config", lambda: CFG | {"enabled": False})
    rec = pool_eval.recommended_top(mkt, "IN", 10, timing=False)
    assert [r["symbol"] for r in rec["rows"]][:3] == SYMS[:3] and not any(r.get("skip_reason") for r in rec["rows"])


# ----------------------------------------------------------------------------- held stocks
def test_held_stocks_stay_on_the_list_with_a_chip(acct, mkt):
    px = trades.last_close(mkt, "IN", SYMS[3], CLOSE)[1]
    trade_advice.add_holding(mkt, "IN", symbol=SYMS[3], qty=2, avg_price=px, buy_date=D(2026, 10, 1), added_on=CLOSE)
    trades.record_fill(mkt, "IN", symbol=SYMS[4], side="buy", qty=1, price=trades.last_close(mkt, "IN", SYMS[4], CLOSE)[1],
                       filled_at=dt.datetime(2026, 10, 13, 10, 0, tzinfo=trades._tz("IN")))  # fmt: skip
    assert pool_eval.held_map(mkt, "IN") == {SYMS[3]: "holding", SYMS[4]: "slot"}
    rec = pool_eval.recommended_top(mkt, "IN", 10, timing=False)
    by = {r["symbol"]: r for r in rec["rows"]}
    assert by[SYMS[3]]["held"] == "holding" and by[SYMS[4]]["held"] == "slot" and by[SYMS[5]]["held"] is None


def test_a_stock_in_existing_holdings_is_not_a_buy_day_candidate_unless_the_switch_is_off(acct, mkt, monkeypatch):
    px = trades.last_close(mkt, "IN", SYMS[1], CLOSE)[1]
    trade_advice.add_holding(mkt, "IN", symbol=SYMS[1], qty=2, avg_price=px, buy_date=D(2026, 10, 1), added_on=CLOSE)
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    c = next(c for c in day["candidates"] if c["symbol"] == SYMS[1])
    assert c["eligible"] is False and c["excluded"] == "already in your Existing holdings" and c["held"] == "holding"
    assert SYMS[1] not in [x["symbol"] for x in day["top"]] and len(day["top"]) == 5  # the list fills up with the next stock instead
    real = trades.load_config
    monkeypatch.setattr(trades, "load_config", lambda: {**real(), "buy_day": {**real()["buy_day"], "exclude_held": False}})
    again = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    c2 = next(c for c in again["candidates"] if c["symbol"] == SYMS[1])
    assert c2["eligible"] is True and c2["warning"] == "also in your existing holdings"


def test_the_buy_day_follows_the_capped_order_and_shows_the_skip(acct, mkt):
    set_sectors(mkt, {SYMS[0]: "Banks", SYMS[1]: "Banks", SYMS[2]: "Banks", SYMS[3]: "Autos", SYMS[4]: "Pharma", SYMS[5]: "Software"})
    trades.update_account(mkt, "IN", {"sector_cap": 6, "slot_size": 100000})
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    order = [c["symbol"] for c in day["candidates"] if c["rank"]]
    assert order[:5] == [SYMS[0], SYMS[1], SYMS[3], SYMS[4], SYMS[5]]
    skipped = next(c for c in day["candidates"] if c["symbol"] == SYMS[2])
    assert skipped["sector_skip"] == "sector cap" and skipped["rank"] > 5


# ----------------------------------------------------------------------------- the page
def test_the_page_data_has_the_recommended_list_with_sector_held_and_skip(acct, mkt, monkeypatch):
    set_sectors(mkt, {SYMS[0]: "Banks", SYMS[1]: "Banks", SYMS[2]: "Banks", SYMS[3]: "Autos"})
    px = trades.last_close(mkt, "IN", SYMS[3], CLOSE)[1]
    trade_advice.add_holding(mkt, "IN", symbol=SYMS[3], qty=2, avg_price=px, buy_date=D(2026, 10, 1), added_on=CLOSE)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    j = TestClient(create_app()).get("/api/pool/IN").json()
    rec = {r["symbol"]: r for r in j["recommended"]}
    assert rec[SYMS[2]]["skip_reason"] == "sector cap" and rec[SYMS[2]]["orig_rank"] == 3 and rec[SYMS[3]]["held"] == "holding"
    assert rec[SYMS[0]]["sector"] == "Banks" and j["diversify"]["top5_per_sector"] == 2 and j["recommended"][0]["rank"] == 1
    held_top = [t for t in j["top"] if t["symbol"] == SYMS[3]]
    assert held_top and held_top[0]["held"] == "holding"


def test_the_shipped_defaults():
    d = pool_eval.diversify_config()
    assert d == {"enabled": True, "top5_per_sector": 2, "top10_per_sector": 3}
    assert trades.load_config()["buy_day"]["exclude_held"] is True
