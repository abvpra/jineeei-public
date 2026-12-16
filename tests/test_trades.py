"""Trades backend: cost models, buy days (rule, freeze, lock), fills with audit, time-weighted return, guardrail,
exit advice (states, supersede, immutability), existing holdings, corporate actions. Synthetic data, fixed clock."""

import datetime as dt
import json

import psycopg
import pytest

from jineeei.research import costs, paper, pool_eval, trade_advice, trades
from jineeei.web import services

D = dt.date
UTC = dt.UTC
# The synthetic market ends Fri 16 Oct 2026; "now" is Sat 17 Oct, 12:00 IST: before the Mon 19 Oct open.
FIXED = dt.datetime(2026, 10, 17, 6, 30, tzinfo=UTC)
RUN_AT = dt.datetime(2026, 10, 16, 14, 0, tzinfo=UTC)  # the processing run, after the Friday close
SYMS = [f"IN{k:03d}" for k in range(12)]
CLOSE = D(2026, 10, 16)  # last stored session
OPEN_DAY = D(2026, 10, 12)
MON, THU = D(2026, 10, 19), D(2026, 10, 22)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(paper, "now_utc", lambda: FIXED)


REAL_DIVERSIFY = pool_eval.diversify_config


@pytest.fixture(autouse=True)
def no_diversify(monkeypatch):
    """The synthetic stocks cycle through four sectors, so the sector caps of the Recommended list (2 in the top 5, 3 in the top 10) would
    reorder them. These tests are about buy-day mechanics and the plain ranking; the caps have their own tests (test_recommended_diversify.py)."""
    monkeypatch.setattr(pool_eval, "diversify_config", lambda: {**REAL_DIVERSIFY(), "enabled": False})


@pytest.fixture(autouse=True)
def loose_sizing(monkeypatch):
    """These tests are about fills, advice, returns and the buy-day rule, not about position size: they buy several slots at a
    time. The size rule has its own tests (tests/test_trades_sizing.py)."""
    real = trades.sizing_check
    monkeypatch.setattr(trades, "sizing_check", lambda *a, **k: real(*a, **k) | {"over_slot": False, "over_budget": False})


@pytest.fixture
def mkt(conn):
    from synthetic import populate, populate_fundamentals

    planted = populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    populate_fundamentals(conn)
    paper.float_numeric(conn)
    conn.planted = planted
    return conn


def put_run(conn, symbols=SYMS, chosen=3, as_of=CLOSE, at=RUN_AT):
    """A model run whose chosen pool picks are the first `chosen` symbols and whose whole-universe top is the rest
    (the first chosen one repeats there, to prove de-duplication)."""
    picks = [{"symbol": s, "scored": True, "chosen": True, "ensemble_pct": 0.99 - 0.01 * k, "agree": 3, "voters": 3,
              "close": 100.0 + k} for k, s in enumerate(symbols[:chosen])]  # fmt: skip
    top = [{"symbol": s, "ensemble_pct": 0.9 - 0.01 * k, "agree": 2, "voters": 3, "close": 100.0 + k}
           for k, s in enumerate([symbols[0], *symbols[chosen:]])]  # fmt: skip
    return conn.execute(
        "INSERT INTO pool_runs (market, as_of, params, models, picks, top, created_at) VALUES ('IN',%s,'{}','{}',%s::jsonb,%s::jsonb,%s) RETURNING id",
        (as_of, json.dumps(picks), json.dumps(top), at)).fetchone()[0]  # fmt: skip


def put_eval(conn, symbol, verdict="green", as_of=CLOSE, at=RUN_AT, checks=None):
    conn.execute(
        "INSERT INTO evaluations (market, as_of, symbol, context, hold_sessions, verdict, mark, n_red, n_amber, n_support, n_unknown, "
        "checks, evaluator_version, created_at) VALUES ('IN',%s,%s,'pool',20,%s,%s,0,0,0,0,%s::jsonb,1,%s)",
        (as_of, symbol, verdict, {"red": 20, "amber": 60, "green": 85}[verdict], json.dumps(checks or []), at))  # fmt: skip


@pytest.fixture
def acct(mkt):
    a = trades.ensure_account(mkt, "IN", today=D(2026, 10, 1))
    # the old tests are about buy-day mechanics, not the focus-plan filters (own tests in test_trades_lanes.py)
    trades.update_account(mkt, "IN", {"lanes_allowed": ["trusted", "lead", "experimental", "failed"], "exclude_stages": []})
    put_run(mkt)
    for s in SYMS:
        put_eval(mkt, s)
    mkt.commit()
    return a


def close_of(conn, sym, d=CLOSE):
    return trades.last_close(conn, "IN", sym, d)[1]


def at(day: D, hh=10, mm=0):
    return dt.datetime.combine(day, dt.time(hh, mm), tzinfo=trades._tz("IN"))


# ----------------------------------------------------------------------------- costs
def test_groww_round_trip_on_one_slot_is_about_46_rupees():
    cfg = costs.load_config()
    rt = costs.round_trip(cfg, "groww_delivery", 50, 100.0)  # Rs 5,000 each way
    assert rt["total"] == pytest.approx(46.5, abs=0.2) and rt["pct"] == pytest.approx(
        0.0093, abs=0.0003
    )
    b = costs.fee(cfg, "groww_delivery", "buy", 50, 100.0)
    assert (
        b["detail"]["brokerage"] == 5.0
        and b["detail"]["stt"] == pytest.approx(5.0)
        and "dp" not in b["detail"]
    )
    s = costs.fee(cfg, "groww_delivery", "sell", 50, 100.0)
    assert s["detail"]["dp"] == 20.0 and "stamp_duty" not in s["detail"]
    # brokerage: 0.1% when under Rs 20, capped at 20, never under 5
    assert costs.fee(cfg, "groww_delivery", "buy", 1, 100.0)["detail"]["brokerage"] == 5.0
    assert costs.fee(cfg, "groww_delivery", "buy", 100, 1000.0)["detail"]["brokerage"] == 20.0


def test_dp_charge_is_paid_on_every_sell_day():
    cfg = costs.load_config()
    first = costs.fee(cfg, "groww_delivery", "sell", 25, 100.0, new_sell_day=True)["total"]
    again_same_day = costs.fee(cfg, "groww_delivery", "sell", 25, 100.0, new_sell_day=False)[
        "total"
    ]
    assert first - again_same_day == pytest.approx(20 * 1.18)  # DP 16.5 + 3.5 plus 18% GST
    # replaying two partial sells on two days pays it twice
    fn = costs.cost_fn(cfg, "groww_delivery")
    assert fn("sell", 25, 100.0, True) == first and fn("sell", 25, 100.0, True) == first


def test_indmoney_fees():
    cfg = costs.load_config()
    f = costs.fee(cfg, "indmoney_global", "buy", 2, 100.0)  # $200: 0.25% = 0.50 + 18% GST
    assert f["total"] == pytest.approx(0.59, abs=0.005)
    big = costs.fee(cfg, "indmoney_global", "buy", 1000, 100.0)  # $100,000: capped at $25 + GST
    assert big["detail"]["brokerage"] == 25.0 and big["total"] == pytest.approx(29.5)
    assert costs.fee(cfg, "indmoney_direct", "buy", 1000, 100.0)["total"] == 0
    sell = costs.fee(cfg, "indmoney_global", "sell", 1000, 100.0)
    assert sell["detail"]["sec_fee"] == pytest.approx(2.78) and "finra_taf" in sell["detail"]


# ----------------------------------------------------------------------------- buy days
def test_buy_sessions_are_monday_and_thursday_and_move_with_holidays(mkt):
    assert trades.buy_sessions(mkt, "IN", D(2026, 10, 12), D(2026, 10, 25)) == [
        D(2026, 10, 12),
        D(2026, 10, 15),
        MON,
        THU,
    ]
    assert trades.next_buy_session(mkt, "IN", D(2026, 10, 16)) == MON
    assert trades.next_buy_session(mkt, "IN", MON) == THU
    mkt.execute(
        "INSERT INTO market_holidays (market, holiday_date, description) VALUES ('IN', %s, 'test')",
        (THU,),
    )
    mkt.execute(
        "INSERT INTO market_holidays (market, holiday_date, description) VALUES ('IN', %s, 'test')",
        (MON,),
    )
    got = trades.buy_sessions(mkt, "IN", D(2026, 10, 19), D(2026, 10, 25))
    assert got == [D(2026, 10, 20), D(2026, 10, 23)]  # Tuesday and Friday; never two in one session
    assert not trades.is_buy_session(mkt, "IN", MON)
    # a long break that pushes both onto one session gives one buy day
    for d in (D(2026, 10, 20), D(2026, 10, 21)):
        mkt.execute(
            "INSERT INTO market_holidays (market, holiday_date, description) VALUES ('IN', %s, 'test')",
            (d,),
        )
    assert trades.buy_sessions(mkt, "IN", D(2026, 10, 19), D(2026, 10, 25)) == [D(2026, 10, 23)]


def test_recommended_top_is_what_the_page_shows(acct, mkt):
    rec = pool_eval.recommended_top(mkt, "IN")
    assert [r["symbol"] for r in rec["rows"]] == SYMS[
        :10
    ]  # chosen by ensemble, then the whole-universe top, no repeats
    assert [r["origin"] for r in rec["rows"]][:3] == ["chosen"] * 3 and rec["rows"][3][
        "origin"
    ] == "top"
    page = services.pool_view(mkt, "IN")
    assert [(x["symbol"], x["rank"]) for x in page["recommended"]] == [
        (r["symbol"], r["rank"]) for r in rec["rows"]
    ]
    # a later run is ignored when the list is frozen before it was made
    put_run(mkt, symbols=list(reversed(SYMS)), at=RUN_AT + dt.timedelta(days=2))
    frozen = pool_eval.recommended_top(mkt, "IN", created_before=RUN_AT + dt.timedelta(hours=1))
    assert [r["symbol"] for r in frozen["rows"]] == SYMS[:10]
    assert pool_eval.recommended_top(mkt, "IN")["rows"][0]["symbol"] != SYMS[0]


def hold(conn, sym, qty=10, day=OPEN_DAY, **kw):
    return trades.record_fill(
        conn,
        "IN",
        symbol=sym,
        side="buy",
        qty=qty,
        price=close_of(conn, sym, day),
        filled_at=at(day),
        **kw,
    )


def test_buy_day_rule_freezes_the_list_and_excludes_the_right_stocks(acct, mkt):
    ref = sorted(close_of(mkt, s) for s in SYMS)
    slot = ref[len(ref) // 2]  # about half the candidates cost more than one slot
    trades.update_account(mkt, "IN", {"slot_size": slot})
    mkt.execute(
        "UPDATE fundamentals SET sector = 'SX' WHERE market = 'IN' AND symbol = ANY(%s)",
        (["IN004", "IN020", "IN021"],),
    )
    mkt.execute(
        "UPDATE fundamentals SET sector = 'SY' WHERE market = 'IN' AND symbol = ANY(%s)",
        (["IN001", "IN002", "IN003", "IN005", "IN006", "IN007", "IN008", "IN009", "IN000"],),
    )
    mkt.commit()
    for s in ("IN020", "IN021"):  # two open system stocks in sector SX
        hold(mkt, s, qty=1, origin="system")
    hold(mkt, "IN002", qty=1, origin="system")  # held: ranked, excluded
    # IN003 was bought and sold on 13-14 Oct: inside the 10-session cooldown
    hold(mkt, "IN003", qty=1, day=D(2026, 10, 13), origin="mine")
    trades.record_fill(
        mkt,
        "IN",
        symbol="IN003",
        side="sell",
        qty=1,
        price=close_of(mkt, "IN003", D(2026, 10, 14)),
        filled_at=at(D(2026, 10, 14)),
    )
    put_eval(mkt, "IN001", "red")
    mkt.execute("DELETE FROM evaluations WHERE symbol = 'IN001' AND verdict = 'green'")
    mkt.commit()

    bd = trades.build_buy_day(mkt, "IN", MON)
    assert (
        bd["signal_date"] == D(2026, 10, 16)
        and bd["source"] == "recommended"
        and bd["locked_at"] == paper.opens_at("IN", MON)
    )
    assert bd["run_info"]["run"]["as_of"] == "2026-10-16"
    c = {x["symbol"]: x for x in bd["candidates"]}
    assert list(c) == SYMS[:10]  # ranks 1-10, in order
    assert "red" in c["IN001"]["excluded"] and not c["IN001"]["eligible"]
    assert "already held" in c["IN002"]["excluded"]
    assert "cooldown" in c["IN003"]["excluded"]
    assert "SX" in c["IN004"]["excluded"]
    for x in c.values():
        if x["excluded"] and "one share costs" in x["excluded"]:
            assert x["close"] > slot
        if x["eligible"]:
            assert x["close"] <= slot and x["qty"] == int(slot // x["close"]) and x["qty"] >= 1
            assert x["stop"] < x["close"] < x["t1"] and x["est_cost"]["total"] > 0
    elig = [x["symbol"] for x in bd["candidates"] if x["eligible"]]
    assert [x["symbol"] for x in bd["top"]] == elig[
        :5
    ]  # the first five eligible, no deeper than rank 10
    assert [x["top_rank"] for x in bd["top"]] == list(range(1, len(bd["top"]) + 1))
    assert bd["free_slots"] == 3 and bd["buys"] == min(3, 3, len(bd["top"]))

    # a rebuild before the lock is allowed and counted; the list can change until then
    put_eval(mkt, "IN000", "red", at=RUN_AT + dt.timedelta(minutes=5))
    mkt.execute("DELETE FROM evaluations WHERE symbol = 'IN000' AND verdict = 'green'")
    mkt.commit()
    again = trades.build_buy_day(mkt, "IN", MON)
    assert again["id"] == bd["id"] and again["rebuilds"] == 1
    assert "red" in {x["symbol"]: x for x in again["candidates"]}["IN000"]["excluded"]
    # after the open nothing can change it, whatever happened since
    later = paper.opens_at("IN", MON) + dt.timedelta(minutes=1)
    put_eval(mkt, "IN005", "red", at=later)
    mkt.commit()
    frozen = trades.build_buy_day(mkt, "IN", MON, now=later)
    assert (
        frozen["candidates"] == again["candidates"] and frozen["rebuilds"] == 1 and frozen["locked"]
    )
    with pytest.raises(trades.Locked, match="hindsight"):
        trades.build_buy_day(
            mkt, "IN", THU, now=paper.opens_at("IN", THU) + dt.timedelta(minutes=1)
        )
    with pytest.raises(trades.Invalid, match="not a buy day"):
        trades.build_buy_day(mkt, "IN", D(2026, 10, 20))


def test_stale_model_run_does_not_make_a_list(acct, mkt):
    mkt.execute("UPDATE pool_runs SET as_of = %s", (D(2026, 10, 15),))
    mkt.commit()
    with pytest.raises(trades.Invalid, match="not 2026-10-16"):
        trades.build_buy_day(mkt, "IN", MON)
    # the nightly planner reports it instead of failing
    out = trades.plan_next_buy_day(mkt, "IN")
    assert out["ok"] is False and "process" in out["reason"]


def test_latest_run_is_used_when_tonights_has_not_happened_yet_and_replaced_by_the_fresh_one(acct, mkt):
    mkt.execute("UPDATE pool_runs SET as_of = %s", (D(2026, 10, 15),))
    mkt.commit()
    bd = trades.build_buy_day(mkt, "IN", MON, latest=True)  # the newest run is the 15 Oct close; 16 Oct is expected
    assert bd["signal_date"] == D(2026, 10, 15) and bd["run_info"]["stale_signal"] == "2026-10-16"
    assert len(bd["top"]) > 0
    put_run(mkt, as_of=CLOSE, at=RUN_AT + dt.timedelta(hours=1))
    mkt.commit()
    again = trades.build_buy_day(mkt, "IN", MON)  # the nightly rebuild, before the open
    assert again["id"] == bd["id"] and again["rebuilds"] == 1
    assert again["signal_date"] == CLOSE and again["run_info"]["stale_signal"] is None


def test_sector_limit_message_names_the_stocks_and_the_setting(acct, mkt):
    trades.update_account(mkt, "IN", {"slot_size": 100000, "sector_cap": 1})
    bd = trades.build_buy_day(mkt, "IN", MON)
    top = [c["symbol"] for c in bd["top"]]
    assert len(top) >= 2
    mkt.execute("UPDATE fundamentals SET sector = 'SIC 36' WHERE market = 'IN' AND symbol = ANY(%s)", (top[:2],))
    mkt.commit()
    bd = trades.build_buy_day(mkt, "IN", MON)
    top = [c["symbol"] for c in bd["top"] if c["sector"] == "SIC 36"]
    assert len(top) >= 2
    with pytest.raises(trades.Invalid, match=r"2 open stocks in SIC 36.*limit is 1 per sector.*per sector\"") as e:
        trades.choose_buys(mkt, "IN", bd["id"], top[:2])
    assert top[0] in str(e.value) and top[1] in str(e.value)
    trades.update_account(mkt, "IN", {"sector_cap": 2})
    assert trades.choose_buys(mkt, "IN", bd["id"], top[:2])["current_choice"]["symbols"] == top[:2]


def test_free_slots_limit_the_buys_and_choice_is_recorded_and_flagged(acct, mkt):
    trades.update_account(mkt, "IN", {"slot_size": 100000})  # every stock fits
    for s in ("IN020", "IN021", "IN022", "IN023", "IN024"):
        hold(mkt, s, qty=1, origin="system")
    bd = trades.build_buy_day(mkt, "IN", MON)
    assert bd["free_slots"] == 1 and bd["buys"] == 1 and len(bd["top"]) == 5
    top = [x["symbol"] for x in bd["top"]]
    with pytest.raises(trades.Invalid, match="allows 1"):
        trades.choose_buys(mkt, "IN", bd["id"], top[:2])
    with pytest.raises(trades.Invalid, match="Not in this day's top list"):
        trades.choose_buys(mkt, "IN", bd["id"], ["IN040"])
    ok = trades.choose_buys(mkt, "IN", bd["id"], [top[1]])
    assert ok["current_choice"]["symbols"] == [top[1]] and not ok["choice_after_open"]
    after = paper.opens_at("IN", MON) + dt.timedelta(minutes=20)
    ok = trades.choose_buys(mkt, "IN", bd["id"], [top[0]], now=after)
    assert (
        ok["choice_after_open"] and len(ok["chosen"]) == 2
    )  # appended, the first choice is still there
    assert ok["chosen"][0]["symbols"] == [top[1]] and ok["candidates"] == bd["candidates"]


# ----------------------------------------------------------------------------- fills
def test_fills_open_a_trade_with_levels_audit_and_cost_model_fees(acct, mkt):
    px = close_of(mkt, "IN005", D(2026, 10, 13))
    t = trades.record_fill(
        mkt, "IN", symbol="in005", side="buy", qty=7, price=px, filled_at=at(D(2026, 10, 14))
    )
    assert (
        t["symbol"] == "IN005"
        and t["origin"] == "mine"
        and t["status"] == "open"
        and t["qty_open"] == 7
    )
    assert t["opened_on"] == D(2026, 10, 14) and t["entry_avg"] == pytest.approx(px)
    assert (
        t["levels"]["stop"] < px < t["levels"]["t1"] and t["levels"]["signal_date"] == "2026-10-13"
    )
    assert t["exit_plan_version"] == 1
    f = t["fills"][0]
    expect = costs.fee(costs.load_config(), "groww_delivery", "buy", 7, px)
    assert f["fees"] == pytest.approx(expect["total"]) and f["fees_detail"]["estimated"] is True
    aud = mkt.execute(
        "SELECT field FROM trade_audit WHERE table_name = 'fills' AND row_id = %s", (f["id"],)
    ).fetchall()
    assert aud == [("*",)]
    # a partial fill on the same day joins the trade; a buy on a later day is refused (no pyramiding)
    t = trades.record_fill(
        mkt,
        "IN",
        symbol="IN005",
        side="buy",
        qty=3,
        price=px * 1.01,
        filled_at=at(D(2026, 10, 14), 11),
    )
    assert (
        t["qty_open"] == 10
        and len(t["fills"]) == 2
        and t["entry_avg"] == pytest.approx((7 * px + 3 * px * 1.01) / 10)
    )
    with pytest.raises(trades.Invalid, match="doesn't add to a position"):
        trades.record_fill(
            mkt, "IN", symbol="IN005", side="buy", qty=1, price=px, filled_at=at(D(2026, 10, 15))
        )
    with pytest.raises(trades.Invalid, match="whole"):
        trades.record_fill(mkt, "IN", symbol="IN006", side="buy", qty=1.5, price=100)
    with pytest.raises(trades.Invalid, match="No open"):
        trades.record_fill(mkt, "IN", symbol="IN006", side="sell", qty=1, price=100)
    with pytest.raises(trades.NotFound):
        trades.record_fill(mkt, "IN", symbol="NOPE", side="buy", qty=1, price=100)


def test_sells_close_the_trade_and_the_dp_charge_depends_on_the_day(acct, mkt):
    px = 200.0
    t = trades.record_fill(
        mkt, "IN", symbol="IN007", side="buy", qty=10, price=px, filled_at=at(D(2026, 10, 12))
    )
    s1 = trades.record_fill(
        mkt, "IN", symbol="IN007", side="sell", qty=4, price=220.0, filled_at=at(D(2026, 10, 14))
    )
    s2 = trades.record_fill(
        mkt,
        "IN",
        symbol="IN007",
        side="sell",
        qty=3,
        price=221.0,
        filled_at=at(D(2026, 10, 14), 14),
    )
    s3 = trades.record_fill(
        mkt, "IN", symbol="IN007", side="sell", qty=3, price=230.0, filled_at=at(D(2026, 10, 15))
    )
    f1, f2, f3 = (s["fills"][-1] for s in (s1, s2, s3))
    assert (
        "dp" in f1["fees_detail"] and "dp" not in f2["fees_detail"] and "dp" in f3["fees_detail"]
    )  # per stock per sell DAY
    assert s3["status"] == "closed" and s3["closed_on"] == D(2026, 10, 15) and s3["qty_open"] == 0
    buy_fee = t["fills"][0]["fees"]
    sells = 4 * 220.0 + 3 * 221.0 + 3 * 230.0
    sell_fees = f1["fees"] + f2["fees"] + f3["fees"]
    assert s3["realised_pnl"] == pytest.approx(sells - sell_fees - (10 * px + buy_fee))
    with pytest.raises(trades.Invalid, match="No open"):
        trades.record_fill(mkt, "IN", symbol="IN007", side="sell", qty=1, price=1)


def test_fill_corrections_are_audited_and_can_be_undone(acct, mkt):
    t = trades.record_fill(
        mkt, "IN", symbol="IN008", side="buy", qty=5, price=100.0, filled_at=at(D(2026, 10, 12))
    )
    fid = t["fills"][0]["id"]
    t = trades.edit_fill(mkt, "IN", fid, {"price": 101.5, "fees": 12.34}, reason="contract note")
    assert (
        t["entry_avg"] == pytest.approx(101.5)
        and t["fills"][0]["fees"] == 12.34
        and t["fills"][0]["fees_detail"]["estimated"] is False
    )
    rows = mkt.execute(
        "SELECT field, old, new, reason FROM trade_audit WHERE table_name = 'fills' AND row_id = %s AND field <> '*' ORDER BY id",
        (fid,),
    ).fetchall()
    assert [(r[0], float(r[2]), r[3]) for r in rows] == [
        ("price", 101.5, "contract note"),
        ("fees", 12.34, "contract note"),
    ]
    assert float(rows[0][1]) == 100.0
    # selling more than bought, or removing a buy that has sells, is refused
    trades.record_fill(
        mkt, "IN", symbol="IN008", side="sell", qty=2, price=105.0, filled_at=at(D(2026, 10, 14))
    )
    with pytest.raises(trades.Invalid, match="more would be sold"):
        trades.edit_fill(mkt, "IN", fid, {"qty": 1})
    with pytest.raises(trades.Invalid, match="more sold than bought"):
        trades.delete_fill(mkt, "IN", fid)
    # undo removes the last fill, with an audit row, and re-opens the quantity
    t = trades.undo_last_fill(mkt, "IN")
    assert t["qty_open"] == 5 and t["status"] == "open"
    last = mkt.execute(
        "SELECT field, new, reason FROM trade_audit WHERE table_name = 'fills' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert last == ("deleted_at", "deleted", "undo")
    # the audit table can't be rewritten
    with pytest.raises(psycopg.errors.RaiseException):
        mkt.execute("DELETE FROM trade_audit")
    mkt.rollback()


def test_a_seventh_stock_needs_confirmation(acct, mkt):
    for k in range(6):
        hold(mkt, f"IN02{k}", qty=1)
    assert trades.slots_status(mkt, trades.get_account(mkt, "IN")) == {
        "used": 6,
        "total": 6,
        "free": 0,
        "over": False,
    }
    with pytest.raises(trades.NoSlot, match="7/6"):
        hold(mkt, "IN026", qty=1)
    t = hold(mkt, "IN026", qty=1, confirm_over=True, thesis="my idea")
    assert t["origin"] == "mine" and t["thesis"] == "my idea"
    assert trades.slots_status(mkt, trades.get_account(mkt, "IN"))["over"]


# ----------------------------------------------------------------------------- cash and returns
def test_time_weighted_return_ignores_deposits(acct, mkt):
    # start 30,000 on 1 Oct; buy 10 shares on 12 Oct at the close; deposit 30,000 on 14 Oct
    px12 = close_of(mkt, "IN009", D(2026, 10, 12))
    trades.record_fill(
        mkt,
        "IN",
        symbol="IN009",
        side="buy",
        qty=10,
        price=px12,
        filled_at=at(D(2026, 10, 12)),
        fees=0,
    )
    trades.add_cash(mkt, "IN", "deposit", 30000, on=D(2026, 10, 14))
    cur = trades.account_curve(mkt, "IN", D(2026, 10, 16))
    days = {x["date"]: x for x in cur["days"]}
    assert days[D(2026, 10, 12)]["invested"] == 30000 and days[D(2026, 10, 14)]["invested"] == 60000
    closes = {d: close_of(mkt, "IN009", d) for d in days if d >= D(2026, 10, 12)}

    # independent calculation: cash 30,000 - 10 * px12, plus the shares at each close; the deposit is a flow
    def value(d, cash):
        return cash + (10 * closes[d] if d >= D(2026, 10, 12) else 0)

    level, prev_v = 1.0, None
    for d in sorted(days):
        cash = 30000 - 10 * px12 * (d >= D(2026, 10, 12)) + (30000 if d >= D(2026, 10, 14) else 0)
        flow = 30000 if d == D(2026, 10, 14) else 0
        v = value(d, cash)
        if prev_v:
            level *= v / (prev_v + flow)
        prev_v = v
    assert cur["twr"] == pytest.approx(level - 1, abs=1e-9)
    # the same trade without the deposit has the same time-weighted return
    only = trades.account_curve(mkt, "IN", D(2026, 10, 13))["days"][-1]["twr"]
    assert days[D(2026, 10, 13)]["twr"] == pytest.approx(only)
    s = trades.summary(mkt, "IN", D(2026, 10, 16))
    assert (
        s["value"] == pytest.approx(days[D(2026, 10, 16)]["value"])
        and s["slots"]["used"] == 1
        and s["twr"] == pytest.approx(level - 1)
    )


def test_guardrail_pauses_buying_but_not_selling(acct, mkt):
    t = trades.record_fill(
        mkt,
        "IN",
        symbol="IN010",
        side="buy",
        qty=10,
        price=100.0,
        filled_at=at(D(2026, 10, 12)),
        fees=0,
    )
    # 8,000 of the 30,000 comes out as a manual fee/adjustment: 27% under what was put in
    trades.add_cash(mkt, "IN", "adjustment", -8000, on=D(2026, 10, 13), note="loss")
    gr = trades.guardrail(mkt, trades.get_account(mkt, "IN"), D(2026, 10, 16))
    assert gr["paused"] is False  # withdrawals/adjustments are flows: the floor moves with them
    mkt.execute("UPDATE trade_accounts SET settings = settings || '{\"paused\": true}'")
    mkt.commit()
    with pytest.raises(trades.Paused):
        trades.record_fill(mkt, "IN", symbol="IN011", side="buy", qty=1, price=100.0)
    trades.record_fill(
        mkt, "IN", symbol="IN010", side="sell", qty=10, price=95.0, filled_at=at(D(2026, 10, 14))
    )  # exits go on
    assert t["symbol"] == "IN010"
    bd = trades.build_buy_day(mkt, "IN", MON)
    assert (
        bd["run_info"].get("paused") is None and bd["buys"] > 0
    )  # the manual switch blocks fills, not the list


def test_real_drawdown_pauses_buying(acct, mkt):
    # buy with a price far above the market so the position is worth 70% less than it cost
    px = close_of(mkt, "IN010", D(2026, 10, 12))
    qty = int(29000 // (px * 3.4))
    trades.record_fill(
        mkt,
        "IN",
        symbol="IN010",
        side="buy",
        qty=qty,
        price=px * 3.4,
        filled_at=at(D(2026, 10, 12)),
        fees=0,
    )
    gr = trades.guardrail(mkt, trades.get_account(mkt, "IN"), D(2026, 10, 16))
    assert gr["paused"] is True and "paused" in gr["reason"]
    with pytest.raises(trades.Paused):
        trades.record_fill(mkt, "IN", symbol="IN011", side="buy", qty=1, price=100.0)
    bd = trades.build_buy_day(mkt, "IN", MON)
    assert bd["buys"] == 0 and bd["run_info"]["paused"]
    trades.record_fill(
        mkt, "IN", symbol="IN010", side="sell", qty=qty, price=px, filled_at=at(D(2026, 10, 16))
    )  # exits are never blocked


# ----------------------------------------------------------------------------- advice
def force_levels(conn, trade_id, **kw):
    conn.execute(
        "UPDATE trades SET levels = levels || %s::jsonb WHERE id = %s", (json.dumps(kw), trade_id)
    )
    conn.commit()


def test_nightly_advice_is_stored_once_never_edited_and_stays_on_top(acct, mkt):
    t = hold(mkt, "IN005", qty=20, origin="system")
    close = close_of(mkt, "IN005")
    force_levels(mkt, t["id"], stop=close * 1.2)  # the close is under the stop
    res = trade_advice.run_advice(mkt, "IN")
    assert [c["rule"] for c in res["created"]] == ["stop"] and res["created"][0]["qty"] == 20
    adv = trade_advice.pending_advice(mkt, "IN")
    assert (
        len(adv) == 1
        and adv[0]["symbol"] == "IN005"
        and adv[0]["state"] == "new"
        and adv[0]["exit_plan_version"] == 1
    )
    assert adv[0]["headline"].startswith("Sell 100%") and adv[0]["levels"]["stop"] == pytest.approx(
        close * 1.2
    )
    assert trade_advice.run_advice(mkt, "IN")["created"] == []  # same evening again: nothing new
    with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
        mkt.execute("UPDATE exit_advice SET reason = 'x'")
    mkt.rollback()
    with pytest.raises(psycopg.errors.RaiseException):
        mkt.execute("DELETE FROM exit_advice")
    mkt.rollback()
    # ignoring needs a reason; the ignored advice is resolved and leaves the list
    with pytest.raises(trades.Invalid, match="why"):
        trade_advice.resolve_advice(mkt, "IN", adv[0]["id"], "ignored")
    with pytest.raises(trades.Invalid, match="Done"):
        trade_advice.resolve_advice(mkt, "IN", adv[0]["id"], "done")
    out = trade_advice.resolve_advice(
        mkt, "IN", adv[0]["id"], "ignored", reason="Waiting for results"
    )
    assert out["state"] == "ignored" and trade_advice.pending_advice(mkt, "IN") == []
    assert trade_advice.resolve_advice(mkt, "IN", adv[0]["id"], "undone")["state"] == "new"
    assert len(trade_advice.pending_advice(mkt, "IN")) == 1
    n = mkt.execute(
        "SELECT count(*) FROM exit_advice_actions WHERE advice_id = %s", (adv[0]["id"],)
    ).fetchone()[0]
    assert n == 2  # the history is kept


def test_a_sell_made_from_advice_marks_it_done_or_partly(acct, mkt):
    t = hold(mkt, "IN005", qty=20, origin="system")
    close = close_of(mkt, "IN005")
    force_levels(mkt, t["id"], stop=close * 1.2)
    trade_advice.run_advice(mkt, "IN")
    a = trade_advice.pending_advice(mkt, "IN")[0]
    trades.record_fill(
        mkt,
        "IN",
        symbol="IN005",
        side="sell",
        qty=8,
        price=close,
        filled_at=at(D(2026, 10, 19), 9, 30),
        advice_id=a["id"],
    )
    p = trade_advice.pending_advice(mkt, "IN")[0]
    assert p["state"] == "partly" and p["qty_done"] == 8 and p["qty_left"] == 12
    trades.record_fill(
        mkt,
        "IN",
        symbol="IN005",
        side="sell",
        qty=12,
        price=close,
        filled_at=at(D(2026, 10, 19), 9, 45),
        advice_id=a["id"],
    )
    assert trade_advice.pending_advice(mkt, "IN") == []
    assert trade_advice.advice_state(mkt, a["id"]) == "done"


def test_a_later_rule_supersedes_an_unresolved_advice(acct, mkt):
    t = hold(mkt, "IN005", qty=20, origin="system")
    first = {"rule": "t1", "action": "sell", "frac": 0.5, "qty": 10, "headline": "Sell 50%", "reason": "first target", "state": {},
             "version": 0, "soft": True}  # fmt: skip
    second = first | {
        "rule": "stop",
        "frac": 1.0,
        "qty": 20,
        "headline": "Sell 100%",
        "reason": "stop",
        "soft": False,
    }
    a1 = trade_advice._store_advice(mkt, "IN", first, trade_id=t["id"], d=D(2026, 10, 15))
    assert (
        trade_advice._store_advice(mkt, "IN", first, trade_id=t["id"], d=D(2026, 10, 16)) is None
    )  # same rule: it stays on top
    a2 = trade_advice._store_advice(mkt, "IN", second, trade_id=t["id"], d=D(2026, 10, 16))
    assert a2 and trade_advice.advice_state(mkt, a1) == "superseded"
    assert [p["rule"] for p in trade_advice.pending_advice(mkt, "IN")] == ["stop"]
    sup = mkt.execute(
        "SELECT superseded_by FROM exit_advice_actions WHERE advice_id = %s", (a1,)
    ).fetchone()
    assert sup == (a2,)
    # a repeat of the same rule after it was ignored is a fresh line
    trade_advice.resolve_advice(mkt, "IN", a2, "ignored", reason="Other")
    assert (
        trade_advice._store_advice(mkt, "IN", second, trade_id=t["id"], d=D(2026, 10, 19))
        is not None
    )


def test_results_soon_comes_from_the_event_dates(acct, mkt):
    hold(mkt, "IN005", qty=20, origin="system")
    mkt.execute(
        "INSERT INTO event_dates (market, symbol, event_date, kind, source) VALUES ('IN','IN005',%s,'results','test')",
        (D(2026, 10, 19),),
    )
    mkt.commit()
    res = trade_advice.run_advice(mkt, "IN")
    got = [c for c in res["created"] if c["symbol"] == "IN005"]
    assert (
        got
        and got[0]["rule"] == "results"
        and "2026-10-19" in got[0]["reason"]
        and got[0]["qty"] == 20
    )


def test_a_supported_stock_holds_through_results_with_a_warning(acct, mkt):
    hold(mkt, "IN005", qty=20, origin="system")
    mkt.execute(
        "INSERT INTO event_dates (market, symbol, event_date, kind, source) VALUES ('IN','IN005',%s,'results','test')",
        (D(2026, 10, 19),),
    )
    mkt.execute("DELETE FROM evaluations WHERE symbol = 'IN005'")
    put_eval(
        mkt,
        "IN005",
        "green",
        checks=[{"id": "H1", "status": "support", "evidence": "Strong results"}],
    )
    mkt.commit()
    res = trade_advice.run_advice(mkt, "IN")
    c = next(x for x in res["created"] if x["symbol"] == "IN005")
    assert c["rule"] == "results_supported" and c["action"] == "hold"
    assert trade_advice.pending_advice(mkt, "IN") == []  # a hold notice needs no answer


def test_red_verdict_sells_at_the_next_open(acct, mkt):
    hold(mkt, "IN005", qty=20, origin="system")
    mkt.execute("DELETE FROM evaluations WHERE symbol = 'IN005'")
    put_eval(
        mkt,
        "IN005",
        "red",
        checks=[{"id": "C1", "status": "red", "evidence": "Fell 25% in 3 sessions."}],
    )
    mkt.commit()
    res = trade_advice.run_advice(mkt, "IN")
    c = next(x for x in res["created"] if x["symbol"] == "IN005")
    assert c["rule"] == "red" and "news shock" in c["reason"] and "Fell 25%" in c["reason"]


# ----------------------------------------------------------------------------- existing holdings
def test_existing_holding_is_planned_from_the_day_it_was_added(acct, mkt):
    close = close_of(mkt, "IN011")
    h = trade_advice.add_holding(
        mkt,
        "IN",
        symbol="IN011",
        qty=100,
        avg_price=close / 3,
        buy_date=D(2024, 3, 1),
        added_on=D(2026, 10, 16),
    )
    assert (
        h["ref_close"] == pytest.approx(close) and h["levels"]["stop"] < close < h["levels"]["t1"]
    )
    assert h["levels"]["entry"] == pytest.approx(
        close
    )  # the plan starts at the close on the day added, not the average price
    res = trade_advice.run_advice(mkt, "IN")
    assert not [
        c for c in res["created"] if c["kind"] == "holding" and c["rule"] == "t1"
    ]  # +200% vs average is only context
    cards = trade_advice.position_cards(mkt, "IN")
    c = cards["holdings"][0]
    assert (
        c["symbol"] == "IN011"
        and c["pnl_pct"] == pytest.approx(2.0, abs=0.01)
        and c["ladder"] is None  # a holding has no v0 plan: thesis rules and its My Book bucket decide
    )
    assert (
        c["long_term_in_days"] is None or c["long_term_in_days"] < 0
    )  # already long-term (bought 2024)
    plan = {x["id"] for x in c["exit_plan"]}  # a holding is judged by the thesis rules (no price stop, no v0 targets)
    assert {"red", "incident", "quarters", "review", "profit"} <= plan and not plan & {"stop", "t1", "trail", "disaster"}
    not_counted = trades.summary(mkt, "IN", D(2026, 10, 16))
    assert not_counted["slots"]["used"] == 0 and not_counted["value"] == pytest.approx(30000)
    trade_advice.remove_holding(mkt, "IN", h["id"], "sold elsewhere")
    assert trade_advice.holdings(mkt, "IN") == []
    with pytest.raises(trades.Invalid):
        trade_advice.add_holding(mkt, "IN", symbol="IN011", qty=1.5, avg_price=10)


def test_buy_and_sell_on_a_holding_reaverage_reduce_and_close_it(acct, mkt):
    h = trade_advice.add_holding(mkt, "IN", symbol="IN011", qty=100, avg_price=50.0, added_on=D(2026, 10, 16))
    r = trade_advice.trade_holding(mkt, "IN", h["id"], "buy", 100, 70.0)
    cur = next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])
    assert r["left"] == 200 and cur["qty"] == 200 and cur["avg_price"] == pytest.approx(60.0)  # weighted average
    r = trade_advice.trade_holding(mkt, "IN", h["id"], "sell", 50, 80.0)
    cur = next(x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"])
    assert r["left"] == 150 and cur["qty"] == 150 and cur["avg_price"] == pytest.approx(60.0)  # a sale keeps the average
    with pytest.raises(trade_advice.Invalid):
        trade_advice.trade_holding(mkt, "IN", h["id"], "sell", 151, 80.0)
    with pytest.raises(trade_advice.Invalid):
        trade_advice.trade_holding(mkt, "IN", h["id"], "buy", 1.5, 80.0)  # Indian shares are whole
    assert trade_advice.trade_holding(mkt, "IN", h["id"], "sell", 150, 90.0)["left"] == 0
    assert not [x for x in trade_advice.holdings(mkt, "IN") if x["id"] == h["id"]]  # sold out: closed


def test_holdings_file_is_parsed_and_symbols_resolved(acct, mkt):
    csv = (
        b"Holdings statement for XYZ\n"
        b"Generated on 16-10-2026\n"
        b"Stock Name,ISIN,Quantity,Average buy price,Closing price\n"
        b"IN001,INE0001,10,150.5,200\n"
        b'IN002,INE0002,5,"1,020.00",1100\n'
        b"UNKNOWN CO LIMITED,INE0003,3,50,60\n"
        b"Total,,18,,\n"
    )
    out = trade_advice.parse_holdings_file(csv, "holdings.csv", mkt, "IN")
    assert out["ok"] and [r["symbol"] for r in out["rows"]] == ["IN001", "IN002", None]
    assert out["rows"][1]["avg_price"] == 1020.0 and out["unresolved"] == ["UNKNOWN CO LIMITED"]
    bad = trade_advice.parse_holdings_file(b"a,b\n1,2\n", "x.csv", mkt, "IN")
    assert bad["ok"] is False and "columns" in bad["reason"]
    with pytest.raises(trades.Invalid):
        trade_advice.parse_holdings_file(b"x", "x.pdf", mkt, "IN")


# ----------------------------------------------------------------------------- corporate actions
def test_a_split_after_buying_adjusts_quantity_price_and_levels(acct, mkt):
    sym, dates = next(
        (s, d) for (m, s), d in sorted(mkt.planted.items()) if m == "IN" and d and s != "IN000"
    )
    ex = dates[0]
    assert ex < D(2026, 10, 16)
    prior = trades.previous_session(mkt, "IN", trades.previous_session(mkt, "IN", ex))
    px = close_of(mkt, sym, prior)
    t = trades.record_fill(
        mkt,
        "IN",
        symbol=sym,
        side="buy",
        qty=10,
        price=px,
        filled_at=at(prior),
        origin="mine",
        confirm_over=True,
    )
    lv = t["levels"]
    notes = trade_advice.apply_corporate_actions(mkt, "IN", D(2026, 10, 16))
    assert any("applied" in n["text"] for n in notes)
    t2 = trades.trade_view(mkt, "IN", t["id"])
    assert t2["qty_open"] == pytest.approx(20) and t2["entry_avg"] == pytest.approx(px / 2)
    assert t2["levels"]["stop"] == pytest.approx(lv["stop"] / 2) and t2["levels"][
        "t1"
    ] == pytest.approx(lv["t1"] / 2)
    assert (
        t2["fills"][-1]["source"] == "import" and t2["fills"][-1]["fees_detail"]["corporate_action"]
    )
    assert trade_advice.apply_corporate_actions(mkt, "IN", D(2026, 10, 16)) == []  # once only
    # the engine reads split-adjusted bars, so the halving at the split is not read as a crash
    bars = trades.load_bars(mkt, "IN", sym, D(2026, 10, 16), n=300, adjust=True)
    assert bars["close"].pct_change().abs().max() < 0.3
    raw = trades.load_bars(mkt, "IN", sym, D(2026, 10, 16), n=300)
    assert raw["close"].pct_change().min() < -0.3


# ----------------------------------------------------------------------------- existing holdings: the add suggestion and the results row
def test_holding_on_a_research_list_gets_an_add_suggestion(acct, mkt):
    from jineeei.web import trades_service

    close = close_of(mkt, "IN011")
    trade_advice.add_holding(mkt, "IN", symbol="IN011", qty=100, avg_price=close * 3, buy_date=D(2024, 3, 1), added_on=D(2026, 10, 16))  # a big loss vs the average
    as_of = trade_advice.position_cards(mkt, "IN")["as_of"]
    mkt.execute("INSERT INTO recommended_pool (market, symbol, source, detail, added_on) VALUES ('IN', 'IN011', 'movers', 'rule', %s)", (as_of,))
    mkt.commit()
    cards = trade_advice.position_cards(mkt, "IN")
    trades_service.add_signals(mkt, "IN", cards["holdings"], cards["as_of"])
    sg = cards["holdings"][0]["suggest"]  # the loss against the average does not matter
    assert sg["kind"] in ("add", "late") and "Movers study" in sg["why"] and sg["stage"] in ("early", "base", "running", "late")


def test_results_that_are_already_out_are_not_called_due(acct, mkt):
    xcfg = trade_advice.exits.load_config()
    fri, sat, mon = D(2026, 10, 30), D(2026, 10, 31), D(2026, 11, 2)
    row = lambda today, nxt: next(
        x for x in trade_advice.exit_checklist(100.0, 100.0, 3, None, None, nxt, fri, "IN", xcfg, today) if x["id"] == "results")
    out = row(mon, sat.isoformat())  # results on the Saturday, read on the Monday (the NTPC case)
    assert out["status"] == "ok" and "came out" in out["evidence"]
    assert row(fri, sat.isoformat())["status"] == "ok"  # a weekend date is out before the next session
    assert row(fri, D(2026, 11, 3).isoformat())["status"] == "hit"  # a Tuesday, two sessions ahead: the rule would sell


def test_sector_split_covers_open_trades_and_existing_holdings():
    from jineeei.web import trades_service

    cards = {"trades": [{"symbol": "NTPC", "sector": "Utilities", "value": 100.0, "risk": 5.0}],
             "holdings": [{"symbol": "TATAPOWER", "sector": "Utilities", "value": 50.0}, {"symbol": "XYZ", "sector": None, "value": 25.0},
                          {"symbol": "ONGC", "sector": "Energy", "value": 75.0},
                          {"symbol": "NTPC", "sector": "Utilities", "value": 100.0}]}  # NTPC is a trade and also in All holdings
    out = trades_service._risk(cards, {"cash": 0.0, "value": 1000.0})
    by = {x["label"]: x["value"] for x in out["donut"]}
    assert by == {"Utilities": 150.0, "Energy": 75.0, "Sector unknown": 25.0} and out["open_risk"] == 5.0
    util = next(x for x in out["donut"] if x["label"] == "Utilities")["members"]  # the click-through list, biggest first
    assert [(x["symbol"], x["kind"]) for x in util] == [("NTPC", "holding"), ("TATAPOWER", "holding")] and util[0]["also_trade"]  # counted once


def test_position_cards_carry_the_52_week_low_and_high_for_the_range_bar(acct, mkt):
    trade_advice.add_holding(mkt, "IN", symbol="IN011", qty=10, avg_price=100.0, buy_date=D(2024, 3, 1), added_on=D(2026, 10, 16))
    c = trade_advice.position_cards(mkt, "IN")["holdings"][0]
    assert c["low_52w"] <= c["close"] <= c["high_52w"] and c["low_52w"] < c["high_52w"]
    bars = trade_advice.trades.load_bars(mkt, "IN", "IN011", c["close_date"], n=300, adjust=True).tail(252)
    assert c["low_52w"] == bars["low"].min() and c["high_52w"] == bars["high"].max()
