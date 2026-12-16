# ruff: noqa: F811
"""The owner's account (create, fake money in and out, pause, archive), the account view lists (Buys, Holdings, Sells), "Run now" and the simulated test
(Replay). Paper money only; the no-broker test in test_manager.py stays the guard for that."""

import datetime as dt
import json

import pytest
from test_manager_api import KEY, a_symbol, hdr, new_run, post_orders
from test_manager_api import H as HDR
from test_manager_api import buy as api_buy
from test_manager_book import (  # noqa: F401  (fixtures and helpers)
    CFG,
    SESSIONS,
    START,
    SYM,
    book,
    flat,
    order,
    rapi,
    set_bar,
    settle,
    state_of,
)
from test_trades import acct, fixed_clock, mkt, no_diversify  # noqa: F401  (fixtures)

from jineeei.manager import accounting as A
from jineeei.manager import accounts, baselines, brief, engine, panel, runner, state
from jineeei.manager import config as mcfg
from jineeei.research import paper

D = dt.date


# ----------------------------------------------------------------------------- create, edit, modes
def test_create_one_account_per_market_with_any_start_money_and_defaults(mkt):
    a = accounts.create(mkt, "IN", name="My India paper account", start_money=250000, model="sonnet", schedule="manual", guardrails={"max_position_pct": 5, "max_open": 4}, cfg=CFG, today=START)
    assert (a["name"], a["model"], a["schedule"], a["mode"], a["status"], a["start_capital"]) == ("My India paper account", "sonnet", "manual", "paper", "active", 250000.0)
    assert a["guardrails"] == {"max_position_pct": 5.0, "max_open": 4}
    assert A.account(mkt, "IN", START, "manager", CFG).cash == 250000.0
    with pytest.raises(accounts.AccountError) as e:
        accounts.create(mkt, "IN", name="Second", start_money=1000, cfg=CFG)
    assert e.value.code == "exists" and e.value.status == 409  # one per market
    us = accounts.create(mkt, "US", name="US", start_money=777.5, cfg=CFG, today=START)
    assert us["start_capital"] == 777.5 and us["model"] == "opus" and us["schedule"] == "daily" and us["guardrails"] == {}


def test_real_mode_is_locked_with_its_reason_and_the_database_refuses_it_too(mkt):
    with pytest.raises(accounts.AccountError) as e:
        accounts.create(mkt, "IN", name="Real", start_money=1000, mode="real", cfg=CFG)
    assert e.value.code == "mode_locked" and e.value.status == 403 and "needs broker API, static IP, loss limits, kill switch and per-order approval: not built" in e.value.message
    m = accounts.modes()
    assert m["value"] == "paper" and [(o["value"], o["enabled"]) for o in m["options"]] == [("paper", True), ("real", False)]
    assert m["options"][1]["locked_reason"] == accounts.REAL_LOCKED
    accounts.create(mkt, "IN", name="Paper", start_money=1000, cfg=CFG, today=START)
    with pytest.raises(Exception):  # noqa: B017  (psycopg CheckViolation)
        mkt.execute("UPDATE manager_accounts SET mode = 'real'")
    mkt.rollback()


@pytest.mark.parametrize(("name", "value"), [("max_position_pct", 25), ("max_position_pct", 0), ("max_open", 3.5), ("min_cash_pct", 2), ("max_open", "x"), ("no_average_down", False), ("surprise", 1)])
def test_guardrails_must_stay_inside_the_caps(mkt, name, value):
    with pytest.raises(accounts.AccountError):
        accounts.check_guardrails({name: value}, CFG)


def test_guardrails_can_be_stricter_or_up_to_the_cap_and_the_run_config_uses_them(mkt):
    got = accounts.check_guardrails({"max_position_pct": 20, "min_cash_pct": 30, "max_open": 3, "no_average_down": True}, CFG)
    assert got == {"max_position_pct": 20.0, "min_cash_pct": 30.0, "max_open": 3}
    row = accounts.create(mkt, "IN", name="A", start_money=1000, guardrails={"max_position_pct": 4}, model="sonnet", cfg=CFG, today=START)
    eff = mcfg.for_account(CFG, row)
    assert eff["guardrails"]["max_position_pct"] == 4.0 and eff["guardrails"]["max_open"] == CFG["guardrails"]["max_open"] and eff["run"]["model"] == "sonnet"
    assert CFG["guardrails"]["max_position_pct"] == 10.0 and CFG["run"]["model"] == "opus"  # the defaults are untouched
    assert runner.build_argv(eff, "P", "/run/x/mcp.json")[3:5] == ["--model", "sonnet"]


def test_edit_changes_only_what_is_sent_and_is_audited(mkt):
    accounts.create(mkt, "IN", name="A", start_money=1000, cfg=CFG, today=START)
    r = accounts.update(mkt, "IN", name="Renamed", schedule="manual", cfg=CFG)
    assert r["name"] == "Renamed" and r["schedule"] == "manual" and r["model"] == "opus" and r["start_capital"] == 1000.0
    assert [x[0] for x in mkt.execute("SELECT action FROM manager_audit ORDER BY id").fetchall()] == ["create", "update"]


# ----------------------------------------------------------------------------- fake money in and out
def test_deposit_and_withdraw_are_ledger_rows_and_only_free_cash_can_leave(book):
    sym = SYM
    order(book, sym=sym, money=30000.0)  # 30,000 of cash is held for a buy that has not filled
    d = accounts.deposit(book, "IN", 50000, CFG, day=START)
    assert d["account"]["cash"] == 150000.0 and d["account"]["deposits"] == 50000.0 and d["account"]["net_contributed"] == 150000.0
    assert book.execute("SELECT kind, amount, balance FROM manager_ledger WHERE kind = 'deposit'").fetchone() == ("deposit", 50000.0, 150000.0)
    with pytest.raises(accounts.AccountError) as e:
        accounts.withdraw(book, "IN", 130000, CFG, day=START)  # 150,000 cash less 30,000 reserved = 120,000 free
    assert e.value.code == "not_free" and e.value.status == 409
    w = accounts.withdraw(book, "IN", 120000, CFG, day=START)
    assert w["account"]["cash"] == 30000.0 and w["account"]["withdrawals"] == 120000.0
    assert book.execute("SELECT kind, amount FROM manager_ledger WHERE kind = 'withdrawal'").fetchone() == ("withdrawal", -120000.0)
    for bad in (0, -5, "x", 10**13):
        with pytest.raises(accounts.AccountError):
            accounts.deposit(book, "IN", bad, CFG)


def test_time_weighted_return_ignores_deposits_and_withdrawals():
    d = [D(2026, 10, i) for i in (5, 6, 7, 8)]
    eq = [{"date": d[0], "nav": 100000.0}, {"date": d[1], "nav": 110000.0}, {"date": d[2], "nav": 165000.0}, {"date": d[3], "nav": 82500.0}]
    fl = [(d[0], 100000.0), (d[2], 50000.0), (d[3], -83600.0)]  # +10%, a 50k deposit and +3.125%, then a big withdrawal and -50% on what was left
    lv = dict(A.twr_levels(eq, fl))
    assert lv[d[0]] == 100.0 and lv[d[1]] == 110.0
    assert lv[d[2]] == pytest.approx(110 * 165000 / 160000)  # the deposit is not profit: 3.125% that day, not 50%
    assert lv[d[3]] == pytest.approx(lv[d[2]] * 82500 / (165000 - 83600))
    assert A.twr_pct(eq[:2], fl[:1]) == 10.0
    assert A.twr_pct([], []) is None
    # the same days with no money moved give the same growth: a deposit changes the NAV, not the return
    assert dict(A.twr_levels([{"date": d[0], "nav": 100000.0}, {"date": d[1], "nav": 210000.0}], [(d[0], 100000.0), (d[1], 100000.0)]))[d[1]] == pytest.approx(105.0)


def test_a_deposit_is_not_performance_in_the_account_comparison(book):
    accounts.deposit(book, "IN", 100000, CFG, day=SESSIONS[1])
    settle(book, SESSIONS[3], kinds=("manager",))
    lv = baselines._series(book, "IN", "manager")
    assert [round(x, 6) for x in lv] == [100.0] * len(lv) and len(lv) >= 3  # all cash: no return, however much was put in
    a = A.account(book, "IN", SESSIONS[3], "manager", CFG)
    assert a.nav == 200000.0 and a.return_pct == 0.0 and a.profit == 0.0


def test_the_baselines_get_the_same_deposit_on_the_same_day_and_a_withdrawal_capped_at_their_free_cash(book):
    sh = A.ensure_account(book, "IN", "shadow", CFG)
    ct = A.ensure_account(book, "IN", "control", CFG)
    accounts.deposit(book, "IN", 40000, CFG, day=SESSIONS[1])
    for row in (sh, ct):
        assert book.execute("SELECT trade_date, kind, amount FROM manager_ledger WHERE account_id = %s AND kind = 'deposit'", (row["id"],)).fetchall() == [(SESSIONS[1], "deposit", 40000.0)]
    order(book, sym=SYM, money=10000.0)
    engine.add_exec_order(book, ct["id"], "IN", "control", SYM, "buy", money=135000.0, entry={"type": "open"}, ref_px=100.0, now=dt.datetime(2026, 10, 5, 2, 0, tzinfo=dt.UTC))
    book.commit()
    accounts.withdraw(book, "IN", 20000, CFG, day=SESSIONS[1])
    assert book.execute("SELECT amount FROM manager_ledger WHERE account_id = %s AND kind = 'withdrawal'", (sh["id"],)).fetchone()[0] == -20000.0
    assert book.execute("SELECT amount FROM manager_ledger WHERE account_id = %s AND kind = 'withdrawal'", (ct["id"],)).fetchone()[0] == -5000.0  # only 5,000 was free there


# ----------------------------------------------------------------------------- pause, resume, archive, schedule
def test_pause_resume_archive_and_what_each_blocks(book, monkeypatch):
    monkeypatch.setattr(mcfg, "token_key", lambda: KEY)
    monkeypatch.setattr(brief, "data_section", lambda *a, **k: {"blocked": None})
    assert runner.gate(book, "IN", CFG, "manual", "normal") is None
    accounts.set_status(book, "IN", "pause", CFG)
    assert accounts.runnable(book, "IN", "timer") == "no trades: the account is paused" and accounts.runnable(book, "IN", "manual") == "no trades: the account is paused"
    assert accounts.runnable(book, "IN", "review") == "no trades: the account is paused"  # (the gate does not apply it to a review)
    with pytest.raises(accounts.AccountError):
        accounts.request_run(book, "IN", "normal", CFG)  # a paused account is not run
    accounts.request_run(book, "IN", "replay", CFG)  # but the simulated test still can be
    accounts.set_status(book, "IN", "resume", CFG)
    assert accounts.runnable(book, "IN", "timer") is None
    order(book, sym=SYM, money=10000.0)
    with pytest.raises(accounts.AccountError) as e:
        accounts.set_status(book, "IN", "archive", CFG)
    assert e.value.code == "not_flat"  # an order is waiting
    book.execute("UPDATE manager_exec_orders SET state = 'cancelled'")
    book.commit()
    accounts.set_status(book, "IN", "archive", CFG)
    for fn in (lambda: accounts.deposit(book, "IN", 5, CFG), lambda: accounts.withdraw(book, "IN", 5, CFG), lambda: accounts.update(book, "IN", name="x", cfg=CFG),
               lambda: accounts.set_status(book, "IN", "resume", CFG)):
        with pytest.raises(accounts.AccountError) as e:
            fn()
        assert e.value.status == 409  # read-only after
    assert runner.gate(book, "IN", CFG, "manual", "normal") == "no trades: the account is archived"
    assert runner.gate(book, "IN", CFG, "manual", "replay") is None  # the simulated test does not touch the account


def test_a_manual_only_schedule_skips_the_timer_but_not_a_manual_run(book):
    accounts.update(book, "IN", schedule="manual", cfg=CFG)
    assert accounts.runnable(book, "IN", "timer") == "skip: the account's schedule is manual only"
    assert accounts.runnable(book, "IN", "manual") is None and accounts.runnable(book, "IN", "review") is None
    accounts.update(book, "IN", schedule="daily", cfg=CFG)
    assert accounts.runnable(book, "IN", "timer") is None


# ----------------------------------------------------------------------------- the three lists
def test_buys_holdings_and_sells_lists_from_planted_fills(book):
    oid_fill = order(book, sym=SYM, money=10000.0, plan={"target": 10, "stop": 5, "max_hold_days": 20}, reason="First reason line.\nSecond line.\nThird line.")
    book.execute("UPDATE manager_plans SET sources = %s::jsonb WHERE order_id = %s", (json.dumps(["https://example.com/a", "not a url"]), oid_fill))
    lim = order(book, sym="IN001", money=5000.0, entry={"type": "limit", "below_pct": 10, "valid_days": 1}, plan={"target": 10, "stop": 5})  # never reached: expires
    huge = order(book, sym="IN002", money=900000.0)  # more than the cash: reduced then... rejected at the fill when nothing is left
    book.execute("INSERT INTO manager_runs (market, trigger, status) VALUES ('IN', 'timer', 'done')")
    rid = book.execute("SELECT max(id) FROM manager_runs").fetchone()[0]
    book.execute("INSERT INTO manager_orders (run_id, market, seq, symbol, side, status, why, codes, order_json, money) VALUES (%s, 'IN', 1, 'IN003', 'buy', 'rejected', 'position_size: over the limit', ARRAY['position_size'], %s::jsonb, 20000)",
                 (rid, json.dumps({"reason": "Too big.", "sources": ["https://example.com/b"]})))
    book.commit()
    settle(book, SESSIONS[1])
    bl = panel.buys(book, "IN", book.row["id"], 50)
    by = {b["symbol"]: b for b in bl}
    f = by[SYM]
    assert f["status"] == "filled" and f["fill_px"] == 100.0 and f["units"] > 0 and f["fees"] > 0 and f["money"] == pytest.approx(f["units"] * 100.0) and f["fill_date"] == "2026-10-05"
    assert f["reason"].count("\n") == 1 and "Third" not in f["reason"] and f["sources"] == ["https://example.com/a"]
    assert by["IN001"]["status"] == "expired" and by["IN001"]["fill_px"] is None
    assert by["IN003"]["status"] == "rejected" and by["IN003"]["kind"] == "guard" and "position_size" in by["IN003"]["why"] and by["IN003"]["sources"] == ["https://example.com/b"]
    assert by["IN002"]["status"] in ("filled", "rejected") and {b["status"] for b in bl} >= {"filled", "expired", "rejected"}
    assert state_of(book, lim)[0] == "expired" and state_of(book, huge)[0] in ("filled", "rejected_at_fill")
    # holdings: the plan's levels and the distance to each
    set_bar(book, SYM, SESSIONS[1], 104.0, 106.0, 103.0, 105.0)
    a = A.account(book, "IN", SESSIONS[1], "manager", CFG)
    h = next(p for p in panel.positions(book, "IN", a, CFG) if p["symbol"] == SYM)
    assert h["plan"]["target_px"] == 110.0 and h["plan"]["stop_px"] == 95.0 and h["plan"]["max_hold_days"] == 20 and h["days_held"] == 1
    assert h["plan"]["to_target_pct"] == pytest.approx(100 * (110 / 105 - 1), abs=0.01) and h["plan"]["to_stop_pct"] == pytest.approx(100 * (95 / 105 - 1), abs=0.01)
    # sells: a stop exit is labelled and priced from the plan
    set_bar(book, SYM, SESSIONS[2], 100.0, 101.0, 94.0, 96.0)
    settle(book, SESSIONS[2])
    sells = panel.closed_trades(A.account(book, "IN", SESSIONS[2], "manager", CFG), 20)
    s = next(x for x in sells if x["symbol"] == SYM)
    assert s["exit"] == "stop" and s["exit_reason"] == "stop" and s["pnl"] < 0 and s["hold_days"] == 2 and s["simulated"] is False


# ----------------------------------------------------------------------------- Run now
def test_run_now_queues_one_request_and_the_runner_claims_it_in_its_mode(rapi, tmp_path, monkeypatch):
    monkeypatch.setattr(brief, "data_section", lambda *a, **k: {"blocked": None})
    out = accounts.request_run(rapi.conn, "IN", "replay", CFG)
    assert out["mode"] == "replay" and "Simulated test" in out["note"]
    with pytest.raises(accounts.AccountError) as e:
        accounts.request_run(rapi.conn, "IN", "normal", CFG)
    assert e.value.code == "busy" and e.value.status == 409
    assert accounts.pending_requests(rapi.conn, "IN") == [{"id": out["request_id"], "market": "IN", "mode": "replay"}]
    prep = runner.prepare(rapi.conn, "IN", tmp_path / "r", trigger="manual")
    assert prep["blocked"] is None
    run = state.get_run(rapi.conn, prep["run_id"])
    assert run["trigger"] == "manual" and run["simulated"] is True and run["run_mode"] == "replay"
    assert "SIMULATED TEST" in (tmp_path / "r" / "prompt.md").read_text()
    assert rapi.conn.execute("SELECT status, run_id FROM manager_run_requests").fetchone() == ("done", prep["run_id"])
    assert accounts.pending_requests(rapi.conn) == []
    # nothing waiting: a manual run starts nothing
    assert runner.prepare(rapi.conn, "IN", tmp_path / "r2", trigger="manual")["blocked"] == "skip: no run request is waiting"


def test_run_now_is_refused_while_the_manager_is_stopped(rapi):
    state.set_stopped(rapi.conn, True, "test")
    with pytest.raises(accounts.AccountError) as e:
        accounts.request_run(rapi.conn, "IN", "normal", CFG)
    assert e.value.status == 423


def test_a_normal_manual_run_queues_orders_for_the_next_open_not_a_fill(rapi, tmp_path, monkeypatch):
    monkeypatch.setattr(brief, "data_section", lambda *a, **k: {"blocked": None})
    accounts.request_run(rapi.conn, "IN", "normal", CFG)
    prep = runner.prepare(rapi.conn, "IN", tmp_path / "n", trigger="manual")
    run = state.get_run(rapi.conn, prep["run_id"])
    assert run["trigger"] == "manual" and run["simulated"] is False and run["run_mode"] == "normal"
    assert "SIMULATED" not in (tmp_path / "n" / "prompt.md").read_text()
    from jineeei.manager import tokens

    tok, t = tokens.issue(KEY, run["id"], "IN", 5400)
    state.set_token(rapi.conn, run["id"], t.nonce, t.expires)
    sym = a_symbol(rapi.conn)
    r = post_orders(rapi, tok, [api_buy(sym)])
    assert r.status_code == 200 and "simulated" not in r.json() and r.json()["accepted"][0]["queued"] is True
    assert rapi.conn.execute("SELECT state, simulated FROM manager_exec_orders").fetchone() == ("accepted", False)  # it waits for the session
    assert rapi.conn.execute("SELECT count(*) FROM manager_fills").fetchone()[0] == 0
    assert A.account_row(rapi.conn, "IN", A.TEST) is None


# ----------------------------------------------------------------------------- the simulated test (Replay)
def replay_run(api):
    rid = state.create_run(api.conn, "IN", "manual", "opus", mode="replay")
    from jineeei.manager import tokens

    tok, t = tokens.issue(KEY, rid, "IN", 5400)
    state.set_token(api.conn, rid, t.nonce, t.expires)
    return rid, tok


def test_replay_fills_at_the_last_stored_close_at_once_tagged_simulated_and_the_real_account_is_untouched(rapi):
    sym = a_symbol(rapi.conn)
    last = paper.last_session(rapi.conn, "IN")
    set_bar(rapi.conn, sym, last, 120.0, 130.0, 118.0, 123.45)
    rapi.conn.commit()
    real_before = A.account(rapi.conn, "IN", None, "manager", CFG).summary()
    rid, tok = replay_run(rapi)
    r = post_orders(rapi, tok, [api_buy(sym, money=5000.0)])
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["simulated"] is True and out["accepted"][0]["simulated_fill"]["price"] == 123.45 and "SIMULATED TEST" in out["note"]
    f = rapi.conn.execute("SELECT trade_date, price, units, simulated FROM manager_fills").fetchone()
    assert f[0] == last and f[1] == 123.45 and f[2] == float(int(f[2])) and f[2] > 0 and f[3] is True
    assert rapi.conn.execute("SELECT state, simulated FROM manager_exec_orders").fetchone() == ("filled", True)
    assert rapi.conn.execute("SELECT state, simulated FROM manager_plans").fetchone() == ("open", True)
    assert rapi.conn.execute("SELECT bool_and(simulated), count(*) FROM manager_ledger WHERE account_id = (SELECT id FROM manager_accounts WHERE kind = 'test')").fetchone()[1] >= 3  # credit, buy, fee
    assert rapi.conn.execute("SELECT simulated FROM manager_orders").fetchone()[0] is True and state.get_run(rapi.conn, rid)["simulated"] is True
    # the real account has no fill, no order, no ledger row of it; its figures did not move
    assert rapi.conn.execute("SELECT count(*) FROM manager_fills f JOIN manager_accounts a ON a.id = f.account_id WHERE a.kind = 'manager'").fetchone()[0] == 0
    assert rapi.conn.execute("SELECT count(*) FROM manager_ledger l JOIN manager_accounts a ON a.id = l.account_id WHERE a.kind = 'manager' AND l.simulated").fetchone()[0] == 0
    assert A.account(rapi.conn, "IN", None, "manager", CFG).summary() == real_before
    t = A.account(rapi.conn, "IN", None, A.TEST, CFG)
    assert len(t.holdings) == 1 and t.holdings[sym].last_px == 123.45 and t.cash < t.start_capital


def test_replay_is_excluded_from_baselines_the_nightly_settle_and_the_panel_performance(rapi):
    sym = a_symbol(rapi.conn)
    rid, tok = replay_run(rapi)
    assert post_orders(rapi, tok, [api_buy(sym)]).status_code == 200
    rapi.conn.execute("UPDATE manager_runs SET status = 'done' WHERE id = %s", (rid,))
    rapi.conn.commit()
    assert baselines.on_run_finished(rapi.conn, rid, CFG) == {}  # no shadow buys, no control copies
    assert rapi.conn.execute("SELECT count(*) FROM manager_accounts WHERE kind IN ('shadow', 'control')").fetchone()[0] == 0
    res = engine.settle(rapi.conn, "IN", upto=SESSIONS[-1], cfg=CFG, notify=False)
    assert set(res["accounts"]) == {"manager", A.TEST}  # the nightly settle marks the simulated holdings to market and applies their plan exits ...
    assert A.TEST not in A.KINDS and A.TEST in A.SETTLED  # ... but the test account is never a baseline kind (no shadow, no control, no verdict)
    assert rapi.conn.execute("SELECT count(*) FROM manager_accounts WHERE kind IN ('shadow', 'control')").fetchone()[0] == 0
    p = panel.build(rapi.conn, "IN", CFG)
    assert p["test"]["exists"] and p["test"]["badge"] == "simulated" and len(p["test"]["holdings"]) == 1 and p["test"]["buys"][0]["simulated"] is True
    assert p["positions"] == [] and p["buys"] == [] or all(not b["simulated"] for b in p["buys"])  # the real lists carry none of it
    assert [r["simulated"] for r in p["runs"] if r["id"] == rid] == [True]
    assert state.new_buys_this_week(rapi.conn, "IN") == 0 and state.new_buys_this_week(rapi.conn, "IN", simulated=True) == 1  # the weekly limit counts the real world only
    assert [o["id"] for o in state.recent_orders(rapi.conn, "IN")] == [] and len(state.recent_orders(rapi.conn, "IN", simulated=True)) == 1


def test_clear_simulated_test_deletes_only_simulated_rows_and_is_audited(rapi, tmp_path):
    sym = a_symbol(rapi.conn)
    real_run = new_run(rapi.conn, trigger="timer")[0]
    rid, tok = replay_run(rapi)
    assert post_orders(rapi, tok, [api_buy(sym)]).status_code == 200
    rapi.conn.execute("UPDATE manager_runs SET status = 'done' WHERE id = %s", (rid,))
    rapi.conn.commit()
    real = {t: rapi.conn.execute(f"SELECT count(*) FROM {t} WHERE NOT simulated").fetchone()[0] for t in ("manager_ledger", "manager_runs", "manager_accounts", "manager_exec_orders")}
    assert real["manager_ledger"] == 1 and real["manager_accounts"] == 1
    out = accounts.clear_simulated(rapi.conn, "IN")
    c = out["cleared"]
    assert c["manager_fills"] == 1 and c["manager_exec_orders"] == 1 and c["manager_plans"] == 1 and c["manager_ledger"] >= 3 and c["manager_orders"] == 1 and c["manager_runs"] == 1
    for t in ("manager_ledger", "manager_fills", "manager_exec_orders", "manager_plans", "manager_orders"):
        assert rapi.conn.execute(f"SELECT count(*) FROM {t} WHERE simulated").fetchone()[0] == 0
    assert rapi.conn.execute("SELECT count(*) FROM manager_runs WHERE simulated").fetchone()[0] == 0 and A.account_row(rapi.conn, "IN", A.TEST) is None
    assert {t: rapi.conn.execute(f"SELECT count(*) FROM {t} WHERE NOT simulated").fetchone()[0] for t in real} == real  # every real row is still there
    assert rapi.conn.execute("SELECT id FROM manager_runs WHERE id = %s", (real_run,)).fetchone()
    a = rapi.conn.execute("SELECT action, detail FROM manager_audit WHERE action = 'clear_simulated'").fetchone()
    assert a and a[1]["deleted"]["manager_fills"] == 1
    assert accounts.clear_simulated(rapi.conn, "IN")["cleared"]["manager_runs"] == 0  # again: nothing left to delete
    assert A.account(rapi.conn, "IN", None, "manager", CFG).cash == 100000.0


def test_replay_fill_is_only_for_the_test_account_and_a_stock_without_a_close_is_rejected(rapi):
    with pytest.raises(ValueError):
        engine.replay_fill(rapi.conn, "IN", "manager", CFG)
    cfg = mcfg.for_account(CFG, None, A.TEST)
    A.ensure_test_account(rapi.conn, "IN", cfg)
    row = A.account_row(rapi.conn, "IN", A.TEST)
    eid = engine.add_exec_order(rapi.conn, row["id"], "IN", "manager", "NOSUCH", "buy", money=1000.0, entry={"type": "open"}, ref_px=10.0)
    rapi.conn.commit()
    assert engine.replay_fill(rapi.conn, "IN", A.TEST, cfg) == []
    assert state_of(rapi.conn, eid) == ("rejected_at_fill", "no stored close on the last session")


# ----------------------------------------------------------------------------- the routes
def test_account_routes_create_deposit_withdraw_pause_run_and_the_locked_mode(mkt, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web.server import create_app

    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("MANAGER_TOKEN_KEY", KEY)
    c = TestClient(create_app())
    r = c.post("/api/manager-book/IN/account", json={"name": "Real", "start_money": 5000, "mode": "real"}, headers=HDR)
    assert r.status_code == 403 and "not built" in r.text
    r = c.post("/api/manager-book/IN/account", json={"name": "Main", "start_money": 50000, "model": "sonnet", "schedule": "manual", "guardrails": {"max_open": 5}}, headers=HDR)
    assert r.status_code == 200 and r.json()["account"]["model"] == "sonnet" and r.json()["account"]["guardrails"] == {"max_open": 5}
    assert c.post("/api/manager-book/IN/account", json={"name": "Again", "start_money": 5}, headers=HDR).status_code == 409
    assert c.post("/api/manager-book/IN/account/deposit", json={"amount": 1000}, headers=HDR).json()["account"]["cash"] == 51000.0
    assert c.post("/api/manager-book/IN/account/withdraw", json={"amount": 99999}, headers=HDR).status_code == 409
    assert c.post("/api/manager-book/IN/account/pause", headers=HDR).json()["account"]["status"] == "paused"
    assert c.post("/api/manager-book/IN/run", json={"mode": "normal"}, headers=HDR).status_code == 409  # paused
    assert c.post("/api/manager-book/IN/run", json={"mode": "replay"}, headers=HDR).status_code == 200
    assert c.post("/api/manager-book/IN/run", json={"mode": "replay"}, headers=HDR).status_code == 409  # one queued already
    assert c.post("/api/manager-book/IN/account/deposit", json={"amount": 1000}).status_code in (400, 403)  # the browser guard: no action header
    assert c.post("/api/manager-book/IN/account/clear-simulated", headers=HDR).json()["cleared"]["manager_runs"] == 0
    p = c.get("/api/manager-book/IN").json()
    ctl = p["account_ctl"]
    assert ctl["exists"] and ctl["status"] == "paused" and ctl["mode"] == "paper" and ctl["modes"]["options"][1]["enabled"] is False and ctl["requests"][0]["mode"] == "replay"
    assert [a["action"] for a in ctl["audit"]][:3] == ["clear_simulated", "run_now", "pause"]
    # a run token never reaches the account routes
    _rid, tok = new_run(mkt)
    assert c.post("/api/manager-book/IN/account/deposit", json={"amount": 1}, headers=hdr(tok)).status_code == 403
