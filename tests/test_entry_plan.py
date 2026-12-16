# ruff: noqa: F811
"""Focus plan step 3: entry follow-ups, active only when config/entry.toml is approved with a limit variant. A paper list can
use the plan (the limit is stored on each pick when the list is saved, with its last valid day); the tracker fills it at the
limit or at the open when the stock gaps below it, and a limit that is never touched is counted, not a trade; Trades shows the
limit and its expiry, says "limit not filled: cancel" after the window, and the shadows are bought the same way."""

import datetime as dt

import pytest
from test_trades import (  # noqa: F401  (fixtures)
    SYMS,
    UTC,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
    put_eval,
    put_run,
)

from jineeei.research import entry_plan, paper, stage, trade_messages, trade_record, trades

D = dt.date
SIG, BUY = D(2026, 10, 9), D(2026, 10, 12)  # signal Fri 9 Oct, entry session Mon 12 Oct; bars run to Fri 16 Oct
BEFORE_OPEN = dt.datetime(2026, 10, 11, 8, 0, tzinfo=UTC)
APPROVED = 'approved = true\nversion = "t"\n[IN]\nvariant = "E1_3"\n[IN.hint]\nlimit_below = 0.03\nrunning = "wait"\n'


@pytest.fixture
def plan_on(tmp_path, monkeypatch):
    (tmp_path / "recommended.toml").write_text((stage.CONFIG_DIR / "recommended.toml").read_text())
    (tmp_path / "entry.toml").write_text(APPROVED)
    monkeypatch.setattr(stage, "CONFIG_DIR", tmp_path)
    return tmp_path


def setup_signal(conn):
    at_ = dt.datetime(2026, 10, 9, 14, 0, tzinfo=UTC)
    put_run(conn, as_of=SIG, at=at_)
    for s in SYMS:
        put_eval(conn, s, as_of=SIG, at=at_)
    conn.commit()


def close_on(conn, sym, d):
    return float(conn.execute(
        "SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.symbol = %s AND o.trade_date = %s AND i.market = 'IN'",
        (sym, d)).fetchone()[0])  # fmt: skip


def set_bar(conn, sym, d, *, o, lo, c):
    """One session's bar: open o, low lo, close c (high above all), adj_close equal to close (no split)."""
    conn.execute(
        "UPDATE ohlcv_daily SET open = %s, low = %s, close = %s, adj_close = %s, high = %s WHERE trade_date = %s "
        "AND instrument_id IN (SELECT id FROM instruments WHERE symbol = %s AND market = 'IN')",
        (o, lo, c, c, max(o, c) * 1.01, d, sym))  # fmt: skip


def flatten(conn, sym, start, end, px):
    """Every bar from start to end at one price (so nothing touches a stop or target)."""
    days = [r[0] for r in conn.execute(
        "SELECT o.trade_date FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.symbol = %s AND i.market = 'IN' "
        "AND o.trade_date BETWEEN %s AND %s ORDER BY 1", (sym, start, end))]  # fmt: skip
    for d in days:
        set_bar(conn, sym, d, o=px, lo=px * 0.995, c=px)
    return days


def save(conn, picks_syms, entry="plan", key="t-plan"):
    got = paper.latest_picks(conn, "IN", SIG, chosen={"recommended": picks_syms})
    return paper.save_list(conn, "IN", SIG, key, "test", "test", dict(paper.PARAMS), got["picks"], got["eligible"],
                           now=BEFORE_OPEN, entry=entry)  # fmt: skip


def rows(conn, key="t-plan", kind="algo"):
    return {r[0]: r for r in conn.execute(
        "SELECT symbol, status, entry_limit, entry_expires, entry_date, entry_price FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = %s",
        (key, kind))}  # fmt: skip


# ----------------------------------------------------------------------------- switched off until approved
def test_without_an_approved_plan_every_entry_is_the_open(acct, mkt):
    setup_signal(mkt)
    assert entry_plan.plan("IN") is None
    save(mkt, SYMS[:2], entry="plan")
    assert mkt.execute("SELECT entry FROM paper_batches WHERE list_key = 't-plan'").fetchone()[0] == "E0"
    assert all(r[2] is None and r[3] is None for r in rows(mkt).values())
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    assert all(c["entry"] is None for c in day["candidates"])
    assert trades.limit_orders(mkt, "IN", BEFORE_OPEN) == []


def test_a_limit_variant_only_is_the_plan(tmp_path, monkeypatch):
    (tmp_path / "recommended.toml").write_text((stage.CONFIG_DIR / "recommended.toml").read_text())
    monkeypatch.setattr(stage, "CONFIG_DIR", tmp_path)
    (tmp_path / "entry.toml").write_text(APPROVED.replace("approved = true", "approved = false"))
    assert entry_plan.plan("IN") is None  # the owner has not approved it
    (tmp_path / "entry.toml").write_text(APPROVED.replace("E1_3", "E3"))
    assert entry_plan.plan("IN") is None  # a delay is advice only: no setting maps onto it
    (tmp_path / "entry.toml").write_text(APPROVED)
    p = entry_plan.plan("IN")
    assert p["variant"] == "E1_3" and p["limit_below"] == 0.03 and p["valid_sessions"] == 5
    assert entry_plan.plan("US") is None  # per market


# ----------------------------------------------------------------------------- the paper list
def test_the_limit_is_stored_when_the_list_is_saved_and_never_moves(acct, mkt, plan_on):
    setup_signal(mkt)
    save(mkt, SYMS[:3])
    assert mkt.execute("SELECT entry FROM paper_batches WHERE list_key = 't-plan'").fetchone()[0] == "plan"
    got = rows(mkt)
    assert set(got) == set(SYMS[:3])
    for sym, r in got.items():
        want = stage._price(close_on(mkt, sym, SIG) * 0.97, "IN")
        assert float(r[2]) == pytest.approx(want) and r[3] == D(2026, 10, 16)  # the 5th session from Mon 12 Oct
    ctl = rows(mkt, kind="control")
    assert ctl and all(r[2] is not None for r in ctl.values())  # the control is bought the same way
    set_bar(mkt, SYMS[0], D(2026, 10, 12), o=50, lo=40, c=45)  # later prices change nothing already stored
    mkt.commit()
    assert float(rows(mkt)[SYMS[0]][2]) == pytest.approx(stage._price(close_on(mkt, SYMS[0], SIG) * 0.97, "IN"))


def test_the_tracker_fills_at_the_limit_at_the_open_on_a_gap_or_not_at_all(acct, mkt, plan_on):
    setup_signal(mkt)
    a, b, c = SYMS[:3]
    for s in (a, b, c):
        flatten(mkt, s, D(2026, 10, 12), D(2026, 10, 16), close_on(mkt, s, SIG))
    px = {s: close_on(mkt, s, SIG) for s in (a, b, c)}
    lim = {s: stage._price(px[s] * 0.97, "IN") for s in (a, b, c)}
    # a: touches the limit in the middle of Wed 14 Oct (opens above it)
    set_bar(mkt, a, D(2026, 10, 14), o=px[a], lo=lim[a] - 0.5, c=px[a])
    # b: gaps below the limit at the Tue 13 Oct open: filled at that open, not at the limit
    gap = round(lim[b] * 0.98, 2)
    set_bar(mkt, b, D(2026, 10, 13), o=gap, lo=gap * 0.99, c=gap)
    # c: drifts but never gets down to the limit within the window
    mkt.commit()
    save(mkt, [a, b, c])
    paper.track(mkt, "IN")
    got = rows(mkt)
    assert got[a][4] == D(2026, 10, 14) and float(got[a][5]) == pytest.approx(lim[a])
    assert got[b][4] == D(2026, 10, 13) and float(got[b][5]) == pytest.approx(gap)
    assert got[c][1] == "no_fill" and got[c][4] is None  # the window closed on Fri 16 Oct: not a trade
    assert got[a][1] in ("open", "closed") and got[b][1] in ("open", "closed")


def test_a_limit_that_is_still_valid_is_waiting_not_missed(acct, mkt, plan_on):
    setup_signal(mkt)
    sig2 = D(2026, 10, 14)  # entry Thu 15 Oct, five sessions (Tue 20 Oct is a market holiday) to Thu 22 Oct: after the last stored session
    at_ = dt.datetime(2026, 10, 14, 14, 0, tzinfo=UTC)
    put_run(mkt, as_of=sig2, at=at_)
    for s in SYMS:
        put_eval(mkt, s, as_of=sig2, at=at_)
    mkt.commit()
    flatten(mkt, SYMS[0], D(2026, 10, 15), D(2026, 10, 16), close_on(mkt, SYMS[0], sig2))
    mkt.commit()
    got = paper.latest_picks(mkt, "IN", sig2, chosen={"recommended": SYMS[:1]})
    paper.save_list(mkt, "IN", sig2, "t-wait", "t", "test", dict(paper.PARAMS), got["picks"], got["eligible"],
                    now=dt.datetime(2026, 10, 14, 20, 0, tzinfo=UTC), entry="plan")  # fmt: skip
    paper.track(mkt, "IN")
    r = rows(mkt, "t-wait")[SYMS[0]]
    assert r[1] == "pending" and r[3] == D(2026, 10, 22) and r[4] is None


def test_the_record_splits_by_entry_and_counts_what_never_filled(acct, mkt, plan_on):
    setup_signal(mkt)
    for s in SYMS[:2]:
        flatten(mkt, s, D(2026, 10, 12), D(2026, 10, 16), close_on(mkt, s, SIG))
    mkt.commit()
    save(mkt, SYMS[:2])
    save(mkt, SYMS[2:4], entry="E0", key="t-open")
    paper.track(mkt, "IN")
    rec = paper.record(mkt, "IN")
    assert set(rec["by_entry"]) == {"E0", "plan"}
    assert rec["by_entry"]["plan"]["algo"]["no_fill"] == 2  # flat bars never reach 3% below
    assert rec["by_entry"]["E0"]["algo"]["no_fill"] == 0


# ----------------------------------------------------------------------------- Trades
def test_the_buy_day_suggests_the_limit_and_its_expiry_and_says_cancel_after(acct, mkt, plan_on):
    setup_signal(mkt)
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    top = day["top"][0]
    assert top["entry"]["limit"] == pytest.approx(stage._price(close_on(mkt, top["symbol"], SIG) * 0.97, "IN"))
    assert top["entry"]["expires"] == "2026-10-16" and top["entry"]["variant"] == "E1_3" and top["entry"]["valid_sessions"] == 5
    assert trades.limit_orders(mkt, "IN", BEFORE_OPEN) == []  # nothing chosen yet
    trades.choose_buys(mkt, "IN", day["id"], [top["symbol"]], now=BEFORE_OPEN)
    tue = dt.datetime(2026, 10, 13, 8, 0, tzinfo=UTC)
    over = trades.limit_orders(mkt, "IN", dt.datetime(2026, 10, 17, 6, 0, tzinfo=UTC))  # the data ends on the last valid day
    assert [o["state"] for o in over] == ["cancel"] and "not filled" in over[0]["text"] and "cancel the order" in over[0]["text"]
    del tue
    # once the buy is recorded there is nothing to cancel
    trades.record_fill(mkt, "IN", symbol=top["symbol"], side="buy", qty=10, price=top["entry"]["limit"],
                       filled_at=dt.datetime(2026, 10, 14, 5, 0, tzinfo=UTC), origin="system", buy_day_id=day["id"])  # fmt: skip
    assert trades.limit_orders(mkt, "IN", dt.datetime(2026, 10, 17, 6, 0, tzinfo=UTC)) == []


def test_telegram_gives_the_limit_and_the_cancel_notice(acct, mkt, plan_on):
    setup_signal(mkt)
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    text = trade_messages.buy_day_text(mkt, "IN", day)
    top = day["top"][0]
    assert f"at limit {top['entry']['limit']:,.2f} · valid till" in text and "not filled by then: cancel" in text
    trades.choose_buys(mkt, "IN", day["id"], [top["symbol"]], now=BEFORE_OPEN)
    night = trade_messages.nightly_text(mkt, "IN", {})
    assert "Limit orders to cancel:" in night and top["symbol"] in night


# ----------------------------------------------------------------------------- shadows
def test_the_shadows_are_bought_like_the_buy_day_and_unfilled_ones_are_not_trades(acct, mkt, plan_on):
    setup_signal(mkt)
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    day = trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)
    syms = [c["symbol"] for c in day["research_top"]]
    a, rest = syms[0], syms[1:]
    for s in syms:
        flatten(mkt, s, D(2026, 10, 12), D(2026, 10, 16), close_on(mkt, s, SIG))
    lim_a = stage._price(close_on(mkt, a, SIG) * 0.97, "IN")
    set_bar(mkt, a, D(2026, 10, 13), o=close_on(mkt, a, SIG), lo=lim_a - 0.5, c=close_on(mkt, a, SIG))
    mkt.commit()
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    k = trade_record.shadow_key(BUY, trade_record.MAIN)
    assert mkt.execute("SELECT entry FROM paper_batches WHERE list_key = %s", (k,)).fetchone()[0] == "plan"
    trade_record._MEMO.clear()
    main = [x for x in trade_record._runs(mkt, "IN")["shadow"] if x["kind"] == trade_record.MAIN]
    assert [x["symbol"] for x in main] == [a]  # the others never touched their limit: no trade
    res = main[0]["res"]
    assert res["entry"] == pytest.approx(lim_a)  # bought at the limit, on Tue 13 Oct
    assert res["dates"][res["entry_i"]].date() == D(2026, 10, 13)
    paper.track(mkt, "IN")
    trade_record._MEMO.clear()
    n = trade_record.record(mkt, "IN")["entry"]
    assert n["plan"] and n["limit_picks"] == len(syms) and n["filled"] == 1 and n["not_filled"] == len(rest)
    assert n["fill_rate"] == pytest.approx(1 / len(syms))
