# ruff: noqa: F811
"""Trades shadows and record: shadow lists frozen before the open (no hindsight), 'skipped' read from the recorded
choice, replays with the v0 exit engine and the account's costs, comparison rows, warnings under 30 trades, follow
rate, curves. Synthetic data, fixed clock."""

import datetime as dt

import pytest
from test_trades import (  # noqa: F401  (fixtures)
    SYMS,
    UTC,
    acct,
    at,
    close_of,
    fixed_clock,
    mkt,
    no_diversify,
    put_eval,
    put_run,
)

from jineeei.research import trade_advice, trade_record, trades

D = dt.date
SIG, BUY = (
    D(2026, 10, 9),
    D(2026, 10, 12),
)  # a buy day in the past: signal Fri 9 Oct, bought at the Mon 12 Oct open
BEFORE_OPEN = dt.datetime(2026, 10, 11, 8, 0, tzinfo=UTC)
AFTER_OPEN = dt.datetime(2026, 10, 12, 6, 0, tzinfo=UTC)


@pytest.fixture
def day(acct, mkt):
    """A buy day on Mon 12 Oct built from a model run after the Fri 9 Oct close; every stock fits a slot."""
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    at_ = dt.datetime(2026, 10, 9, 14, 0, tzinfo=UTC)
    put_run(mkt, as_of=SIG, at=at_)
    for s in SYMS:
        put_eval(mkt, s, as_of=SIG, at=at_)
    mkt.commit()
    return trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)


def keys(conn):
    return {
        r[0]
        for r in conn.execute(
            "SELECT list_key FROM paper_batches WHERE market = 'IN' AND source = %s",
            (trade_record.SOURCE,),
        )
    }


def test_shadow_lists_are_saved_before_the_open_and_frozen_after(day, mkt):
    top = [c["symbol"] for c in day["top"]]
    assert len(top) == 5
    res = trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    assert res["lists"]
    k = trade_record.shadow_key(BUY, trade_record.MAIN)
    assert k in keys(mkt)
    saved = [
        r[0]
        for r in mkt.execute(
            "SELECT symbol FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = 'algo' ORDER BY symbol",
            (k,),
        )
    ]
    assert saved == sorted(top)
    src = mkt.execute(
        "SELECT source, signal_date FROM paper_batches WHERE list_key = %s", (k,)
    ).fetchone()
    assert src == (trade_record.SOURCE, SIG)
    # a second run changes nothing
    again = trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    assert next(x for x in again["lists"] if x["key"] == k)["reason"] == "unchanged"
    # after the open the list is part of the record: a rebuilt top list can't replace it, and nothing is created late
    mkt.execute(
        "UPDATE buy_days SET locked_at = %s WHERE id = %s",
        (dt.datetime(2026, 10, 12, 3, 45, tzinfo=UTC), day["id"]),
    )
    mkt.commit()
    n = len(keys(mkt))
    late = trade_record.update(mkt, "IN", now=AFTER_OPEN)
    assert late["lists"] == [] and len(keys(mkt)) == n
    assert [
        r[0]
        for r in mkt.execute(
            "SELECT symbol FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = 'algo' ORDER BY symbol",
            (k,),
        )
    ] == saved


def test_save_after_the_open_is_refused_not_hindsight(day, mkt):
    """A shadow that was never saved before the open can't be made afterwards."""
    top = [c["symbol"] for c in day["top"]]
    r = trade_record._save(mkt, "IN", SIG, "tsh-late", "late", trade_record.MAIN, top, AFTER_OPEN)
    assert r["saved"] == 0 and r["reason"] == "locked"
    assert "tsh-late" not in keys(mkt)


def test_record_reads_skipped_from_the_choice_and_scores_the_real_trade(day, mkt):
    top = [c["symbol"] for c in day["top"]]
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    trades.choose_buys(mkt, "IN", day["id"], [top[0]], now=BEFORE_OPEN)
    px = close_of(mkt, top[0], BUY)
    t = trades.record_fill(
        mkt,
        "IN",
        symbol=top[0],
        side="buy",
        qty=10,
        price=px,
        filled_at=at(BUY, 9, 20),
        origin="system",
        buy_day_id=day["id"],
    )
    out = trades.record_fill(
        mkt,
        "IN",
        symbol=top[0],
        side="sell",
        qty=10,
        price=px * 1.05,
        filled_at=at(D(2026, 10, 15), 10),
    )
    assert out["status"] == "closed"
    trade_record._MEMO.clear()
    runs = trade_record._runs(mkt, "IN")
    main = [x for x in runs["shadow"] if x["kind"] == trade_record.MAIN]
    assert {x["symbol"] for x in main if x["chosen"] is True} == {top[0]}
    assert {x["symbol"] for x in main if x["chosen"] is False} == set(top[1:])
    rec = trade_record.record(mkt, "IN")
    sysrow, skipped = rec["rows"][0], rec["rows"][1]
    assert sysrow["n"] == 1 and sysrow["hit"] == 1.0
    fees = sum(f["fees"] for f in trades.trade_view(mkt, "IN", t["id"])["fills"])
    cost = 10 * px + t["fills"][0]["fees"]
    assert sysrow["avg"] == pytest.approx((10 * px * 0.05 - fees) / cost)
    assert sysrow["pnl"] == pytest.approx(10 * px * 0.05 - fees)
    assert (
        skipped["n"] + skipped["open"] == 4
    )  # the four top picks you didn't buy, closed or still open
    assert rec["closed_system"] == 1
    assert any("Fewer than 30" in w for w in rec["warnings"])  # one trade is an anecdote
    assert rec["histogram"]["counts"][5] == 1 or sum(rec["histogram"]["counts"]) == 1
    assert rec["follow"]["rate"] is None  # no advice was decided yet
    assert rec["exit_version"] == 1


def test_a_replayed_shadow_path_ends_at_its_return_after_costs(day, mkt):
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    trades.choose_buys(mkt, "IN", day["id"], [day["top"][0]["symbol"]], now=BEFORE_OPEN)
    runs = trade_record._runs(mkt, "IN")
    assert runs["shadow"]
    for x in runs["shadow"]:
        r = x["res"]
        cost0 = r["qty"] * r["entry"] + r["fees_list"][0]
        assert float(x["res"]["path"].iloc[-1]) == pytest.approx(
            r["ret"] * cost0, rel=1e-6, abs=1e-6
        )
        assert x["res"]["path"].index[0] == r["dates"][r["entry_i"]]


def test_curves_and_plan_are_on_the_account_scale(day, mkt):
    top = [c["symbol"] for c in day["top"]]
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    trades.choose_buys(mkt, "IN", day["id"], [top[0]], now=BEFORE_OPEN)
    trades.record_fill(
        mkt, "IN", symbol=top[0], side="buy", qty=10, price=close_of(mkt, top[0], BUY), filled_at=at(BUY, 9, 20), origin="system",
        buy_day_id=day["id"],
    )  # fmt: skip
    dates = [d.isoformat() for d in trades.sessions(mkt, "IN", BUY, D(2026, 10, 16))]
    cur = trade_record.shadow_curves(mkt, "IN", dates)
    assert set(cur) >= {"plan", "skipped"}
    for v in cur.values():
        assert len(v) == len(dates) and v[0] is not None
    start = float(trades.need_account(mkt, "IN")["start_capital"])
    assert all(
        abs(v[0] - 100) < 100 * 3000 / start for k, v in cur.items() if k != "shadow_phold"
    )  # a few days of one slot's moves, not a jump (the p_hold line is every top pick, not only the skipped ones)
    rec = trade_record.record(mkt, "IN")
    plan = next(r for r in rec["rows"] if r["label"].startswith("Plan"))
    assert plan["n"] == 0  # still open: the plan row counts closed trades only


def test_no_account_gives_nothing(mkt):
    assert trade_record.record(mkt, "IN") is None
    assert trade_record.shadow_curves(mkt, "IN", ["2026-10-12"]) == {}
    assert trade_record.update(mkt, "IN")["lists"] == []


def test_histogram_buckets_and_key_parsing():
    h = trade_record._hist([-0.2, -0.03, 0.0, 0.01, 0.3, 0.06])
    assert (
        sum(h["counts"]) == 6
        and h["counts"][0] == 1
        and h["counts"][-1] == 1
        and len(h["labels"]) == 9
    )
    assert trade_record.parse_key("tsh-20261012-top") == (D(2026, 10, 12), "top")
    assert trade_record.parse_key("tsh-20261012-breakout_results") == (
        D(2026, 10, 12),
        "breakout_results",
    )
    assert trade_record.parse_key("rec-t10") is None


def test_page_carries_the_record_and_shadow_curves(day, mkt):
    from jineeei.web import trades_service

    top = [c["symbol"] for c in day["top"]]
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    trades.choose_buys(mkt, "IN", day["id"], [top[0]], now=BEFORE_OPEN)
    trades.record_fill(
        mkt, "IN", symbol=top[0], side="buy", qty=10, price=close_of(mkt, top[0], BUY), filled_at=at(BUY, 9, 20), origin="system",
        buy_day_id=day["id"],
    )  # fmt: skip
    assert "holdings" not in trades_service.page(mkt, "IN", full=True)["curve"]["series"]  # no existing shares, no line
    trade_advice.add_holding(mkt, "IN", symbol="IN005", qty=10, avg_price=close_of(mkt, "IN005"), buy_date=D(2024, 3, 1))
    p = trades_service.page(mkt, "IN", full=True)
    assert p["record"]["rows"][0]["label"].startswith("System picks") and p["record"]["warnings"]
    assert {"plan", "skipped"} <= set(p["curve"]["series"]) and len(p["curve"]["dates"]) > 1
    hl = p["curve"]["series"]["holdings"]  # the existing shares as a basket, 100 at the first date
    assert len(hl) == len(p["curve"]["dates"]) and abs(hl[0] - 100) < 1e-6 and all(v is None or v > 0 for v in hl)
