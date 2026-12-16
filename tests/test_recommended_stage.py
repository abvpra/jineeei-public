# ruff: noqa: F811
"""Hub plan phase A: the stage chip and entry hint are the same on the Recommended page data, the Trades buy day and
Telegram; they are stored when a list is frozen; and both records split by stage at pick time."""

import datetime as dt

import pytest
from test_trade_record import AFTER_OPEN, BEFORE_OPEN, BUY, SIG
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

from jineeei.research import paper, pool_eval, stage, trade_messages, trade_record, trades
from jineeei.web import services

D = dt.date


def plant_late(conn, sym, sig, step=1.06):
    """Five sessions of +6% a day up to the signal day (a +34% week)."""
    days = sorted(r[0] for r in conn.execute(
        "SELECT o.trade_date FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.symbol = %s AND o.trade_date <= %s ORDER BY 1 DESC LIMIT 6", (sym, sig)))  # fmt: skip
    base = float(conn.execute(
        "SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.symbol = %s AND o.trade_date = %s",
        (sym, days[0])).fetchone()[0])  # fmt: skip
    for k, d in enumerate(days[1:], 1):
        px = round(base * step**k, 2)
        conn.execute(
            "UPDATE ohlcv_daily SET close = %s, open = %s, high = %s, low = %s WHERE trade_date = %s "
            "AND instrument_id IN (SELECT id FROM instruments WHERE symbol = %s AND market = 'IN')", (px, px, px, px, d, sym))  # fmt: skip
    conn.commit()


@pytest.fixture
def day(acct, mkt):
    """A Monday buy day whose first stock has run +34% in the week before the signal day."""
    trades.update_account(mkt, "IN", {"slot_size": 100000})
    at_ = dt.datetime(2026, 10, 9, 14, 0, tzinfo=UTC)
    put_run(mkt, as_of=SIG, at=at_)
    for s in SYMS:
        put_eval(mkt, s, as_of=SIG, at=at_)
    mkt.commit()
    plant_late(mkt, SYMS[0], SIG)
    return trades.build_buy_day(mkt, "IN", BUY, now=BEFORE_OPEN)


def test_same_stage_and_hint_on_the_list_the_buy_day_and_telegram(day, mkt):
    rec = pool_eval.recommended_top(mkt, "IN", created_before=dt.datetime(2026, 10, 10, tzinfo=UTC))
    first = rec["rows"][0]
    assert first["symbol"] == SYMS[0] and first["timing"]["stage"] == "late" and first["timing"]["hint"]["action"] == "skip"
    assert first["timing"]["as_of"] == SIG.isoformat()  # read at the run's close, not at "now"
    by_sym = {r["symbol"]: r["timing"] for r in rec["rows"]}
    # the buy day carries exactly the list's chip, frozen with the candidates
    for c in day["candidates"]:
        if c["symbol"] in by_sym:
            assert c["timing"] == by_sym[c["symbol"]], c["symbol"]
    top0 = next(c for c in day["candidates"] if c["symbol"] == SYMS[0])
    assert top0["timing"]["stage"] == "late"
    # Telegram says it under that stock
    text = trade_messages.buy_day_text(mkt, "IN", day)
    assert top0["in_top"] and "WAIT" in text and "Stage Late: it has already run" in text
    # the Recommended page shows the latest run (the 16 Oct close): the same chips as recommended_top gives for it, and
    # the week-old run-up has faded by then (read at that run's close, not at the buy day's)
    page = services.pool_view(mkt, "IN")
    latest = {r["symbol"]: r["timing"] for r in pool_eval.recommended_top(mkt, "IN")["rows"]}
    ptop = {t["symbol"]: t["timing"] for t in page["top"]}
    assert latest and all(ptop[s_] == t for s_, t in latest.items() if s_ in ptop)
    assert page["stage_rules"]["late_ret5"] == 0.15 and page["stage_rules"]["labels"]["late"] == "Late"
    assert ptop[SYMS[0]]["as_of"] == "2026-10-16" and ptop[SYMS[0]]["stage"] != "late"


def test_the_stage_is_frozen_with_the_list(day, mkt):
    first = mkt.execute("SELECT candidates FROM buy_days WHERE id = %s", (day["id"],)).fetchone()[0][0]
    assert first["timing"]["stage"] in stage.LABELS
    # prices that arrive later (a calm week after the signal) do not rewrite it
    plant_late(mkt, SYMS[0], D(2026, 10, 16), step=1.0)
    again = trades.buy_day_view(mkt, "IN", day["id"], now=AFTER_OPEN)
    assert next(c for c in again["candidates"] if c["symbol"] == SYMS[0])["timing"]["stage"] == "late"


def test_paper_picks_store_the_stage_and_the_record_splits_by_it(day, mkt):
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)  # saves the shadow lists through paper.save_list
    r = mkt.execute("SELECT reasons FROM paper_picks WHERE market = 'IN' AND symbol = %s AND kind = 'algo' LIMIT 1", (SYMS[0],)).fetchone()[0]
    assert r["timing"]["stage"] == "late" and r["timing"]["action"] == "skip" and "why" not in r["timing"]
    rec = paper.record(mkt, "IN")
    stages = {x["stage"]: x for x in rec["by_stage"]}
    assert stages["late"]["picks"] >= 1 and sum(x["picks"] for x in rec["by_stage"]) + rec["no_stage"] == len(
        [1 for _ in mkt.execute("SELECT 1 FROM paper_picks p JOIN paper_batches b USING (market, signal_date, list_key) "
                                "WHERE p.market = 'IN' AND p.kind = 'algo' AND b.exit_policy = 'fixed'")])  # the p_hold copy of the same picks is not counted twice


def test_trades_record_splits_real_trades_by_stage_at_pick_time(day, mkt):
    top = [c["symbol"] for c in day["top"]]
    trade_record.update(mkt, "IN", now=BEFORE_OPEN)
    trades.choose_buys(mkt, "IN", day["id"], [top[0]], now=BEFORE_OPEN)
    px = close_of(mkt, top[0], BUY)
    trades.record_fill(mkt, "IN", symbol=top[0], side="buy", qty=10, price=px, filled_at=at(BUY, 9, 20), origin="system", buy_day_id=day["id"])
    trades.record_fill(mkt, "IN", symbol=top[0], side="sell", qty=10, price=px * 0.95, filled_at=at(D(2026, 10, 15), 10))
    trade_record._MEMO.clear()
    rec = trade_record.record(mkt, "IN")
    got = {g["label"]: g for g in rec["by_stage"]}
    first_stage = next(c for c in day["candidates"] if c["symbol"] == top[0])["timing"]["stage"]
    assert list(got) == [stage.LABELS[first_stage]] and got[stage.LABELS[first_stage]]["n"] == 1
    assert got[stage.LABELS[first_stage]]["avg"] < 0  # sold 5% under the buy
    assert all(g["label"] in stage.LABELS.values() for g in rec["by_stage_shadow"])
