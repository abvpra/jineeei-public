"""Trades Telegram messages: nightly summary, buy-day list, morning reminder, the intraday watch (one alert per stock per
level per day), mute, de-duplication and 'a failure never fails the job'. notify.send is replaced by a list."""

import datetime as dt
import json

import pytest
from test_trades import (  # noqa: F401  (fixtures and helpers shared with the Trades backend tests)
    CLOSE,
    FIXED,
    MON,
    SYMS,
    acct,
    at,
    close_of,
    fixed_clock,
    mkt,
    no_diversify,
    put_eval,
)

from jineeei import notify
from jineeei.research import paper, trade_advice, trade_messages, trade_run, trades
from jineeei.web import live

D = dt.date
UTC = dt.UTC
FRI_OPEN = dt.datetime(2026, 10, 16, 4, 30, tzinfo=UTC)  # Friday 10:00 IST, market open
SAT = FIXED


@pytest.fixture
def tc(acct, mkt):  # noqa: F811 - the connection of a market with a Trades account and a model run
    return mkt


@pytest.fixture
def bare(mkt):  # noqa: F811 - a market with no Trades account
    return mkt


@pytest.fixture
def sent(monkeypatch):
    out: list[str] = []
    # these tests are about the Trades messages; the lane-review message (a config proposal on the first run) has its own tests in test_lane_review.py
    monkeypatch.setattr(notify, "send", lambda t: (None if t.startswith("🔎 Lane review") else out.append(t)) or True)
    return out


def buy(conn, sym, qty=3, price=None, day=None):
    day = day or D(2026, 10, 14)
    px = price or close_of(conn, sym)
    return trades.record_fill(
        conn, "IN", symbol=sym, side="buy", qty=qty, price=px, filled_at=at(day), now=FIXED
    )


def set_levels(conn, tid, **lv):
    conn.execute(
        "UPDATE trades SET levels = levels || %s::jsonb WHERE id = %s", (json.dumps(lv), tid)
    )
    conn.commit()


def feed(monkeypatch, prices: dict[str, float], stale: bool = False):
    """The live intraday feed: one point at 10:00 IST per symbol."""

    def fake(market, sym):
        if sym not in prices:
            raise live.LiveError("no feed", "none")
        return {"date": "2026-10-16", "source": "nse", "points": [["10:00", prices[sym], 1000]]}

    monkeypatch.setattr(live, "intraday", fake)


# ----------------------------------------------------------------------------- nightly
def test_nightly_summary_lists_account_advice_trades_and_holdings(tc, sent, monkeypatch):
    conn = tc
    t = buy(conn, "IN000")
    buy(conn, "IN001")
    set_levels(conn, t["id"], stop=close_of(conn, "IN000") * 3)  # tonight it is under its stop
    trade_advice.add_holding(
        conn, "IN", symbol="IN011", qty=10, avg_price=40.0, buy_date=D(2024, 3, 1), added_on=CLOSE
    )
    out = trade_run.run(conn, "IN", notify=True, now=FIXED)
    assert out["advice"]["created"] and "messages" in out
    assert out["advice_scorecard"]["advice"] >= 1 and not out.get("errors")  # the scorecard is stored every night
    first = sent[0]
    assert first.startswith("📊 Trades IN — Fri 16 Oct close")
    assert (
        "2 of 6 slots" in first
        and "Sell advice waiting:" in first
        and "• IN000 — SELL " in first and " at open (~" in first and "It closed under its stop" in first
    )
    assert (
        "Open trades:" in first
        and "• IN001 " in first
        and "Existing holdings:" in first
        and "• IN011 " in first
    )
    assert "Next buy day: Mon 19 Oct" in first
    # the buy day's frozen list is the next message
    assert (
        sent[1].startswith("🛒 Buy day Mon 19 Oct") and "Buy up to" in sent[1] and "1. " in sent[1]
    )
    assert "locks at the open (09:15 IST)" in sent[1]


def test_the_same_nightly_run_twice_sends_once_and_a_change_sends_again(tc, sent):
    conn = tc
    buy(conn, "IN000")
    trade_run.run(conn, "IN", notify=True, now=FIXED)
    n = len(sent)
    trade_run.run(conn, "IN", notify=True, now=FIXED)  # the 22:00 run finds nothing new
    assert len(sent) == n
    buy(conn, "IN001")  # something changed
    trade_run.run(conn, "IN", notify=True, now=FIXED)
    assert len(sent) > n and "2 of 6 slots" in [m for m in sent if m.startswith("📊")][-1]


def test_results_soon_is_flagged_within_two_sessions(tc, sent):
    conn = tc
    buy(conn, "IN000")
    conn.execute(
        "INSERT INTO event_dates (market, symbol, event_date, kind, source) VALUES ('IN', 'IN000', %s, 'results', 'test')",
        (MON,),
    )
    conn.commit()
    text = trade_messages.nightly_text(conn, "IN", {})
    assert "results Mon 19 Oct (next session)" in text


def test_mute_silences_everything(tc, sent, monkeypatch):
    conn = tc
    monkeypatch.setattr(live, "intraday", lambda m, s: {"points": []})  # no real NSE call from a test
    buy(conn, "IN000")
    trades.update_account(conn, "IN", {"mute": True})
    out = trade_run.run(conn, "IN", notify=True, now=FIXED)
    assert sent == [] and out["messages"]["muted"] is True
    assert trade_messages.morning(conn, "IN", now=FRI_OPEN)["muted"] is True
    assert trade_messages.watch(conn, "IN", now=FRI_OPEN).get("alerts") == []


def test_a_failing_send_never_raises(tc, monkeypatch):
    conn = tc
    buy(conn, "IN000")

    def boom(_):
        raise RuntimeError("telegram is down")

    monkeypatch.setattr(notify, "send", boom)
    out = trade_run.run(conn, "IN", notify=True, now=FIXED)  # advice and buy day still happen
    assert "advice" in out and "buy_day" in out and not out.get("errors")
    assert trade_messages.nightly(conn, "IN", out, now=FIXED)["sent"] == []


def test_no_account_means_no_message(bare, sent):
    assert (
        trade_run.run(bare, "IN", notify=True)["skipped"] == "no Trades account yet" and sent == []
    )


# ----------------------------------------------------------------------------- morning
def test_morning_reminds_of_a_buy_day_today_and_of_waiting_advice(tc, sent):
    conn = tc
    t = buy(conn, "IN000")
    set_levels(conn, t["id"], stop=close_of(conn, "IN000") * 3)
    trade_run.run(conn, "IN", notify=False, now=FIXED)  # builds Monday's list, creates the advice
    mon_morning = dt.datetime(2026, 10, 19, 3, 15, tzinfo=UTC)  # 08:45 IST on the Monday buy day
    r = trade_messages.morning(conn, "IN", now=mon_morning)
    assert r["sent"] == ["buy_day", "advice"]
    assert (
        sent[0].startswith("🛒 Buy day TODAY (Mon 19 Oct)")
        and "sell advice waiting before the open" in sent[1]
        and "IN000" in sent[1]
    )
    sent.clear()
    sat = dt.datetime(2026, 10, 17, 3, 15, tzinfo=UTC)  # a Saturday is not a session: nothing
    assert trade_messages.morning(conn, "IN", now=sat)["closed"] is True and sent == []


def test_morning_on_a_buy_day_sends_the_list_again(tc, sent):
    conn = tc
    bd = trades.build_buy_day(conn, "IN", MON, now=FIXED)
    assert bd["buy_session"] == MON
    r = trade_messages.morning(conn, "IN", now=dt.datetime(2026, 10, 19, 3, 15, tzinfo=UTC))
    assert r["sent"] == ["buy_day"] and sent[0].startswith("🛒 Buy day TODAY (Mon 19 Oct)")
    assert "Buy up to" in sent[0] and "Choose on the Trades page" in sent[0]
    trades.choose_buys(
        conn,
        "IN",
        bd["id"],
        [bd["top"][0]["symbol"]],
        now=dt.datetime(2026, 10, 19, 3, 20, tzinfo=UTC),
    )
    sent.clear()
    trade_messages.morning(conn, "IN", now=dt.datetime(2026, 10, 19, 3, 30, tzinfo=UTC))
    assert f"You chose: {bd['top'][0]['symbol']}." in sent[0]


def test_morning_with_nothing_to_say_sends_nothing(tc, sent):
    assert trade_messages.morning(tc, "IN", now=dt.datetime(2026, 10, 16, 3, 15, tzinfo=UTC)) == {
        "sent": []
    }
    assert sent == []


# ----------------------------------------------------------------------------- watch
def test_watch_is_quiet_when_the_market_is_closed(tc, sent):
    buy(tc, "IN000")
    r = trade_messages.watch(tc, "IN", now=dt.datetime(2026, 10, 17, 5, 0, tzinfo=UTC))  # Saturday
    assert r["closed"] is True and sent == []
    r = trade_messages.watch(
        tc, "IN", now=dt.datetime(2026, 10, 16, 11, 0, tzinfo=UTC)
    )  # 16:30 IST, after the close
    assert r["closed"] is True and sent == []


def test_one_alert_per_stock_per_level_per_day(tc, sent, monkeypatch):
    conn = tc
    t = buy(conn, "IN000")
    px = close_of(conn, "IN000")
    set_levels(conn, t["id"], stop=px * 0.95, t1=px * 1.2, disaster=px * 0.5)
    feed(monkeypatch, {"IN000": px * 0.9})
    r = trade_messages.watch(conn, "IN", now=FRI_OPEN)
    assert r["alerts"] == ["IN000:stop"] and "under the stop" in sent[0] and "live" in sent[0]
    assert "confirmed at the close" in sent[0]
    # 15 minutes later: still under it: no second alert
    r = trade_messages.watch(conn, "IN", now=FRI_OPEN + dt.timedelta(minutes=15))
    assert r["alerts"] == [] and len(sent) == 1
    # back above: one "crossed back" note, once
    feed(monkeypatch, {"IN000": px * 1.0})
    assert trade_messages.watch(conn, "IN", now=FRI_OPEN + dt.timedelta(minutes=30))["alerts"] == [
        "IN000:back_over"
    ]
    assert trade_messages.watch(conn, "IN", now=FRI_OPEN + dt.timedelta(minutes=45))["alerts"] == []
    # dipping under again the same day does not alert again
    feed(monkeypatch, {"IN000": px * 0.9})
    assert trade_messages.watch(conn, "IN", now=FRI_OPEN + dt.timedelta(minutes=60))["alerts"] == []
    assert len(sent) == 2
    # the next day it can alert again
    n = conn.execute("SELECT count(*) FROM trade_alerts WHERE symbol = 'IN000'").fetchone()[0]
    assert n == 2


def test_target_and_disaster_levels_alert_once(tc, sent, monkeypatch):
    conn = tc
    a, b = buy(conn, "IN000"), buy(conn, "IN001")
    p0, p1 = close_of(conn, "IN000"), close_of(conn, "IN001")
    set_levels(conn, a["id"], stop=p0 * 0.8, t1=p0 * 1.05, disaster=p0 * 0.5)
    set_levels(conn, b["id"], stop=p1 * 0.8, t1=p1 * 2, disaster=p1 * 0.9)
    feed(monkeypatch, {"IN000": p0 * 1.06, "IN001": p1 * 0.85})
    r = trade_messages.watch(conn, "IN", now=FRI_OPEN)
    assert sorted(r["alerts"]) == ["IN000:t1", "IN001:disaster"]
    assert any("first target" in m for m in sent) and any("disaster stop" in m for m in sent)
    assert trade_messages.watch(conn, "IN", now=FRI_OPEN + dt.timedelta(minutes=15))["alerts"] == []


def test_stale_or_missing_prices_never_alert_and_a_dead_feed_does_not_raise(tc, sent, monkeypatch):
    conn = tc
    t = buy(conn, "IN000")
    set_levels(conn, t["id"], stop=close_of(conn, "IN000") * 3)  # the last close is under its stop
    feed(monkeypatch, {})  # the feed has nothing: the price falls back to the close
    r = trade_messages.watch(conn, "IN", now=FRI_OPEN)
    assert r["alerts"] == [] and sent == [] and "error" not in r

    def boom(*a):
        raise RuntimeError("feed exploded")

    monkeypatch.setattr(live, "intraday", boom)
    assert "error" not in trade_messages.watch(conn, "IN", now=FRI_OPEN) and sent == []


def test_existing_holdings_have_no_intraday_price_stop(tc, sent, monkeypatch):
    conn = tc
    trade_advice.add_holding(
        conn,
        "IN",
        symbol="IN011",
        qty=10,
        avg_price=40.0,
        buy_date=D(2024, 3, 1),
        added_on=D(2026, 10, 14),
    )
    h = trade_advice.holdings(conn, "IN")[0]
    px = close_of(conn, "IN011")
    conn.execute(
        "UPDATE holdings_existing SET levels = levels || %s::jsonb WHERE id = %s",
        (json.dumps({"stop": px * 0.98, "t1": px * 5, "disaster": px * 0.1}), h["id"]),
    )
    conn.commit()
    feed(monkeypatch, {"IN011": px * 0.9})
    r = trade_messages.watch(conn, "IN", now=FRI_OPEN)
    assert r["alerts"] == [] and sent == []  # a holding follows thesis rules and its bucket: no price stop, so no stop alert (Trades-slot positions keep theirs)


def test_the_trades_step_inside_processing_never_changes_its_result(bare, monkeypatch):
    """A crash in the Trades step (here: no database) is reported but the data job's return code stays 0."""
    from jineeei import cli

    seen = []
    monkeypatch.setattr(notify, "send", lambda t: seen.append(t) or True)

    def broken(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(trade_run, "run", broken)
    assert cli._trades_nightly("IN") == 0
    assert seen and "trades step IN failed" in seen[0]
    assert paper.now_utc() == FIXED
