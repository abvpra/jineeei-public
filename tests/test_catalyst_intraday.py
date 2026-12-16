"""The catalyst-intraday paper test (owner's rule of 27 Nov 2026): the half/half exits and the stops on planted minute paths, fills between checks
(never at the stop level, gaps included), the stop-first rule, the 15:15 exit, costs, variants B and C, the frozen list and its control, the
snapshot fallback (approx), the one-line Telegram results and the 30-trade review. Paper only: nothing here can place an order."""

import datetime as dt
import tomllib
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from jineeei.research import catalyst_intraday as ci
from jineeei.research import costs, news_catalyst
from jineeei.research import news_minute as nm

IST = nm.IST
DAY = dt.date(2026, 12, 3)  # a Thursday
CFG = ci.load_config()
CCFG = costs.load_config()
MODEL = CFG["trade"]["cost_model"]


# ----------------------------------------------------------------------------- planted minute paths (no database)
def day_bars(over: dict[int, tuple], base: float = 100.0, n: int = 375) -> nm.Day:
    """A flat day (every minute bar = `base`) with the listed minutes replaced by (open, high, low, close)."""
    m = np.arange(n)
    o, h, lo, c = (np.full(n, base) for _ in range(4))
    for k, (a, b, d, e) in over.items():
        o[k], h[k], lo[k], c[k] = a, b, d, e
    return nm.Day(m, o, h, lo, c, np.ones(n), 1)


def path(over: dict[int, tuple] | None = None, base: float = 100.0) -> ci.Path:
    p = ci.path_from_bars(DAY, day_bars(over or {}, base), CFG)
    assert p is not None
    return p


def sim(p, v="A"):
    return ci.simulate(p, v, CFG, CCFG)


def prices_of(r) -> list[float]:
    return [g["price"] for g in r["legs"]]


def test_half_at_plus_2_and_the_rest_at_plus_5():
    r = sim(path({30: (100, 102.5, 100, 102.0), 60: (102.0, 105.5, 102.0, 105.0)}))
    assert r["status"] == "traded" and r["qty"] == 50 and r["entry"] == 100.0  # floor(5000 / 100)
    assert [g["qty"] for g in r["legs"]] == [25, 25] and [g["reason"] for g in r["legs"]] == ["tp1", "tp2"]
    assert prices_of(r) == [102.5, 105.5]  # the first price seen beyond each level, never the level itself (102 / 105)
    assert r["hit2"] and r["hit5"] and not r["stopped"] and r["exit_reason"] == "tp2"
    assert r["gross"] == pytest.approx(25 * 2.5 + 25 * 5.5)
    assert r["net"] == pytest.approx(r["gross"] - r["fees"]) and r["ret"] == pytest.approx(r["net"] / 5000)
    assert r["source"] == "bars" and r["approx"] is False


def test_stop_on_what_remains_after_the_half_was_sold_and_it_does_not_move_to_breakeven():
    r = sim(path({30: (100, 102.4, 100, 102.0), 90: (101.0, 101.0, 98.9, 99.5)}))
    assert [g["reason"] for g in r["legs"]] == ["tp1", "stop"] and [g["qty"] for g in r["legs"]] == [25, 25]
    assert prices_of(r) == [102.4, 98.9]  # the stop at entry -1% = 99.0 is crossed: filled at the price seen (the bar's low), not at 99.0
    assert r["hit2"] and not r["hit5"] and r["stopped"]
    assert r["gross"] == pytest.approx(25 * 2.4 - 25 * 1.1)


def test_a_bar_that_touches_both_the_stop_and_a_target_counts_the_stop_first():
    r = sim(path({40: (100, 102.5, 98.5, 100.0)}))
    assert [g["reason"] for g in r["legs"]] == ["stop"] and r["legs"][0]["qty"] == 50 and prices_of(r) == [98.5]
    assert r["hit2"] is False and r["stopped"] is True  # the +2% was not "hit": the stop came first in the same bar


def test_a_gap_through_the_stop_fills_at_the_open_of_the_bar_not_at_the_stop_or_the_low():
    r = sim(path({20: (97.0, 97.5, 96.5, 97.2)}))
    assert prices_of(r) == [97.0] and r["legs"][0]["reason"] == "stop" and r["ret"] < -0.03


def test_a_gap_up_through_both_targets_fills_both_halves_at_the_open():
    r = sim(path({20: (106.0, 107.0, 105.5, 106.5)}))
    assert [g["reason"] for g in r["legs"]] == ["tp1", "tp2"] and prices_of(r) == [106.0, 106.0]
    assert r["hit2"] and r["hit5"]


def test_variant_b_has_the_wider_stop():
    p = path({40: (100, 100, 98.5, 99.5)})
    a, b = sim(p, "A"), sim(p, "B")
    assert a["stopped"] and prices_of(a) == [98.5]  # -1% stop crossed
    assert not b["stopped"] and b["legs"][-1]["reason"] == "time" and b["ret"] > a["ret"]  # -2% stop (98.0) was not
    p2 = path({40: (100, 100, 97.8, 98.5)})
    assert sim(p2, "B")["stopped"] and prices_of(sim(p2, "B")) == [97.8]


def test_whatever_is_left_is_sold_at_1515_and_nothing_after_counts():
    r = sim(path({360: (101.1, 101.2, 100.9, 101.0), 365: (101, 120, 90, 101)}))  # a spike after 15:15 is not a target, a dip is not a stop
    assert [g["reason"] for g in r["legs"]] == ["time"] and prices_of(r) == [101.1] and r["legs"][0]["qty"] == 50
    assert r["legs"][0]["at"].startswith("2026-12-03T15:15") and not r["hit2"] and not r["stopped"]


def test_costs_are_the_groww_intraday_model_one_order_per_fill():
    r = sim(path({360: (101.1, 101.2, 100.9, 101.0)}))
    fees = costs.fee(CCFG, MODEL, "buy", 50, 100.0)["total"] + costs.fee(CCFG, MODEL, "sell", 50, 101.1)["total"]
    assert r["fees"] == pytest.approx(fees, abs=0.01) and r["net"] == pytest.approx(50 * 1.1 - r["fees"], abs=0.01)
    two = sim(path({30: (100, 102.5, 100, 102.0), 60: (102.0, 105.5, 102.0, 105.0)}))
    one_order = costs.fee(CCFG, MODEL, "buy", 50, 100.0)["total"] + costs.fee(CCFG, MODEL, "sell", 50, 104.0)["total"]
    assert two["fees"] > one_order  # two sell orders each pay the brokerage minimum
    assert CCFG[MODEL]["stt_sell_pct"] > 0 and CCFG[MODEL]["stt_buy_pct"] == 0  # STT on the sell side only


def test_the_baseline_buys_the_open_and_sells_at_1515():
    r = sim(path({0: (100, 100, 100, 100), 360: (101.0, 101.5, 100.5, 101.2)}), "OPEN")
    assert r["status"] == "traded" and prices_of(r) == [101.0] and r["qty"] == 50 and r["hit2"] is None
    assert r["net"] == pytest.approx(50 * 1.0 - r["fees"], abs=0.01) and r["fees"] == pytest.approx(
        costs.fee(CCFG, MODEL, "buy", 50, 100.0)["total"] + costs.fee(CCFG, MODEL, "sell", 50, 101.0)["total"], abs=0.01)


def test_quantity_is_floor_of_budget_over_entry():
    r = sim(path({30: (3000, 3061, 3000, 3050), 60: (3050, 3160, 3050, 3100)}, base=3000))
    assert r["qty"] == 1 and [g["reason"] for g in r["legs"]] == ["tp2"]  # one share cannot be halved: the whole share goes at +5%
    assert r["hit2"] is True and r["hit5"] is True
    assert sim(path({}, base=6000))["status"] == "no_trade"  # one share costs more than the 5,000 budget


# ----------------------------------------------------------------------------- variant C: the break of the first 15 minutes
RANGE = {5: (100.0, 101.0, 99.5, 100.5)}  # first 15 minutes: high 101, low 99.5


def test_c_enters_on_the_first_price_above_the_range_high_and_stops_below_its_low():
    r = sim(path(RANGE | {40: (100.8, 101.6, 98.0, 101.2), 41: (101.2, 101.3, 99.4, 100.0)}), "C")
    assert r["status"] == "traded" and r["entry"] == 101.6 and r["qty"] == 49  # the first price seen beyond 101, not 101 itself
    assert r["legs"][0]["reason"] == "stop" and prices_of(r) == [99.4]  # 99.5 crossed in the next bar: the entry bar's own low (98.0) is not read
    assert r["entry_at"].astimezone(IST).strftime("%H:%M") == "09:55"


def test_c_gap_above_the_range_enters_at_the_open_of_that_bar():
    r = sim(path(RANGE | {50: (102.0, 102.2, 101.9, 102.1)}), "C")
    assert r["entry"] == 102.0 and r["qty"] == 49 and r["legs"][-1]["reason"] == "time"


def test_c_without_a_break_by_1300_is_no_trade():
    assert sim(path(RANGE | {230: (100.9, 101.6, 100.9, 101.5)}), "C")["status"] == "no_trade"  # 13:05: too late
    r = sim(path(RANGE), "C")
    assert r["status"] == "no_trade" and "by 13:00" in r["no_trade_reason"]
    assert sim(path(RANGE | {225: (100.9, 101.6, 100.9, 101.5)}), "C")["status"] == "traded"  # exactly 13:00 still counts


def test_c_needs_the_first_15_minutes_to_be_known():
    rows = [(dt.datetime.combine(DAY, dt.time(9, 15), tzinfo=IST), 100.0, None, None), (dt.datetime.combine(DAY, dt.time(9, 45), tzinfo=IST), 101.0, None, None)]
    p = ci.path_from_ticks(DAY, rows, 100.0, CFG)
    r = sim(p, "C")
    assert r["status"] == "no_trade" and "first 15 minutes" in r["no_trade_reason"]


# ----------------------------------------------------------------------------- the 15-minute snapshots (approx)
def snap(hh, mm, price, hi=None, lo=None):
    return (dt.datetime.combine(DAY, dt.time(hh, mm), tzinfo=IST), price, hi, lo)


def test_a_stop_crossed_between_two_checks_fills_at_the_first_price_seen_beyond_it():
    p = ci.path_from_ticks(DAY, [snap(9, 15, 100.0), snap(9, 30, 100.5, 101.0, 99.8), snap(9, 45, 96.0), snap(10, 0, 97.0)], 100.0, CFG)
    r = sim(p)
    assert prices_of(r) == [96.0] and r["legs"][0]["reason"] == "stop"  # not 99.0: the market was not there between the checks
    assert r["source"] == "snapshots" and r["approx"] is True and r["entry"] == 100.0  # the entry is the day's real open


def test_a_target_crossed_between_checks_fills_at_the_price_seen_and_the_stop_first_rule_holds_on_snapshots():
    p = ci.path_from_ticks(DAY, [snap(9, 15, 100.0), snap(9, 30, 103.0), snap(9, 45, 106.0)], 100.0, CFG)
    assert prices_of(sim(p)) == [103.0, 106.0]  # +2% half at the first price beyond (103), +5% rest at 106
    p2 = ci.path_from_ticks(DAY, [snap(9, 15, 100.0), snap(9, 30, 98.0)], 100.0, CFG)
    assert prices_of(sim(p2)) == [98.0]


def test_snapshot_range_comes_from_the_day_high_and_low_at_0930():
    p = ci.path_from_ticks(DAY, [snap(9, 15, 100.0), snap(9, 30, 100.4, 101.0, 99.5), snap(9, 45, 101.8, 101.8, 99.5)], 100.0, CFG)
    assert (p.range_high, p.range_low) == (101.0, 99.5)
    r = sim(p, "C")
    assert r["status"] == "traded" and r["entry"] == 101.8 and r["approx"] is True


def test_snapshot_exit_uses_the_1515_watch_and_a_missing_one_is_approximate():
    p = ci.path_from_ticks(DAY, [snap(9, 15, 100.0), snap(15, 15, 101.0)], 100.0, CFG)
    r = sim(p)
    assert prices_of(r) == [101.0] and r["legs"][0]["reason"] == "time"
    p2 = ci.path_from_ticks(DAY, [snap(9, 15, 100.0), snap(11, 0, 100.5)], 100.0, CFG)  # the watch stopped at 11:00
    r2 = sim(p2)
    assert prices_of(r2) == [100.5] and r2["approx"] is True


def test_no_prices_is_no_data_not_a_trade():
    assert sim(None)["status"] == "no_data" and ci.simulate(None, "OPEN", CFG, CCFG)["status"] == "no_data"


def test_incomplete_minute_bars_are_not_used():
    d = day_bars({})
    short = nm.Day(d.m[:100], d.o[:100], d.h[:100], d.l[:100], d.c[:100], d.v[:100], 1)  # the feed stopped at 10:55
    assert ci.path_from_bars(DAY, short, CFG) is None


# ----------------------------------------------------------------------------- the list (database)
def weekdays_before(day: dt.date, n: int) -> list[dt.date]:
    out, d = [], day - dt.timedelta(days=1)
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= dt.timedelta(days=1)
    return sorted(out)


def instrument(conn, sym, name=None):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type, name) VALUES ('IN',%s,'EQ','INR','Stock',%s)", (sym, name or sym))
    return conn.execute("SELECT id FROM instruments WHERE market = 'IN' AND symbol = %s", (sym,)).fetchone()[0]


def px(conn, iid, rows: dict, volume=1_000_000):
    for d, price in rows.items():
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, volume, source) VALUES (%s,%s,%s,%s,%s,%s,%s,'test')",
                     (d, iid, price, price, price, price, volume))


@pytest.fixture
def market(conn):
    """Forty liquid stocks S00..S39 (S39 the most traded) in IN_LIQ, with a month of prices before DAY."""
    days = weekdays_before(DAY, 25)
    ids = {}
    for i in range(40):
        sym = f"S{i:02d}"
        ids[sym] = instrument(conn, sym)
        px(conn, ids[sym], {d: 100.0 for d in days}, volume=(i + 1) * 100_000)
        conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES ('IN_LIQ', %s, %s, %s, 1e9)", (days[-1], ids[sym], 40 - i))
    conn.commit()
    conn.ids = ids
    return conn


def row(sym, bucket, liq, **kw):
    return {"symbol": sym, "bucket": bucket, "liq": liq, "direction": 1, "news_id": f"n-{sym}", "type": "order_win", "amount": Decimal("488.0"), "amount_unit": "INR_cr",
            "headline": f"{sym} wins an order", "evaluator": {"computed": True, "verdict": "green", "mark": 70.0}} | kw


def card():
    return {"market": "IN", "target": DAY.isoformat(), "generated_at": "2026-12-03T03:10:00+00:00", "last_session": "2026-12-02", "rows": [
        row("S39", "transformational", 1.0), row("S38", "large", 0.97), row("S37", "meaningful", 0.95), row("S36", "small", 0.9), row("S35", "unsized", 0.9),
        row("S34", "meaningful", 0.85, evaluator={"computed": True, "verdict": "red", "mark": 20.0}), row("S33", "large", 0.8, direction=-1),
        row("S32", "large", 0.75), row("S31", "meaningful", 0.7), row("S30", "meaningful", 0.65), row("S29", "meaningful", 0.6),
        row("S10", "large", 0.26)],
        "moved": [row("S37", "meaningful", 0.95, timing="market_hours")]}


def marks_green_except_low(conn, market, symbols, as_of):
    """Evaluator stub: red for S20..S22, green for everyone else."""
    return {s: {"computed": True, "verdict": "red" if s in ("S20", "S21", "S22") else "green", "mark": 20.0 if s in ("S20", "S21", "S22") else 70.0} for s in symbols}


def test_the_card_is_stored_at_0840_and_read_back_by_the_freeze(market):
    news_catalyst.store_card(market, "IN", card())
    got = ci.stored_card(market, DAY)
    assert got["target"] == "2026-12-03" and got["rows"][0]["amount"] == 488.0  # a Decimal in the card is stored as a number


def test_picks_follow_the_rule_top5_meaningful_up_not_moved_not_red_liquid():
    picks, skipped = ci.select_picks(card(), CFG)
    assert [r["symbol"] for r in picks] == ["S39", "S38", "S35", "S32", "S31"]   # S35 is unsized with positive news: allowed
    why = {s["symbol"]: s["why"] for s in skipped}
    assert "already moved" in why["S37"] and "below meaningful" in why["S36"] and "S35" not in why
    assert "Evaluator risk red" in why["S34"] and "negative news" in why["S33"]
    assert "beyond the top 5" in why["S29"] and "liquidity" in why["S10"]


def unsized_card(direction=1):
    return {"rows": [row("U1", "unsized", 0.9, direction=direction, amount=None, amount_unit=None), row("U2", "small", 0.9)], "moved": []}


def test_a_positive_unsized_catalyst_is_picked_and_a_sized_small_one_still_is_not():
    picks, skipped = ci.select_picks(unsized_card(), CFG)
    assert [r["symbol"] for r in picks] == ["U1"] and "small is below meaningful" in skipped[0]["why"]


def test_an_unsized_catalyst_with_no_clear_direction_is_skipped_with_its_own_reason():
    picks, skipped = ci.select_picks(unsized_card(direction=0), CFG)
    assert picks == [] and skipped[0]["why"] == "unsized and not clearly positive"
    picks, skipped = ci.select_picks(unsized_card(direction=-1), CFG)
    assert picks == [] and "negative news" in skipped[0]["why"]


def test_with_allow_unsized_off_the_old_rule_returns():
    off = {**CFG, "list": {**CFG["list"], "allow_unsized": False}}
    picks, skipped = ci.select_picks(unsized_card(), off)
    assert picks == [] and skipped[0]["why"] == "unsized"
    assert [r["symbol"] for r in ci.select_picks(card(), off)[0]] == ["S39", "S38", "S32", "S31", "S30"]


def test_the_telegram_list_marks_an_unsized_pick():
    picks, _ = ci.select_picks(unsized_card(), CFG)
    assert "U1" in ci.list_text(DAY, "x", picks, [], "card_0840", CFG) and "(amount not stated)" in ci.list_text(DAY, "x", picks, [], "card_0840", CFG)


def test_unknown_evaluator_is_not_red_and_unknown_liquidity_is_skipped():
    c = {"rows": [row("A", "large", 0.9, evaluator={"computed": False, "verdict": None, "mark": None}), row("B", "large", None)], "moved": []}
    picks, skipped = ci.select_picks(c, CFG)
    assert [r["symbol"] for r in picks] == ["A"] and "liquidity unknown" in skipped[0]["why"]


def test_freeze_saves_the_list_with_a_control_of_the_same_rule_and_tells_telegram(market):
    news_catalyst.store_card(market, "IN", card())
    sent = []
    r = ci.freeze(market, DAY, now=dt.datetime(2026, 12, 3, 3, 40, tzinfo=dt.UTC), send=lambda t: sent.append(t) or True, marks_fn=marks_green_except_low)
    assert r["picks"] == ["S39", "S38", "S35", "S32", "S31"] and r["source"] == "card_0840" and r["label"] == "catalyst-intraday 2026-12-03"
    ctl = r["control"]
    assert len(ctl) == 5 and not set(ctl) & ({p for p in r["picks"]} | {x["symbol"] for x in card()["rows"]})  # no catalyst stock in the control
    assert set(ctl) <= {f"S{i}" for i in range(23, 29)}  # liquid enough (percentile >= 0.5) and not Evaluator red (S20..S22 are)
    assert r["sent"] and len(sent) == 1 and "catalyst-intraday 2026-12-03" in sent[0] and "S39" in sent[0] and "never orders" in sent[0] and "Control" in sent[0]
    assert market.execute("SELECT count(*) FILTER (WHERE kind = 'pick'), count(*) FILTER (WHERE kind = 'control') FROM catalyst_intraday_picks").fetchone() == (5, 5)
    assert market.execute("SELECT telegram_list_at IS NOT NULL, source FROM catalyst_intraday_lists").fetchone() == (True, "card_0840")
    # the same day draws the same control
    again = ci.draw_control(market, DAY, card(), [row(s, "large", 1) for s in r["picks"]], CFG, None, marks_green_except_low)
    assert [c["symbol"] for c in again] == ctl


def test_a_frozen_list_never_changes(market):
    news_catalyst.store_card(market, "IN", card())
    ci.freeze(market, DAY, send=lambda t: True, marks_fn=marks_green_except_low)
    sent = []
    assert ci.freeze(market, DAY, send=lambda t: sent.append(t), marks_fn=marks_green_except_low)["skipped"] == "already frozen" and not sent
    with pytest.raises(Exception, match="point in time"):
        market.execute("UPDATE catalyst_intraday_picks SET symbol = 'X' WHERE rank = 1")
    market.rollback()


def test_no_list_on_a_weekend_and_an_empty_card_freezes_an_empty_list(market):
    assert ci.freeze(market, dt.date(2026, 12, 5), send=lambda t: True)["skipped"] == "not a session"
    r = ci.freeze(market, DAY, send=lambda t: True)  # no stored card: rebuilt from the news items (none)
    assert r["source"] == "rebuilt" and r["picks"] == [] and r["control"] == []
    assert market.execute("SELECT count(*) FROM catalyst_intraday_picks").fetchone()[0] == 0


def test_frozen_stocks_feed_the_live_scope(market):
    news_catalyst.store_card(market, "IN", card())
    r = ci.freeze(market, DAY, send=lambda t: True, marks_fn=marks_green_except_low)
    from jineeei.groww import live

    got = live._catalyst_intraday(market, dt.datetime(2026, 12, 3, 4, 0, tzinfo=dt.UTC))
    assert set(got) == set(r["picks"]) | set(r["control"]) and ci.frozen_symbols(market, DAY) == got


# ----------------------------------------------------------------------------- scoring a day
def frozen(market):
    news_catalyst.store_card(market, "IN", card())
    return ci.freeze(market, DAY, send=lambda t: True, marks_fn=marks_green_except_low)


def test_snapshots_are_stored_by_the_watch_during_the_session_only(market):
    r = frozen(market)
    sym = r["picks"][0]
    pts = [["09:15", 100.0, 0], ["09:20", 101.0, 0], ["09:29", 99.6, 0]]
    stored = ci.snapshot(market, dt.datetime(2026, 12, 3, 4, 0, tzinfo=dt.UTC), fetch=lambda s: pts if s == sym else [])  # 09:30 IST
    assert stored["stored"] == 1
    assert market.execute("SELECT price, day_high, day_low FROM catalyst_intraday_ticks WHERE symbol = %s", (sym,)).fetchone() == (99.6, 101.0, 99.6)
    assert ci.snapshot(market, dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.UTC), fetch=lambda s: pts).get("closed")  # 17:30 IST


def at_utc(hh, mm):
    return (dt.datetime.combine(DAY, dt.time(hh, mm), tzinfo=IST)).astimezone(dt.UTC)


def test_a_day_scored_from_snapshots_is_approx_and_the_result_is_told_once(market):
    r = frozen(market)
    sym = r["picks"][0]
    px(market, market.ids[sym], {DAY: 100.0})  # the daily bar's open: the real first trade price
    for hh, mm, price, hi, lo in ((9, 15, 100.0, None, None), (9, 30, 100.5, 101.0, 99.8), (9, 45, 96.0, None, None), (15, 15, 97.0, None, None)):
        ci.snapshot(market, at_utc(hh, mm), fetch=lambda s, price=price, hi=hi, lo=lo: [["09:15", hi or price, 0], ["09:16", lo or price, 0], ["09:17", price, 0]] if s == sym else [])
    market.commit()
    told = []
    out = ci.score_day(market, DAY, send=lambda t: told.append(t) or True)
    assert out["snapshots"] == 1 and out["no_data"] == 9 and out["sent"] is True and len(told) == 1
    a = market.execute("SELECT status, approx, source, exit_reason, entry, ret FROM catalyst_intraday_trades WHERE symbol = %s AND variant = 'A'", (sym,)).fetchone()
    assert a[:5] == ("traded", True, "snapshots", "stop", 100.0) and a[5] < -0.03  # filled at the 96.0 seen, not at 99.0
    assert market.execute("SELECT status FROM catalyst_intraday_trades WHERE symbol = %s AND variant = 'C'", (sym,)).fetchone()[0] == "no_trade"
    assert market.execute("SELECT count(*) FROM catalyst_intraday_trades WHERE status = 'no_data'").fetchone()[0] == 9 * 4
    assert "catalyst-intraday 2026-12-03" in told[0] and "picks A -4." in told[0] and "approx" in told[0] and "After costs" in told[0]
    again = ci.score_day(market, DAY, send=lambda t: told.append(t) or True)
    assert "sent" not in again and len(told) == 1  # one line per day


def bars_into(conn, sym, over, base=100.0):
    d = day_bars(over, base)
    for k in range(len(d.m)):
        ts = dt.datetime.combine(DAY, dt.time(9, 15), tzinfo=IST) + dt.timedelta(minutes=int(d.m[k]))
        conn.execute("INSERT INTO bars_1m (market, symbol, ts, open, high, low, close, volume) VALUES ('IN',%s,%s,%s,%s,%s,%s,1000)", (sym, ts, d.o[k], d.h[k], d.l[k], d.c[k]))
    conn.commit()


def test_minute_bars_replace_the_snapshot_scoring_when_they_arrive(market):
    r = frozen(market)
    sym = r["picks"][0]
    px(market, market.ids[sym], {DAY: 100.0})
    ci.snapshot(market, at_utc(9, 30), fetch=lambda s: [["09:15", 100.0, 0], ["09:29", 100.4, 0]] if s == sym else [])
    ci.score_day(market, DAY, send=lambda t: True)
    assert market.execute("SELECT source FROM catalyst_intraday_trades WHERE symbol = %s AND variant = 'A'", (sym,)).fetchone()[0] == "snapshots"
    bars_into(market, sym, {30: (100, 102.5, 100, 102.0), 60: (102.0, 105.5, 102.0, 105.0)})
    out = ci.score_day(market, DAY, send=lambda t: True)
    assert out["bars"] == 1
    t = market.execute("SELECT source, approx, exit_reason, hit2, hit5, qty, net FROM catalyst_intraday_trades WHERE symbol = %s AND variant = 'A'", (sym,)).fetchone()
    assert t[:6] == ("bars", False, "tp2", True, True, 50) and t[6] > 150
    # the control is simulated with the same rule and the same variants as the picks
    ctl = r["control"][0]
    bars_into(market, ctl, {40: (100, 100, 98.5, 99.5)})
    ci.score_day(market, DAY, send=lambda t: True)
    assert market.execute("SELECT variant, exit_reason FROM catalyst_intraday_trades WHERE symbol = %s AND kind = 'control' ORDER BY variant", (ctl,)).fetchall() == [
        ("A", "stop"), ("B", "time"), ("C", None), ("OPEN", "time")]  # C: no break of the first 15 minutes, no trade


def test_record_shows_each_variant_hit_rates_stopped_average_median_worst_day_and_profit(market):
    r = frozen(market)
    sym = r["picks"][0]
    bars_into(market, sym, {30: (100, 102.5, 100, 102.0), 60: (102.0, 105.5, 102.0, 105.0)})
    ci.score_day(market, DAY, send=lambda t: True)
    rec = ci.record(market)
    a, b, op = rec["groups"]["pick"]["A"], rec["groups"]["pick"]["B"], rec["groups"]["pick"]["OPEN"]
    assert a["trades"] == 1 and a["hit2"] == 1.0 and a["hit5"] == 1.0 and a["stopped"] == 0.0 and a["profit"] > 150
    assert a["avg"] == a["median"] == pytest.approx(a["profit"] / 5000) and a["worst_day"] == a["avg"] and a["worst_day_date"] == "2026-12-03"
    assert b["trades"] == 1 and op["trades"] == 1 and rec["groups"]["control"]["A"]["trades"] == 0
    assert rec["lists"][0]["label"] == "catalyst-intraday 2026-12-03" and rec["status"] == "experimental"
    assert "Picks A: 1 trades" in ci.record_text(rec) and rec["review"]["variants"]["A"]["verdict"] == "not_yet"
    assert ci.latest_list(market)["stocks"][0]["trades"]["A"]["exit_reason"] == "tp2"


def test_recent_days_can_be_scored_again(market):
    frozen(market)
    got = ci.score_recent(market, 3, send=lambda t: True)
    assert len(got) == 1 and got[0]["day"] == DAY and got[0]["no_data"] == 10


def test_refresh_scores_finished_sessions_again_and_sends_nothing(market):
    r = frozen(market)
    bars_into(market, r["picks"][0], {30: (100, 102.5, 100, 102.0)})
    out = ci.refresh(market, now=dt.datetime.combine(DAY, dt.time(16, 0), tzinfo=IST))
    assert out["scored"] == [str(DAY)] and out["in_progress"] == 0
    assert market.execute("SELECT telegram_eod_at, scored_at IS NOT NULL FROM catalyst_intraday_lists WHERE day = %s", (DAY,)).fetchone() == (None, True)  # no Telegram
    assert ci.latest_list(market)["stocks"][0]["trades"]["A"]["exit_reason"] is not None


def test_refresh_leaves_a_session_in_progress_alone(market):
    frozen(market)
    out = ci.refresh(market, now=dt.datetime.combine(DAY, dt.time(11, 0), tzinfo=IST))
    assert out["scored"] == [] and out["in_progress"] == 1
    assert market.execute("SELECT scored_at FROM catalyst_intraday_lists WHERE day = %s", (DAY,)).fetchone() == (None,)
    nxt = dt.datetime.combine(DAY + dt.timedelta(days=1), dt.time(0, 49), tzinfo=IST)  # after midnight the day before is finished
    assert ci.refresh(market, now=nxt)["scored"] == [str(DAY)]


def test_the_refresh_service_is_india_only_and_returns_the_view(market):
    from jineeei.web import services

    with pytest.raises(services.NoData):
        services.catalyst_intraday_refresh(market, "US")
    with pytest.raises(services.NoData):
        services.catalyst_intraday_refresh(market, "IN")  # no list yet
    frozen(market)
    v = services.catalyst_intraday_refresh(market, "IN")
    assert set(v["refresh"]) == {"scored", "in_progress", "as_of"} and v["latest"]["label"] == "catalyst-intraday 2026-12-03"


def test_the_refresh_button_and_the_folded_recommended_page_are_wired():
    root = Path(__file__).parents[1] / "src/jineeei/web"
    js, srv = (root / "static/app.js").read_text(), (root / "server.py").read_text()
    assert 'id="ci-refresh"' in js and "/api/paper/IN/catalyst-intraday/refresh" in js and "renderCatalystIntraday(root, r)" in js
    assert '"/api/paper/{m}/catalyst-intraday/refresh"' in srv
    assert "function recFoldSections(root)" in js and "  recFoldSections(root);" in js  # every Recommended section starts folded
    assert 'det.open = true' in js and "fold:${key}" in js  # opened only when the owner opened it before


# ----------------------------------------------------------------------------- the review at 30 trades
def planted(n, pick_mean, ctl_mean, base_mean, variant="A", seed=1, start=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(start, start + n):
        d, s = dt.date(2026, 1, 1) + dt.timedelta(days=i), f"P{i}"
        out.append({"day": d, "symbol": s, "kind": "pick", "variant": variant, "status": "traded", "ret": float(pick_mean + rng.normal(0, 0.004))})
        out.append({"day": d, "symbol": s, "kind": "pick", "variant": "OPEN", "status": "traded", "ret": float(base_mean + rng.normal(0, 0.004))})
        out.append({"day": d, "symbol": f"C{i}", "kind": "control", "variant": variant, "status": "traded", "ret": float(ctl_mean + rng.normal(0, 0.004))})
    return out


def test_the_review_splits_sized_from_unsized_picks():
    tr = planted(40, 0.01, 0.0, 0.0)
    for r in tr:
        if r["kind"] == "pick":
            r["bucket"] = "unsized" if int(r["symbol"][1:]) % 4 == 0 else "large"
    s = ci.review(None, CFG, tr)["variants"]["A"]["split"]
    assert s["unsized"]["trades"] == 10 and s["sized"]["trades"] == 30 and s["unsized"]["avg"] is not None
    short = ci.review(None, CFG, planted(3, 0.01, 0.0, 0.0))["variants"]["A"]
    assert short["verdict"] == "not_yet" and short["split"]["sized"]["trades"] == 3 and short["split"]["unsized"]["avg"] is None


def test_review_waits_for_30_trades_per_variant():
    r = ci.review(None, CFG, planted(29, 0.01, 0.0, 0.0))
    assert r["variants"]["A"]["verdict"] == "not_yet" and "29 of 30" in r["variants"]["A"]["text"] and "Not yet" in r["proposal"]
    assert r["lane_status"] == "experimental"


def test_review_proposes_the_variant_that_beats_the_control_and_the_baseline():
    r = ci.review(None, CFG, planted(40, 0.012, 0.0, 0.0) + planted(35, 0.0005, 0.0, 0.0, variant="B", seed=3, start=1000))
    assert r["variants"]["A"]["verdict"] == "beats_both" and r["variants"]["A"]["vs_control"]["lo"] > 0 and r["variants"]["A"]["vs_baseline"]["lo"] > 0
    assert r["proposal"].startswith("Variant A") and "Your decision" in r["proposal"] and "experimental" in r["proposal"]
    assert r["variants"]["C"]["verdict"] == "not_yet"


def test_review_says_so_when_nothing_beats_both():
    r = ci.review(None, CFG, planted(40, 0.012, 0.0, 0.015))  # beats the control, not buying the open
    assert r["variants"]["A"]["verdict"] == "beats_control" and "No variant beats both" in r["proposal"]
    r2 = ci.review(None, CFG, planted(40, 0.0, 0.0, 0.0, seed=5))
    assert r2["variants"]["A"]["verdict"] == "no_better"


def test_the_review_never_changes_a_lane_status():
    lanes = tomllib.loads((Path(__file__).parents[1] / "config" / "lanes.toml").read_text())
    lane = next(x for x in lanes["lane"] if x["key"] == "news:intraday")
    assert "status" not in lane["IN"]  # the registry default: experimental
    assert lanes["status"]["default"] == "experimental"
    assert ci.review(None, CFG, planted(40, 0.02, 0.0, 0.0))["lane_status"] == "experimental"


# ----------------------------------------------------------------------------- the page, the commands, the schedule
def test_the_paper_test_page_view(market):
    from jineeei.web import services

    with pytest.raises(services.NoData):
        services.catalyst_intraday_view(market, "IN")
    with pytest.raises(services.NoData):
        services.catalyst_intraday_view(market, "US")
    r = frozen(market)
    bars_into(market, r["picks"][0], {30: (100, 102.5, 100, 102.0)})
    ci.score_day(market, DAY, send=lambda t: True)
    v = services.catalyst_intraday_view(market, "IN")
    assert v["groups"]["pick"]["A"]["trades"] == 1 and v["latest"]["label"] == "catalyst-intraday 2026-12-03" and v["review"]["lane_status"] == "experimental"
    assert set(v["variants"]) == {"A", "B", "C", "OPEN"}


def test_the_page_section_is_wired_into_paper_test():
    js = (Path(__file__).parents[1] / "src/jineeei/web/static/app.js").read_text()
    assert "/api/paper/IN/catalyst-intraday" in js and "renderCatalystIntraday($(\"#ci-root\"))" in js
    for word in ("Hit +2%", "Hit +5%", "Stopped", "Avg after costs", "Median", "Worst day", "Profit", "Review at"):
        assert word in js
    srv = (Path(__file__).parents[1] / "src/jineeei/web/server.py").read_text()
    assert '"/api/paper/{m}/catalyst-intraday"' in srv


def test_commands_timers_and_schedule_health_are_registered():
    from jineeei import cli, schedule_health

    p = cli.build_parser()
    assert p.parse_args(["catalyst-intraday-freeze", "--day", "2026-12-03", "--no-notify"]).day == DAY
    assert p.parse_args(["catalyst-intraday-score", "--days", "3"]).days == 3
    assert p.parse_args(["catalyst-intraday-record"]).days is None
    root = Path(__file__).parents[1]
    for name, hhmm in (("freeze", "09:10"), ("score", "15:50")):
        unit = (root / "deploy/systemd" / f"jineeei-catalyst-intraday-{name}-in.timer").read_text()
        assert f"OnCalendar=Mon..Fri {hhmm} Asia/Kolkata" in unit
        assert f"catalyst-intraday-{name} --market IN" in (root / "deploy/systemd" / f"jineeei-catalyst-intraday-{name}-in.service").read_text()
        assert f"jineeei-catalyst-intraday-{name}-in.timer" in (root / "scripts/update.sh").read_text()
    health = schedule_health.load_config()
    assert "catalyst-intraday-freeze-in" in health["jobs"] and "catalyst-intraday-score-in" in health["jobs"]
    assert cli._job_name(p.parse_args(["catalyst-intraday-score"])) == "catalyst-intraday-score-in"
