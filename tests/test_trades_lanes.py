# ruff: noqa: F811
"""Focus plan step 2: a Trades buy day takes only the allowed lanes (default trusted) and never a Late stock; the list is
not filled up with untested picks; what is left out stays on paper (shadows follow the research list) and in the record;
Telegram and the buy-day screen data say the same. The old trades tests open the filters in their fixture; these use the
shipped defaults."""

import datetime as dt

import pytest
from test_lanes import BEFORE_OPEN, BUY, pool_add
from test_recommended_stage import plant_late
from test_trades import (  # noqa: F401  (fixtures)
    CLOSE,
    SYMS,
    UTC,
    acct,
    fixed_clock,
    mkt,
    no_diversify,
    put_eval,
    put_run,
)

from jineeei.research import lanes, trade_messages, trade_record, trades

D = dt.date


@pytest.fixture
def strict(acct, mkt):
    """The shipped defaults: trusted lanes only, Late excluded; the first stock comes from a trusted rule."""
    trades.update_account(mkt, "IN", {"slot_size": 100000, "lanes_allowed": ["trusted"], "exclude_stages": ["late"]})
    pool_add(mkt, SYMS[0], "algo", "momentum")  # trusted in India
    return mkt


@pytest.fixture
def past(acct, mkt):
    """Like the trade-record tests: signal Fri 9 Oct, buy Mon 12 Oct, prices run on to 16 Oct so the shadows can be replayed."""
    sig, buy, before = D(2026, 10, 9), D(2026, 10, 12), dt.datetime(2026, 10, 11, 8, 0, tzinfo=UTC)
    trades.update_account(mkt, "IN", {"slot_size": 100000, "lanes_allowed": ["trusted"], "exclude_stages": ["late"]})
    at_ = dt.datetime(2026, 10, 9, 14, 0, tzinfo=UTC)
    put_run(mkt, as_of=sig, at=at_)
    for s_ in SYMS:
        put_eval(mkt, s_, as_of=sig, at=at_)
    mkt.execute("INSERT INTO recommended_pool (market, symbol, source, detail, added_on, rank, created_at) VALUES ('IN',%s,'algo','momentum',%s,1,%s)",
                (SYMS[0], sig, at_))  # fmt: skip
    mkt.commit()
    return trades.build_buy_day(mkt, "IN", buy, now=before), buy, before


def test_defaults_are_trusted_only_and_no_late():
    d = trades.default_settings()
    assert d["lanes_allowed"] == ["trusted"] and d["exclude_stages"] == ["late"]


def test_only_trusted_lanes_make_the_list_and_the_others_say_why(strict):
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert [c["symbol"] for c in day["top"]] == [SYMS[0]]  # not filled up to 5 with untested picks
    left = [c for c in day["candidates"] if c["symbol"] != SYMS[0]]
    assert left and all(c["excluded_kind"] == "lane" and "Trades takes trusted only" in c["excluded"] for c in left)
    assert day["buys_wanted"] == 3 and day["lanes_allowed"] == ["trusted"]
    assert day["buys"] == 1  # up to three, but only one qualifies


def test_opening_a_status_brings_those_lanes_back(strict):
    trades.update_account(strict, "IN", {"lanes_allowed": ["trusted", "lead", "experimental"]})
    strict.commit()
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert len(day["top"]) == 5 and day["top"][0]["symbol"] == SYMS[0]
    # a failed lane is only taken when it is named
    pool_add(strict, SYMS[7], "movers", "reversal_dip")
    again = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)  # a rebuild before the lock
    assert all(c["lanes"]["status"] != "failed" for c in again["top"])


def test_a_stock_that_is_two_lanes_counts_as_the_better_one(strict):
    pool_add(strict, SYMS[1], "movers", "reversal_dip")  # failed
    pool_add(strict, SYMS[1], "algo", "post_event")  # trusted
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert {c["symbol"] for c in day["top"]} == {SYMS[0], SYMS[1]}


def test_a_late_stock_is_left_out_even_in_a_trusted_lane(strict):
    plant_late(strict, SYMS[0], CLOSE)
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert day["top"] == []
    late = next(c for c in day["candidates"] if c["symbol"] == SYMS[0])
    assert late["excluded_kind"] == "stage" and "Late" in late["excluded"]
    trades.update_account(strict, "IN", {"exclude_stages": []})  # the owner's setting, not code, decides
    strict.commit()
    other = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)  # a rebuild before the lock
    assert [c["symbol"] for c in other["top"]] == [SYMS[0]]


def test_a_falling_stock_is_left_out_unless_config_allows_it(strict, monkeypatch):
    plant_late(strict, SYMS[0], CLOSE, step=0.94)  # five sessions of -6%: a -27% week
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert day["top"] == []
    f = next(c for c in day["candidates"] if c["symbol"] == SYMS[0])
    assert f["timing"]["stage"] == "falling" and f["excluded_kind"] == "stage" and "Falling" in f["excluded"] and "falling knife" in f["excluded"]
    trades.update_account(strict, "IN", {"exclude_stages": []})  # the account list is empty, config still keeps the knife out
    strict.commit()
    assert trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)["top"] == []
    real = trades.load_config
    monkeypatch.setattr(trades, "load_config", lambda: {**real(), "buy_day": {**real()["buy_day"], "allow_falling": True}})
    other = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert [c["symbol"] for c in other["top"]] == [SYMS[0]]
    assert trades.load_config()["buy_day"]["allow_falling"] is True and real()["buy_day"]["allow_falling"] is False  # the shipped default


def test_a_rebound_stock_is_not_kept_out_by_the_falling_rule(strict):
    plant_late(strict, SYMS[0], CLOSE, step=0.94)
    px = float(strict.execute("SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.symbol = %s AND o.trade_date = %s",
                              (SYMS[0], CLOSE)).fetchone()[0])  # fmt: skip
    strict.execute("UPDATE ohlcv_daily SET close = %s, high = %s WHERE trade_date = %s AND instrument_id IN (SELECT id FROM instruments WHERE symbol = %s AND market = 'IN')",
                   (round(px / 0.94 * 1.06, 2), round(px / 0.94 * 1.06, 2), CLOSE, SYMS[0]))  # +6% on the day before's close  # fmt: skip
    strict.commit()
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    c = next(c for c in day["candidates"] if c["symbol"] == SYMS[0])
    assert c["timing"]["stage"] == "rebound" and [x["symbol"] for x in day["top"]] == [SYMS[0]]


def test_settings_are_validated(strict):
    with pytest.raises(trades.Invalid):
        trades.update_account(strict, "IN", {"lanes_allowed": []})
    with pytest.raises(trades.Invalid):
        trades.update_account(strict, "IN", {"lanes_allowed": ["sure thing"]})
    with pytest.raises(trades.Invalid):
        trades.update_account(strict, "IN", {"exclude_stages": "late"})


def test_a_frozen_list_ignores_a_later_change_of_settings(strict):
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    trades.update_account(strict, "IN", {"lanes_allowed": ["trusted", "experimental"]})
    strict.commit()
    again = trades.buy_day_view(strict, "IN", day["id"], now=BEFORE_OPEN)
    assert [c["symbol"] for c in again["top"]] == [SYMS[0]]


def test_the_shadows_follow_the_research_list_so_left_out_picks_stay_tracked(past, mkt):
    day, buy, before = past
    assert len(day["top"]) == 1 and len(day["research_top"]) == 5
    assert SYMS[0] in {c["symbol"] for c in day["research_top"]}
    trade_record.update(mkt, "IN", now=before)
    k = trade_record.shadow_key(buy, trade_record.MAIN)
    saved = {r[0] for r in mkt.execute(
        "SELECT symbol FROM paper_picks WHERE market = 'IN' AND list_key = %s AND kind = 'algo'", (k,))}  # fmt: skip
    assert saved == {c["symbol"] for c in day["research_top"]}
    trade_record._MEMO.clear()
    main = [x for x in trade_record._runs(mkt, "IN")["shadow"] if x["kind"] == trade_record.MAIN]
    assert {x["symbol"] for x in main if x["left_out"]} == saved - {SYMS[0]}
    assert not any(x["left_out"] for x in main if x["symbol"] == SYMS[0])


def test_the_record_has_a_row_for_what_the_rules_left_out(past, mkt):
    day, _, before = past
    trade_record.update(mkt, "IN", now=before)
    trades.choose_buys(mkt, "IN", day["id"], [SYMS[0]], now=before)
    trade_record._MEMO.clear()
    rec = trade_record.record(mkt, "IN")
    row = next(r for r in rec["rows"] if r["label"].startswith("Left out by lane"))
    assert row["n"] + row["open"] == 4  # the four research picks the rules kept off the buy list
    skipped = next(r for r in rec["rows"] if "kipped" in r["label"])
    assert skipped["n"] + skipped["open"] == 0  # none of them counted as the owner's own choice


def test_telegram_names_the_lane_and_says_when_fewer_than_three_qualify(strict):
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    text = trade_messages.buy_day_text(strict, "IN", day)
    assert "Only 1 of the Recommended picks qualify" in text and "not filled up with untested picks" in text
    assert "Lane: Trusted" in text and SYMS[0] in text
    assert "Left out:" in text and "not allowed" in text
    for s in SYMS[1:5]:
        assert s not in text.split("Left out:")[0]


def test_telegram_is_plain_when_enough_qualify(strict):
    trades.update_account(strict, "IN", {"lanes_allowed": ["trusted", "experimental"]})
    strict.commit()
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    text = trade_messages.buy_day_text(strict, "IN", day)
    # (a synthetic stock that is Falling at this close is left out by the stage rule; no lane is, and five still qualify)
    assert "Buy up to 3 of these 5" in text and "Only" not in text and "not allowed" not in text


def test_the_registry_decides_what_trusted_means(strict):
    lanes.set_status(strict, "IN:rule:momentum", "experimental", "test")
    day = trades.build_buy_day(strict, "IN", BUY, now=BEFORE_OPEN)
    assert day["top"] == []  # the owner's demotion takes effect on the next list, no code change
    msg = trade_messages.buy_day_text(strict, "IN", day)
    assert "No eligible stock today." in msg
