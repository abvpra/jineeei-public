# ruff: noqa: F811
"""Round 3, Part B: the fixes seen live on 7 Dec. One token definition, money as ₹/$, Today without fees or new buys, days held in SESSIONS (the unit max hold
uses), the index base at the fill session's close, a label for every lane, and the market-direction forecast back on the weekly chain."""

import datetime as dt
import json

import pytest
from test_manager_book import (  # noqa: F401  (fixtures and helpers)
    CFG,
    SESSIONS,
    SYM,
    book,
    flat,
    order,
    set_bar,
    settle,
)
from test_manager_panel import (  # noqa: F401
    JS,
    needs_node,
    node,
    panel_api,
    rapi,
    sections,
    settled,
)
from test_trades import acct, fixed_clock, mkt, no_diversify  # noqa: F401  (fixtures)

from jineeei import chains
from jineeei.manager import accounting as A
from jineeei.manager import alerts, brief, engine, panel
from jineeei.manager import progress as P
from jineeei.manager import transcript as T

UTC = dt.UTC
D = dt.date


# ----------------------------------------------------------------------------- B1: one token definition
USAGE = {"input_tokens": 14, "output_tokens": 3450, "cache_read_input_tokens": 160000, "cache_creation_input_tokens": 9150}
TOTAL = 14 + 3450 + 160000 + 9150


def test_tokens_incl_cache_is_one_definition_in_the_done_row_the_diary_and_telegram(monkeypatch):
    ut = T.usage_totals({"result": {"usage": USAGE}})
    assert T.tokens_total(ut["tokens_in"], ut["tokens_out"], ut["tokens_cache"]) == TOTAL
    split = T.tokens_split(ut["tokens_in"], ut["tokens_out"], ut["tokens_cache"])
    assert split == "14 in + 3,450 out + 169,150 cache"
    done = P._done_step({"type": "result", "subtype": "success", "num_turns": 9, "usage": USAGE, "total_cost_usd": 1.2, "duration_ms": 90000}, {"searches": 3, "pct": 90, "brief": {"read": [1], "n": 1}})
    assert f"{TOTAL:,} tokens (incl. cache)" in done["detail"] and done["tip"] == "tokens (incl. cache) = " + split
    sent = []
    monkeypatch.setattr(alerts, "send", lambda text, *a, **k: sent.append(text) or True)
    alerts.run_summary("IN", 4, "done", None, 1, 0, 9, TOTAL, 90.0, 1.2, tokens_split=split)
    assert f"{TOTAL:,} tokens (incl. cache: {split})" in sent[0]


@needs_node
def test_the_page_shows_the_same_total_with_the_split_in_a_tooltip(tmp_path):
    run = {"id": 4, "started_at": "2026-12-07T04:00:00+00:00", "trigger": "manual", "status": "done", "orders": [], "denied_tools": [], "duration_s": 90, "turns": 9, "searches": 3,
           "tokens_in": 14, "tokens_out": 3450, "tokens_cache": 169150, "cost_usd": 1.2, "accepted": 0, "rejected": 0, "simulated": False}
    card = node(tmp_path, {"runs": [run]}, "jtRuns('IN', d)")
    html = card["body"]
    assert 'title="14 in + 3,450 out + 169,150 cache"' in html and "Tokens (incl. cache)" in html
    assert "172.6K" in html or "172,614" in html or "173K" in html  # in + out + cache, the same total as the Done row and Telegram


# ----------------------------------------------------------------------------- B2: money in order rows
def test_order_rows_write_rupees_and_dollars_not_currency_codes():
    assert P.money_text(9000, "INR") == "₹9,000" and P.money_text(900, "USD") == "$900"
    assert P.money_text(1234567, "INR") == "₹12,34,567" and P.money_text(1234567, "USD") == "$1,234,567"
    assert "INR" not in P.money_text(41092.8, "INR")


# ----------------------------------------------------------------------------- B4: days held in sessions
def test_sessions_between_counts_sessions_not_calendar_days(book):
    s = A.Sessions(book, "IN", D(2026, 10, 5), D(2026, 10, 16))
    assert s.between(D(2026, 10, 9), D(2026, 10, 12)) == 1  # Friday fill, Monday: one session, three calendar days
    assert s.between(D(2026, 10, 9), D(2026, 10, 9)) == 0 and s.between(D(2026, 10, 12), D(2026, 10, 9)) == 0
    assert s.between(D(2026, 10, 5), D(2026, 10, 9)) == 4


def test_a_friday_fill_seen_on_monday_before_the_close_is_held_zero_sessions(book, monkeypatch):
    from jineeei.research import paper

    monkeypatch.setattr(paper, "last_session", lambda conn, market: SESSIONS[4])  # the last stored close is still Friday's
    order(book, money=10000.0, now=dt.datetime(2026, 10, 8, 20, 0, tzinfo=UTC))  # after Thursday's close: fills Friday 9 Oct at the open
    settle(book, SESSIONS[4])
    a = A.account(book, "IN", D(2026, 10, 12), "manager", CFG)  # "Monday, before the open": the last stored close is still Friday's
    h = a.holdings[SYM]
    assert h.opened_on == SESSIONS[4] and h.days_held == 0  # calendar days would say 3
    monkeypatch.setattr(paper, "last_session", lambda conn, market: D(2026, 10, 12))  # after Monday's close it is one session
    assert A.account(book, "IN", D(2026, 10, 12), "manager", CFG).holdings[SYM].days_held == 1


def test_max_hold_counts_sessions_and_exits_at_session_twenty():
    plan = {"max_hold_days": 20, "opened_on": D(2026, 10, 9), "stop_px": None, "target_px": None}
    bar = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}
    friday_20 = D(2026, 11, 6)  # 20 weekdays after Fri 9 Oct
    assert engine.exit_for(plan, bar, D(2026, 11, 5)) is None  # 19 sessions (28 calendar days would have exited long ago at "20")
    assert engine.exit_for(plan, bar, friday_20) == ("max_hold", 100.5)
    assert engine.exit_for(plan, bar, D(2026, 10, 29)) is None  # 20 CALENDAR days after the fill is only 14 sessions
    assert engine.exit_for(plan, bar, D(2026, 10, 29), held=lambda a, b: 20) == ("max_hold", 100.5)  # the engine passes the calendar-aware counter


def test_telegram_names_the_hold_unit_as_sessions(monkeypatch):
    sent = []
    monkeypatch.setattr(alerts, "send", lambda text, *a, **k: sent.append(text) or True)
    alerts.order_placed("IN", {"side": "buy", "symbol": "ABC", "money": 9000, "target": 10, "stop": 5, "max_hold_days": 20, "reason": "r"})
    assert "max hold 20 sessions" in sent[0] and "20d" not in sent[0]


# ----------------------------------------------------------------------------- B3: Today
def test_today_leaves_out_a_new_buy_and_its_fees():
    held = {"units": 10, "prev_close": 100.0, "last_px": 102.0, "opened": "2026-12-01", "close_date": "2026-12-04"}
    new = {"units": 50, "prev_close": 80.0, "last_px": 79.0, "opened": "2026-12-04", "close_date": "2026-12-04"}
    assert panel._today([held]) == (20.0, 2.0)
    assert panel._today([held, new]) == (20.0, 2.0)  # the buy filled on the last close adds nothing, not even its fee
    assert panel._today([new]) == (None, None)  # "no session since the buy"
    assert panel._today([]) == (0.0, None)


@needs_node
def test_the_today_tile_says_no_session_since_the_buy_and_follows_a_live_price(tmp_path):
    h = {"value": 100000, "current_value": 10000, "profit": 0, "profit_pct": 0, "put_in": 100000, "today": {"money": None, "pct": None, "date": "2026-12-04", "note": "no session since the buy"},
         "risk": {"money": 0, "pct": 0}, "settled": True, "as_of": "2026-12-04", "open": 1, "max_open": 5, "waiting": 0, "cash": 90000, "free": 90000, "reserved": 0, "invested": 10000, "fees": 10, "basis": "x"}
    pos = [{"symbol": "AAA", "units": 10, "avg_cost": 1000.0, "last_px": 1000.0, "prev_close": 990.0, "opened": "2026-12-04", "close_date": "2026-12-04", "plan": None}]
    f = node(tmp_path, {"header": h, "positions": pos}, 'jtLiveFigs(d, {})')
    assert f["today"] is None and f["todayNote"] == "no session since the buy" and f["live"] is False
    f2 = node(tmp_path, {"header": h, "positions": pos}, 'jtLiveFigs(d, {AAA: {price: 1010, source: "live"}})')
    assert f2["live"] and round(f2["today"], 2) == 100.0  # live: the move since the last close (Friday's), not since the fill price plus fees


# ----------------------------------------------------------------------------- B5: the index base
def test_the_index_starts_at_zero_percent_on_the_fill_session_and_is_empty_before_it(book, monkeypatch):
    import pandas as pd

    from jineeei.manager import baselines
    from jineeei.research import mybook

    closes = pd.Series([100.0, 101.0, 103.02, 104.0], index=pd.to_datetime([SESSIONS[0], SESSIONS[1], SESSIONS[2], SESSIONS[3]]))
    monkeypatch.setattr(mybook, "index_series", lambda conn, m, name, a, b: closes[(closes.index >= pd.Timestamp(a)) & (closes.index <= pd.Timestamp(b))])
    monkeypatch.setattr(baselines, "index_name", lambda conn, m, cfg: "NIFTY 500")
    lv = baselines.index_levels(book, "IN", SESSIONS[0], SESSIONS[3], CFG, base_day=SESSIONS[1])
    assert lv.index[0] == pd.Timestamp(SESSIONS[1]) and lv.iloc[0] == 100.0  # 0.00% on the fill session: the base is that day's close
    assert round(lv.iloc[1], 2) == round(103.02 / 101.0 * 100, 2)
    only = baselines.index_levels(book, "IN", SESSIONS[0], SESSIONS[1], CFG, base_day=SESSIONS[1])
    assert len(only) == 1 and only.iloc[-1] - 100 == 0  # no later close yet: "NIFTY 500 0.00% from <fill day>", not +0.07%
    old = baselines.index_levels(book, "IN", SESSIONS[1], SESSIONS[3], CFG)  # without a fill the old base (the close before the first day) still applies
    assert round(old.iloc[0], 2) == 101.0


# ----------------------------------------------------------------------------- B6: every lane has a label
@pytest.mark.parametrize("label,key,out", [(None, "IN:rule:mom12_1", "Rule mom12 1"), ("", None, "Unlabelled lane"), ("Eve rally", "IN:eve", "Eve rally"), (None, "US:low_vol", "Low vol")])
def test_a_lane_without_a_label_falls_back_to_a_readable_name(label, key, out):
    market = "US" if str(key).startswith("US:") else "IN"
    assert brief.lane_name(label, key, market) == out


def _walk(x, found):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("lane", "label") and isinstance(v, str):
                found.append(v)
            _walk(v, found)
    elif isinstance(x, list):
        for v in x:
            _walk(v, found)


def test_no_lane_in_the_brief_is_unlabelled(rapi):
    b = brief.build(rapi.conn, "IN", CFG)
    names = []
    _walk(b, names)
    assert all(n.strip() and n.lower() not in ("undefined", "none", "null") for n in names)


# ----------------------------------------------------------------------------- B7: market direction on the schedule
def test_market_direction_is_on_the_weekly_chain_in_schedule_health_and_has_a_button():
    from jineeei import cli, schedule_health
    from jineeei.web import jobs

    assert "market-direction" in chains.WEEKLY_JOBS and chains.WEEKLY_JOBS is cli.WEEKLY_JOBS
    assert "market-direction" in jobs.JOBS and jobs.JOBS["market-direction"]["argv"] == ["market-direction"]
    assert "market-direction" in cli._JOBS  # logged as a job, so Schedule health sees its runs
    cfg = schedule_health.load_config()
    assert "market-direction" in cfg["steps"]["weekly"]["order"] and cfg["studies"]["market-direction"]["job"] == "market-direction"
    assert cfg["studies"]["market-direction"]["stale_days"] < 10  # the brief drops a forecast older than 7 days (forecast_max_age_days), so it must run weekly
    assert json.loads(json.dumps(cfg["steps"]["weekly"]["order"])).count("market-direction") == 1


def test_the_staleness_rule_still_marks_an_old_forecast_stale_and_passes_a_fresh_one(rapi, monkeypatch):
    from jineeei.web import services

    today = dt.date.today()
    monkeypatch.setattr(services, "market_forecast", lambda conn, m: {"as_of": "2026-10-29", "horizons": {}})
    assert brief.build(rapi.conn, "IN", CFG)["market"]["forecast"]["stale"] is True
    fresh = {"as_of": (today - dt.timedelta(days=3)).isoformat(), "horizons": {"5": {"p_up": 0.55}}}
    monkeypatch.setattr(services, "market_forecast", lambda conn, m: dict(fresh))
    assert brief.build(rapi.conn, "IN", CFG)["market"]["forecast"] == fresh
    assert brief._fresh_forecast({"as_of": "2026-10-29"}, CFG, today=dt.date(2026, 12, 7))["note"].startswith("stale:")
