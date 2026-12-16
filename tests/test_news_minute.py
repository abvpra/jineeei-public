"""News catalysts, intraday parts 2-3: the minute-bar rules (opening-range breakout, VWAP hold, buy the open), no look-ahead in the opening range,
costs, the control-pool luck band on planted days, and the live paper watch (entries, once-only messages, stops, the 15:15 exit)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import news_minute as nm
from jineeei.research import news_watch as nw

MC = nm.minute_cfg()
EX = nm.exit_minute(MC)  # 15:15 -> minute 360 after the open
N = 375
IST = nm.IST


def day_from(price, spread=0.0, vol=1000):
    p = np.asarray(price, float)
    m = np.arange(len(p))
    o = np.concatenate([[p[0]], p[:-1]])
    return nm.Day(m, o, np.maximum(o, p) * (1 + spread), np.minimum(o, p) * (1 - spread), p, np.full(len(p), float(vol)), 1)


def slow_open_then_run(run_to=108.0, start=30, flat=100.0):
    """Flat and quiet for the first `start` minutes (a range of about 99.95-100.05), then a straight run up to `run_to` by the close."""
    p = np.empty(N)
    p[:start] = flat + 0.1 * (-1.0) ** np.arange(start)  # 100.1, 99.9, ... : a range of 99.9-100.1
    p[start:] = np.linspace(flat + 0.4, run_to, N - start)
    d = day_from(p)
    set_bar(d, start, flat + 0.2, flat + 0.4, flat + 0.2, flat + 0.4)  # a clean break bar: it never touches the stop
    return d


def set_bar(d, i, o, h, low, c):
    d.o[i], d.h[i], d.l[i], d.c[i] = o, h, low, c


def noise_day(rng, vol=0.0005, drift=0.0):
    p = 100 * np.exp(np.cumsum(rng.normal(drift, vol, N)))
    return day_from(p)


# ----------------------------------------------------------------------------- the rules on one day
def test_buy_the_open_sells_at_1515():
    d = slow_open_then_run()
    r = nm.run_open(d, EX)
    last = nm.last_index(d, EX)
    assert last == EX - 1 and r == pytest.approx(d.c[last] / d.o[0] - 1)


def test_orb_enters_above_the_range_high_stop_at_the_range_low_and_exits_at_1515():
    d = slow_open_then_run()
    r = nm.run_orb(d, EX, 15, None)
    assert r["reason"] == "time" and r["range_high"] == pytest.approx(d.h[:15].max()) and r["range_low"] == pytest.approx(d.l[:15].min())
    assert r["entry"] >= r["range_high"] and r["stop"] == r["range_low"]
    assert r["ret"] == pytest.approx(d.c[EX - 1] / r["entry"] - 1) and r["ret"] > 0.06


def test_orb_target_exits_at_the_target():
    d = slow_open_then_run()
    r = nm.run_orb(d, EX, 15, 0.03)
    assert r["reason"] == "target" and r["ret"] == pytest.approx(0.03)


def test_orb_stop_at_the_range_low_when_the_break_fails():
    p = np.concatenate([np.full(15, 100.0), [100.4], np.linspace(100.4, 98.0, N - 16)])
    d = day_from(p)
    set_bar(d, 15, 100.1, 100.4, 100.1, 100.4)  # a clean break bar that does not touch the stop
    r = nm.run_orb(d, EX, 15, None)
    assert r["reason"] == "stop" and r["idx"] > 15 and r["exit"] == pytest.approx(r["stop"]) and r["ret"] < 0


def test_a_bar_that_touches_stop_and_target_counts_as_stopped():
    p = np.concatenate([np.full(15, 100.0), [100.3], np.full(N - 16, 100.3)])
    d = day_from(p)
    set_bar(d, 15, 100.1, 100.3, 100.1, 100.3)
    d.h[16] = 110.0  # one wild bar: high through the target ...
    d.l[16] = 90.0  # ... and low through the stop
    r = nm.run_orb(d, EX, 15, 0.03)
    assert r["reason"] == "stop"


def test_a_gap_through_the_stop_fills_at_the_open():
    p = np.concatenate([np.full(15, 100.0), [100.4], np.full(5, 100.4), np.full(N - 21, 95.0)])
    d = day_from(p)
    set_bar(d, 15, 100.1, 100.4, 100.1, 100.4)
    set_bar(d, 21, 95.0, 95.1, 94.9, 95.0)  # opens through the stop
    r = nm.run_orb(d, EX, 15, None)
    assert r["reason"] == "stop" and r["exit"] == pytest.approx(95.0)


def test_no_trigger_means_no_trade():
    d = day_from(np.full(N, 100.0))
    assert nm.run_orb(d, EX, 15, None) is None and nm.run_vwap(d, EX, 15) is None


def test_the_opening_range_never_reads_a_bar_after_its_window():
    d = slow_open_then_run()
    base = nm.run_orb(d, EX, 15, None)
    spiked = nm.Day(d.m.copy(), d.o.copy(), d.h.copy(), d.l.copy(), d.c.copy(), d.v.copy(), 1)
    spiked.h[18] = 500.0  # a spike INSIDE minute 16-30 must not become the 15-minute range high
    spiked.l[18] = 1.0
    r = nm.run_orb(spiked, EX, 15, None)
    assert r["range_high"] == pytest.approx(base["range_high"]) and r["range_low"] == pytest.approx(base["range_low"])
    assert r["idx"] >= 15  # and any signal is on a bar after the window


def test_the_signal_does_not_depend_on_anything_after_the_entry_bar():
    d = slow_open_then_run()
    base = nm.run_orb(d, EX, 15, None)
    j = base["idx"] if base["reason"] != "time" else 30
    cut = nm.Day(d.m[: j + 1], d.o[: j + 1], d.h[: j + 1], d.l[: j + 1], d.c[: j + 1], d.v[: j + 1], 1)
    # a day that ends at the entry bar shows the same range and entry (the live watch sees exactly this)
    sig = nm.run_orb(nm.Day(cut.m, cut.o, cut.h, cut.l, cut.c, cut.v, 1), EX, 15, None)
    assert sig["range_high"] == pytest.approx(base["range_high"]) and sig["entry"] == pytest.approx(base["entry"])


def test_range_complete_only_after_its_minutes():
    d = nm.Day(*(a[:10] for a in (slow_open_then_run().m, slow_open_then_run().o, slow_open_then_run().h, slow_open_then_run().l, slow_open_then_run().c, slow_open_then_run().v)), 1)
    assert nm.run_orb(d, EX, 15, None) is None  # only 10 minutes exist: no complete 15-minute range, no entry


def test_vwap_hold_buys_the_next_bar_after_a_close_above_vwap_and_the_open():
    d = slow_open_then_run()
    r = nm.run_vwap(d, EX, 15)
    assert r is not None and r["reason"] == "time" and 100.0 < r["entry"] < 101.5 and r["ret"] > 0.06


def test_vwap_hold_exits_on_a_close_below_vwap():
    p = np.concatenate([np.linspace(100, 104, 60), np.linspace(104, 99, 40), np.full(N - 100, 99.0)])
    d = day_from(p)
    r = nm.run_vwap(d, EX, 15)
    assert r["reason"] == "fade" and r["idx"] < 120


def test_five_minute_bars_aggregate_one_minute_bars():
    rows = [(pd.Timestamp(2026, 11, 4, 3, 45, tz="UTC") + pd.Timedelta(minutes=i), 100 + i * 0.01, 100.5 + i * 0.01, 99.5 + i * 0.01, 100 + i * 0.01, 10) for i in range(375)]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    d1, d5 = nm.to_day(df, 1), nm.to_day(df, 5)
    assert len(d1) == 375 and len(d5) == 75 and d5.m[1] == 5
    assert d5.h[0] == pytest.approx(d1.h[:5].max()) and d5.c[0] == pytest.approx(d1.c[4]) and d5.v[0] == 50


# ----------------------------------------------------------------------------- costs
def test_costs_are_taken_off_every_traded_rule_and_only_those():
    d = slow_open_then_run()
    free = nm.all_rules(d, nm.rule_names(MC), MC, 0.0)
    paid = nm.all_rules(d, nm.rule_names(MC), MC, 0.002)
    assert set(free) == set(paid)
    for k in free:
        assert paid[k] == pytest.approx(free[k] - 0.002)


# ----------------------------------------------------------------------------- the study on planted days
def study_input(n_events=100, planted=True, seed=0, controls=8):
    rng = np.random.default_rng(seed)
    base = pd.bdate_range("2026-01-05", periods=n_events)
    ev_rows, days = [], {}
    for i, d in enumerate(base):
        day = d.date()
        sym = f"E{i:03d}"
        days[day] = {sym: slow_open_then_run(run_to=100 + rng.uniform(5, 9)) if planted else noise_day(rng)}
        for c in range(controls):
            days[day][f"C{c}"] = noise_day(rng)
        pub = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(16, 30), tzinfo=IST)
        ev_rows.append((sym, pub, day, "order_win", "large", "after_close"))
    ev = pd.DataFrame(ev_rows, columns=["symbol", "published_at", "day", "type", "bucket", "timing"])
    return ev, days


def test_planted_slow_open_and_run_beats_the_luck_band_for_the_breakout_and_vwap_rules():
    ev, days = study_input()
    r = nm.study(ev, days, "IN", seed=1, reps=60)
    assert r["ok"] and r["control_band"] and r["events"] == 100
    rules = r["groups"]["all"]["rules"]
    for name in ("orb15_time", "orb30_time", "vwap", "open"):
        assert rules[name]["verdict"] == "above", name
    assert rules["orb15_time"]["check"]["trigger"] == 1.0
    assert rules["orb15_3"]["check"]["avg"] == pytest.approx(0.03 - r["cost"], abs=1e-6)  # +3% target hit, after costs


def test_noise_is_inside_the_band():
    ev, days = study_input(planted=False, seed=7)
    r = nm.study(ev, days, "IN", seed=1, reps=60)
    assert r["ok"]
    for name, x in r["groups"]["all"]["rules"].items():
        assert x["verdict"] in ("inside", "too_few", "below"), name
    assert r["confirmed"] == []


def test_a_thin_control_pool_gives_no_band_and_no_verdict():
    ev, days = study_input(controls=2)
    r = nm.study(ev, days, "IN", seed=1, reps=60)
    assert r["ok"] and r["control_band"] is False
    assert all(x["verdict"] == "too_few" for x in r["groups"]["all"]["rules"].values())


def test_fewer_than_30_catalyst_days_with_bars_gives_no_verdict():
    ev, days = study_input(n_events=20)
    r = nm.study(ev, days, "IN", seed=1, reps=30)
    assert r["ok"] is False and "30" in r["reason"]


def test_days_without_a_full_day_of_bars_are_left_out():
    ev, days = study_input(n_events=40)
    d0 = ev["day"].iloc[0]
    sym = ev["symbol"].iloc[0]
    days[d0][sym] = nm.Day(*(a[:100] for a in (days[d0][sym].m, days[d0][sym].o, days[d0][sym].h, days[d0][sym].l, days[d0][sym].c, days[d0][sym].v)), 1)
    r = nm.study(ev, days, "IN", seed=1, reps=30)
    assert r["counts"]["with_minute_bars"] == 39


def test_text_report_runs():
    ev, days = study_input(n_events=60)
    assert "orb15_time" in nm.text_report(nm.study(ev, days, "IN", seed=1, reps=30))


# ----------------------------------------------------------------------------- the live paper watch
DAY = dt.date(2026, 11, 4)


def at(h, m):
    return dt.datetime.combine(DAY, dt.time(h, m), tzinfo=IST).astimezone(dt.UTC)


def points_for(day: nm.Day):
    out = []
    for i, p in enumerate(day.c):
        t = dt.datetime.combine(DAY, dt.time(9, 15)) + dt.timedelta(minutes=i)
        out.append([f"{t:%H:%M}", float(p), None])
    return out


@pytest.fixture
def watch_db(conn):
    conn.execute("INSERT INTO news_intraday_watch (market, day, symbol, news_id, type, bucket, score, ref_close) VALUES ('IN', %s, 'GREAVESCOT', 'n1', 'order_win', 'large', 5, 268)", (DAY,))
    conn.commit()
    return conn


def test_range_break_is_a_paper_entry_with_one_message_and_never_an_order(watch_db):
    day = slow_open_then_run()
    sent = []
    r = nw.watch(watch_db, at(10, 0), send=sent.append, fetch=lambda s: points_for(day))
    assert sorted(r["entries"]) == ["GREAVESCOT:orb15", "GREAVESCOT:orb30", "GREAVESCOT:vwap"] and len(sent) == 3
    rows = watch_db.execute("SELECT rule, entry, stop, target, status, range_low, source FROM news_intraday_paper WHERE symbol = 'GREAVESCOT' ORDER BY rule").fetchall()
    orb15 = next(x for x in rows if x[0] == "orb15")
    assert orb15[4] == "open" and orb15[2] == pytest.approx(day.l[:15].min()) and orb15[3] == pytest.approx(orb15[1] * 1.03) and orb15[6] == "ticks"
    assert all("PAPER" in m and "not an order" in m for m in sent)
    again = nw.watch(watch_db, at(10, 15), send=sent.append, fetch=lambda s: points_for(day))
    assert again["entries"] == [] and len(sent) == 3  # once per entry


def test_the_watch_reads_nothing_from_after_now(watch_db):
    p = np.full(N, 100.0)
    p[200:] = 120.0  # a run that happens at 12:35, after the watch's 10:00
    sent = []
    r = nw.watch(watch_db, at(10, 0), send=sent.append, fetch=lambda s: points_for(day_from(p)))
    assert r["entries"] == [] and sent == []


def test_a_break_that_is_already_back_inside_the_range_is_not_entered(watch_db):
    p = np.concatenate([np.full(15, 100.0), [100.6], np.full(N - 16, 99.9)])
    sent = []
    r = nw.watch(watch_db, at(10, 0), send=sent.append, fetch=lambda s: points_for(day_from(p)))
    assert r["entries"] == []


def test_a_fade_ends_the_open_entries_and_is_told_once(watch_db):
    up = slow_open_then_run()
    sent = []
    nw.watch(watch_db, at(10, 0), send=sent.append, fetch=lambda s: points_for(up))
    p = up.c.copy()
    p[45:60] = np.linspace(p[44], 98.0, 15)  # the run is sold hard
    p[60:] = 98.0
    down = day_from(p)
    r = nw.watch(watch_db, at(10, 30), send=sent.append, fetch=lambda s: points_for(down))
    assert r["fading"] == ["GREAVESCOT"] and any("fading" in m for m in sent)
    st = {x[0] for x in watch_db.execute("SELECT status FROM news_intraday_paper").fetchall()}
    assert st == {"closed"}
    again = nw.watch(watch_db, at(10, 45), send=sent.append, fetch=lambda s: points_for(down))
    assert again["fading"] == []


def test_an_open_entry_ends_at_1515_and_is_scored_after_intraday_costs(watch_db):
    day = slow_open_then_run()
    nw.watch(watch_db, at(10, 0), send=lambda t: True, fetch=lambda s: points_for(day))
    r = nw.watch(watch_db, at(15, 16), send=lambda t: True, fetch=lambda s: points_for(day))
    assert any(x.endswith((":time", ":target")) for x in r["closed"])
    row = watch_db.execute("SELECT entry, exit_price, ret, open_ret, exit_reason FROM news_intraday_paper WHERE rule = 'orb15'").fetchone()
    c = nm.cost_of("IN")
    assert row[2] == pytest.approx(np.clip(row[1] / row[0] - 1 - c, -0.95, 3.0))
    assert row[3] is not None


def test_the_nightly_score_closes_what_is_still_open_from_the_daily_bar(watch_db):
    day = slow_open_then_run()
    nw.watch(watch_db, at(10, 0), send=lambda t: True, fetch=lambda s: points_for(day))
    watch_db.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', 'GREAVESCOT', 'EQ', 'INR', 'Stock')")
    iid = watch_db.execute("SELECT id FROM instruments WHERE market = 'IN' AND symbol = 'GREAVESCOT'").fetchone()[0]
    watch_db.execute("INSERT INTO ohlcv_daily (instrument_id, trade_date, open, high, low, close, volume, source) VALUES (%s, %s, 100, 109, 100.2, 108, 1000000, 'test')", (iid, DAY))
    watch_db.commit()
    out = nw.score_day(watch_db, DAY)
    assert out["closed"] >= 1 and out["approx"] == out["closed"]
    row = watch_db.execute("SELECT status, approx, ret FROM news_intraday_paper WHERE rule = 'orb15'").fetchone()
    assert row[0] == "closed" and row[1] is True and row[2] == pytest.approx(0.03 - nm.cost_of("IN"), abs=1e-6)  # the daily high reached the +3% target


def test_the_daily_bar_counts_a_stop_when_the_low_went_through_it(watch_db):
    day = slow_open_then_run()
    nw.watch(watch_db, at(10, 0), send=lambda t: True, fetch=lambda s: points_for(day))
    watch_db.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', 'GREAVESCOT', 'EQ', 'INR', 'Stock')")
    iid = watch_db.execute("SELECT id FROM instruments WHERE market = 'IN' AND symbol = 'GREAVESCOT'").fetchone()[0]
    watch_db.execute("INSERT INTO ohlcv_daily (instrument_id, trade_date, open, high, low, close, volume, source) VALUES (%s, %s, 100, 109, 99.0, 108, 1000000, 'test')", (iid, DAY))
    watch_db.commit()
    nw.score_day(watch_db, DAY)
    row = watch_db.execute("SELECT exit_reason, ret FROM news_intraday_paper WHERE rule = 'orb15'").fetchone()
    assert row[0] == "stop" and row[1] < 0  # when a bar's low is under the stop, the worse case counts


def test_the_record_summarises_per_rule(watch_db):
    day = slow_open_then_run()
    nw.watch(watch_db, at(10, 0), send=lambda t: True, fetch=lambda s: points_for(day))
    nw.watch(watch_db, at(15, 16), send=lambda t: True, fetch=lambda s: points_for(day))
    rec = nw.record(watch_db, 3650)
    assert rec["lane"] == "IN:news:intraday" and rec["status"] == "experimental" and rec["closed"] >= 2
    assert "orb15" in nw.record_text(rec)
