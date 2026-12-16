"""Swing desk: the sell-high / re-buy-low simulation equals hand-computed trades, is judged against holding and a
shuffled-returns luck band, and the daily zones are saved once and tracked."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from jineeei.research import swing
from jineeei.web.server import create_app

H = {"X-Jineeei-Action": "1"}


# ------------------------------------------------------------------ the rule
def test_simulation_matches_a_hand_computed_cycle():
    c = np.array([100, 108, 102, 104, 110.0])
    s = swing.simulate(c, 0.07, 0.05)
    # sold at 108 (+8% day), re-bought at 102 (<= 108 x 0.95 = 102.6), held to 110
    assert [t["side"] for t in s["trades"]] == ["sell", "buy"] and [t["price"] for t in s["trades"]] == [108, 102]
    assert s["ret"] == pytest.approx(1.08 * 110 / 102 - 1)
    assert s["cycles"] == [pytest.approx(108 / 102 - 1)] and s["sells"] == 1
    assert swing.hold_return(c, 0)["ret"] == pytest.approx(0.10)
    assert s["invested"] == pytest.approx(3 / 4)  # held on 3 of the 4 later sessions


def test_costs_are_charged_on_every_side():
    c = np.array([100, 108, 102, 104, 110.0])
    side = 0.001
    s = swing.simulate(c, 0.07, 0.05, cost_side=side)
    assert s["ret"] == pytest.approx((1 - side) ** 4 * 1.08 * 110 / 102 - 1)  # first buy, sell, re-buy, final sell
    assert swing.hold_return(c, side)["ret"] == pytest.approx(1.10 * (1 - side) ** 2 - 1)


def test_run_mode_sells_above_the_last_buy_not_on_a_single_day():
    c = np.array([100, 103, 106, 108.0, 100, 99])
    assert swing.simulate(c, 0.07, 0.05, mode="day")["sells"] == 0  # no single day is +7%
    s = swing.simulate(c, 0.07, 0.05, mode="run")
    assert s["trades"][0] == {"i": 3, "side": "sell", "price": 108.0, "why": "rise"}  # 108 is +8% above the buy
    assert s["trades"][1]["i"] == 4 and s["trades"][1]["why"] == "dip"  # 100 <= 108 x 0.95


def test_stop_time_and_waiting_limit():
    assert swing.simulate(np.array([100, 98, 95, 90.0]), 0.5, 0.05, stop=0.06)["trades"][0]["why"] == "stop"
    assert swing.simulate(np.array([100, 101, 102, 103.0]), 0.5, 0.05, max_hold=2)["trades"][0] == {"i": 2, "side": "sell", "price": 102.0, "why": "time"}
    s = swing.simulate(np.array([100, 110, 112, 115, 118, 120.0]), 0.05, 0.2, max_out=3)  # never dips 20%
    assert [t["why"] for t in s["trades"]] == ["rise", "waited"] and s["trades"][1]["i"] == 4


# ------------------------------------------------------------------ judged against holding and luck
def series(kind: str, T=900, seed=3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "reverting":  # price flickers around a slowly drifting level: big days reverse
        return 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.002, T)) + rng.normal(0, 0.03, T))
    return 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, T)))


def idx(c):
    return pd.Series(c, index=pd.bdate_range("2022-01-03", periods=len(c)))


def test_mean_reverting_stock_beats_holding_beyond_luck_and_a_random_walk_does_not():
    good = swing.study(idx(series("reverting")), "US", reps=100)
    assert good["ok"] and good["learned"]["check"]["verdict"] == "beats_holding"
    assert good["learned"]["check"]["edge"] > 0 and good["grid"]["tried"] == 24
    bad = swing.study(idx(series("walk")), "US", reps=100)
    assert bad["learned"] is None or bad["learned"]["check"]["verdict"] != "beats_holding"


def test_check_period_is_after_the_fit_and_the_owner_rule_is_reported():
    st = swing.study(idx(series("walk")), "IN", owner={"sell_up": 0.06, "rebuy_down": 0.04, "mode": "run"}, reps=30)
    assert st["owner"]["check"]["params"]["mode"] == "run" and st["owner"]["check"]["params"]["sell_up"] == 0.06
    assert st["split"]["fit_days"] + st["split"]["check_days"] == st["days"] + 1  # they share the one boundary close
    assert st["owner"]["all"]["days"] == 900 and set(st["hold"]) == {"all", "check"}
    assert st["profile"]["after_up_day"]["n"] >= 0 and "d5" in st["profile"]["base"]


def test_too_little_history_is_said_not_judged():
    st = swing.study(idx(series("walk", T=150)), "US")
    assert not st["ok"] and "sessions" in st["reason"]


def test_verdict_needs_cycles():
    assert swing.verdict(0.5, [-0.1, 0, 0.1], 2) == "too_few"
    assert swing.verdict(0.2, [-0.1, 0, 0.1], 5) == "beats_holding" and swing.verdict(-0.2, [-0.1, 0, 0.1], 5) == "worse_than_luck"
    assert swing.verdict(0.05, [-0.1, 0, 0.1], 5) == "inside"


def test_profile_counts_what_followed_big_up_days():
    c = pd.Series(np.r_[100, 100 * np.cumprod(np.where(np.arange(60) % 10 == 0, 1.08, 1.0))], index=pd.bdate_range("2024-01-01", periods=61))
    p = swing.profile(c, 0.07, 0.05)
    assert p["after_up_day"]["n"] == 6 and p["after_up_day"]["d1"]["avg"] == pytest.approx(0.0)


# ------------------------------------------------------------------ today's zones
def watch(**kw):
    return {"market": "US", "symbol": "MDB", "state": "holding", "ref_price": 100.0, "state_since": dt.date(2026, 10, 1),
            "sell_up": 0.07, "rebuy_down": 0.05, "mode": "day", "max_hold": None, "stop": None, "max_out": 30} | kw


def px(vals):
    return pd.Series(vals, index=pd.bdate_range(end="2026-10-29", periods=len(vals)))


def test_zone_holding_sell_hold_stop_and_time():
    assert swing.zone(watch(), px([100, 101, 108.5]))["signal"] == "sell"
    z = swing.zone(watch(), px([100, 101, 103]))
    assert z["signal"] == "hold" and z["trigger_price"] == pytest.approx(101 * 1.07)
    assert swing.zone(watch(stop=0.05), px([100, 97, 94]))["signal"] == "stop"
    assert swing.zone(watch(max_hold=3), px([100, 101, 102]))["signal"] == "time"
    assert swing.zone(watch(mode="run"), px([100, 104, 108]))["signal"] == "sell"


def test_zone_out_buy_wait_and_waited_too_long():
    out = watch(state="out", ref_price=110.0)
    assert swing.zone(out, px([108, 106, 104]))["signal"] == "buy"  # 104 <= 110 x 0.95
    z = swing.zone(out, px([108, 107, 106]))
    assert z["signal"] == "wait" and z["trigger_price"] == pytest.approx(104.5)
    late = swing.zone(watch(state="out", ref_price=110.0, max_out=2, state_since=dt.date(2026, 10, 26)), px([108, 109, 110, 111]))
    assert late["signal"] == "buy" and "re-buy" in late["reason"]


# ------------------------------------------------------------------ database and API
@pytest.fixture
def market(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=3, start=dt.date(2025, 1, 6))
    return conn


def test_watchlist_signals_are_saved_once_and_tracked(market, monkeypatch):
    conn = market
    sym = conn.execute("SELECT symbol FROM instruments WHERE market='IN' ORDER BY symbol LIMIT 1").fetchone()[0]
    with pytest.raises(LookupError):
        swing.add_watch(conn, "IN", "NOPE")
    with pytest.raises(ValueError):
        swing.add_watch(conn, "IN", sym, sell_up=7)
    w = swing.add_watch(conn, "IN", sym.lower(), sell_up=0.0001, rebuy_down=0.02)  # trips on any up day
    assert w["symbol"] == sym and w["state"] == "holding" and w["ref_price"] > 0
    w2 = swing.add_watch(conn, "IN", sym, state="out", ref_price=1.0, stop=None)
    assert w2["state"] == "out" and w2["id"] == w["id"] and w2["sell_up"] == pytest.approx(0.0001)
    sent = []
    swing.add_watch(conn, "IN", sym, state="holding", ref_price=w["ref_price"])
    since = swing.get_watch(conn, "IN", sym)["state_since"]
    swing.add_watch(conn, "IN", sym, state="holding", ref_price=w["ref_price"])  # saving the same state again
    assert swing.get_watch(conn, "IN", sym)["state_since"] == since
    r = swing.run_signals(conn, "IN", notify_fn=sent.append)
    assert r["watching"] == 1 and r["saved"] == 1
    again = swing.run_signals(conn, "IN")
    assert again["saved"] == 0  # the first save of the day stands
    n = conn.execute("SELECT count(*) FROM swing_signals").fetchone()[0]
    assert n == 1
    if sent:
        assert sym in sent[0] and "Swing desk IN" in sent[0]
    swing.record(conn)  # runs without error even when nothing followed yet


def test_api_watch_study_and_record(market, monkeypatch):
    conn = market
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    sym = conn.execute("SELECT symbol FROM instruments WHERE market='US' ORDER BY symbol LIMIT 1").fetchone()[0]
    c = TestClient(create_app())
    body = {"market": "US", "symbol": sym, "sell_up": 0.06, "rebuy_down": 0.04}
    assert c.post("/api/swing/watch", json=body).status_code in (400, 403)
    assert c.post("/api/swing/watch", json=body, headers=H).json()["symbol"] == sym
    assert c.post("/api/swing/watch", json=body | {"symbol": "ZZZZ"}, headers=H).status_code == 404
    assert c.post("/api/swing/watch", json=body | {"sell_up": 7}, headers=H).status_code == 422
    page = c.get("/api/swing").json()
    assert page["watch"][0]["symbol"] == sym and page["watch"][0]["signal"]["signal"] in ("hold", "sell", "stop", "time")
    st = c.get(f"/api/swing/US/{sym}/study").json()
    assert "ok" in st  # synthetic history is short: either a study or a clear reason
    assert c.get("/api/swing/US/ZZZZ/study").status_code == 404
    assert c.post(f"/api/swing/US/{sym}/remove", headers=H).json() == {"ok": True}
    assert c.get("/api/swing").json()["watch"] == []
    assert c.get("/api/swing/record").json()["rows"] == []
