"""Predictions log: legs scored correctly on known bars, base rates, immutable record, cancel
rules, the trade plan, and the API."""

import datetime as dt

import numpy as np
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient

from jineeei.db import connect
from jineeei.research import paper, predictions
from jineeei.web import services
from jineeei.web.server import create_app

# Monday 12 Oct 2026, 11:00 IST: the forecasts are made now; the bars run to Friday 16 Oct.
NOW = dt.datetime(2026, 10, 12, 5, 30, tzinfo=dt.UTC)
D = dt.date


def _bars(rows):
    """rows: (date, open, high, low, close) -> the frame the scorer reads."""
    df = pd.DataFrame(rows, columns=["trade_date", "open", "high", "low", "close"])
    df["adj"] = 1.0
    return df


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(predictions, "now_utc", lambda: NOW)


@pytest.fixture
def pdb(conn):
    """A synthetic market plus one stock, TIMX, with a long quiet history and a planted week:
    Mon 12 700, Tue 13 low 685, Wed 14 low 648, Thu 15 low 628 (close 631), Fri 16 close 640."""
    from synthetic import _copy, populate

    populate(conn, n_in=6, n_us=3, start=dt.date(2025, 1, 6))
    iid = conn.execute(
        "INSERT INTO instruments (market, symbol, series, name, currency) VALUES ('IN', 'TIMX', 'EQ', 'Timex', 'INR') RETURNING id"
    ).fetchone()[0]
    rng = np.random.default_rng(3)
    days = [d.date() for d in pd.bdate_range("2025-01-06", "2026-10-09")]
    close = 700 * np.exp(np.cumsum(rng.normal(0, 0.012, len(days))))
    rows = [(d, iid, c, c * 1.012, c * 0.988, c, "test") for d, c in zip(days, close, strict=True)]
    last = float(close[-1])
    week = [(D(2026, 10, 12), last, last * 1.01, last * 0.99, 700.0),
            (D(2026, 10, 13), 700, 705, 685, 690), (D(2026, 10, 14), 690, 695, 648, 650),
            (D(2026, 10, 15), 650, 655, 628, 631), (D(2026, 10, 16), 632, 645, 630, 640)]  # fmt: skip
    rows += [(d, iid, o, h, lo, c, "test") for d, o, h, lo, c in week]
    _copy(conn, "ohlcv_daily", ["trade_date", "instrument_id", "open", "high", "low", "close", "source"],
          [(r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows])  # fmt: skip
    conn.commit()
    c = paper.float_numeric(connect(conn.test_url))
    c.test_url = conn.test_url
    yield c
    c.close()


def leg(kind, ws, we, level=None, pct=None):
    return {"kind": kind, "window_start": ws, "window_end": we, "level": level, "pct": pct}


# ----------------------------------------------------------------------------- pure scoring
def test_leg_outcomes_on_known_bars():
    px = _bars([(D(2026, 10, 12), 100, 101, 99, 100), (D(2026, 10, 13), 100, 103, 97, 98),
                (D(2026, 10, 14), 98, 99, 94, 95), (D(2026, 10, 15), 96, 100, 95.5, 99),
                (D(2026, 10, 16), 99, 112, 98, 110)])  # fmt: skip
    last = D(2026, 10, 16)
    # touch below uses the LOW: 94 on the 14th, inside the window, so it hit that day
    r = predictions.score_leg(
        px, {**leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 95.0)}, 100, last
    )
    assert r["hit"] and r["hit_date"] == D(2026, 10, 14) and r["best_price"] == 94
    # a close-based leg does not count the intraday low
    r = predictions.score_leg(
        px, leg("close_below", D(2026, 10, 13), D(2026, 10, 15), 94.5), 100, last
    )
    assert (
        not r["hit"] and r["best_price"] == 95 and r["miss_by_pct"] == pytest.approx(95 / 94.5 - 1)
    )
    # touch above 111 only on the 16th: a miss for a window ending the 15th, and "1 session late"
    r = predictions.score_leg(
        px, leg("touch_above", D(2026, 10, 13), D(2026, 10, 15), 111.0), 100, last
    )
    assert not r["hit"] and r["days_off"] == 1 and r["miss_by_pct"] == pytest.approx(1 - 103 / 111)
    # ...and early: a touch just before the window starts
    r = predictions.score_leg(
        px, leg("touch_below", D(2026, 10, 15), D(2026, 10, 16), 94.5), 100, last
    )
    assert not r["hit"] and r["days_off"] == -1
    # a window that has not finished and has not hit is still waiting
    assert (
        predictions.score_leg(
            px, leg("touch_above", D(2026, 10, 13), D(2026, 10, 20), 130.0), 100, last
        )
        is None
    )
    # direction: from the close before the window (100) to the window's last close (99 on the 15th)
    r = predictions.score_leg(
        px, leg("direction_down", D(2026, 10, 13), D(2026, 10, 15), pct=0.005), 100, last
    )
    assert r["hit"] is True
    r = predictions.score_leg(
        px, leg("direction_down", D(2026, 10, 13), D(2026, 10, 15), pct=0.05), 100, last
    )
    assert r["hit"] is False and r["miss_by_pct"] == pytest.approx(0.04)
    assert (
        predictions.score_leg(
            px, leg("direction_up", D(2026, 10, 13), D(2026, 10, 20), pct=0.05), 100, last
        )
        is None
    )


def test_base_rate_is_the_chance_a_random_forecast_hits():
    rng = np.random.default_rng(1)
    n = 600
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    px = pd.DataFrame({"trade_date": [D(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)], "open": close,
                       "high": close * 1.005, "low": close * 0.995, "close": close, "adj": 1.0})  # fmt: skip
    near = predictions.base_rate(px, "touch_above", 0.01, 5)
    far = predictions.base_rate(px, "touch_above", 0.08, 5)
    assert 0.2 < near < 0.9 and far < 0.1 and far < near  # farther levels are rarer
    assert (
        predictions.base_rate(px, "touch_below", -0.001, 5) > 0.8
    )  # a level right at the price is hit at once
    assert predictions.base_rate(px.head(40), "touch_above", 0.05, 5) is None  # too little history
    # a rising series makes "up" forecasts easy: base rate above 50%
    up = px.assign(close=100 * 1.01 ** np.arange(n))  # +1% every day
    up = up.assign(high=up["close"] * 1.001, low=up["close"] * 0.999, open=up["close"])
    assert predictions.base_rate(up, "direction_up", 0.01, 5) > 0.9
    assert predictions.base_rate(up, "direction_down", 0.01, 5) < 0.1


# ----------------------------------------------------------------------------- saving
def test_create_stamps_the_time_and_last_close_and_validates(pdb):
    r = predictions.create(pdb, "IN", "timx", [leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 631.0)],
                           thesis="falls into results", tags=["Results", "swing", "results"])  # fmt: skip
    assert r["created_at"] == NOW and r["ref_price"] == pytest.approx(700.0)
    p = predictions.load(pdb, "open")[0]
    assert p["symbol"] == "TIMX" and p["tags"] == ["results", "swing"] and p["status"] == "open"
    with pytest.raises(predictions.Invalid, match="No stock called NOPE"):
        predictions.create(
            pdb, "IN", "NOPE", [leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 5.0)]
        )
    with pytest.raises(predictions.Invalid, match="start today or later"):
        predictions.create(
            pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 9), D(2026, 10, 15), 5.0)]
        )
    with pytest.raises(predictions.Invalid, match="already ended"):
        predictions.create(
            pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 1), D(2026, 10, 9), 5.0)]
        )
    with pytest.raises(predictions.Invalid, match="price level"):
        predictions.create(
            pdb, "IN", "TIMX", [leg("touch_above", D(2026, 10, 13), D(2026, 10, 15))]
        )
    with pytest.raises(predictions.Invalid, match="fraction"):
        predictions.create(
            pdb, "IN", "TIMX", [leg("direction_up", D(2026, 10, 13), D(2026, 10, 15), pct=5)]
        )
    with pytest.raises(predictions.Invalid, match="between 1 and"):
        predictions.create(pdb, "IN", "TIMX", [])
    # back-entered: "made on" lets the window start earlier, and is shown as such
    back = NOW - dt.timedelta(days=3)
    predictions.create(
        pdb,
        "IN",
        "TIMX",
        [leg("touch_below", D(2026, 10, 9), D(2026, 10, 15), 631.0)],
        stated_at=back,
    )
    assert predictions.load(pdb, "all")[0]["stated_at"] == back
    with pytest.raises(predictions.Invalid, match="future"):
        predictions.create(pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 1.0)],
                           stated_at=NOW + dt.timedelta(hours=1))  # fmt: skip


def test_a_saved_forecast_cannot_be_rewritten(pdb):
    pid = predictions.create(pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 631.0)],
                             thesis="original")["id"]  # fmt: skip
    for sql in ("UPDATE predictions SET created_at = now() WHERE id = %s", "UPDATE predictions SET thesis = 'x' WHERE id = %s",
                "UPDATE predictions SET plan_target = 999 WHERE id = %s",
                "UPDATE prediction_legs SET level = 1 WHERE prediction_id = %s",
                "UPDATE prediction_legs SET window_end = '2030-01-01' WHERE prediction_id = %s"):  # fmt: skip
        with pytest.raises(psycopg.errors.RaiseException):
            pdb.execute(sql, (pid,))
        pdb.rollback()
    pdb.execute(
        "UPDATE predictions SET status = 'open' WHERE id = %s", (pid,)
    )  # scoring fields stay writable
    pdb.commit()


def test_cancel_only_before_the_first_window(pdb):
    a = predictions.create(
        pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 631.0)]
    )["id"]
    b = predictions.create(
        pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 12), D(2026, 10, 15), 631.0)]
    )["id"]
    assert predictions.cancel(pdb, a)["status"] == "cancelled"
    with pytest.raises(predictions.Locked, match="stays in the record"):
        predictions.cancel(pdb, b)  # its window starts today
    with pytest.raises(predictions.Locked, match="already cancelled"):
        predictions.cancel(pdb, a)
    with pytest.raises(KeyError):
        predictions.cancel(pdb, 9999)


# ----------------------------------------------------------------------------- scoring in the database
def test_score_all_the_timex_style_forecast(pdb):
    pid = predictions.create(pdb, "IN", "TIMX", [
        leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 631.0),     # low 628 on the 15th: hit
        leg("touch_above", D(2026, 10, 13), D(2026, 10, 16), 760.0),     # best high 705: miss
        leg("direction_down", D(2026, 10, 15), D(2026, 10, 16), pct=0.1),  # 650 -> 640 is only -1.5%: miss
    ], tags=["results"])["id"]  # fmt: skip
    res = predictions.score_all(pdb)
    assert res["legs_scored"] == 3
    p = predictions.load(pdb, "all")[0]
    l1, l2, l3 = p["legs"]
    assert l1["hit"] and l1["hit_date"] == D(2026, 10, 15) and l1["best_price"] == 628
    assert (
        l2["hit"] is False
        and l2["best_price"] == 705
        and l2["miss_by_pct"] == pytest.approx(1 - 705 / 760, abs=1e-4)
    )
    assert l3["hit"] is False
    assert all(lg["base_rate"] is not None and 0 <= lg["base_rate"] <= 1 for lg in p["legs"])
    assert l2["base_rate"] < 0.2  # +8% in 4 sessions is rare for this stock
    assert p["status"] == "scored" and p["id"] == pid
    # running again changes nothing
    before = predictions.load(pdb, "all")
    assert predictions.score_all(pdb)["legs_scored"] == 0
    assert predictions.load(pdb, "all") == before


def test_open_forecasts_wait_and_scored_ones_are_counted(pdb):
    predictions.create(
        pdb, "IN", "TIMX", [leg("touch_above", D(2026, 10, 13), D(2026, 10, 30), 900.0)]
    )
    predictions.create(
        pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 631.0)]
    )
    predictions.score_all(pdb)
    states = {
        p["legs"][0]["kind"]: (p["status"], p["legs"][0]["hit"])
        for p in predictions.load(pdb, "all")
    }
    assert states["touch_above"] == ("open", None) and states["touch_below"] == ("scored", True)
    rec = predictions.record(predictions.load(pdb, "all"))
    assert (
        rec["overall"]["legs"] == 1
        and rec["overall"]["hits"] == 1
        and "only 1 scored" in rec["overall"]["verdict"]
    )


def test_trade_plan_target_stop_time_and_unfilled(pdb):
    def plan(**kw):
        pid = predictions.create(pdb, "IN", "TIMX", [leg("touch_above", D(2026, 10, 13), D(2026, 10, 16), 9999.0)],
                                 plan=kw)["id"]  # fmt: skip
        predictions.score_all(pdb)
        return next(p for p in predictions.load(pdb, "all") if p["id"] == pid)["plan_result"]

    cost = predictions.COSTS["IN"]
    # buys the next open after saving (Tue 13: open 700), target 705 reached the same session? entry day: only closes count
    r = plan(target=705.0, exit_by=D(2026, 10, 16))
    assert r["status"] == "closed" and r["entry"] == 700 and r["exit_reason"] in ("target", "time")
    # stop on a close at or below 660: Wed 14 closes 650 -> out at 650
    r = plan(stop=660.0)
    assert r["exit_reason"] == "stop" and r["exit"] == 650 and r["exit_date"] == "2026-10-14"
    assert r["pnl_pct"] == pytest.approx(650 / 700 - 1 - cost)
    # a typed entry is filled when a session's range reaches it: 640 is inside Wed's 648-695? no; Thu 628-655 yes
    r = plan(entry=640.0, exit_by=D(2026, 10, 16))
    assert (
        r["entry"] == 640
        and r["exit_reason"] == "time"
        and r["exit"] == 640
        and r["exit_date"] == "2026-10-16"
    )
    # never reached
    r = plan(entry=500.0, exit_by=D(2026, 10, 16))
    assert r["status"] == "not_filled"
    # still open: no exit hit before the data ends
    r = plan(target=900.0, stop=100.0)
    assert r["status"] == "open" and r["mark"] == 640


def test_record_compares_the_hit_rate_with_luck(pdb):
    mk = lambda hit, base, tag="a": {
        "legs": [{"hit": hit, "base_rate": base, "window_start": D(2026, 10, 1), "window_end": D(2026, 10, 5),
                  "pct": None, "level": 1.0}],
        "market": "IN", "tags": [tag], "status": "scored"}  # fmt: skip
    ps = (
        [mk(True, 0.5) for _ in range(18)]
        + [mk(False, 0.5) for _ in range(2)]
        + [mk(True, 0.5, "b") for _ in range(2)]
    )
    rec = predictions.record(ps)
    o = rec["overall"]
    assert o["legs"] == 22 and o["hits"] == 20 and o["verdict"] == "above luck"
    assert o["luck_band"][0] < 0.5 < o["luck_band"][1] and set(rec["by_tag"]) == {"a", "b"}
    low = predictions.record([mk(False, 0.5) for _ in range(25)])["overall"]
    assert low["verdict"] == "below luck"


# ----------------------------------------------------------------------------- API
@pytest.fixture
def client(pdb, monkeypatch):
    monkeypatch.setenv("RESEARCH_DATABASE_URL", pdb.test_url)
    monkeypatch.setenv("DATABASE_URL", pdb.test_url)
    services.CACHE.clear()
    return TestClient(create_app())


BODY = {"market": "IN", "symbol": "timx", "thesis": "into results", "tags": ["results"],
        "legs": [{"kind": "touch_below", "level": 631, "window_start": "2026-10-13", "window_end": "2026-10-15"}],
        "plan": {"target": 725, "stop": 615, "exit_by": "2026-10-16"}}  # fmt: skip


def test_api_create_list_score_and_cancel(client, monkeypatch):
    monkeypatch.setattr(predictions, "now_utc", lambda: NOW)
    h = {"X-Jineeei-Action": "1"}
    assert (
        client.post("/api/predictions", json=BODY).status_code == 403
    )  # state changes need the header
    r = client.post("/api/predictions", json=BODY, headers=h)
    assert r.status_code == 200 and r.json()["ref_price"] == pytest.approx(700.0)
    bad = client.post("/api/predictions", json={**BODY, "symbol": "NOPE"}, headers=h)
    assert bad.status_code == 422 and "No stock called NOPE" in bad.json()["error"]
    d = client.get(
        "/api/predictions?status=all"
    ).json()  # the bars already cover its window: scored on save
    leg = d["predictions"][0]["legs"][0]
    assert (
        leg["state"] == "hit" and leg["hit_date"] == "2026-10-15" and leg["base_rate"] is not None
    )
    assert (
        d["predictions"][0]["last_close"] == pytest.approx(640.0)
        and d["predictions"][0]["plan_result"]["status"] == "closed"
    )
    assert d["record"]["overall"]["legs"] == 1
    waiting = {**BODY, "legs": [{**BODY["legs"][0], "kind": "touch_above", "level": 900, "window_start": "2026-10-13",
                                 "window_end": "2026-10-30"}], "plan": {}}  # fmt: skip
    client.post("/api/predictions", json=waiting, headers=h)
    open_ = client.get("/api/predictions?status=open").json()["predictions"]
    assert (
        len(open_) == 1
        and open_[0]["legs"][0]["state"] == "waiting"
        and open_[0]["legs"][0]["away_pct"] == pytest.approx(900 / 640 - 1)
    )
    assert client.post("/api/predictions/score", headers=h).json()["legs_scored"] == 0
    assert client.get("/api/stock/IN/TIMX/predictions").json()["predictions"][0]["symbol"] == "TIMX"
    # cancel: a future window can be withdrawn, a started one cannot
    future = {
        **BODY,
        "legs": [
            {
                **BODY["legs"][0],
                "kind": "touch_above",
                "level": 900,
                "window_start": "2026-10-14",
                "window_end": "2026-10-20",
            }
        ],
        "plan": {},
    }
    pid = client.post("/api/predictions", json=future, headers=h).json()["id"]
    assert client.post(f"/api/predictions/{pid}/cancel", headers=h).json()["status"] == "cancelled"
    assert client.post("/api/predictions/9999/cancel", headers=h).status_code == 404
    assert client.get("/api/predictions?status=wrong").status_code == 422


def test_cli_scores_open_forecasts(pdb, monkeypatch):
    from jineeei import cli

    monkeypatch.setenv("DATABASE_URL", pdb.test_url)
    predictions.create(
        pdb, "IN", "TIMX", [leg("touch_below", D(2026, 10, 13), D(2026, 10, 15), 631.0)]
    )
    assert cli.main(["predictions-score"]) == 0
    assert predictions.load(pdb, "all")[0]["legs"][0]["hit"] is True
