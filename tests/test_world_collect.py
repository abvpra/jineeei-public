"""World markets: parsers on each feed's format, the collector (sources, stand-ins, unfinished bars, close instants), schedule health, the API, regime columns."""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest
from world_synth import KINDS, META, frame, world_frames

from jineeei import cli, schedule_health
from jineeei.collectors import world
from jineeei.db import upsert
from jineeei.research import data, regime
from jineeei.research import world_leadlag as ll
from jineeei.research import world_markets as wm
from jineeei.web import jobs

ROOT = Path(__file__).parent.parent
NOW = dt.datetime(2023, 12, 1, 12, 0, tzinfo=dt.UTC)


# ----------------------------------------------------------------------------- parsers
def test_parse_yahoo_uses_the_exchange_date_and_skips_empty_closes():
    # 2023-11-14 22:13 UTC is already 15 Nov in Tokyo (a session stamped at the Tokyo open of the 15th)
    body = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "Asia/Tokyo"}, "timestamp": [1699999980, 1700086380, 1700172780],
                                  "indicators": {"quote": [{"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [10.0, None, 12.5]}]}}], "error": None}}  # fmt: skip
    rows = world.parse_yahoo(json.dumps(body))
    assert (
        [r["close"] for r in rows] == [10.0, 12.5]
        and rows[0]["trade_date"] == dt.date(2023, 11, 15)
        and rows[0]["open"] == 1.0
    )
    with pytest.raises(ValueError):
        world.parse_yahoo({"chart": {"result": None, "error": {"code": "Not Found"}}})


def test_parse_stooq_and_fred_and_alpaca():
    rows = world.parse_stooq(
        "Date,Open,High,Low,Close,Volume\n2023-11-13,100,101,99,100.5,0\n2023-11-14,101,102,100,0,0\n2023-11-15,102,103,101,102.5,0\n"
    )
    assert [r["close"] for r in rows] == [100.5, 102.5]  # a zero close is not a close
    for bad in ("No data", "Exceeded the daily hits limit", ""):
        with pytest.raises(ValueError):
            world.parse_stooq(bad)
    fred = world.parse_fred(
        "observation_date,DGS10\n2023-11-10,4.60\n2023-11-11,.\n2023-11-13,4.65\n"
    )
    assert [(r["trade_date"].day, r["close"]) for r in fred] == [(10, 4.6), (13, 4.65)] and fred[0][
        "open"
    ] is None  # '.' (holiday) is skipped, never zero
    with pytest.raises(ValueError):
        world.parse_fred("<html>blocked</html>")
    alp = world.parse_alpaca(
        [
            {"t": "2023-11-14T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5},
            {"t": "2023-11-15T05:00:00Z", "c": 0},
        ]
    )
    assert len(alp) == 1 and alp[0]["trade_date"] == dt.date(2023, 11, 14)


def test_a_yield_quoted_ten_times_is_corrected_and_an_unfinished_bar_is_dropped():
    rows = [
        {"trade_date": dt.date(2023, 11, d), "open": 42.0, "high": 43, "low": 41, "close": 42.5}
        for d in range(1, 10)
    ]
    assert world.fix_yield(rows)[-1]["close"] == pytest.approx(4.25)
    s = META["spx"]
    today = dt.date(2023, 12, 1)
    bars = [
        {"trade_date": dt.date(2023, 11, 30), "close": 1.0},
        {"trade_date": today, "close": 2.0},
    ]
    # 16:00 New York on 1 Dec = 21:00 UTC; at 20:00 UTC the day's bar is unfinished, at 21:50 it is final
    assert [
        b["close"]
        for b in world.final_rows(bars, s, dt.datetime(2023, 12, 1, 20, 0, tzinfo=dt.UTC), 45)
    ] == [1.0]
    assert [
        b["close"]
        for b in world.final_rows(bars, s, dt.datetime(2023, 12, 1, 21, 50, tzinfo=dt.UTC), 45)
    ] == [1.0, 2.0]
    assert world.final_rows(bars, s, dt.datetime(2023, 12, 1, 21, 10, tzinfo=dt.UTC), 45) == [
        bars[0]
    ]  # 10 minutes after the close: still too early


def test_config_has_the_19_series_with_a_zone_and_close_time():
    cfg = world.load_config()
    keys = [s["key"] for s in cfg["series"]]
    assert len(keys) == 19 and len(set(keys)) == 19
    assert set(keys) >= {
        "nifty50",
        "niftybank",
        "nifty500",
        "niftyit",
        "indiavix",
        "spx",
        "ixic",
        "ndx",
        "dji",
        "rut",
        "vix",
        "n225",
        "hsi",
        "kospi",
        "usdinr",
        "dxy",
        "us10y",
        "brent",
        "gold",
    }
    for s in cfg["series"]:
        assert (
            s["tz"]
            and s["close_time"]
            and s["kind"] in ("price", "vol", "fx", "yield", "commodity")
        )
        world.instant(dt.date(2023, 12, 1), s["close_time"], s["tz"])
    assert {
        s["key"]: s["stand_in"][1]
        for s in cfg["series"]
        if s.get("stand_in") and s["key"] in ("spx", "ndx", "dji")
    } == {"spx": "SPY", "ndx": "QQQ", "dji": "DIA"}


# ----------------------------------------------------------------------------- the collector
def rows_of(f):
    return [
        {
            "trade_date": d,
            "open": float(r.open),
            "high": float(r.open),
            "low": float(r.close),
            "close": float(r.close),
        }
        for d, r in f.iterrows()
    ]


@pytest.fixture
def feeds():
    fr = world_frames(n=700, mode="lag", start="2021-01-01")
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2021-01-01", periods=700)
    for k in (
        META
    ):  # the planted helper builds the 14 series the study reads; the collector handles all 19
        if k not in fr:
            fr[k] = frame(k, days, 100 * np.cumprod(1 + rng.normal(0, 0.01, 700)))
    by_sym = {}
    for k, f in fr.items():
        m = META[k]
        for src in ("yahoo", "stooq", "fred"):
            if m.get(src):
                by_sym[(src, m[src])] = f
    calls = []

    def make(src):
        def fetch(sym, start, end, tz):
            calls.append((src, sym))
            if (src, sym) not in by_sym:
                raise RuntimeError(f"{src} has no {sym}")
            return rows_of(by_sym[(src, sym)])

        return fetch

    return (
        fr,
        {
            "yahoo": make("yahoo"),
            "stooq": make("stooq"),
            "fred": make("fred"),
            "alpaca": make("alpaca"),
        },
        calls,
    )


def test_collect_stores_every_series_with_its_close_instant(conn, feeds):
    fr, fetchers, _ = feeds
    r = world.collect(conn, now=NOW, fetchers=fetchers)
    assert r["failed"] == [] and r["rows"] == sum(len(f) for f in fr.values())
    ser = {
        x[0]: x for x in conn.execute("SELECT series, tz, close_time FROM world_series").fetchall()
    }
    assert (
        len(ser) == 19
        and ser["spx"][1:] == ("America/New_York", "16:00")
        and ser["n225"][1:] == ("Asia/Tokyo", "15:30")
    )
    d = fr["spx"].index[10]
    at = conn.execute(
        "SELECT close_at FROM world_daily WHERE series = 'spx' AND trade_date = %s", (d,)
    ).fetchone()[0]
    assert at == world.instant(d, "16:00", "America/New_York") and at.utcoffset() == dt.timedelta(0)
    winter = conn.execute(
        "SELECT close_at FROM world_daily WHERE series = 'spx' AND trade_date = '2021-12-15'"
    ).fetchone()[0]
    summer = conn.execute(
        "SELECT close_at FROM world_daily WHERE series = 'spx' AND trade_date = '2021-06-15'"
    ).fetchone()[0]
    assert (winter.hour, summer.hour) == (
        21,
        20,
    )  # 16:00 New York is 21:00 UTC in winter, 20:00 in summer
    run = conn.execute("SELECT status, rows FROM ingest_runs WHERE collector = 'world'").fetchone()
    assert run[0] == "ok" and run[1] == r["rows"]
    again = world.collect(conn, now=NOW, fetchers=fetchers)  # idempotent
    assert (
        conn.execute("SELECT count(*) FROM world_daily").fetchone()[0] == r["rows"]
        and again["failed"] == []
    )


def test_our_own_nse_and_cboe_closes_win_and_yahoo_fills_the_history(conn, feeds):
    fr, fetchers, calls = feeds
    d = fr["nifty50"].index[300]
    upsert(conn, "index_daily", ["trade_date", "market", "index_name", "open", "high", "low", "close", "source"], ["market", "index_name", "trade_date"],
           [(d, "IN", "NIFTY 50", 111.0, 112.0, 110.0, 111.5, "nse_ind_close"), (fr["vix"].index[300], "US", "VIX", 20.0, 21.0, 19.0, 20.5, "vix_cboe")])  # fmt: skip
    conn.commit()
    world.collect(conn, now=NOW, fetchers=fetchers, keys=["nifty50", "vix"])
    got = dict(
        conn.execute(
            "SELECT trade_date, close FROM world_daily WHERE series = 'nifty50'"
        ).fetchall()
    )
    assert float(got[d]) == 111.5 and len(got) == len(
        fr["nifty50"]
    )  # NSE's number on that day, Yahoo's on every other day
    src = dict(
        conn.execute(
            "SELECT trade_date, source FROM world_daily WHERE series = 'nifty50'"
        ).fetchall()
    )
    assert src[d] == "nse" and src[fr["nifty50"].index[5]] == "yahoo"
    assert (
        float(
            conn.execute(
                "SELECT close FROM world_daily WHERE series = 'vix' AND trade_date = %s",
                (fr["vix"].index[300],),
            ).fetchone()[0]
        )
        == 20.5
    )
    assert ("yahoo", "^NSEI") in calls


def test_a_stand_in_is_used_only_when_nothing_real_answers_and_is_replaced_later(conn, feeds):
    fr, fetchers, _ = feeds
    spy = fr["spx"].copy()
    spy[["open", "close"]] = (
        spy[["open", "close"]] / 10
    )  # a different scale: the ETF, not the index

    def broken(sym, start, end, tz):
        raise RuntimeError("down")

    def alpaca(sym, start, end, tz):
        assert sym == "SPY"
        return rows_of(spy)

    down = {"yahoo": broken, "stooq": broken, "fred": broken, "alpaca": alpaca}
    r = world.collect(conn, now=NOW, fetchers=down, keys=["spx"])
    assert r["series"]["spx"]["sources"] == ["alpaca_SPY"] and r["series"]["spx"]["rows"] == len(
        spy
    )
    assert float(
        conn.execute(
            "SELECT close FROM world_daily WHERE series = 'spx' ORDER BY trade_date LIMIT 1"
        ).fetchone()[0]
    ) == pytest.approx(float(spy["close"].iloc[0]))
    c = wm.load(conn, ["spx"])
    assert c["spx"]["source"].eq("alpaca_SPY").all()
    r2 = world.collect(
        conn, now=NOW, fetchers=fetchers, keys=["spx"]
    )  # the index itself answers: the ETF rows go, two scales never mix
    assert r2["series"]["spx"]["sources"] == ["yahoo"]
    assert (
        conn.execute(
            "SELECT count(*) FROM world_daily WHERE series = 'spx' AND source LIKE 'alpaca%%'"
        ).fetchone()[0]
        == 0
    )
    # once real rows exist, a later outage does NOT bring the stand-in back
    with pytest.raises(
        RuntimeError, match="no world series answered"
    ):  # nothing answers: an error run, and the stand-in is NOT used
        world.collect(conn, now=NOW, fetchers=down, keys=["spx"])
    assert (
        conn.execute(
            "SELECT count(*) FROM world_daily WHERE series = 'spx' AND source LIKE 'alpaca%%'"
        ).fetchone()[0]
        == 0
    )
    assert conn.execute(
        "SELECT count(*) FROM world_daily WHERE series = 'spx' AND source = 'yahoo'"
    ).fetchone()[0] == len(spy)  # the real rows stay


def test_one_series_failing_does_not_stop_the_rest_and_all_failing_is_an_error(conn, feeds):
    _, fetchers, _ = feeds
    ok = fetchers["yahoo"]

    def yahoo(sym, start, end, tz):
        if sym == "^HSI":
            raise RuntimeError("blocked")
        return ok(sym, start, end, tz)

    r = world.collect(conn, now=NOW, fetchers=fetchers | {"yahoo": yahoo, "stooq": yahoo})
    assert (
        r["failed"] == ["hsi"] and r["series"]["hsi"]["errors"] and r["series"]["kospi"]["rows"] > 0
    )
    assert (
        conn.execute(
            "SELECT message FROM ingest_runs WHERE collector = 'world' ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        == "no data for: hsi"
    )

    def dead(sym, start, end, tz):
        raise RuntimeError("offline")

    with pytest.raises(RuntimeError, match="no world series answered"):
        world.collect(
            conn,
            now=NOW,
            fetchers={k: dead for k in ("yahoo", "stooq", "fred", "alpaca")},
            keys=["gold"],
        )
    assert (
        conn.execute(
            "SELECT status FROM ingest_runs WHERE collector = 'world' ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        == "error"
    )


def test_an_unfinished_bar_of_today_is_never_stored(conn, feeds):
    fr, fetchers, _ = feeds
    last = fr["spx"].index[-1]
    now = dt.datetime.combine(
        last, dt.time(19, 0), dt.UTC
    )  # 14:00 New York on the last bar's date: that session is still open
    world.collect(conn, now=now, fetchers=fetchers, keys=["spx"])
    stored = [
        r[0]
        for r in conn.execute(
            "SELECT trade_date FROM world_daily WHERE series = 'spx' ORDER BY 1"
        ).fetchall()
    ]
    assert last not in stored and stored[-1] == fr["spx"].index[-2]


# ----------------------------------------------------------------------------- schedule health, jobs, timers
def test_schedule_health_has_a_world_entry(conn, feeds):
    fr, fetchers, _ = feeds
    cfg = schedule_health.load_config()
    now = dt.datetime(2023, 10, 25, 12, 0, tzinfo=dt.UTC)
    item = schedule_health.world_freshness(conn, now, cfg["freshness"])
    assert (
        item["stale"]
        and item["lag"] == "never"
        and item["produced_by"] == "world"
        and item["job"] == "world"
    )  # nothing collected yet
    world.collect(conn, now=NOW, fetchers=fetchers)
    last = max(f["close_at"].iloc[-1] for f in fr.values()).to_pydatetime()
    fresh = schedule_health.world_freshness(conn, last + dt.timedelta(days=2), cfg["freshness"])
    assert not fresh["stale"] and fresh["lag"] == "0"
    old = schedule_health.world_freshness(conn, last + dt.timedelta(days=9), cfg["freshness"])
    assert old["stale"] and "19 of 19 series" in old["lag"]
    items = schedule_health.freshness(conn, last + dt.timedelta(days=9), cfg)
    assert any(i["item"] == "world markets" for i in items)
    acts = schedule_health.what_to_run(cfg, [], [old], [])
    assert any(a["jobs"] == ["world"] for a in acts)  # a stale world series offers the Run button


def test_the_world_jobs_timers_and_commands_exist():
    assert (
        "world" in jobs.JOBS
        and jobs.JOBS["world"]["argv"] == ["world"]
        and jobs.JOBS["world-study"]["argv"] == ["world-study"]
    )
    assert {"world", "world-study"} <= cli._JOBS
    p = cli.build_parser()
    assert (
        p.parse_args(["world"]).fn is cli.cmd_world
        and p.parse_args(["world-study", "--target", "gap"]).fn is cli.cmd_world_study
    )
    units = ROOT / "deploy" / "systemd"
    assert (
        "jineeei world\n" in (units / "jineeei-world.service").read_text() + "\n"
        and "OnCalendar=Mon..Sat 07:30" in (units / "jineeei-world.timer").read_text()
    )
    assert not (units / "jineeei-world-study.timer").exists()  # the study runs in the Sunday weekly chain (jineeei-weekly.timer), one study at a time
    assert "world-study" in cli.WEEKLY_JOBS
    for f in ("scripts/setup_server.sh", "scripts/update.sh"):
        t = (ROOT / f).read_text()
        assert "jineeei-world.timer" in t and "jineeei-weekly.timer" in t
    cfg = schedule_health.load_config()
    assert (
        "world" in cfg["jobs"]
        and cfg["studies"]["world-leadlag"]["job"] == "world-study"
        and "world" in cfg["persistent"]["true_for"]
    )


# ----------------------------------------------------------------------------- the API
@pytest.fixture
def api(conn, feeds, monkeypatch):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    fr, fetchers, _ = feeds
    world.collect(conn, now=NOW, fetchers=fetchers)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setattr(
        data,
        "research_connection",
        lambda: psycopg.connect(conn.test_url, options="-c default_transaction_read_only=on"),
    )
    services.CACHE.clear()
    monkeypatch.setattr(world, "collect", world.collect)
    c = TestClient(create_app())
    c.frames = fr
    return c


def test_api_catalog_and_chart(api):
    cat = api.get("/api/world/catalog").json()
    assert (
        cat["has_data"]
        and len(cat["series"]) == 19
        and cat["ranges"] == ["1M", "3M", "6M", "1Y", "3Y", "5Y", "10Y"]
    )
    spx = next(s for s in cat["series"] if s["key"] == "spx")
    assert (
        spx["close_time"] == "16:00"
        and spx["tz"] == "America/New_York"
        and spx["rows"] == 700
        and spx["sources"] == ["yahoo"]
        and not spx["stand_in"]
    )
    d = api.get(
        "/api/world/chart", params={"keys": "nifty50,spx", "range": "3Y", "view": "rebased"}
    ).json()
    assert [s["key"] for s in d["series"]] == ["nifty50", "spx"] and d["series"][0]["values"][
        0
    ] == pytest.approx(100.0)
    r = api.get(
        "/api/world/chart",
        params={"view": "ratio", "num": "nifty50", "den": "usdinr", "range": "1Y", "log": "true"},
    ).json()
    assert r["log"] is True and r["series"][0]["tip"][0]["name"] == "NIFTY 50"
    p = api.get("/api/world/chart", params={"keys": "nifty50", "view": "pct", "log": "true"}).json()
    assert p["log"] is False and p["note"]
    assert (
        api.get("/api/world/chart", params={"keys": "nope", "view": "rebased"}).status_code == 400
    )
    assert api.get("/api/world/chart", params={"keys": "spx", "range": "99Y"}).status_code == 400
    assert api.get("/api/world/chart", params={"view": "ratio", "num": "spx"}).status_code == 400


def test_api_correlations_rolling_decoupling(api):
    c = api.get(
        "/api/world/correlations",
        params={"keys": "nifty50,spx,usdinr", "window": "3Y", "freq": "daily"},
    ).json()
    assert (
        c["keys"] == ["nifty50", "spx", "usdinr"] and len(c["same"]) == 3 and c["same"][0][0] == 1.0
    )
    assert (
        c["aligned"][0][1] > 0.4 > abs(c["same"][0][1]) and "01:30 IST" in c["note"]
    )  # the planted next-day link shows when aligned, not by date
    assert (
        api.get("/api/world/correlations", params={"keys": "spx", "window": "1Y"}).status_code
        == 400
    )
    assert (
        api.get(
            "/api/world/correlations", params={"keys": "spx,nifty50", "freq": "hourly"}
        ).status_code
        == 400
    )
    r = api.get(
        "/api/world/rolling",
        params={"a": "nifty50", "b": "spx", "window": 60, "span": "10Y", "basis": "aligned"},
    ).json()
    assert (
        len(r["dates"]) == len(r["corr"]) > 100
        and r["latest"]["corr"] > 0.4
        and "vix" in r["shade"]
        and r["names"] == ["NIFTY 50", "S&P 500"]
    )
    assert (
        api.get("/api/world/rolling", params={"a": "nifty50", "b": "spx", "window": 5}).status_code
        == 400
    )
    d = api.get("/api/world/decoupling").json()
    assert (
        set(d["windows"]) == {"1M", "3M"}
        and d["windows"]["1M"]["windows"] > 10
        and "FII" in d["note"]
    )


def test_api_leadlag_card_is_experimental_until_the_lane_is_approved(api, conn):
    from jineeei.research import lanes

    c = api.get("/api/world/leadlag").json()
    assert (
        c["has_run"] is False
        and c["lane"]["id"] == "market:leadlag"
        and c["lane"]["experimental"] is True
    )
    res = ll.run(None, frames=world_frames(n=1000, mode="lag"), only=["open_close"], flows=None)
    assert res["passing"]
    ll.save(conn, res)
    card = api.get("/api/world/leadlag").json()
    assert (
        card["has_run"]
        and card["lane"]["experimental"]
        and card["passing"]
        and card["passing"][0]["when"] == "tomorrow"
        and card["passing"][0]["live"]
    )
    assert card["passing"][0]["calibration"] and card["candidates"] and card["notes"]
    lanes.set_status(
        conn, "market:leadlag", "lead", "approved for the test", actor="owner"
    )  # the owner approves the lane
    card2 = api.get("/api/world/leadlag").json()
    assert card2["lane"]["status"] == "lead" and card2["lane"]["experimental"] is False
    assert ll.gate(conn) is True and ll.lane_status(conn) == "lead"


def test_the_page_has_the_world_tab():
    js = (ROOT / "src/jineeei/web/static/app.js").read_text()
    for needle in (
        "function pageWorld",
        "/api/world/chart",
        "/api/world/correlations",
        "/api/world/rolling",
        "/api/world/decoupling",
        "/api/world/leadlag",
        "Rebased to 100",
        "Log scale",
        "Same date",
        "Aligned",
        "Tomorrow / next week",
        "experimental",
        'if (m === "WORLD") return pageWorld();',
    ):
        assert needle in js, needle


# ----------------------------------------------------------------------------- regime columns for the stock models
def test_aligned_world_features_and_the_gate(conn):
    fr = world_frames(n=400, mode="lag", start="2022-01-03")
    feats = regime.world_features(fr, KINDS)
    d = fr["nifty50"].index[50]
    prev = fr["spx"]["close"].pct_change().loc[fr["spx"].index[49]]
    assert feats.loc[d, "world_spx_ret"] == pytest.approx(
        prev
    )  # the PREVIOUS US session, known by the Indian close
    assert feats.loc[d, "world_asia_ret"] == pytest.approx(
        np.mean([fr[k]["close"].pct_change().loc[d] for k in regime.ASIA])
    )
    assert list(feats.columns) == regime.WORLD_COLS
    # stored only while the study has a passing model
    for k, f in fr.items():
        upsert(conn, "world_series", ["series", "name", "region", "kind", "tz", "close_time"], ["series"],
               [(k, META[k]["name"], META[k]["region"], META[k]["kind"], META[k]["tz"], META[k]["close_time"])])  # fmt: skip
        upsert(conn, "world_daily", ["series", "trade_date", "open", "high", "low", "close", "close_at", "source"], ["series", "trade_date"],
               [(k, i, float(r.open), float(r.open), float(r.close), float(r.close), r.close_at.to_pydatetime(), "t") for i, r in f.iterrows()])  # fmt: skip
    upsert(
        conn,
        "regime_daily",
        ["market", "as_of"],
        ["market", "as_of"],
        [("IN", i) for i in fr["nifty50"].index],
    )
    conn.commit()
    rconn = psycopg.connect(conn.test_url)
    assert (
        regime.world_update(rconn, conn, "IN") == 0
        and conn.execute(
            "SELECT count(*) FROM regime_daily WHERE world_spx_ret IS NOT NULL"
        ).fetchone()[0]
        == 0
    )  # no run yet
    res = ll.run(None, frames=world_frames(n=1000, mode="lag"), only=["open_close"], flows=None)
    ll.save(conn, res)
    n = regime.world_update(rconn, conn, "IN")
    conn.commit()
    assert n == 400 and conn.execute(
        "SELECT world_spx_ret FROM regime_daily WHERE market = 'IN' AND as_of = %s", (d,)
    ).fetchone()[0] == pytest.approx(prev, rel=1e-4)
    assert regime.world_update(rconn, conn, "US") == 0
    rconn.close()
    assert (
        pd.Series(feats["world_spx_ret"]).isna().sum() <= 2
    )  # only the first days (no earlier session) are empty


def test_every_date_sent_to_the_page_is_a_plain_iso_date(api):
    import re

    iso = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    ch = api.get("/api/world/chart", params={"keys": "nifty50,spx", "range": "1Y", "view": "rebased"}).json()
    assert iso.match(ch["base_date"]) and iso.match(ch["start"]) and iso.match(ch["end"]) and all(iso.match(x) for x in ch["dates"])
    co = api.get("/api/world/correlations", params={"keys": "nifty50,spx", "window": "1Y", "freq": "daily"}).json()
    assert iso.match(co["start"]) and iso.match(co["end"])
    ro = api.get("/api/world/rolling", params={"a": "nifty50", "b": "spx", "window": 60, "span": "3Y", "basis": "aligned"}).json()
    assert all(iso.match(x) for x in ro["dates"]) and iso.match(ro["latest"]["date"])
    de = api.get("/api/world/decoupling").json()
    for w in de["windows"].values():
        assert all(iso.match(r["start"]) and iso.match(r["end"]) for r in w["rows"])


def test_decoupling_with_stored_flows_as_the_database_returns_them(conn, api):
    """regime.flows gives a datetime index (the test frames used none): this was a 500 on the real page."""
    from jineeei.research import regime

    days = api.frames["nifty50"].index  # the same sessions the planted series have
    upsert(conn, "fii_dii_flows", ["trade_date", "category", "net_cr", "source"], ["trade_date", "category"],
           [(d, c, 100.0 if c == "FII" else -50.0, "t") for d in days for c in ("FII", "DII")])  # fmt: skip
    conn.commit()
    fl = regime.flows(conn, dt.date(2000, 1, 1), dt.date(2100, 1, 1))
    d = api.get("/api/world/decoupling")
    assert d.status_code == 200
    rows = [r for w in d.json()["windows"].values() for r in w["rows"]]
    assert rows and any(r["fii_net_cr"] is not None for r in rows) and len(fl) == len(days)
