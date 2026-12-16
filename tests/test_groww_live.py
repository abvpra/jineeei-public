"""Groww live data switched on (3 Dec 2026), with a mocked API: API usage counted per minute and shown against the rate limits, one retry on
HTTP 429, the feed's ticks built into 1-minute bars (Groww's candles replace them), the catalyst day-1 history backfill (catalyst and control
stock-days, 30-day requests, only the wanted days, resumable, kept past the retention), the catalyst-intraday test on the live feed (no longer
approx), the Data page's Groww card data and the feed in schedule health. Read-only throughout: nothing reaches an order endpoint."""

import contextlib
import datetime as dt

import pytest
from test_catalyst_intraday import DAY, bars_into, frozen, market, px  # noqa: F401
from test_groww import FakeHttp, Resp, mk
from test_groww import cfg as gcfg  # noqa: F401

from jineeei import schedule_health
from jineeei.groww import check, client, history, live
from jineeei.research import catalyst_intraday as ci

IST = client.IST
UTC = dt.UTC


def at(day, hh, mm=0):
    return dt.datetime.combine(day, dt.time(hh, mm), tzinfo=IST).astimezone(UTC)


@pytest.fixture
def lcfg(tmp_path, monkeypatch):
    monkeypatch.setenv("JINEEEI_GROWW_STATE_DIR", str(tmp_path / "groww"))
    monkeypatch.setenv("GROWW_LIVE", "1")
    c = client.load_config()
    c["groww"]["state_dir"] = str(tmp_path / "groww")
    return c


class FakeClient:
    """Answers GETs from `routes` (path -> callable(params) or answer); records every call with its parameters."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, path, params=None, manual=False):
        client.read_kind(path)  # the same read-only guard as the real client
        self.calls.append((path, dict(params or {})))
        a = self.routes[path]
        if isinstance(a, Exception):
            raise a
        return a(params) if callable(a) else a


def day_candles(day, n=375, base=100.0, fmt="iso"):
    """A full session of 1-minute candles in Groww's backtesting format (yyyy-MM-ddTHH:mm:ss, IST)."""
    out = []
    for k in range(n):
        t = dt.datetime.combine(day, dt.time(9, 15)) + dt.timedelta(minutes=k)
        out.append([t.isoformat() if fmt == "iso" else int(t.replace(tzinfo=IST).timestamp()), base, base + 0.5, base - 0.5, base + 0.1, 1000, None])
    return out


# ----------------------------------------------------------------------------- the config is switched on
def test_live_is_on_in_the_config_and_schedule_health_watches_groww():
    import tomllib

    from jineeei.config import CONFIG_DIR

    with open(CONFIG_DIR / "groww.toml", "rb") as f:
        g = tomllib.load(f)
    assert g["groww"]["live"] is True and g["live"]["bars_window_days"] == 30 and g["backfill"]["history_start"] == "2020-01-01"
    assert g["rate_limits"]["auth_per_day"] == 150
    with open(CONFIG_DIR / "schedule_health.toml", "rb") as f:
        s = tomllib.load(f)
    assert s["freshness"]["groww_enabled"] is True and s["freshness"]["produced_by"]["groww_feed"] == "groww-feed"


# ----------------------------------------------------------------------------- API usage
def test_every_request_is_counted_with_its_type_and_status(gcfg):  # noqa: F811
    seen = []
    http = FakeHttp(routes={"/holdings/user": Resp(200, {"status": "SUCCESS", "payload": {"holdings": []}}),
                            "/live-data/ltp": Resp(403, {"status": "FAILURE", "error": {"message": "plan"}})})  # fmt: skip
    c = mk(gcfg, http)
    c._usage = lambda kind, status: seen.append((kind, status))
    c.get("/holdings/user")
    with pytest.raises(client.GrowwError):
        c.get("/live-data/ltp", {"segment": "CASH", "exchange_symbols": ["NSE_X"]})
    assert seen == [("auth", 200), ("non_trading", 200), ("live_data", 403)]


def test_a_429_waits_and_tries_once_more_then_gives_up(gcfg):  # noqa: F811
    seen, slept = [], []
    http = FakeHttp(routes={"/holdings/user": [Resp(429, {}), Resp(200, {"status": "SUCCESS", "payload": {"holdings": [1]}})]})
    c = mk(gcfg, http)
    c._usage = lambda kind, status: seen.append(status)
    c.rate.sleep = slept.append
    assert c.get("/holdings/user") == {"holdings": [1]}
    assert slept == [2.0] and seen == [200, 429, 200]
    http.routes["/holdings/user"] = Resp(429, {})
    with pytest.raises(client.GrowwError, match="rate limit"):
        c.get("/holdings/user")


def test_usage_log_counts_per_minute_in_the_database_and_never_raises(conn):
    t = {"now": dt.datetime(2026, 12, 3, 4, 0, 10, tzinfo=UTC)}
    u = client.UsageLog(connect=lambda: conn, clock=lambda: t["now"])
    for status in (200, 200, 429, 500):
        u("live_data", status)
    t["now"] += dt.timedelta(minutes=1)
    u("live_data", 200)
    u("historical", None)
    rows = conn.execute("SELECT minute, kind, calls, errors, throttled FROM groww_api_usage ORDER BY minute, kind").fetchall()
    m0 = dt.datetime(2026, 12, 3, 4, 0, tzinfo=UTC)
    assert rows == [(m0, "live_data", 4, 2, 1), (m0 + dt.timedelta(minutes=1), "historical", 1, 1, 0), (m0 + dt.timedelta(minutes=1), "live_data", 1, 0, 0)]

    def broken():
        raise OSError("db down")

    bad = client.UsageLog(connect=broken, clock=lambda: t["now"])
    bad("live_data", 200)  # quiet
    assert bad._pause_until is not None


def test_the_suite_does_not_count_against_the_real_database(monkeypatch):
    assert client.default_usage()("live_data", 200) is None  # JINEEEI_GROWW_USAGE=0 in the tests: a no-op
    monkeypatch.setenv("JINEEEI_GROWW_USAGE", "1")
    assert isinstance(client.default_usage(), client.UsageLog)


def test_health_shows_usage_against_the_limits_the_feed_and_the_bars(market, lcfg):  # noqa: F811
    conn = market
    now = at(DAY, 11)
    m = now.replace(second=0)
    conn.execute("INSERT INTO groww_api_usage VALUES (%s,'live_data',150,1,0), (%s,'live_data',60,0,2), (%s,'auth',1,0,0)", (m, m - dt.timedelta(minutes=5), m))
    conn.execute("INSERT INTO live_ticks (market, symbol, price, ts, source) VALUES ('IN','S01',100,%s,'groww-ws')", (now - dt.timedelta(seconds=30),))
    bars_into(conn, "S01", {})
    h = live.health(conn, now, lcfg)
    u = {x["kind"]: x for x in h["usage"]}
    assert u["live_data"]["today"] == 210 and u["live_data"]["peak_min"] == 150
    assert u["live_data"]["per_min"] == 300 and u["live_data"]["peak_share"] == 0.5 and u["live_data"]["throttled"] == 2 and u["live_data"]["errors"] == 1
    assert u["auth"]["per_day"] == 150 and u["auth"]["today"] == 1 and u["historical"]["today"] == 0
    assert h["feed"]["state"] == "running" and h["feed"]["fresh_stocks"] == 1 and h["feed"]["age_min"] == 0.5
    assert h["bars_today"]["stocks"] == 1 and h["bars_today"]["candles"] == 375
    # no tick for longer than feed_stale_min during the session: stale, and schedule health lists it
    late = now + dt.timedelta(minutes=20)
    assert live.feed_state(conn, late, lcfg)["state"] == "stale"
    f = schedule_health.groww_feed_freshness(conn, late, {"produced_by": {"groww_feed": "groww-feed"}})
    assert f["stale"] and f["item"] == "Groww live feed" and f["produced_by"] == "groww-feed" and f["lag"] == "20 min"
    assert live.feed_state(conn, at(DAY, 17), lcfg)["state"] == "market closed"
    lcfg["groww"]["live"] = False
    assert live.feed_state(conn, late, lcfg)["state"] == "off"


# ----------------------------------------------------------------------------- the feed builds minutes from its ticks
class Feed:
    def __init__(self, script):
        self.script, self.i = script, 0
        self.subs = []

    def subscribe_ltp(self, lst):
        self.subs += [x["exchange_token"] for x in lst]

    def unsubscribe_ltp(self, lst):
        pass

    def subscribe_index_value(self, lst):
        pass

    def get_ltp(self):
        px_, ts = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return {"NSE": {"CASH": {"T1": {"ltp": px_, "tsInMillis": int(ts.timestamp() * 1000)}}}}

    def get_index_value(self):
        return {}


def test_the_feed_turns_its_ticks_into_minutes_and_the_candles_replace_them(market, lcfg):  # noqa: F811
    conn = market
    r = frozen(conn)
    sym = r["picks"][0]
    t0 = at(DAY, 9, 20)
    script = [(100.0, t0 + dt.timedelta(seconds=5)), (101.0, t0 + dt.timedelta(seconds=20)), (99.5, t0 + dt.timedelta(seconds=40)),
              (100.5, t0 + dt.timedelta(seconds=65)), (100.8, t0 + dt.timedelta(seconds=125))]  # fmt: skip
    clock = iter([s[1] for s in script] * 2)
    out = live.run_feed(lambda: contextlib.nullcontext(conn), client=object(), cfg=lcfg, feed=Feed(script), clock=lambda: next(clock), sleep=lambda s: None,
                        max_loops=len(script), imap={sym: {"exchange_token": "T1"}})  # fmt: skip
    rows = conn.execute("SELECT ts, open, high, low, close, source FROM bars_1m WHERE symbol = %s ORDER BY ts", (sym,)).fetchall()
    m = t0.replace(second=0)
    assert out["bars"] == 3
    assert rows == [(m, 100.0, 101.0, 99.5, 99.5, "ticks"), (m + dt.timedelta(minutes=1), 100.5, 100.5, 100.5, 100.5, "ticks"),
                    (m + dt.timedelta(minutes=2), 100.8, 100.8, 100.8, 100.8, "ticks")]  # fmt: skip
    assert conn.execute("SELECT price, source FROM live_ticks WHERE symbol = %s", (sym,)).fetchone() == (100.8, "groww-ws")
    # Groww's candles for the same minutes replace the ticks' minutes
    live.store_candles(conn, sym, [(m, 100.0, 101.2, 99.4, 99.6, 5000)])
    assert conn.execute("SELECT high, low, volume, source FROM bars_1m WHERE symbol = %s AND ts = %s", (sym, m)).fetchone() == (101.2, 99.4, 5000, "candles")
    # and a tick minute never overwrites a candle
    b: dict = {}
    live._tick_bar(conn, b, sym, 50.0, m + dt.timedelta(seconds=10))
    live._flush_bar(conn, sym, b[sym])
    assert conn.execute("SELECT low FROM bars_1m WHERE symbol = %s AND ts = %s", (sym, m)).fetchone()[0] == 99.4


# ----------------------------------------------------------------------------- the catalyst-intraday test on the live feed
def test_catalyst_intraday_uses_the_live_feed_and_is_no_longer_approx(market, lcfg, monkeypatch):  # noqa: F811
    conn = market
    monkeypatch.setenv("GROWW_LIVE", "1")
    r = frozen(conn)
    sym = r["picks"][0]
    # the 15-minute watch takes the Groww tick (and the high / low of the feed's minutes), not the NSE chart
    now = at(DAY, 9, 45)
    conn.execute("INSERT INTO live_ticks (market, symbol, price, ts, source) VALUES ('IN',%s,101.5,%s,'groww-ws')", (sym, now - dt.timedelta(seconds=20)))
    b: dict = {}
    for s, p_ in ((0, 100.0), (600, 102.0), (1200, 99.0)):
        live._tick_bar(conn, b, sym, p_, at(DAY, 9, 15) + dt.timedelta(seconds=s))
    live._flush_bar(conn, sym, b.pop(sym))
    conn.commit()
    asked = []
    ci.snapshot(conn, now, fetch=lambda s: asked.append(s) or [])
    assert sym not in asked  # the NSE chart is asked only for stocks the feed has no fresh tick for
    assert conn.execute("SELECT price, day_high, day_low, source FROM catalyst_intraday_ticks WHERE symbol = %s", (sym,)).fetchone() == (101.5, 102.0, 99.0, "live")
    # after the close: the day's candles are fetched for the frozen stocks without a full day, then scored from bars (not approx)
    fc = FakeClient({"/historical/candles": lambda p: {"candles": day_candles(DAY)}})
    got = live.ensure_bars(conn, DAY, ci.frozen_symbols(conn, DAY), client=fc, cfg=lcfg)
    assert got["fetched"] == len(ci.frozen_symbols(conn, DAY)) and fc.calls[0][1]["candle_interval"] == "1minute"
    assert live.ensure_bars(conn, DAY, ci.frozen_symbols(conn, DAY), client=fc, cfg=lcfg)["fetched"] == 0  # a full day is not fetched again
    out = ci.score_day(conn, DAY, send=lambda t: True)
    assert out["bars"] == len(ci.frozen_symbols(conn, DAY)) and out["snapshots"] == 0
    assert conn.execute("SELECT count(*) FROM catalyst_intraday_trades WHERE approx").fetchone()[0] == 0


def test_feed_minutes_alone_score_as_live_not_approx(market, lcfg):  # noqa: F811
    conn = market
    r = frozen(conn)
    sym = r["picks"][0]
    for k in range(375):
        conn.execute("INSERT INTO bars_1m (market, symbol, ts, open, high, low, close, source) VALUES ('IN',%s,%s,100,100.2,99.9,100,'ticks')",
                     (sym, at(DAY, 9, 15) + dt.timedelta(minutes=k)))  # fmt: skip
    conn.commit()
    out = ci.score_day(conn, DAY, send=lambda t: True)
    assert out["live"] == 1
    assert conn.execute("SELECT source, approx FROM catalyst_intraday_trades WHERE symbol = %s AND variant = 'A'", (sym,)).fetchone() == ("live", False)


# ----------------------------------------------------------------------------- the catalyst day-1 history backfill
def item(conn, sym, day, n=0):
    conn.execute("""INSERT INTO news_catalyst_items (news_id, model, prompt_version, market, symbol, published_at, release_timing, first_session, type, direction,
                    text_source, validated, bucket) VALUES (%s,'m',1,'IN',%s,%s,'after_close',%s,'order_win',1,'pdf',true,'large')""",
                 (f"n{sym}{day}{n}", sym, dt.datetime.combine(day, dt.time(18, 0), tzinfo=IST) - dt.timedelta(days=1), day))  # fmt: skip


def test_backfill_fetches_every_catalyst_day1_and_a_control_in_30_day_requests_and_resumes(market, lcfg):  # noqa: F811
    conn = market
    lcfg["backfill"]["control_stocks"] = 2
    d1, d2, d3 = dt.date(2026, 11, 2), dt.date(2026, 11, 20), dt.date(2026, 12, 1)
    item(conn, "S05", d1)
    item(conn, "S05", d2)
    item(conn, "S06", d3)
    item(conn, "S07", DAY)  # today: not yet (the day is not over)
    item(conn, "S08", dt.date(2019, 12, 31))  # before Groww's history
    conn.commit()

    def candles(p):
        a = dt.datetime.strptime(p["start_time"], "%Y-%m-%d %H:%M:%S").date()
        b = dt.datetime.strptime(p["end_time"], "%Y-%m-%d %H:%M:%S").date()
        out = []
        d = a
        while d <= b:
            if d.weekday() < 5 and p["groww_symbol"] != "NSE-S06":
                out += day_candles(d)
            d += dt.timedelta(days=1)
        return {"candles": out}

    fc = FakeClient({"/historical/candles": candles})
    now = at(DAY, 20)
    want = history.targets(conn, lcfg, DAY)
    cat = sorted(k for k, v in want.items() if v == "catalyst")
    assert cat == [("S05", d1), ("S05", d2), ("S06", d3)]
    ctrl = {k for k, v in want.items() if v == "control"}
    assert {d for _s, d in ctrl} == {d1, d2, d3} and len({s for s, _d in ctrl}) >= 2  # Nov and Dec controls, on their months' catalyst days
    r = history.run(conn, now=now, client=fc, cfg=lcfg)
    # S05's two days are 18 days apart: one 30-day request; only the wanted days are stored (not the days between)
    s05 = [c for c in fc.calls if c[1]["groww_symbol"] == "NSE-S05"]
    want05 = sorted(d for (s, d) in want if s == "S05")  # its two catalyst days (and Dec 1 if the draw made it a control that month)
    assert len(s05) == 1 and s05[0][1]["start_time"] == "2026-11-02 09:15:00" and s05[0][1]["end_time"] == f"{want05[-1]} 15:30:00"
    days = {row[0] for row in conn.execute("SELECT DISTINCT (ts AT TIME ZONE 'Asia/Kolkata')::date FROM bars_1m WHERE symbol = 'S05'")}
    assert days == set(want05)
    assert conn.execute("SELECT status, bars, tries FROM bars_1m_keep WHERE symbol = 'S06'").fetchone() == ("empty", 0, 1)
    assert r["days_empty"] >= 1 and r["catalyst"] == 3 and r["requests"] == len(fc.calls)
    assert all(c[0] == "/historical/candles" for c in fc.calls)
    # run again the same night: nothing left to fetch (S06 empty: not again today)
    n = len(fc.calls)
    again = history.run(conn, now=now + dt.timedelta(minutes=5), client=fc, cfg=lcfg)
    assert len(fc.calls) == n and again["pending_days"] == 0
    # the next night S06 is tried once more, up to max_tries
    history.run(conn, now=now + dt.timedelta(days=1), client=fc, cfg=lcfg)
    history.run(conn, now=now + dt.timedelta(days=2), client=fc, cfg=lcfg)
    history.run(conn, now=now + dt.timedelta(days=3), client=fc, cfg=lcfg)
    assert conn.execute("SELECT tries FROM bars_1m_keep WHERE symbol = 'S06'").fetchone()[0] == 3
    # the kept days survive the watchlist retention
    pruned = live.prune_bars(conn, 1, now + dt.timedelta(days=200))
    kept05 = conn.execute("SELECT count(*) FROM bars_1m_keep WHERE symbol = 'S05' AND status = 'ok'").fetchone()[0]  # later nights add Dec 3 if S05 is a control
    assert kept05 >= len(want05) and conn.execute("SELECT count(*) FROM bars_1m WHERE symbol = 'S05'").fetchone()[0] == kept05 * 375 and pruned >= 0
    p = history.progress(conn)  # S05 twice, and S07 (day 1 = Dec 3) once Dec 3 is over
    assert p["by"]["catalyst"]["ok"] == 3 and p["by"]["catalyst"]["empty"] == 1 and p["first"] == d1


def test_backfill_stops_at_the_request_cap_newest_first_and_on_a_rate_limit(market, lcfg):  # noqa: F811
    conn = market
    lcfg["backfill"]["control_stocks"] = 0
    for i, d in enumerate((dt.date(2026, 9, 1), dt.date(2026, 10, 15), dt.date(2026, 12, 1))):
        item(conn, f"S1{i}", d)
    conn.commit()
    fc = FakeClient({"/historical/candles": lambda p: {"candles": day_candles(dt.datetime.strptime(p["start_time"][:10], "%Y-%m-%d").date())}})
    r = history.run(conn, now=at(DAY, 20), client=fc, cfg=lcfg, max_requests=1)
    assert r["requests"] == 1 and r["left"] == 2 and fc.calls[0][1]["groww_symbol"] == "NSE-S12"  # the newest day first
    fc.routes["/historical/candles"] = client.GrowwError("Groww rate limit reached; try again in a minute.")
    r = history.run(conn, now=at(DAY, 20), client=fc, cfg=lcfg)
    assert r.get("stopped") and r["requests"] == 1 and r["left"] == 1
    lcfg["groww"]["live"] = False
    assert history.run(conn, now=at(DAY, 20), client=fc, cfg=lcfg) == {"skipped": "groww.live is false"}


def test_control_stocks_are_liquid_random_and_fixed_per_month(market):  # noqa: F811
    a = history.control_stocks(market, dt.date(2026, 12, 1), 5, 10)
    assert a == history.control_stocks(market, dt.date(2026, 12, 1), 5, 10) and len(a) == 5
    assert set(a) <= {f"S{i}" for i in range(30, 40)}  # among the 10 most traded


def test_windows_group_days_within_the_request_span():
    D = dt.date
    assert history.windows([D(2026, 1, 1), D(2026, 1, 30), D(2026, 1, 31), D(2026, 3, 5)], 30) == [
        [D(2026, 1, 1), D(2026, 1, 30)], [D(2026, 1, 31)], [D(2026, 3, 5)]]


def test_the_minute_study_says_where_its_bars_come_from():
    from jineeei.research import news_minute as nm

    assert "random liquid control" in (nm.__doc__ or "")


# ----------------------------------------------------------------------------- still read-only
def test_nothing_new_reaches_an_order_endpoint():
    assert check.scan_for_order_endpoints() == [] and check.allowlist_refuses_orders() == []
    with pytest.raises(client.ReadOnlyViolation):
        FakeClient({}).get("/order/" + "create")


# ----------------------------------------------------------------------------- the commands and the one-off backfill unit
def test_news_minute_sync_command_and_the_backfill_unit(monkeypatch):
    from pathlib import Path

    from jineeei import cli

    a = cli.build_parser().parse_args(["news-minute-sync", "--max-requests", "50", "--study"])
    assert a.max_requests == 50 and a.study
    root = Path(__file__).resolve().parents[1]
    unit = (root / "deploy/systemd/jineeei-news-minute-backfill.service").read_text()
    assert "ExecStart=/opt/jineeei/.venv/bin/jineeei news-minute-sync --study" in unit and "User=jineeei" in unit and "ProtectSystem=strict" in unit
    up = (root / "scripts/update.sh").read_text()
    assert "start --no-block jineeei-news-minute-backfill.service" in up and '".[ml,groww]"' in up
    monkeypatch.setenv("GROWW_LIVE", "0")
    assert cli._news_minute_nightly() == "minute bars skipped (groww.live off)"


def test_data_page_endpoint_has_no_secrets(conn, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from jineeei.web import services
    from jineeei.web.server import create_app

    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("JINEEEI_GROWW_STATE_DIR", str(tmp_path / "groww"))
    monkeypatch.setenv("GROWW_LIVE", "1")
    monkeypatch.setenv("GROWW_API_KEY", "gwKEY-secret-value-123456")
    monkeypatch.setenv("GROWW_TOTP_SECRET", "JBSWY3DPEHPK3PXP")
    services.CACHE.clear()
    conn.execute("INSERT INTO groww_api_usage VALUES (now(), 'historical', 12, 0, 0)")
    conn.commit()
    r = TestClient(create_app()).get("/api/groww/health")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["live"] is True and j["configured"] is True and {u["kind"] for u in j["usage"]} == {"live_data", "historical", "non_trading", "auth"}
    assert next(u for u in j["usage"] if u["kind"] == "historical")["today"] == 12 and "feed" in j and "backfill" in j
    assert "gwKEY-secret" not in r.text and "JBSWY3DPEHPK3PXP" not in r.text


def test_a_candle_with_empty_prices_is_skipped_instead_of_failing_the_sync():
    from jineeei.groww import live

    out = live._candles({"candles": [[1_700_000_000, 10, 11, 9, 10.5, 100], [1_700_000_060, None, None, None, None, None], [1_700_000_120, "x", 1, 1, 1, 1], [1_700_000_180, 10.5, 11, 10, 10.8, None]]})
    assert [c[4] for c in out] == [10.5, 10.8] and out[1][5] is None
