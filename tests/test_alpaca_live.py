"""US live prices from Alpaca's real-time IEX feed: latest trade / quote / 1-minute bars, batched calls, "live (IEX)" and "15+ min late" labels,
the fallback to the delayed feed, no key outside the environment, and the Trades price path for the US."""

import datetime as dt
import re
from pathlib import Path

import pytest
import requests
import universe_help
from test_trades import mkt  # noqa: F401  (a market with synthetic US and India prices)

from jineeei import alpaca_live
from jineeei.web import live, pricebook, trades_service

ROOT = Path(__file__).parent.parent
NOW = dt.datetime(2026, 12, 3, 15, 0, tzinfo=dt.UTC)  # 10:00 New York
KEY, SECRET = "PKTESTKEY123", "SECRETTESTVALUE456"


def iso(minutes_ago: float) -> str:
    return (NOW - dt.timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


class Resp:
    def __init__(self, body, status=200):
        self._b, self.status_code, self.ok, self.text = body, status, status < 400, str(body)

    def json(self):
        if isinstance(self._b, Exception):
            raise self._b
        return self._b


class Http:
    """A scripted `requests`: routes by path, remembers every call."""

    def __init__(self, routes=None, status=200, raises=None):
        self.routes, self.status, self.raises, self.calls = routes or {}, status, raises, []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        if self.raises:
            raise self.raises
        path = url.split("data.alpaca.markets")[1]
        body = self.routes.get(path, {})
        return Resp(body(params) if callable(body) else body, self.status)

    exceptions = requests.exceptions
    RequestException = requests.RequestException


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("ALPACA_KEY_ID", KEY)
    monkeypatch.setenv("ALPACA_SECRET_KEY", SECRET)
    live.CACHE._d.clear()


def trade(p, mins=1.0):
    return {"t": iso(mins), "p": p, "s": 100, "x": "V"}


def quote(bid, ask, mins=1.0):
    return {"t": iso(mins), "bp": bid, "ap": ask, "bs": 1, "as": 1}


# ------------------------------------------------------------------ what counts as a print
def test_a_fresh_trade_is_a_print_and_an_old_or_empty_one_is_not():
    assert alpaca_live.parse_trade(trade(101.5, 2), NOW, 15) == {"price": 101.5, "as_of": (NOW - dt.timedelta(minutes=2)).isoformat(timespec="seconds"), "age_s": 120, "kind": "trade"}
    assert alpaca_live.parse_trade(trade(101.5, 16), NOW, 15) is None  # older than the delayed feed would be
    assert alpaca_live.parse_trade(trade(0, 1), NOW, 15) is None and alpaca_live.parse_trade(None, NOW, 15) is None and alpaca_live.parse_trade({}, NOW, 15) is None
    assert alpaca_live.parse_trade(trade(10, -1), NOW, 15)["age_s"] == 0  # a clock a little ahead never gives a negative age


def test_a_quote_mid_counts_only_when_fresh_tight_and_sane():
    assert alpaca_live.parse_quote(quote(99.9, 100.1), NOW, 15, 0.015)["price"] == 100.0
    assert alpaca_live.parse_quote(quote(99.9, 100.1, 20), NOW, 15, 0.015) is None  # stale
    assert alpaca_live.parse_quote(quote(90, 110), NOW, 15, 0.015) is None  # a 20% spread is not a price
    assert alpaca_live.parse_quote(quote(100.2, 100.1), NOW, 15, 0.015) is None  # crossed
    assert alpaca_live.parse_quote(quote(0, 100.1), NOW, 15, 0.015) is None  # no bid


# ------------------------------------------------------------------ the batched call
def test_latest_asks_iex_once_for_all_symbols_and_the_quote_only_for_the_rest():
    http = Http({
        "/v2/stocks/trades/latest": {"trades": {"AAPL": trade(190.25), "MSFT": trade(400.0, 30), "TINY": trade(5.0, 40)}},
        "/v2/stocks/quotes/latest": {"quotes": {"MSFT": quote(399.9, 400.1), "TINY": quote(4, 6)}},
    })
    r = alpaca_live.latest(["aapl", "MSFT", "tiny", "AAPL", "NOPE"], NOW, http=http)
    assert r["error"] is None
    assert r["prices"]["AAPL"]["kind"] == "trade" and r["prices"]["AAPL"]["price"] == 190.25
    assert r["prices"]["MSFT"]["kind"] == "quote" and r["prices"]["MSFT"]["price"] == 400.0  # its last trade was 30 min old
    assert "TINY" not in r["prices"] and "NOPE" not in r["prices"]  # a wide quote / nothing at all: no IEX print
    paths = [c["url"].split("alpaca.markets")[1] for c in http.calls]
    assert paths == ["/v2/stocks/trades/latest", "/v2/stocks/quotes/latest"]  # two calls, not one per symbol
    assert http.calls[0]["params"] == {"symbols": "AAPL,MSFT,NOPE,TINY", "feed": "iex"} and http.calls[1]["params"]["feed"] == "iex"
    assert http.calls[1]["params"]["symbols"] == "MSFT,NOPE,TINY"  # AAPL had a trade


def test_every_symbol_with_a_trade_needs_no_quote_call():
    http = Http({"/v2/stocks/trades/latest": {"trades": {"AAPL": trade(1.0), "MSFT": trade(2.0)}}})
    assert set(alpaca_live.latest(["AAPL", "MSFT"], NOW, http=http)["prices"]) == {"AAPL", "MSFT"} and len(http.calls) == 1


def test_the_keys_travel_in_headers_only(monkeypatch):
    http = Http({"/v2/stocks/trades/latest": {"trades": {"AAPL": trade(1.0)}}})
    alpaca_live.latest(["AAPL"], NOW, http=http)
    c = http.calls[0]
    assert c["headers"] == {"APCA-API-KEY-ID": KEY, "APCA-API-SECRET-KEY": SECRET}
    assert KEY not in c["url"] and KEY not in str(c["params"]) and SECRET not in str(c["params"])


@pytest.mark.parametrize(
    "http, text",
    [
        (Http(status=403), "refused"),
        (Http(status=401), "refused"),
        (Http(status=429), "rate limit"),
        (Http(status=500), "HTTP 500"),
        (Http(raises=requests.ConnectionError("boom")), "isn't reachable"),
        (Http({"/v2/stocks/trades/latest": ValueError("not json")}), "could not be read"),
    ],
)
def test_latest_never_raises_and_the_error_never_carries_a_key(http, text):
    r = alpaca_live.latest(["AAPL"], NOW, http=http)
    assert r["prices"] == {} and text in r["error"] and KEY not in r["error"] and SECRET not in r["error"]


def test_no_keys_or_switched_off_means_no_call_and_a_reason(monkeypatch):
    http = Http({"/v2/stocks/trades/latest": {"trades": {"AAPL": trade(1.0)}}})
    monkeypatch.delenv("ALPACA_KEY_ID")
    r = alpaca_live.latest(["AAPL"], NOW, http=http)
    assert r["prices"] == {} and "keys aren't set" in r["error"] and not http.calls
    monkeypatch.setenv("ALPACA_KEY_ID", KEY)
    r = alpaca_live.latest(["AAPL"], NOW, cfg=alpaca_live.load_config() | {"enabled": False}, http=http)
    assert r["prices"] == {} and "switched off" in r["error"] and not http.calls
    assert alpaca_live.latest([], NOW, http=http) == {"prices": {}, "error": None}


def test_one_minute_bars_come_from_iex_and_follow_the_pages():
    pages = iter([
        {"bars": [{"t": "2026-12-03T14:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10}], "next_page_token": "p2"},
        {"bars": [{"t": "2026-12-03T14:31:00Z", "o": 1.5, "h": 1.6, "l": 1.4, "c": 1.55, "v": None}], "next_page_token": None},
    ])
    http = Http({"/v2/stocks/AAPL/bars": lambda p: next(pages)})
    rows = alpaca_live.bars_1m("aapl", NOW - dt.timedelta(hours=1), NOW, http=http)
    assert [r["close"] for r in rows] == [1.5, 1.55] and rows[0]["ts"] == dt.datetime(2026, 12, 3, 14, 30, tzinfo=dt.UTC) and rows[1]["volume"] == 0
    assert all(c["params"]["feed"] == "iex" and c["params"]["timeframe"] == "1Min" for c in http.calls) and http.calls[1]["params"]["page_token"] == "p2"
    with pytest.raises(alpaca_live.IexError):
        alpaca_live.bars_1m("AAPL", NOW, NOW, http=Http(status=403))


def test_keys_are_in_the_environment_only():
    cfg = alpaca_live.load_config()
    assert not [k for k in cfg if "key" in k.lower() or "secret" in k.lower()] and cfg["feed"] == "iex" and cfg["max_age_min"] == 15
    src = (ROOT / "src/jineeei/alpaca_live.py").read_text()
    assert not re.search(r"[\"']PK[A-Z0-9]{8,}", src) and "os.environ" not in src  # no key in the source: they come from config.get_settings(), which reads the environment
    env = (ROOT / ".env.example").read_text()
    assert "ALPACA_KEY_ID=\n" in env and "ALPACA_SECRET_KEY=\n" in env


# ------------------------------------------------------------------ the Trades price path
@pytest.fixture
def us_open(conn, monkeypatch):
    monkeypatch.setattr(trades_service, "market_hours", lambda c, m, now: {"open": m == "US" and now == NOW or m == "IN", "session_today": True})
    monkeypatch.setattr(trades_service.trades, "last_close", lambda c, m, s: (dt.date(2026, 12, 2), 100.0))
    return conn


def delayed_feed(monkeypatch, prices: dict[str, float]):
    """The delayed consolidated feed: the 5-minute bars of live.intraday (last bar 09:40 New York)."""

    def fake(market, sym):
        if sym not in prices:
            raise live.LiveError("no bars", "none")
        return {"date": "2026-12-03", "source": "Alpaca", "tz": "New York", "points": [["09:40", prices[sym], 1000]]}

    monkeypatch.setattr(live, "intraday", fake)


def test_us_prices_are_live_iex_where_there_is_a_print_and_15_minutes_late_elsewhere(us_open, monkeypatch):
    http = Http({"/v2/stocks/trades/latest": {"trades": {"AAPL": trade(190.25, 0.5)}}, "/v2/stocks/quotes/latest": {"quotes": {}}})
    real = alpaca_live.latest
    monkeypatch.setattr(alpaca_live, "latest", lambda syms, now, cfg=None, http_=http: real(syms, now, cfg, http=http_))  # the real client on a scripted network
    delayed_feed(monkeypatch, {"AAPL": 188.0, "THIN": 12.5})
    out = trades_service.prices(us_open, "US", ["AAPL", "THIN"], NOW)["prices"]
    a, t = out["AAPL"], out["THIN"]
    assert a["price"] == 190.25 and a["label"] == "live (IEX)" and a["source"] == "Alpaca IEX" and a["feed"] == "iex" and a["kind"] == "trade" and a["age_min"] == 0
    assert t["price"] == 12.5 and t["label"] == "15+ min late" and t["source"] == "Alpaca" and "no IEX print" in t["fallback"]
    assert "fallback" not in a and a["close"] == 100.0


def test_when_iex_is_refused_every_us_stock_falls_back_to_the_delayed_feed_with_the_reason(us_open, monkeypatch):
    monkeypatch.setattr(alpaca_live, "latest", lambda *a, **k: {"prices": {}, "error": "Alpaca refused the IEX request (HTTP 403): check the keys and the data plan"})
    delayed_feed(monkeypatch, {"AAPL": 188.0})
    r = trades_service.prices(us_open, "US", ["AAPL"], NOW)["prices"]["AAPL"]
    assert r["label"] == "15+ min late" and r["price"] == 188.0 and "refused" in r["fallback"]
    pricebook.MEMO.clear()  # the price book keeps a row for 15 s
    delayed_feed(monkeypatch, {})  # both feeds down: the last close, with the error
    r = trades_service.prices(us_open, "US", ["AAPL"], NOW)["prices"]["AAPL"]
    assert r["source"] == "close" and r["price"] == 100.0 and r["label"] == "close" and r["error"]


def test_a_shut_market_and_india_never_ask_iex(us_open, monkeypatch):
    calls = []
    monkeypatch.setattr(alpaca_live, "latest", lambda *a, **k: calls.append(a) or {"prices": {}, "error": None})
    delayed_feed(monkeypatch, {"AAPL": 188.0})
    shut = NOW + dt.timedelta(hours=9)
    r = trades_service.prices(us_open, "US", ["AAPL"], shut)["prices"]["AAPL"]
    assert r["source"] == "close" and not calls
    trades_service.prices(us_open, "IN", ["INFY"], NOW)
    assert not calls


def test_the_iex_call_is_batched_and_cached_for_the_refresh(us_open, monkeypatch):
    calls = []

    def fake(symbols, now, cfg=None, http=None):
        calls.append(list(symbols))
        return {"prices": {s: {"price": 10.0 + i, "as_of": NOW.isoformat(), "age_s": 5, "kind": "trade"} for i, s in enumerate(symbols)}, "error": None}

    monkeypatch.setattr(alpaca_live, "latest", fake)
    syms = ["MSFT", "AAPL", "NVDA"]
    r1 = trades_service.prices(us_open, "US", syms, NOW)["prices"]
    r2 = trades_service.prices(us_open, "US", syms, NOW)["prices"]  # the next refresh within 15 s
    assert calls == [["AAPL", "MSFT", "NVDA"]] and r1 == r2  # one batched call for the three stocks
    assert {v["label"] for v in r1.values()} == {"live (IEX)"}


def test_trades_watch_us_alerts_on_the_iex_price_and_says_so(mkt, monkeypatch):  # noqa: F811
    conn = mkt
    import json

    from jineeei import notify
    from jineeei.research import paper, trade_messages, trades

    paper.float_numeric(conn)
    syms = [r[0] for r in conn.execute("SELECT symbol FROM instruments WHERE market = 'US' ORDER BY symbol").fetchall()]
    sym, lc = next((s_, trades.last_close(conn, "US", s_)) for s_ in syms if trades.last_close(conn, "US", s_))
    trades.ensure_account(conn, "US", today=dt.date(2026, 11, 2))
    last = lc[1]
    lc_at = dt.datetime.combine(lc[0] - dt.timedelta(days=2), dt.time(15), dt.UTC)  # bought two sessions before the last stored day
    t = trades.record_fill(conn, "US", symbol=sym, side="buy", qty=round(40 / last, 4), price=last, filled_at=lc_at, now=lc_at)
    conn.execute("UPDATE trades SET levels = levels || %s::jsonb WHERE id = %s", (json.dumps({"stop": last * 0.95}), t["id"]))
    conn.commit()
    sent = []
    monkeypatch.setattr(notify, "send", lambda m: sent.append(m) or True)
    monkeypatch.setattr(trades_service, "market_hours", lambda c, m, now: {"open": True, "session_today": True})
    http = Http({"/v2/stocks/trades/latest": {"trades": {sym: trade(last * 0.94, 0.3)}}})
    real = alpaca_live.latest
    monkeypatch.setattr(alpaca_live, "latest", lambda syms, now, cfg=None, http_=http: real(syms, now, cfg, http=http_))
    delayed_feed(monkeypatch, {})  # the delayed feed is not even needed
    r = trade_messages.watch(conn, "US", now=NOW)
    assert r["alerts"] == [f"{sym}:stop"] and "[live (IEX)]" in sent[0] and "under the stop" in sent[0]
    assert [c["params"]["feed"] for c in http.calls] == ["iex"]


# ------------------------------------------------------------------ /api/live/US (Markets page index ETFs)
def _ny(day, h, m):
    return dt.datetime.combine(day, dt.time(h, m), tzinfo=alpaca_live.NY).astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _etf_http(day, prev):
    bars = {}
    for k, s in enumerate(["SPY", "QQQ", "IWM", "DIA"]):
        bars[s] = [{"t": _ny(prev, 15, 59), "c": 100.0 + k},
                   {"t": _ny(prev, 17, 0), "c": 1.0},  # after hours: never the previous close
                   {"t": _ny(day, 9, 30), "c": 101.0 + k}, {"t": _ny(day, 9, 31), "c": 102.0 + k}]
    return Http({"/v2/stocks/bars": {"bars": bars},
                 "/v2/stocks/trades/latest": {"trades": {"SPY": {"t": _ny(day, 9, 59), "p": 110.0, "s": 100, "x": "V"}}}})


def test_us_index_etfs_from_iex_bars_prev_close_and_the_latest_trade(monkeypatch):
    alpaca_live._INDEX_CACHE.clear()
    now = dt.datetime(2026, 12, 3, 15, 0, tzinfo=dt.UTC)  # 10:00 New York
    http = _etf_http(dt.date(2026, 12, 3), dt.date(2026, 12, 2))
    x = alpaca_live.index_live(now, http=http)
    by = {i["symbol"]: i for i in x["indices"]}
    assert x["error"] is None and x["session"] == "2026-12-03" and list(by) == ["SPY", "QQQ", "IWM", "DIA"]
    q = by["QQQ"]
    assert q["prev_close"] == 101.0 and q["price"] == 103.0 and q["chg"] == pytest.approx(103 / 101 - 1) and q["points"] == [["09:30", 102.0], ["09:31", 103.0]]
    assert by["SPY"]["price"] == 110.0 and by["SPY"]["points"][-1][1] == 110.0  # the latest IEX trade is the last point
    bar_calls = [c for c in http.calls if c["url"].endswith("/v2/stocks/bars")]
    assert len(bar_calls) == 1 and bar_calls[0]["params"]["symbols"] == "SPY,QQQ,IWM,DIA" and bar_calls[0]["params"]["feed"] == "iex"
    n = len(http.calls)
    alpaca_live.index_live(now + dt.timedelta(seconds=20), http=http)  # cached for 30 s
    assert len(http.calls) == n
    alpaca_live.index_live(now + dt.timedelta(seconds=40), http=http)
    assert len(http.calls) > n


def test_us_index_etfs_report_an_error_not_a_crash(monkeypatch):
    alpaca_live._INDEX_CACHE.clear()
    x = alpaca_live.index_live(NOW, http=Http(status=403))
    assert x["indices"] == [] and "refused" in x["error"]


def test_api_live_us_has_the_etfs_and_the_market_hours(mkt, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    from jineeei.web import server
    from jineeei.web.jobs import JobRunner

    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)

    alpaca_live._INDEX_CACHE.clear()
    monkeypatch.setattr(alpaca_live, "bars_multi", lambda syms, a, b, http=None: {s: [(dt.datetime(2026, 12, 3, 14, 31, tzinfo=dt.UTC), 100.0 + k),
                                                                                    (dt.datetime(2026, 12, 3, 14, 32, tzinfo=dt.UTC), 101.0 + k)] for k, s in enumerate(["SPY", "QQQ", "IWM", "DIA"])})  # fmt: skip
    monkeypatch.setattr(alpaca_live, "latest", lambda *a, **k: {"prices": {}, "error": None})
    monkeypatch.setattr(alpaca_live, "enabled", lambda cfg=None: True)
    monkeypatch.setattr(trades_service, "market_hours", lambda c, m, now=None: {"open": False, "opens": "o", "closes": "c", "session_today": True})
    r = TestClient(server.create_app(JobRunner())).get("/api/live/US")
    assert r.status_code == 200
    j = r.json()
    assert [i["symbol"] for i in j["indices"]] == ["SPY", "QQQ", "IWM", "DIA"] and j["hours"]["open"] is False and j["session"]
    assert set(j["indices"][0]) == {"name", "symbol", "price", "chg", "prev_close", "age_min", "points"}


# ------------------------------------------------------------------ the Markets page's US movers
def plant_us_liquid(conn, syms):
    universe_help.plant(conn, "US_LIQ", "US", dt.date(2026, 10, 16), syms)


@pytest.fixture(autouse=True)
def _restore_universe():
    yield
    universe_help.restore()


def test_us_movers_use_one_batched_call_and_a_60_second_cache(mkt, monkeypatch):
    conn = mkt
    syms = [r[0] for r in conn.execute("SELECT symbol FROM instruments WHERE market = 'US' ORDER BY symbol LIMIT 4")]
    plant_us_liquid(conn, syms)
    prev = dict(conn.execute("SELECT i.symbol, o.close::float8 FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                             "WHERE i.market = 'US' AND o.trade_date = '2026-10-16'"))  # fmt: skip
    now = dt.datetime(2026, 10, 19, 15, 0, tzinfo=dt.UTC)  # 11:00 New York, a Monday
    monkeypatch.setattr(alpaca_live, "_MOVERS", {"at": None, "data": None})
    monkeypatch.setattr(trades_service, "market_hours", lambda c, m, n: {"open": True, "session_today": True})
    calls = []

    def fake(symbols, now_, cfg=None):
        calls.append(list(symbols))
        px = {syms[0]: prev[syms[0]] * 1.04, syms[1]: prev[syms[1]] * 0.95, syms[2]: prev[syms[2]]}  # the 4th has no print
        return {"prices": {s: {"price": p, "as_of": now_.isoformat(), "age_s": 5, "kind": "trade"} for s, p in px.items()}, "error": None}

    monkeypatch.setattr(alpaca_live, "latest", fake)
    m = alpaca_live.movers(conn, now)
    assert len(calls) == 1 and calls[0] == syms  # one batched call for the whole list
    assert m["source"] == "live" and [r["symbol"] for r in m["gainers"]] == [syms[0]] and [r["symbol"] for r in m["losers"]] == [syms[1]]
    assert m["breadth"]["n"] == 3 and (m["breadth"]["up"], m["breadth"]["down"], m["breadth"]["flat"]) == (1, 1, 1)
    assert alpaca_live.movers(conn, now + dt.timedelta(seconds=59)) is m and len(calls) == 1  # cached
    alpaca_live.movers(conn, now + dt.timedelta(seconds=61))
    assert len(calls) == 2  # expired


def test_us_movers_when_closed_are_the_last_session_and_make_no_call(mkt, monkeypatch):
    conn = mkt
    syms = [r[0] for r in conn.execute("SELECT symbol FROM instruments WHERE market = 'US' ORDER BY symbol LIMIT 4")]
    plant_us_liquid(conn, syms)
    monkeypatch.setattr(alpaca_live, "_MOVERS", {"at": None, "data": None})
    monkeypatch.setattr(trades_service, "market_hours", lambda c, m, n: {"open": False, "session_today": True})
    monkeypatch.setattr(alpaca_live, "latest", lambda *a, **k: pytest.fail("no price call when closed"))
    m = alpaca_live.movers(conn, dt.datetime(2026, 10, 19, 23, 0, tzinfo=dt.UTC))
    assert m["source"] == "close" and m["as_of"] == "2026-10-16" and m["breadth"]["n"] == 4
