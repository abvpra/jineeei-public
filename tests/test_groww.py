# ruff: noqa: F811
"""Groww (read-only) with a mocked API: TOTP login, the daily reset and re-login, one alert on a failed login, secrets never
in logs or errors, no order endpoint anywhere, the .env check, the sync (matching, never twice, audit rows), the live price
provider and its fallback, the 15:20 snapshot timing, 1-minute bars and their retention, and the WebSocket scope."""

import contextlib
import datetime as dt
import json
import logging
import os
import re
import stat
from pathlib import Path

import pyotp
import pytest
import universe_help
from test_trades import (  # noqa: F401
    CLOSE,
    SYMS,
    acct,
    at,
    close_of,
    fixed_clock,
    loose_sizing,
    mkt,
    no_diversify,
    put_eval,
)

from jineeei.groww import check, client, live, sync
from jineeei.research import trade_advice, trades
from jineeei.web import live as nse_live
from jineeei.web import pricebook, trades_service

D = dt.date
UTC = dt.UTC
IST = client.IST
KEY = "gwKEY-abcdefghijklmnop-0123456789"  # gitleaks:allow (fake value: tests that secrets are redacted)
SECRET = pyotp.random_base32()
TOKEN = "eyJhbGciOiJIUzI1NiJ9.eyJleHAiOjE5MDAwMDAwMDB9.c2lnbmF0dXJlLXNlY3JldA"  # gitleaks:allow (fake value: tests that secrets are redacted)


# ----------------------------------------------------------------------------- fakes
class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body if body is not None else {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class FakeHttp:
    """Records every request. `login` answers the token POST; `routes` maps a GET path to an answer (or a list of answers)."""

    def __init__(self, login=None, routes=None):
        self.login = login if login is not None else [Resp(200, {"token": TOKEN})]
        self.routes = routes or {}
        self.posts, self.gets = [], []

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append({"url": url, "headers": headers, "json": json})
        r = self.login.pop(0) if len(self.login) > 1 else self.login[0]
        if isinstance(r, Exception):
            raise r
        return r

    def get(self, url, params=None, headers=None, timeout=None):
        path = url.split("/v1", 1)[1]
        self.gets.append({"path": path, "params": params, "headers": headers})
        for prefix, ans in self.routes.items():
            if path == prefix or path.startswith(prefix):
                if isinstance(ans, list):
                    return ans.pop(0) if len(ans) > 1 else ans[0]
                return ans(path, params) if callable(ans) else ans
        return Resp(404, {"status": "FAILURE", "error": {"message": "no route"}})


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("JINEEEI_GROWW_STATE_DIR", str(tmp_path / "groww"))
    c = client.load_config()
    c["groww"]["state_dir"] = str(tmp_path / "groww")
    return c


def mk(cfg, http=None, *, t=dt.datetime(2026, 11, 2, 4, 0, tzinfo=UTC), alerts=None, key=KEY, secret=SECRET):
    rate = client.RateLimiter(cfg["rate_limits"], clock=lambda: 0.0, sleep=lambda s: None)
    rate.acquire = lambda kind: 0.0  # the limiter has its own test
    return client.GrowwClient(cfg, api_key=key, totp_secret=secret, http=http or FakeHttp(), clock=Clock(t),
                              notify_fn=(alerts.append if alerts is not None else (lambda m: None)), rate=rate)  # fmt: skip


# ----------------------------------------------------------------------------- login
def test_totp_login_uses_a_valid_code_and_stores_the_token_privately(cfg):
    http = FakeHttp(routes={"/holdings/user": Resp(200, {"status": "SUCCESS", "payload": {"holdings": []}})})
    c = mk(cfg, http)
    assert c.get("/holdings/user") == {"holdings": []}
    assert len(http.posts) == 1 and http.posts[0]["url"] == client.TOKEN_URL
    body = http.posts[0]["json"]
    assert body["key_type"] == "totp" and pyotp.TOTP(SECRET).verify(body["totp"], valid_window=1)
    assert http.posts[0]["headers"]["Authorization"] == "Bearer " + KEY
    assert http.gets[0]["headers"]["Authorization"] == "Bearer " + TOKEN
    f = Path(cfg["groww"]["state_dir"]) / "session.json"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600 and f.stat().st_uid == os.geteuid()
    assert stat.S_IMODE(f.parent.stat().st_mode) == 0o700
    # a second process (new client) the same day reuses the session: one login a day
    http2 = FakeHttp(routes=http.routes)
    mk(cfg, http2).get("/holdings/user")
    assert http2.posts == []


def test_loose_session_file_is_not_trusted(cfg):
    mk(cfg).token()
    f = Path(cfg["groww"]["state_dir"]) / "session.json"
    os.chmod(f, 0o644)
    http = FakeHttp()
    mk(cfg, http).token()
    assert len(http.posts) == 1  # logged in again instead of using a file others could read


def test_daily_reset_and_401_log_in_again(cfg):
    before = dt.datetime(2026, 11, 2, 0, 0, tzinfo=UTC)  # 05:30 IST: still the previous token day
    c = mk(cfg, FakeHttp())
    c.clock = Clock(before)
    c.token()
    assert c.token_expiry() is not None
    http = FakeHttp()
    c2 = mk(cfg, http, t=dt.datetime(2026, 11, 2, 0, 45, tzinfo=UTC))  # 06:15 IST: after the daily reset
    c2.token()
    assert len(http.posts) == 1
    # Groww ends the token early: 401 -> one fresh login, the call retried once
    calls = {"n": 0}

    def holdings(path, params):
        calls["n"] += 1
        return Resp(401, {"status": "FAILURE", "error": {"message": "expired"}}) if calls["n"] == 1 else Resp(200, {"holdings": []})

    http3 = FakeHttp(routes={"/holdings/user": holdings})
    c3 = mk(cfg, http3, t=dt.datetime(2026, 11, 2, 5, 0, tzinfo=UTC))
    assert c3.get("/holdings/user") == {"holdings": []}
    assert calls["n"] == 2 and len(http3.posts) == 1


def test_failed_login_alerts_once_and_does_not_loop(cfg):
    alerts = []
    http = FakeHttp(login=[Resp(400, {"error": {"displayMessage": "Invalid TOTP"}})])
    c = mk(cfg, http, alerts=alerts)
    with pytest.raises(client.GrowwUnavailable, match="login failed"):
        c.token()
    assert len(http.posts) == 1 and len(alerts) == 1
    # automatic calls during the cool-down: no request at all
    for _ in range(3):
        with pytest.raises(client.GrowwUnavailable, match="next automatic try"):
            c.token()
    assert len(http.posts) == 1
    # a manual sync tries once more; still failing: no second alert the same day
    with pytest.raises(client.GrowwUnavailable):
        c.token(manual=True)
    assert len(http.posts) == 2 and len(alerts) == 1
    # a network error is a failure too, never a crash
    c2 = mk(cfg, FakeHttp(login=[client.requests.ConnectionError("down")]), alerts=alerts, t=c.clock.t + dt.timedelta(hours=2))
    with pytest.raises(client.GrowwUnavailable):
        c2.token()
    assert len(alerts) == 1  # still the same day


def test_login_cap_per_day(cfg):
    cfg["groww"]["max_logins_per_day"] = 2
    http = FakeHttp(login=[Resp(500, {})])
    c = mk(cfg, http)
    for _ in range(2):
        with pytest.raises(client.GrowwUnavailable):
            c.token(manual=True)
    with pytest.raises(client.GrowwUnavailable, match="already 2 logins"):
        c.token(manual=True)
    assert len(http.posts) == 2


def test_secrets_never_reach_logs_or_errors(cfg, caplog):
    caplog.set_level(logging.DEBUG)
    root_filter = client.RedactFilter()
    for h in logging.getLogger().handlers:
        h.addFilter(root_filter)
    echo = {"status": "FAILURE", "error": {"message": f"bad key {KEY} secret={SECRET} token: {TOKEN} Bearer {KEY}"}}
    alerts = []
    c = mk(cfg, FakeHttp(login=[Resp(401, echo)]), alerts=alerts)
    with pytest.raises(client.GrowwUnavailable) as e:
        c.token()
    good = mk(cfg, FakeHttp(routes={"/holdings/user": Resp(500, echo)}), t=c.clock.t + dt.timedelta(days=1))
    with pytest.raises(client.GrowwError) as e2:
        good.get("/holdings/user")
    logging.getLogger("jineeei.anything").error("leak test %s %s", KEY, TOKEN)
    code = pyotp.TOTP(SECRET).now()
    text = caplog.text + str(e.value) + str(e2.value) + " ".join(alerts)
    for s in (KEY, SECRET, TOKEN, code):
        assert s not in text
    assert "***" in text
    st = json.loads((Path(cfg["groww"]["state_dir"]) / "state.json").read_text())
    for s in (KEY, SECRET, TOKEN):
        assert s not in json.dumps(st)


def test_live_switch_from_env(monkeypatch):
    import tomllib

    from jineeei.config import CONFIG_DIR

    with open(CONFIG_DIR / "groww.toml", "rb") as f:
        assert tomllib.load(f)["groww"]["live"] is True  # the owner subscribed to the live-data plan (3 Dec 2026)
    monkeypatch.delenv("GROWW_LIVE", raising=False)
    assert client.live_enabled() is True
    monkeypatch.setenv("GROWW_LIVE", "0")  # the emergency switch in .env, without editing the tracked file
    assert client.live_enabled() is False
    monkeypatch.setenv("GROWW_LIVE", "1")
    assert client.live_enabled() is True


def test_env_file_check(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GROWW_TOTP_SECRET=x\n")
    os.chmod(env, 0o644)
    assert "chmod 600" in client.check_env_file(env)
    os.chmod(env, 0o600)
    assert client.check_env_file(env) is None


def test_rate_limiter_waits_within_the_limits():
    t = {"now": 0.0}
    slept = []

    def sleep(s):
        slept.append(s)
        t["now"] += s

    r = client.RateLimiter({"x_per_sec": 2, "x_per_min": 3}, clock=lambda: t["now"], sleep=sleep)
    for _ in range(3):
        r.acquire("x")
    assert slept and sum(slept) == pytest.approx(1.0)  # third call waited for the per-second window
    r.acquire("x")  # fourth: the per-minute limit
    assert t["now"] == pytest.approx(60.0)


# ----------------------------------------------------------------------------- read-only
FORBIDDEN_TEST = [r"place_order", r"modify_order", r"cancel_order", r"smart_order", r"/order/create", r"/order/modify",
                  r"/order/cancel", r"smart-order", r"\.put\(", r"\.delete\(.*groww"]  # fmt: skip


def test_no_order_endpoint_or_method_is_referenced_anywhere():
    src = Path(__file__).resolve().parents[1] / "src"
    hits = []
    for p in [*src.rglob("*.py"), *src.rglob("*.js")]:
        for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if any(re.search(rx, line) for rx in FORBIDDEN_TEST):
                hits.append(f"{p.name}:{n}: {line.strip()[:80]}")
    assert hits == [], "order endpoint referenced:\n" + "\n".join(hits)
    assert check.scan_for_order_endpoints() == [] and check.allowlist_refuses_orders() == []


def test_client_refuses_order_paths_before_any_request(cfg):
    http = FakeHttp()
    c = mk(cfg, http)
    for path in ("/order/create", "/order/modify", "/order/cancel", "/order/trades/1/../create", "/holdings/user?x=1", "/anything"):
        with pytest.raises(client.ReadOnlyViolation):
            c.get(path)
    assert http.gets == [] and http.posts == []
    # the only POSTs the client can make are the two fixed authentication URLs
    import inspect

    srcs = inspect.getsource(client) + inspect.getsource(sync) + inspect.getsource(live)
    posts = re.findall(r"http\.post\(\s*([A-Z_]+)", srcs)
    assert set(posts) == {"TOKEN_URL", "SOCKET_TOKEN_URL"}


def test_groww_check_reports_each_step(cfg):
    routes = {
        "/user/detail": Resp(200, {"ucc": "X1"}),
        "/holdings/user": Resp(200, {"holdings": [{"trading_symbol": "IN001", "quantity": 3, "average_price": 50}]}),
        "/order/list": Resp(200, {"order_list": [{"groww_order_id": "G1", "trading_symbol": "IN001", "transaction_type": "BUY",
                                                  "filled_quantity": 3, "average_fill_price": 50, "segment": "CASH",
                                                  "created_at": "2026-10-20T10:00:00"}]}),
        "/order/trades/G1": Resp(200, {"trade_list": [{"groww_trade_id": "T1", "price": 50, "quantity": 3, "trade_date_time": "2026-10-20T10:00:01"}]}),
        "/live-data/quote": Resp(403, {"status": "FAILURE", "error": {"message": "Not subscribed"}}),
    }
    lines = []
    rc = check.run(client=mk(cfg, FakeHttp(routes=routes)), out=lines.append, now=dt.datetime(2026, 11, 2, 6, tzinfo=UTC))
    text = "\n".join(lines)
    assert rc == 0
    for n in (1, 2, 3, 4):
        assert f"[OK  ] {n}." in text
    assert "1 stock" in text and "trades in the last 30 days: 1" in text
    assert text.count("not on your plan") == 2 and "[OK  ] 6." in text
    for s in (KEY, SECRET, TOKEN):
        assert s not in text
    # no keys: step 1 fails, exit code 1
    lines2 = []
    assert check.run(client=mk(cfg, key="", secret=""), out=lines2.append) == 1
    assert "[FAIL] 1." in "\n".join(lines2)


# ----------------------------------------------------------------------------- sync (database)
class FakeClient:
    configured = True

    def __init__(self, routes, fail=None):
        self.routes, self.fail, self.calls = routes, fail, []

    def get(self, path, params=None, *, manual=False):
        client.read_kind(path)
        self.calls.append(path)
        if self.fail:
            raise self.fail
        for prefix, ans in self.routes.items():
            if path == prefix or path.startswith(prefix):
                return ans(path) if callable(ans) else ans
        return {}


def orders_payload(*orders):
    return {"order_list": [{"groww_order_id": o["id"], "trading_symbol": o["sym"], "transaction_type": o["side"].upper(),
                            "filled_quantity": o["qty"], "average_fill_price": o["px"], "segment": "CASH", "product": "CNC",
                            "order_status": "EXECUTED", "created_at": o["at"].astimezone(IST).replace(tzinfo=None).isoformat()}
                           for o in orders]}  # fmt: skip


def trades_route(table):
    def ans(path):
        oid = path.rsplit("/", 1)[1]
        return {"trade_list": [{"groww_trade_id": t["tid"], "price": t["px"], "quantity": t["qty"],
                                "trade_date_time": t["at"].astimezone(IST).replace(tzinfo=None).isoformat()} for t in table.get(oid, [])]}  # fmt: skip

    return ans


def fills_of(conn, sym):
    return conn.execute("SELECT f.side, f.qty, f.source, f.broker_ref FROM fills f JOIN trades t ON t.id = f.trade_id "
                        "WHERE t.symbol = %s AND f.deleted_at IS NULL ORDER BY f.id", (sym,)).fetchall()  # fmt: skip


def test_sync_matches_imports_and_never_duplicates(mkt, acct):
    conn = mkt
    gcfg = client.load_config()
    d1 = D(2026, 10, 13)
    a, b, c = SYMS[0], SYMS[1], SYMS[2]
    pa, pb = close_of(conn, a, d1), close_of(conn, b, d1)
    trades.add_cash(conn, "IN", "deposit", 30000, on=D(2026, 10, 1))
    trades.record_fill(conn, "IN", symbol=a, side="buy", qty=10, price=pa, filled_at=at(d1, 10))  # typed by hand
    trades.record_fill(conn, "IN", symbol=b, side="buy", qty=8, price=pb, filled_at=at(d1, 11))  # typed as one fill
    sell_at = at(D(2026, 10, 15), 14)
    orders = orders_payload(
        {"id": "O1", "sym": a, "side": "buy", "qty": 10, "px": pa * 1.002, "at": at(d1, 10)},  # same trade, price within 0.5%
        {"id": "O2", "sym": b, "side": "buy", "qty": 8, "px": pb, "at": at(d1, 11)},  # executed in two parts
        {"id": "O3", "sym": a, "side": "sell", "qty": 4, "px": pa * 1.05, "at": sell_at},  # not typed: imported
        {"id": "O4", "sym": c, "side": "buy", "qty": 2, "px": 100.0, "at": at(d1, 12)},  # not part of the test
    )
    table = {"O1": [{"tid": "T1", "px": pa * 1.002, "qty": 10, "at": at(d1, 10)}],
             "O2": [{"tid": "T2a", "px": pb, "qty": 5, "at": at(d1, 11)}, {"tid": "T2b", "px": pb, "qty": 3, "at": at(d1, 11)}],
             "O3": [{"tid": "T3", "px": pa * 1.05, "qty": 4, "at": sell_at}], "O4": [{"tid": "T4", "px": 100.0, "qty": 2, "at": at(d1, 12)}]}  # fmt: skip
    fc = FakeClient({"/holdings/user": {"holdings": []}, "/order/list": orders, "/order/trades/": trades_route(table)})
    r = sync.run(conn, trigger="cli", client=fc, cfg=gcfg)
    assert r["status"] == "ok", r
    assert r["counts"]["trades_matched"] == 2 and r["counts"]["trades_imported"] == 1 and r["counts"]["trades_outside"] == 1
    fa = fills_of(conn, a)
    assert [(s, float(q), src, ref) for s, q, src, ref in fa] == [("buy", 10.0, "manual", "trade:T1"), ("sell", 4.0, "groww", "trade:T3")]
    assert fills_of(conn, b) == [("buy", 8, "manual", "order:O2")]  # the manual fill kept, matched to both parts
    assert fills_of(conn, c) == []
    open_a = conn.execute("SELECT qty_open FROM trades WHERE symbol = %s AND status = 'open'", (a,)).fetchone()[0]
    assert float(open_a) == 6
    # the audit: one run row, and an audit row for each link
    assert conn.execute("SELECT count(*) FROM groww_sync_runs").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM trade_audit WHERE table_name = 'fills' AND field = 'broker_ref'").fetchone()[0] == 3
    # the same sync again: nothing new, nothing twice
    r2 = sync.run(conn, trigger="nightly", client=fc, cfg=gcfg)
    assert r2["counts"]["trades_already"] == 5 and r2["counts"]["trades_imported"] == 0 and r2["counts"]["trades_matched"] == 0
    assert len(fills_of(conn, a)) == 2 and conn.execute("SELECT count(*) FROM groww_trades").fetchone()[0] == 5
    assert conn.execute("SELECT count(*) FROM groww_sync_runs").fetchone()[0] == 2


def test_sync_buy_chosen_on_buy_day_is_imported(mkt, acct, monkeypatch):
    conn = mkt
    trades.add_cash(conn, "IN", "deposit", 30000, on=D(2026, 10, 1))
    acc = trades.get_account(conn, "IN")
    day = D(2026, 10, 15)
    sym = SYMS[3]
    conn.execute("INSERT INTO buy_days (account_id, buy_session, signal_date, source, candidates, free_slots, buys, locked_at, chosen) "
                 "VALUES (%s,%s,%s,'recommended','[]'::jsonb,6,3,%s,%s::jsonb)",
                 (acc["id"], day, D(2026, 10, 14), at(day, 9, 15), json.dumps([{"at": "x", "symbols": [sym], "after_open": False}])))  # fmt: skip
    conn.commit()
    px = close_of(conn, sym, D(2026, 10, 14))
    orders = orders_payload({"id": "B1", "sym": sym, "side": "buy", "qty": 3, "px": px, "at": at(day, 10)})
    fc = FakeClient({"/holdings/user": {"holdings": []}, "/order/list": orders, "/order/trades/": lambda p: {"trade_list": []}})
    r = sync.run(conn, client=fc, cfg=client.load_config())
    assert r["counts"]["trades_imported"] == 1
    t = conn.execute("SELECT origin, qty_open FROM trades WHERE symbol = %s", (sym,)).fetchone()
    assert t[0] == "system" and float(t[1]) == 3
    assert fills_of(conn, sym)[0][3] == "order:B1"  # no trade ids: the order is the unit


def test_sync_holdings_add_update_and_trades_shares_left_out(mkt, acct):
    conn = mkt
    gcfg = client.load_config()
    d1 = D(2026, 10, 13)
    a, h = SYMS[0], SYMS[6]
    trades.add_cash(conn, "IN", "deposit", 30000, on=D(2026, 10, 1))
    trades.record_fill(conn, "IN", symbol=a, side="buy", qty=10, price=close_of(conn, a, d1), filled_at=at(d1, 10))
    hold = [{"trading_symbol": a, "quantity": 10, "average_price": 99}, {"trading_symbol": h, "quantity": 7, "average_price": 50.5},
            {"trading_symbol": "NOSUCH", "isin": "INE000X", "quantity": 1, "average_price": 1}]  # fmt: skip
    fc = FakeClient({"/holdings/user": {"holdings": hold}, "/order/list": {"order_list": []}})
    r = sync.run(conn, client=fc, cfg=gcfg)
    hs = {x["symbol"]: x for x in trade_advice.holdings(conn, "IN")}
    assert set(hs) == {h} and hs[h]["qty"] == 7 and hs[h]["avg_price"] == 50.5 and hs[h]["broker"] == "Groww"
    assert r["holdings"]["in_trades"][0]["symbol"] == a and r["holdings"]["unknown"] == ["NOSUCH"]
    # again: unchanged, no second row
    r2 = sync.run(conn, client=fc, cfg=gcfg)
    assert r2["counts"]["holdings_unchanged"] == 1 and len(trade_advice.holdings(conn, "IN")) == 1
    # Groww now shows more shares at a new average: updated in place, with audit rows
    hold[1] |= {"quantity": 9, "average_price": 52.0}
    r3 = sync.run(conn, client=fc, cfg=gcfg)
    assert r3["counts"]["holdings_updated"] == 1
    hs = trade_advice.holdings(conn, "IN")
    assert len(hs) == 1 and hs[0]["qty"] == 9 and hs[0]["avg_price"] == 52.0
    aud = conn.execute("SELECT field, old, new, reason FROM trade_audit WHERE table_name = 'holdings_existing' AND reason = 'groww-sync' "
                       "ORDER BY id").fetchall()  # fmt: skip
    assert {x[0] for x in aud} == {"qty", "avg_price"}
    # gone from Groww: reported, left alone (deactivate_missing = false)
    r4 = sync.run(conn, client=FakeClient({"/holdings/user": {"holdings": []}, "/order/list": {"order_list": []}}), cfg=gcfg)
    assert r4["holdings"]["gone"] == [h] and len(trade_advice.holdings(conn, "IN")) == 1


def test_sync_falls_back_quietly_when_groww_is_down(mkt, acct):
    conn = mkt
    r = sync.run(conn, client=FakeClient({}, fail=client.GrowwUnavailable("Groww login failed: HTTP 401")), cfg=client.load_config())
    assert r["status"] == "failed" and "login failed" in r["error"]
    row = conn.execute("SELECT status, error FROM groww_sync_runs ORDER BY id DESC LIMIT 1").fetchone()
    assert row[0] == "failed"

    class NotSet(FakeClient):
        configured = False

    assert sync.run(conn, client=NotSet({}), cfg=client.load_config())["status"] == "skipped"


# ----------------------------------------------------------------------------- Phase 2 (database)
@pytest.fixture
def live_cfg():
    c = client.load_config()
    c["groww"]["live"] = True
    c["live"]["liquid_top"] = 0  # the liquid top 200 only where a test asks for it (the synthetic universe would change every scope)
    return c


SESSION = D(2026, 10, 15)


@pytest.fixture(autouse=True)
def _fresh_ltp_cache():
    live._LTP_CACHE.clear()
    yield
    live._LTP_CACHE.clear()


def test_provider_prefers_fresh_ticks_then_ltp(mkt, acct, live_cfg):
    conn = mkt
    now = at(SESSION, 11)
    a, b = SYMS[0], SYMS[1]
    live._upsert_tick(conn, a, 101.5, now - dt.timedelta(seconds=30), "groww-ws")
    live._upsert_tick(conn, b, 55.0, now - dt.timedelta(minutes=10), "groww-ws")  # stale
    conn.commit()
    fc = FakeClient({"/live-data/ltp": {f"NSE_{b}": 56.25}})
    p = live.prices(conn, [a, b], now, client=fc, cfg=live_cfg)
    assert p[a]["price"] == 101.5 and p[a]["source"] == "Groww live" and p[a]["age_min"] == 0
    assert p[b]["price"] == 56.25 and p[b]["source"] == "Groww"
    assert fc.calls == ["/live-data/ltp"]


def test_provider_on_a_read_only_connection_keeps_every_price(mkt, acct, live_cfg):
    """The web's connections are read-only (7 Dec: 'groww prices unavailable: ReadOnlySqlTransaction' lost every live price, fresh ticks included)."""
    conn = mkt
    now = at(SESSION, 11)
    a, b = SYMS[0], SYMS[1]
    live._LTP_CACHE.clear()
    live._upsert_tick(conn, a, 101.5, now - dt.timedelta(seconds=30), "groww-ws")
    conn.commit()
    conn.read_only = True
    try:
        fc = FakeClient({"/live-data/ltp": {f"NSE_{b}": 56.25}})
        p = live.prices(conn, [a, b], now, client=fc, cfg=live_cfg)
        assert p[a]["source"] == "Groww live" and p[b]["price"] == 56.25 and "_error" not in p
        again = live.prices(conn, [b], now + dt.timedelta(seconds=30), client=fc, cfg=live_cfg)  # within a minute: from memory, no second call
        assert again[b]["price"] == 56.25 and fc.calls == ["/live-data/ltp"]
    finally:
        conn.rollback()
        conn.read_only = False
        live._LTP_CACHE.clear()


def test_trades_prices_fall_back_to_nse_with_age(mkt, acct, live_cfg, monkeypatch):
    conn = mkt
    now = at(SESSION, 11)
    sym = SYMS[0]
    monkeypatch.setattr(client, "load_config", lambda: live_cfg)
    monkeypatch.setattr(live, "load_config", lambda: live_cfg)
    monkeypatch.setattr(live, "GrowwClient", lambda cfg=None: FakeClient({}, fail=client.GrowwError("Groww refused (HTTP 403)")))
    monkeypatch.setattr(nse_live, "intraday", lambda m, s: {"source": "NSE", "date": SESSION.isoformat(), "points": [["10:57", 99.0, None]]})
    r = trades_service.prices(conn, "IN", [sym], now)["prices"][sym]
    assert r["price"] == 99.0 and r["source"] == "NSE" and r["label"] == "NSE 3m" and "403" in r["fallback"]
    # live switched off: Groww is not asked at all
    live_cfg["groww"]["live"] = False
    pricebook.MEMO.clear()  # the price book keeps a row for 15 s
    monkeypatch.setattr(live, "prices", lambda *a, **k: pytest.fail("Groww asked with live = false"))
    r2 = trades_service.prices(conn, "IN", [sym], now)["prices"][sym]
    assert r2["label"] == "live 3m"


def test_snapshot_only_near_the_close_and_never_changed(mkt, acct, live_cfg):
    conn = mkt
    quote = {"last_price": 123.4, "ohlc": {"open": 120, "high": 125, "low": 119, "close": 118}, "volume": 9000,
             "last_trade_time": int(at(SESSION, 15, 30).timestamp() * 1000)}  # stamped after the capture: clamped
    fc = FakeClient({"/live-data/quote": quote})
    trade_advice.add_holding(conn, "IN", symbol=SYMS[5], qty=3, avg_price=100)
    early = live.take_snapshot(conn, now=at(SESSION, 15, 10), client=fc, cfg=live_cfg)
    assert "skipped" in early and fc.calls == []
    late = live.take_snapshot(conn, now=at(SESSION, 15, 40), client=fc, cfg=live_cfg)
    assert "point in time" in late["skipped"]
    sat = live.take_snapshot(conn, now=at(D(2026, 10, 17), 15, 21), client=fc, cfg=live_cfg)
    assert "not an NSE session" in sat["skipped"]
    cap = at(SESSION, 15, 20, )
    r = live.take_snapshot(conn, now=cap, client=fc, cfg=live_cfg)
    assert r["written"] == 2  # the holding and NIFTY 50
    row = conn.execute("SELECT price, quote_time, captured_at FROM intraday_snapshot WHERE symbol = %s", (SYMS[5],)).fetchone()
    assert float(row[0]) == 123.4 and row[1] <= row[2] == cap
    again = live.take_snapshot(conn, now=at(SESSION, 15, 25), client=fc, cfg=live_cfg)
    assert again["written"] == 0
    with pytest.raises(Exception, match="point in time"):
        conn.execute("UPDATE intraday_snapshot SET price = 1")
    conn.rollback()
    off = client.load_config()
    assert "skipped" in live.take_snapshot(conn, now=cap, client=fc, cfg=off)


def test_bars_backfill_and_retention(mkt, acct, live_cfg):
    conn = mkt
    now = at(SESSION, 16)
    sym = SYMS[5]
    trade_advice.add_holding(conn, "IN", symbol=sym, qty=3, avg_price=100)
    base = int(at(SESSION, 9, 15).timestamp())

    def candles(path):
        return {"candles": [[base + 60 * k, 100 + k, 101 + k, 99 + k, 100.5 + k, 1000] for k in range(3)]}

    fc = FakeClient({"/historical/candles": candles})
    old = now - dt.timedelta(days=200)
    kept = now - dt.timedelta(days=400)  # a catalyst day 1 from the history backfill: kept past the retention
    conn.execute("INSERT INTO bars_1m VALUES ('IN', %s, %s, 1, 1, 1, 1, 1)", (sym, old))
    conn.execute("INSERT INTO bars_1m VALUES ('IN', %s, %s, 1, 1, 1, 1, 1)", (sym, kept))
    conn.execute("INSERT INTO bars_1m_keep (market, symbol, day, reason, status) VALUES ('IN', %s, %s, 'catalyst', 'ok')", (sym, kept.astimezone(IST).date()))
    conn.commit()
    r = live.sync_bars(conn, now=now, client=fc, cfg=live_cfg, backfill_days=14)
    assert fc.calls.count("/historical/candles") == 1 + len(live.index_map(live_cfg))  # the holding + each index on the feed, 14 days in one 30-day window
    live_cfg["live"]["bars_window_days"] = 7
    live.sync_bars(conn, now=now, client=fc, cfg=live_cfg, backfill_days=14)
    n = 1 + len(live.index_map(live_cfg))
    assert fc.calls.count("/historical/candles") == n + n * 3  # 7-day windows (+ today's part)
    assert r["pruned"] == 1
    assert conn.execute("SELECT count(*) FROM bars_1m WHERE ts = %s", (kept,)).fetchone()[0] == 1  # the kept day stays
    n = conn.execute("SELECT count(*) FROM bars_1m WHERE symbol = %s AND ts > %s", (sym, old)).fetchone()[0]
    assert n == 3  # the same bars on every window: upserted, not repeated
    assert conn.execute("SELECT DISTINCT source FROM bars_1m WHERE symbol = %s AND ts > %s", (sym, old)).fetchall() == [("candles",)]
    assert live.sync_bars(conn, now=now, client=fc, cfg=client.load_config()) == {"skipped": "groww.live is false"}


def test_feed_scope_and_ticks(mkt, acct, live_cfg):
    conn = mkt
    trades.add_cash(conn, "IN", "deposit", 30000, on=D(2026, 10, 1))
    d1 = D(2026, 10, 13)
    a, h, other = SYMS[0], SYMS[5], SYMS[9]
    trades.record_fill(conn, "IN", symbol=a, side="buy", qty=5, price=close_of(conn, a, d1), filled_at=at(d1, 10))
    trade_advice.add_holding(conn, "IN", symbol=h, qty=3, avg_price=100)
    sc = live.scope(conn, at(SESSION, 10), live_cfg)
    assert sc["stocks"] == [a, h] and sc["index"] == "NIFTY" and other not in sc["stocks"]
    n_idx = len(live_cfg["live"]["indices"])
    assert n_idx == 7 and sc["indices"][0] == "NIFTY" and "INDIAVIX" in sc["indices"]
    live_cfg["live"]["ws_max"] = n_idx + 1  # the indices count against the cap: one slot is left for a stock
    assert live.scope(conn, at(SESSION, 10), live_cfg)["stocks"] == [a]
    live_cfg["live"]["ws_max"] = n_idx
    assert live.scope(conn, at(SESSION, 10), live_cfg)["stocks"] == []

    class Feed:
        def __init__(self):
            self.subs, self.idx = [], []

        def subscribe_ltp(self, lst):
            self.subs += [x["exchange_token"] for x in lst]

        def unsubscribe_ltp(self, lst):
            pass

        def subscribe_index_value(self, lst):
            self.idx += [x["exchange_token"] for x in lst]

        def get_ltp(self):
            return {"NSE": {"CASH": {"11": {"ltp": 250.5, "tsInMillis": int(at(SESSION, 10).timestamp() * 1000)}}}}

        def get_index_value(self):
            return {"NSE": {"CASH": {"99": {"value": 24000.0}, "98": {"value": 52000.5}, "55": {"value": 1.0}}}}

    live_cfg["live"]["ws_max"] = 400
    f = Feed()
    imap = {a: {"exchange_token": "11"}, h: {"exchange_token": "12"}, "NIFTY": {"exchange_token": "99"},
            "BANKNIFTY": {"exchange_token": "98"}}
    r = live.run_feed(lambda: contextlib.nullcontext(conn), cfg=live_cfg, feed=f, client=object(), imap=imap,
                      clock=lambda: at(SESSION, 10), sleep=lambda s: None, max_loops=2)  # fmt: skip
    assert set(f.subs) == {"11", "12"} and set(f.idx) == {"99", "98"} and r["loops"] == 2 and r["subscribed"] == 4
    ticks = dict(conn.execute("SELECT symbol, price FROM live_ticks").fetchall())
    assert float(ticks[a]) == 250.5 and float(ticks["NIFTY"]) == 24000.0
    assert float(ticks["BANKNIFTY"]) == 52000.5 and len(ticks) == 3  # two indices land under their trading symbols; the unknown token is ignored
    # after the close the feed stops by itself
    assert live.run_feed(lambda: contextlib.nullcontext(conn), cfg=live_cfg, feed=f, client=object(), imap=imap,
                         clock=lambda: at(SESSION, 15, 31), sleep=lambda s: None)["loops"] == 0  # fmt: skip


def test_a_holding_updated_by_hand_keeps_the_hand_numbers_and_gets_a_groww_notice(mkt, acct):
    """Update: Groww's sync never overwrites numbers the owner set by hand. It stores what Groww says and the page asks (use Groww's / keep mine)."""
    conn = mkt
    gcfg = client.load_config()
    h = SYMS[6]

    def groww(qty, avg):
        return FakeClient({"/holdings/user": {"holdings": [{"trading_symbol": h, "quantity": qty, "average_price": avg}]}, "/order/list": {"order_list": []}})

    def mine():
        return next(x for x in trade_advice.holdings(conn, "IN") if x["symbol"] == h)

    sync.run(conn, client=groww(30, 697.90), cfg=gcfg)
    hid = mine()["id"]
    assert (mine()["qty"], mine()["avg_price"]) == (30, 697.90)
    trade_advice.adjust_holding(conn, "IN", hid, qty=32, avg=701.0)
    # Groww still says 30 @ 697.90: the hand numbers stay, a notice is stored
    sync.run(conn, client=groww(30, 697.90), cfg=gcfg)
    assert (mine()["qty"], mine()["avg_price"]) == (32, 701.0)
    adj = trade_advice.latest_adjustments(conn, "IN")[("holding", hid)]
    assert adj["groww"] == {"qty": 30.0, "avg": 697.9, "seen_at": adj["groww"]["seen_at"], "state": "open"} and adj["qty"] == 32 and adj["avg"] == 701.0
    cards = trade_advice.position_cards(conn, "IN")["holdings"]
    assert cards[0]["adjust"]["groww"]["qty"] == 30  # the card carries the notice
    assert not [a for a in conn.execute("SELECT 1 FROM trade_audit WHERE table_name = 'holdings_existing' AND reason = 'groww-sync' AND row_id = %s", (hid,))]
    # keep mine: no more notices while Groww says the same thing; a different Groww number asks again
    trade_advice.resolve_groww_notice(conn, "IN", adj["id"], "mine")
    sync.run(conn, client=groww(30, 697.90), cfg=gcfg)
    assert trade_advice.latest_adjustments(conn, "IN")[("holding", hid)]["groww"] is None and mine()["qty"] == 32
    sync.run(conn, client=groww(31, 700.0), cfg=gcfg)
    adj = trade_advice.latest_adjustments(conn, "IN")[("holding", hid)]
    assert adj["groww"]["qty"] == 31 and mine()["qty"] == 32
    # use Groww's: the holding follows Groww again (audited), and later syncs update it as before
    out = trade_advice.resolve_groww_notice(conn, "IN", adj["id"], "groww")
    assert out["choice"] == "groww" and (mine()["qty"], mine()["avg_price"]) == (31, 700.0)
    sync.run(conn, client=groww(33, 705.0), cfg=gcfg)
    assert mine()["qty"] == 31 and trade_advice.latest_adjustments(conn, "IN")[("holding", hid)]["groww"]["qty"] == 33  # taking Groww's numbers is itself an update: a later difference asks again
    # when Groww agrees with the hand numbers there is nothing to ask
    trade_advice.adjust_holding(conn, "IN", hid, qty=40, avg=710.0)
    sync.run(conn, client=groww(40, 710.0), cfg=gcfg)
    assert trade_advice.latest_adjustments(conn, "IN")[("holding", hid)]["groww"] is None


# ----------------------------------------------------------------------------- the dashboard's live views (7 Dec: the Stock page 1D chart, Markets, sidebar)
def _bar(conn, sym, ts, close, source="ticks"):
    conn.execute("INSERT INTO bars_1m (market, symbol, ts, open, high, low, close, volume, source) VALUES ('IN',%s,%s,%s,%s,%s,%s,NULL,%s) "
                 "ON CONFLICT (market, symbol, ts) DO NOTHING", (sym, ts, close, close, close, close, source))  # fmt: skip


def test_stock_intraday_from_feed_bars_topped_up_with_candles_and_ending_on_the_live_tick(mkt, acct, live_cfg):
    conn = mkt
    sym = SYMS[2]
    now = at(SESSION, 11, 0) + dt.timedelta(seconds=40)
    for k in range(5):  # the feed only had a few minutes: far below 80% of the 105 elapsed
        _bar(conn, sym, at(SESSION, 9, 15) + dt.timedelta(minutes=k), 100 + k)
    ts0 = at(SESSION, 9, 15)
    candles = {"candles": [[int((ts0 + dt.timedelta(minutes=k)).timestamp()), 99, 101, 98, 200 + k * 0.1, 1000] for k in range(105)]}
    live._upsert_tick(conn, sym, 222.5, at(SESSION, 11, 0) + dt.timedelta(seconds=20), "groww-ws")
    conn.commit()
    conn.read_only = True  # the web's connection: nothing may be written
    try:
        fc = FakeClient({"/historical/candles": candles})
        g = live.intraday(conn, sym, now, client=fc, cfg=live_cfg)
        assert g["source"] == "Groww" and g["date"] == SESSION.isoformat() and g["tz"] == "IST"
        assert g["points"][0][0] == "09:15" and g["points"][0][1] == pytest.approx(200.0)  # Groww's candle replaces the feed's minute
        assert g["points"][-1] == ["11:00", 222.5, None] and len(g["points"]) == 106
        again = live.intraday(conn, sym, now + dt.timedelta(seconds=20), client=fc, cfg=live_cfg)  # within a minute: from memory
        assert len(again["points"]) == 106 and fc.calls == ["/historical/candles"]
    finally:
        conn.rollback()
        conn.read_only = False
        live._DAY_CACHE.clear()


def test_stock_intraday_is_none_when_groww_live_is_off_so_nse_is_used(mkt, acct, live_cfg):
    live_cfg["groww"]["live"] = False
    assert live.intraday(mkt, SYMS[2], at(SESSION, 11), client=FakeClient({}), cfg=live_cfg) is None


def test_index_live_against_the_previous_session(mkt, acct, live_cfg):
    conn = mkt
    prev = D(2026, 10, 14)
    _bar(conn, "NIFTY", at(prev, 15, 29), 25000.0)
    live._upsert_tick(conn, "NIFTY", 25250.0, at(SESSION, 11, 0) - dt.timedelta(seconds=10), "groww-ws")
    conn.commit()
    x = live.index_live(conn, at(SESSION, 11, 0), live_cfg)
    assert x["live"] and x["index"]["name"] == "NIFTY 50" and x["index"]["price"] == 25250.0
    assert x["index"]["prev_close"] == 25000.0 and x["index"]["chg"] == pytest.approx(0.01)
    assert x["feed"]["state"] == "running" and x["feed"]["in_session"]
    live_cfg["groww"]["live"] = False
    assert live.index_live(conn, at(SESSION, 11, 0), live_cfg)["index"] is None


def test_index_live_lists_the_indices_with_points_prev_close_and_change(mkt, acct, live_cfg):
    conn = mkt
    prev = D(2026, 10, 14)
    _bar(conn, "BANKNIFTY", at(prev, 15, 29), 50000.0)
    _bar(conn, "BANKNIFTY", at(SESSION, 9, 15), 50100.0)
    _bar(conn, "BANKNIFTY", at(SESSION, 9, 16), 50200.0)
    live._upsert_tick(conn, "BANKNIFTY", 50500.0, at(SESSION, 11, 0) - dt.timedelta(seconds=10), "groww-ws")
    _bar(conn, "INDIAVIX", at(SESSION, 9, 15), 13.0)  # no previous session: no change
    conn.commit()
    x = live.index_live(conn, at(SESSION, 11, 0), live_cfg)
    by = {i["symbol"]: i for i in x["indices"]}
    assert set(by) == {"BANKNIFTY", "INDIAVIX"}  # indices with no data are left out
    b = by["BANKNIFTY"]
    assert b["name"] == "NIFTY BANK" and b["price"] == 50500.0 and b["prev_close"] == 50000.0 and b["chg"] == pytest.approx(0.01)
    assert b["points"] == [["09:15", 50100.0], ["09:16", 50200.0], ["10:59", 50500.0]] and 0 <= b["age_min"] < 1
    assert by["INDIAVIX"]["chg"] is None and by["INDIAVIX"]["price"] == 13.0
    assert x["index"] is None and x["session"] == SESSION.isoformat()  # NIFTY 50 itself has no tick: the sidebar/tile key stays as before
    # after the close the last session's line stays
    late = live.index_live(conn, at(SESSION, 18, 0), live_cfg)
    assert {i["symbol"] for i in late["indices"]} == {"BANKNIFTY", "INDIAVIX"}


def _live_on(monkeypatch, live_cfg):
    monkeypatch.setattr(client, "load_config", lambda: live_cfg)
    monkeypatch.setattr(live, "load_config", lambda: live_cfg)


def test_trades_prices_all_sixty_come_back_live(mkt, acct, live_cfg, monkeypatch):
    conn = mkt
    now = at(SESSION, 11)
    _live_on(monkeypatch, live_cfg)
    syms = [f"ZZ{i:02d}" for i in range(60)]
    for s in syms:
        live._upsert_tick(conn, s, 100.0, now - dt.timedelta(seconds=20), "groww-ws")
    conn.commit()
    monkeypatch.setattr(nse_live, "intraday", lambda m, s: pytest.fail("NSE called for a Groww-priced symbol"))
    out = trades_service.prices(conn, "IN", syms, now)["prices"]
    assert len(out) == 60 and all(r["source"] == "Groww live" for r in out.values())


def test_trades_prices_request_is_cut_at_prices_max(mkt, acct, live_cfg, monkeypatch):
    conn = mkt
    now = at(SESSION, 11)
    live_cfg["live"]["prices_max"] = 25
    _live_on(monkeypatch, live_cfg)
    syms = [f"ZZ{i:02d}" for i in range(60)]
    for s in syms:
        live._upsert_tick(conn, s, 100.0, now - dt.timedelta(seconds=20), "groww-ws")
    conn.commit()
    out = trades_service.prices(conn, "IN", syms, now)["prices"]
    assert sorted(out) == syms[:25]


def test_trades_prices_nse_only_for_unpriced_and_at_most_ten(mkt, acct, live_cfg, monkeypatch):
    conn = mkt
    now = at(SESSION, 11)
    _live_on(monkeypatch, live_cfg)
    priced = [f"ZZ{i:02d}" for i in range(5)]
    unpriced = [f"YY{i:02d}" for i in range(15)]
    for s in priced:
        live._upsert_tick(conn, s, 100.0, now - dt.timedelta(seconds=20), "groww-ws")
    conn.commit()
    monkeypatch.setattr(live, "GrowwClient", lambda cfg=None: FakeClient({"/live-data/ltp": {}}))
    asked = []

    def nse(m, s):
        assert s not in priced, "NSE called for a Groww-priced symbol"
        asked.append(s)
        return {"source": "NSE", "date": SESSION.isoformat(), "points": [["10:57", 99.0, None]]}

    monkeypatch.setattr(nse_live, "intraday", nse)
    out = trades_service.prices(conn, "IN", priced + unpriced, now)["prices"]
    assert len(asked) == 10
    assert sum(1 for r in out.values() if r.get("fallback") == "no live print") == 5


# ------------------------------------------------------------------ live movers and breadth (Markets page)
MON = D(2026, 10, 19)  # the session after the last stored one (Fri 16 Oct): its previous close is that day's


def plant_liquid(conn, syms):
    universe_help.plant(conn, "IN_LIQ", "IN", CLOSE, syms)


@pytest.fixture(autouse=True)
def _restore_universe():
    yield
    universe_help.restore()


def put_tick(conn, sym, price, now, age_min=0.5):
    conn.execute("INSERT INTO live_ticks (market, symbol, price, ts, source) VALUES ('IN', %s, %s, %s, 'groww-ws') "
                 "ON CONFLICT (market, symbol) DO UPDATE SET price = EXCLUDED.price, ts = EXCLUDED.ts", (sym, price, now - dt.timedelta(minutes=age_min)))  # fmt: skip


def test_scope_adds_the_liquid_top_200_after_the_groups_and_respects_ws_max(mkt, acct, live_cfg):
    conn = mkt
    live_cfg["live"]["liquid_top"] = 200
    h = SYMS[5]
    trade_advice.add_holding(conn, "IN", symbol=h, qty=3, avg_price=100)
    liquid = [SYMS[8], SYMS[5], SYMS[2], SYMS[3]]  # the holding is also liquid: counted once, in its own group
    plant_liquid(conn, liquid)
    assert live.scope(conn, at(SESSION, 10), live_cfg)["stocks"] == [h, SYMS[8], SYMS[2], SYMS[3]]
    live_cfg["live"]["ws_max"] = len(live.index_map(live_cfg)) + 2  # the indices take their slots; 2 are left: the holding stays, the liquid extras are cut from the end
    sc = live.scope(conn, at(SESSION, 10), live_cfg)
    assert sc["stocks"] == [h, SYMS[8]] and sc["dropped"] == [SYMS[2], SYMS[3]]
    assert client.load_config()["live"]["ws_max"] == 900 and live.LIQUID_TOP == 200


def test_movers_and_breadth_come_from_fresh_ticks_against_the_previous_close(mkt, acct, live_cfg):
    conn = mkt
    now = at(MON, 11)
    prev = {s: close_of(conn, s, CLOSE) for s in SYMS[:5]}
    put_tick(conn, SYMS[0], prev[SYMS[0]] * 1.05, now)
    put_tick(conn, SYMS[1], prev[SYMS[1]] * 0.97, now)
    put_tick(conn, SYMS[2], prev[SYMS[2]], now)  # flat
    put_tick(conn, SYMS[3], prev[SYMS[3]] * 1.5, now, age_min=30)  # stale: not counted, never a mover
    put_tick(conn, "NIFTY", 25000, now)  # the index is not a stock
    day0 = dt.datetime.combine(MON, dt.time(0, 0), tzinfo=IST)
    conn.execute("INSERT INTO bars_1m VALUES ('IN', %s, %s, 1, 1, 1, 1, 5000)", (SYMS[0], day0 + dt.timedelta(hours=9, minutes=30)))
    conn.commit()
    m = live.movers_in(conn, now, live_cfg)
    assert m["source"] == "live" and m["in_session"] is True
    assert [r["symbol"] for r in m["gainers"]] == [SYMS[0]] and [r["symbol"] for r in m["losers"]] == [SYMS[1]]
    assert m["gainers"][0]["chg"] == pytest.approx(0.05, abs=1e-4) and m["losers"][0]["chg"] == pytest.approx(-0.03, abs=1e-4)
    assert m["breadth"] == pytest.approx({"n": 3, "up": 1, "down": 1, "flat": 1, "up_pct": 1 / 3, "down_pct": 1 / 3, "flat_pct": 1 / 3})
    assert SYMS[3] not in [r["symbol"] for r in m["gainers"] + m["losers"]]
    assert "vol_ratio" in m["gainers"][0]


def test_when_the_market_is_closed_the_movers_are_the_last_sessions_from_the_daily_bars(mkt, acct, live_cfg):
    conn = mkt
    plant_liquid(conn, SYMS[:8])
    put_tick(conn, SYMS[0], 9999, at(MON, 18))  # a leftover tick is ignored when closed
    conn.commit()
    m = live.movers_in(conn, at(MON, 18), live_cfg)
    assert m["source"] == "close" and m["in_session"] is False and m["as_of"] == CLOSE.isoformat()
    assert m["breadth"]["n"] == 8 and m["breadth"]["up"] + m["breadth"]["down"] + m["breadth"]["flat"] == 8
    assert all(abs(r["chg"]) < 0.5 for r in m["gainers"] + m["losers"])
    assert {r["symbol"] for r in m["gainers"] + m["losers"]} <= set(SYMS[:8])
    off = client.load_config()  # the live plan switched off: also the last session, whatever the clock says
    assert live.movers_in(conn, at(MON, 11), off)["source"] == "close"


def test_outside_the_session_the_index_charts_and_the_1d_chart_show_the_last_session(mkt, acct, live_cfg):
    """12 Dec (a Saturday): the session-day lookup queried columns ohlcv_daily does not have, so every index chart and the Stock page 1D chart
    were empty outside market hours."""
    conn = mkt
    sat = CLOSE + dt.timedelta(days=(5 - CLOSE.weekday()) % 7 or 7)  # the Saturday after the last stored session
    assert live._session_day(conn, at(sat, 11)) == CLOSE
    assert live._session_day(conn, at(CLOSE, 8)) < CLOSE  # before the open: the session before
    for k in range(3):
        _bar(conn, "NIFTY", at(CLOSE, 9, 15) + dt.timedelta(minutes=k), 25000.0 + k)
    conn.commit()
    x = live.index_live(conn, at(sat, 11), live_cfg)
    assert x["session"] == CLOSE.isoformat() and any(i["symbol"] == "NIFTY" and len(i["points"]) == 3 for i in x["indices"])
