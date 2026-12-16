"""Live Telegram alerts (research/live_alerts.py): the thresholds, once per stock per kind per day, quiet outside the session, mutes, and that a
failure inside the alerts can never break manager-watch. The notifier is the fake adapter; prices are handed in."""

import datetime as dt

import pytest
from test_trades import SYMS, acct, at, close_of, fixed_clock, loose_sizing, mkt, no_diversify  # noqa: F401

from jineeei.groww.client import IST
from jineeei.manager import notifier, panel
from jineeei.research import live_alerts, trade_advice, trades
from jineeei.web import trades_service

D = dt.date
MON = D(2026, 10, 19)  # the session after the last stored one (16 Oct)
OPEN_NOW = at(MON, 11)
BOOK, TRADED, CAT = SYMS[5], SYMS[0], SYMS[8]


@pytest.fixture
def fake(monkeypatch):
    f = notifier.FakeNotifier()
    old = notifier.use(f)
    monkeypatch.setattr(trades_service, "market_hours", lambda c, m, now=None: {"open": True, "session_today": True})
    yield f
    notifier.use(old)


@pytest.fixture
def held(mkt, acct):
    """BOOK held in My Book, TRADED held in Trades."""
    conn = mkt
    trades.add_cash(conn, "IN", "deposit", 30000, on=D(2026, 10, 1))
    d1 = D(2026, 10, 13)
    trades.record_fill(conn, "IN", symbol=TRADED, side="buy", qty=5, price=close_of(conn, TRADED, d1), filled_at=at(d1, 10))
    trade_advice.add_holding(conn, "IN", symbol=BOOK, qty=3, avg_price=100)
    conn.commit()
    return conn


def px(price, close, age=0.5):
    return {"price": price, "close": close, "source": "groww-ws", "age_min": age}


def cfgs(**mute):
    c = live_alerts.load_config()
    c["mute"] = {k: False for k in live_alerts.KINDS} | mute
    return c


def run(conn, prices, now=OPEN_NOW, cfg=None):
    return live_alerts.run(conn, "IN", now, cfg or cfgs(), prices)


def test_a_holding_moving_three_percent_is_one_short_line_and_two_percent_is_nothing(held, fake):
    c = close_of(held, BOOK, D(2026, 10, 16))
    lo, hi = panel.range_252(held, "IN", [BOOK, TRADED])[BOOK]
    inside = lambda v: lo < v < hi  # noqa: E731
    assert inside(c * 1.029) and inside(c * 0.966)
    assert run(held, {BOOK: px(c * 1.029, c)})["sent"] == []  # 2.9%: below the line
    r = run(held, {BOOK: px(c * 0.966, c)})
    assert len(r["sent"]) == 1 and r["sent"][0].startswith(f"{BOOK} -3.4% today (") and "vs" in r["sent"][0] and r["sent"][0].endswith("held in My Book")
    assert fake.sent == [("live", r["sent"][0])]


def test_a_trades_holding_says_so_and_a_new_52_week_high_or_low_alerts(held, fake):
    lo, hi = panel.range_252(held, "IN", [TRADED])[TRADED]
    c = close_of(held, TRADED, D(2026, 10, 16))
    run(held, {TRADED: px(hi * 1.001, hi * 1.001)})  # a new high, but flat on the day: only the high52 line
    run(held, {TRADED: px(lo * 0.999, lo * 0.999)}, now=OPEN_NOW + dt.timedelta(minutes=1))
    txt = [t for _, t in fake.sent]
    assert len(txt) == 2 and "new 52-week high" in txt[0] and "new 52-week low" in txt[1] and all(t.endswith("held in Trades") for t in txt)
    assert run(held, {TRADED: px(c * 1.001, c)})["sent"] == []  # inside the range and quiet on the day (+0.1% on the last close)
    assert c  # (the last close exists)


def test_each_kind_goes_once_per_stock_per_day_and_again_the_next_day(held, fake):
    c = close_of(held, BOOK, D(2026, 10, 16))
    for k in range(3):
        run(held, {BOOK: px(c * 1.04, c)}, now=OPEN_NOW + dt.timedelta(minutes=k))
    assert len(fake.sent) == 1
    assert held.execute("SELECT count(*) FROM live_alerts_sent WHERE kind = 'move3' AND symbol = %s", (BOOK,)).fetchone()[0] == 1
    run(held, {BOOK: px(c * 1.04, c)}, now=OPEN_NOW + dt.timedelta(days=1))  # Tuesday: a new day
    assert len(fake.sent) == 2


def test_nothing_is_sent_or_recorded_outside_the_session_and_stale_or_close_prices_never_alert(held, fake, monkeypatch):
    c = close_of(held, BOOK, D(2026, 10, 16))
    monkeypatch.setattr(trades_service, "market_hours", lambda c_, m, now=None: {"open": False, "session_today": True})
    r = run(held, {BOOK: px(c * 1.2, c)})
    assert r == {"sent": [], "quiet": True} and fake.sent == []
    assert held.execute("SELECT count(*) FROM live_alerts_sent").fetchone()[0] == 0
    monkeypatch.setattr(trades_service, "market_hours", lambda c_, m, now=None: {"open": True, "session_today": True})
    assert run(held, {BOOK: px(c * 1.2, c, age=30)})["sent"] == []  # a 30-minute-old print is no live price
    assert run(held, {BOOK: {"price": c * 1.2, "close": c, "source": "close", "age_min": None}})["sent"] == []


def test_a_catalyst_stock_breaking_its_first_15_minute_high_alerts_once_and_only_after_09_30(held, fake, monkeypatch):
    from jineeei.research import catalyst_intraday

    monkeypatch.setattr(catalyst_intraday, "frozen_symbols", lambda conn, day: [CAT])
    t0 = dt.datetime.combine(MON, dt.time(9, 15), tzinfo=IST)
    for m in range(15):
        held.execute("INSERT INTO bars_1m VALUES ('IN', %s, %s, 100, %s, 99, 100, 1000)", (CAT, t0 + dt.timedelta(minutes=m), 101 + (m == 7)))  # the range high is 102
    held.execute("INSERT INTO bars_1m VALUES ('IN', %s, %s, 100, 150, 99, 100, 1000)", (CAT, t0 + dt.timedelta(minutes=16)))  # after the range: not part of it
    held.commit()
    p = {CAT: px(103, 100)}
    assert run(held, p, now=at(MON, 9, 20))["sent"] == []  # the range is still forming
    assert run(held, {CAT: px(102, 100)}, now=at(MON, 9, 40))["sent"] == []  # at the high is not above it
    r = run(held, p, now=at(MON, 9, 41))
    assert len(r["sent"]) == 1 and r["sent"][0].startswith(f"{CAT} above its first-15-minute high") and "102" in r["sent"][0]
    assert run(held, p, now=at(MON, 9, 42))["sent"] == [] and len(fake.sent) == 1


def test_a_muted_kind_sends_nothing_and_the_data_page_switch_overrides_the_config(held, fake):
    c = close_of(held, BOOK, D(2026, 10, 16))
    p = {BOOK: px(c * 1.05, c)}
    assert run(held, p, cfg=cfgs(move3=True))["sent"] == [] and fake.sent == []  # muted in config/alerts.toml
    live_alerts.set_mute(held, "move3", False)  # the Data page turns it on
    assert len(run(held, p, cfg=cfgs(move3=True))["sent"]) == 1
    live_alerts.set_mute(held, "move3", True)
    assert "move3" in live_alerts.muted_kinds(held, cfgs())
    assert [r[:2] for r in held.execute("SELECT kind, muted FROM live_alert_mute_log ORDER BY id")] == [("move3", False), ("move3", True)]  # audited
    with pytest.raises(ValueError):
        live_alerts.set_mute(held, "nope", True)
    assert {k["kind"]: k["muted"] for k in live_alerts.settings(held, cfgs())}["move3"] is True


def test_a_failure_inside_the_alerts_never_raises(held, fake, monkeypatch):
    c = close_of(held, BOOK, D(2026, 10, 16))

    class Boom:
        name = "boom"

        def send(self, text, kind="security"):
            raise RuntimeError("telegram is down")

    notifier.use(Boom())
    r = run(held, {BOOK: px(c * 1.05, c)})
    assert "error" in r and "telegram is down" in r["error"]
    monkeypatch.setattr(live_alerts, "_run", lambda *a, **k: 1 / 0)
    assert "ZeroDivisionError" in live_alerts.run(held, "IN", OPEN_NOW, cfgs(), {})["error"]
    held.execute("SELECT 1")  # the connection is still usable for the fills that follow
