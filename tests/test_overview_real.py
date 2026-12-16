# ruff: noqa: F811
"""Review fixes C item 6 (24 Nov 2026): the Overview shows the phase each market is really in and the real Trades profit per market."""

import datetime as dt

from test_trades import (  # noqa: F401  (fixtures)
    SYMS,
    acct,
    hold,
    mkt,
)

from jineeei.research import trades
from jineeei.web import services

D = dt.date
GATE = {"streak": 3, "required": 10}
PHASES = [{"id": 0, "name": "Infra", "clean_sessions_required": 10}, {"id": 1, "name": "Backtest"}, {"id": 2, "name": "Paper trade"}, {"id": 3, "name": "Live small"}]


def test_no_account_has_no_trades_pnl_and_the_phase_comes_from_the_gates(mkt):
    assert services.trades_pnl(mkt, "IN") is None
    ph = services.phase_status(mkt, "IN", GATE, PHASES)
    assert ph["id"] == 0 and ph["name"] == "Infra" and ph["checks"][0]["met"] is False and not ph["live"]
    ph = services.phase_status(mkt, "IN", {"streak": 12, "required": 10}, PHASES)
    assert ph["checks"][0]["met"] is True and ph["checks"][1]["met"] is True  # the registry seeds two trusted India lanes, so Backtest is met on paper
    assert ph["checks"][2]["met"] is False and ph["id"] == 2  # but no lane has 100 profitable paper trades above its control: the market is in Paper trade
    assert [c["id"] for c in ph["checks"]] == [0, 1, 2, 3]


def test_real_trades_give_profit_per_market_and_put_the_market_in_the_live_phase(acct, mkt):
    base = services.trades_pnl(mkt, "IN")["invested"]  # the fixture's account already has its opening deposit
    trades.add_cash(mkt, "IN", "deposit", 100000, on=D(2026, 10, 1))
    hold(mkt, SYMS[0], qty=5)
    t = services.trades_pnl(mkt, "IN")
    assert t and t["invested"] == base + 100000 and t["open"] == 1 and t["closed"] == 0
    assert abs(t["pnl"] - (t["value"] - t["invested"])) < 1e-6  # profit = value - money put in (a deposit is not profit)
    assert services.trades_pnl(mkt, "US") is None  # the other market has no account
    ph = services.phase_status(mkt, "IN", GATE, PHASES)
    assert ph["live"] is True and ph["id"] == 3
    assert any(c["id"] == 3 and "1 open" in c["text"] for c in ph["checks"])


def test_the_overview_payload_carries_both(acct, mkt):
    ov = services.overview(mkt)
    m = ov["markets"]["IN"]
    assert "phase" in m and "trades" in m and m["phase"]["checks"] and m["trades"]["invested"] > 0
    assert ov["markets"]["US"]["trades"] is None and ov["markets"]["US"]["phase"]["id"] in (0, 1, 2)


def test_signals_is_gone_from_the_menu_and_redirects_to_recommended():
    from pathlib import Path

    root = Path(services.__file__).parent / "static"
    assert 'data-page="signals"' not in (root / "index.html").read_text()
    js = (root / "app.js").read_text()
    assert 'signals: () => { location.hash = "#/recommended"; }' in js
