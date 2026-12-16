"""Research loaders and the end-to-end research check, on synthetic data with planted
splits/bonuses whose correct adjusted returns are known."""

import numpy as np
import pytest
from psycopg.types.numeric import FloatLoader
from synthetic import populate  # tests/ is on sys.path under pytest

from jineeei.research import check, data


@pytest.fixture
def market_db(conn):
    planted = populate(conn)
    conn.adapters.register_loader("numeric", FloatLoader)
    return conn, planted


@pytest.mark.parametrize("market", ["IN", "US"])
def test_split_and_bonus_are_adjusted(market_db, market):
    conn, planted = market_db
    px = data.prices(market, "2023-01-01", "2026-10-16", conn=conn)
    hit = [(sym, days[0]) for (m, sym), days in planted.items() if m == market and days]
    assert hit
    for sym, day in hit:
        s = px[px.symbol == sym].set_index("trade_date")
        d = np.datetime64(day)
        raw = s.close.loc[d] / s.close.shift().loc[d] - 1
        assert raw < -0.4, (sym, raw)  # the raw close halves
        assert abs(s.ret.loc[d]) < 0.1, (sym, s.ret.loc[d])  # the adjusted return doesn't
        # adj_close is continuous and consistent with ret everywhere
        np.testing.assert_allclose(
            (s.adj_close / s.adj_close.shift() - 1).iloc[1:], s.ret.iloc[1:], atol=2e-3
        )
        assert s.adj_close.iloc[-1] == pytest.approx(s.close.iloc[-1], rel=1e-4)


def test_universe_flag_and_history(market_db):
    conn, _ = market_db
    px = data.prices(
        "US", "2026-01-01", "2026-10-16", universe="US_LIQ", history_days=400, conn=conn
    )
    assert px.trade_date.min() < np.datetime64("2025-01-01")  # history loaded
    assert not px.loc[px.trade_date < np.datetime64("2026-01-01"), "in_universe"].any()
    assert px.loc[px.trade_date >= np.datetime64("2026-01-01"), "in_universe"].all()
    assert len(data.universe("US", "2026-10-16", conn=conn)) == 40


def test_research_check_runs_clean(market_db):
    conn, _ = market_db
    text, problems = check.run(years=3, url=conn.test_url)
    assert "section failed" not in text, text
    assert problems == [], text
    assert "Corporate-action adjustments detected: 10" in text  # 40 stocks, every 4th, per market
    assert text.count("event study") == 2


def test_research_check_flags_missing_universe(conn):
    populate(conn, n_in=8, n_us=8)
    conn.execute("DELETE FROM universe_snapshots WHERE universe = 'US_LIQ'")
    conn.commit()
    text, problems = check.run(years=1, url=conn.test_url)
    assert any("US: no liquid-universe snapshots" in p for p in problems), text
    assert "IN: event study" in text
