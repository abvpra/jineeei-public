"""Point-in-time liquidity universes, one per market.

Each trading day, every common stock is ranked by its average traded value over its last
20 sessions; the top N above a minimum price form that day's universe. Rankings use only
data up to that day, so a backtest on date D never sees stocks that only became liquid (or
listed) later — and stocks that later collapsed or delisted are still in it.

  IN_LIQ  NSE EQ-series stocks (no ETFs), close >= ₹50, top 500  (roughly Nifty 500 territory)
  US_LIQ  US common stock, close >= $5, top 1000  (roughly Russell 1000 territory)
  IN_MOVER  every NSE EQ-series stock (no ETFs) whose 20-day average traded value is at least ₹2 crore, with no
          price floor and no cap on the count: the wider universe of the mover model (ML plan 2a-2). A stock needs
          250+ sessions of history to be *eligible* for a trade, but that is a column of `mover_daily`, not a
          membership rule here. Built on request (`jineeei universe --universe IN_MOVER --from ...`).

  US_MOVER  every US common stock (asset_type Stock, close >= $1) whose 20-day average traded value is at least
          $20 million, no cap on the count: the wider universe of the US mover model (hub plan phase C). The big-movers
          study found US_LIQ 1000 holds only 9% of the US movers; this roughly doubles the tradable pool. Built on
          request (`jineeei universe --universe US_MOVER --from ...`), point in time like the others.

Bars dated before an instrument's listing date are ignored: they belong to an earlier
company that used the same ticker.

Nifty 100 (IN) and the pinned US lists stay as reference universes alongside these.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import psycopg


@dataclass(frozen=True)
class LiquidityUniverse:
    name: str
    market: str
    top_n: int
    min_price: float
    lookback: int = 20
    eligibility_sql: str = ""
    min_adv: float = 0.0  # also needs this average traded value (local currency) over the lookback


UNIVERSES = {
    "IN": LiquidityUniverse(
        "IN_LIQ", "IN", 500, 50.0, eligibility_sql="i.series = 'EQ' AND i.asset_type = 'Stock'"
    ),
    "US": LiquidityUniverse("US_LIQ", "US", 1000, 5.0, eligibility_sql="i.asset_type = 'Stock'"),
}
MOVER_MIN_ADV = 2e7  # ₹2 crore a day
MOVER_MIN_ADV_US = 2e7  # $20 million a day
OPTIONAL = {
    "IN_MOVER": LiquidityUniverse(
        "IN_MOVER", "IN", 100_000, 0.0, eligibility_sql="i.series = 'EQ' AND i.asset_type = 'Stock'",
        min_adv=MOVER_MIN_ADV,
    ),
    "US_MOVER": LiquidityUniverse(
        "US_MOVER", "US", 100_000, 1.0, eligibility_sql="i.asset_type = 'Stock'", min_adv=MOVER_MIN_ADV_US,
    ),
}  # built on request, not by the nightly job


def get(market: str, name: str | None = None) -> LiquidityUniverse:
    return OPTIONAL[name] if name else UNIVERSES[market]


def build(conn: psycopg.Connection, market: str, start: dt.date, end: dt.date, name: str | None = None,
          min_adv: float | None = None) -> int:  # fmt: skip
    """(Re)computes snapshots for every trading date in [start, end]. Returns rows written.
    `name` picks an optional universe (IN_MOVER); `min_adv` overrides its liquidity floor."""
    u = get(market, name)
    if min_adv is not None:
        u = LiquidityUniverse(**{**u.__dict__, "min_adv": min_adv})
    # Load enough history before `start` to fill the first window.
    history_from = start - dt.timedelta(days=u.lookback * 3)
    conn.execute(
        "DELETE FROM universe_snapshots WHERE universe = %s AND as_of BETWEEN %s AND %s",
        (u.name, start, end),
    )
    cur = conn.execute(
        f"""
        INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value)
        SELECT %(name)s, trade_date, instrument_id, rnk, adv
        FROM (
            SELECT w.*, rank() OVER (PARTITION BY trade_date ORDER BY adv DESC) AS rnk
            FROM (
                SELECT o.trade_date, o.instrument_id, o.close,
                       avg(COALESCE(o.turnover, o.close * o.volume)) OVER win AS adv,
                       count(*) OVER win AS n
                FROM ohlcv_daily o
                JOIN instruments i ON i.id = o.instrument_id
                WHERE i.market = %(market)s AND {u.eligibility_sql}
                  AND (i.listed_on IS NULL OR o.trade_date >= i.listed_on)
                  AND o.trade_date BETWEEN %(history_from)s AND %(end)s
                WINDOW win AS (PARTITION BY o.instrument_id ORDER BY o.trade_date
                               ROWS BETWEEN {u.lookback - 1} PRECEDING AND CURRENT ROW)
            ) w
            WHERE w.trade_date BETWEEN %(start)s AND %(end)s
              AND w.n >= %(lookback)s AND w.close >= %(min_price)s AND w.adv > 0 AND w.adv >= %(min_adv)s
        ) ranked
        WHERE rnk <= %(top_n)s
        """,
        {
            "name": u.name,
            "market": market,
            "history_from": history_from,
            "start": start,
            "end": end,
            "lookback": u.lookback,
            "min_price": u.min_price,
            "min_adv": u.min_adv,
            "top_n": u.top_n,
        },
    )
    n = cur.rowcount
    conn.commit()
    return n


def missing_dates(
    conn: psycopg.Connection, market: str, start: dt.date, end: dt.date, name: str | None = None
) -> list[dt.date]:
    """Trading dates with prices but no snapshot yet."""
    u = get(market, name)
    rows = conn.execute(
        """
        SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
        WHERE i.market = %s AND o.trade_date BETWEEN %s AND %s
        EXCEPT SELECT as_of FROM universe_snapshots WHERE universe = %s
        ORDER BY 1
        """,
        (market, start, end, u.name),
    ).fetchall()
    return [r[0] for r in rows]


def extend(conn: psycopg.Connection, market: str, name: str | None = None, today: dt.date | None = None,
           max_days: int = 120) -> int:  # fmt: skip
    """Builds the snapshots a universe is missing between its last snapshot and the newest price day (contiguous runs
    only, so a gap in the middle is filled too). Returns rows written; 0 when it is already up to date."""
    u = get(market, name)
    last = conn.execute(
        "SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s",
        (market,),
    ).fetchone()[0]
    if last is None:
        return 0
    end = min(last, today) if today else last
    first = conn.execute("SELECT min(as_of) FROM universe_snapshots WHERE universe = %s", (u.name,)).fetchone()[0]
    if first is None:
        return 0  # nothing built yet: the first build is the owner's `universe --from` call
    missing = missing_dates(conn, market, max(first, end - dt.timedelta(days=max_days)), end, name)
    n = 0
    i = 0
    while i < len(missing):
        j = i
        while j + 1 < len(missing) and (missing[j + 1] - missing[j]).days <= 5:
            j += 1
        n += build(conn, market, missing[i], missing[j], name)
        i = j + 1
    return n


def members_as_of(conn: psycopg.Connection, market: str, day: dt.date) -> list[tuple[int, str]]:
    """The universe a strategy could have known about at the close of `day`."""
    u = UNIVERSES[market]
    return conn.execute(
        """
        SELECT i.id, i.symbol FROM universe_snapshots s JOIN instruments i ON i.id = s.instrument_id
        WHERE s.universe = %s AND s.as_of = (
            SELECT max(as_of) FROM universe_snapshots WHERE universe = %s AND as_of <= %s)
        ORDER BY s.rank
        """,
        (u.name, u.name, day),
    ).fetchall()
