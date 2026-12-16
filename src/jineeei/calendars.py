"""Expected trading sessions per market.

US: exchange_calendars XNYS.
IN: weekdays minus NSE holidays from the market_holidays table (filled by
`jineeei nse-holidays`); falls back to exchange_calendars XBOM for years with
no NSE rows. Muhurat (special Diwali) sessions are not expected automatically;
collect them with an explicit --date.
"""

from __future__ import annotations

import datetime as dt
import functools

import exchange_calendars as xcals
import psycopg


@functools.lru_cache(maxsize=4)
def _xcal(code: str):
    return xcals.get_calendar(code, start="2015-01-01")


def _xcal_sessions(code: str, start: dt.date, end: dt.date) -> list[dt.date]:
    cal = _xcal(code)
    last = cal.last_session.date()
    end = min(end, last)
    if end < start:
        return []
    return [d.date() for d in cal.sessions_in_range(start.isoformat(), end.isoformat())]


def expected_sessions(
    conn: psycopg.Connection | None, market: str, start: dt.date, end: dt.date
) -> list[dt.date]:
    if market == "US":
        return _xcal_sessions("XNYS", start, end)
    if market != "IN":
        raise ValueError(market)

    holidays: set[dt.date] = set()
    years_with_rows: set[int] = set()
    if conn is not None:
        for (d,) in conn.execute(
            "SELECT holiday_date FROM market_holidays WHERE market = 'IN' "
            "AND holiday_date BETWEEN %s AND %s",
            (start, end),
        ):
            holidays.add(d)
        for (y,) in conn.execute(
            "SELECT DISTINCT extract(year FROM holiday_date)::int FROM market_holidays "
            "WHERE market = 'IN'"
        ):
            years_with_rows.add(y)

    out: list[dt.date] = []
    fallback: set[dt.date] | None = None
    d = start
    while d <= end:
        if d.weekday() < 5:
            if d.year in years_with_rows:
                if d not in holidays:
                    out.append(d)
            else:
                if fallback is None:
                    fallback = set(_xcal_sessions("XBOM", start, end))
                if d in fallback:
                    out.append(d)
        d += dt.timedelta(days=1)
    return out
