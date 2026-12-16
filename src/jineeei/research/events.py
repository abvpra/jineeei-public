"""Event days for the Marks "Day before an event" part.

An event is a date the market is waiting for: a results filing or a dividend ex-date. The
day before one, a stock's marks get a score from how that stock itself reacted around its
last events (its average move vs the market over the day before to the day after).

Where the dates come from (all stored by the other jobs). India:
  results    quarterly_results.available_on (filing date). Rows whose date is exactly the SEBI
             deadline (quarter end + 45 or 60 days) are skipped: that is also how a *missing*
             filing date is estimated, so it can't be told apart from a real one.
  dividends  corporate_actions ex-dates (kind 'dividend')
  notices    "Board Meeting Intimation" filings in news_items that name a date and results or
             a dividend: how a results date is known a week or so ahead in real time

US (table event_dates, jobs `us-events`): SEC 8-K item 2.02 earnings releases for past dates,
Alpha Vantage's earnings calendar for upcoming ones, Alpaca cash dividends.

Point in time: the test uses the real filing / ex-dates (companies announce them days to weeks
ahead), so it is slightly optimistic about how early they were known.
"""

from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

from . import data

MIN_EVENTS = 3  # past events of the same kind needed to judge how a stock reacts
SETTLE_DAYS = 4  # a past event counts once its two-session reaction is over
KINDS = ("results", "dividend")

MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_RES = [
    re.compile(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[\s,-]+{_MON}[\s,-]+(\d{{4}})\b", re.IGNORECASE
    ),  # 20 October 2026
    re.compile(
        rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE
    ),  # October 20, 2026
]
_NUM = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")  # 20/10/2026 (day first, as in India)


def dates_in(text: str) -> list[dt.date]:
    out: list[dt.date] = []
    for m in _DATE_RES[0].finditer(text):
        out.append(_mk(int(m.group(3)), MONTHS[m.group(2)[:3].lower()], int(m.group(1))))
    for m in _DATE_RES[1].finditer(text):
        out.append(_mk(int(m.group(3)), MONTHS[m.group(1)[:3].lower()], int(m.group(2))))
    for m in _NUM.finditer(text):
        out.append(_mk(int(m.group(3)), int(m.group(2)), int(m.group(1))))
    return sorted({d for d in out if d})


def _mk(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def notice_events(news: pd.DataFrame) -> pd.DataFrame:
    """Results / dividend dates named in board-meeting notices (news rows with symbol,
    published_at, headline, summary)."""
    rows = []
    for r in news.itertuples():
        text = f"{r.headline} {r.summary or ''}".lower()
        if "board meeting" not in text:
            continue
        kind = (
            "results"
            if re.search(r"result|financial", text)
            else "dividend"
            if "dividend" in text
            else None
        )
        if kind is None:
            continue
        pub = pd.Timestamp(r.published_at).date()
        for d in dates_in(text):
            if pub <= d <= pub + dt.timedelta(days=45):
                rows.append((r.symbol, d, kind, "notice"))
    return pd.DataFrame(rows, columns=["symbol", "event_date", "kind", "source"])


def load_events(conn, market: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """Known event dates in [start, end]: symbol, event_date (Timestamp), kind, source."""
    cols = ["symbol", "event_date", "kind", "source"]
    q = {"m": market, "s": start, "e": end}
    parts = [data.query(
        """SELECT symbol, event_date, kind, source FROM event_dates
           WHERE market = %(m)s AND event_date BETWEEN %(s)s AND %(e)s""", q, conn)]  # fmt: skip
    if market == "IN":
        res = data.query(
            """SELECT symbol, available_on AS event_date FROM quarterly_results
               WHERE market = %(m)s AND available_on BETWEEN %(s)s AND %(e)s
                 AND available_on <> period_end + CASE WHEN extract(month FROM period_end) = 3 THEN 60 ELSE 45 END""",
            q, conn)  # fmt: skip
        parts.append(
            res.drop_duplicates(["symbol", "event_date"]).assign(kind="results", source="filing")
        )
        parts.append(data.query(
            """SELECT symbol, ex_date AS event_date FROM corporate_actions
               WHERE market = %(m)s AND kind = 'dividend' AND ex_date BETWEEN %(s)s AND %(e)s""",
            q, conn).drop_duplicates().assign(kind="dividend", source="corporate_actions"))  # fmt: skip
        nt = data.query(
            """SELECT symbol, published_at, headline, summary FROM news_items
               WHERE market = %(m)s AND published_at >= %(s)s::date - 1 AND published_at < %(e)s::date + 1
                 AND lower(headline || ' ' || coalesce(summary, '')) LIKE '%%board meeting%%'""",
            q, conn)  # fmt: skip
        if len(nt):
            parts.append(notice_events(nt))
    parts = [p[cols] for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=cols)
    ev = pd.concat(parts, ignore_index=True)
    ev["event_date"] = pd.to_datetime(ev["event_date"])
    ev = ev.drop_duplicates(["symbol", "event_date", "kind"]).sort_values("event_date")
    return ev.reset_index(drop=True)


def next_session(d: dt.date) -> dt.date:
    """The next weekday after d (market holidays aren't known here)."""
    n = d + dt.timedelta(days=1)
    while n.weekday() >= 5:
        n += dt.timedelta(days=1)
    return n


def pre_event(events: pd.DataFrame, wide: pd.DataFrame, as_of: dt.date,
              symbols: pd.Index) -> pd.DataFrame:  # fmt: skip
    """For stocks with an event on the next session: the kind, the date, how many past events
    of that kind there are and the stock's average excess return around them (close of the
    session before the event to close of the one after it)."""
    cols = ["pre_event_kind", "pre_event_date", "pre_event_n", "pre_event_avg"]
    out = pd.DataFrame(index=symbols, columns=cols)
    if events is None or events.empty or wide.empty:
        return out
    tom = pd.Timestamp(next_session(as_of))
    today = pd.Timestamp(as_of)
    up = events.loc[(events["event_date"] > today) & (events["event_date"] <= tom)]
    up = up.loc[up["symbol"].isin(symbols)].drop_duplicates("symbol", keep="first")
    if up.empty:
        return out
    idx = wide.index
    past = events.loc[events["event_date"] <= today - pd.Timedelta(days=SETTLE_DAYS)]
    by = {k: g for k, g in past.groupby(["symbol", "kind"])}
    mkt: dict[int, float] = {}
    last = len(idx) - 1
    for r in up.itertuples():
        g = by.get((r.symbol, r.kind))
        if g is None or r.symbol not in wide.columns:
            out.loc[r.symbol, ["pre_event_kind", "pre_event_date", "pre_event_n"]] = [
                r.kind,
                r.event_date.date(),
                0,
            ]
            continue
        col = wide[r.symbol].to_numpy(dtype=float)
        ex = []
        for d in g["event_date"].drop_duplicates():
            j = int(idx.searchsorted(d))
            if j < 1 or j + 1 > last:
                continue
            if j not in mkt:
                a, b = (
                    wide.iloc[j - 1].to_numpy(dtype=float),
                    wide.iloc[j + 1].to_numpy(dtype=float),
                )
                ret = np.clip(b / a - 1, -0.9, 2.0)
                mkt[j] = float(np.nanmean(ret))
            if np.isfinite(col[j - 1]) and np.isfinite(col[j + 1]) and col[j - 1] > 0:
                ex.append(float(np.clip(col[j + 1] / col[j - 1] - 1, -0.9, 2.0)) - mkt[j])
        out.loc[r.symbol, ["pre_event_kind", "pre_event_date", "pre_event_n"]] = [
            r.kind,
            r.event_date.date(),
            len(ex),
        ]
        if len(ex) >= MIN_EVENTS:
            out.loc[r.symbol, "pre_event_avg"] = float(np.mean(ex))
    out["pre_event_avg"] = out["pre_event_avg"].astype(float)
    return out
