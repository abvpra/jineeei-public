"""US event dates for the Marks "Day before an event" part (table event_dates).

results    SEC 8-K filings with item 2.02 ("Results of Operations"): the earnings release
           itself, so past dates are real (submissions API, one call per company)
           Alpha Vantage earnings calendar: upcoming report dates for every company in one
           call (needs ALPHAVANTAGE_API_KEY); replaced on every run as dates get confirmed
dividends  Alpaca corporate actions (cash dividends, ex-dates, past and announced)
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import os

import psycopg
import requests  # noqa: F401  tests patch us_events.requests.get; netpolicy.get(None, ...) calls requests.get

from .. import av_budget, netpolicy, runlog
from ..config import get_settings
from ..db import upsert
from ..web import live
from .sec_fundamentals import SUBMISSIONS, TICKERS, SecClient

log = logging.getLogger(__name__)
AV_URL = "https://www.alphavantage.co/query"
ALPACA_ACTIONS = "https://data.alpaca.markets/v1/corporate-actions"
CHUNK_DAYS = 90
COLS = ["market", "symbol", "event_date", "kind", "source"]


def parse_sec_results(j: dict | None) -> list[dt.date]:
    """Filing dates of the company's 8-Ks that carry item 2.02 (the earnings release)."""
    rec = ((j or {}).get("filings") or {}).get("recent") or {}
    forms, items, dates = rec.get("form") or [], rec.get("items") or [], rec.get("filingDate") or []
    out = set()
    for form, it, d in zip(forms, items, dates, strict=False):
        if form in ("8-K", "8-K/A") and "2.02" in str(it).split(","):
            try:
                out.add(dt.date.fromisoformat(d))
            except (TypeError, ValueError):
                continue
    return sorted(out)


def _accepted(rec: dict, i: int) -> dt.datetime | None:
    """SEC's acceptance time of filing `i` of a submissions `recent` block (UTC), or None."""
    acc = rec.get("acceptanceDateTime") or []
    if i >= len(acc) or not acc[i]:
        return None
    try:
        t = dt.datetime.fromisoformat(str(acc[i]))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def parse_sec_release_times(j: dict | None) -> dict[dt.date, dt.datetime]:
    """When each results release became public: {filing date: the earliest SEC acceptance time (UTC) of that day's 8-K
    item 2.02 or results 6-K}. The date alone cannot say whether the news came before the open, during the day or
    after the close; the acceptance time can. A filing without a stored time is left out (the study drops those events)."""
    rec = ((j or {}).get("filings") or {}).get("recent") or {}
    forms, items, dates = rec.get("form") or [], rec.get("items") or [], rec.get("filingDate") or []
    descs = rec.get("primaryDocDescription") or []
    out: dict[dt.date, dt.datetime] = {}
    for i, (form, d) in enumerate(zip(forms, dates, strict=False)):
        it = str(items[i]).split(",") if i < len(items) and items[i] else []
        desc = str(descs[i]).lower() if i < len(descs) and descs[i] else ""
        if not ((form in ("8-K", "8-K/A") and "2.02" in it) or (form == "6-K" and any(w in desc for w in RESULTS_WORDS))):
            continue
        t = _accepted(rec, i)
        try:
            day = dt.date.fromisoformat(d)
        except (TypeError, ValueError):
            continue
        if t is not None and (day not in out or t < out[day]):
            out[day] = t
    return out


RESULTS_WORDS = ("result", "earning", "quarter", "financial statement", "interim", "half-year", "half year")
FOREIGN_FORMS = ("20-F", "6-K", "40-F", "F-1", "F-3", "F-4")
PROSPECTUS_FORMS = ("S-1", "S-1/A", "424B4", "424B1", "424B3", "F-1", "F-1/A")


def parse_sec_6k(j: dict | None) -> list[dt.date]:
    """Filing dates of a foreign issuer's 6-Ks that look like a results release (the filing's own description names
    results, earnings, a quarter, financial statements or interim figures). Foreign private issuers file 6-K and 20-F
    instead of 8-K and 10-Q, so this is their release date."""
    rec = ((j or {}).get("filings") or {}).get("recent") or {}
    forms, descs, dates = rec.get("form") or [], rec.get("primaryDocDescription") or [], rec.get("filingDate") or []
    out = set()
    for i, (form, d) in enumerate(zip(forms, dates, strict=False)):
        desc = str(descs[i]).lower() if i < len(descs) and descs[i] else ""
        if form == "6-K" and any(w in desc for w in RESULTS_WORDS):
            try:
                out.add(dt.date.fromisoformat(d))
            except (TypeError, ValueError):
                continue
    return sorted(out)


def listing_kind_from_filings(j: dict | None, listed_on: dt.date, window_days: int = 150) -> str | None:
    """Guesses a recent listing's kind from the company's SEC filings: a foreign private issuer (20-F / 6-K / 40-F, no
    10-K or 10-Q) is an ADR listing; otherwise a prospectus (S-1 / 424B) filed in the `window_days` before the listing is an
    IPO; a company with neither is a direct listing or an old company (`direct`). None when SEC knows nothing about it."""
    rec = ((j or {}).get("filings") or {}).get("recent") or {}
    forms, dates = rec.get("form") or [], rec.get("filingDate") or []
    if not forms:
        return None
    have = set(forms)
    if have & {"20-F", "6-K", "40-F"} and not have & {"10-K", "10-Q", "8-K"}:
        return "adr_listing"
    lo = listed_on - dt.timedelta(days=window_days)
    for f, d in zip(forms, dates, strict=False):
        if f in PROSPECTUS_FORMS:
            try:
                if lo <= dt.date.fromisoformat(d) <= listed_on + dt.timedelta(days=5):
                    return "ipo"
            except (TypeError, ValueError):
                continue
    return "direct"


def parse_av_calendar(text: str) -> list[tuple[str, dt.date]]:
    """(symbol, report date) rows of Alpha Vantage's earnings calendar CSV."""
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        try:
            out.append(
                (
                    r["symbol"].strip().upper().replace("-", "."),
                    dt.date.fromisoformat(r["reportDate"]),
                )
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return out


def parse_alpaca_dividends(j: dict) -> list[tuple[str, dt.date]]:
    """(symbol, ex-date) of the cash dividends in one page of Alpaca's corporate actions."""
    out = []
    for d in ((j or {}).get("corporate_actions") or {}).get("cash_dividends") or []:
        try:
            out.append(
                (str(d["symbol"]).upper().replace("-", "."), dt.date.fromisoformat(d["ex_date"]))
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _members(conn: psycopg.Connection) -> set[str]:
    return {
        r[0] for r in conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'US_LIQ'")
    }


def recent_listings(conn: psycopg.Connection, days: int = 400) -> set[str]:
    """US common stocks listed in the last `days` days: new listings and ADRs, which may sit outside the liquid universe."""
    return {r[0] for r in conn.execute(
        "SELECT symbol FROM instruments WHERE market = 'US' AND asset_type = 'Stock' AND listed_on >= %s",
        (dt.date.today() - dt.timedelta(days=days),))}  # fmt: skip


def collect_listing_kinds(conn: psycopg.Connection, client: SecClient, days: int = 400) -> int:
    """Tags recent listings ipo / adr_listing / direct from their SEC filings. Only stocks still `unknown` and never set by the
    owner are touched, so the owner's choice always stands. Lock-up estimates are rebuilt for the ones that changed."""
    tick = client.get(TICKERS) or {}
    cik_of = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in tick.values()}
    todo = conn.execute(
        "SELECT symbol, listed_on FROM instruments WHERE market = 'US' AND asset_type = 'Stock' AND listed_on >= %s "
        "AND listing_kind = 'unknown' AND NOT listing_kind_set ORDER BY listed_on DESC",
        (dt.date.today() - dt.timedelta(days=days),)).fetchall()  # fmt: skip
    n = 0
    for sym, listed in todo:
        if sym not in cik_of:
            continue
        kind = listing_kind_from_filings(client.get(SUBMISSIONS.format(cik=cik_of[sym])), listed)
        if kind and kind != "unknown":
            conn.execute("UPDATE instruments SET listing_kind = %s WHERE market = 'US' AND symbol = %s AND NOT listing_kind_set",
                         (kind, sym))  # fmt: skip
            n += 1
    if n:
        from ..research import new_listings

        new_listings.refresh_lockups(conn, "US")
    return n


def collect_sec(conn: psycopg.Connection, client: SecClient, members: set[str]) -> int:
    tick = client.get(TICKERS) or {}
    cik_of = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in tick.values()}
    rows = []
    for sym in sorted(members):
        if sym not in cik_of:
            continue
        j = client.get(SUBMISSIONS.format(cik=cik_of[sym]))
        at = parse_sec_release_times(j)
        rows += [("US", sym, d, "results", "sec_8k", at.get(d)) for d in parse_sec_results(j)]
        rows += [("US", sym, d, "results", "sec_6k", at.get(d)) for d in parse_sec_6k(j)]  # foreign issuers (ADRs)
    return (
        upsert(conn, "event_dates", [*COLS, "released_at"], ["market", "symbol", "event_date", "kind"], rows)
        if rows
        else 0
    )


def collect_calendar(conn: psycopg.Connection, members: set[str], today: dt.date) -> int:
    key = get_settings().alphavantage_api_key
    if not key:
        log.warning("ALPHAVANTAGE_API_KEY is not set: upcoming US earnings dates are skipped")
        return 0
    try:
        av_budget.spend("jobs")
    except av_budget.BudgetSpent as e:
        log.warning("US earnings calendar skipped: %s", e)
        return 0
    r = netpolicy.get(
        None,
        AV_URL,
        params={"function": "EARNINGS_CALENDAR", "horizon": "3month", "apikey": key},
        timeout=60,
    )
    r.raise_for_status()
    got = [(s, d) for s, d in parse_av_calendar(r.text) if s in members and d >= today]
    if not got:
        log.warning(
            "Alpha Vantage returned no usable earnings dates: %s", r.text[:120].replace("\n", " ")
        )
        return 0
    conn.execute(
        "DELETE FROM event_dates WHERE market = 'US' AND source = 'alphavantage_calendar' AND event_date >= %s",
        (today,),
    )
    rows = [("US", s, d, "results", "alphavantage_calendar") for s, d in sorted(set(got))]
    return upsert(conn, "event_dates", COLS, ["market", "symbol", "event_date", "kind"], rows)


def collect_dividends(
    conn: psycopg.Connection, members: set[str], start: dt.date, end: dt.date
) -> int:
    rows, a = [], start
    while a <= end:
        b = min(end, a + dt.timedelta(days=CHUNK_DAYS - 1))
        token = None
        for _ in range(60):
            params = {
                "types": "cash_dividend",
                "start": a.isoformat(),
                "end": b.isoformat(),
                "limit": 1000,
            }
            if token:
                params["page_token"] = token
            j = live._alpaca(ALPACA_ACTIONS, params)
            rows += [
                ("US", s, d, "dividend", "alpaca")
                for s, d in parse_alpaca_dividends(j)
                if s in members
            ]
            token = j.get("next_page_token")
            if not token:
                break
        a = b + dt.timedelta(days=1)
    rows = sorted(set(rows))
    return (
        upsert(conn, "event_dates", COLS, ["market", "symbol", "event_date", "kind"], rows)
        if rows
        else 0
    )


def collect(conn: psycopg.Connection, start: dt.date | None = None, end: dt.date | None = None,
            sec: bool = True) -> dict:  # fmt: skip
    """Store US results and dividend dates. Each source is independent: one failing (no key,
    rate limit) does not stop the others; the run fails if every source failed."""
    today = dt.date.today()
    if (
        start is None
    ):  # first run: a year of dividends for the test; later runs: just the recent ones
        have = conn.execute(
            "SELECT count(*) FROM event_dates WHERE market = 'US' AND kind = 'dividend'"
        ).fetchone()[0]
        start = today - dt.timedelta(days=30 if have else 400)
    end = end or today + dt.timedelta(days=60)
    members, out, errors = _members(conn) | recent_listings(conn), {}, []  # new listings and ADRs may be outside US_LIQ
    with runlog.track(conn, "us_events", today) as run:
        run.range_from = start
        steps = [("dividends", lambda: collect_dividends(conn, members, start, end)),
                 ("calendar", lambda: collect_calendar(conn, members, today))]  # fmt: skip
        if sec:
            client = SecClient(os.environ.get("SEC_USER_AGENT", ""))
            steps.insert(0, ("sec_results", lambda: collect_sec(conn, client, members)))
            steps.append(("listing_kinds", lambda: collect_listing_kinds(conn, client)))
        for name, fn in steps:
            try:
                out[name] = fn()
                conn.commit()
            except Exception as e:  # noqa: BLE001 - report and carry on with the other sources
                conn.rollback()
                errors.append(f"{name}: {e}")
                log.warning("us-events %s failed: %s", name, e)
        run.rows = sum(out.values())
        run.message = ", ".join(f"{k} {v}" for k, v in out.items()) + (
            f"; failed: {'; '.join(errors)}" if errors else ""
        )
        if errors and not out:
            raise RuntimeError("; ".join(errors))
    return out
