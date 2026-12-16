"""Stores recent news and company filings for the liquid universes (news_items), so the
Marks engine can score news and news rules can be backtested later.

  India  NSE corporate announcements for all equities (one request per day of filings)
  US     Alpaca news (Benzinga), all symbols, paged; kept for US_LIQ members
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import time

import psycopg

from .. import runlog
from ..db import upsert
from ..http import NseClient
from ..web import live

log = logging.getLogger(__name__)
NSE_URL = ("https://www.nseindia.com/api/corporate-announcements?index=equities"
           "&from_date={a:%d-%m-%Y}&to_date={b:%d-%m-%Y}")  # fmt: skip
# Routine filings that carry no information about the business.
ROUTINE = ("trading window", "closure of trading", "loss of share certificate", "duplicate share",
           "copy of newspaper", "newspaper publication", "certificate under regulation 74",
           "compliance certificate", "investor complaints", "change in rta")  # fmt: skip


def news_id(market: str, symbol: str, time: str, headline: str) -> str:
    return hashlib.sha1(f"{market}|{symbol}|{time}|{headline}".encode()).hexdigest()[:20]


def is_routine(headline: str) -> bool:
    h = headline.lower()
    return any(r in h for r in ROUTINE)


def store(conn, market: str, items: list[dict], keep: set[str] | None = None) -> int:
    rows = {}
    for it in items:
        for sym in it.get("symbols") or [it.get("symbol")]:
            if not sym or (keep is not None and sym not in keep) or is_routine(it["headline"]):
                continue
            i = news_id(market, sym, it["time"], it["headline"])
            rows[i] = (i, market, sym, it["time"], it["headline"][:500], it.get("summary"),
                       it.get("url"), it.get("source") or "news", it.get("kind") or "news")  # fmt: skip
    return upsert(conn, "news_items",
                  ["id", "market", "symbol", "published_at", "headline", "summary", "url",
                   "source", "kind"], ["id"], list(rows.values()))  # fmt: skip


def collect_in(conn: psycopg.Connection, client: NseClient, days: int = 3) -> int:
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    with runlog.track(conn, "news_in", end) as run:
        run.range_from = start
        r = client.get(NSE_URL.format(a=start, b=end), api=True)
        if r is None:
            raise runlog.NotPublished("announcements endpoint returned 404")
        items = live.parse_nse_announcements(r.json())
        run.rows = store(conn, "IN", items)
        run.message = f"{len(items)} announcements, {run.rows} stored (routine filings skipped)"
    return run.rows


def collect_us(conn: psycopg.Connection, days: int = 3, max_pages: int = 40) -> int:
    end = dt.date.today()
    keep = {r[0] for r in conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'US_LIQ'")}  # fmt: skip
    with runlog.track(conn, "news_us", end) as run:
        run.range_from = end - dt.timedelta(days=days)
        token, items = None, []
        for _ in range(max_pages):
            params = {"limit": 50, "sort": "desc", "start": run.range_from.isoformat()}
            if token:
                params["page_token"] = token
            j = live._alpaca("https://data.alpaca.markets/v1beta1/news", params)
            for a in j.get("news") or []:
                if (it := live.alpaca_item(a)):
                    items.append(it)
            token = j.get("next_page_token")
            if not token:
                break
        run.rows = store(conn, "US", items, keep)
        run.message = f"{len(items)} articles, {run.rows} rows for US_LIQ stocks"
    return run.rows


def collect_symbol(conn: psycopg.Connection, market: str, symbol: str) -> int:
    """The same sources as collect_in / collect_us (NSE announcements, Alpaca news) for ONE symbol; stored like the nightly rows. Returns rows stored."""
    symbol = symbol.upper()
    live.CACHE._d.pop(("news", market, symbol), None)  # the live news panel reads fresh too
    items = live._news(market, symbol)
    return store(conn, market, items, {symbol})


# ------------------------------------------------------------------ history backfill
EMPTY_STOP = 10  # consecutive empty weekdays that mean NSE is not serving that far back
ALPACA_PAUSE = 0.35  # seconds between pages (the plan allows 200 requests a minute)


def ever_liquid(conn, market: str, start: dt.date, end: dt.date) -> set[str]:
    """Symbols that were in the liquid universe on any day of [start, end]."""
    return {r[0] for r in conn.execute(
        "SELECT DISTINCT i.symbol FROM universe_snapshots s JOIN instruments i ON i.id = s.instrument_id "
        "WHERE s.universe = %s AND s.as_of BETWEEN %s AND %s", (f"{market}_LIQ", start, end))}  # fmt: skip


def backfill_in(conn, client: NseClient, start: dt.date, end: dt.date) -> dict:
    """NSE announcements, one request per day, kept for stocks that were liquid in the window.
    Days that already have filings stored are skipped, so an interrupted run resumes."""
    keep = ever_liquid(conn, "IN", start, end)
    have = {r[0] for r in conn.execute(
        "SELECT DISTINCT (published_at AT TIME ZONE 'Asia/Kolkata')::date FROM news_items "
        "WHERE market = 'IN' AND kind = 'filing' AND published_at >= %s AND published_at < %s",
        (start, end + dt.timedelta(days=1)))}  # fmt: skip
    out = {"days": 0, "requests": 0, "rows": 0, "skipped": 0, "stopped": None}
    empty = 0
    with runlog.track(conn, "news_backfill_in", end) as run:
        run.range_from = start
        day = start
        while day <= end:
            if day in have:
                out["skipped"] += 1
            else:
                r = client.get(NSE_URL.format(a=day, b=day), api=True)
                out["requests"] += 1
                items = live.parse_nse_announcements(r.json()) if r is not None else []
                out["rows"] += store(conn, "IN", items, keep)
                conn.commit()
                out["days"] += 1
                if day.weekday() < 5:  # weekends are quiet and neither count nor reset
                    empty = 0 if items else empty + 1
                if empty >= EMPTY_STOP:
                    out["stopped"] = (f"{EMPTY_STOP} empty weekdays in a row ending {day}: NSE is "
                                      "probably not serving filings that far back")  # fmt: skip
                    break
                if out["days"] % 20 == 0:
                    log.info("news backfill IN: %s done, %d rows so far", day, out["rows"])
            day += dt.timedelta(days=1)
        run.rows = out["rows"]
        run.message = (f"{out['days']} days fetched, {out['skipped']} already stored, "
                       f"{out['rows']} filings kept" + (f"; STOPPED: {out['stopped']}" if out["stopped"] else ""))  # fmt: skip
    return out


def backfill_us(conn, start: dt.date, end: dt.date, window_days: int = 7, pause: float = ALPACA_PAUSE,
                max_pages: int = 600) -> dict:  # fmt: skip
    """Alpaca (Benzinga) news in weekly windows, oldest first, kept for stocks that were liquid in
    the window. Re-running a window only rewrites the same rows."""
    keep = ever_liquid(conn, "US", start, end)
    out = {"windows": 0, "requests": 0, "articles": 0, "rows": 0, "failed_windows": []}
    consecutive = 0
    with runlog.track(conn, "news_backfill_us", end) as run:
        run.range_from = start
        a = start
        while a <= end:
            b = min(a + dt.timedelta(days=window_days), end + dt.timedelta(days=1))
            token, items = None, []
            try:
                for _ in range(max_pages):
                    params = {"limit": 50, "sort": "asc", "start": a.isoformat(), "end": b.isoformat()}
                    if token:
                        params["page_token"] = token
                    j = _alpaca_retry(params)
                    out["requests"] += 1
                    for x in j.get("news") or []:
                        if (it := live.alpaca_item(x)):
                            items.append(it)
                    token = j.get("next_page_token")
                    if not token:
                        break
                    time.sleep(pause)
            except live.LiveError as e:
                if e.status in (401, 403, 503):  # no keys / refused: nothing a retry can fix, so say so once instead of an error row every run
                    raise runlog.NotPublished(f"US news backfill is off: {e.message} {e.hint or ''}".strip()) from e
                consecutive += 1
                out["failed_windows"].append(f"{a}: {e.message}")
                log.warning("news backfill US: window %s failed after retries: %s", a, e.message)
                if consecutive >= MAX_FAILED_WINDOWS:
                    raise RuntimeError(f"Alpaca news failed {consecutive} weeks in a row (last {a}: {e.message}); {out['rows']} rows kept so far. Run it again later: rows already stored are not duplicated.") from e
                a = b
                continue
            consecutive = 0
            out["articles"] += len(items)
            out["rows"] += store(conn, "US", items, keep)
            conn.commit()
            out["windows"] += 1
            log.info(
                "news backfill US: %s..%s %d articles, %d rows so far",
                a,
                b,
                len(items),
                out["rows"],
            )
            a = b
        run.rows = out["rows"]
        run.message = f"{out['windows']} weeks, {out['articles']} articles, {out['rows']} rows kept" + (
            f"; {len(out['failed_windows'])} week(s) failed and were skipped: {'; '.join(out['failed_windows'][:3])}" if out["failed_windows"] else "")
    return out


MAX_FAILED_WINDOWS = 3  # weeks in a row that fail even after retries: stop with the reason
RETRY_WAITS = (5, 20, 60)  # seconds before the 2nd, 3rd and 4th try of a request that failed (network, 5xx); a rate limit always waits 60


def _alpaca_retry(params: dict, tries: int = 4) -> dict:
    """One Alpaca news page, retried on rate limits and on temporary errors. Keys missing or refused are raised at once (nothing to retry)."""
    for k in range(tries):
        try:
            return live._alpaca("https://data.alpaca.markets/v1beta1/news", params)
        except live.LiveError as e:
            if e.status in (401, 403, 503) or k == tries - 1:
                raise
            wait = 60 if "rate limit" in str(e).lower() else RETRY_WAITS[min(k, len(RETRY_WAITS) - 1)]
            log.warning("Alpaca news: %s; waiting %s s before try %d", e.message, wait, k + 2)
            time.sleep(wait)
    return {}
