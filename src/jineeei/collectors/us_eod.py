"""US end-of-day collector via Alpaca Market Data (free plan).

Collects the whole US common-stock market (NYSE, Nasdaq, NYSE American, Cboe BZX —
from the instrument master in us_reference) plus pinned symbols in
config/universe_us.csv (benchmarks, sector ETFs, Indian ADRs).

Why Alpaca: free plan, daily bars back to 2016, many symbols per call, ~200 calls/min.
SIP (consolidated tape) data is allowed on the free plan once it is >15 minutes old,
which end-of-day always is. Alpha Vantage's free tier (25 calls/day, adjusted series
premium) is used only for the instrument master. Each day stores raw OHLCV plus a
split- and dividend-adjusted close.
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
import time
from collections import defaultdict
from zoneinfo import ZoneInfo

import psycopg
import requests

from .. import netpolicy, runlog
from ..config import CONFIG_DIR, get_settings
from ..db import InstrumentCache, upsert
from .nse_reference import sync_universe

log = logging.getLogger(__name__)

BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
NY = ZoneInfo("America/New_York")
BATCH = 200  # symbols per request
MIN_INTERVAL = 0.35  # seconds between requests (~170/min, under the 200/min limit)
PINNED_UNIVERSES = ("US_ADR", "US_BENCH")
# A day counts as complete when it has at least this share of the expected bars. Some listed
# stocks don't trade every day, so 100% is never reached; a broken run lands far below this.
MIN_COVERAGE = 0.7


def load_universe_file() -> list[dict]:
    with open(CONFIG_DIR / "universe_us.csv", newline="") as f:
        return [{k: v.strip() for k, v in r.items()} for r in csv.DictReader(f)]


def sync_us_universe(conn: psycopg.Connection) -> None:
    """Pinned symbols from config/universe_us.csv (collected whatever their liquidity)."""
    by_universe: dict[str, list[dict]] = defaultdict(list)
    for r in load_universe_file():
        by_universe[r["universe"]].append(
            {"symbol": r["symbol"], "name": r["name"], "asset_type": r.get("asset_type") or None}
        )
    for universe, members in by_universe.items():
        added, removed = sync_universe(conn, universe, "US", "USD", members)
        log.info("%s: +%d -%d", universe, added, removed)
    # Universes dropped from the file are closed out too (e.g. the old hand-picked US_TOP50).
    conn.execute(
        "UPDATE universe_members u SET removed_on = CURRENT_DATE FROM instruments i "
        "WHERE i.id = u.instrument_id AND i.market = 'US' AND u.removed_on IS NULL "
        "AND NOT (u.universe = ANY(%s))",
        (list(by_universe),),
    )
    conn.commit()


def symbols_to_collect(
    conn: psycopg.Connection, start: dt.date, include_delisted: bool = False
) -> list[str]:
    """Active common stocks + pinned symbols (+ stocks delisted after `start`, for backfills)."""
    rows = conn.execute(
        """
        SELECT symbol FROM instruments
        WHERE market = 'US' AND series = '' AND (
              (asset_type = 'Stock' AND active)
           OR (%s AND asset_type = 'Stock' AND NOT active AND delisted_on >= %s)
           OR id IN (SELECT instrument_id FROM universe_members
                     WHERE universe = ANY(%s) AND removed_on IS NULL))
        """,
        (include_delisted, start, list(PINNED_UNIVERSES)),
    ).fetchall()
    return sorted(r[0] for r in rows)


def bar_date(ts: str) -> dt.date:
    """Alpaca daily bars are stamped at midnight New York time, expressed in UTC."""
    return dt.datetime.fromisoformat(ts).astimezone(NY).date()


def alpaca_end(end: dt.date, now: dt.datetime | None = None) -> str:
    """`end` param for Alpaca: an explicit UTC timestamp, never a bare date.

    The free plan rejects SIP queries that reach into the last 15 minutes, and Alpaca reads a
    bare date as the end of that day, which is often still in the future (e.g. at 07:30 IST the
    New York date is still yesterday's). So: the last second of `end` in New York time, capped
    at 16 minutes ago.
    """
    now = now or dt.datetime.now(dt.UTC)
    day_end = dt.datetime.combine(end + dt.timedelta(days=1), dt.time(), NY) - dt.timedelta(
        seconds=1
    )
    ts = min(day_end.astimezone(dt.UTC), now - dt.timedelta(minutes=16))
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


class AlpacaClient:
    def __init__(
        self, key_id: str | None = None, secret: str | None = None, feed: str | None = None
    ):
        s = get_settings()
        self.key_id = key_id or s.alpaca_key_id
        self.secret = secret or s.alpaca_secret_key
        self.feed = feed or s.alpaca_feed
        if not (self.key_id and self.secret):
            raise RuntimeError("ALPACA_KEY_ID / ALPACA_SECRET_KEY not set in .env")
        self.session = requests.Session()
        self.session.headers.update(
            {"APCA-API-KEY-ID": self.key_id, "APCA-API-SECRET-KEY": self.secret}
        )
        self._last = 0.0

    def daily_bars(
        self, symbols: list[str], start: dt.date, end: dt.date, adjustment: str
    ) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = defaultdict(list)
        end_param = alpaca_end(end)
        params = {
            "symbols": ",".join(symbols),
            "timeframe": "1Day",
            "start": start.isoformat(),
            "end": end_param,
            "adjustment": adjustment,
            "feed": self.feed,
            "limit": 10000,
        }
        while True:
            r = self._get(params)
            for sym, bars in (r.get("bars") or {}).items():
                out[sym].extend(bars)
            token = r.get("next_page_token")
            if not token:
                return out
            params["page_token"] = token

    def _get(self, params: dict) -> dict:
        for attempt in range(1, 6):
            wait = MIN_INTERVAL - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = netpolicy.get(self.session, BARS_URL, params=params, timeout=60)  # DNS / connection errors wait and retry (netpolicy)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"Alpaca {r.status_code}: {r.text[:300]}")
        raise RuntimeError("Alpaca: retries exhausted")


def merge_bars(raw: dict[str, list[dict]], adjusted: dict[str, list[dict]]) -> list[dict]:
    adj_close = {(s, bar_date(b["t"])): b["c"] for s, bars in adjusted.items() for b in bars}
    rows = []
    for sym, bars in raw.items():
        for b in bars:
            d = bar_date(b["t"])
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "open": b["o"],
                    "high": b["h"],
                    "low": b["l"],
                    "close": b["c"],
                    "volume": int(b["v"]),
                    "trades": b.get("n"),
                    "vwap": b.get("vw"),
                    "adj_close": adj_close.get((sym, d)),
                }
            )
    return rows


def store(conn: psycopg.Connection, rows: list[dict], source: str) -> int:
    cache = InstrumentCache(conn)
    return upsert(
        conn,
        "ohlcv_daily",
        [
            "trade_date",
            "instrument_id",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "vwap",
            "volume",
            "turnover",
            "trades",
            "source",
        ],
        ["instrument_id", "trade_date"],
        [
            (
                r["trade_date"],
                cache.get("US", r["symbol"], "", currency="USD"),
                r["open"],
                r["high"],
                r["low"],
                r["close"],
                r["adj_close"],
                r["vwap"],
                r["volume"],
                round(r["vwap"] * r["volume"], 2) if r["vwap"] else None,
                r["trades"],
                source,
            )
            for r in rows
        ],
    )


def collect_range(
    conn: psycopg.Connection,
    start: dt.date,
    end: dt.date,
    client: AlpacaClient | None = None,
    include_delisted: bool = False,
) -> int:
    """Fetches [start, end] for every US symbol we collect, committing batch by batch."""
    client = client or AlpacaClient()
    symbols = symbols_to_collect(conn, start, include_delisted)
    if not symbols:
        raise RuntimeError("no US instruments: run `jineeei reference` first")
    total = 0
    with runlog.track(conn, "us_eod", end) as run:
        run.range_from = start
        for i in range(0, len(symbols), BATCH):
            batch = symbols[i : i + BATCH]
            raw = client.daily_bars(batch, start, end, "raw")
            adj = client.daily_bars(batch, start, end, "all")
            total += store(conn, merge_bars(raw, adj), f"alpaca_{client.feed}")
            conn.commit()
            log.info(
                "US %s..%s: %d/%d symbols, %d rows",
                start,
                end,
                min(i + BATCH, len(symbols)),
                len(symbols),
                total,
            )
        run.rows = total
        run.message = f"{start}..{end} symbols={len(symbols)}"
    return total


def expected_rows_per_day(conn: psycopg.Connection) -> int:
    """How many US bars a complete day should have: active common stocks + pinned symbols."""
    return len(symbols_to_collect(conn, dt.date.today()))


def daily_counts(conn: psycopg.Connection, start: dt.date, end: dt.date) -> dict[dt.date, int]:
    return dict(
        conn.execute(
            "SELECT o.trade_date, count(*) FROM ohlcv_daily o JOIN instruments i "
            "ON i.id = o.instrument_id WHERE i.market = 'US' AND o.trade_date BETWEEN %s AND %s "
            "GROUP BY 1",
            (start, end),
        ).fetchall()
    )


def complete_dates(
    conn: psycopg.Connection, start: dt.date, end: dt.date, min_coverage: float = MIN_COVERAGE
) -> set[dt.date]:
    """Days that a successful us_eod run covered AND that hold at least `min_coverage` of the
    expected bars. "Some rows exist" is not enough: a run that failed half-way, or the old
    56-symbol list, would otherwise count as done and never be re-fetched."""
    runs = conn.execute(
        "SELECT range_from, target_date FROM ingest_runs WHERE collector = 'us_eod' "
        "AND status = 'ok' AND range_from IS NOT NULL AND range_from <= %s AND target_date >= %s",
        (end, start),
    ).fetchall()
    covered = {
        d
        for lo, hi in runs
        for d in (lo + dt.timedelta(n) for n in range((hi - lo).days + 1))
        if start <= d <= end
    }
    need = min_coverage * expected_rows_per_day(conn)
    counts = daily_counts(conn, start, end)
    return {d for d in covered if counts.get(d, 0) >= need}
