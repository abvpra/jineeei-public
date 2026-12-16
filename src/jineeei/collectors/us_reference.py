"""US instrument master from Alpha Vantage LISTING_STATUS (free, 2 calls per refresh).

Gives every listed US stock and ETF with exchange, IPO date and — with state=delisted —
delisting dates, which lets backtests include companies that later disappeared.

Filtering to *common stock*: Alpha Vantage labels units, warrants, preferreds and some
ETFs as "Stock", so the symbol shape and name are checked too. Anything filtered out is
simply not collected; the liquidity universe (US_LIQ) does the final selection.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import re

import psycopg

from .. import av_budget, netpolicy, runlog
from ..config import get_settings
from ..db import InstrumentCache

log = logging.getLogger(__name__)

URL = "https://www.alphavantage.co/query"
MIN_ACTIVE_ROWS = 3000  # sanity check: the real active listing has ~14k rows
MAJOR_EXCHANGES = {"NYSE", "NASDAQ", "AMEX", "NYSE MKT", "NYSE ARCA", "BATS"}
# Plain tickers, optionally a share class: BRK-B. Excludes BAC-P-L (preferred), AAC-U (units)...
SYMBOL_RE = re.compile(r"^[A-Z]{1,5}(-[A-Z])?$")
NON_COMMON_SUFFIX = {"U", "W", "R"}
TEST_SYMBOL_RE = re.compile(r"^Z[A-Z]ZZ[A-Z]$|^ZXYZ|^ZVV$|^[A-Z]?TEST$")  # units, warrants, rights
NON_COMMON_NAME = re.compile(
    r"\b(ETFS?|ETNS?|ETPS?|FUND|NOTES?|WARRANTS?|UNITS?|RIGHTS?|PREFERRED|PREF|DEPOSITARY SHARES?|"
    r"DAILY|2X|3X|LEVERAGED|INVERSE|BOND)\b",
    re.IGNORECASE,
)


def to_alpaca(symbol: str) -> str:
    """Alpha Vantage writes share classes as BRK-B; Alpaca (and most brokers) use BRK.B."""
    return symbol.replace("-", ".")


def reclassify_non_common(conn) -> int:
    """Stored US instruments that are 'Stock' but whose name says ETF / ETN / fund / leveraged (an ETN such as GDXU slipped through because the
    listing calls it a Stock): set them to 'ETF' / 'Other' so the liquid universe and the coverage counts leave them out. Returns rows changed."""
    n = 0
    for sym, name in conn.execute("SELECT symbol, name FROM instruments WHERE market = 'US' AND asset_type = 'Stock' AND name IS NOT NULL").fetchall():
        if NON_COMMON_NAME.search(name):
            kind = "ETF" if re.search(r"\bET[FNP]S?\b", name, re.IGNORECASE) else "Other"
            conn.execute("UPDATE instruments SET asset_type = %s WHERE market = 'US' AND symbol = %s", (kind, sym))
            n += 1
    conn.commit()
    return n


def classify(row: dict) -> str:
    """'Stock' for common equity (incl. ADRs), 'ETF', or 'Other'."""
    sym, name, kind = row["symbol"], row["name"] or "", row["assetType"]
    if TEST_SYMBOL_RE.match(sym) or "TEST" in name.upper().split():
        return "Other"  # exchange test securities (ZVZZT, ZXZZT, ...) — not real stocks
    if kind == "ETF":
        return "ETF"
    if kind != "Stock" or not SYMBOL_RE.match(sym):
        return "Other"
    if "-" in sym and sym.split("-")[1] in NON_COMMON_SUFFIX:
        return "Other"
    if NON_COMMON_NAME.search(name):
        return "ETF" if re.search(r"\bET[FNP]S?\b", name, re.IGNORECASE) else "Other"
    return "Stock"


def _date(v: str | None) -> dt.date | None:
    if not v or v.strip().lower() in ("null", "none", ""):
        return None
    return dt.date.fromisoformat(v.strip())


def parse_listing(text: str) -> list[dict]:
    out = []
    for r in csv.DictReader(io.StringIO(text.replace("\r", ""))):
        if not r.get("symbol") or r.get("exchange") not in MAJOR_EXCHANGES:
            continue
        out.append(
            {
                "vendor_symbol": r["symbol"],
                "symbol": to_alpaca(r["symbol"]),
                "name": (r.get("name") or "").strip() or None,
                "exchange": r["exchange"],
                "asset_type": classify(r),
                "listed_on": _date(r.get("ipoDate")),
                "delisted_on": _date(r.get("delistingDate")),
                "active": (r.get("status") or "").lower() == "active",
            }
        )
    return out


def store_listing(
    conn: psycopg.Connection, rows: list[dict], *, only_types: tuple[str, ...] = ("Stock",)
) -> int:
    """Upserts common stocks (and anything already known, e.g. pinned ETFs)."""
    cache = InstrumentCache(conn)
    n = 0
    for r in rows:
        if r["asset_type"] not in only_types and ("US", r["symbol"], "") not in cache._ids:
            continue
        cache.get(
            "US",
            r["symbol"],
            "",
            currency="USD",
            name=r["name"],
            exchange=r["exchange"],
            asset_type=r["asset_type"],
            vendor_symbol=r["vendor_symbol"],
            listed_on=r["listed_on"],
            delisted_on=r["delisted_on"],
            active=r["active"],
        )
        n += 1
    return n


def fetch(state: str) -> str:
    key = get_settings().alphavantage_api_key
    if not key:
        raise RuntimeError("ALPHAVANTAGE_API_KEY not set in .env")
    av_budget.spend("jobs")  # the collectors' own part of the daily 25 calls (the rest is kept for the Stock page's analyst consensus)
    r = netpolicy.get(
        None, URL, params={"function": "LISTING_STATUS", "state": state, "apikey": key}, timeout=60
    )
    r.raise_for_status()
    if not r.text.startswith("symbol,"):
        raise RuntimeError(f"unexpected LISTING_STATUS response: {r.text[:200]}")
    return r.text


def collect(conn: psycopg.Connection) -> None:
    if av_budget.left("jobs") < 2:  # the listing needs two calls (active, delisted); skip the run instead of failing half way
        log.warning("us_listing skipped: today's Alpha Vantage calls for the collectors are used up (it ran already today)")
        return
    with runlog.track(conn, "us_listing", dt.date.today()) as run:
        active = parse_listing(fetch("active"))
        if len(active) < MIN_ACTIVE_ROWS:
            raise ValueError(f"suspicious listing: only {len(active)} active rows")
        listed = {r["symbol"] for r in active}
        # Tickers get reused by new companies; a delisted ticker that is live again is skipped
        # so the two companies' histories are never merged under one instrument.
        delisted = [
            r
            for r in parse_listing(fetch("delisted"))
            if r["delisted_on"]
            and r["delisted_on"] >= dt.date(2016, 1, 1)
            and r["symbol"] not in listed
        ]
        # Anything we hold as active that's no longer listed is marked inactive.
        conn.execute(
            "UPDATE instruments SET active = FALSE WHERE market = 'US' "
            "AND asset_type = 'Stock' AND active AND NOT (symbol = ANY(%s))",
            (list(listed),),
        )
        run.rows = store_listing(conn, active) + store_listing(conn, delisted)
        stocks = sum(1 for r in active if r["asset_type"] == "Stock")
        run.message = f"active common stocks={stocks}, delisted since 2016={len(delisted)}"
