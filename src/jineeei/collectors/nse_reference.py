"""NSE reference data: Nifty 100 constituents and the trading-holiday calendar."""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging

import psycopg

from .. import runlog
from ..db import InstrumentCache, upsert
from ..http import NseClient
from ._parse import nse_date

log = logging.getLogger(__name__)

NIFTY100_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv"
HOLIDAY_URL = "https://www.nseindia.com/api/holiday-master?type=trading"
EQUITY_LIST_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"


def parse_index_constituents(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    out = []
    for r in reader:
        r = {k: (v or "").strip() for k, v in r.items() if k}
        if r.get("Symbol"):
            out.append(
                {
                    "symbol": r["Symbol"],
                    "series": r.get("Series") or "EQ",
                    "name": r.get("Company Name"),
                    "industry": r.get("Industry"),
                    "isin": r.get("ISIN Code"),
                }
            )
    return out


def sync_universe(
    conn: psycopg.Connection,
    universe: str,
    market: str,
    currency: str,
    members: list[dict],
    today: dt.date | None = None,
) -> tuple[int, int]:
    """Adds new members and closes out removed ones. Returns (added, removed)."""
    today = today or dt.date.today()
    cache = InstrumentCache(conn)
    ids = {
        cache.get(
            market,
            m["symbol"],
            m.get("series", ""),
            currency=currency,
            isin=m.get("isin") or None,
            name=m.get("name") or None,
            industry=m.get("industry") or None,
            asset_type=m.get("asset_type"),
        )
        for m in members
    }
    current = {
        r[0]
        for r in conn.execute(
            "SELECT instrument_id FROM universe_members WHERE universe = %s AND removed_on IS NULL",
            (universe,),
        )
    }
    added = ids - current
    removed = current - ids
    for iid in added:
        conn.execute(
            "INSERT INTO universe_members (universe, instrument_id, added_on) "
            "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            (universe, iid, today),
        )
    for iid in removed:
        conn.execute(
            "UPDATE universe_members SET removed_on = %s WHERE universe = %s "
            "AND instrument_id = %s AND removed_on IS NULL",
            (today, universe, iid),
        )
    return len(added), len(removed)


def collect_nifty100(conn: psycopg.Connection, client: NseClient) -> None:
    with runlog.track(conn, "nse_nifty100", dt.date.today()) as run:
        resp = client.get(NIFTY100_URL)
        if resp is None:
            raise runlog.NotPublished("nifty100 list not found")
        members = parse_index_constituents(resp.text)
        if len(members) < 90:
            raise ValueError(f"suspicious Nifty 100 list: only {len(members)} rows")
        added, removed = sync_universe(conn, "NIFTY100", "IN", "INR", members)
        run.rows = len(members)
        run.message = f"added={added} removed={removed}"


def parse_holidays(payload: dict) -> list[tuple[dt.date, str]]:
    return [
        (nse_date(h["tradingDate"]), h.get("description", "").strip())
        for h in payload.get("CM", [])
    ]


def collect_holidays(conn: psycopg.Connection, client: NseClient) -> None:
    with runlog.track(conn, "nse_holidays", dt.date.today()) as run:
        resp = client.get(HOLIDAY_URL, api=True)
        if resp is None:
            raise runlog.NotPublished("holiday master not found")
        holidays = parse_holidays(resp.json())
        run.rows = upsert(
            conn,
            "market_holidays",
            ["market", "holiday_date", "description"],
            ["market", "holiday_date"],
            [("IN", d, desc) for d, desc in holidays],
        )


def parse_equity_list(text: str) -> list[dict]:
    """NSE's list of listed equity shares (EQUITY_L.csv). ETFs and funds are not in it."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    reader.fieldnames = [f.strip().upper() for f in reader.fieldnames or []]
    out = []
    for r in reader:
        r = {k: (v or "").strip() for k, v in r.items() if k}
        if not r.get("SYMBOL"):
            continue
        listed = r.get("DATE OF LISTING")
        try:
            listed_on = nse_date(listed) if listed else None
        except ValueError:
            listed_on = None
        out.append({"symbol": r["SYMBOL"], "name": r.get("NAME OF COMPANY") or None,
                    "isin": r.get("ISIN NUMBER") or None, "listed_on": listed_on})  # fmt: skip
    return out


def classify_in_instruments(conn: psycopg.Connection, stocks: list[dict]) -> tuple[int, int]:
    """Marks listed equity shares as 'Stock' (with name/ISIN/listing date) and everything else
    that is still trading in the EQ/BE/BZ series as 'ETF' (ETFs, liquid funds, REIT/InvITs
    trade there too). Delisted stocks aren't in the list but no longer trade, so they keep
    'Stock' — the history stays survivorship-free."""
    for st in stocks:
        conn.execute(
            "UPDATE instruments SET asset_type = 'Stock', exchange = 'NSE', "
            "name = COALESCE(%s, name), isin = COALESCE(%s, isin), "
            "listed_on = COALESCE(%s, listed_on) WHERE market = 'IN' AND symbol = %s",
            (st["name"], st["isin"], st["listed_on"], st["symbol"]),
        )
    cur = conn.execute(
        """
        UPDATE instruments i SET asset_type = 'ETF'
        WHERE i.market = 'IN' AND NOT (i.symbol = ANY(%s))
          AND EXISTS (SELECT 1 FROM ohlcv_daily o WHERE o.instrument_id = i.id
                      AND o.trade_date >= (SELECT max(trade_date) - 10 FROM ohlcv_daily))
        """,
        ([st["symbol"] for st in stocks],),
    )
    return len(stocks), cur.rowcount


def collect_equity_list(conn: psycopg.Connection, client: NseClient) -> None:
    with runlog.track(conn, "nse_equity_list", dt.date.today()) as run:
        resp = client.get(EQUITY_LIST_URL)
        if resp is None:
            raise runlog.NotPublished("EQUITY_L.csv not found")
        stocks = parse_equity_list(resp.text)
        if len(stocks) < 1000:
            raise ValueError(f"suspicious equity list: only {len(stocks)} rows")
        n_stocks, n_etf = classify_in_instruments(conn, stocks)
        run.rows = n_stocks
        run.message = f"stocks={n_stocks} marked ETF/other={n_etf}"


# Index constituent lists carry an Industry column; together they cover the ~750 largest
# NSE companies, which is where the liquid universe lives. Used for P/E and results peers.
INDUSTRY_LISTS = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftymicrocap250_list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
)


def collect_industries(conn: psycopg.Connection, client: NseClient) -> int:
    """Sets instruments.industry for Indian stocks from NSE index lists. Returns rows set."""
    seen: dict[str, str] = {}
    for url in INDUSTRY_LISTS:
        try:
            resp = client.get(url)
        except Exception as e:  # noqa: BLE001 — one missing list is fine
            log.warning("industry list %s failed: %s", url, e)
            continue
        if resp is None:
            continue
        for m in parse_index_constituents(resp.text):
            if m.get("industry"):
                seen.setdefault(m["symbol"], m["industry"])
    n = 0
    for sym, ind in seen.items():
        n += conn.execute(
            "UPDATE instruments SET industry = %s WHERE market = 'IN' AND symbol = %s "
            "AND industry IS DISTINCT FROM %s",
            (ind, sym, ind),
        ).rowcount
    conn.commit()
    log.info("industries: %d symbols listed, %d updated", len(seen), n)
    return len(seen)
