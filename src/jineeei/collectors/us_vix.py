"""US VIX daily closes for the market-regime features (ML plan P3).

Alpha Vantage serves index data only on premium plans, so this reads the free CSV files instead:
Cboe's own VIX history (OHLC, from 1990) and, if that fails, FRED's VIXCLS series (close only).
Rows go into index_daily as market 'US', index_name 'VIX'. The first run loads the whole history;
later runs rewrite the last month, so a missed night heals itself.

Not run against the live sites from the build workspace: the parser accepts both files' known
layouts (DATE / observation_date columns, MM/DD/YYYY or YYYY-MM-DD dates, '.' for a missing day).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging

import psycopg
import requests

from .. import netpolicy, runlog
from ..db import upsert

log = logging.getLogger(__name__)

SOURCES = [
    ("cboe", "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"),
    ("fred", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"),
]
FULL_ROWS = 2000  # fewer stored rows than this: load the whole file again
UA = {"User-Agent": "Mozilla/5.0 (jineeei research; daily VIX close)"}


def _date(s: str) -> dt.date | None:
    s = s.strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def _num(s: str | None) -> float | None:
    try:
        v = float((s or "").strip())
    except ValueError:
        return None
    return v if v > 0 else None


def parse(text: str) -> list[dict]:
    """Rows {trade_date, open, high, low, close} from a Cboe or FRED VIX CSV."""
    rd = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    if not rd.fieldnames:
        return []
    cols = {c.strip().lower(): c for c in rd.fieldnames}
    dcol = cols.get("date") or cols.get("observation_date")
    ccol = cols.get("close") or cols.get("vixcls")
    if not dcol or not ccol:
        raise ValueError(f"unexpected VIX file columns: {rd.fieldnames}")
    out = []
    for r in rd:
        d, c = _date(r.get(dcol) or ""), _num(r.get(ccol))
        if d is None or c is None:
            continue
        out.append({"trade_date": d, "close": c,
                    **{k: _num(r.get(cols[k])) if k in cols else None for k in ("open", "high", "low")}})  # fmt: skip
    return out


def fetch() -> tuple[str, list[dict]]:
    """The first source with a full history; else the longest one that answered."""
    errors, best = [], None
    for name, url in SOURCES:
        try:
            r = netpolicy.get(None, url, headers=UA, timeout=60)
            r.raise_for_status()
            rows = parse(r.text)
            if len(rows) >= FULL_ROWS:
                return name, rows
            errors.append(f"{name}: only {len(rows)} rows")
            if rows and (best is None or len(rows) > len(best[1])):
                best = (name, rows)
        except (requests.RequestException, ValueError) as e:  # try the next source
            errors.append(f"{name}: {type(e).__name__}: {e}"[:200])
    if best:
        log.warning("VIX: no source with full history (%s); using %s", "; ".join(errors), best[0])
        return best
    raise RuntimeError("no VIX source answered: " + "; ".join(errors))


def store(conn: psycopg.Connection, rows: list[dict], source: str) -> int:
    return upsert(conn, "index_daily",
                  ["trade_date", "market", "index_name", "open", "high", "low", "close", "source"],
                  ["market", "index_name", "trade_date"],
                  [(r["trade_date"], "US", "VIX", r["open"], r["high"], r["low"], r["close"],
                    f"vix_{source}") for r in rows])  # fmt: skip


def collect(conn: psycopg.Connection) -> dict:
    with runlog.track(conn, "us_vix") as run:
        source, rows = fetch()
        n, first, last = conn.execute(
            "SELECT count(*), min(trade_date), max(trade_date) FROM index_daily "
            "WHERE market = 'US' AND index_name = 'VIX'").fetchone()  # fmt: skip
        full = min(r["trade_date"] for r in rows)
        # rewrite only the last month once the stored history reaches back as far as the file does
        if last is not None and n >= FULL_ROWS and first <= max(full, dt.date(2010, 1, 4)):
            rows = [r for r in rows if r["trade_date"] >= last - dt.timedelta(days=30)]
        run.range_from = min((r["trade_date"] for r in rows), default=None)
        run.rows = store(conn, rows, source)
        run.target_date = max((r["trade_date"] for r in rows), default=last)
        return {"source": source, "rows": run.rows, "first": run.range_from,
                "last": run.target_date}  # fmt: skip
