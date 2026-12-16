"""NSE end-of-day collector.

Sources (public NSE archives, no login, free):
  * sec_bhavdata_full_DDMMYYYY.csv — OHLC, volume, turnover, trades AND delivery qty/% per security
  * ind_close_all_DDMMYYYY.csv     — closing values of every NSE index (benchmarks, e.g. NIFTY 100)

All main-board equity series are stored (not just Nifty 100) so that Phase 1
backtests can use point-in-time universes without survivorship bias.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging

import psycopg

from .. import runlog
from ..db import InstrumentCache, upsert
from ..http import NseClient
from ._parse import integer, nse_date, num

log = logging.getLogger(__name__)

ARCHIVES = "https://nsearchives.nseindia.com"
SEC_BHAV_URL = ARCHIVES + "/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"
INDEX_CLOSE_URL = ARCHIVES + "/content/indices/ind_close_all_{d:%d%m%Y}.csv"

KEEP_SERIES = {"EQ", "BE", "BZ"}  # main-board cash equity (BE/BZ = trade-for-trade)


def xlsx_to_csv(content: bytes) -> str:
    """NSE occasionally serves an Excel workbook under a .csv name (e.g. 2022-08-08).
    Converts its first sheet to CSV text; date cells become DD-Mon-YYYY like the CSV files."""
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    out = io.StringIO()
    w = csv.writer(out)
    for row in wb.worksheets[0].iter_rows(values_only=True):
        w.writerow(
            [
                ""
                if v is None
                else v.strftime("%d-%b-%Y")
                if isinstance(v, dt.date | dt.datetime)
                else v
                for v in row
            ]
        )
    return out.getvalue()


def response_text(resp) -> str:
    content = getattr(resp, "content", None)
    if content and content[:2] == b"PK":  # zip container = .xlsx
        return xlsx_to_csv(content)
    return resp.text


def _clean_reader(text: str) -> csv.DictReader:
    # Some archive files mix \r\n with stray \r (e.g. "\r\r\n"); normalise first,
    # otherwise csv raises "new-line character seen in unquoted field".
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    reader = csv.DictReader(io.StringIO(text, newline=""), skipinitialspace=True)
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    return reader


def _check_date(d: dt.date, expected: dt.date | None, what: str) -> dt.date:
    """The file name's date is authoritative. Some archive files write numeric dates
    month-first (04-06-2023 for 6 April); accept those only when the swap matches exactly."""
    if expected is None or d == expected:
        return d
    if d.day <= 12 and (d.month, d.day, d.year) == (expected.day, expected.month, expected.year):
        return expected
    raise ValueError(f"{what} is for {d}, expected {expected}")


def parse_sec_bhavdata(text: str, expected: dt.date | None = None) -> list[dict]:
    rows = []
    seen = 0
    reader = _clean_reader(text)
    for raw in reader:
        seen += 1
        r = {k: (v or "").strip() for k, v in raw.items() if k}
        if r.get("SERIES") not in KEEP_SERIES:
            continue
        d = _check_date(nse_date(r["DATE1"]), expected, "file")
        close = num(r.get("CLOSE_PRICE"))
        if close is None:
            continue
        turnover_lacs = num(r.get("TURNOVER_LACS"))
        rows.append(
            {
                "trade_date": d,
                "symbol": r["SYMBOL"],
                "series": r["SERIES"],
                "prev_close": num(r.get("PREV_CLOSE")),
                "open": num(r.get("OPEN_PRICE")),
                "high": num(r.get("HIGH_PRICE")),
                "low": num(r.get("LOW_PRICE")),
                "last_price": num(r.get("LAST_PRICE")),
                "close": close,
                "vwap": num(r.get("AVG_PRICE")),
                "volume": integer(r.get("TTL_TRD_QNTY")),
                "turnover": turnover_lacs * 100_000 if turnover_lacs is not None else None,
                "trades": integer(r.get("NO_OF_TRADES")),
                "deliv_qty": integer(r.get("DELIV_QTY")),
                "deliv_pct": num(r.get("DELIV_PER")),
            }
        )
    if not rows:
        # A trading day always has equity rows; an empty result means a broken or changed file.
        head = text.lstrip("\ufeff")[:160].replace("\r", "\\r").replace("\n", "\\n")
        raise ValueError(
            f"no EQ/BE/BZ rows in {seen} data row(s); columns={reader.fieldnames[:6]}; "
            f"starts with: {head!r}"
        )
    return rows


def parse_index_close(text: str, expected: dt.date | None = None) -> list[dict]:
    rows = []
    for raw in _clean_reader(text):
        r = {k: (v or "").strip() for k, v in raw.items() if k}
        name = r.get("Index Name")
        close = num(r.get("Closing Index Value"))
        if not name or close is None:
            continue
        # A few archive files leave the date blank on some rows; the file name has the date.
        d = nse_date(r["Index Date"]) if r.get("Index Date") else expected
        if d is None:
            raise ValueError(f"index row without a date: {name}")
        d = _check_date(d, expected, "index file")
        rows.append(
            {
                "trade_date": d,
                "index_name": name.upper(),
                "open": num(r.get("Open Index Value")),
                "high": num(r.get("High Index Value")),
                "low": num(r.get("Low Index Value")),
                "close": close,
                "volume": integer(r.get("Volume")),
                "turnover_cr": num(r.get("Turnover (Rs. Cr.)")),
                "pe": num(r.get("P/E")),
                "pb": num(r.get("P/B")),
                "div_yield": num(r.get("Div Yield")),
            }
        )
    return rows


def store_sec_bhavdata(conn: psycopg.Connection, rows: list[dict]) -> int:
    cache = InstrumentCache(conn)
    known = set(cache._ids)
    ohlcv, deliv = [], []
    for r in rows:
        new = ("IN", r["symbol"], r["series"]) not in known
        iid = cache.get(
            "IN",
            r["symbol"],
            r["series"],
            currency="INR",
            asset_type="Stock" if new else None,
            exchange="NSE" if new else None,
        )
        ohlcv.append(
            (
                r["trade_date"],
                iid,
                r["open"],
                r["high"],
                r["low"],
                r["close"],
                r["prev_close"],
                r["last_price"],
                r["vwap"],
                r["volume"],
                r["turnover"],
                r["trades"],
                "nse_sec_bhavdata",
            )
        )
        if r["deliv_qty"] is not None or r["deliv_pct"] is not None:
            deliv.append((r["trade_date"], iid, r["volume"], r["deliv_qty"], r["deliv_pct"]))
    n = upsert(
        conn,
        "ohlcv_daily",
        [
            "trade_date",
            "instrument_id",
            "open",
            "high",
            "low",
            "close",
            "prev_close",
            "last_price",
            "vwap",
            "volume",
            "turnover",
            "trades",
            "source",
        ],
        ["instrument_id", "trade_date"],
        ohlcv,
    )
    upsert(
        conn,
        "nse_delivery_daily",
        ["trade_date", "instrument_id", "traded_qty", "deliv_qty", "deliv_pct"],
        ["instrument_id", "trade_date"],
        deliv,
    )
    return n


def store_index_close(conn: psycopg.Connection, rows: list[dict]) -> int:
    return upsert(
        conn,
        "index_daily",
        [
            "trade_date",
            "market",
            "index_name",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "turnover_cr",
            "pe",
            "pb",
            "div_yield",
            "source",
        ],
        ["market", "index_name", "trade_date"],
        [
            (
                r["trade_date"],
                "IN",
                r["index_name"],
                r["open"],
                r["high"],
                r["low"],
                r["close"],
                r["volume"],
                r["turnover_cr"],
                r["pe"],
                r["pb"],
                r["div_yield"],
                "nse_ind_close_all",
            )
            for r in rows
        ],
    )


PARTS = ("eod", "index")  # equity prices + delivery, and index closes


def _collect(conn, client, collector, day, url, what, parse, store) -> tuple[str, str | None]:
    try:
        with runlog.track(conn, collector, day) as run:
            resp = client.get(url)
            if resp is None:
                raise runlog.NotPublished(f"{what} not available for {day}")
            run.rows = store(conn, parse(response_text(resp), day))
    except Exception as e:  # noqa: BLE001 — recorded in ingest_runs and logged by runlog
        return "error", f"{type(e).__name__}: {e}"
    return run.status, run.message


def collect_day(
    conn: psycopg.Connection, client: NseClient, day: dt.date, parts: tuple[str, ...] = PARTS
) -> dict[str, tuple[str, str | None]]:
    """Collects the requested files for one trading day. Each file is independent: a broken
    index file never marks the (already stored) prices as failed, and vice versa.
    Returns {part: (status, message)} with status ok / empty / not_published / error."""
    out: dict[str, tuple[str, str | None]] = {}
    if "eod" in parts:
        out["eod"] = _collect(
            conn, client, "nse_eod", day, SEC_BHAV_URL.format(d=day),
            "sec_bhavdata_full", parse_sec_bhavdata, store_sec_bhavdata,
        )  # fmt: skip
    if "index" in parts:
        out["index"] = _collect(
            conn, client, "nse_index", day, INDEX_CLOSE_URL.format(d=day),
            "ind_close_all", parse_index_close, store_index_close,
        )  # fmt: skip
    return out


def missed_sessions(
    conn: psycopg.Connection, start: dt.date, end: dt.date, min_share: float = 0.5
) -> list[tuple[dt.date, dt.date]]:
    """Finds gaps that hide a session we never fetched (Muhurat trading on Diwali, the Budget
    Sunday 2026-02-01, Saturday special sessions). After such a session NSE's PREV_CLOSE refers
    to it, so on the next stored day most stocks' PREV_CLOSE differs from our previous close.
    Returns (last stored day, next stored day) pairs whose in-between dates should be tried."""
    rows = conn.execute(
        """
        WITH b AS (
            SELECT o.trade_date, o.prev_close,
                   lag(o.close) OVER w AS last_close
            FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
            WHERE i.market = 'IN' AND i.series = 'EQ'
              AND o.trade_date BETWEEN %(s)s::date - 20 AND %(e)s
            WINDOW w AS (PARTITION BY o.instrument_id ORDER BY o.trade_date)
        )
        SELECT trade_date, avg((prev_close <> last_close)::int) AS mismatch, count(*) AS n
        FROM b
        WHERE last_close IS NOT NULL AND prev_close IS NOT NULL
          AND trade_date BETWEEN %(s)s AND %(e)s
        GROUP BY trade_date ORDER BY trade_date
        """,
        {"s": start, "e": end},
    ).fetchall()
    days = [
        d
        for (d,) in conn.execute(
            "SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i "
            "ON i.id = o.instrument_id WHERE i.market = 'IN' AND o.trade_date "
            "BETWEEN %(s)s::date - 20 AND %(e)s ORDER BY 1",
            {"s": start, "e": end},
        )
    ]
    previous = dict(zip(days[1:], days[:-1], strict=True))
    return [
        (previous[d], d)
        for d, share, n in rows
        if n >= 50 and share is not None and float(share) > min_share and d in previous
    ]


def fetch_special_sessions(
    conn: psycopg.Connection, client: NseClient, start: dt.date, end: dt.date
) -> list[dt.date]:
    """Tries every calendar day inside each suspicious gap; stores whatever NSE published."""
    found = []
    for before, after in missed_sessions(conn, start, end):
        d = before + dt.timedelta(days=1)
        while d < after:
            res = collect_day(conn, client, d)
            if res["eod"][0] == "ok":
                log.info("special session found and stored: %s", d)
                found.append(d)
            d += dt.timedelta(days=1)
    return found
