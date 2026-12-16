"""NSE corporate actions → price-adjustment factors for Indian stocks.

NSE's bhavcopy PREV_CLOSE is NOT adjusted on ex-dates (a 1:10 split shows as -90%), so
splits and bonuses must come from NSE's corporate-actions list. Each announcement has a
free-text subject, e.g.
    "Bonus 1:1"
    "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"
    "Consolidation Of Shares From Rs 1/- Per Share To Rs 10/- Per Share"
    "Interim Dividend - Rs 5 Per Share"
which `parse_subject` turns into (kind, factor) pairs.
"""

from __future__ import annotations

import datetime as dt
import logging
import re

import psycopg

from .. import runlog
from ..db import upsert
from ..http import NseClient
from ._parse import nse_date

log = logging.getLogger(__name__)

URL = (
    "https://www.nseindia.com/api/corporates-corporateActions?index=equities"
    "&from_date={a:%d-%m-%Y}&to_date={b:%d-%m-%Y}"
)
CHUNK_DAYS = 90

_NUM = r"(\d+(?:\.\d+)?)"
BONUS_RE = re.compile(r"bonus[^0-9]{0,20}" + _NUM + r"\s*:\s*" + _NUM, re.IGNORECASE)
FROM_TO_RE = re.compile(
    r"from\s*(?:rs|re|inr)?\.?\s*" + _NUM + r".{0,40}?\bto\s*(?:rs|re|inr)?\.?\s*" + _NUM,
    re.IGNORECASE,
)
SPLIT_WORDS = re.compile(r"split|sub-?\s?division", re.IGNORECASE)
CONSOLIDATION_WORDS = re.compile(r"consolidat", re.IGNORECASE)
DIVIDEND_WORDS = re.compile(r"dividend", re.IGNORECASE)
# Bonuses/splits of preference shares, debentures or warrants don't change the equity price.
NON_EQUITY_WORDS = re.compile(
    r"preference|pref\.? share|ncrps|debenture|warrant|\bbonds?\b", re.IGNORECASE
)
EQUITY_SERIES = {"EQ", "BE", "BZ", ""}


def parse_subject(subject: str) -> list[tuple[str, float | None]]:
    """Returns [(kind, factor)]. Kinds: bonus, split, consolidation, dividend, other."""
    s = " ".join(subject.split())
    out: list[tuple[str, float | None]] = []
    if NON_EQUITY_WORDS.search(s):
        return [("other", None)]
    for a, b in BONUS_RE.findall(s):
        a, b = float(a), float(b)
        if a > 0 and b > 0:
            out.append(("bonus", b / (a + b)))  # a new shares for every b held
    if SPLIT_WORDS.search(s) or CONSOLIDATION_WORDS.search(s):
        m = FROM_TO_RE.search(s)
        if m:
            old, new = float(m.group(1)), float(m.group(2))
            if old > 0 and new > 0 and old != new:
                out.append(("split" if new < old else "consolidation", new / old))
    if not out:
        out.append(("dividend" if DIVIDEND_WORDS.search(s) else "other", None))
    return out


def _get(rec: dict, *names: str):
    low = {k.lower(): v for k, v in rec.items()}
    for n in names:
        if low.get(n.lower()) not in (None, "", "-"):
            return low[n.lower()]
    return None


def parse_payload(payload) -> list[dict]:
    records = payload.get("data", payload) if isinstance(payload, dict) else payload
    out = []
    for rec in records or []:
        symbol = _get(rec, "symbol")
        series = str(_get(rec, "series") or "").strip().upper()
        if series not in EQUITY_SERIES:
            continue  # e.g. preference shares or bonds listed under the same symbol
        subject = _get(rec, "subject", "purpose")
        ex = _get(rec, "exDate", "ex_date", "exdate", "ex_dt")
        if not (symbol and subject and ex):
            continue
        try:
            ex_date = nse_date(str(ex))
        except ValueError:
            continue
        for kind, factor in parse_subject(str(subject)):
            out.append({"symbol": str(symbol).strip(), "ex_date": ex_date, "kind": kind,
                        "factor": factor, "subject": " ".join(str(subject).split())})  # fmt: skip
    return out


def store(conn: psycopg.Connection, rows: list[dict]) -> int:
    return upsert(
        conn,
        "corporate_actions",
        ["market", "symbol", "ex_date", "kind", "factor", "subject", "source"],
        ["market", "symbol", "ex_date", "kind", "subject"],
        [("IN", r["symbol"], r["ex_date"], r["kind"], r["factor"], r["subject"], "nse_api")
         for r in {(r["symbol"], r["ex_date"], r["kind"], r["subject"]): r for r in rows}.values()],
    )  # fmt: skip


def chunks(start: dt.date, end: dt.date, max_days: int = CHUNK_DAYS) -> list[tuple[dt.date, dt.date]]:
    """[start, end] cut into the fewest equal-sized windows of at most max_days (a 91-day span is two of 46 days, never 90 + 1)."""
    days = (end - start).days + 1
    if days <= 0:
        return []
    n = -(-days // max_days)
    size = -(-days // n)
    out, a = [], start
    while a <= end:
        b = min(end, a + dt.timedelta(days=size - 1))
        out.append((a, b))
        a = b + dt.timedelta(days=1)
    return out


def collect(conn: psycopg.Connection, client: NseClient, start: dt.date, end: dt.date, today: dt.date | None = None) -> int:
    """Fetches announcements with ex-dates in [start, end] in equal windows of at most 90 days. The run is logged for the day it ran
    (the window, which reaches into the future for announced ex-dates, is in its message)."""
    today = today or dt.date.today()
    total = 0
    for a, b in chunks(start, end):
        with runlog.track(conn, "nse_corp_actions", min(b, today)) as run:
            run.range_from = a
            resp = client.get(URL.format(a=a, b=b), api=True)
            if resp is None:
                raise runlog.NotPublished("corporate actions endpoint returned 404")
            rows = parse_payload(resp.json())
            # replace this chunk entirely, so corrected/withdrawn announcements don't linger
            conn.execute(
                "DELETE FROM corporate_actions WHERE market = 'IN' AND source = 'nse_api' "
                "AND ex_date BETWEEN %s AND %s",
                (a, b),
            )
            run.rows = store(conn, rows)
            adj = sum(1 for r in rows if r["factor"] is not None)
            run.message = f"ex-dates {a}..{b}: {len(rows)} actions, {adj} price adjustments"
        total += run.rows
    return total
