"""Small parsing helpers shared by collectors."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal, InvalidOperation


def num(value: str | None) -> Decimal | None:
    if value is None:
        return None
    v = value.strip().replace(",", "")
    if v in ("", "-", "NA", "N/A", "null"):
        return None
    try:
        return Decimal(v)
    except InvalidOperation:
        return None


def integer(value: str | None) -> int | None:
    d = num(value)
    return int(d) if d is not None else None


def nse_date(value: str) -> dt.date:
    """Parses NSE's date styles: 16-Oct-2026, 16-10-2026, 16-OCT-2026, 16/10/2026,
    2026-10-16, 16-Oct-26, 16 Oct 2026, 16-October-2026."""
    v = value.strip()
    for fmt in (
        "%d-%b-%Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%d-%b-%y",
        "%d %b %Y",
        "%d-%B-%Y",
    ):
        try:
            return dt.datetime.strptime(v, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised NSE date: {value!r}")
