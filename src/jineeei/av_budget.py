"""One daily ledger for the Alpha Vantage free key (25 calls a day, shared by everything that uses it).

Before this, the collectors (US listing: 2 calls, US earnings calendar: 1 call) ran 4-5 times a day and used the whole day's calls, so the
Stock page's "Analyst consensus" (1 call per stock, cached 7 days) always found the limit used up. Now the 25 calls are split:
  analysts  ANALYST_RESERVE calls a day, only for the Stock page's analyst consensus;
  jobs      the rest, for the collectors.
Each side spends only its own part, so a busy collector can never starve the analyst card and the other way round. The ledger is a small
JSON file (one entry per day) next to the web cache; a day is the calendar day of the server. It counts calls this system makes; Alpha
Vantage still has the last word, and its own "limit used up" answer is handled where the call is made."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

DAILY = 25
ANALYST_RESERVE = 15  # of the 25: analysts only; the collectors get DAILY - ANALYST_RESERVE
SHARE = {"analysts": ANALYST_RESERVE, "jobs": DAILY - ANALYST_RESERVE}
PATH = Path.home() / "cache" / "av_budget.json"


class BudgetSpent(RuntimeError):
    """This kind of caller has used its part of today's Alpha Vantage calls."""


def _today() -> str:
    return dt.date.today().isoformat()


def _load(path: Path | None = None) -> dict:
    try:
        d = json.loads((path or PATH).read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def used(kind: str, *, path: Path | None = None) -> int:
    return int(_load(path).get(_today(), {}).get(kind, 0))


def left(kind: str, *, path: Path | None = None) -> int:
    """Calls of this kind ("analysts" | "jobs") still allowed today."""
    return max(0, SHARE[kind] - used(kind, path=path))


def spend(kind: str, n: int = 1, *, path: Path | None = None) -> int:
    """Books n calls of this kind for today; raises BudgetSpent (nothing booked) when that would pass its part. Returns what is left."""
    p = path or PATH
    if left(kind, path=p) < n:
        raise BudgetSpent(f"Alpha Vantage: today's {kind} calls ({SHARE[kind]} of {DAILY}) are used up")
    d = _load(p)
    day = d.get(_today(), {})
    day[kind] = int(day.get(kind, 0)) + n
    d = {_today(): day}  # older days are dropped
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, p)
    except OSError:
        pass  # a ledger that cannot be written must not stop the call
    return left(kind, path=p)
