"""The approved entry plan (focus plan 2026-11-02, step 3).

The Entry timing study proposes a variant per market (config/entry.toml, `approved = false`). Only when the owner has
approved it, and only for the limit variants (E1_*: buy at signal close x (1 - d), valid N sessions, filled at the limit or at
the open if the stock gaps below it, skipped if never filled), does anything here switch on: a paper list may use it, Trades
shows the limit and its last day, the nightly message says when a limit was not filled, and the shadows use the same entry.
Otherwise every entry is E0, the next open. The limit comes from the signal close only (point in time)."""

from __future__ import annotations

import datetime as dt

import numpy as np

from . import paper, stage


def plan(market: str) -> dict | None:
    """{variant, limit_below, valid_sessions, version} when config/entry.toml is approved with a limit variant for the market."""
    return stage.load_config(market).get("entry_plan")


def expiry(conn, market: str, signal_date: dt.date, valid: int) -> dt.date:
    """The last session a limit set from `signal_date`'s close is valid: the entry session is the first of `valid`."""
    d = paper.next_session(conn, market, signal_date)
    for _ in range(max(int(valid), 1) - 1):
        d = paper.next_session(conn, market, d)
    return d


def pick_entry(conn, market: str, signal_date: dt.date, timing: dict | None, entry_plan: dict | None) -> dict | None:
    """{limit, expires} for a pick under the plan: its stage hint is "wait" and says the limit; None = buy at the open (E0)."""
    if not entry_plan or not timing:
        return None
    h = timing.get("hint") or {}
    if h.get("action") != "wait" or not h.get("limit"):
        return None
    return {"limit": float(h["limit"]), "valid_sessions": int(h["valid_sessions"]),
            "expires": expiry(conn, market, signal_date, int(h["valid_sessions"]))}  # fmt: skip


def fill(opens: np.ndarray, lows: np.ndarray, limit: float) -> tuple[int, float] | None:
    """First session whose low touches the limit: (row, price). A stock that gaps below the limit is filled at the open.
    `opens`, `lows` start at the entry session and stop at the last valid day. None = never filled."""
    for i in range(min(len(opens), len(lows))):
        if np.isfinite(lows[i]) and lows[i] <= limit:
            o = float(opens[i])
            return i, (min(o, limit) if np.isfinite(o) and o > 0 else limit)
    return None
