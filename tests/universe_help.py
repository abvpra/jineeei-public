"""Tests that need a liquidity universe of exactly their own stocks: replace the snapshot rows of (universe, as_of) and put the synthetic ones back
after the test (the database fixture is shared by the whole module)."""
from __future__ import annotations

import datetime as dt

_SAVED: list[tuple] = []  # (conn, universe, as_of, rows)


def plant(conn, universe: str, market: str, as_of: dt.date, syms: list[str]) -> None:
    rows = conn.execute("SELECT instrument_id, rank, avg_traded_value FROM universe_snapshots WHERE universe = %s AND as_of = %s", (universe, as_of)).fetchall()
    _SAVED.append((conn, universe, as_of, rows))
    conn.execute("DELETE FROM universe_snapshots WHERE universe = %s AND as_of = %s", (universe, as_of))
    for rank, s in enumerate(syms, 1):
        iid = conn.execute("SELECT id FROM instruments WHERE market = %s AND symbol = %s", (market, s)).fetchone()[0]
        conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES (%s, %s, %s, %s, %s)",
                     (universe, as_of, iid, rank, 1e9 - rank))  # fmt: skip


def restore() -> None:
    while _SAVED:
        conn, universe, as_of, rows = _SAVED.pop()
        try:
            conn.rollback()
            conn.execute("DELETE FROM universe_snapshots WHERE universe = %s AND as_of = %s", (universe, as_of))
            for iid, rank, v in rows:
                conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES (%s, %s, %s, %s, %s)",
                             (universe, as_of, iid, rank, v))  # fmt: skip
            conn.commit()
        except Exception:  # noqa: BLE001 - a closed connection has nothing to restore
            pass
