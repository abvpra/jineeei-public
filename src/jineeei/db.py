"""Database access: connections, migrations, instrument lookup and bulk upserts."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence

import psycopg

from .config import MIGRATIONS_DIR, get_settings

log = logging.getLogger(__name__)


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or get_settings().database_url, autocommit=False)


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply db/migrations/*.sql in order, once each. Returns names applied."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
    )
    done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations")}
    applied = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name in done:
            continue
        log.info("applying migration %s", path.name)
        conn.execute(path.read_text())
        conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
        applied.append(path.name)
    conn.commit()
    return applied


class InstrumentCache:
    """Maps (market, symbol, series) -> instruments.id, creating rows on first sight."""

    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self._ids: dict[tuple[str, str, str], int] = {}
        for iid, market, symbol, series in conn.execute(
            "SELECT id, market, symbol, series FROM instruments"
        ):
            self._ids[(market, symbol, series)] = iid

    OPTIONAL = (
        "isin",
        "name",
        "industry",
        "asset_type",
        "exchange",
        "vendor_symbol",
        "listed_on",
        "delisted_on",
        "active",
    )

    def get(self, market: str, symbol: str, series: str = "", *, currency: str, **attrs) -> int:
        """Returns the instrument id. Extra attributes (see OPTIONAL) are written when given;
        None values never overwrite existing data."""
        key = (market, symbol, series)
        attrs = {k: v for k, v in attrs.items() if v is not None}
        unknown = set(attrs) - set(self.OPTIONAL)
        if unknown:
            raise TypeError(f"unknown instrument attributes: {unknown}")
        if key in self._ids and not attrs:
            return self._ids[key]
        cols = ["market", "symbol", "series", "currency", *attrs]
        vals = [market, symbol, series, currency, *attrs.values()]
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in attrs) or "currency = EXCLUDED.currency"
        row = self.conn.execute(
            f"INSERT INTO instruments ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
            f"ON CONFLICT (market, symbol, series) DO UPDATE SET {updates} RETURNING id",
            vals,
        ).fetchone()
        self._ids[key] = row[0]
        return row[0]


def upsert(
    conn: psycopg.Connection,
    table: str,
    columns: Sequence[str],
    key: Sequence[str],
    rows: Iterable[Sequence],
) -> int:
    """INSERT ... ON CONFLICT (key) DO UPDATE for every non-key column."""
    rows = list(rows)
    if not rows:
        return 0
    cols = ", ".join(columns)
    placeholders = ", ".join(["%s"] * len(columns))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c not in key)
    sql = (
        f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) "
        f"ON CONFLICT ({', '.join(key)}) DO " + (f"UPDATE SET {updates}" if updates else "NOTHING")
    )
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    return len(rows)
