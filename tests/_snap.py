"""Fast test databases.

* A migrated TEMPLATE database per xdist worker (`jineeei_tpl_<hash>_<worker>`); every test's database is `CREATE DATABASE ... TEMPLATE`
  of it (tens of milliseconds, instead of running every migration). The hash covers db/migrations/*.sql, src/jineeei/db.py and
  tests/synthetic.py and this file, so a changed migration or generator builds a new template; stale ones are dropped at session start.
* SNAPSHOTS of the synthetic market: `synthetic.populate()` / `populate_fundamentals()` build their data once (in a scratch database
  cloned from the template), keep it as binary COPY data in a file shared by every worker and every run (same hash), and load it
  into a test's database in a fraction of the time. Tests still call populate()/populate_fundamentals() with their own arguments.

Nothing is shared between tests except these read-only files and the template; each test has its own database."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import pickle
import shutil
import tempfile
import time
import uuid
import zlib
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
STAMP = None
ADMIN_URL: str | None = None
TEMPLATE: str | None = None
WORKER = os.environ.get("PYTEST_XDIST_WORKER", "main")


def code_hash() -> str:
    h = hashlib.sha1()
    for p in [
        *sorted((ROOT / "db" / "migrations").glob("*.sql")),
        ROOT / "src" / "jineeei" / "db.py",
        Path(__file__).with_name("synthetic.py"),
        Path(__file__),
    ]:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _admin():
    return psycopg.connect(ADMIN_URL, autocommit=True)


def _url(name: str) -> str:
    return ADMIN_URL.rsplit("/", 1)[0] + f"/{name}"


def _exists(admin, name: str) -> bool:
    return (
        admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        is not None
    )


def configure(admin_url: str) -> str:
    """Session start: make sure this worker's migrated template exists (building it once per code hash) and drop stale ones."""
    global ADMIN_URL, TEMPLATE, STAMP
    from jineeei.db import migrate

    ADMIN_URL, STAMP = admin_url, code_hash()
    TEMPLATE = f"jineeei_tpl_{STAMP}_{WORKER}"
    with _admin() as admin:
        admin.execute("SELECT pg_advisory_lock(7770001)")
        try:
            if not _exists(admin, TEMPLATE):
                tmp = f"jineeei_tplbuild_{uuid.uuid4().hex[:8]}"
                admin.execute(f"CREATE DATABASE {tmp}")
                with psycopg.connect(_url(tmp)) as c:
                    migrate(c)
                admin.execute(f"ALTER DATABASE {tmp} RENAME TO {TEMPLATE}")
                admin.execute(f"COMMENT ON DATABASE {TEMPLATE} IS 'built {int(time.time())}'")
            # stale templates (another hash) older than two hours, and leftovers of crashed builds
            for (name, comment) in admin.execute(
                "SELECT d.datname, coalesce(shobj_description(d.oid, 'pg_database'), '') FROM pg_database d "
                "WHERE d.datname LIKE 'jineeei_tpl_%%' AND d.datname NOT LIKE %s", (f"jineeei_tpl_{STAMP}_%",)).fetchall():  # fmt: skip
                built = int(comment.split()[-1]) if comment.startswith("built ") else 0
                if time.time() - built > 7200:
                    with contextlib.suppress(Exception):
                        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
        finally:
            admin.execute("SELECT pg_advisory_unlock(7770001)")
    d = snap_dir().parent
    for old in d.glob("jineeei_test_snap_*"):
        if old.name != snap_dir().name and time.time() - old.stat().st_mtime > 7200:
            shutil.rmtree(old, ignore_errors=True)
    return TEMPLATE


def new_database() -> tuple[str, str]:
    """(name, url) of a fresh database cloned from the migrated template."""
    name = f"jineeei_test_{uuid.uuid4().hex[:8]}"
    with _admin() as admin:
        admin.execute(f"CREATE DATABASE {name} TEMPLATE {TEMPLATE}")
    return name, _url(name)


def drop_database(name: str) -> None:
    with _admin() as admin:
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


# ----------------------------------------------------------------------------- snapshots of the synthetic market
def snap_dir() -> Path:
    d = Path(tempfile.gettempdir()) / f"jineeei_test_snap_{STAMP or code_hash()}"
    d.mkdir(exist_ok=True)
    return d


def _tables(conn) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename <> 'schema_migrations' ORDER BY 1")]  # fmt: skip


def dump(conn) -> dict:
    conn.commit()
    tables = {}
    for t in _tables(conn):
        if not conn.execute(f"SELECT EXISTS (SELECT 1 FROM {t})").fetchone()[0]:
            continue
        with conn.cursor() as cur, cur.copy(f"COPY {t} TO STDOUT (FORMAT binary)") as cp:
            tables[t] = zlib.compress(b"".join(bytes(x) for x in cp), 1)
    seqs = dict(
        conn.execute(
            "SELECT sequencename, last_value FROM pg_sequences WHERE schemaname = 'public' AND last_value IS NOT NULL"
        ).fetchall()
    )
    return {"tables": tables, "seqs": seqs}


def restore(conn, data: dict) -> None:
    conn.commit()
    with conn.transaction():
        conn.execute(
            "SET LOCAL session_replication_role = replica"
        )  # load in any order: no foreign-key checks
        conn.execute("TRUNCATE " + ", ".join(data["tables"]) + " RESTART IDENTITY")
        for t, blob in data["tables"].items():
            with conn.cursor() as cur, cur.copy(f"COPY {t} FROM STDIN (FORMAT binary)") as cp:
                cp.write(zlib.decompress(blob))
        for s, v in data["seqs"].items():
            conn.execute("SELECT setval(%s, %s, true)", (f"public.{s}", v))


_MEM: dict[str, tuple[dict, object]] = {}


def cached(conn, step: tuple, build):
    """Runs `build(conn)` (a populate step) for real on a scratch copy once per code hash, and loads its data into `conn`; later
    calls (any worker, any run) just load it. `step` is (name, args) and chains on what was loaded into this connection before.
    Returns what build returned. Falls back to running `build` on `conn` itself when snapshots are not set up."""
    chain = getattr(conn, "_snap_chain", None)
    if ADMIN_URL is None or chain is None:
        return build(conn)
    key = hashlib.sha1(repr((chain, step)).encode()).hexdigest()[:16]
    if key not in _MEM:
        path = snap_dir() / f"{key}.pkl"
        with open(snap_dir() / f"{key}.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not path.exists():
                payload = _build(chain, step, build)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(pickle.dumps(payload))
                os.replace(tmp, path)
        _MEM[key] = pickle.loads(path.read_bytes())
    data, result = _MEM[key]
    restore(conn, data)
    conn._snap_chain = (*chain, step)
    return pickle.loads(pickle.dumps(result))


def _build(chain: tuple, step: tuple, build):
    """On a scratch database: replay the chain, run the step, dump everything."""
    from jineeei.db import migrate  # noqa: F401  (the template is migrated)

    name, url = new_database()
    try:
        with psycopg.connect(url) as sc:
            sc._snap_chain = None  # the real thing, no caching inside
            for name_, args in chain:
                _REAL[name_](sc, **dict(args))
            result = build(sc)
            return dump(sc), result
    finally:
        drop_database(name)


_REAL: dict = {}  # step name -> the real function (set by synthetic.py)
