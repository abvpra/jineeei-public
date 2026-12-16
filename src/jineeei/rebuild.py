"""Rebuild a past session point in time (Data page "Fill missing" for marks, features, pool, Evaluator, Before-the-rally, observation).

Each step recomputes one session `D` using only what was known at D's close (`--as-of` on the model steps: the table is cut at D and the labels
of the youngest sessions are purged, the walk-forward history is the newest one stored on or before D, no paper list is made for a past day).
A session whose inputs are gone for good (no universe snapshot, no features that can be built, no pool run to observe) is written to
`data_lost`: the Data page shows it as "lost" (no Fill button, still counted against the percentage), not as "missing" forever.

`rebuild_day` returns one dict per item: {"status": "built" | "present" | "lost" | "failed", "detail": ...}. "failed" is a transient error
(retry later); only a structural reason makes a day lost.
"""

from __future__ import annotations

import datetime as dt
import logging

from . import universes

log = logging.getLogger(__name__)

ITEMS = ("marks", "features", "pool", "evaluator", "rally", "observe", "trades")  # run in this order for every day
HORIZONS = (10, 5)  # the nightly mover-model runs both

_PRESENT = {
    "marks": "SELECT 1 FROM marks_daily WHERE market = %s AND as_of = %s LIMIT 1",
    "features": "SELECT 1 FROM features_daily WHERE market = %s AND as_of = %s LIMIT 1",
    "pool": "SELECT 1 FROM pool_runs WHERE market = %s AND as_of = %s LIMIT 1",
    "evaluator": "SELECT 1 FROM evaluations WHERE market = %s AND as_of = %s LIMIT 1",
    "rally": "SELECT 1 FROM mover_model_runs WHERE market = %s AND as_of = %s LIMIT 1",
    "observe": "SELECT 1 FROM observation_cohorts WHERE market = %s AND entry_day = %s LIMIT 1",
    "trades": "SELECT 1 FROM advice_runs WHERE market = %s AND as_of = %s UNION ALL SELECT 1 FROM exit_advice WHERE market = %s AND advice_date = %s LIMIT 1",
}


def present(conn, market: str, item: str, day: dt.date) -> bool:
    args = (market, day, market, day) if item == "trades" else (market, day)
    return conn.execute(_PRESENT[item], args).fetchone() is not None


def has_prices(conn, market: str, day: dt.date) -> bool:
    return conn.execute("SELECT 1 FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND o.trade_date = %s LIMIT 1",
                        (market, day)).fetchone() is not None


def mark_lost(conn, market: str, item: str, day: dt.date, reason: str) -> None:
    conn.execute("INSERT INTO data_lost (market, item, day, reason) VALUES (%s,%s,%s,%s) "
                 "ON CONFLICT (market, item, day) DO UPDATE SET reason = EXCLUDED.reason, marked_at = now()", (market, item, day, reason))
    conn.commit()


def clear_lost(conn, market: str, item: str, day: dt.date) -> None:
    conn.execute("DELETE FROM data_lost WHERE market = %s AND item = %s AND day = %s", (market, item, day))
    conn.commit()


def lost_days(conn, market: str, item: str) -> set[dt.date]:
    try:
        return {r[0] for r in conn.execute("SELECT day FROM data_lost WHERE market = %s AND item = %s", (market, item)).fetchall()}
    except Exception:  # noqa: BLE001  an old database has no table: nothing is lost
        conn.rollback()
        return set()


def ensure_universe(conn, market: str, day: dt.date) -> list[str]:
    """Builds the day's snapshot for the liquid and the mover universe when it is missing (from prices known at that close). Returns what it built."""
    from .research import mover_features

    built = []
    for uname in (None, mover_features.UNIVERSE[market]):  # None = the market's own liquid universe (_LIQ)
        try:
            if day in universes.missing_dates(conn, market, day, day, uname):
                universes.build(conn, market, day, day, uname)
                built.append(uname or f"{market}_LIQ")
        except Exception as e:  # noqa: BLE001
            conn.rollback()
            log.warning("rebuild: universe %s %s: %s", uname or "LIQ", day, e)
    return built


def _marks(conn, rconn, market: str, day: dt.date) -> dict:
    from . import cli
    from .research import marks

    inp = marks.load(rconn, market, as_of=day)
    ranked = marks.score(inp)
    if ranked.empty:
        return {"status": "lost", "detail": f"no {market}_LIQ universe snapshot or no scoreable stock at {day}"}
    n = cli.marks_store(conn, market, inp["as_of"], ranked)
    return {"status": "built", "detail": f"{n} stocks"}


def _features(conn, rconn, market: str, day: dt.date) -> dict:
    from .research import features

    res = features.run(rconn, conn, market, start=day, end=day)
    if present(conn, market, "features", day):
        return {"status": "built", "detail": features.report(res)}
    return {"status": "lost", "detail": res.get("reason") or "features could not be built for that day"}


def _pool(conn, rconn, market: str, day: dt.date) -> dict:
    from .research import pool_eval

    if not present(conn, market, "features", day):
        return {"status": "lost", "detail": f"no features for {day}"}
    r = pool_eval.run(conn, market, as_of=day)
    if not r.get("ok"):
        return {"status": "lost" if "no " in str(r.get("reason")) else "failed", "detail": r.get("reason")}
    return {"status": "built", "detail": f"{r.get('pool')} in the pool, {r.get('chosen')} chosen"}


def _evaluator(conn, rconn, market: str, day: dt.date) -> dict:
    from .research import evaluator

    if not present(conn, market, "pool", day):
        return {"status": "lost", "detail": f"no pool run for {day}"}
    r = evaluator.run_pool(conn, market, as_of=day)
    if not r.get("ok"):
        return {"status": "failed", "detail": r.get("reason")}
    return {"status": "built", "detail": f"{r['stocks']} stocks"}


def _rally(conn, rconn, market: str, day: dt.date) -> dict:
    from .research import mover_features, mover_model

    ensure_universe(conn, market, day)
    has = conn.execute("SELECT 1 FROM mover_daily WHERE market = %s AND as_of = %s LIMIT 1", (market, day)).fetchone()
    if not has:
        mover_features.run(rconn, conn, market, start=day, end=day)
        has = conn.execute("SELECT 1 FROM mover_daily WHERE market = %s AND as_of = %s LIMIT 1", (market, day)).fetchone()
    if not has:
        return {"status": "lost", "detail": f"no mover rows could be built for {day}"}
    done = []
    for h in HORIZONS:
        r = mover_model.run(conn, market, h, as_of=day)
        if not r.get("ok"):
            return {"status": "failed", "detail": f"horizon {h}: {r.get('reason')}"}
        done.append(h)
    return {"status": "built", "detail": f"horizons {done}"}


def _observe(conn, rconn, market: str, day: dt.date) -> dict:
    from .research import movers, observe

    if not conn.execute("SELECT 1 FROM pool_runs WHERE market = %s AND as_of = %s UNION ALL SELECT 1 FROM recommended_pool WHERE market = %s AND added_on = %s LIMIT 1",
                        (market, day, market, day)).fetchone():
        return {"status": "lost", "detail": f"no pool run or pool entry on {day} to observe"}
    cfg = observe.effective_config(conn)
    n = observe.collect_day(conn, market, day, cfg, origin="history", sectors=movers.sectors_map(conn, market))
    return {"status": "built", "detail": f"{n} rows"}


def _trades(conn, rconn, market: str, day: dt.date) -> dict:
    """The advice itself cannot be recomputed for a past evening (it reads the open book as it was), but the run marker can be recovered from the
    run log: a session whose `trades` step finished ok did run, even when it had nothing to say. No ok step: the evening is lost."""
    from .research import trade_advice

    r = trade_advice.backfill_runs(conn, market, [day])
    if r["marked"]:
        return {"status": "built", "detail": "marker recovered from the run log"}
    return {"status": "lost", "detail": f"no ok `trades` step in the {market.lower()}-process run log for {day}"}


STEPS = {"trades": _trades, "marks": _marks, "features": _features, "pool": _pool, "evaluator": _evaluator, "rally": _rally, "observe": _observe}


def rebuild_day(conn, market: str, day: dt.date, items: tuple[str, ...] | list[str] = ITEMS, rconn=None) -> dict[str, dict]:
    """Rebuilds `items` for one session, in dependency order. A step that is already present is left alone."""
    rconn = rconn or conn
    out: dict[str, dict] = {}
    if not has_prices(conn, market, day):
        return {i: {"status": "failed", "detail": f"no {market} prices for {day}: fill the prices first"} for i in items}
    for item in [i for i in ITEMS if i in items]:
        if present(conn, market, item, day):
            out[item] = {"status": "present", "detail": ""}
            clear_lost(conn, market, item, day)
            continue
        try:
            ensure_universe(conn, market, day)
            res = STEPS[item](conn, rconn, market, day)
        except Exception as e:
            conn.rollback()
            log.exception("rebuild %s %s %s failed", market, item, day)
            out[item] = {"status": "failed", "detail": f"{type(e).__name__}: {e}"}
            continue
        if res["status"] == "built" and not present(conn, market, item, day):
            res = {"status": "failed", "detail": f"the step ran but wrote nothing for {day}"}
        if res["status"] == "lost":
            mark_lost(conn, market, item, day, res["detail"] or "cannot be rebuilt")
        elif res["status"] == "built":
            clear_lost(conn, market, item, day)
        out[item] = res
    return out


def rebuild(conn, market: str, days: list[dt.date], items: tuple[str, ...] | list[str] = ITEMS, rconn=None) -> dict:
    """Days in date order (a later day reuses what an earlier one stored). Returns {"days": {iso: {item: result}}, "failed": n, "lost": n}."""
    res: dict = {"days": {}, "failed": 0, "lost": 0, "built": 0}
    for d in sorted(set(days)):
        r = rebuild_day(conn, market, d, items, rconn)
        res["days"][d.isoformat()] = r
        for v in r.values():
            res["failed"] += v["status"] == "failed"
            res["lost"] += v["status"] == "lost"
            res["built"] += v["status"] == "built"
    if "observe" in items and res["built"]:  # the new cohorts' paths and labels
        try:
            from .research import observe

            cfg = observe.effective_config(conn)
            observe.update_paths(conn, market, cfg, dt.date.today())
            observe.relabel(conn, market, cfg, dt.date.today())
        except Exception:
            conn.rollback()
            log.exception("rebuild: observation paths failed for %s", market)
    return res


def report(market: str, res: dict) -> str:
    lines = [f"rebuild {market}: {res['built']} built, {res['lost']} lost, {res['failed']} failed"]
    for d, r in res["days"].items():
        lines.append(f"  {d}: " + ", ".join(f"{i} {v['status']}" + (f" ({v['detail']})" if v["status"] in ("lost", "failed") and v["detail"] else "") for i, v in r.items()))
    return "\n".join(lines)
