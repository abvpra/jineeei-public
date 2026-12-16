"""Minute bars of every catalyst stock's day 1 over the history Groww allows, plus a random liquid control (`jineeei news-minute-sync`).

Groww serves 1-minute candles of NSE equities from 2020 (`backfill.history_start`), up to 30 days a request (`live.bars_window_days`).
Read-only: the only endpoint used is the historical candles GET.

* targets:  every (stock, day 1) in news_catalyst_items from `history_start`, and per calendar month `control_stocks` random liquid stocks
            (drawn from the `control_top` most traded before the month, seeded by the month) on that month's catalyst days. The control
            gives the minute study its luck band: other stocks' bars on the same days.
* requests: per stock, the pending days are grouped into windows of at most `bars_window_days`; only the wanted days are stored.
* progress: bars_1m_keep, one row per stock-day (ok / partial / empty / error, tries). The prune keeps these days past the retention.
            A stock-day Groww returns nothing for is tried `max_tries` times (once a night), then left. Re-running only fetches what is missing.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict

import numpy as np

from .client import IST, GrowwClient, GrowwError, RateLimiter, load_config, redact
from .live import CLOSE, OPEN, _candles, _ist, store_candles

FULL_DAY = 300  # 1-minute bars of a near-full session (09:15-15:30 has 375)


def targets(conn, cfg: dict, today: dt.date) -> dict[tuple[str, dt.date], str]:
    """{(symbol, day): 'catalyst' | 'control'} for every catalyst day 1 from `history_start` up to yesterday."""
    bc = cfg["backfill"]
    start = dt.date.fromisoformat(str(bc.get("history_start", "2020-01-01")))
    rows = conn.execute("SELECT DISTINCT symbol, first_session FROM news_catalyst_items WHERE market = 'IN' AND first_session IS NOT NULL "
                        "AND first_session >= %s AND first_session < %s", (start, today)).fetchall()  # fmt: skip
    out: dict[tuple[str, dt.date], str] = {(s, d): "catalyst" for s, d in rows}
    months: dict[dt.date, set[dt.date]] = defaultdict(set)
    for _s, d in rows:
        months[d.replace(day=1)].add(d)
    n = int(bc.get("control_stocks", 8))
    for m0, days in sorted(months.items()):
        for sym in control_stocks(conn, m0, n, int(bc.get("control_top", 300))):
            for d in days:
                out.setdefault((sym, d), "control")
    return out


def control_stocks(conn, month: dt.date, n: int, top: int) -> list[str]:
    """`n` random stocks among the `top` most traded (average traded value over the 20 sessions before `month`), seeded by the month."""
    if n <= 0:
        return []
    rows = conn.execute(
        """WITH last AS (SELECT i.symbol, COALESCE(o.turnover, o.close * o.volume) AS tv,
                                row_number() OVER (PARTITION BY o.instrument_id ORDER BY o.trade_date DESC) AS rn
                         FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
                         WHERE i.market = 'IN' AND i.asset_type = 'Stock' AND o.trade_date < %s AND o.trade_date >= %s)
           SELECT symbol FROM last WHERE rn <= 20 GROUP BY symbol HAVING avg(tv) IS NOT NULL ORDER BY avg(tv) DESC, symbol LIMIT %s""",
        (month, month - dt.timedelta(days=45), top)).fetchall()  # fmt: skip
    pool = [r[0] for r in rows]
    if not pool:
        return []
    rng = np.random.default_rng(month.year * 100 + month.month)
    return sorted(pool[i] for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False))


def pending(conn, want: dict[tuple[str, dt.date], str], max_tries: int, today: dt.date) -> dict[str, list[dt.date]]:
    """{symbol: [days]} still to fetch: no near-full day of candles stored, and not given up on (tries left, not tried today)."""
    if not want:
        return {}
    syms = [k[0] for k in want]
    days = [k[1] for k in want]
    conn.execute(
        """INSERT INTO bars_1m_keep (market, symbol, day, reason) SELECT 'IN', s, d, r FROM unnest(%s::text[], %s::date[], %s::text[]) AS t(s, d, r)
           ON CONFLICT (market, symbol, day) DO NOTHING""", (syms, days, [want[k] for k in want]))  # fmt: skip
    conn.commit()
    rows = conn.execute(
        """SELECT k.symbol, k.day, k.status, k.tries, k.tried_at,
                  (SELECT count(*) FROM bars_1m b WHERE b.market = 'IN' AND b.symbol = k.symbol AND b.source = 'candles'
                     AND b.ts >= (k.day + time '09:15') AT TIME ZONE 'Asia/Kolkata' AND b.ts < (k.day + time '15:30') AT TIME ZONE 'Asia/Kolkata')
           FROM bars_1m_keep k JOIN unnest(%s::text[], %s::date[]) AS t(s, d) ON k.market = 'IN' AND k.symbol = t.s AND k.day = t.d""",
        (syms, days)).fetchall()  # fmt: skip
    out: dict[str, list[dt.date]] = defaultdict(list)
    done = []
    for sym, d, status, tries, tried_at, n in rows:
        if n >= FULL_DAY:
            if status != "ok":
                done.append((sym, d, n))
            continue
        if status in ("empty", "partial", "error") and (tries >= max_tries or (tried_at and tried_at.astimezone(IST).date() == today)):
            continue
        out[sym].append(d)
    if done:  # bars that arrived another way (the 15:45 groww-bars of the watchlist)
        conn.execute("""UPDATE bars_1m_keep k SET status = 'ok', bars = t.n FROM unnest(%s::text[], %s::date[], %s::int[]) AS t(s, d, n)
                        WHERE k.market = 'IN' AND k.symbol = t.s AND k.day = t.d""",
                     ([x[0] for x in done], [x[1] for x in done], [x[2] for x in done]))  # fmt: skip
        conn.commit()
    return {s: sorted(v) for s, v in out.items()}


def windows(days: list[dt.date], span: int) -> list[list[dt.date]]:
    """Consecutive groups of `days` whose first and last are less than `span` days apart (one request each)."""
    out: list[list[dt.date]] = []
    for d in sorted(days):
        if out and (d - out[-1][0]).days < span:
            out[-1].append(d)
        else:
            out.append([d])
    return out


def _mark(conn, sym: str, days: list[dt.date], counts: dict[dt.date, int], now: dt.datetime, note: str | None = None) -> None:
    for d in days:
        n = counts.get(d, 0)
        status = "error" if note else "ok" if n >= FULL_DAY else "partial" if n else "empty"
        conn.execute("UPDATE bars_1m_keep SET status = %s, bars = %s, tries = tries + 1, tried_at = %s, note = %s "
                     "WHERE market = 'IN' AND symbol = %s AND day = %s", (status, n, now, note, sym, d))  # fmt: skip


def run(conn, *, now: dt.datetime | None = None, client: GrowwClient | None = None, cfg: dict | None = None,
        max_requests: int | None = None) -> dict:  # fmt: skip
    """Fetches what is missing, newest days first (they leave nothing behind if a run is cut short), up to `max_requests` requests."""
    cfg = cfg or load_config()
    if not cfg["groww"].get("live"):
        return {"skipped": "groww.live is false"}
    now = now or dt.datetime.now(dt.UTC)
    today = now.astimezone(IST).date()
    want = targets(conn, cfg, today)
    todo = pending(conn, want, int(cfg["backfill"].get("max_tries", 3)), today)
    span = max(1, int(cfg["live"].get("bars_window_days", 30)))
    jobs = sorted(((sym, w) for sym, ds in todo.items() for w in windows(ds, span)), key=lambda x: x[1][-1], reverse=True)
    res = {"targets": len(want), "catalyst": sum(1 for r in want.values() if r == "catalyst"), "control": sum(1 for r in want.values() if r == "control"),
           "pending_days": sum(len(v) for v in todo.values()), "requests": 0, "rows": 0, "days_ok": 0, "days_empty": 0, "errors": [], "left": 0}  # fmt: skip
    if not jobs:
        return res
    if client is None:  # its own, lower pace: the 15:45 bars, the dashboard and the snapshot share Groww's per-type limits with it
        bc = cfg["backfill"]
        lim = dict(cfg.get("rate_limits", {})) | {"historical_per_min": int(bc.get("per_min", 200)), "historical_per_sec": int(bc.get("per_sec", 5))}
        client = GrowwClient(cfg, rate=RateLimiter(lim))
    for i, (sym, ds) in enumerate(jobs):
        if max_requests is not None and res["requests"] >= max_requests:
            res["left"] = len(jobs) - i
            break
        a, b = _ist(ds[0], OPEN), _ist(ds[-1], CLOSE)
        res["requests"] += 1
        try:
            p = client.get("/historical/candles", {"exchange": "NSE", "segment": "CASH", "groww_symbol": f"NSE-{sym}", "start_time": f"{a:%Y-%m-%d %H:%M:%S}",
                                                   "end_time": f"{b:%Y-%m-%d %H:%M:%S}", "candle_interval": "1minute"})  # fmt: skip
        except GrowwError as e:
            msg = redact(f"{sym} {ds[0]}..{ds[-1]}: {e}")[:200]
            res["errors"].append(msg)
            _mark(conn, sym, ds, {}, now, msg)
            conn.commit()
            if "rate limit" in str(e).lower() or "isn't set up" in str(e) or "login" in str(e).lower():
                res["left"] = len(jobs) - i - 1
                res["stopped"] = msg
                break
            continue
        rows = [c for c in _candles(p) if c[0].astimezone(IST).date() in set(ds) and OPEN <= c[0].astimezone(IST).time() < CLOSE]
        res["rows"] += store_candles(conn, sym, rows)
        counts: dict[dt.date, int] = defaultdict(int)
        for c in rows:
            counts[c[0].astimezone(IST).date()] += 1
        _mark(conn, sym, ds, counts, now)
        conn.commit()
        res["days_ok"] += sum(1 for d in ds if counts.get(d, 0) >= FULL_DAY)
        res["days_empty"] += sum(1 for d in ds if not counts.get(d))
    res["errors"] = res["errors"][:10]
    return res


def progress(conn) -> dict:
    """The backfill's state for the Data page: stock-days per status and reason."""
    try:
        rows = conn.execute("SELECT reason, status, count(*), min(day), max(day) FROM bars_1m_keep WHERE market = 'IN' GROUP BY reason, status").fetchall()
    except Exception:  # noqa: BLE001 - before the migration
        conn.rollback()
        return {}
    out: dict = {"by": {}, "first": None, "last": None}
    for reason, status, n, a, b in rows:
        out["by"].setdefault(reason, {})[status] = int(n)
        out["first"] = min(filter(None, [out["first"], a]), default=None)
        out["last"] = max(filter(None, [out["last"], b]), default=None)
    return out
