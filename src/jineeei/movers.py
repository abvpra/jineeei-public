"""Live movers and breadth for the Markets page (both markets): rank today's change against the previous close.

Pure ranking (`rank`) plus the few bounded queries both markets share. India's live prices come from the Groww ticks
(groww/live.py `movers`), the US's from one batched Alpaca call (alpaca_live.py `movers`); when the market is shut both
fall back to the last session's change from ohlcv_daily (`last_session`).
"""

from __future__ import annotations

import datetime as dt

TOP = 10


def universe(conn, name: str, limit: int) -> list[str]:
    """The first `limit` symbols of a liquidity universe (latest snapshot), most liquid first; empty when it has none."""
    try:
        return [r[0] for r in conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = %s ORDER BY rank LIMIT %s", (name, limit))]
    except Exception:  # noqa: BLE001 - an old database without the view
        conn.rollback()
        return []


def prev_closes(conn, market: str, symbols: list[str], before: dt.date, days: int = 10) -> dict[str, float]:
    """The last close before `before` (looking back `days` days only), one query."""
    if not symbols:
        return {}
    rows = conn.execute(
        "SELECT DISTINCT ON (i.symbol) i.symbol, o.close::float8 FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.market = %s AND i.symbol = ANY(%s) AND o.trade_date < %s AND o.trade_date >= %s ORDER BY i.symbol, o.trade_date DESC, i.series",
        (market, symbols, before, before - dt.timedelta(days=days)))  # fmt: skip
    return {s: c for s, c in rows if c}


def avg_volumes(conn, market: str, symbols: list[str], before: dt.date) -> dict[str, float]:
    """The 20-session average volume before `before`, for a few symbols."""
    if not symbols:
        return {}
    rows = conn.execute(
        "SELECT symbol, avg(volume)::float8 FROM (SELECT i.symbol, o.volume, row_number() OVER (PARTITION BY i.symbol ORDER BY o.trade_date DESC) rn "
        "FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = ANY(%s) AND o.trade_date < %s "
        "AND o.trade_date >= %s) t WHERE rn <= 20 GROUP BY symbol",
        (market, symbols, before, before - dt.timedelta(days=40)))  # fmt: skip
    return {s: v for s, v in rows if v}


def rank(rows: list[dict], top: int = TOP) -> dict:
    """rows: {symbol, price, prev, volume?, avg_volume?} → the `top` gainers and losers and the up / down / flat breadth.
    A stock with no previous close is not counted."""
    out = []
    for r in rows:
        if not r.get("prev") or r.get("price") is None:
            continue
        chg = r["price"] / r["prev"] - 1
        v, a = r.get("volume"), r.get("avg_volume")
        out.append({"symbol": r["symbol"], "price": round(r["price"], 4), "chg": round(chg, 5),
                    "vol_ratio": round(v / a, 2) if v and a else None})  # fmt: skip
    up = sum(1 for r in out if r["chg"] > 0)
    down = sum(1 for r in out if r["chg"] < 0)
    n = len(out)
    by = sorted(out, key=lambda r: (r["chg"], r["symbol"]))
    return {"gainers": [r for r in reversed(by[-top:]) if r["chg"] > 0], "losers": [r for r in by[:top] if r["chg"] < 0],
            "breadth": {"n": n, "up": up, "down": down, "flat": n - up - down,
                        "up_pct": up / n if n else None, "down_pct": down / n if n else None,
                        "flat_pct": (n - up - down) / n if n else None}}  # fmt: skip


def last_session(conn, market: str, members: list[str]) -> dict:
    """The last session's movers and breadth from ohlcv_daily (the day's change against its previous close), labelled "close"."""
    out = {"source": "close", "as_of": None, **rank([])}
    if not members:
        return out
    since = conn.execute("SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s", (market,)).fetchone()[0]
    if since is None:
        return out
    rows = conn.execute(
        "SELECT i.symbol, o.trade_date, o.close::float8, o.prev_close::float8, o.volume FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.market = %s AND i.symbol = ANY(%s) AND o.trade_date <= %s AND o.trade_date > %s ORDER BY i.symbol, o.trade_date DESC",
        (market, members, since, since - dt.timedelta(days=40)))  # fmt: skip
    hist: dict[str, list] = {}
    for sym, d, c, pc, v in rows:
        hist.setdefault(sym, []).append((d, c, pc, v))
    cand = []
    for sym, h in hist.items():
        if h[0][0] != since:
            continue
        _, c, pc, v = h[0]
        if not pc and len(h) > 1:
            pc = h[1][1]
        vols = [x[3] for x in h[1:21] if x[3]]
        cand.append({"symbol": sym, "price": c, "prev": pc, "volume": v, "avg_volume": sum(vols) / len(vols) if vols else None})
    out.update(rank(cand), as_of=since.isoformat())
    return out
