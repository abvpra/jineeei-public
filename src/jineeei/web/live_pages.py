"""Small read-only helpers behind the live columns: the held quantities of the three books (Overview tiles) and the opening-range state (catalysts)."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from ..research import paper, trades

IST = ZoneInfo("Asia/Kolkata")
RANGE_MIN = 15  # the opening range is the first 15 minutes of the session (09:15-09:30)


def books(conn, market: str) -> dict:
    """{book: [{symbol, qty}]} for My Book (the active Existing holdings), Trades (open real trades) and Jineeei trades (the manager's paper holdings).
    Each row carries the last close and the one before it; the page prices the live part with /api/trades/{m}/prices."""
    paper.float_numeric(conn)
    out: dict[str, list[dict]] = {"mybook": [], "trades": [], "jineeei": []}
    for sym, q in conn.execute(
        "SELECT symbol, sum(qty) FROM holdings_existing WHERE market = %s AND active GROUP BY symbol ORDER BY symbol", (market,)
    ).fetchall():
        out["mybook"].append({"symbol": sym, "qty": float(q)})
    acct = trades.get_account(conn, market)
    if acct:
        agg: dict[str, float] = {}
        for t in trades.open_trades(conn, acct["id"]):
            agg[t["symbol"]] = agg.get(t["symbol"], 0.0) + float(t["qty_open"])
        out["trades"] = [{"symbol": s, "qty": q} for s, q in sorted(agg.items())]
    try:
        from ..manager import accounting as A
        from ..manager import config as mcfg

        a = A.account(conn, market, None, "manager", mcfg.load())
        out["jineeei"] = [{"symbol": s, "qty": float(h.units)} for s, h in sorted(a.holdings.items())]
    except Exception:  # noqa: BLE001 - no manager account yet: the tile just shows nothing
        conn.rollback()
    last = paper.last_session(conn, market)
    closes: dict[str, tuple[float | None, float | None]] = {}
    for rows in out.values():
        for r in rows:
            if r["symbol"] not in closes:
                b = trades.load_bars(conn, market, r["symbol"], last, n=2)["close"] if last else []
                closes[r["symbol"]] = (float(b.iloc[-1]) if len(b) else None, float(b.iloc[-2]) if len(b) > 1 else None)
            r["close"], r["prev_close"] = closes[r["symbol"]]
    return {"market": market, "books": out}


def opening_range(conn, symbols: list[str], now: dt.datetime | None = None) -> dict:
    """India: per symbol, the high/low of the first 15 minutes of the latest session with 1-minute bars and where the last price sits against it:
    above / inside / below, or `forming` while the first 15 minutes are not complete. Symbols with no bars are left out."""
    now = now or paper.now_utc()
    want = sorted({s.strip().upper() for s in symbols if s.strip()})[:400]
    out: dict[str, dict] = {}
    if not want:
        return {"market": "IN", "range": out}
    rows = conn.execute(
        "SELECT symbol, ts, high, low, close FROM bars_1m WHERE market = 'IN' AND symbol = ANY(%s) AND ts >= %s ORDER BY symbol, ts",
        (want, now - dt.timedelta(days=5)),
    ).fetchall()
    by: dict[str, list] = {}
    for sym, ts, hi, lo, cl in rows:
        by.setdefault(sym, []).append((ts.astimezone(IST), float(hi), float(lo), float(cl)))
    for sym, bars in by.items():
        day = bars[-1][0].date()
        today = [b for b in bars if b[0].date() == day]
        start = dt.datetime.combine(day, dt.time(9, 15), tzinfo=IST)
        end = start + dt.timedelta(minutes=RANGE_MIN)
        first = [b for b in today if start <= b[0] < end]
        last = today[-1]
        if not first:
            continue
        hi, lo = max(b[1] for b in first), min(b[2] for b in first)
        done = last[0] >= end - dt.timedelta(minutes=1)  # the 09:29 bar exists, or later
        state = "forming" if not done else "above" if last[3] > hi else "below" if last[3] < lo else "inside"
        out[sym] = {"state": state, "high": hi, "low": lo, "last": last[3], "date": day.isoformat()}
    return {"market": "IN", "range": out}
