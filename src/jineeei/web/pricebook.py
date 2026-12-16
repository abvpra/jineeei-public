"""One price book: every page and tile asks quote() and gets the same row for the same stock.

A row is {price, source, label, as_of, age_s, close, close_date} plus the older keys (age_min, fallback, error). A row is kept in
this process for [live] quote_memo_s (15 s), so two callers in that window see the identical row. With Groww on, the NSE chart feed
is only the backup for a few stocks per request: it goes to the stocks whose row is oldest or missing, so every stock comes round."""
from __future__ import annotations

import datetime as dt
import threading
from zoneinfo import ZoneInfo

from .. import alpaca_live
from ..research import paper, trades
from . import live

MEMO: dict[tuple[str, str], tuple[dt.datetime, dict]] = {}  # (market, symbol) -> (when read, row)
_LOCK = threading.Lock()
NSE_BACKUP = 10  # NSE chart lookups per request while Groww is on
_TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}


def memo_seconds() -> float:
    try:
        from ..groww import client as gclient

        return float(gclient.load_config().get("live", {}).get("quote_memo_s", 15))
    except Exception:  # noqa: BLE001 - a missing config must not break the page
        return 15.0


def _finish(row: dict, now: dt.datetime) -> dict:
    """The keys every row carries: as_of, age_s (None for a close)."""
    row.setdefault("as_of", None)
    age = None
    if row.get("as_of") and row.get("source") != "close":
        try:
            ts = dt.datetime.fromisoformat(str(row["as_of"]))
            if ts.tzinfo is not None:
                age = max(0, int((now - ts).total_seconds()))
        except ValueError:
            pass
    row["age_s"] = age
    return row


def quote(conn, market: str, symbols: list[str], now: dt.datetime | None = None) -> dict:
    """Current price per symbol with its source and age: live (IN: Groww, else the NSE chart feed; US: Alpaca's real-time IEX feed, labelled
    "live (IEX)"), the delayed consolidated feed ("15+ min late") for a US stock IEX has no fresh print for, or the last close when the
    market is shut or the feeds fail. Shape: {market, hours, prices: {SYM: row}}."""
    from . import trades_service as ts_

    paper.float_numeric(conn)
    now = now or paper.now_utc()
    hrs = ts_.market_hours(conn, market, now)
    memo_s = memo_seconds()
    out: dict[str, dict] = {}
    try:
        from ..groww import client as gclient

        cap = int(gclient.load_config().get("live", {}).get("prices_max", 400))
    except Exception:  # noqa: BLE001 - a missing config must not break the page
        cap = 400
    want = sorted({s.upper() for s in symbols})[:cap]
    todo: list[str] = []
    with _LOCK:
        for sym in want:
            hit = MEMO.get((market, sym))
            if hit and 0 <= (now - hit[0]).total_seconds() < memo_s:
                out[sym] = hit[1]
            else:
                todo.append(sym)
    if not todo:  # copies: a caller that edits its row must not change the memo or another caller's row
        return {"market": market, "hours": hrs, "prices": {s: dict(out[s]) for s in want}}
    groww: dict = {}
    if hrs["open"] and market == "IN":
        groww = ts_.groww_prices(conn, todo, now)
    iex: dict = {}
    iex_error = None
    if hrs["open"] and market == "US":
        iex, iex_error = ts_.iex_prices(todo, now)
    # NSE backup rotation: the stocks Groww did not price, oldest (or never read) first
    backup = [s for s in todo if s not in groww and s not in iex]
    if hrs["open"] and groww:
        stamp = {s: (MEMO[(market, s)][0] if (market, s) in MEMO else dt.datetime.min.replace(tzinfo=dt.UTC)) for s in backup}
        nse_ok = set(sorted(backup, key=lambda s: (stamp[s], s))[:NSE_BACKUP])
    else:
        nse_ok = set(backup)
    fresh: dict[str, dict] = {}
    for sym in todo:
        lc = trades.last_close(conn, market, sym)
        base = {"close": lc[1] if lc else None, "close_date": lc[0].isoformat() if lc else None}
        row = base | {"price": base["close"], "source": "close", "age_min": None, "label": "close"}
        if sym in groww:
            fresh[sym] = row | groww[sym]
            continue
        if sym in iex:
            fresh[sym] = row | iex[sym]
            continue
        if hrs["open"] and sym not in nse_ok:
            fresh[sym] = row | {"fallback": "no live print"}
            continue
        if hrs["open"]:
            try:
                d = live.intraday(market, sym)
                pts = d.get("points") or []
                if pts:
                    hh, mm = (int(x) for x in pts[-1][0].split(":"))
                    tz = ZoneInfo(_TZ[market])
                    ts = dt.datetime.combine(dt.date.fromisoformat(d["date"]), dt.time(hh, mm), tzinfo=tz)
                    age = max(0, int((now - ts).total_seconds() // 60))
                    delayed = market == "US"
                    lab = alpaca_live.LATE_LABEL if delayed else (f"NSE {age}m" if groww else f"live {age}m")
                    row |= {"price": float(pts[-1][1]), "source": d.get("source"), "age_min": age, "label": lab,
                            "as_of": ts.isoformat()}  # fmt: skip
                    if groww.get("_error"):
                        row["fallback"] = groww["_error"]["error"]
                    if delayed:
                        row["fallback"] = iex_error or "no IEX print in the last few minutes for this stock"
            except live.LiveError as e:
                row["error"] = e.message
            except Exception as e:  # noqa: BLE001 - a flaky feed must not break the page
                row["error"] = str(e)[:120]
        fresh[sym] = row
    with _LOCK:
        for sym, row in fresh.items():
            _finish(row, now)
            if row.get("fallback") != "no live print":  # a stock the backup skipped is not "read": it stays first in line
                MEMO[(market, sym)] = (now, row)
            out[sym] = row
    return {"market": market, "hours": hrs, "prices": {s: dict(out[s]) for s in want}}


def stitch_intraday(conn, market: str, symbol: str, d: dict, now: dt.datetime | None = None) -> dict:
    """The intraday chart ends at the price book's price while the market is open: the last point is set to it, or it is appended
    when its minute is newer. Returns a copy (the feed's cached chart is never changed); d itself when shut or nothing to add."""
    try:
        now = now or paper.now_utc()
        from . import trades_service as ts_

        if not ts_.market_hours(conn, market, now)["open"] or not d.get("points"):
            return d
        r = quote(conn, market, [symbol], now)["prices"].get(symbol.upper())
        if not r or r.get("source") == "close" or r.get("price") is None or not r.get("as_of"):
            return d
        at = dt.datetime.fromisoformat(r["as_of"]).astimezone(ZoneInfo(_TZ[market]))
        if d.get("date") != at.date().isoformat():
            return d
        hm, px = at.strftime("%H:%M"), float(r["price"])
        pts = [list(p) for p in d["points"]]
        if hm > pts[-1][0]:
            pts.append([hm, px, None])
        else:
            pts[-1][1] = px
        return {**d, "points": pts}
    except Exception:  # noqa: BLE001 - the chart as fetched is always good enough
        return d
