"""World markets: daily closes of 19 indices, rates and commodities into world_daily (collector "world").

Sources, tried in this order per series (config/world.toml): our own stored NSE / Cboe closes (`index_daily`, from NSE's archive
files and `jineeei us-vix`), then Yahoo's chart feed, Stooq's CSV and FRED's CSV (the US 10-year yield asks FRED first: it is
Treasury's own close). A stand-in (Alpaca SPY / QQQ / DIA, FRED's broad dollar index, EIA spot Brent) is used only when the series
has no real rows at all; as soon as a real source answers, the stand-in rows are deleted so two scales never share a series.

Every close is stored with the instant it happened (local date + the series' close time in its own zone, DST included), and a
bar of "today" is stored only some minutes after its close, never an unfinished one. The first run loads `history_years` of
history; later runs rewrite the last `refresh_days`, so a night that was missed heals itself.

The sandbox that built this cannot reach these sites: the parsers are tested on fixtures of each feed's format, not on live data.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import logging
import math
import tomllib
from zoneinfo import ZoneInfo

import requests

from .. import netpolicy, runlog
from ..config import CONFIG_DIR
from ..db import upsert

log = logging.getLogger(__name__)

UA = {"User-Agent": "Mozilla/5.0 (jineeei research; daily index closes)"}
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
STOOQ_URL = "https://stooq.com/q/d/l/"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "world.toml", "rb") as f:
        return tomllib.load(f)


def instant(day: dt.date, hhmm: str, tz: str) -> dt.datetime:
    """The UTC instant of `hhmm` on local date `day` in zone `tz` (daylight saving included)."""
    h, m = (int(x) for x in hhmm.split(":"))
    return dt.datetime.combine(day, dt.time(h, m), ZoneInfo(tz)).astimezone(dt.UTC)


def _num(v) -> float | None:
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None  # NaN and non-positive readings are not closes


# ----------------------------------------------------------------------------- parsers (each returns rows {trade_date, open, high, low, close})
def parse_yahoo(text: str | dict, tz: str | None = None) -> list[dict]:
    """Yahoo chart JSON. The session date is the exchange's local date (its own zone, not ours); empty closes are skipped."""
    d = json.loads(text) if isinstance(text, str) else text
    res = ((d.get("chart") or {}).get("result") or [None])[0]
    if not res:
        err = (d.get("chart") or {}).get("error")
        raise ValueError(f"Yahoo: no result ({err})" if err else "Yahoo: no result")
    meta = res.get("meta") or {}
    zone = ZoneInfo(meta.get("exchangeTimezoneName") or tz or "UTC")
    q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    out: dict[dt.date, dict] = {}
    for i, ts in enumerate(res.get("timestamp") or []):
        c = _num((q.get("close") or [None] * (i + 1))[i])
        if c is None:
            continue
        day = dt.datetime.fromtimestamp(ts, dt.UTC).astimezone(zone).date()
        out[day] = {"trade_date": day, "open": _num(q["open"][i]) if q.get("open") else None,
                    "high": _num(q["high"][i]) if q.get("high") else None,
                    "low": _num(q["low"][i]) if q.get("low") else None, "close": c}  # fmt: skip
    return [out[k] for k in sorted(out)]


def parse_stooq(text: str) -> list[dict]:
    """Stooq CSV: Date,Open,High,Low,Close[,Volume]. A body that is not CSV ("No data", a key prompt) is an error."""
    t = text.lstrip("﻿").strip()
    if not t.lower().startswith("date"):
        raise ValueError(f"Stooq: not a CSV ({t[:40]!r})")
    rows = []
    for r in csv.DictReader(io.StringIO(t)):
        r = {k.strip().lower(): v for k, v in r.items() if k}
        try:
            day = dt.date.fromisoformat((r.get("date") or "").strip())
        except ValueError:
            continue
        c = _num(r.get("close"))
        if c is not None:
            rows.append({"trade_date": day, "open": _num(r.get("open")), "high": _num(r.get("high")), "low": _num(r.get("low")), "close": c})  # fmt: skip
    return sorted(rows, key=lambda r: r["trade_date"])


def parse_fred(text: str) -> list[dict]:
    """FRED CSV: observation_date,<ID>; a missing value is '.' (holiday): skipped, never zero."""
    rd = csv.reader(io.StringIO(text.lstrip("﻿").strip()))
    head = next(rd, None)
    if not head or "date" not in head[0].lower() or len(head) < 2:
        raise ValueError(f"FRED: not a series CSV ({(head or [''])[0][:40]!r})")
    rows = []
    for r in rd:
        if len(r) < 2:
            continue
        try:
            day = dt.date.fromisoformat(r[0].strip())
        except ValueError:
            continue
        c = _num(r[1])
        if c is not None:
            rows.append({"trade_date": day, "open": None, "high": None, "low": None, "close": c})
    return rows


def parse_alpaca(bars: list[dict]) -> list[dict]:
    """Alpaca daily bars {t, o, h, l, c}: stamped at midnight New York time."""
    from .us_eod import bar_date

    return [{"trade_date": bar_date(b["t"]), "open": _num(b.get("o")), "high": _num(b.get("h")), "low": _num(b.get("l")), "close": c}
            for b in bars if (c := _num(b.get("c"))) is not None]  # fmt: skip


# ----------------------------------------------------------------------------- fetchers
def _get(url: str, **params) -> requests.Response:
    r = netpolicy.get(None, url, params=params or None, headers=UA, timeout=60)
    r.raise_for_status()
    return r


def fetch_yahoo(sym: str, start: dt.date, end: dt.date, tz: str) -> list[dict]:
    p1 = int(dt.datetime.combine(start, dt.time(), dt.UTC).timestamp())
    p2 = int(dt.datetime.combine(end + dt.timedelta(days=2), dt.time(), dt.UTC).timestamp())
    r = _get(
        YAHOO_URL.format(sym=requests.utils.quote(sym, safe="")),
        period1=p1,
        period2=p2,
        interval="1d",
        events="history",
    )
    return parse_yahoo(r.text, tz)


def fetch_stooq(sym: str, start: dt.date, end: dt.date, tz: str) -> list[dict]:
    return parse_stooq(_get(STOOQ_URL, s=sym, i="d", d1=f"{start:%Y%m%d}", d2=f"{end:%Y%m%d}").text)


def fetch_fred(sym: str, start: dt.date, end: dt.date, tz: str) -> list[dict]:
    return parse_fred(_get(FRED_URL, id=sym, cosd=start.isoformat(), coed=end.isoformat()).text)


def fetch_alpaca(sym: str, start: dt.date, end: dt.date, tz: str) -> list[dict]:
    from .us_eod import AlpacaClient

    return parse_alpaca(AlpacaClient().daily_bars([sym], start, end, "raw").get(sym, []))


FETCHERS = {"yahoo": fetch_yahoo, "stooq": fetch_stooq, "fred": fetch_fred, "alpaca": fetch_alpaca}


def source_order(s: dict) -> list[tuple[str, str]]:
    """[(source, symbol)] for the real sources of a series, in the order they are tried."""
    names = ["fred", "yahoo", "stooq"] if s["kind"] == "yield" else ["yahoo", "stooq", "fred"]
    return [(n, s[n]) for n in names if s.get(n)]


def fix_yield(rows: list[dict]) -> list[dict]:
    """Yahoo's ^TNX has been quoted both in per cent and as 10x per cent: a yield above 30 is the second form."""
    if rows and max(r["close"] for r in rows[-60:]) > 30:
        for r in rows:
            for k in ("open", "high", "low", "close"):
                if r[k] is not None:
                    r[k] = r[k] / 10
    return rows


def final_rows(rows: list[dict], s: dict, now: dt.datetime, minutes: int) -> list[dict]:
    """Drop a bar whose session has not closed yet (plus `minutes`): an unfinished bar must never be stored as a close."""
    cut = now - dt.timedelta(minutes=minutes)
    return [r for r in rows if instant(r["trade_date"], s["close_time"], s["tz"]) <= cut]


# ----------------------------------------------------------------------------- stored copies of NSE / Cboe closes
def own_rows(conn, s: dict, start: dt.date) -> tuple[str, list[dict]] | None:
    """Closes we already store ourselves: NSE's index files (market IN) or the Cboe VIX (market US)."""
    if s.get("nse"):
        market, name, tag = "IN", s["nse"], "nse"
    elif s.get("us_index"):
        market, name, tag = "US", s["us_index"], "cboe"
    else:
        return None
    cur = conn.execute("SELECT trade_date, open, high, low, close FROM index_daily WHERE market = %s AND index_name = %s AND trade_date >= %s "
                       "AND close IS NOT NULL ORDER BY 1", (market, name, start))  # fmt: skip
    rows = [
        {"trade_date": d, "open": _num(o), "high": _num(h), "low": _num(lo), "close": float(c)}
        for d, o, h, lo, c in cur.fetchall()
    ]
    return (tag, rows) if rows else None


# ----------------------------------------------------------------------------- one series
def _need_full(conn, key: str, cfg: dict) -> bool:
    n = conn.execute("SELECT count(*) FROM world_daily WHERE series = %s", (key,)).fetchone()[0]
    return n < cfg["run"]["min_rows_full"]


def collect_series(
    conn, s: dict, cfg: dict, today: dt.date, now: dt.datetime, fetchers: dict | None = None
) -> dict:
    """Fetch and store one series. Returns {rows, sources, first, last, errors}."""
    fetchers = fetchers or FETCHERS
    run = cfg["run"]
    full = _need_full(conn, s["key"], cfg)
    start = today - dt.timedelta(
        days=int(365.25 * run["history_years"]) if full else run["refresh_days"]
    )
    errors: list[str] = []
    parts: list[tuple[str, list[dict]]] = []

    own = own_rows(conn, s, start)
    # earlier history (before our own files begin) and a fallback for the days they miss
    got = None
    for src, sym in source_order(s):
        try:
            rows = fetchers[src](sym, start, today, s["tz"])
        except Exception as e:  # noqa: BLE001  (one source down: try the next)
            errors.append(f"{src}: {type(e).__name__}: {e}"[:160])
            continue
        if s["kind"] == "yield" and src == "yahoo":
            rows = fix_yield(rows)
        if not rows:
            errors.append(f"{src}: no rows")
            continue
        deep = (
            full
            and (rows[0]["trade_date"] - start).days <= 45
            and len(rows) >= 0.5 * run["history_years"] * 245
        )
        if got is None or len(rows) > len(got[1]):
            got = (src, rows)
        if deep or not full:
            break
    if got:
        parts.append(got)
    if own:  # our own stored closes win wherever both have the day
        parts.append(own)

    real = bool(parts)
    if not real and s.get("stand_in"):
        has_real = conn.execute(
            "SELECT count(*) FROM world_daily WHERE series = %s AND source <> %s",
            (s["key"], s["stand_in"][0]),
        ).fetchone()[0]
        if not has_real:
            tag, sym = s["stand_in"]
            src = tag.split("_")[0]
            try:
                rows = fetchers[src](sym, start, today, s["tz"])
                if rows:
                    parts.append((tag, rows))
                else:
                    errors.append(f"{tag}: no rows")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{tag}: {type(e).__name__}: {e}"[:160])

    merged: dict[dt.date, tuple[str, dict]] = {}
    for src, rows in parts:
        for r in final_rows(rows, s, now, run["final_after_minutes"]):
            merged[r["trade_date"]] = (src, r)
    if not merged:
        return {"rows": 0, "sources": [], "first": None, "last": None, "errors": errors}

    if real and s.get(
        "stand_in"
    ):  # a real source answered: the stand-in's scale must not stay in the series
        conn.execute(
            "DELETE FROM world_daily WHERE series = %s AND source = %s",
            (s["key"], s["stand_in"][0]),
        )
    rows_out = [
        (
            s["key"],
            d,
            r["open"],
            r["high"],
            r["low"],
            r["close"],
            instant(d, s["close_time"], s["tz"]),
            src,
        )
        for d, (src, r) in sorted(merged.items())
    ]
    upsert(
        conn,
        "world_daily",
        ["series", "trade_date", "open", "high", "low", "close", "close_at", "source"],
        ["series", "trade_date"],
        rows_out,
    )
    return {
        "rows": len(rows_out),
        "sources": sorted({src for src, _ in merged.values()}),
        "first": rows_out[0][1],
        "last": rows_out[-1][1],
        "errors": errors,
    }


def sync_series(conn, cfg: dict) -> None:
    upsert(conn, "world_series", ["series", "name", "region", "kind", "tz", "open_time", "close_time", "note"], ["series"],
           [(s["key"], s["name"], s["region"], s["kind"], s["tz"], s.get("open_time") or None, s["close_time"], s.get("note")) for s in cfg["series"]])  # fmt: skip


def _as_date(v) -> dt.date:
    return v.date() if isinstance(v, dt.datetime) else v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v)[:10])


def collect(
    conn,
    now: dt.datetime | None = None,
    fetchers: dict | None = None,
    keys: list[str] | None = None,
) -> dict:
    """Collect every series. One series failing does not stop the others; all failing is an error."""
    cfg = load_config()
    now = now or dt.datetime.now(dt.UTC)
    today = now.date()
    result: dict = {"series": {}, "failed": [], "rows": 0}
    with runlog.track(conn, "world") as run:
        sync_series(conn, cfg)
        conn.commit()
        for s in cfg["series"]:
            if keys and s["key"] not in keys:
                continue
            try:
                r = collect_series(conn, s, cfg, today, now, fetchers)
                conn.commit()
            except Exception as e:
                conn.rollback()
                r = {
                    "rows": 0,
                    "sources": [],
                    "first": None,
                    "last": None,
                    "errors": [f"{type(e).__name__}: {e}"[:160]],
                }
                log.exception("world %s failed", s["key"])
            result["series"][s["key"]] = r
            if r["rows"] == 0:
                result["failed"].append(s["key"])
            result["rows"] += r["rows"]
        run.rows = result["rows"]
        firsts = [r["first"] for r in result["series"].values() if r["first"]]
        run.range_from = min(firsts) if firsts else None
        lasts = [r["last"] for r in result["series"].values() if r["last"]]
        run.target_date = _as_date(max(lasts)) if lasts else today  # the newest close it holds: the "for" date the Data page shows
        if result["failed"]:
            run.message = "no data for: " + ", ".join(result["failed"])
        if result["rows"] == 0:
            raise RuntimeError(
                "no world series answered: "
                + "; ".join(f"{k}: {'; '.join(v['errors'])}" for k, v in result["series"].items())[
                    :900
                ]
            )
    return result
