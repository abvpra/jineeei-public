"""US live prices from Alpaca's real-time IEX feed (free plan): latest trade, latest quote, 1-minute bars.

Used by the Trades page refresh and trades-watch-us (through web/trades_service.prices) and by any US intraday paper test. Prices are IEX's own prints (a small share
of US volume, not the consolidated tape), so they are always labelled "live (IEX)". When IEX has no fresh print for a symbol (or Alpaca refuses / cannot be
reached) the caller falls back to the delayed consolidated feed with the "15+ min late" label. Keys are read from the environment (/opt/jineeei/.env) only.
Latest-price calls are batched (one trades call, and one quotes call for the symbols without a trade) and never raise: the error comes back as text.
"""

from __future__ import annotations

import datetime as dt
import logging
import tomllib
from zoneinfo import ZoneInfo
from urllib.parse import quote

import requests

from .config import CONFIG_DIR, get_settings

log = logging.getLogger(__name__)
BASE = "https://data.alpaca.markets"
LABEL = "live (IEX)"
LATE_LABEL = "15+ min late"
SOURCE = "Alpaca IEX"
TIMEOUT = 15
NY = ZoneInfo("America/New_York")
INDEX_ETFS = (("SPY", "S&P 500 (SPY)"), ("QQQ", "Nasdaq 100 (QQQ)"), ("IWM", "Russell 2000 (IWM)"), ("DIA", "Dow 30 (DIA)"))
_OPEN, _CLOSE = dt.time(9, 30), dt.time(16, 0)
_INDEX_CACHE: dict = {}  # "v" -> (fetched at, payload): the Markets page asks every 30 s, Alpaca is asked at most once in that time
INDEX_CACHE_S = 30


class IexError(Exception):
    """Why IEX could not answer (kept as plain text for the page; never contains a key)."""


def load_config() -> dict:
    with open(CONFIG_DIR / "us_live.toml", "rb") as f:
        return tomllib.load(f)


def enabled(cfg: dict | None = None) -> bool:
    cfg = cfg or load_config()
    s = get_settings()
    return bool(cfg.get("enabled", True) and cfg.get("feed", "iex") == "iex" and s.alpaca_key_id and s.alpaca_secret_key)


def _get(path: str, params: dict, http=requests) -> dict:
    s = get_settings()
    if not (s.alpaca_key_id and s.alpaca_secret_key):
        raise IexError("Alpaca keys aren't set (ALPACA_KEY_ID / ALPACA_SECRET_KEY in /opt/jineeei/.env)")
    try:
        r = http.get(
            BASE + path, params=params, timeout=TIMEOUT,
            headers={"APCA-API-KEY-ID": s.alpaca_key_id, "APCA-API-SECRET-KEY": s.alpaca_secret_key},
        )  # fmt: skip
    except requests.RequestException as e:
        raise IexError(f"Alpaca isn't reachable ({type(e).__name__})") from e
    if r.status_code in (401, 403):
        raise IexError(f"Alpaca refused the IEX request (HTTP {r.status_code}): check the keys and the data plan")
    if r.status_code == 429:
        raise IexError("Alpaca rate limit reached")
    if not r.ok:
        raise IexError(f"Alpaca error HTTP {r.status_code}")
    return r.json()


def _ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s).astimezone(dt.UTC)


def _age_s(t: dt.datetime, now: dt.datetime) -> int:
    return max(0, int((now - t).total_seconds()))


def parse_trade(t: dict | None, now: dt.datetime, max_age_min: float) -> dict | None:
    """A latest-trade row as {price, as_of, age_s, kind} when it is fresh enough, else None ("no print")."""
    if not t or not t.get("t") or not t.get("p"):
        return None
    at = _ts(t["t"])
    age = _age_s(at, now)
    if age > max_age_min * 60 or float(t["p"]) <= 0:
        return None
    return {"price": float(t["p"]), "as_of": at.isoformat(timespec="seconds"), "age_s": age, "kind": "trade"}


def parse_quote(q: dict | None, now: dt.datetime, max_age_min: float, max_spread_pct: float) -> dict | None:
    """The mid of a fresh, sane, tight IEX quote ({price, as_of, age_s, kind: 'quote'}), else None."""
    if not q or not q.get("t"):
        return None
    bid, ask = float(q.get("bp") or 0), float(q.get("ap") or 0)
    if bid <= 0 or ask <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2
    at = _ts(q["t"])
    age = _age_s(at, now)
    if age > max_age_min * 60 or (ask - bid) / mid > max_spread_pct:
        return None
    return {"price": round(mid, 4), "as_of": at.isoformat(timespec="seconds"), "age_s": age, "kind": "quote"}


def latest(symbols: list[str], now: dt.datetime | None = None, cfg: dict | None = None, http=requests) -> dict:
    """{"prices": {symbol: {price, as_of, age_s, kind}}, "error": str | None}: IEX's latest trade per symbol, else its quote mid, for the symbols that have
    a fresh print. A symbol missing from "prices" has no IEX print (use the delayed feed). Never raises."""
    cfg = cfg or load_config()
    now = now or dt.datetime.now(dt.UTC)
    want = sorted({s.upper() for s in symbols if s})
    out: dict[str, dict] = {}
    if not want:
        return {"prices": out, "error": None}
    if not enabled(cfg):
        why = "IEX live prices are switched off (config/us_live.toml)" if not cfg.get("enabled", True) else "Alpaca keys aren't set (ALPACA_KEY_ID / ALPACA_SECRET_KEY in /opt/jineeei/.env)"
        return {"prices": out, "error": why}
    age = float(cfg["max_age_min"])
    try:
        j = _get("/v2/stocks/trades/latest", {"symbols": ",".join(want), "feed": "iex"}, http)
        for sym, t in (j.get("trades") or {}).items():
            row = parse_trade(t, now, age)
            if row:
                out[sym.upper()] = row
        rest = [s for s in want if s not in out]
        if rest and cfg.get("quote_fallback", True):
            j = _get("/v2/stocks/quotes/latest", {"symbols": ",".join(rest), "feed": "iex"}, http)
            for sym, q in (j.get("quotes") or {}).items():
                row = parse_quote(q, now, age, float(cfg["max_spread_pct"]))
                if row:
                    out[sym.upper()] = row
    except IexError as e:
        return {"prices": out, "error": str(e)}
    except Exception as e:  # noqa: BLE001 - a flaky feed must not break the page or the 15-minute watch
        log.warning("IEX latest failed: %s", type(e).__name__)
        return {"prices": out, "error": f"IEX answer could not be read ({type(e).__name__})"}
    return {"prices": out, "error": None}


def bars_1m(symbol: str, start: dt.datetime, end: dt.datetime | None = None, http=requests) -> list[dict]:
    """IEX 1-minute bars for one symbol from `start` to `end` (default now): [{ts (UTC datetime), open, high, low, close, volume}] oldest first, for a US intraday
    paper test. A minute with no IEX trade has no bar. Raises IexError."""
    end = end or dt.datetime.now(dt.UTC)
    rows: list[dict] = []
    token = None
    for _ in range(20):
        p = {"timeframe": "1Min", "start": start.astimezone(dt.UTC).isoformat(timespec="seconds"), "end": end.astimezone(dt.UTC).isoformat(timespec="seconds"),
             "feed": "iex", "adjustment": "raw", "limit": 10000}  # fmt: skip
        if token:
            p["page_token"] = token
        j = _get(f"/v2/stocks/{quote(symbol.upper())}/bars", p, http)
        rows += [
            {"ts": _ts(b["t"]), "open": float(b["o"]), "high": float(b["h"]), "low": float(b["l"]), "close": float(b["c"]), "volume": int(b.get("v") or 0)}
            for b in (j.get("bars") or [])
            if b.get("t")
        ]
        token = j.get("next_page_token")
        if not token:
            break
    return rows


def bars_multi(symbols: list[str], start: dt.datetime, end: dt.datetime, http=requests) -> dict[str, list[tuple[dt.datetime, float]]]:
    """IEX 1-minute closes for several symbols in one batched call (pages followed): {symbol: [(ts UTC, close)]} oldest first. Raises IexError."""
    out: dict[str, list] = {s: [] for s in symbols}
    token = None
    for _ in range(20):
        p = {"symbols": ",".join(symbols), "timeframe": "1Min", "start": start.astimezone(dt.UTC).isoformat(timespec="seconds"),
             "end": end.astimezone(dt.UTC).isoformat(timespec="seconds"), "feed": "iex", "adjustment": "raw", "limit": 10000}  # fmt: skip
        if token:
            p["page_token"] = token
        j = _get("/v2/stocks/bars", p, http)
        for sym, rows in (j.get("bars") or {}).items():
            out.setdefault(sym.upper(), []).extend((_ts(b["t"]), float(b["c"])) for b in rows or [] if b.get("t"))
        token = j.get("next_page_token")
        if not token:
            break
    return out


def index_live(now: dt.datetime | None = None, cfg: dict | None = None, http=requests) -> dict:
    """SPY, QQQ, IWM and DIA for the Markets page: {"indices": [{name, symbol, price, chg, prev_close, age_min, points: [[HH:MM, price]]}], "session", "error"}.
    Points are the session's regular-hours IEX minutes (New York time); prev_close is the last regular-hours minute of the session before. The session is
    today once it has bars, else the last one. Cached in memory for 30 s. Never raises."""
    now = now or dt.datetime.now(dt.UTC)
    hit = _INDEX_CACHE.get("v")
    if hit and 0 <= (now - hit[0]).total_seconds() < INDEX_CACHE_S:
        return hit[1]
    syms = [s for s, _ in INDEX_ETFS]
    out: dict = {"indices": [], "session": None, "error": None}
    try:
        cfg = cfg or load_config()
        if not enabled(cfg):
            out["error"] = "Alpaca IEX is switched off or its keys aren't set"
            return out
        raw = bars_multi(syms, now - dt.timedelta(days=7), now, http)
        byday: dict[dt.date, dict[str, list]] = {}
        for sym, rows in raw.items():
            for ts, c in rows:
                loc = ts.astimezone(NY)
                if _OPEN <= loc.time() < _CLOSE:
                    byday.setdefault(loc.date(), {}).setdefault(sym, []).append((loc, c))
        days = sorted(byday)
        if days:
            day = days[-1]
            out["session"] = day.isoformat()
            before = days[:-1]
            px = latest(syms, now, cfg, http)["prices"]
            for sym, name in INDEX_ETFS:
                pts = list(byday[day].get(sym, []))
                pc = next((byday[d][sym][-1][1] for d in reversed(before) if byday[d].get(sym)), None)
                t = px.get(sym)
                if t and day == now.astimezone(NY).date():
                    at = _ts(t["as_of"]).astimezone(NY)
                    if _OPEN <= at.time() < _CLOSE and (not pts or at >= pts[-1][0] + dt.timedelta(minutes=1)):
                        pts.append((at.replace(second=0, microsecond=0), float(t["price"])))
                if not pts:
                    continue
                last_ts, last = pts[-1]
                out["indices"].append({"name": name, "symbol": sym, "price": last, "chg": (last / pc - 1) if pc else None, "prev_close": pc,
                                       "age_min": round(max(0.0, (now - last_ts).total_seconds() / 60), 1),
                                       "points": [[a.strftime("%H:%M"), c] for a, c in pts]})  # fmt: skip
    except IexError as e:
        out["error"] = str(e)
    except Exception as e:  # noqa: BLE001 - a flaky feed must not break the Markets page
        log.warning("IEX index live failed: %s", type(e).__name__)
        out["error"] = f"IEX answer could not be read ({type(e).__name__})"
    if not out["error"]:
        _INDEX_CACHE["v"] = (now, out)
    return out


_MOVERS: dict = {"at": None, "data": None}  # the US movers answer, kept in memory for MOVERS_TTL_S
MOVERS_TTL_S = 60
US_TOP = 100  # the most liquid US stocks the Markets page ranks


def movers(conn, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """Markets page, US: top 10 gainers and losers and the breadth of the 100 most liquid stocks (US_LIQ), from one batched IEX `latest` call
    against the previous close, cached 60 s. Market shut (or no live print at all): the last session's movers from ohlcv_daily ("close")."""
    from . import movers as M
    from .web import trades_service

    now = now or dt.datetime.now(dt.UTC)
    hit = _MOVERS
    if hit["at"] is not None and 0 <= (now - hit["at"]).total_seconds() < MOVERS_TTL_S:
        return hit["data"]
    hrs = trades_service.market_hours(conn, "US", now)
    members = M.universe(conn, "US_LIQ", US_TOP)
    base = {"market": "US", "in_session": bool(hrs["open"])}
    out = None
    if hrs["open"] and members:
        r = latest(members, now, cfg)
        today = now.astimezone(ZoneInfo("America/New_York")).date()
        prev = M.prev_closes(conn, "US", list(r["prices"]), today)
        res = M.rank([{"symbol": s, "price": p["price"], "prev": prev.get(s)} for s, p in r["prices"].items()])
        if res["breadth"]["n"]:  # IEX's latest call has no day volume, so vol_ratio stays empty while open
            out = {**base, "source": "live", "as_of": now.isoformat(timespec="seconds"), "error": r["error"], **res}
    if out is None:
        out = {**base, **M.last_session(conn, "US", members)}
    hit["at"], hit["data"] = now, out
    return out
