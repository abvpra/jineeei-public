"""Live data the dashboard fetches on demand and does not store: intraday prices, news and
company filings, analyst consensus. Every failure becomes a LiveError with a plain-language
message and a hint, so the page can say what went wrong and what to do.

  India  intraday: NSE's chart feed (today / the last session, as on nseindia.com)
         news:     NSE corporate announcements (the company's own filings)
  US     intraday: Alpaca 5-minute bars (free plan: consolidated tape, 15+ minutes old)
         news:     Alpaca news (Benzinga), included with the free Alpaca account
         analysts: Alpha Vantage company overview (free key: 25 calls a day, cached 7 days)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import threading
import time
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests

from .. import av_budget
from ..config import get_settings
from ..http import NseClient

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")
CACHE_DIR = Path.home() / "cache"
ENV_HINT = "Add it to /opt/jineeei/.env, then: sudo systemctl restart jineeei-web"


class LiveError(Exception):
    def __init__(self, message: str, hint: str | None = None, status: int = 502):
        super().__init__(message)
        self.message, self.hint, self.status = message, hint, status


class TTLCache:
    def __init__(self):
        self._d: dict = {}
        self._lock = threading.Lock()

    def get(self, key, ttl: float, build):
        now = time.monotonic()
        with self._lock:
            hit = self._d.get(key)
            if hit and now - hit[0] < ttl:
                return hit[1]
        value = build()
        with self._lock:
            self._d[key] = (now, value)
            if len(self._d) > 500:
                for k in sorted(self._d, key=lambda k: self._d[k][0])[:100]:
                    del self._d[k]
        return value


CACHE = TTLCache()
_nse: NseClient | None = None
_nse_lock = threading.Lock()


def _nse_json(url: str):
    """NSE API call through one shared, cookie-warmed client (NSE blocks cold clients)."""
    global _nse
    with _nse_lock:
        if _nse is None:
            _nse = NseClient(delay=0.3, retries=2)
        try:
            r = _nse.get(url, api=True)
        except Exception as e:  # network errors, NSE blocking
            _nse = None  # fresh cookies next time
            raise LiveError(
                "NSE didn't answer.",
                "NSE throttles automated requests and sometimes blocks for a few minutes. "
                f"Try again shortly. ({str(e)[:160]})",
            ) from e
    if r is None:
        raise LiveError("NSE has no data for this request.", status=404)
    try:
        return r.json()
    except ValueError as e:
        raise LiveError("NSE sent a page instead of data (usually a temporary block).",
                        "Try again in a minute.") from e  # fmt: skip


def _alpaca(url: str, params: dict) -> dict:
    s = get_settings()
    if not (s.alpaca_key_id and s.alpaca_secret_key):
        raise LiveError("Alpaca keys aren't set, so US live data is unavailable.",
                        f"Set ALPACA_KEY_ID and ALPACA_SECRET_KEY. {ENV_HINT}", 503)  # fmt: skip
    try:
        r = requests.get(
            url, params=params, timeout=20,
            headers={"APCA-API-KEY-ID": s.alpaca_key_id, "APCA-API-SECRET-KEY": s.alpaca_secret_key},
        )  # fmt: skip
    except requests.RequestException as e:
        raise LiveError("Alpaca isn't reachable.", f"Check the internet connection. ({e})") from e
    if r.status_code in (401, 403):
        raise LiveError(f"Alpaca refused the request (HTTP {r.status_code}).",
                        "Check the keys in /opt/jineeei/.env; the free plan only serves "
                        "consolidated data older than 15 minutes.")  # fmt: skip
    if r.status_code == 429:
        raise LiveError("Alpaca rate limit reached.", "Wait a minute and retry.", 429)
    if not r.ok:
        raise LiveError(f"Alpaca error HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


# ------------------------------------------------------------------ intraday
def intraday(market: str, symbol: str) -> dict:
    ttl = 60 if market == "IN" else 120
    return CACHE.get(("intraday", market, symbol), ttl, lambda: _intraday(market, symbol))


def _intraday(market: str, symbol: str) -> dict:
    if market == "IN":
        j = _nse_json(f"https://www.nseindia.com/api/chart-databyindex?index={quote(symbol)}EQN")
        pts = parse_nse_chart(j)
        if not pts:
            raise LiveError(f"NSE returned no intraday prices for {symbol}.",
                            "Intraday data covers EQ-series stocks; others have none.", 404)  # fmt: skip
        day = pts[-1][0][:10]
        return {"source": "NSE", "date": day, "tz": "IST",
                "points": [[t[11:16], p, None] for t, p in pts if t[:10] == day]}  # fmt: skip
    now = dt.datetime.now(dt.UTC)
    j = _alpaca(
        f"https://data.alpaca.markets/v2/stocks/{quote(symbol)}/bars",
        {"timeframe": "5Min", "start": (now - dt.timedelta(days=6)).isoformat(timespec="seconds"),
         "end": (now - dt.timedelta(minutes=16)).isoformat(timespec="seconds"),
         "feed": get_settings().alpaca_feed or "sip", "adjustment": "raw", "limit": 10000},
    )  # fmt: skip
    bars = [b for b in (j.get("bars") or []) if b.get("t")]
    rows = []
    for b in bars:
        t = dt.datetime.fromisoformat(b["t"]).astimezone(NY)
        if dt.time(9, 30) <= t.time() < dt.time(16, 0):
            rows.append((t, float(b["c"]), int(b.get("v") or 0)))
    if not rows:
        raise LiveError(f"No regular-session intraday bars for {symbol} in the last few days.",
                        status=404)  # fmt: skip
    day = rows[-1][0].date()
    return {"source": "Alpaca", "date": day.isoformat(), "tz": "New York",
            "points": [[t.strftime("%H:%M"), c, v] for t, c, v in rows if t.date() == day]}  # fmt: skip


def parse_nse_chart(j: dict) -> list[tuple[str, float]]:
    """[(ISO local time, price)] from NSE's chart feed. Its timestamps are IST wall-clock
    times encoded as if they were UTC; real-UTC values (03:45 for 09:15) are shifted."""
    raw = j.get("grapthData") or j.get("graphData") or []
    pts = []
    for p in raw:
        if not isinstance(p, list | tuple) or len(p) < 2 or p[1] is None:
            continue
        t = dt.datetime.fromtimestamp(p[0] / 1000, dt.UTC).replace(tzinfo=None)
        pts.append((t, float(p[1])))
    if pts and pts[0][0].time() < dt.time(8, 0):  # true UTC: convert to IST
        pts = [(t + dt.timedelta(hours=5, minutes=30), v) for t, v in pts]
    return [(t.isoformat(timespec="minutes"), v) for t, v in pts]


# ------------------------------------------------------------------ news
def news(market: str, symbol: str) -> list[dict]:
    return CACHE.get(("news", market, symbol), 600, lambda: _news(market, symbol))


def _news(market: str, symbol: str) -> list[dict]:
    today = dt.date.today()
    if market == "IN":
        j = _nse_json(
            "https://www.nseindia.com/api/corporate-announcements?index=equities"
            f"&symbol={quote(symbol)}&from_date={(today - dt.timedelta(days=180)):%d-%m-%Y}"
            f"&to_date={today:%d-%m-%Y}"
        )
        return parse_nse_announcements(j)[:40]
    j = _alpaca(
        "https://data.alpaca.markets/v1beta1/news",
        {"symbols": symbol, "limit": 40, "sort": "desc",
         "start": (today - dt.timedelta(days=180)).isoformat()},
    )  # fmt: skip
    out = [it for it in (alpaca_item(a) for a in j.get("news") or []) if it]
    return out


def alpaca_time(a: dict) -> str | None:
    """When the article was published, as Alpaca reports it: the earlier of created_at and updated_at (a later update never moves an article's time). Alpaca has no other time field, so this is never the moment WE fetched it."""
    ts = []
    for k in ("created_at", "updated_at"):
        try:
            if a.get(k):
                ts.append(dt.datetime.fromisoformat(str(a[k])))
        except ValueError:
            continue
    return min(ts).isoformat() if ts else None


def alpaca_item(a: dict) -> dict | None:
    t = alpaca_time(a)
    if not t or not a.get("headline"):
        return None
    return {"time": t, "headline": a["headline"], "summary": (a.get("summary") or "")[:400],
            "url": safe_url(a.get("url")), "source": a.get("source") or "news",
            "kind": "news", "symbols": a.get("symbols") or []}  # fmt: skip


def parse_nse_announcements(j) -> list[dict]:
    rows = j if isinstance(j, list) else (j.get("data") or [])
    out = []
    for a in rows:
        when = a.get("sort_date") or a.get("an_dt") or a.get("dt")
        t = None
        for f in ("%Y-%m-%d %H:%M:%S", "%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d%m%Y%H%M%S"):
            try:
                t = dt.datetime.strptime(str(when), f).replace(tzinfo=IST)
                break
            except (TypeError, ValueError):
                continue
        head = (a.get("desc") or a.get("subject") or "").strip()
        if t is None or not head:
            continue
        out.append({
            "time": t.isoformat(), "headline": head,
            "summary": (a.get("attchmntText") or "").strip()[:400],
            "url": safe_url(a.get("attchmntFile")), "source": "NSE filing", "kind": "filing",
            "symbol": (a.get("symbol") or "").strip().upper() or None,
        })  # fmt: skip
    out.sort(key=lambda r: r["time"], reverse=True)
    return out


def safe_url(u) -> str | None:
    """Only plain web links reach the page (no javascript: or data: URLs)."""
    return u if isinstance(u, str) and u.startswith(("https://", "http://")) else None


# ------------------------------------------------------------------ analysts (US)
AV_TTL = 7 * 86400


def cached_overview(symbol: str, max_age_days: int = 45) -> dict | None:
    """The stored Alpha Vantage company overview of a stock, from the cache only (never a request: the free key has 25 calls a day), or None."""
    path = CACHE_DIR / "av_overview" / f"{symbol}.json"
    try:
        if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
            return parse_overview(json.loads(path.read_text()), cached=path.stat().st_mtime)
    except (OSError, ValueError):
        pass
    return None


def analysts(symbol: str) -> dict:
    path = CACHE_DIR / "av_overview" / f"{symbol}.json"
    try:
        if path.exists() and time.time() - path.stat().st_mtime < AV_TTL:
            return parse_overview(json.loads(path.read_text()), cached=path.stat().st_mtime)
    except (OSError, ValueError):
        pass
    key = get_settings().alphavantage_api_key
    if not key:
        raise LiveError(
            "Alpha Vantage key isn't set.", f"Set ALPHAVANTAGE_API_KEY. {ENV_HINT}", 503
        )
    try:
        av_budget.spend("analysts")  # its own part of the day's calls: the collectors cannot use these up
    except av_budget.BudgetSpent as e:
        raise LiveError("Alpha Vantage calls for analyst consensus are used up for today.",
                        f"{e}. Results are cached for 7 days per stock; try again tomorrow.", 429) from e
    try:
        r = requests.get("https://www.alphavantage.co/query", timeout=20,
                         params={"function": "OVERVIEW", "symbol": symbol, "apikey": key})  # fmt: skip
        j = r.json()
    except (requests.RequestException, ValueError) as e:
        raise LiveError("Alpha Vantage isn't reachable.", str(e)[:200]) from e
    if "Note" in j or "Information" in j:
        raise LiveError("Alpha Vantage's free daily limit is used up (25 requests a day).",
                        "Results are cached for 7 days per stock; try again tomorrow.", 429)  # fmt: skip
    if not j.get("Symbol"):
        raise LiveError(f"Alpha Vantage has no company profile for {symbol} (ETFs and some "
                        "small listings have none).", status=404)  # fmt: skip
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(j))
    except OSError:
        pass
    return parse_overview(j, cached=None)


def parse_overview(j: dict, cached: float | None) -> dict:
    def num(k):
        try:
            v = float(j.get(k))
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    ratings = {k: int(num(f"AnalystRating{k}") or 0)
               for k in ("StrongBuy", "Buy", "Hold", "Sell", "StrongSell")}  # fmt: skip
    return {
        "name": j.get("Name"), "sector": j.get("Sector"), "industry": j.get("Industry"),
        "description": (j.get("Description") or "")[:600],
        "target": num("AnalystTargetPrice"), "ratings": ratings, "analysts": sum(ratings.values()),
        "pe": num("PERatio"), "forward_pe": num("ForwardPE"), "beta": num("Beta"),
        "market_cap": num("MarketCapitalization"), "dividend_yield": num("DividendYield"),
        "eps": num("EPS"), "profit_margin": num("ProfitMargin"),
        "fetched": dt.datetime.fromtimestamp(cached or time.time()).isoformat(timespec="minutes"),
    }  # fmt: skip
