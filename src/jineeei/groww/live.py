"""Phase 2 (paid live-data plan; config `groww.live`, false until you subscribe): live prices for India.

* `prices`:   the live price provider for the Trades page, trades-watch and Recommended. A fresh WebSocket tick
              first, then Groww's REST LTP; whatever Groww can't give falls back to the NSE chart feed (the caller
              does that), and every price carries its source and age.
* `scope`:    what the WebSocket watches, and nothing more: open trades, existing holdings, today's buy-day
              candidates, the manager's stocks, the liquid top 200 and NIFTY 50 (capped by `ws_max`).
* `run_feed`: the market-hours WebSocket process (`jineeei groww-feed`): writes the latest tick per stock to live_ticks and
              builds 1-minute bars from the ticks (bars_1m, source 'ticks'; the 15:45 candles replace them).
* `take_snapshot`: the 15:20 IST near-close snapshot, point in time (once per session and stock, never changed;
              refused outside 15:20-15:29 unless forced, so it can never be filled in after the close).
* `sync_bars`: 1-minute bars for the watchlist from Groww's historical candles (`bars_window_days` per request),
              and the retention prune (kept stock-days stay: catalyst day-1 history and catalyst-intraday picks).
* `ensure_bars`: the day's candles for a few stocks now (the catalyst-intraday score before it simulates).
* `health`:   the Data page: feed age, today's bars, API usage against the rate limits, the backfill's progress.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import os
import time
from collections.abc import Callable

from .. import movers
from ..research import paper, trades
from .client import (
    IST,
    GrowwClient,
    GrowwError,
    GrowwUnavailable,
    load_config,
    read_private,
    redact,
    state_dir,
    write_private,
)

log = logging.getLogger("jineeei.groww")
MARKET = "IN"
INSTRUMENT_CSV_URL = "https://growwapi-assets.groww.in/instruments/instrument.csv"
OPEN, CLOSE = dt.time(9, 15), dt.time(15, 30)
LIQUID_TOP = 200  # the most liquid stocks (20-session traded value) the WebSocket also watches, for the Markets page
MOVER_MAX_AGE_MIN = 5  # a tick older than this is not a mover


def _hm(s: str) -> dt.time:
    h, m = (int(x) for x in s.split(":"))
    return dt.time(h, m)


# ------------------------------------------------------------------ scope
def index_map(cfg: dict) -> dict[str, str]:
    """{display name: Groww trading symbol} of the indices on the feed (config [live] indices + index_symbols); NIFTY 50 alone when unset."""
    lv = cfg["live"]
    syms = lv.get("index_symbols") or {}
    out = {n: syms[n] for n in (lv.get("indices") or []) if n in syms}
    return out or {"NIFTY 50": lv.get("index_symbol", "NIFTY")}


def scope(conn, now: dt.datetime, cfg: dict | None = None) -> dict:
    """{'stocks': [...], 'index': 'NIFTY'}: open trades, active holdings, today's buy-day candidates, capped."""
    cfg = cfg or load_config()
    paper.float_numeric(conn)
    syms: list[str] = []
    acct = trades.get_account(conn, MARKET)
    if acct:
        syms += [r[0] for r in conn.execute("SELECT symbol FROM trades WHERE account_id = %s AND status = 'open' ORDER BY id",
                                            (acct["id"],))]  # fmt: skip
    syms += [r[0] for r in conn.execute("SELECT symbol FROM holdings_existing WHERE market = 'IN' AND active ORDER BY id")]
    if acct:
        r = conn.execute("SELECT candidates FROM buy_days WHERE account_id = %s AND buy_session = %s",
                         (acct["id"], now.astimezone(IST).date())).fetchone()  # fmt: skip
        if r:
            syms += [c["symbol"] for c in sorted(r[0], key=lambda c: c.get("rank") or 99) if c.get("in_top") or c.get("eligible")]
    syms += _manager(conn)  # the AI manager's paper holdings and waiting buys: the Jineeei trades page and its exits follow them live
    syms += _news_watch(conn, now)  # the day's news-catalyst watchlist: its minute bars feed the opening-range study and the live paper watch
    syms += _catalyst_intraday(conn, now)  # the frozen catalyst-intraday picks and control: the paper test simulates them from these minute bars
    syms += movers.universe(conn, "IN_LIQ", int(cfg["live"].get("liquid_top", LIQUID_TOP)))  # last: the liquid top 200 fill what is left under ws_max, so the groups above are never dropped
    seen, out = set(), []
    for s in syms:
        if s not in seen:
            seen.add(s)
            out.append(s)
    idx = list(index_map(cfg).values())
    cap = max(0, int(cfg["live"].get("ws_max", 900)) - len(idx))  # the indices are subscriptions too
    if len(out) > cap:  # open trades and active holdings come first in `out`, so only the later extras are cut
        log.warning("groww scope: dropped %d of %d symbols over ws_max=%d: %s", len(out) - cap, len(out), cap + 1, ",".join(out[cap:cap + 20]))
    return {"stocks": out[:cap], "index": cfg["live"].get("index_symbol", "NIFTY"), "indices": idx, "dropped": out[cap:]}


def _news_watch(conn, now: dt.datetime) -> list[str]:
    """Stocks on today's "Tomorrow's catalysts" watchlist (empty before the table exists or when no list was made)."""
    try:
        rows = conn.execute("SELECT symbol FROM news_intraday_watch WHERE market = 'IN' AND day = %s ORDER BY score DESC NULLS LAST",
                            (now.astimezone(IST).date(),)).fetchall()  # fmt: skip
        return [r[0] for r in rows]
    except Exception:  # noqa: BLE001 - an old database without the table: nothing to add
        conn.rollback()
        return []


def _manager(conn) -> list[str]:
    """The India AI manager's paper holdings and waiting buys (empty before its tables exist or when it has no account)."""
    try:
        from ..manager import accounting as A
        from ..manager import panel

        row = A.account_row(conn, MARKET, "manager")
        return panel.live_symbols(conn, MARKET, row["id"]) if row else []
    except Exception:  # noqa: BLE001 - an old database without the manager tables: nothing to add
        conn.rollback()
        return []


def _catalyst_intraday(conn, now: dt.datetime) -> list[str]:
    """Stocks of today's frozen catalyst-intraday list (picks and control); empty before the table exists or before the 09:10 freeze."""
    from ..research import catalyst_intraday

    return catalyst_intraday.frozen_symbols(conn, now.astimezone(IST).date())


# ------------------------------------------------------------------ provider
def prices(conn, symbols: list[str], now: dt.datetime, *, client: GrowwClient | None = None, cfg: dict | None = None) -> dict:
    """{symbol: {price, source, as_of, age_min, label}} for what Groww can price now; missing symbols are for the caller's
    fallback. Never raises: a Groww failure comes back as {'_error': message}."""
    cfg = cfg or load_config()
    stale = float(cfg["live"].get("tick_stale_s", 120))
    out: dict[str, dict] = {}
    want = sorted({s.upper() for s in symbols})
    if not want:
        return out
    for sym, px, ts, src in conn.execute("SELECT symbol, price, ts, source FROM live_ticks WHERE market = 'IN' AND symbol = ANY(%s)",
                                         (want,)):  # fmt: skip
        if (now - ts).total_seconds() <= stale:
            out[sym] = _row(float(px), ts, now, "Groww live" if src == "groww-ws" else "Groww")
    rest = [s for s in want if s not in out]
    keep = float(cfg["live"].get("ltp_cache_s", 60))
    for sym in list(rest):  # a REST price fetched less than a minute ago (kept in this process, so a read-only caller needs no write)
        hit = _LTP_CACHE.get(sym)
        if hit and 0 <= (now - hit[1]).total_seconds() <= keep:
            out[sym] = _row(hit[0], hit[1], now, "Groww")
            rest.remove(sym)
    if rest:
        try:
            client = client or GrowwClient(cfg)
            got = ltp(client, rest, cfg)
        except GrowwError as e:
            out["_error"] = {"error": str(e)}
            return out
        for sym, px in got.items():
            out[sym] = _row(px, now, now, "Groww")
            _LTP_CACHE[sym] = (px, now)
        if got and not getattr(conn, "read_only", False):  # the web's connections are read-only: they keep the price in memory only
            try:
                for sym, px in got.items():
                    _upsert_tick(conn, sym, px, now, "groww-ltp")
                conn.commit()
            except Exception:  # noqa: BLE001 - a failed cache write must never lose the prices already fetched
                conn.rollback()
    return out


_LTP_CACHE: dict[str, tuple[float, dt.datetime]] = {}


def _row(price: float, ts: dt.datetime, now: dt.datetime, source: str) -> dict:
    age = max(0, int((now - ts).total_seconds() // 60))
    return {"price": price, "source": source, "as_of": ts.isoformat(), "age_min": age, "label": f"live {age}m"}


def ltp(client: GrowwClient, symbols: list[str], cfg: dict) -> dict[str, float]:
    n = int(cfg["live"].get("ltp_batch", 50))
    out: dict[str, float] = {}
    for i in range(0, len(symbols), n):
        part = symbols[i : i + n]
        p = client.get("/live-data/ltp", {"segment": "CASH", "exchange_symbols": [f"NSE_{s}" for s in part]})
        for k, v in (p or {}).items():
            px = v.get("ltp") if isinstance(v, dict) else v
            try:
                px = float(px)
            except (TypeError, ValueError):
                continue
            sym = k.split("_", 1)[1] if k.startswith("NSE_") else k
            if px > 0 and sym in part:
                out[sym] = px
    return out


def _upsert_tick(conn, sym: str, price: float, ts: dt.datetime, source: str) -> None:
    conn.execute(
        "INSERT INTO live_ticks (market, symbol, price, ts, source, updated_at) VALUES ('IN',%s,%s,%s,%s,now()) "
        "ON CONFLICT (market, symbol) DO UPDATE SET price = EXCLUDED.price, ts = EXCLUDED.ts, source = EXCLUDED.source, "
        "updated_at = now() WHERE live_ticks.ts <= EXCLUDED.ts",
        (sym, price, ts, source),
    )


# ------------------------------------------------------------------ instruments (exchange tokens for the WebSocket)
def instruments(cfg: dict, fetch: Callable[[], str] | None = None) -> dict[str, dict]:
    """trading symbol -> {exchange_token, groww_symbol} for NSE cash and NSE indices; cached for the day."""
    path = state_dir(cfg) / "instruments.json"
    today = dt.datetime.now(IST).date().isoformat()
    cached = read_private(path)
    if cached and cached.get("day") == today:
        return cached["map"]
    if fetch is None:
        from .. import netpolicy

        def fetch():
            r = netpolicy.get(None, INSTRUMENT_CSV_URL, timeout=60)
            r.raise_for_status()
            return r.text

    m: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(fetch())):
        if (row.get("exchange") or "").upper() != "NSE" or (row.get("segment") or "").upper() != "CASH":
            continue
        sym = (row.get("trading_symbol") or "").upper()
        if sym and row.get("exchange_token"):
            m[sym] = {"exchange_token": str(row["exchange_token"]), "groww_symbol": row.get("groww_symbol") or f"NSE-{sym}",
                      "type": row.get("instrument_type") or ""}  # fmt: skip
    write_private(path, {"day": today, "map": m})
    return m


# ------------------------------------------------------------------ WebSocket feed (market hours)
class _TokenShim:
    """What the SDK's GrowwFeed needs from an API object: the WebSocket token, and nothing else."""

    def __init__(self, client: GrowwClient):
        self._c = client

    def generate_socket_token(self, key_pair) -> dict:
        return self._c.socket_token(key_pair.public_key.decode("utf-8"))


def make_feed(client: GrowwClient):  # pragma: no cover - needs the SDK and the network
    try:
        from growwapi import GrowwFeed
    except ImportError:
        raise GrowwUnavailable("The WebSocket needs Groww's SDK: sudo -u jineeei /opt/jineeei/.venv/bin/pip install -e "
                               "'/opt/jineeei[ml,groww]'") from None  # fmt: skip
    _keep_sdk_files_out_of_the_install(client)
    return GrowwFeed(_TokenShim(client))


def _keep_sdk_files_out_of_the_install(client) -> None:  # pragma: no cover - needs the SDK
    """The SDK writes its WebSocket credentials (a.creds, b.creds) into its own folder inside the virtualenv, which the service's sandbox keeps read-only:
    the feed died with "Read-only file system" and systemd restarted it every minute (each restart asked Groww for a new socket token: 1,221 a day against
    a limit of 150). They go to a private folder in the state directory instead."""
    from growwapi.common import files

    d = client._session_file().parent / "sdk"
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    files.get_cwd = lambda file=None: str(d)


def _flatten(feed_data: dict) -> dict[str, tuple[float, dt.datetime | None]]:
    """{exchange_token: (price, time)} from the SDK's nested {exchange: {segment: {token: {...}}}} answer."""
    out = {}
    for ex in (feed_data or {}).values():
        for seg in (ex or {}).values():
            for tok, v in (seg or {}).items():
                if not isinstance(v, dict):
                    continue
                px = v.get("ltp", v.get("value"))
                ms = v.get("tsInMillis") or v.get("ts")
                try:
                    out[str(tok)] = (float(px), dt.datetime.fromtimestamp(float(ms) / 1000, dt.UTC) if ms else None)
                except (TypeError, ValueError):
                    continue
    return out


def run_feed(connect: Callable, *, client: GrowwClient | None = None, cfg: dict | None = None, feed=None,
             clock: Callable[[], dt.datetime] = paper.now_utc, sleep: Callable[[float], None] = time.sleep,
             max_loops: int | None = None, imap: dict | None = None) -> dict:  # fmt: skip
    """Subscribes the scope and writes the latest tick per stock every `feed_poll_s` until the close. Rescopes every 5 minutes."""
    cfg = cfg or load_config()
    if not cfg["groww"].get("live"):
        return {"skipped": "groww.live is false"}
    client = client or GrowwClient(cfg)
    imap = imap if imap is not None else instruments(cfg)
    feed = feed or make_feed(client)
    poll = float(cfg["live"].get("feed_poll_s", 5))
    subscribed: dict[str, str] = {}  # exchange token -> symbol
    index_toks: dict[str, str] = {}  # exchange token -> index trading symbol
    loops = writes = bars_written = 0
    last_scope = None
    building = bool(cfg["live"].get("feed_bars", True))
    bars: dict[str, list] = {}  # symbol -> [minute start, open, high, low, close] of the minute being built
    while True:
        now = clock()
        local = now.astimezone(IST)
        if local.time() >= CLOSE or (max_loops is not None and loops >= max_loops):
            break
        if last_scope is None or (now - last_scope).total_seconds() >= 300:
            with connect() as conn:
                sc = scope(conn, now, cfg)
            want = {imap[s]["exchange_token"]: s for s in sc["stocks"] if s in imap}
            add = [t for t in want if t not in subscribed]
            drop = [t for t in subscribed if t not in want]
            if add:
                feed.subscribe_ltp([{"exchange": "NSE", "segment": "CASH", "exchange_token": t} for t in add])
            if drop:
                feed.unsubscribe_ltp([{"exchange": "NSE", "segment": "CASH", "exchange_token": t} for t in drop])
            subscribed = want
            new = {imap[s]["exchange_token"]: s for s in sc["indices"] if s in imap and imap[s]["exchange_token"] not in index_toks}
            if new:
                index_toks |= new
                feed.subscribe_index_value([{"exchange": "NSE", "segment": "CASH", "exchange_token": t} for t in new])
            last_scope = now
        ticks = _flatten(feed.get_ltp() or {})
        if index_toks:
            ticks |= {k: v for k, v in _flatten(feed.get_index_value() or {}).items() if k in index_toks}
        if ticks:
            with connect() as conn:
                for tok, (px, ts) in ticks.items():
                    sym = subscribed.get(tok) or index_toks.get(tok)
                    if sym and px > 0:
                        _upsert_tick(conn, sym, px, ts or now, "groww-ws")
                        writes += 1
                        if building:
                            bars_written += _tick_bar(conn, bars, sym, px, ts or now)
                conn.commit()
        loops += 1
        sleep(poll)
    if building and bars:
        with connect() as conn:
            for sym in list(bars):
                bars_written += _flush_bar(conn, sym, bars.pop(sym))
            conn.commit()
    return {"loops": loops, "writes": writes, "bars": bars_written, "subscribed": len(subscribed) + len(index_toks)}


def _tick_bar(conn, bars: dict, sym: str, px: float, ts: dt.datetime) -> int:
    """Adds one tick to the symbol's minute; a tick of a later minute writes the finished minute first. Session minutes only."""
    local = ts.astimezone(IST)
    if not OPEN <= local.time() < CLOSE:
        return 0
    m = local.replace(second=0, microsecond=0)
    cur = bars.get(sym)
    if cur is not None and cur[0] == m:
        cur[2], cur[3], cur[4] = max(cur[2], px), min(cur[3], px), px
        return 0
    if cur is not None and m < cur[0]:  # an older tick arriving late: the minute is already written
        return 0
    n = _flush_bar(conn, sym, cur) if cur is not None else 0
    bars[sym] = [m, px, px, px, px]
    return n


def _flush_bar(conn, sym: str, b: list) -> int:
    """A minute built from ticks; never over a candle Groww already gave for that minute."""
    cur = conn.execute("INSERT INTO bars_1m (market, symbol, ts, open, high, low, close, volume, source) VALUES ('IN',%s,%s,%s,%s,%s,%s,NULL,'ticks') "
                       "ON CONFLICT (market, symbol, ts) DO NOTHING", (sym, b[0], b[1], b[2], b[3], b[4]))  # fmt: skip
    return cur.rowcount


# ------------------------------------------------------------------ 15:20 snapshot
def take_snapshot(conn, *, now: dt.datetime | None = None, client: GrowwClient | None = None, cfg: dict | None = None,
                  force: bool = False) -> dict:  # fmt: skip
    cfg = cfg or load_config()
    if not cfg["groww"].get("live"):
        return {"skipped": "groww.live is false"}
    now = now or paper.now_utc()
    local = now.astimezone(IST)
    day = local.date()
    if not trades.sessions(conn, MARKET, day, day):
        return {"skipped": f"{day} is not an NSE session"}
    start, latest = _hm(cfg["live"].get("snapshot_time", "15:20")), _hm(cfg["live"].get("snapshot_latest", "15:29"))
    if not force and not (start <= local.time() <= latest):
        return {"skipped": f"the snapshot is taken between {start:%H:%M} and {latest:%H:%M} IST (now {local:%H:%M}); "
                           "a later one would not be point in time"}  # fmt: skip
    client = client or GrowwClient(cfg)
    sc = scope(conn, now, cfg)
    names = [*sc["stocks"], sc["index"]]
    written = skipped = 0
    errors = []
    for sym in names:
        try:
            q = client.get("/live-data/quote", {"exchange": "NSE", "segment": "CASH", "trading_symbol": sym})
        except GrowwError as e:
            errors.append(f"{sym}: {e}")
            continue
        px = q.get("last_price") or q.get("ltp")
        if not px:
            skipped += 1
            continue
        qt = q.get("last_trade_time") or q.get("timestamp")
        qts = dt.datetime.fromtimestamp(float(qt) / (1000 if float(qt) > 1e11 else 1), dt.UTC) if qt else None
        if qts and qts > now:  # a quote stamped after the capture time is not point in time
            qts = now
        o = q.get("ohlc") or {}
        cur = conn.execute(
            "INSERT INTO intraday_snapshot (session_date, market, symbol, price, day_open, day_high, day_low, prev_close, volume, "
            "quote_time, captured_at, source) VALUES (%s,'IN',%s,%s,%s,%s,%s,%s,%s,%s,%s,'groww') ON CONFLICT DO NOTHING",
            (day, sym, float(px), o.get("open"), o.get("high"), o.get("low"), o.get("close") or q.get("close"),
             int(q["volume"]) if q.get("volume") is not None else None, qts, now))  # fmt: skip
        written += cur.rowcount
        skipped += 1 - cur.rowcount
    conn.commit()
    return {"session": day.isoformat(), "written": written, "already_or_empty": skipped, "errors": errors[:10],
            "captured_at": now.isoformat()}  # fmt: skip


# ------------------------------------------------------------------ 1-minute bars
def _candles(payload: dict) -> list[tuple]:
    out = []
    for c in (payload or {}).get("candles") or []:
        if not isinstance(c, list | tuple) or len(c) < 5:
            continue
        t = c[0]
        try:
            ts = (dt.datetime.fromtimestamp(float(t) / (1000 if float(t) > 1e11 else 1), dt.UTC) if isinstance(t, int | float)
                  else dt.datetime.fromisoformat(str(t)))  # fmt: skip
        except ValueError:
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=IST)
        if any(x is None for x in c[1:5]):
            continue  # a minute with no trade can come back with empty prices: skip it (one such candle used to fail the whole sync with a TypeError)
        try:
            o, h, lo, cl = (float(x) for x in c[1:5])
        except (TypeError, ValueError):
            continue
        vol = c[5] if len(c) > 5 and c[5] is not None else None
        out.append((ts, o, h, lo, cl, int(vol) if vol is not None else None))
    return out


def sync_bars(conn, *, now: dt.datetime | None = None, client: GrowwClient | None = None, cfg: dict | None = None,
              backfill_days: int | None = None) -> dict:  # fmt: skip
    """Today's 1-minute bars (or the last `backfill_days`) for the watchlist, then the retention prune."""
    cfg = cfg or load_config()
    if not cfg["groww"].get("live"):
        return {"skipped": "groww.live is false"}
    now = now or paper.now_utc()
    client = client or GrowwClient(cfg)
    keep = int(cfg["live"].get("bars_retention_days", 90))
    days = min(int(backfill_days or 0), keep)
    window = max(1, int(cfg["live"].get("bars_window_days", 30)))
    end = now.astimezone(IST).replace(second=0, microsecond=0)
    start = end.replace(hour=9, minute=15) - dt.timedelta(days=days)
    sc = scope(conn, now, cfg)
    names = [(s, f"NSE-{s}") for s in sc["stocks"]] + [(i, f"NSE-{i}") for i in sc["indices"]]
    rows = 0
    errors = []
    for sym, gsym in names:
        a = start
        while a < end:
            b = min(a + dt.timedelta(days=window), end)
            try:
                p = client.get("/historical/candles", {"exchange": "NSE", "segment": "CASH", "groww_symbol": gsym,
                                                       "start_time": f"{a:%Y-%m-%d %H:%M:%S}", "end_time": f"{b:%Y-%m-%d %H:%M:%S}",
                                                       "candle_interval": "1minute"})  # fmt: skip
            except GrowwError as e:
                errors.append(f"{sym}: {e}")
                break
            rows += store_candles(conn, sym, _candles(p))
            a = b
        conn.commit()
    pruned = prune_bars(conn, keep, now)
    return {"symbols": len(names), "rows": rows, "pruned": pruned, "errors": [redact(e) for e in errors[:10]]}


def store_candles(conn, sym: str, candles: list[tuple], days: set[dt.date] | None = None) -> int:
    """Groww's candles into bars_1m (they replace minutes built from the feed's ticks). `days`: keep only those IST dates."""
    n = 0
    for ts, o, h, lo, c, v in candles:
        if days is not None and ts.astimezone(IST).date() not in days:
            continue
        conn.execute(
            "INSERT INTO bars_1m (market, symbol, ts, open, high, low, close, volume, source) VALUES ('IN',%s,%s,%s,%s,%s,%s,%s,'candles') "
            "ON CONFLICT (market, symbol, ts) DO UPDATE SET open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low, "
            "close = EXCLUDED.close, volume = EXCLUDED.volume, source = 'candles'",
            (sym, ts, o, h, lo, c, v),
        )
        n += 1
    return n


def ensure_bars(conn, day: dt.date, symbols: list[str], *, client: GrowwClient | None = None, cfg: dict | None = None,
                min_bars: int = 300) -> dict:  # fmt: skip
    """The day's 1-minute candles for `symbols` that do not have a near-full day of candles yet (one request each). Never raises."""
    cfg = cfg or load_config()
    if not cfg["groww"].get("live") or not symbols:
        return {"skipped": "groww.live is false" if not cfg["groww"].get("live") else "no symbols"}
    have = dict(conn.execute(
        "SELECT symbol, count(*) FILTER (WHERE source = 'candles') FROM bars_1m WHERE market = 'IN' AND symbol = ANY(%s) "
        "AND ts >= %s AND ts < %s GROUP BY symbol", (list(symbols), _ist(day, OPEN), _ist(day, CLOSE))).fetchall())  # fmt: skip
    need = [s for s in symbols if have.get(s, 0) < min_bars]
    out = {"fetched": 0, "rows": 0, "errors": []}
    if not need:
        return out
    try:
        client = client or GrowwClient(cfg)
    except Exception as e:  # noqa: BLE001
        return out | {"errors": [redact(f"{type(e).__name__}: {e}")]}
    for sym in need:
        try:
            p = client.get("/historical/candles", {"exchange": "NSE", "segment": "CASH", "groww_symbol": f"NSE-{sym}",
                                                   "start_time": f"{_ist(day, OPEN):%Y-%m-%d %H:%M:%S}", "end_time": f"{_ist(day, CLOSE):%Y-%m-%d %H:%M:%S}",
                                                   "candle_interval": "1minute"})  # fmt: skip
        except GrowwError as e:
            out["errors"].append(redact(f"{sym}: {e}"))
            continue
        out["rows"] += store_candles(conn, sym, _candles(p), {day})
        out["fetched"] += 1
    conn.commit()
    return out


def _ist(day: dt.date, t: dt.time) -> dt.datetime:
    return dt.datetime.combine(day, t, tzinfo=IST)


_KEPT = """NOT EXISTS (SELECT 1 FROM bars_1m_keep k WHERE k.market = b.market AND k.symbol = b.symbol AND k.day = (b.ts AT TIME ZONE 'Asia/Kolkata')::date)
           AND NOT EXISTS (SELECT 1 FROM catalyst_intraday_picks p WHERE p.market = b.market AND p.symbol = b.symbol
                           AND p.day = (b.ts AT TIME ZONE 'Asia/Kolkata')::date)"""


def prune_bars(conn, keep_days: int, now: dt.datetime) -> int:
    """Deletes bars older than `keep_days`, except the kept stock-days: bars_1m_keep (the catalyst day-1 history and its control) and
    catalyst_intraday_picks (the paper test's stocks). No drop_chunks: it would take the kept days with it."""
    cut = now - dt.timedelta(days=keep_days)
    n = conn.execute(f"DELETE FROM bars_1m b WHERE b.ts < %s AND {_KEPT}", (cut,)).rowcount
    conn.commit()
    return n


# ------------------------------------------------------------------ Data page
KINDS = ("live_data", "historical", "non_trading", "auth")


def feed_state(conn, now: dt.datetime, cfg: dict) -> dict:
    """The WebSocket feed: newest tick, how many stocks ticked in the last 2 minutes, stale during the session."""
    local = now.astimezone(IST)
    in_session = bool(OPEN <= local.time() < CLOSE and trades.sessions(conn, MARKET, local.date(), local.date()))
    try:
        last, fresh = conn.execute("SELECT max(ts), count(*) FILTER (WHERE ts >= %s) FROM live_ticks WHERE market = 'IN' AND source = 'groww-ws'",
                                   (now - dt.timedelta(minutes=2),)).fetchone()  # fmt: skip
    except Exception:  # noqa: BLE001 - before the migration
        conn.rollback()
        last, fresh = None, 0
    age = None if last is None else max(0.0, (now - last).total_seconds() / 60)
    limit = float(cfg["live"].get("feed_stale_min", 5))
    stale = bool(cfg["groww"].get("live") and in_session and (age is None or age > limit))
    if not cfg["groww"].get("live"):
        state = "off"
    elif not in_session:
        state = "market closed"
    else:
        state = "stale" if stale else "running"
    return {"state": state, "in_session": in_session, "last_tick": last.isoformat() if last else None,
            "age_min": None if age is None else round(age, 1), "fresh_stocks": int(fresh or 0), "stale": stale, "stale_after_min": limit}  # fmt: skip


def health(conn, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """Feed age, today's 1-minute bars, API usage per type against the rate limits, and the catalyst backfill's progress."""
    from . import history

    cfg = cfg or load_config()
    now = now or paper.now_utc()
    local = now.astimezone(IST)
    day0 = dt.datetime.combine(local.date(), dt.time(0, 0), tzinfo=IST)
    out: dict = {"live": bool(cfg["groww"].get("live")), "feed": feed_state(conn, now, cfg)}
    try:
        n_sym, last_bar, n_ticks, n_cand = conn.execute(
            "SELECT count(DISTINCT symbol), max(ts), count(*) FILTER (WHERE source = 'ticks'), count(*) FILTER (WHERE source = 'candles') "
            "FROM bars_1m WHERE market = 'IN' AND ts >= %s", (day0,)).fetchone()  # fmt: skip
        out["bars_today"] = {"stocks": int(n_sym or 0), "last": last_bar.isoformat() if last_bar else None, "from_feed": int(n_ticks or 0),
                             "candles": int(n_cand or 0)}  # fmt: skip
    except Exception:  # noqa: BLE001
        conn.rollback()
        out["bars_today"] = None
    lim = cfg.get("rate_limits", {})
    try:
        rows = conn.execute(
            "SELECT kind, sum(calls), sum(errors), sum(throttled), max(calls), sum(calls) FILTER (WHERE minute >= %s), "
            "max(minute) FROM groww_api_usage WHERE minute >= %s GROUP BY kind", (now - dt.timedelta(hours=1), day0)).fetchall()  # fmt: skip
    except Exception:  # noqa: BLE001 - before the migration
        conn.rollback()
        rows = []
    got = {r[0]: r for r in rows}
    usage = []
    for k in KINDS:
        r = got.get(k)
        per_min = int(lim.get(f"{k}_per_min") or 0)
        peak = int(r[4]) if r and r[4] is not None else 0
        usage.append({"kind": k, "per_sec": int(lim.get(f"{k}_per_sec") or 0), "per_min": per_min,
                      "per_day": int(lim.get(f"{k}_per_day") or 0) or None, "today": int(r[1]) if r else 0, "errors": int(r[2]) if r else 0,
                      "throttled": int(r[3]) if r else 0, "peak_min": peak, "peak_share": round(peak / per_min, 3) if per_min else None,
                      "last_hour": int(r[5] or 0) if r else 0, "last_call": r[6].isoformat() if r and r[6] else None})  # fmt: skip
    out["usage"] = usage
    out["backfill"] = history.progress(conn)
    return out


# ------------------------------------------------------------------ the dashboard's live views (read-only callers: nothing here writes)
_DAY_CACHE: dict[tuple[str, dt.date], tuple[dt.datetime, list]] = {}


def _session_day(conn, now: dt.datetime) -> dt.date | None:
    """Today when its session has started, else the last session before now (None when no session is stored)."""
    local = now.astimezone(IST)
    if local.time() >= OPEN and trades.sessions(conn, MARKET, local.date(), local.date()):
        return local.date()
    before = local.date() if local.time() < OPEN else local.date() + dt.timedelta(days=1)
    r = conn.execute("SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                     "WHERE i.market = 'IN' AND o.trade_date < %s AND o.trade_date >= %s", (before, before - dt.timedelta(days=45))).fetchone()  # fmt: skip
    return r[0] if r and r[0] else None


def _day_candles(sym: str, day: dt.date, now: dt.datetime, client: GrowwClient | None, cfg: dict) -> list[tuple]:
    """Groww's 1-minute candles of one IST session, kept in memory for `ltp_cache_s` (the web's connection is read-only, so nothing is written)."""
    hit = _DAY_CACHE.get((sym, day))
    if hit and (now - hit[0]).total_seconds() < float(cfg["live"].get("ltp_cache_s", 60)):
        return hit[1]
    start, end = _ist(day, OPEN), _ist(day, CLOSE)
    try:
        client = client or GrowwClient(cfg)
        gsym = cfg["live"].get("index_groww_symbol", "NSE-NIFTY") if sym == cfg["live"].get("index_symbol", "NIFTY") else f"NSE-{sym}"
        p = client.get("/historical/candles", {"exchange": "NSE", "segment": "CASH", "groww_symbol": gsym,
                                               "start_time": f"{start:%Y-%m-%d %H:%M:%S}", "end_time": f"{end:%Y-%m-%d %H:%M:%S}",
                                               "candle_interval": "1minute"})  # fmt: skip
        candles = [c for c in _candles(p) if c[0].astimezone(IST).date() == day]
    except GrowwError:
        candles = []
    _DAY_CACHE[(sym, day)] = (now, candles)
    return candles


def session_open(conn, symbol: str, day: dt.date, now: dt.datetime, *, client: GrowwClient | None = None, cfg: dict | None = None) -> float | None:
    """The real open of `day` for an NSE stock: the open of its 09:15 IST minute, from bars_1m, else from Groww's 1-minute candle (the in-memory day
    cache; no write). None before 09:16 IST or when the 09:15 minute is not known yet. Never a close-only price."""
    cfg = cfg or load_config()
    sym, t0 = symbol.upper(), _ist(day, OPEN)
    if now < t0 + dt.timedelta(minutes=1):
        return None
    r = conn.execute("SELECT open FROM bars_1m WHERE market = 'IN' AND symbol = %s AND ts = %s", (sym, t0)).fetchone()
    if r and r[0] is not None:
        return float(r[0])
    if not cfg["groww"].get("live"):
        return None
    for ts, o, *_ in _day_candles(sym, day, now, client, cfg):
        if ts == t0:
            return o
    return None


def intraday(conn, symbol: str, now: dt.datetime | None = None, *, client: GrowwClient | None = None, cfg: dict | None = None) -> dict | None:
    """One session of 1-minute prices for the Stock page's 1D chart, from Groww: the minutes the feed built (bars_1m), topped up with Groww's own
    1-minute candles when the day is not nearly complete (kept in memory for a minute: the web's connection is read-only), and the live tick as the
    last point. None when Groww live is off or has nothing, so the caller falls back to NSE."""
    cfg = cfg or load_config()
    if not cfg["groww"].get("live"):
        return None
    now = now or paper.now_utc()
    sym = symbol.upper()
    day = _session_day(conn, now)
    if day is None:
        return None
    start, end = _ist(day, OPEN), _ist(day, CLOSE)
    upto = min(now, end)
    rows = {ts: (float(c), int(v) if v is not None else None) for ts, c, v in conn.execute(
        "SELECT ts, close, volume FROM bars_1m WHERE market = 'IN' AND symbol = %s AND ts >= %s AND ts < %s ORDER BY ts", (sym, start, end))}  # fmt: skip
    expected = max(1, int((upto - start).total_seconds() // 60))
    if len(rows) < 0.8 * expected:
        candles = _day_candles(sym, day, now, client, cfg)
        for ts, _o, _h, _lo, c, v in candles:
            rows[ts] = (c, v)
    tick = conn.execute("SELECT price, ts FROM live_ticks WHERE market = 'IN' AND symbol = %s", (sym,)).fetchone()
    if tick and start <= tick[1] < end and (not rows or tick[1] >= max(rows) + dt.timedelta(minutes=1)):
        rows[tick[1].replace(second=0, microsecond=0)] = (float(tick[0]), None)
    if not rows:
        return None
    pts = [[ts.astimezone(IST).strftime("%H:%M"), c, v] for ts, (c, v) in sorted(rows.items())]
    return {"source": "Groww", "date": day.isoformat(), "tz": "IST", "points": pts,
            "note": "1-minute prices from Groww" + (" up to the live price" if day == now.astimezone(IST).date() and now < end else "")}


def index_live(conn, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """The feed's state and NIFTY 50 now against its previous session's last minute (both from what the feed stored)."""
    cfg = cfg or load_config()
    now = now or paper.now_utc()
    st = feed_state(conn, now, cfg)
    out: dict = {"live": bool(cfg["groww"].get("live")), "feed": st, "index": None}
    if not out["live"]:
        return out
    name = cfg["live"].get("index_symbol", "NIFTY")
    try:
        t = conn.execute("SELECT price, ts FROM live_ticks WHERE market = 'IN' AND symbol = %s", (name,)).fetchone()
        day0 = dt.datetime.combine(now.astimezone(IST).date(), dt.time(0, 0), tzinfo=IST)
        prev = conn.execute("SELECT close, ts FROM bars_1m WHERE market = 'IN' AND symbol = %s AND ts < %s ORDER BY ts DESC LIMIT 1", (name, day0)).fetchone()
    except Exception:  # noqa: BLE001 - before the migrations
        conn.rollback()
        return out
    if t:
        px, ts = float(t[0]), t[1]
        pc = float(prev[0]) if prev else None
        out["index"] = {"name": "NIFTY 50" if name == "NIFTY" else name, "price": px, "as_of": ts.isoformat(),
                        "age_min": round(max(0.0, (now - ts).total_seconds() / 60), 1),
                        "prev_close": pc, "chg": (px / pc - 1) if pc else None}  # fmt: skip
    try:
        out["indices"] = _indices(conn, now, cfg)
        out["session"] = (_session_day(conn, now) or now.astimezone(IST).date()).isoformat()
    except Exception:  # noqa: BLE001 - the tile and the sidebar must keep working
        conn.rollback()
        out["indices"] = []
    return out


def _indices(conn, now: dt.datetime, cfg: dict) -> list[dict]:
    """Each index of the feed: latest price, change on the previous session's last minute, and the session's minute line [[HH:MM, price]]
    (today's bars while the session runs, else the last session's). Indices with no data are left out."""
    day = _session_day(conn, now)
    if day is None:
        return []
    start, end = _ist(day, OPEN), _ist(day, CLOSE)
    day0 = dt.datetime.combine(day, dt.time(0, 0), tzinfo=IST)
    names = index_map(cfg)
    syms = list(names.values())
    bars: dict[str, list] = {}
    for sym, ts, c in conn.execute("SELECT symbol, ts, close FROM bars_1m WHERE market = 'IN' AND symbol = ANY(%s) AND ts >= %s AND ts < %s ORDER BY ts", (syms, start, end)):
        bars.setdefault(sym, []).append((ts, float(c)))
    prev = {sym: float(c) for sym, c in conn.execute(
        "SELECT DISTINCT ON (symbol) symbol, close FROM bars_1m WHERE market = 'IN' AND symbol = ANY(%s) AND ts < %s ORDER BY symbol, ts DESC", (syms, day0))}  # fmt: skip
    ticks = {sym: (float(p), ts) for sym, p, ts in conn.execute("SELECT symbol, price, ts FROM live_ticks WHERE market = 'IN' AND symbol = ANY(%s)", (syms,))}
    out = []
    for name, sym in names.items():
        pts = bars.get(sym, [])
        last = pts[-1] if pts else None
        tk = ticks.get(sym)
        if tk and start <= tk[1] < end and (last is None or tk[1] >= last[0] + dt.timedelta(minutes=1)):
            pts = [*pts, (tk[1].replace(second=0, microsecond=0), tk[0])]
        if not pts:
            continue
        ts, px = pts[-1]
        pc = prev.get(sym)
        if tk and start <= tk[1] < end:
            ts, px = max(tk[1], ts), tk[0] if tk[1] >= ts else px
        out.append({"name": name, "symbol": sym, "price": px, "chg": (px / pc - 1) if pc else None, "prev_close": pc,
                    "age_min": round(max(0.0, (now - ts).total_seconds() / 60), 1),
                    "points": [[t.astimezone(IST).strftime("%H:%M"), c] for t, c in pts]})  # fmt: skip
    return out


def movers_in(conn, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """Markets page: top 10 gainers and losers and the up / down / flat breadth of the subscribed stocks, from ticks no older than 5 minutes
    against the previous close. Outside the session nothing is read from the feed: the last session's movers from ohlcv_daily ("close")."""
    cfg = cfg or load_config()
    now = now or paper.now_utc()
    st = feed_state(conn, now, cfg)
    base = {"market": "IN", "in_session": st["in_session"], "feed": st["state"]}
    if not (cfg["groww"].get("live") and st["in_session"]):
        return {**base, **movers.last_session(conn, MARKET, movers.universe(conn, "IN_LIQ", 500))}
    today = now.astimezone(IST).date()
    index = cfg["live"].get("index_symbol", "NIFTY")
    ticks = {s: float(p) for s, p in conn.execute("SELECT symbol, price FROM live_ticks WHERE market = 'IN' AND symbol <> %s AND ts >= %s",
                                                  (index, now - dt.timedelta(minutes=MOVER_MAX_AGE_MIN)))}  # fmt: skip
    prev = movers.prev_closes(conn, MARKET, list(ticks), today)
    res = movers.rank([{"symbol": s, "price": p, "prev": prev.get(s)} for s, p in ticks.items()])
    shown = [r["symbol"] for r in res["gainers"] + res["losers"]]
    if shown:
        day0 = dt.datetime.combine(today, dt.time(0, 0), tzinfo=IST)
        vol = {s: int(v) for s, v in conn.execute("SELECT symbol, sum(volume) FROM bars_1m WHERE market = 'IN' AND symbol = ANY(%s) AND ts >= %s GROUP BY symbol",
                                                  (shown, day0))}  # fmt: skip
        avg = movers.avg_volumes(conn, MARKET, shown, today)
        for r in res["gainers"] + res["losers"]:
            if vol.get(r["symbol"]) and avg.get(r["symbol"]):
                r["vol_ratio"] = round(vol[r["symbol"]] / avg[r["symbol"]], 2)  # the day so far against a whole day's average
    return {**base, "source": "live", "as_of": now.isoformat(timespec="seconds"), **res}
