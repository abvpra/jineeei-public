"""Live Telegram alerts while the market is open (called at the end of the 1-minute `manager-watch`; messages only, no orders).

Three checks on live prices, for the stocks held in My Book and Trades and today's frozen catalyst list:
  move3   a holding is ±3% today against its last close
  high52 / low52   a holding makes a new 52-week (252-session) high or low
  orb     a Tomorrow's-catalysts stock (India) trades above the high of its first 15 minutes, after the range closes
Each kind fires at most once per stock per day (live_alerts_sent), only inside the session, and only if it is not muted (config/alerts.toml,
overridden by the Data page's live_alert_mutes). Sent through notifier.get().send(text, "live"). `run` never raises: it can never break the fills."""

from __future__ import annotations

import datetime as dt
import logging
import tomllib

from ..config import CONFIG_DIR
from ..manager import notifier, panel
from . import trades

log = logging.getLogger("jineeei.live_alerts")
KINDS = ("move3", "high52", "low52", "orb")
LABELS = {"move3": "Holding moves 3% today", "high52": "Holding at a new 52-week high", "low52": "Holding at a new 52-week low",
          "orb": "Catalyst stock breaks its first-15-minute high (India)"}  # fmt: skip
CUR = {"IN": "₹", "US": "$"}


def load_config() -> dict:
    with open(CONFIG_DIR / "alerts.toml", "rb") as f:
        return tomllib.load(f)


def muted_kinds(conn, cfg: dict | None = None) -> set[str]:
    """Muted kinds: the config's, each overridden by the Data page's row."""
    cfg = cfg or load_config()
    out = {k for k in KINDS if cfg.get("mute", {}).get(k)}
    for kind, muted in conn.execute("SELECT kind, muted FROM live_alert_mutes"):
        out.add(kind) if muted else out.discard(kind)
    return out


def set_mute(conn, kind: str, muted: bool, by: str = "owner") -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown alert kind {kind!r}")
    conn.execute("INSERT INTO live_alert_mutes (kind, muted, changed_by) VALUES (%s, %s, %s) "
                 "ON CONFLICT (kind) DO UPDATE SET muted = EXCLUDED.muted, changed_at = now(), changed_by = EXCLUDED.changed_by", (kind, bool(muted), by))  # fmt: skip
    conn.execute("INSERT INTO live_alert_mute_log (kind, muted, changed_by) VALUES (%s, %s, %s)", (kind, bool(muted), by))
    return {"kind": kind, "muted": bool(muted)}


def settings(conn, cfg: dict | None = None) -> list[dict]:
    """The Data page's rows: each kind, its label, whether it is muted, and today's count."""
    cfg = cfg or load_config()
    muted = muted_kinds(conn, cfg)
    sent = dict(conn.execute("SELECT kind, count(*) FROM live_alerts_sent WHERE sent_at >= now() - interval '1 day' GROUP BY kind"))
    return [{"kind": k, "label": LABELS[k], "muted": k in muted, "sent_24h": int(sent.get(k, 0))} for k in KINDS]


def _px(v: float, market: str) -> str:
    return f"{CUR[market]}{v:,.0f}" if v >= 1000 else f"{CUR[market]}{v:,.2f}"


def _held(conn, market: str) -> dict[str, list[str]]:
    """{symbol: ['My Book', 'Trades']}: where each held stock is held."""
    out: dict[str, list[str]] = {}
    for (s,) in conn.execute("SELECT symbol FROM holdings_existing WHERE market = %s AND active", (market,)):
        out.setdefault(s, []).append("My Book")
    acct = trades.get_account(conn, market)
    if acct:
        for (s,) in conn.execute("SELECT symbol FROM trades WHERE account_id = %s AND status = 'open'", (acct["id"],)):
            out.setdefault(s, []).append("Trades")
    return out


def _claim(conn, market: str, day: dt.date, symbol: str, kind: str, detail: str) -> bool:
    """True once per (market, day, symbol, kind): the primary key is the guard."""
    r = conn.execute("INSERT INTO live_alerts_sent (market, day, symbol, kind, detail) VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING 1",
                     (market, day, symbol, kind, detail)).fetchone()  # fmt: skip
    return bool(r)


def _opening_high(conn, day: dt.date, symbol: str, minutes: int) -> float | None:
    from ..groww import live as glive

    t0 = dt.datetime.combine(day, glive.OPEN, tzinfo=glive.IST)
    r = conn.execute("SELECT max(high) FROM bars_1m WHERE market = 'IN' AND symbol = %s AND ts >= %s AND ts < %s",
                     (symbol, t0, t0 + dt.timedelta(minutes=minutes))).fetchone()  # fmt: skip
    return float(r[0]) if r and r[0] is not None else None


def run(conn, market: str, now: dt.datetime | None = None, cfg: dict | None = None, prices: dict | None = None) -> dict:
    """The alerts due now: {'sent': [...texts], 'quiet': True outside the session}. Never raises."""
    try:
        return _run(conn, market, now, cfg, prices)
    except Exception as e:  # noqa: BLE001 - the alerts must never break manager-watch's fills
        log.warning("live alerts failed", exc_info=True)
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            pass
        return {"sent": [], "error": f"{type(e).__name__}: {e}"[:200]}


def _run(conn, market: str, now, cfg, prices) -> dict:
    from ..web import trades_service

    cfg = cfg or load_config()
    now = now or dt.datetime.now(dt.UTC)
    if not trades_service.market_hours(conn, market, now)["open"]:
        return {"sent": [], "quiet": True}
    muted = muted_kinds(conn, cfg)
    if len(muted) == len(KINDS):
        return {"sent": [], "muted": sorted(muted)}
    from ..manager import accounting as A

    day = A.local_today(market, now)
    held = _held(conn, market)
    orb_syms: list[str] = []
    if market == "IN" and "orb" not in muted:
        from . import catalyst_intraday

        orb_syms = catalyst_intraday.frozen_symbols(conn, day)
    want = sorted(set(held) | set(orb_syms))
    if not want:
        return {"sent": []}
    if prices is None:
        prices = trades_service.prices(conn, market, want, now)["prices"]
    max_age = float(cfg.get("max_age_min", 10))
    live = {s: p for s, p in prices.items() if p.get("price") is not None and p.get("source") not in (None, "close")
            and p.get("age_min") is not None and p["age_min"] <= max_age}  # fmt: skip
    rng = panel.range_252(conn, market, [s for s in held if s in live]) if {"high52", "low52"} - muted else {}
    msgs: list[tuple[str, str, str]] = []  # (symbol, kind, text)
    for sym, where in held.items():
        p = live.get(sym)
        if not p:
            continue
        px, close = float(p["price"]), p.get("close")
        tag = f" · held in {' + '.join(where)}"
        if "move3" not in muted and close:
            chg = px / float(close) - 1
            if abs(chg) >= float(cfg.get("move_pct", 0.03)):
                msgs.append((sym, "move3", f"{sym} {chg:+.1%} today ({_px(px, market)} vs {_px(float(close), market)}){tag}"))
        lohi = rng.get(sym)
        if lohi:
            lo, hi = lohi
            if "high52" not in muted and px > hi:
                msgs.append((sym, "high52", f"{sym} new 52-week high {_px(px, market)} (was {_px(hi, market)}){tag}"))
            if "low52" not in muted and px < lo:
                msgs.append((sym, "low52", f"{sym} new 52-week low {_px(px, market)} (was {_px(lo, market)}){tag}"))
    if orb_syms:
        from ..groww import live as glive

        minutes = int(cfg.get("orb_minutes", 15))
        if now.astimezone(glive.IST) >= dt.datetime.combine(day, glive.OPEN, tzinfo=glive.IST) + dt.timedelta(minutes=minutes):
            for sym in orb_syms:
                p = live.get(sym)
                hi = _opening_high(conn, day, sym, minutes) if p else None
                if hi and float(p["price"]) > hi:
                    msgs.append((sym, "orb", f"{sym} above its first-{minutes}-minute high {_px(hi, market)}: now {_px(float(p['price']), market)} · today's catalyst list"))
    sent: list[str] = []
    for sym, kind, text in msgs:
        if _claim(conn, market, day, sym, kind, text):
            conn.commit()  # the claim is kept even if the send fails: at most once a day
            notifier.get().send(text, "live")
            sent.append(text)
    return {"sent": sent}
