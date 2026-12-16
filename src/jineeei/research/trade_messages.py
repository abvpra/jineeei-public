"""Telegram messages for Trades: the nightly summary, the buy-day list (evening before), the morning reminders and the
intraday watch. All plain text, all through notify.send (which only logs when no bot is set up). A mute setting on the
account silences everything. Nothing here may raise into the job it rides on: every public function catches and logs."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging

from .. import notify
from . import lanes, paper, resolver, trade_advice, trades

log = logging.getLogger(__name__)
RULE = {
    "stop": "Stop hit", "disaster": "Disaster stop", "trail": "Trailing stop", "t1": "Take some profit", "exhaustion": "Move looks tired",
    "news_shock": "Bad news", "verdict_red": "Evaluator turned red", "results_risk": "Results due", "dead_money": "Dead money", "max_hold": "Held too long",
}  # fmt: skip
SOON_SESSIONS = 2  # "results soon" = within this many sessions


def px(v: float | None, market: str) -> str:
    if v is None:
        return "—"
    return f"₹{v:,.2f}" if market == "IN" else f"${v:,.2f}"


def pct(v: float | None, d: int = 1) -> str:
    return "—" if v is None else f"{v * 100:+.{d}f}%"


def day(d: dt.date | str | None) -> str:
    if d is None:
        return "—"
    d = dt.date.fromisoformat(d) if isinstance(d, str) else d
    return f"{d:%a %d %b}"


def _muted(conn, market: str) -> bool:
    a = trades.get_account(conn, market)
    return a is None or bool(a["settings"].get("mute"))


def _send(text: str) -> bool:
    try:
        return notify.send(text)
    except Exception:
        log.exception("trades message failed")
        return False


def results_soon(conn, market: str, card: dict, last: dt.date) -> str | None:
    nr = card.get("next_results")
    if not nr:
        return None
    nr = dt.date.fromisoformat(nr)
    n = len(trades.sessions(conn, market, last + dt.timedelta(days=1), nr))
    if n <= SOON_SESSIONS:
        return f"results {day(nr)}" + (" (next session)" if n <= 1 else f" (in {n} sessions)")
    return None


def _levels_line(c: dict, market: str) -> str:
    lad = c.get("ladder") or {}
    bits = []
    if lad.get("stop") is not None:
        bits.append(f"stop {px(lad['stop'], market)}")
    if lad.get("trail") is not None and (lad.get("stop") is None or lad["trail"] > lad["stop"]):
        bits.append(f"trail {px(lad['trail'], market)}")
    if lad.get("t1") is not None and not lad.get("t1_hit"):
        bits.append(f"T1 {px(lad['t1'], market)}")
    return " · ".join(bits)


# ----------------------------------------------------------------------------- nightly
def nightly_text(conn, market: str, out: dict) -> str:
    """The after-close summary: account, sell advice, each open trade and holding, results soon, anything that failed."""
    paper.float_numeric(conn)
    last = paper.last_session(conn, market)
    summ = trades.summary(conn, market)
    cards = trade_advice.position_cards(conn, market)
    lines = [f"📊 Trades {market} — {day(last)} close"]
    if summ["value"] is not None:
        lines.append(f"Account {px(summ['value'], market)} ({pct(summ['day_change'], 2)} today, {pct(summ['twr'])} since the start) · "
                     f"cash {px(summ['cash'], market)} · {summ['slots']['used']} of {summ['slots']['total']} slots")  # fmt: skip
    if summ["guardrail"].get("paused"):
        lines.append(
            "⛔ New buying is paused (the account is far below what was put in). Exits continue."
        )
    orders = [o for o in trades.limit_orders(conn, market) if o["state"] == "cancel"]
    if orders:  # the approved entry plan: a limit that was not filled by its last day
        lines.append("")
        lines.append("Limit orders to cancel:")
        lines.extend(f"• {o['text']}" for o in orders)
    sells = [c for c in (*cards["trades"], *cards["holdings"]) if c["decision"]["action"] == "SELL"]
    if sells:
        lines.append("")
        lines.append("Sell advice waiting:")
        for c in sells[:8]:
            lines.append(f"• {c['symbol']} — {c['decision']['line']}")
            lines.append(f"   {c['decision']['why']}")
        if len(sells) > 8:
            lines.append(f"  … and {len(sells) - 8} more on the Trades page")
    else:
        lines.append("")
        lines.append("No sell advice tonight.")
    if cards["trades"]:
        lines.append("")
        lines.append("Open trades:")
        for c in cards["trades"]:
            soon = results_soon(conn, market, c, last)
            lines.append(
                f"• {c['symbol']} {px(c['close'], market)} ({pct(c['pnl_pct'])}) day {c['day'] or '—'} · {c['decision']['line']}"
                + (f" · {soon}" if soon else "")
            )
    if cards["holdings"]:
        lines.append("")
        lines.append("Existing holdings:")
        for c in cards["holdings"]:
            lt = (
                f" · long-term in {c['long_term_in_days']} d"
                if c.get("long_term_in_days") and c["long_term_in_days"] > 0
                else ""
            )
            soon = results_soon(conn, market, c, last)
            lines.append(
                f"• {c['symbol']} {px(c['close'], market)} ({pct(c['pnl_pct'])}) {c['decision']['line']}{lt}"
                + (f" · {soon}" if soon else "")
            )
    bd = out.get("buy_day")
    if isinstance(bd, dict) and bd.get("buy_session"):
        lines += [
            "",
            f"Next buy day: {day(bd['buy_session'])} — the list follows in the next message."
            if bd.get("ok", True)
            else f"Next buy day {day(bd['buy_session'])}: no list ({bd.get('reason')}).",
        ]
    errs = out.get("errors")
    if errs:
        lines += [
            "",
            "⚠ Problems in tonight's trades step: "
            + "; ".join(f"{k}: {v}" for k, v in errs.items()),
        ]
    return "\n".join(lines)


def buy_day_text(conn, market: str, bd: dict, *, reminder: bool = False) -> str:
    """The frozen list for a buy day, as sent the evening before (and again as the morning reminder)."""
    top = bd.get("top") or []
    tz = "IST" if market == "IN" else "New York time"
    head = (
        f"🛒 Buy day TODAY ({day(bd['buy_session'])})"
        if reminder
        else f"🛒 Buy day {day(bd['buy_session'])}"
    ) + f" — list frozen from the {day(bd['signal_date'])} close"
    acct = trades.get_account(conn, market)
    want = int(acct["settings"]["buys"]) if acct else 3
    allowed = lanes.allowed_statuses(acct["settings"] if acct else None)
    ranked = [c for c in top if not c.get("wildcard")]
    locks = f"The list locks at the open ({bd['locked_at'].astimezone(paper_tz(market)):%H:%M} {tz})."
    if len(ranked) < want:  # focus plan: say so instead of filling the list up with untested picks
        short = (
            f"Only {len(ranked)} of the Recommended picks qualify (lanes allowed: {', '.join(allowed)}; stage Late is never bought), "
            f"fewer than the {want} a buy day takes, so the list is not filled up with untested picks. "
            f"Buy up to {bd['buys']} · {bd['free_slots']} free slot(s). {locks}"
        )
        lines = [head, short]
    else:
        lines = [head, f"Buy up to {bd['buys']} of these {len(top)}{' (★ = the new-listing wildcard, an untested lane)' if any(c.get('wildcard') for c in top) else ''} · {bd['free_slots']} free slot(s). {locks}"]  # fmt: skip
    dw = (bd.get("run_info") or {}).get("driver_warning")
    if dw:  # Recommended fix 3: most of the top 5 are there for one reason, volatility
        lines.append(f"⚠ {dw['text'][0].upper() + dw['text'][1:]}. Volatile stocks are easy for a model to find and have not beaten plain picks of volatile stocks on their own.")
    for c in top:
        ev = c.get("evaluator")
        mark = f" · mark {round(ev['mark'])}" if ev else ""
        lines.append(
            f"{'★ new listing' if c.get('wildcard') else str(c['top_rank']) + '.'} {c['symbol']} {px(c['close'], market)} × {c['qty']:g}{mark} · stop {px(c.get('stop'), market)}"
            + (f" · {c['warning']}" if c.get("warning") else "")
        )
        if c.get("lanes"):
            best = [i["label"] for i in c["lanes"]["items"] if i["status"] == c["lanes"]["status"]]
            lines.append(f"   Lane: {lanes.STATUS_LABEL[c['lanes']['status']]} · {', '.join(best)[:80]}")
        d = c.get("decision") or resolver.resolve_candidate(c)
        lines.append(f"   {d['line']}")
        lines.append(f"   {d['why']}")
    if not top:
        lines.append("No eligible stock today.")
    off = {k: sum(1 for c in bd.get("candidates") or [] if c.get("excluded_kind") == k) for k in ("lane", "stage")}
    if off["lane"] or off["stage"]:
        bits = ([f"{off['lane']} in lanes that are not allowed (research, paper-shadowed)"] if off["lane"] else []) + \
               ([f"{off['stage']} Late, Falling or of unknown stage"] if off["stage"] else [])  # fmt: skip
        lines.append(f"Left out: {', '.join(bits)}. The Buy-day screen lists them with the reason.")
    ch = bd.get("current_choice")
    lines.append("")
    lines.append(
        f"You chose: {', '.join(ch['symbols']) or 'nothing'}."
        if ch
        else "Choose on the Trades page (Buy-day screen), then enter your fills."
    )
    return "\n".join(lines)


def paper_tz(market: str):
    from zoneinfo import ZoneInfo

    return ZoneInfo(paper.OPENS[market][0])


def _fp(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode()).hexdigest()[:10]


def nightly(conn, market: str, out: dict, *, now: dt.datetime | None = None) -> dict:
    """Called at the end of the trades step. Sends the summary and, if a buy day was built, its list."""
    res: dict = {"sent": []}
    try:
        if _muted(conn, market):
            return res | {"muted": True}
        # processing runs twice a day: an identical message is sent once (the alert table remembers its fingerprint)
        text, last = nightly_text(conn, market, out), paper.last_session(conn, market)
        if (
            last
            and _claim(conn, market, last, "NIGHTLY", "summary-" + _fp(text), {})
            and _send(text)
        ):
            res["sent"].append("nightly")
        bd = out.get("buy_day")
        if isinstance(bd, dict) and bd.get("id") and bd.get("buy_session"):
            text = buy_day_text(conn, market, bd)
            if _claim(conn, market, bd["buy_session"], "BUYDAY", "list-" + _fp(text), {}) and _send(
                text
            ):
                res["sent"].append("buy_day")
    except Exception as e:
        log.exception("trades nightly message failed")
        res["error"] = f"{type(e).__name__}: {e}"[:200]
        conn.rollback()
    return res


# ----------------------------------------------------------------------------- morning
def morning(conn, market: str, *, now: dt.datetime | None = None) -> dict:
    """Before the open: today's buy day (with the list again) and any sell advice still waiting. Nothing to say → no message."""
    res: dict = {"sent": []}
    try:
        if _muted(conn, market):
            return res | {"muted": True}
        now = now or paper.now_utc()
        today = trades.local_date(market, now)
        if not trades.sessions(conn, market, today, today):
            return res | {"closed": True}
        bd = trades.current_buy_day(conn, market, now)
        if (
            bd
            and bd["buy_session"] == today
            and _send(buy_day_text(conn, market, bd, reminder=True))
        ):
            res["sent"].append("buy_day")
        cards = trade_advice.position_cards(conn, market)
        adv = [c for c in (*cards["trades"], *cards["holdings"]) if c["decision"]["action"] == "SELL"]
        if adv:
            lines = [f"⏰ Trades {market} — sell advice waiting before the open:"]
            for c in adv[:8]:
                lines.append(f"• {c['symbol']} — {c['decision']['line']}")
                lines.append(f"   {c['decision']['why']}")
            if _send("\n".join(lines)):
                res["sent"].append("advice")
    except Exception as e:
        log.exception("trades morning message failed")
        res["error"] = f"{type(e).__name__}: {e}"[:200]
        conn.rollback()
    return res


# ----------------------------------------------------------------------------- watch
def _claim(conn, market: str, d: dt.date, symbol: str, kind: str, detail: dict) -> bool:
    """One alert per stock per level per day: the first caller inserts the row and wins."""
    r = conn.execute(
        "INSERT INTO trade_alerts (market, alert_date, symbol, kind, sent, detail) VALUES (%s,%s,%s,%s,TRUE,%s::jsonb) "
        "ON CONFLICT (market, alert_date, symbol, kind) DO NOTHING RETURNING id", (market, d, symbol, kind, json.dumps(detail, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return r is not None


def _had(conn, market: str, d: dt.date, symbol: str, kind: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM trade_alerts WHERE market = %s AND alert_date = %s AND symbol = %s AND kind = %s", (market, d, symbol, kind)).fetchone() is not None  # fmt: skip


def watch(conn, market: str, *, now: dt.datetime | None = None) -> dict:
    """Every 15 minutes while the market is open: compare live prices (India: NSE; US: Alpaca IEX, 15+ min late where IEX has no print) with each open trade's and
    holding's levels. One alert per stock per level per day; 'back above the stop' at most once. Stale (close-only) prices
    never alert. Returns what it did; never raises."""
    res: dict = {"alerts": []}
    try:
        from ..web import trades_service

        paper.float_numeric(conn)
        now = now or paper.now_utc()
        if trades.get_account(conn, market) is None:
            return res | {"skipped": "no account"}
        hrs = trades_service.market_hours(conn, market, now)
        if not hrs["open"]:
            return res | {"closed": True}
        muted = _muted(conn, market)
        cards = trade_advice.position_cards(conn, market)
        items = [*cards["trades"], *cards["holdings"]]
        if not items:
            return res
        today = trades.local_date(market, now)
        live = trades_service.prices(conn, market, [c["symbol"] for c in items], now)["prices"]
        for c in items:
            p = live.get(c["symbol"]) or {}
            if p.get("source") in (None, "close") or p.get("price") is None:
                continue
            price, lad, sym = p["price"], c.get("ladder") or {}, c["symbol"]
            tag = f"{p['label']}"
            who = "your existing holding" if c["kind"] == "holding" else "your trade"
            todo: list[tuple[str, str]] = []
            stop = lad.get("stop")
            trail = lad.get("trail")
            if trail is not None and price <= trail and (stop is None or trail >= stop):
                todo.append(
                    (
                        "trail",
                        f"{sym} ({who}) is at {px(price, market)} [{tag}], under the trailing stop {px(trail, market)}. The sell advice is confirmed at the close; act now only if you want to.",
                    )
                )
            elif stop is not None and price <= stop:
                todo.append(
                    (
                        "stop",
                        f"{sym} ({who}) is at {px(price, market)} [{tag}], under the stop {px(stop, market)}. The sell advice is confirmed at the close; act now only if you want to.",
                    )
                )
            if lad.get("disaster") is not None and price <= lad["disaster"]:
                todo.append(
                    (
                        "disaster",
                        f"🚨 {sym} ({who}) is at {px(price, market)} [{tag}], under the disaster stop {px(lad['disaster'], market)}.",
                    )
                )
            if lad.get("t1") is not None and not lad.get("t1_hit") and price >= lad["t1"]:
                todo.append(
                    (
                        "t1",
                        f"🎯 {sym} ({who}) is at {px(price, market)} [{tag}], at the first target {px(lad['t1'], market)}. The plan takes some profit here.",
                    )
                )
            floor = max([x for x in (stop, trail) if x is not None], default=None)
            if (
                floor is not None
                and price > floor
                and (
                    _had(conn, market, today, sym, "stop")
                    or _had(conn, market, today, sym, "trail")
                )
            ):
                todo.append(
                    (
                        "back_over",
                        f"↩ {sym} is back above the stop at {px(price, market)} [{tag}] (stop {px(floor, market)}).",
                    )
                )
            for kind, text in todo:
                if (
                    _claim(conn, market, today, sym, kind, {"price": price, "label": tag})
                    and not muted
                    and _send(f"⚠ Trades {market}: {text}")
                ):
                    res["alerts"].append(f"{sym}:{kind}")
    except Exception as e:
        log.exception("trades watch failed")
        res["error"] = f"{type(e).__name__}: {e}"[:200]
        with contextlib.suppress(Exception):
            conn.rollback()
    return res
