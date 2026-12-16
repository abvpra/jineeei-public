"""The execution engine (TASK 3): deterministic, paper only, no broker. It turns the orders the guard accepted into fills, runs the exits of every plan,
credits dividends and adjusts for splits, and writes the ledger. The model is never asked for a price: every price is a stored daily bar or, in the
15-minute watch while the live feed is on, a live print.

Order states: accepted (waiting for its session) -> pending (its session has come; a buy's cash is reserved) -> filled | expired | cancelled |
rejected_at_fill (state_reason says why).
  * "open" = the open of the first session after the order was accepted. Limit buy: fills when the day's low is at or under the limit, at min(open,
    limit); limit sell: when the high is at or over it, at max(open, limit). `valid_days` sessions from the first one, then it expires.
  * Fill order = acceptance order. A buy that finds less cash than it reserved is reduced to what cash allows (at least one share in India,
    $10 in the US), else rejected_at_fill. India whole shares; US fractional to 4 decimals.
  * Exits come from the plan set at entry (and never need the model): on each session's bar, a gap through a level fills at the open; else the stop
    (low <= stop) fills at the stop, and if the stop and the target were both touched in one day the STOP wins; else the target (high >= target) fills at the
    target; else the max hold (calendar days since the first fill) sells at that close. A thesis plan has no price stop.
  * Splits and bonuses (stored factor) multiply the units by 1/factor and the plan levels by factor; cash dividends are credited on the ex-date to the
    units held before it (India: the amount in the stored subject, "Rs 5 Per Share"; the US feed stores no amount, so none is credited and the account
    says so in its warnings).
Everything is idempotent: `processed_to` marks the last session settled, and a dividend or split is posted once per stock per day."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import re
from zoneinfo import ZoneInfo

from ..research import paper
from . import accounting as A
from . import alerts
from . import config as mcfg

log = logging.getLogger(__name__)
SOURCES_OK = ("bar", "live")


def _j(x) -> str:
    return json.dumps(x, default=str, allow_nan=False)


# ----------------------------------------------------------------------------- one writer per market
LOCK_KEY = {"IN": 6800001, "US": 6800002}


@contextlib.contextmanager
def market_lock(conn, market: str, wait: bool = True):
    """A session-level advisory lock per market, so the nightly settle and the 15-minute watch never fill the same order twice. Yields True when held;
    with wait=False a busy lock yields False at once (the watch then skips this run: the settle is already doing the work)."""
    key = LOCK_KEY[market]
    conn.commit()
    if wait:
        conn.execute("SELECT pg_advisory_lock(%s)", (key,))
        got = True
    else:
        got = bool(conn.execute("SELECT pg_try_advisory_lock(%s)", (key,)).fetchone()[0])
    conn.commit()
    try:
        yield got
    finally:
        try:
            conn.rollback()
            if got:
                conn.execute("SELECT pg_advisory_unlock(%s)", (key,))
                conn.commit()
        except Exception:
            log.warning("manager lock release failed", exc_info=True)


# ----------------------------------------------------------------------------- calendar
def sessions(conn, market: str, start: dt.date, end: dt.date) -> list[dt.date]:
    from ..calendars import expected_sessions

    return expected_sessions(conn, market, start, end)


def eligible_from(conn, market: str, at: dt.datetime | None = None) -> dt.date:
    """The first session whose OPEN is after `at`: an order accepted before the open fills at that day's open; one accepted later waits for the next."""
    at = at or dt.datetime.now(dt.UTC)
    day = at.astimezone(ZoneInfo(A.TZ[market])).date()
    for s in sessions(conn, market, day, day + dt.timedelta(days=14)):
        if paper.opens_at(market, s) > at:
            return s
    raise RuntimeError("no session in the next 14 days")


def expiry_day(conn, market: str, first: dt.date, valid_days: int) -> dt.date:
    s = sessions(conn, market, first, first + dt.timedelta(days=max(14, valid_days * 3)))
    return s[min(valid_days, len(s)) - 1]


# ----------------------------------------------------------------------------- bars
def bars_on(conn, market: str, symbols: list[str], day: dt.date) -> dict[str, dict]:
    """{symbol: {open, high, low, close}} of the stored daily bar on `day` (open/high/low default to the close when the source left them out)."""
    if not symbols:
        return {}
    paper.float_numeric(conn)
    rows = conn.execute("SELECT DISTINCT ON (i.symbol) i.symbol, o.open, o.high, o.low, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                        "WHERE i.market = %s AND i.symbol = ANY(%s) AND o.trade_date = %s AND o.close IS NOT NULL ORDER BY i.symbol, (i.series = 'EQ') DESC", (market, list(symbols), day)).fetchall()
    out = {}
    for sym, o, h, low, c in rows:
        o = o if o is not None else c
        out[sym] = {"open": float(o), "high": float(h if h is not None else max(o, c)), "low": float(low if low is not None else min(o, c)), "close": float(c)}
    return out


# ----------------------------------------------------------------------------- accepting orders (called by the orders endpoint)
def live_plan(conn, account_id: int, symbol: str) -> dict | None:
    for p in A.plans_open(conn, account_id):
        if p["symbol"] == symbol:
            return p
    return None


def _limit_px(side: str, entry: dict, ref: float | None) -> float | None:
    """A limit order's price: the reference close moved by the percent (down for a buy, up for a sell); with no percent, the reference close itself."""
    if entry.get("type") != "limit" or ref is None:
        return None
    if side == "buy":
        pct = entry.get("below_pct")
        return round(ref * (1 - pct / 100), 4) if pct else round(ref, 4)
    pct = entry.get("above_pct")
    return round(ref * (1 + pct / 100), 4) if pct else round(ref, 4)


def add_exec_order(conn, acct_id: int, market: str, origin: str, symbol: str, side: str, *, money: float | None, full: bool = False, entry: dict | None = None, ref_px: float | None = None,
                   plan: dict | None = None, source_order: int | None = None, run_id: int | None = None, copy_of: int | None = None, reason: str | None = None,
                   exit_reason: str | None = None, now: dt.datetime | None = None, pair_id: int | None = None) -> int:
    entry = entry or {"type": "open"}
    first = eligible_from(conn, market, now)
    vd = int(entry.get("valid_days") or 1) if entry["type"] == "limit" else 1
    oid = conn.execute(
        "INSERT INTO manager_exec_orders (account_id, origin, source_order, copy_of, run_id, symbol, side, entry_type, limit_pct, ref_px, limit_px, valid_days, money, sell_all, plan, "
        "state, eligible_from, expires_on, reason, exit_reason, accepted_at, pair_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, 'accepted', %s, %s, %s, %s, %s, %s) RETURNING id",
        (acct_id, origin, source_order, copy_of, run_id, symbol, side, entry["type"], entry.get("below_pct") if side == "buy" else entry.get("above_pct"), ref_px,
         _limit_px(side, entry, ref_px), vd, money, full, _j(plan or {}), first, expiry_day(conn, market, first, vd), reason, exit_reason, now or dt.datetime.now(dt.UTC), pair_id)).fetchone()[0]
    return oid


def entry_context(conn, run_id: int | None, symbol: str) -> dict:
    """What the run was shown about the stock when it bought it: its lane and its stage (for the record's "by lane" / "by stage at entry"). {} when unknown."""
    if run_id is None:
        return {}
    lane = stage = None
    try:
        for kind, key, body in conn.execute("SELECT kind, key, body FROM manager_served WHERE run_id = %s ORDER BY id", (run_id,)).fetchall():
            if not isinstance(body, dict):
                continue
            if kind == "brief":
                for r in ((body.get("recommended") or {}).get("rows") or []):
                    if r.get("symbol") == symbol:
                        lanes = [x.get("lane") for x in (r.get("lanes") or []) if isinstance(x, dict) and x.get("lane")]
                        lane = lane or (lanes[0] if lanes else None)
                        stage = stage or r.get("stage")
            elif kind == "stock" and key == symbol:
                st = body.get("stage")
                stage = (st.get("stage") if isinstance(st, dict) else st) or stage
    except Exception:
        log.warning("entry context failed", exc_info=True)
    return {k: v for k, v in (("lane", lane), ("stage", stage)) if v}


def add_plan(conn, acct_id: int, symbol: str, order_id: int, plan: dict, reason: str | None, sources: list | None, run_id: int | None) -> int | None:
    """A buy of a stock with no live plan starts a pending plan; an add to a held stock keeps the plan it has."""
    if live_plan(conn, acct_id, symbol) is not None:
        return None
    return conn.execute("INSERT INTO manager_plans (account_id, symbol, order_id, state, target_pct, stop_pct, thesis, max_hold_days, add_plan, reason, sources, run_id, context) "
                        "VALUES (%s, %s, %s, 'pending', %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb) RETURNING id",
                        (acct_id, symbol, order_id, plan.get("target"), plan.get("stop"), plan.get("thesis"), plan.get("max_hold_days"), bool(plan.get("add_plan")), reason,
                         _j(sources or []), run_id, _j(entry_context(conn, run_id, symbol)))).fetchone()[0]


def revised_symbols_today(conn, acct_id: int, market: str, now: dt.datetime | None = None) -> set[str]:
    day = A.local_today(market, now)
    return {r[0] for r in conn.execute("SELECT p.symbol FROM manager_plan_revisions r JOIN manager_plans p ON p.id = r.plan_id WHERE r.account_id = %s AND r.trade_date = %s", (acct_id, day))}


def apply_revision(conn, acct_id: int, market: str, symbol: str, order: dict, run_id: int | None, now: dt.datetime | None = None) -> dict | None:
    """An accepted revise: the plan's target / stop (percents from its entry price) and max hold change at once, and the change is logged with its reason."""
    p = live_plan(conn, acct_id, symbol)
    if p is None or p["state"] != "open":
        return None
    old = {"target_pct": p["target_pct"], "stop_pct": p["stop_pct"], "max_hold_days": p["max_hold_days"], "target_px": p["target_px"], "stop_px": p["stop_px"]}
    t = float(order["target"]) if order.get("target") is not None else (float(p["target_pct"]) if p["target_pct"] is not None else None)
    sp = float(order["stop"]) if order.get("stop") is not None else (float(p["stop_pct"]) if p["stop_pct"] is not None else None)
    mh = int(order["max_hold_days"]) if order.get("max_hold_days") is not None else p["max_hold_days"]
    e = float(p["entry_px"])
    new = {"target_pct": t, "stop_pct": sp, "max_hold_days": mh, "target_px": round(e * (1 + t / 100), 4) if t is not None else None,
           "stop_px": round(e * (1 - sp / 100), 4) if sp is not None else None}
    conn.execute("UPDATE manager_plans SET target_pct = %s, stop_pct = %s, max_hold_days = %s, target_px = %s, stop_px = %s WHERE id = %s",
                 (new["target_pct"], new["stop_pct"], new["max_hold_days"], new["target_px"], new["stop_px"], p["id"]))
    conn.execute("INSERT INTO manager_plan_revisions (plan_id, account_id, run_id, trade_date, old, new, reason) VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)",
                 (p["id"], acct_id, run_id, A.local_today(market, now), _j(old), _j(new), order.get("reason") or ""))
    return new


def accept_orders(conn, market: str, run_id: int | None, decisions, order_ids: dict[int, int], cfg: dict | None = None, now: dt.datetime | None = None) -> list[dict]:
    """Turns the guard's accepted orders into exec orders (buy, sell), pending plans (buy of a new stock) and applied revisions. `order_ids`: seq -> the
    manager_orders row. Returns [{seq, symbol, side, exec_id | revised}]."""
    cfg = cfg or mcfg.load()
    kind = mcfg.kind_of(cfg)
    row = A.ensure_account(conn, market, kind, cfg)
    out: list[dict] = []
    for d in decisions:
        if d.status != "accepted" or not d.symbol:
            continue
        o = d.order
        side = o["side"]
        if side == "revise":
            new = apply_revision(conn, row["id"], market, d.symbol, o, run_id, now)
            out.append({"seq": d.seq, "symbol": d.symbol, "side": "revise", "revised": new})
            continue
        plan = {k: o.get(k) for k in ("target", "stop", "thesis", "max_hold_days", "add_plan")} if side == "buy" else {}
        pair = None
        if side == "buy" and o.get("funded_by") and o.get("pair_sell"):  # a switch: the sell of the held stock goes in first (the lower id fills first), the buy carries its id
            ps = o["pair_sell"]
            pair = add_exec_order(conn, row["id"], market, "manager", ps["symbol"], "sell", money=ps["money"], full=True, entry={"type": "open"}, run_id=run_id,
                                  reason=f"switch: sold to fund {d.symbol}. {o.get('reason') or ''}"[:500], now=now)
            conn.execute("UPDATE manager_exec_orders SET pair_id = %s WHERE id = %s", (pair, pair))
        eid = add_exec_order(conn, row["id"], market, "manager", d.symbol, side, money=o.get("money"), full=bool(o.get("full")), entry=o.get("entry"), ref_px=o.get("ref_px"), plan=plan,
                             source_order=order_ids.get(d.seq), run_id=run_id, reason=o.get("reason"), now=now, pair_id=pair)
        if side == "buy":
            add_plan(conn, row["id"], d.symbol, eid, plan, o.get("reason"), o.get("sources"), run_id)
        if pair:
            conn.execute("INSERT INTO manager_switches (account_id, pair_id, sell_order, buy_order, sold, bought, day, edge_pct) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (pair_id) DO NOTHING",
                         (row["id"], pair, pair, eid, o["funded_by"], d.symbol, A.local_today(market, now), o.get("edge_pct")))
        out.append({"seq": d.seq, "symbol": d.symbol, "side": side, "exec_id": eid} | ({"pair_id": pair} if pair else {}))
    conn.commit()
    return out


def replay_fill(conn, market: str, kind: str = A.TEST, cfg: dict | None = None) -> list[dict]:
    """The simulated test (Replay) fill: every accepted order of the test account fills AT ONCE at the LAST stored session's close, through the same
    fill code, fees and ledger as a real fill (so the rows are real-looking but tagged simulated). A stock with no stored close that day is rejected.
    Returns the fills. Never used for the real account: it is only reached with kind 'test'."""
    if kind != A.TEST:
        raise ValueError("replay fills are for the simulated test account only")
    cfg = cfg or mcfg.load()
    acct = A.account_row(conn, market, kind)
    day = paper.last_session(conn, market)
    if acct is None or day is None:
        return []
    conn.execute("UPDATE manager_exec_orders SET state = 'pending', eligible_from = %s WHERE account_id = %s AND state = 'accepted'", (day, acct["id"]))
    orders = [_order_row(conn, r[0]) for r in conn.execute("SELECT id FROM manager_exec_orders WHERE account_id = %s AND state = 'pending' ORDER BY id", (acct["id"],)).fetchall()]
    bars = bars_on(conn, market, sorted({o["symbol"] for o in orders}), day)
    events: list[dict] = []
    for o in orders:
        bar = bars.get(o["symbol"])
        if bar is None:
            _resolve(conn, o["id"], "rejected_at_fill", day, "no stored close on the last session")
            continue
        try_fill(conn, market, kind, acct, o, bar, day, 0.0, cfg, events, price_override=bar["close"], source="bar")
    conn.commit()
    return events


# ----------------------------------------------------------------------------- corporate actions
DPS = re.compile(r"(?:Rs\.?|INR|₹)\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def dividend_per_share(subject: str) -> float | None:
    """The cash per share in an India corporate-action subject ("Interim Dividend - Rs 5 Per Share"; several amounts are added). None when none is stated."""
    xs = [float(x) for x in DPS.findall(subject or "")]
    return sum(xs) if xs else None


def corporate_events(conn, market: str, symbols: list[str], after: dt.date, upto: dt.date) -> dict[str, dict]:
    """{symbol: {"factor": product of split/bonus factors with an ex-date in (after, upto], "dividends": [per-share amounts], "unknown": n}}"""
    if not symbols:
        return {}
    out: dict[str, dict] = {}
    for sym, ex, kind, factor, subject in conn.execute(
            "SELECT symbol, ex_date, kind, factor, subject FROM corporate_actions WHERE market = %s AND symbol = ANY(%s) AND ex_date > %s AND ex_date <= %s ORDER BY ex_date",
            (market, list(symbols), after, upto)).fetchall():
        e = out.setdefault(sym, {"factor": 1.0, "dividends": [], "unknown": 0})
        if factor is not None and float(factor) > 0 and abs(float(factor) - 1) > 1e-9:
            e["factor"] *= float(factor)
        elif "dividend" in (kind or "").lower():
            dps = dividend_per_share(subject)
            e["dividends"].append(dps) if dps else e.__setitem__("unknown", e["unknown"] + 1)
    for sym, in conn.execute("SELECT DISTINCT symbol FROM event_dates WHERE market = %s AND kind = 'dividend' AND symbol = ANY(%s) AND event_date > %s AND event_date <= %s",
                             (market, list(symbols), after, upto)).fetchall():
        e = out.setdefault(sym, {"factor": 1.0, "dividends": [], "unknown": 0})
        if not e["dividends"]:  # a US ex-date with no stored amount (event_dates keeps the date only)
            e["unknown"] += 1
    return out


def apply_corporate(conn, acct: dict, market: str, kind: str, day: dt.date, prev: dt.date, warnings: list[str]) -> None:
    held = A.account(conn, market, day - dt.timedelta(days=1), kind).holdings  # what was held before the ex-date
    pending = {r[0] for r in conn.execute("SELECT DISTINCT symbol FROM manager_exec_orders WHERE account_id = %s AND state IN ('accepted', 'pending')", (acct["id"],))}
    plans = {p["symbol"] for p in A.plans_open(conn, acct["id"])}
    syms = sorted(set(held) | pending | plans)
    for sym, e in corporate_events(conn, market, syms, prev, day).items():
        f = e["factor"]
        if abs(f - 1) > 1e-9:
            posted = A.post(conn, acct["id"], day, "split_adjust", 0.0, sym, meta={"factor": f}, note=f"split / bonus factor {f:g}: units x {1 / f:.4g}, price levels x {f:g}")
            if posted is not None:
                conn.execute("UPDATE manager_plans SET entry_px = entry_px * %s, target_px = target_px * %s, stop_px = stop_px * %s WHERE account_id = %s AND symbol = %s AND state IN ('pending', 'open')",
                             (f, f, f, acct["id"], sym))
                conn.execute("UPDATE manager_exec_orders SET limit_px = limit_px * %s, ref_px = ref_px * %s WHERE account_id = %s AND symbol = %s AND state IN ('accepted', 'pending')",
                             (f, f, acct["id"], sym))
        h = held.get(sym)
        if h and e["dividends"]:
            amt = A.r4(h.units * sum(e["dividends"]))
            if amt > 0:
                A.post(conn, acct["id"], day, "dividend", amt, sym, meta={"per_share": sum(e["dividends"]), "units": h.units}, note=f"dividend {sum(e['dividends']):g} per share on {h.units:g} units")
        if h and e["unknown"] and not e["dividends"]:
            warnings.append(f"{sym}: dividend ex-date {day} with no stored amount (nothing credited)")


# ----------------------------------------------------------------------------- fills
def _cash(conn, acct_id: int) -> float:
    r = conn.execute("SELECT balance FROM manager_ledger WHERE account_id = %s ORDER BY id DESC LIMIT 1", (acct_id,)).fetchone()
    return float(r[0]) if r else 0.0


def _resolve(conn, oid: int, state: str, day: dt.date, reason: str | None = None) -> None:
    conn.execute("UPDATE manager_exec_orders SET state = %s, state_reason = %s, resolved_on = %s WHERE id = %s", (state, reason, day, oid))


def fill_price(order: dict, bar: dict) -> float | None:
    """The price an order would get on this bar, or None (a limit not reached). Buy limit: low <= limit -> min(open, limit); sell limit: high >= limit -> max(open, limit)."""
    if order["entry_type"] == "open":
        return bar["open"]
    lim = float(order["limit_px"]) if order["limit_px"] is not None else None
    if lim is None:
        return bar["open"]
    if order["side"] == "buy":
        return min(bar["open"], lim) if bar["low"] <= lim + 1e-9 else None
    return max(bar["open"], lim) if bar["high"] >= lim - 1e-9 else None


def _order_row(conn, oid: int) -> dict:
    cols = ("id", "account_id", "origin", "symbol", "side", "entry_type", "limit_px", "valid_days", "money", "sell_all", "plan", "state", "eligible_from", "expires_on", "reason", "copy_of", "exit_reason", "pair_id")
    r = conn.execute(f"SELECT {', '.join(cols)} FROM manager_exec_orders WHERE id = %s", (oid,)).fetchone()
    return dict(zip(cols, r, strict=True))


def _open_plan(conn, acct_id: int, order: dict, price: float, day: dt.date) -> None:
    p = live_plan(conn, acct_id, order["symbol"])
    if p is None:  # a stock with no plan row (a buy accepted before plans existed): a thesis-style plan with no levels
        return
    if p["state"] == "pending":
        t, sp = p["target_pct"], p["stop_pct"]
        conn.execute("UPDATE manager_plans SET state = 'open', entry_px = %s, target_px = %s, stop_px = %s, opened_on = %s WHERE id = %s",
                     (price, round(price * (1 + float(t) / 100), 4) if t is not None else None, round(price * (1 - float(sp) / 100), 4) if sp is not None else None, day, p["id"]))


def _after_add(conn, acct_id: int, market: str, kind: str, symbol: str, day: dt.date) -> None:
    """An add to a held stock: the plan's levels are re-based on the new average cost per unit; the percents stay."""
    h = A.account(conn, market, day, kind).holdings.get(symbol)
    p = live_plan(conn, acct_id, symbol)
    if not h or not p or p["state"] != "open" or not h.avg_cost:
        return
    e = h.avg_cost
    conn.execute("UPDATE manager_plans SET entry_px = %s, target_px = %s, stop_px = %s WHERE id = %s",
                 (round(e, 4), round(e * (1 + float(p["target_pct"]) / 100), 4) if p["target_pct"] is not None else None,
                  round(e * (1 - float(p["stop_pct"]) / 100), 4) if p["stop_pct"] is not None else None, p["id"]))


def try_fill(conn, market: str, kind: str, acct: dict, order: dict, bar: dict | None, day: dt.date, held_back: float, cfg: dict, events: list[dict],
             price_override: float | None = None, source: str = "bar") -> bool:
    """One attempt to fill a pending order on `day`. Returns True when it is resolved (filled, rejected or expired), False when it keeps waiting."""
    oid, sym, side = order["id"], order["symbol"], order["side"]
    if side == "buy" and order.get("pair_id"):  # a switch's buy: only after its sell filled (the sell has the lower id, so it was tried first)
        sib = conn.execute("SELECT state FROM manager_exec_orders WHERE pair_id = %s AND side = 'sell' AND id <> %s", (order["pair_id"], oid)).fetchone()
        if sib is None or sib[0] in ("cancelled", "expired", "rejected_at_fill"):
            _resolve(conn, oid, "cancelled", day, "the paired sell did not fill")
            _close_pending_plan(conn, acct["id"], sym, day)
            return True
        if sib[0] != "filled":
            return False
    price = price_override if price_override is not None else (fill_price(order, bar) if bar else None)
    if price is None:
        if order["expires_on"] is not None and day >= order["expires_on"]:
            _resolve(conn, oid, "expired", day, "limit not reached" if bar and order["entry_type"] == "limit" else "no price on its session")
            return True
        return False
    book = A.account(conn, market, day, kind, cfg)
    if side == "buy":
        avail = _cash(conn, acct["id"]) - held_back
        money = min(float(order["money"]), avail)
        mn = float(cfg["book"]["min_buy_us"]) if market == "US" else 0.0
        units, _fee = A.size_buy(market, money, price, cfg)
        if units <= 0 or money < mn - 1e-9:
            why = "insufficient cash" if money < float(order["money"]) - 1e-9 else "the money buys less than the minimum"
            _resolve(conn, oid, "rejected_at_fill", day, f"{why} (cash {avail:,.2f}, wanted {float(order['money']):,.2f}, price {price:,.2f})")
            return True
        f = A.record_fill(conn, acct["id"], market, order, day, units, price, source)
        _resolve(conn, oid, "filled", day, "reduced to the cash available" if money < float(order["money"]) - 1e-9 else None)
        _open_plan(conn, acct["id"], order, price, day)
        if live_plan(conn, acct["id"], sym) and book.holdings.get(sym):
            _after_add(conn, acct["id"], market, kind, sym, day)
        events.append({"kind": "fill", "fill": f, "order": order, "account": kind})
        return True
    h = book.holdings.get(sym)
    if h is None or h.units <= A.EPS:
        _resolve(conn, oid, "rejected_at_fill", day, "not held")
        return True
    if order["sell_all"] or order["money"] is None:
        units = h.units
    else:
        units = min(h.units, A.floor_units(float(order["money"]) / price, market, cfg))
        if units >= h.units - A.step(market, cfg) / 2:
            units = h.units
    if units <= 0:
        _resolve(conn, oid, "rejected_at_fill", day, "the money sells less than one share")
        return True
    f = A.record_fill(conn, acct["id"], market, order, day, units, price, source)
    _resolve(conn, oid, "filled", day)
    exit_reason = order.get("exit_reason") or ("manager_sell" if order["origin"] == "manager" else "sell")
    if abs(units - h.units) <= A.EPS:
        _close_plan(conn, acct["id"], sym, day, exit_reason)
    events.append({"kind": "fill", "fill": f, "order": order | {"exit_reason": exit_reason}, "account": kind})
    return True


def _close_pending_plan(conn, acct_id: int, symbol: str, day: dt.date) -> None:
    """A buy that will never fill leaves no pending plan behind."""
    conn.execute("UPDATE manager_plans SET state = 'closed', closed_on = %s, exit_reason = 'cancelled' WHERE account_id = %s AND symbol = %s AND state = 'pending'", (day, acct_id, symbol))


def _close_plan(conn, acct_id: int, symbol: str, day: dt.date, reason: str) -> None:
    conn.execute("UPDATE manager_plans SET state = 'closed', closed_on = %s, exit_reason = %s WHERE account_id = %s AND symbol = %s AND state IN ('pending', 'open')", (day, reason, acct_id, symbol))


def exit_for(plan: dict, bar: dict, day: dt.date, held=None) -> tuple[str, float] | None:
    """(reason, price) when the plan exits on this bar, else None. Gap through a level: the open. Both stop and target touched: the stop. Max hold: the close of
    the session on which the stock has been held for max_hold_days SESSIONS (`held(opened, day)` counts them; without it, weekdays)."""
    stop, tgt = plan.get("stop_px"), plan.get("target_px")
    stop = float(stop) if stop is not None else None
    tgt = float(tgt) if tgt is not None else None
    if stop is not None and bar["open"] <= stop:
        return "gap_stop", bar["open"]
    if tgt is not None and bar["open"] >= tgt:
        return "gap_target", bar["open"]
    if stop is not None and bar["low"] <= stop:
        return "stop", stop
    if tgt is not None and bar["high"] >= tgt:
        return "target", tgt
    mh = plan.get("max_hold_days")
    if mh and plan.get("opened_on"):
        n = held(plan["opened_on"], day) if held else A.Sessions(None, "IN", None, None).between(plan["opened_on"], day)
        if n >= int(mh):
            return "max_hold", bar["close"]
    return None


def run_exits(conn, market: str, kind: str, acct: dict, day: dt.date, bars: dict[str, dict], cfg: dict, events: list[dict]) -> None:
    plans = [p for p in A.plans_open(conn, acct["id"]) if p["state"] == "open"]
    opened = [p["opened_on"] for p in plans if p.get("opened_on")]
    sess = A.Sessions(conn, market, min(opened), day) if opened else None
    for plan in plans:
        if kind == A.TEST and plan.get("opened_on") and plan["opened_on"] >= day:
            continue  # a simulated buy filled at a close cannot also exit on that same day's bar
        bar = bars.get(plan["symbol"])
        got = exit_for(plan, bar, day, sess.between if sess else None) if bar else None
        if got is None:
            continue
        reason, px = got
        if A.account(conn, market, day, kind, cfg).holdings.get(plan["symbol"]) is None:
            continue
        eid = conn.execute("INSERT INTO manager_exec_orders (account_id, origin, symbol, side, entry_type, valid_days, sell_all, state, eligible_from, exit_reason, reason, plan) "
                           "VALUES (%s, 'exit', %s, 'sell', 'open', 1, TRUE, 'pending', %s, %s, %s, '{}'::jsonb) RETURNING id",
                           (acct["id"], plan["symbol"], day, reason, f"plan exit: {reason}")).fetchone()[0]
        o = _order_row(conn, eid) | {"exit_reason": reason}
        try_fill(conn, market, kind, acct, o, bar, day, 0.0, cfg, events, price_override=px)


def _note_live_opens(conn, market: str, acct: dict, day: dt.date) -> None:
    """A fill made live at the open stays as it was; when the stored daily open differs, the ledger row says so (once). No re-pricing."""
    rows = conn.execute("SELECT f.id, f.symbol, f.price FROM manager_fills f WHERE f.account_id = %s AND f.trade_date = %s AND f.source = 'live_open'", (acct["id"], day)).fetchall()
    if not rows:
        return
    stored = bars_on(conn, market, [r[1] for r in rows], day)
    for fid, sym, px in rows:
        b = stored.get(sym)
        if b is None or abs(b["open"] - float(px)) < 0.005:
            continue
        conn.execute("UPDATE manager_ledger SET note = COALESCE(note || ' · ', '') || %s WHERE fill_id = %s AND kind IN ('buy', 'sell') AND (note IS NULL OR note NOT LIKE %s)",
                     (f"filled live at {float(px):,.2f}; the stored daily open is {b['open']:,.2f}", fid, "%stored daily open%"))


def step_session(conn, market: str, kind: str, acct: dict, day: dt.date, prev: dt.date, cfg: dict, events: list[dict], warnings: list[str]) -> None:
    """One session, in this order: corporate actions of the ex-dates since the last session, orders whose session has come (pending), the pending orders in
    acceptance order, then the plans' exits on the same bar."""
    apply_corporate(conn, acct, market, kind, day, prev, warnings)
    conn.execute("UPDATE manager_exec_orders SET state = 'pending' WHERE account_id = %s AND state = 'accepted' AND eligible_from <= %s", (acct["id"], day))
    rows = conn.execute("SELECT id FROM manager_exec_orders WHERE account_id = %s AND state = 'pending' AND eligible_from <= %s ORDER BY id", (acct["id"], day)).fetchall()
    orders = [_order_row(conn, r[0]) for r in rows]
    bars = bars_on(conn, market, sorted({o["symbol"] for o in orders} | {p["symbol"] for p in A.plans_open(conn, acct["id"])}), day)
    _note_live_opens(conn, market, acct, day)
    held_back = 0.0
    for o in orders:
        done = try_fill(conn, market, kind, acct, o, bars.get(o["symbol"]), day, held_back, cfg, events)
        if not done and o["side"] == "buy":
            held_back += float(o["money"] or 0)  # a buy still waiting keeps its cash from the orders accepted after it
    run_exits(conn, market, kind, acct, day, bars, cfg, events)
    conn.commit()


# ----------------------------------------------------------------------------- the nightly settle
def settle(conn, market: str, kinds=A.SETTLED, upto: dt.date | None = None, cfg: dict | None = None, notify: bool = True) -> dict:
    with market_lock(conn, market, wait=True):
        return _settle(conn, market, kinds, upto, cfg, notify)


def _settle(conn, market: str, kinds, upto: dt.date | None, cfg: dict | None, notify: bool) -> dict:
    """Settles every session since the account's `processed_to` up to the last stored session: fills, exits, dividends, splits, then the lots and the
    daily equity rows. Safe to run again. Telegram: each fill and exit of the manager's account, and one NAV line per run that settled a new session."""
    paper.float_numeric(conn)
    cfg = cfg or mcfg.load()
    upto = upto or paper.last_session(conn, market)
    res: dict = {"market": market, "upto": upto, "accounts": {}}
    if upto is None:
        return res | {"skipped": "no stored sessions"}
    for kind in kinds:
        acct = A.account_row(conn, market, kind)
        if acct is None:
            continue
        if kind == "shadow":
            from . import baselines

            baselines.shadow_guard_exits(conn, market, cfg)
        start = acct["processed_to"] + dt.timedelta(days=1) if acct["processed_to"] else acct["started_on"]
        days = sessions(conn, market, start, upto) if start <= upto else []
        events: list[dict] = []
        warnings: list[str] = list(acct["warnings"] or [])[-15:]
        if days:
            prev = acct["processed_to"] or (acct["started_on"] - dt.timedelta(days=1))
            for d in days:
                step_session(conn, market, kind, acct, d, prev, cfg, events, warnings)
                prev = d
            conn.execute("UPDATE manager_accounts SET processed_to = %s, warnings = %s::jsonb WHERE id = %s", (max(days), _j(sorted(set(warnings))[-20:]), acct["id"]))
            conn.commit()
            A.sync(conn, market, kind, days, cfg)
        res["accounts"][kind] = {"sessions": len(days), "fills": len(events)}
        if kind == "manager":
            from . import switching

            switching.score_all(conn, market, acct["id"], upto)
        if kind == "manager" and notify and days:
            _notify(conn, market, events, days[-1], cfg)
    return res


def _notify(conn, market: str, events: list[dict], day: dt.date, cfg: dict) -> None:
    """Fills, exits (with exit reason and P&L) and the day's NAV line. A failing Telegram never stops the settle."""
    try:
        row = A.account_row(conn, market, "manager")
        mute = bool(row and row.get("mute"))
        for e in events:
            alerts.fill(market, e["fill"], e["order"], mute)
        from . import baselines

        alerts.daily_nav(market, day, baselines.nav_line(conn, market, day, cfg), mute)
    except Exception:
        log.warning("manager settle alerts failed", exc_info=True)


# ----------------------------------------------------------------------------- the 15-minute watch (live feed)
def watch(conn, market: str, now: dt.datetime | None = None, cfg: dict | None = None, prices: dict | None = None) -> dict:
    try:
        with market_lock(conn, market, wait=False) as got:
            if not got:
                return {"fills": 0, "busy": True}  # the nightly settle holds the market: it fills what the watch would
            return _watch(conn, market, now, cfg, prices)
    except Exception as e:
        log.warning("manager watch failed", exc_info=True)
        return {"fills": 0, "error": f"{type(e).__name__}: {e}"[:200]}


def live_open(conn, market: str, symbol: str, day: dt.date, now: dt.datetime, cfg: dict | None = None) -> float | None:
    """Today's real open once the session has started, else None (research.live_open reads the price feeds; the manager imports no feed client)."""
    from ..research import live_open as LO

    return LO.session_open(conn, market, symbol, day, now)


def _watch(conn, market: str, now: dt.datetime | None, cfg: dict | None, prices: dict | None) -> dict:
    """Run by trades-watch while the market is open and the live feed gives fresh prints (stale or close-only prices do nothing). A resting limit order
    fills at its limit when the print reaches it; a plan's target fills at the target and its stop at the stop (at the print when it is already beyond it);
    an "open" order fills at today's real open once the session has started (live_open). The nightly settle then finds those orders and plans already closed. Never raises."""
    res: dict = {"fills": 0}
    try:
        paper.float_numeric(conn)
        cfg = cfg or mcfg.load()
        now = now or paper.now_utc()
        today = A.local_today(market, now)
        if prices is None:
            from ..web import trades_service

            hrs = trades_service.market_hours(conn, market, now)
            if not hrs["open"]:
                return res | {"closed": True}
            want = sorted({r[0] for r in conn.execute("SELECT symbol FROM manager_exec_orders WHERE state IN ('accepted', 'pending') UNION SELECT symbol FROM manager_plans WHERE state = 'open'")})
            if not want:
                return res
            prices = trades_service.prices(conn, market, want, now)["prices"]
        live = {s: p["price"] for s, p in prices.items() if p.get("source") not in (None, "close") and p.get("price") is not None}
        events: list[dict] = []
        opens: dict[str, float | None] = {}  # this run's real opens, one lookup per stock
        for kind in A.KINDS:
            acct = A.account_row(conn, market, kind)
            if acct is None:
                continue
            for r in conn.execute("SELECT id FROM manager_exec_orders WHERE account_id = %s AND state IN ('accepted', 'pending') AND eligible_from <= %s AND entry_type = 'open' AND exit_reason IS NULL ORDER BY id", (acct["id"], today)).fetchall():
                o = _order_row(conn, r[0])
                if o["symbol"] not in opens:
                    opens[o["symbol"]] = live_open(conn, market, o["symbol"], today, now, cfg)
                px = opens[o["symbol"]]
                if px is None:
                    continue  # the open is not known yet: the next minute tries again
                conn.execute("UPDATE manager_exec_orders SET state = 'pending' WHERE id = %s AND state = 'accepted'", (o["id"],))
                try_fill(conn, market, kind, acct, o, None, today, 0.0, cfg, events, price_override=px, source="live_open")
            for r in conn.execute("SELECT id FROM manager_exec_orders WHERE account_id = %s AND state IN ('accepted', 'pending') AND eligible_from <= %s AND entry_type = 'limit' ORDER BY id", (acct["id"], today)).fetchall():
                o = _order_row(conn, r[0])
                px, lim = live.get(o["symbol"]), o["limit_px"]
                if px is None or lim is None or (o["side"] == "buy" and px > float(lim)) or (o["side"] == "sell" and px < float(lim)):
                    continue
                conn.execute("UPDATE manager_exec_orders SET state = 'pending' WHERE id = %s AND state = 'accepted'", (o["id"],))
                try_fill(conn, market, kind, acct, o, None, today, 0.0, cfg, events, price_override=float(lim), source="live")
            for plan in A.plans_open(conn, acct["id"]):
                px = live.get(plan["symbol"])
                if px is None or plan["state"] != "open":
                    continue
                hit = None
                if plan["stop_px"] is not None and px <= float(plan["stop_px"]):
                    hit = ("stop", px)
                elif plan["target_px"] is not None and px >= float(plan["target_px"]):
                    hit = ("target", float(plan["target_px"]))
                if hit is None or A.account(conn, market, today, kind, cfg).holdings.get(plan["symbol"]) is None:
                    continue
                eid = conn.execute("INSERT INTO manager_exec_orders (account_id, origin, symbol, side, entry_type, valid_days, sell_all, state, eligible_from, exit_reason, reason, plan) "
                                   "VALUES (%s, 'exit', %s, 'sell', 'open', 1, TRUE, 'pending', %s, %s, %s, '{}'::jsonb) RETURNING id", (acct["id"], plan["symbol"], today, hit[0], f"live exit: {hit[0]}")).fetchone()[0]
                try_fill(conn, market, kind, acct, _order_row(conn, eid) | {"exit_reason": hit[0]}, None, today, 0.0, cfg, events, price_override=hit[1], source="live")
            conn.commit()
        mrow = A.account_row(conn, market, "manager")
        for e in events:
            if e["account"] == "manager":
                alerts.fill(market, e["fill"], e["order"], bool(mrow and mrow.get("mute")))
        res["fills"] = len(events)
        if not live and not events:
            res["no_live_prices"] = True
    except Exception as e:
        log.warning("manager watch failed", exc_info=True)
        with contextlib.suppress(Exception):  # a dead connection has nothing to roll back
            conn.rollback()
        res["error"] = f"{type(e).__name__}: {e}"[:200]
    return res
