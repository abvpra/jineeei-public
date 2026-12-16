"""Scoring what the rubber-sizing round added (paper only): the switches (did the bought stock beat the sold one, after fees?) and the limit orders (what
would buying at the open of the order's first session have returned over the same plan?). Both are stored once scored (manager_switches,
manager_limit_scorecard) by the nightly settle, and read back by the record panel and the brief. Nothing here places or changes an order."""

from __future__ import annotations

import datetime as dt
import logging

from ..research import paper
from . import accounting as A
from . import engine

log = logging.getLogger(__name__)
SCORE_SESSIONS = 20  # a switch, and a filled limit order, are scored this many sessions after the fill
MISSED_PCT = 5.0  # an unfilled limit whose open-buy would have made more than this is a missed winner


def bars_range(conn, market: str, symbol: str, start: dt.date, end: dt.date) -> list[tuple[dt.date, dict]]:
    """The stored daily bars of one stock from start to end, oldest first: [(day, {open, high, low, close})]."""
    paper.float_numeric(conn)
    rows = conn.execute("SELECT DISTINCT ON (o.trade_date) o.trade_date, o.open, o.high, o.low, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                        "WHERE i.market = %s AND i.symbol = %s AND o.trade_date BETWEEN %s AND %s AND o.close IS NOT NULL ORDER BY o.trade_date, (i.series = 'EQ') DESC", (market, symbol, start, end)).fetchall()
    out = []
    for d, o, h, low, c in rows:
        o = o if o is not None else c
        out.append((d, {"open": float(o), "high": float(h if h is not None else max(o, c)), "low": float(low if low is not None else min(o, c)), "close": float(c)}))
    return out


def fee_pct(market: str, money: float) -> float:
    """Round-trip fees (a buy and a sell of about `money`), percent of the money, from config/costs.toml."""
    if money <= 0:
        return 0.0
    b = A.fee_for(market, "buy", money / 100.0, 100.0)["total"]
    s = A.fee_for(market, "sell", money / 100.0, 100.0, True)["total"]
    return 100 * (b + s) / money


def simulate(bars: list[tuple[dt.date, dict]], entry_px: float, start: dt.date, plan: dict, cost_pct: float, end: dt.date | None = None) -> tuple[float, bool, str] | None:
    """Buy at entry_px on `start` and follow the plan (target, stop, max hold; the engine's exit rules, same bar included) over the stored bars up to `end`.
    Returns (result percent after fees, open_ended, exit reason) or None when there is no bar to follow. open_ended: no exit yet, marked at the last close."""
    days = [(d, b) for d, b in bars if d >= start and (end is None or d <= end)]
    if not days or entry_px <= 0:
        return None
    idx = {d: i for i, (d, _b) in enumerate(days)}
    t, sp = plan.get("target"), plan.get("stop")
    p = {"target_px": entry_px * (1 + float(t) / 100) if t is not None else None, "stop_px": entry_px * (1 - float(sp) / 100) if sp is not None else None,
         "max_hold_days": plan.get("max_hold_days"), "opened_on": start}
    for d, b in days:
        got = engine.exit_for(p, b, d, lambda a, z: idx[z] - idx[a])
        if got:
            return round(100 * (got[1] / entry_px - 1) - cost_pct, 3), False, got[0]
    return round(100 * (days[-1][1]["close"] / entry_px - 1) - cost_pct, 3), True, "open"


def _fill(conn, order_id: int) -> tuple[dt.date, float, float, float] | None:
    r = conn.execute("SELECT trade_date, price, gross, fees FROM manager_fills WHERE order_id = %s ORDER BY id LIMIT 1", (order_id,)).fetchone()
    return (r[0], float(r[1]), float(r[2]), float(r[3])) if r else None


def _after(bars: list[tuple[dt.date, dict]], day: dt.date, n: int) -> tuple[dt.date, float] | None:
    """The date and close n sessions after `day` (None while fewer bars are stored)."""
    later = [(d, b["close"]) for d, b in bars if d > day]
    return later[n - 1] if len(later) >= n else None


# ----------------------------------------------------------------------------- switches
def score_switches(conn, market: str, aid: int, upto: dt.date) -> int:
    """Fills in the unscored switches of one account: a switch whose legs did not both fill is closed with no gap; one whose legs filled is scored
    SCORE_SESSIONS sessions after the sell: gap = bought's result - sold's result - the fills' fees, percent."""
    n = 0
    for sid, pair, sold, bought, sell_o, buy_o in conn.execute("SELECT id, pair_id, sold, bought, sell_order, buy_order FROM manager_switches WHERE account_id = %s AND scored_on IS NULL ORDER BY id", (aid,)).fetchall():
        states = {r[0]: r[1] for r in conn.execute("SELECT id, state FROM manager_exec_orders WHERE id = ANY(%s)", ([sell_o, buy_o],)).fetchall()}
        if any(states.get(i) in ("cancelled", "expired", "rejected_at_fill") for i in (sell_o, buy_o)):
            conn.execute("UPDATE manager_switches SET scored_on = %s WHERE id = %s", (upto, sid))
            n += 1
            continue
        sf, bf = _fill(conn, sell_o), _fill(conn, buy_o)
        if not sf or not bf:
            continue
        day = max(sf[0], bf[0])
        sb, bb = bars_range(conn, market, sold, day, upto), bars_range(conn, market, bought, day, upto)
        end_s, end_b = _after(sb, day, SCORE_SESSIONS), _after(bb, day, SCORE_SESSIONS)
        conn.execute("UPDATE manager_switches SET filled_on = %s, sell_px = %s, buy_px = %s WHERE id = %s", (day, sf[1], bf[1], sid))
        if not end_s or not end_b or end_s[0] != end_b[0]:
            continue
        sold_ret, bought_ret = 100 * (end_s[1] / sf[1] - 1), 100 * (end_b[1] / bf[1] - 1)
        fees = 100 * (sf[3] + bf[3]) / bf[2] if bf[2] else 0.0
        conn.execute("UPDATE manager_switches SET scored_on = %s, sold_ret_pct = %s, bought_ret_pct = %s, fee_pct = %s, gap_pct = %s WHERE id = %s",
                     (upto, round(sold_ret, 3), round(bought_ret, 3), round(fees, 3), round(bought_ret - sold_ret - fees, 3), sid))
        n += 1
    return n


def switch_stats(conn, aid: int | None) -> dict:
    """The Record's "Switches" row: scored switches, the share where the bought stock beat the sold one after fees, the average gap."""
    if not aid:
        return {"n": 0, "waiting": 0, "win_rate_pct": None, "avg_gap_pct": None}
    r = conn.execute("SELECT count(*) FILTER (WHERE gap_pct IS NOT NULL), count(*) FILTER (WHERE gap_pct > 0), avg(gap_pct), count(*) FILTER (WHERE scored_on IS NULL) "
                     "FROM manager_switches WHERE account_id = %s", (aid,)).fetchone()
    n = int(r[0] or 0)
    return {"n": n, "waiting": int(r[3] or 0), "win_rate_pct": round(100 * int(r[1] or 0) / n, 1) if n else None, "avg_gap_pct": round(float(r[2]), 2) if n else None,
            "note": f"scored {SCORE_SESSIONS} sessions after the sell: did the stock bought beat the stock sold, after fees?"}


# ----------------------------------------------------------------------------- limit orders against buying at the open
def score_limits(conn, market: str, aid: int, upto: dt.date) -> int:
    """One scorecard row per manager limit buy: at expiry when it never filled, SCORE_SESSIONS sessions after the fill when it did. The counterfactual buys at
    the open of the order's first session and follows the same plan; a filled order's own result follows the same plan from its real fill, to the same day."""
    n = 0
    rows = conn.execute("SELECT id, symbol, limit_px, plan, state, eligible_from, money FROM manager_exec_orders WHERE account_id = %s AND origin = 'manager' AND side = 'buy' "
                        "AND entry_type = 'limit' AND state IN ('expired', 'filled') AND NOT EXISTS (SELECT 1 FROM manager_limit_scorecard s WHERE s.order_id = manager_exec_orders.id) ORDER BY id", (aid,)).fetchall()
    for oid, sym, lim, plan, state, first, money in rows:
        plan = plan or {}
        cost = fee_pct(market, float(money or 0) or 10000.0)
        bars = bars_range(conn, market, sym, first, upto)
        if not bars or bars[0][0] != first:
            continue  # the first session's bar is not stored yet
        open_px = bars[0][1]["open"]
        lim_res = None
        end = upto
        if state == "filled":
            f = _fill(conn, oid)
            if not f:
                continue
            stop_at = _after(bars, f[0], SCORE_SESSIONS)
            if not stop_at:
                continue  # not yet 20 sessions after the fill
            end = stop_at[0]
            sim = simulate(bars, f[1], f[0], plan, cost, end)
            lim_res = sim[0] if sim else None
        op = simulate(bars, open_px, first, plan, cost, end)
        if op is None:
            continue
        conn.execute("INSERT INTO manager_limit_scorecard (account_id, order_id, symbol, limit_px, open_px, first_session, filled, limit_result_pct, open_result_pct, open_ended, scored_on) "
                     "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (order_id) DO NOTHING",
                     (aid, oid, sym, lim, open_px, first, state == "filled", lim_res, op[0], op[1], upto))
        n += 1
    return n


def limit_stats(conn, aid: int | None) -> dict:
    """The Record's "Limits vs buying at the open" row (and the brief's FACT): scored limit orders, how many filled, the average result of the fills against the
    open-buy on the SAME orders, and the missed winners (never filled, the open-buy made over MISSED_PCT)."""
    empty = {"n": 0, "filled": 0, "fill_rate_pct": None, "limit_avg_pct": None, "open_avg_pct": None, "open_avg_same_pct": None, "missed_winners": 0}
    if not aid:
        return empty
    r = conn.execute("SELECT count(*), count(*) FILTER (WHERE filled), avg(limit_result_pct) FILTER (WHERE filled), avg(open_result_pct), avg(open_result_pct) FILTER (WHERE filled), "
                     "count(*) FILTER (WHERE NOT filled AND open_result_pct > %s) FROM manager_limit_scorecard WHERE account_id = %s", (MISSED_PCT, aid)).fetchone()
    n = int(r[0] or 0)
    if not n:
        return empty
    f = lambda x: round(float(x), 2) if x is not None else None  # noqa: E731
    return {"n": n, "filled": int(r[1] or 0), "fill_rate_pct": round(100 * int(r[1] or 0) / n, 1), "limit_avg_pct": f(r[2]), "open_avg_pct": f(r[3]), "open_avg_same_pct": f(r[4]),
            "missed_winners": int(r[5] or 0)}


def score_all(conn, market: str, aid: int, upto: dt.date) -> dict:
    """Run by the settle for the manager's account; never raises (the scorecards are information, not part of the books)."""
    out = {"switches": 0, "limits": 0}
    try:
        out["switches"] = score_switches(conn, market, aid, upto)
        out["limits"] = score_limits(conn, market, aid, upto)
        conn.commit()
    except Exception:
        log.warning("manager scorecards failed", exc_info=True)
        conn.rollback()
    return out
