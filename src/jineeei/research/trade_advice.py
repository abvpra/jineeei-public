"""Trades: the nightly exit advice, existing holdings, corporate actions and position cards.

The engine itself is research/exits.py (pure functions). This module feeds it a position's bars, the Evaluator's
verdict and the results dates, stores each advice (never edited; what the owner did with it is appended to
exit_advice_actions) and keeps the unresolved ones on top until they are resolved or superseded.

Point in time: advice on the evening of D uses bars up to D only. Nothing is stored twice for one stock and day.
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import logging
import re

import numpy as np
import pandas as pd

from . import events as events_mod
from . import exits, movers, paper, resolver, thesis_exit, trades
from .trades import Invalid, NotFound, _j, audit, local_date

TradesErrors = trades.TradesError
log = logging.getLogger(__name__)

IGNORE_REASONS = [
    "I disagree with the rule",
    "Waiting for results",
    "Waiting for long-term tax",
    "Will sell later",
    "Other",
]
ADVICE_COLS = ("id", "trade_id", "holding_id", "market", "advice_date", "rule", "action", "frac", "qty", "headline", "reason",
               "levels", "exit_plan_version", "extra", "created_at")  # fmt: skip


# ----------------------------------------------------------------------------- advice rows and their state
def _advice_dict(r, state, done) -> dict:
    a = dict(zip(ADVICE_COLS, r, strict=True))
    a["state"] = state if a["action"] == "sell" else "info"
    a["qty_done"] = done
    a["created_at"] = a["created_at"].isoformat(timespec="seconds")
    return a


def advice_state(conn, advice_id: int) -> str:
    r = conn.execute("SELECT state FROM exit_advice_actions WHERE advice_id = %s ORDER BY at DESC, id DESC LIMIT 1",
                     (advice_id,)).fetchone()  # fmt: skip
    return "new" if r is None or r[0] == "undone" else r[0]


def _advice_for(conn, where: str, args: tuple) -> list[dict]:
    paper.float_numeric(conn)
    rows = conn.execute(
        f"""SELECT {', '.join('a.' + c for c in ADVICE_COLS)},
                   (SELECT state FROM exit_advice_actions x WHERE x.advice_id = a.id ORDER BY x.at DESC, x.id DESC LIMIT 1),
                   (SELECT coalesce(sum(f.qty), 0) FROM fills f WHERE f.advice_id = a.id AND f.deleted_at IS NULL)
            FROM exit_advice a WHERE {where} ORDER BY a.advice_date DESC, a.id DESC""", args).fetchall()  # fmt: skip
    out = []
    for r in rows:
        st = r[-2]
        out.append(_advice_dict(r[:-2], "new" if st in (None, "undone") else st, float(r[-1])))
    return out


def advice_for_trade(conn, trade_id: int) -> list[dict]:
    return _advice_for(conn, "a.trade_id = %s", (trade_id,))


def advice_for_holding(conn, holding_id: int) -> list[dict]:
    return _advice_for(conn, "a.holding_id = %s", (holding_id,))


def pending_advice(conn, market: str) -> list[dict]:
    """Unresolved sell advice for open trades and active holdings, newest first (an old one stays on top)."""
    rows = _advice_for(conn, "a.market = %s AND a.action = 'sell'", (market,))
    live_t = {r[0]: r[1:] for r in conn.execute(
        "SELECT t.id, t.symbol, t.qty_open, t.origin FROM trades t JOIN trade_accounts a ON a.id = t.account_id "
        "WHERE a.market = %s AND t.status = 'open'", (market,))}  # fmt: skip
    live_h = {r[0]: r[1:] for r in conn.execute(
        "SELECT id, symbol, qty FROM holdings_existing WHERE market = %s AND active", (market,))}  # fmt: skip
    out = []
    for a in rows:
        if a["state"] not in ("new", "partly"):
            continue
        if a["trade_id"] is not None and a["trade_id"] in live_t:
            sym, qty_open, origin = live_t[a["trade_id"]]
            a |= {"symbol": sym, "kind": "trade", "origin": origin, "qty_open": float(qty_open)}
        elif a["holding_id"] is not None and a["holding_id"] in live_h:
            a |= {
                "symbol": live_h[a["holding_id"]][0],
                "kind": "holding",
                "qty_open": float(live_h[a["holding_id"]][1]),
            }
        else:
            continue
        a["qty_left"] = max(0.0, min(a["qty"] - a["qty_done"], a["qty_open"]))
        out.append(a)
    return out


def record_fill_result(conn, advice_id: int, fill_id: int, qty: float, now) -> None:
    """A fill made from an advice line marks it done (all of the advised quantity) or partly done."""
    a = conn.execute("SELECT qty FROM exit_advice WHERE id = %s", (advice_id,)).fetchone()
    if a is None:
        raise NotFound("No such advice.")
    done = float(conn.execute("SELECT coalesce(sum(qty), 0) FROM fills WHERE advice_id = %s AND deleted_at IS NULL",
                              (advice_id,)).fetchone()[0])  # fmt: skip
    state = "done" if done >= float(a[0]) * (1 - 1e-6) else "partly"
    conn.execute("INSERT INTO exit_advice_actions (advice_id, state, qty_done, fill_id) VALUES (%s,%s,%s,%s)",
                 (advice_id, state, done, fill_id))  # fmt: skip


def resolve_advice(
    conn,
    market: str,
    advice_id: int,
    state: str,
    reason: str | None = None,
    note: str | None = None,
) -> dict:
    """'ignored' (a reason is required) or 'undone' (back to new). Done / partly come from a fill made from the advice."""
    r = conn.execute(
        "SELECT market, action FROM exit_advice WHERE id = %s", (advice_id,)
    ).fetchone()
    if r is None or r[0] != market:
        raise NotFound("No such advice.")
    if state == "ignored":
        if not (reason or "").strip():
            raise Invalid("Say why you are ignoring it.")
        if r[1] != "sell":
            raise Invalid("Only sell advice needs an answer.")
    elif state != "undone":
        raise Invalid(
            "Mark it Done by entering the sell (the form opens pre-filled); you can Ignore it or undo."
        )
    conn.execute("INSERT INTO exit_advice_actions (advice_id, state, reason, note) VALUES (%s,%s,%s,%s)",
                 (advice_id, state, reason, note))  # fmt: skip
    conn.commit()
    return {"id": advice_id, "state": advice_state(conn, advice_id)}


# ----------------------------------------------------------------------------- positions
def _start_index(ind: pd.DataFrame, d: dt.date) -> int | None:
    """First bar on or after `d` (the entry session)."""
    pos = ind.index.searchsorted(pd.Timestamp(d))
    return int(pos) if pos < len(ind) else None


def trade_position(
    conn, market: str, t: dict, ind: pd.DataFrame, xcfg: dict
) -> exits.Position | None:
    s = _start_index(ind, t["opened_on"])
    if s is None:
        return None
    done = {
        r[0]
        for r in conn.execute(
            "SELECT rule FROM exit_advice WHERE trade_id = %s AND (action = 'sell' OR rule = 't1_trail')", (t["id"],)
        )
    }
    return exits.Position(entry=float(t["entry_avg"]), start_i=s, qty=float(t["qty_open"]), levels=t["levels"], market=market,
                          t1_advised=bool({"t1", "t1_trail"} & done), exhaustion_advised="exhaustion" in done)  # fmt: skip


def holdings(conn, market: str, active_only: bool = True) -> list[dict]:
    paper.float_numeric(conn)
    cols = (
        "id",
        "market",
        "broker",
        "symbol",
        "qty",
        "avg_price",
        "buy_date",
        "added_on",
        "ref_close",
        "levels",
        "active",
        "note",
        "exit_mode",
        "review_date",
        "thesis",
        "from_trade_id",
    )
    rows = conn.execute(f"SELECT {', '.join(cols)} FROM holdings_existing WHERE market = %s {'AND active' if active_only else ''} "
                        "ORDER BY symbol, id", (market,)).fetchall()  # fmt: skip
    out = [dict(zip(cols, r, strict=True)) for r in rows]
    for h in out:
        h["exit_mode"] = "thesis"  # v0 is for Trades-slot positions only; run_advice stores this on the row (rows written before were v0)
    return out


def holding_position(conn, market: str, h: dict, ind: pd.DataFrame) -> exits.Position | None:
    """The plan for an existing holding starts the day it was added (its close), not at the average price."""
    added_i = int(ind.index.searchsorted(pd.Timestamp(h["added_on"]), side="right")) - 1
    if added_i < 0:
        return None
    done = {
        r[0]
        for r in conn.execute(
            "SELECT rule FROM exit_advice WHERE holding_id = %s AND (action = 'sell' OR rule = 't1_trail')", (h["id"],)
        )
    }
    return exits.Position(entry=float(h["ref_close"]), start_i=added_i + 1, qty=float(h["qty"]), levels=h["levels"], market=market,
                          t1_advised=bool({"t1", "t1_trail"} & done), exhaustion_advised="exhaustion" in done, meta={"basis": "close"})  # fmt: skip


def add_holding(conn, market: str, *, symbol: str, qty: float, avg_price: float, broker: str | None = None,
                buy_date: dt.date | None = None, added_on: dt.date | None = None, note: str | None = None,
                exit_mode: str = "thesis", review_date: dt.date | None = None, thesis: str | None = None,
                from_trade_id: int | None = None, commit: bool = True) -> dict:  # fmt: skip
    """An existing holding (outside the test budget). The plan starts from its close on `added_on`. `exit_mode` is `v0`
    (the exit engine) or `thesis` (no price stop; see thesis_exit.py); a thesis holding gets a review date, six months after
    the buy by default."""
    paper.float_numeric(conn)
    symbol = symbol.upper().strip()
    qty, avg_price = float(qty), float(avg_price)
    if qty <= 0 or avg_price <= 0:
        raise Invalid("Quantity and average price must be positive.")
    if not conn.execute(
        "SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)
    ).fetchone():
        raise NotFound(f"No stock called {symbol}.")
    added_on = added_on or local_date(market, paper.now_utc())
    xcfg = exits.load_config(market=market)
    bars = trades.load_bars(conn, market, symbol, added_on, n=300, adjust=True)
    if len(bars) < 30:
        raise Invalid(f"Not enough price history for {symbol} to plan its exits.")
    ind = exits.indicators(bars, xcfg)
    ref = float(ind["close"].iloc[-1])
    lv = exits.make_levels(ind, len(ind) - 1, ref, xcfg) | {
        "signal_date": bars.index[-1].date().isoformat()
    }
    if market == "IN" and abs(qty - round(qty)) > 1e-9:
        raise Invalid("Indian shares are held whole.")
    if exit_mode not in thesis_exit.MODES:
        raise Invalid("Exit mode is v0 or thesis.")
    exit_mode = "thesis"  # holdings are never run on the v0 trade engine (its stop and partial sells are for a 6-slot swing trade)
    if exit_mode == "thesis" and review_date is None:
        review_date = thesis_exit.default_review(buy_date or bars.index[-1].date())
    acct = trades.get_account(conn, market)
    hid = conn.execute(
        "INSERT INTO holdings_existing (market, broker, symbol, qty, avg_price, buy_date, added_on, ref_close, levels, note, "
        "exit_mode, review_date, thesis, from_trade_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s) RETURNING id",
        (market, broker or (acct["broker"] if acct else ("Groww" if market == "IN" else "INDmoney")), symbol, qty, avg_price,
         buy_date, bars.index[-1].date(), ref, _j(lv), note, exit_mode, review_date, thesis, from_trade_id)).fetchone()[0]  # fmt: skip
    audit(
        conn,
        "holdings_existing",
        hid,
        "*",
        None,
        _j({"symbol": symbol, "qty": qty, "avg": avg_price, "exit_mode": exit_mode}),
    )
    if commit:
        conn.commit()
    return next(h for h in holdings(conn, market) if h["id"] == hid)


def update_holding(conn, market: str, holding_id: int, changes: dict) -> dict:
    h = next((x for x in holdings(conn, market) if x["id"] == holding_id), None)
    if h is None:
        raise NotFound("No such holding.")
    if changes.get("exit_mode") == "v0":
        raise Invalid("v0 is the exit engine for Trades positions. A holding follows its My Book bucket and thesis rules.")
    if changes.get("exit_mode") == "thesis" and not changes.get("review_date") and not h["review_date"]:
        changes = changes | {"review_date": thesis_exit.default_review(changes.get("buy_date") or h)}
    for k, v in changes.items():
        if k not in ("qty", "avg_price", "buy_date", "note", "broker", "exit_mode", "review_date", "thesis") or v is None:
            continue
        if k in ("qty", "avg_price") and float(v) <= 0:
            raise Invalid("Quantity and average price must be positive.")
        if k == "exit_mode" and v not in thesis_exit.MODES:
            raise Invalid("Exit mode is v0 or thesis.")
        conn.execute(f"UPDATE holdings_existing SET {k} = %s WHERE id = %s", (v, holding_id))
        audit(conn, "holdings_existing", holding_id, k, h[k], v)
    conn.commit()
    return next(x for x in holdings(conn, market) if x["id"] == holding_id)


def trade_holding(conn, market: str, holding_id: int, side: str, qty: float, price: float) -> dict:
    """Record a buy (more shares: the average price becomes the weighted average) or a sell (fewer shares; selling them all
    closes the holding). Existing holdings sit outside the test budget, so cash and the ledger are not touched.
    The exit plan keeps starting from the day the holding was first added."""
    h = next((x for x in holdings(conn, market) if x["id"] == holding_id), None)
    if h is None:
        raise NotFound("No such holding.")
    qty, price = float(qty), float(price)
    if side not in ("buy", "sell"):
        raise Invalid("Buy or sell.")
    if qty <= 0 or price <= 0:
        raise Invalid("Quantity and price must be positive.")
    if market == "IN" and abs(qty - round(qty)) > 1e-9:
        raise Invalid("Indian shares are held whole.")
    have, avg = float(h["qty"]), float(h["avg_price"])
    note = f"{side} {qty:g} @ {price:g}"
    if side == "buy":
        new_qty = have + qty
        new_avg = (have * avg + qty * price) / new_qty
        conn.execute("UPDATE holdings_existing SET qty = %s, avg_price = %s WHERE id = %s", (new_qty, new_avg, holding_id))
        audit(conn, "holdings_existing", holding_id, "qty", have, new_qty, note)
        audit(conn, "holdings_existing", holding_id, "avg_price", avg, new_avg, note)
    else:
        if qty > have + 1e-9:
            raise Invalid(f"You hold {have:g}; you can't sell {qty:g}.")
        left = have - qty
        if left <= 1e-9:
            conn.execute("UPDATE holdings_existing SET active = FALSE WHERE id = %s", (holding_id,))
            audit(conn, "holdings_existing", holding_id, "active", True, False, f"sold all: {note} (average {avg:g})")
        else:
            conn.execute("UPDATE holdings_existing SET qty = %s WHERE id = %s", (left, holding_id))
            audit(conn, "holdings_existing", holding_id, "qty", have, left, f"{note} (average {avg:g})")
    conn.commit()
    return {"id": holding_id, "symbol": h["symbol"], "side": side, "left": 0.0 if side == "sell" and left <= 1e-9 else (new_qty if side == "buy" else left)}


# ----------------------------------------------------------------------------- "Update": the broker's numbers
def latest_adjustments(conn, market: str) -> dict[tuple[str, int], dict]:
    """The latest update (not undone) of each position, for its card: {("trade"|"holding", id): {...}} with Groww's notice when it disagreed."""
    paper.float_numeric(conn)
    out: dict[tuple[str, int], dict] = {}
    for r in conn.execute(
        "SELECT id, kind, coalesce(trade_id, holding_id), at, old_qty, old_avg, new_qty, new_avg, note, groww_qty, groww_avg, groww_seen_at, groww_state "
        "FROM position_adjustments WHERE market = %s AND undone_at IS NULL ORDER BY at, id", (market,)):  # fmt: skip
        g = {"qty": float(r[9]), "avg": float(r[10]), "seen_at": r[11], "state": r[12]} if r[12] else None
        out[(r[1], r[2])] = {"id": r[0], "at": r[3], "old_qty": float(r[4]), "old_avg": float(r[5]), "qty": float(r[6]), "avg": float(r[7]),
                             "note": r[8], "groww": g if g and g["state"] == "open" else None}  # fmt: skip
    return out


def _mybook_correction(conn, market: str, h: dict, new_qty: float, why: str) -> int | None:
    """Brings My Book's log in line with the quantity the owner just set: an 'open'-kind event (no decision: out of the decision log and the cost
    drag) for the difference, at the last close, so the time-weighted return counts it as money in or out, not as a gain or a loss, and the
    "log adds up to X but you hold Y" warning clears. None when My Book has not seen the holding yet (its first event is the position as it
    stands) or the log already agrees."""
    from . import mybook as M
    from . import mybook_reconcile as MR

    if not M._events(conn, h["id"]):
        return None
    d = paper.last_session(conn, market) or dt.date.today()
    net = MR.log_net(conn, market, h)
    delta = float(new_qty) - net
    if abs(delta) <= 1e-6:
        return None
    then = delta * MR.split_factor(conn, market, h["symbol"], d)  # shares as they were counted on that day
    if market == "IN":
        then = float(round(then))
    if abs(then) <= 1e-9:
        return None
    px = MR._close_on(conn, market, h, d)
    pos = conn.execute("SELECT bucket FROM mybook_positions WHERE holding_id = %s", (h["id"],)).fetchone()
    return conn.execute(
        "INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason, system_view) "
        "VALUES (%s,%s,%s,%s,'open',%s,%s,%s,%s,%s::jsonb) RETURNING id",
        (market, h["id"], h["symbol"], pos[0] if pos else None, d, then, px, why,
         _j({"opening_balance": True, "assumed": False, "adjustment": True, "log": round(net, 6), "held": float(new_qty)}))).fetchone()[0]  # fmt: skip


def adjust_holding(conn, market: str, holding_id: int, *, qty: float, avg: float, note: str | None = None, by: str = "owner",
                   commit: bool = True) -> dict:  # fmt: skip
    """"Update" of an Existing holding: its quantity and average price become the broker's numbers (both required; use Sell to close).
    Audited, undoable, and My Book gets a correction event so its return does not move."""
    paper.float_numeric(conn)
    qty, avg = float(qty), float(avg)
    if qty <= 0 or avg <= 0:
        raise Invalid("Quantity and average price must be more than zero. To close the holding, record a sale.")
    if market == "IN" and abs(qty - round(qty)) > 1e-9:
        raise Invalid("Indian shares are held whole.")
    h = next((x for x in holdings(conn, market) if x["id"] == holding_id), None)
    if h is None:
        raise NotFound("No such holding.")
    old_qty, old_avg = float(h["qty"]), float(h["avg_price"])
    if abs(qty - old_qty) <= 1e-9 and abs(avg - old_avg) <= max(0.005, avg * 1e-6):
        raise Invalid(f"Those are already the numbers on file for {h['symbol']}.")
    note = (note or "").strip() or None
    conn.execute("UPDATE holdings_existing SET qty = %s, avg_price = %s WHERE id = %s", (qty, avg, holding_id))
    why = f"updated by hand to {qty:g} @ {avg:g} (was {old_qty:g} @ {old_avg:g})" + (f": {note}" if note else "")
    for k, o, n in (("qty", old_qty, qty), ("avg_price", old_avg, avg)):
        if o != n:
            audit(conn, "holdings_existing", holding_id, k, o, n, why)
    ev = _mybook_correction(conn, market, h, qty, f"update: {why} (not a decision)")
    aid = conn.execute("INSERT INTO position_adjustments (market, kind, holding_id, symbol, old_qty, old_avg, new_qty, new_avg, note, made_by, mybook_event_id) "
                       "VALUES (%s,'holding',%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                       (market, holding_id, h["symbol"], old_qty, old_avg, qty, avg, note, by, ev)).fetchone()[0]  # fmt: skip
    if commit:
        conn.commit()
    return {"id": holding_id, "symbol": h["symbol"], "kind": "holding", "adjustment_id": aid, "old": [old_qty, old_avg], "new": [qty, avg]}


def adjust_position(conn, market: str, symbol: str, *, qty: float, avg: float, note: str | None = None, target: str | None = None,
                    by: str = "owner") -> dict:  # fmt: skip
    """"Update" a Trades-slot position or an Existing holding to the broker's numbers. A stock that is both needs `target` ('trade' or 'holding').
    Pending advice of the stock is withdrawn right away (it was written on the old numbers); the next advice run decides afresh on the new average."""
    symbol = symbol.upper().strip()
    acct = trades.get_account(conn, market)
    t = next((x for x in (trades.open_trades(conn, acct["id"]) if acct else []) if x["symbol"] == symbol), None)
    h = next((x for x in holdings(conn, market) if x["symbol"] == symbol), None)
    if target not in (None, "trade", "holding"):
        raise Invalid("Target is trade or holding.")
    if t is not None and h is not None and target is None:
        raise Invalid(f"{symbol} is both a Trades position and an existing holding. Say which one to update.")
    kind = target or ("trade" if t is not None else "holding" if h is not None else None)
    if kind is None or (kind == "trade" and t is None) or (kind == "holding" and h is None):
        raise NotFound(f"{symbol} is not an open Trades position or an existing holding.")
    r = (trades.adjust_trade(conn, market, t["id"], qty=qty, avg=avg, note=note, by=by, commit=False) if kind == "trade"
         else adjust_holding(conn, market, h["id"], qty=qty, avg=avg, note=note, by=by, commit=False))
    D = paper.last_session(conn, market)
    if D is not None:
        expire_stale(conn, market, D, symbols=[symbol], commit=False,
                     force=f"you updated {symbol} to {float(qty):g} @ {float(avg):g}; the advice was written on the old numbers and the next run decides afresh")
    conn.commit()
    return r | {"kind": kind, "symbol": symbol}


def undo_adjustment(conn, market: str, adjustment_id: int) -> dict:
    """Takes an update back. A Trades position: its adjust fill is removed (the fills give the previous quantity and average, the previous ladder
    comes back). A holding: the old numbers return, if nothing changed them since, and My Book's correction event is removed."""
    r = conn.execute("SELECT kind, trade_id, holding_id, fill_id, symbol, old_qty, old_avg, new_qty, new_avg, undone_at, mybook_event_id FROM position_adjustments "
                     "WHERE id = %s AND market = %s", (adjustment_id, market)).fetchone()
    if r is None:
        raise NotFound("No such update.")
    if r[9] is not None:
        raise Invalid("That update was already undone.")
    if r[0] == "trade":
        v = trades.delete_fill(conn, market, r[3], "undo of the update")
        return {"kind": "trade", "symbol": r[4], "id": v["id"]}
    h = next((x for x in holdings(conn, market) if x["id"] == r[2]), None)
    if h is None:
        raise Invalid(f"{r[4]} is no longer held.")
    if abs(float(h["qty"]) - float(r[7])) > 1e-6 or abs(float(h["avg_price"]) - float(r[8])) > 0.005:
        raise Invalid(f"{r[4]} changed after that update. Use Edit to set the numbers you want.")
    conn.execute("UPDATE holdings_existing SET qty = %s, avg_price = %s WHERE id = %s", (r[5], r[6], r[2]))
    audit(conn, "holdings_existing", r[2], "qty", r[7], r[5], "undo of the update")
    audit(conn, "holdings_existing", r[2], "avg_price", r[8], r[6], "undo of the update")
    if r[10]:
        conn.execute("DELETE FROM mybook_events WHERE id = %s", (r[10],))
    conn.execute("UPDATE position_adjustments SET undone_at = now() WHERE id = %s", (adjustment_id,))
    conn.commit()
    return {"kind": "holding", "symbol": r[4], "id": r[2]}


def resolve_groww_notice(conn, market: str, adjustment_id: int, choice: str) -> dict:
    """The owner's answer to "Groww says X, you set Y": 'groww' takes Groww's numbers (like an Update, with My Book's correction); 'mine' keeps the
    hand numbers and stops asking until Groww says something different."""
    if choice not in ("groww", "mine"):
        raise Invalid("Use Groww's or keep mine.")
    r = conn.execute("SELECT holding_id, symbol, groww_qty, groww_avg, groww_state FROM position_adjustments WHERE id = %s AND market = %s AND undone_at IS NULL",
                     (adjustment_id, market)).fetchone()
    if r is None or r[4] != "open":
        raise NotFound("There is no open Groww notice for that update.")
    if choice == "mine":
        conn.execute("UPDATE position_adjustments SET groww_state = 'kept' WHERE id = %s", (adjustment_id,))
        conn.commit()
        return {"kind": "holding", "symbol": r[1], "id": r[0], "choice": "mine"}
    out = adjust_holding(conn, market, r[0], qty=float(r[2]), avg=float(r[3]), note="took Groww's numbers", by="owner", commit=False)
    conn.execute("UPDATE position_adjustments SET groww_state = 'used' WHERE id = %s", (adjustment_id,))
    conn.execute("UPDATE position_adjustments SET undone_at = now() WHERE id = %s", (adjustment_id,))  # the hand numbers are replaced: the notice's update is closed
    conn.commit()
    return out | {"choice": "groww"}


def move_trade_to_holding(conn, market: str, trade_id: int, *, mode: str = "thesis", on: dt.date | None = None,
                          review_date: dt.date | None = None, thesis: str | None = None) -> dict:  # fmt: skip
    """Focus plan section 6: an open Trades position becomes an Existing holding (the shares stay where they are; only the
    book-keeping moves), keeping its real buy price and date. One transaction:
      * an in-kind sell fill (source 'move', no fees) at the close of `on` (default the last session), so the slot is free and
        the trade closes; it is left out of the test record and the lane reviews from then on (moved_to_holding_id), but its
        fills, journal and advice stay on the trade;
      * a withdrawal for the same value, so the account's time-weighted return does not move (nothing was sold; no cash came in);
      * the holding, with the trade's average price and first buy date, in exit mode `mode`."""
    paper.float_numeric(conn)
    acct = trades.need_account(conn, market)
    if mode not in thesis_exit.MODES:
        raise Invalid("Exit mode is v0 or thesis.")
    t = conn.execute("SELECT symbol, status, entry_avg, opened_on, qty_open, moved_to_holding_id FROM trades WHERE id = %s AND account_id = %s",
                     (trade_id, acct["id"])).fetchone()  # fmt: skip
    if t is None:
        raise NotFound("No such trade.")
    sym, status, entry, opened_on, qty, moved = t
    if moved is not None:
        raise Invalid(f"{sym} was already moved to Existing holdings.")
    if status != "open" or float(qty) <= 1e-9:
        raise Invalid(f"{sym} is not an open trade.")
    last = trades.last_close(conn, market, sym, on)
    if last is None:
        raise Invalid(f"No price for {sym} to move it at.")
    d, px = last
    qty, entry = float(qty), float(entry)
    when = dt.datetime.combine(d, dt.time(16, 0), tzinfo=trades._tz(market))
    try:
        h = add_holding(conn, market, symbol=sym, qty=qty, avg_price=entry, buy_date=opened_on, added_on=d, exit_mode=mode,
                        review_date=review_date, thesis=thesis if thesis is not None else None, from_trade_id=trade_id,
                        note=f"Moved from Trades (trade {trade_id}) on {d}", commit=False)  # fmt: skip
        fid = conn.execute(
            "INSERT INTO fills (trade_id, side, filled_at, qty, price, fees, fees_detail, source) VALUES (%s,'sell',%s,%s,%s,0,%s::jsonb,'move') RETURNING id",
            (trade_id, when, qty, px, _j({"moved_to_holding": h["id"], "estimated": False}))).fetchone()[0]  # fmt: skip
        trades.audit(conn, "fills", fid, "*", None, _j({"side": "sell", "qty": qty, "price": px, "source": "move"}), "moved to Existing holdings")
        trades.rebuild_trade(conn, trade_id)
        conn.execute("UPDATE trades SET moved_to_holding_id = %s WHERE id = %s", (h["id"], trade_id))
        trades.audit(conn, "trades", trade_id, "moved_to_holding_id", None, h["id"], f"moved to Existing holdings at {px:g} on {d}")
        value = round(qty * px, 4)
        st = trades._lot_state(trades.trade_fills(conn, trade_id))
        basis = round(qty * (st["entry_avg"] + st["buy_fees"] / st["qty_bought"]), 4) if st["qty_bought"] else value
        conn.execute("INSERT INTO cash_ledger (account_id, entry_date, kind, amount, note, end_of_day, basis) VALUES (%s,%s,'withdrawal',%s,%s,TRUE,%s)",
                     (acct["id"], d, -value, f"{sym} moved to Existing holdings in kind (the shares were not sold)", basis))  # fmt: skip
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return {"trade_id": trade_id, "holding": h, "moved_at": px, "moved_on": d, "value": value}


def move_trades(conn, market: str, symbols: list[str], **kw) -> list[dict]:
    """Moves the open trade of each symbol; a symbol with no open trade is reported, not fatal."""
    acct = trades.need_account(conn, market)
    out = []
    for s in [x.upper().strip() for x in symbols if x.strip()]:
        r = conn.execute("SELECT id FROM trades WHERE account_id = %s AND symbol = %s AND status = 'open' ORDER BY opened_on, id", (acct["id"], s)).fetchall()
        if not r:
            out.append({"symbol": s, "error": "no open trade"})
            continue
        for (tid,) in r:
            try:
                m = move_trade_to_holding(conn, market, tid, **kw)
                out.append({"symbol": s, "trade_id": tid, "holding_id": m["holding"]["id"], "price": m["moved_at"], "on": m["moved_on"], "value": m["value"]})
            except TradesErrors as e:
                out.append({"symbol": s, "trade_id": tid, "error": str(e)})
    return out


def remove_holding(conn, market: str, holding_id: int, reason: str | None = None) -> None:
    h = next((x for x in holdings(conn, market) if x["id"] == holding_id), None)
    if h is None:
        raise NotFound("No such holding.")
    conn.execute("UPDATE holdings_existing SET active = FALSE WHERE id = %s", (holding_id,))
    audit(conn, "holdings_existing", holding_id, "active", True, False, reason)
    conn.commit()


# ----------------------------------------------------------------------------- holdings file import
_HEAD = {
    "symbol": re.compile(
        r"^(symbol|ticker|trading ?symbol|scrip|instrument|stock ?name|stock|name|company)$",
        re.IGNORECASE,
    ),
    "isin": re.compile(r"^isin", re.IGNORECASE),
    "qty": re.compile(
        r"^(quantity|qty|shares|units|holding qty|quantity available)", re.IGNORECASE
    ),
    "avg": re.compile(r"^(avg|average)[ .]*(buy|cost|price)?|^buy ?avg|^average", re.IGNORECASE),
    "buy_date": re.compile(r"^(buy|purchase|acquisition) ?date", re.IGNORECASE),
}


def parse_holdings_file(content: bytes, filename: str, conn=None, market: str = "IN") -> dict:
    """Reads a Groww / INDmoney holdings export (CSV or XLSX): finds the header row, maps the columns, and
    resolves symbols against the instruments table. Rows it can't place come back with `symbol: None` and
    candidate names so the owner can pick; nothing is saved here."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm")):
        raw = pd.read_excel(io.BytesIO(content), header=None, dtype=object)
    elif name.endswith((".csv", ".txt")):
        import csv

        lines = [
            r
            for r in csv.reader(io.StringIO(content.decode("utf-8-sig", errors="replace")))
            if any(c.strip() for c in r)
        ]
        width = max((len(r) for r in lines), default=0)
        raw = pd.DataFrame([r + [None] * (width - len(r)) for r in lines], dtype=object)
    else:
        raise Invalid("Upload a .csv or .xlsx holdings export.")
    head_i, cols = None, {}
    for i in range(min(len(raw), 40)):
        row = [str(x).strip() if pd.notna(x) else "" for x in raw.iloc[i]]
        found = {}
        for j, cell in enumerate(row):
            for key, rx in _HEAD.items():
                if key not in found and cell and rx.search(cell):
                    found[key] = j
        if "qty" in found and "avg" in found and ("symbol" in found or "isin" in found):
            head_i, cols = i, found
            break
    if head_i is None:
        return {"ok": False, "reason": "Couldn't find columns for stock, quantity and average price.", "rows": [],
                "columns": [str(x) for x in raw.iloc[0].tolist()] if len(raw) else []}  # fmt: skip
    rows, out = raw.iloc[head_i + 1 :], []
    for _, r in rows.iterrows():
        sym_cell = (
            str(r.iloc[cols["symbol"]]).strip()
            if "symbol" in cols and pd.notna(r.iloc[cols["symbol"]])
            else ""
        )
        try:
            qty = float(str(r.iloc[cols["qty"]]).replace(",", ""))
            avg = float(str(r.iloc[cols["avg"]]).replace(",", ""))
        except ValueError:
            continue
        if qty <= 0 or not sym_cell:
            continue
        bd = None
        if "buy_date" in cols and pd.notna(r.iloc[cols["buy_date"]]):
            try:
                bd = pd.to_datetime(r.iloc[cols["buy_date"]], dayfirst=True).date().isoformat()
            except (ValueError, TypeError):
                bd = None
        sym, cands = None, []
        if conn is not None:
            up = sym_cell.upper().replace(" LIMITED", "").replace(" LTD", "").strip()
            hit = conn.execute(
                "SELECT symbol FROM instruments WHERE market = %s AND symbol = %s LIMIT 1",
                (market, up.replace(" ", "")),
            ).fetchone()
            if hit:
                sym = hit[0]
            else:
                cands = [x[0] for x in conn.execute(
                    "SELECT DISTINCT symbol FROM instruments WHERE market = %s AND upper(name) LIKE %s ORDER BY symbol LIMIT 5",
                    (market, f"%{up}%")).fetchall()]  # fmt: skip
                if len(cands) == 1:
                    sym, cands = cands[0], []
        out.append(
            {
                "name": sym_cell,
                "symbol": sym,
                "candidates": cands,
                "qty": qty,
                "avg_price": avg,
                "buy_date": bd,
            }
        )
    return {"ok": True, "rows": out, "unresolved": [r["name"] for r in out if r["symbol"] is None]}


def decode_upload(b64: str) -> bytes:
    try:
        return base64.b64decode(b64, validate=False)
    except (ValueError, TypeError) as e:
        raise Invalid("The file could not be read.") from e


# ----------------------------------------------------------------------------- corporate actions
def demerger_rules(market: str) -> list[dict]:
    import tomllib

    path = trades.CONFIG_DIR / "corporate_actions.toml"
    if not path.exists():
        return []
    with open(path, "rb") as f:
        return [r for r in tomllib.load(f).get("demerger", []) if r.get("market") == market]


def apply_demergers(conn, market: str, upto: dt.date) -> list[dict]:
    """A demerger of an Existing holding (config/corporate_actions.toml): the shares received are added as holdings with their share of the
    parent's cost, the parent is closed (or keeps the rest of its cost). Same buy date, broker, bucket and thesis mode. Once per holding."""
    notices: list[dict] = []
    for rule in demerger_rules(market):
        ex = rule["ex_date"]
        if ex > upto:
            continue
        sym = rule["symbol"]
        for h in [x for x in holdings(conn, market) if x["symbol"] == sym]:
            key = f"{ex}:demerger:{sym}"
            if (h["buy_date"] or h["added_on"]) > ex:
                continue  # bought after the ex-date: there is nothing to split
            if conn.execute("SELECT 1 FROM trade_audit WHERE table_name = 'holdings_existing' AND row_id = %s AND field = 'corporate_action' AND new = %s",
                            (h["id"], key)).fetchone():  # fmt: skip
                continue
            qty, cost = float(h["qty"]), float(h["qty"]) * float(h["avg_price"])
            kids = rule["children"]
            shares = rule.get("cost_split")
            if shares is None:
                px = []
                for k in kids:
                    b = trades.load_bars(conn, market, k["symbol"], ex + dt.timedelta(days=20), n=2000)
                    b = b[b.index >= pd.Timestamp(ex)] if len(b) else b
                    px.append(float(b["close"].iloc[0]) * float(k["per_share"]) if len(b) else None)
                if any(p is None for p in px):
                    notices.append({"symbol": sym, "ex_date": ex, "text": f"{sym}: demerger into {', '.join(k['symbol'] for k in kids)} needs the cost split: no first close stored for every child (set cost_split in config/corporate_actions.toml)."})
                    continue
                total = sum(px)
                shares = [p / total for p in px]  # the whole cost goes to the children; set cost_split when the parent keeps some
            try:
                new = []
                for k, sh in zip(kids, shares, strict=True):
                    kq = qty * float(k["per_share"])
                    if market == "IN":
                        kq = float(round(kq))
                    new.append(add_holding(conn, market, symbol=k["symbol"], qty=kq, avg_price=cost * float(sh) / kq, broker=h["broker"], buy_date=h["buy_date"],
                                           added_on=upto, note=f"from the demerger of {sym} (ex {ex}); cost split {float(sh) * 100:.1f}%", exit_mode="thesis",
                                           review_date=h["review_date"], thesis=h["thesis"], commit=False))  # fmt: skip
                kept = max(0.0, 1.0 - sum(float(x) for x in shares)) if rule.get("parent_keeps") else 0.0
                if kept > 1e-9:
                    conn.execute("UPDATE holdings_existing SET avg_price = %s WHERE id = %s", (cost * kept / qty, h["id"]))
                else:
                    conn.execute("UPDATE holdings_existing SET active = FALSE WHERE id = %s", (h["id"],))
                audit(conn, "holdings_existing", h["id"], "corporate_action", None, key, rule.get("note") or "demerger")
                for nh in new:
                    audit(conn, "holdings_existing", nh["id"], "corporate_action", None, f"{key}:child", f"from {sym}")
                    pos = conn.execute("SELECT bucket, theme_id, plan, note FROM mybook_positions WHERE holding_id = %s", (h["id"],)).fetchone()
                    if pos:
                        conn.execute("INSERT INTO mybook_positions (holding_id, market, symbol, bucket, theme_id, plan, note, assigned_on) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                                     (nh["id"], market, nh["symbol"], pos[0], pos[1], _j(pos[2] or {}), pos[3], upto))  # fmt: skip
                conn.commit()
                notices.append({"symbol": sym, "ex_date": ex, "text": f"{sym}: {rule.get('note') or 'demerger'}. {qty:g} shares became " + ", ".join(f"{n['qty']:g} {n['symbol']} at {n['avg_price']:.2f}" for n in new) + "."})
            except (Invalid, NotFound) as e:
                conn.rollback()
                notices.append({"symbol": sym, "ex_date": ex, "text": f"{sym}: demerger could not be applied ({e}); add the new shares by hand."})
    return notices


def apply_corporate_actions(conn, market: str, upto: dt.date) -> list[dict]:
    """Splits and bonuses (factor < 1) after a position was opened or added multiply the quantity and divide the
    average price; the frozen levels scale the same way. Done once per action (an audit row records it).
    Consolidations (factor > 1) are reported, not applied."""
    notices: list[dict] = apply_demergers(conn, market, upto)
    acct = trades.get_account(conn, market)
    targets: list[tuple[str, int, str, dt.date]] = []
    if acct:
        targets += [
            ("trades", t["id"], t["symbol"], t["opened_on"])
            for t in trades.open_trades(conn, acct["id"])
        ]
    targets += [
        ("holdings_existing", h["id"], h["symbol"], h["added_on"]) for h in holdings(conn, market)
    ]
    for table, rid, sym, since in targets:
        acts = conn.execute(
            "SELECT ex_date, kind, factor, subject FROM corporate_actions WHERE market = %s AND symbol = %s AND factor IS NOT NULL "
            "AND factor <> 1 AND ex_date > %s AND ex_date <= %s ORDER BY ex_date", (market, sym, since, upto)).fetchall()  # fmt: skip
        for ex, kind, f, subject in acts:
            f = float(f)
            key = f"{ex}:{kind}:{subject}"
            if conn.execute("SELECT 1 FROM trade_audit WHERE table_name = %s AND row_id = %s AND field = 'corporate_action' AND new = %s",
                            (table, rid, key)).fetchone():  # fmt: skip
                continue
            if f > 1:
                notices.append(
                    {
                        "symbol": sym,
                        "ex_date": ex,
                        "text": f"{sym}: {subject} (a consolidation) needs adjusting by hand.",
                    }
                )
                continue
            if table == "trades":
                _scale_trade(conn, market, rid, ex, f, subject)
            else:
                _scale_holding(conn, rid, f)
            audit(conn, table, rid, "corporate_action", None, key, subject)
            notices.append(
                {
                    "symbol": sym,
                    "ex_date": ex,
                    "text": f"{sym}: {subject} applied (quantity x{1 / f:g}, prices x{f:g}).",
                }
            )
    conn.commit()
    return notices


def _scale_levels(levels: dict, f: float) -> dict:
    out = dict(levels)
    for k in ("stop", "t1", "disaster", "entry"):
        if out.get(k) is not None:
            out[k] = round(float(out[k]) * f, 6)
    return out


def _scale_trade(conn, market: str, trade_id: int, ex: dt.date, f: float, subject: str) -> None:
    fills = trades.trade_fills(conn, trade_id)
    held = sum(
        (x["qty"] if x["side"] == "buy" else -x["qty"] if x["side"] == "sell"
         else float((x.get("adjust") or {}).get("new_qty", x["qty"])) - float((x.get("adjust") or {}).get("old_qty", x["qty"])))  # an update: the shares it added or took away
        for x in fills
        if local_date(market, x["filled_at"]) < ex
    )
    extra = round(held * (1 / f - 1), 6)
    if market == "IN":
        extra = float(round(extra))
    if extra > 0:
        at = dt.datetime.combine(ex, dt.time(9, 15), tzinfo=trades._tz(market))
        conn.execute(
            "INSERT INTO fills (trade_id, side, filled_at, qty, price, fees, fees_detail, source) "
            "VALUES (%s,'buy',%s,%s,0,0,%s::jsonb,'import')", (trade_id, at, extra, _j({"corporate_action": subject})))  # fmt: skip
    lv = conn.execute("SELECT levels FROM trades WHERE id = %s", (trade_id,)).fetchone()[0]
    conn.execute(
        "UPDATE trades SET levels = %s::jsonb WHERE id = %s", (_j(_scale_levels(lv, f)), trade_id)
    )
    trades.rebuild_trade(conn, trade_id)


def _scale_holding(conn, holding_id: int, f: float) -> None:
    row = conn.execute(
        "SELECT qty, avg_price, ref_close, levels FROM holdings_existing WHERE id = %s",
        (holding_id,),
    ).fetchone()
    qty, avg, ref, lv = float(row[0]), float(row[1]), float(row[2]), row[3]
    conn.execute("UPDATE holdings_existing SET qty = %s, avg_price = %s, ref_close = %s, levels = %s::jsonb WHERE id = %s",
                 (round(qty / f, 6), avg * f, ref * f, _j(_scale_levels(lv, f)), holding_id))  # fmt: skip


# ----------------------------------------------------------------------------- the nightly run
def _results_by_symbol(
    conn, market: str, d: dt.date, symbols: list[str]
) -> dict[str, list[pd.Timestamp]]:
    ev = events_mod.load_events(conn, market, d - dt.timedelta(days=3), d + dt.timedelta(days=21))
    if len(ev):
        ev = ev.loc[ev["symbol"].isin(symbols)]
    rd = movers.results_dates(ev)
    out: dict[str, list[pd.Timestamp]] = {}
    for _, r in rd.iterrows():
        out.setdefault(r["symbol"], []).append(pd.Timestamp(r["filing_date"]))
    return out


def weak_ctx(weak: dict | None) -> dict:
    """The p_hold guard's input: two weak quarters in a row (thesis_exit.weak_from_rows), as the engine's context keys."""
    if not weak or not weak.get("weak"):
        return {"weak_quarters": False}
    q = weak["quarters"]
    pct = lambda v: "n/a" if v is None else f"{v * 100:+.0f}%"
    return {"weak_quarters": True, "weak_reason": "; ".join(f"{x['period_end']}: sales {pct(x['rev_yoy'])}, profit {pct(x['np_yoy'])}" for x in q)}


def build_ctx(ev: dict | None, results: list[pd.Timestamp], next_sessions: list[dt.date], weak: dict | None = None, xcfg: dict | None = None) -> dict:
    """The engine's context. The red exit reads only risk checks (config/exits.toml [red]); a red from an entry-quality check (G1 source
    tested, G3, E2-E4 ...) leaves the verdict amber for the exit advice and is listed under `entry_info` (information, never a sale)."""
    checks = (ev or {}).get("checks") or []
    c1 = next((c for c in checks if c.get("id") == "C1" and c.get("status") == "red"), None)
    sp = exits.split_checks(checks, xcfg)
    red_text = next((c["evidence"] for c in sp["risk_red"]), None)
    support = any(c.get("id") in ("H1", "H2") and c.get("status") == "support" for c in checks)
    return {"verdict": exits.risk_verdict(ev, xcfg), "evaluator_verdict": (ev or {}).get("verdict"), "entry_info": sp["entry_info"],
            "news_shock": bool(c1), "reason": (c1 or {}).get("evidence") or red_text,
            "results_dates": results, "results_supported": support, "next_sessions": next_sessions} | weak_ctx(weak)  # fmt: skip


def _store_advice(
    conn, market: str, adv: dict, *, trade_id=None, holding_id=None, d: dt.date
) -> int | None:
    """Stores one advice unless there is already one for this stock and evening, or an unresolved one with the same
    rule is still waiting (it stays on top). An older unresolved sell with a different rule is superseded."""
    col = "trade_id" if trade_id is not None else "holding_id"
    sid = trade_id if trade_id is not None else holding_id
    same_day = conn.execute(
        f"SELECT id FROM exit_advice WHERE {col} = %s AND advice_date = %s", (sid, d)
    ).fetchone()
    if same_day:
        return None
    prior = _advice_for(conn, f"a.{col} = %s", (sid,))
    if adv["action"] == "sell":
        for p in prior:
            if (
                p["action"] == "sell"
                and p["state"] in ("new", "partly")
                and p["rule"] == adv["rule"]
            ):
                return None
    else:
        recent = [p for p in prior if p["rule"] == adv["rule"] and (d - p["advice_date"]).days <= 3]
        if recent:
            return None
    extra = {k: adv[k] for k in ("warning", "tax_saving", "hold_until", "soft_reason", "soft_rule", "partial_note", "soft", "close", "policy")
             if adv.get(k) is not None}  # fmt: skip
    aid = conn.execute(
        f"INSERT INTO exit_advice ({col}, market, advice_date, rule, action, frac, qty, headline, reason, levels, "
        "exit_plan_version, extra) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s::jsonb) RETURNING id",
        (sid, market, d, adv["rule"], adv["action"], adv["frac"], adv["qty"], adv["headline"], adv["reason"], _j(adv["state"]),
         adv["version"], _j(extra))).fetchone()[0]  # fmt: skip
    if adv["action"] == "sell":
        for p in prior:
            if (
                p["action"] == "sell"
                and p["state"] in ("new", "partly")
                and p["rule"] != adv["rule"]
            ):
                conn.execute("INSERT INTO exit_advice_actions (advice_id, state, superseded_by) VALUES (%s,'superseded',%s)",
                             (p["id"], aid))  # fmt: skip
    return aid


def expire_stale(conn, market: str, D: dt.date, *, prices: dict[str, float] | None = None, symbols: list[str] | None = None,
                 force: str | None = None, commit: bool = True) -> list[dict]:  # fmt: skip
    """Withdraws unresolved sell advice whose trigger is gone, with the reason on the log (state 'expired'; the owner can still see it):
      * a v0 advice on an Existing holding (holdings follow the thesis rules and their My Book bucket, not the Trades-slot engine);
      * "back in profit, at your target" when, on the holding's CURRENT average (Groww's, or the one the owner set) and the last close, the
        net gain is under the target: the advice was written on another cost basis, so the card and the advice contradicted each other;
      * "results due soon" once the results date has passed (or no results date is known any more);
      * a soft rule that is older than `[advice] soft_expire_days` (config/trades.toml).
    `symbols` limits it to those stocks (after a write on one position); `force` withdraws every pending advice of them with that reason
    (the position was updated to the broker's numbers: the advice was written on the old ones and the next run decides afresh)."""
    pend = pending_advice(conn, market)
    if symbols is not None:
        pend = [a for a in pend if a["symbol"] in set(symbols)]
    if not pend:
        return []
    hs = {h["id"]: h for h in holdings(conn, market)}
    syms = sorted({a["symbol"] for a in pend})
    results = _results_by_symbol(conn, market, D, syms)
    tcfg = thesis_exit.load_config()
    acfg = trades.load_config().get("advice", {})
    soft_days = int(acfg.get("soft_expire_days", 7))
    out = []
    for a in pend:
        why = None
        sym, rule = a["symbol"], a["rule"]
        px = (prices or {}).get(sym)
        if px is None:
            lc = trades.last_close(conn, market, sym, D)
            px = lc[1] if lc else None
        h = hs.get(a["holding_id"]) if a["holding_id"] else None
        if force:
            why = force
        elif h is not None and not rule.startswith("thesis_") and rule != "tax_hold":
            why = f"{exits.RULE_NAMES.get(rule, rule)} was written by the Trades-slot engine; holdings follow the thesis rules and their My Book bucket now"
        elif h is not None and rule == "thesis_profit" and px is not None:
            pct = float(tcfg["profit_exit_pct"])
            gain = thesis_exit.net_gain(market, float(h["qty"]), float(h["avg_price"]), px)
            if pct > 0 and gain < pct / 100:
                why = (f"on your current average {exits._money(float(h['avg_price']), market)} the net gain is {gain * 100:+.1f}%, "
                       f"under your {pct:g}% target: the advice was written on another cost basis")
        elif rule == "results" and not [x for x in results.get(sym, []) if x.date() >= D]:
            why = "the results date has passed (or is no longer known), so \"results due soon\" no longer applies"
        if why is None and rule in exits.SOFT_RULES and (D - a["advice_date"]).days > soft_days:
            why = f"a soft suggestion older than {soft_days} days; the next run decides afresh"
        if why:
            conn.execute("INSERT INTO exit_advice_actions (advice_id, state, reason) VALUES (%s,'expired',%s)", (a["id"], why[:300]))
            out.append({"id": a["id"], "symbol": sym, "rule": rule, "why": why})
    if out and commit:
        conn.commit()
    return out


def run_advice(conn, market: str, *, now=None) -> dict:
    """The evening step: corporate actions, then advice for every open trade and active holding. Idempotent.
    A quiet evening writes no advice row, so a run that reaches its end also writes a marker (`advice_runs`): the Data page counts the
    run, not the advice rows. A run that raises writes none."""
    res = _run_advice(conn, market, now=now)
    if res.get("as_of") is not None:
        mark_run(conn, market, res["as_of"], len(res.get("created") or []))
    return res


def mark_run(conn, market: str, as_of: dt.date, created: int = 0, source: str = "run", note: str | None = None) -> None:
    conn.execute("INSERT INTO advice_runs (market, as_of, created, source, note) VALUES (%s,%s,%s,%s,%s) "
                 "ON CONFLICT (market, as_of) DO UPDATE SET ran_at = now(), created = EXCLUDED.created, source = EXCLUDED.source, note = EXCLUDED.note "
                 "WHERE advice_runs.source <> 'run' OR EXCLUDED.source = 'run'",
                 (market, as_of, created, source, note))  # fmt: skip
    conn.commit()


def backfill_runs(conn, market: str, days: list[dt.date], tz: str | None = None) -> dict:
    """Marks the sessions whose `trades` step finished ok in the run log, for runs made before the marker existed. A session counts when an ok
    `trades` step of that market's process job ran after that session's close and before the next session's (the run log has no date column of its
    own, so the start time is what ties a step to a session). Returns {"marked": [...], "unmatched": [...]}."""
    from zoneinfo import ZoneInfo

    tz = tz or {"IN": "Asia/Kolkata", "US": "America/New_York"}[market]
    z = ZoneInfo(tz)
    job = f"{market.lower()}-process"
    marked, unmatched = [], []
    for d in sorted(days):
        lo = dt.datetime.combine(d, dt.time(15, 30 if market == "IN" else 16, 0), z)
        nxt = conn.execute("SELECT min(trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND o.trade_date > %s", (market, d)).fetchone()[0]
        hi = dt.datetime.combine(nxt or d + dt.timedelta(days=3), dt.time(9, 0), z)
        row = conn.execute(
            "SELECT s.id FROM job_runs s JOIN job_runs p ON p.id = s.parent_id WHERE p.job = %s AND s.step = 'trades' AND s.status = 'ok' "
            "AND s.started_at >= %s AND s.started_at < %s ORDER BY s.started_at DESC LIMIT 1", (job, lo, hi)).fetchone()  # fmt: skip
        if row:
            mark_run(conn, market, d, 0, "job_log", f"rebuilt from ok `trades` step run {row[0]}")
            marked.append(d)
        else:
            unmatched.append(d)
    return {"marked": marked, "unmatched": unmatched}


def _run_advice(conn, market: str, *, now=None) -> dict:
    paper.float_numeric(conn)
    D = paper.last_session(conn, market)
    acct = trades.get_account(conn, market)
    res: dict = {"market": market, "as_of": D, "created": [], "notices": [], "skipped": []}
    if D is None:
        return res
    if acct and (ch := trades.sync_slots(conn, market)):
        res["notices"].append({"symbol": None, "text": f"{market} account: {ch['slots'][0]} slots of {ch['slot_size'][0]:g} became {ch['slots'][1]} of {ch['slot_size'][1]:g} (config/trades.toml)."})
        acct = trades.get_account(conn, market)
    res["notices"] += apply_corporate_actions(conn, market, D)
    res["expired"] = expire_stale(conn, market, D)
    xcfg = exits.load_config(market=market)
    ts = trades.open_trades(conn, acct["id"]) if acct else []
    hs = holdings(conn, market)
    symbols = sorted({t["symbol"] for t in ts} | {h["symbol"] for h in hs})
    if not symbols:
        return res
    evs = trades.ensure_evals(conn, market, symbols, D)
    nxt = trades.sessions(conn, market, D + dt.timedelta(days=1), D + dt.timedelta(days=14))[:2]
    results = _results_by_symbol(conn, market, D, symbols)
    cache: dict[str, pd.DataFrame] = {}

    def ind_for(sym: str) -> pd.DataFrame | None:
        if sym not in cache:
            b = trades.load_bars(conn, market, sym, D, n=300, adjust=True)
            cache[sym] = exits.indicators(b, xcfg) if len(b) >= 30 else None
        return cache[sym]

    stale = [h["id"] for h in hs if conn.execute("SELECT exit_mode FROM holdings_existing WHERE id = %s", (h["id"],)).fetchone()[0] != "thesis"]
    for hid in stale:  # holdings written before this rule were v0 by default: v0 is for Trades-slot positions only
        conn.execute("UPDATE holdings_existing SET exit_mode = 'thesis' WHERE id = %s", (hid,))
        audit(conn, "holdings_existing", hid, "exit_mode", "v0", "thesis", "holdings are not run on the v0 trade engine")
    in_book = {r[0] for r in conn.execute("SELECT holding_id FROM mybook_positions WHERE market = %s", (market,)).fetchall()}
    for kind, rows in (("trade", ts), ("holding", hs)):
        for r in rows:
            sym = r["symbol"]
            ind = ind_for(sym)
            if ind is None or ind.index[-1].date() != D:
                res["skipped"].append({"symbol": sym, "reason": f"no {D} price"})
                continue
            thesis = kind == "holding" and r.get("exit_mode") == "thesis"
            pos = None
            if not thesis:
                pos = (
                    trade_position(conn, market, r, ind, xcfg)
                    if kind == "trade"
                    else holding_position(conn, market, r, ind)
                )
                if pos is None or pos.start_i > len(ind) - 1:
                    continue  # opened or added after the last close
            weak = thesis_exit.weak_quarters(conn, market, sym, D) if xcfg["rules"].get("weak_quarters_exit") else None
            ctx = build_ctx(evs.get(sym), results.get(sym, []), nxt, weak, xcfg)
            if thesis:  # no price stop: only the thesis triggers (thesis_exit.py)
                adv = thesis_exit.evaluate(conn, market, r, float(ind["close"].iloc[-1]), D, ctx, xcfg, risk_only=r["id"] not in in_book)
            else:
                adv = exits.evaluate(ind, len(ind) - 1, pos, ctx, xcfg)
            if kind == "holding":
                adv = exits.tax_adjust(
                    adv,
                    buy_date=r["buy_date"],
                    avg_price=float(r["avg_price"]),
                    today=D,
                    cfg=xcfg,
                    market=market,
                )
            if adv is None:
                continue
            aid = _store_advice(conn, market, adv, trade_id=r["id"] if kind == "trade" else None,
                                holding_id=r["id"] if kind == "holding" else None, d=D)  # fmt: skip
            if aid and thesis:
                thesis_exit.after_stored(conn, market, r, adv, D)
            if aid:
                res["created"].append({"id": aid, "symbol": sym, "kind": kind, "rule": adv["rule"], "action": adv["action"],
                                       "headline": adv["headline"], "reason": adv["reason"], "qty": adv["qty"]})  # fmt: skip
    conn.commit()
    return res


# ----------------------------------------------------------------------------- cards
def entry_info_line(info: list[dict]) -> str:
    """The entry-quality checks that are red or amber, as one line for the card: they say how good the pick was, not that owning it is risky."""
    return "; ".join(f"{c['id']} {c.get('name', '')} ({c['status']}): {c.get('evidence', '')}".strip() for c in info)[:600] + \
        ". About how it was picked, not a risk of owning it: never a sell."


def exit_checklist(close: float, entry: float, day: int | None, st: dict | None, ev: dict | None, next_results: str | None,
                   asof: dt.date, market: str, xcfg: dict, today: dt.date | None = None) -> list[dict]:
    """Where a position stands against each exit rule, for the popup: status ok / near / hit / na and one line of
    evidence. It restates the engine's thresholds from config/exits.toml; the nightly advice stays the engine's."""
    r, mk = xcfg["rules"], market
    money = lambda v: exits._money(v, mk)
    out: list[dict] = []

    def add(rid: str, name: str, status: str, evidence: str, level: float | None = None) -> None:
        out.append({"id": rid, "name": name, "status": status, "evidence": evidence, "level": level})

    def level_row(rid, name, level, below: bool, near_pct=0.03, note=""):
        gap = (close / level - 1) if below else (level / close - 1)  # distance still to go, as a share of the price
        hit = close <= level if below else close >= level
        status = "hit" if hit else "near" if gap < near_pct else "ok"
        way = "under" if hit and below else "over" if hit else ("above" if below else "below")
        add(rid, name, status, f"{money(level)} · {abs(gap) * 100:.1f}% {way} the last close {money(close)}{note}", level)

    ev_v = exits.risk_verdict(ev, xcfg)
    if r["red_exit"]:
        add("red", "Evaluator red / news shock", "hit" if ev_v == "red" else "ok",
            f"Evaluator mark {round(ev['mark'])} ({ev_v}; risk checks only)" if ev else "not evaluated yet")  # fmt: skip
    info = exits.split_checks((ev or {}).get("checks"), xcfg)["entry_info"]
    if info:
        add("entry_quality", "Entry-quality checks (information)", "info", entry_info_line(info))
    if st:
        if r["stop_exit"]:
            be = st["t1_hit"] and r["breakeven"] and st["stop"] >= entry
            level_row("stop", "Breakeven stop" if be else "Stop", st["stop"], True)
        if mk == "IN" and st.get("disaster"):
            level_row("disaster", "Disaster stop (the broker's GTT)", st["disaster"], True, 0.02)
        if r["trail_exit"]:
            if st["t1_hit"] and st["trail"] is not None:
                level_row("trail", "Trailing stop", st["trail"], True, 0.03, f" (highest close {money(st['best_close'])})")
            else:
                add("trail", "Trailing stop", "na", "starts after the first target is reached")
        if r["t1_exit"]:
            if st["t1_hit"]:
                add("t1", "First target", "ok", f"reached ({money(st['t1'])}): part was advised, the rest runs on the trail")
            else:
                level_row("t1", "First target (take part profit)", st["t1"], False, 0.03)
        gain = close / entry - 1 if entry else 0.0
        if r["exhaustion_exit"]:
            need = r["exhaustion_gain"]
            add("exhaustion", "Move looks tired", "near" if gain >= need else "ok",
                f"needs +{need * 100:.0f}% over the starting price and a heavy-volume reversal day; now {gain * 100:+.1f}%")  # fmt: skip
        d = day or 0
        if r["dead_money_exit"]:
            hit = d >= r["dead_money_sessions"] and not st["t1_hit"] and gain < r["dead_money_gain"]
            add("dead_money", "Dead money", "hit" if hit else "ok",
                f"session {d}: sold if still under +{r['dead_money_gain'] * 100:.0f}% after {r['dead_money_sessions']} sessions; now {gain * 100:+.1f}%")  # fmt: skip
        if r["max_hold_exit"]:
            left = r["max_hold_sessions"] - d
            add("max_hold", "Held too long", "hit" if left <= 0 and not st["t1_hit"] else "near" if left <= 5 and not st["t1_hit"] else "ok",
                f"session {d} of {r['max_hold_sessions']}" + (" (target reached, so only the stops apply)" if st["t1_hit"] else ""))  # fmt: skip
    if r["results_exit"]:
        if next_results:
            nd = dt.date.fromisoformat(next_results)
            if nd < (today or asof) or nd.weekday() >= 5:  # out before the next order can be placed: nothing left to sell ahead of
                add("results", "Results due", "ok", f"results came out on {nd.isoformat()}: the engine only sells ahead of results still to come; "
                    "the price reaction shows from the next session")  # fmt: skip
            else:
                n = int(np.busday_count(asof, nd))
                add("results", "Results due", "hit" if n <= r["results_sessions"] else "near" if n <= 7 else "ok",
                    f"results on {nd.isoformat()}, about {n} session{'s' if n != 1 else ''} away (sold before when within {r['results_sessions']})")  # fmt: skip
        else:
            add("results", "Results due", "ok", "no results date announced in the next weeks")
    return out


def portfolio_value(conn, market: str, d: dt.date | None = None) -> float:
    """What every open trade and holding is worth at the close of `d` (quantity x last close, splits applied as the cards do):
    the denominator of a card's weight, worked out without building the cards."""
    paper.float_numeric(conn)
    d = d or paper.last_session(conn, market)
    acct = trades.get_account(conn, market)
    qty: dict[str, float] = {}
    for t in trades.open_trades(conn, acct["id"]) if acct else []:
        qty[t["symbol"]] = qty.get(t["symbol"], 0.0) + float(t["qty_open"])
    for h in holdings(conn, market):
        qty[h["symbol"]] = qty.get(h["symbol"], 0.0) + float(h["qty"])
    if not qty or d is None:
        return 0.0
    syms = sorted(qty)
    last = {s: (dd, float(c)) for s, dd, c in conn.execute(
        """SELECT DISTINCT ON (i.symbol) i.symbol, o.trade_date, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
           WHERE i.market = %s AND i.symbol = ANY(%s) AND o.trade_date <= %s AND o.close IS NOT NULL
           ORDER BY i.symbol, o.trade_date DESC, (i.series = 'EQ') DESC, i.id""", (market, syms, d))}  # fmt: skip
    acts: dict[str, list[tuple[dt.date, float]]] = {}
    for sym, ex, f in conn.execute("SELECT symbol, ex_date, factor FROM corporate_actions WHERE market = %s AND symbol = ANY(%s) AND factor IS NOT NULL "
                                   "AND factor <> 1 AND ex_date <= %s", (market, syms, d)):  # fmt: skip
        acts.setdefault(sym, []).append((ex, float(f)))
    total = 0.0
    for s, q in qty.items():
        if s not in last:
            continue
        day, close = last[s]
        for ex, f in acts.get(s, []):  # a split after the last stored bar still scales it
            if ex > day:
                close *= f
        total += q * close
    return total


def position_cards(conn, market: str, d: dt.date | None = None, *, symbols: list[str] | None = None,
                   portfolio: float | None = None) -> dict:  # fmt: skip
    """What the Trades page and the nightly message show for each open trade and holding: price, P&L, the ladder
    (stop / entry / now / T1 / trail), day of the hold, next results, Evaluator chip and pending advice.
    `symbols` builds the cards of those stocks only (a write on one position); their weight and decision are then
    measured against `portfolio` (the whole portfolio's value, see portfolio_value) instead of the cards built."""
    paper.float_numeric(conn)
    d = d or paper.last_session(conn, market)
    acct = trades.get_account(conn, market)
    xcfg = exits.load_config(market=market)
    only = set(symbols) if symbols is not None else None
    ts = [t for t in (trades.open_trades(conn, acct["id"]) if acct else []) if only is None or t["symbol"] in only]
    hs = [h for h in holdings(conn, market) if only is None or h["symbol"] in only]
    symbols = sorted({t["symbol"] for t in ts} | {h["symbol"] for h in hs})
    out = {"as_of": d, "trades": [], "holdings": []}
    if not symbols or d is None:
        return out
    evs = {s: trades.eval_for(conn, market, s, d) or None for s in symbols}
    results = _results_by_symbol(conn, market, d, symbols)
    pending: dict[tuple[str, int], list[dict]] = {}
    for a in pending_advice(conn, market):
        pending.setdefault(
            ("trade" if a["trade_id"] else "holding", a["trade_id"] or a["holding_id"]), []
        ).append(a)
    names = dict(
        conn.execute(
            "SELECT symbol, name FROM instruments WHERE market = %s AND symbol = ANY(%s)",
            (market, symbols),
        ).fetchall()
    )
    in_book_ids = {x[0] for x in conn.execute("SELECT holding_id FROM mybook_positions WHERE market = %s", (market,)).fetchall()}
    adjust_info = latest_adjustments(conn, market)
    hist: dict[tuple[str, int], list[dict]] = {}  # the last 120 days of advice per position, newest first
    for a in _advice_for(conn, "a.market = %s AND a.advice_date >= %s", (market, d - dt.timedelta(days=120))):
        hist.setdefault(("trade" if a["trade_id"] else "holding", a["trade_id"] or a["holding_id"]), []).append(a)
    try:
        next_session = trades.sessions(conn, market, d + dt.timedelta(days=1), d + dt.timedelta(days=10))[0].isoformat()
    except Exception:  # noqa: BLE001 - no calendar: the resolver falls back to the next weekday
        next_session = None

    def card(kind: str, r: dict) -> dict | None:
        sym = r["symbol"]
        bars = trades.load_bars(conn, market, sym, d, n=300, adjust=True)
        if len(bars) < 2:
            return None
        ind = exits.indicators(bars, xcfg)
        i = len(ind) - 1
        close, prev = float(ind["close"].iloc[i]), float(ind["close"].iloc[i - 1])
        thesis = kind == "holding" and r.get("exit_mode") == "thesis"
        pos = (
            trade_position(conn, market, r, ind, xcfg)
            if kind == "trade"
            else holding_position(conn, market, r, ind)
        )
        ladder = day = None
        st = None
        if pos is not None and i >= pos.start_i - 1 and (not thesis or r.get("levels")):  # a thesis holding has no stored levels: its v0 view is the plan of the day
            lv = r["levels"] or {}
            st = exits.state(ind, i, pos, xcfg) if i >= pos.start_i else {"stop": lv.get("stop"), "t1": lv.get("t1"), "trail": None,
                                                                          "disaster": lv.get("disaster"), "entry": pos.entry,
                                                                          "t1_hit": False, "best_close": None, "day": 0, "close": close}  # fmt: skip
            if not thesis:
                ladder = {k: st[k] for k in ("stop", "entry", "t1", "trail", "disaster", "best_close", "t1_hit")}
                day = st["day"]
        entry = float(r["entry_avg"]) if kind == "trade" else float(r["avg_price"])
        qty = float(r["qty_open"]) if kind == "trade" else float(r["qty"])
        nr = [x for x in results.get(sym, []) if x.date() > d]
        ev = evs.get(sym)
        year = bars.tail(252)  # adjusted for splits: the 52-week range the cards show as a bar
        c = {"kind": kind, "id": r["id"], "symbol": sym, "name": names.get(sym), "qty": qty, "entry": entry, "close": close,
             "close_date": ind.index[i].date(), "low_52w": float(year["low"].min()), "high_52w": float(year["high"].max()),
             "day_change": close / prev - 1 if prev else None, "pnl": (close - entry) * qty,
             "pnl_pct": close / entry - 1 if entry else None, "value": close * qty, "ladder": ladder, "day": day,
             "next_results": min(nr).date().isoformat() if nr else None,
             "evaluator": ev and {"verdict": ev["verdict"], "mark": ev["mark"]},
             "pending": pending.get((kind, r["id"]), []), "sector": r.get("sector") or trades.sector_of(conn, market, sym)}  # fmt: skip
        nr_iso = c["next_results"]
        today_ = local_date(market, paper.now_utc())
        c["exit_plan"] = (thesis_exit.checklist(conn, market, r, close, d, ev) if thesis else
                          exit_checklist(close, entry, day, st if ladder else None, ev, nr_iso, d, market, xcfg, today_))  # fmt: skip
        c["engine"] = "thesis" if thesis else xcfg.get("policy", "v0")
        c["history"] = hist.get((kind, r["id"]), [])[:10]
        c["next_session"] = next_session
        if kind == "holding":  # the engine that is not deciding keeps its view, for the popup (information only)
            try:
                if thesis and st is not None:
                    c["other_plan"] = {"engine": xcfg.get("policy", "v0"), "ladder": {k: st[k] for k in ("stop", "entry", "t1", "trail", "disaster", "best_close", "t1_hit")},
                                       "rows": exit_checklist(close, entry, st["day"], st, ev, nr_iso, d, market, xcfg, today_)}  # fmt: skip
                elif not thesis:
                    c["other_plan"] = {"engine": "thesis", "ladder": None, "rows": thesis_exit.checklist(conn, market, r, close, d, ev)}
                if thesis:
                    pct = float(thesis_exit.load_config()["profit_exit_pct"])
                    c["thesis_target"] = entry * (1 + pct / 100) if pct > 0 else None
            except Exception:
                log.warning("other-engine view failed for %s", sym, exc_info=True)
        if kind == "trade":
            c |= {
                "origin": r["origin"],
                "opened_on": r["opened_on"],
                "levels": r["levels"],
                "thesis": r["thesis"],
            }
            if ladder:
                c["risk"] = max(0.0, (close - ladder["stop"]) * qty) if ladder["stop"] is not None else None
            slot = float(acct["slot_size"]) if acct else 0.0
            cost_in = float(r["entry_avg"]) * float(r["qty_bought"] or qty)  # what the position cost, not what it is worth now
            c["adjusted"] = bool(r.get("adjusted"))
            c["adjust"] = adjust_info.get(("trade", r["id"]))
            c["slot_ratio"] = None if c["adjusted"] else (round(cost_in / slot, 3) if slot else None)
            c["over_slot"] = bool(slot and not c["adjusted"] and cost_in / slot > trades.sizing_tolerance() + 1e-9)  # bigger than 1.2 slots: flagged on the card (not after an Update: the size is the broker's)
        else:
            c |= {"buy_date": r["buy_date"], "added_on": r["added_on"], "broker": r["broker"], "note": r["note"],
                  "avg_price": entry, "levels": r["levels"], "exit_mode": r["exit_mode"], "in_book": r["id"] in in_book_ids, "review_date": r["review_date"],
                  "thesis": r["thesis"], "from_trade_id": r["from_trade_id"], "adjust": adjust_info.get(("holding", r["id"]))}  # fmt: skip
            if thesis:
                c["levels"] = None  # no price stop in this mode: nothing to alert on
                c["incidents"] = thesis_exit.incidents(conn, r["id"])
            if r["buy_date"] and market == "IN":
                lt = r["buy_date"] + dt.timedelta(days=xcfg["tax"]["long_term_days"])
                c["long_term_on"] = lt.isoformat()
                c["long_term_in_days"] = (lt - d).days
        return c

    for kind, rows, key in (("trade", ts, "trades"), ("holding", hs, "holdings")):
        for r in rows:
            c = card(kind, r)
            if c:
                out[key].append(c)
    resolver.attach(out, portfolio=portfolio)
    return out


def next_results_hint(conn, market: str, symbol: str, d: dt.date) -> str | None:
    r = _results_by_symbol(conn, market, d, [symbol]).get(symbol)
    r = [x for x in (r or []) if x.date() > d]
    return min(r).date().isoformat() if r else None
