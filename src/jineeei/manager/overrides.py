"""Owner overrides: rare, deliberate, audited. PAPER ONLY (fake money; no broker anywhere).

The model is the actor; the owner watches. Two things the owner can still do to the real account:
  cancel a waiting order      -> the order is cancelled (a buy's pending plan is voided); the trade never happens.
  force a sell                -> sells everything held in that stock: at the live print during market hours (when the live feed has a fresh price),
                                 else at the next session's open. The trade is tagged origin = 'owner_override' and scored on its OWN row: it is
                                 never part of the model's record, its verdict or its lane / stage / exit-reason tables.
Each needs a one-line reason (required), is written to manager_audit and is confirmed in the page. A kill switch does not block them: they are the
owner's hands."""

from __future__ import annotations

import datetime as dt
import logging

from . import accounting as A
from . import alerts, engine
from . import config as mcfg
from .accounts import AccountError, audit

log = logging.getLogger(__name__)

REASON_MAX = 300


def _reason(text) -> str:
    r = " ".join(str(text or "").split())
    if not r:
        raise AccountError("reason_required", "Say why in one line: an override needs a reason.")
    if len(r) > REASON_MAX:
        raise AccountError("reason_long", f"The reason is too long ({len(r)} characters; at most {REASON_MAX}).")
    return r


def _account(conn, market: str) -> dict:
    row = A.account_row(conn, market, "manager")
    if row is None:
        raise AccountError("no_account", "There is no account for this market yet.", 404)
    if row["status"] == "archived":
        raise AccountError("archived", "The account is archived (read-only).", 409)
    return row


def cancel_waiting(conn, market: str, order_id: int, reason, cfg: dict | None = None, by: str = "owner", now: dt.datetime | None = None) -> dict:
    """Cancels one waiting order of the manager's account (a buy or a sell that has not filled)."""
    why = _reason(reason)
    row = _account(conn, market)
    o = conn.execute("SELECT id, symbol, side, state, origin FROM manager_exec_orders WHERE id = %s AND account_id = %s", (order_id, row["id"])).fetchone()
    if o is None:
        raise AccountError("not_found", "That order is not in this account.", 404)
    oid, sym, side, st, origin = o
    if st not in ("accepted", "pending"):
        raise AccountError("not_waiting", f"That order is {st}, not waiting: nothing to cancel.", 409)
    if origin not in ("manager", "owner_override"):
        raise AccountError("not_model_order", "Only an order the model (or you) placed can be cancelled.", 409)
    today = A.local_today(market, now)
    conn.execute("UPDATE manager_exec_orders SET state = 'cancelled', state_reason = %s, override_reason = %s, resolved_on = %s WHERE id = %s",
                 (f"cancelled by the owner: {why}", why, today, oid))
    if side == "buy":
        conn.execute("UPDATE manager_plans SET state = 'void' WHERE order_id = %s AND state = 'pending'", (oid,))
    audit(conn, market, row["id"], "override_cancel", by, order_id=oid, symbol=sym, side=side, reason=why)
    conn.commit()
    return {"ok": True, "order_id": oid, "symbol": sym, "state": "cancelled"}


def force_sell(conn, market: str, symbol: str, reason, cfg: dict | None = None, by: str = "owner", now: dt.datetime | None = None, live: dict | None = None) -> dict:
    """Sells everything held in `symbol`. `live` ({symbol: print}) is the live price to use; None looks it up while the market is open. Without a fresh
    live print the sell waits for the next session's open."""
    why = _reason(reason)
    cfg = cfg or mcfg.load()
    row = _account(conn, market)
    sym = str(symbol or "").strip().upper()
    book = A.account(conn, market, None, "manager", cfg)
    if sym not in book.holdings:
        raise AccountError("not_held", f"{sym} is not held in this account.", 404)
    if conn.execute("SELECT 1 FROM manager_exec_orders WHERE account_id = %s AND symbol = %s AND side = 'sell' AND state IN ('accepted', 'pending')", (row["id"], sym)).fetchone():
        raise AccountError("sell_waiting", f"A sell of {sym} is already waiting: cancel it first or let it fill.", 409)
    now = now or dt.datetime.now(dt.UTC)
    px = None
    if live is not None:
        px = live.get(sym)
    else:
        try:
            from ..web import trades_service

            if trades_service.market_hours(conn, market, now)["open"]:
                p = (trades_service.prices(conn, market, [sym], now)["prices"] or {}).get(sym) or {}
                px = p.get("price") if p.get("source") not in (None, "close") else None
        except Exception:
            log.warning("override live price failed", exc_info=True)
            conn.rollback()
    eid = engine.add_exec_order(conn, row["id"], market, "owner_override", sym, "sell", money=None, full=True, exit_reason=A.OVERRIDE, reason=f"owner override: {why}", now=now)
    conn.execute("UPDATE manager_exec_orders SET override_reason = %s WHERE id = %s", (why, eid))
    out = {"ok": True, "order_id": eid, "symbol": sym, "mode": "next_open", "price": None}
    if px is not None:
        today = A.local_today(market, now)
        conn.execute("UPDATE manager_exec_orders SET state = 'pending', eligible_from = %s WHERE id = %s", (today, eid))
        events: list[dict] = []
        engine.try_fill(conn, market, "manager", row, engine._order_row(conn, eid), None, today, 0.0, cfg, events, price_override=float(px), source="live")
        if events:
            out |= {"mode": "live_print", "price": float(px)}
            try:
                alerts.fill(market, events[0]["fill"], events[0]["order"], bool(row.get("mute")))
            except Exception:
                log.warning("override alert failed", exc_info=True)
        else:
            conn.execute("UPDATE manager_exec_orders SET state = 'accepted' WHERE id = %s AND state = 'pending'", (eid,))
    audit(conn, market, row["id"], "override_force_sell", by, order_id=eid, symbol=sym, reason=why, mode=out["mode"], price=out["price"])
    conn.commit()
    return out
