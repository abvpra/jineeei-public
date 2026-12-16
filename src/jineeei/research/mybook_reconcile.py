"""Keeps My Book's decision log in line with the broker's holdings, so "Me" (the bar the system has to beat) is built from what you really held.

The book's return is time-weighted from the log (`mybook.book_curves`). The log starts from the position as My Book first saw it and adds what you
record on the page. Anything done outside the page (a sale in the Groww app, shares bought elsewhere, a holding typed in with the wrong quantity)
leaves the log adding up to another quantity than the broker's, and the return is then wrong (HDFCBANK: log 95, held 30; the whole book -2.9% since
2022 against NIFTY +44%).

Per active holding, the broker's quantity is the truth:

  1. **Broker history.** Groww buys and sells found in `groww_trades` after the position was first seen (status 'outside': not part of the Trades test)
     are added as real events with the broker's date and price (`broker_ref` = Groww's trade id, so once each). A trade that you also logged on the
     page (same day, side and quantity) is not added twice.
  2. **Opening balance.** What is still different afterwards (no history for it: INDmoney, or older than the pages read) is an "opening balance" event
     (kind 'open'; it is not a decision, so it stays out of the decision log and the cost drag). Dated at the last time the broker sync changed the
     quantity in that direction, else at first sight (the day the holding was added), at that day's close. It is **assumed**: nothing dates it exactly.
  3. **Status.** The page shows a warning until the log equals the broker's quantity and nothing in the book is assumed; each assumed line says what
     was assumed and for which shares. Then "Me" is provisional.

Idempotent. Runs whenever My Book builds its events (`mybook.ensure_open_events`) and as `jineeei mybook reconcile`.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from zoneinfo import ZoneInfo

from . import mybook as M
from . import paper, trade_advice

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
KIND = "reconcile"


def _cfg() -> dict:
    return M.load_config().get("reconcile", {})


def split_factor(conn, market: str, symbol: str, after: dt.date) -> float:
    """Product of the stored split / bonus factors with an ex-date after `after` (today's shares = then's shares / factor)."""
    f = conn.execute("SELECT COALESCE(exp(sum(ln(factor))), 1) FROM corporate_actions WHERE market = %s AND symbol = %s AND factor IS NOT NULL AND factor > 0 AND ex_date > %s",
                     (market, symbol, after)).fetchone()[0]
    return float(f or 1)


def log_net(conn, market: str, h: dict) -> float:
    """What the log adds up to for a holding, in today's (split-adjusted) shares."""
    net = 0.0
    for e in M._events(conn, h["id"]):
        q = float(e["qty"]) / split_factor(conn, market, h["symbol"], e["event_date"])
        net += -q if e["kind"] == "sell" else q
    return net


def _close_on(conn, market: str, h: dict, d: dt.date) -> float:
    b = M.bars(conn, market, h["symbol"], d, n=5)
    return float(b["close"].iloc[-1]) if len(b) else float(h["avg_price"])


def _broker_candidates(conn, h: dict, first_sight: dt.date) -> list[dict]:
    """Groww trades in this stock after the day the holding was first seen, that are not already in the log."""
    rows = conn.execute(
        "SELECT ext_id, side, qty, price, (traded_at AT TIME ZONE 'Asia/Kolkata')::date FROM groww_trades WHERE symbol = %s AND status = 'outside' "
        "AND (traded_at AT TIME ZONE 'Asia/Kolkata')::date > %s AND NOT EXISTS (SELECT 1 FROM mybook_events e WHERE e.broker_ref = groww_trades.ext_id) "
        "ORDER BY traded_at, ext_id", (h["symbol"], first_sight)).fetchall()  # fmt: skip
    cand = [{"ext_id": r[0], "side": r[1], "qty": float(r[2]), "price": float(r[3]), "date": r[4]} for r in rows]
    # a trade you also recorded on the page (same day, side, quantity) is the same trade
    logged = [{"side": "sell" if e["kind"] == "sell" else "buy", "qty": float(e["qty"]), "date": e["event_date"]} for e in M._events(conn, h["id"]) if e["kind"] != "open"]
    out = []
    for t in cand:
        i = next((i for i, e in enumerate(logged) if e["side"] == t["side"] and e["date"] == t["date"] and abs(e["qty"] - t["qty"]) < 1e-6), None)
        if i is not None:
            logged.pop(i)
            continue
        out.append(t)
    return out


def _change_date(conn, h: dict, direction: int) -> dt.date | None:
    """The day the broker sync last moved the quantity up (+1) or down (-1)."""
    best = None
    for old, new, at in conn.execute("SELECT old, new, at FROM trade_audit WHERE table_name = 'holdings_existing' AND row_id = %s AND field = 'qty' AND reason LIKE 'groww-sync%%' "
                                     "ORDER BY at", (h["id"],)).fetchall():
        try:
            up = float(new) > float(old)
        except (TypeError, ValueError):
            continue
        if up == (direction > 0):
            best = at.astimezone(IST).date() if at else best
    return best


def reconcile_holding(conn, market: str, h: dict, today: dt.date, cfg: dict) -> dict | None:
    """Brings one holding's log in line. Returns what was added, or None when it was already in line."""
    held = float(h["qty"])
    first = M._d(h["added_on"]) or today
    pos = conn.execute("SELECT bucket FROM mybook_positions WHERE holding_id = %s", (h["id"],)).fetchone()
    bucket = pos[0] if pos else None
    added: dict = {"symbol": h["symbol"], "broker": h["broker"], "broker_events": [], "opening": None, "held": held}
    if market == "IN" and (h["broker"] or "").lower() == "groww" and cfg.get("use_broker_history", True):
        for t in _broker_candidates(conn, h, first):
            conn.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason, system_view, broker_ref) "
                         "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT (broker_ref) WHERE broker_ref IS NOT NULL DO NOTHING",
                         (market, h["id"], h["symbol"], bucket, t["side"], t["date"], t["qty"], t["price"], "from the Groww order history (done outside My Book)",
                          json.dumps({"broker": "groww", "from_history": True}), t["ext_id"]))  # fmt: skip
            added["broker_events"].append({"side": t["side"], "qty": t["qty"], "price": t["price"], "date": t["date"].isoformat()})
    net = log_net(conn, market, h)
    delta = held - net
    tol = max(0.5, held * float(cfg.get("tolerance_pct", 0.5)) / 100.0)
    if abs(delta) > tol:
        d = _change_date(conn, h, 1 if delta > 0 else -1) or first
        d = min(max(d, first), today)
        px = _close_on(conn, market, h, d)
        then = delta * split_factor(conn, market, h["symbol"], d)  # shares as they were counted on that day
        if market == "IN":
            then = float(round(then))
        why = (f"opening balance (assumed): the log added up to {net:,.0f} but {h['broker'] or 'the broker'} says {held:,.0f}; "
               + ("no broker history for these shares, dated at the last quantity change the sync saw" if d != first else "no broker history for these shares, dated at first sight"))  # fmt: skip
        conn.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason, system_view) VALUES (%s,%s,%s,%s,'open',%s,%s,%s,%s,%s::jsonb)",
                     (market, h["id"], h["symbol"], bucket, d, then, px, why,
                      json.dumps({"opening_balance": True, "assumed": True, "log": round(net, 6), "held": held, "delta": round(delta, 6)})))  # fmt: skip
        added["opening"] = {"qty": then, "date": d.isoformat(), "price": px, "log": net}
    return added if (added["broker_events"] or added["opening"]) else None


def reconcile(conn, market: str, today: dt.date | None = None) -> dict:
    """Runs the steps above for every active holding that has events. Stores a run when something was added or none exists yet."""
    paper.float_numeric(conn)
    cfg = _cfg()
    today = today or dt.date.today()
    changed = []
    for h in trade_advice.holdings(conn, market):
        if not M._events(conn, h["id"]):
            continue  # My Book has not seen it yet (ensure_open_events adds its first event)
        r = reconcile_holding(conn, market, h, today, cfg)
        if r:
            changed.append(r)
    conn.commit()
    have = conn.execute("SELECT 1 FROM mybook_runs WHERE market = %s AND kind = %s LIMIT 1", (market, KIND)).fetchone()
    if changed or not have:
        conn.execute("INSERT INTO mybook_runs (market, kind, as_of, result) VALUES (%s,%s,%s,%s::jsonb)",
                     (market, KIND, today, json.dumps({"changed": changed}, default=str)))
        conn.commit()
    return {"changed": changed, "status": status(conn, market, today)}


def status(conn, market: str, today: dt.date | None = None) -> dict:
    """Is the log in line with the broker, and what in it is assumed? `reconciled` is true only with no difference and nothing assumed."""
    paper.float_numeric(conn)
    cfg = _cfg()
    out_of_line, assumed, from_history = [], [], 0
    for h in trade_advice.holdings(conn, market):
        evs = M._events(conn, h["id"])
        if not evs:
            continue
        held, net = float(h["qty"]), log_net(conn, market, h)
        if abs(held - net) > max(0.5, held * float(cfg.get("tolerance_pct", 0.5)) / 100.0):
            out_of_line.append({"symbol": h["symbol"], "log": net, "held": held, "broker": h["broker"]})
        for e in evs:
            sv = e["system_view"] or {}
            if sv.get("assumed"):
                assumed.append({"symbol": h["symbol"], "qty": float(e["qty"]), "date": e["event_date"], "broker": h["broker"], "text": e["reason"]})
            if sv.get("from_history"):
                from_history += 1
    run = conn.execute("SELECT created_at FROM mybook_runs WHERE market = %s AND kind = %s ORDER BY created_at DESC LIMIT 1", (market, KIND)).fetchone()
    return {"reconciled": bool(run) and not out_of_line and not assumed, "ever_run": bool(run), "last_run": run[0].isoformat(timespec="seconds") if run else None,
            "out_of_line": out_of_line, "assumed": assumed, "from_history": from_history}


def warnings(st: dict) -> list[str]:
    """The lines the page shows until the book is reconciled."""
    out = []
    if not st["ever_run"]:
        out.append("The book's return has not been checked against your broker yet: \"Me\" is provisional.")
    for r in st["out_of_line"]:
        out.append(f"{r['symbol']}: the log adds up to {r['log']:,.0f} shares but {r['broker'] or 'the broker'} shows {r['held']:,.0f}. \"Me\" is provisional until this is reconciled.")
    for a in st["assumed"]:
        side = "added" if a["qty"] > 0 else "removed"
        out.append(f"{a['symbol']}: {abs(a['qty']):,.0f} shares {side} on {a['date']} are assumed ({a['broker'] or 'broker'} has no trade to date them). \"Me\" is provisional until you confirm them.")
    return out


def summary(st: dict) -> str | None:
    """One line for the top of the page (the details are in `warnings`)."""
    if st["reconciled"]:
        return None
    parts = []
    if not st["ever_run"]:
        parts.append("not yet checked against your broker")
    if st["out_of_line"]:
        parts.append(f"{len(st['out_of_line'])} holding(s) differ from the broker's quantity")
    if st["assumed"]:
        parts.append(f"{len(st['assumed'])} change(s) assumed because no broker trade dates them")
    return "\"Me\" is provisional: " + "; ".join(parts) + ". The return since the start of the log may be off until the log is reconciled."


def accept(conn, market: str, symbol: str | None = None) -> int:
    """You confirm that the assumed opening balances are right (all, or one stock's): they stop counting as assumed."""
    rows = conn.execute("SELECT e.id, e.system_view FROM mybook_events e WHERE e.market = %s AND (e.system_view->>'assumed')::boolean AND (%s::text IS NULL OR e.symbol = %s)",
                        (market, symbol and symbol.upper(), symbol and symbol.upper())).fetchall()  # fmt: skip
    for eid, sv in rows:
        conn.execute("UPDATE mybook_events SET system_view = %s::jsonb WHERE id = %s", (json.dumps({**sv, "assumed": False, "confirmed": True}), eid))
    conn.commit()
    return len(rows)
