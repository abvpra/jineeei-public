"""`jineeei groww-sync`: Groww holdings -> Existing holdings, Groww executed trades -> Trades fills (India).

Holdings: Groww's quantity per stock minus what is open in the India Trades account (those shares are the test's)
is the existing holding. A new stock is added (exit mode from config), a changed quantity or average is updated
with an audit row; several rows for one stock, or a stock gone from Groww, are reported and left alone.

Trades: every executed broker trade is stored once in `groww_trades` (unique Groww trade id), so a sync never
imports anything twice. Then, in this order:
  1. matched:  a fill already in Jineeei (usually typed by hand) with the same stock, side, date and quantity and a
               price within `price_tol_pct` gets the broker reference; the manual fill is kept as it is.
               A manual fill for the whole order matches the order's trades together (partial executions);
  2. imported: no match, and the trade belongs to the test: a sell of a stock open in Trades, a buy of a stock open
               since that day (a partial fill), or a buy of a stock chosen on that day's buy day -> a fill
               (source 'groww', fees from the Groww cost model);
  3. outside:  anything else (your other Groww buying and selling): it shows up in Existing holdings through the
               holdings sync and is listed in the report, never as a Trades fill.
Each sync writes one `groww_sync_runs` row (the audit of the import).
"""

from __future__ import annotations

import datetime as dt
import json
import logging

from ..research import paper, trade_advice, trades
from .client import IST, GrowwClient, GrowwError, GrowwUnavailable, load_config, redact

log = logging.getLogger("jineeei.groww")
MARKET = "IN"


# ------------------------------------------------------------------ parsing (tolerant: Groww's field names)
def _f(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _first(d: dict, *keys):
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def _ts(v) -> dt.datetime | None:
    if v in (None, ""):
        return None
    if isinstance(v, int | float):
        return dt.datetime.fromtimestamp(v / (1000 if v > 1e11 else 1), dt.UTC)
    try:
        t = dt.datetime.fromisoformat(str(v))
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S", "%Y-%m-%d"):
            try:
                t = dt.datetime.strptime(str(v), fmt)
                break
            except ValueError:
                t = None
        if t is None:
            return None
    return t if t.tzinfo else t.replace(tzinfo=IST)  # Groww's times are IST wall clock


def parse_holdings(payload: dict) -> list[dict]:
    rows = payload.get("holdings") if isinstance(payload, dict) else None
    out = []
    for h in rows or []:
        sym = str(_first(h, "trading_symbol", "tradingSymbol", "symbol") or "").upper().strip()
        qty = _f(_first(h, "quantity", "qty"))
        avg = _f(_first(h, "average_price", "averagePrice", "avg_price"))
        if (sym or h.get("isin")) and qty and qty > 0:
            out.append({"symbol": sym, "isin": h.get("isin"), "qty": qty, "avg": avg})
    return out


def parse_orders(payload: dict) -> list[dict]:
    rows = (payload.get("order_list") or payload.get("orders")) if isinstance(payload, dict) else None
    out = []
    for o in rows or []:
        seg = str(o.get("segment") or "CASH").upper()
        filled = _f(_first(o, "filled_quantity", "filledQuantity")) or 0.0
        side = str(_first(o, "transaction_type", "transactionType") or "").lower()
        if seg != "CASH" or filled <= 0 or side not in ("buy", "sell"):
            continue
        out.append({
            "order_id": str(_first(o, "groww_order_id", "growwOrderId", "order_id")),
            "symbol": str(_first(o, "trading_symbol", "tradingSymbol") or "").upper().strip(),
            "side": side, "qty": filled,
            "price": _f(_first(o, "average_fill_price", "averageFillPrice", "price")),
            "at": _ts(_first(o, "exchange_time", "trade_date", "created_at", "createdAt")),
            "status": o.get("order_status"),
        })  # fmt: skip
    return out


def parse_trades(payload: dict, order: dict) -> list[dict]:
    rows = (payload.get("trade_list") or payload.get("trades")) if isinstance(payload, dict) else None
    out = []
    for t in rows or []:
        qty, price = _f(_first(t, "quantity", "qty")), _f(_first(t, "price", "trade_price"))
        if not qty or not price:
            continue
        status = str(t.get("trade_status") or "EXECUTED").upper()
        if status in ("CANCELLED", "REJECTED", "FAILED"):
            continue
        tid = _first(t, "groww_trade_id", "exchange_trade_id", "trade_id")
        out.append({
            "ext_id": f"trade:{tid}" if tid else None, "order_id": order["order_id"],
            "symbol": str(_first(t, "trading_symbol", "tradingSymbol") or order["symbol"]).upper().strip(),
            "side": str(_first(t, "transaction_type", "transactionType") or order["side"]).lower(),
            "qty": qty, "price": price,
            "at": _ts(_first(t, "trade_date_time", "exchange_time", "created_at", "createdAt")) or order["at"],
        })  # fmt: skip
    if not out or any(x["ext_id"] is None for x in out):  # without trade ids the order is the unit
        return [order_trade(order)]
    return out


def order_trade(o: dict) -> dict:
    return {"ext_id": f"order:{o['order_id']}", "order_id": o["order_id"], "symbol": o["symbol"], "side": o["side"],
            "qty": o["qty"], "price": o["price"], "at": o["at"]}  # fmt: skip


def fetch_trades(client: GrowwClient, *, pages: int, manual: bool, since: dt.date | None = None) -> tuple[list[dict], list[str]]:
    """Executed equity trades from the order list (as many pages as Groww returns, up to `pages`), with each
    order's trade list. A failed trade-list call falls back to the order's total."""
    orders: list[dict] = []
    for page in range(pages):
        p = client.get("/order/list", {"segment": "CASH", "page": page, "page_size": 25}, manual=manual)
        got = parse_orders(p)
        orders += got
        raw = (p.get("order_list") or p.get("orders") or []) if isinstance(p, dict) else []
        if len(raw) < 25:
            break
    notes, out, seen = [], [], set()
    for o in orders:
        if not o["order_id"] or o["order_id"] in seen or o["price"] is None or o["at"] is None:
            continue
        seen.add(o["order_id"])
        if since and o["at"].astimezone(IST).date() < since:
            continue
        try:
            tl = client.get(f"/order/trades/{o['order_id']}", {"segment": "CASH", "page": 0, "page_size": 50}, manual=manual)
            out += parse_trades(tl, o)
        except GrowwError as e:
            notes.append(f"{o['symbol']}: trade list unavailable ({e}); used the order total")
            out.append(order_trade(o))
    return out, notes


# ------------------------------------------------------------------ symbol mapping
def resolve(conn, sym: str, isin: str | None) -> str | None:
    if sym and conn.execute("SELECT 1 FROM instruments WHERE market = 'IN' AND symbol = %s", (sym,)).fetchone():
        return sym
    if isin:
        r = conn.execute("SELECT symbol FROM instruments WHERE market = 'IN' AND isin = %s LIMIT 1", (isin,)).fetchone()
        if r:
            return r[0]
    return None


# ------------------------------------------------------------------ holdings
def _open_qty(conn, acct: dict | None) -> dict[str, float]:
    if not acct:
        return {}
    return {s: float(q) for s, q in conn.execute(
        "SELECT symbol, SUM(qty_open) FROM trades WHERE account_id = %s AND status = 'open' GROUP BY symbol", (acct["id"],))}  # fmt: skip


def sync_holdings(conn, rows: list[dict], cfg: dict, *, on: dt.date) -> dict:
    acct = trades.get_account(conn, MARKET)
    open_q = _open_qty(conn, acct)
    existing = trade_advice.holdings(conn, MARKET)
    by_sym: dict[str, list[dict]] = {}
    for h in existing:
        by_sym.setdefault(h["symbol"], []).append(h)
    res = {"added": [], "updated": [], "unchanged": 0, "in_trades": [], "unknown": [], "conflict": [], "gone": [], "failed": [], "hand_kept": []}
    seen = set()
    for g in rows:
        sym = resolve(conn, g["symbol"], g.get("isin"))
        if sym is None:
            res["unknown"].append(g["symbol"] or g.get("isin"))
            continue
        seen.add(sym)
        rest = g["qty"] - open_q.get(sym, 0.0)
        if open_q.get(sym):
            res["in_trades"].append({"symbol": sym, "trades_qty": open_q[sym], "groww_qty": g["qty"]})
        if rest <= 1e-9:
            continue
        mine = by_sym.get(sym, [])
        if len(mine) > 1:
            res["conflict"].append(sym)
            continue
        avg = g["avg"]
        if not mine:
            if not avg or avg <= 0:
                res["failed"].append({"symbol": sym, "error": "Groww gave no average price"})
                continue
            try:
                h = trade_advice.add_holding(conn, MARKET, symbol=sym, qty=rest, avg_price=avg, broker="Groww", added_on=on,
                                             note="imported from Groww", exit_mode=cfg["sync"].get("new_holding_mode", "thesis"),
                                             commit=False)  # fmt: skip
                res["added"].append({"symbol": sym, "qty": rest, "avg": avg, "id": h["id"]})
            except trades.TradesError as e:
                res["failed"].append({"symbol": sym, "error": str(e)})
            continue
        h = mine[0]
        changes = {}
        if abs(float(h["qty"]) - rest) > 1e-6:
            changes["qty"] = (float(h["qty"]), rest)
        if avg and abs(float(h["avg_price"]) - avg) > max(0.005, avg * 1e-6):
            changes["avg_price"] = (float(h["avg_price"]), avg)
        hand = conn.execute("SELECT id, groww_qty, groww_avg, groww_state FROM position_adjustments WHERE holding_id = %s AND undone_at IS NULL "
                            "ORDER BY at DESC, id DESC LIMIT 1", (h["id"],)).fetchone()  # numbers the owner set by hand ("Update")
        if hand and not changes and hand[3] == "open":  # Groww now agrees with the hand numbers: nothing left to ask
            conn.execute("UPDATE position_adjustments SET groww_state = NULL WHERE id = %s", (hand[0],))
        if hand and changes:
            # a holding the owner updated by hand keeps the hand numbers; Groww's are shown as a notice (use Groww's / keep mine), never written silently
            g_qty, g_avg = rest, (avg or float(h["avg_price"]))
            same = hand[3] == "kept" and hand[1] is not None and abs(float(hand[1]) - g_qty) < 1e-6 and abs(float(hand[2]) - g_avg) <= max(0.005, g_avg * 1e-6)
            if not same:
                conn.execute("UPDATE position_adjustments SET groww_qty = %s, groww_avg = %s, groww_seen_at = now(), groww_state = 'open' WHERE id = %s", (g_qty, g_avg, hand[0]))
                res["hand_kept"].append({"symbol": sym, "groww": [g_qty, g_avg], "yours": [float(h["qty"]), float(h["avg_price"])]})
            continue
        if not changes:
            res["unchanged"] += 1
            continue
        for k, (old, new) in changes.items():
            conn.execute(f"UPDATE holdings_existing SET {k} = %s WHERE id = %s", (new, h["id"]))
            trades.audit(conn, "holdings_existing", h["id"], k, old, new, "groww-sync")
        res["updated"].append({"symbol": sym, "changes": {k: list(v) for k, v in changes.items()}})
    for sym, hs in by_sym.items():
        for h in hs:
            if sym in seen or (h["broker"] or "").lower() != "groww":
                continue
            res["gone"].append(sym)
            if cfg["sync"].get("deactivate_missing"):
                conn.execute("UPDATE holdings_existing SET active = FALSE WHERE id = %s", (h["id"],))
                trades.audit(conn, "holdings_existing", h["id"], "active", True, False, "groww-sync: no longer at Groww")
    return res


# ------------------------------------------------------------------ trades -> fills
def _match_fill(conn, acct_id: int, sym: str, side: str, day: dt.date, qty: float, price: float, tol: float) -> int | None:
    r = conn.execute(
        "SELECT f.id FROM fills f JOIN trades t ON t.id = f.trade_id WHERE t.account_id = %s AND t.symbol = %s AND f.side = %s "
        "AND f.deleted_at IS NULL AND f.broker_ref IS NULL AND f.source <> 'move' "
        "AND (f.filled_at AT TIME ZONE 'Asia/Kolkata')::date = %s AND abs(f.qty - %s) < 1e-6 "
        "AND abs(f.price - %s) <= %s * %s / 100.0 ORDER BY abs(f.price - %s), f.id LIMIT 1",
        (acct_id, sym, side, day, qty, price, price, tol, price)).fetchone()  # fmt: skip
    return r[0] if r else None


def _chosen_on(conn, acct_id: int, sym: str, day: dt.date) -> int | None:
    r = conn.execute("SELECT id, chosen FROM buy_days WHERE account_id = %s AND buy_session = %s", (acct_id, day)).fetchone()
    if r and r[1] and sym in (r[1][-1].get("symbols") or []):
        return r[0]
    return None


def _store(conn, t: dict, status: str, run_id: int, fill_id: int | None = None, note: str | None = None) -> None:
    conn.execute(
        "INSERT INTO groww_trades (ext_id, order_id, symbol, side, qty, price, traded_at, status, note, fill_id, run_id) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (ext_id) DO NOTHING",
        (t["ext_id"], t["order_id"], t["symbol"], t["side"], t["qty"], t["price"], t["at"], status, note, fill_id, run_id))  # fmt: skip


def sync_trades(conn, rows: list[dict], cfg: dict, run_id: int) -> dict:
    res = {"matched": [], "imported": [], "outside": [], "already": 0, "failed": []}
    acct = trades.get_account(conn, MARKET)
    tol = float(cfg["sync"].get("price_tol_pct", 0.5))
    known = {r[0] for r in conn.execute("SELECT ext_id FROM groww_trades WHERE ext_id = ANY(%s)", ([t["ext_id"] for t in rows],))}
    fresh = [t for t in rows if t["ext_id"] not in known]
    res["already"] = len(rows) - len(fresh)
    fresh.sort(key=lambda t: (t["at"], t["ext_id"]))
    by_order: dict[str, list[dict]] = {}
    for t in fresh:
        by_order.setdefault(t["order_id"], []).append(t)
    done: set[str] = set()
    for t in fresh:
        if t["ext_id"] in done:
            continue
        sym = resolve(conn, t["symbol"], None)
        day = t["at"].astimezone(IST).date()
        if sym is None or acct is None:
            _store(conn, t, "outside", run_id, note="no Trades account" if acct is None else "unknown stock")
            res["outside"].append(t["symbol"])
            done.add(t["ext_id"])
            continue
        t = t | {"symbol": sym}
        fid = _match_fill(conn, acct["id"], sym, t["side"], day, t["qty"], t["price"], tol)
        group = [t]
        if fid is None and len(by_order[t["order_id"]]) > 1:  # a manual fill for the whole order
            group = [x | {"symbol": sym} for x in by_order[t["order_id"]] if x["ext_id"] not in done]
            q = sum(x["qty"] for x in group)
            px = sum(x["qty"] * x["price"] for x in group) / q
            fid = _match_fill(conn, acct["id"], sym, t["side"], day, q, px, tol)
            if fid is None:
                group = [t]
        if fid is not None:
            ref = group[0]["ext_id"] if len(group) == 1 else f"order:{t['order_id']}"
            conn.execute("UPDATE fills SET broker_ref = %s WHERE id = %s", (ref, fid))
            trades.audit(conn, "fills", fid, "broker_ref", None, ref, "groww-sync: matched")
            for x in group:
                _store(conn, x, "matched", run_id, fill_id=fid)
                done.add(x["ext_id"])
            res["matched"].append({"symbol": sym, "side": t["side"], "qty": sum(x["qty"] for x in group), "fill_id": fid})
            continue
        done.add(t["ext_id"])
        open_t = conn.execute("SELECT id, opened_on, qty_open FROM trades WHERE account_id = %s AND symbol = %s AND status = 'open'",
                              (acct["id"], sym)).fetchone()  # fmt: skip
        belongs = (t["side"] == "sell" and open_t is not None) or (
            t["side"] == "buy" and ((open_t is not None and open_t[1] == day) or _chosen_on(conn, acct["id"], sym, day) is not None))
        if not belongs:
            _store(conn, t, "outside", run_id, note="not part of the Trades test")
            res["outside"].append(sym)
            continue
        qty = min(t["qty"], float(open_t[2])) if t["side"] == "sell" else t["qty"]
        try:
            conn.execute("SAVEPOINT gw")
            v = trades.record_fill(conn, MARKET, symbol=sym, side=t["side"], qty=qty, price=t["price"], filled_at=t["at"],
                                   buy_day_id=_chosen_on(conn, acct["id"], sym, day) if t["side"] == "buy" else None,
                                   confirm_over=True, force=True, source="groww", size_reason="imported from Groww",
                                   commit=False)  # fmt: skip
            fid = conn.execute("SELECT id FROM fills WHERE trade_id = %s AND deleted_at IS NULL ORDER BY id DESC LIMIT 1",
                               (v["id"],)).fetchone()[0]  # fmt: skip
            conn.execute("UPDATE fills SET broker_ref = %s WHERE id = %s", (t["ext_id"], fid))
            trades.audit(conn, "fills", fid, "broker_ref", None, t["ext_id"], "groww-sync: imported")
            conn.execute("RELEASE SAVEPOINT gw")
            _store(conn, t, "imported", run_id, fill_id=fid, note=None if qty == t["qty"] else f"capped at the open {qty:g}")
            res["imported"].append({"symbol": sym, "side": t["side"], "qty": qty, "price": t["price"], "fill_id": fid})
        except trades.TradesError as e:
            conn.execute("ROLLBACK TO SAVEPOINT gw")
            _store(conn, t, "skipped", run_id, note=str(e)[:200])
            res["failed"].append({"symbol": sym, "error": str(e)})
    return res


# ------------------------------------------------------------------ the run
def _counts(h: dict | None, t: dict | None) -> dict:
    c = {}
    if h:
        c |= {"holdings_added": len(h["added"]), "holdings_updated": len(h["updated"]), "holdings_unchanged": h["unchanged"],
              "holdings_unknown": len(h["unknown"]), "holdings_conflict": len(h["conflict"]), "holdings_gone": len(h["gone"])}  # fmt: skip
    if t:
        c |= {"trades_matched": len(t["matched"]), "trades_imported": len(t["imported"]), "trades_outside": len(t["outside"]),
              "trades_already": t["already"], "trades_failed": len(t["failed"])}  # fmt: skip
    return c


def run(conn, *, trigger: str = "cli", client: GrowwClient | None = None, cfg: dict | None = None,
        now: dt.datetime | None = None, what: str = "both") -> dict:  # fmt: skip
    """One sync. Never raises for Groww problems: they end up in the run row (status failed / partial)."""
    paper.float_numeric(conn)
    cfg = cfg or load_config()
    if not cfg["groww"].get("enabled", True):
        return {"status": "skipped", "reason": "groww.enabled is false"}
    manual = trigger in ("button", "cli")
    client = client or GrowwClient(cfg)
    if not conn.execute("SELECT pg_try_advisory_lock(hashtext('groww-sync'))").fetchone()[0]:
        conn.rollback()
        return {"status": "skipped", "reason": "another Groww sync is running"}
    try:
        return _run(conn, trigger, client, cfg, now, what, manual)
    finally:
        conn.rollback()
        conn.execute("SELECT pg_advisory_unlock(hashtext('groww-sync'))")
        conn.commit()


def _run(conn, trigger, client, cfg, now, what, manual) -> dict:
    run_id = conn.execute("INSERT INTO groww_sync_runs (trigger) VALUES (%s) RETURNING id", (trigger,)).fetchone()[0]
    conn.commit()
    now = now or paper.now_utc()
    on = now.astimezone(IST).date()
    h = t = None
    errors, notes = [], []
    if not client.configured:
        return _finish(conn, run_id, "skipped", None, None, ["Groww isn't set up (GROWW_API_KEY / GROWW_TOTP_SECRET)."], [])
    if what in ("both", "holdings"):
        try:
            h = sync_holdings(conn, parse_holdings(client.get("/holdings/user", manual=manual)), cfg, on=on)
            conn.commit()
        except GrowwUnavailable as e:
            conn.rollback()
            return _finish(conn, run_id, "failed", None, None, [str(e)], [])
        except Exception as e:  # noqa: BLE001
            conn.rollback()
            errors.append("holdings: " + redact(f"{type(e).__name__}: {e}")[:300])
    if what in ("both", "trades"):
        try:
            rows, notes = fetch_trades(client, pages=int(cfg["sync"].get("order_pages", 4)), manual=manual)
            t = sync_trades(conn, rows, cfg, run_id)
            conn.commit()
        except GrowwUnavailable as e:
            conn.rollback()
            errors.append(str(e))
        except Exception as e:  # noqa: BLE001
            conn.rollback()
            errors.append("trades: " + redact(f"{type(e).__name__}: {e}")[:300])
    status = "ok" if not errors else ("partial" if (h or t) else "failed")
    return _finish(conn, run_id, status, h, t, errors, notes)


def _finish(conn, run_id: int, status: str, h, t, errors: list[str], notes: list[str]) -> dict:
    details = {"holdings": h, "trades": t, "notes": notes}
    err = redact("; ".join(errors))[:1000] if errors else None
    conn.execute("UPDATE groww_sync_runs SET finished_at = now(), status = %s, counts = %s::jsonb, details = %s::jsonb, error = %s "
                 "WHERE id = %s", (status, json.dumps(_counts(h, t)), json.dumps(details, default=str), err, run_id))  # fmt: skip
    conn.commit()
    if errors:
        log.warning("groww sync %s: %s", status, err)
    return {"id": run_id, "status": status, "counts": _counts(h, t), "holdings": h, "trades": t, "notes": notes, "error": err}


def last_run(conn) -> dict | None:
    r = conn.execute("SELECT id, trigger, started_at, finished_at, status, counts, error FROM groww_sync_runs "
                     "ORDER BY id DESC LIMIT 1").fetchone()  # fmt: skip
    if not r:
        return None
    return dict(zip(("id", "trigger", "started_at", "finished_at", "status", "counts", "error"), r, strict=True))


def summary_line(r: dict) -> str:
    c = r.get("counts") or {}
    if r.get("status") in ("skipped",) or not c:
        return f"Groww sync {r.get('status')}: {r.get('reason') or r.get('error') or 'nothing done'}"
    parts = [
        f"holdings +{c.get('holdings_added', 0)} new, {c.get('holdings_updated', 0)} updated",
        (f"trades {c.get('trades_matched', 0)} matched, {c.get('trades_imported', 0)} imported, "
         f"{c.get('trades_outside', 0)} outside the test"),
    ]
    s = f"Groww sync {r['status']}: " + "; ".join(parts)
    return s + (f" ({r['error']})" if r.get("error") else "")
