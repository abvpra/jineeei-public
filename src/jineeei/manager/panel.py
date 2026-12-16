"""The "Jineeei trades" tab of My Book: everything it shows, read from the real paper account (accounting, engine, baselines). Read-only:
nothing here can place, change or cancel an order. The Stop / Start buttons use the existing kill-switch routes.

  GET /api/manager-book/{m}                          the whole panel
  GET /api/manager-book/{m}/run/{id}/transcript      one run's transcript, as readable lines (a link from the run log)

(The prefix is not /api/manager/ on purpose: a run token reaches only /api/manager/*, so it can never reach these.)"""

from __future__ import annotations

import datetime as dt
import json

from ..research import paper
from . import accounting as A
from . import baselines, state
from . import config as mcfg
from . import transcript as T
from .brief import PLAN_OUTCOME

LINES = 2  # the reason shown on a position or an order is cut to this many lines
URL_CAP = 4


def _f(x):
    return float(x) if x is not None else None


def _iso(x):
    return x.isoformat(timespec="seconds") if isinstance(x, dt.datetime) else (x.isoformat() if isinstance(x, dt.date) else x)


def trim(text: str | None, width: int = 110) -> str:
    """One line cut at a SENTENCE end when one falls in its second half, else at a WORD boundary (with an ellipsis); never in the middle of a word."""
    t = " ".join(str(text or "").split())
    if len(t) <= width:
        return t
    cut = t[: width + 1]
    i = max(cut.rfind(x) for x in (". ", "; ", "? ", "! "))
    if i >= width * 0.5:
        return cut[: i + 1].rstrip()
    j = cut.rfind(" ")
    return (cut[:j] if j > 0 else t[:width]).rstrip(" ,;:-") + "…"


def two_lines(text: str | None, width: int = 110) -> str:
    """The reason as at most two display lines of `width` characters. The model's own two lines are kept (each cut at a sentence or word boundary when too
    long, a third dropped); one long line is wrapped at spaces into two. The full reason is stored and shown whole in the "Why?" popup."""
    import textwrap

    lines = [" ".join(x.split()) for x in str(text or "").splitlines() if x.strip()]
    if len(lines) >= 2:
        return "\n".join(trim(x, width) for x in lines[:LINES])
    t = lines[0] if lines else ""
    parts = textwrap.wrap(t, width=width, break_long_words=False)
    if len(parts) <= LINES:
        return "\n".join(parts)
    return "\n".join([parts[0], trim(" ".join(parts[1:]), width)])


def _links(sources) -> list[str]:
    if isinstance(sources, str):
        try:
            sources = json.loads(sources)
        except ValueError:
            sources = []
    return [s for s in (sources or []) if isinstance(s, str) and s.startswith(("http://", "https://"))][:URL_CAP]


def _order_text(oj: dict | None) -> str:
    return str((oj or {}).get("reason") or "")


def _closes2(conn, market: str, symbols: list[str]) -> dict[str, tuple[dt.date, float, float | None]]:
    """{symbol: (date of the last stored close, that close, the close before it)}: what "Today" is measured against."""
    out: dict = {}
    for sym in symbols:
        rows = conn.execute("SELECT DISTINCT ON (o.trade_date) o.trade_date, o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = %s "
                            "AND o.close IS NOT NULL ORDER BY o.trade_date DESC, (i.series = 'EQ') DESC LIMIT 2", (market, sym)).fetchall()
        if rows:
            out[sym] = (rows[0][0], float(rows[0][1]), float(rows[1][1]) if len(rows) > 1 else None)
    return out


RANGE_SESSIONS = 252  # the 52-week range: the last 252 stored sessions, today included


def range_252(conn, market: str, symbols: list[str]) -> dict[str, tuple[float, float]]:
    """{symbol: (low, high)} over the last 252 stored sessions (the newest included): the lowest low and the highest high; a day with no high or low counts by its close.
    One query for all symbols, bounded to the last ~400 days (a compressed hypertable read stock by stock took 6 s for the page)."""
    syms = sorted(set(symbols))
    if not syms:
        return {}
    rows = conn.execute(
        "SELECT symbol, min(coalesce(low, close)), max(coalesce(high, close)) FROM ("
        " SELECT symbol, low, high, close, row_number() OVER (PARTITION BY symbol ORDER BY trade_date DESC) AS k FROM ("
        "  SELECT DISTINCT ON (i.symbol, o.trade_date) i.symbol, o.trade_date, o.low, o.high, o.close"
        "  FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id"
        "  WHERE i.market = %s AND i.symbol = ANY(%s) AND o.close IS NOT NULL AND o.trade_date >= current_date - 400"
        "  ORDER BY i.symbol, o.trade_date, (i.series = 'EQ') DESC) d) x WHERE k <= %s GROUP BY symbol",
        (market, syms, RANGE_SESSIONS)).fetchall()  # fmt: skip
    return {sym: (float(lo), float(hi)) for sym, lo, hi in rows if lo is not None and hi is not None}


def positions(conn, market: str, a: A.Account, cfg: dict) -> list[dict]:
    plans = {p["symbol"]: p for p in A.plans_open(conn, a.account_id)} if a.account_id else {}
    closes = _closes2(conn, market, list(a.holdings))
    rng = range_252(conn, market, list(a.holdings))
    out = []
    for sym, h in sorted(a.holdings.items(), key=lambda kv: -kv[1].value):
        p = plans.get(sym) or {}
        last = h.last_px
        cd = closes.get(sym)
        lo_hi = rng.get(sym)
        out.append({"symbol": sym, "units": h.units, "avg_cost": _f(h.avg_cost), "last_px": last, "cost": h.cost, "value": h.value, "pnl": round(h.value - h.cost, 2),
                    "low_52w": lo_hi[0] if lo_hi else None, "high_52w": lo_hi[1] if lo_hi else None, "prev_close": cd[2] if cd else None, "close_date": _iso(cd[0]) if cd else None,
                    "pnl_pct": round(100 * (h.value / h.cost - 1), 2) if h.cost else None, "days_held": h.days_held, "opened": _iso(h.opened_on), "underwater": h.underwater,
                    "weight_pct": round(100 * h.value / a.nav, 2) if a.nav else None,
                    "plan": {"state": p.get("state"), "target_pct": _f(p.get("target_pct")), "stop_pct": _f(p.get("stop_pct")), "target_px": _f(p.get("target_px")),
                             "stop_px": _f(p.get("stop_px")), "max_hold_days": p.get("max_hold_days"), "thesis": p.get("thesis"), "add_plan": bool(p.get("add_plan")),
                             "to_target_pct": round(100 * (float(p["target_px"]) / last - 1), 2) if p.get("target_px") and last else None,
                             "to_stop_pct": round(100 * (float(p["stop_px"]) / last - 1), 2) if p.get("stop_px") and last else None} if p else None,
                    "reason": two_lines(p.get("reason")), "reason_full": p.get("reason") or "", "sources": _links(p.get("sources")), "run_id": p.get("run_id")})
    return out


def pending_orders(conn, market: str, aid: int | None) -> list[dict]:
    if aid is None:
        return []
    rows = conn.execute("SELECT id, symbol, side, entry_type, limit_px, money, sell_all, state, eligible_from, expires_on, reason, accepted_at, origin, plan, run_id FROM manager_exec_orders "
                        "WHERE account_id = %s AND state IN ('accepted', 'pending') ORDER BY id", (aid,)).fetchall()
    cols = ("id", "symbol", "side", "entry", "limit_px", "money", "sell_all", "state", "fills_on", "valid_until", "reason", "accepted_at", "origin", "plan", "run_id")
    out = []
    for r in rows:
        d = dict(zip(cols, r, strict=True))
        out.append({**d, "limit_px": _f(d["limit_px"]), "money": _f(d["money"]), "fills_on": _iso(d["fills_on"]), "valid_until": _iso(d["valid_until"]),
                    "accepted_at": _iso(d["accepted_at"]), "reason": two_lines(d["reason"]), "reason_full": d["reason"] or "", "reserved": _f(d["money"]) if d["side"] == "buy" else 0.0,
                    "plan": d["plan"] or {}, "can_cancel": True})
    return out


EXIT_LABEL = {"target": "target", "gap_target": "target", "stop": "stop", "gap_stop": "stop", "max_hold": "max hold", "manager_sell": "model sell", "sell_order": "model sell",
              "red_exit": "guard sell", "sell": "model sell", "owner_override": "owner override"}


def closed_trades(a: A.Account, rows: int, simulated: bool = False) -> list[dict]:
    """The Sells list: every closed trade with its exit reason (target / stop / max hold / model sell) and P&L; a simulated one says so."""
    out = []
    for t in sorted(a.closed, key=lambda t: (t.closed_on, t.fill_id), reverse=True)[:rows]:
        out.append({"symbol": t.symbol, "opened": _iso(t.opened_on), "closed": _iso(t.closed_on), "units": t.units, "cost": t.cost, "net": t.net, "pnl": t.pnl, "pnl_pct": t.pnl_pct,
                    "hold_days": t.hold_days, "outcome": PLAN_OUTCOME.get(t.exit_reason or "", t.exit_reason or "sold"), "exit_reason": t.exit_reason, "override": t.exit_reason == A.OVERRIDE,
                    "exit": EXIT_LABEL.get(t.exit_reason or "", "sold"), "simulated": simulated})  # the real exit reason; a simulated row carries a badge, not a masked reason
    return out


BUY_STATUS = {"accepted": "waiting", "pending": "waiting", "filled": "filled", "expired": "expired", "cancelled": "cancelled", "rejected_at_fill": "rejected"}


def buys(conn, market: str, aid: int | None, rows: int, simulated: bool = False) -> list[dict]:
    """The Buys list: every buy order, waiting / filled / expired / rejected (by the guard, or at the fill for lack of cash), with the date, fill price, units,
    money, fees, a two-line reason and its sources."""
    if aid is None:
        return []
    out = []
    for r in conn.execute(
            "SELECT o.id, o.state, o.state_reason, o.accepted_at, o.symbol, o.money, o.entry_type, o.limit_px, o.reason, o.eligible_from, o.expires_on, o.run_id, f.trade_date, f.price, f.units, f.gross, "
            "f.fees, (SELECT p.sources FROM manager_plans p WHERE p.order_id = o.id LIMIT 1), f.source FROM manager_exec_orders o LEFT JOIN manager_fills f ON f.order_id = o.id "
            "WHERE o.account_id = %s AND o.side = 'buy' AND o.origin IN ('manager') ORDER BY o.id DESC LIMIT %s", (aid, rows)).fetchall():
        out.append({"kind": "order", "id": r[0], "status": BUY_STATUS.get(r[1], r[1]), "state": r[1], "why": r[2], "date": _iso(r[3])[:10] if r[3] else None, "symbol": r[4],
                    "ordered": _f(r[5]), "entry": r[6], "limit_px": _f(r[7]), "reason": two_lines(r[8]), "fills_on": _iso(r[9]), "valid_until": _iso(r[10]), "run_id": r[11],
                    "fill_date": _iso(r[12]), "fill_px": _f(r[13]), "units": _f(r[14]), "money": _f(r[15]), "fees": _f(r[16]), "sources": _links(r[17]), "live_open": r[18] == "live_open", "simulated": simulated})
    for r in conn.execute("SELECT id, run_id, created_at, symbol, why, money, order_json FROM manager_orders WHERE market = %s AND side = 'buy' AND status = 'rejected' AND simulated = %s "
                          "ORDER BY id DESC LIMIT %s", (market, simulated, rows)).fetchall():
        oj = r[6] or {}
        out.append({"kind": "guard", "id": r[0], "status": "rejected", "state": "rejected_by_guard", "why": (r[4] or "")[:300], "date": _iso(r[2])[:10], "symbol": r[3], "ordered": _f(r[5]),
                    "entry": (oj.get("entry") or {}).get("type") if isinstance(oj.get("entry"), dict) else None, "limit_px": None, "reason": two_lines(_order_text(oj)), "run_id": r[1],
                    "fill_date": None, "fill_px": None, "units": None, "money": None, "fees": None, "sources": _links(oj.get("sources")), "simulated": simulated})
    out.sort(key=lambda x: (x["date"] or "", x["id"]), reverse=True)
    return out[:rows]


def ledger(conn, aid: int | None, rows: int) -> list[dict]:
    if aid is None:
        return []
    cols = ("id", "date", "kind", "symbol", "amount", "balance", "note")
    return [dict(zip(cols, r, strict=True)) | {"date": _iso(r[1]), "amount": _f(r[4]), "balance": _f(r[5])} for r in conn.execute(
        "SELECT id, trade_date, kind, symbol, amount, balance, note FROM manager_ledger WHERE account_id = %s ORDER BY id DESC LIMIT %s", (aid, rows))]


def _trigger_label(conn, market: str, rid: int, trigger: str) -> str:
    """A retry that is the day's first run is a "catch-up" (the daily run never happened); any other retry is a "retry"."""
    if trigger != "retry":
        return trigger
    tz = state.TZ[market]
    earlier = conn.execute("SELECT 1 FROM manager_runs e, manager_runs r WHERE r.id = %s AND e.market = r.market AND e.id < r.id AND e.trigger IN ('timer', 'retry') "
                           "AND e.run_mode = 'normal' AND (e.started_at AT TIME ZONE %s)::date = (r.started_at AT TIME ZONE %s)::date LIMIT 1", (rid, tz, tz)).fetchone()
    return "retry" if earlier else "catch-up"


def runs(conn, market: str, rows: int) -> list[dict]:
    out = []
    for r in conn.execute(
            "SELECT id, trigger, status, note, started_at, finished_at, turns, tokens_in, tokens_out, cost_usd, duration_s, denied, web_queries, summary, simulated, run_mode, state, tokens_cache, "
            "length(transcript), thinking_budget FROM manager_runs WHERE market = %s ORDER BY id DESC LIMIT %s", (market, rows)).fetchall():
        rid = r[0]
        searches = T.search_count({"queries": r[12] or [], "tool_calls": (r[16] or {}).get("tool_calls") or {}})
        if not searches and r[18]:  # nothing parsed at run time: count the WebSearch calls in the stored transcript itself
            tr = conn.execute("SELECT transcript FROM manager_runs WHERE id = %s", (rid,)).fetchone()
            searches = T.search_count(None, tr[0] if tr else None)
        orders = conn.execute("SELECT symbol, side, status, codes, why, order_json FROM manager_orders WHERE run_id = %s ORDER BY seq", (rid,)).fetchall()
        denied = r[11] or []
        served = conn.execute("SELECT count(DISTINCT key) FROM manager_served WHERE run_id = %s AND kind = 'stock'", (rid,)).fetchone()[0]
        checked = max(int(served or 0), len({str(x).upper() for x in (r[16] or {}).get("checked") or []}))  # stocks looked at: the server's own record, or the stream's
        buys = sum(1 for o in orders if o[1] == "buy")
        out.append({"id": rid, "trigger": r[1], "trigger_label": _trigger_label(conn, market, rid, r[1]), "status": r[2], "note": r[3], "started_at": _iso(r[4]), "finished_at": _iso(r[5]), "turns": r[6], "tokens_in": r[7], "tokens_out": r[8],
                    "cost_usd": _f(r[9]), "duration_s": _f(r[10]), "queries": searches, "searches": searches, "tokens_cache": r[17], "checked": checked, "buys": buys,
                    "searches_per_buy": round(searches / buys, 1) if buys else None, "thinking": int(r[19]) if r[19] else None, "denied_tools": denied if isinstance(denied, list) else [],
                    "usage_limit": r[2] == "usage_limit", "simulated": bool(r[14]), "run_mode": r[15], "gate": r[3] if r[2] == "blocked" else "passed" if r[2] != "issued" else None,
                    "review_note": (conn.execute("SELECT text FROM manager_notes WHERE run_id = %s ORDER BY id DESC LIMIT 1", (rid,)).fetchone() or [None])[0],
                    "orders": [{"symbol": o[0], "side": o[1], "status": o[2], "codes": o[3] or [], "why": o[4] if o[2] == "rejected" else "", "reason": two_lines(_order_text(o[5]))} for o in orders],
                    "accepted": sum(1 for o in orders if o[2] == "accepted"), "rejected": sum(1 for o in orders if o[2] == "rejected"),
                    "transcript": f"/api/manager-book/{market}/run/{rid}/transcript"})
    return out


def account_ctl(conn, market: str, cfg: dict, row: dict | None) -> dict:
    """The Account section: what the owner set (name, model, schedule, status, guardrails against their caps), the locked real mode, the queued runs, the audit trail."""
    from . import accounts

    caps = cfg["account_caps"]
    eff = {**{k: cfg["guardrails"][k] for k in accounts.GUARD_KEYS if k in cfg["guardrails"]}, **((row or {}).get("guardrails") or {})}
    audit = [{"at": _iso(r[0]), "action": r[1], "by": r[2], "detail": r[3]} for r in conn.execute(
        "SELECT at, action, by, detail FROM manager_audit WHERE market = %s ORDER BY id DESC LIMIT 12", (market,))]
    return {"exists": row is not None, "name": (row or {}).get("name") or ("India" if market == "IN" else "US"), "model": (row or {}).get("model") or cfg["run"]["model"],
            "schedule": (row or {}).get("schedule") or "daily", "status": (row or {}).get("status") or "active", "mode": "paper", "modes": accounts.modes(),
            "start_money": _f((row or {}).get("start_capital")) if row else float(cfg["account"]["start_capital"][market]), "started_on": _iso((row or {}).get("started_on")) if row else None,
            "currency": A.CUR[market], "guardrails": eff, "defaults": {k: cfg["guardrails"][k] for k in accounts.GUARD_KEYS if k in cfg["guardrails"]},
            "caps": {k: caps[k] for k in accounts.GUARD_KEYS}, "models": list(caps["models"]), "schedules": list(accounts.SCHEDULES), "start_money_max": caps["start_money_max"][market],
            "requests": accounts.pending_requests(conn, market), "audit": audit}


def test_view(conn, market: str, cfg: dict) -> dict:
    """The simulated test (Replay): its own account, badged, never part of the performance, the baselines or the verdicts. Its own tiles and chart (the account against
    the index, from the replay's close date) live here and only here."""
    row = A.account_row(conn, market, A.TEST)
    runs_n = conn.execute("SELECT count(*) FROM manager_runs WHERE market = %s AND simulated", (market,)).fetchone()[0]
    out = {"badge": "simulated", "exists": row is not None, "runs": int(runs_n), "note": "Throwaway account: fills at the last stored close at once. Not counted anywhere. Clear it with the button."}
    if row is None:
        return out
    a = A.account(conn, market, None, A.TEST, cfg)
    rows = int(cfg["book"]["panel_closed_rows"])
    pos = positions(conn, market, a, cfg)
    pend = pending_orders(conn, market, row["id"])
    h = header(conn, market, cfg, {"guardrails": (row.get("guardrails") or {})}, row, a, None, a, pos, len(pend), A.TEST)
    h = {k: h[k] for k in ("settled", "label", "basis", "as_of", "why", "value", "profit", "profit_pct", "put_in", "today", "current_value", "invested", "cash", "free", "reserved", "risk", "open", "max_open", "waiting", "fees", "twr_pct", "index_name", "index_pct")}
    h["settled"] = True
    lv = baselines._series(conn, market, A.TEST)
    cv: dict = {"dates": [], "series": {}}
    if len(lv.dropna()):
        first, last = lv.index[0].date(), lv.index[-1].date()
        idx = baselines.index_levels(conn, market, first, last, cfg, A.first_fill_date(conn, row["id"]) or first)  # no fill yet: the index starts at the account's own first day, so it reads 0.00% until a later close exists
        import pandas as pd

        frame = pd.DataFrame({"account": lv, "index": idx}).sort_index().ffill()
        cv = {"dates": [d.date().isoformat() for d in frame.index], "series": {c: [None if pd.isna(x) else round(float(x), 3) for x in frame[c]] for c in frame.columns}}
        h["twr_pct"] = round(float(lv.dropna().iloc[-1]) - 100, 2)
        h["index_pct"] = round(float(idx.dropna().iloc[-1]) - 100, 2) if len(idx.dropna()) else None
        h["index_name"] = baselines.index_name(conn, market, cfg)
        h["from_date"] = first.isoformat()
    try:  # "as of <day> close" is the last close that is stored, never a day that has not closed (the simulated account is valued today)
        last_close = paper.last_session(conn, market)
    except Exception:  # noqa: BLE001
        conn.rollback()
        last_close = None
    if last_close is not None:
        h["as_of"] = _iso(min(last_close, a.as_of)) if getattr(a, "as_of", None) else _iso(last_close)
    else:
        h["as_of"] = h.get("as_of") or (cv["dates"][-1] if cv["dates"] else None)
    return out | {"account": a.summary() | {"start_capital": a.start_capital}, "header": h, "chart": cv, "holdings": pos, "positions": pos, "pending": pend,
                  "decisions": decisions(conn, market, row["id"], True), "sectors": sectors(conn, market, a), "record": record(conn, row["id"], a),
                  "buys": buys(conn, market, row["id"], rows, True), "sells": closed_trades(a, rows, True), "ledger": ledger(conn, row["id"], 60),
                  "live_symbols": []}  # the simulated account is valued at the last stored close: no live prices


def settings(cfg: dict, market: str) -> dict:
    g, b, r = cfg["guardrails"], cfg["book"], cfg["run"]
    return {"enabled": bool(cfg.get("enabled", True)), "model": r["model"], "max_turns": r["max_turns"], "start_capital": cfg["account"]["start_capital"][market],
            "guardrails": {k: g[k] for k in ("max_position_pct", "max_open", "min_cash_pct", "size_of_free_cash_pct", "max_switches_per_week", "max_turnover_pct", "max_orders_per_run", "no_average_down") if k in g},
            "book": {k: b[k] for k in ("revisions_per_day", "verdict_min_trades", "verdict_min_sessions", "shadow_size_pct", "min_buy_us", "us_units_dp")},
            "index": b["index"][market], "note": "Read-only. Limits live in config/manager.toml and are enforced on the server for every order."}


def notes(conn, market: str, n: int = 3) -> list[dict]:
    return [{"written": _iso(r[0]), "run_id": r[1], "model_written": True, "text": r[2]} for r in conn.execute(
        "SELECT created_at, run_id, text FROM manager_notes WHERE market = %s AND kind = 'review' ORDER BY id DESC LIMIT %s", (market, n))]


# ----------------------------------------------------------------------------- the Jineeei panel (top-level page): decisions, header, sectors, record
def _day_of(market: str, ts) -> dt.date | None:
    from zoneinfo import ZoneInfo

    return ts.astimezone(ZoneInfo(A.TZ[market])).date() if isinstance(ts, dt.datetime) else None


def decisions(conn, market: str, aid: int | None, simulated: bool = False, rows: int = 80) -> dict:
    """What the model bought / sold / revised, newest first, each with the run that made it and its status (waiting / filled / expired / cancelled / rejected with
    the reason code / applied for a revision). `reason` is the 2-line display, `reason_full` the whole reason for the "Why?" popup."""
    out = []
    today = A.local_today(market)
    for r in conn.execute(
            "SELECT mo.id, mo.run_id, mo.created_at, mo.symbol, mo.side, mo.status, mo.why, mo.codes, mo.order_json, mo.money, eo.id, eo.state, eo.state_reason, eo.limit_px, eo.eligible_from, "
            "eo.expires_on, f.price, f.units, f.source FROM manager_orders mo LEFT JOIN manager_exec_orders eo ON eo.source_order = mo.id AND eo.account_id = %s AND eo.origin = 'manager' "
            "LEFT JOIN manager_fills f ON f.order_id = eo.id WHERE mo.market = %s AND mo.simulated = %s ORDER BY mo.id DESC LIMIT %s", (aid, market, simulated, rows)).fetchall():
        oj = r[8] or {}
        side = r[4]
        if r[5] == "rejected":
            status, detail = "rejected", (r[6] or "")[:300]
        elif side == "revise":
            status, detail = "applied", ""
        else:
            status, detail = BUY_STATUS.get(r[11], r[11] or "waiting"), r[12] or ""
        full = _order_text(oj)
        out.append({"id": r[0], "run_id": r[1], "at": _iso(r[2]), "date": _iso(_day_of(market, r[2])), "symbol": r[3], "side": side, "status": status, "detail": detail,
                    "codes": list(r[7] or []), "money": _f(r[9]) or _f(oj.get("money")), "confidence": oj.get("confidence"), "reason": two_lines(full), "reason_full": full,
                    "sources": _links(oj.get("sources")), "plan": {k: oj.get(k) for k in ("target", "stop", "thesis", "max_hold_days") if oj.get(k) is not None},
                    "entry": oj.get("entry"), "limit_px": _f(r[13]), "fills_on": _iso(r[14]), "valid_until": _iso(r[15]), "fill_px": _f(r[16]), "units": _f(r[17]), "live_open": r[18] == "live_open",
                    "exec_id": r[10], "can_cancel": r[11] in ("accepted", "pending")})
    return {"today": _iso(today), "rows": out}


def sectors(conn, market: str, a: A.Account) -> list[dict]:
    """Where the money is: each sector's share of the account's value (and cash), at the last settled close."""
    from ..research import trades as rtrades

    d: dict[str, float] = {}
    for sym, h in a.holdings.items():
        k = rtrades.sector_of(conn, market, sym) or "Sector unknown"
        d[k] = d.get(k, 0.0) + h.value
    if a.cash > 0:
        d["Cash"] = a.cash
    tot = sum(d.values()) or 1.0
    return [{"label": k, "value": round(v, 2), "pct": round(100 * v / tot, 2)} for k, v in sorted(d.items(), key=lambda kv: -kv[1])]


def _stats(ts: list) -> dict:
    n = len(ts)
    if not n:
        return {"n": 0, "avg_pct": None, "median_pct": None, "win_rate_pct": None, "avg_days": None, "pnl": 0.0}
    pc = sorted(float(t.pnl_pct) for t in ts)
    mid = pc[n // 2] if n % 2 else (pc[n // 2 - 1] + pc[n // 2]) / 2
    return {"n": n, "avg_pct": round(sum(pc) / n, 2), "median_pct": round(mid, 2), "win_rate_pct": round(100 * sum(1 for t in ts if t.pnl > 0) / n, 1),
            "avg_days": round(sum(t.hold_days for t in ts) / n, 1), "pnl": round(sum(t.pnl for t in ts), 2)}


def record(conn, aid: int | None, a: A.Account) -> dict:
    """The model's record by exit reason, by lane and by stage at entry (average, median, win rate, days held). A trade the owner closed by hand is NOT in it:
    it has its own row ("owner override"), and the verdict never counts it."""
    model, own = A.model_trades(a.closed), A.override_trades(a.closed)
    ctx: dict[str, list] = {}
    for sym, op, cl, c in conn.execute("SELECT symbol, opened_on, closed_on, context FROM manager_plans WHERE account_id = %s AND state = 'closed'", (aid,)).fetchall() if aid else []:
        ctx.setdefault(sym, []).append((op, cl, c or {}))

    def context(t) -> dict:
        best = None
        for op, cl, c in ctx.get(t.symbol, []):
            if op and op <= t.closed_on and (cl is None or cl >= t.opened_on) and (best is None or abs((op - t.opened_on).days) < abs((best[0] - t.opened_on).days)):
                best = (op, c)
        return best[1] if best else {}

    def group(key) -> list[dict]:
        g: dict[str, list] = {}
        for t in model:
            g.setdefault(key(t) or "not recorded", []).append(t)
        return [{"label": k} | _stats(v) for k, v in sorted(g.items(), key=lambda kv: -len(kv[1]))]
    from . import switching

    return {"all": _stats(model), "switches": switching.switch_stats(conn, aid), "limits": switching.limit_stats(conn, aid), "by_exit": group(lambda t: EXIT_LABEL.get(t.exit_reason or "", "sold")), "by_lane": group(lambda t: str(context(t).get("lane") or "")),
            "by_stage": group(lambda t: str(context(t).get("stage") or "")),
            "owner_override": _stats(own) | {"label": "owner override", "separate": True,
                                             "trades": [{"symbol": t.symbol, "closed": _iso(t.closed_on), "pnl": t.pnl, "pnl_pct": t.pnl_pct, "hold_days": t.hold_days} for t in own]},
            "note": "The model's trades only. A trade you closed by hand is scored on its own row and is not in the verdict."}


def _today(pos: list[dict]) -> tuple[float | None, float | None]:
    """What the holdings made since the previous close (money, %), for the positions HELD OVER that close: each against the close before the last one.
    A position bought on or after the last stored close has no session since the buy, so it counts for nothing here (and its buy fees are never a "market
    move"): when that is every position the answer is (None, None) and the tile says "no session since the buy"."""
    pnl = base = 0.0
    held = 0
    for p in pos:
        prev = p.get("prev_close")
        if p.get("opened") and p.get("close_date") and p["opened"] >= p["close_date"]:
            continue
        if prev and p.get("last_px") is not None:
            pnl += (p["last_px"] - prev) * p["units"]
            base += prev * p["units"]
            held += 1
    if pos and not held:
        return None, None
    return round(pnl, 2), (round(100 * pnl / base, 2) if base else None)


def _risk(pos: list[dict]) -> dict:
    """Open risk: the money lost from the last close if every stop hit. A thesis position has no stop: it is counted as "no stop", not as zero risk."""
    r, nostop = 0.0, 0
    for p in pos:
        sp = (p.get("plan") or {}).get("stop_px")
        if sp is None:
            nostop += 1
        elif p.get("last_px") is not None:
            r += max(0.0, (p["last_px"] - float(sp)) * p["units"])
    return {"money": round(r, 2), "no_stop": nostop}


def header(conn, market: str, cfg: dict, ctl: dict, row: dict | None, a: A.Account | None, comp: dict | None, live: A.Account, pos: list[dict], waiting: int, kind: str = "manager") -> dict:
    """The tiles at the top, always: the Trades set (account value, return since the start against the index, total profit, today, current value, invested, cash, open
    risk) and the manager's extras (positions of the limit, against the rules-only shadow / the random control / Me, the verdict, fees). `a` is the last settled
    day; before the first settle it is None and everything comes from the live account (valued at the last stored close), labelled "not settled yet". A tile
    with no data says why in `why`; no tile is ever left out."""
    settled = a is not None
    base = a if settled else live
    acc = (comp or {}).get("accounts") or {}
    ret = (acc.get("manager") or {}).get("return_pct") if kind == "manager" else None
    day = None
    if kind == "manager":
        lv = baselines._series(conn, market, "manager")
        if len(lv.dropna()) >= 2:
            z = lv.dropna()
            day = {"date": z.index[-1].date().isoformat(), "pct": round(float(z.iloc[-1] / z.iloc[-2] - 1) * 100, 2)}
    t_pnl, t_pct = _today(pos)
    mx = (ctl.get("guardrails") or {}).get("max_open") or cfg["guardrails"]["max_open"]
    put_in = base.net_contributed
    why = {}
    if not settled:
        why["twr"] = why["index"] = why["shadow"] = why["control"] = why["me"] = "starts after the first settled session"
        why["verdict"] = "starts after the first settled session"
    sh, ct, me = (acc.get("shadow") or {}).get("return_pct"), (acc.get("control") or {}).get("return_pct"), ((comp or {}).get("me") or {}).get("return_pct")
    gap = lambda x: round(ret - x, 2) if ret is not None and x is not None else None
    out = {"settled": settled, "label": None if settled else "not settled yet", "basis": "last settled close" if settled else "the live account, valued at the last stored close",
           "value": base.nav, "as_of": _iso(a.as_of) if settled and getattr(a, "as_of", None) else None, "twr_pct": ret, "index_name": (comp or {}).get("index_name"),
           "index_pct": ((comp or {}).get("index") or {}).get("return_pct"), "shadow_pct": sh, "control_pct": ct, "me_pct": me, "gap_shadow": gap(sh), "gap_control": gap(ct), "gap_me": gap(me),
           "profit": base.profit, "profit_pct": round(100 * base.profit / put_in, 2) if put_in else None, "put_in": put_in,
           "today": {"money": t_pnl, "pct": t_pct, "date": (pos[0].get("close_date") if pos else None), "note": "no session since the buy" if (pos and t_pnl is None) else None}, "last_day": day,
           "current_value": round(sum(p["value"] for p in pos), 2), "invested": round(sum(p["cost"] for p in pos), 2),
           "cash": live.cash, "free": live.available, "reserved": live.reserved, "risk": _risk(pos) | {"pct": round(100 * _risk(pos)["money"] / base.nav, 2) if base.nav else None},
           "open": len(pos), "max_open": int(mx), "waiting": waiting, "fees": round(float(base.fees), 2),
           "verdict": (comp or {}).get("verdict") or baselines.verdict_for(0, 0, cfg, {}), "why": why}
    return out


def chart(conn, market: str, cfg: dict, row: dict | None, comp: dict | None) -> dict:
    """The account-against-the-index chart's data: every line is 100 on the start date. Before the first settle only that frame (the 100 start point) and the day the
    first point will come ("after the close on <next trading day>"); never an empty space."""
    from ..calendars import expected_sessions

    today = A.local_today(market)
    start = (row or {}).get("started_on") or today
    keys = ("manager", "shadow", "control", "index", "me")
    nxt = None
    try:  # the first session whose close is not stored yet (and that is not before the account's start)
        last = paper.last_session(conn, market)
        lo = max(start, last + dt.timedelta(days=1)) if last else start
        nxt = next(iter(expected_sessions(conn, market, lo, lo + dt.timedelta(days=12))), None)
    except Exception:  # noqa: BLE001 - the calendar is a nicety here
        conn.rollback()
    cv = (comp or {}).get("curves") or {}
    zero = (start - dt.timedelta(days=1)).isoformat() if cv.get("dates") else start.isoformat()
    if not cv.get("dates"):
        return {"pre_settle": True, "start": start.isoformat(), "dates": [zero], "series": {k: [100.0] for k in keys}, "next_day": _iso(nxt), "index_name": (comp or {}).get("index_name"),
                "note": f"first point after the close on {nxt.isoformat() if nxt else 'the next trading day'}"}
    dates = [zero, *cv["dates"]]
    series = {k: [100.0, *cv[k]] for k in keys if k in cv}
    return {"pre_settle": False, "start": start.isoformat(), "dates": dates, "series": series, "next_day": None, "index_name": cv.get("index_name") or (comp or {}).get("index_name"), "note": None}


def audit_log(conn, market: str, rows: int = 60) -> list[dict]:
    return [{"at": _iso(r[0]), "action": r[1], "by": r[2], "detail": r[3]} for r in conn.execute(
        "SELECT at, action, by, detail FROM manager_audit WHERE market = %s ORDER BY id DESC LIMIT %s", (market, rows))]


def live_symbols(conn, market: str, aid: int | None) -> list[str]:
    """The stocks whose live price the page follows: what the account holds and what waits to fill."""
    if aid is None:
        return []
    held = {r[0] for r in conn.execute("SELECT symbol FROM manager_lots WHERE account_id = %s AND units_left > 0", (aid,))}
    wait = {r[0] for r in conn.execute("SELECT symbol FROM manager_exec_orders WHERE account_id = %s AND state IN ('accepted', 'pending')", (aid,))}
    return sorted(held | wait)


def build(conn, market: str, cfg: dict | None = None) -> dict:
    """The whole panel for one market. A market with no account yet returns `started: False` and the settings (so the tab is never blank)."""
    paper.float_numeric(conn)
    cfg = cfg or mcfg.load()
    b = cfg["book"]
    row = A.account_row(conn, market, "manager")
    head = {"market": market, "currency": A.CUR[market], "paper": True, "stopped": state.killed(conn, cfg), "settings": settings(cfg, market), "started": bool(row and row["processed_to"])}
    head["runs"] = runs(conn, market, int(b["panel_run_rows"]))
    head["notes"] = notes(conn, market)
    head["account_ctl"] = account_ctl(conn, market, cfg, row)
    head["test"] = test_view(conn, market, cfg)
    head["buys"] = buys(conn, market, row["id"] if row else None, int(b["panel_closed_rows"]))
    head["decisions"] = decisions(conn, market, row["id"] if row else None)
    head["audit"] = audit_log(conn, market)
    head["muted"] = bool(row and row.get("mute"))
    try:
        from . import progress

        head["progress"] = progress.latest(conn, market, cfg)
    except Exception:  # noqa: BLE001 - the card is a view; the page works without it
        conn.rollback()
        head["progress"] = None
    head["live_symbols"] = live_symbols(conn, market, row["id"] if row else None)
    ctl = head["account_ctl"]
    live = A.account(conn, market, None, "manager", cfg)  # now (deposits made today, orders waiting), next to the settled figures
    waiting = len(pending_orders(conn, market, row["id"] if row else None))
    if row is None or row["processed_to"] is None:
        head["header"] = header(conn, market, cfg, ctl, row, None, None, live, positions(conn, market, live, cfg), waiting)
        head["chart"] = chart(conn, market, cfg, row, None)
        if row is not None:  # opened but not settled yet: the live figures still show (cash, deposits, anything pending)
            head["account_now"] = live.summary() | {"start_capital": live.start_capital}
        return head | {"account": None, "sectors": sectors(conn, market, live), "positions": [], "pending": pending_orders(conn, market, row["id"] if row else None), "closed": [], "sells": [],
                       "ledger": ledger(conn, row["id"] if row else None, int(b["panel_ledger_rows"])), "compare": None, "warnings": list(row["warnings"] or []) if row else []}
    a = A.account(conn, market, row["processed_to"], "manager", cfg)
    comp = baselines.compare(conn, market, cfg, full=True)
    comp_m = (comp.get("accounts") or {}).get("manager") or {}
    pos = positions(conn, market, a, cfg)
    return head | {"as_of": _iso(row["processed_to"]), "started_on": _iso(row["started_on"]),
                   "account": a.summary() | {"start_capital": a.start_capital, "twr_pct": comp_m.get("return_pct"), "live": live.summary()},
                   "header": header(conn, market, cfg, ctl, row, a, comp, live, pos, waiting), "chart": chart(conn, market, cfg, row, comp), "sectors": sectors(conn, market, a), "record": record(conn, row["id"], a),
                   "positions": pos, "pending": pending_orders(conn, market, row["id"]), "closed": closed_trades(a, int(b["panel_closed_rows"])), "sells": closed_trades(a, int(b["panel_closed_rows"])),
                   "ledger": ledger(conn, row["id"], int(b["panel_ledger_rows"])), "compare": comp, "warnings": list(row["warnings"] or [])}


def transcript_lines(raw: str, cap: int = 600) -> list[dict]:
    """A run's stream-json as {role, kind, text} lines a person can read (tool calls and results shortened)."""
    out: list[dict] = []
    for ln in (raw or "").splitlines():
        try:
            j = json.loads(ln)
        except ValueError:
            continue
        t = j.get("type")
        if t == "assistant":
            for c in (j.get("message") or {}).get("content") or []:
                if c.get("type") == "text":
                    out.append({"role": "model", "kind": "text", "text": str(c.get("text", ""))[:cap * 3]})
                elif c.get("type") == "tool_use":
                    out.append({"role": "model", "kind": "tool", "text": f"{c.get('name')} {json.dumps(c.get('input'), default=str)[:cap]}"})
        elif t == "user":
            for c in (j.get("message") or {}).get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    body = c.get("content")
                    txt = " ".join(x.get("text", "") for x in body if isinstance(x, dict)) if isinstance(body, list) else str(body or "")
                    out.append({"role": "tool", "kind": "result", "text": txt[:cap]})
        elif t == "system" and j.get("subtype") == "init":
            out.append({"role": "system", "kind": "init", "text": f"tools: {', '.join(j.get('tools') or [])}; model {j.get('model')}"})
        elif t == "result":
            out.append({"role": "system", "kind": "result", "text": str(j.get("result") or j.get("subtype") or "")[:cap]})
    return out
