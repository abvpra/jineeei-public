"""The manager's database side: kill switch, runs, the one-time redeem of a run token, uploaded transcripts, what the model was shown, the
orders (accepted or rejected, and why), and the paper book the guardrails are checked against.

The book is the real account (TASK 3, `accounting.account`): cash, FIFO lots, plans, pending orders. Pending buys reserve cash and count toward
the position limits."""

from __future__ import annotations

import copy
import datetime as dt
import json
import logging
import time
from zoneinfo import ZoneInfo

from ..research import data as rdata
from ..research import evaluator
from . import accounting as A
from . import config as mcfg
from . import manager_guard as G
from . import progress as P
from . import transcript as T
from .transcript import normalize_url

log = logging.getLogger(__name__)
TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}
STOPPED = "stopped"


def _j(x) -> str:
    return json.dumps(x, default=str, allow_nan=False)


# ----------------------------------------------------------------------------- kill switch
def killed(conn, cfg: dict | None = None) -> str | None:
    """Why the manager must not run or accept orders, or None: manager.toml enabled = false, or the "Stop manager" flag in the database."""
    cfg = cfg or mcfg.load()
    if not cfg.get("enabled", True):
        return "disabled in config/manager.toml (enabled = false)"
    row = conn.execute("SELECT value, updated_by, updated_at FROM manager_flags WHERE key = %s", (STOPPED,)).fetchone()
    if row and row[0] == "true":
        return f"stopped by {row[1] or 'the owner'} at {row[2]:%Y-%m-%d %H:%M}"
    return None


def set_stopped(conn, stopped: bool, by: str = "owner", note: str = "") -> bool:
    """Flips the Stop flag; returns True when it changed. Every change is logged."""
    cur = conn.execute("SELECT value FROM manager_flags WHERE key = %s", (STOPPED,)).fetchone()
    new = "true" if stopped else "false"
    if cur and cur[0] == new:
        return False
    conn.execute("INSERT INTO manager_flags (key, value, updated_by) VALUES (%s, %s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, "
                 "updated_at = now(), updated_by = EXCLUDED.updated_by", (STOPPED, new, by))
    conn.execute("INSERT INTO manager_flag_log (key, value, by, note) VALUES (%s, %s, %s, %s)", (STOPPED, new, by, note or None))
    conn.commit()
    return True


# ----------------------------------------------------------------------------- runs
def create_run(conn, market: str, trigger: str = "cli", model: str | None = None, status: str = "issued", note: str | None = None, mode: str = "normal") -> int:
    rid = conn.execute("INSERT INTO manager_runs (market, trigger, model, status, note, run_mode, simulated, finished_at) VALUES (%s, %s, %s, %s, %s, %s, %s, "
                       "CASE WHEN %s IN ('blocked', 'killed') THEN now() END) RETURNING id", (market, trigger, model, status, note, mode, mode == "replay", status)).fetchone()[0]
    conn.commit()
    return rid


def set_token(conn, run_id: int, nonce: str, expires: int) -> None:
    conn.execute("UPDATE manager_runs SET nonce = %s, expires_at = to_timestamp(%s) WHERE id = %s", (nonce, expires, run_id))
    conn.commit()


def get_run(conn, run_id: int) -> dict | None:
    cols = ["id", "market", "trigger", "status", "note", "started_at", "finished_at", "nonce", "expires_at", "orders_used_at", "model", "transcript_hash",
            "state", "turns", "tokens_in", "tokens_out", "tokens_cache", "cost_usd", "duration_s", "web_queries", "denied", "summary", "simulated", "run_mode",
            "stop_requested_at", "stop_reason"]
    r = conn.execute(f"SELECT {', '.join(cols)} FROM manager_runs WHERE id = %s", (run_id,)).fetchone()
    return dict(zip(cols, r, strict=True)) if r else None


def set_fill_date(conn, run_id: int, trigger: str, fill_date: str | None) -> None:
    """A simulated run's card says which close its orders fill at: kept in the run's state (the step parser's own state starts from it)."""
    prog = P.new_progress(trigger, "replay", fill_date)
    conn.execute("UPDATE manager_runs SET state = coalesce(state, '{}'::jsonb) || jsonb_build_object('progress', %s::jsonb) WHERE id = %s", (_j(prog), run_id))
    conn.commit()


def run_stop(conn, run_id: int) -> str | None:
    """Why ONE run must stop ("Stop this run" was pressed), or None. The global kill switch is a different thing and is not touched."""
    r = conn.execute("SELECT stop_requested_at, stop_reason FROM manager_runs WHERE id = %s", (run_id,)).fetchone()
    return (r[1] or "stopped by the owner") if r and r[0] else None


def redeem_orders(conn, run_id: int, nonce: str) -> str | None:
    """Atomic: the first caller gets "first", every later one None (the endpoint answers 409), except ONE fix-up call ("fixup") that is allowed
    only when the first submission was rejected for format only (fixup_symbols is set)."""
    r = conn.execute("UPDATE manager_runs SET orders_used_at = now(), status = CASE WHEN status = 'issued' THEN 'running' ELSE status END "
                     "WHERE id = %s AND nonce = %s AND orders_used_at IS NULL AND status IN ('issued', 'running') RETURNING id", (run_id, nonce)).fetchone()
    if r is None:
        r = conn.execute("UPDATE manager_runs SET fixup_used_at = now() WHERE id = %s AND nonce = %s AND orders_used_at IS NOT NULL "
                         "AND fixup_symbols IS NOT NULL AND fixup_used_at IS NULL AND status IN ('issued', 'running') RETURNING id", (run_id, nonce)).fetchone()
        conn.commit()
        return "fixup" if r is not None else None
    conn.commit()
    return "first"


def fixup_open(conn, run_id: int) -> list[str] | None:
    """The symbols the one fix-up submission may contain, or None when none is open (not set, or already used)."""
    r = conn.execute("SELECT fixup_symbols FROM manager_runs WHERE id = %s AND fixup_symbols IS NOT NULL AND fixup_used_at IS NULL", (run_id,)).fetchone()
    return list(r[0]) if r else None


def set_fixup_symbols(conn, run_id: int, symbols: list[str]) -> None:
    conn.execute("UPDATE manager_runs SET fixup_symbols = %s WHERE id = %s", (symbols, run_id))
    conn.commit()


def append_events(conn, run_id: int, lines: list[str]) -> dict:
    """Adds uploaded stream-json lines to the run's transcript and parses them into its state (search queries, result URLs, denials...).
    The row is locked while it is read-modified-written, so two batches never lose each other."""
    row = conn.execute("SELECT state, status, trigger, simulated FROM manager_runs WHERE id = %s FOR UPDATE", (run_id,)).fetchone()
    if row is None:
        conn.rollback()
        raise KeyError(run_id)
    state = row[0] or {}
    for k, v in T.new_state().items():
        state.setdefault(k, v)
    T.ingest(state, lines)
    try:  # the live progress card: a parser fault must never lose the transcript
        prog = state.setdefault("progress", P.new_progress(row[2], "replay" if row[3] else "normal"))
        P.add(conn, run_id, P.steps_from(lines, prog), commit=False)
    except Exception:
        log.warning("run %s: progress steps failed", run_id, exc_info=True)
    text = "".join(T.strip_thinking(x.rstrip("\n")) + "\n" for x in lines)  # thinking text is never stored
    conn.execute("UPDATE manager_runs SET transcript = transcript || %s, state = %s::jsonb, status = CASE WHEN status = 'issued' THEN 'running' ELSE status END "
                 "WHERE id = %s", (text, _j(state), run_id))
    conn.commit()
    return state


def finish_run(conn, run_id: int, status: str, note: str | None = None, **cols) -> None:
    """Closes a run: status, note and the numbers parsed from the transcript (hash, turns, tokens, cost, duration, queries, denials)."""
    import hashlib

    row = conn.execute("SELECT transcript, state FROM manager_runs WHERE id = %s", (run_id,)).fetchone()
    if row is None:
        return
    state = row[1] or {}
    tot = T.usage_totals(state) if state else {"tokens_in": None, "tokens_out": None, "tokens_cache": None}
    res = state.get("result") or {}
    conn.execute(
        "UPDATE manager_runs SET status = %s, note = coalesce(%s, note), finished_at = now(), transcript_hash = %s, turns = %s, tokens_in = %s, tokens_out = %s, "
        "tokens_cache = %s, cost_usd = %s, duration_s = coalesce(%s, extract(epoch FROM now() - started_at)), web_queries = %s::jsonb, denied = %s::jsonb, "
        "summary = coalesce(%s::jsonb, summary) WHERE id = %s",
        (status, note, hashlib.sha256((row[0] or "").encode()).hexdigest() if row[0] else None, T.turns(state) or None, tot["tokens_in"], tot["tokens_out"],
         tot["tokens_cache"], res.get("total_cost_usd"), (res.get("duration_ms") / 1000) if res.get("duration_ms") else cols.get("duration_s"),
         _j(state.get("queries") or []), _j([{k: v for k, v in d.items() if k != "key"} for d in state.get("denied") or []]),
         _j(cols["summary"]) if cols.get("summary") is not None else None, run_id))
    conn.commit()


def recent_runs(conn, market: str, n: int = 10) -> list[dict]:
    rows = conn.execute("SELECT id, status, note, started_at, finished_at, turns, tokens_in, tokens_out, cost_usd, duration_s FROM manager_runs WHERE market = %s "
                        "ORDER BY id DESC LIMIT %s", (market, n)).fetchall()
    cols = ["id", "status", "note", "started_at", "finished_at", "turns", "tokens_in", "tokens_out", "cost_usd", "duration_s"]
    return [dict(zip(cols, r, strict=True)) for r in rows]


def median_tokens(conn, market: str, n: int = 10, before_id: int | None = None) -> float | None:
    rows = conn.execute("SELECT coalesce(tokens_in, 0) + coalesce(tokens_out, 0) + coalesce(tokens_cache, 0) FROM manager_runs WHERE market = %s AND status = 'done' AND turns IS NOT NULL "
                        "AND (%s::bigint IS NULL OR id < %s) ORDER BY id DESC LIMIT %s", (market, before_id, before_id, n)).fetchall()
    xs = sorted(float(r[0]) for r in rows)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


# ----------------------------------------------------------------------------- what the model was shown
def record_served(conn, run_id: int, kind: str, key: str, body: dict) -> None:
    conn.execute("INSERT INTO manager_served (run_id, kind, key, body) VALUES (%s, %s, %s, %s::jsonb)", (run_id, kind, key, _j(body)))
    conn.execute("UPDATE manager_runs SET status = 'running' WHERE id = %s AND status = 'issued'", (run_id,))
    conn.commit()


def served(conn, run_id: int) -> list[tuple[str, str, dict]]:
    return [(k, key, body) for k, key, body in conn.execute("SELECT kind, key, body FROM manager_served WHERE run_id = %s ORDER BY id", (run_id,))]


# ----------------------------------------------------------------------------- orders
def store_orders(conn, run_id: int, market: str, decisions: list[G.Decision]) -> dict[int, int]:
    """Stores every decision (accepted or rejected, and why). Returns {seq: manager_orders.id}."""
    ids: dict[int, int] = {}
    for d in decisions:
        ids[d.seq] = conn.execute("INSERT INTO manager_orders (run_id, market, seq, symbol, side, status, why, codes, order_json, money) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s) RETURNING id",
                                  (run_id, market, d.seq, d.symbol, d.order.get("side") if isinstance(d.order, dict) else None, d.status, d.why[:2000], d.codes, _j(d.order), d.money)).fetchone()[0]
    conn.commit()
    return ids


def week_start(market: str, now: dt.datetime | None = None) -> dt.date:
    local = (now or dt.datetime.now(dt.UTC)).astimezone(ZoneInfo(TZ[market])).date()
    return local - dt.timedelta(days=local.weekday())


def new_buys_this_week(conn, market: str, now: dt.datetime | None = None, simulated: bool = False) -> int:
    start = dt.datetime.combine(week_start(market, now), dt.time.min, ZoneInfo(TZ[market]))
    return int(conn.execute("SELECT count(*) FROM manager_orders WHERE market = %s AND status = 'accepted' AND side = 'buy' AND order_json->>'new_position' = 'true' "
                            "AND created_at >= %s AND simulated = %s", (market, start, simulated)).fetchone()[0])


def switches_this_week(conn, market: str, now: dt.datetime | None = None, simulated: bool = False) -> int:
    """Accepted switches (buys carrying funded_by) of this market in this ISO week."""
    start = dt.datetime.combine(week_start(market, now), dt.time.min, ZoneInfo(TZ[market]))
    return int(conn.execute("SELECT count(*) FROM manager_orders WHERE market = %s AND status = 'accepted' AND side = 'buy' AND order_json->>'funded_by' IS NOT NULL "
                            "AND created_at >= %s AND simulated = %s", (market, start, simulated)).fetchone()[0])


def turnover_recent(conn, market: str, account_id: int | None, cfg: dict, now: dt.datetime | None = None) -> float:
    """Money the manager's own buy and sell orders moved in the last `turnover_sessions` sessions (accepted, waiting or filled). Plan exits, owner overrides, the
    shadow and the control are other origins and are not counted."""
    if not account_id:
        return 0.0
    from . import engine

    n = int(cfg["guardrails"].get("turnover_sessions", 5))
    now = now or dt.datetime.now(dt.UTC)
    today = now.astimezone(ZoneInfo(TZ[market])).date()
    try:
        days = engine.sessions(conn, market, today - dt.timedelta(days=21), today)
    except Exception:  # noqa: BLE001
        days = []
    first = days[-n] if len(days) >= n else today - dt.timedelta(days=7)
    start = dt.datetime.combine(first, dt.time.min, ZoneInfo(TZ[market]))
    r = conn.execute("SELECT COALESCE(SUM(COALESCE(e.money, mo.money, 0)), 0) FROM manager_exec_orders e LEFT JOIN manager_orders mo ON mo.id = e.source_order "
                     "WHERE e.account_id = %s AND e.origin = 'manager' AND e.state IN ('accepted', 'pending', 'filled') AND e.accepted_at >= %s", (account_id, start)).fetchone()
    return float(r[0] or 0)


def recent_orders(conn, market: str, n: int = 15, simulated: bool = False) -> list[dict]:
    rows = conn.execute("SELECT o.id, o.run_id, o.created_at, o.symbol, o.side, o.status, o.why, o.money, o.order_json FROM manager_orders o WHERE o.market = %s AND o.simulated = %s "
                        "ORDER BY o.id DESC LIMIT %s", (market, simulated, n)).fetchall()
    return [{"id": r[0], "run": r[1], "at": r[2].isoformat(timespec="minutes"), "symbol": r[3], "side": r[4], "status": r[5], "why": r[6],
             "money": float(r[7]) if r[7] is not None else None, "order": r[8]} for r in rows]


# ----------------------------------------------------------------------------- facts the guardrails read
def last_close(conn, market: str, symbol: str) -> float | None:
    r = conn.execute("SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = %s AND o.close IS NOT NULL "
                     "ORDER BY o.trade_date DESC, (i.series = 'EQ') DESC LIMIT 1", (market, symbol)).fetchone()
    return float(r[0]) if r else None


def universe_symbols(conn, market: str) -> set[str] | None:
    """The market's latest liquidity universe (IN_LIQ / US_LIQ); None when none is stored (then no buy is accepted)."""
    try:
        df = rdata.universe(market, conn=conn)
    except Exception:  # noqa: BLE001
        conn.rollback()
        return None
    return set(df["symbol"]) if len(df) else None


def evaluator_verdicts(conn, market: str, symbols: list[str]) -> dict[str, str]:
    if not symbols:
        return {}
    return {s: v["verdict"] for s, v in evaluator.latest(conn, market, list(symbols)).items()}


def book(conn, market: str, cfg: dict | None = None, as_of: dt.date | None = None, kind: str = "manager") -> tuple[G.Book, list[dict]]:
    """(the Book the guard checks, position rows for the brief), from the real account. `Book.cash` is what can still be spent (cash less the money
    reserved for buys that have not filled); a pending buy counts as a position of that money, so the 10% / 8-open / 10%-cash limits hold for orders in
    flight too. `equity` is then the account's NAV."""
    cfg = cfg or mcfg.load()
    a = A.account(conn, market, as_of, kind, cfg)
    pos: dict[str, G.Position] = {}
    detail: list[dict] = []
    for sym, h in a.holdings.items():
        pos[sym] = G.Position(sym, round(h.cost, 2), round(h.value, 2), h.underwater, bool(h.plan and h.plan.get("add_plan")))
        detail.append({"symbol": sym, "units": h.units, "cost": round(h.cost, 2), "value": round(h.value, 2), "avg_px": round(h.avg_cost, 4) if h.avg_cost else None, "last_px": h.last_px,
                       "pnl_pct": round(100 * (h.value / h.cost - 1), 2) if h.cost else None, "opened": h.opened_on.isoformat(), "days_held": h.days_held, "under_water": h.underwater,
                       "add_plan": bool(h.plan and h.plan.get("add_plan")), "plan": h.plan})
    for o in a.pending:
        if o["side"] != "buy":
            continue
        m = float(o["money"] or 0)
        if o["symbol"] in pos:
            pos[o["symbol"]].cost += m
            pos[o["symbol"]].value += m
        else:
            pos[o["symbol"]] = G.Position(o["symbol"], m, m, False, False, pending=True)
    return G.Book(a.available, pos), detail


def build_context(conn, market: str, run_id: int, symbols: list[str], cfg: dict | None = None) -> G.GuardContext:
    """Everything the guard needs, from the database: the book, the week's buys, the universe, Evaluator verdicts, the numbers the model was
    shown (this run's served brief and stock briefs, plus a fresh stock brief of every ordered stock), and this run's web search URLs."""
    from . import brief

    cfg = cfg or mcfg.load()
    kind = mcfg.kind_of(cfg)
    bk, _ = book(conn, market, cfg, kind=kind)
    allowed: list[float] = []
    have_stock: set[str] = set()
    from ..research.stock_chat import allowed_numbers

    for served_kind, key, body in served(conn, run_id):  # (not `kind`: that is the account kind used below)
        allowed += allowed_numbers(body, json.dumps(body, default=str))
        if served_kind == "stock":
            have_stock.add(key.upper())
    for sym in sorted({s.upper() for s in symbols if s} - have_stock):
        try:
            body = brief.stock_view(conn, market, sym, cfg)
            allowed += allowed_numbers(body, json.dumps(body, default=str))
        except Exception:  # noqa: BLE001 - a stock with no data: its reason can only use the brief's numbers
            conn.rollback()
    from . import engine

    acct = A.account(conn, market, None, kind, cfg)
    plans = {sym: {k: h.plan.get(k) for k in ("target_pct", "stop_pct", "thesis", "max_hold_days")} for sym, h in acct.holdings.items() if h.plan}
    closes = {s.upper(): c for s in symbols if s for c in [last_close(conn, market, s.upper())] if c}
    ctx = G.GuardContext(market=market, cfg=cfg, book=bk, switches_week=switches_this_week(conn, market, simulated=kind == A.TEST), universe=universe_symbols(conn, market),
                         last_close=closes, held_sessions={sym: int(h.days_held) for sym, h in acct.holdings.items()},
                         turnover_recent=turnover_recent(conn, market, acct.account_id, cfg),
                         evaluator=evaluator_verdicts(conn, market, [s.upper() for s in symbols if s]), allowed_numbers=allowed, plans=plans,
                         revised_today=engine.revised_symbols_today(conn, acct.account_id, market) if acct.account_id else set(),
                         pending_sells={p["symbol"] for p in acct.pending if p["side"] == "sell"})
    ck = cfg.get("checks") or {}
    ctx.require_checked = bool(ck.get("require_checked", False))
    ctx.min_searches = int(ck.get("min_searches_per_buy", 0) or 0)
    ctx.require_brief = bool(ck.get("require_all_parts", False))
    ctx.names = served_names(conn, run_id)
    refresh_urls(conn, run_id, ctx)
    return ctx


def served_names(conn, run_id: int) -> dict[str, str]:
    """symbol -> the company name as this run was served it (get_stock / get_stocks)."""
    return {key.upper(): str(body.get("name") or "") for kind, key, body in served(conn, run_id) if kind == "stock" and isinstance(body, dict)}


def refresh_urls(conn, run_id: int, ctx: G.GuardContext) -> None:
    run = get_run(conn, run_id)
    st = (run or {}).get("state") or {}
    ctx.search_urls = {normalize_url(u) for u in st.get("urls", [])}
    ctx.queries = [q for q in st.get("queries", []) if isinstance(q, str)]  # the stored transcript's WebSearch queries (the upload may be a moment behind)
    rows = served(conn, run_id)
    ctx.checked = {key.upper() for kind, key, _b in rows if kind == "stock"}
    ctx.brief_parts, ctx.brief_read = brief_progress(rows)


def brief_progress(rows) -> tuple[int | None, set[int]]:
    """(parts the brief has, the part numbers served) from a run's served rows. A brief body with no `parts` is one whole part."""
    need, read = None, set()
    for kind, _key, body in rows:
        if kind != "brief" or not isinstance(body, dict):
            continue
        n = body.get("parts") if isinstance(body.get("parts"), int) else 1
        need = max(need or 0, n)
        read.add(int(body.get("part") or 1) if isinstance(body.get("part") or 1, int) else 1)
    return need, read


def attempt_copy(ctx: G.GuardContext) -> G.GuardContext:
    """A fresh copy to validate against (validate_batch changes the book as it accepts orders)."""
    c = copy.copy(ctx)
    c.book = copy.deepcopy(ctx.book)
    return c


def wait_for_citations(conn, run_id: int, ctx: G.GuardContext, raw_orders, seconds: float, validate=G.validate_batch) -> list[G.Decision]:
    """Validates; while some order fails ONLY on a cited URL, re-reads the run's search URLs (the runner uploads the transcript as it reads it,
    so the search result may be a moment behind the order) for up to `seconds`, then gives the final answer."""
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        decisions = validate(raw_orders, attempt_copy(ctx))
        pending = [d for d in decisions if d.codes and set(d.codes) <= {"citation", "not_searched"}]  # both depend on the upload, which may be a moment behind
        if not pending or time.monotonic() >= deadline:
            return decisions
        time.sleep(0.4)
        refresh_urls(conn, run_id, ctx)
