"""The yardsticks the manager is judged against (TASK 3), all from the same start capital on the same calendar:

  (a) rules-only shadow   on each manager trading-run day it buys the top Recommended picks the Trades rules allow (trusted lanes, no Late or Falling
                          stage, Evaluator not red: `trades.candidates_for`), under the same guard limits (10% per stock, 8 open, 10% cash),
                          and leaves them on the p_hold exits (the policy in config/exits.toml: +10% or the first target, whichever is lower, no price stop, 3
                          months, and sold when the Evaluator turns red). It trades through the same fill engine and ledger as the manager.
  (b) random control      on the manager's buy days, as many buys as the manager made, each a random liquid stock (seeded, so it is repeatable) with the
                          manager's own money, target / stop / thesis / max hold and entry copied per order: only the stock choice differs.
  (c) index buy-and-hold  NIFTY 500 (NIFTY 50 when it is not stored) or SPY from the day before the account's first session.
  (d) My Book "Me"        the owner's time-weighted return (research/mybook.book_curves), shown for comparison.

Metrics (per account): return, max drawdown, win rate, average win and loss, profit factor, average hold, exposure, and the My Book tiers. A verdict needs
30 closed trades and 60 sessions (config [book]); until then the panel says how far away it is."""

from __future__ import annotations

import datetime as dt
import logging
import random

import pandas as pd

from ..research import evaluator, exits, paper
from ..research import mybook_rules as R
from . import accounting as A
from . import config as mcfg
from . import engine, state

log = logging.getLogger(__name__)
RUN_STATUSES = ("done", "failed", "usage_limit")  # a run day for the baselines: the manager was asked (not blocked by the gate or the kill switch)


# ----------------------------------------------------------------------------- the run-day hooks (called when a trading run is closed)
def _warn(conn, market: str, kind: str, text: str) -> None:
    row = A.account_row(conn, market, kind)
    if row:
        ws = list(row["warnings"] or [])
        if text not in ws:
            conn.execute("UPDATE manager_accounts SET warnings = %s::jsonb WHERE id = %s", (A._j((ws + [text])[-20:]), row["id"]))
            conn.commit()


def on_run_finished(conn, run_id: int, cfg: dict | None = None) -> dict:
    """After a trading run closes (not a review, not a blocked run): the shadow buys its picks, the control copies the manager's buys. Idempotent and
    never raises: a baseline that cannot trade says why in its account warnings."""
    cfg = cfg or mcfg.load()
    run = state.get_run(conn, run_id)
    out: dict = {}
    if not run or run["trigger"] == "review" or run["simulated"] or run["status"] not in RUN_STATUSES:
        return out  # a simulated test run gives the baselines nothing
    market = run["market"]
    for name, fn in (("shadow", shadow_buys), ("control", control_copy)):
        try:
            out[name] = fn(conn, market, run, cfg)
        except Exception as e:
            conn.rollback()
            log.warning("baseline %s failed for run %s", name, run_id, exc_info=True)
            _warn(conn, market, name, f"run {run_id}: {type(e).__name__}: {str(e)[:120]}")
            out[name] = {"error": str(e)[:120]}
    return out


def _held_or_pending(a: A.Account) -> set[str]:
    return set(a.holdings) | {p["symbol"] for p in a.pending}


def p_hold_plan(market: str, close: float | None, t1: float | None) -> dict:
    """The p_hold exit as a plan: sell all at entry +gain or the first target (the lower), no price stop, sold after `months` (config/exits.toml)."""
    ph = exits.load_config(market=market, as_policy="p_hold")["p_hold"]
    target = float(ph["gain"]) * 100
    if ph.get("use_v0_target", True) and t1 and close and t1 > close:
        target = min(target, (t1 / close - 1) * 100)
    return {"target": round(max(target, 0.5), 3), "stop": None, "thesis": "p_hold: hold until profit (no price stop)", "max_hold_days": round(float(ph["months"]) * 30.4), "add_plan": False}


def shadow_buys(conn, market: str, run: dict, cfg: dict) -> dict:
    from ..research import trades

    row = A.ensure_account(conn, market, "shadow", cfg)
    if conn.execute("SELECT 1 FROM manager_exec_orders WHERE account_id = %s AND origin = 'shadow' AND run_id = %s LIMIT 1", (row["id"], run["id"])).fetchone():
        return {"skipped": "already done for this run"}
    at = run["started_at"]
    acct = A.account(conn, market, None, "shadow", cfg)
    tcfg = trades.load_config()
    signal = paper.last_session(conn, market)
    stub = {"id": -1, "settings": trades.default_settings(tcfg), "slot_size": max(acct.nav * float(cfg["book"]["shadow_size_pct"]) / 100, 1.0)}
    try:
        _ranked, cands, _n = trades.candidates_for(conn, stub, market, "recommended", engine.eligible_from(conn, market, at), signal, at)
    except trades.TradesError as e:
        _warn(conn, market, "shadow", f"{run['started_at']:%Y-%m-%d}: no picks ({e})")
        return {"skipped": str(e)[:120]}
    from . import manager_guard as G

    bk, _ = state.book(conn, market, cfg, kind="shadow")
    verdicts = {c["symbol"]: (c.get("evaluator") or {}).get("verdict") for c in cands}
    ctx = G.GuardContext(market=market, cfg=cfg, book=bk, universe=state.universe_symbols(conn, market), evaluator=verdicts)
    want = int(tcfg["buy_day"]["buys"])
    bought: list[str] = []
    for c in sorted([x for x in cands if x["eligible"] and x.get("in_top")], key=lambda x: x.get("top_rank") or 99):
        if len(bought) >= want:
            break
        if c["symbol"] in _held_or_pending(acct) or c["symbol"] in bk.positions:
            continue
        money = round(acct.nav * float(cfg["book"]["shadow_size_pct"]) / 100, 2)
        order = {"symbol": c["symbol"], "side": "buy", "money": money}
        if G.check_buy(order, ctx):
            continue
        G._apply(order, ctx)
        plan = p_hold_plan(market, c.get("close"), c.get("t1"))
        eid = engine.add_exec_order(conn, row["id"], market, "shadow", c["symbol"], "buy", money=money, entry={"type": "open"}, ref_px=c.get("close"), plan=plan, run_id=run["id"],
                                    reason=f"rules-only pick, rank {c.get('rank')}", now=at)
        engine.add_plan(conn, row["id"], c["symbol"], eid, plan, f"rules-only pick, rank {c.get('rank')}", [], run["id"])
        bought.append(c["symbol"])
    conn.commit()
    return {"bought": bought}


def control_copy(conn, market: str, run: dict, cfg: dict) -> dict:
    mrow = A.account_row(conn, market, "manager")
    if mrow is None:
        return {"skipped": "no manager account"}
    crow = A.ensure_account(conn, market, "control", cfg)
    orders = conn.execute("SELECT id, symbol, money, entry_type, limit_pct, valid_days, plan, accepted_at FROM manager_exec_orders WHERE account_id = %s AND run_id = %s AND origin = 'manager' "
                          "AND side = 'buy' ORDER BY id", (mrow["id"], run["id"])).fetchall()
    uni = sorted(state.universe_symbols(conn, market) or [])
    made: list[str] = []
    for oid, msym, money, etype, lpct, vd, plan, at in orders:
        if conn.execute("SELECT 1 FROM manager_exec_orders WHERE account_id = %s AND copy_of = %s", (crow["id"], oid)).fetchone():
            continue
        ctl = A.account(conn, market, None, "control", cfg)
        taken = _held_or_pending(ctl) | {msym}
        pool = [s for s in uni if s not in taken]
        rng = random.Random(f"{market}:{oid}")
        rng.shuffle(pool)
        pick, ref = None, None
        for s in pool[:40]:  # the first shuffled stock with a stored price
            ref = state.last_close(conn, market, s)
            if ref:
                pick = s
                break
        if pick is None:
            _warn(conn, market, "control", f"manager order {oid}: no random stock with a price to copy it onto")
            continue
        entry = {"type": etype, "valid_days": vd, **({"below_pct": float(lpct)} if lpct is not None else {})}
        eid = engine.add_exec_order(conn, crow["id"], market, "control", pick, "buy", money=float(money), entry=entry, ref_px=ref, plan=plan, copy_of=oid, run_id=run["id"],
                                    reason=f"random control for the manager's {msym}", now=at)
        engine.add_plan(conn, crow["id"], pick, eid, plan, f"random control for {msym}", [], run["id"])
        made.append(pick)
    conn.commit()
    return {"copied": made}


def shadow_guard_exits(conn, market: str, cfg: dict) -> list[str]:
    """The p_hold guard for the shadow: a held stock the Evaluator now calls red is sold at the next open. Run before each nightly settle."""
    row = A.account_row(conn, market, "shadow")
    if row is None:
        return []
    a = A.account(conn, market, None, "shadow", cfg)
    if not a.holdings:
        return []
    ev = evaluator.latest(conn, market, list(a.holdings))
    sold = []
    waiting = {p["symbol"] for p in a.pending if p["side"] == "sell"}
    for sym in a.holdings:
        if (ev.get(sym) or {}).get("verdict") == "red" and sym not in waiting:
            engine.add_exec_order(conn, row["id"], market, "shadow", sym, "sell", money=None, full=True, reason="p_hold guard: Evaluator red", exit_reason="red_exit")
            sold.append(sym)
    conn.commit()
    return sold


# ----------------------------------------------------------------------------- curves and metrics
def _series(conn, market: str, kind: str, base_date: dt.date | None = None) -> pd.Series:
    """The time-weighted return as a level (100 = the start), one value per settled session."""
    eq = A.equity_curve(conn, market, kind)
    if not eq:
        return pd.Series(dtype=float)
    row = A.account_row(conn, market, kind)
    return pd.Series({pd.Timestamp(d): v for d, v in A.twr_levels(eq, A.flows(conn, row["id"]))}, dtype=float)  # time-weighted: a deposit or withdrawal is not performance


def index_name(conn, market: str, cfg: dict) -> str:
    want = cfg["book"]["index"][market]
    if market == "IN":
        ok = conn.execute("SELECT 1 FROM index_daily WHERE market = 'IN' AND index_name = %s LIMIT 1", (want,)).fetchone()
        return want if ok else "NIFTY 50"
    return want


def index_levels(conn, market: str, first: dt.date, last: dt.date, cfg: dict, base_day: dt.date | None = None) -> pd.Series:
    """The index rebased to 100 over `first`..`last`. Base: the close of the FILL session (`base_day`, the day of the account's first fill) when there is
    one, so "index +0.07% from 4 Dec" is 0.00% until a later close exists; the points before it are left empty (the account was all cash then). Without a
    fill the base is the last close before `first`, as before."""
    from ..research import mybook

    raw = mybook.index_series(conn, market, index_name(conn, market, cfg), first - dt.timedelta(days=12), last)
    if raw.empty:
        return raw
    if base_day is not None:
        upto = raw[raw.index <= pd.Timestamp(base_day)]
        if len(upto):
            s = raw[raw.index >= pd.Timestamp(max(first, base_day))] / float(upto.iloc[-1]) * 100
            return s
    before = raw[raw.index < pd.Timestamp(first)]
    base = float(before.iloc[-1]) if len(before) else float(raw.iloc[0])
    s = raw[raw.index >= pd.Timestamp(first)]
    return s / base * 100


_ME_CACHE: dict[tuple, pd.Series] = {}


def _book_level(conn, market: str):
    """My Book's whole-book level, kept in memory until a new session is stored or the decision log changes (it is the slowest part of the page)."""
    from ..research import mybook

    key = (market, paper.last_session(conn, market), *conn.execute("SELECT count(*), max(id), max(event_date) FROM mybook_events WHERE market = %s", (market,)).fetchone())
    if key not in _ME_CACHE:
        _ME_CACHE.clear()
        _ME_CACHE[key] = (mybook.book_curves(conn, market).get("levels") or {}).get("book")
    return _ME_CACHE[key]


def me_levels(conn, market: str, first: dt.date, last: dt.date) -> pd.Series:
    try:
        lv = _book_level(conn, market)
    except Exception:  # noqa: BLE001 - My Book may be empty or unavailable: the comparison simply has no "Me" line
        conn.rollback()
        return pd.Series(dtype=float)
    if lv is None or lv.dropna().empty:
        return pd.Series(dtype=float)
    lv = lv.dropna()
    before = lv[lv.index < pd.Timestamp(first)]
    if before.empty:
        return pd.Series(dtype=float)  # My Book has no history before the account started: a rebased line would be wrong
    return lv[(lv.index >= pd.Timestamp(first)) & (lv.index <= pd.Timestamp(last))] / float(before.iloc[-1]) * 100


def metrics(acc: A.Account, levels: pd.Series, eq_rows: list[dict] | None = None) -> dict:
    closed = A.model_trades(acc.closed)  # an owner override is scored on its own row (panel.record), never here or in the verdict
    n = len(closed)
    wins = [t for t in closed if t.pnl > 0]
    losses = [t for t in closed if t.pnl <= 0]
    gross_w, gross_l = sum(t.pnl for t in wins), -sum(t.pnl for t in losses)
    lv = levels.dropna()
    dd = R.max_drawdown(pd.concat([pd.Series([100.0], index=[lv.index[0] - pd.Timedelta(days=1)]), lv])) if len(lv) >= 1 else {"max_dd": None}  # the start (100) counts as a peak
    exp = [float(e["exposure_pct"]) for e in (eq_rows or []) if e.get("exposure_pct") is not None]
    return {"return_pct": _ret(levels), "money_return_pct": acc.return_pct, "max_drawdown_pct": round(100 * dd["max_dd"], 2) if dd["max_dd"] is not None else None, "closed_trades": n,
            "win_rate_pct": round(100 * len(wins) / n, 1) if n else None,
            "avg_win_pct": round(sum(t.pnl_pct for t in wins) / len(wins), 2) if wins else None,
            "avg_loss_pct": round(sum(t.pnl_pct for t in losses) / len(losses), 2) if losses else None,
            "profit_factor": round(gross_w / gross_l, 2) if gross_l > 1e-9 else None, "avg_hold_days": round(sum(t.hold_days for t in closed) / n, 1) if n else None,
            "exposure_pct": round(sum(exp) / len(exp), 1) if exp else None, "nav": acc.nav, "realised": acc.realised, "unrealised": acc.unrealised, "open": len(acc.holdings),
            "sessions": len(levels.dropna())}


def _ret(s: pd.Series) -> float | None:
    s = s.dropna()
    return round(float(s.iloc[-1] - 100), 2) if len(s) else None  # a level of 100 is the start, so level - 100 is the return in percent


def compare(conn, market: str, cfg: dict | None = None, full: bool = True) -> dict:
    """Everything the panel and the brief show about performance: per-account metrics, the index and Me, aligned curves, the My Book tiers and the verdict.
    `full=False` (the brief, the Telegram line) skips Me, the curves and the tiers."""
    paper.float_numeric(conn)
    cfg = cfg or mcfg.load()
    mrow = A.account_row(conn, market, "manager")
    if mrow is None or mrow["processed_to"] is None:
        return {"market": market, "started": False, "verdict": verdict_for(0, 0, cfg, {}), "curves": {"dates": []}}
    rows = {k: A.account_row(conn, market, k) for k in A.KINDS}
    accs = {k: A.account(conn, market, r["processed_to"], k, cfg) for k, r in rows.items() if r and r["processed_to"]}  # each valued at its last settled session, like its curve
    lv = {k: _series(conn, market, k) for k in accs}
    eqs = {k: A.equity_curve(conn, market, k) for k in accs}
    first, last = lv["manager"].index[0].date(), lv["manager"].index[-1].date()
    idx = index_levels(conn, market, first, last, cfg, A.first_fill_date(conn, mrow["id"]))
    me = me_levels(conn, market, first, last) if full else pd.Series(dtype=float)
    out: dict = {"market": market, "started": True, "started_on": mrow["started_on"].isoformat(), "as_of": last.isoformat(), "index_name": index_name(conn, market, cfg),
                 "accounts": {k: metrics(accs[k], lv[k], eqs[k]) for k in accs}}
    out["index"] = {"return_pct": _ret(idx), "max_drawdown_pct": round(100 * R.max_drawdown(idx)["max_dd"], 2) if len(idx) >= 2 and R.max_drawdown(idx)["max_dd"] is not None else None}
    out["me"] = {"return_pct": _ret(me)} if len(me) else None
    sessions = len(lv["manager"].dropna())
    if not full:
        out["verdict"] = verdict_for(out["accounts"]["manager"]["closed_trades"], sessions, cfg, out)
        return out
    # the same curves, aligned on one set of dates (the start is 100)
    frame = pd.DataFrame({**{k: v for k, v in lv.items()}, "index": idx, **({"me": me} if len(me) else {})}).sort_index().ffill()
    out["curves"] = {"dates": [d.date().isoformat() for d in frame.index], **{c: [None if pd.isna(x) else round(float(x), 3) for x in frame[c]] for c in frame.columns}}
    try:
        from ..research import mybook

        tcfg = mybook.load_config()
        out["tiers"] = R.tier_card(lv["manager"], me if len(me) else None, idx if len(idx) else None, tcfg, market, 0.0, is_me=False)
    except Exception:
        log.warning("manager tiers failed", exc_info=True)
        out["tiers"] = None
    out["verdict"] = verdict_for(out["accounts"]["manager"]["closed_trades"], sessions, cfg, out)
    return out


def verdict_for(closed: int, sessions: int, cfg: dict, comp: dict) -> dict:
    need_t, need_s = int(cfg["book"]["verdict_min_trades"]), int(cfg["book"]["verdict_min_sessions"])
    base = {"closed_trades": closed, "sessions": sessions, "need_trades": need_t, "need_sessions": need_s}
    if closed < need_t or sessions < need_s:
        return base | {"status": "too_early", "text": f"Not judged yet: {closed} of {need_t} closed trades, {sessions} of {need_s} sessions."}
    a = comp.get("accounts") or {}
    mine = (a.get("manager") or {}).get("return_pct")
    rivals = {"the index": (comp.get("index") or {}).get("return_pct"), "the rules-only shadow": (a.get("shadow") or {}).get("return_pct"),
              "the random control": (a.get("control") or {}).get("return_pct")}
    if mine is None:
        return base | {"status": "too_early", "text": "No return to judge yet."}
    behind = [k for k, v in rivals.items() if v is not None and mine <= v]
    if not behind:
        return base | {"status": "ahead", "text": f"Ahead of the index, the rules-only shadow and the random control ({mine:+.1f}%)."}
    return base | {"status": "behind" if len(behind) == len([v for v in rivals.values() if v is not None]) else "mixed", "text": f"Not ahead of {', '.join(behind)} ({mine:+.1f}%)."}


def nav_line(conn, market: str, day: dt.date, cfg: dict) -> str:
    """The daily Telegram line: the manager's NAV and return against the index (and the shadow and control) since the start."""
    c = "₹" if market == "IN" else "$"
    comp = compare(conn, market, cfg, full=False)
    a = (comp.get("accounts") or {}).get("manager")
    if not a:
        return "no NAV yet"
    bits = [f"manager NAV {c}{a['nav']:,.2f} ({a['return_pct']:+.2f}% since start)"]
    ix = (comp.get("index") or {}).get("return_pct")
    if ix is not None:
        bits.append(f"{comp['index_name']} {ix:+.2f}%")
    for k, lab in (("shadow", "rules-only"), ("control", "random")):
        v = ((comp.get("accounts") or {}).get(k) or {}).get("return_pct")
        if v is not None:
            bits.append(f"{lab} {v:+.2f}%")
    return " · ".join(bits)
