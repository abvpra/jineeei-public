"""Payloads for the Trades page (read-only) and live prices. Writes live in research/trades.py and trade_advice.py."""

from __future__ import annotations

import contextlib
import copy
import csv
import datetime as dt
import io
import logging
from zoneinfo import ZoneInfo

import pandas as pd

from .. import alpaca_live
from ..research import evaluator, exits, paper, resolver, thesis_exit, trade_advice, trades
from . import live, pricebook
from .services import Cache, _clean

log = logging.getLogger(__name__)

HOURS = {"IN": (dt.time(9, 15), dt.time(15, 30)), "US": (dt.time(9, 30), dt.time(16, 0))}


def _clean_all(v):
    """services._clean_all, except that a timezone-aware datetime keeps its time and offset: the page shows lock, fill and journal
    times, and a bare date ("2026-11-02") is read by the browser as 00:00 UTC, which showed every lock as 05:30 in India."""
    if isinstance(v, dict):
        return {k: _clean_all(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_clean_all(x) for x in v]
    if isinstance(v, dt.datetime) and v.tzinfo is not None:
        return v.isoformat(timespec="seconds")
    return _clean(v)


def market_hours(conn, market: str, now: dt.datetime | None = None) -> dict:
    """Is the market open now (regular session, holidays and the US DST switch from the calendar)?"""
    now = now or paper.now_utc()
    tz = ZoneInfo(paper.OPENS[market][0])
    local = now.astimezone(tz)
    day = local.date()
    sess = trades.sessions(conn, market, day, day)
    o, c = HOURS[market]
    is_open = bool(sess) and o <= local.time() < c
    return {"open": is_open, "session_today": bool(sess), "now_local": local.isoformat(timespec="seconds"),
            "opens": dt.datetime.combine(day, o, tzinfo=tz).isoformat(), "closes": dt.datetime.combine(day, c, tzinfo=tz).isoformat()}  # fmt: skip


def prices(conn, market: str, symbols: list[str], now: dt.datetime | None = None) -> dict:
    """Current price per symbol with its source and age: live (IN: NSE chart feed; US: Alpaca's real-time IEX feed, labelled "live (IEX)"),
    the delayed consolidated feed ("15+ min late") for a US stock IEX has no fresh print for, or the last close when the market is shut or the
    feeds fail. One fetch per symbol per minute (cached in live); the US IEX prints come in one batched call per refresh."""
    return pricebook.quote(conn, market, symbols, now)


def iex_prices(symbols: list[str], now: dt.datetime) -> tuple[dict, str | None]:
    """US live prices from Alpaca's IEX feed in one batched call (cached 15 s): ({symbol: price row}, why-not text or None). {} on any failure, so the
    delayed feed is used instead. A row is {price, source, age_min, label 'live (IEX)', as_of, kind, feed}."""
    try:
        cfg = alpaca_live.load_config()
        key = ("iex", tuple(symbols))
        r = live.CACHE.get(key, float(cfg.get("cache_seconds", 15)), lambda: alpaca_live.latest(symbols, now, cfg))
    except Exception as e:  # noqa: BLE001 - the fallback must always work
        log.warning("IEX prices unavailable: %s", type(e).__name__)
        return {}, f"IEX prices unavailable ({type(e).__name__})"
    rows = {
        sym: {"price": p["price"], "source": alpaca_live.SOURCE, "age_min": p["age_s"] // 60, "label": alpaca_live.LABEL, "as_of": p["as_of"], "kind": p["kind"], "feed": "iex"}
        for sym, p in r["prices"].items()
    }
    return rows, r.get("error")


def groww_prices(conn, symbols: list[str], now: dt.datetime) -> dict:
    """Groww live prices when the paid plan is switched on (config groww.live); {} otherwise or on any failure, so the
    NSE chart feed is used instead. A failure is passed on as {'_error': ...} for the page."""
    try:
        from ..groww import client as gclient
        from ..groww import live as glive

        if not gclient.live_enabled():
            return {}
        return glive.prices(conn, symbols, now)
    except Exception as e:  # noqa: BLE001 - the fallback must always work
        log.warning("groww prices unavailable: %s", type(e).__name__)
        with contextlib.suppress(Exception):
            conn.rollback()
        return {"_error": {"error": f"Groww prices unavailable ({type(e).__name__})"}}


def _risk(cards: dict, summ: dict) -> dict:
    """The sector split of everything you hold in this market at the last close. "All holdings" already includes the
    stocks you opened as trades, so a symbol in both is counted once (the holding's row); only a trade that is not in
    the holdings list is added. Also returns the open risk of the trades if every stop hits."""
    sectors: dict[str, float] = {}
    members: dict[str, list[dict]] = {}
    held = {c["symbol"] for c in cards["holdings"]}
    trade_syms = {c["symbol"] for c in cards["trades"]}
    rows = [("holding", c) for c in cards["holdings"]] + [("trade", c) for c in cards["trades"] if c["symbol"] not in held]
    for kind, c in rows:
        k = c.get("sector") or "Sector unknown"
        sectors[k] = sectors.get(k, 0.0) + c["value"]
        members.setdefault(k, []).append({"symbol": c["symbol"], "value": c["value"], "kind": kind, "name": c.get("name"),
                                          "also_trade": kind == "holding" and c["symbol"] in trade_syms})  # fmt: skip
    cash = summ.get("cash") or 0.0
    open_risk = sum(c.get("risk") or 0.0 for c in cards["trades"])
    value = summ.get("value") or 0.0
    donut = [{"label": k, "value": v, "members": sorted(members[k], key=lambda x: -x["value"])}
             for k, v in sorted(sectors.items(), key=lambda kv: -kv[1])]  # fmt: skip
    if cash > 0:
        donut.append({"label": "Cash", "value": cash, "members": []})
    return {
        "donut": donut,
        "open_risk": open_risk,
        "open_risk_pct": open_risk / value if value else None,
    }


def holdings_curve(conn, market: str, dates: list) -> list[float | None] | None:
    """The existing holdings as one basket (today's quantities, held through the whole window), rebased to 100 at the
    first date of the chart. They never use a slot and are not in the account, so they get their own line."""
    hs = trade_advice.holdings(conn, market)
    if not hs or not dates:
        return None
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    total = None
    for h in hs:
        b = trades.load_bars(conn, market, h["symbol"], idx[-1].date(), n=2000)
        if not len(b):
            continue
        px = b["close"].reindex(idx.union(b.index)).ffill().reindex(idx).bfill()
        v = px * float(h["qty"])
        total = v if total is None else total.add(v, fill_value=0.0)
    if total is None or not total.notna().any():
        return None
    base = float(total.dropna().iloc[0])
    return [float(x / base * 100) if pd.notna(x) and base else None for x in total] if base else None


def _curves(conn, market: str, acct_curve: dict, summ: dict) -> dict:
    """Account (time-weighted, rebased to 100), index and the shadows, on one date axis."""
    days = acct_curve["days"]
    if not days:
        return {"dates": [], "series": {}}
    dates = [x["date"] for x in days]
    series = {"account": [x["twr"] for x in days]}
    ix = trades.index_curve(conn, market, dates[0], dates[-1])
    if len(ix):
        s = ix.reindex(pd.DatetimeIndex([pd.Timestamp(d) for d in dates])).ffill().bfill()
        series["index"] = [float(v / s.iloc[0] * 100) for v in s]
    hc = holdings_curve(conn, market, dates)
    if hc:
        series["holdings"] = hc
    try:
        from ..research import trade_record

        series |= trade_record.shadow_curves(conn, market, dates)
    except ImportError:
        pass
    return {"dates": dates, "series": series, "index_name": trades.load_config()["index"][market]}


def buy_day_card(bd: dict | None, today: dt.date) -> dict | None:
    if bd is None:
        return None
    return {"id": bd["id"], "buy_session": bd["buy_session"], "signal_date": bd["signal_date"], "source": bd["source"],
            "free_slots": bd["free_slots"], "buys": bd["buys"], "locked": bd["locked"], "locked_at": bd["locked_at"],
            "n_top": len(bd["top"]), "choice": bd["current_choice"], "choice_after_open": bd["choice_after_open"],
            "upcoming": bd["buy_session"] >= today, "paused": (bd["run_info"] or {}).get("paused")}  # fmt: skip


def add_signals(conn, market: str, holdings: list[dict], as_of: dt.date | None) -> None:
    """Marks each existing holding that is also on a research list: in the pool (a study, rule, Algo, results, Nowcast
    or your forecast put it there) or in the models' ranking. `suggest` = "add" unless the stock is Late (it has already
    run), then "late". The nightly exit advice and the Evaluator are shown beside it, so they are not part of this."""
    if not holdings or as_of is None:
        return
    from ..research import pool, pool_eval, stage

    entries = {e["symbol"]: e for e in pool.active(conn, market, as_of)}
    rec = {r["symbol"]: r for r in pool_eval.recommended_top(conn, market, n=25, timing=False)["rows"]}
    hit = [h["symbol"] for h in holdings if h["symbol"] in entries or h["symbol"] in rec]
    tm = stage.annotate(conn, market, as_of, hit) if hit else {}
    for h in holdings:
        sym = h["symbol"]
        why = [pool.SOURCE_LABEL.get(k, k) for k in (entries.get(sym) or {}).get("sources", [])]
        r = rec.get(sym)
        if r:
            why.append(f"AI ranking #{r['rank']}" + (" (chosen)" if r.get("origin") == "chosen" else ""))
        if not why:
            continue
        t = tm.get(sym)
        stg = t["stage"] if t else None
        h["suggest"] = {"kind": "late" if stg == "late" else "add", "why": why, "stage": stg,
                        "stage_line": stage.line(t) if t else None}  # fmt: skip


# ----------------------------------------------------------------------------- the lazy sections and their cache
LAZY_SECTIONS = ("chart", "allocation", "record", "tax")
LAZY = Cache(max_items=24)  # (name, market) -> built once per data stamp; the stamp changes on any write, on the nightly run and at midnight
_GEN = {"n": 0}  # bumped by invalidate(): a write in this process drops the sections at once, whatever the stamp says


def stamp(conn, market: str) -> tuple:
    """Changes whenever something the Trades page shows changes: a fill, a cash entry, a holding, an advice or an answer to it, the audit
    log, a new close, a new day. One small query, so the cache also notices writes from other processes (the nightly run, the Groww sync)."""
    r = conn.execute(
        """SELECT (SELECT coalesce(max(id), 0) FROM trade_audit), (SELECT count(*) FROM trade_audit),
                  (SELECT coalesce(max(f.id), 0) || '/' || count(*) || '/' || count(f.deleted_at) FROM fills f),
                  (SELECT coalesce(max(c.id), 0) || '/' || count(*) || '/' || count(c.deleted_at) || '/' || coalesce(sum(c.amount), 0) FROM cash_ledger c),
                  (SELECT count(*) || '/' || coalesce(sum(t.qty_open), 0) FROM trades t WHERE t.status = 'open'),
                  (SELECT coalesce(max(id), 0) || '/' || count(*) FILTER (WHERE active) || '/' || coalesce(sum(qty) FILTER (WHERE active), 0) FROM holdings_existing),
                  (SELECT coalesce(max(id), 0) FROM exit_advice), (SELECT coalesce(max(id), 0) FROM exit_advice_actions)""").fetchone()
    return (_GEN["n"], tuple(str(x) for x in r), str(paper.last_session(conn, market)), str(trades.local_date(market, paper.now_utc())))


def invalidate(market: str | None = None) -> None:
    """Drops every cached section (called after any fill, cash entry or advice answer). Both markets' sections go: they are rebuilt on demand."""
    _GEN["n"] += 1
    LAZY.clear()


def _cached(conn, market: str, name: str, build):
    """The section built by `build()`, reused until the stamp changes. Each caller gets its own copy."""
    return copy.deepcopy(LAZY.get((f"tr-{name}-{market}", stamp(conn, market)), lambda: _clean_all(build())))


def _bundle(conn, market: str) -> dict:
    """Every position card with its decision (the expensive part of the page), cached per stamp."""

    def build():
        cards = trade_advice.position_cards(conn, market)
        try:
            add_signals(conn, market, cards["holdings"], cards["as_of"])
            resolver.attach(cards)  # the ADD signal changes some decisions
        except Exception:
            log.warning("add signals for holdings failed", exc_info=True)
        return cards

    return _cached(conn, market, "cards", build)


def _record_all(conn, market: str) -> dict | None:
    def build():
        try:
            from ..research import trade_record

            return {"record": trade_record.record(conn, market)}
        except ImportError:
            return {"record": None}

    return _cached(conn, market, "record-all", build)["record"]


def chart(conn, market: str) -> dict:
    """The account / index / holdings / shadow curves (lazy section)."""

    def build():
        summ = trades.summary(conn, market)
        return {"curve": _curves(conn, market, trades.account_curve(conn, market), summ)}

    return _cached(conn, market, "chart", build)


def allocation(conn, market: str) -> dict:
    """The sector split and the open risk (lazy section)."""
    return _cached(conn, market, "allocation", lambda: {"risk": _risk(_bundle(conn, market), trades.summary(conn, market))})


def record_section(conn, market: str) -> dict:
    """The Record card, the exit-policy card and the verdict (lazy section; the tax view is its own section)."""

    def build():
        xcfg = exits.load_config(market=market)
        rec = _record_all(conn, market)
        return {"record": {k: v for k, v in rec.items() if k != "tax"} if rec else rec, "exit_policy": exit_policy_view(conn, market, xcfg),
                "verdict": verdict_status(conn, market), "exit_version": xcfg["version"]}

    return _cached(conn, market, "record", build)


def tax(conn, market: str) -> dict:
    """The India tax view for this financial year (lazy section)."""
    return _cached(conn, market, "tax", lambda: {"tax": (_record_all(conn, market) or {}).get("tax")})


def lazy(conn, market: str, name: str) -> dict:
    if name not in LAZY_SECTIONS:
        raise trades.NotFound(f"No such section: {name}.")
    paper.float_numeric(conn)
    if trades.get_account(conn, market) is None:
        raise trades.NotFound("The account is not set up yet.")
    return {"chart": chart, "allocation": allocation, "record": record_section, "tax": tax}[name](conn, market)


def open_risk(cards: dict, summ: dict) -> dict:
    """The two numbers of the header strip (the donut is the lazy allocation section)."""
    risk = sum(c.get("risk") or 0.0 for c in cards["trades"])
    value = summ.get("value") or 0.0
    return {"open_risk": risk, "open_risk_pct": risk / value if value else None}


def page(conn, market: str, now: dt.datetime | None = None, *, full: bool = False) -> dict:
    """The fast summary of the Trades page: header, slots, advice and the cards. The chart, the sector split, the Record and the tax view are
    separate lazy sections (/chart /allocation /record /tax); `full=True` adds them, the old one-call payload."""
    paper.float_numeric(conn)
    now = now or paper.now_utc()
    cfg = trades.load_config()
    acct = trades.get_account(conn, market)
    if acct is None:
        return _clean_all(
            {
                "market": market,
                "account": None,
                "defaults": cfg["accounts"][market],
                "buy_day": cfg["buy_day"],
            }
        )
    summ = trades.summary(conn, market)
    cards = _bundle(conn, market)
    today = trades.local_date(market, now)
    bd = trades.current_buy_day(conn, market, now)
    xcfg = exits.load_config(market=market)
    audit = [{"table": t, "row": r, "field": f, "old": o, "new": n, "reason": why, "at": a.isoformat(timespec="seconds")}
             for t, r, f, o, n, why, a in conn.execute(
                 "SELECT table_name, row_id, field, old, new, reason, at FROM trade_audit ORDER BY at DESC, id DESC LIMIT 40")]  # fmt: skip
    journal = [{"trade_id": tid, "symbol": s, "note": n, "tag": g, "at": a.isoformat(timespec="seconds")}
               for tid, s, n, g, a in conn.execute(
                   "SELECT j.trade_id, t.symbol, j.note, j.tag, j.at FROM trade_journal j JOIN trades t ON t.id = j.trade_id "
                   "WHERE t.account_id = %s ORDER BY j.at DESC LIMIT 30", (acct["id"],))]  # fmt: skip
    out = {
        "market": market, "account": summ, "cards": cards["trades"], "holdings": cards["holdings"], "as_of": cards["as_of"],
        "advice": trade_advice.pending_advice(conn, market), "buy_day": buy_day_card(bd, today), "risk": open_risk(cards, summ),
        "limit_orders": trades.limit_orders(conn, market, now), "hours": market_hours(conn, market, now),
        "ledger": [e for e in trades.cash_events(conn, market) if e.get("ledger_id") or e.get("adjust")][-30:],
        "audit": audit, "journal": journal, "ignore_reasons": trade_advice.IGNORE_REASONS, "exit_version": xcfg["version"], "verdict": verdict_status(conn, market),
        "config": {"buys": cfg["buy_day"]["buys"], "top_n": cfg["buy_day"]["top_n"], "shadow_sources": shadow_choices(conn, market)},
        "lazy": list(LAZY_SECTIONS),
    }  # fmt: skip
    if full:
        out["risk"] = allocation(conn, market)["risk"] | out["risk"]
        out |= chart(conn, market) | record_section(conn, market)
        out["record"] = _record_all(conn, market)
    return _clean_all(out)


# ----------------------------------------------------------------------------- the patch after a write
STALE_POSITION = ["chart", "allocation", "record", "tax"]  # a fill or an answer to advice moves all of them
STALE_CASH = ["chart", "allocation"]  # money in or out moves the curve and the cash tile


def patch(conn, market: str, symbol: str | None, *, done: dict | None = None, ledger: bool = False, stale: list[str] | None = None) -> dict:
    """What the page needs after a write on one stock, and nothing more: that stock's cards (or `removed`), its pending advice, the header
    tiles. Only this stock's cards are built (against the whole portfolio's value, worked out without the other cards); no record, shadows,
    scorecard or curves. `stale` names the lazy sections the page should refresh in the background."""
    paper.float_numeric(conn)
    d = paper.last_session(conn, market)
    summ = trades.summary(conn, market)
    out = {"market": market, "symbol": symbol, "trades": [], "holdings": [], "removed": True, "advice": [], "as_of": d,
           "stale": list(STALE_POSITION if stale is None else stale), "done": done}  # fmt: skip
    pend = trade_advice.pending_advice(conn, market)
    if symbol:
        total = trade_advice.portfolio_value(conn, market, d)
        cards = trade_advice.position_cards(conn, market, d, symbols=[symbol], portfolio=total)
        try:
            add_signals(conn, market, cards["holdings"], cards["as_of"])
            resolver.attach(cards, portfolio=total)
        except Exception:
            log.warning("add signals for holdings failed", exc_info=True)
        out |= {"trades": cards["trades"], "holdings": cards["holdings"], "advice": [a for a in pend if a["symbol"] == symbol]}
        out["removed"] = not (cards["trades"] or cards["holdings"])
    else:
        out["removed"] = False
    out["header"] = {"account": summ, "guardrail": summ["guardrail"], "slots": summ["slots"],
                     "to_sell": len({(a["kind"], a.get("trade_id") or a.get("holding_id")) for a in pend}),  # positions with unanswered sell advice
                     "verdict": verdict_status(conn, market)}  # fmt: skip
    if ledger:
        out["ledger"] = [e for e in trades.cash_events(conn, market) if e.get("ledger_id") or e.get("adjust")][-30:]
    return _clean_all(out)


def patched(conn, market: str, symbol: str | None, result: dict, **kw) -> dict:
    """`result` (what the endpoint always returned) plus its `patch`. The write is already committed: a failure here must not look like one,
    so it leaves `patch: null` and the page reloads itself."""
    invalidate(market)
    try:
        p = patch(conn, market, symbol, **kw)
    except Exception:
        log.warning("trades patch failed for %s", symbol, exc_info=True)
        with contextlib.suppress(Exception):
            conn.rollback()
        p = None
    return {**result, "patch": p}


def exit_policy_view(conn, market: str, xcfg: dict) -> dict:
    """What the market's exits are: the live policy, the p_hold numbers, whether the p_hold shadow runs, and the policy reviews (open first)."""
    from ..research import exit_review, trade_record

    h = xcfg["p_hold"]
    revs = exit_review.listing(conn, market, limit=10)
    return {"policy": xcfg["policy"], "version": xcfg["version"], "shadow": trade_record.hold_shadow(market) is not None,
            "p_hold": {"gain": h["gain"], "months": h["months"], "use_v0_target": h.get("use_v0_target", True), "red_exit": h.get("red_exit", True),
                       "weak_quarters_exit": h.get("weak_quarters_exit", True), "results_exit": h.get("results_exit", False)},
            "review": exit_review.settings(market), "reviews": sorted(revs, key=lambda r: (r["state"] != "open", -r["id"])),
            "edit": exit_review.edit_text(market, "p_hold")}


def shadow_choices(conn, market: str) -> list[str]:
    from ..research import movers

    rows = conn.execute(
        "SELECT DISTINCT signal FROM signals_daily WHERE market = %s ORDER BY 1", (market,)
    ).fetchall()
    return ["recommended", *movers.RULES, *[r[0] for r in rows if r[0] not in movers.RULES]]


def verdict_status(conn, market: str) -> dict:
    """Closed system trades against the 30-trade / 3-month bar for a verdict."""
    cfg = trades.load_config()["verdict"]
    acct = trades.need_account(conn, market)
    n = conn.execute(
        "SELECT count(*) FROM trades WHERE account_id = %s AND origin = 'system' AND status = 'closed' AND moved_to_holding_id IS NULL",
        (acct["id"],),
    ).fetchone()[0]
    start = dt.date.fromisoformat(
        acct["settings"].get("start_date") or acct["created_at"].date().isoformat()
    )
    months = (paper.now_utc().date() - start).days / 30.4
    return {"closed_system": n, "need_trades": cfg["min_trades"], "months": round(months, 1), "need_months": cfg["min_months"],
            "ready": n >= cfg["min_trades"] and months >= cfg["min_months"]}  # fmt: skip


def buy_day(
    conn, market: str, session: dt.date | None = None, now: dt.datetime | None = None
) -> dict:
    acct = trades.need_account(conn, market)
    if session is None:
        bd = trades.current_buy_day(conn, market, now)
    else:
        row = trades.buy_day_row(conn, acct["id"], session)
        bd = trades.buy_day_view(conn, market, row["id"], now) if row else None
    return _clean_all({"market": market, "buy_day": bd, "account": trades.summary(conn, market),
                       "next_buy_session": trades.next_buy_session(conn, market, paper.last_session(conn, market) or dt.date.today())})  # fmt: skip


def position(conn, market: str, kind: str, rid: int) -> dict:
    """The position view: candles with buy/sell markers and levels, plan timeline, Evaluator card, fills, notes."""
    paper.float_numeric(conn)
    d = paper.last_session(conn, market)
    if kind == "trade":
        t = trades.trade_view(conn, market, rid)
        sym, start = t["symbol"], t["opened_on"]
        advice = trade_advice.advice_for_trade(conn, rid)
        journal = [{"at": a.isoformat(timespec="seconds"), "note": n, "tag": g} for n, g, a in conn.execute(
            "SELECT note, tag, at FROM trade_journal WHERE trade_id = %s ORDER BY at", (rid,))]  # fmt: skip
        audit_rows = [{"field": f, "old": o, "new": n, "reason": r, "at": a.isoformat(timespec="seconds"), "row": rid_} for rid_, f, o, n, r, a in conn.execute(
            "SELECT row_id, field, old, new, reason, at FROM trade_audit WHERE table_name = 'fills' AND row_id IN "
            "(SELECT id FROM fills WHERE trade_id = %s) ORDER BY at", (rid,))]  # fmt: skip
        item = t
    else:
        hs = [h for h in trade_advice.holdings(conn, market, active_only=False) if h["id"] == rid]
        if not hs:
            raise trades.NotFound("No such holding.")
        item = hs[0]
        sym, start = item["symbol"], item["added_on"]
        advice, journal, audit_rows = trade_advice.advice_for_holding(conn, rid), [], []
    bars = trades.load_bars(conn, market, sym, d, n=160, adjust=True)
    candles = [
        [x.date().isoformat(), r.open, r.high, r.low, r.close, r.volume] for x, r in bars.iterrows()
    ]
    lv = item["levels"]
    if kind == "holding":
        item["incidents"] = thesis_exit.incidents(conn, rid)
        if item["exit_mode"] == "thesis":
            lv = {}  # no price stop in this mode: nothing to draw
    marks = []
    if kind == "trade":
        for f in item["fills"]:
            if f["side"] not in ("buy", "sell"):
                continue  # an Update is not a trade: no marker on the chart
            marks.append(
                {
                    "date": trades.local_date(market, f["filled_at"]).isoformat(),
                    "side": f["side"],
                    "price": f["price"],
                    "qty": f["qty"],
                }
            )
    cards = trade_advice.position_cards(conn, market, d)
    card = next(
        (c for c in cards["trades" if kind == "trade" else "holdings"] if c["id"] == rid), None
    )
    if card and kind == "holding":  # the ADD signal (a research list) belongs to this holding's decision too
        try:
            add_signals(conn, market, [card], d)
            card["decision"] = resolver.resolve_position(card, portfolio=sum(c["value"] for c in (*cards["trades"], *cards["holdings"])))
        except Exception:
            log.warning("add signal for the holding popup failed", exc_info=True)
    nr = trade_advice.next_results_hint(conn, market, sym, d) if d else None
    return _clean_all({
        "kind": kind, "item": item, "card": card, "candles": candles, "marks": marks, "levels": lv, "advice": advice,
        "journal": journal, "audit": audit_rows, "evaluator": evaluator.card(conn, market, sym), "next_results": nr,
        "start": start,
    })  # fmt: skip


def export_csv(conn, market: str, what: str) -> str:
    paper.float_numeric(conn)
    acct = trades.need_account(conn, market)
    buf = io.StringIO()
    w = csv.writer(buf)
    if what == "trades":
        w.writerow(
            [
                "id",
                "symbol",
                "origin",
                "opened_on",
                "closed_on",
                "status",
                "entry_avg",
                "qty_bought",
                "qty_open",
                "realised_pnl",
                "sector",
                "thesis",
            ]
        )
        for r in conn.execute("SELECT id, symbol, origin, opened_on, closed_on, status, entry_avg, qty_bought, qty_open, realised_pnl, sector, thesis "
                              "FROM trades WHERE account_id = %s ORDER BY opened_on, id", (acct["id"],)):  # fmt: skip
            w.writerow(r)
    elif what == "fills":
        w.writerow(
            ["id", "symbol", "side", "filled_at", "qty", "price", "fees", "source", "deleted_at"]
        )
        for r in conn.execute("SELECT f.id, t.symbol, f.side, f.filled_at, f.qty, f.price, f.fees, f.source, f.deleted_at FROM fills f JOIN trades t ON t.id = f.trade_id "
                              "WHERE t.account_id = %s ORDER BY f.filled_at, f.id", (acct["id"],)):  # fmt: skip
            w.writerow(r)
    elif what == "holdings":
        w.writerow(["symbol", "qty", "avg_price", "buy_date", "added_on", "broker", "active"])
        for r in conn.execute(
            "SELECT symbol, qty, avg_price, buy_date, added_on, broker, active FROM holdings_existing WHERE market = %s ORDER BY symbol",
            (market,),
        ):
            w.writerow(r)
    elif what == "advice":
        w.writerow(["id", "date", "symbol", "rule", "action", "qty", "headline", "reason", "state"])
        for a in trade_advice._advice_for(conn, "a.market = %s", (market,)):
            sym = (conn.execute("SELECT symbol FROM trades WHERE id = %s", (a["trade_id"],)).fetchone() if a["trade_id"]
                   else conn.execute("SELECT symbol FROM holdings_existing WHERE id = %s", (a["holding_id"],)).fetchone())  # fmt: skip
            w.writerow(
                [
                    a["id"],
                    a["advice_date"],
                    sym[0] if sym else "",
                    a["rule"],
                    a["action"],
                    a["qty"],
                    a["headline"],
                    a["reason"],
                    a["state"],
                ]
            )
    elif what == "ledger":
        w.writerow(["date", "kind", "amount", "note"])
        for e in trades.cash_events(conn, market):
            w.writerow([e["date"], e["kind"], e["amount"], e.get("note")])
    else:
        raise trades.Invalid("Export trades, fills, holdings, advice or ledger.")
    return buf.getvalue()
