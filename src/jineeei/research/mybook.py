"""My Book: the owner's own method as five buckets (quality on sale, leaders in a panic, FD compounders, luck / penny, future themes), his decision
log, and "Me vs the system". Advice only: nothing here places an order, changes an exit rule or a lane.

The rules are in `mybook_rules.py` (pure); the history tests of buckets 1-3 are in `mybook_study.py`. This module reads the database:
  * the book = the owner's Existing holdings (`holdings_existing`), each assigned to a bucket in `mybook_positions`;
  * every buy / add / sell he records goes to `mybook_events` with his reason, the plan's warnings and the system's view at that moment, and
    gets its outcome after 20 / 60 sessions; the holding itself is changed through the same code the Trades page uses (`trade_advice`);
  * the book's time-weighted return is built from those events (positions valued at the close; a buy is money into the book, a sell money out);
  * candidates per bucket come from a stored screen run (`jineeei mybook`), the holdings' state is computed live from stored data.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math

import numpy as np
import pandas as pd

from . import data, evaluator, paper, thesis_exit, trade_advice, trades
from . import mybook_rules as R
from .mybook_rules import BUCKETS, LABEL

log = logging.getLogger(__name__)
CCY = {"IN": "₹", "US": "$"}


class Invalid(trades.Invalid):
    pass


class NotFound(trades.NotFound):
    pass


def load_config() -> dict:
    return R.load_config()


def _num(x, nd: int = 6):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _d(x) -> dt.date | None:
    if x is None:
        return None
    return x if isinstance(x, dt.date) and not isinstance(x, dt.datetime) else pd.Timestamp(x).date()


# ----------------------------------------------------------------------------- stored data
def bars(conn, market: str, symbol: str, upto: dt.date, n: int = 520) -> pd.DataFrame:
    """Adjusted daily bars (open high low close volume) up to `upto`."""
    return trades.load_bars(conn, market, symbol, upto, n=n, adjust=True)


def index_series(conn, market: str, name: str, start: dt.date, end: dt.date) -> pd.Series:
    paper.float_numeric(conn)
    if market == "IN":
        rows = conn.execute("SELECT trade_date, close FROM index_daily WHERE market = 'IN' AND index_name = %s AND trade_date BETWEEN %s AND %s ORDER BY 1", (name, start, end)).fetchall()
        return pd.Series({pd.Timestamp(d): float(c) for d, c in rows}, dtype=float)
    b = trades.load_bars(conn, "US", name, end, n=4000)
    s = b["close"] if len(b) else pd.Series(dtype=float)
    return s[s.index >= pd.Timestamp(start)]


def benchmarks(conn, market: str, start: dt.date, end: dt.date, cfg: dict) -> dict[str, pd.Series]:
    out = {}
    for name in cfg["benchmarks"][market]:
        s = index_series(conn, market, name, start, end)
        if len(s):
            out[name] = s
    return out


def latest_facts(conn, market: str, symbol: str, upto: dt.date | None = None) -> dict:
    """The owner's / collectors' numbers per key, latest on or before `upto`: key -> number, key_text -> text, key_asof -> date."""
    paper.float_numeric(conn)
    rows = conn.execute("SELECT DISTINCT ON (key) key, value_num, value_text, as_of FROM mybook_facts WHERE market = %s AND symbol = %s AND as_of <= %s ORDER BY key, as_of DESC",
                        (market, symbol, upto or dt.date.max)).fetchall()  # fmt: skip
    out: dict = {}
    for k, n, t, a in rows:
        if n is not None:
            out[k] = float(n)
        if t is not None:
            out[k + "_text"] = t
        out[k + "_asof"] = a
    return out


def fact_series(conn, market: str, symbol: str, key: str, upto: dt.date | None = None) -> list[tuple[dt.date, float]]:
    paper.float_numeric(conn)
    return [(a, float(v)) for a, v in conn.execute("SELECT as_of, value_num FROM mybook_facts WHERE market = %s AND symbol = %s AND key = %s AND value_num IS NOT NULL "
                                                  "AND as_of <= %s ORDER BY as_of", (market, symbol, key, upto or dt.date.max)).fetchall()]  # fmt: skip


def set_fact(conn, market: str, symbol: str, key: str, value=None, *, as_of: dt.date | None = None, text: str | None = None, note: str | None = None, source: str = "owner") -> dict:
    """A number the system does not collect (debt / equity, ROE, pledged shares, ASM / GSM stage, gross margin, order inflow ...)."""
    symbol, key = symbol.upper().strip(), key.strip().lower()
    if not symbol or not key:
        raise Invalid("A stock and a key are needed.")
    if value is None and not text:
        raise Invalid("Give a number or a text.")
    num = None
    if value is not None:
        try:
            num = float(value)
        except (TypeError, ValueError) as e:
            raise Invalid(f"{value!r} is not a number.") from e
    as_of = as_of or dt.date.today()
    conn.execute("INSERT INTO mybook_facts (market, symbol, key, as_of, value_num, value_text, source, note) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                 "ON CONFLICT (market, symbol, key, as_of) DO UPDATE SET value_num = EXCLUDED.value_num, value_text = EXCLUDED.value_text, source = EXCLUDED.source, note = EXCLUDED.note",
                 (market, symbol, key, as_of, num, text, source, note))  # fmt: skip
    conn.commit()
    return {"symbol": symbol, "key": key, "as_of": as_of.isoformat(), "value": num, "text": text}


def quarters(conn, market: str, symbol: str, asof: dt.date) -> pd.DataFrame:
    return R.quarters_public(thesis_exit.quarter_rows(conn, market, symbol), asof)


def fund_row(conn, market: str, symbol: str, upto: dt.date | None = None) -> dict:
    paper.float_numeric(conn)
    r = conn.execute("SELECT sector, industry, pe, sector_pe, as_of FROM fundamentals WHERE market = %s AND symbol = %s AND as_of <= %s ORDER BY as_of DESC LIMIT 1",
                     (market, symbol, upto or dt.date.max)).fetchone()  # fmt: skip
    if not r:
        return {}
    return {"sector": r[0], "industry": r[1], "pe": _num(r[2]), "sector_pe": _num(r[3]), "as_of": r[4]}


def interest_share(conn, market: str, symbol: str, upto: dt.date) -> float | None:
    """Finance cost / revenue over the last four quarters public on `upto`, from the stored results (None when it is not stored for all four)."""
    paper.float_numeric(conn)
    rows = conn.execute("SELECT interest_expended, revenue FROM quarterly_results WHERE market = %s AND symbol = %s AND available_on <= %s AND revenue IS NOT NULL "
                        "AND consolidated = (SELECT consolidated FROM quarterly_results WHERE market = %s AND symbol = %s AND available_on <= %s ORDER BY period_end DESC LIMIT 1) "
                        "ORDER BY period_end DESC LIMIT 4", (market, symbol, upto, market, symbol, upto)).fetchall()  # fmt: skip
    if len(rows) < 4 or any(r[0] is None for r in rows):
        return None
    rev = sum(float(r[1]) for r in rows)
    return sum(float(r[0]) for r in rows) / rev if rev > 0 else None


def promoter_pct(conn, market: str, symbol: str, upto: dt.date | None = None) -> tuple[float | None, float | None]:
    """(latest promoter holding %, the one before) from the shareholding patterns filed by `upto`."""
    paper.float_numeric(conn)
    rows = conn.execute("SELECT promoter_pct FROM shareholding WHERE market = %s AND symbol = %s AND promoter_pct IS NOT NULL AND COALESCE(filed_on, period_end + 45) <= %s "
                        "ORDER BY period_end DESC LIMIT 2", (market, symbol, upto or dt.date.max)).fetchall()  # fmt: skip
    vals = [float(r[0]) for r in rows]
    return (vals[0] if vals else None), (vals[1] if len(vals) > 1 else None)


def dividend_years(conn, market: str, symbol: str, upto: dt.date) -> int | None:
    """Years (of the last five) with a dividend ex-date; None when the corporate-action feed holds no dividends at all for the market (not collected)."""
    anyrow = conn.execute("SELECT 1 FROM corporate_actions WHERE market = %s AND kind ILIKE '%%dividend%%' LIMIT 1", (market,)).fetchone()
    if not anyrow:
        return None
    rows = conn.execute("SELECT DISTINCT EXTRACT(YEAR FROM ex_date)::int FROM corporate_actions WHERE market = %s AND symbol = %s AND kind ILIKE '%%dividend%%' "
                        "AND ex_date BETWEEN %s AND %s", (market, symbol, upto - dt.timedelta(days=5 * 365), upto)).fetchall()
    return len(rows)


# ----------------------------------------------------------------------------- the price panel (liquid universe)
def panel(conn, market: str, as_of: dt.date, days: int = 460, symbols: list[str] | None = None) -> dict:
    """Wide frames (dates x stocks) of adjusted close / high / low and traded value for the liquid universe, plus the benchmark and the sector map."""
    cfg = load_config()
    paper.float_numeric(conn)  # prices come back as float, not Decimal
    px = data.prices(market, as_of - dt.timedelta(days=days), as_of, universe=f"{market}_LIQ", symbols=symbols, conn=conn)
    if px.empty:
        return {"close": pd.DataFrame(), "high": pd.DataFrame(), "low": pd.DataFrame(), "turnover": pd.DataFrame(), "volume": pd.DataFrame(), "idx": pd.Series(dtype=float), "sector": {}}
    px = px.copy()
    f = (px["adj_close"] / px["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    px["ahigh"], px["alow"] = px["high"].fillna(px["close"]) * f, px["low"].fillna(px["close"]) * f
    tv = px["turnover"].where(px["turnover"].notna() & (px["turnover"] > 0), px["close"] * px["volume"])
    px["tv"] = tv
    wide = lambda col: px.pivot_table(index="trade_date", columns="symbol", values=col, aggfunc="last").sort_index()
    close = wide("adj_close")
    close.index = pd.to_datetime(close.index)
    out = {"close": close}
    for k, col in (("high", "ahigh"), ("low", "alow"), ("turnover", "tv"), ("volume", "volume")):
        w = wide(col)
        w.index = pd.to_datetime(w.index)
        out[k] = w.reindex(close.index)
    names = cfg["benchmarks"][market]
    idx = index_series(conn, market, names[0], close.index[0].date(), as_of)
    out["idx"] = idx.reindex(close.index).ffill() if len(idx) else pd.Series(np.nan, index=close.index)
    rows = conn.execute("SELECT DISTINCT ON (symbol) symbol, sector FROM fundamentals WHERE market = %s AND as_of <= %s AND sector IS NOT NULL ORDER BY symbol, as_of DESC", (market, as_of)).fetchall()
    out["sector"] = {s: sec for s, sec in rows if s in close.columns}
    return out


# ----------------------------------------------------------------------------- one stock, as screens see it
def stock_state(conn, market: str, symbol: str, as_of: dt.date, ind: dict | None = None, checks: list[dict] | None = None, cfg: dict | None = None) -> dict:
    """Everything a bucket's screen needs for one stock on `as_of`: the price indicators (from the panel's last row when given, else from the stock's own
    bars against the primary index), the quarters public that day, the owner's facts, the Evaluator's stored checks."""
    cfg = cfg or load_config()
    b = bars(conn, market, symbol, as_of)
    st: dict = {"symbol": symbol, "market": market, "as_of": as_of, "bars": b, "close": None}
    if b.empty:
        return st | {"empty": True}
    st["close"] = float(b["close"].iloc[-1])
    if ind is None:
        idx = index_series(conn, market, cfg["benchmarks"][market][0], b.index[0].date(), as_of)
        iv = R.indicators(b[["close"]].rename(columns={"close": symbol}), b[["high"]].rename(columns={"high": symbol}), b[["low"]].rename(columns={"low": symbol}),
                          (b["close"] * b["volume"]).to_frame(symbol), idx if len(idx) else pd.Series(np.nan, index=b.index), None, cfg)
        ind = {k: (float(v[symbol].iloc[-1]) if hasattr(v, "columns") and symbol in v.columns else (float(v.iloc[-1]) if len(v) else None)) for k, v in iv.items()}
        ind["mom_rank"] = None  # a rank needs the whole universe
    st["ind"] = ind
    st["q"] = quarters(conn, market, symbol, as_of)
    st["interest_share"] = interest_share(conn, market, symbol, as_of)
    st["facts"] = latest_facts(conn, market, symbol, as_of)
    st["checks"] = checks
    st["fund"] = fund_row(conn, market, symbol, as_of)
    last20 = b.tail(20)
    st["zero_volume_days"] = int((last20["volume"] <= 0).sum())
    st["turn20"] = ind.get("turn20")
    return st


def screens_for(st: dict, cfg: dict, conn=None) -> dict:
    """The five buckets' screens for one stock (criteria + verdict). Bucket 4 has filters only (tracked, no candidates)."""
    if st.get("empty"):
        return {}
    market, ind, q, facts, checks = st["market"], st["ind"], st["q"], st["facts"], st["checks"]
    unk = cfg["screen"]["unknown_ok"]
    minturn = float(cfg["liquidity"][f"min_turnover_{market}"])
    out = {}
    hi, lo = ind.get("hi52"), ind.get("lo52")
    c1 = R.quality_price(st["close"], hi, lo, ind.get("ret21"), ind.get("expected21"), ind.get("beta"), cfg) + R.quality_fundamentals(q, facts, st["turn20"], minturn, cfg) + R.evaluator_criteria(checks, cfg)
    out["quality_sale"] = {"criteria": c1, **R.verdict_of(c1, unk)}
    res = R.results_strength(q, float(cfg["panic_leader"]["results_growth_min"]))
    c2 = R.panic_criteria(ind.get("mom_rank"), ind.get("ret21"), res, checks, cfg)
    b = st["bars"]
    sig = R.panic_signal(b["close"].to_numpy(), b["high"].to_numpy(), b["low"].to_numpy(), market, len(b) - 1, int(cfg["panic_leader"]["lock_lookback"]))
    prev_high = float(b["high"].iloc[-2]) if len(b) > 1 else None
    out["panic_leader"] = {"criteria": c2, **R.verdict_of(c2, unk + ["momentum"] if ind.get("mom_rank") is None else unk), "signal": sig,
                           "panic_depth": ind.get("ret21"), "from_high": (st["close"] / hi - 1) if hi else None, "bounce_trigger": prev_high,
                           "bounce_text": (f"Signal: {sig['kind']}." if sig["signal"] else f"Waiting: needs a close above {prev_high:,.2f} (the previous high)" + (" or the first session off the lower circuit." if market == "IN" else "."))}  # fmt: skip
    div = dividend_years(conn, market, st["symbol"], st["as_of"]) if conn is not None else None
    c3 = R.compounder_criteria(q, facts, ind.get("vol_year"), div, cfg, st.get("interest_share"))
    out["compounder"] = {"criteria": c3, **R.verdict_of(c3, unk)}
    out["luck"] = {"criteria": R.luck_flags(q, facts, st["turn20"], st["zero_volume_days"], market, cfg)}
    return out


# ----------------------------------------------------------------------------- the book
def ensure_open_events(conn, market: str) -> int:
    """Every active holding gets an 'open' event (the position as it stood when My Book first saw it) so the book's return can be built. Idempotent."""
    paper.float_numeric(conn)
    n = 0
    for h in trade_advice.holdings(conn, market):
        have = conn.execute("SELECT 1 FROM mybook_events WHERE holding_id = %s LIMIT 1", (h["id"],)).fetchone()
        if have:
            continue
        d = _d(h["buy_date"]) or _d(h["added_on"])
        pos = conn.execute("SELECT bucket FROM mybook_positions WHERE holding_id = %s", (h["id"],)).fetchone()
        conn.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason) VALUES (%s,%s,%s,%s,'open',%s,%s,%s,'the position when My Book first saw it')",
                     (market, h["id"], h["symbol"], pos[0] if pos else None, d, float(h["qty"]), float(h["avg_price"])))  # fmt: skip
        n += 1
    conn.commit()
    from . import (
        mybook_reconcile,  # the log has to agree with the broker's quantities before any return is built from it
    )

    mybook_reconcile.reconcile(conn, market)
    return n


def log_net_qty(conn, market: str, h: dict) -> float:
    """What the decision log adds up to for a holding, in today's (split-adjusted) shares."""
    net = 0.0
    for e in _events(conn, h["id"]):
        f = conn.execute("SELECT COALESCE(exp(sum(ln(factor))), 1) FROM corporate_actions WHERE market = %s AND symbol = %s AND factor IS NOT NULL AND factor > 0 AND ex_date > %s",
                         (market, h["symbol"], e["event_date"])).fetchone()[0]
        q = float(e["qty"]) / float(f or 1)
        net += -q if e["kind"] == "sell" else q
    return net


def reconcile_log(conn, market: str, today: dt.date | None = None, tol: float = 0.02) -> list[dict]:
    """Superseded by `mybook_reconcile.reconcile` (broker history first, then assumed opening balances; called from `ensure_open_events`).
    Kept for callers that want only the opening-balance step. Makes the log agree with the holdings (Groww's quantities are the truth): a holding whose log adds up to another quantity (HDFCBANK: log 95, held
    30) gets an "opening balance" event for the difference, dated the day the holding's quantity last changed outside My Book (the audit row) or
    today, at that day's close. It is kind 'open' (no decision, left out of the decision log and the cost drag) and may be negative (shares that left
    unrecorded). The book's time-weighted return is built from the log, so it is recomputed from the corrected positions. Idempotent."""
    paper.float_numeric(conn)
    today = today or dt.date.today()
    out = []
    for h in trade_advice.holdings(conn, market):
        if not _events(conn, h["id"]):
            continue
        have, net = float(h["qty"]), log_net_qty(conn, market, h)
        if have <= 0 or abs(net - have) / have <= tol:
            continue
        delta = have - net
        r = conn.execute("SELECT max(at)::date FROM trade_audit WHERE table_name = 'holdings_existing' AND row_id = %s AND field = 'qty'", (h["id"],)).fetchone()
        last_ev = max(e["event_date"] for e in _events(conn, h["id"]))
        d = max(r[0] or last_ev, last_ev)
        d = min(d, today)
        b = bars(conn, market, h["symbol"], d, n=5)
        price = float(b["close"].iloc[-1]) if len(b) else float(h["avg_price"])
        if market == "IN":
            delta = float(round(delta))
        conn.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason, system_view) VALUES (%s,%s,%s,(SELECT bucket FROM mybook_positions WHERE holding_id = %s),'open',%s,%s,%s,%s,%s::jsonb)",
                     (market, h["id"], h["symbol"], h["id"], d, delta, price, f"opening balance: the log added up to {net:,.0f} but the holding is {have:,.0f} (changed outside My Book)", json.dumps({"opening_balance": True})))  # fmt: skip
        out.append({"symbol": h["symbol"], "log": net, "held": have, "delta": delta, "date": d})
    conn.commit()
    return out


def positions(conn, market: str) -> list[dict]:
    """Active Existing holdings with their bucket, plan and theme."""
    paper.float_numeric(conn)
    hs = {h["id"]: h for h in trade_advice.holdings(conn, market)}
    rows = conn.execute("SELECT p.holding_id, p.bucket, p.theme_id, p.plan, p.note, p.assigned_on, t.name FROM mybook_positions p LEFT JOIN mybook_themes t ON t.id = p.theme_id "
                        "WHERE p.market = %s", (market,)).fetchall()  # fmt: skip
    pos = {r[0]: {"bucket": r[1], "theme_id": r[2], "plan": r[3] or {}, "note": r[4], "assigned_on": r[5], "theme": r[6]} for r in rows}
    out = []
    for hid, h in hs.items():
        out.append({"holding": h, "holding_id": hid, "symbol": h["symbol"], **(pos.get(hid) or {"bucket": None, "theme_id": None, "plan": {}, "note": None, "assigned_on": None, "theme": None})})
    return sorted(out, key=lambda p: (p["bucket"] or "~", p["symbol"]))


def assign(conn, market: str, holding_id: int, bucket: str | None, *, theme_id: int | None = None, first_buy: float | None = None, note: str | None = None, today: dt.date | None = None) -> dict:
    """Put a holding in a bucket (or take it out: bucket None). Bucket 1 freezes its add-ladder now (first buy + levels, volatility-scaled); a theme holding needs a theme."""
    today = today or dt.date.today()
    h = next((x for x in trade_advice.holdings(conn, market) if x["id"] == holding_id), None)
    if h is None:
        raise NotFound("No such holding.")
    if bucket is None:
        conn.execute("DELETE FROM mybook_positions WHERE holding_id = %s", (holding_id,))
        conn.execute("UPDATE mybook_events SET bucket = NULL WHERE holding_id = %s", (holding_id,))
        conn.commit()
        return {"holding_id": holding_id, "bucket": None}
    if bucket not in BUCKETS:
        raise Invalid("Bucket is one of: " + ", ".join(BUCKETS) + ".")
    if bucket == "theme":
        if theme_id is None:
            raise Invalid("A theme holding needs a theme: create the theme first, then pick it.")
        if not conn.execute("SELECT 1 FROM mybook_themes WHERE id = %s AND market = %s", (theme_id, market)).fetchone():
            raise NotFound("No such theme.")
    else:
        theme_id = None
    cfg = load_config()
    plan: dict = {}
    if bucket == "quality_sale":
        fb = float(first_buy) if first_buy else float(h["avg_price"])
        b = bars(conn, market, h["symbol"], today, n=120)
        vm = None
        if len(b) > 30:
            vm = float(b["close"].pct_change().tail(60).std() * math.sqrt(int(cfg["screen"]["fall_days"])))
        plan = R.ladder_plan(fb, vm, cfg, _d(h["buy_date"]) or _d(h["added_on"]))
    prev = conn.execute("SELECT plan FROM mybook_positions WHERE holding_id = %s AND bucket = %s", (holding_id, bucket)).fetchone()
    if prev and prev[0] and not first_buy:
        plan = prev[0]  # the ladder is fixed in advance: re-assigning the same bucket does not move it
    conn.execute("INSERT INTO mybook_positions (holding_id, market, symbol, bucket, theme_id, plan, note, assigned_on) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                 "ON CONFLICT (holding_id) DO UPDATE SET bucket = EXCLUDED.bucket, theme_id = EXCLUDED.theme_id, plan = EXCLUDED.plan, note = COALESCE(EXCLUDED.note, mybook_positions.note)",
                 (holding_id, market, h["symbol"], bucket, theme_id, json.dumps(plan), note, today))  # fmt: skip
    conn.execute("UPDATE mybook_events SET bucket = %s WHERE holding_id = %s", (bucket, holding_id))
    if bucket == "compounder" and not h.get("review_date"):
        trade_advice.update_holding(conn, market, holding_id, {"review_date": thesis_exit.add_months(today, int(cfg["compounder"]["review_months"]))})
    conn.commit()
    ensure_open_events(conn, market)
    return {"holding_id": holding_id, "symbol": h["symbol"], "bucket": bucket, "plan": plan}


def book_value(conn, market: str, closes: dict[str, float] | None = None) -> dict:
    """Market value of every active holding at its last close: {total, by_symbol}."""
    hs = trade_advice.holdings(conn, market)
    last = paper.last_session(conn, market)
    vals: dict[str, float] = {}
    px: dict[str, float] = {}
    for h in hs:
        c = (closes or {}).get(h["symbol"])
        if c is None and last:
            b = trades.load_bars(conn, market, h["symbol"], last, n=5)
            c = float(b["close"].iloc[-1]) if len(b) else None
        if c is not None:
            px[h["symbol"]] = c
            vals[h["symbol"]] = vals.get(h["symbol"], 0.0) + float(h["qty"]) * c
    return {"total": sum(vals.values()), "by_symbol": vals, "price": px, "as_of": last}


# ----------------------------------------------------------------------------- holdings: state per bucket
def _checks_of(conn, market: str, symbol: str) -> list[dict] | None:
    c = evaluator.card(conn, market, symbol)
    return c["checks"] if c else None


def _holding_card(conn, market: str, p: dict, book: dict, cfg: dict, as_of: dt.date) -> dict:
    h, sym = p["holding"], p["symbol"]
    b = p["bucket"]
    st = stock_state(conn, market, sym, as_of, checks=_checks_of(conn, market, sym), cfg=cfg)
    qty, avg = float(h["qty"]), float(h["avg_price"])
    price = st.get("close")
    value = book["by_symbol"].get(sym)
    card = {"holding_id": p["holding_id"], "symbol": sym, "bucket": b, "theme": p.get("theme"), "qty": qty, "avg_price": avg, "price": price, "value": value,
            "share": (value / book["total"]) if value and book["total"] else None, "gain": (price / avg - 1) if price else None, "buy_date": h["buy_date"], "exit_mode": h["exit_mode"],
            "review_date": h["review_date"], "thesis": h["thesis"], "warnings": [], "info": []}  # fmt: skip
    if st.get("empty"):
        card["warnings"].append("No prices stored for this stock.")
        return card
    ind = st["ind"]
    card["from_high"] = (price / ind["hi52"] - 1) if ind.get("hi52") else None
    card["above_low"] = (price / ind["lo52"] - 1) if ind.get("lo52") else None
    sc = screens_for(st, cfg, conn)
    ev = evaluator.latest(conn, market, [sym]).get(sym)
    card["evaluator"] = ev and {"verdict": ev["verdict"], "mark": ev["mark"], "n_red": ev["n_red"], "n_amber": ev["n_amber"]}
    checks = st["checks"]
    if b == "quality_sale":
        plan = p["plan"] or {}
        events = _events(conn, p["holding_id"])
        adds = sum(1 for e in events if e["kind"] == "add")
        thesis = R.thesis_check(st["q"], checks, cfg)
        state = R.ladder_state(plan, adds, price, value, book["total"], thesis) if plan else None
        card["ladder"] = state
        card["plan"] = plan
        card["screen"] = {k: sc["quality_sale"][k] for k in ("ok", "fails", "missing")}
        card["criteria"] = sc["quality_sale"]["criteria"]
        if state:
            card["warnings"] += state["warnings"]
            if state["reached"] and (thesis.get("ok") is not False) and state["next"]:
                card["info"].append(f"Next add level {state['next']['price']:,.2f} is reached; room under the cap {state['room_value']:,.0f}." if state["room_value"] is not None else "Next add level is reached.")
    elif b == "panic_leader":
        pl = sc["panic_leader"]
        card["panic"] = {"depth": pl["panic_depth"], "from_high": pl["from_high"], "trigger": pl["bounce_trigger"], "signal": pl["signal"], "text": pl["bounce_text"]}
        card["criteria"] = pl["criteria"]
    elif b in ("compounder", "theme"):
        neg = R.negative_quarters(st["q"])
        key = "compounder" if b == "compounder" else "theme"
        need = int(cfg[key].get("break_quarters", 2))
        tb = R.thesis_break(neg, need)
        card["business"] = tb
        if tb["break"]:
            card["warnings"].append(f"Thesis break: the business was weaker in each of the last {need} quarters (revenue / profit / margin).")
        pr, prev = promoter_pct(conn, market, sym, as_of)
        card["supply"] = {"items": R.supply_info(checks, cfg), "mps": R.mps_info(pr, cfg, market), "promoter_change": None if pr is None or prev is None else pr - prev,
                          "label": "Information only: a possible add window, never a caution or a thesis break."}  # fmt: skip
        if b == "compounder":
            card["criteria"] = sc["compounder"]["criteria"]
            card["screen"] = {k: sc["compounder"][k] for k in ("ok", "fails", "missing")}
            rd = h["review_date"]
            if rd and rd <= as_of:
                card["warnings"].append(f"Yearly review is due ({rd}): would you buy it today?")
    elif b == "luck":
        fl = sc["luck"]["criteria"]
        card["criteria"] = fl
        for c in fl:
            if c["status"] == "fail":
                card["warnings"].append(f"{c['label']}: {c['text']}")
        ad = R.averaging_down(_events(conn, p["holding_id"]))
        if ad:
            card["warnings"].append(f"Averaged down {len(ad)} time(s): the luck bucket has no averaging down.")
    return card


def _events(conn, holding_id: int) -> list[dict]:
    paper.float_numeric(conn)
    cols = ["id", "market", "holding_id", "symbol", "bucket", "kind", "event_date", "qty", "price", "reason", "beyond_plan", "warnings", "system_view", "outcomes"]
    return [dict(zip(cols, r, strict=True)) for r in conn.execute(f"SELECT {', '.join(cols)} FROM mybook_events WHERE holding_id = %s ORDER BY event_date, id", (holding_id,)).fetchall()]


# ----------------------------------------------------------------------------- the decision log
def system_view(conn, market: str, symbol: str, bucket: str | None, as_of: dt.date) -> dict:
    """What the system thought when the owner decided (best effort: every part can be missing)."""
    v: dict = {"as_of": as_of.isoformat()}
    try:
        ev = evaluator.card(conn, market, symbol)
        if ev:
            v["evaluator"] = {"verdict": ev["verdict"], "mark": ev["mark"], "as_of": str(ev["as_of"]), "reds": [c["id"] for c in ev["checks"] if c["status"] == "red"],
                              "ambers": [c["id"] for c in ev["checks"] if c["status"] == "amber"]}  # fmt: skip
        m = conn.execute("SELECT rank, total FROM marks_daily WHERE market = %s AND symbol = %s ORDER BY as_of DESC LIMIT 1", (market, symbol)).fetchone()
        if m:
            v["marks"] = {"rank": m[0], "total": _num(m[1])}
        from . import pool

        ent = next((e for e in pool.active(conn, market, as_of) if e["symbol"] == symbol), None)
        v["in_pool"] = bool(ent)
        if ent:
            v["pool_sources"] = ent.get("sources")
        from . import pool_eval

        top = pool_eval.recommended_top(conn, market, 20)
        rows = top.get("rows") or []
        v["top_rank"] = next((i + 1 for i, r in enumerate(rows) if r.get("symbol") == symbol), None)
    except Exception as e:  # noqa: BLE001 - the log must never fail on a missing piece of the system's opinion
        conn.rollback()
        v["error"] = str(e)[:120]
    return v


def _plan_warnings(conn, market: str, p: dict, kind: str, qty: float, price: float, as_of: dt.date, cfg: dict) -> list[str]:
    """Why a buy / add / sell is beyond the plan of the holding's bucket (empty = within it)."""
    b = p["bucket"]
    book = book_value(conn, market)
    value = qty * price
    h = p["holding"]
    w: list[str] = []
    st = stock_state(conn, market, p["symbol"], as_of, checks=_checks_of(conn, market, p["symbol"]), cfg=cfg)
    if kind in ("buy", "add"):
        if b == "quality_sale":
            plan = p["plan"] or {}
            events = _events(conn, p["holding_id"])
            adds = sum(1 for e in events if e["kind"] == "add")
            thesis = R.thesis_check(st["q"], st["checks"], cfg)
            have = book["by_symbol"].get(p["symbol"], 0.0)
            st_l = R.ladder_state(plan, adds, price, have, book["total"], thesis) if plan else None
            if st_l:
                w += R.add_check(st_l, price, value, thesis)
        elif b == "luck":
            L = cfg["luck"]
            have = book["by_symbol"].get(p["symbol"], 0.0)
            tot = sum(v for s, v in book["by_symbol"].items() if s in {x["symbol"] for x in positions(conn, market) if x["bucket"] == "luck"})
            if book["total"] and (have + value) / (book["total"] + value) > L["cap_stock"] + 1e-9:
                w.append(f"the stock would be over {L['cap_stock']:.0%} of the book")
            if book["total"] and (tot + value) / (book["total"] + value) > L["cap_total"] + 1e-9:
                w.append(f"the luck bucket would be over {L['cap_total']:.0%} of the book")
            if L["no_averaging_down"] and price < float(h["avg_price"]) - 1e-9:
                w.append("averaging down (price under your average cost)")
        elif b == "theme":
            T = cfg["theme"]
            have = book["by_symbol"].get(p["symbol"], 0.0)
            if book["total"] and (have + value) / (book["total"] + value) > T["cap_stock"] + 1e-9:
                w.append(f"the stock would be over {T['cap_stock']:.0%} of the book")
            tv = sum(book["by_symbol"].get(x["symbol"], 0.0) for x in positions(conn, market) if x["bucket"] == "theme" and x["theme_id"] == p["theme_id"])
            if book["total"] and (tv + value) / (book["total"] + value) > T["cap_theme"] + 1e-9:
                w.append(f"the theme would be over {T['cap_theme']:.0%} of the book")
        elif b == "panic_leader":
            sc = screens_for(st, cfg, conn)
            if not sc.get("panic_leader", {}).get("signal", {}).get("signal"):
                w.append("no bounce signal yet (selling may not have stopped)")
    elif kind == "sell" and b in ("compounder", "theme"):
        neg = R.negative_quarters(st["q"])
        tb = R.thesis_break(neg, int(cfg[b].get("break_quarters", 2)))
        if not tb["break"]:
            w.append("no thesis break from the business (these buckets sell only on one)")
    return w


def log_event(conn, market: str, holding_id: int, kind: str, qty: float, price: float, *, reason: str | None = None, on: dt.date | None = None, preview: bool = False) -> dict:
    """Record a buy / add / sell of an existing holding: the holding is changed like on the Trades page (average price, quantity), the event keeps the reason,
    the plan's warnings and the system's view. A buy / add / sell beyond the plan needs a typed reason. `preview` only returns the warnings."""
    cfg = load_config()
    on = on or dt.date.today()
    if kind not in ("buy", "add", "sell"):
        raise Invalid("Buy, add or sell.")
    qty, price = float(qty), float(price)
    if qty <= 0 or price <= 0:
        raise Invalid("Quantity and price must be positive.")
    ensure_open_events(conn, market)
    p = next((x for x in positions(conn, market) if x["holding_id"] == holding_id), None)
    if p is None:
        raise NotFound("No such holding.")
    w = _plan_warnings(conn, market, p, kind, qty, price, on, cfg) if p["bucket"] else []
    if kind == "add" and kind != "buy":
        pass
    out = {"warnings": w, "beyond_plan": bool(w), "needs_reason": bool(w), "symbol": p["symbol"], "bucket": p["bucket"]}
    if preview:
        return out
    r = (reason or "").strip()
    if w and len(r) < int(cfg["log"]["reason_min_chars"]):
        raise Invalid(f"This {kind} is beyond the plan ({'; '.join(w)}). Type the reason ({cfg['log']['reason_min_chars']}+ characters) to record it.")
    side = "sell" if kind == "sell" else "buy"
    trade_advice.trade_holding(conn, market, holding_id, side, qty, price)
    view = system_view(conn, market, p["symbol"], p["bucket"], on)
    row = conn.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason, beyond_plan, warnings, system_view) "
                       "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id", (market, holding_id, p["symbol"], p["bucket"], kind, on, qty, price, r or None, bool(w),
                                                                                    json.dumps(w), json.dumps(view, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return out | {"id": row[0], "system_view": view}


def add_position(conn, market: str, symbol: str, bucket: str, qty: float, price: float, *, reason: str | None = None, theme_id: int | None = None, on: dt.date | None = None) -> dict:
    """A new stock in the book (a first buy): creates the Existing holding, assigns the bucket (bucket 1 fixes its ladder from this price) and logs the decision."""
    cfg = load_config()
    on = on or dt.date.today()
    symbol = symbol.upper().strip()
    h = trade_advice.add_holding(conn, market, symbol=symbol, qty=qty, avg_price=price, buy_date=on, added_on=on, note="added in My Book")
    a = assign(conn, market, h["id"], bucket, theme_id=theme_id, first_buy=price, today=on)
    conn.execute("DELETE FROM mybook_events WHERE holding_id = %s AND kind = 'open'", (h["id"],))
    st = stock_state(conn, market, symbol, on, checks=_checks_of(conn, market, symbol), cfg=cfg)
    sc = screens_for(st, cfg, conn) if not st.get("empty") else {}
    w = []
    if bucket in ("quality_sale", "compounder") and sc.get(bucket) and not sc[bucket]["ok"]:
        w.append("not on the " + LABEL[bucket] + " screen: " + ", ".join(sc[bucket]["fails"] or sc[bucket]["blocking"]))
    if bucket == "panic_leader" and not sc.get("panic_leader", {}).get("signal", {}).get("signal"):
        w.append("no bounce signal yet (selling may not have stopped)")
    book = book_value(conn, market)
    if bucket == "luck" and book["total"] and qty * price / book["total"] > cfg["luck"]["cap_stock"]:
        w.append(f"over the luck cap of {cfg['luck']['cap_stock']:.0%} of the book for one stock")
    r = (reason or "").strip()
    if w and len(r) < int(cfg["log"]["reason_min_chars"]):
        trade_advice.remove_holding(conn, market, h["id"], "My Book: first buy beyond the plan without a reason")
        raise Invalid(f"This first buy is beyond the plan ({'; '.join(w)}). Type the reason ({cfg['log']['reason_min_chars']}+ characters) to record it.")
    view = system_view(conn, market, symbol, bucket, on)
    conn.execute("INSERT INTO mybook_events (market, holding_id, symbol, bucket, kind, event_date, qty, price, reason, beyond_plan, warnings, system_view) VALUES (%s,%s,%s,%s,'buy',%s,%s,%s,%s,%s,%s,%s)",
                 (market, h["id"], symbol, bucket, on, float(qty), float(price), r or None, bool(w), json.dumps(w), json.dumps(view, default=str)))  # fmt: skip
    conn.commit()
    return {"holding_id": h["id"], "symbol": symbol, "bucket": bucket, "plan": a["plan"], "warnings": w}


def update_outcomes(conn, market: str, today: dt.date | None = None) -> int:
    """Fill the 20- and 60-session outcomes of logged decisions (close N sessions later against the decision price, and the index over the same days)."""
    cfg = load_config()
    paper.float_numeric(conn)
    last = paper.last_session(conn, market)
    if not last:
        return 0
    horizons = [int(x) for x in cfg["log"]["outcome_sessions"]]
    idxname = cfg["benchmarks"][market][0]
    n = 0
    rows = conn.execute("SELECT id, symbol, kind, event_date, price, outcomes FROM mybook_events WHERE market = %s AND kind IN ('buy', 'add', 'sell') ORDER BY event_date", (market,)).fetchall()
    cache: dict[str, pd.DataFrame] = {}
    ix = index_series(conn, market, idxname, (rows[0][3] if rows else last) - dt.timedelta(days=10), last)
    for eid, sym, kind, d, price, out in rows:
        out = dict(out or {})
        todo = [h for h in horizons if str(h) not in out]
        if not todo:
            continue
        if sym not in cache:
            cache[sym] = bars(conn, market, sym, last, n=1500)
        b = cache[sym]
        after = b[b.index > pd.Timestamp(d)]
        for h in todo:
            if len(after) < h:
                continue
            px = float(after["close"].iloc[h - 1])
            day = after.index[h - 1]
            base_ix = float(ix[ix.index <= pd.Timestamp(d)].iloc[-1]) if (ix.index <= pd.Timestamp(d)).any() else None
            ixr = float(ix[ix.index <= day].iloc[-1] / base_ix - 1) if base_ix and (ix.index <= day).any() else None
            ret = px / float(price) - 1
            out[str(h)] = {"ret": _num(ret), "index": _num(ixr), "excess": _num(ret - ixr) if ixr is not None else None, "date": day.date().isoformat(), "price": _num(px)}
            n += 1
        conn.execute("UPDATE mybook_events SET outcomes = %s WHERE id = %s", (json.dumps(out), eid))
    conn.commit()
    return n


def log_view(conn, market: str, limit: int = 60) -> list[dict]:
    paper.float_numeric(conn)
    cols = ["id", "holding_id", "symbol", "bucket", "kind", "event_date", "qty", "price", "reason", "beyond_plan", "warnings", "system_view", "outcomes"]
    rows = conn.execute(f"SELECT {', '.join(cols)} FROM mybook_events WHERE market = %s AND kind <> 'open' ORDER BY event_date DESC, id DESC LIMIT %s", (market, limit)).fetchall()
    return [dict(zip(cols, r, strict=True)) for r in rows]


# ----------------------------------------------------------------------------- the book's return (time-weighted) and "Me vs the system"
def book_curves(conn, market: str, as_of: dt.date | None = None) -> dict:
    """Time-weighted return levels (100 at the start) of the whole book and of each bucket, from the decision log: positions are valued at the close in
    adjusted-share equivalents (a split does not move the return), a buy is money into the book, a sell money out. Returns {sessions, levels{name: Series}}."""
    paper.float_numeric(conn)
    as_of = as_of or paper.last_session(conn, market)
    if not as_of:
        return {"levels": {}}
    ensure_open_events(conn, market)
    ev = conn.execute("SELECT e.holding_id, e.symbol, e.kind, e.event_date, e.qty, e.price, p.bucket FROM mybook_events e LEFT JOIN mybook_positions p ON p.holding_id = e.holding_id "
                      "WHERE e.market = %s ORDER BY e.event_date, e.id", (market,)).fetchall()  # fmt: skip
    if not ev:
        return {"levels": {}}
    start = min(r[3] for r in ev)
    syms = sorted({r[1] for r in ev})
    closes = trades.load_closes(conn, market, syms, start - dt.timedelta(days=10), as_of)  # one query (it was one 4000-bar query per stock: 23 s on HORCRUX)
    closes = {s: c for s, c in closes.items() if len(c)}
    if not closes:
        return {"levels": {}}
    sessions = sorted({d for c in closes.values() for d in c.index if d >= pd.Timestamp(start)})
    if len(sessions) < 2:
        return {"levels": {}}
    idx = pd.DatetimeIndex(sessions)
    shares = {s: pd.Series(0.0, index=idx) for s in closes}
    flows = {s: pd.Series(0.0, index=idx) for s in closes}
    for _, sym, kind, d, qty, price, _b in ev:
        if sym not in closes:
            continue
        pos = idx.searchsorted(pd.Timestamp(d))
        if pos >= len(idx):
            continue
        c = closes[sym]
        ref = c[c.index <= idx[pos]]
        px = float(ref.iloc[-1]) if len(ref) else float(c.iloc[0])
        sign = -1.0 if kind == "sell" else 1.0
        val = float(qty) * float(price)
        shares[sym].iloc[pos:] += sign * val / px
        flows[sym].iloc[pos] += sign * val
    values = {s: shares[s] * closes[s].reindex(idx).ffill() for s in closes}
    bucket_of = {r[1]: r[6] for r in ev}
    levels = {}
    for name, members in (("book", list(closes)), *[(b, [s for s in closes if bucket_of.get(s) == b]) for b in BUCKETS]):
        if not members:
            continue
        v = sum(values[s] for s in members)
        f = sum(flows[s] for s in members)
        lv = R.twr_levels(v, f)
        if lv.notna().sum() >= 2:
            levels[name] = lv
    return {"levels": levels, "start": start, "as_of": as_of}


def _rebase(s: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    a = s.reindex(idx.union(s.index)).ffill().reindex(idx)
    first = a.dropna()
    return a / first.iloc[0] * 100 if len(first) else a


def cost_drag(conn, market: str, start: dt.date, end: dt.date, cfg: dict) -> dict[str, float]:
    """Trading cost of the book and of each bucket as a share of the book's value: half the market's round trip on every logged buy / add / sell in the window
    (the opening positions are not trades). The system's own rows are already after costs."""
    rt = float(cfg["tiers"][f"cost_round_trip_{market}"])
    rows = conn.execute("SELECT p.bucket, sum(e.qty * e.price) FROM mybook_events e LEFT JOIN mybook_positions p ON p.holding_id = e.holding_id WHERE e.market = %s AND e.kind <> 'open' "
                        "AND e.event_date BETWEEN %s AND %s GROUP BY p.bucket", (market, start, end)).fetchall()  # fmt: skip
    total = book_value(conn, market)["total"] or 0.0
    out: dict[str, float] = {}
    if total <= 0:
        return out
    for b, v in rows:
        c = float(v or 0.0) * rt / 2 / total
        out["book"] = out.get("book", 0.0) + c
        if b:
            out[b] = out.get(b, 0.0) + c
    return out


def scoreboard(conn, market: str, curves: dict, cfg: dict) -> dict:
    """The whole book and each bucket against the indexes (NIFTY 50 / 500, SPY) and the system's own strategies (the Trades account, its plan shadow),
    over the stored windows; plus the average 2-week return against the Recommended top 10 and random liquid stocks (Observation)."""
    lv = curves.get("levels") or {}
    if "book" not in lv:
        return {"rows": [], "note": "No positions logged yet."}
    book = lv["book"].dropna()
    idx = pd.DatetimeIndex(lv["book"].index)
    start, end = book.index[0].date(), book.index[-1].date()
    bm = benchmarks(conn, market, start - dt.timedelta(days=10), end, cfg)
    system: dict[str, pd.Series] = {}
    try:
        acc = trades.account_curve(conn, market)
        if acc.get("days"):
            system["Trades account (system + yours)"] = pd.Series({pd.Timestamp(d["date"]): d["twr"] for d in acc["days"]})
        from . import trade_record

        dates = [str(d.date()) for d in idx]
        sh = trade_record.shadow_curves(conn, market, dates)
        if sh.get("plan"):
            system["Trades plan (rules applied exactly)"] = pd.Series(sh["plan"], index=idx, dtype=float)
    except Exception as e:  # noqa: BLE001 - the scoreboard stands without the system rows
        conn.rollback()
        log.info("scoreboard: no system rows (%s)", e)
    windows = [int(w) for w in cfg["benchmarks"]["windows"]]

    def row(name: str, s: pd.Series, kind: str, over: pd.Series | None = None) -> dict:
        s = s.dropna()
        r = {"name": name, "kind": kind, "since": R.total_return(s) if len(s) >= 2 else None, "start": s.index[0].date().isoformat() if len(s) else None}
        for w in windows:
            r[str(w)] = R.window_return(s, w)
        r["max_dd"] = R.max_drawdown(s)["max_dd"] if len(s) >= 2 else None
        return r

    rows = [row("My whole book", lv["book"], "book")]
    for b in BUCKETS:
        if b in lv:
            rows.append(row(LABEL[b], lv[b], "bucket") | {"bucket": b})
    for n, s in bm.items():
        rows.append(row(n, _rebase(s, idx), "index"))
    for n, s in system.items():
        rows.append(row(n, _rebase(s, idx), "system"))
    # vs the first benchmark, over the same days
    first = next(iter(bm.values()), None)
    base = _rebase(first, idx).dropna() if first is not None else None
    # tiers: beats Me; beats the index by the margin after costs and tax; drawdown no worse; wins most quarters
    tcfg = cfg["tiers"]
    ref_name = tcfg.get(f"index_{market}")
    ref = _rebase(bm[ref_name], idx).dropna() if ref_name in bm else base
    me = lv["book"].dropna()
    series = {"My whole book": lv["book"], **{LABEL[b]: lv[b] for b in BUCKETS if b in lv}, **{n: _rebase(s, idx) for n, s in system.items()}}
    drag = cost_drag(conn, market, start, end, cfg)
    for r in rows:
        if r["kind"] == "index":
            continue
        s = series.get(r["name"])
        if s is not None:
            r["tiers"] = R.tier_card(s, me, ref, cfg, market, drag.get(r.get("bucket") or ("book" if r["kind"] == "book" else None), 0.0), is_me=r["kind"] == "book")
    for r in rows:
        if base is not None and r["kind"] in ("book", "bucket"):
            s = lv[r.get("bucket") or "book"].dropna()
            ib = base.reindex(s.index).ffill()
            r["vs_index"] = (R.total_return(s) - R.total_return(ib)) if len(ib.dropna()) >= 2 and r["since"] is not None else None
    # average 2-week return
    avg = [{"name": "My whole book", "ret": R.rolling_mean(lv["book"].dropna(), 10)}]
    for n, s in bm.items():
        avg.append({"name": n, "ret": R.rolling_mean(_rebase(s, idx).dropna(), 10)})
    try:
        r = conn.execute("SELECT count(*), avg(ret10) FROM observation_cohorts WHERE market = %s AND status = 'complete' AND kind = 'cohort' AND in_top10 AND ret10 IS NOT NULL AND entry_day BETWEEN %s AND %s", (market, start, end)).fetchone()
        b = conn.execute("SELECT count(*), avg(ret10) FROM observation_cohorts WHERE market = %s AND status = 'complete' AND kind = 'baseline' AND ret10 IS NOT NULL AND entry_day BETWEEN %s AND %s", (market, start, end)).fetchone()
        if r and r[0]:
            avg.append({"name": "Recommended top 10 (after costs)", "ret": _num(r[1]), "n": r[0]})
        if b and b[0]:
            avg.append({"name": "Random liquid stocks (after costs)", "ret": _num(b[1]), "n": b[0]})
    except Exception:  # noqa: BLE001
        conn.rollback()
    return {"rows": rows, "windows": windows, "average_two_week": avg, "start": start.isoformat(), "end": end.isoformat(),
            "series": {"dates": [d.date().isoformat() for d in idx], "book": [_num(v, 3) for v in lv["book"]], **{n: [_num(v, 3) for v in _rebase(s, idx)] for n, s in bm.items()}}}  # fmt: skip


# ----------------------------------------------------------------------------- themes
def create_theme(conn, market: str, name: str, thesis: str, keywords: list[str] | None = None, review_date: dt.date | None = None) -> dict:
    name, thesis = name.strip(), thesis.strip()
    if not name or not thesis:
        raise Invalid("A theme needs a name and a written thesis.")
    cfg = load_config()
    review_date = review_date or thesis_exit.add_months(dt.date.today(), int(cfg["theme"]["review_months"]))
    kws = [k.strip().lower() for k in (keywords or []) if k and k.strip()]
    try:
        r = conn.execute("INSERT INTO mybook_themes (market, name, thesis, keywords, review_date) VALUES (%s,%s,%s,%s,%s) RETURNING id", (market, name, thesis, kws, review_date)).fetchone()
    except Exception as e:
        conn.rollback()
        raise Invalid(f"A theme called {name} already exists.") from e
    conn.commit()
    return {"id": r[0], "name": name}


def update_theme(conn, market: str, theme_id: int, changes: dict) -> dict:
    cur = conn.execute("SELECT name, thesis, keywords, review_date, active FROM mybook_themes WHERE id = %s AND market = %s", (theme_id, market)).fetchone()
    if not cur:
        raise NotFound("No such theme.")
    name, thesis, kws, rd, active = cur
    name = changes.get("name", name)
    thesis = changes.get("thesis", thesis)
    if "keywords" in changes:
        kws = [k.strip().lower() for k in changes["keywords"] if k and k.strip()]
    rd = _d(changes["review_date"]) if changes.get("review_date") else rd
    active = changes.get("active", active)
    conn.execute("UPDATE mybook_themes SET name = %s, thesis = %s, keywords = %s, review_date = %s, active = %s WHERE id = %s", (name, thesis, kws, rd, active, theme_id))
    conn.commit()
    return {"id": theme_id}


def theme_member(conn, market: str, theme_id: int, symbol: str, add: bool = True, source: str = "owner", note: str | None = None) -> dict:
    if not conn.execute("SELECT 1 FROM mybook_themes WHERE id = %s AND market = %s", (theme_id, market)).fetchone():
        raise NotFound("No such theme.")
    symbol = symbol.upper().strip()
    if add:
        if not conn.execute("SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)).fetchone():
            raise NotFound(f"No stock called {symbol}.")
        conn.execute("INSERT INTO mybook_theme_members (theme_id, symbol, added_on, source, note) VALUES (%s,%s,%s,%s,%s) ON CONFLICT (theme_id, symbol) DO UPDATE SET source = EXCLUDED.source, note = COALESCE(EXCLUDED.note, mybook_theme_members.note)",
                     (theme_id, symbol, dt.date.today(), source, note))  # fmt: skip
    else:
        conn.execute("DELETE FROM mybook_theme_members WHERE theme_id = %s AND symbol = %s", (theme_id, symbol))
    conn.commit()
    return {"theme_id": theme_id, "symbol": symbol, "member": add}


def suggest_peers(conn, market: str, theme_id: int, as_of: dt.date, cfg: dict, members: list[str], keywords: list[str]) -> list[dict]:
    """Peers for a theme: stocks in the same sector as a member (liquid first), and stocks whose news or filings mention the theme's words."""
    T = cfg["theme"]
    paper.float_numeric(conn)
    have = set(members)
    out: dict[str, dict] = {}
    if members:
        secs = {r[0] for r in conn.execute("SELECT DISTINCT ON (symbol) sector FROM fundamentals WHERE market = %s AND symbol = ANY(%s) AND sector IS NOT NULL ORDER BY symbol, as_of DESC", (market, members)).fetchall()}
        if secs:
            liq = data.universe(market, as_of, conn)
            liqset = {s: float(v) for s, v in zip(liq["symbol"], liq["avg_traded_value"], strict=True)} if len(liq) else {}
            rows = conn.execute("SELECT DISTINCT ON (symbol) symbol, sector FROM fundamentals WHERE market = %s AND sector = ANY(%s) AND as_of <= %s ORDER BY symbol, as_of DESC", (market, list(secs), as_of)).fetchall()
            for s, sec in rows:
                if s not in have and s in liqset:
                    out[s] = {"symbol": s, "reasons": [f"same sector as a member ({sec})"], "turnover": liqset[s]}
    if keywords:
        pats = [f"%{k}%" for k in keywords]
        since = as_of - dt.timedelta(days=int(T["peer_news_days"]))
        rows = conn.execute("SELECT symbol, count(*), max(headline) FROM news_items WHERE market = %s AND published_at >= %s AND (headline ILIKE ANY(%s) OR COALESCE(summary, '') ILIKE ANY(%s)) GROUP BY symbol",
                            (market, since, pats, pats)).fetchall()  # fmt: skip
        for s, n, hl in rows:
            if s in have:
                continue
            e = out.setdefault(s, {"symbol": s, "reasons": [], "turnover": None})
            e["reasons"].append(f"{n} news / filing item(s) in {T['peer_news_days']} days mention the theme: {str(hl)[:90]}")
        rows = conn.execute("SELECT symbol, count(*) FROM business_updates WHERE market = %s AND filed_at >= %s AND COALESCE(quote, '') ILIKE ANY(%s) GROUP BY symbol", (market, since, pats)).fetchall()
        for s, n in rows:
            if s not in have:
                out.setdefault(s, {"symbol": s, "reasons": [], "turnover": None})["reasons"].append(f"{n} business update(s) mention the theme")
    ranked = sorted(out.values(), key=lambda e: (-len(e["reasons"]), -(e["turnover"] or 0)))
    return ranked[: int(T["peer_max"])]


def _theme_member_view(conn, market: str, sym: str, as_of: dt.date, cfg: dict, idx_rets: dict) -> dict:
    T = cfg["theme"]
    b = bars(conn, market, sym, as_of, n=400)
    v: dict = {"symbol": sym, "warnings": [], "info": []}
    if b.empty:
        v["warnings"].append("No prices stored.")
        return v
    c = b["close"]
    v["price"] = float(c.iloc[-1])
    for lab, n in (("m1", 21), ("m3", 63), ("m6", 126), ("m12", 252)):
        v[lab] = float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else None
    q = quarters(conn, market, sym, as_of)
    y = R.yoy_table(q)
    v["quarters"] = [{"period_end": r.period_end.date().isoformat(), "rev_yoy": _num(r.rev_yoy, 4), "np_yoy": _num(r.np_yoy, 4), "margin": _num(r.margin, 4), "margin_chg": _num(r.margin_chg, 4)} for r in y.tail(6).itertuples()]
    ev = {}
    for k in T["evidence_keys"]:
        s = fact_series(conn, market, sym, k, as_of)
        if s:
            ev[k] = [{"as_of": d.isoformat(), "value": x} for d, x in s[-6:]]
    v["evidence"] = ev
    f = fund_row(conn, market, sym, as_of)
    v["valuation"] = {"pe": f.get("pe"), "sector_pe": f.get("sector_pe")}
    if f.get("pe") and f.get("sector_pe"):
        v["valuation"]["vs_peers"] = f["pe"] / f["sector_pe"] - 1
    hist = [float(r[0]) for r in conn.execute("SELECT pe FROM fundamentals WHERE market = %s AND symbol = %s AND pe IS NOT NULL AND pe > 0 AND as_of <= %s ORDER BY as_of", (market, sym, as_of)).fetchall()]
    if len(hist) >= int(T["pe_history_min"]) and f.get("pe"):
        v["valuation"]["vs_own_history"] = float(np.mean([h <= f["pe"] for h in hist]))
        v["valuation"]["history_points"] = len(hist)
    # liquidity: warnings (thin volume, circuit bands). Promoter sale overhang is supply information, shown apart.
    tv = float((b["close"] * b["volume"]).tail(20).mean())
    v["turnover20"] = tv
    thin = float(T[f"thin_turnover_{market}"])
    if tv < thin:
        v["warnings"].append(f"Thin volume: 20-session average traded value {tv:,.0f} (under {thin:,.0f}).")
    if market == "IN":
        lows = [i for i in range(max(1, len(b) - 10), len(b)) if R.locked_lower(b["close"].iloc[i], b["high"].iloc[i], b["low"].iloc[i], b["close"].iloc[i - 1], market)]
        ups = [i for i in range(max(1, len(b) - 10), len(b)) if b["close"].iloc[i] / b["close"].iloc[i - 1] - 1 >= 0.048 and b["close"].iloc[i] >= b["high"].iloc[i] * 0.9995]
        if lows:
            v["warnings"].append(f"Locked at the lower circuit {len(lows)} time(s) in the last 10 sessions: you may not be able to sell.")
        if ups:
            v["warnings"].append(f"Closed at an upper band {len(ups)} time(s) in the last 10 sessions: a buy may not fill.")
    pr, prev = promoter_pct(conn, market, sym, as_of)
    ch = _checks_of(conn, market, sym)
    v["supply"] = {"items": R.supply_info(ch, cfg), "mps": R.mps_info(pr, cfg, market), "promoter_change": None if pr is None or prev is None else pr - prev,
                   "label": "Information only: a possible add window, never a caution or a thesis break."}  # fmt: skip
    return v


def theme_cards(conn, market: str, as_of: dt.date, cfg: dict, book: dict, pos: list[dict]) -> list[dict]:
    """Each active theme: thesis, members with their evidence, the health card (playing out / mixed / not yet), the thesis-break alert (two negative quarters
    in a row, from the business only), caps, the basket against the index, valuation and liquidity context, peer suggestions."""
    T = cfg["theme"]
    paper.float_numeric(conn)
    themes = conn.execute("SELECT id, name, thesis, keywords, review_date FROM mybook_themes WHERE market = %s AND active ORDER BY name", (market,)).fetchall()
    ix = index_series(conn, market, cfg["benchmarks"][market][0], as_of - dt.timedelta(days=420), as_of)
    out = []
    for tid, name, thesis, kws, rd in themes:
        mem = [(r[0], r[1], r[2]) for r in conn.execute("SELECT symbol, source, note FROM mybook_theme_members WHERE theme_id = %s ORDER BY symbol", (tid,)).fetchall()]
        syms = [m[0] for m in mem]
        views = [_theme_member_view(conn, market, s, as_of, cfg, {}) | {"source": src, "note": note} for s, src, note in mem]
        # quarterly evidence, theme level: group the members' quarters by calendar quarter
        byq: dict[str, list[dict]] = {}
        for v in views:
            for qd in v.get("quarters", []):
                d = pd.Timestamp(qd["period_end"])
                byq.setdefault(f"{d.year}Q{(d.month - 1) // 3 + 1}", []).append(qd | {"symbol": v["symbol"]})
        qrows = []
        for key in sorted(byq)[-6:]:
            items = [i for i in byq[key] if i["rev_yoy"] is not None]
            if not items:
                continue
            down = sum(1 for i in items if i["rev_yoy"] < 0)
            ev_neg = 0
            ev_n = 0
            for v in views:
                for ser in v.get("evidence", {}).values():
                    pts = [(pd.Timestamp(p["as_of"]), p["value"]) for p in ser]
                    cur = [x for x in pts if f"{x[0].year}Q{(x[0].month - 1) // 3 + 1}" == key]
                    prev = [x for x in pts if f"{x[0].year}Q{(x[0].month - 1) // 3 + 1}" == f"{int(key[:4]) - 1}{key[4:]}"]
                    if cur and prev and prev[-1][1]:
                        ev_n += 1
                        ev_neg += int(cur[-1][1] < prev[-1][1])
            share_down = down / len(items)
            negative = share_down >= float(T["negative_share"]) or (ev_n >= 1 and ev_neg / ev_n >= float(T["negative_share"]))
            qrows.append({"quarter": key, "members": len(items), "revenue_down": down, "share_up": 1 - share_down, "evidence_falling": ev_neg, "evidence_points": ev_n, "negative": bool(negative),
                          "median_rev_yoy": _num(float(np.median([i["rev_yoy"] for i in items])), 4), "median_margin_chg": _num(float(np.median([i["margin_chg"] for i in items if i["margin_chg"] is not None])), 4) if any(i["margin_chg"] is not None for i in items) else None})  # fmt: skip
        neg = [{"negative": r["negative"], "period_end": r["quarter"]} for r in qrows]
        tb = R.thesis_break(neg, int(T["break_quarters"]))
        health, why = "not yet", "No member has reported a year-on-year quarter yet."
        if qrows:
            last = qrows[-1]
            if tb["break"]:
                health, why = "not yet", f"Thesis break: {T['break_quarters']} negative quarters in a row."
            elif last["share_up"] >= float(T["health_playing"]):
                health, why = "playing out", f"{last['share_up']:.0%} of members grew revenue year on year in {last['quarter']}."
            elif last["share_up"] <= 1 - float(T["health_playing"]):
                health, why = "not yet", f"Only {last['share_up']:.0%} of members grew revenue year on year in {last['quarter']}."
            else:
                health, why = "mixed", f"{last['share_up']:.0%} of members grew revenue year on year in {last['quarter']}."
        # basket vs index
        basket = {}
        for lab, n in (("m1", 21), ("m3", 63), ("m6", 126), ("m12", 252)):
            rs = [v[lab] for v in views if v.get(lab) is not None]
            bi = float(ix.iloc[-1] / ix.iloc[-1 - n] - 1) if len(ix) > n else None
            br = float(np.mean(rs)) if rs else None
            basket[lab] = {"basket": br, "index": bi, "excess": (br - bi) if br is not None and bi is not None else None}
        val = sum(book["by_symbol"].get(p["symbol"], 0.0) for p in pos if p["bucket"] == "theme" and p["theme_id"] == tid)
        held = {p["symbol"]: book["by_symbol"].get(p["symbol"], 0.0) for p in pos if p["bucket"] == "theme" and p["theme_id"] == tid}
        caps = {"theme_share": val / book["total"] if book["total"] else None, "theme_cap": T["cap_theme"], "stock_cap": T["cap_stock"],
                "over": bool(book["total"] and val / book["total"] > T["cap_theme"] + 1e-9), "stocks_over": [s for s, v in held.items() if book["total"] and v / book["total"] > T["cap_stock"] + 1e-9]}  # fmt: skip
        peers = suggest_peers(conn, market, tid, as_of, cfg, syms, list(kws or []))
        out.append({"id": tid, "name": name, "thesis": thesis, "keywords": list(kws or []), "review_date": rd, "review_due": bool(rd and rd <= as_of), "members": views, "quarters": qrows, "health": health,
                    "health_why": why, "thesis_break": tb["break"], "negative_in_a_row": tb["negative_in_a_row"], "basket": basket, "caps": caps, "peers": peers, "held": held})  # fmt: skip
    return out


# ----------------------------------------------------------------------------- the whole panel
def reconcile_warnings(conn, market: str, pos: list[dict]) -> list[str]:
    """A holding whose quantity differs from the log's net quantity was changed outside My Book (the Trades page): the book's return would drift."""
    out = []
    for p in pos:
        ev = _events(conn, p["holding_id"])
        if not ev:
            continue
        net = 0.0
        for e in ev:
            f = conn.execute("SELECT COALESCE(exp(sum(ln(factor))), 1) FROM corporate_actions WHERE market = %s AND symbol = %s AND factor IS NOT NULL AND factor > 0 AND ex_date > %s",
                             (market, p["symbol"], e["event_date"])).fetchone()[0]
            q = float(e["qty"]) / float(f or 1)
            net += -q if e["kind"] == "sell" else q
        have = float(p["holding"]["qty"])
        if have > 0 and abs(net - have) / have > 0.02:
            out.append(f"{p['symbol']}: the log adds up to {net:,.0f} shares but you hold {have:,.0f}. Record changes here (Buy / Add / Sell) so the book's return stays right.")
    return out


def build(conn, market: str, as_of: dt.date | None = None) -> dict:
    """The My Book page: buckets with holdings, share against target, time-weighted return and drawdown against the index, caps and ladder warnings,
    candidates from the last screen run, themes, the scoreboard, the decision log and the last history test."""
    cfg = load_config()
    paper.float_numeric(conn)
    as_of = as_of or paper.last_session(conn, market)
    if as_of is None:
        raise NotFound(f"No {market} prices stored yet.")
    ensure_open_events(conn, market)
    pos = positions(conn, market)
    book = book_value(conn, market)
    curves = book_curves(conn, market, as_of)
    lv = curves.get("levels") or {}
    bm = benchmarks(conn, market, (curves.get("start") or as_of) - dt.timedelta(days=10), as_of, cfg)
    first_ix = next(iter(bm.values()), None)
    cards = [_holding_card(conn, market, p, book, cfg, as_of) for p in pos]
    by_bucket: dict[str | None, list[dict]] = {}
    for c in cards:
        by_bucket.setdefault(c["bucket"], []).append(c)
    run = conn.execute("SELECT id, as_of, result, created_at FROM mybook_runs WHERE market = %s AND kind = 'screen' ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
    cand = (run[2] if run else {}).get("candidates", {})
    study = conn.execute("SELECT id, as_of, result, created_at FROM mybook_runs WHERE market = %s AND kind = 'study' ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
    held_syms = {c["symbol"] for c in cards}
    buckets = []
    tgt = cfg["targets"]
    for b in BUCKETS:
        hs = by_bucket.get(b, [])
        val = sum(h["value"] or 0 for h in hs)
        share = val / book["total"] if book["total"] else None
        s = lv.get(b)
        r = {"key": b, "label": LABEL[b], "target": tgt[b], "share": share, "gap": (share - tgt[b]) if share is not None else None, "value": val, "holdings": hs,
             "over_target": bool(share is not None and share > tgt[b] + tgt["tolerance"]), "warnings": [], "candidates": [c for c in cand.get(b, []) if c["symbol"] not in held_syms]}  # fmt: skip
        if s is not None and s.dropna().size >= 2:
            sd = s.dropna()
            ib = _rebase(first_ix, pd.DatetimeIndex(sd.index)).dropna() if first_ix is not None else None
            r["twr"] = R.total_return(sd)
            r["index_same_days"] = R.total_return(ib) if ib is not None and len(ib) >= 2 else None
            r["vs_index"] = (r["twr"] - r["index_same_days"]) if r["index_same_days"] is not None and r["twr"] is not None else None
            r["worst_drawdown"] = R.max_drawdown(sd)
            r["index_drawdown"] = R.max_drawdown(ib) if ib is not None and len(ib) >= 2 else None
            r["since"] = sd.index[0].date().isoformat()
        for h in hs:
            r["warnings"] += [f"{h['symbol']}: {w}" for w in h["warnings"]]
        if b == "luck":
            r["note"] = "Tracked only. History is unreliable here (delisted and suspended stocks drop out of the data), so there is no history test for this bucket."
        buckets.append(r)
    caps = R.bucket_caps([{"symbol": c["symbol"], "bucket": c["bucket"], "theme": c.get("theme"), "theme_id": None, "value": c["value"]} for c in cards if c["bucket"]], book["total"], cfg)
    themes = theme_cards(conn, market, as_of, cfg, book, pos)
    for t in themes:
        if t["thesis_break"]:
            caps.append({"bucket": "theme", "kind": "thesis_break", "theme": t["name"], "text": f"Thesis break in theme {t['name']}: {t['negative_in_a_row']} negative quarters in a row (from the business: revenue, profit, margin, evidence)."})
    sb = scoreboard(conn, market, curves, cfg)
    from . import mybook_reconcile

    rec = mybook_reconcile.status(conn, market)
    rec_warn = mybook_reconcile.warnings(rec)
    rec_line = mybook_reconcile.summary(rec)
    if rec_line and sb.get("rows") is not None:
        sb["provisional"] = rec_line  # the page shows this above "Me vs the system" until the book is reconciled
    book_row = {"value": book["total"], "positions": len(cards), "as_of": as_of, "currency": CCY[market], "provisional": bool(rec_line)}
    if "book" in lv and lv["book"].dropna().size >= 2:
        sd = lv["book"].dropna()
        book_row |= {"twr": R.total_return(sd), "worst_drawdown": R.max_drawdown(sd), "since": sd.index[0].date().isoformat()}
    return {"ok": True, "market": market, "as_of": as_of, "currency": CCY[market], "book": book_row, "buckets": buckets,
            "unassigned": [c for c in cards if c["bucket"] is None], "warnings": caps + ([{"kind": "reconcile", "text": rec_line}] if rec_line else []), "reconcile": rec | {"warnings": rec_warn, "summary": rec_line},
            "themes": themes, "scoreboard": sb, "log": log_view(conn, market), "screen_run": {"id": run[0], "as_of": run[1], "created_at": run[3].isoformat(timespec="seconds"), "notes": (run[2] or {}).get("notes")} if run else None,
            "study": ({"id": study[0], "as_of": study[1], "created_at": study[3].isoformat(timespec="seconds"), **study[2]} if study else None),
            "radar": _stored(conn, market, "radar"), "radar_study": _stored(conn, market, "radar_study"),
            "targets": tgt, "labels": LABEL, "config": {"ladder": cfg["quality_sale"]["ladder"], "luck": {k: cfg["luck"][k] for k in ("cap_total", "cap_stock")}, "theme": {k: cfg["theme"][k] for k in ("cap_theme", "cap_stock", "break_quarters")},
                                                       "reason_min_chars": cfg["log"]["reason_min_chars"]}}  # fmt: skip


def _stored(conn, market: str, kind: str) -> dict | None:
    row = conn.execute("SELECT id, as_of, result, created_at FROM mybook_runs WHERE market = %s AND kind = %s ORDER BY id DESC LIMIT 1", (market, kind)).fetchone()
    return None if not row else {"id": row[0], "as_of": str(row[1]), "created_at": row[3].isoformat(timespec="seconds"), **row[2]}


# ----------------------------------------------------------------------------- stored screens (candidates per bucket)
def run_screens(conn, market: str, as_of: dt.date | None = None, store: bool = True) -> dict:
    """Candidates for buckets 1-3 across the liquid universe: the cheap price filters first (vectorised), then results / facts, then the Evaluator for the few that
    survive. Stored as a `screen` run; the page shows it."""
    cfg = load_config()
    paper.float_numeric(conn)
    as_of = as_of or paper.last_session(conn, market)
    if as_of is None:
        raise NotFound(f"No {market} prices stored yet.")
    pn = panel(conn, market, as_of)
    notes: list[str] = []
    if pn["close"].empty:
        raise NotFound("No prices for the liquid universe.")
    ind = R.indicators(pn["close"], pn["high"], pn["low"], pn["turnover"], pn["idx"], pn["sector"], cfg)
    row = {k: v.iloc[-1] for k, v in ind.items() if isinstance(v, pd.DataFrame)}
    close = pn["close"].iloc[-1]
    minturn = float(cfg["liquidity"][f"min_turnover_{market}"])
    liquid = row["turn20"] >= minturn
    q, pl, cp = cfg["quality_sale"], cfg["panic_leader"], cfg["compounder"]
    below = close / row["hi52"] - 1
    above_low = close / row["lo52"] - 1
    pre1 = liquid & ((below <= -q["below_high"]) | (above_low <= q["near_low"]))
    pre2 = liquid & (row["mom_rank"] >= pl["momentum_pct"]) & (row["ret21"] <= pl["min_fall"])
    pre3 = liquid & (row["vol_year"] <= cp["max_vol"])
    sector_missing = not pn["sector"]
    if sector_missing:
        notes.append("No sector data: the market / sector explanation uses the index only.")
    cand: dict[str, list] = {b: [] for b in ("quality_sale", "panic_leader", "compounder")}
    me = int(cfg["screen"]["max_evaluate"])
    cache: dict[str, dict] = {}

    def state(sym: str) -> dict:
        if sym not in cache:
            ch = None
            try:
                ch = evaluator.evaluate(conn, market, [sym], as_of)[0].get("checks") or None
            except Exception as e:  # noqa: BLE001
                conn.rollback()
                log.info("evaluator failed for %s: %s", sym, e)
            ind_row = {k: (_num(v[sym], 9) if isinstance(v, pd.Series) and sym in v.index else None) for k, v in row.items()}
            ind_row = {k: v for k, v in ind_row.items() if v is not None or k in ("mom_rank",)}
            st = stock_state(conn, market, sym, as_of, ind=ind_row, checks=ch, cfg=cfg)
            cache[sym] = st
        return cache[sym]

    for key, mask, order in (("quality_sale", pre1, below.sort_values()), ("panic_leader", pre2, row["ret21"].sort_values()), ("compounder", pre3, row["vol_year"].sort_values())):
        syms = [s for s in order.index if bool(mask.get(s, False))]
        total_pre = len(syms)
        if key == "compounder":  # cheap results screen first: the Evaluator is for the few
            keep = []
            for s in syms:
                qq = quarters(conn, market, s, as_of)
                g = R.growth_consistency(qq, cfg)
                if g[0] != "fail":
                    keep.append(s)
            syms = keep
        done = 0
        for s in syms:
            if done >= me:
                break
            st = state(s)
            if st.get("empty"):
                continue
            sc = screens_for(st, cfg, conn)[key]
            done += 1
            if sc["ok"]:
                cand[key].append({"symbol": s, "price": st["close"], "verdict": "candidate", "missing": sc["missing"], "criteria": sc["criteria"],
                                  **({"panic_depth": sc["panic_depth"], "from_high": sc["from_high"], "bounce_trigger": sc["bounce_trigger"], "signal": sc["signal"], "bounce_text": sc["bounce_text"]} if key == "panic_leader" else {}),
                                  **({"from_high": _num(below.get(s), 4), "above_low": _num(above_low.get(s), 4), "ret21": _num(row["ret21"].get(s), 4)} if key == "quality_sale" else {})})  # fmt: skip
        cand[key] = cand[key][: int(cfg["screen"]["max_candidates"])]
        notes.append(f"{LABEL[key]}: {total_pre} stocks passed the price filters, {done} checked in full, {len(cand[key])} candidates.")
    # panic leaders are shown with their signal first
    cand["panic_leader"].sort(key=lambda c: (not c["signal"]["signal"], c["panic_depth"] if c.get("panic_depth") is not None else 0))
    res = {"as_of": as_of.isoformat(), "candidates": cand, "notes": notes, "universe": len(pn["close"].columns), "stocks_with_sector": len(pn["sector"])}
    if store:
        conn.execute("INSERT INTO mybook_runs (market, kind, as_of, result) VALUES (%s,'screen',%s,%s)", (market, as_of, json.dumps(res, default=str)))
        conn.commit()
    return res


def bounce_lines(market: str, prev: dict | None, res: dict) -> list[str]:
    """Telegram lines for the panic leaders whose bounce signal turned ON since the previous stored screen: on now, and (in the previous screen) either not a
    candidate or a candidate whose signal was off. Nothing is sent again while the signal stays on."""
    was = {c["symbol"]: bool((c.get("signal") or {}).get("signal")) for c in ((prev or {}).get("candidates") or {}).get("panic_leader", [])}
    out = []
    for c in (res.get("candidates") or {}).get("panic_leader", []):
        sig = c.get("signal") or {}
        if not sig.get("signal") or was.get(c["symbol"]):
            continue
        depth, frm = c.get("panic_depth"), c.get("from_high")
        bits = [f"{depth:+.0%} in a month" if depth is not None else None, f"{frm:+.0%} from the 52-week high" if frm is not None else None]
        out.append(f"🟢 My Book {market}: {c['symbol']} bounce signal on ({sig.get('kind')}); " + ", ".join(b for b in bits if b) + f"; price {c['price']:,.2f}. Advice only.")
    return out


def screen_and_alert(conn, market: str, send=None, as_of: dt.date | None = None) -> dict:
    """The screens for one market (stored), then one Telegram message for the panic leaders whose bounce signal just turned on (bounce_lines)."""
    prev = _stored(conn, market, "screen")
    res = run_screens(conn, market, as_of)
    lines = bounce_lines(market, prev, res)
    if lines and send is not None:
        try:
            send("\n".join(lines[:6]) + (f"\n+{len(lines) - 6} more" if len(lines) > 6 else ""))
        except Exception:  # a failed message never loses the screen
            log.exception("could not send the My Book bounce message")
    res["bounce_alerts"] = lines
    return res


def check_stock(conn, market: str, symbol: str, as_of: dt.date | None = None) -> dict:
    """Every bucket's screen for one stock (any stock): which buckets it fits, what fails, what the data cannot answer yet."""
    cfg = load_config()
    as_of = as_of or paper.last_session(conn, market)
    symbol = symbol.upper().strip()
    st = stock_state(conn, market, symbol, as_of, checks=_checks_of(conn, market, symbol), cfg=cfg)
    if st.get("empty"):
        raise NotFound(f"No prices stored for {symbol}.")
    sc = screens_for(st, cfg, conn)
    return {"symbol": symbol, "as_of": as_of, "price": st["close"], "buckets": {k: dict(v) for k, v in sc.items()}, "note": "The momentum rank needs the whole universe: run `jineeei mybook` for the panic-leader candidates."}
