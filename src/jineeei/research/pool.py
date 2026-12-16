"""The recommended-stocks pool.

Four sources put stocks into one pool, each entry saying who added it:
  movers      the Movers study's rules (every rule except the lead ones), each rule's top picks
  algo        the lead rules behind the weekly Next-buy list
  event_rule  the Research event-study rule: closed at a 52-week high on at least 2x volume
  prediction  stocks the owner has an open, bullish forecast on (Predictions log)
  results     "Strong results": quarterly profit up > 30% q/q and y/y, filed in the last 14 days
              (research/strong_results.py)
  nowcast     "Nowcast": monthly sales / turnover filed before results point to a strong quarter
              (research/nowcast.py). Added only on request: the study must pass first, so the
              nightly refresh leaves it out
  new_listing "New listings": the night's top few by the two new-listing rules (listing_breakout first, then listing_momentum);
              a lane of its own, judged on its own record (hub plan phase E)
  manual      stocks the owner adds himself
The pool only collects. `pool_eval` scores it with several models and keeps the few it believes in.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from . import check, data, movers, new_listings, nowcast, paper, predictions, strong_results

SOURCES = ("movers", "algo", "event_rule", "results", "nowcast", "new_listing", "prediction", "manual")
SOURCE_LABEL = {"movers": "Movers study", "algo": "Algos (weekly lead rules)", "event_rule": "Event-study rule",
                "results": "Strong results", "nowcast": "Nowcast", "new_listing": "New listings", "prediction": "My predictions",
                "manual": "Added by me"}  # fmt: skip
TOP_PER_RULE = 5
EVENT_TOP = 10
EVENT_VOLUME = 2.0
ACTIVE_DAYS = (
    14  # a pick stays in the pool this many calendar days (about two weeks) after its signal
)
BULLISH = ("touch_above", "close_above", "direction_up")


def _insert(conn, rows: list[tuple]) -> int:
    n = 0
    for r in rows:
        cur = conn.execute(
            "INSERT INTO recommended_pool (market, symbol, source, detail, added_on, rank, note) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (market, symbol, source, detail, added_on) DO NOTHING", r)  # fmt: skip
        n += cur.rowcount
    return n


def _rule_picks(
    conn, market: str, as_of: dt.date, rules: tuple[str, ...], source: str
) -> list[tuple]:
    got = paper.latest_picks(conn, market, as_of, rules=rules, top=TOP_PER_RULE)
    return [
        (market, p["symbol"], source, rule, as_of, p["ranks"][rule], None)
        for p in got["picks"]
        for rule in p["rules"]
    ]


def _event_rule(conn, market: str, as_of: dt.date) -> list[tuple]:
    px = data.prices(
        market,
        as_of - dt.timedelta(days=60),
        as_of,
        universe=f"{market}_LIQ",
        history_days=400,
        conn=conn,
    )
    if px.empty:
        return []
    f = check.features(px)
    today = f.loc[(f["trade_date"] == pd.Timestamp(as_of)) & f["in_universe"]]
    hits = today.loc[today["breakout"] & (today["vol_ratio"] >= EVENT_VOLUME)].sort_values(
        "vol_ratio", ascending=False
    )
    return [(market, r.symbol, "event_rule", "breakout_volume", as_of, i, f"52-week-high breakout on {r.vol_ratio:.1f}× volume")
            for i, r in enumerate(hits.head(EVENT_TOP).itertuples(), 1)]  # fmt: skip


def _strong_results(conn, market: str, as_of: dt.date) -> list[tuple]:
    """Filings of the last two weeks that pass the Strong-results rule (G1-G6)."""
    rows = []
    for i, r in enumerate(strong_results.current(conn, market), 1):
        sig = min(dt.date.fromisoformat(r["signal_date"]), as_of)
        rows.append((market, r["symbol"], "results", f"quarter to {r['period_end']}", sig, i,
                     strong_results.pool_note(r, market)))  # fmt: skip
    return rows


def _nowcast(conn, market: str, as_of: dt.date) -> list[tuple]:
    """Stocks whose business updates so far (2-3 months of the quarter) pass the nowcast rule and whose
    results are not out yet."""
    # dated today, not by the update: the updates come weeks before results and the pick should
    # stay (14 days) from the day it was chosen
    return [(market, r["symbol"], "nowcast", f"quarter to {r['quarter_end']} ({r['k']}/3 months)", as_of, i,
             nowcast.pool_note(r)) for i, r in enumerate(nowcast.current(conn, market), 1)]  # fmt: skip


LISTING_RULES = ("listing_breakout", "listing_momentum")


def _new_listing(conn, market: str, as_of: dt.date) -> list[tuple]:
    """The lane's picks for the day: the top stocks of listing_breakout, then of listing_momentum, without repeats."""
    top = int(new_listings.load_config()["lane"]["top"])
    rows, seen = [], set()
    for rule in LISTING_RULES:
        got = conn.execute(
            f"SELECT symbol, rule_{rule}_rank FROM features_daily WHERE market = %s AND as_of = %s "
            f"AND rule_{rule}_rank IS NOT NULL ORDER BY rule_{rule}_rank, symbol", (market, as_of)).fetchall()  # fmt: skip
        for sym, rk in got:
            if sym in seen or len(rows) >= top:
                continue
            seen.add(sym)
            rows.append((market, sym, "new_listing", rule, as_of, int(rk), movers.RULES[rule]["label"]))
    return rows


def _predictions(conn, market: str, as_of: dt.date) -> list[tuple]:
    out = []
    for p in predictions.load(conn, "open"):
        if p["market"] != market:
            continue
        live = [lg for lg in p["legs"] if lg["window_end"] >= as_of]
        bullish = any(lg["kind"] in BULLISH for lg in live) or (
            p["plan_target"] is not None and p["plan_target"] > (p["plan_entry"] or p["ref_price"] or 0))  # fmt: skip
        if live and bullish:
            out.append(
                (
                    market,
                    p["symbol"],
                    "prediction",
                    f"#{p['id']}",
                    as_of,
                    None,
                    (p["thesis"] or "")[:200] or None,
                )
            )
    return out


def refresh(conn, market: str, as_of: dt.date | None = None) -> dict:
    """Adds today's picks from every source. Safe to run again: the same signal is never added twice."""
    paper.float_numeric(conn)
    as_of = as_of or paper.last_session(conn, market)
    if as_of is None:
        return {"market": market, "added": {}, "reason": f"no {market} prices yet"}
    others = tuple(r for r, meta in movers.RULES.items()
                   if r not in paper.LEAD_RULES and r != "fingerprint" and not meta.get("avoid"))  # fmt: skip
    parts = {"algo": _rule_picks(conn, market, as_of, paper.LEAD_RULES, "algo"),
             "movers": _rule_picks(conn, market, as_of, others, "movers"),
             "event_rule": _event_rule(conn, market, as_of),
             "results": _strong_results(conn, market, as_of),
             "new_listing": _new_listing(conn, market, as_of),
             "prediction": _predictions(conn, market, as_of)}  # fmt: skip
    added = {k: _insert(conn, rows) for k, rows in parts.items()}
    conn.commit()
    return {
        "market": market,
        "as_of": as_of,
        "added": added,
        "found": {k: len(v) for k, v in parts.items()},
    }


def add_strong_results(conn, market: str, as_of: dt.date | None = None) -> dict:
    """Puts the stocks that pass the Strong-results rule now into the pool (the nightly refresh
    does the same; this is the button on the Strong results tab)."""
    paper.float_numeric(conn)
    as_of = as_of or paper.last_session(conn, market)
    if as_of is None:
        return {"market": market, "added": 0, "found": 0, "reason": f"no {market} prices yet"}
    rows = _strong_results(conn, market, as_of)
    n = _insert(conn, rows)
    conn.commit()
    return {"market": market, "as_of": as_of, "added": n, "found": len(rows),
            "symbols": [r[1] for r in rows]}  # fmt: skip


def add_nowcast(conn, market: str, as_of: dt.date | None = None) -> dict:
    """Puts the stocks with a strong results nowcast into the pool (the button on the Nowcast tab).
    India only: US companies don't publish monthly numbers this way."""
    paper.float_numeric(conn)
    as_of = as_of or paper.last_session(conn, market)
    if as_of is None:
        return {"market": market, "added": 0, "found": 0, "reason": f"no {market} prices yet"}
    rows = _nowcast(conn, market, as_of)
    n = _insert(conn, rows)
    conn.commit()
    return {"market": market, "as_of": as_of, "added": n, "found": len(rows), "symbols": [r[1] for r in rows]}


def add_manual(
    conn, market: str, symbol: str, note: str = "", as_of: dt.date | None = None
) -> dict:
    symbol = symbol.strip().upper()
    if not conn.execute(
        "SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)
    ).fetchone():
        raise predictions.Invalid(
            f"No stock called {symbol} in {'India' if market == 'IN' else 'the US'}."
        )
    as_of = as_of or paper.last_session(conn, market) or dt.date.today()
    _insert(conn, [(market, symbol, "manual", "", as_of, None, note.strip()[:200] or None)])
    conn.commit()
    return {"symbol": symbol, "added_on": as_of}


def remove(conn, market: str, symbol: str, now: dt.datetime | None = None) -> int:
    """Takes a stock out of the active pool (all its entries). It can come back with a new signal."""
    cur = conn.execute("UPDATE recommended_pool SET removed_at = %s WHERE market = %s AND symbol = %s AND removed_at IS NULL",
                       (now or dt.datetime.now(dt.UTC), market, symbol.upper()))  # fmt: skip
    conn.commit()
    return cur.rowcount


def active(conn, market: str, as_of: dt.date | None = None) -> list[dict]:
    """One row per stock in the pool now: who put it there (source, rule, rank) and since when."""
    as_of = as_of or dt.date.today()
    rows = conn.execute(
        "SELECT symbol, source, detail, added_on, rank, note FROM recommended_pool WHERE market = %s AND removed_at IS NULL "
        "AND added_on >= %s ORDER BY added_on DESC, source, detail", (market, as_of - dt.timedelta(days=ACTIVE_DAYS))).fetchall()  # fmt: skip
    by: dict[str, dict] = {}
    for sym, source, detail, added, rank, note in rows:
        e = by.setdefault(
            sym, {"symbol": sym, "entries": [], "first_added": added, "last_added": added}
        )
        e["entries"].append(
            {"source": source, "detail": detail, "added_on": added, "rank": rank, "note": note}
        )
        e["first_added"] = min(e["first_added"], added)
        e["last_added"] = max(e["last_added"], added)
    for e in by.values():
        e["sources"] = sorted({x["source"] for x in e["entries"]}, key=SOURCES.index)
    return sorted(by.values(), key=lambda e: (-len(e["sources"]), e["symbol"]))
