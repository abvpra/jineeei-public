"""News catalysts, step 3: the "Tomorrow's catalysts" card (Markets page, Telegram 08:40 IST). Advice / research only.

Every catalyst published since the open of the last completed session (so: after the close, over a holiday, before the open, and what came
during that session, marked "already moved"), one row per stock, ranked by materiality x liquidity, each with:
  - the stock's own past reactions to the same kind of news (median gap, day-1 open->close, 5-session drift; shown when it has 3+ past events)
  - its stage (Late / Falling / ...) and its latest Evaluator mark
  - "already moved" when the news came during market hours, with how far the stock had gone by that close

The card is also the day's WATCHLIST for the intraday paper test (news_watch.py), and its best picks are saved every night as a paper list of
the lane IN:news:catalyst (experimental), with a random control, so the lane builds a live record. It never places an order.
"""

from __future__ import annotations

import datetime as dt
import logging
from zoneinfo import ZoneInfo

from ..calendars import expected_sessions
from . import news_study as ns
from .news_extract import TZ, load_config, session_times
from .news_materiality import RANK

log = logging.getLogger(__name__)
LANE = "news:catalyst"
TYPE_LABEL = {"order_win": "order win", "sales_update": "sales update", "approval": "approval", "acquisition": "acquisition",
              "buyback": "buyback", "fund_raise": "fund raise", "guidance": "guidance"}  # fmt: skip
TIMING_LABEL = {"pre_open": "before the open", "market_hours": "during the session", "after_close": "after the close", "holiday": "on a holiday"}


def recipe_of(market: str) -> str:
    return f"news_catalyst_{market.lower()}"


def load_catalyst_config() -> dict:
    return load_config()["card"]


# ------------------------------------------------------------------ the window
def sessions_near(conn, market: str, now: dt.datetime, back: int = 12, ahead: int = 14) -> list[dt.date]:
    d = now.astimezone(ZoneInfo(TZ[market])).date()
    return expected_sessions(conn, market, d - dt.timedelta(days=back), d + dt.timedelta(days=ahead))


def window(conn, market: str, now: dt.datetime) -> dict:
    """since = the open of the last completed session (news from then on is news the market has not fully traded); target = the next session
    whose open is still ahead of `now` (the session the card is for)."""
    ss = sessions_near(conn, market, now)
    done = [d for d in ss if session_times(market, d)[1] <= now]
    ahead = [d for d in ss if session_times(market, d)[0] > now]
    if not done or not ahead:
        return {"since": None, "last_session": None, "target": ahead[0] if ahead else None}
    return {"since": session_times(market, done[-1])[0], "last_session": done[-1], "target": ahead[0]}


# ------------------------------------------------------------------ liquidity and prices
def liquidity_percentiles(conn, market: str, symbols: list[str], window_n: int = 20) -> dict[str, float]:
    """Percentile (0..1, 1 = most traded) of each symbol's average traded value over its last `window_n` sessions, among the market's stocks."""
    rows = conn.execute(
        """WITH last AS (SELECT o.instrument_id, i.symbol, o.trade_date, COALESCE(o.turnover, o.close * o.volume) AS tv,
                                row_number() OVER (PARTITION BY o.instrument_id ORDER BY o.trade_date DESC) AS rn
                         FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
                         WHERE i.market = %s AND i.asset_type = 'Stock' AND o.trade_date >= (SELECT max(trade_date) FROM ohlcv_daily) - 45),
                adv AS (SELECT symbol, avg(tv) AS a FROM last WHERE rn <= %s GROUP BY symbol HAVING avg(tv) IS NOT NULL)
           SELECT symbol, percent_rank() OVER (ORDER BY a) FROM adv""", (market, window_n)).fetchall()  # fmt: skip
    pct = {s: float(p) for s, p in rows}
    return {s: pct[s] for s in symbols if s in pct}


def moved_so_far(conn, market: str, rows: list[dict]) -> dict[str, float | None]:
    """For news during a session: how far the stock went from the close before the news to that session's close (None when the session has not
    closed or has no price)."""
    out: dict[str, float | None] = {}
    for r in rows:
        if r["timing"] != "market_hours" or not r.get("ref_session"):
            continue
        a = conn.execute("""SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
                            WHERE i.market = %s AND i.symbol = %s AND o.trade_date = %s""", (market, r["symbol"], r["ref_session"])).fetchone()
        b = conn.execute("""SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
                            WHERE i.market = %s AND i.symbol = %s AND o.trade_date = (SELECT min(o2.trade_date) FROM ohlcv_daily o2
                              JOIN instruments i2 ON i2.id = o2.instrument_id WHERE i2.market = %s AND i2.symbol = %s AND o2.trade_date > %s)""",
                         (market, r["symbol"], market, r["symbol"], r["ref_session"])).fetchone()  # fmt: skip
        out[r["symbol"]] = float(b[0]) / float(a[0]) - 1 if a and b and a[0] else None
    return out


# ------------------------------------------------------------------ the candidates
def fetch_items(conn, market: str, since: dt.datetime, now: dt.datetime, model: str) -> list[dict]:
    rows = conn.execute(
        """SELECT news_id, symbol, published_at, release_timing, first_session, ref_session, type, direction, amount, amount_unit, amount_text,
                  counterparty, counterparty_name, period_text, period_months, yoy_pct, repeat_client, first_of_kind, bucket, mat_rev_pct, mat_mcap_pct,
                  mat_growth_pp, size_note, text_source, headline, url
           FROM news_catalyst_items WHERE market = %s AND model = %s AND published_at >= %s AND published_at <= %s
           ORDER BY published_at DESC""", (market, model, since, now)).fetchall()  # fmt: skip
    keys = ["news_id", "symbol", "published_at", "timing", "first_session", "ref_session", "type", "direction", "amount", "amount_unit",
            "amount_text", "counterparty", "counterparty_name", "period_text", "period_months", "yoy_pct", "repeat_client", "first_of_kind",
            "bucket", "mat_rev_pct", "mat_mcap_pct", "mat_growth_pp", "size_note", "text_source", "headline", "url"]  # fmt: skip
    return [dict(zip(keys, r, strict=True)) for r in rows]


BUCKET_ORDER = {"transformational": 4, "large": 3, "meaningful": 2, "small": 1, "unsized": 0}


def score_of(bucket: str | None, liq: float | None) -> float:
    """The materiality bucket first, then liquidity: 40 / 30 / 20 / 10 for transformational / large / meaningful / small (0 for unsized, which
    therefore ranks last) plus the liquidity percentile (0..1) as the tie-break inside a bucket."""
    return BUCKET_ORDER.get(bucket or "unsized", 0) * 10.0 + (liq if liq is not None else 0.0)


def past_reactions(conn, market: str, rows: list[dict], cfg: dict) -> dict[str, dict]:
    """{symbol: gross reactions to its own past events of the same type, published before this one}."""
    from . import data

    out: dict[str, dict] = {}
    if not rows:
        return out
    syms = sorted({r["symbol"] for r in rows})
    model = load_config()["extract"]["model"]
    past = conn.execute(
        """SELECT symbol, type, published_at, first_session, ref_session FROM news_catalyst_items WHERE market = %s AND model = %s AND symbol = ANY(%s)
           AND first_session IS NOT NULL AND ref_session IS NOT NULL""", (market, model, syms)).fetchall()  # fmt: skip
    if not past:
        return {r["symbol"]: {"n": 0} for r in rows}
    start = min(p[3] for p in past) - dt.timedelta(days=10)
    px = data.prices(market, start, dt.date.today(), symbols=syms, conn=conn)
    if px.empty:
        return {r["symbol"]: {"n": 0} for r in rows}
    panel = ns.NewsPanel(px)
    for r in rows:
        cols = panel.sym_cols.get(r["symbol"])
        if not cols:
            out[r["symbol"]] = {"n": 0}
            continue
        t1s, trs = [], []
        for sym, typ, pub, fs, rs_ in past:
            if sym != r["symbol"] or typ != r["type"] or pub >= r["published_at"]:
                continue
            a, b = panel.day_pos.get(fs), panel.day_pos.get(rs_)
            if a is not None and b is not None and b < a:
                t1s.append(a)
                trs.append(b)
        out[r["symbol"]] = ns.gross_reactions(panel, cols[0], t1s, trs)
    return out


def pick_best(items: list[dict]) -> list[dict]:
    """One row per stock, the one with the highest score (the bucket, then liquidity), with how many items the stock had; best score first."""
    best: dict[str, dict] = {}
    for it in items:
        cur = best.get(it["symbol"])
        if cur is None or (it["score"], it["published_at"]) > (cur["score"], cur["published_at"]):
            best[it["symbol"]] = it | {"n_items": 1}
    for sym, it in best.items():
        it["n_items"] = sum(1 for x in items if x["symbol"] == sym)
    return sorted(best.values(), key=lambda r: (-r["score"], r["symbol"]))


def evaluator_marks(conn, market: str, symbols: list[str], as_of: dt.date | None) -> dict[str, dict]:
    """{symbol: {verdict, mark, computed, text}}: the Evaluator's mark of the CURRENT version. A stored evaluation of an older version (they
    can carry a 0 from before the "not computed" rule), or none, is made again here without storing it; a stock whose checks mostly have no
    data comes back with `computed` false and no mark, never 0."""
    from . import evaluator

    if not symbols:
        return {}
    cur = evaluator.load_config()["version"]
    stored = evaluator.latest(conn, market, symbols)
    out: dict[str, dict] = {}
    redo = []
    for s in symbols:
        m = stored.get(s)
        if m and m.get("version") == cur and m.get("mark") and m.get("verdict"):  # a stored 0 is made again: it may be a "not computed" from before the rule
            out[s] = {"verdict": m["verdict"], "mark": m["mark"], "computed": True, "text": None}
        else:
            redo.append(s)
    if redo:
        try:
            for r in evaluator.evaluate(conn, market, redo, as_of):
                ok = r.get("mark") is not None and r.get("verdict")
                out[r["symbol"]] = {"verdict": r["verdict"] if ok else None, "mark": r["mark"] if ok else None, "computed": bool(ok),
                                    "text": None if ok else (r.get("text") or "Not computed")}  # fmt: skip
        except Exception:
            log.exception("news card: evaluator failed")
    for s in redo:
        out.setdefault(s, {"verdict": None, "mark": None, "computed": False, "text": "Not computed"})
    return out


def build(conn, market: str, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """The card: {target, since, rows, moved, note}. `rows` = tomorrow's list: one row per stock, the materiality bucket first, then liquidity,
    unsized last. `moved` = news that came DURING the last session ("already moved"), a separate small list below it."""
    from . import paper, stage

    now = now or paper.now_utc()
    card = load_catalyst_config()
    model = load_config()["extract"]["model"]
    w = window(conn, market, now)
    out = {"market": market, "generated_at": now.isoformat(timespec="seconds"), "target": w["target"].isoformat() if w["target"] else None,
           "last_session": w["last_session"].isoformat() if w["last_session"] else None, "since": w["since"].isoformat() if w["since"] else None,
           "rows": [], "moved": [], "note": None}  # fmt: skip
    if w["since"] is None:
        out["note"] = "No session calendar around now."
        return out
    items = fetch_items(conn, market, w["since"], now, model)
    if not items:
        out["note"] = "No catalyst news since the last session's open (or the reader has not read any yet)."
        return out
    liq = liquidity_percentiles(conn, market, sorted({i["symbol"] for i in items}), int(card["liquidity_window"]))
    for it in items:
        it["liq"] = liq.get(it["symbol"])
        it["score"] = score_of(it["bucket"], it["liq"])
    floor = RANK.get(card["min_bucket"], 0)

    def keep(r: dict) -> bool:
        return r["bucket"] == "unsized" or RANK.get(r["bucket"], -1) >= floor

    rows = [r for r in pick_best([i for i in items if i["timing"] != "market_hours"]) if keep(r)][: int(card["top"])]
    moved = [r for r in pick_best([i for i in items if i["timing"] == "market_hours"]) if keep(r)][: int(card.get("moved_top", 5))]
    syms = sorted({r["symbol"] for r in rows + moved})
    moved_pct = moved_so_far(conn, market, moved)
    try:
        stages = stage.annotate(conn, market, w["last_session"], syms)
    except Exception:
        log.exception("news card: stage failed")
        stages = {}
    marks = evaluator_marks(conn, market, syms, w["last_session"])
    try:
        reacts = past_reactions(conn, market, rows + moved, card)
    except Exception:
        log.exception("news card: past reactions failed")
        reacts = {}
    for r in rows + moved:
        s = stages.get(r["symbol"])
        pr = reacts.get(r["symbol"]) or {"n": 0}
        r["already_moved"] = r["timing"] == "market_hours"
        r["moved_pct"] = moved_pct.get(r["symbol"])
        r["stage"] = s["label"] if s else None
        r["stage_why"] = "; ".join(s["why"]) if s else None
        r["evaluator"] = marks.get(r["symbol"]) or {"verdict": None, "mark": None, "computed": False, "text": "Not computed"}
        r["past"] = pr if pr.get("n", 0) >= int(card["past_min"]) else {"n": pr.get("n", 0)}
        for k in ("published_at", "first_session", "ref_session"):
            r[k] = r[k].isoformat() if r.get(k) else None
    out["rows"] = rows
    out["moved"] = moved
    return out


# ------------------------------------------------------------------ text
def amount_text(r: dict) -> str:
    if r.get("amount") is None:
        return ""
    unit = "₹" if r.get("amount_unit") == "INR_cr" else "$"
    suffix = " cr" if unit == "₹" else "M"
    return f"{unit}{r['amount']:,.0f}{suffix}"


def size_text(r: dict) -> str:
    bits = []
    if r.get("mat_rev_pct") is not None:
        bits.append(f"{r['mat_rev_pct'] * 100:.0f}% of a year's revenue")
    if r.get("mat_mcap_pct") is not None:
        bits.append(f"{r['mat_mcap_pct'] * 100:.1f}% of market cap")
    if r.get("mat_growth_pp") is not None:
        bits.append(f"growth {r['mat_growth_pp']:+.0f} pp vs its last updates")
    return ", ".join(bits)


def _pc(v, d: int = 1) -> str:
    return "—" if v is None else f"{v * 100:+.{d}f}%"


def detail_text(r: dict) -> str:
    """Client and period / duration, when the filing or its PDF gave them."""
    bits = []
    if r.get("counterparty_name"):
        bits.append(f"from {r['counterparty_name']}")
    if r.get("period_text"):
        bits.append(f"over {r['period_text']}")
    return " ".join(bits)


def line(i: int, r: dict) -> str:
    head = f"#{i} {r['symbol']} · {TYPE_LABEL.get(r['type'], r['type'])} · {r['bucket']}"
    if amount_text(r):
        head += f" ({amount_text(r)}" + (f" {detail_text(r)}" if detail_text(r) else "") + (f" = {size_text(r)}" if size_text(r) else "") + ")"
    elif size_text(r):
        head += f" ({size_text(r)})"
    if r["bucket"] == "unsized":
        head += " · size unknown"
    head += f" · {TIMING_LABEL.get(r['timing'], r['timing'])}"
    bits = []
    if r["already_moved"]:
        bits.append("ALREADY MOVED" + (f" {_pc(r['moved_pct'])} by the close" if r.get("moved_pct") is not None else ""))
    if r.get("direction") == -1:
        bits.append("negative")
    if r.get("stage"):
        bits.append(f"stage {r['stage']}")
    e = r.get("evaluator") or {}
    bits.append(f"Evaluator {e['verdict']} {e['mark']:.0f}" if e.get("computed") and e.get("mark") is not None else "Evaluator not computed")
    p = r.get("past") or {}
    if p.get("n"):
        if "median_gap" in p:
            bits.append(f"its past {TYPE_LABEL.get(r['type'], r['type'])}s (n {p['n']}): gap {_pc(p['median_gap'])}, day 1 {_pc(p['median_day1'])}, 5 days {_pc(p['median_drift5'])}")
        else:
            bits.append(f"{p['n']} past similar event(s), too few to show")
    return head + ("\n    " + " · ".join(bits) if bits else "")


def telegram_text(card: dict, top: int | None = None) -> str:
    top = top or int(load_catalyst_config()["telegram_top"])
    L = [f"🗞 Tomorrow's catalysts · {card['market']} · for {card['target']}"]
    if not card["rows"] and not card.get("moved"):
        return L[0] + "\n" + (card.get("note") or "nothing new")
    if not card["rows"]:
        L.append("No news for the next open yet.")
    for i, r in enumerate(card["rows"][:top], 1):
        L.append(line(i, r))
    if card.get("moved"):
        L.append("Already moved (news during the last session):")
        for i, r in enumerate(card["moved"][:3], 1):
            L.append(line(i, r))
    L.append("Advice / research only. Experimental: nothing here is tested yet (lane IN:news:catalyst).")
    return "\n".join(L)[:3900]


# ------------------------------------------------------------------ watchlist, paper list, morning run
def store_watchlist(conn, market: str, day: dt.date, rows: list[dict]) -> int:
    """The card's stocks become the day's watchlist for the intraday paper test (replaces the day's list)."""
    conn.execute("DELETE FROM news_intraday_watch WHERE market = %s AND day = %s", (market, day))
    n = 0
    for r in rows:
        if r.get("direction") == -1:
            continue
        ref = conn.execute("""SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = %s
                              AND o.trade_date < %s ORDER BY o.trade_date DESC LIMIT 1""", (market, r["symbol"], day)).fetchone()  # fmt: skip
        conn.execute("INSERT INTO news_intraday_watch (market, day, symbol, news_id, type, bucket, score, ref_close) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                     "ON CONFLICT (market, day, symbol) DO NOTHING",
                     (market, day, r["symbol"], r["news_id"], r["type"], r["bucket"], r["score"], float(ref[0]) if ref else None))  # fmt: skip
        n += 1
    conn.commit()
    return n


def make_shadow(conn, market: str, card: dict, now: dt.datetime | None = None) -> dict:
    """Saves the best picks (bucket at least `min_bucket_for_paper`, not negative, not already moved) as a paper list of the lane, with the random control."""
    from . import paper

    cfg = load_catalyst_config()
    if not cfg.get("paper_recipe") or not card["rows"] or not card.get("last_session"):
        return {"created": False, "reason": "off or nothing to save"}
    floor = RANK.get(cfg["min_bucket_for_paper"], 1)
    picks = [r for r in card["rows"] if RANK.get(r["bucket"], -1) >= floor and r.get("direction", 0) >= 0 and not r["already_moved"]][: int(cfg["paper_top"])]
    if not picks:
        return {"created": False, "reason": "no pick of the minimum size"}
    signal = dt.date.fromisoformat(card["last_session"])
    recipe = recipe_of(market)
    params = {"target": float(cfg["paper_target"]), "stop": float(cfg["paper_stop"]), "horizon": int(cfg["paper_horizon"])}
    eligible = [r[0] for r in conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = %s", (f"{market}_LIQ",))]
    close = {}
    for r in picks:
        c = conn.execute("""SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s AND i.symbol = %s
                            AND o.trade_date <= %s ORDER BY o.trade_date DESC LIMIT 1""", (market, r["symbol"], signal)).fetchone()  # fmt: skip
        close[r["symbol"]] = float(c[0]) if c else None
    items = [{"symbol": r["symbol"], "rules": [recipe], "ranks": {recipe: i + 1}, "close": close[r["symbol"]],
              "reasons": {"news_catalyst": {"news_id": r["news_id"], "type": r["type"], "bucket": r["bucket"], "timing": r["timing"]}}}
             for i, r in enumerate(picks)]  # fmt: skip
    key = f"lane-{recipe}-{paper.list_key(params)}"
    try:
        return paper.save_list(conn, market, signal, key, f"News catalysts · buy the open, hold {params['horizon']} sessions", "lane", params, items, eligible, now=now)
    except paper.Locked as e:
        return {"created": False, "reason": str(e)}


def store_card(conn, market: str, card: dict) -> None:
    """Keeps the 08:40 card as it was (kind 'card', window_end = the session it is for): the catalyst-intraday paper test freezes its list from it."""
    if not card.get("target"):
        return
    import json

    conn.execute("INSERT INTO news_catalyst_runs (kind, market, window_end, result) VALUES ('card', %s, %s, %s)",
                 (market, dt.date.fromisoformat(card["target"]), json.dumps(card, default=_json_default)))  # fmt: skip
    conn.commit()


def _json_default(o):
    if isinstance(o, dt.datetime | dt.date):
        return o.isoformat()
    if hasattr(o, "__float__"):
        return float(o)
    return str(o)


def run_morning(conn, market: str, now: dt.datetime | None = None, send=None) -> dict:
    """08:40 IST: builds the card, stores the watchlist, saves the paper list, sends the Telegram message (`send(text)`, default notify.send)."""
    from .. import notify
    from . import paper

    now = now or paper.now_utc()
    card = build(conn, market, now)
    store_card(conn, market, card)
    watch = 0
    if card["rows"] and card["target"]:
        watch = store_watchlist(conn, market, dt.date.fromisoformat(card["target"]), card["rows"])
    shadow = make_shadow(conn, market, card, now) if card["rows"] else {}
    sent = False
    if card["rows"]:
        sent = bool((send or notify.send)(telegram_text(card)))
    return {"rows": len(card["rows"]), "watchlist": watch, "shadow": shadow.get("created"), "sent": sent, "target": card["target"]}
