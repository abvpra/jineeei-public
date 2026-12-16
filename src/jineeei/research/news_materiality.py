"""News catalysts, step 2: how big is it for this company? (point in time, advice / research only)

  amount / trailing-4-quarter revenue          the order, deal, buyback or raise against a year of sales
  amount / market cap                          and against what the market values the company at
  sales update growth vs the last 4 updates    stated year-on-year growth minus the mean of the company's last 4 updates (percentage points)
  order book change, where known               amount / the order book before the order (order book stated after it, minus the amount)

Bucket: small / meaningful / large / transformational from the edges in config/news_catalysts.toml [materiality]. Amount-based items take the
HIGHER of the revenue and market-cap buckets; sales updates the growth bucket; an item with no usable base is `unsized` and is never
ranked as if it were small. Only what was known on the publish date is used (results available on or before it, the latest shares
outstanding and close on or before it, earlier updates only).
"""

from __future__ import annotations

import datetime as dt
import math
import statistics
from zoneinfo import ZoneInfo

from .news_extract import TZ, load_config

BUCKETS = ("small", "meaningful", "large", "transformational")
WEIGHT = {"transformational": 4.0, "large": 3.0, "meaningful": 2.0, "small": 1.0, "unsized": 0.5}
RANK = {b: i for i, b in enumerate(BUCKETS)}
SCALE = {"IN": 1e7, "US": 1e6}  # stored currency units per INR crore / USD million


def level(x: float | None, edges: list[float]) -> int | None:
    """0..3: below the first edge is small (0), at or above the last is transformational (3). None when there is no number."""
    if x is None or math.isnan(x):
        return None
    return sum(abs(x) >= e for e in edges)


def compute(row: dict, ctx: dict, cfg: dict | None = None) -> dict:
    """The materiality columns for one extracted item. `ctx` = {rev_ttm, mcap (same unit as the amount), prior_yoys (earlier updates' stated growth)}."""
    cfg = cfg or load_config()
    m = cfg["materiality"]
    amount = row.get("amount")
    rev, mcap = ctx.get("rev_ttm"), ctx.get("mcap")
    out = {"mat_rev_pct": None, "mat_mcap_pct": None, "mat_growth_pp": None, "mat_book_pct": None, "bucket": "unsized"}
    levels = []
    if amount is not None and amount > 0:
        if rev and rev > 0:
            out["mat_rev_pct"] = amount / rev
            levels.append(level(out["mat_rev_pct"], m["revenue_pct"]))
        if mcap and mcap > 0:
            out["mat_mcap_pct"] = amount / mcap
            levels.append(level(out["mat_mcap_pct"], m["mcap_pct"]))
        book = row.get("order_book")
        if book and book > amount:
            out["mat_book_pct"] = amount / (book - amount)
    prior = [y for y in (ctx.get("prior_yoys") or []) if y is not None][-4:]
    if row.get("type") == "sales_update" and row.get("yoy_pct") is not None and len(prior) >= int(m["min_prior_updates"]):
        out["mat_growth_pp"] = row["yoy_pct"] - statistics.fmean(prior)
        levels.append(level(out["mat_growth_pp"], m["growth_pp"]))
    levels = [x for x in levels if x is not None]
    if levels:
        out["bucket"] = BUCKETS[max(levels)]
    return out


# ------------------------------------------------------------------ the context, from the database
def revenue_base(conn, market: str, symbol: str, day: dt.date, min_quarters: int = 2) -> tuple[float | None, str | None, str | None]:
    """(value, note, why_not): the revenue of the last 4 quarters known on `day`, in INR crore / USD million.
    The consolidated figure wins over the standalone one for the same quarter. Only quarters that run on from each other count (a stored
    quarter missing in the middle ends the run). With fewer than 4 but at least `min_quarters` the run is scaled to a year and the note says so.
    A quarter with no stored filing date is taken as known 60 days after its end. `why_not` says what is missing when there is no value."""
    rows = conn.execute(
        """SELECT period_end, revenue, consolidated, COALESCE(available_on, period_end + 60) AS known FROM quarterly_results
           WHERE market = %s AND symbol = %s AND revenue IS NOT NULL AND revenue > 0
           ORDER BY period_end DESC, consolidated DESC""", (market, symbol)).fetchall()  # fmt: skip
    if not rows:
        return None, None, "no quarterly results stored for it"
    best: dict = {}
    for pe, rev, _cons, known in rows:
        if known <= day:
            best.setdefault(pe, float(rev))  # consolidated rows sort first
    if not best:
        return None, None, "its stored results were all filed after this news"
    ends = sorted(best, reverse=True)
    run = [ends[0]]
    for e in ends[1:]:
        if len(run) == 4 or not 60 <= (run[-1] - e).days <= 125:  # about one quarter apart
            break
        run.append(e)
    if len(run) >= 4:
        return sum(best[p] for p in run[:4]) / SCALE[market], None, None
    if len(run) >= min_quarters:
        return sum(best[p] for p in run) / len(run) * 4 / SCALE[market], f"revenue annualised from {len(run)} quarters", None
    return None, None, f"only {len(run)} quarter(s) of results stored"


def revenue_ttm(conn, market: str, symbol: str, day: dt.date) -> float | None:
    """The value of `revenue_base` (None when there is none)."""
    return revenue_base(conn, market, symbol, day)[0]


def market_cap_base(conn, market: str, symbol: str, day: dt.date) -> tuple[float | None, str | None, str | None]:
    """(value, note, why_not): shares outstanding x the close on or before `day`, in INR crore / USD million (unadjusted close).
    Shares: the latest snapshot on or before `day`; else the first one after it (shares barely move, the note says so); else the latest
    results quarter's net profit / EPS (an estimate, the note says so)."""
    px = conn.execute(
        """SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
           WHERE i.market = %s AND i.symbol = %s AND o.trade_date <= %s AND o.close IS NOT NULL ORDER BY o.trade_date DESC LIMIT 1""",
        (market, symbol, day)).fetchone()  # fmt: skip
    if not px:
        return None, None, "no price stored on or before the news"
    note = None
    sh = conn.execute("SELECT shares_out FROM fundamentals WHERE market = %s AND symbol = %s AND as_of <= %s AND shares_out > 0 ORDER BY as_of DESC LIMIT 1",
                      (market, symbol, day)).fetchone()  # fmt: skip
    if not sh:
        sh = conn.execute("SELECT shares_out FROM fundamentals WHERE market = %s AND symbol = %s AND as_of > %s AND shares_out > 0 ORDER BY as_of LIMIT 1",
                          (market, symbol, day)).fetchone()  # fmt: skip
        note = "market cap from a later shares snapshot" if sh else None
    if not sh:
        q = conn.execute(
            """SELECT net_profit / NULLIF(eps, 0) FROM quarterly_results WHERE market = %s AND symbol = %s AND net_profit IS NOT NULL AND eps IS NOT NULL
               AND eps <> 0 AND COALESCE(available_on, period_end + 60) <= %s AND (net_profit / eps) > 0 ORDER BY period_end DESC, consolidated DESC LIMIT 1""",
            (market, symbol, day)).fetchone()  # fmt: skip
        sh = q if q and q[0] else None
        note = "market cap from profit / EPS" if sh else None
    if not sh:
        return None, None, "no shares outstanding stored (and no profit / EPS to derive them)"
    return float(sh[0]) * float(px[0]) / SCALE[market], note, None


def market_cap(conn, market: str, symbol: str, day: dt.date) -> float | None:
    """The value of `market_cap_base` (None when there is none)."""
    return market_cap_base(conn, market, symbol, day)[0]


def sizing_context(conn, market: str, symbol: str, day: dt.date, min_quarters: int = 2) -> dict:
    """{rev_ttm, mcap, notes, why}: both bases for one stock on one day, with how each was found or why it is missing."""
    rev, rnote, rwhy = revenue_base(conn, market, symbol, day, min_quarters)
    cap, cnote, cwhy = market_cap_base(conn, market, symbol, day)
    why = ([f"revenue: {rwhy}"] if rwhy else []) + ([f"market cap: {cwhy}"] if cwhy else [])
    return {"rev_ttm": rev, "mcap": cap, "notes": [n for n in (rnote, cnote) if n], "why": why}


def prior_updates(conn, market: str, symbol: str, before: dt.datetime, n: int = 4) -> list[float]:
    rows = conn.execute(
        """SELECT yoy_pct FROM news_catalyst_items WHERE market = %s AND symbol = %s AND type = 'sales_update' AND yoy_pct IS NOT NULL
           AND published_at < %s ORDER BY published_at DESC LIMIT %s""", (market, symbol, before, n)).fetchall()  # fmt: skip
    return [float(r[0]) for r in reversed(rows)]


def fill_detail(conn, market: str, cfg: dict | None = None, redo: bool = False, limit: int = 20000) -> dict:
    """Sizes the stored items that have no bucket yet and the ones still `unsized` (their bases may have been stored since); all of them with
    `redo`. Returns {updated, sized, unsized, why: {reason: count}} where `why` counts what was missing for the ones left unsized."""
    cfg = cfg or load_config()
    mq = int(cfg["materiality"].get("min_quarters", 2))
    rows = conn.execute(
        f"""SELECT news_id, model, symbol, published_at, type, amount, order_book, yoy_pct FROM news_catalyst_items
            WHERE market = %s {'' if redo else "AND (bucket IS NULL OR bucket = 'unsized')"} ORDER BY published_at DESC LIMIT %s""", (market, limit)).fetchall()  # fmt: skip
    out = {"updated": 0, "sized": 0, "unsized": 0, "why": {}}
    for nid, model, sym, when, typ, amount, book, yoy in rows:
        day = when.astimezone(ZoneInfo(TZ[market])).date()
        ctx = sizing_context(conn, market, sym, day, mq)
        ctx["prior_yoys"] = prior_updates(conn, market, sym, when) if typ == "sales_update" else []
        r = compute({"type": typ, "amount": amount, "order_book": book, "yoy_pct": yoy}, ctx, cfg)
        conn.execute("UPDATE news_catalyst_items SET mat_rev_pct = %s, mat_mcap_pct = %s, mat_growth_pp = %s, mat_book_pct = %s, bucket = %s, size_note = %s "
                     "WHERE news_id = %s AND model = %s",
                     (r["mat_rev_pct"], r["mat_mcap_pct"], r["mat_growth_pp"], r["mat_book_pct"], r["bucket"], "; ".join(ctx["notes"]) or None, nid, model))  # fmt: skip
        out["updated"] += 1
        if r["bucket"] == "unsized":
            out["unsized"] += 1
            reasons = ctx["why"] if amount is not None and amount > 0 else ["no amount in the filing or its PDF"]
            for w in reasons:
                out["why"][w] = out["why"].get(w, 0) + 1
        else:
            out["sized"] += 1
    conn.commit()
    return out


def fill(conn, market: str, cfg: dict | None = None, redo: bool = False, limit: int = 20000) -> int:
    """`fill_detail`'s count of rows updated."""
    return fill_detail(conn, market, cfg, redo, limit)["updated"]
