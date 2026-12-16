"""Data completeness (Data page headline): how much of the data that should be there is there, per market, over the last N sessions.

Schedule health says whether the *runs* happened; this says whether the *data* exists. Each item (prices, index closes, delivery %, FII/DII,
marks, features, pool, Evaluator, Trades advice, Before-the-rally scores, observation rows, world closes, news, fundamentals coverage,
US results dates) is counted as expected vs present against the market calendar (holidays are not sessions). The headline of a market is the
equal-weight mean of its items' present / expected; the worst item is named. A missing item can be filled: `fill_plan` says which job fills it
and for which dates, and `fill_argv` turns a queued "fill:<kind>" job into the dated command line (the runner re-checks it, like every job).

Rules worth knowing:
  * "complete day" for prices: US needs MIN_COVERAGE of the stocks we collect (checks/gaps.py's rule); IN needs 90% of the window's usual row count.
  * An item is only expected from the first day it was ever stored (FII/DII, Trades advice, rally scores, observation rows, VIX), so a feature
    that started last week is not 100% missing for the 14 sessions before it existed. An item that was never stored is left out of the headline.
  * FII/DII: NSE only serves the latest day, so an older missing day cannot be fetched again: it is "lost", not "missing" (it still counts
    against the percentage, because the data is not there; it has no Fill button).
  * Process-stage items (marks, features, pool, ...) are only expected up to the last session whose process job's grace has passed.
"""

from __future__ import annotations

import datetime as dt
import logging
import statistics
from zoneinfo import ZoneInfo

from . import calendars, rebuild, universes
from .checks import gaps

log = logging.getLogger(__name__)

NAMES = {"IN": "India", "US": "US"}
TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}
NIFTY = gaps.BENCHMARK_INDEX
DEFAULTS = {"sessions": 14, "world_min_share": 0.7, "fund_filing_lag_days": 50, "fund_quarter_slack_days": 75, "in_row_share": 0.9,
            "us_events_back_days": 100, "us_events_ahead_days": 120, "max_fill_dates": 60}  # fmt: skip

# dated fills: the queued name is "fill:<kind>", the params {"market": "IN", "dates": ["2026-11-20", ...]}
FILL_KINDS = ("nse-eod", "us-eod", "features", "news", "us-events", "marks", "pool", "mover-model", "observe", "trades")
# the dated fills that rebuild a past session point in time (`jineeei rebuild --items ...`)
REBUILD_ITEMS = {"marks": "marks", "pool": "pool,evaluator", "mover-model": "rally", "observe": "observe", "trades": "trades"}


def _cfg(cfg: dict | None) -> dict:
    return {**DEFAULTS, **((cfg or {}).get("completeness") or {})}


# ------------------------------------------------------------------ small queries (a table missing on an old database is "nothing stored")
def _rows(conn, sql: str, *params) -> list:
    try:
        return conn.execute(sql, params).fetchall()
    except Exception:  # noqa: BLE001
        conn.rollback()
        return []


def _dates(conn, sql: str, *params) -> set[dt.date]:
    return {r[0] for r in _rows(conn, sql, *params) if r[0] is not None}


def _first(conn, sql: str, *params) -> dt.date | None:
    r = _rows(conn, sql, *params)
    v = r[0][0] if r else None
    return v.date() if isinstance(v, dt.datetime) else v


def _since(window: list[dt.date], first: dt.date | None, core: bool = False) -> list[dt.date]:
    """The sessions an item is expected on: all of them for a core item, those from its first stored day otherwise (none if never stored)."""
    if core:
        return list(window)
    return [d for d in window if first is not None and d >= first]


def _quarter_end(day: dt.date) -> dt.date:
    """The last calendar quarter end on or before `day`."""
    q = [dt.date(day.year, 3, 31), dt.date(day.year, 6, 30), dt.date(day.year, 9, 30), dt.date(day.year, 12, 31)]
    ends = [d for d in q if d <= day] or [dt.date(day.year - 1, 12, 31)]
    return ends[-1]


# ------------------------------------------------------------------ the window
def windows(conn, now: dt.datetime, cfg: dict, exp: list[dict] | None = None) -> dict[str, dict]:
    """Per market: the last N expected sessions up to the newest one whose data is due, and the part of them whose process job is due."""
    from . import schedule_health

    c = _cfg(cfg)
    if exp is None:
        exp = schedule_health.expected_runs(conn, now - dt.timedelta(days=10), now + dt.timedelta(days=1), cfg)
    out = {}
    for m in ("IN", "US"):
        end = gaps.latest_published(m, now)
        sess = calendars.expected_sessions(conn, m, end - dt.timedelta(days=60), end)[-c["sessions"] :]
        proc = schedule_health._last_session_due(exp, f"{m.lower()}-process", now, cfg)
        out[m] = {"end": end, "sessions": sess, "process_end": proc if proc is not None else end}
    return out


# ------------------------------------------------------------------ item results
def _result(key: str, label: str, m: str, expected: list[dt.date], present: set[dt.date], job: str, fill: dict | None, lost: set[dt.date] | None = None,
            note: str | None = None) -> dict:  # fmt: skip
    have = [d for d in expected if d in present]
    lost = {d for d in (lost or set()) if d not in present}  # a day that was rebuilt since is simply present
    missing = [d for d in expected if d not in present and d not in lost]
    n = len(expected)
    return {"key": key, "label": label, "market": m, "kind": "sessions", "expected": n, "present": len(have),
            "pct": round(100 * len(have) / n, 1) if n else None,
            "text": f"{len(have)} / {n} sessions ({round(100 * len(have) / n)}%)" if n else "nothing stored yet",
            "missing": [d.isoformat() for d in missing], "lost": sorted(d.isoformat() for d in lost if d in expected),
            "job": job, "fill": fill, "note": note}  # fmt: skip


def _coverage(key: str, label: str, m: str, universe: list[tuple[int, str]], have: set[str], job: str, fill: dict | None, note: str | None = None) -> dict:
    syms = [s for _i, s in universe]
    n = len(syms)
    got = [s for s in syms if s in have]
    miss = [s for s in syms if s not in have]
    return {"key": key, "label": label, "market": m, "kind": "coverage", "expected": n, "present": len(got),
            "pct": round(100 * len(got) / n, 1) if n else None,
            "text": f"{len(got)} / {n} stocks ({round(100 * len(got) / n)}%)" if n else "no liquid universe yet",
            "missing": miss[:12], "missing_count": len(miss), "lost": [], "job": job, "fill": fill, "note": note}  # fmt: skip


def _fill(kind: str, name: str, dates: list[dt.date], hint: str | None = None, label: str | None = None) -> dict | None:
    """What the Fill button queues: `kind` "dated" (the job gets the dates) or "plain" (a normal job, which only knows the latest session)."""
    if not dates:
        return None
    return {"kind": kind, "name": name, "dates": [d.isoformat() for d in dates], "hint": hint, "label": label or name}


def _latest_only(missing: list[str], end: dt.date) -> str | None:
    return "recomputes the latest session only; older days cannot be rebuilt" if any(d != end.isoformat() for d in missing) else None


def evaluate(conn, now: dt.datetime | None = None, cfg: dict | None = None, exp: list[dict] | None = None) -> dict:
    """The completeness of every item for both markets. Returns {sessions, headline, markets: {IN: {...}, US: {...}}}."""
    from . import schedule_health

    cfg = cfg or schedule_health.load_config()
    c = _cfg(cfg)
    now = now or dt.datetime.now(dt.UTC)
    win = windows(conn, now, cfg, exp)
    world_total = (_rows(conn, "SELECT count(*) FROM world_series") or [(0,)])[0][0]
    markets = {}
    for m in ("IN", "US"):
        w = win[m]
        items = _market_items(conn, m, w, c, world_total)
        scored = [i for i in items if i["expected"]]
        fr = [i["present"] / i["expected"] for i in scored]
        pct = 100 * sum(fr) / len(fr) if fr else None
        worst = min(scored, key=lambda i: i["present"] / i["expected"]) if scored else None
        complete = bool(scored) and all(i["present"] == i["expected"] for i in scored)
        shown = None if pct is None else (100 if complete else min(99, round(pct)))
        markets[m] = {"name": NAMES[m], "from": w["sessions"][0].isoformat() if w["sessions"] else None, "to": w["end"].isoformat(), "sessions": len(w["sessions"]),
                      "pct": None if pct is None else round(pct, 1), "shown": shown, "items": items,
                      "worst": None if worst is None or worst["present"] == worst["expected"] else {"key": worst["key"], "label": worst["label"], "text": worst["text"], "pct": worst["pct"]},
                      "headline": f"{NAMES[m]} data {shown}% complete" if shown is not None else f"{NAMES[m]} data: nothing to measure yet"}  # fmt: skip
    return {"sessions": c["sessions"], "markets": markets, "headline": headline(markets, c["sessions"]), "now": now.isoformat()}


def headline(markets: dict, sessions: int) -> str:
    return " · ".join(markets[m]["headline"] for m in ("IN", "US")) + f" (last {sessions} sessions)"


def _market_items(conn, m: str, w: dict, c: dict, world_total: int) -> list[dict]:
    mm = m.lower()
    S = w["sessions"]
    P = [d for d in S if d <= w["process_end"]]
    end = w["end"]
    if not S:
        return []
    lo, hi = S[0], end
    items: list[dict] = []

    def add(r: dict) -> None:
        if r["expected"] or r["key"] in CORE:
            items.append(r)

    # prices: a "complete" day
    counts = dict(_rows(conn, "SELECT o.trade_date, count(*) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                              "WHERE i.market = %s AND o.trade_date BETWEEN %s AND %s GROUP BY 1", m, end - dt.timedelta(days=90), end))  # fmt: skip
    if m == "US":
        from .collectors import us_eod

        try:
            need = us_eod.MIN_COVERAGE * us_eod.expected_rows_per_day(conn)
        except Exception:  # noqa: BLE001
            conn.rollback()
            need = 1
    else:
        typical = statistics.median(counts.values()) if len(counts) >= 3 else 0
        need = max(1, c["in_row_share"] * typical)
    complete = {d for d in S if counts.get(d, 0) >= need}
    pm = [d for d in S if d not in complete]
    add(_result("prices", "Prices (complete days)", m, S, complete, f"{mm}-collect (step {'nse-eod' if m == 'IN' else 'eod'})",
                _fill("dated", "nse-eod" if m == "IN" else "us-eod", pm, label=f"{'nse-eod' if m == 'IN' else 'us-eod'} for {len(pm)} day{'s' if len(pm) != 1 else ''}")))  # fmt: skip

    # index closes: NIFTY 100 (IN); the VIX (US)
    idx = NIFTY if m == "IN" else "VIX"
    have = _dates(conn, "SELECT trade_date FROM index_daily WHERE market = %s AND index_name = %s AND trade_date BETWEEN %s AND %s", m, idx, lo, hi)
    first = _first(conn, "SELECT min(trade_date) FROM index_daily WHERE market = %s AND index_name = %s", m, idx)
    ex = _since(S, first, core=m == "IN")
    miss = [d for d in ex if d not in have]
    if m == "IN":
        f = _fill("dated", "nse-eod", miss, label=f"nse-eod for {len(miss)} day{'s' if len(miss) != 1 else ''}")
    else:
        f = _fill("plain", "us-vix", miss, hint="reloads the whole VIX history")
    add(_result("index", "Index closes (NIFTY 100)" if m == "IN" else "Index closes (VIX)", m, ex, have, f"{mm}-collect (step {'nse-eod' if m == 'IN' else 'vix'})", f))

    if m == "IN":
        # delivery %: a day has it when it holds at least half the usual number of rows
        dc = dict(_rows(conn, "SELECT trade_date, count(*) FROM nse_delivery_daily WHERE trade_date BETWEEN %s AND %s GROUP BY 1", end - dt.timedelta(days=90), end))
        typ = statistics.median(dc.values()) if len(dc) >= 3 else 0
        have = {d for d in S if dc.get(d, 0) >= max(1, 0.5 * typ)}
        miss = [d for d in S if d not in have]
        add(_result("delivery", "Delivery %", m, S, have, "in-collect (step nse-eod)", _fill("dated", "nse-eod", miss, label=f"nse-eod for {len(miss)} day{'s' if len(miss) != 1 else ''}")))
        # FII / DII: only from the first stored day; NSE only serves the latest day, so older missing days are lost
        rows = _rows(conn, "SELECT trade_date FROM fii_dii_flows WHERE trade_date BETWEEN %s AND %s GROUP BY 1 HAVING count(DISTINCT category) >= 2", lo, hi)
        have = {r[0] for r in rows}
        first = _first(conn, "SELECT min(trade_date) FROM fii_dii_flows")
        ex = _since(S, first)
        lost = {d for d in ex if d not in have and d < end}
        recoverable = [d for d in ex if d not in have and d not in lost]
        add(_result("fii_dii", "FII / DII flows", m, ex, have, "in-collect (step nse-fiidii)",
                    _fill("plain", "nse-fiidii", recoverable, hint="NSE only serves the latest day"), lost=lost,
                    note="days NSE no longer serves are shown as lost: they cannot be fetched again" if lost else None))  # fmt: skip

    # process-stage items
    def stage(key, label, table_col, table, job, name, core=True, stage_days=None, extra="", rebuild_kind=None, also=None):
        """`rebuild_kind`: the dated fill that rebuilds a past session point in time (else the job only knows the latest session).
        `also`: (table, column) whose days count as present too (the Trades advice run marker)."""
        days = stage_days if stage_days is not None else P
        have = _dates(conn, f"SELECT DISTINCT {table_col} FROM {table} WHERE market = %s {extra} AND {table_col} BETWEEN %s AND %s", m, lo, hi)
        first = None if core else _first(conn, f"SELECT min({table_col}) FROM {table} WHERE market = %s {extra}", m)
        if also:
            at, ac = also
            have |= _dates(conn, f"SELECT DISTINCT {ac} FROM {at} WHERE market = %s AND {ac} BETWEEN %s AND %s", m, lo, hi)
            f2 = _first(conn, f"SELECT min({ac}) FROM {at} WHERE market = %s", m)
            first = min([x for x in (first, f2) if x is not None], default=None)
        ex = _since(days, first, core=core)
        lost = rebuild.lost_days(conn, m, key) & set(ex)
        miss = [d for d in ex if d not in have and d not in lost]
        if rebuild_kind:
            f = _fill("dated", rebuild_kind, miss, label=f"rebuild {key} for {len(miss)} day{'s' if len(miss) != 1 else ''} (point in time)")
        else:
            f = _fill("plain", name, miss, hint=_latest_only([d.isoformat() for d in miss], days[-1] if days else end))
        add(_result(key, label, m, ex, have, job, f, lost=lost, note="lost: cannot be rebuilt (the data it needed is gone)" if lost - have else None))

    stage("marks", "Marks", "as_of", "marks_daily", f"{mm}-process (step marks)", "marks", rebuild_kind="marks")
    have = _dates(conn, "SELECT DISTINCT as_of FROM features_daily WHERE market = %s AND as_of BETWEEN %s AND %s", m, lo, hi)
    lost = rebuild.lost_days(conn, m, "features") & set(P)
    pm = [d for d in P if d not in have and d not in lost]
    add(_result("features", "Features", m, P, have, f"{mm}-process (step features)", _fill("dated", "features", pm, label=f"features for {len(pm)} day{'s' if len(pm) != 1 else ''}"), lost=lost))
    stage("pool", "Pool / model run", "as_of", "pool_runs", f"{mm}-process (step pool)", f"pool-{m}", rebuild_kind="pool")
    stage("evaluator", "Evaluator", "as_of", "evaluations", f"{mm}-process (step pool)", f"pool-{m}", rebuild_kind="pool")
    # Trades advice: a quiet day writes no advice row, so the step's own run marker counts too (the run, not the advice rows)
    stage("trades", "Trades advice (step ran)", "advice_date", "exit_advice", f"{mm}-process (step trades)", f"process-{mm}", core=False, also=("advice_runs", "as_of"), rebuild_kind="trades")
    stage("rally", "Before-the-rally scores", "as_of", "mover_model_runs", f"{mm}-process (step mover-model)", "mover-model", core=False, rebuild_kind="mover-model")
    # observation: a rebuilt day is origin 'history', which is as good as a live row for "was this session observed"
    stage("observe", "Observation rows", "entry_day", "observation_cohorts", f"{mm}-process (step observe)", "observe", core=False, rebuild_kind="observe")

    # world closes: a session has them when most of the series that trade that day have a close. A US-only holiday has no US or Rates
    # close and an Indian holiday no India close: those series are not expected that day (so a holiday is never a gap)
    if world_total:
        by_region = dict(_rows(conn, "SELECT region, count(*) FROM world_series GROUP BY 1"))
        wrc: dict[tuple, int] = {(r[0], r[1]): r[2] for r in _rows(conn, "SELECT d.trade_date, s.region, count(*) FROM world_daily d JOIN world_series s ON s.series = d.series "
                                                                       "WHERE d.trade_date BETWEEN %s AND %s GROUP BY 1, 2", lo, hi)}  # fmt: skip
        us_open = set(calendars.expected_sessions(conn, "US", lo, hi))
        in_open = set(calendars.expected_sessions(conn, "IN", lo, hi))
        have, off = set(), {}
        for d in S:
            skip = ({"US", "Rates"} if d not in us_open else set()) | ({"India"} if d not in in_open else set())
            want = world_total - sum(by_region.get(r, 0) for r in skip)
            got = sum(n for (day, r), n in wrc.items() if day == d and r not in skip)
            if skip:
                off[d] = sorted(skip)
            if want <= 0 or got >= c["world_min_share"] * want:
                have.add(d)
        miss = [d for d in S if d not in have]
        add(_result("world", "World closes", m, S, have, "world (both runs)", _fill("plain", "world", miss, hint="re-collects every series (the sources return their whole recent history)"),
                    note=f"a session counts when at least {round(100 * c['world_min_share'])}% of the series that trade that day have a close"
                         + (f" ({len(off)} holiday session{'s' if len(off) != 1 else ''} not counted against the missing markets)" if off else "")))  # fmt: skip

    # news: a session has it when at least one item was published that (local) day
    tz = TZ[m]
    have = _dates(conn, "SELECT DISTINCT (published_at AT TIME ZONE %s)::date FROM news_items WHERE market = %s AND published_at >= %s AND published_at < %s",
                  tz, m, dt.datetime.combine(lo, dt.time(), ZoneInfo(tz)), dt.datetime.combine(hi + dt.timedelta(days=1), dt.time(), ZoneInfo(tz)))  # fmt: skip
    first = _first(conn, "SELECT min(published_at) FROM news_items WHERE market = %s", m)
    ex = _since(S, first, core=True)
    miss = [d for d in ex if d not in have]
    add(_result("news", "News (days with items)", m, ex, have, f"{mm}-collect (step news)", _fill("dated", "news", miss, label=f"news for {len(miss)} day{'s' if len(miss) != 1 else ''}")))

    # coverage items: the share of the liquid universe that has the data
    uni = universes.members_as_of(conn, m, end)
    nonstock: set[str] = set()
    annual_only: set[str] = set()
    if m == "US" and uni:
        # ETFs / ETNs are not companies (no quarterly results exist for them); foreign filers whose filings carry no quarter are "annual only"
        nonstock = {r[0] for r in _rows(conn, "SELECT symbol FROM instruments WHERE market = 'US' AND asset_type <> 'Stock'")}
        annual_only = {r[0] for r in _rows(conn, "SELECT symbol FROM sec_filers WHERE kind = 'foreign' AND NOT interim")}
        uni = [(i, s_) for i, s_ in uni if s_ not in nonstock and s_ not in annual_only]
    if uni:
        qend = _quarter_end(end - dt.timedelta(days=c["fund_filing_lag_days"]))
        floor = qend - dt.timedelta(days=c["fund_quarter_slack_days"])
        have = {r[0] for r in _rows(conn, "SELECT DISTINCT symbol FROM quarterly_results WHERE market = %s AND period_end > %s", m, floor)}
        fjob = "fundamentals-resume" if m == "IN" else "fundamentals-us"
        n = len([1 for _i, s in uni if s not in have])
        add(_coverage("fundamentals", "Fundamentals (latest quarter)", m, uni, have, "fundamentals" if m == "IN" else "fundamentals (SEC)",
                      _fill("plain", fjob, [end] if n else [], hint="fetches what is missing, a slice at a time"),
                      note=f"the quarter ending {qend:%d %b %Y} or later" + (f" · {len(annual_only)} foreign filer{'s' if len(annual_only) != 1 else ''} with annual figures only and {len(nonstock)} ETF/ETN not counted" if m == "US" and (annual_only or nonstock) else "")))  # fmt: skip
        if m == "IN":
            have = {r[0] for r in _rows(conn, "SELECT DISTINCT symbol FROM shareholding WHERE market = %s AND period_end > %s", m, floor)}
            n = len([1 for _i, s in uni if s not in have])
            add(_coverage("shareholding", "Shareholding (latest quarter)", m, uni, have, "fundamentals", _fill("plain", fjob, [end] if n else [], hint="fetches what is missing, a slice at a time"),
                          note=f"the quarter ending {qend:%d %b %Y} or later"))  # fmt: skip
        else:
            have = {r[0] for r in _rows(conn, "SELECT DISTINCT symbol FROM event_dates WHERE market = 'US' AND kind = 'results' AND event_date BETWEEN %s AND %s",
                                        end - dt.timedelta(days=c["us_events_back_days"]), end + dt.timedelta(days=c["us_events_ahead_days"]))}  # fmt: skip
            n = len([1 for _i, s in uni if s not in have])
            add(_coverage("events", "US results dates", m, uni, have, "us-collect (step events)", _fill("dated", "us-events", [end] if n else [], label="us-events"),
                          note=f"a results date within {c['us_events_back_days']} days back or {c['us_events_ahead_days']} ahead"))  # fmt: skip
    return items


CORE = {"prices", "marks", "features", "pool", "evaluator", "news"}


# ------------------------------------------------------------------ filling
def fill_plan(conn, market: str, item: str, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    """What 'Fill missing' would queue for one item, from a fresh evaluation (the dates come from here, never from the browser).
    Raises KeyError for an unknown item and ValueError when nothing can be filled."""
    market = market.upper()
    res = evaluate(conn, now, cfg)
    if market not in res["markets"]:
        raise KeyError(market)
    it = next((i for i in res["markets"][market]["items"] if i["key"] == item), None)
    if it is None:
        raise KeyError(item)
    f = it["fill"]
    if not f:
        raise ValueError("nothing to fill" if not it["lost"] else "nothing can be filled: the missing days are lost for good")
    if f["kind"] == "dated":
        return {"name": f"fill:{f['name']}", "params": {"market": market, "dates": f["dates"]}, "item": it, "fill": f}
    return {"name": f["name"], "params": None, "item": it, "fill": f}


def fill_argv(kind: str, params: dict | None) -> list[str]:
    """The `jineeei` arguments of a queued dated fill. KeyError for a kind that is not whitelisted; ValueError for bad params."""
    if kind not in FILL_KINDS:
        raise KeyError(kind)
    p = params or {}
    market = str(p.get("market", "")).upper()
    if market not in ("IN", "US"):
        raise ValueError("market must be IN or US")
    raw = p.get("dates")
    if not isinstance(raw, list) or not raw or len(raw) > DEFAULTS["max_fill_dates"]:
        raise ValueError(f"dates: 1 to {DEFAULTS['max_fill_dates']} days")
    try:
        days = sorted({dt.date.fromisoformat(str(x)) for x in raw})
    except ValueError as e:
        raise ValueError(f"bad date: {e}") from e
    if days[-1] > dt.date.today() + dt.timedelta(days=1) or days[0] < dt.date(2000, 1, 1):
        raise ValueError("dates out of range")
    a, b = days[0].isoformat(), days[-1].isoformat()
    if kind == "nse-eod":
        return ["nse-eod", "--from", a, "--to", b, "--force"]
    if kind == "us-eod":
        return ["us-eod", "--from", a, "--to", b, "--force"]
    if kind in REBUILD_ITEMS:
        return ["rebuild", "--market", market, "--items", REBUILD_ITEMS[kind], "--dates", ",".join(d.isoformat() for d in days)]
    if kind == "features":
        return ["features", "--market", market, "--from", a, "--to", b]
    if kind == "news":
        return ["news", "--market", market, "--days", str(min(30, (dt.date.today() - days[0]).days + 1))]
    return ["us-events", "--from", a, "--to", b]


def fill_label(kind: str, params: dict | None) -> str:
    p = params or {}
    n = len(p.get("dates") or [])
    return f"Fill missing {kind}{' ' + str(p['market']) if kind in ('features', 'news', *REBUILD_ITEMS) and p.get('market') else ''} ({n} day{'s' if n != 1 else ''})"
