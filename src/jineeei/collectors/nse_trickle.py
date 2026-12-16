"""Slow, resumable India fundamentals: a little at a time, in the background.

NSE's bot protection stalls an IP that sends a few hundred API requests in a row, so instead of
one long weekly run this collector works in small slices (a timer starts one every 15 minutes):

  1. Decide what is due, from data already stored (no request needed for that):
       quote     P/E, industry, shares — refreshed monthly; P/E is recomputed daily from the
                 stored earnings and our own closing prices, so a daily quote is never needed
       results   only when a new quarter is missing AND there is a reason to look: the company
                 announced results (already stored by the daily news job) or the SEBI deadline
                 passed (45 days after a quarter, 60 for March); at most weekly per stock
       holdings  only when the latest quarter's shareholding is missing, from 7 days after the
                 quarter (filing deadline 21 days); at most weekly per stock
       legacy    the pre-2025 results summary, once per stock, for older quarters
       files     XBRL files found in those lists and not read yet (NSE's archives host)
  2. Fetch at most `budget` requests, one every ~6 s with jitter, most useful first.
  3. Two failed requests in a row (no answer or refused) end the slice. Two failed slices in a
     row pause the collector and send an alert; `jineeei fundamentals-trickle --resume` (or the
     Data page) starts it again. Every task records its attempt, so a stopped slice resumes
     exactly where it was.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from dataclasses import dataclass
from urllib.parse import quote

import psycopg

from .. import notify, runlog
from ..db import upsert
from ..http import NseClient, NseForbidden, NseStalled
from . import nse_fundamentals as nf

log = logging.getLogger(__name__)

NAME = "nse_fundamentals_trickle"
BUDGET = 45  # requests per slice
DELAY = 6.0  # seconds between requests (±40% jitter)
FAILS_PER_SLICE = 2  # consecutive failed requests that end a slice
FAILED_SLICES_TO_PAUSE = 2  # consecutive failed slices that pause the collector
QUOTE_DAYS = 30
RECHECK_DAYS = 7
HOLDINGS_HISTORY = 8  # quarters of shareholding to keep (FII/DII change needs 2)
MAX_FILE_ATTEMPTS = 3
# Announcement headlines that mean a company has just filed results (stored by the news job).
RESULT_NEWS = re.compile(
    r"financial result|outcome of (the )?board meeting|integrated filing|results? for the "
    r"(quarter|period|half|year)|audited (standalone|consolidated)|unaudited",
    re.IGNORECASE,
)


class Failed(Exception):
    """A request NSE didn't answer or refused: counts towards stopping."""


@dataclass
class Task:
    symbol: str
    kind: str  # quote | results | holdings | legacy | file
    reason: str
    priority: int
    file: dict | None = None


# ------------------------------------------------------------------ calendar helpers
def quarter_ends(today: dt.date, n: int = 3) -> list[dt.date]:
    """The last n quarter ends on or before today, newest first."""
    out, y, m = [], today.year, ((today.month - 1) // 3) * 3 + 3
    end = dt.date(y, m, 31 if m in (3, 12) else 30)
    if end > today:
        m -= 3
        if m <= 0:
            y, m = y - 1, 12
        end = dt.date(y, m, 31 if m in (3, 12) else 30)
    while len(out) < n:
        out.append(end)
        m -= 3
        if m <= 0:
            y, m = y - 1, 12
        end = dt.date(y, m, 31 if m in (3, 12) else 30)
    return out


def results_deadline(q: dt.date) -> dt.date:
    return q + dt.timedelta(days=60 if q.month == 3 else 45)


# ------------------------------------------------------------------ state
def state(conn) -> dict:
    row = conn.execute(
        "SELECT paused, failed_runs, reason, last_run, last_message FROM collector_state "
        "WHERE name = %s", (NAME,)).fetchone()  # fmt: skip
    if row is None:
        return {
            "paused": False,
            "failed_runs": 0,
            "reason": None,
            "last_run": None,
            "last_message": None,
        }
    return dict(
        zip(("paused", "failed_runs", "reason", "last_run", "last_message"), row, strict=True)
    )


def _save_state(conn, **kv) -> None:
    cur = state(conn) | kv
    conn.execute(
        """INSERT INTO collector_state (name, paused, failed_runs, reason, last_run, last_message, updated_at)
           VALUES (%s, %s, %s, %s, %s, %s, now())
           ON CONFLICT (name) DO UPDATE SET paused = EXCLUDED.paused, failed_runs = EXCLUDED.failed_runs,
             reason = EXCLUDED.reason, last_run = EXCLUDED.last_run, last_message = EXCLUDED.last_message,
             updated_at = now()""",
        (NAME, cur["paused"], cur["failed_runs"], cur["reason"], cur["last_run"], cur["last_message"]),
    )  # fmt: skip
    conn.commit()


def resume(conn) -> None:
    _save_state(conn, paused=False, failed_runs=0, reason=None)


def _mark(conn, sym: str, task: str, ok: bool, error: str | None = None) -> None:
    conn.execute(
        """INSERT INTO fetch_state (market, symbol, task, last_attempt, last_success, last_error)
           VALUES ('IN', %s, %s, now(), CASE WHEN %s THEN now() END, %s)
           ON CONFLICT (market, symbol, task) DO UPDATE SET last_attempt = now(),
             last_success = CASE WHEN %s THEN now() ELSE fetch_state.last_success END,
             last_error = EXCLUDED.last_error""",
        (sym, task, ok, error, ok),
    )  # fmt: skip


# ------------------------------------------------------------------ planning (no requests)
def plan(conn, today: dt.date | None = None, symbols: list[str] | None = None) -> list[Task]:
    """Everything due, most useful first, decided from stored data only."""
    today = today or dt.date.today()
    syms = symbols or nf.liquid_symbols(conn)
    if not syms:
        return []
    q_now, q_prev = quarter_ends(today, 2)
    rows = lambda sql, *p: conn.execute(sql, p).fetchall()
    fs = {(s, t): (a, ok) for s, t, a, ok in rows(
        "SELECT symbol, task, last_attempt, last_success FROM fetch_state WHERE market = 'IN'")}  # fmt: skip
    quote_fresh = {s for (s,) in rows(
        "SELECT DISTINCT symbol FROM fundamentals WHERE market = 'IN' AND as_of > %s "
        "AND (pe IS NOT NULL OR industry IS NOT NULL)", today - dt.timedelta(days=QUOTE_DAYS))}  # fmt: skip
    res = {s: (latest, n) for s, latest, n in rows(
        "SELECT symbol, max(period_end), count(DISTINCT period_end) FROM quarterly_results "
        "WHERE market = 'IN' GROUP BY symbol")}  # fmt: skip
    hold = {s: (latest, n) for s, latest, n in rows(
        "SELECT symbol, max(period_end), count(*) FROM shareholding WHERE market = 'IN' "
        "AND fii_pct IS NOT NULL GROUP BY symbol")}  # fmt: skip
    news = {s: t for s, t in rows(
        "SELECT symbol, max(published_at) FROM news_items WHERE market = 'IN' "
        "AND published_at > %s AND headline ~* %s GROUP BY symbol",
        dt.datetime.combine(q_prev, dt.time()), RESULT_NEWS.pattern)}  # fmt: skip
    pending = {(s, k) for s, k in rows(
        "SELECT symbol, kind FROM pending_files WHERE market = 'IN' AND done_at IS NULL")}  # fmt: skip
    now = dt.datetime.now(dt.UTC)
    recheck = dt.timedelta(days=RECHECK_DAYS)
    tasks: list[Task] = []
    for s in syms:

        def last(task, s=s):
            return fs.get((s, task), (None, None))

        # quote: monthly; never-seen stocks first
        a, ok = last("quote")
        if s not in quote_fresh and (a is None or now - a > dt.timedelta(hours=20)):
            tasks.append(Task(s, "quote", "never fetched" if ok is None else "older than 30 days",
                              20 if ok is None else 60))  # fmt: skip
        # results: one list request covers every quarter, so one task with the most urgent reason
        latest, n = res.get(s, (None, 0))
        a, ok = last("results")
        cands = []
        if (s, "results") not in pending:
            for q in (q_now, q_prev):
                if latest is not None and latest >= q:
                    break  # have it (and everything older)
                signal = news.get(s)
                if signal is not None and signal.date() >= q and (a is None or a < signal):
                    cands.append((10, f"results announced {signal:%d %b}"))
                elif today >= results_deadline(q) and (a is None or now - a > recheck):
                    cands.append((30, f"{q:%b %Y} quarter past its filing deadline"))
                elif today >= q + dt.timedelta(days=10) and (a is None or now - a > 2 * recheck):
                    cands.append((50, f"{q:%b %Y} quarter may be out"))
            if not cands and n < nf.RESULT_QUARTERS and ok is None and a is None:
                cands.append((40, "history backfill"))
        if cands:
            pr, why = min(cands)
            tasks.append(Task(s, "results", why, pr))
        # legacy summary (pre-2025 quarters): once, only when the filings gave too few quarters
        a, ok = last("legacy")
        listed = last("results")[1] is not None
        if listed and ok is None and n < nf.RESULT_QUARTERS and (a is None or now - a > recheck):
            tasks.append(Task(s, "legacy", "older quarters, once", 90))
        # shareholding: filed within 21 days of a quarter; look from day 7, at most weekly
        latest_h, nh = hold.get(s, (None, 0))
        a, ok = last("holdings")
        cands = []
        if (s, "holdings") not in pending:
            for q in (q_now, q_prev):
                if latest_h is not None and latest_h >= q:
                    break
                if today >= q + dt.timedelta(days=7) and (a is None or now - a > recheck):
                    cands.append((25 if q == q_prev else 35, f"{q:%b %Y} shareholding missing"))
            if not cands and nh < 2 and ok is None and a is None:
                cands.append((45, "history backfill"))
        if cands:
            pr, why = min(cands)
            tasks.append(Task(s, "holdings", why, pr))
    cut_res = quarter_ends(today, nf.RESULT_QUARTERS)[-1]
    cut_hold = quarter_ends(today, 3)[-1]  # latest quarter that may be filed, and the one before
    for f in rows(
        "SELECT url, symbol, kind, period_end, consolidated, period_start, filed_on, source, extra "
        "FROM pending_files WHERE market = 'IN' AND done_at IS NULL AND attempts < %s "
        "ORDER BY period_end DESC", MAX_FILE_ATTEMPTS):  # fmt: skip
        keys = (
            "url",
            "symbol",
            "kind",
            "period_end",
            "consolidated",
            "period_start",
            "filed_on",
            "source",
            "extra",
        )
        d = dict(zip(keys, f, strict=True))
        # files the marks need now (latest 5 quarters of results, 2 of shareholding) first;
        # older history fills in once everything current is in
        recent = d["period_end"] >= (cut_res if d["kind"] == "results" else cut_hold)
        tasks.append(Task(d["symbol"], "file", f"{d['kind']} {d['period_end']:%b %Y}"
                          + ("" if recent else " (history)"), 5 if recent else 95, d))  # fmt: skip
    tasks.sort(key=lambda t: (t.priority, t.symbol))
    return tasks


# ------------------------------------------------------------------ doing (requests)
def _get(client: NseClient, url: str, **kw):
    """One request; network silence or a refusal raises Failed (counts towards stopping)."""
    try:
        return client.get(url, **kw)
    except (NseStalled, NseForbidden) as e:
        raise Failed(str(e)) from e
    except RuntimeError as e:  # retries exhausted (5xx, empty bodies)
        raise Failed(str(e)) from e


def _queue(conn, sym, kind, items: list[dict], source: str) -> int:
    rows = [(f["xbrl"], "IN", sym, kind, f["period_end"], bool(f.get("consolidated", False)),
             f.get("period_start"), f.get("filed_on"), source, json.dumps(f.get("extra") or {}, default=str))
            for f in items if f.get("xbrl")]  # fmt: skip
    for r in rows:
        conn.execute(
            """INSERT INTO pending_files (url, market, symbol, kind, period_end, consolidated, period_start,
                 filed_on, source, extra) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (url) DO NOTHING""",
            r,
        )  # fmt: skip
    return len(rows)


def do_quote(conn, client, sym) -> str:
    r = _get(client, nf.QUOTE_URLS[0].format(s=quote(sym)), api=True, xhr=True,
             referer=nf.QUOTE_PAGE.format(s=quote(sym)))  # fmt: skip
    if r is None:
        return "not found"
    f = nf.parse_quote(r.json())
    if f["pe"] is None and not f["industry"]:
        return "no P/E or industry in the quote"
    upsert(conn, "fundamentals",
           ["market", "symbol", "as_of", "pe", "sector_pe", "eps_ttm", "shares_out", "sector",
            "industry", "basic_industry", "source"], ["market", "symbol", "as_of"],
           [("IN", sym, dt.date.today(), f["pe"], f["sector_pe"], f["eps_ttm"], f["shares_out"],
             f["sector"], f["industry"], f["basic_industry"], "nse_quote")])  # fmt: skip
    return "ok"


def do_results(conn, client, sym) -> str:
    r = _get(
        client,
        nf.INTEGRATED_URL.format(s=quote(sym)),
        api=True,
        xhr=True,
        referer=nf.INTEGRATED_PAGE,
    )
    fl = nf.parse_integrated_filings(r.json()) if r is not None else []
    if not fl:
        return "no integrated filings listed"
    have = {(d, c) for d, c in conn.execute(
        "SELECT period_end, consolidated FROM quarterly_results WHERE market = 'IN' AND symbol = %s "
        "AND source IN ('nse_xbrl', 'nse_integrated') AND net_profit IS NOT NULL AND net_profit <> 0",
        (sym,))}  # fmt: skip  (a stored 0 is read again: older parser bug)
    flavour = any(f["consolidated"] for f in fl if f["period_end"] == fl[0]["period_end"])
    want = [f for f in fl if f["consolidated"] == flavour][: nf.RESULT_QUARTERS + 3]
    n = _queue(
        conn,
        sym,
        "results",
        [f for f in want if (f["period_end"], flavour) not in have],
        "nse_integrated",
    )
    return f"{n} new quarter file(s) queued"


def do_legacy(conn, client, sym) -> str:
    r = _get(client, nf.RESULTS_URL.format(s=quote(sym)), api=True, xhr=True)
    rows = nf.parse_results(r.json()) if r is not None else []
    known = {(d, c) for d, c in conn.execute(
        "SELECT period_end, consolidated FROM quarterly_results WHERE market = 'IN' AND symbol = %s", (sym,))}  # fmt: skip
    new = [x for x in rows if (x["period_end"], x["consolidated"]) not in known]
    if new:
        upsert(conn, "quarterly_results",
               ["market", "symbol", "period_end", "consolidated", "period_start", "revenue", "net_profit",
                "eps", "available_on", "source"], ["market", "symbol", "period_end", "consolidated"],
               [("IN", sym, x["period_end"], x["consolidated"], x["period_start"], x["revenue"],
                 x["net_profit"], x["eps"], x["available_on"], "nse_results") for x in new])  # fmt: skip
    return f"{len(new)} older quarter(s) stored"


def do_holdings(conn, client, sym) -> str:
    r = _get(client, nf.HOLDINGS_URL.format(s=quote(sym)), api=True, xhr=True)
    filings = nf.parse_holdings_master(r.json()) if r is not None else []
    have = {d for (d,) in conn.execute(
        "SELECT period_end FROM shareholding WHERE market = 'IN' AND symbol = %s AND fii_pct IS NOT NULL", (sym,))}  # fmt: skip
    todo = [f for f in filings[:HOLDINGS_HISTORY] if f["period_end"] not in have]
    for f in todo:  # promoter / public now; FII / DII when the file is read
        upsert(conn, "shareholding",
               ["market", "symbol", "period_end", "promoter_pct", "public_pct", "filed_on", "source"],
               ["market", "symbol", "period_end"],
               [("IN", sym, f["period_end"], f["promoter_pct"], f["public_pct"], f["filed_on"], "nse_shp")])  # fmt: skip
    n = _queue(conn, sym, "holdings", todo, "nse_shp")
    return f"{n} shareholding file(s) queued"


def do_file(conn, client, f: dict) -> str:
    x = _get(client, f["url"])
    if x is None:
        raise ValueError("file not found (404)")
    if f["kind"] == "results":
        q = nf.parse_results_xbrl(x.content, f["period_end"])
        if q.get("revenue") is None and q.get("net_profit") is None:
            raise ValueError("no revenue or profit in the file")
        avail = f["filed_on"] or results_deadline(f["period_end"])
        upsert(conn, "quarterly_results",
               ["market", "symbol", "period_end", "consolidated", "period_start", "revenue", "net_profit",
                "eps", "available_on", "source", *nf.QUALITY_COLS], ["market", "symbol", "period_end", "consolidated"],
               [("IN", f["symbol"], f["period_end"], f["consolidated"], q.get("period_start") or f["period_start"],
                 q.get("revenue"), q.get("net_profit"), q.get("eps"), avail, f["source"], *nf.quality_values(q))])  # fmt: skip
        return "results stored"
    cats = nf.parse_shareholding_xbrl(x.content)
    if cats.get("fii_pct") is None and cats.get("dii_pct") is None:
        raise ValueError("no FII/DII categories in the file")
    conn.execute(
        """UPDATE shareholding SET fii_pct = %s, dii_pct = %s, mf_pct = %s,
             promoter_pct = coalesce(%s, promoter_pct) WHERE market = 'IN' AND symbol = %s AND period_end = %s""",
        (cats.get("fii_pct"), cats.get("dii_pct"), cats.get("mf_pct"), cats.get("promoter_pct"),
         f["symbol"], f["period_end"]),
    )  # fmt: skip
    return "shareholding stored"


DO = {"quote": do_quote, "results": do_results, "legacy": do_legacy, "holdings": do_holdings}


def busy(conn) -> bool:
    """True while the daily India job is collecting (don't add to its NSE traffic)."""
    return bool(conn.execute(
        "SELECT 1 FROM ingest_runs WHERE collector IN ('nse_eod', 'nse_index', 'nse_fii_dii', "
        "'nse_corp_actions', 'news_in', 'nse_nifty100') "
        "AND finished_at IS NULL AND started_at > now() - interval '90 minutes' LIMIT 1").fetchone())  # fmt: skip


def run_slice(conn: psycopg.Connection, client: NseClient | None = None, budget: int = BUDGET,
              today: dt.date | None = None, symbols: list[str] | None = None) -> dict:  # fmt: skip
    """Do up to `budget` requests of due work. Returns what happened."""
    st = state(conn)
    if st["paused"]:
        return {"status": "paused", "reason": st["reason"]}
    if busy(conn):
        return {"status": "skipped", "reason": "daily India job is running"}
    tasks = plan(conn, today, symbols)
    out = {"status": "ok", "due": len(tasks), "requests": 0, "done": 0, "failed": 0, "results": {}}
    if not tasks:
        _save_state(
            conn, failed_runs=0, last_run=dt.datetime.now(dt.UTC), last_message="nothing due"
        )
        return out | {"status": "idle"}
    client = client or NseClient(delay=DELAY, jitter=0.4, retries=2)
    streak, ended_by = 0, None
    with runlog.track(conn, "nse_fundamentals", today or dt.date.today()) as run:
        for t in tasks:
            if out["requests"] >= budget:
                break
            out["requests"] += 1
            try:
                if t.kind == "file":
                    msg = do_file(conn, client, t.file)
                    conn.execute("UPDATE pending_files SET done_at = now(), attempts = attempts + 1, "
                                 "last_error = NULL WHERE url = %s", (t.file["url"],))  # fmt: skip
                else:
                    msg = DO[t.kind](conn, client, t.symbol)
                    _mark(conn, t.symbol, t.kind, True)
                conn.commit()
                streak = 0
                out["done"] += 1
                key = f"{t.kind}: " + re.sub(r"^\d+ ", "", msg)
                out["results"][key] = out["results"].get(key, 0) + 1
            except Failed as e:
                conn.rollback()
                streak += 1
                out["failed"] += 1
                if t.kind == "file":
                    conn.execute("UPDATE pending_files SET attempts = attempts + 1, last_error = %s "
                                 "WHERE url = %s", (str(e)[:300], t.file["url"]))  # fmt: skip
                else:
                    _mark(conn, t.symbol, t.kind, False, str(e)[:300])
                conn.commit()
                log.warning("%s %s: %s", t.kind, t.symbol, e)
                if streak >= FAILS_PER_SLICE:
                    ended_by = f"NSE didn't answer or refused {streak} requests in a row ({e})"
                    break
            except Exception as e:  # noqa: BLE001 — bad payloads: record, move on (not NSE blocking)
                conn.rollback()
                if t.kind == "file":
                    conn.execute("UPDATE pending_files SET attempts = attempts + 1, last_error = %s "
                                 "WHERE url = %s", (f"{type(e).__name__}: {e}"[:300], t.file["url"]))  # fmt: skip
                else:
                    _mark(conn, t.symbol, t.kind, False, f"{type(e).__name__}: {e}"[:300])
                conn.commit()
                log.info("%s %s: %s", t.kind, t.symbol, e)
        remaining = max(0, len(tasks) - out["requests"])
        msg = (f"{out['done']} done, {out['failed']} failed of {out['requests']} requests; "
               f"{remaining} tasks still due" + (f". Stopped: {ended_by}" if ended_by else ""))  # fmt: skip
        run.rows = out["done"]
        run.message = msg
    failed_runs = (st["failed_runs"] + 1) if ended_by else 0
    paused = failed_runs >= FAILED_SLICES_TO_PAUSE
    reason = f"paused after {failed_runs} blocked runs in a row: {ended_by}" if paused else None
    _save_state(conn, failed_runs=failed_runs, paused=paused, reason=reason,
                last_run=dt.datetime.now(dt.UTC), last_message=msg)  # fmt: skip
    if paused:
        notify.send("⏸ Jineeei India fundamentals paused: NSE blocked two runs in a row. It resumes "
                    "with `jineeei fundamentals-trickle --resume` (or Data page → Resume fundamentals). "
                    f"Last error: {ended_by}"[:900])  # fmt: skip
    return out | {"status": "paused" if paused else ("failed" if ended_by else "ok"), "remaining": remaining,
                  "message": msg}  # fmt: skip


# ------------------------------------------------------------------ status
def status(conn, today: dt.date | None = None) -> dict:
    """What is stored, what is due and why — no requests."""
    today = today or dt.date.today()
    syms = nf.liquid_symbols(conn)
    tasks = plan(conn, today, syms)
    by_kind: dict[str, int] = {}
    reasons: dict[str, int] = {}
    for t in tasks:
        by_kind[t.kind] = by_kind.get(t.kind, 0) + 1
        key = re.sub(r"announced \d{1,2} \w{3}", "announced", t.reason)
        if t.kind == "file":
            key = re.sub(r" \w{3} \d{4}", "", t.reason)  # "results", "holdings (history)"
        reasons[f"{t.kind}: {key}"] = reasons.get(f"{t.kind}: {key}", 0) + 1
    q_now, q_prev = quarter_ends(today, 2)
    one = lambda sql, *p: conn.execute(sql, p).fetchone()[0]
    stored = {
        "symbols": len(syms),
        "quote_30d": one("SELECT count(DISTINCT symbol) FROM fundamentals WHERE market = 'IN' AND as_of > %s",
                         today - dt.timedelta(days=QUOTE_DAYS)),
        "results_latest_q": one("SELECT count(DISTINCT symbol) FROM quarterly_results WHERE market = 'IN' "
                                "AND period_end >= %s", q_prev),
        "holdings_latest_q": one("SELECT count(DISTINCT symbol) FROM shareholding WHERE market = 'IN' "
                                 "AND fii_pct IS NOT NULL AND period_end >= %s", q_prev),
        "pending_files": one("SELECT count(*) FROM pending_files WHERE market = 'IN' AND done_at IS NULL "
                             "AND attempts < %s", MAX_FILE_ATTEMPTS),
        "failed_files": one("SELECT count(*) FROM pending_files WHERE market = 'IN' AND done_at IS NULL "
                            "AND attempts >= %s", MAX_FILE_ATTEMPTS),
    }  # fmt: skip
    per_slice = BUDGET
    return {"state": state(conn), "stored": stored, "due": by_kind, "reasons": reasons,
            "quarters": [q_now.isoformat(), q_prev.isoformat()], "due_total": len(tasks),
            "slices_needed": -(-len(tasks) // per_slice)}  # fmt: skip


def status_text(s: dict) -> str:
    st, k = s["state"], s["stored"]
    lines = [
        f"India fundamentals ({k['symbols']} liquid stocks) — "
        + ("PAUSED: " + (st["reason"] or "") if st["paused"] else f"running (failed runs in a row: {st['failed_runs']})"),
        f"  last run: {st['last_run'] or 'never'} — {st['last_message'] or ''}",
        (f"  stored: quote within 30 days {k['quote_30d']}, results for {s['quarters'][1]}+ "
         f"{k['results_latest_q']}, FII/DII for {s['quarters'][1]}+ {k['holdings_latest_q']}"),
        f"  files waiting {k['pending_files']} (given up after {MAX_FILE_ATTEMPTS} tries: {k['failed_files']})",
        f"  due now: {s['due_total']} requests (~{s['slices_needed']} slices of {BUDGET}, one every 15 min)",
    ]  # fmt: skip
    lines += [f"    {n:5d}  {r}" for r, n in sorted(s["reasons"].items(), key=lambda x: -x[1])[:12]]
    return "\n".join(lines)
