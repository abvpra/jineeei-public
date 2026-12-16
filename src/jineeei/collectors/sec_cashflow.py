"""US quarterly cash flow from SEC EDGAR company facts (free; same SEC_USER_AGENT as sec_fundamentals).

A 10-Q reports cash flow only year to date (3, 6 and 9 months) and the 10-K the whole year, so a quarter is
the difference of two year-to-date figures: Q1 as filed, Q2 = 6m - 3m, Q3 = 9m - 6m, Q4 = year - 9m.
Point in time: each period uses the figure as first filed (a later restatement is ignored) and a quarter is
available on the later of the two filing dates it was derived from.

  ocf    net cash provided by operating activities
  capex  payments to acquire property, plant and equipment (a positive number: money going out)
  fcf    ocf - capex
"""

from __future__ import annotations

import datetime as dt
import logging

import psycopg

from .. import runlog
from ..db import upsert
from .sec_fundamentals import SecClient

log = logging.getLogger(__name__)

COMPANYFACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
OCF_TAGS = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
CAPEX_TAGS = ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements")  # fmt: skip
FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT")
KEEP_QUARTERS = 12
REFRESH_DAYS = 6  # the whole market is fetched at most this often


def _d(x) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(x)[:10])
    except ValueError:
        return None


def derive_quarters(entries: list[dict]) -> list[dict]:
    """Quarterly values from SEC fact entries ({start, end, val, filed, form}) of one cumulative-flow tag.
    Returns [{period_start, period_end, val, filed}] oldest first. Uses the first-filed value of each period."""
    first: dict[tuple[dt.date, dt.date], tuple[float, dt.date]] = {}
    for e in entries:
        if e.get("form") not in FORMS or e.get("val") is None:
            continue
        a, b, f = _d(e.get("start")), _d(e.get("end")), _d(e.get("filed"))
        if not (a and b and f) or b <= a:
            continue
        cur = first.get((a, b))
        if cur is None or f < cur[1]:
            first[(a, b)] = (float(e["val"]), f)
    out: dict[dt.date, dict] = {}
    # standalone three-month periods, when a company reports them
    for (a, b), (v, f) in first.items():
        if 80 <= (b - a).days <= 100:
            out[b] = {"period_start": a, "period_end": b, "val": v, "filed": f}
    # cumulative periods that share a start date (the fiscal year's first day)
    by_start: dict[dt.date, dict[str, tuple[dt.date, float, dt.date]]] = {}
    for (a, b), (v, f) in first.items():
        d = (b - a).days
        kind = (
            "H" if 170 <= d <= 195 else "N" if 260 <= d <= 285 else "Y" if 350 <= d <= 380 else None
        )
        if kind is None and 80 <= d <= 100:
            kind = "Q"
        if kind:
            by_start.setdefault(a, {})[kind] = (b, v, f)
    for a, k in by_start.items():
        chain = [("Q", None), ("H", "Q"), ("N", "H"), ("Y", "N")]
        for cur, prev in chain:
            if cur not in k or (prev is not None and prev not in k):
                continue
            b, v, f = k[cur]
            if b in out:
                continue
            if prev is None:
                out[b] = {"period_start": a, "period_end": b, "val": v, "filed": f}
            else:
                pb, pv, pf = k[prev]
                out[b] = {
                    "period_start": pb + dt.timedelta(days=1),
                    "period_end": b,
                    "val": v - pv,
                    "filed": max(f, pf),
                }
    return [out[b] for b in sorted(out)]


def _entries(facts: dict, tags) -> tuple[str | None, list[dict]]:
    """The first tag (in priority order) that has data, with its USD entries."""
    us = (facts.get("facts") or {}).get("us-gaap") or {}
    best = None
    for t in tags:
        e = (us.get(t) or {}).get("units", {}).get("USD") or []
        if e and (
            best is None
            or max(x.get("end", "") for x in e) > max(x.get("end", "") for x in best[1])
        ):
            best = (t, e)  # the tag with the most recent data wins; priority order breaks ties
    return best if best else (None, [])


def quarters_from_facts(facts: dict) -> list[dict]:
    """[{period_start, period_end, ocf, capex, fcf, available_on}] for the last KEEP_QUARTERS quarters."""
    _, oe = _entries(facts, OCF_TAGS)
    _, ce = _entries(facts, CAPEX_TAGS)
    ocf = {q["period_end"]: q for q in derive_quarters(oe)}
    cap = {q["period_end"]: q for q in derive_quarters(ce)}
    rows = []
    for end in sorted(ocf):
        o, c = ocf[end], cap.get(end)
        filed = max(o["filed"], c["filed"]) if c else o["filed"]
        rows.append({"period_start": o["period_start"], "period_end": end, "ocf": o["val"],
                     "capex": c["val"] if c else None, "fcf": o["val"] - c["val"] if c else None,
                     "available_on": filed})  # fmt: skip
    return rows[-KEEP_QUARTERS:]


def collect(conn: psycopg.Connection, client: SecClient, force: bool = False) -> dict:
    today = dt.date.today()
    if not force:
        last = conn.execute(
            "SELECT max(ingested_at) FROM quarterly_cashflow WHERE market = 'US'"
        ).fetchone()[0]
        if last is not None and (dt.datetime.now(last.tzinfo) - last).days < REFRESH_DAYS:
            return {
                "skipped": f"fetched {last:%d %b}; again after {REFRESH_DAYS} days (use --force)"
            }
    with runlog.track(conn, "sec_cashflow", today) as run:
        tick = client.get("https://www.sec.gov/files/company_tickers.json") or {}
        cik_of = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in tick.values()}
        members = [
            r[0]
            for r in conn.execute("SELECT symbol FROM v_universe_latest WHERE universe = 'US_LIQ'")
        ]
        rows, found = [], 0
        for sym in members:
            cik = cik_of.get(sym)
            if cik is None:
                continue
            try:
                facts = client.get(COMPANYFACTS.format(cik=cik))
            except RuntimeError as e:
                log.warning("cash flow %s: %s", sym, e)
                continue
            qs = quarters_from_facts(facts or {})
            found += bool(qs)
            rows += [("US", sym, q["period_end"], q["period_start"], q["ocf"], q["capex"], q["fcf"], q["available_on"], "sec_facts")
                     for q in qs]  # fmt: skip
        n = upsert(conn, "quarterly_cashflow",
                   ["market", "symbol", "period_end", "period_start", "ocf", "capex", "fcf", "available_on", "source"],
                   ["market", "symbol", "period_end"], rows)  # fmt: skip
        run.rows = n
        run.message = (
            f"{len(members)} US_LIQ symbols, {found} with cash-flow facts, {n} quarter rows"
        )
    return {"symbols": found, "rows": n}
