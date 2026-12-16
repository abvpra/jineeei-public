"""US fundamentals from SEC EDGAR (free; needs a contact User-Agent, SEC_USER_AGENT in .env).

  frames API      one call returns one figure (e.g. diluted EPS) for every filer for one
                  calendar quarter, so a few dozen calls cover the whole market
  submissions     each company's SIC industry code (fetched once per company, then kept)

Quarterly revenue and net income come from 10-Q quarters; the fourth quarter is derived as
the annual figure minus the first three. Trailing EPS = sum of the last four quarters.

The frames API is calendar-aligned: a company whose fiscal year does not end in December (Apple, Visa, Costco, Micron, Qualcomm, Disney: September
or August) has no "CY" annual figure, so its fourth quarter was never derived and its latest quarter stayed a quarter old. For every company
still short after the frames pass, `company_facts` reads that company's own facts (`companyfacts` API: start / end / form per figure) and
derives the fourth quarter by DATES (the annual period minus the three quarters inside it), whatever the fiscal year.

Foreign private issuers (TSMC, ASML, Alibaba, SK hynix ADR) file 20-F / 40-F with a 6-K for interim news, mostly not in XBRL. Their annual figures
(IFRS or US GAAP) go to `annual_results`; quarter-length figures are stored when the filings carry them in USD; otherwise they are marked
"foreign filer: annual only" in `sec_filers` and are not counted against the quarterly coverage.
"""

from __future__ import annotations

import datetime as dt
import logging
import time

import psycopg
import requests

from .. import netpolicy, runlog
from ..db import upsert
from ..research import sic as sic_names

log = logging.getLogger(__name__)

FRAMES = "https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/{unit}/{period}.json"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
COMPANYFACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
# the tags tried per figure, per taxonomy, in order: (tag, field) read from `facts[taxonomy][tag]["units"][unit]`
FACT_TAGS = {
    "us-gaap": {
        "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "RevenuesNetOfInterestExpense"],
        "net_profit": ["NetIncomeLoss", "ProfitLoss"],
        "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    },
    "ifrs-full": {
        "revenue": ["Revenue", "RevenueFromContractsWithCustomers"],
        "net_profit": ["ProfitLossAttributableToOwnersOfParent", "ProfitLoss"],
        "eps": ["DilutedEarningsLossPerShare", "BasicEarningsLossPerShare"],
    },
}
ANNUAL_FORMS = {"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"}
QUARTER_FORMS = {"10-Q", "10-Q/A", "6-K", "6-K/A"}
FOREIGN_FORMS = {"20-F", "20-F/A", "40-F", "40-F/A", "6-K", "6-K/A"}
FALLBACK_MAX = 150  # companies read through `companyfacts` per run (each answer is a few MB; the rest is read the next run)
STALE_AFTER_DAYS = 130  # a company whose newest quarter ended longer ago than this (one quarter + the filing lag) is short
CONCEPTS = {
    "revenue": [("Revenues", "USD"), ("RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
                ("SalesRevenueNet", "USD"), ("RevenuesNetOfInterestExpense", "USD")],  # the last one: banks (Citigroup)
    "net_profit": [("NetIncomeLoss", "USD")],
    "eps": [("EarningsPerShareDiluted", "USD-per-shares"), ("EarningsPerShareBasic", "USD-per-shares")],
}  # fmt: skip


class SecClient:
    """SEC EDGAR client: a contact User-Agent (required), at most ~6 requests a second (the SEC allows 10 and blocks an IP that goes over, for
    about ten minutes), DNS / connection errors retried under the shared policy (netpolicy), and a long pause after a 403 / 429 (the SEC's own
    "slow down" answers) before trying again."""

    BLOCK_PAUSE = 30.0  # seconds, times the attempt number, after a 403 / 429

    def __init__(self, user_agent: str, min_interval: float = 0.15, sleep=time.sleep, policy: netpolicy.Policy = netpolicy.DEFAULT):
        if not user_agent or "@" not in user_agent:
            raise RuntimeError(
                "SEC_USER_AGENT is not set. The SEC requires a contact: add a line like "
                "SEC_USER_AGENT=Jineeei research your-email@example.com to /opt/jineeei/.env"
            )
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval, self._last = min_interval, 0.0
        self._sleep, self.policy = sleep, policy

    def get(self, url: str):
        for attempt in range(1, 5):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            try:
                r = netpolicy.get(self.s, url, timeout=60, policy=self.policy, sleep=self._sleep)
            except netpolicy.NetworkDown as e:
                raise RuntimeError(f"SEC request failed: {url}: {e}") from e
            except requests.RequestException as e:
                log.warning("SEC %s failed (%s), attempt %d", url, e, attempt)
                self._sleep(2**attempt)
                continue
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.json()
            log.warning("SEC %s -> HTTP %d, attempt %d", url, r.status_code, attempt)
            self._sleep(self.BLOCK_PAUSE * attempt if r.status_code in (403, 429) else 2**attempt)
        raise RuntimeError(f"SEC request failed: {url}")


def quarters_back(today: dt.date, n: int) -> list[tuple[int, int]]:
    """The last n completed calendar quarters, newest first: [(year, q)]."""
    y, q = today.year, (today.month - 1) // 3  # current quarter is incomplete
    out = []
    for _ in range(n):
        if q == 0:
            y, q = y - 1, 4
        out.append((y, q))
        q -= 1
    return out


def frame(client: SecClient, field: str, period: str) -> dict[int, dict]:
    """{cik: {"val", "end", "start"}} for one figure and period, trying each concept."""
    out: dict[int, dict] = {}
    for tag, unit in CONCEPTS[field]:
        j = client.get(FRAMES.format(tag=tag, unit=unit, period=period))
        for d in (j or {}).get("data", []):
            cik = int(d.get("cik", 0))
            if cik and cik not in out and d.get("val") is not None:
                out[cik] = {"val": float(d["val"]), "end": d.get("end"), "start": d.get("start")}
    return out


def build_quarters(q: dict[tuple[int, int], dict], annual: dict[int, dict]) -> dict:
    """Fill Q4 = annual - Q1 - Q2 - Q3 where the quarter itself wasn't reported."""
    for y, a in annual.items():
        parts = [q.get((y, i)) for i in (1, 2, 3)]
        if (y, 4) not in q and a is not None and all(p is not None for p in parts):
            # the fiscal year's own last day (MongoDB's year ends 31 January), not 31 December; it starts the day after the third quarter ends
            end = a.get("end") or f"{y}-12-31"
            q3 = parts[2].get("end")
            start = (dt.date.fromisoformat(q3) + dt.timedelta(days=1)).isoformat() if q3 else f"{y}-10-01"
            q[(y, 4)] = {"val": a["val"] - sum(p["val"] for p in parts), "end": end, "start": start, "derived": True}
    return q


def _date(v) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def quarter_rows(sym: str, series: dict[str, dict], keys) -> list[tuple]:
    """quarterly_results rows of one company. The period is the company's own fiscal quarter as the SEC reports it (its `end` and `start`), so
    a January year-end shows Apr / Jul / Oct / Jan quarters; the (year, q) key is only the calendar frame the figure came from."""
    rows = []
    for key in keys:
        y, qn = key
        got = [series[f].get(key) or {} for f in CONCEPTS]
        end = next((d for d in (_date(g.get("end")) for g in got) if d), None) or dt.date(y, qn * 3, 31 if qn in (1, 4) else 30)
        start = next((d for d in (_date(g.get("start")) for g in got) if d), None) or dt.date(y, qn * 3 - 2, 1)
        rev, np_, eps = (g.get("val") for g in got)
        rows.append(("US", sym, end, False, start, rev, np_, eps, end + dt.timedelta(days=75 if qn == 4 else 45), "sec_frames"))
    return rows


# 8 quarters are shown on the Stock page; the oldest of them needs the same quarter a year earlier for its y/y (8 + 4) and one more for its q/q margin
DEFAULT_QUARTERS = 13


def collect(conn: psycopg.Connection, client: SecClient, n_quarters: int = DEFAULT_QUARTERS) -> dict:
    today = dt.date.today()
    from . import us_reference

    with runlog.track(conn, "sec_fundamentals", today) as run:
        us_reference.reclassify_non_common(conn)  # ETNs / funds out of the stock lists before the coverage is counted
        tick = client.get(TICKERS) or {}
        cik_of = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in tick.values()}
        members = [r[0] for r in conn.execute(
            "SELECT v.symbol FROM v_universe_latest v JOIN instruments i ON i.market = 'US' AND i.symbol = v.symbol "
            "WHERE v.universe = 'US_LIQ' AND i.asset_type = 'Stock'")]  # fmt: skip
        ciks = {s: cik_of[s] for s in members if s in cik_of}
        qs = quarters_back(today, n_quarters)
        years = sorted({y for y, _ in qs})
        data: dict[str, dict[int, dict]] = {}
        for field in CONCEPTS:
            per_cik: dict[int, dict] = {}
            for y, qn in qs:
                for cik, v in frame(client, field, f"CY{y}Q{qn}").items():
                    per_cik.setdefault(cik, {})[(y, qn)] = v
            for y in years:
                for cik, v in frame(client, field, f"CY{y}").items():
                    per_cik.setdefault(cik, {}).setdefault("annual", {})[y] = v
            data[field] = per_cik
        rows, funds = [], []
        for sym, cik in ciks.items():
            series = {}
            for field in CONCEPTS:
                d = dict(data[field].get(cik, {}))
                annual = d.pop("annual", {})
                series[field] = build_quarters(d, annual)
            rows += quarter_rows(sym, series, sorted(set().union(*[set(series[f]) for f in CONCEPTS]), reverse=True))
            last4 = [series["eps"].get(k, {}).get("val") for k in qs[:4]]
            eps_ttm = sum(last4) if all(v is not None for v in last4) else None
            funds.append(
                ("US", sym, today, None, None, eps_ttm, None, None, None, None, "sec_frames")
            )
        n = upsert(conn, "quarterly_results",
                   ["market", "symbol", "period_end", "consolidated", "period_start", "revenue",
                    "net_profit", "eps", "available_on", "source"],
                   ["market", "symbol", "period_end", "consolidated"], rows)  # fmt: skip
        _drop_calendar_dated(conn, rows)
        by_sym: dict[str, list[tuple]] = {}
        for r in rows:
            by_sym.setdefault(r[1], []).append(r)
        short = [s_ for s_ in ciks if is_stale(by_sym.get(s_, []), today)]
        fb = fallback(conn, client, {s_: ciks[s_] for s_ in short}, today)
        _industries(conn, client, ciks, funds)
        sic_names.fix_stored(conn)  # rows stored before sector names: "SIC 73" -> "Information Technology"
        upsert(conn, "fundamentals",
               ["market", "symbol", "as_of", "pe", "sector_pe", "eps_ttm", "shares_out", "sector",
                "industry", "basic_industry", "source"],
               ["market", "symbol", "as_of"], funds)  # fmt: skip
        run.rows = n
        run.message = (f"{len(members)} US_LIQ symbols, {len(ciks)} matched to SEC filers, "
                       f"{n} quarter rows, TTM EPS for {sum(f[5] is not None for f in funds)}; "
                       f"{fb['read']} read through company facts ({fb['foreign']} foreign filers, {fb['quarters']} quarter rows, {fb['left']} left for the next run)")  # fmt: skip
    return {"symbols": len(ciks), "rows": n, "company_facts": fb}


def fallback(conn: psycopg.Connection, client: SecClient, short: dict[str, int], today: dt.date, limit: int = FALLBACK_MAX) -> dict:
    """The companies the frames pass left short, read one by one (at most `limit` a run, those checked longest ago first). One failing company
    never stops the rest."""
    checked = dict(conn.execute("SELECT symbol, checked_on FROM sec_filers WHERE symbol = ANY(%s)", (list(short),)).fetchall())
    order = sorted(short, key=lambda s_: (checked.get(s_) or dt.date.min, s_))
    out = {"read": 0, "foreign": 0, "quarters": 0, "failed": [], "left": 0}
    for sym in order:
        if out["read"] >= limit:
            break
        if checked.get(sym) == today:
            continue  # already read today (a second run the same day)
        try:
            r = company_facts(conn, client, sym, short[sym], today)
        except Exception as e:  # noqa: BLE001
            conn.rollback()
            out["failed"].append(f"{sym}: {type(e).__name__}")
            log.warning("sec company facts %s failed: %s", sym, e)
            continue
        out["read"] += 1
        out["foreign"] += r["kind"] == "foreign"
        out["quarters"] += r["quarters"]
    out["left"] = max(0, len([s_ for s_ in short if checked.get(s_) != today]) - out["read"] - len(out["failed"]))
    return out


# ------------------------------------------------------------------ company facts (any fiscal year; foreign filers)
def _dur(start: str | None, end: str | None) -> int | None:
    a, b = _date(start), _date(end)
    return None if a is None or b is None else (b - a).days


def parse_companyfacts(j: dict | None) -> dict:
    """What one company's `companyfacts` answer holds, as {"quarters": {end: {...}}, "annual": {end: {...}}, "forms": set, "taxonomy": str}.

    A figure is a QUARTER when its period is 75-110 days (a 10-Q also reports 6- and 9-month year-to-date totals: those are skipped), ANNUAL when
    it is 340-380 days. Where a period was reported more than once (the 10-K and a later 10-K/A), the newest filing wins. The taxonomy is the
    one that has the most figures (`us-gaap` for domestic filers, `ifrs-full` for many foreign ones)."""
    out = {"quarters": {}, "annual": {}, "forms": set(), "taxonomy": None, "currency": None}
    facts = (j or {}).get("facts") or {}
    best, n_best = None, 0
    for tax in FACT_TAGS:
        n = sum(len(v.get("units", {}).get(u, [])) for v in (facts.get(tax) or {}).values() for u in v.get("units", {}))
        if n > n_best:
            best, n_best = tax, n
    if best is None:
        return out
    out["taxonomy"] = best
    for field, tags in FACT_TAGS[best].items():
        for tag in tags:
            node = (facts.get(best) or {}).get(tag)
            if not node:
                continue
            for unit, items in node.get("units", {}).items():
                if field == "eps" and "shares" not in unit.lower():
                    continue  # EPS is "<currency>/shares" (USD/shares, TWD/shares)
                if field != "eps" and len(unit) != 3:
                    continue  # a currency code
                for it in items:
                    form, d = it.get("form"), _dur(it.get("start"), it.get("end"))
                    if d is None or it.get("val") is None or not it.get("end"):
                        continue
                    out["forms"].add(form)
                    kind = "quarters" if 75 <= d <= 110 else "annual" if 340 <= d <= 380 else None
                    if kind is None or (kind == "annual" and form not in ANNUAL_FORMS) or (kind == "quarters" and form not in QUARTER_FORMS):
                        continue
                    row = out[kind].setdefault(it["end"], {"start": it.get("start"), "end": it["end"], "filed": {}, "currency": unit.split("/")[0]})
                    cur = row.get(field)
                    # the first tag that has the figure wins; within it, the newest filing
                    if cur is None or (cur["tag"] == tag and (it.get("filed") or "") > (cur["filed"] or "")):
                        row[field] = {"val": float(it["val"]), "tag": tag, "filed": it.get("filed")}
                    row["filed"][form] = max(row["filed"].get(form, ""), it.get("filed") or "")
    cur = {r["currency"] for r in out["annual"].values()} | {r["currency"] for r in out["quarters"].values()}
    out["currency"] = "USD" if "USD" in cur else (min(cur) if cur else None)
    return out


def derive_q4(quarters: dict[str, dict], annual: dict[str, dict]) -> dict[str, dict]:
    """Fourth quarters by DATES: for every annual period, the three quarters that lie inside it, and the annual figure minus their sum, as the quarter from the
    day after the third ends to the year end. A fiscal year with a reported fourth quarter (a 6-K or a 10-Q-style filing) is left alone. Needs all three
    quarters for a figure; EPS is derived the same way (the sum of the quarters' EPS is an approximation, as before)."""
    out = {}
    for end, a in annual.items():
        a0, a1 = _date(a["start"]), _date(end)
        inside = sorted((q for q in quarters.values() if _date(q["start"]) and a0 and a1 and _date(q["start"]) >= a0 - dt.timedelta(days=5) and _date(q["end"]) <= a1), key=lambda q: q["end"])
        if len(inside) < 3 or any(abs((_date(q["end"]) - a1).days) <= 10 for q in inside):
            continue  # fewer than three quarters, or the fourth was reported itself
        three = inside[:3]
        row = {"start": (_date(three[-1]["end"]) + dt.timedelta(days=1)).isoformat(), "end": end, "filed": a["filed"], "currency": a["currency"], "derived": True}
        for f in ("revenue", "net_profit", "eps"):
            if a.get(f) and all(q.get(f) for q in three):
                row[f] = {"val": a[f]["val"] - sum(q[f]["val"] for q in three), "tag": a[f]["tag"], "filed": a[f]["filed"]}
        if any(row.get(f) for f in ("revenue", "net_profit", "eps")):
            out[end] = row
    return out


def filer_kind(forms: set[str | None]) -> str:
    """'foreign' when the company files 20-F / 40-F / 6-K and no 10-K / 10-Q; 'domestic' when it files 10-K / 10-Q; else 'unknown'."""
    f = {x for x in forms if x}
    if f & {"10-K", "10-Q", "10-K/A", "10-Q/A"}:
        return "domestic"
    return "foreign" if f & FOREIGN_FORMS else "unknown"


def fact_rows(sym: str, p: dict, today: dt.date) -> tuple[list[tuple], list[tuple]]:
    """(quarterly_results rows, annual_results rows) from a parsed `companyfacts`. Quarters only in USD (the table is dollars); annual in the filer's own currency."""
    q = dict(p["quarters"])
    q.update(derive_q4(p["quarters"], p["annual"]))
    qrows, arows = [], []
    for end, r in sorted(q.items()):
        if r["currency"] != "USD":
            continue
        e = _date(end)
        filed = max([_date(v) for v in r["filed"].values() if _date(v)] or [None], key=lambda d: d or dt.date.min)
        avail = filed or e + dt.timedelta(days=75 if r.get("derived") else 45)
        qrows.append(("US", sym, e, False, _date(r["start"]), (r.get("revenue") or {}).get("val"), (r.get("net_profit") or {}).get("val"),
                      (r.get("eps") or {}).get("val"), min(avail, today), "sec_facts"))  # fmt: skip
    for end, r in sorted(p["annual"].items()):
        e = _date(end)
        form = next(iter(sorted(r["filed"])), None)
        filed = _date(r["filed"].get(form)) if form else None
        arows.append(("US", sym, e, _date(r["start"]), (r.get("revenue") or {}).get("val"), (r.get("net_profit") or {}).get("val"), (r.get("eps") or {}).get("val"),
                      r["currency"], form, filed or e + dt.timedelta(days=75), "sec_facts"))  # fmt: skip
    return qrows, arows


def is_stale(rows: list[tuple], today: dt.date) -> bool:
    """True when none of a company's quarterly rows ends within STALE_AFTER_DAYS of today."""
    return not any(r[2] >= today - dt.timedelta(days=STALE_AFTER_DAYS) for r in rows)


def company_facts(conn: psycopg.Connection, client: SecClient, sym: str, cik: int, today: dt.date) -> dict:
    """Reads one company's own facts, stores the quarters (domestic: the missing ones incl. the derived Q4; foreign: interim quarters in USD when the
    filings have them) and the annual figures, and records the filer kind. Returns {"kind", "quarters", "annual", "interim"}."""
    j = client.get(COMPANYFACTS.format(cik=cik))
    p = parse_companyfacts(j)
    kind = filer_kind(p["forms"])
    qrows, arows = fact_rows(sym, p, today)
    if kind != "foreign":
        arows = []  # a domestic filer's annual figures are not needed: its quarters carry them
    n = upsert(conn, "quarterly_results", ["market", "symbol", "period_end", "consolidated", "period_start", "revenue", "net_profit", "eps", "available_on", "source"],
               ["market", "symbol", "period_end", "consolidated"], qrows) if qrows else 0  # fmt: skip
    if arows:
        upsert(conn, "annual_results", ["market", "symbol", "period_end", "period_start", "revenue", "net_profit", "eps", "currency", "form", "available_on", "source"],
               ["market", "symbol", "period_end"], arows)  # fmt: skip
    interim = bool(qrows) and kind == "foreign"
    note = (None if kind != "foreign" else ("interim figures found" if interim else "foreign filer: annual only")) if j else "no company facts on file"
    conn.execute("INSERT INTO sec_filers (symbol, cik, kind, forms, interim, checked_on, note) VALUES (%s,%s,%s,%s,%s,%s,%s) "
                 "ON CONFLICT (symbol) DO UPDATE SET cik = EXCLUDED.cik, kind = EXCLUDED.kind, forms = EXCLUDED.forms, interim = EXCLUDED.interim, "
                 "checked_on = EXCLUDED.checked_on, note = EXCLUDED.note",
                 (sym, cik, kind, sorted(x for x in p["forms"] if x), interim, today, note))  # fmt: skip
    conn.commit()
    return {"kind": kind, "quarters": n, "annual": len(arows), "interim": interim}


def stale_calendar_dates(stored: list[dt.date], new: set[dt.date]) -> list[dt.date]:
    """The stored period ends that a collected period replaces: not one of `new`, but within 45 days of one (a calendar quarter end next to the
    company's own fiscal quarter end). A stored quarter nothing replaces is kept."""
    return [d for d in stored if d not in new and any(abs((d - e).days) <= 45 for e in new)]


def _drop_calendar_dated(conn, rows: list[tuple]) -> int:
    """Earlier runs dated every quarter at a calendar quarter end. Where the SEC's own period ends on another day (a fiscal year not ending in
    December), remove the old calendar-dated row that the right one now replaces, so the quarter is not shown twice."""
    ends: dict[str, set] = {}
    for r in rows:
        ends.setdefault(r[1], set()).add(r[2])
    n = 0
    for sym, e in ends.items():
        stored = [x[0] for x in conn.execute(
            "SELECT period_end FROM quarterly_results WHERE market = 'US' AND symbol = %s AND source = 'sec_frames' AND period_end >= %s",
            (sym, min(e) - dt.timedelta(days=60))).fetchall()]  # fmt: skip
        gone = stale_calendar_dates(stored, e)
        if gone:
            conn.execute("DELETE FROM quarterly_results WHERE market = 'US' AND symbol = %s AND source = 'sec_frames' AND period_end = ANY(%s)", (sym, gone))
            n += len(gone)
    return n


def _industries(conn, client: SecClient, ciks: dict[str, int], funds: list) -> None:
    """SIC industry per company: reuse the last stored one, fetch only new companies."""
    known = dict(conn.execute(
        "SELECT DISTINCT ON (symbol) symbol, industry || '|' || coalesce(sector, '') FROM fundamentals "
        "WHERE market = 'US' AND industry IS NOT NULL ORDER BY symbol, as_of DESC").fetchall())  # fmt: skip
    for i, f in enumerate(funds):
        sym = f[1]
        if sym in known:
            ind, sec = known[sym].split("|", 1)
            sec = sic_names.label(sec, ind) or ""
        else:
            j = client.get(SUBMISSIONS.format(cik=ciks[sym])) or {}
            ind, sic = j.get("sicDescription"), str(j.get("sic") or "")
            sec = sic_names.sector_name(sic, ind) if sic else None  # a GICS-like name, not "SIC 73"
        funds[i] = (*f[:7], sec or None, ind or None, ind or None, f[10])
