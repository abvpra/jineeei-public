"""Business updates filed before results: monthly sales / turnover and quarterly deposits / advances.

Many Indian companies tell NSE their numbers weeks before the quarterly results: auto makers and
some ancillaries file monthly sales or turnover (SSWL files "Monthly Business Updates" on the 1st
of each month), banks and NBFCs file provisional deposits and advances a few days after quarter
end. The announcements are already in `news_items` (the news job); the numbers are in the PDF
attached to each. This collector reads them, slowly, into `business_updates`:

  1. `candidates`  announcements that look like such an update (NSE's own category "Monthly
                   Business Updates", or keywords: monthly sales / turnover / business update /
                   provisional / deposits and advances ...), not yet looked at;
  2. `pdf_text`    the PDF's text (pypdf; a scanned PDF has none and is recorded as such);
  3. `extract`     numbers by pattern: a metric word (net / gross turnover, sales, revenue, units,
                   deposits, advances, CASA), the amount and unit, the year-ago amount and the
                   stated year-on-year change; each with a confidence and the sentence it came from;
  4. `store`       a row per number. Low-confidence rows wait in a review queue.

Money is stored in rupees crore, volumes in units. Pace: one download every ~6 s with jitter and
a budget per run, like the fundamentals collector; two failures in a row end the run.
"""

from __future__ import annotations

import calendar
import datetime as dt
import io
import logging
import re
import time
from zoneinfo import ZoneInfo

import psycopg

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

BUDGET = 40
NIGHTLY_RECENT = 25  # newest announcements first each night (the last 60 days)
NIGHTLY_BACKLOG = 60  # then older waiting ones, newest first; ~6-7 s each, so about 7 minutes a night
RECENT_DAYS = 60
MAX_ATTEMPTS = 3
MIN_CONFIDENCE = 0.7  # rows below this wait for review and are not used by the nowcast
MAX_PAGES = 3

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
          "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}  # fmt: skip
_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

# ------------------------------------------------------------------ which announcements
# Words that make an announcement a candidate (a broad SQL pre-filter; `classify` decides).
PREFILTER = (r"monthly|business update|provisional|sales|turnover|production|dispatch|deposits|"
             r"advances|quarterly update|operational update|operating update")  # fmt: skip
MONTHLY = re.compile(
    r"monthly (?:business|sales|operational|operating|performance|production|dispatch|turnover|"
    r"update|figures|numbers|volume)|(?:sales|business|production|turnover)[a-z ]{0,25} for the month|"
    r"for the month of|\bmonth of " + _MON, re.IGNORECASE)  # fmt: skip
QUARTERLY = re.compile(
    r"quarterly (?:business |operational |operating )?update|provisional (?:business|quarterly|figures)|"
    r"business update[a-z ,\-]{0,30}\bq[1-4]|\bq[1-4]\s?-?fy\s?'?\d{2}[a-z ,\-]{0,40}(?:business|update|deposits|advances)|"
    r"(?:deposits|advances)[a-z ,]{0,40}(?:quarter ended|\bq[1-4])", re.IGNORECASE)  # fmt: skip
NOISE = re.compile(
    r"credit rating|transcript|analyst|investor meet|earnings call|audio|recording|presentation|"
    r"newspaper|board meeting|financial results|trading window|esop|annual (?:general|report)|\bagm\b|"
    r"record date|dividend|postal ballot|change in director|appointment", re.IGNORECASE)  # fmt: skip


def classify(headline: str, summary: str | None = None) -> str | None:
    """'monthly', 'quarterly' or None for an announcement's category line and text snippet."""
    h = (headline or "").strip()
    text = f"{h} {summary or ''}"
    if re.search(r"monthly business update", h, re.IGNORECASE):
        return "monthly"
    if NOISE.search(h) and not (MONTHLY.search(h) or QUARTERLY.search(h)):
        return None
    if MONTHLY.search(text) and not NOISE.search(h):
        return "monthly"
    if QUARTERLY.search(text) and not NOISE.search(h):
        return "quarterly"
    return None


# ------------------------------------------------------------------ the period
def _month_end(y: int, m: int) -> dt.date:
    return dt.date(y, m, calendar.monthrange(y, m)[1])


def _year(txt: str | None) -> int | None:
    if not txt:
        return None
    y = int(txt)
    return 2000 + y if y < 100 else y


def month_period(text: str, filed: dt.datetime) -> tuple[dt.date, dt.date] | None:
    """The month a monthly update is for: "for the month of September 2026", else the first
    "Month YYYY" in the text, else the month before the filing (the 1st-15th) or its own month."""
    t = re.sub(r"\s+", " ", text)
    for pat in (rf"month of\s+({_MON})(?![a-z])[\s,.'’-]*(\d{{4}}|\d{{2}}\b)?",
                rf"\b({_MON})(?![a-z])[\s,.'’-]*(\d{{4}})\b"):  # fmt: skip
        m = re.search(pat, t, re.IGNORECASE)
        if m:
            mon = MONTHS[m.group(1).lower()[:3]]
            y = _year(m.group(2))
            if y is None:  # no year: the latest such month not after the filing
                y = filed.year - (1 if mon > filed.month else 0)
            return dt.date(y, mon, 1), _month_end(y, mon)
    return None


def quarter_period(text: str) -> tuple[dt.date, dt.date] | None:
    """The quarter a quarterly update is for: "quarter ended 30 September 2026", "30.09.2026",
    or "Q2 FY27" (India: Q1 = Apr-Jun of the year before FY end)."""
    t = re.sub(r"\s+", " ", text)
    m = re.search(rf"quarter ended\s+(?:(\d{{1,2}})(?:st|nd|rd|th)?[\s,]+)?({_MON})(?![a-z])[\s,.'’-]*(\d{{4}})", t, re.IGNORECASE)
    if m:
        mon = MONTHS[m.group(2).lower()[:3]]
        y = int(m.group(3))
        return _quarter_of(_month_end(y, mon))
    m = re.search(r"quarter ended\s+(\d{1,2})[./-](\d{1,2})[./-](\d{4})", t, re.IGNORECASE)
    if m:
        return _quarter_of(_month_end(int(m.group(3)), int(m.group(2))))
    m = re.search(r"\bq\s?([1-4])\s?-?\s?(?:fy|f\.y\.)\s?'?(\d{4}\s?[-–/]\s?\d{2,4}|\d{2,4})", t, re.IGNORECASE)
    if m:
        q = int(m.group(1))
        fy_end = _year(re.split(r"[-–/]", m.group(2))[-1].strip())  # FY27, FY2027, FY 2026-27
        end_year = fy_end if q == 4 else fy_end - 1
        mon = {1: 6, 2: 9, 3: 12, 4: 3}[q]
        return _quarter_of(_month_end(end_year, mon))
    return None


def _quarter_of(end: dt.date) -> tuple[dt.date, dt.date]:
    sm = end.month - 2
    return dt.date(end.year, sm, 1), end


# ------------------------------------------------------------------ the numbers
TO_CRORE = {"cr": 1.0, "crs": 1.0, "crore": 1.0, "crores": 1.0, "lakh crore": 1e5, "lakh crores": 1e5,
            "lakh cr": 1e5, "lakh crs": 1e5, "lac crore": 1e5, "lac crores": 1e5, "lakh": 0.01,
            "lakhs": 0.01, "lac": 0.01, "lacs": 0.01, "mn": 0.1, "million": 0.1, "bn": 100.0,
            "billion": 100.0, "tn": 1e5, "trillion": 1e5}  # fmt: skip

MONEY = re.compile(
    r"(?:\brs\b\.?|\binr\b|₹)\s*([\d,]+(?:\.\d+)?)\s*(lakh\s*crores?|lakh\s*crs?|lac\s*crores?|crores?|crs?|"
    r"lakhs?|lacs?|million|mn|billion|bn|trillion|tn)?\b", re.IGNORECASE)  # fmt: skip
COUNT = re.compile(
    r"([\d,]+(?:\.\d+)?)\s*(lakh|k|thousand)?\s*(?:units|vehicles|tractors|nos|pcs|pieces|wheels|sets)\b", re.IGNORECASE)  # fmt: skip
PCT = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%")
YOY = re.compile(r"\by\s?[-/.]?\s?o\s?[-/.]?\s?y\b|year[\s-]*on[\s-]*year|\byoy\b|over (?:the )?(?:same|corresponding)", re.IGNORECASE)
GROW = re.compile(r"grow|grew|rose|rise|up\b|increase|jump|surge|gain|expan|higher|improv|record", re.IGNORECASE)
FALL = re.compile(r"declin|fell|fall|down\b|decreas|drop|contract|lower|dip|slump", re.IGNORECASE)
PRIOR = re.compile(r"(?:from|as against|against|compared (?:to|with)|vs\.?|versus|over|than)\s+(?:rs\b\.?\s*|inr\s*|₹\s*)?$", re.IGNORECASE)

# (metric, segment, pattern) in the order they should claim a clause.
KEYWORDS: list[tuple[str, str, re.Pattern]] = [
    ("revenue", "gross", re.compile(r"gross\s+(?:turnover|sales|revenue)", re.IGNORECASE)),
    ("revenue", "net", re.compile(r"net\s+(?:turnover|sales|revenue)", re.IGNORECASE)),
    ("revenue", "total", re.compile(r"(?:total\s+|overall\s+|monthly\s+)?(?:turnover|revenue|sales\s+value|value of sales|sales(?!\s+volume))", re.IGNORECASE)),
    ("units", "total", re.compile(r"(?:total\s+|overall\s+)?(?:volumes?|dispatches|production|vehicles\s+sold|units\s+(?:sold|dispatched|produced)|sales\s+volume|unit\s+sales)", re.IGNORECASE)),
    ("deposits", "total", re.compile(r"(?:total\s+)?deposits", re.IGNORECASE)),
    ("advances", "total", re.compile(r"(?:gross\s+|total\s+)?(?:advances|loan\s+book|loans?|credit\s+book)", re.IGNORECASE)),
    ("casa", "total", re.compile(r"casa(?:\s+ratio)?", re.IGNORECASE)),
]


def _clean_text(text: str) -> str:
    t = text.replace(" ", " ").replace("₹", " ₹ ")
    t = re.sub(r"\brs\s*\.\s*", "Rs ", t, flags=re.IGNORECASE)  # "Rs. 625" must not end a sentence
    t = re.sub(r"\b(crs?|nos)\s*\.", r"\1", t, flags=re.IGNORECASE)
    t = re.sub(r"[ \t\r\f\v]*\n[ \t\r\f\v]*", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+(?=[A-Z(])", _clean_text(text)) if s.strip()]


def _to_cr(num: str, unit: str | None) -> float:
    v = float(num.replace(",", ""))
    return v * TO_CRORE.get(re.sub(r"\s+", " ", (unit or "cr").lower()), 1.0)


def _count(num: str, unit: str | None) -> float:
    v = float(num.replace(",", ""))
    return v * {"lakh": 1e5, "k": 1e3, "thousand": 1e3}.get((unit or "").lower(), 1.0)


def _clause_candidate(metric: str, segment: str, clause: str) -> dict | None:
    """Value, year-ago value and stated change inside one clause (from a metric word to the next)."""
    value = prior = None
    unit = {"units": "units", "casa": "pct"}.get(metric, "cr")
    if metric in ("revenue", "deposits", "advances"):
        for m in MONEY.finditer(clause):
            v = _to_cr(m.group(1), m.group(2))
            if PRIOR.search(clause[: m.start()][-24:]):
                prior = prior if prior is not None else v
            elif value is None:
                value = v
    elif metric == "units":
        for m in COUNT.finditer(clause):
            v = _count(m.group(1), m.group(2))
            if PRIOR.search(clause[: m.start()][-24:]):
                prior = prior if prior is not None else v
            elif value is None:
                value = v
    pct = None
    has_yoy = bool(YOY.search(clause))
    for m in PCT.finditer(clause):
        near = clause[max(0, m.start() - 40): m.end() + 40]
        if metric == "casa":  # a ratio, not a growth
            if value is None:
                value, unit = float(m.group(1)), "pct"
            continue
        if has_yoy or GROW.search(near) or FALL.search(near):
            v = float(m.group(1))
            if v > 0 and FALL.search(clause[max(0, m.start() - 30): m.start()]) and not GROW.search(clause[max(0, m.start() - 30): m.start()]):
                v = -v
            pct = v
            break
    if metric == "casa":
        return {"metric": metric, "segment": segment, "value": value, "unit": "pct", "prior_value": None,
                "yoy_pct": None, "confidence": 0.8 if value is not None else 0.0}  # fmt: skip
    if value is None and pct is None:
        return None
    conf = 0.4 if pct is None and prior is None else 0.5 if value is None else 0.8
    if value is not None and prior is not None and pct is not None:
        stated = value / prior - 1 if prior else None
        conf = 0.95 if stated is not None and abs(stated * 100 - pct) <= 0.6 else 0.4
    elif value is not None and prior is not None and prior > 0:
        pct, conf = (value / prior - 1) * 100, 0.8
    return {"metric": metric, "segment": segment, "value": value, "unit": unit, "prior_value": prior,
            "yoy_pct": pct, "confidence": conf}  # fmt: skip


def extract(text: str) -> list[dict]:
    """Numbers in a business update's text. One row per metric and segment, the best-supported
    candidate of each; growth-only mentions are dropped when the same metric has a full row."""
    cands: list[dict] = []
    for sent in _sentences(text):
        hits = []
        for metric, segment, pat in KEYWORDS:
            for m in pat.finditer(sent):
                if not any(h[0] <= m.start() < h[1] for h in hits):  # an earlier keyword claimed it
                    hits.append((m.start(), m.end(), metric, segment))
        hits.sort()
        for i, (a, _b, metric, segment) in enumerate(hits):
            end = hits[i + 1][0] if i + 1 < len(hits) else len(sent)
            c = _clause_candidate(metric, segment, sent[a:end])
            if c and c["confidence"] > 0:
                c["quote"] = sent[:300]
                cands.append(c)
    best: dict[tuple, dict] = {}
    for c in cands:
        k = (c["metric"], c["segment"])
        if k not in best or c["confidence"] > best[k]["confidence"]:
            best[k] = c
    full = {m for (m, _s), c in best.items() if c["value"] is not None}
    return [c for (m, _s), c in best.items() if c["value"] is not None or m not in full]


# ------------------------------------------------------------------ PDFs
def pdf_text(content: bytes) -> str:
    """Text of the first pages of a PDF ('' for a scanned one)."""
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover - installed with the package
        raise RuntimeError("pypdf is not installed (pip install -e .)") from e
    reader = PdfReader(io.BytesIO(content))
    return "\n".join((p.extract_text() or "") for p in reader.pages[:MAX_PAGES])


# ------------------------------------------------------------------ database
def candidates(conn: psycopg.Connection, market: str = "IN", since: dt.date | None = None,
               symbols: list[str] | None = None, limit: int | None = None) -> list[dict]:  # fmt: skip
    """Stored announcements that look like business updates and haven't been read yet, newest first."""
    rows = conn.execute(
        """SELECT n.symbol, n.published_at, n.headline, n.summary, n.url FROM news_items n
           WHERE n.market = %s AND n.url IS NOT NULL AND n.published_at >= %s
             AND (n.headline || ' ' || coalesce(n.summary, '')) ~* %s
             AND (%s::text[] IS NULL OR n.symbol = ANY(%s))
             AND NOT EXISTS (SELECT 1 FROM business_update_files f WHERE f.source_url = n.url
                             AND (f.status <> 'failed' OR f.attempts >= %s))
           ORDER BY n.published_at DESC""",
        (market, since or dt.date(2021, 1, 1), PREFILTER, symbols, symbols, MAX_ATTEMPTS)).fetchall()  # fmt: skip
    out = []
    for sym, when, head, summ, url in rows:
        kind = classify(head, summ)
        if kind:
            out.append({"symbol": sym, "filed_at": when, "headline": head, "summary": summ or "",
                        "url": url, "kind": kind})  # fmt: skip
            if limit and len(out) >= limit:
                break
    return out


def _mark(conn, c: dict, status: str, rows: int = 0, error: str | None = None) -> None:
    conn.execute(
        """INSERT INTO business_update_files (source_url, market, symbol, kind, headline, filed_at, status, attempts,
                                              rows_found, last_error)
           VALUES (%s, 'IN', %s, %s, %s, %s, %s, 1, %s, %s)
           ON CONFLICT (source_url) DO UPDATE SET status = EXCLUDED.status, rows_found = EXCLUDED.rows_found,
             last_error = EXCLUDED.last_error, updated_at = now(),
             attempts = business_update_files.attempts + 1""",
        (c["url"], c["symbol"], c["kind"], c["headline"][:300], c["filed_at"], status, rows, error))  # fmt: skip


def store(conn: psycopg.Connection, market: str, c: dict, text: str, method: str = "regex") -> int:
    """Reads one announcement's text into rows. Returns how many rows were stored (0 = nothing found).
    A re-filed update keeps its first filing time; a row someone confirmed or edited is left alone."""
    filed = c["filed_at"]
    if filed.tzinfo is None:
        filed = filed.replace(tzinfo=IST)
    head_text = f"{c['headline']} {c.get('summary') or ''} {text}"
    period = (month_period(head_text, filed.astimezone(IST)) if c["kind"] == "monthly"
              else quarter_period(head_text))  # fmt: skip
    if period is None:
        return 0
    rows = extract(text)
    for r in rows:
        conn.execute(
            """INSERT INTO business_updates (market, symbol, kind, period_start, period_end, metric, segment, value,
                   unit, prior_value, yoy_pct, filed_at, source_url, parse_method, confidence, quote)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (market, symbol, kind, period_end, metric, segment) DO UPDATE SET
                 value = EXCLUDED.value, unit = EXCLUDED.unit, prior_value = EXCLUDED.prior_value,
                 yoy_pct = EXCLUDED.yoy_pct, source_url = EXCLUDED.source_url, parse_method = EXCLUDED.parse_method,
                 confidence = EXCLUDED.confidence, quote = EXCLUDED.quote, ingested_at = now(),
                 filed_at = least(business_updates.filed_at, EXCLUDED.filed_at)
               WHERE NOT business_updates.reviewed""",
            (market, c["symbol"], c["kind"], period[0], period[1], r["metric"], r["segment"], r["value"],
             r["unit"], r["prior_value"], r["yoy_pct"], filed, c["url"], method, r["confidence"], r["quote"]))  # fmt: skip
    return len(rows)


class Stop(Exception):
    """Two requests in a row got no usable answer: end the run."""


def collect(conn: psycopg.Connection, client, budget: int = BUDGET, since: dt.date | None = None,
            symbols: list[str] | None = None, sleep=time.sleep) -> dict:  # fmt: skip
    """Reads up to `budget` announcement PDFs (newest first). `client` is an NseClient whose
    `get(url)` returns an object with `.content`, or None for a missing file."""
    todo = candidates(conn, "IN", since, symbols, limit=budget)
    stats = {"candidates": len(todo), "read": 0, "rows": 0, "no_numbers": 0, "failed": 0, "stopped": False}
    fails = 0
    for c in todo:
        try:
            r = client.get(c["url"])
            if r is None:
                raise ValueError("file not found")
            text = pdf_text(r.content)
            n = store(conn, "IN", c, text) if text.strip() else 0
            _mark(conn, c, "ok" if n else "no_numbers", n, None if text.strip() else "no text layer (scanned?)")
            stats["read"] += 1
            stats["rows"] += n
            stats["no_numbers"] += 0 if n else 1
            fails = 0
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
            conn.rollback()
            _mark(conn, c, "failed", 0, str(e)[:200])
            stats["failed"] += 1
            fails += 1
            log.warning("business update %s %s: %s", c["symbol"], c["url"], e)
            if fails >= 2:
                stats["stopped"] = True
                conn.commit()
                break
        conn.commit()
    return stats


def collect_nightly(conn: psycopg.Connection, client, recent: int = NIGHTLY_RECENT, backlog: int = NIGHTLY_BACKLOG,
                    today: dt.date | None = None, sleep=time.sleep) -> dict:  # fmt: skip
    """The nightly read: the last 60 days first (so a fresh update is never stuck behind old ones),
    then up to `backlog` older waiting announcements. The backlog of PDFs filed before this job existed
    drains by a fixed number a night instead of waiting for someone to run the command by hand.
    Stops for the night as soon as NSE stops answering."""
    today = today or dt.datetime.now(IST).date()
    before = review_count(conn)
    st = collect(conn, client, recent, today - dt.timedelta(days=RECENT_DAYS), None, sleep=sleep)
    out = {"recent": st, "backlog": None}
    if backlog > 0 and not st["stopped"]:
        out["backlog"] = collect(conn, client, backlog, None, None, sleep=sleep)
    out["review_new"] = max(0, review_count(conn) - before)
    out["review_total"] = review_count(conn)
    out["stopped"] = bool(st["stopped"] or (out["backlog"] or {}).get("stopped"))
    return out


def review_count(conn: psycopg.Connection, market: str = "IN") -> int:
    return conn.execute("SELECT count(*) FROM business_updates WHERE market = %s AND NOT reviewed AND confidence < %s",
                        (market, MIN_CONFIDENCE)).fetchone()[0]


def review_digest(conn: psycopg.Connection, new: int, market: str = "IN", top: int = 5) -> str | None:
    """One message for the numbers waiting for a person: how many, and the first few with the PDF link."""
    rows = review_queue(conn, market, top)
    total = review_count(conn, market)
    if not total:
        return None
    lines = [f"📝 Nowcast: {total} number(s) wait for your check" + (f" ({new} new tonight)" if new else "") + ". Not used until confirmed (Research → Results nowcast → Review queue)."]
    for r in rows:
        val = "?" if r["value"] is None else f"{r['value']:g} {r['unit'] or ''}".strip()
        lines.append(f"• {r['symbol']} {r['period_end']} {r['metric']}: {val} (confidence {r['confidence']:.0%})")
    return "\n".join(lines)[:1500]


# ------------------------------------------------------------------ review queue and status
def review_queue(conn: psycopg.Connection, market: str = "IN", limit: int = 50) -> list[dict]:
    rows = conn.execute(
        """SELECT symbol, kind, period_end, metric, segment, value, unit, prior_value, yoy_pct, filed_at,
                  source_url, confidence, quote FROM business_updates
           WHERE market = %s AND NOT reviewed AND confidence < %s ORDER BY filed_at DESC LIMIT %s""",
        (market, MIN_CONFIDENCE, limit)).fetchall()  # fmt: skip
    keys = ("symbol", "kind", "period_end", "metric", "segment", "value", "unit", "prior_value", "yoy_pct",
            "filed_at", "source_url", "confidence", "quote")  # fmt: skip
    return [dict(zip(keys, r, strict=True)) for r in rows]


def review(conn: psycopg.Connection, market: str, symbol: str, kind: str, period_end: dt.date, metric: str,
           segment: str = "", value: float | None = None, yoy_pct: float | None = None,
           prior_value: float | None = None, reject: bool = False) -> int:  # fmt: skip
    """Confirms a row (optionally with corrected numbers) or removes it. Confirmed rows are used by
    the nowcast and never overwritten by a re-read."""
    key = (market, symbol.upper(), kind, period_end, metric, segment)
    if reject:
        return conn.execute("DELETE FROM business_updates WHERE market=%s AND symbol=%s AND kind=%s AND "
                            "period_end=%s AND metric=%s AND segment=%s", key).rowcount  # fmt: skip
    cur = conn.execute(
        """UPDATE business_updates SET reviewed = TRUE, parse_method = 'manual', confidence = 1.0,
             value = coalesce(%s, value), yoy_pct = coalesce(%s, yoy_pct), prior_value = coalesce(%s, prior_value)
           WHERE market=%s AND symbol=%s AND kind=%s AND period_end=%s AND metric=%s AND segment=%s""",
        (value, yoy_pct, prior_value, *key))  # fmt: skip
    return cur.rowcount


def status(conn: psycopg.Connection, market: str = "IN") -> dict:
    files = dict(conn.execute("SELECT status, count(*) FROM business_update_files WHERE market = %s GROUP BY 1",
                              (market,)).fetchall())  # fmt: skip
    rows = conn.execute(
        "SELECT count(*), count(DISTINCT symbol), min(period_end), max(period_end), "
        "count(*) FILTER (WHERE NOT reviewed AND confidence < %s) FROM business_updates WHERE market = %s",
        (MIN_CONFIDENCE, market)).fetchone()  # fmt: skip
    pending = len(candidates(conn, market, limit=100000))
    return {"files": files, "rows": rows[0], "companies": rows[1], "earliest": rows[2], "latest": rows[3],
            "review_queue": rows[4], "waiting_to_read": pending}  # fmt: skip
