"""India fundamentals for the Marks engine, from NSE's own pages (free, no key):

  quote-equity          P/E, sector P/E, industry classification, shares issued
  integrated-filing     quarterly results since Mar 2025 (SEBI's Integrated Filing); each
                        filing links an XBRL file with revenue, profit and EPS
  results-comparision   older quarters' revenue and net profit (NSE's own spelling)
  shareholding master   quarterly shareholding filings; each links an XBRL file with the
                        category breakdown (promoter, foreign and domestic institutions)

NSE doesn't document these APIs and renames fields now and then, so every parser looks for
several known key names and reports what it couldn't find. `jineeei nse-probe SYMBOL`
prints what NSE actually returned, to fix a parser quickly.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import re
import time
import xml.etree.ElementTree as ET
from decimal import Decimal
from urllib.parse import quote

import psycopg

from .. import runlog
from ..db import upsert
from ..http import NseClient, NseStalled
from ._parse import nse_date

log = logging.getLogger(__name__)

# NSE rebuilt its site on Next.js in Sep 2026; the quote moved to the NextApi endpoint and
# the old one refuses (HTTP 403). The old one stays as a fallback.
QUOTE_URLS = (
    (
        "https://www.nseindia.com/api/NextApi/apiClient/GetQuoteApi?functionName=getSymbolData"
        "&marketType=N&series=EQ&symbol={s}"
    ),
    "https://www.nseindia.com/api/quote-equity?symbol={s}",
)
# Since 2025 companies file results through SEBI's Integrated Filing. Its list (the request
# NSE's own corporate-integrated-filing page makes) links one XBRL file per quarter and flavour.
INTEGRATED_URL = (
    "https://www.nseindia.com/api/integrated-filing-results?index=equities&symbol={s}"
    "&period_ended=all&type=Integrated%20Filing-%20Financials&page=1&size=50"
)
INTEGRATED_PAGE = "https://www.nseindia.com/companies-listing/corporate-integrated-filing"
# The pre-2025 feeds stop at the Dec-2024 quarter; they still give older history.
RESULTS_URL = "https://www.nseindia.com/api/results-comparision?symbol={s}"
FILINGS_URL = (
    "https://www.nseindia.com/api/corporates-financial-results?index=equities&period=Quarterly"
    "&symbol={s}"
)
RESULT_QUARTERS = 5  # latest quarter, the one before, and the same quarter a year earlier
# NSE's bot protection stalls an IP that asks too much: requests just time out. After this many
# unanswered requests in a row the run pauses, then retries the same symbol with new cookies.
STALL_LIMIT = 3
COOL_DOWN = 15 * 60
MAX_COOL_DOWNS = 2
HOLDINGS_URL = (
    "https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol={s}"
)
QUOTE_PAGE = "https://www.nseindia.com/get-quotes/equity?symbol={s}"


class Endpoint:
    """Tracks one NSE endpoint during a run and switches it off when it keeps failing
    without ever succeeding, so a retired endpoint costs a few requests, not hundreds."""

    def __init__(self, name: str, give_up_after: int = 5):
        self.name, self.give_up_after = name, give_up_after
        self.ok = self.failed = 0
        self.last_error = ""
        self.disabled = False

    def call(self, fn):
        if self.disabled:
            return None
        try:
            out = fn()
        except Exception as e:  # noqa: BLE001 — network errors, refusals, odd payloads
            self.failed += 1
            self.last_error = f"{type(e).__name__}: {str(e)[:160]}"
            if isinstance(e, NseStalled):
                return None  # NSE not answering at all says nothing about this endpoint
            if self.ok == 0 and self.failed >= self.give_up_after:
                self.disabled = True
                log.warning("%s: %d failures and no success, skipping it for this run (%s)",
                            self.name, self.failed, self.last_error)  # fmt: skip
            return None
        self.ok += 1
        return out

    def summary(self) -> str:
        state = " (switched off)" if self.disabled else ""
        err = f", last error {self.last_error}" if self.failed else ""
        return f"{self.name}: {self.ok} ok, {self.failed} failed{state}{err}"


# ------------------------------------------------------------------ generic helpers
def find(obj, *names, default=None):
    """First value under any of `names` (case-insensitive), searching nested dicts."""
    want = {n.lower() for n in names}
    stack = [obj]
    while stack:
        cur = stack.pop(0)
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k.lower() in want and v not in (None, "", "-", "NA"):
                    return v
            stack.extend(v for v in cur.values() if isinstance(v, dict | list))
        elif isinstance(cur, list):
            stack.extend(v for v in cur if isinstance(v, dict | list))
    return default


def fnum(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, int | float | Decimal):
        f = float(v)
    else:
        s = str(v).strip().replace(",", "")
        if s in ("", "-", "NA", "N/A", "null", "None"):
            return None
        try:
            f = float(s)
        except ValueError:
            return None
    return f if math.isfinite(f) else None


def pdate(v) -> dt.date | None:
    """NSE dates, with or without a time part: 30-SEP-2026, 30-Sep-2026 18:02:11, 2026-09-30."""
    if not v:
        return None
    text = str(v).strip()
    for cand in (text, text.split(" ")[0]):
        try:
            return nse_date(cand)
        except ValueError:
            continue
    return None


def records(payload, *containers) -> list[dict]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for c in containers:
            v = payload.get(c)
            if isinstance(v, list):
                return [r for r in v if isinstance(r, dict)]
        for v in payload.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
    return []


# ------------------------------------------------------------------ quote: P/E, industry
def parse_quote(j: dict) -> dict:
    """Old quote-equity payload or the NextApi one ({"equityResponse": [{metaData, ...}]})."""
    if isinstance(j, dict) and isinstance(j.get("equityResponse"), list) and j["equityResponse"]:
        j = j["equityResponse"][0]
    price = fnum(find(j, "lastPrice", "closePrice", "close", "ltp"))
    pe = fnum(find(j, "pdSymbolPe", "symbolPe", "symbolPE", "peRatio", "adjustedPe", "pe"))
    shares = fnum(find(j, "issuedSize", "issuedCap", "totalSharesOutstanding"))
    return {
        "price": price,
        "pe": pe,
        "sector_pe": fnum(find(j, "pdSectorPe", "sectorPe", "sectorPE", "industryPe")),
        "eps_ttm": price / pe if price and pe else None,
        "shares_out": shares,
        "sector": _text(find(j, "sector", "macro", "macroEconomicSector")),
        "industry": _text(find(j, "industry", "industryInfo")),
        "basic_industry": _text(find(j, "basicIndustry", "basicIndustryName")),
    }


def _text(v) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() else None


# ------------------------------------------------------------------ quarterly results
REV_KEYS = ("re_net_sale", "re_total_inc", "re_revenue", "re_inc_frm_opr", "income",
            "revenue", "totalIncome", "netSales")  # fmt: skip
PROFIT_KEYS = ("re_net_profit", "re_con_pro_loss", "re_pro_loss_aft_tax", "re_proloss_ord_act",
               "netProfit", "profitLossForPeriod", "net_profit")  # fmt: skip
EPS_KEYS = ("re_dil_eps", "re_dilut_eps_for_cont_dic_opr", "re_diluted_eps", "re_basic_eps",
            "re_basic_eps_for_cont_dic_opr", "re_eps", "eps", "dilutedEps", "basicEps")  # fmt: skip
LAKH = 1e5  # results-comparision amounts are in rupees lakh; everything is stored in rupees
END_KEYS = ("re_to_dt", "toDate", "to_date", "period_end", "re_period_end", "qtr_end")
START_KEYS = ("re_from_dt", "fromDate", "from_date")
FILED_KEYS = ("re_broadcast_dt", "broadcastDate", "re_create_dt", "filingDate", "re_seq_date")


def parse_results(payload) -> list[dict]:
    rows = []
    for r in records(payload, "resCmpData", "data", "results"):
        end = pdate(find(r, *END_KEYS))
        rev = fnum(find(r, *REV_KEYS))
        cands = [fnum(find(r, k)) for k in PROFIT_KEYS]  # a 0 under one key must not hide a real figure
        profit = next((c for c in cands if c), next((c for c in cands if c is not None), None))
        if end is None or (rev is None and profit is None):
            continue
        cons = str(find(r, "re_res_type", "consolidated", "resultType", default="")).upper()
        filed = pdate(find(r, *FILED_KEYS))
        rows.append({
            "period_end": end, "period_start": pdate(find(r, *START_KEYS)),
            "consolidated": cons.startswith("C"),
            "revenue": rev * LAKH if rev is not None else None,
            "net_profit": profit * LAKH if profit is not None else None,
            "eps": fnum(find(r, *EPS_KEYS)),
            # SEBI: results within 45 days of a quarter (60 for the year-end quarter)
            "available_on": filed or end + dt.timedelta(days=60 if end.month == 3 else 45),
        })  # fmt: skip
    return rows


def parse_filings(payload) -> list[dict]:
    """Quarterly results filings: [{period_end, period_start, consolidated, xbrl, filed_on}],
    latest revision per quarter and flavour, newest first."""
    best: dict[tuple, dict] = {}
    for r in records(payload, "data"):
        end = pdate(find(r, "toDate", "to_date", "periodEnd"))
        xbrl = find(r, "xbrl", "xbrlFile")
        if end is None or not xbrl or not str(xbrl).lower().endswith(".xml"):
            continue
        if str(find(r, "cumulative", default="Non")).lower().startswith("cumulative"):
            continue  # year-to-date figures, not the quarter
        cons = str(find(r, "consolidated", default="")).lower()
        row = {"period_end": end, "period_start": pdate(find(r, "fromDate", "from_date")),
               "consolidated": cons.startswith("consolidated"), "xbrl": str(xbrl),
               "filed_on": pdate(find(r, "broadCastDate", "filingDate", "exchdisstime"))}  # fmt: skip
        key = (end, row["consolidated"])
        if key not in best or (row["filed_on"] or dt.date.min) >= (
            best[key]["filed_on"] or dt.date.min
        ):
            best[key] = row
    return sorted(best.values(), key=lambda r: r["period_end"], reverse=True)


def parse_integrated_filings(payload) -> list[dict]:
    """Integrated Filing (Financials) rows, in the same shape as `parse_filings`.

    Rows look like {"symbol", "qe_Date": "30-JUN-2026", "consolidated": "Consolidated" |
    "Standalone", "type": "Integrated Filing- Financials", "type_Sub": "Original" | "Revised",
    "broadcast_Date", "creation_Date", "xbrl", ...}. Governance rows and rows whose XBRL link is
    NSE's empty placeholder (".../xbrl/-") are skipped. A revised filing replaces the figures,
    but `filed_on` stays the first filing's date: that is when the market learned the result."""
    best: dict[tuple, dict] = {}
    first: dict[tuple, dt.date] = {}
    for r in records(payload, "data"):
        kind = str(r.get("type") or "Financials")
        if "financ" not in kind.lower():
            continue
        end = pdate(find(r, "qe_Date", "qeDate", "periodEnded", "toDate"))
        xbrl = str(find(r, "xbrl", default="") or "")
        if end is None or not xbrl.lower().endswith(".xml"):
            continue
        cons = str(r.get("consolidated") or "").lower()
        filed = pdate(find(r, "broadcast_Date", "broadCastDate", "creation_Date"))
        stamp = str(find(r, "creation_Date", "broadcast_Date", default="") or "")
        key = (end, cons.startswith("consolidated"))
        if filed is not None:
            first[key] = min(first.get(key, filed), filed)
        row = {"period_end": end, "period_start": None, "consolidated": key[1], "xbrl": xbrl,
               "filed_on": filed, "_order": (filed or dt.date.min, _stamp(stamp))}  # fmt: skip
        if key not in best or row["_order"] >= best[key]["_order"]:
            best[key] = row
    out = []
    for key, row in best.items():
        row.pop("_order")
        row["filed_on"] = first.get(key, row["filed_on"])
        out.append(row)
    return sorted(out, key=lambda r: (r["period_end"], r["consolidated"]), reverse=True)


def _stamp(text: str) -> dt.datetime:
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M"):
        try:
            return dt.datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    return dt.datetime.min


# Element names differ by taxonomy: companies (Ind AS), banks, and life / general insurers.
# Order matters: the first one present wins. Insurers' "Income" includes investment gains,
# so premium comes first; banks' profit after minority interest is the owners' share.
_REV = ("RevenueFromOperations", "RevenueFromOperationsNet", "TotalRevenueFromOperations",
        "InterestEarned", "NetPremiumIncome", "PremiumEarned", "Income", "TotalIncome")  # fmt: skip
_PROFIT = ("ProfitOrLossAttributableToOwnersOfParent", "ProfitLossAttributableToOwnersOfParent",
           "ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates",
           "ProfitLossForPeriod", "ProfitLossForThePeriod", "NetProfitLossForThePeriod",
           "ProfitLossForPeriodFromContinuingOperations", "ProfitLossFromOrdinaryActivitiesAfterTax",
           "ProfitLossAfterTaxAndExtraordinaryItems", "ProfitLossAfterTax")  # fmt: skip
_EPS = re.compile(r"^(Basic|Diluted)Earnings(Loss)?PerShare|^BasicAndDilutedEPS", re.IGNORECASE)


# Earnings-quality inputs (Evaluator B5/B6, the banks-only Marks part). Names follow the SEBI results taxonomy;
# a bank's other income is also derived as total income less interest earned when it isn't filed on its own.
_OTHER_INC = ("OtherIncome", "OtherIncomeNet")
_EXCEPT = ("ExceptionalItemsBeforeTax", "ExceptionalItems", "ExceptionalItemsGainLoss")
_INT_EARNED, _INT_EXPENDED = ("InterestEarned",), ("InterestExpended", "InterestExpense")
_ADVANCES = ("Advances", "AdvancesNet", "LoansAndAdvances", "LoansAndAdvancesNet")
_GNPA = re.compile(r"^(gross(non)?perform\w*|grossnpa)\w*(percent|ratio)\w*$|^percentage\w*gross\w*(npa|nonperform)\w*$", re.IGNORECASE)
_NNPA = re.compile(r"^(net(non)?perform\w*|netnpa)\w*(percent|ratio)\w*$|^percentage\w*net\w*(npa|nonperform)\w*$", re.IGNORECASE)
QUALITY_COLS = ["other_income", "exceptional", "interest_earned", "interest_expended", "advances", "gnpa_pct", "nnpa_pct"]


def parse_quality(facts: dict[str, float]) -> dict:
    """Other income, exceptional items and (banks) interest earned / expended, advances and NPA ratios from one
    quarter's facts. Only what is present is returned; amounts are in rupees, the NPA ratios as filed."""

    def pick(names):
        return next((facts[k] for k in names if k in facts), None)

    out = {"other_income": pick(_OTHER_INC), "exceptional": pick(_EXCEPT), "interest_earned": pick(_INT_EARNED),
           "interest_expended": pick(_INT_EXPENDED), "advances": pick(_ADVANCES),
           "gnpa_pct": next((v for k, v in facts.items() if _GNPA.match(k)), None),
           "nnpa_pct": next((v for k, v in facts.items() if _NNPA.match(k)), None)}  # fmt: skip
    if out["other_income"] is None and out["interest_earned"] is not None and "Income" in facts:
        out["other_income"] = facts["Income"] - out["interest_earned"]  # a bank: total income less interest earned
    return {k: v for k, v in out.items() if v is not None}


def quality_values(q: dict) -> tuple:
    return tuple(q.get(k) for k in QUALITY_COLS)


_OWNERS = "ProfitOrLossAttributableToOwnersOfParent"
_NCI = "ProfitOrLossAttributableToNonControllingInterests"


def _pick_profit(facts: dict[str, float]) -> float | None:
    """Net profit from the quarter's facts. Some companies (SSWL, Sept 2026) file the owners'
    share as 0 and put the whole profit under ProfitLossForPeriod, so a 0 never beats a real
    figure: the first non-zero candidate wins, and a zero owners' share becomes the total
    less the minority share. Only when every candidate is 0 is 0 returned."""
    present = [k for k in _PROFIT if k in facts]
    if not present:
        return None
    total = facts.get("ProfitLossForPeriod")
    if facts.get(_OWNERS) == 0 and total:
        return total - (facts.get(_NCI) or 0.0)
    return next((facts[k] for k in present if facts[k] != 0), facts[present[0]])


def parse_results_xbrl(xml_text, period_end: dt.date | None = None) -> dict:
    """Revenue, net profit and EPS for the quarter from a results XBRL instance. Facts are
    taken from the context that covers about three months and ends on the quarter end, with
    no dimension (segments and other breakdowns are skipped). Amounts are in rupees."""
    root = ET.fromstring(xml_text.encode() if isinstance(xml_text, str) else xml_text)
    ctx: dict[str, tuple[dt.date, dt.date]] = {}
    for c in root.iter():
        if _local(c.tag) != "context":
            continue
        if any(_local(m.tag) in ("explicitMember", "typedMember") for m in c.iter()):
            continue
        dates = {
            _local(e.tag): (e.text or "").strip()
            for e in c.iter()
            if _local(e.tag) in ("startDate", "endDate")
        }
        try:
            ctx[c.get("id", "")] = (dt.date.fromisoformat(dates["startDate"]),
                                    dt.date.fromisoformat(dates["endDate"]))  # fmt: skip
        except (KeyError, ValueError):
            continue
    if not ctx:
        return {}
    ends = [e for _, e in ctx.values()]
    target = period_end or max(ends)
    quarter = {cid for cid, (a, b) in ctx.items() if b == target and 75 <= (b - a).days <= 100}
    if not quarter:
        return {}
    facts: dict[str, float] = {}
    for el in root.iter():
        if el.get("contextRef") in quarter:
            v = fnum(el.text)
            if v is not None:
                facts.setdefault(_local(el.tag), v)
    rev = next((facts[k] for k in _REV if k in facts), None)
    profit = _pick_profit(facts)
    eps_keys = sorted((k for k in facts if _EPS.match(k)),
                      key=lambda k: ("BeforeExtraordinary" in k, "Diluted" not in k,
                                     "Continuing" not in k))  # fmt: skip
    return {"period_end": target, "period_start": min(ctx[c][0] for c in quarter),
            "revenue": rev, "net_profit": profit, "eps": facts[eps_keys[0]] if eps_keys else None,
            **parse_quality(facts)}  # fmt: skip


# ------------------------------------------------------------------ shareholding
def parse_holdings_master(payload) -> list[dict]:
    """Quarterly filings: [{period_end, promoter_pct, public_pct, xbrl, filed_on}]."""
    out = []
    for r in records(payload, "data"):
        end = pdate(find(r, "date", "asOnDate", "period", "quarterEnd"))
        if end is None:
            continue
        out.append({
            "period_end": end,
            "promoter_pct": fnum(find(r, "pr_and_prgrp", "promoter", "promoterAndPromoterGroup")),
            "public_pct": fnum(find(r, "public_val", "public", "publicShareholding")),
            "xbrl": find(r, "xbrl", "xbrlFile", "xbrlUrl"),
            "filed_on": pdate(find(r, "submissionDate", "broadcastDate", "filingDate")),
        })  # fmt: skip
    # one filing per quarter: the latest revision
    best: dict[dt.date, dict] = {}
    for r in out:
        cur = best.get(r["period_end"])
        if cur is None or (r["filed_on"] or dt.date.min) >= (cur["filed_on"] or dt.date.min):
            best[r["period_end"]] = r
    return sorted(best.values(), key=lambda r: r["period_end"], reverse=True)


_PCT_ELEMENT = re.compile(r"percentage", re.IGNORECASE)
_PCT_EXCLUDE = re.compile(r"pledge|encumber|locked|voting|demat|warrant|convertible", re.IGNORECASE)
FII_SUBTOTAL = re.compile(r"institutions?\W*foreign|foreigninstitutions", re.IGNORECASE)
DII_SUBTOTAL = re.compile(r"institutions?\W*domestic|domesticinstitutions", re.IGNORECASE)
FII_PARTS = re.compile(r"foreignportfolio|foreigninstitutionalinvestor|\bfii\b|fpi", re.IGNORECASE)
DII_PARTS = re.compile(r"mutualfund|insurance|bank|providentfund|pensionfund|alternate"
                       r"investmentfund|venturecapital(?!.*foreign)|nbfc|otherfinancial"
                       r"institution|assetreconstruction", re.IGNORECASE)  # fmt: skip
MF_PARTS = re.compile(r"mutualfund", re.IGNORECASE)
PROMOTER = re.compile(r"promoter(and)?promotergroup|shareholdingofpromoter", re.IGNORECASE)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_shareholding_xbrl(xml_text: str) -> dict:
    """Category percentages from a shareholding-pattern XBRL instance.

    Contexts are classified by their id and dimension members; facts are the
    "percentage of total shares" elements. Contexts with more than one dimension are
    individual holders (e.g. each holder above 1%) and are skipped."""
    root = ET.fromstring(xml_text.encode() if isinstance(xml_text, str) else xml_text)
    ctx: dict[str, str] = {}
    for c in root.iter():
        if _local(c.tag) != "context":
            continue
        members = [
            m.text or "" for m in c.iter() if _local(m.tag) in ("explicitMember", "typedMember")
        ]
        if len(members) > 1:
            continue
        ctx[c.get("id", "")] = (c.get("id", "") + " " + " ".join(members)).replace(":", " ")
    facts: dict[str, list[tuple[str, float]]] = {}
    for el in root.iter():
        name = _local(el.tag)
        if not _PCT_ELEMENT.search(name) or _PCT_EXCLUDE.search(name):
            continue
        ref = el.get("contextRef")
        v = fnum(el.text)
        if ref in ctx and v is not None:
            facts.setdefault(name, []).append((ctx[ref], v))
    if not facts:
        return {}
    # the element covering the most categories is the shareholding-percentage one
    name = max(
        facts, key=lambda k: (("total" in k.lower() and "share" in k.lower()), len(facts[k]))
    )
    vals = facts[name]
    scale = 100.0 if max(v for _, v in vals) <= 1.0 else 1.0

    def pick(subtotal: re.Pattern, parts: re.Pattern | None) -> float | None:
        sub = [v for t, v in vals if subtotal.search(t)]
        if sub:
            return max(sub) * scale
        if parts is None:
            return None
        got = [
            v
            for t, v in vals
            if parts.search(t) and not re.search("total|subtotal", t, re.IGNORECASE)
        ]
        return sum(got) * scale if got else None

    return {
        "fii_pct": pick(FII_SUBTOTAL, FII_PARTS),
        "dii_pct": pick(DII_SUBTOTAL, DII_PARTS),
        "mf_pct": pick(MF_PARTS, None),
        "promoter_pct": pick(PROMOTER, None),
    }


# ------------------------------------------------------------------ collection
def liquid_symbols(conn, limit: int | None = None) -> list[str]:
    rows = conn.execute(
        "SELECT symbol FROM v_universe_latest WHERE universe = 'IN_LIQ' ORDER BY rank LIMIT %s",
        (limit or 10000,),
    ).fetchall()
    return [r[0] for r in rows]


def collect(conn: psycopg.Connection, client: NseClient, symbols: list[str] | None = None,
            history: int = 2, force: bool = False, cool_down: float = COOL_DOWN) -> dict:  # fmt: skip
    """Quote, results and shareholding for each symbol, each endpoint independent of the
    others. `history` = how many of the latest shareholding quarters to make sure are stored
    (XBRL files are fetched only if missing). Symbols already fetched today are skipped unless
    `force`, so a run that NSE cut short can simply be started again."""
    from .nse_reference import collect_industries

    explicit = bool(symbols)
    symbols = symbols or liquid_symbols(conn)
    today = dt.date.today()
    done = set() if force or explicit else {r[0] for r in conn.execute(
        "SELECT symbol FROM fundamentals WHERE market = 'IN' AND as_of = %s", (today,))}  # fmt: skip
    skipped = [s_ for s_ in symbols if s_ in done]
    symbols = [s_ for s_ in symbols if s_ not in done]
    if skipped:
        log.info("fundamentals: %d symbols already fetched today, skipping them (--force to redo)",
                 len(skipped))  # fmt: skip
    stats = {"symbols": len(symbols), "pe": 0, "results": 0, "holdings": 0, "fii": 0,
             "skipped_today": len(skipped)}  # fmt: skip
    try:  # industry for peer groups, from NSE's index constituent lists (archives host)
        stats["industries"] = collect_industries(conn, client)
    except Exception as e:  # noqa: BLE001
        log.warning("industry lists failed: %s", e)
    eps = {"quote": [Endpoint(f"quote {u.split('/api/')[1].split('?')[0]}") for u in QUOTE_URLS],
           "integrated": Endpoint("integrated filing"),
           "results": Endpoint("results-comparision"), "filings": Endpoint("results filings"),
           "results_xbrl": Endpoint("results XBRL", give_up_after=10),
           "holdings": Endpoint("shareholding master"),
           "xbrl": Endpoint("shareholding XBRL", give_up_after=10)}  # fmt: skip
    with runlog.track(conn, "nse_fundamentals", today) as run:
        have = {(s, d) for s, d in conn.execute(
            "SELECT symbol, period_end FROM shareholding WHERE market = 'IN' AND fii_pct IS NOT NULL")}  # fmt: skip
        stopped, cool_downs, i = "", 0, 0
        while i < len(symbols):
            sym = symbols[i]
            _one(conn, client, sym, today, history, have, stats, eps)
            conn.commit()
            if getattr(client, "stalled", 0) >= STALL_LIMIT:
                # this symbol may be half done: forget today's row so a re-run redoes it
                conn.execute("DELETE FROM fundamentals WHERE market = 'IN' AND symbol = %s "
                             "AND as_of = %s", (sym, today))  # fmt: skip
                conn.commit()
                if cool_downs >= MAX_COOL_DOWNS:
                    stopped = (f"NSE stopped answering (rate limit on this IP) after {i} of "
                               f"{len(symbols)} symbols; run the same command again later: symbols "
                               "done today are skipped. ")  # fmt: skip
                    log.warning(stopped)
                    break
                cool_downs += 1
                log.warning("NSE is not answering (it slows down IPs that ask too much); pausing "
                            "%d min, then retrying %s with new cookies (%d/%d)",
                            cool_down // 60, sym, cool_downs, MAX_COOL_DOWNS)  # fmt: skip
                time.sleep(cool_down)
                if hasattr(client, "reset"):
                    client.reset()
                client.stalled = 0
                continue
            i += 1
            if i % 25 == 0:
                log.info("fundamentals: %d/%d symbols — %s", i, len(symbols), stats)
            if (
                all(e.disabled for e in eps["quote"])
                and eps["results"].disabled
                and eps["integrated"].disabled
                and eps["holdings"].disabled
            ):
                log.warning("every NSE fundamentals endpoint is refusing; stopping early")
                break
        stats["done"] = i
        run.rows = stats["pe"] + stats["results"] + stats["holdings"]
        run.message = (
            stopped
            + f"{i}/{stats['symbols']} symbols ({len(skipped)} already done today): P/E {stats['pe']}, "
            f"result rows {stats['results']}, "
            f"shareholding quarters {stats['holdings']} (FII/DII parsed {stats['fii']}); "
            + "; ".join(
                e.summary()
                for e in [
                    *eps["quote"],
                    eps["integrated"],
                    eps["results_xbrl"],
                    eps["filings"],
                    eps["results"],
                    eps["holdings"],
                    eps["xbrl"],
                ]
            )
        )[:2000]
        if stats["results"] == 0 and stats["symbols"] >= 10 and not have_any_results(conn):
            run.message = ("No quarterly results found — run `jineeei nse-probe RELIANCE` and "
                           "send the output. " + run.message)[:2000]  # fmt: skip
        if stats["pe"] == 0 and stats["symbols"] >= 10:
            run.message = ("No P/E found — run `jineeei nse-probe RELIANCE` and send the output. "
                           + run.message)[:2000]  # fmt: skip
        stats["endpoints"] = {e.name: (e.ok, e.failed) for e in [*eps["quote"], eps["integrated"], eps["filings"], eps["results_xbrl"],
                                                                 eps["results"], eps["holdings"], eps["xbrl"]]}  # fmt: skip
    return stats


def have_any_results(conn) -> bool:
    """Recent Indian results already stored (a weekly run that adds nothing new is fine)."""
    return bool(conn.execute(
        "SELECT 1 FROM quarterly_results WHERE market = 'IN' "
        "AND period_end >= CURRENT_DATE - 200 LIMIT 1").fetchone())  # fmt: skip


def _quote(client, sym, ep_list) -> dict | None:
    for url, ep in zip(QUOTE_URLS, ep_list, strict=True):
        f = ep.call(lambda url=url: _fetch_quote(client, url, sym))
        if f is not None:
            return f
    return None


def _fetch_quote(client, url, sym) -> dict:
    r = client.get(url.format(s=quote(sym)), api=True, xhr=True,
                   referer=QUOTE_PAGE.format(s=quote(sym)))  # fmt: skip
    if r is None:
        raise ValueError("404")
    f = parse_quote(r.json())
    if f["pe"] is None and not f["industry"] and f["price"] is None:
        raise ValueError("no recognised fields (run nse-probe)")
    return f


def _one(conn, client, sym, today, history, have, stats, eps) -> None:
    f = _quote(client, sym, eps["quote"])
    if f is not None and (f["pe"] is not None or f["industry"]):
        upsert(conn, "fundamentals",
               ["market", "symbol", "as_of", "pe", "sector_pe", "eps_ttm", "shares_out",
                "sector", "industry", "basic_industry", "source"],
               ["market", "symbol", "as_of"],
               [("IN", sym, today, f["pe"], f["sector_pe"], f["eps_ttm"], f["shares_out"],
                 f["sector"], f["industry"], f["basic_industry"], "nse_quote")])  # fmt: skip
        stats["pe"] += f["pe"] is not None

    have_q = {(d, c) for d, c in conn.execute(
        "SELECT period_end, consolidated FROM quarterly_results WHERE market = 'IN' AND symbol = %s "
        "AND source IN ('nse_xbrl', 'nse_integrated') "
        "AND net_profit IS NOT NULL AND net_profit <> 0",  # a stored 0 is read again (older parser bug)
        (sym,))}  # fmt: skip
    want = max(RESULT_QUARTERS, history + 4)  # --history 8 also fills older quarters

    def integrated():
        r = client.get(INTEGRATED_URL.format(s=quote(sym)), api=True, xhr=True,
                       referer=INTEGRATED_PAGE)  # fmt: skip
        return parse_integrated_filings(r.json()) if r is not None else []

    def filings():
        r = client.get(FILINGS_URL.format(s=quote(sym)), api=True, xhr=True)
        return parse_filings(r.json()) if r is not None else []

    fl = [dict(f_, source="nse_integrated") for f_ in eps["integrated"].call(integrated) or []]
    if len({f_["period_end"] for f_ in fl}) < want:  # older quarters: the pre-2025 feed
        covered = {(f_["period_end"], f_["consolidated"]) for f_ in fl}
        fl += [dict(f_, source="nse_xbrl") for f_ in eps["filings"].call(filings) or []
               if (f_["period_end"], f_["consolidated"]) not in covered]  # fmt: skip
    fl.sort(key=lambda f_: f_["period_end"], reverse=True)
    if fl and (today - fl[0]["period_end"]).days <= 200:
        # one consistent series: consolidated when the company reports it for its latest quarter
        flavour = any(f_["consolidated"] for f_ in fl if f_["period_end"] == fl[0]["period_end"])
        rows = []
        for f_ in [x for x in fl if x["consolidated"] == flavour][:want]:
            if (f_["period_end"], flavour) in have_q:
                continue

            def xbrl(f_=f_):
                x = client.get(f_["xbrl"])
                return parse_results_xbrl(x.content, f_["period_end"]) if x is not None else {}

            q = eps["results_xbrl"].call(xbrl) or {}
            if q.get("revenue") is None and q.get("net_profit") is None:
                continue
            rows.append(("IN", sym, f_["period_end"], flavour, q.get("period_start") or f_["period_start"],
                         q.get("revenue"), q.get("net_profit"), q.get("eps"),
                         f_["filed_on"] or f_["period_end"] + dt.timedelta(days=60 if f_["period_end"].month == 3 else 45),
                         f_["source"], *quality_values(q)))  # fmt: skip
        if rows:
            stats["results"] += upsert(conn, "quarterly_results",
                ["market", "symbol", "period_end", "consolidated", "period_start", "revenue",
                 "net_profit", "eps", "available_on", "source", *QUALITY_COLS],
                ["market", "symbol", "period_end", "consolidated"], rows)  # fmt: skip

    def results():
        r = client.get(RESULTS_URL.format(s=quote(sym)), api=True, xhr=True)
        return parse_results(r.json()) if r is not None else []

    known = {(d, c) for d, c in conn.execute(
        "SELECT period_end, consolidated FROM quarterly_results WHERE market = 'IN' AND symbol = %s",
        (sym,))}  # fmt: skip
    rows = [
        x
        for x in (eps["results"].call(results) or [])
        if (x["period_end"], x["consolidated"]) not in known
    ]
    if rows:  # older quarters only: never overwrite a filed XBRL figure
        stats["results"] += upsert(conn, "quarterly_results",
            ["market", "symbol", "period_end", "consolidated", "period_start", "revenue",
             "net_profit", "eps", "available_on", "source"],
            ["market", "symbol", "period_end", "consolidated"],
            [("IN", sym, x["period_end"], x["consolidated"], x["period_start"], x["revenue"],
              x["net_profit"], x["eps"], x["available_on"], "nse_results") for x in rows])  # fmt: skip

    def master():
        h = client.get(HOLDINGS_URL.format(s=quote(sym)), api=True, xhr=True)
        return parse_holdings_master(h.json()) if h is not None else []

    filings = eps["holdings"].call(master) or []
    for k, filing in enumerate(filings[: max(history, 1) + 2]):
        cats: dict = {}
        if k < history and (sym, filing["period_end"]) not in have and filing["xbrl"]:

            def xbrl(url=str(filing["xbrl"])):
                x = client.get(url)
                return parse_shareholding_xbrl(x.content) if x is not None else {}

            cats = eps["xbrl"].call(xbrl) or {}
        fii, dii = cats.get("fii_pct"), cats.get("dii_pct")
        if fii is None and (sym, filing["period_end"]) in have:
            continue  # already parsed earlier; don't overwrite with a blank
        stats["holdings"] += upsert(conn, "shareholding",
            ["market", "symbol", "period_end", "promoter_pct", "fii_pct", "dii_pct", "mf_pct",
             "public_pct", "filed_on", "source"],
            ["market", "symbol", "period_end"],
            [("IN", sym, filing["period_end"], cats.get("promoter_pct") or filing["promoter_pct"],
              fii, dii, cats.get("mf_pct"), filing["public_pct"], filing["filed_on"], "nse_shp")])  # fmt: skip
        stats["fii"] += fii is not None


def probe(client: NseClient, sym: str) -> str:
    """What NSE returns for one symbol, and what the parsers make of it."""
    import json

    def shape(v, depth=0):
        if depth > 4:
            return "…"
        if isinstance(v, dict):
            return {k: shape(x, depth + 1) for k, x in list(v.items())[:60]}
        if isinstance(v, list):
            return [shape(v[0], depth + 1), f"({len(v)} items)"] if v else []
        return v if not isinstance(v, str) or len(v) < 60 else v[:57] + "..."

    out = []
    tries = [(f"quote {i + 1}", u, parse_quote) for i, u in enumerate(QUOTE_URLS)]
    tries += [
        ("integrated filing", INTEGRATED_URL, parse_integrated_filings),
        ("results filings", FILINGS_URL, parse_filings),
        ("results (old)", RESULTS_URL, parse_results),
        ("holdings", HOLDINGS_URL, parse_holdings_master),
    ]
    xbrl_url = res_xbrl = None
    for label, url, parse in tries:
        u = url.format(s=quote(sym))
        out.append(f"== {label}: {u}")
        try:
            ref = INTEGRATED_PAGE if "integrated" in label else QUOTE_PAGE.format(s=quote(sym))
            r = client.get(u, api=True, xhr=True, referer=ref)
        except Exception as e:  # noqa: BLE001 — report and carry on
            out.append(f"FAILED: {type(e).__name__}: {e}")
            continue
        if r is None:
            out.append("404 not found")
            continue
        try:
            j = r.json()
        except ValueError:
            out.append(f"not JSON ({len(r.content)} bytes): {r.text[:300]!r}")
            continue
        out.append(json.dumps(shape(j), indent=1, default=str)[:6000])
        parsed = parse(j)
        out.append(
            "parsed: " + json.dumps(parsed[:3] if isinstance(parsed, list) else parsed, default=str)
        )
        if label == "holdings" and parsed and parsed[0].get("xbrl"):
            xbrl_url = str(parsed[0]["xbrl"])
        if label in ("integrated filing", "results filings") and parsed and res_xbrl is None:
            res_xbrl = parsed[0]  # the newest quarter: integrated filing when it answers
    if res_xbrl:
        out.append(f"== results xbrl {res_xbrl['xbrl']}")
        try:
            x = client.get(res_xbrl["xbrl"])
            if x is not None:
                out.append(
                    "parsed: "
                    + json.dumps(parse_results_xbrl(x.content, res_xbrl["period_end"]), default=str)
                )
                names = sorted({_local(e.tag) for e in ET.fromstring(x.content).iter()
                                if re.search("revenue|income|profit|earnings", _local(e.tag), re.IGNORECASE)})  # fmt: skip
                out.append("revenue/profit elements: " + ", ".join(names[:40]))
        except Exception as e:  # noqa: BLE001
            out.append(f"FAILED: {type(e).__name__}: {e}")
    if xbrl_url:
        out.append(f"== xbrl {xbrl_url}")
        try:
            x = client.get(xbrl_url)
            if x is not None:
                out.append("parsed: " + json.dumps(parse_shareholding_xbrl(x.content)))
                names = sorted({_local(e.tag) for e in ET.fromstring(x.content).iter()
                                if _PCT_ELEMENT.search(_local(e.tag))})  # fmt: skip
                out.append("percentage elements: " + ", ".join(names[:30]))
        except Exception as e:  # noqa: BLE001
            out.append(f"FAILED: {type(e).__name__}: {e}")
    return "\n".join(out)


DISCOVER_PAGES = (
    "https://www.nseindia.com/companies-listing/corporate-integrated-filing",
    "https://www.nseindia.com/companies-listing/corporate-filings-financial-results",
    "https://www.nseindia.com/get-quotes/equity?symbol={s}",
)
_API_PATH = re.compile(r"""/api/[A-Za-z0-9_\-/]+(?:\?[A-Za-z0-9_=&%\-.{}$]*)?""")
_SCRIPT = re.compile(r"""<script[^>]+src=["']([^"']+\.js)["']""")


def discover(client: NseClient, sym: str = "RELIANCE", max_scripts: int = 80) -> str:
    """Lists the data addresses NSE's own pages call, read from the pages' JavaScript:
    how to find where a feed moved after a site rebuild."""
    from urllib.parse import urljoin

    found: dict[str, set[str]] = {}
    out = []
    for page in DISCOVER_PAGES:
        url = page.format(s=quote(sym))
        try:
            r = client.get(url, api=True)
        except Exception as e:  # noqa: BLE001
            out.append(f"{url}: FAILED {type(e).__name__}: {e}")
            continue
        if r is None:
            out.append(f"{url}: 404")
            continue
        html = r.text
        scripts = [urljoin(url, src) for src in _SCRIPT.findall(html)][:max_scripts]
        out.append(f"{url}: {len(html):,} bytes, {len(scripts)} scripts")
        for text, where in [(html, "page")] + [(None, s_) for s_ in scripts]:
            if text is None:
                try:
                    js = client.get(where)
                except Exception as e:  # noqa: BLE001
                    log.debug("script %s: %s", where, e)
                    continue
                text = js.text if js is not None else ""
            for m in _API_PATH.findall(text):
                found.setdefault(m, set()).add(page.split("/")[-1].split("?")[0])
    keys = sorted(found)
    hot = [
        k
        for k in keys
        if re.search(
            r"integrat|financ|result|sharehold|quarter|GetQuoteApi|NextApi", k, re.IGNORECASE
        )
    ]
    out.append(f"\n== {len(hot)} likely results/filing addresses")
    out += [f"  {k}   ({', '.join(sorted(found[k]))})" for k in hot]
    out.append(f"\n== all {len(keys)} /api/ addresses")
    out += [f"  {k}" for k in keys[:300]]
    return "\n".join(out)
