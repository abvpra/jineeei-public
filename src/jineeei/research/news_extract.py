"""News catalysts, step 1: read every new announcement / news item and store what it says (advice / research only).

  prefilter     a cheap keyword filter in front of the model (order, contract, LoA, award, wins, sales, volume, dispatch,
                approval, acquisition, buyback, fund-raise, guidance ...); routine and noise items never reach it
  text          India: the NSE announcement's PDF (first pages), falling back to the headline and attachment text; US: the
                headline and summary
  extract       the local model (qwen3.5:4b on Ollama) copies what the item says as JSON: type, amount as written, unit word,
                counterparty (govt / private / export), period, year-on-year growth for sales updates, repeat client,
                first-of-kind. It never computes: the CODE converts lakh / crore / million to INR crore or USD million
  validate      every number kept (amount, growth, order book, period) must be found in the text. A number the model gives that
                is not in the text is dropped and listed in `dropped`; the item keeps its type but loses the number
  timing        release timing from the publish stamp: pre_open / market_hours / after_close / holiday, plus the session of the
                last close before it (the gap's base) and day 1 = the first session whose OPEN comes after publication

Everything is keyed by (news item, model): resumable, newest first, skipped cleanly when the reader is off.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import time
import tomllib
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import requests

from ..config import CONFIG_DIR

log = logging.getLogger(__name__)

TYPES = ("order_win", "sales_update", "approval", "acquisition", "buyback", "fund_raise", "guidance")
SYNONYMS = {
    "order": "order_win", "orders": "order_win", "contract": "order_win", "contract_win": "order_win", "award": "order_win",
    "loa": "order_win", "order_received": "order_win", "sales": "sales_update", "business_update": "sales_update",
    "monthly_update": "sales_update", "volume": "sales_update", "dispatch": "sales_update", "production": "sales_update",
    "approvals": "approval", "regulatory_approval": "approval", "acquire": "acquisition", "merger": "acquisition", "mna": "acquisition",
    "buy_back": "buyback", "share_buyback": "buyback", "fundraise": "fund_raise", "fund_raising": "fund_raise", "qip": "fund_raise",
    "rights_issue": "fund_raise", "preferential": "fund_raise", "outlook": "guidance", "forecast": "guidance",
}  # fmt: skip
COUNTERPARTIES = ("govt", "private", "export", "unknown")
TZ = {"IN": "Asia/Kolkata", "US": "America/New_York"}
OPEN = {"IN": dt.time(9, 15), "US": dt.time(9, 30)}
CLOSE = {"IN": dt.time(15, 30), "US": dt.time(16, 0)}
UNIT = {"IN": "INR_cr", "US": "USD_m"}
TIMINGS = ("pre_open", "market_hours", "after_close", "holiday")


class ReaderError(RuntimeError):
    """The reader could not read one item (server down, bad reply)."""


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "news_catalysts.toml", "rb") as f:
        return tomllib.load(f)


# ------------------------------------------------------------------ the keyword pre-filter
def _words(words: list[str]) -> re.Pattern:
    """Word-start match of any listed word or phrase ("order" also matches "orders"; "loa" does not match "loan")."""
    def one(w: str) -> str:  # short words match exactly ("loa" is not "loan"); longer ones allow a plural or tense ending
        tail = r"(?![a-z0-9])" if len(w) <= 4 else r"[a-z]{0,2}(?![a-z0-9])"
        return re.escape(w).replace(r"\ ", r"[\s\-]+") + tail

    alts = "|".join(one(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9])(?:{alts})", re.IGNORECASE)


def prefilter(headline: str | None, summary: str | None, cfg: dict | None = None) -> bool:
    """True when an item may be a catalyst: an include word in the headline or attachment text and no exclude phrase in the headline."""
    pf = (cfg or load_config())["prefilter"]
    head = headline or ""
    if _words(pf["exclude"]).search(head) and not _words(["order", "contract", "award", "acquisition", "buyback"]).search(head):
        return False
    return bool(_words(pf["include"]).search(f"{head} {summary or ''}"))


def sql_pattern(cfg: dict | None = None) -> str:
    """A broad Postgres regex of the include words (the Python `prefilter` decides; this only thins the rows read)."""
    words = (cfg or load_config())["prefilter"]["include"]
    return r"\m(" + "|".join(re.escape(w).replace(r"\ ", r"[[:space:]-]+") for w in words) + ")"


# ------------------------------------------------------------------ numbers
NUM_RE = re.compile(r"(?<![\d,])\d[\d,]*(?:\.\d+)?")
WORD_NUMS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
             "eleven": 11, "twelve": 12}  # fmt: skip


def canon(x) -> str | None:
    """A number in one spelling: '1,250.00' -> '1250', 2,50,00,000 -> '25000000', 12.50 -> '12.5'. None when it is not a number."""
    try:
        v = float(str(x).replace(",", "").replace(" ", "").lstrip("+-").rstrip("%"))
    except ValueError:
        return None
    return f"{v:.8g}"


def numbers_in(text: str) -> set[str]:
    """Every number written in the text, in canonical spelling (Indian digit grouping included)."""
    out = set()
    for m in NUM_RE.finditer(text or ""):
        c = canon(m.group(0))
        if c:
            out.add(c)
    return out


def number_found(x, text_numbers: set[str]) -> bool:
    c = canon(x)
    return c is not None and c in text_numbers


CR_PER = {  # a number in this unit word -> INR crore
    "crore": 1.0, "crores": 1.0, "cr": 1.0, "cr.": 1.0, "lakh": 0.01, "lakhs": 0.01, "lac": 0.01, "lacs": 0.01,
    "million": 0.1, "mn": 0.1, "mln": 0.1, "billion": 100.0, "bn": 100.0, "thousand": 0.0001, "rupees": 1e-7, "inr": 1e-7, "rs": 1e-7,
}  # fmt: skip
USD_M_PER = {"million": 1.0, "mn": 1.0, "m": 1.0, "mln": 1.0, "billion": 1000.0, "bn": 1000.0, "b": 1000.0, "thousand": 0.001,
             "dollars": 1e-6, "usd": 1e-6, "$": 1e-6}  # fmt: skip


def to_standard(value: float, unit_word: str | None, market: str) -> float | None:
    """The stated number and its unit word -> INR crore (India) or USD million (US). None when the unit is unknown or the currency
    is not the market's (a US order in rupees is not converted: nothing guesses an exchange rate)."""
    u = (unit_word or "").strip().lower().replace("rs.", "rs").rstrip(".")
    for tag in ("inr ", "rs ", "usd ", "us$ ", "₹", "$"):
        u = u.removeprefix(tag).strip()
    table = CR_PER if market == "IN" else USD_M_PER
    if u in table:
        return float(value) * table[u]
    u2 = u.split()[-1] if u.split() else ""
    return float(value) * table[u2] if u2 in table else None


def _num(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(str(v).replace(",", "").strip().rstrip("%"))
    except ValueError:
        return None


def period_months(text: str | None) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?|" + "|".join(WORD_NUMS) + r")[\s\-]*(year|yr|month|week)s?", text or "", re.IGNORECASE)
    if not m:
        return None
    n = WORD_NUMS.get(m.group(1).lower(), None)
    n = float(n if n is not None else m.group(1))
    return n * {"year": 12.0, "yr": 12.0, "month": 1.0, "week": 12 / 52}[m.group(2).lower()]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").casefold()).strip()


# ------------------------------------------------------------------ validating what the model said
def clean(raw: dict, text: str, market: str, cfg: dict | None = None) -> dict | None:
    """The model's JSON -> a row, or None when it is not a catalyst. Numbers not found in `text` are dropped (listed in `dropped`);
    amounts are converted to INR crore / USD million here, not by the model."""
    cfg = cfg or load_config()
    t = str(raw.get("type") or "").strip().lower().replace(" ", "_").replace("-", "_")
    t = SYNONYMS.get(t, t)
    if t not in TYPES:
        return None
    nums = numbers_in(text)
    dropped: list[str] = []
    out: dict = {"type": t, "amount_unit": UNIT[market]}

    def number_with_unit(field: str, unit_field: str):
        stated = raw.get(field)
        if stated in (None, "", "null"):
            return None, None
        v = _num(stated)
        if v is None or not number_found(stated, nums):
            dropped.append(field)
            return None, None
        std = to_standard(v, raw.get(unit_field), market)
        if std is None:
            dropped.append(f"{field}_unit")
            return None, None
        return std, f"{stated} {raw.get(unit_field) or ''}".strip()

    out["amount"], out["amount_text"] = number_with_unit("amount", "amount_unit")
    out["order_book"], _ = number_with_unit("order_book", "order_book_unit")
    y = raw.get("yoy_pct")
    out["yoy_pct"] = None
    if y not in (None, "", "null"):
        v = _num(y)
        if v is None or not number_found(abs(v), nums):
            dropped.append("yoy_pct")
        else:
            out["yoy_pct"] = v
    p = raw.get("period")
    out["period_text"], out["period_months"] = None, None
    if p not in (None, "", "null"):
        months = period_months(str(p))
        word_ok = _norm(str(p)) in _norm(text)
        pn = re.search(r"\d+(?:\.\d+)?", str(p))
        if months is not None and (word_ok or (pn and number_found(pn.group(0), nums))):
            out["period_text"], out["period_months"] = str(p)[:40], months
        else:
            dropped.append("period")
    cp = str(raw.get("counterparty") or "unknown").strip().lower()
    out["counterparty"] = cp if cp in COUNTERPARTIES else "unknown"
    name = raw.get("counterparty_name")
    out["counterparty_name"] = None
    if name and str(name).strip().lower() not in ("null", "none", "unknown"):
        if _norm(str(name)) in _norm(text):
            out["counterparty_name"] = str(name).strip()[:120]
        else:
            dropped.append("counterparty_name")
    d = raw.get("direction")
    try:
        d = max(-1, min(1, round(float(d))))
    except (TypeError, ValueError):
        d = (cfg["materiality"]["direction"] or {}).get(t, 0)
    out["direction"] = d
    for k in ("repeat_client", "first_of_kind"):
        v = raw.get(k)
        out[k] = v if isinstance(v, bool) else None
    out["dropped"] = dropped
    out["validated"] = not any(x in dropped for x in ("amount", "amount_unit", "order_book", "order_book_unit", "yoy_pct", "period"))
    return out


# ------------------------------------------------------------------ funds and the right company
FUND_RE = re.compile(
    r"\b(?:etf|etn|etp|fund|index fund|bees|2x|3x|-1x|-2x|-3x|leveraged|inverse|ultra(?:pro|short)?|direxion|proshares|microsectors|"
    r"defiance|tradr|graniteshares|roundhill|vaneck|ishares|spdr|invesco qqq)\b", re.IGNORECASE)
CORP_WORDS = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "llc", "lp", "sa", "nv", "ag", "holdings", "holding",
              "group", "the", "class", "common", "stock", "ordinary", "shares", "share", "adr", "ads", "american", "depositary", "new", "a", "b", "c"}  # fmt: skip
EXCHANGE_TAG = re.compile(r"\b(?:NYSE(?:\s*(?:ARCA|American|MKT))?|NASDAQ|AMEX|CBOE|OTC(?:QB|QX)?|BATS)\s*[:\-]\s*([A-Z]{1,5}(?:[.\-][A-Z])?)\b")


FUND_NEWS_RE = re.compile(r"\b(?:etf|etfs|etn|etns|leveraged|2x|3x|-1x|-2x|-3x|inverse|ultrapro|ultrashort|bull(?:ish)? and bear)\b", re.IGNORECASE)


def is_fund_news(headline: str | None) -> bool:
    """A headline about an ETF / ETN or a leveraged product (a fund launch, a fund's holdings): noise for a company's catalysts and movers."""
    return bool(headline and FUND_NEWS_RE.search(headline))


def is_fund_like(name: str | None, asset_type: str | None = None) -> bool:
    """An ETF / ETN / fund or a leveraged product: not a company, so no company news and no catalyst for it."""
    if asset_type and asset_type not in ("Stock", "Equity"):
        return True
    return bool(name and FUND_RE.search(name))


def name_core(name: str | None) -> list[str]:
    """The company's name without legal suffixes: 'Oracle Corporation' -> ['oracle']; 'Hyperliquid Strategies Inc' -> ['hyperliquid', 'strategies']."""
    words = re.findall(r"[a-z0-9&]+", (name or "").lower().replace("'s", ""))
    while words and words[-1] in CORP_WORDS:
        words.pop()
    return [w for w in words if w not in ("the",)] or []


OTHER_ENTITY_HINTS = {"commodity", "commodities", "capital", "energy", "resources", "mining", "bancorp", "bank", "financial", "pharma", "pharmaceuticals",
                      "therapeutics", "biosciences", "realty", "partners", "acquisition", "ventures", "royalty", "metals", "minerals", "gold", "silver"}  # fmt: skip


def entity_ok(symbol: str, name: str | None, headline: str | None, summary: str | None = None, rivals: list[tuple[str, ...]] | None = None) -> bool:
    """True when the text is about THIS company, not only tagged with its ticker. Strong: an exchange tag or cash tag with the ticker
    ("NYSE: ORCL", "$ORCL", "(ORCL)"). Otherwise the company's name (legal suffixes dropped) must appear as whole words, and a one-word name
    must not run on into the name of another company ("Oracle Commodity": the next word is a hint of another entity, or continues the name
    of another listed company, given in `rivals` as the words that follow the shared first word). A text that tags only OTHER tickers is not
    this company."""
    text = f"{headline or ''} {summary or ''}"
    sym = symbol.upper()
    tags = {t.upper() for t in EXCHANGE_TAG.findall(text)}
    if sym in tags or re.search(rf"\${re.escape(sym)}\b", text) or re.search(rf"\({re.escape(sym)}\)", text):
        return True
    if tags:  # tagged with other companies only
        return False
    core = name_core(name)
    if not core:
        return False
    pat = r"\b" + r"[\s\-]+".join(re.escape(w) for w in core) + r"(?:'s)?\b"
    for m in re.finditer(pat, text, re.IGNORECASE):
        if len(core) >= 2:
            return True
        tail = [w.lower() for w in re.findall(r"[A-Za-z&]+", text[m.end() : m.end() + 40])[:3]]
        if tail and (tail[0] in OTHER_ENTITY_HINTS or any(tuple(tail[: len(r)]) == tuple(r) for r in (rivals or []))):
            continue  # "Oracle Commodity ..." is another company
        return True
    return False


def rival_tails(conn, market: str, symbol: str, name: str | None) -> list[tuple[str, ...]]:
    """For a one-word company name: the words that follow it in the names of OTHER listed companies ('oracle' -> ('commodity', 'holding'))."""
    core = name_core(name)
    if len(core) != 1:
        return []
    out = []
    for (other,) in conn.execute("SELECT name FROM instruments WHERE market = %s AND symbol <> %s AND name ILIKE %s AND asset_type = 'Stock' LIMIT 50",
                                 (market, symbol, core[0] + " %")):  # fmt: skip
        w = name_core(other)
        if len(w) > 1 and w[0] == core[0]:
            out.append(tuple(w[1:3]))
    return out


# ------------------------------------------------------------------ release timing
def session_times(market: str, day: dt.date) -> tuple[dt.datetime, dt.datetime]:
    """(open, close) of a session as UTC-aware datetimes. US early closes come from the exchange calendar."""
    tz = ZoneInfo(TZ[market])
    o = dt.datetime.combine(day, OPEN[market], tz)
    c = dt.datetime.combine(day, CLOSE[market], tz)
    if market == "US":
        try:
            from ..calendars import _xcal

            c = _xcal("XNYS").session_close(day.isoformat()).to_pydatetime().astimezone(tz)
        except Exception:  # noqa: BLE001 - outside the calendar's range: the normal close
            log.debug("no early-close data for %s", day)
    return o.astimezone(dt.UTC), c.astimezone(dt.UTC)


def release_timing(market: str, ts: dt.datetime, sessions: list[dt.date]) -> dict:
    """When an item became known relative to the sessions (`sessions` = sorted session dates around it):

      timing        pre_open (a session day, before the open), market_hours, after_close, holiday (no session that day)
      ref_session   the session of the last close before the item (the base of the gap); None when sessions start too late
      first_session day 1: the first session whose open is after the item; None when it is beyond `sessions`
    """
    if ts.tzinfo is None:
        raise ValueError("publish time needs a time zone")
    ts_utc = ts.astimezone(dt.UTC)
    local = ts.astimezone(ZoneInfo(TZ[market])).date()
    ref = first = None
    for d in sessions:
        o, c = session_times(market, d)
        if c <= ts_utc:
            ref = d
        if o > ts_utc and first is None:
            first = d
    if local in set(sessions):
        o, c = session_times(market, local)
        timing = "pre_open" if ts_utc < o else "market_hours" if ts_utc < c else "after_close"
    else:
        timing = "holiday"
    return {"timing": timing, "ref_session": ref, "first_session": first}


# ------------------------------------------------------------------ the reader (Ollama)
PROMPT = (
    "You read one stock-exchange filing or news item and COPY what it says. Reply with JSON only, with these keys:\n"
    '{"type": one of order_win|sales_update|approval|acquisition|buyback|fund_raise|guidance|other,\n'
    ' "direction": -1, 0 or 1 (the effect on the share price as the item reads),\n'
    ' "amount": the TOTAL order / deal / buyback / raise value AS WRITTEN (digits only, e.g. "1,250.5"; the total when several orders are listed and a total is written), or null,\n'
    ' "amount_unit": the unit word as written next to it (crore, lakh, million, billion, rupees, dollars), or null,\n'
    ' "counterparty": govt, private, export or unknown (who gave the order),\n'
    ' "counterparty_name": the customer\'s name as written, or null,\n'
    ' "period": the order or contract period as written (e.g. "3 years"), or null,\n'
    ' "yoy_pct": for a sales / volume update the year-on-year growth AS WRITTEN (digits, negative if a fall), or null,\n'
    ' "order_book": the order book after this order AS WRITTEN (digits), or null, with "order_book_unit",\n'
    ' "repeat_client": true / false / null (a repeat order from the same client),\n'
    ' "first_of_kind": true / false / null (the first such order, approval or product for the company)}\n'
    "Rules: copy numbers exactly as written; never add, convert or estimate a number; use null when the text does not say. "
    "Use type other for results, meeting notices, routine compliance and anything that is not one of the listed types."
)


@dataclass
class OllamaExtractor:
    model: str
    url: str = "http://localhost:11434"
    timeout: float = 90
    name: str = "ollama"

    def available(self) -> tuple[bool, str]:
        try:
            r = requests.get(f"{self.url}/api/tags", timeout=3)
            r.raise_for_status()
            have = [m["name"] for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError):
            return False, f"Ollama is not answering at {self.url}"
        if self.model not in have and f"{self.model}:latest" not in have:
            return False, f"model {self.model} isn't pulled (ollama pull {self.model})"
        return True, ""

    def _chat(self, body: dict) -> dict:
        """One chat call with a WALL-CLOCK cap: `timeout` is also the most the whole item may take. requests' own timeout only limits each wait for
        bytes, so a model that trickles (or an Ollama that hangs after accepting the call) could hold an item for much longer."""
        import json

        deadline = time.monotonic() + self.timeout
        r = requests.post(f"{self.url}/api/chat", json=body, timeout=(5, self.timeout), stream=True)
        try:
            r.raise_for_status()
            chunks = []
            for part in r.iter_content(8192):
                chunks.append(part)
                if time.monotonic() > deadline:
                    raise ReaderError(f"Ollama took longer than {self.timeout:g}s for one item")
            return json.loads(b"".join(chunks).decode("utf-8", "replace"))
        finally:
            r.close()

    def extract(self, text: str) -> dict:
        import json

        body = {"model": self.model, "stream": False, "think": False, "format": "json",
                "options": {"temperature": 0, "num_predict": 400},
                "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}]}  # fmt: skip
        try:
            content = self._chat(body).get("message", {}).get("content", "")
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if not m:
                raise ReaderError(f"no JSON in reply: {content[:80]!r}")
            return json.loads(m.group(0))
        except ReaderError:
            raise
        except (requests.RequestException, ValueError) as e:
            raise ReaderError(f"{type(e).__name__}: {e}"[:200]) from e


def make_reader(cfg: dict | None = None):
    import os

    cfg = cfg or load_config()
    return OllamaExtractor(cfg["extract"]["model"], os.environ.get("OLLAMA_URL", "http://localhost:11434"), float(cfg["extract"]["timeout"]))


# ------------------------------------------------------------------ the item's text
def pdf_text(content: bytes, pages: int = 3) -> str:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    return "\n".join((p.extract_text() or "") for p in reader.pages[:pages])


def item_text_status(item: dict, client=None, cfg: dict | None = None, sleep=time.sleep, pages: int | None = None,
                     chars: int | None = None, pause: bool = True) -> tuple[str, str, str]:
    """(text, source, pdf_status). India with a PDF link: the headline and attachment text, then the PDF's first pages (source 'pdf',
    status 'ok'); a missing or unreadable PDF falls back to the headline and attachment text (source 'text_only', status 'fetch_failed',
    'no_text_layer' for a scanned file, 'no_url' when there is no link). The US has no PDFs ('not_needed')."""
    cfg = cfg or load_config()
    ex = cfg["extract"]
    base = (item.get("headline") or "").strip()
    if item.get("summary") and item["summary"].strip() != base:
        base += "\n" + item["summary"].strip()
    limit = int(chars or ex["text_chars"])
    if item["market"] != "IN":
        return base[:limit], "text_only", "not_needed"
    if not item.get("url"):
        return base[:limit], "text_only", "no_url"
    if client is None:
        return base[:limit], "text_only", "fetch_failed"
    status = "fetch_failed"
    try:
        if pause:
            sleep(float(ex["pdf_pause"]))
        r = client.get(item["url"])
        body = pdf_text(r.content, int(pages or ex["pdf_pages"])) if r is not None else ""
        if body.strip():
            return (base + "\n---\n" + re.sub(r"[ \t]+", " ", body))[:limit], "pdf", "ok"
        status = "no_text_layer" if r is not None else "fetch_failed"
    except Exception as e:  # noqa: BLE001 - one bad file falls back to the headline
        log.warning("news PDF %s %s: %s", item.get("symbol"), item.get("url"), e)
    return base[:limit], "text_only", status


def item_text(item: dict, client=None, cfg: dict | None = None, sleep=time.sleep) -> tuple[str, str]:
    """(text, source) of `item_text_status`."""
    t, src, _st = item_text_status(item, client, cfg, sleep)
    return t, src


# ------------------------------------------------------------------ one item
def read_item(item: dict, reader, client, sessions: list[dt.date], cfg: dict | None = None, sleep=time.sleep) -> dict:
    """{status, row?, error?}: status 'extracted' (row to store), 'not_a_catalyst', or 'failed'. `item` has news_id, market, symbol,
    published_at (aware), headline, summary, url."""
    cfg = cfg or load_config()
    text, source, pdf_status = item_text_status(item, client, cfg, sleep)
    if not text.strip():
        return {"status": "no_text"}
    try:
        raw = reader.extract(text)
    except ReaderError as e:
        return {"status": "failed", "error": str(e)}
    row = clean(raw, text, item["market"], cfg)
    if row is None:
        return {"status": "not_a_catalyst"}
    if pdf_status == "ok" and row.get("amount") is None:
        pdf_status = "ok_3p"  # only the first pages were read; the amount pass reads further
    t = release_timing(item["market"], item["published_at"], sessions)
    row |= {"news_id": item["news_id"], "market": item["market"], "symbol": item["symbol"], "published_at": item["published_at"],
            "release_timing": t["timing"], "first_session": t["first_session"], "ref_session": t["ref_session"],
            "text_source": source, "pdf_status": pdf_status, "pdf_attempts": int(item.get("market") == "IN" and pdf_status != "no_url"),
            "headline": (item.get("headline") or "")[:500], "url": item.get("url")}  # fmt: skip
    return {"status": "extracted", "row": row}


# ------------------------------------------------------------------ database
COLS = ["news_id", "model", "prompt_version", "market", "symbol", "published_at", "release_timing", "first_session", "ref_session", "type",
        "direction", "amount", "amount_unit", "amount_text", "counterparty", "counterparty_name", "period_text", "period_months",
        "yoy_pct", "order_book", "repeat_client", "first_of_kind", "text_source", "pdf_status", "pdf_attempts", "validated", "dropped", "headline", "url"]  # fmt: skip


def scope_symbols(conn, market: str, since: dt.date, cfg: dict | None = None) -> set[str]:
    """India: stocks that were in IN_LIQ on any day since `since`, plus the latest top (500 + extra) by 20-session average traded value.
    US: stocks that were in US_LIQ on any day since `since`."""
    cfg = cfg or load_config()
    syms = {r[0] for r in conn.execute(
        "SELECT DISTINCT i.symbol FROM universe_snapshots s JOIN instruments i ON i.id = s.instrument_id "
        "WHERE s.universe = %s AND s.as_of >= %s", (f"{market}_LIQ", since))}  # fmt: skip
    if market == "IN":
        extra = int(cfg["extract"]["extra_by_turnover"])
        last = conn.execute("SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = 'IN'").fetchone()[0]
        if last is not None:
            syms |= {r[0] for r in conn.execute(
                """SELECT i.symbol FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id
                   WHERE i.market = 'IN' AND i.series = 'EQ' AND i.asset_type = 'Stock' AND o.trade_date > %s
                   GROUP BY i.symbol HAVING count(*) >= 10
                   ORDER BY avg(COALESCE(o.turnover, o.close * o.volume)) DESC NULLS LAST LIMIT %s""",
                (last - dt.timedelta(days=30), 500 + extra))}  # fmt: skip
    return drop_funds(conn, market, syms)


def drop_funds(conn, market: str, symbols: set[str]) -> set[str]:
    """`symbols` without ETFs, ETNs, funds and leveraged products (by type and by name)."""
    if not symbols:
        return symbols
    bad = {sym for sym, name, kind in conn.execute("SELECT symbol, name, asset_type FROM instruments WHERE market = %s AND symbol = ANY(%s)",
                                                  (market, sorted(symbols))) if is_fund_like(name, kind)}  # fmt: skip
    return symbols - bad


def pending(conn, market: str, model: str, version: int, since: dt.date, symbols: set[str], limit: int, cfg: dict | None = None,
            mark_other: bool = True) -> list[dict]:
    """Stored items that pass the pre-filter and have not been read (a failed one is retried up to max_attempts), newest first. US items that
    are about another company than the one they are tagged with (`entity_ok`) are marked 'other_entity' and left out (with `mark_other`)."""
    cfg = cfg or load_config()
    rows = conn.execute(
        """SELECT n.id, n.symbol, n.published_at, n.headline, n.summary, n.url FROM news_items n
           WHERE n.market = %s AND n.published_at >= %s AND n.symbol = ANY(%s) AND n.headline ~* %s
             AND NOT EXISTS (SELECT 1 FROM news_catalyst_seen s WHERE s.news_id = n.id AND s.model = %s
                             AND (s.status <> 'failed' OR s.attempts >= %s))
           ORDER BY n.published_at DESC LIMIT %s""",
        (market, since, sorted(symbols), sql_pattern(cfg), model, int(cfg["extract"]["max_attempts"]), limit * 4)).fetchall()  # fmt: skip
    names: dict[str, str | None] = {}
    rivals: dict[str, list] = {}
    if market == "US" and rows:
        names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = 'US' AND symbol = ANY(%s)", (sorted({r[1] for r in rows}),)).fetchall())
    out = []
    for nid, sym, when, head, summ, url in rows:
        if not prefilter(head, summ, cfg):
            continue
        if is_fund_news(head):
            if mark_other:
                mark_seen(conn, nid, model, "other_entity")
            continue
        if market == "US":
            if sym not in rivals:
                rivals[sym] = rival_tails(conn, market, sym, names.get(sym))
            if not entity_ok(sym, names.get(sym), head, summ, rivals[sym]):
                if mark_other:
                    mark_seen(conn, nid, model, "other_entity")
                continue
        out.append({"news_id": nid, "market": market, "symbol": sym, "published_at": when, "headline": head,
                    "summary": summ or "", "url": url})  # fmt: skip
        if len(out) >= limit:
            break
    if mark_other:
        conn.commit()
    return out


def mark_seen(conn, news_id: str, model: str, status: str, error: str | None = None) -> None:
    conn.execute(
        """INSERT INTO news_catalyst_seen (news_id, model, status, attempts, last_error) VALUES (%s, %s, %s, 1, %s)
           ON CONFLICT (news_id, model) DO UPDATE SET status = EXCLUDED.status, last_error = EXCLUDED.last_error,
             attempts = news_catalyst_seen.attempts + 1, updated_at = now()""", (news_id, model, status, error))


def store_row(conn, row: dict, model: str, version: int) -> None:
    vals = {**row, "model": model, "prompt_version": version}
    ph = ", ".join(["%s"] * len(COLS))
    upd = ", ".join(f"{c} = EXCLUDED.{c}" for c in COLS if c not in ("news_id", "model"))
    conn.execute(f"INSERT INTO news_catalyst_items ({', '.join(COLS)}) VALUES ({ph}) ON CONFLICT (news_id, model) DO UPDATE SET {upd}",
                 [vals[c] for c in COLS])  # fmt: skip


def run_extraction(conn, market: str, reader, client, *, limit: int | None = None, max_minutes: float | None = None, since: dt.date | None = None,
                   cfg: dict | None = None, sleep=time.sleep, clock=time.monotonic, stop=None) -> dict:  # fmt: skip
    """Reads up to `limit` pending items (newest first), stores the catalysts, marks every item seen. Returns counts.
    Ends cleanly, with `stopped` saying why and the rest left for the next run, when: the time budget (`max_minutes`) is used, `stop()` turns
    true (SIGTERM from systemd), the reader fails `max_consecutive_failures` items in a row (Ollama hung or down), or the reader is off.
    Progress is logged every `progress_every` items."""
    cfg = cfg or load_config()
    ex = cfg["extract"]
    limit = int(limit or ex["nightly_batch"])
    since = since or (dt.date.today() - dt.timedelta(days=int(ex["since_days"])))
    out = {"market": market, "read": 0, "extracted": 0, "not_a_catalyst": 0, "no_text": 0, "failed": 0, "dropped_numbers": 0,
           "stopped": None, "pending_after": None}  # fmt: skip
    ok, why = reader.available() if hasattr(reader, "available") else (True, "")
    if not ok:
        out["stopped"] = why
        return out
    from ..calendars import expected_sessions

    syms = scope_symbols(conn, market, since, cfg)
    todo = pending(conn, market, ex["model"], int(ex["prompt_version"]), since, syms, limit, cfg)
    if not todo:
        out["pending_after"] = 0
        return out
    lo = min(i["published_at"] for i in todo).date() - dt.timedelta(days=10)
    sessions = expected_sessions(conn, market, lo, dt.date.today() + dt.timedelta(days=14))
    t0 = clock()
    model, version = ex["model"], int(ex["prompt_version"])
    breaker, in_a_row, every = int(ex.get("max_consecutive_failures", 5)), 0, max(1, int(ex.get("progress_every", 10)))
    log.info("news-extract %s: %d item(s) to read, budget %s", market, len(todo), f"{max_minutes:g} min" if max_minutes else "none")
    for item in todo:
        if stop is not None and stop():
            out["stopped"] = "stopped on request (the service was told to stop): the rest is read next run"
            break
        if max_minutes and (clock() - t0) / 60 > max_minutes:
            out["stopped"] = f"time budget of {max_minutes:g} minutes used"
            break
        r = read_item(item, reader, client, sessions, cfg, sleep)
        out["read"] += 1
        out[r["status"]] = out.get(r["status"], 0) + 1
        in_a_row = in_a_row + 1 if r["status"] == "failed" else 0
        if out["read"] % every == 0:
            log.info("news-extract %s: %d/%d read (%d extracted, %d failed) after %.0fs", market, out["read"], len(todo), out["extracted"], out["failed"], clock() - t0)
        if r["status"] == "extracted":
            store_row(conn, r["row"], model, version)
            out["dropped_numbers"] += len(r["row"]["dropped"])
            mark_seen(conn, item["news_id"], model, "extracted")
        else:
            mark_seen(conn, item["news_id"], model, r["status"], r.get("error"))
        if out["read"] % 20 == 0:
            conn.commit()
        if breaker and in_a_row >= breaker:
            out["stopped"] = f"the reader failed {in_a_row} items in a row (Ollama hung or down): stopped, the rest is read next run"
            break
    conn.commit()
    out["pending_after"] = progress(conn, market, cfg, syms)["to_read"]
    log.info("news-extract %s: done, %d read, %d extracted, %d failed, %s left%s", market, out["read"], out["extracted"], out["failed"], out["pending_after"],
             f" ({out['stopped']})" if out["stopped"] else "")
    return out


# ------------------------------------------------------------------ the amount from the attachment (India)
AMOUNT_TYPES = ("order_win", "acquisition", "buyback", "fund_raise", "approval")
PDF_FIELDS = ("amount", "amount_text", "counterparty", "counterparty_name", "period_text", "period_months", "order_book")


def pdf_pass(conn, market: str, reader, client, *, limit: int | None = None, max_minutes: float | None = None, cfg: dict | None = None,
             sleep=time.sleep, clock=time.monotonic, stop=None) -> dict:  # fmt: skip
    """India: reads the attachment PDF of stored items that have a type but no amount (NSE subjects like "Bagging/Receiving of orders/contracts"
    carry none), newest first, and fills the amount, client, period and duration. The text the model reads is the headline, the attachment text
    and the PDF's first `pass_pages` pages; every number it gives must be found in THAT text (the same grounding check as the first reading), so a
    figure that is not in the PDF is dropped. A field already stored is never overwritten. The client paces the downloads like the business-updates
    reader. Items whose PDF could not be fetched are tried again up to max_attempts; a scanned PDF is marked and left. Returns counts."""
    cfg = cfg or load_config()
    ex = cfg["extract"]
    limit = int(limit or ex["pass_batch"])
    out = {"market": market, "tried": 0, "filled": 0, "no_amount": 0, "fetch_failed": 0, "no_text_layer": 0, "stopped": None}
    if market != "IN" or client is None:
        return out
    ok, why = reader.available() if hasattr(reader, "available") else (True, "")
    if not ok:
        out["stopped"] = why
        return out
    rows = conn.execute(
        """SELECT news_id, model, symbol, published_at, headline, url, type, counterparty, counterparty_name, period_text, period_months, order_book
           FROM news_catalyst_items WHERE market = %s AND amount IS NULL AND type = ANY(%s) AND url IS NOT NULL
             AND (pdf_status IS NULL OR pdf_status IN ('fetch_failed', 'ok_3p')) AND pdf_attempts < %s
           ORDER BY published_at DESC LIMIT %s""", (market, list(AMOUNT_TYPES), int(ex["max_attempts"]), limit)).fetchall()  # fmt: skip
    t0 = clock()
    for nid, model, sym, when, head, url, typ, cp, cpn, per_t, per_m, book in rows:
        if stop is not None and stop():
            out["stopped"] = "stopped on request (the service was told to stop)"
            break
        if max_minutes and (clock() - t0) / 60 > max_minutes:
            out["stopped"] = f"time budget of {max_minutes:g} minutes used"
            break
        summ = conn.execute("SELECT summary FROM news_items WHERE id = %s", (nid,)).fetchone()
        item = {"market": market, "symbol": sym, "headline": head, "summary": (summ[0] if summ else "") or "", "url": url}
        text, _src, status = item_text_status(item, client, cfg, sleep, pages=int(ex["pass_pages"]), chars=int(ex["pass_chars"]), pause=False)
        out["tried"] += 1
        sets: dict = {}
        new_status = status
        if status == "ok":
            try:
                row = clean(reader.extract(text), text, market, cfg)
            except ReaderError as e:
                row, new_status = None, "fetch_failed"
                log.warning("news pdf pass %s: %s", sym, e)
            if row and row.get("amount") is not None:
                got = {"amount": row["amount"], "amount_text": row["amount_text"]}
                got["counterparty"] = row["counterparty"] if cp in (None, "unknown") and row["counterparty"] != "unknown" else cp
                got["counterparty_name"] = cpn or row["counterparty_name"]
                got["period_text"], got["period_months"] = (per_t, per_m) if per_t else (row["period_text"], row["period_months"])
                got["order_book"] = book if book is not None else row["order_book"]
                sets.update(got | {"text_source": "pdf", "validated": row["validated"], "dropped": row["dropped"], "bucket": None, "mat_rev_pct": None,
                                   "mat_mcap_pct": None, "mat_book_pct": None})  # fmt: skip
                out["filled"] += 1
            else:
                out["no_amount"] += 1
        else:
            out[status] = out.get(status, 0) + 1
        sets |= {"pdf_status": new_status}
        cols = ", ".join(f"{k} = %s" for k in sets)
        conn.execute(f"UPDATE news_catalyst_items SET {cols}, pdf_attempts = pdf_attempts + 1, pdf_read_at = now() WHERE news_id = %s AND model = %s",
                     [*sets.values(), nid, model])  # fmt: skip
        if out["tried"] % 10 == 0:
            conn.commit()
    conn.commit()
    return out


# ------------------------------------------------------------------ how far the reading has got
def progress(conn, market: str, cfg: dict | None = None, symbols: set[str] | None = None) -> dict:
    """The backfill's position: items in scope that pass the pre-filter, how many were read and how many are left, what came out, and how many
    are still unsized or without an amount. Stored by the nightly run for the tab (the page never computes it)."""
    cfg = cfg or load_config()
    ex = cfg["extract"]
    model = ex["model"]
    since = dt.date.today() - dt.timedelta(days=int(ex["since_days"]))
    syms = symbols if symbols is not None else scope_symbols(conn, market, since, cfg)
    maxa = int(ex["max_attempts"])
    total = read = failed = 0
    by_status: dict[str, int] = {}
    for head, summ, st, att in conn.execute(
        """SELECT n.headline, left(n.summary, 400), s.status, s.attempts FROM news_items n
           LEFT JOIN news_catalyst_seen s ON s.news_id = n.id AND s.model = %s
           WHERE n.market = %s AND n.published_at >= %s AND n.symbol = ANY(%s) AND n.headline ~* %s""",
        (model, market, since, sorted(syms), sql_pattern(cfg))):  # fmt: skip
        if st == "other_entity" or not prefilter(head, summ, cfg):
            continue
        total += 1
        if st is not None and (st != "failed" or att >= maxa):
            read += 1
            by_status[st] = by_status.get(st, 0) + 1
        elif st == "failed":
            failed += 1
    span = conn.execute("SELECT min(published_at), max(published_at) FROM news_items WHERE market = %s AND symbol = ANY(%s)", (market, sorted(syms))).fetchone()
    it = conn.execute(
        """SELECT count(*), count(*) FILTER (WHERE amount IS NOT NULL), count(*) FILTER (WHERE bucket IS NOT NULL AND bucket <> 'unsized'),
                  count(*) FILTER (WHERE bucket = 'unsized'), count(*) FILTER (WHERE amount IS NULL AND type = ANY(%s) AND pdf_status IN ('fetch_failed', 'no_text_layer', 'no_url')),
                  max(extracted_at) FROM news_catalyst_items WHERE market = %s AND model = %s""", (list(AMOUNT_TYPES), market, model)).fetchone()  # fmt: skip
    last = conn.execute("SELECT max(updated_at) FROM news_catalyst_seen s JOIN news_items n ON n.id = s.news_id WHERE n.market = %s AND s.model = %s",
                        (market, model)).fetchone()[0]
    batch = int(ex["nightly_batch"])
    return {"market": market, "as_of": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "since": since.isoformat(), "stocks": len(syms),
            "total": total, "read": read, "to_read": max(total - read, 0), "retrying": failed, "by_status": by_status,
            "news_from": span[0].date().isoformat() if span and span[0] else None, "news_to": span[1].date().isoformat() if span and span[1] else None,
            "items": int(it[0]), "with_amount": int(it[1]), "sized": int(it[2]), "unsized": int(it[3]), "amount_unreachable": int(it[4]),
            "last_read": last.isoformat(timespec="seconds") if last else None, "nightly_batch": batch,
            "nights_left": -(-max(total - read, 0) // batch) if batch else None}  # fmt: skip


def store_progress(conn, market: str, extra: dict | None = None, cfg: dict | None = None) -> dict:
    """Saves `progress` (plus `extra`, e.g. the reasons items are unsized) as the run the tab reads."""
    import json

    p = progress(conn, market, cfg) | (extra or {})
    conn.execute("INSERT INTO news_catalyst_runs (kind, market, result) VALUES ('progress', %s, %s)", (market, json.dumps(p, default=str)))
    conn.commit()
    return p
