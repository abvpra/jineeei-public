"""News catalysts, step 4: "Movers explained" (after the close, both markets). Advice / research only.

The day's top 30 gainers and top 30 losers against the index (liquid universe of stocks only: no ETFs, ETNs or funds; return minus the index's
return), each with a cause, in this order of precedence:
  results         a results filing in the window (the line gives the stored revenue and profit with the change on the year before)
  news            a catalyst the reader found (the line names the type, the amount and the client when known) or any other company item that says
                  something (a generic "Updates" notice does not)
  exchange_query  NSE's "clarification on price / volume movement": the exchange asked the company and there is no news: "exchange query: no news"
  sector          only when there is no company item AND the stock moved the same way as its industry, within `sector_ratio` x the industry's median
                  move that day (the median over every stock of the day, not just the movers)
  none            "no news found"
The window runs from the PREVIOUS session's close to this session's close (so a weekend or a holiday is covered: 24 Nov filings explain 25 Nov);
nothing published after the close can explain that day's move. US news is matched to the company by its name as well as the ticker, and
leveraged-ETF launch news is noise. A one-line cause is written by the local model from the item only; it must name the item and every number
and every raised / lowered word in it is checked against the item, else a rule writes the line from the stored fields.
Stored as labels (`movers_explained`); a weekly tally counts the large moves with no news found (exchange queries included).
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import statistics

import numpy as np
import requests

from . import news_extract as nx
from .news_materiality import SCALE

log = logging.getLogger(__name__)
RESULTS_RE = re.compile(r"financial results|quarterly results|results for the (?:quarter|year|half)|outcome of board meeting|earnings", re.IGNORECASE)
EXCHANGE_QUERY_RE = re.compile(r"clarification[^.]{0,100}(?:price|volume|movement|spurt)|(?:price|volume)\s+movement|spurt\s+in\s+volume|"
                               r"increase\s+in\s+volume|unusual\s+(?:price|volume)", re.IGNORECASE)
GENERIC_HEAD = {"update", "updates", "general update", "general updates", "press release", "disclosure", "intimation", "announcement", "announcements",
                "outcome", "outcome of board meeting", "newspaper publication", "analysts/institutional investor meet/con. call updates",
                "analyst / investor meet", "investor presentation", "shareholders meeting", "certificate", "compliance"}  # fmt: skip
PREFIX_RE = re.compile(r"^(?:announcement under regulation 30[^-:–]*|disclosure under regulation[^-:–]*)[-–:]+\s*", re.IGNORECASE)
VACUOUS_RE = re.compile(r"due to (?:company |corporate )?(?:news|updates?|announcements?)|results date|on record|news flow|corporate action|general update|"
                        r"positive sentiment|negative sentiment|market sentiment|investor interest|company update|stock-specific", re.IGNORECASE)
STOP = {"company", "limited", "ltd", "inc", "corp", "announces", "announced", "announcement", "update", "updates", "stock", "shares", "share", "about",
        "after", "their", "which", "under", "regulation", "lodr", "intimation", "disclosure", "price", "target"}  # fmt: skip
TYPE_LABEL = {"order_win": "order win", "sales_update": "sales update", "approval": "approval", "acquisition": "acquisition",
              "buyback": "buyback", "fund_raise": "fund raise", "guidance": "guidance"}  # fmt: skip
TYPE_WORDS = {"order_win": ("order", "contract", "award", "loa", "bag", "win", "won", "secur"), "sales_update": ("sales", "volume", "dispatch", "production", "update"),
              "approval": ("approv", "clearance", "licen", "nod"), "acquisition": ("acqui", "merger", "stake", "buy"), "buyback": ("buyback", "buy-back", "buy back", "repurchase"),
              "fund_raise": ("rais", "fund", "qip", "issue", "placement", "rights", "preferential"), "guidance": ("guidance", "outlook", "forecast", "expect")}  # fmt: skip
CAUSE_LABEL = {"results": "results", "news": "news", "exchange_query": "exchange query: no news", "sector": "sector move", "none": "no news found"}
CAUSES = ("results", "news", "exchange_query", "sector", "none")


def load_config() -> dict:
    return nx.load_config()["movers"]


# ------------------------------------------------------------------ the day's movers
def last_session(conn, market: str) -> dt.date | None:
    return conn.execute("SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s", (market,)).fetchone()[0]


def index_return(conn, market: str, day: dt.date, cfg: dict) -> float | None:
    name = cfg["index"][market]
    if market == "IN":
        rows = conn.execute("SELECT close FROM index_daily WHERE market = 'IN' AND index_name = %s AND trade_date <= %s ORDER BY trade_date DESC LIMIT 2",
                            (name, day)).fetchall()  # fmt: skip
    else:
        rows = conn.execute("""SELECT o.close FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = 'US' AND i.symbol = %s
                               AND o.trade_date <= %s ORDER BY o.trade_date DESC LIMIT 2""", (name, day)).fetchall()  # fmt: skip
    return float(rows[0][0]) / float(rows[1][0]) - 1 if len(rows) == 2 and rows[1][0] else None


def day_returns(conn, market: str, day: dt.date) -> list[dict]:
    """[{symbol, ret, industry}] for the liquid universe on `day` (close to close; adjusted for corporate actions), stocks only: ETFs, ETNs, funds and
    leveraged products are left out (by type and by name)."""
    expr = ("COALESCE(o.close / NULLIF(o.prev_close, 0), o.close / NULLIF(p.close, 0)) - 1" if market == "IN"  # NSE's prev_close is adjusted on ex-dates
            else "COALESCE(o.adj_close, o.close) / NULLIF(COALESCE(p.adj_close, p.close), 0) - 1")  # fmt: skip
    rows = conn.execute(
        f"""SELECT i.symbol, i.industry, {expr}, i.name, i.asset_type
           FROM universe_snapshots u JOIN instruments i ON i.id = u.instrument_id
           JOIN ohlcv_daily o ON o.instrument_id = u.instrument_id AND o.trade_date = u.as_of
           JOIN ohlcv_daily p ON p.instrument_id = u.instrument_id
                AND p.trade_date = (SELECT max(trade_date) FROM ohlcv_daily WHERE instrument_id = u.instrument_id AND trade_date < u.as_of)
           WHERE u.universe = %s AND u.as_of = %s""", (f"{market}_LIQ", day)).fetchall()  # fmt: skip
    return [{"symbol": s, "industry": ind, "ret": float(r)} for s, ind, r, name, kind in rows
            if r is not None and np.isfinite(float(r)) and not nx.is_fund_like(name, kind or "Stock")]


def sector_stats(rets: list[dict]) -> dict[str, tuple[float, int]]:
    """{industry: (median return, number of stocks)} over EVERY stock of the day, not just the movers."""
    by: dict[str, list[float]] = {}
    for r in rets:
        if r.get("industry"):
            by.setdefault(r["industry"], []).append(r["ret"])
    return {k: (statistics.median(v), len(v)) for k, v in by.items()}


def top_movers(rets: list[dict], idx_ret: float, n: int) -> list[dict]:
    """The n biggest gainers and n biggest losers against the index, each with rel_ret, side and rank."""
    for r in rets:
        r["rel_ret"] = r["ret"] - idx_ret
    gain = sorted((r for r in rets if r["rel_ret"] > 0), key=lambda r: -r["rel_ret"])[:n]
    loss = sorted((r for r in rets if r["rel_ret"] < 0), key=lambda r: r["rel_ret"])[:n]
    return [r | {"side": "gain", "rank": i + 1} for i, r in enumerate(gain)] + [r | {"side": "loss", "rank": i + 1} for i, r in enumerate(loss)]


# ------------------------------------------------------------------ the news behind a move
def news_window(conn, market: str, day: dt.date, cfg: dict | None = None) -> tuple[dt.datetime, dt.datetime]:
    """From the PREVIOUS session's close to this session's close: a weekend or a holiday between them is covered. (No calendar: 24 hours before the open.)"""
    from ..calendars import expected_sessions

    o, c = nx.session_times(market, day)
    prev = [d for d in expected_sessions(conn, market, day - dt.timedelta(days=14), day) if d < day]
    return (nx.session_times(market, prev[-1])[1] if prev else o - dt.timedelta(hours=24)), c


def is_generic(headline: str | None, summary: str | None = None) -> bool:
    """A notice that says nothing about the business ("Announcement under Regulation 30 (LODR)-Updates") and has no attachment text to say more."""
    h = PREFIX_RE.sub("", (headline or "").strip()).strip(" -–:.").lower()
    return (not h or h in GENERIC_HEAD) and len((summary or "").strip()) < 25


def item_facts(headline: str | None, summary: str | None) -> str:
    """The item as the line may quote it: the headline, plus the attachment text when the headline is short."""
    h = re.sub(r"\s+", " ", (headline or "").strip())
    s = re.sub(r"\s+", " ", (summary or "").strip())
    return (h + (" — " + s[:200] if s and s.lower() != h.lower() and len(h) < 70 else ""))[:400]


def results_facts(conn, market: str, symbol: str, since: dt.datetime, day: dt.date) -> str | None:
    """The stored quarter that became known in the window: 'results for the quarter ended Sep 2026: revenue ₹1,234 cr (+12% y/y), profit ₹100 cr (-5% y/y)'."""
    row = conn.execute(
        """SELECT period_end, consolidated, revenue, net_profit FROM quarterly_results WHERE market = %s AND symbol = %s
           AND available_on BETWEEN %s AND %s AND (revenue IS NOT NULL OR net_profit IS NOT NULL) ORDER BY available_on DESC, consolidated DESC LIMIT 1""",
        (market, symbol, since.date(), day)).fetchone()  # fmt: skip
    if not row:
        return None
    pe, cons, rev, prof = row
    prev = conn.execute(
        """SELECT revenue, net_profit FROM quarterly_results WHERE market = %s AND symbol = %s AND consolidated = %s
           AND period_end BETWEEN %s AND %s ORDER BY period_end DESC LIMIT 1""",
        (market, symbol, cons, pe - dt.timedelta(days=380), pe - dt.timedelta(days=350))).fetchone()  # fmt: skip
    sc, cur = SCALE[market], "₹" if market == "IN" else "$"
    unit = " cr" if market == "IN" else "M"

    def part(label: str, now, before) -> str | None:
        if now is None:
            return None
        v = float(now) / sc
        txt = f"{label} {'-' if v < 0 else ''}{cur}{abs(v):,.0f}{unit}"
        if before is not None and float(before) > 0:
            txt += f" ({(float(now) / float(before) - 1) * 100:+.0f}% y/y)"
        return txt

    bits = [x for x in (part("revenue", rev, prev[0] if prev else None), part("profit", prof, prev[1] if prev else None)) if x]
    return f"results for the quarter ended {pe:%b %Y}: " + ", ".join(bits) if bits else None


def linked(conn, market: str, symbols: list[str], day: dt.date, cfg: dict) -> dict[str, dict]:
    """{symbol: {'results': [...], 'catalysts': [...], 'other': [...], 'exchange': [...]}} published inside the window (nothing after the close).
    Generic notices and leveraged-ETF news are left out; US items must be about the company (name or ticker tag), not only tagged with its ticker."""
    a, b = news_window(conn, market, day, cfg)
    out: dict[str, dict] = {s: {"results": [], "catalysts": [], "other": [], "exchange": []} for s in symbols}
    model = nx.load_config()["extract"]["model"]
    names: dict[str, str | None] = {}
    rivals: dict[str, list] = {}
    if market == "US":
        names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = 'US' AND symbol = ANY(%s)", (symbols,)).fetchall())

    def about(sym: str, head: str | None, summ: str | None) -> bool:
        if nx.is_fund_news(head):
            return False
        if market != "US":
            return True
        if sym not in rivals:
            rivals[sym] = nx.rival_tails(conn, market, sym, names.get(sym))
        return nx.entity_ok(sym, names.get(sym), head, summ, rivals[sym])

    cat_ids = set()
    for nid, sym, when, typ, amount, unit, bucket, head, tm, cp, per, direction in conn.execute(
        """SELECT news_id, symbol, published_at, type, amount, amount_unit, bucket, headline, release_timing, counterparty_name, period_text, direction
           FROM news_catalyst_items WHERE market = %s AND model = %s AND symbol = ANY(%s) AND published_at > %s AND published_at <= %s""", (market, model, symbols, a, b)):  # fmt: skip
        cat_ids.add(nid)
        if about(sym, head, None):
            out[sym]["catalysts"].append({"news_id": nid, "published_at": when, "type": typ, "amount": amount, "unit": unit, "bucket": bucket, "headline": head,
                                          "timing": tm, "client": cp, "period": per, "direction": direction})  # fmt: skip
    for nid, sym, when, head, summ in conn.execute(
        """SELECT id, symbol, published_at, headline, summary FROM news_items WHERE market = %s AND symbol = ANY(%s) AND published_at > %s AND published_at <= %s
           ORDER BY published_at DESC""", (market, symbols, a, b)):  # fmt: skip
        if nid in cat_ids or not about(sym, head, summ):
            continue
        item = {"news_id": nid, "published_at": when, "headline": head, "summary": summ, "facts": item_facts(head, summ)}
        if EXCHANGE_QUERY_RE.search(head or ""):
            out[sym]["exchange"].append(item)
        elif is_generic(head, summ):
            continue
        elif RESULTS_RE.search(head or ""):
            item["facts"] = results_facts(conn, market, sym, a, day) or item["facts"]
            out[sym]["results"].append(item)
        else:
            out[sym]["other"].append(item)
    for sym in symbols:  # a stored quarter that became known in the window names its figures even when its filing text was not kept
        if not out[sym]["results"]:
            f = results_facts(conn, market, sym, a, day)
            if f:
                out[sym]["results"].append({"news_id": None, "published_at": None, "headline": f, "facts": f})
    return out


def sector_explains(mover: dict, stats: dict, cfg: dict) -> str | None:
    """The facts when the stock moved the way its industry did: same direction, and no more than `sector_ratio` x the industry's median move, in an
    industry of at least `sector_min` stocks whose median moved at least `sector_min_move`."""
    st = stats.get(mover.get("industry"))
    if not st:
        return None
    med, n = st
    if n < int(cfg["sector_min"]) or abs(med) < float(cfg["sector_min_move"]) or (med > 0) != (mover["ret"] > 0):
        return None
    if abs(mover["ret"]) > float(cfg["sector_ratio"]) * abs(med):
        return None
    return f"{mover['industry']} median {med * 100:+.1f}% across {n} stocks"


def classify(mover: dict, news: dict, stats: dict, cfg: dict) -> dict:
    """The cause of one move, in the order of precedence: results, company news (the reader's catalysts first, biggest first), exchange query,
    sector (only without any company item), none."""
    if news["results"]:
        n = news["results"][0]
        return {"cause": "results", "news_id": n["news_id"], "news_type": "results", "facts": n["facts"]}
    if news["catalysts"]:
        n = max(news["catalysts"], key=lambda x: (nx_bucket(x["bucket"]), x["published_at"]))
        return {"cause": "news", "news_id": n["news_id"], "news_type": n["type"], "facts": n["headline"], "catalyst": n}
    if news["other"]:
        n = news["other"][0]
        return {"cause": "news", "news_id": n["news_id"], "news_type": None, "facts": n["facts"]}
    if news["exchange"]:
        n = news["exchange"][0]
        return {"cause": "exchange_query", "news_id": n["news_id"], "news_type": "exchange_query", "facts": "exchange query: no news"}
    sec = sector_explains(mover, stats, cfg)
    if sec:
        return {"cause": "sector", "news_id": None, "news_type": None, "facts": sec}
    return {"cause": "none", "news_id": None, "news_type": None, "facts": None}


def nx_bucket(b: str | None) -> int:
    return {"transformational": 4, "large": 3, "meaningful": 2, "small": 1}.get(b or "", 0)


def amount_str(cat: dict) -> str:
    if cat.get("amount") is None:
        return ""
    return f"₹{cat['amount']:,.0f} cr" if cat.get("unit") == "INR_cr" else f"${cat['amount']:,.0f}M"


def catalyst_phrase(cat: dict) -> str:
    """'order win ₹488 cr from the Ministry of Defence over 2 years (large)': the item by its type, amount, client and period."""
    bits = [TYPE_LABEL.get(cat["type"], cat["type"])]
    if amount_str(cat):
        bits.append(amount_str(cat))
    if cat.get("client"):
        bits.append(f"from {cat['client']}")
    if cat.get("period"):
        bits.append(f"over {cat['period']}")
    txt = " ".join(bits)
    return txt + (f" ({cat['bucket']})" if cat.get("bucket") and cat["bucket"] != "unsized" else "")


def rule_line(mover: dict, c: dict) -> str:
    """The line written from the stored fields: always names the item."""
    move = f"{mover['ret'] * 100:+.1f}%"
    if c["cause"] == "results":
        return f"{move}: {c['facts']}"[:240]
    if c["cause"] == "news":
        cat = c.get("catalyst")
        if cat:
            return f"{move}: {catalyst_phrase(cat)}"[:240]
        return f"{move}: {c['facts']}"[:240]
    if c["cause"] == "exchange_query":
        return f"{move}: exchange query: no news"
    if c["cause"] == "sector":
        return f"{move}: sector move, {c['facts']}"
    return f"{move}: no news found"


LINE_PROMPT = ("In ONE short sentence (at most 24 words) say why this stock moved, using only the facts given. Name the item: its type, the amount and the "
               "client when they are given. Do not add numbers, names or reasons that are not in the facts, do not turn a rise into a fall or the other way "
               "round, and do not write vague phrases like 'due to updates'. Reply with the sentence only.")
RAISE = re.compile(r"\b(?:rais(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|boost(?:s|ed)?|hik(?:e|es|ed|ing)|upgrad(?:e|es|ed|ing)|higher|widen(?:s|ed)?)\b", re.IGNORECASE)
LOWER = re.compile(r"\b(?:lower(?:s|ed|ing)?|cut(?:s|ting)?|reduc(?:e|es|ed|ing)|trim(?:s|med)?|downgrad(?:e|es|ed|ing)|slash(?:es|ed)?|decreas(?:e|es|ed|ing)|narrow(?:s|ed)?)\b", re.IGNORECASE)
PAIR = re.compile(r"(?:from\s+)?[\$₹]?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:to|->|→)\s*[\$₹]?\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)


def _dir(text: str) -> int:
    r, lo = bool(RAISE.search(text)), bool(LOWER.search(text))
    return 1 if r and not lo else -1 if lo and not r else 0


def facts_direction(facts: str) -> tuple[int, set[str]]:
    """(+1 / -1 / 0, the two numbers) of what the item says changed: from the 'A to B' pair when there is one, else from its raise / lower words."""
    m = PAIR.search(facts or "")
    if m:
        a, b = nx.canon(m.group(1)), nx.canon(m.group(2))
        try:
            fa, fb = float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))
        except ValueError:
            return 0, set()
        if fa != fb:
            return (1 if fb > fa else -1), {a, b}
    return _dir(facts or ""), set()


def names_item(text: str, c: dict) -> bool:
    """The sentence names the item: its type word and, when known, the amount and the client; or a content word of its headline."""
    low = text.lower()
    cat = c.get("catalyst")
    if cat:
        if not any(w in low for w in TYPE_WORDS.get(cat["type"], (cat["type"],))):
            return False
        if cat.get("amount") is not None and nx.canon(f"{cat['amount']:.8g}") not in nx.numbers_in(text) and amount_str(cat).lower() not in low:
            return False
        if cat.get("client"):
            first = re.findall(r"[a-z0-9]{3,}", cat["client"].lower())
            if first and first[0] not in low:
                return False
        return True
    if c["cause"] == "results":
        return "result" in low or "quarter" in low or "profit" in low or "revenue" in low
    words = {w for w in re.findall(r"[a-z]{5,}", (c.get("facts") or "").lower()) if w not in STOP}
    return any(w in low for w in words)


def line_ok(text: str, c: dict, facts: str) -> bool:
    """Every check a model-written sentence has to pass: no vacuous phrase, it names the item, every number is in the facts, and a raise / lower
    word agrees with the change the item states (the 170 -> 180 'lowered' error)."""
    if not text or len(text) > 240 or VACUOUS_RE.search(text):
        return False
    if not numbers_ok(text, facts):
        return False
    fd, _nums = facts_direction(c.get("facts") or "")
    td = _dir(text)
    if fd and td and fd != td:
        return False
    return names_item(text, c)


def llm_line(mover: dict, c: dict, cfg: dict, reader=None) -> str | None:
    """One sentence from the local model; None when the reader is off, or the sentence fails `line_ok` (the rule's line stands in)."""
    if not cfg.get("llm_line") or c["cause"] in ("none", "exchange_query", "sector") or reader is None:
        return None
    facts = f"The stock moved {mover['ret'] * 100:+.1f}% on the day ({mover['rel_ret'] * 100:+.1f}% against the index). Item: {c['facts']}"
    cat = c.get("catalyst")
    if cat:
        facts += f" Type: {TYPE_LABEL.get(cat['type'], cat['type'])}."
        if cat.get("amount") is not None:
            facts += f" Stated value: {cat['amount']:,.0f} {'rupees crore' if cat['unit'] == 'INR_cr' else 'million dollars'} ({cat['bucket']} for the company)."
        if cat.get("client"):
            facts += f" Client: {cat['client']}."
        if cat.get("period"):
            facts += f" Period: {cat['period']}."
    try:
        text = reader.sentence(LINE_PROMPT, facts)
    except Exception as e:  # noqa: BLE001 - the rule's line stands in
        log.warning("movers line failed: %s", e)
        return None
    text = (text or "").strip().strip('"')
    return text if line_ok(text, c, facts) else None


def numbers_ok(text: str, facts: str) -> bool:
    """Every number in the sentence is also in the facts (so the model added none)."""
    return nx.numbers_in(text) <= nx.numbers_in(facts) | {"1", "2", "3"}


class OllamaSentence(nx.OllamaExtractor):
    """The same server and model as the extractor, asked for one sentence."""

    def sentence(self, system: str, user: str) -> str:
        body = {"model": self.model, "stream": False, "think": False, "options": {"temperature": 0, "num_predict": 80},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}  # fmt: skip
        try:
            r = requests.post(f"{self.url}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "")
        except (requests.RequestException, ValueError) as e:
            raise nx.ReaderError(f"{type(e).__name__}: {e}"[:200]) from e


def make_reader():
    import os

    cfg = nx.load_config()
    r = OllamaSentence(cfg["extract"]["model"], os.environ.get("OLLAMA_URL", "http://localhost:11434"), 30)
    ok, _why = r.available()
    return r if ok else None


# ------------------------------------------------------------------ the run
def explain(conn, market: str, day: dt.date | None = None, cfg: dict | None = None, reader=None, store: bool = True) -> dict:
    """Labels the day's top movers and stores them. Returns {as_of, index_ret, rows, counts}."""
    cfg = cfg or load_config()
    day = day or last_session(conn, market)
    if day is None:
        return {"ok": False, "reason": f"no {market} prices yet", "rows": []}
    idx = index_return(conn, market, day, cfg)
    if idx is None:
        return {"ok": False, "as_of": day, "reason": f"no {cfg['index'][market]} return on {day}", "rows": []}
    rets = day_returns(conn, market, day)
    if not rets:
        return {"ok": False, "as_of": day, "reason": f"no {market}_LIQ universe snapshot on {day}", "rows": []}
    stats = sector_stats(rets)
    movers = top_movers(rets, idx, int(cfg["top"]))
    news = linked(conn, market, [m["symbol"] for m in movers], day, cfg)
    since = news_window(conn, market, day, cfg)[0]
    big = float(cfg["big_move"][market])
    rows = []
    for m in movers:
        c = classify(m, news[m["symbol"]], stats, cfg)
        text = llm_line(m, c, cfg, reader)
        rows.append({"market": market, "as_of": day, "symbol": m["symbol"], "side": m["side"], "ret": m["ret"], "rel_ret": m["rel_ret"], "rank": m["rank"],
                     "cause": c["cause"], "news_id": c["news_id"], "news_type": c["news_type"], "cause_text": text or rule_line(m, c),
                     "llm": text is not None, "big": abs(m["rel_ret"]) >= big, "window_from": since})  # fmt: skip
    if store:
        conn.execute("DELETE FROM movers_explained WHERE market = %s AND as_of = %s", (market, day))
        for r in rows:
            conn.execute(
                """INSERT INTO movers_explained (market, as_of, symbol, side, ret, rel_ret, rank, cause, news_id, news_type, cause_text, llm, big, window_from)
                   VALUES (%(market)s, %(as_of)s, %(symbol)s, %(side)s, %(ret)s, %(rel_ret)s, %(rank)s, %(cause)s, %(news_id)s, %(news_type)s,
                           %(cause_text)s, %(llm)s, %(big)s, %(window_from)s)""", r)  # fmt: skip
        conn.commit()
    counts = {k: sum(r["cause"] == k for r in rows) for k in CAUSES}
    return {"ok": True, "as_of": day, "index_ret": idx, "rows": rows, "counts": counts, "window_from": since.isoformat()}


# ------------------------------------------------------------------ the page and the weekly tally
def latest(conn, market: str, day: dt.date | None = None) -> dict:
    day = day or conn.execute("SELECT max(as_of) FROM movers_explained WHERE market = %s", (market,)).fetchone()[0]
    if day is None:
        return {"as_of": None, "gain": [], "loss": [], "counts": {}}
    rows = conn.execute("""SELECT symbol, side, ret, rel_ret, rank, cause, news_id, news_type, cause_text, llm, big, window_from FROM movers_explained
                           WHERE market = %s AND as_of = %s ORDER BY side, rank""", (market, day)).fetchall()  # fmt: skip
    keys = ["symbol", "side", "ret", "rel_ret", "rank", "cause", "news_id", "news_type", "cause_text", "llm", "big", "window_from"]
    items = [dict(zip(keys, r, strict=True)) for r in rows]
    wf = next((r["window_from"] for r in items if r["window_from"]), None)
    for r in items:
        r["cause_label"] = CAUSE_LABEL.get(r["cause"], r["cause"])
        r.pop("window_from")
    return {"as_of": day.isoformat(), "window_from": wf.isoformat() if wf else None, "gain": [r for r in items if r["side"] == "gain"],
            "loss": [r for r in items if r["side"] == "loss"], "counts": {k: sum(r["cause"] == k for r in items) for k in CAUSES},
            "weekly": weekly_no_news(conn, market)}


def weekly_no_news(conn, market: str, weeks: int = 8) -> list[dict]:
    """Per ISO week (newest first): large movers among the top lists, and how many of them had no news found (an exchange query counts as none)."""
    rows = conn.execute(
        """SELECT date_trunc('week', as_of)::date AS wk, count(*) FILTER (WHERE big), count(*) FILTER (WHERE big AND cause IN ('none', 'exchange_query'))
           FROM movers_explained WHERE market = %s GROUP BY 1 ORDER BY 1 DESC LIMIT %s""", (market, weeks)).fetchall()  # fmt: skip
    return [{"week": w.isoformat(), "large": int(a), "no_news": int(b)} for w, a, b in rows]


def weekly_line(conn, market: str) -> str | None:
    w = weekly_no_news(conn, market, 1)
    if not w or not w[0]["large"]:
        return None
    x = w[0]
    return f"📊 Movers explained {market}, week of {x['week']}: {x['large']} large movers in the top lists, {x['no_news']} with no news found."
