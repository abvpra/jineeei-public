"""Every check on an order the AI manager proposes. Pure: no database, no network, no clock; the caller passes the facts in a
GuardContext (api.py builds it from the database), so each rule can be tested on its own. Nothing is taken from the model on trust.

Order shape (JSON; unknown keys are refused, and a price, quantity or share count is never accepted: the fill engine uses stored prices):
  buy    {symbol, side:"buy", money, entry:{type:"open"} | {type:"limit", valid_days, below_pct?}, target, stop | thesis, max_hold_days,
          confidence, reason, sources:[url], add_plan?, funded_by?, edge_pct?}
  `funded_by` (buy only, entry {type:"open"}): a held symbol the buy replaces. Accepting it creates a paired sell_all of that stock for the same open; the engine
  fills the sell first and cancels the buy if the sell does not fill. `edge_pct` (required with it) is the expected edge of the new stock over the old one.
  sell   {symbol, side:"sell", money | full:true, entry?:{type:"open"} | {type:"limit", valid_days, above_pct?}, confidence, reason, sources:[url]}
  revise {symbol, side:"revise", target?, stop?, max_hold_days?, confidence, reason, sources:[url]}   (a held stock's plan; once a day per stock)
  `kind` is accepted as another name for `side`. money is in the market's currency; target / stop / below_pct / above_pct are percents (target 8 =
  +8% from the fill; for a revise, from the plan's entry price); reason is at most two lines; confidence is 1 to 100; add_plan (buy only) says
  the stock may be added to when it is under water (averaging down planned at entry). A sell frees its cash only when it fills, not in the batch.

Rules (config/manager.toml): 10% per stock, at most 8 open, at least 10% cash, rubber sizing (a buy uses at most 25% of free cash; too small is refused:
switch instead), a switch needs a held-long-enough stock, a numeric comparison and an edge above fees + the hurdle (at most 2 a week), a turnover brake over
the last 5 sessions, no averaging down unless planned at entry, the symbol in the liquid universe, not Evaluator red; every number in `reason` / `thesis` must be in the brief or the
stock data the model was shown (the stock chat's checker, 0.5%); every URL in `sources` must be in this run's real web search results."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .transcript import normalize_url

KEYS = {"symbol", "side", "kind", "money", "full", "entry", "target", "stop", "thesis", "max_hold_days", "confidence", "reason", "sources", "add_plan", "funded_by", "edge_pct"}
PRICE_KEYS = {"price", "prices", "limit", "limit_price", "qty", "quantity", "shares", "avg_price", "entry_price", "target_price", "stop_price", "fill"}
SYMBOL = re.compile(r"^[A-Z0-9][A-Z0-9&._-]{0,19}$")
URL_OK = re.compile(r"^https?://[^\s<>\"']{4,300}$", re.IGNORECASE)
REASON_LINE = 220
MAX_THESIS = 200
MAX_PRICE_FIELDS_NOTE = "prices are never taken from the model; fills use stored prices"


@dataclass
class Position:
    symbol: str
    cost: float  # money put in and not yet sold
    value: float  # at the last close (the cost when no close is known)
    underwater: bool = False
    add_plan: bool = False  # the order that opened it allowed adding when under water
    pending: bool = False  # only a buy order that has not filled yet (it counts toward the limits, but there is nothing to sell or revise)


@dataclass
class Book:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)

    @property
    def equity(self) -> float:
        return self.cash + sum(p.value for p in self.positions.values())


@dataclass
class GuardContext:
    market: str
    cfg: dict  # config/manager.toml
    book: Book
    last_close: dict[str, float] = field(default_factory=dict)  # symbol -> the last stored close (a buy under one share is too_small); empty = not checked
    held_sessions: dict[str, int] = field(default_factory=dict)  # held symbol -> sessions held (a switch needs min_hold_sessions)
    switches_week: int = 0  # accepted switches of this market in this ISO week, before this batch
    turnover_recent: float = 0.0  # money bought + sold by the manager in the last turnover_sessions sessions (owner overrides and plan exits excluded), before this batch
    round_trip_fee_pct: float | None = None  # fees of a buy and a sell, percent of the money; None = worked out from config/costs.toml
    universe: set[str] | None = None  # the liquid universe's symbols; None = could not be read (then every buy is refused)
    evaluator: dict[str, str] = field(default_factory=dict)  # symbol -> red | amber | green
    allowed_numbers: list[float] = field(default_factory=list)  # every number in what the model was shown, plus its own order's
    search_urls: set[str] = field(default_factory=set)  # normalised URLs the run's WebSearch calls returned
    number_checker: Callable[[str, list[float], dict], list[dict]] | None = None
    plans: dict[str, dict] = field(default_factory=dict)  # symbol -> the open plan {target_pct, stop_pct, thesis, max_hold_days}
    revised_today: set[str] = field(default_factory=set)  # stocks whose plan was already revised today
    pending_sells: set[str] = field(default_factory=set)  # stocks with a sell order waiting to fill
    require_checked: bool = False  # a buy needs a get_stock / get_stocks result for its symbol in this run (config [checks]); off for the unit tests of the other rules
    checked: set[str] = field(default_factory=set)  # symbols this run was served a fact pack for
    queries: list[str] = field(default_factory=list)  # this run's WebSearch queries, from its stored transcript
    names: dict[str, str] = field(default_factory=dict)  # symbol -> company name as served
    min_searches: int = 0  # a buy needs this many searches naming the company (0 = not checked)
    require_brief: bool = False  # every order needs all parts of the brief served to this run (config [checks] require_all_parts); off for the unit tests of the other rules
    brief_parts: int | None = None  # how many parts the brief this run was served has (None: no brief part was served)
    brief_read: set[int] = field(default_factory=set)  # the part numbers this run was served


@dataclass
class Decision:
    seq: int
    symbol: str | None
    status: str  # accepted | rejected
    codes: list[str]
    reasons: list[str]
    order: dict  # normalised when it parsed, the raw one when it did not
    money: float | None = None

    @property
    def why(self) -> str:
        return "ok" if self.status == "accepted" else "; ".join(self.reasons)

    def as_dict(self) -> dict:
        return {"seq": self.seq, "symbol": self.symbol, "status": self.status, "why": self.why, "codes": self.codes}


Err = tuple[str, str]


def _num(v, lo: float, hi: float, name: str, errs: list[Err], integer: bool = False) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        errs.append(("schema", f"{name} must be a number"))
        return None
    if integer and float(v) != int(v):
        errs.append(("schema", f"{name} must be a whole number"))
        return None
    if not lo <= v <= hi:
        errs.append(("schema", f"{name} must be between {lo:g} and {hi:g} (got {v:g})"))
        return None
    return float(v)


# ----------------------------------------------------------------------------- schema
def parse_order(raw, cfg: dict) -> tuple[dict | None, list[Err]]:
    """The order in normal form, or None with every schema error. Checks the shape only; the rules come after."""
    errs: list[Err] = []
    if not isinstance(raw, dict):
        return None, [("schema", "an order must be a JSON object")]
    g = cfg["guardrails"]
    bad_price = sorted(k for k in raw if k in PRICE_KEYS)
    if bad_price:
        errs.append(("price_from_model", f"{', '.join(bad_price)}: {MAX_PRICE_FIELDS_NOTE}; give money, and percents for target / stop / limit"))
    unknown = sorted(k for k in raw if k not in KEYS and k not in PRICE_KEYS)
    if unknown:
        errs.append(("schema", f"unknown field(s): {', '.join(unknown)}"))
    sym = raw.get("symbol")
    if not isinstance(sym, str) or not SYMBOL.match(sym.strip().upper()):
        errs.append(("schema", "symbol must be a stock symbol such as RELIANCE or AAPL"))
        sym = None
    else:
        sym = sym.strip().upper()
    side = raw.get("side", raw.get("kind"))
    if "side" in raw and "kind" in raw and raw["kind"] != raw["side"]:
        errs.append(("schema", "side and kind disagree; give one of them"))
    if side not in ("buy", "sell", "revise"):
        errs.append(("schema", 'side must be "buy", "sell" or "revise"'))
        side = None
    full = raw.get("full", False)
    if not isinstance(full, bool):
        errs.append(("schema", "full must be true or false"))
        full = False
    if side == "revise":
        money = None
        if "money" in raw or "full" in raw:
            errs.append(("schema", "a revise has no money"))
    elif side == "sell" and full:
        money = None
        if "money" in raw:
            errs.append(("schema", "give money (a partial sell) or full:true, not both"))
    else:
        if full and side == "buy":
            errs.append(("schema", "full applies to a sell only"))
        money = _num(raw.get("money"), 0.01, 1e12, "money", errs) if "money" in raw else (errs.append(("schema", "money is required (or full:true for a sell)")) or None)
    conf = _num(raw.get("confidence"), 1, 100, "confidence", errs) if "confidence" in raw else (errs.append(("schema", "confidence (1 to 100) is required")) or None)
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        errs.append(("schema", "reason is required (at most two lines)"))
        reason = None
    else:
        lines = [x.strip() for x in reason.strip().splitlines() if x.strip()]
        if len(lines) > 2 or len(" ".join(lines)) > 2 * REASON_LINE:
            errs.append(("schema", f"reason must be at most {2 * REASON_LINE} characters (1–2 lines)"))
        reason = "\n".join(lines)[: 2 * REASON_LINE + 1]
    srcs = raw.get("sources", [])
    clean_src: list[str] = []
    if not isinstance(srcs, list) or len(srcs) > int(cfg["citations"]["max_sources"]):
        errs.append(("schema", f"sources must be a list of at most {cfg['citations']['max_sources']} URLs"))
    else:
        for u in srcs:
            if not isinstance(u, str) or not URL_OK.match(u.strip()):
                errs.append(("schema", "every source must be an http(s) URL"))
                break
            clean_src.append(u.strip())
    out: dict = {"symbol": sym, "side": side, "money": money, "confidence": conf, "reason": reason, "sources": clean_src}
    if side == "sell":
        out["full"] = bool(full)
    if side == "buy":
        ent = raw.get("entry")
        if not isinstance(ent, dict) or ent.get("type") not in ("open", "limit") or set(ent) - {"type", "valid_days", "below_pct"}:
            errs.append(("schema", 'entry must be {"type":"open"} or {"type":"limit","valid_days":1-10,"below_pct":0.1-10}'))
        elif ent["type"] == "open":
            out["entry"] = {"type": "open"}
        else:
            e2: list[Err] = []
            vd = _num(ent.get("valid_days"), 1, 10, "entry.valid_days", e2, integer=True)
            bp = _num(ent["below_pct"], 0.1, 10, "entry.below_pct", e2) if "below_pct" in ent else None
            errs += e2
            out["entry"] = {"type": "limit", "valid_days": int(vd) if vd else None, **({"below_pct": bp} if bp is not None else {})}
        out["target"] = _num(raw.get("target"), 0.5, float(g["max_target_pct"]), "target (percent gain)", errs) if "target" in raw else (errs.append(("schema", "target (percent gain) is required")) or None)
        has_stop, has_thesis = raw.get("stop") is not None, raw.get("thesis") is not None
        if has_stop == has_thesis:
            errs.append(("schema", "give either stop (percent loss) or thesis (the reason to leave), not both and not neither"))
        if has_stop:
            out["stop"] = _num(raw["stop"], 0.5, float(g["max_stop_pct"]), "stop (percent loss)", errs)
        if has_thesis:
            th = raw["thesis"]
            if not isinstance(th, str) or not th.strip() or len(th.strip()) > MAX_THESIS:
                errs.append(("schema", f"thesis must be text of at most {MAX_THESIS} characters"))
            else:
                out["thesis"] = th.strip()
        mh = _num(raw.get("max_hold_days"), 1, float(g["max_hold_days_cap"]), "max_hold_days", errs, integer=True) if "max_hold_days" in raw else (errs.append(("schema", "max_hold_days is required")) or None)
        out["max_hold_days"] = int(mh) if mh else None
        ap = raw.get("add_plan", False)
        if not isinstance(ap, bool):
            errs.append(("schema", "add_plan must be true or false"))
        out["add_plan"] = bool(ap) if isinstance(ap, bool) else False
        fb = raw.get("funded_by")
        if fb is not None:
            if not isinstance(fb, str) or not SYMBOL.match(fb.strip().upper()):
                errs.append(("schema", "funded_by must be the symbol of a held stock"))
            else:
                out["funded_by"] = fb.strip().upper()
                if out.get("entry") != {"type": "open"}:
                    errs.append(("schema", 'a switch (funded_by) uses entry {"type":"open"} on both legs'))
            out["edge_pct"] = _num(raw.get("edge_pct"), 0, 100, "edge_pct", errs) if "edge_pct" in raw else (errs.append(("schema", "edge_pct (the expected edge in percent) is required with funded_by")) or None)
        elif "edge_pct" in raw:
            errs.append(("schema", "edge_pct goes with funded_by"))
    elif side == "sell":
        extra = [k for k in ("target", "stop", "thesis", "max_hold_days", "add_plan", "funded_by", "edge_pct") if k in raw]
        if extra:
            errs.append(("schema", f"a sell has no {', '.join(extra)}"))
        ent = raw.get("entry", {"type": "open"})
        if not isinstance(ent, dict) or ent.get("type") not in ("open", "limit") or set(ent) - {"type", "valid_days", "above_pct"}:
            errs.append(("schema", 'a sell entry must be {"type":"open"} or {"type":"limit","valid_days":1-10,"above_pct":0.1-40}'))
        elif ent["type"] == "open":
            out["entry"] = {"type": "open"}
        else:
            e2: list[Err] = []
            vd = _num(ent.get("valid_days"), 1, 10, "entry.valid_days", e2, integer=True)
            ap = _num(ent["above_pct"], 0.1, float(g["max_target_pct"]), "entry.above_pct", e2) if "above_pct" in ent else None
            errs += e2
            out["entry"] = {"type": "limit", "valid_days": int(vd) if vd else None, **({"above_pct": ap} if ap is not None else {})}
    elif side == "revise":
        extra = [k for k in ("entry", "thesis", "add_plan", "funded_by", "edge_pct") if k in raw]
        if extra:
            errs.append(("schema", f"a revise has no {', '.join(extra)}"))
        got = False
        if raw.get("target") is not None:
            out["target"] = _num(raw["target"], 0.5, float(g["max_target_pct"]), "target (percent gain)", errs)
            got = True
        if raw.get("stop") is not None:
            out["stop"] = _num(raw["stop"], 0.5, float(g["max_stop_pct"]), "stop (percent loss)", errs)
            got = True
        if raw.get("max_hold_days") is not None:
            mh = _num(raw["max_hold_days"], 1, float(g["max_hold_days_cap"]), "max_hold_days", errs, integer=True)
            out["max_hold_days"] = int(mh) if mh else None
            got = True
        if not got:
            errs.append(("schema", "a revise must change target, stop or max_hold_days"))
    return (None if errs else out), errs


# ----------------------------------------------------------------------------- rules
def _own_numbers(order: dict) -> list[float]:
    out: list[float] = []
    for k in ("money", "target", "stop", "max_hold_days", "confidence", "edge_pct"):
        v = order.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out += [float(v), float(v) / 100]
    ent = order.get("entry") or {}
    out += [float(ent[k]) for k in ("valid_days", "below_pct", "above_pct") if isinstance(ent.get(k), (int, float))]
    return out


def _default_checker(text: str, allowed: list[float], cfg: dict) -> list[dict]:
    from ..research.stock_chat import (
        check_numbers,  # the stock chat's checker: same tolerance, same exemptions
    )

    return check_numbers(text, allowed, {"numbers": cfg["numbers"]})


def check_numbers_in_text(order: dict, ctx: GuardContext) -> list[Err]:
    allowed = [*ctx.allowed_numbers, *_own_numbers(order)]
    checker = ctx.number_checker or _default_checker
    errs: list[Err] = []
    for field_name in ("reason", "thesis"):
        text = order.get(field_name)
        if not text:
            continue
        bad = checker(text, allowed, ctx.cfg)
        if bad:
            shown = ", ".join(b["text"].strip() for b in bad[:5])
            errs.append(("number_mismatch", f"{field_name}: {shown} not in the brief or the stock data you were shown (within {float(ctx.cfg['numbers']['tolerance']):.1%}); quote only numbers you were given"))
    return errs


def check_sources(order: dict, ctx: GuardContext) -> list[Err]:
    errs: list[Err] = []
    for u in order.get("sources") or []:
        if normalize_url(u) not in ctx.search_urls:
            errs.append(("citation", f"source not in this run's web search results: {u[:120]}"))
    return errs


# ----------------------------------------------------------------------------- did the run look at the stock, and search for what could be wrong
COMPANY_SUFFIX = {"ltd", "limited", "inc", "incorporated", "corp", "corporation", "co", "company", "plc", "the", "of", "and", "holdings", "holding", "group", "class", "common", "stock", "shares", "ordinary"}
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
FILLER = {"news", "latest", "update", "updates", "today", "now", "stock", "stocks", "share", "shares", "price", "prices", "live", "recent", "headlines", "this", "week", "month", "year", "after", "about", "on", "in", "for", "and", "the"}
_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(str(text or "").lower().replace("&", " and "))


def company_words(symbol: str, name: str | None) -> list[str]:
    """The words that name the company: its served name without legal suffixes (the first two decide), e.g. "Shyam Metalics and Energy Ltd" -> shyam, metalics."""
    w = [x for x in _words(name or "") if x not in COMPANY_SUFFIX]
    return w[:2] if w else _words(symbol)[:1]


def names_company(query: str, symbol: str, name: str | None) -> bool:
    q = _words(query)
    if symbol.lower() in q or re.sub(r"[^a-z0-9]", "", symbol.lower()) in q:
        return True
    cw = company_words(symbol, name)
    return bool(cw) and all(x in q for x in cw)


def risk_queries(queries: list[str], symbol: str, name: str | None) -> list[str]:
    """The run's queries that name this company AND say something besides a month, a year or "news": a query like "<company> news December 2026" is filler
    and counts for nothing. Duplicates count once."""
    skip = set(company_words(symbol, name)) | set(_words(symbol)) | MONTHS | FILLER
    out: list[str] = []
    for q in queries:
        if not names_company(q, symbol, name):
            continue
        rest = [x for x in _words(q) if x not in skip and not (x.isdigit() and len(x) in (2, 4))]
        key = " ".join(_words(q))
        if rest and key not in out:
            out.append(key)
    return out


def check_brief_read(ctx: GuardContext) -> list[Err]:
    """`brief_incomplete`: no order is accepted from a run that was not served every part of the brief (a model that read only part of it decides on part of the facts)."""
    if not ctx.require_brief:
        return []
    if not ctx.brief_parts or not ctx.brief_read:
        return [("brief_incomplete", "no part of the brief was read in this run: call get_brief first, then every further part, before you decide")]
    left = sorted(set(range(1, ctx.brief_parts + 1)) - ctx.brief_read)
    if left:
        return [("brief_incomplete", f"the brief has {ctx.brief_parts} parts and this run read {len(ctx.brief_read)}: call get_brief with part {', '.join(str(x) for x in left)} before you decide")]
    return []


def check_researched(order: dict, ctx: GuardContext) -> list[Err]:
    """A buy needs the stock's fact pack (`not_checked`) and at least `min_searches` searches that name the company and ask about something (`not_searched`)."""
    errs: list[Err] = []
    sym = order["symbol"]
    if ctx.require_checked and sym not in ctx.checked:
        errs.append(("not_checked", f"{sym} was not looked at in this run: call get_stock or get_stocks for it before you buy it"))
    if ctx.min_searches > 0:
        n = len(risk_queries(ctx.queries, sym, ctx.names.get(sym)))
        if n < ctx.min_searches:
            errs.append(("not_searched", (f"{n} of {ctx.min_searches} searches naming {ctx.names.get(sym) or sym} with a real question (news and risk: promoter pledge, debt, guidance, SEBI, auditor); "
                                          "a query that is only the company and a month or a year does not count")))
    return errs


def check_buy(order: dict, ctx: GuardContext) -> list[Err]:
    g, book, sym, money = ctx.cfg["guardrails"], ctx.book, order["symbol"], order["money"]
    errs: list[Err] = []
    if g.get("universe") == "liquid" and (ctx.universe is None or sym not in ctx.universe):
        errs.append(("universe", f"{sym} is not in the {ctx.market} liquid universe" if ctx.universe is not None else "the liquid universe could not be read, so no buy is accepted"))
    verdict = ctx.evaluator.get(sym)
    if verdict == "red" and g.get("block_evaluator_red", True):
        errs.append(("evaluator_red", f"{sym} is Evaluator risk red"))
    elif verdict is None and g.get("require_evaluation"):
        errs.append(("evaluator_missing", f"{sym} has no stored Evaluator verdict"))
    pos = book.positions.get(sym)
    proceeds = _proceeds(order, ctx)
    if pos is None:
        if len(book.positions) - (1 if proceeds else 0) >= int(g["max_open"]):  # a switch sells one as it buys one
            errs.append(("max_open", f"already {len(book.positions)} open positions (the limit is {g['max_open']})"))
    elif g.get("no_average_down", True) and pos.underwater and not pos.add_plan:
        errs.append(("average_down", f"{sym} is under water and averaging down was not planned when it was bought"))
    equity = book.equity
    if equity <= 0:
        errs.append(("cash", "the account has no equity"))
        return errs
    cash = book.cash + proceeds  # a switch is funded by the sale of the held stock, which fills first at the same open
    if money > cash + 1e-9:
        errs.append(("cash", f"money {money:,.2f} is more than the cash {cash:,.2f}"))
    after = (pos.value if pos else 0.0) + money
    if 100 * after / equity > float(g["max_position_pct"]) + 1e-9:
        errs.append(("position_size", f"{sym} would be {100 * after / equity:.1f}% of the account (the limit is {g['max_position_pct']:g}%)"))
    if 100 * (cash - money) / equity < float(g["min_cash_pct"]) - 1e-9:
        errs.append(("min_cash", f"cash would fall to {100 * (cash - money) / equity:.1f}% of the account (the minimum is {g['min_cash_pct']:g}%)"))
    return errs


def _proceeds(order: dict, ctx: GuardContext) -> float:
    """What the held stock a switch sells is worth now (0 for a buy that is not a switch, or whose funding stock is not a sellable holding)."""
    f = order.get("funded_by")
    pos = ctx.book.positions.get(f) if f else None
    return pos.value if pos is not None and not pos.pending else 0.0


def check_rubber(order: dict, ctx: GuardContext) -> list[Err]:
    """Rubber sizing: a buy may use at most size_of_free_cash_pct of FREE cash (cash less what waiting buys reserve, less the min_cash_pct floor) and never more than
    max_position_pct of equity, so buys shrink as cash drains and a burst of buys cannot empty the account. Under min_order (or one share) it is `too_small`."""
    g, book, sym, money = ctx.cfg["guardrails"], ctx.book, order["symbol"], order["money"]
    equity = book.equity
    if equity <= 0:
        return []
    mo = float((g.get("min_order") or {}).get(ctx.market, 0) or 0)
    px = ctx.last_close.get(sym)
    floor_ = max(mo, px or 0.0)
    if money < floor_ - 1e-9:
        why = f"under the minimum order {mo:,.0f}" if money < mo else f"under one share ({px:,.2f})"
        return [("too_small", f"money {money:,.2f} is {why}: a buy this small is not worth its fees; switch instead (sell a weaker holding to fund a better stock with `funded_by`)")]
    free = max(book.cash + _proceeds(order, ctx) - float(g["min_cash_pct"]) / 100 * equity, 0.0)
    cap = min(float(g["size_of_free_cash_pct"]) / 100 * free, float(g["max_position_pct"]) / 100 * equity)
    if money > cap + 1e-6:
        return [("rubber_size", f"money {money:,.2f} is more than the {cap:,.2f} a buy may use now ({float(g['size_of_free_cash_pct']):g}% of the free cash {free:,.2f}, at most "
                                f"{float(g['max_position_pct']):g}% of the account); buys shrink as cash drains. Ask for {cap:,.2f} or less" + (", or switch" if cap < floor_ else ""))]
    return []


def round_trip_pct(order: dict, ctx: GuardContext, sold_value: float) -> float:
    if ctx.round_trip_fee_pct is not None:
        return float(ctx.round_trip_fee_pct)
    from . import accounting as A

    buy_f = A.fee_for(ctx.market, "buy", order["money"] / 100.0, 100.0)["total"]
    sell_f = A.fee_for(ctx.market, "sell", sold_value / 100.0, 100.0)["total"]
    return 100 * (buy_f + sell_f) / max(order["money"], 1e-9)


def check_switch(order: dict, ctx: GuardContext) -> list[Err]:
    """A buy funded by selling a holding: the held stock held long enough, a comparison with numbers, an edge above the round-trip fees plus the hurdle, a weekly limit."""
    g, f, sym = ctx.cfg["guardrails"], order["funded_by"], order["symbol"]
    pos = ctx.book.positions.get(f)
    if f == sym:
        return [("schema", "a switch replaces a different stock")]
    if pos is None or pos.pending:
        return [("not_held", f"{f} is not an open position, so it cannot fund a buy")]
    if f in ctx.pending_sells:
        return [("sell_pending", f"a sell order for {f} is already waiting to fill")]
    if sym in ctx.book.positions:
        return [("switch_held", f"{sym} is already held: a switch buys a stock you do not hold")]
    errs: list[Err] = []
    need = int(g["min_hold_sessions"])
    held = ctx.held_sessions.get(f)
    if held is None or held < need:
        errs.append(("switch_too_soon", f"{f} has been held {held if held is not None else 0} sessions; a switch needs at least {need}"))
    text = f" {order.get('reason') or ''} ".upper()
    nums = re.findall(r"\d+(?:\.\d+)?", re.sub(r"[A-Z0-9&._-]*[A-Z][A-Z0-9&._-]*", " ", text))
    if not (re.search(rf"(?<![A-Z0-9&_-]){re.escape(f)}(?![A-Z0-9&_-])", text) and re.search(rf"(?<![A-Z0-9&_-]){re.escape(sym)}(?![A-Z0-9&_-])", text) and len(nums) >= 2):
        errs.append(("switch_no_comparison", f"the reason must compare {sym} with {f} using numbers (expected return, chance, stage, Evaluator): name both symbols and give at least two numbers"))
    fees = round_trip_pct(order, ctx, pos.value)
    need_edge = fees + float(g["switch_hurdle_pct"])
    if order.get("edge_pct") is None or float(order["edge_pct"]) + 1e-9 < need_edge:
        errs.append(("switch_under_hurdle", f"the claimed edge {order.get('edge_pct')}% is under the round-trip fees {fees:.2f}% plus the {float(g['switch_hurdle_pct']):g}% hurdle ({need_edge:.2f}%)"))
    if ctx.switches_week >= int(g["max_switches_per_week"]):
        errs.append(("switch_limit", f"{ctx.switches_week} switches already this week in {ctx.market} (the limit is {g['max_switches_per_week']})"))
    return errs


def check_turnover(order: dict, ctx: GuardContext) -> list[Err]:
    """The turnover brake: buys + sells of the last turnover_sessions sessions (this batch included) stay within max_turnover_pct of equity."""
    g, equity = ctx.cfg["guardrails"], ctx.book.equity
    if equity <= 0 or order.get("money") is None:
        return []
    amount = order["money"] + _proceeds(order, ctx)
    limit = float(g["max_turnover_pct"]) / 100 * equity
    if ctx.turnover_recent + amount > limit + 1e-6:
        return [("turnover", f"buys and sells of the last {int(g.get('turnover_sessions', 5))} sessions would be {ctx.turnover_recent + amount:,.0f}, over {float(g['max_turnover_pct']):g}% of the account ({limit:,.0f}); wait")]
    return []


def check_sell(order: dict, ctx: GuardContext) -> list[Err]:
    pos = ctx.book.positions.get(order["symbol"])
    if pos is None or pos.pending:
        return [("not_held", f"{order['symbol']} is not an open position")]
    if order["symbol"] in ctx.pending_sells:
        return [("sell_pending", f"a sell order for {order['symbol']} is already waiting to fill")]
    if order.get("full"):
        order["money"] = round(pos.value, 2)
        return []
    if order["money"] > pos.value * 1.0005 + 0.01:
        return [("sell_size", f"money {order['money']:,.2f} is more than the position's value {pos.value:,.2f}")]
    return []


def check_revise(order: dict, ctx: GuardContext) -> list[Err]:
    """A held stock's plan (target, stop, max hold) may be revised once a day. The caps were checked with the schema."""
    sym = order["symbol"]
    pos, plan = ctx.book.positions.get(sym), ctx.plans.get(sym)
    if pos is None or pos.pending or plan is None:
        return [("not_held", f"{sym} is not an open position with a plan")]
    errs: list[Err] = []
    if sym in ctx.revised_today:
        errs.append(("revise_once_a_day", f"{sym}'s plan was already revised today"))
    if order.get("stop") is not None and plan.get("stop_pct") is None:
        errs.append(("thesis_plan", f"{sym} was bought on a thesis (no price stop); a stop cannot be added"))
    same = [k for k in ("target", "stop", "max_hold_days") if order.get(k) is not None
            and abs(float(order[k]) - float(plan.get({"target": "target_pct", "stop": "stop_pct", "max_hold_days": "max_hold_days"}[k]) or -1)) < 1e-9]
    if same and all(order.get(k) is None or k in same for k in ("target", "stop", "max_hold_days")):
        errs.append(("no_change", "the revision changes nothing"))
    return errs


def _apply(order: dict, ctx: GuardContext) -> None:
    """An accepted order changes the book the next order in the batch is checked against. A buy of a stock not yet held is marked `new_position`; a buy funded by a
    holding (a switch) takes that holding out of the book and carries its paired sell (`pair_sell`)."""
    book, sym, money = ctx.book, order["symbol"], order["money"]
    pos = book.positions.get(sym)
    if order["side"] in ("buy", "sell") and money is not None:
        ctx.turnover_recent += money + (_proceeds(order, ctx) if order["side"] == "buy" else 0.0)
    if order["side"] == "buy":
        proceeds = _proceeds(order, ctx)
        book.cash -= money
        if proceeds:  # a switch: the held stock leaves the book; its proceeds fund this buy (any left over is not spendable in this batch)
            f = order["funded_by"]
            book.cash += min(money, proceeds)
            del book.positions[f]
            ctx.pending_sells.add(f)
            ctx.switches_week += 1
            order["pair_sell"] = {"symbol": f, "money": round(proceeds, 2)}
        order["new_position"] = pos is None
        if pos is None:
            book.positions[sym] = Position(sym, money, money, False, bool(order.get("add_plan")), pending=True)
        else:
            pos.cost += money
            pos.value += money
    elif order["side"] == "revise":
        ctx.revised_today.add(sym)
    elif pos is not None:  # a sell: the position shrinks now, but the cash only arrives when it fills (next session), so it is not spendable in this batch
        share = min(1.0, money / pos.value) if pos.value > 0 else 1.0
        pos.cost *= 1 - share
        pos.value -= money
        ctx.pending_sells.add(sym)
        if pos.value <= 0.01:
            del book.positions[sym]


def validate_batch(raw_orders, ctx: GuardContext) -> list[Decision]:
    """One Decision per submitted order, in order. Orders are checked one after another against a book that the accepted ones change, so
    the limits hold for the batch as a whole. Every failing rule is reported, not only the first."""
    if not isinstance(raw_orders, list):
        return [Decision(0, None, "rejected", ["schema"], ["orders must be a list"], {})]
    cap = int(ctx.cfg["guardrails"]["max_orders_per_run"])
    out: list[Decision] = []
    seen: set[str] = set()
    for i, raw in enumerate(raw_orders):
        order, errs = parse_order(raw, ctx.cfg)
        if order is None:
            sym = raw.get("symbol") if isinstance(raw, dict) and isinstance(raw.get("symbol"), str) else None
            out.append(Decision(i, sym.upper()[:20] if sym else None, "rejected", [c for c, _ in errs], [w for _, w in errs], raw if isinstance(raw, dict) else {"raw": str(raw)[:200]}))
            continue
        if i >= cap:
            errs.append(("too_many", f"at most {cap} orders in one run"))
        if order["symbol"] in seen:
            errs.append(("duplicate", f"a second order for {order['symbol']} in the same run"))
        seen.add(order["symbol"])
        if order.get("funded_by"):
            if order["funded_by"] in seen:
                errs.append(("duplicate", f"a second order for {order['funded_by']} in the same run"))
            seen.add(order["funded_by"])
        if not errs:
            errs += check_brief_read(ctx)
            errs += {"buy": check_buy, "sell": check_sell, "revise": check_revise}[order["side"]](order, ctx)
            if order["side"] == "buy":
                errs += check_rubber(order, ctx)
                if order.get("funded_by"):
                    errs += check_switch(order, ctx)
                errs += check_researched(order, ctx)
            if order["side"] in ("buy", "sell"):
                errs += check_turnover(order, ctx)
            errs += check_numbers_in_text(order, ctx)
            errs += check_sources(order, ctx)
        if errs:
            out.append(Decision(i, order["symbol"], "rejected", [c for c, _ in errs], [w for _, w in errs], order, order["money"]))
        else:
            _apply(order, ctx)
            out.append(Decision(i, order["symbol"], "accepted", [], [], order, order["money"]))
    return out


# ----------------------------------------------------------------------------- search queries must not carry the account
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_SELF = re.compile(r"\b(?:my|our)\s+(?:\w+\s+){0,2}(?:portfolio|cash|account|positions?|holdings?|balance|shares|stake)\b|\bi\s+(?:hold|own|am\s+holding|have\s+bought)\b", re.IGNORECASE)


def query_leaks(queries: list[str], figures: list[float], tolerance: float = 0.005) -> list[dict]:
    """The search queries that carry the account: a number that matches a portfolio figure (cash, equity, a position, an order's money; within
    the tolerance), or words about "my portfolio". Whole numbers under 50 and years are ignored. [{query, why}]"""
    out = []
    for q in queries:
        why = None
        for m in _NUM.finditer(q):
            try:
                v = float(m.group().replace(",", ""))
            except ValueError:
                continue
            if v < 50 or (1990 <= v <= 2100 and "," not in m.group()):
                continue
            if any(f and abs(v - f) <= tolerance * abs(f) for f in figures):
                why = f"{m.group()} matches a portfolio figure"
                break
        if why is None and _SELF.search(q):
            why = "talks about the account"
        if why:
            out.append({"query": q[:120], "why": why})
    return out
