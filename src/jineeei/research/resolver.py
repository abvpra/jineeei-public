"""One decision per stock row. Several rules can have something to say about a position (a stop close by, results soon, a
profit rule, the other exit engine); the owner needs one action:

  SELL     qty (or all) at the next open, with an estimated price and P&L
  SELL IF  closes below X (a stop or trail is close and has not been hit)
  HOLD     stop X, target Y, review date
  ADD      up to n below X, within the weight cap
  BUY      limit X valid till a date, or at the open
  WAIT     a reason and a re-check date

The holding's exit engine decides: thesis mode for a thesis holding, otherwise the market's policy (v0 / p0 / p_hold). Inside an
engine the first rule of config/resolver.toml [priority] that has advice wins. The other engine's view is kept as information.
Everything here is a pure function of a position card (trade_advice.position_cards), a buy-day candidate or a swing row, so the
page, the popup and Telegram all print the same words. It never changes advice; the engines stay the only source of a sale."""

from __future__ import annotations

import datetime as dt
import logging
import tomllib
from functools import lru_cache

import numpy as np

from ..config import CONFIG_DIR

log = logging.getLogger(__name__)
CONFIG_PATH = CONFIG_DIR / "resolver.toml"
ACTIONS = ("SELL", "SELL_IF", "REVIEW", "HOLD", "ADD", "BUY", "WAIT")
LABEL = {"SELL": "SELL", "SELL_IF": "SELL IF", "REVIEW": "REVIEW", "HOLD": "HOLD", "ADD": "ADD", "BUY": "BUY", "WAIT": "WAIT"}
ENGINE_LABEL = {"v0": "stops and targets (v0)", "p0": "fixed rule (p0)", "p_hold": "hold until profit (p_hold)", "thesis": "thesis mode"}
# the plan row (the popup's checklist) each advice rule belongs to
ROW_OF = {"red": "red", "stop": "stop", "trail": "trail", "results": "results", "exhaustion": "exhaustion", "t1": "t1", "dead_money": "dead_money",
          "max_hold": "max_hold", "thesis_red": "red", "thesis_incident": "incident", "thesis_quarters": "quarters", "thesis_profit": "profit",
          "thesis_review": "review"}  # fmt: skip
FULL_SELL_FALLBACK = {"red", "weak_quarters", "stop", "trail", "results", "dead_money", "max_hold", "thesis_red", "thesis_incident",
                      "thesis_quarters", "thesis_profit"}  # fmt: skip


def load_config(path=None) -> dict:
    return _load(str(path or CONFIG_PATH))


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


# ----------------------------------------------------------------------------- text
def n2(v: float | None) -> str:
    return "—" if v is None else f"{v:,.2f}"


def pct1(v: float | None) -> str:
    return "" if v is None else f"{v * 100:+.1f}%"


def dshort(d: dt.date | str | None) -> str:
    if d is None:
        return "—"
    d = dt.date.fromisoformat(str(d)[:10])
    return f"{d:%d %b}"


def dlong(d: dt.date | str | None) -> str:
    if d is None:
        return "—"
    d = dt.date.fromisoformat(str(d)[:10])
    return f"{d:%a %d %b}"


def next_weekday(d: dt.date | str | None) -> dt.date | None:
    """The next weekday after `d`: the re-check date when no session calendar is at hand (holidays are not known here)."""
    if d is None:
        return None
    d = dt.date.fromisoformat(str(d)[:10])
    return dt.date.fromisoformat(str(np.busday_offset(d, 1, roll="forward")))


def _dec(action: str, line: str, why: str, cfg: dict, **kw) -> dict:
    return {"action": action, "label": LABEL[action], "tone": cfg["tone"][action], "line": line, "why": why, "rule": None, "engine": None,
            "source": "state", "qty": None, "qty_open": None, "price": None, "pnl_pct": None, "level": None, "valid_till": None, "recheck": None,
            "advice_id": None, "rules": [], "other": None, "history": [], **kw}  # fmt: skip


# ----------------------------------------------------------------------------- positions
def _rank(rule: str, prio: list[str]) -> int:
    return prio.index(rule) if rule in prio else len(prio)


def rule_rows(card: dict, deciding: str | None = None) -> list[dict]:
    """Every rule of the card's engine with its status and its distance (level / close - 1, None for a rule without a price)."""
    close, out = card.get("close"), []
    for r in card.get("exit_plan") or []:
        lv = r.get("level")
        out.append({**r, "distance": (lv / close - 1) if lv and close else None, "deciding": bool(deciding) and r["id"] == deciding})
    return out


def other_view(card: dict) -> dict | None:
    """What the engine that is NOT deciding would say: its first hit row, else its first near row. Information only."""
    op = card.get("other_plan")
    if not op:
        return None
    rows = [r for r in op.get("rows") or [] if r.get("status") in ("hit", "near", "ok", "na")]
    pick = next((r for r in rows if r["status"] == "hit"), None) or next((r for r in rows if r["status"] == "near"), None)
    text = f"{pick['name']}: {pick['evidence']}"[:200] if pick else "No rule of this engine is close."
    return {"engine": op["engine"], "label": ENGINE_LABEL.get(op["engine"], op["engine"]), "status": pick["status"] if pick else "ok", "text": text,
            "rows": op.get("rows") or [], "ladder": op.get("ladder")}  # fmt: skip


def _history(card: dict) -> list[dict]:
    keep = ("id", "advice_date", "rule", "name", "action", "qty", "qty_done", "headline", "state")
    return [{k: (str(a[k]) if k == "advice_date" else a.get(k)) for k in keep} for a in (card.get("history") or [])[:8]]


def _weight_room(card: dict, portfolio: float | None, cfg: dict) -> tuple[int, float | None]:
    """Shares that can be added before the holding passes max_weight of the portfolio (adding them also grows the portfolio)."""
    m = float(cfg["add"]["max_weight"])
    value, close = card.get("value") or 0.0, card.get("close")
    if not portfolio or not close:
        return 0, None
    w = value / portfolio
    x = (m * portfolio - value) / (1 - m)
    return max(0, int(x // close)), w


def resolve_position(card: dict, cfg: dict | None = None, *, portfolio: float | None = None) -> dict:
    """The single decision for an open trade or an existing holding. See the module text for the order."""
    cfg = cfg or load_config()
    eng = card.get("engine") or "v0"
    prio = cfg["priority"].get(eng) or cfg["priority"]["v0"]
    close, qty_open, pnl = card.get("close"), float(card.get("qty") or 0), card.get("pnl_pct")
    common = {"engine": eng, "qty_open": qty_open, "pnl_pct": pnl, "other": other_view(card), "history": _history(card)}
    rows = card.get("exit_plan") or []

    def done(d: dict, deciding: str | None = None) -> dict:
        d |= common
        d["rules"] = rule_rows(card, ROW_OF.get(deciding or "", deciding))
        return d

    # 1. sell advice the engine has given and the owner has not answered; the best-ranked rule wins
    sells = [a for a in card.get("pending") or [] if a.get("action", "sell") == "sell"]
    if sells:
        a = min(sells, key=lambda a: (_rank(a["rule"], prio), -dt.date.fromisoformat(str(a["advice_date"])[:10]).toordinal(), -a["id"]))
        q = min(float(a.get("qty_left") or a.get("qty") or qty_open), qty_open) if qty_open else float(a.get("qty_left") or a.get("qty") or 0)
        of = f" of {qty_open:g}" if qty_open and q < qty_open - 1e-9 else ""
        line = f"SELL {q:g}{of} at open (~{n2(close)}{', ' + pct1(pnl) if pnl is not None else ''})"
        return done(_dec("SELL", line, cfg["why"].get(a["rule"], a.get("headline") or "The exit plan says sell."), cfg, rule=a["rule"], source="advice",
                         qty=q, price=close, advice_id=a["id"]), a["rule"])  # fmt: skip

    # 1b. a holding in no My Book bucket: its risk alert (Evaluator red, weak quarters) is a review, never a sale; the thesis rows that are past
    #     their level are not turned into a SELL below either
    unbooked = card.get("kind") == "holding" and eng == "thesis" and card.get("in_book") is False
    if unbooked:
        rv = next((h for h in card.get("history") or [] if h.get("action") == "hold" and (h.get("levels") or {}).get("risk_only")
                   and h.get("rule") in ("thesis_red", "thesis_quarters") and str(h.get("advice_date"))[:10] == str(card.get("close_date"))[:10]), None)
        if rv:
            return done(_dec("REVIEW", f"REVIEW · {rv['headline'].removeprefix('Review: ')}", rv["reason"], cfg, rule=rv["rule"], source="advice", price=close, advice_id=rv["id"]),
                        rv["rule"])  # fmt: skip

    # 2. a rule is past its level but the engine has not spoken for this close yet (the evening run comes after the close):
    #    never when the engine already answered this close (an advice in any state, so an ignored one does not come back)
    if not unbooked and not any(str(h.get("advice_date"))[:10] == str(card.get("close_date"))[:10] for h in card.get("history") or []):
        by_id = {r["id"]: r for r in rows}
        for rule in prio:
            row = by_id.get(ROW_OF.get(rule, ""))
            if rule in FULL_SELL_FALLBACK and row and row["status"] == "hit" and qty_open:
                line = f"SELL {qty_open:g} at open (~{n2(close)}{', ' + pct1(pnl) if pnl is not None else ''})"
                return done(_dec("SELL", line, cfg["why"]["plan_hit"] + " " + row["evidence"][:120], cfg, rule=rule, source="plan", qty=qty_open,
                                 price=close), rule)  # fmt: skip

    lad = card.get("ladder")
    # 3. a stop or trail is close: sell if the next close is under it
    if lad:
        under = [(lv, nm) for nm, lv in (("stop", lad.get("stop")), ("trail", lad.get("trail")), ("disaster stop", lad.get("disaster"))) if lv is not None and close and lv < close]
        if under:
            lv, nm = max(under)
            gap = close / lv - 1
            if gap <= float(cfg["sell_if"]["near_pct"]):
                rid = "trail" if nm == "trail" else "stop"
                return done(_dec("SELL_IF", f"SELL IF closes below {n2(lv)}", f"The close is only {gap * 100:.1f}% above its {nm} ({n2(lv)}).", cfg,
                                 rule=rid, level=lv, price=close), rid)  # fmt: skip

    # 4. a holding on a research list, under the weight cap
    sg = card.get("suggest")
    why_hold = None
    if sg:
        if sg.get("kind") == "add":
            n, w = _weight_room(card, portfolio, cfg)
            lim = round(close * (1 + float(cfg["add"]["above_pct"])), 2) if close else None
            if n >= int(cfg["add"]["min_shares"]) and lim:
                return done(_dec("ADD", f"ADD up to {n} below {n2(lim)}", f"On a research list ({', '.join(sg.get('why') or [])}); it is {w * 100:.0f}% of your "
                                 f"positions, the cap is {float(cfg['add']['max_weight']) * 100:.0f}%.", cfg, qty=n, level=lim, price=close))  # fmt: skip
            if w is not None:
                why_hold = f"On a research list, but already {w * 100:.0f}% of your positions (cap {float(cfg['add']['max_weight']) * 100:.0f}%): not adding."
        elif sg.get("kind") == "late":
            why_hold = "On a research list, but it has already run (Late): not adding."

    # 5. no plan yet: a position bought after the last close has no ladder
    if lad is None and eng != "thesis":
        rc = card.get("next_session") or next_weekday(card.get("close_date"))
        return done(_dec("WAIT", f"WAIT · re-check {dlong(rc)}", "The exit plan starts with the first close after the buy.", cfg, recheck=str(rc)))

    # 6. hold: today's hold advice (small position keeps running, results supported, tax hold, review) or the nearest levels
    today_hold = next((h for h in card.get("history") or [] if h.get("action") == "hold" and str(h.get("advice_date"))[:10] == str(card.get("close_date"))[:10]), None)
    parts: list[str] = []
    stop = target = review = None
    if lad:
        stop = max((v for v in (lad.get("stop"), lad.get("trail")) if v is not None), default=None)
        target = None if lad.get("t1_hit") else lad.get("t1")
        review = card.get("next_results")
    if eng == "thesis":
        target, review = card.get("thesis_target"), card.get("review_date")
    if stop is not None:
        parts.append(f"{'trail' if lad and lad.get('trail') is not None and lad['trail'] >= (lad.get('stop') or 0) else 'stop'} {n2(stop)}")
    if target is not None:
        parts.append(f"target {n2(target)}")
    if review:
        parts.append(f"{'review' if eng == 'thesis' else 'results'} {dshort(review)}")
    near = ""
    if close and stop:
        near = f"The stop is {abs(close / stop - 1) * 100:.1f}% below the close"
        near += f", the target {abs(target / close - 1) * 100:.1f}% above." if target else "."
    elif close and target:
        near = f"The target is {abs(target / close - 1) * 100:.1f}% above the close."
    why = why_hold or (today_hold["headline"] if today_hold else None) or (near if eng != "thesis" else "The reason you bought it shows no warning.") or "No rule is close."
    if eng == "thesis" and not why_hold and not today_hold and target:
        why += f" Your profit target is {n2(target)}."
    return done(_dec("HOLD", "HOLD" + "".join(f" · {p}" for p in parts), why, cfg, level=stop, price=close, recheck=str(review) if review else None))


def attach(cards: dict, cfg: dict | None = None, portfolio: float | None = None) -> dict:
    """Sets `weight` and `decision` on every card of position_cards(). A failure on one card leaves a WAIT, never a broken page.
    `portfolio` = the value of the whole portfolio when `cards` holds only some of it (a patch for one position)."""
    cfg = cfg or load_config()
    items = [*cards.get("trades", []), *cards.get("holdings", [])]
    total = portfolio if portfolio else sum(c.get("value") or 0.0 for c in items)
    for c in items:
        c["weight"] = (c["value"] / total) if total else None
        try:
            c["decision"] = resolve_position(c, cfg, portfolio=total)
        except Exception:
            log.exception("resolver failed for %s", c.get("symbol"))
            c["decision"] = _dec("WAIT", "WAIT · see the Exit plan", "The decision could not be worked out.", cfg, engine=c.get("engine"))
    return cards


# ----------------------------------------------------------------------------- buy-day candidates
def resolve_candidate(c: dict, cfg: dict | None = None, *, top_n: int | None = None, recheck: str | None = None) -> dict:
    """BUY for a stock in the top list (limit or at the open); WAIT for everything else, with the reason."""
    cfg = cfg or load_config()
    rc = f" · re-check {dlong(recheck)}" if recheck else ""
    base = {"recheck": recheck, "price": c.get("close"), "qty": c.get("qty")}
    if c.get("excluded"):
        return _dec("WAIT", f"WAIT{rc}", c["excluded"][0].upper() + c["excluded"][1:], cfg, rule=c.get("excluded_kind"), **base)
    if c.get("held"):
        return _dec("WAIT", f"WAIT{rc}", "You already hold it " + ("in a Trades slot." if c["held"] == "slot" else "as an existing holding."), cfg, **base)
    if c.get("sector_skip"):
        return _dec("WAIT", f"WAIT{rc}", str(c["sector_skip"]), cfg, **base)
    if not c.get("in_top"):
        return _dec("WAIT", f"WAIT{rc}", f"Ranked {c.get('rank')}: outside the {top_n or 'top'} the buy day takes.", cfg, **base)
    e, t, q = c.get("entry"), c.get("timing") or {}, c.get("qty")
    if e and e.get("limit"):
        why = f"Limit {n2(e['limit'])}, good for {e.get('valid_sessions')} sessions; not filled by then: cancel it."
        return _dec("BUY", f"BUY {q:g} at limit {n2(e['limit'])} · valid till {dlong(e.get('expires'))}", why, cfg, **{**base, "qty": q}, level=e["limit"], valid_till=e.get("expires"))
    stg = f"Stage {str(t['stage']).capitalize()}: " if t.get("stage") else ""
    act = t.get("action") or (t.get("hint") or {}).get("action")  # a stored candidate has the compact timing, a fresh one the full chip
    if act in ("knife", "skip", "wait"):
        return _dec("WAIT", f"WAIT{rc}", stg + {"knife": "falling knife.", "skip": "it has already run."}.get(act, "the entry plan waits for a pullback."), cfg, **base)
    why = stg + "buy at the open." if stg else "In the top list: buy at the open."
    return _dec("BUY", f"BUY {q:g} at open (~{n2(c.get('close'))})", why, cfg, **base)


# ----------------------------------------------------------------------------- swing desk
def resolve_swing(w: dict, cfg: dict | None = None) -> dict:
    """The Swing desk's zone as one action. `w` = the watch row plus its signal (signal, reason, price, trigger_price, as_of, warnings)."""
    cfg = cfg or load_config()
    z, price = w.get("signal") or {}, (w.get("signal") or {}).get("price")
    sig, ref = z.get("signal"), w.get("ref_price")
    warn = (z.get("warnings") or [])[:1]
    why = (z.get("reason") or "No signal yet.") + (f" ⚠ {warn[0]}" if warn else "")
    rc = next_weekday(z.get("as_of"))
    base = {"engine": "swing", "price": price, "recheck": str(rc) if rc else None}
    if sig is None:
        return _dec("WAIT", "WAIT · no price yet", "The watchlist has too few stored closes for this stock.", cfg, **base)
    if sig in ("stop", "sell", "time"):
        pnl = (price / float(ref) - 1) if price and ref else None
        return _dec("SELL", f"SELL at open (~{n2(price)}{', ' + pct1(pnl) + ' on the last buy' if pnl is not None else ''})", why, cfg, rule=sig, pnl_pct=pnl, **base)
    if sig == "buy":
        return _dec("BUY", f"BUY at open (~{n2(price)})", why, cfg, rule=sig, level=z.get("trigger_price"), **base)
    if sig == "hold":
        stop = w.get("stop_level")
        if stop is None and w.get("stop") and ref:
            stop = float(ref) * (1 - float(w["stop"]))
        parts = ([f"stop {n2(stop)}"] if stop else []) + ([f"target {n2(z.get('trigger_price'))}"] if z.get("trigger_price") else [])
        return _dec("HOLD", "HOLD" + "".join(f" · {p}" for p in parts), why, cfg, rule=sig, level=stop, **base)
    return _dec("WAIT", f"WAIT · re-check {dlong(rc)}", why, cfg, rule=sig, level=z.get("trigger_price"), **base)  # wait, break_down, break_up
