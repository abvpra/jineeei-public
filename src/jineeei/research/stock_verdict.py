"""One action per stock for the Stock > Chat tab: Buy / Add at X / Hold / Hold, don't add yet / Trim to N% / Sell / Avoid.

Fixed rules over the fact pack (research/stock_brief.py); no model is involved and the chat model can never change the action. The
base comes from the advice resolver (a holding: its exit engine's SELL / SELL IF / HOLD / ADD / WAIT) and the My Book rules (bucket cap,
add ladder, thesis break); a stock you do not hold is a Buy when it is on a research list and the Evaluator is not red. On top of that:

  * position above its cap                       -> Trim to the cap (or, at the cap, no add)
  * results within 10 sessions                   -> no new add before the results; the plan for after them is shown
  * closed below its 52-week low, or a Falling   -> wait for the turn signal (a close above the previous day's high)
    stage
  * thesis break (two weak quarters; guidance or target cuts typed as facts; an Evaluator risk red) -> Sell (Avoid when not held)
  * valuation and the market's drawdown are shown as context, never as triggers

For a stock you do not hold, "Hold, don't add yet" reads as "don't buy yet" (a gate is closed) and "Avoid" as "no rule supports a buy now".
Every rule that fired is listed with its numbers, with what would change the view (triggers up and down) and the price levels.

Every verdict shown is stored (`stock_verdicts`) and scored after 10, 20 and 60 sessions against the index and against holding
unchanged, with the observe-tracker's own bars and benchmark (cohort name "chat:verdict"). The score is read, never used to tune a rule."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging

import numpy as np

from . import observe, paper
from . import stock_brief as B

log = logging.getLogger(__name__)
COHORT = "chat:verdict"
ACTIONS = ("Buy", "Add", "Hold", "Hold, don't add yet", "Review", "Trim", "Sell", "Avoid")
BULL, BEAR = ("Buy", "Add"), ("Sell", "Trim", "Avoid")


def _px(v, cur: str) -> str:
    return "n/a" if v is None else f"{cur}{v:,.2f}"


def _pc(v, d: int = 1) -> str:
    return "n/a" if v is None else f"{v * 100:.{d}f}%"


def _sp(v) -> str:
    return "n/a" if v is None else f"{v * 100:+.1f}%"


def _day(s) -> str:
    return B._d(s) if s else "n/a"


# ----------------------------------------------------------------------------- the rules
def decide(pack: dict, cfg: dict | None = None) -> dict:
    """The verdict of one fact pack. Pure: the same pack gives the same verdict."""
    cfg = cfg or B.load_config()
    vc = cfg["verdict"]

    def g(gid, key, default=None):
        return B.get(pack, gid, key, default)

    cur = pack["currency"]
    close = g("price", "close_px")
    held = bool(g("owner", "held_flag", False))
    fired: list[dict] = []

    def fire(rid: str, label: str, text: str, effect: str, **numbers):
        fired.append({"id": rid, "label": label, "text": text, "effect": effect, "numbers": {k: v for k, v in numbers.items() if v is not None}})

    # 1. thesis break
    wq, need = g("results", "weak_quarters_in_a_row_n", 0) or 0, int(vc["weak_quarters"])
    if g("results", "thesis_break_flag", False):
        fire("weak_quarters", "Two weak quarters", f"The last {wq} quarters were each weak (revenue and profit down on the year before, or profit down with the margin squeezed): a thesis break.",
             "break", weak_quarters=wq, needed=need, latest_period=g("results", "latest_period_end_date"))
    for k, nm in (("guidance_cut", "Guidance cut"), ("target_cut", "Target cut")):
        if g("flags", f"{k}_flag", False):
            fire(k, nm, f"A {nm.lower()} was typed as a fact on {_day(g('flags', k + '_date'))}: a thesis break.", "break", typed_on=g("flags", f"{k}_date"))
    reds = g("system", "evaluator_red_ids", []) or []
    held_now = bool(g("owner", "held_flag", False))
    review_ok = held_now and (g("owner", "bucket_txt") in vc.get("crash_review_buckets", ["quality_sale", "panic_leader"]) or g("owner", "exit_mode_txt") == "thesis")
    crash_only = bool(reds) and all(r in vc.get("crash_check_ids", ["C1"]) for r in reds)
    if vc["evaluator_red_breaks"] and g("system", "evaluator_red_flag", False) and review_ok and crash_only:
        # a price crash alone on a holding the owner keeps on a thesis (bucket 1 or 2, or thesis exit mode) is a reason to look again, not to sell
        fire("price_crash_review", "Price crash: review the thesis", f"The Evaluator's only red is the price crash ({', '.join(reds)}): {g('system', 'evaluator_reasons_txt', '')[:160]} "
             "This holding runs on a thesis (not a price stop), so it is a review, not a sell: check whether the business reason for owning it has changed.", "review",
             mark=g("system", "evaluator_mark_n"), reds=g("system", "evaluator_reds_n"), as_of=g("system", "evaluator_asof"), bucket=g("owner", "bucket_txt"), exit_mode=g("owner", "exit_mode_txt"))
    elif vc["evaluator_red_breaks"] and g("system", "evaluator_red_flag", False):
        fire("evaluator_red", "Evaluator risk red", f"The Evaluator has a risk red ({', '.join(g('system', 'evaluator_red_ids', []) or [])}): {g('system', 'evaluator_reasons_txt', '')[:160]}",
             "break", mark=g("system", "evaluator_mark_n"), reds=g("system", "evaluator_reds_n"), as_of=g("system", "evaluator_asof"))
    breaks = [f for f in fired if f["effect"] == "break"]
    reviews = [f for f in fired if f["effect"] == "review"]

    # 2. the advice resolver and My Book (a holding)
    res = g("owner", "resolver_action_txt")
    if held and res in ("SELL", "SELL_IF"):
        if res == "SELL":
            fire("resolver_sell", "Exit plan says sell", f"The advice resolver says {g('owner', 'resolver_line_txt')}: {g('owner', 'resolver_why_txt', '')}", "sell",
                 rule=g("owner", "resolver_rule_txt"), engine=g("owner", "resolver_engine_txt"), qty=g("owner", "resolver_qty_n"))
        else:
            fire("resolver_sell_if", "Stop close by", f"The advice resolver says {g('owner', 'resolver_line_txt')}: {g('owner', 'resolver_why_txt', '')}", "condition",
                 level=g("owner", "resolver_level_px"), engine=g("owner", "resolver_engine_txt"))
    share, cap = g("owner", "share_market_book_pct"), g("owner", "cap_pct")
    over = bool(held and share is not None and cap is not None and share > cap + 1e-9)
    at_cap = bool(held and share is not None and cap is not None and not over and share >= cap * float(vc["cap_near"]))
    if over:
        fire("over_cap", "Position above its cap", f"The position is {_pc(share)} of the book; the cap is {_pc(cap, 0)}: trim to the cap.", "trim", share=share, cap=cap)
    elif at_cap:
        fire("at_cap", "Position at its cap", f"The position is {_pc(share)} of the book, at the {_pc(cap, 0)} cap: no add.", "no_add", share=share, cap=cap)

    # a stop or trail the close is already under is broken: stated as a fact, never listed as something that would happen later
    for key, nm in (("stop_px", "Stop"), ("trail_px", "Trailing stop")):
        lv = g("owner", key)
        if held and lv is not None and close is not None and close <= lv:
            fire(f"{key[:-3]}_broken", f"{nm} already broken", f"The close {_px(close, cur)} is already at or under the {nm.lower()} {_px(lv, cur)}: it is broken, not a future trigger.", "info",
                 level=lv, close=close)

    # 3. gates for any new add or buy
    n = g("results", "next_results_sessions_n")
    if n is not None and 0 < n <= int(vc["results_gate_sessions"]):
        fire("results_near", "Results within 10 sessions", f"Results are due {_day(g('results', 'next_results_date'))}, {n} session{'s' if n != 1 else ''} away: no new add before them.", "no_add",
             sessions=n, date=g("results", "next_results_date"))
    turn_today = bool(g("price", "turn_signal_flag", False))
    turn_back = bool(g("price", "turn_fired_recent_flag", False)) and not turn_today
    turn = turn_today or turn_back
    low_break, falling = bool(g("price", "new_52w_low_flag", False)), bool(g("stage", "falling_flag", False))
    if (low_break or falling) and not turn:
        why = []
        if low_break:
            why.append(f"the close {_px(close, cur)} is below its prior 52-week low")
        if falling:
            why.append(f"the stage is Falling ({g('stage', 'stage_why_txt', '')})")
        fire("wait_turn", "Wait for the turn signal", f"{' and '.join(why).capitalize()}: wait for a close above the previous day's high ({_px(g('price', 'prev_high_px'), cur)}).", "no_add",
             prev_high=g("price", "prev_high_px"), close=close, new_52w_low=low_break, falling=falling)
    elif (low_break or falling) and turn_today:
        fire("turn_signal", "Turn signal fired", f"The close {_px(close, cur)} is above the previous day's high ({_px(g('price', 'prev_high_px'), cur)}): the wait for a turn is over.", "info",
             prev_high=g("price", "prev_high_px"), close=close)
    elif (low_break or falling) and turn_back:
        fire("turn_signal", "Turn signal already fired", f"The turn signal fired on {_day(g('price', 'turn_fired_date'))} (a close above the previous day's high, {_px(g('price', 'turn_fired_px'), cur)}) "
             f"and the price is still above that day's low: the wait for a turn is over, not a future trigger.", "info", fired_on=g("price", "turn_fired_date"), level=g("price", "turn_fired_px"), close=close)

    # 4. the base action, then the checks in order of strength
    gates = [f for f in fired if f["effect"] == "no_add"]
    adds_ok = bool(held and ((res == "ADD") or g("owner", "ladder_next_reached_flag", False)))
    add_level = g("owner", "resolver_level_px") if res == "ADD" else g("owner", "ladder_next_px")
    pos_signal = bool(g("system", "in_pool_flag", False) or g("system", "in_top_flag", False))
    ev_red = bool(g("system", "evaluator_red_flag", False))
    marks_pct = g("system", "marks_rank_pct")
    negative = bool(ev_red or (marks_pct is not None and marks_pct >= 1 - float(vc["avoid_marks_pct"]) and g("system", "model_trusted_flag") is False and not pos_signal))

    if breaks:
        action = "Sell" if held else "Avoid"
        line = ("Sell: " if held else "Avoid: ") + breaks[0]["label"].lower() + (f" (+{len(breaks) - 1} more)" if len(breaks) > 1 else "")
    elif held and res == "SELL":
        action, line = "Sell", g("owner", "resolver_line_txt")
    elif held and reviews:
        action, line = "Review", "Review: " + reviews[0]["label"].lower() + " (a thesis holding, so not a sell)"
    elif over:
        action, line = "Trim", f"Trim to {_pc(cap, 0)} of the book (now {_pc(share)})"
    elif held:
        if gates:
            action = "Hold, don't add yet"
            line = f"Hold, don't add yet: {gates[0]['label'].lower()}" + (f" (+{len(gates) - 1} more)" if len(gates) > 1 else "")
        elif adds_ok and add_level:
            action = "Add"
            line = f"Add at {_px(add_level, cur)} or below" + (f" (up to {g('owner', 'resolver_qty_n'):g} shares)" if res == "ADD" and g("owner", "resolver_qty_n") else "")
        else:
            action = "Hold"
            line = "Hold" + (f": {g('owner', 'resolver_line_txt')}" if res in ("HOLD", "SELL_IF", "WAIT") and g("owner", "resolver_line_txt") else "")
    else:  # a stock you do not hold
        if negative:
            action, line = "Avoid", "Avoid: " + ("the Evaluator has a risk red" if ev_red else "ranked in the bottom tenth by Marks, with no research list behind it")
        elif pos_signal:
            if gates:
                action = "Hold, don't add yet"
                line = f"Don't buy yet: {gates[0]['label'].lower()}" + (f" (+{len(gates) - 1} more)" if len(gates) > 1 else "")
            else:
                action = "Buy"
                line = f"Buy: on a research list ({g('system', 'pool_txt') or 'top list'}); {g('stage', 'entry_hint_txt', 'see the entry hint')}"
        else:
            action, line = "Avoid", "Avoid for now: no research list, ranking or rule supports a buy"

    plan = _plan_after_results(pack, g, cur) if any(f["id"] == "results_near" for f in fired) else None
    return {"action": action, "line": line, "held": held, "price": close, "as_of": pack["as_of"], "symbol": pack["symbol"], "market": pack["market"], "rules": fired,
            "context": _context(g), "triggers_up": _triggers_up(g, fired, held, cur), "triggers_down": _triggers_down(g, fired, held, cur), "levels": _levels(g, cur, vc), "plan_after_results": plan}


def _context(g) -> list[str]:
    """Valuation and the market's drawdown: shown, never a trigger."""
    out = []
    pe, spe, med = g("valuation", "pe_trailing_n"), g("valuation", "sector_pe_n"), g("valuation", "pe_3y_median_n")
    if pe:
        bits = [f"P/E {pe:g}"]
        if spe:
            bits.append(f"sector {spe:g}")
        if med:
            bits.append(f"its own 3-year median {med:g}")
        out.append("Valuation (context only): " + ", ".join(bits))
    dd, name = g("index", "dd_from_peak_pct"), g("index", "index_txt")
    if dd is not None:
        out.append(f"Market (context only): {name} is {_pc(abs(dd))} below its 52-week peak" + (f"; VIX {g('regime', 'vix_n'):g}" if g("regime", "vix_n") else ""))
    return out


def _plan_after_results(pack: dict, g, cur: str) -> str:
    rows = (B.find(pack, "results") or {}).get("rows") or []
    last = rows[-1] if rows else None
    prev = f"The last quarter ({_day(last['period_end'])}) was revenue {_sp(last['rev_yoy_pct'])}, profit {B._nm(last['profit_yoy_pct'], last.get('profit_yoy_why'))} on the year before. " if last else ""
    return (f"Plan for after the results ({_day(g('results', 'next_results_date'))}): {prev}an add is allowed again if the new quarter is not weaker than that "
            f"(revenue and profit up on the year before), the Evaluator stays out of red and no other gate is shut. A second weak quarter in a row is a thesis break (Sell).")


def _triggers_up(g, fired: list[dict], held: bool, cur: str) -> list[str]:
    ids = {f["id"] for f in fired}
    out = []
    if "results_near" in ids:
        out.append(f"Results on {_day(g('results', 'next_results_date'))} not weaker than the last quarter: the add gate opens after them")
    if "wait_turn" in ids and g("price", "prev_high_px"):
        out.append(f"A close above {_px(g('price', 'prev_high_px'), cur)} (the previous day's high) is the turn signal")
    if "over_cap" in ids or "at_cap" in ids:
        out.append(f"The position falling back under {_pc(g('owner', 'cap_pct'), 0)} of the book (or the book growing) frees room to add")
    if g("price", "sma50_px") and g("price", "close_px") and g("price", "close_px") < g("price", "sma50_px"):
        out.append(f"A close back above the 50-day average ({_px(g('price', 'sma50_px'), cur)}) would repair the trend")
    if g("system", "evaluator_ambers_n"):
        out.append("Evaluator ambers clearing (it re-runs with the nightly Recommended run)")
    if not held and not (g("system", "in_pool_flag") or g("system", "in_top_flag")):
        out.append("The stock entering the Recommended pool or top list (the rules then turn it into a Buy)")
    return out


def _triggers_down(g, fired: list[dict], held: bool, cur: str) -> list[str]:
    ids = {f["id"] for f in fired}
    out = []
    close = g("price", "close_px")
    live = [v for v in (g("owner", "stop_px"), g("owner", "trail_px")) if v is not None and (close is None or v < close)]  # a level the close is under is already broken
    stop = max(live, default=None)
    if held and stop is not None:
        out.append(f"A close below {_px(stop, cur)}: the exit plan sells")
    wq = g("results", "weak_quarters_in_a_row_n", 0) or 0
    if "weak_quarters" not in ids and (g("results", "quarters_n") or 0) >= 2:
        out.append("A second weak quarter in a row (revenue and profit down on the year before) is a thesis break: Sell" if wq == 1 else "Two weak quarters in a row (revenue and profit down on the year before) are a thesis break: Sell")
    if not ({"guidance_cut", "target_cut"} & ids):
        out.append("A guidance or target cut typed as a fact (My Book facts) is a thesis break")
    if "evaluator_red" not in ids:
        out.append("The Evaluator turning red is a thesis break")
    if g("price", "lo_52w_px") and "wait_turn" not in ids and (close is None or g("price", "lo_52w_px") < close):
        out.append(f"A close below the 52-week low ({_px(g('price', 'lo_52w_px'), cur)}) shuts the add gate until a turn signal")
    return out


def _levels(g, cur: str, vc: dict) -> list[dict]:
    close = g("price", "close_px")
    cand = [("stop", g("owner", "stop_px"), "Stop"), ("trail", g("owner", "trail_px"), "Trailing stop"), ("target", g("owner", "t1_px"), "First target"),
            ("target", g("owner", "thesis_target_px"), "Thesis profit target"), ("add", g("owner", "ladder_next_px"), "My Book next add level"),
            ("add", g("owner", "resolver_level_px") if g("owner", "resolver_action_txt") == "ADD" else None, "Add limit (advice resolver)"),
            ("signal", g("price", "prev_high_px"), "Previous day's high (turn signal)"), ("support", g("price", "lo_52w_px"), "52-week low"), ("resistance", g("price", "hi_52w_px"), "52-week high"),
            ("support", g("price", "sma200_px"), "200-day average"), ("support", g("price", "sma50_px"), "50-day average"), ("support", g("stage", "range_floor_px"), "Range floor"),
            ("resistance", g("stage", "range_ceiling_px"), "Range ceiling"), ("add", g("stage", "half_pullback_level_px"), "Half-pullback level after the results jump")]
    out, seen = [], []
    for kind, px, label in cand:
        if px is None or any(abs(px / s - 1) < 0.001 for s in seen):
            continue
        seen.append(px)
        status = ("broken" if kind in ("stop", "trail") and close is not None and close <= px
                  else "reached" if kind == "target" and close is not None and close >= px else None)
        out.append({"kind": kind, "label": label + (f" (already {status})" if status else ""), "px": px} | ({"status": status} if status else {}))
    out.sort(key=lambda x: -x["px"])
    return out[: int(vc["levels_max"])]


# ----------------------------------------------------------------------------- text of the verdict block
def block_text(v: dict, cur: str | None = None) -> str:
    """The verdict as plain text lines (also what the model is told it may not change)."""
    cur = cur or B.CUR[v["market"]]
    lines = [f"VERDICT (rules, fixed): {v['action']} — {v['line']}"]
    if v["rules"]:
        lines.append("Rules that fired:")
        lines += [f"- {r['label']}: {r['text']}" for r in v["rules"]]
    else:
        lines.append("Rules that fired: none; the base reading stands.")
    if v["plan_after_results"]:
        lines.append(v["plan_after_results"])
    if v["triggers_up"]:
        lines.append("What would improve the view: " + "; ".join(v["triggers_up"]))
    if v["triggers_down"]:
        lines.append("What would worsen it: " + "; ".join(v["triggers_down"]))
    if v["levels"]:
        lines.append("Levels: " + "; ".join(f"{x['label']} {_px(x['px'], cur)}" for x in v["levels"]))
    lines += v["context"]
    return "\n".join(lines)


def verdict_hash(v: dict) -> str:
    return hashlib.sha256(json.dumps({"a": v["action"], "r": [(r["id"], r["numbers"]) for r in v["rules"]]}, sort_keys=True, default=str).encode()).hexdigest()[:16]


def compact(v: dict) -> dict:
    """What a chat message keeps of its verdict."""
    return {k: v[k] for k in ("action", "line", "held", "price", "as_of", "rules", "triggers_up", "triggers_down", "levels", "plan_after_results", "context")}


# ----------------------------------------------------------------------------- store and score
def store(conn, v: dict, pack_hash: str | None = None, chat_id: int | None = None) -> int | None:
    """Stores a verdict the tab showed (once per day and content). Needs a write connection. Returns the row id, None when it was already there."""
    r = conn.execute(
        "INSERT INTO stock_verdicts (market, symbol, as_of, price, action, held, rules, verdict_hash, fact_pack_hash, chat_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
        "ON CONFLICT (market, symbol, as_of, verdict_hash) DO NOTHING RETURNING id",
        (v["market"], v["symbol"], v["as_of"], v["price"], v["action"], v["held"], json.dumps(v["rules"], default=str), verdict_hash(v), pack_hash, chat_id)).fetchone()
    conn.commit()
    return r[0] if r else None


def hit(action: str, excess: float, cfg: dict) -> bool:
    """Was the verdict right? Buy / Add: the stock beat the index. Sell / Trim / Avoid: it lagged the index. Hold: it did not lag the index by more than
    the margin. Hold, don't add yet: it did not beat the index by more than the margin (waiting cost nothing)."""
    s = cfg["score"]
    if action in BULL:
        return excess > float(s["index_margin"])
    if action in BEAR:
        return excess < -float(s["index_margin"])
    if action in ("Hold", "Review"):
        return excess > -float(s["hold_margin"])
    return excess < float(s["hold_margin"])


def action_value(action: str, ret: float) -> float:
    """What the action earned against holding unchanged (or against doing nothing for a Buy): Buy / Add +ret, Sell / Avoid -ret (the loss avoided),
    Trim half of that, Hold 0."""
    return {"Buy": ret, "Add": ret, "Sell": -ret, "Avoid": -ret, "Trim": -0.5 * ret}.get(action, 0.0)


def score(conn, market: str, today: dt.date | None = None, cfg: dict | None = None) -> dict:
    """Fills `outcomes` of the stored verdicts whose 10 / 20 / 60 sessions are complete: the stock's return from the verdict's close, the index's, the
    excess, whether the verdict was right and what the action earned against holding unchanged. Never filled early, never changed once filled."""
    cfg = cfg or B.load_config()
    hz = [int(h) for h in cfg["score"]["horizons"]]
    today = today or paper.last_session(conn, market)
    rows = conn.execute("SELECT id, symbol, as_of, price, action, outcomes FROM stock_verdicts WHERE market = %s ORDER BY as_of", (market,)).fetchall()
    todo = [r for r in rows if any(str(h) not in (r[5] or {}) for h in hz)]
    if not todo or today is None:
        return {"market": market, "scored": 0, "pending": len(todo)}
    start, end = min(r[2] for r in todo), today
    bars, _ = observe.bars_by_symbol(conn, market, sorted({r[1] for r in todo}), start - dt.timedelta(days=5), end)
    bench = observe._benchmark(conn, market, start, end)["close"].dropna()  # close to close, like the stock's own return here
    n = 0
    for vid, sym, d, _price, action, out in todo:
        g = bars.get(sym)
        if g is None:
            continue
        out = dict(out or {})
        base = g[g["trade_date"] <= d].dropna(subset=["ac"])
        after = g[g["trade_date"] > d].dropna(subset=["ac"])
        if base.empty:
            continue
        p0 = float(base["ac"].iloc[-1])
        for h in hz:
            if str(h) in out or len(after) < h:
                continue
            day_h = after["trade_date"].iloc[h - 1]
            ret = float(after["ac"].iloc[h - 1]) / p0 - 1
            b0, b1 = observe._bench_at(bench, d), observe._bench_at(bench, day_h)
            idx = (b1 / b0 - 1) if b0 and b1 else None
            ex = ret - idx if idx is not None else None
            out[str(h)] = {"ret": round(ret, 5), "index": None if idx is None else round(idx, 5), "excess": None if ex is None else round(ex, 5), "date": day_h.isoformat(),
                           "hit": None if ex is None else hit(action, ex, cfg), "action_value": round(action_value(action, ret), 5)}
            n += 1
        conn.execute("UPDATE stock_verdicts SET outcomes = %s WHERE id = %s", (json.dumps(out), vid))
    conn.commit()
    return {"market": market, "scored": n, "pending": len(todo)}


def summary(conn, market: str | None = None, cfg: dict | None = None) -> dict:
    """The overall hit rate per horizon (and per action) of the scored verdicts, against what luck alone would give; "too few" under [score] min_n."""
    cfg = cfg or B.load_config()
    hz, min_n = [str(h) for h in cfg["score"]["horizons"]], int(cfg["score"]["min_n"])
    q = "SELECT market, symbol, as_of, action, outcomes FROM stock_verdicts" + (" WHERE market = %s" if market else "")
    rows = conn.execute(q, (market,) if market else ()).fetchall()
    out: dict = {"cohort": COHORT, "total": len(rows), "min_n": min_n, "horizons": {}}
    for h in hz:
        scored = [(r[3], r[4][h]) for r in rows if r[4] and h in r[4] and r[4][h].get("hit") is not None]
        by: dict = {}
        for a, o in scored:
            d = by.setdefault(a, {"n": 0, "hits": 0, "excess": [], "value": []})
            d["n"] += 1
            d["hits"] += bool(o["hit"])
            d["excess"].append(o["excess"])
            d["value"].append(o["action_value"])
        n = len(scored)
        out["horizons"][h] = {"n": n, "hit_rate": (sum(1 for _, o in scored if o["hit"]) / n) if n >= min_n else None, "enough": n >= min_n,
                              "mean_excess": float(np.mean([o["excess"] for _, o in scored])) if n else None,
                              "mean_action_value": float(np.mean([o["action_value"] for _, o in scored])) if n else None,
                              "by_action": {a: {"n": d["n"], "hit_rate": d["hits"] / d["n"] if d["n"] >= min_n else None, "mean_excess": float(np.mean(d["excess"]))} for a, d in by.items()}}
    return out


def history(conn, market: str, symbol: str, limit: int = 30) -> list[dict]:
    """The verdicts the tab showed for this stock, newest first, with what became of them."""
    cols = ["id", "as_of", "ts", "price", "action", "held", "rules", "outcomes"]
    rows = conn.execute(f"SELECT {', '.join(cols)} FROM stock_verdicts WHERE market = %s AND symbol = %s ORDER BY as_of DESC, id DESC LIMIT %s", (market, symbol.upper(), limit)).fetchall()
    out = []
    for r in rows:
        d = dict(zip(cols, r, strict=True))
        d["price"] = float(d["price"])
        d["as_of"] = d["as_of"].isoformat()
        d["ts"] = d["ts"].isoformat(timespec="seconds")
        d["rules"] = [x["id"] for x in d["rules"] or []]
        out.append(d)
    return out


def nightly(conn, market: str) -> dict:
    """Scores what is due (guarded by the caller: a failure here never fails the nightly job)."""
    return score(conn, market)

