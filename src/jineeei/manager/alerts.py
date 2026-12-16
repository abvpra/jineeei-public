"""Telegram alerts of the manager (research/notify.py; logged instead when no bot is configured). One place, so tests can capture them.

Sent: the run summary, any denied tool attempt, any rejected citation, a search query that contained portfolio numbers, kill switch changes,
runs over 30 turns or over 2x the median tokens; fills, exits (with the exit reason and the P&L) and one NAV line a day per market (TASK 3).
Never: a token, a key, the transcript."""

from __future__ import annotations

from . import notifier

PREFIX = "Jineeei manager"


def send(text: str, kind: str = "security", muted: bool = False) -> bool:
    """Every message goes through the one notifier interface (notifier.py); only the account's own messages (order / fill / exit / nav) can be muted."""
    return notifier.deliver(f"{PREFIX} · {text}", kind, muted)


def run_summary(market: str, run_id: int, status: str, note: str | None, accepted: int, rejected: int, turns: int | None, tokens: int | None,
                seconds: float | None, cost: float | None = None, tokens_split: str | None = None) -> bool:
    bits = [f"{market} run {run_id}: {status}" + (f" ({note})" if note else "")]
    if accepted or rejected:
        bits.append(f"orders {accepted} accepted, {rejected} rejected")
    if turns is not None:
        bits.append(f"{turns} turns")
    if tokens:
        bits.append(f"{tokens:,} tokens (incl. cache" + (f": {tokens_split}" if tokens_split else "") + ")")
    if cost:
        bits.append(f"~${cost:.2f} API-equivalent")
    if seconds:
        bits.append(f"{seconds / 60:.1f} min")
    return send(" · ".join(bits))


def denied_tool(market: str, run_id: int, items: list[dict]) -> bool:
    what = "; ".join(f"{d.get('tool')}: {d.get('why')}" for d in items[:3])
    return send(f"DENIED TOOL ATTEMPT in {market} run {run_id}: {what[:300]}")


def rejected_citation(market: str, run_id: int, symbol: str | None, why: str) -> bool:
    return send(f"REJECTED CITATION in {market} run {run_id} ({symbol or '?'}): {why[:300]}")


def query_leak(market: str, run_id: int, queries: list[str]) -> bool:
    return send(f"SEARCH QUERY WITH PORTFOLIO NUMBERS in {market} run {run_id}: {' | '.join(q[:80] for q in queries[:3])}")


def reply_too_large(market: str, run_id: int, tool: str, chars: int) -> bool:
    """Never muted (kind "security"): the model could not read a tool reply, so any decision it made was made blind."""
    return send(f"TOOL REPLY TOO LARGE FOR THE MODEL in {market} run {run_id}: {tool} returned {chars:,} chars; the run is marked failed")


def brief_size_check(market: str, problems: list[str]) -> bool:
    return send(f"BRIEF TOO LARGE before the {market} run: " + "; ".join(problems)[:300])


def kill_switch(stopped: bool, by: str, note: str = "") -> bool:
    return send(("STOPPED" if stopped else "STARTED") + f" by {by}" + (f": {note}" if note else ""))


def heavy_run(market: str, run_id: int, why: str) -> bool:
    return send(f"{market} run {run_id} was heavy: {why}")


# ----------------------------------------------------------------------------- the money side (TASK 3)
def _cur(market: str) -> str:
    return "₹" if market == "IN" else "$"


EXIT_WORDS = {"target": "target hit", "stop": "stop hit", "gap_target": "gapped over the target (sold at the open)", "gap_stop": "gapped under the stop (sold at the open)",
              "max_hold": "max hold reached", "manager_sell": "the manager sold", "sell_order": "the manager sold", "sell": "sold", "owner_override": "sold by YOU (owner override)"}


def order_placed(market: str, o: dict, muted: bool = False) -> bool:
    """A buy, sell or plan revision the model placed (accepted): what, how much, its plan and its reason, cut at a word."""
    from .panel import trim

    c = _cur(market)
    side = o.get("side")
    bits = [f"{market} paper {str(side).upper()} order {o.get('symbol')}"]
    if o.get("money"):
        bits.append(f"{c}{float(o['money']):,.0f}")
    if side == "buy":
        bits.append(f"target +{o.get('target')}% " + (f"stop -{o.get('stop')}%" if o.get("stop") is not None else "thesis: no stop") + f" max hold {o.get('max_hold_days')} sessions")
    elif side == "revise":
        bits.append("plan revised")
    ent = o.get("entry") or {}
    if side != "revise":
        bits.append("limit order" if ent.get("type") == "limit" else "at the next open")
    if o.get("reason"):
        bits.append(trim(o["reason"].replace("\n", " "), 160))
    return send(" · ".join(bits), "order", muted)


def fill(market: str, f: dict, order: dict, muted: bool = False) -> bool:
    """One fill of the manager's account. A sell shows its exit reason and what it made."""
    c = _cur(market)
    units = f"{f['units']:g}"
    base = f"{market} paper {f['side'].upper()} {units} {f['symbol']} at {c}{f['price']:,.2f} (fees {c}{f['fees']:,.2f})"
    if f["side"] == "sell":
        why = EXIT_WORDS.get(order.get("exit_reason") or "", order.get("exit_reason") or "sold")
        pnl = f.get("realised")
        base += f" · {why}" + (f" · P&L {'+' if pnl >= 0 else '-'}{c}{abs(pnl):,.2f}" if pnl is not None else "")
    return send(base, "exit" if f["side"] == "sell" else "fill", muted)


def daily_nav(market: str, day, line: str, muted: bool = False) -> bool:
    return send(f"{market} {day:%d %b}: {line}", "nav", muted)
