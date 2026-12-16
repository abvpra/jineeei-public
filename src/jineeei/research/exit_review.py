"""The live review of the exit policy (hold until profit against the engine the account runs).

The Trades record keeps a p_hold shadow of every buy day's top list: the same picks, bought the same way, exited by the p_hold
policy (no price stop, sell at +gain or the v0 first target, else after the maximum hold; the guard of Evaluator red / news shock and
two weak quarters stays on). After every `[review] every_closed` (30) closed p_hold shadow trades, the two are compared on the same
picks and a review is stored:

  p_hold beats the live policy by more than `min_edge` per month of the money tied up (every pick counts, an open one at the last
  close, so sitting on losers shows)                                     -> propose switching the market to p_hold
  otherwise                                                              -> no change (the review is recorded as `kept`)

A review is only ever a PROPOSAL. Approving records your decision and gives the exact two-line edit of config/exits.toml (policy and
version); the market changes only when that file is changed and the server restarted, like every exit change. Thresholds are in
config/exits.toml [review]."""

from __future__ import annotations

import json
import logging

from . import exits, trades

log = logging.getLogger(__name__)
COLS = ("id", "market", "milestone", "at", "closed", "current_policy", "proposed_policy", "summary", "numbers", "state", "decided_at",
        "decided_by", "decision_note")  # fmt: skip


class Invalid(trades.Invalid):
    pass


def settings(market: str) -> dict:
    r = exits.load_config(market=market, policy=False).get("review", {})
    return {"every_closed": int(r.get("every_closed", 30)), "min_edge": float(r.get("min_edge", 0.0))}


def _pct(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None else f"{x:+.{d}%}"


def judge(cmp: dict, cfg: dict) -> dict:
    """{proposed (policy or None), summary, numbers} from the record's exit comparison (trade_record.exit_compare). Pure: no database."""
    lv, hd = cmp["live"], cmp["hold"]
    nums = {"live_policy": cmp["live_policy"], "pairs": cmp["pairs"], "closed_hold": cmp["closed_hold"], "live": lv, "hold": hd,
            "edge_monthly": cmp["edge_monthly"], "edge_avg": cmp["edge_avg"], "min_edge": cfg["min_edge"]}  # fmt: skip
    head = (f"{cmp['closed_hold']} closed p_hold shadow trades ({cmp['pairs']} picks): per month of the money tied up {cmp['live_policy']} "
            f"{_pct(lv.get('monthly'))} against p_hold {_pct(hd.get('monthly'))}; average trade {_pct(lv.get('avg_all'))} against {_pct(hd.get('avg_all'))}; "
            f"time under water {lv.get('under_avg', 0):.1f} against {hd.get('under_avg', 0):.1f} sessions a trade; "
            f"still open and under water {lv.get('open_under_n', 0)} against {hd.get('open_under_n', 0)}")  # fmt: skip
    edge = cmp["edge_monthly"]
    if cmp["live_policy"] == "p_hold":
        return {"proposed": None, "summary": f"{head}. The market already runs p_hold.", "numbers": nums}
    if edge is not None and edge > cfg["min_edge"]:
        return {"proposed": "p_hold", "summary": f"{head}. p_hold is ahead by {edge:+.2%} a month: propose switching to p_hold.", "numbers": nums}
    return {"proposed": None, "summary": f"{head}. p_hold is not ahead: no change proposed.", "numbers": nums}


def _row(r) -> dict:
    return dict(zip(COLS, r, strict=True))


def run(conn, market: str) -> list[dict]:
    """Stores the review for the latest 30-trade milestone that has none (a `kept` one too); returns the new reviews."""
    from . import trade_record

    cfg = settings(market)
    cmp = trade_record.exit_compare(trade_record._runs(conn, market)["shadow"], market)
    if cmp is None:
        return []
    k = cmp["closed_hold"] // cfg["every_closed"]
    if k < 1 or conn.execute("SELECT 1 FROM exit_policy_reviews WHERE market = %s AND milestone = %s", (market, k)).fetchone():
        return []
    j = judge(cmp, cfg)
    row = conn.execute(
        "INSERT INTO exit_policy_reviews (market, milestone, closed, current_policy, proposed_policy, summary, numbers, state) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s) RETURNING " + ", ".join(COLS),
        (market, k, cmp["closed_hold"], cmp["live_policy"], j["proposed"], j["summary"], json.dumps(j["numbers"]),
         "open" if j["proposed"] else "kept")).fetchone()  # fmt: skip
    conn.commit()
    return [_row(row)]


def listing(conn, market: str | None = None, state: str | None = None, limit: int = 20) -> list[dict]:
    q, args = "SELECT " + ", ".join(COLS) + " FROM exit_policy_reviews WHERE true", []
    if market:
        q += " AND market = %s"
        args.append(market)
    if state:
        q += " AND state = %s"
        args.append(state)
    return [_row(r) for r in conn.execute(q + " ORDER BY id DESC LIMIT %s", [*args, limit]).fetchall()]


def edit_text(market: str, policy: str) -> str:
    """What to change in config/exits.toml to run `policy` in `market` (the version goes up by one)."""
    v = exits.load_config(market=market, policy=False)["version"]
    return f'In config/exits.toml, in [{market}]: policy = "{policy}" and version = {int(v) + 1}. Then pull and restart (update.sh).'


def decide(conn, review_id: int, approve: bool, actor: str, note: str = "", market: str | None = None) -> dict:
    """The owner's answer to a proposal. Approving records it and returns the edit to make (nothing is switched by itself);
    dismissing needs a reason."""
    row = conn.execute("SELECT " + ", ".join(COLS) + " FROM exit_policy_reviews WHERE id = %s FOR UPDATE", (review_id,)).fetchone()
    if row is None:
        raise Invalid(f"No exit policy review #{review_id}.")
    r = _row(row)
    if market and r["market"] != market:
        raise Invalid(f"Review #{review_id} is not a {market} review.")
    if r["state"] != "open":
        raise Invalid(f"Review #{review_id} is already {r['state']}.")
    if not (actor or "").strip():
        raise Invalid("Say who is deciding.")
    if approve:
        now = exits.load_config(market=r["market"])["policy"]
        if now != r["current_policy"]:
            raise Invalid(f"{r['market']} runs {now} now, not {r['current_policy']}; dismiss this proposal and let the next review decide.")
    elif not (note or "").strip():
        raise Invalid("Give a reason for dismissing: it is kept with the review.")
    conn.execute("UPDATE exit_policy_reviews SET state = %s, decided_at = now(), decided_by = %s, decision_note = %s WHERE id = %s",
                 ("approved" if approve else "dismissed", actor.strip(), (note or "").strip() or None, review_id))  # fmt: skip
    conn.commit()
    out = next(x for x in listing(conn, limit=500) if x["id"] == review_id)
    return out | ({"edit": edit_text(out["market"], out["proposed_policy"])} if approve else {})


def message(new: list[dict]) -> str | None:
    props = [r for r in new if r["state"] == "open"]
    if not props:
        return None
    lines = ["🔎 Exit policy review: a switch is proposed (nothing changed; you decide)"]
    for r in props:
        lines.append(f"• #{r['id']} {r['market']}: {r['current_policy']} → {r['proposed_policy']}. {r['summary']}")
    lines.append("Approve or dismiss on Trades → Record, or: jineeei exit-policy --approve ID / --dismiss ID --reason ...")
    return "\n".join(lines)


def run_and_tell(conn, market: str, *, notify: bool = True) -> dict:
    """The nightly step: a new review at each 30-trade milestone and a Telegram message for a proposal. Never raises into the run it rides on."""
    out: dict = {"new": 0, "proposals": 0}
    try:
        new = run(conn, market)
        out |= {"new": len(new), "proposals": sum(r["state"] == "open" for r in new)}
        text = message(new)
        if text and notify:
            from .. import notify as notify_mod

            notify_mod.send(text)
    except Exception as e:
        log.exception("exit policy review failed")
        conn.rollback()
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out
