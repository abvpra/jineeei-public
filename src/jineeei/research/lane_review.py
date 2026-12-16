"""The live review of a lane (focus plan 2026-11-02, section 4).

After every `[review] every_closed` (30) closed trades of a lane (paper shadow + Trades; each day and stock counted once), the
lane's paper result is set against the random control on the same lists and against its luck band from the study:

  below the control AND below the luck band  -> propose `failed`   (any status but failed)
  above the control AND above the luck band  -> propose `trusted`  (a `lead` only), and only if it is also above the "most
                                                volatile stocks" baseline (the average trade of the latest pool model run's
                                                volatility test, same rule; skipped when none is stored)
  otherwise                                  -> no change (the review is recorded as `kept`)

A lane with no luck band on file is judged against break-even (0%). Too few closed paper or control trades (`min_each`) = no
verdict. A review is only ever a PROPOSAL: the owner approves or dismisses it (page, `jineeei lanes --approve/--dismiss`), and only
approving writes the status (lanes.set_status, logged with the review id). Thresholds are in config/lanes.toml [review]."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import lanes, returns

log = logging.getLogger(__name__)
COLS = ("id", "lane", "milestone", "at", "closed", "current_status", "proposed_status", "summary", "numbers", "state", "decided_at",
        "decided_by", "decision_note")  # fmt: skip


def settings() -> dict:
    r = lanes.load_config().get("review", {})
    return {"every_closed": int(r.get("every_closed", 30)), "min_each": int(r.get("min_each", 20)),
            "use_volatility_baseline": bool(r.get("use_volatility_baseline", True)),
            "objective": str(r.get("objective", "touch")), "min_lists": int(r.get("min_lists", 20))}  # fmt: skip


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.2%}"


def volatility_baseline(conn, market: str) -> dict | None:
    """The "most volatile stocks" baseline of the latest pool model run: {avg (average trade after costs), hit_rate, weeks}, or None."""
    r = conn.execute("SELECT models -> 'volatility_rule' FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
    v = r[0] if r else None
    if not v or v.get("net_mean") is None:
        return None
    return {"avg": v["net_mean"], "hit_rate": v.get("hit_rate"), "weeks": v.get("weeks")}


def judge(lane: dict, rec: dict, cfg: dict, vol: dict | None = None) -> dict:
    """{proposed (status or None), summary, numbers} for one lane from its live record. Pure: no database. `vol` is the volatility
    baseline (volatility_baseline): a `trusted` proposal also needs the lane's paper average above it."""
    st, ev = lane["status"], lane.get("evidence") or {}
    pa, ca = rec["paper"], rec["control"]
    band = ev.get("luck_band")
    lo, hi = (band[0], band[1]) if band else (0.0, 0.0)
    nums = {"paper_n": pa["n"], "paper_avg": pa["avg"], "control_n": ca["n"], "control_avg": ca["avg"], "trades_n": rec["trades"]["n"],
            "trades_avg": rec["trades"]["avg"], "band": band, "band_used": [lo, hi], "check_avg_trade": ev.get("check_avg_trade"),
            "volatility_avg": vol and vol["avg"]}  # fmt: skip
    head = f"{rec['closed']} closed ({pa['n']} paper, {rec['trades']['n']} real). Paper {_pct(pa['avg'])} vs control {_pct(ca['avg'])}"
    head += f", luck band {_pct(lo)} to {_pct(hi)}" if band else ", no luck band on file (break-even used)"
    if ev.get("check_avg_trade") is not None:
        head += f", study check {_pct(ev['check_avg_trade'])}"
    use_vol = bool(vol and cfg.get("use_volatility_baseline", True))
    if use_vol:
        head += f", the most volatile stocks {_pct(vol['avg'])}"
    if pa["n"] < cfg["min_each"] or ca["n"] < cfg["min_each"] or pa["avg"] is None or ca["avg"] is None:
        why = f"too few closed paper ({pa['n']}) or control ({ca['n']}) trades to judge (needs {cfg['min_each']} of each)"
        return {"proposed": None, "summary": f"{head}. No verdict: {why}.", "numbers": nums | {"no_verdict": True}}
    live, ctrl = pa["avg"], ca["avg"]
    if st != "failed" and live < ctrl and live < lo:
        return {"proposed": "failed", "summary": f"{head}. Below both: propose failed.", "numbers": nums}
    if st == "lead" and live > ctrl and live > hi:
        if use_vol and live <= vol["avg"]:
            return {"proposed": None, "summary": f"{head}. Above both, but not above picking the most volatile stocks: no change proposed.", "numbers": nums}
        return {"proposed": "trusted", "summary": f"{head}. Above both{' and above the most volatile stocks' if use_vol else ''}: propose trusted.", "numbers": nums}
    return {"proposed": None, "summary": f"{head}. No change proposed.", "numbers": nums}


# ----------------------------------------------------------------------------- the 2-week return objective
def _basket_stats(v: list[float]) -> dict:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(a):
        return {"lists": 0, "mean": None, "median": None, "worst10_mean": None}
    cut = max(1, int(np.ceil(len(a) * 0.1)))
    return {"lists": len(a), "mean": float(a.mean()), "median": float(np.median(a)), "worst10_mean": float(np.sort(a)[:cut].mean())}


def hold_records(conn, market: str) -> dict[str, dict]:
    """Per lane: the paper lists' baskets judged on the 2-week return (hold 10 sessions, buy the next open, sell the close of session 10, after the
    round-trip cost) instead of the exit rule's trade: {"paper": {lists, mean, median, worst10_mean}, "control": {...}} where each list's value is
    the mean ret10 of its picks and the control is the random picks of the SAME lists. Lists whose 10 sessions have not passed have no label yet."""
    df = lanes.paper_table(conn, market)
    if df.empty:
        return {}
    rcfg = returns.load_config()
    lab = returns.label_frame(conn, market, min(df["signal_date"]), max(df["signal_date"]), rcfg, symbols=sorted(df["symbol"].unique()))
    if lab.empty:
        return {}
    lab = lab.assign(signal_date=lab["as_of"].dt.date)[["signal_date", "symbol", "ret10"]]
    df = df.merge(lab, on=["signal_date", "symbol"], how="inner")
    out = {}
    ids = {lid for lst in df["lanes"] for lid in lst}
    for lid in sorted(ids):
        a = df[(df["kind"] == "algo") & df["lanes"].apply(lambda x, lid=lid: lid in x)]
        if a.empty:
            continue
        keys = set(zip(a["signal_date"], a["list_key"], strict=True))
        same = pd.Series([(d, k) in keys for d, k in zip(df["signal_date"], df["list_key"], strict=True)], index=df.index)
        c = df[(df["kind"] == "control") & same]
        out[lid] = {"paper": _basket_stats(list(a.groupby(["signal_date", "list_key"])["ret10"].mean())),
                    "control": _basket_stats(list(c.groupby(["signal_date", "list_key"])["ret10"].mean()))}
    return out


def volatility_hold(conn, market: str) -> dict | None:
    """The most volatile stocks' weekly top-5 basket, mean and median ret10 after costs, from the latest pool run's return judgement (same rule)."""
    r = conn.execute("SELECT walk -> 'returns' -> 'volatility' FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
    v = r[0] if r else None
    if not v or v.get("mean") is None:
        return None
    return {"mean": v["mean"], "median": v.get("median"), "weeks": v.get("weeks")}


def judge_returns(lane: dict, hold: dict | None, cfg: dict, vol: dict | None = None) -> dict:
    """{proposed, summary, numbers} on the 2-week return: the lane's paper baskets against the random control on the same lists, mean AND median.
    failed = below the control on both and below zero; trusted (a `lead` only) = above the control on both and, when a baseline is stored, above the
    most volatile stocks on both. Needs `min_lists` labelled lists of each; otherwise no verdict. Pure: no database."""
    st = lane["status"]
    pa, ca = (hold or {}).get("paper") or {}, (hold or {}).get("control") or {}
    nums = {"objective": "returns", "hold_lists": pa.get("lists"), "control_lists": ca.get("lists"), "paper_mean": pa.get("mean"), "paper_median": pa.get("median"),
            "paper_worst10": pa.get("worst10_mean"), "control_mean": ca.get("mean"), "control_median": ca.get("median"),
            "volatility_mean": vol and vol.get("mean"), "volatility_median": vol and vol.get("median")}  # fmt: skip
    head = f"Hold 10 sessions after costs: paper lists {_pct(pa.get('mean'))} mean / {_pct(pa.get('median'))} median ({pa.get('lists') or 0} lists) vs random picks of the same lists {_pct(ca.get('mean'))} / {_pct(ca.get('median'))}"
    use_vol = bool(vol and cfg.get("use_volatility_baseline", True))
    if use_vol:
        head += f", the most volatile stocks {_pct(vol['mean'])} / {_pct(vol.get('median'))}"
    if (pa.get("lists") or 0) < cfg["min_lists"] or (ca.get("lists") or 0) < cfg["min_lists"] or pa.get("mean") is None or ca.get("mean") is None:
        return {"proposed": None, "summary": f"{head}. No verdict: needs {cfg['min_lists']} lists with a 10-session result for the paper picks and the control.", "numbers": nums | {"no_verdict": True}}
    above = pa["mean"] > ca["mean"] and pa["median"] > ca["median"]
    below = pa["mean"] < ca["mean"] and pa["median"] < ca["median"]
    if st != "failed" and below and pa["mean"] < 0:
        return {"proposed": "failed", "summary": f"{head}. Below the control on mean and median, and below zero: propose failed.", "numbers": nums}
    if st == "lead" and above:
        if use_vol and not (pa["mean"] > vol["mean"] and pa["median"] > (vol.get("median") if vol.get("median") is not None else -9)):
            return {"proposed": None, "summary": f"{head}. Above the control, but not above picking the most volatile stocks on mean and median: no change proposed.", "numbers": nums}
        return {"proposed": "trusted", "summary": f"{head}. Above the control on mean and median{' and above the most volatile stocks' if use_vol else ''}: propose trusted.", "numbers": nums}
    return {"proposed": None, "summary": f"{head}. No change proposed.", "numbers": nums}


def _row(r) -> dict:
    return dict(zip(COLS, r, strict=True))


def run(conn, market: str) -> list[dict]:
    """Reviews every lane that has reached a new milestone and has none yet; returns the new reviews (also the `kept` ones)."""
    import json

    cfg = settings()
    recs, reg = lanes.records(conn, market), lanes.registry(conn, market)
    ret_obj = cfg["objective"] == "returns"
    vol = (volatility_hold(conn, market) if ret_obj else volatility_baseline(conn, market)) if cfg["use_volatility_baseline"] else None
    holds = hold_records(conn, market) if ret_obj else {}
    new = []
    for lid, rec in recs.items():
        ln = reg.get(lid)
        k = rec["closed"] // cfg["every_closed"]
        if ln is None or k < 1:
            continue
        have = conn.execute("SELECT id, state, numbers FROM lane_reviews WHERE lane = %s AND milestone = %s", (lid, k)).fetchone()
        if have and not (have[1] == "kept" and (have[2] or {}).get("no_verdict")):
            continue  # reviewed with a real verdict (kept, proposed, approved or dismissed): once per milestone
        j = judge_returns(ln, holds.get(lid), cfg, vol) if ret_obj else judge(ln, rec, cfg, vol)
        if have:  # an earlier "no verdict" (too little data) does not use the milestone up: judged again each night until a verdict is possible
            if j["numbers"].get("no_verdict"):
                continue
            row = conn.execute(
                "UPDATE lane_reviews SET at = now(), closed = %s, current_status = %s, proposed_status = %s, summary = %s, numbers = %s::jsonb, state = %s "
                "WHERE id = %s RETURNING " + ", ".join(COLS),
                (rec["closed"], ln["status"], j["proposed"], j["summary"], json.dumps(j["numbers"]), "open" if j["proposed"] else "kept", have[0])).fetchone()  # fmt: skip
        else:
            row = conn.execute(
                "INSERT INTO lane_reviews (lane, milestone, closed, current_status, proposed_status, summary, numbers, state) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s) RETURNING " + ", ".join(COLS),
                (lid, k, rec["closed"], ln["status"], j["proposed"], j["summary"], json.dumps(j["numbers"]),
                 "open" if j["proposed"] else "kept")).fetchone()  # fmt: skip
        new.append(_row(row))
    conn.commit()
    return new


def seed_proposals(conn, reg: dict[str, dict]) -> list[dict]:
    """A status proposed in config/lanes.toml (`[lane.X] proposal = {status, reason}`) becomes one open review (milestone 0), once: it reaches the Lanes
    panel and Telegram like a live review, and only the owner's approval changes the status. Not repeated after it is approved or dismissed."""
    import json

    out = []
    for lid, ln in reg.items():
        pr = ln.get("proposal")
        if not pr or pr.get("status") not in lanes.RANK or pr["status"] == ln["status"]:
            continue
        if conn.execute("SELECT 1 FROM lane_reviews WHERE lane = %s AND milestone = 0", (lid,)).fetchone():
            continue
        summary = f"Proposed in the config: {ln['status']} → {pr['status']}. {pr.get('reason', '')}".strip()
        row = conn.execute(
            "INSERT INTO lane_reviews (lane, milestone, closed, current_status, proposed_status, summary, numbers, state) "
            "VALUES (%s, 0, 0, %s, %s, %s, %s::jsonb, 'open') RETURNING " + ", ".join(COLS),
            (lid, ln["status"], pr["status"], summary, json.dumps({"source": "config proposal"}))).fetchone()  # fmt: skip
        out.append(_row(row))
    return out


def listing(conn, market: str | None = None, state: str | None = None, limit: int = 100) -> list[dict]:
    q, args = "SELECT " + ", ".join(COLS) + " FROM lane_reviews WHERE true", []
    if market:
        q += " AND lane LIKE %s"
        args.append(market + ":%")
    if state:
        q += " AND state = %s"
        args.append(state)
    return [_row(r) for r in conn.execute(q + " ORDER BY id DESC LIMIT %s", [*args, limit]).fetchall()]


def decide(conn, review_id: int, approve: bool, actor: str, note: str = "", via: str = "page") -> dict:
    """The owner's answer to a proposal. Approving sets the status (logged, with this review's id); dismissing needs a reason."""
    row = conn.execute("SELECT " + ", ".join(COLS) + " FROM lane_reviews WHERE id = %s FOR UPDATE", (review_id,)).fetchone()
    if row is None:
        raise lanes.Invalid(f"No review #{review_id}.")
    r = _row(row)
    if r["state"] != "open":
        raise lanes.Invalid(f"Review #{review_id} is already {r['state']}.")
    if not (actor or "").strip():
        raise lanes.Invalid("Say who is deciding.")
    if approve:
        now = lanes.registry(conn)[r["lane"]]["status"]
        if now != r["current_status"]:
            raise lanes.Invalid(f"{r['lane']} changed from {r['current_status']} to {now} since this proposal; dismiss it and let the next review decide.")
        lanes.set_status(conn, r["lane"], r["proposed_status"], f"live review #{review_id}: {r['summary']}" + (f" Owner: {note.strip()}" if note.strip() else ""),
                         actor=actor, via=via, proposal_id=review_id)  # fmt: skip
    elif not (note or "").strip():
        raise lanes.Invalid("Give a reason for dismissing: it is kept with the review.")
    conn.execute("UPDATE lane_reviews SET state = %s, decided_at = now(), decided_by = %s, decision_note = %s WHERE id = %s",
                 ("approved" if approve else "dismissed", actor.strip(), (note or "").strip() or None, review_id))  # fmt: skip
    conn.commit()
    return next(x for x in listing(conn, limit=500) if x["id"] == review_id)


def message(new: list[dict]) -> str | None:
    """The Telegram text for new proposals (None when there is nothing for the owner to decide)."""
    props = [r for r in new if r["state"] == "open"]
    if not props:
        return None
    lines = ["🔎 Lane review: a status change is proposed (nothing changed; you decide)"]
    for r in props:
        lines.append(f"• #{r['id']} {r['lane']}: {r['current_status']} → {r['proposed_status']}. {r['summary']}")
    lines.append("Approve or dismiss on Recommended → Lanes, or: jineeei lanes --approve ID / --dismiss ID --reason ...")
    return "\n".join(lines)


def run_and_tell(conn, market: str, *, notify: bool = True) -> dict:
    """The nightly step: new reviews, and a Telegram message for any proposal. Never raises into the run it rides on."""
    out: dict = {"new": 0, "proposals": 0}
    try:
        new = run(conn, market)
        new += seed_proposals(conn, lanes.registry(conn, market))
        conn.commit()
        out |= {"new": len(new), "proposals": sum(r["state"] == "open" for r in new)}
        text = message(new)
        if text and notify:
            from .. import notify as tg

            tg.send(text)
            out["sent"] = True
    except Exception as e:
        log.exception("lane review failed")
        conn.rollback()
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out
