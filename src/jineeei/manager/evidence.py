"""Exit evidence for the brief: what the system's own studies found about exits, as FACTS with their numbers (the model still chooses its plans).

From the stored Exit study (P_hold, hold until profit with no stop, against the v0 engine and the fixed P0 exit with its tight stop, on the same entries,
check period) and the stored Observation (the top 10 held two weeks with no stop). Nothing is computed here: a study that was never run, or has no
numbers yet, is said so and left out. Never raises."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def _pct(v) -> str | None:
    return None if v is None else f"{100 * float(v):+.2f}%"


def exit_study_facts(conn, market: str) -> dict:
    from ..research import exit_study

    r = exit_study.latest(conn, market)
    if not r or not r.get("ok", True):
        return {"available": False, "note": "the Exit study has not been run for this market"}
    pooled = (r.get("sets") or {}).get("pooled") or {}
    pol = pooled.get("policies") or {}
    out: dict = {"available": True, "window": r.get("window"), "run": r.get("stored_at"), "live_exit_policy": r.get("exit_policy")}
    rows = {}
    for key, label in (("p0", "P0: fixed target and a tight stop (-5% style)"), ("v0", "v0: the rules engine with its stops")):
        c = ((pol.get(key) or {}).get("check")) or {}
        if c.get("n"):
            rows[key] = {"label": label, "n": c["n"], "avg_per_trade_pct": _pct(c.get("avg")), "per_month_pct": _pct(c.get("monthly")), "hit_rate": c.get("hit")}
    best = None
    for hk, h in (pooled.get("hold") or {}).items():
        c = ((h.get("check") or {}).get("hold")) or {}
        if c.get("n") and c.get("monthly") is not None and (best is None or c["monthly"] > best[1]["monthly"]):
            best = (hk, c, h)
    if best:
        hk, c, h = best
        rows["p_hold"] = {"label": f"P_hold: {h.get('label')} (no stop, hold until profit)", "n": c["n"], "avg_per_trade_pct": _pct(c.get("avg")), "per_month_pct": _pct(c.get("monthly")),
                          "hit_rate": c.get("hit"), "under_water_days_avg": c.get("under_avg"), "worst_5pct": _pct(c.get("worst5"))}
    out["policies"] = rows
    p, v, ph = (rows.get(k) or {} for k in ("p0", "v0", "p_hold"))

    def mo(x):
        return float(str(x["per_month_pct"]).rstrip("%")) if x.get("per_month_pct") else None

    facts = []
    if mo(ph) is not None and mo(v) is not None:
        facts.append(f"Exit study ({market}, check period, same entries): P_hold {ph['per_month_pct']} a month vs the v0 engine {v['per_month_pct']}.")
    if mo(p) is not None and mo(ph) is not None and mo(p) < mo(ph):
        facts.append(f"The fixed exit with a tight stop made {p['per_month_pct']} a month on those entries: tight stops lost against holding.")
    out["facts"] = facts
    return out


def observation_facts(conn, market: str) -> dict:
    from ..research import observe_stats

    r = observe_stats.latest(conn, market)
    top = (((r or {}).get("baseline") or {}).get("top10")) or {}
    ret = top.get("ret10") or {}
    if not top.get("n") or not ret:
        return {"available": False}
    out = {"available": True, "n": top["n"], "held_two_weeks_no_stop_avg_pct": _pct(ret.get("mean")), "share_positive": ret.get("share_pos"), "as_of": (r or {}).get("ran_at"),
           "facts": [f"Observation ({market}): the top 10 held two weeks with no stop averaged {_pct(ret.get('mean'))} after costs "
                     f"({round(100 * ret['share_pos'])}% of them positive, n={top['n']})." if ret.get("share_pos") is not None else
                     f"Observation ({market}): the top 10 held two weeks with no stop averaged {_pct(ret.get('mean'))} after costs (n={top['n']})."]}
    return out


def paper_stop_facts(conn, market: str) -> dict:
    """The paper test's own record with the -5% stop (the same names, same period), when the paper record has one."""
    from ..research import paper

    rec = paper.record(conn, market)
    g = (rec.get("groups") or {}).get("system") or (rec.get("groups") or {}).get("top") or {}
    n = g.get("closed") or g.get("n")
    avg = g.get("avg_return") if g.get("avg_return") is not None else g.get("avg")
    if not n or avg is None:
        return {"available": False}
    return {"available": True, "closed": n, "avg_pct": _pct(avg) if abs(float(avg)) < 5 else f"{float(avg):+.2f}%",
            "facts": [f"Paper test ({market}) with its tight stop: {n} closed, average {_pct(avg) if abs(float(avg)) < 5 else f'{float(avg):+.2f}%'}."]}


def exit_evidence(conn, market: str) -> dict:
    """The block the brief carries: facts first, with the source of each. The model decides; this only tells it what the studies found."""
    out: dict = {"note": "FACTS from the system's own studies about exits. They are evidence, not instructions: the plan (target, stop or thesis, max hold) stays your choice."}
    facts: list[str] = []
    for key, fn in (("exit_study", exit_study_facts), ("observation", observation_facts), ("paper", paper_stop_facts)):
        try:
            d = fn(conn, market)
        except Exception:
            log.warning("exit evidence %s failed", key, exc_info=True)
            with __import__("contextlib").suppress(Exception):
                conn.rollback()
            d = {"available": False}
        out[key] = d
        facts += d.get("facts") or []
    out["facts"] = facts
    return out
