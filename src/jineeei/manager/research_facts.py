"""Compact facts for the manager's brief (round 3): what the system's own studies say today. Every function returns facts that are present, or
{"status": "not run", ...} saying so; nothing is invented, and one failing study never breaks the brief (the caller wraps each in its own try).

  system_numbers      the live numbers behind the prompt's "How this system works": the paper result per stage, the lanes' results, the ranking's track record
  mover_model_facts   "Before the rally": its current top picks with the chance, its gate verdict and how it did against luck on held-out weeks
  prediction_facts    the prediction test: which Marks factors predicted this market and which hurt, IC and hit rate against the luck band, window and run date
  paper_facts         the paper record by stage and by list, with the P_hold lists' hit count against the control and the mark-to-market of the open trades
  study_verdicts      verdict rows for the studies the Verdicts board does not carry: range finder, half-pullback, low break
Prompt text lives in config/manager_prompt.md; tests/test_round3_manager.py checks that every field named here is explained there."""

from __future__ import annotations

import datetime as dt
import logging

log = logging.getLogger(__name__)

STAGES = ("base", "early", "late", "falling", "rebound")
STALE_STUDY_DAYS = 21


def _r(x, nd: int = 4):
    return None if x is None else round(float(x), nd)


def _age(stamp) -> int | None:
    try:
        d = dt.date.fromisoformat(str(stamp)[:10])
    except ValueError:
        return None
    return (dt.date.today() - d).days


def _clip(s, n: int = 160) -> str:
    from .brief import safe_label

    return safe_label(s, n) or ""


# ----------------------------------------------------------------------------- the paper record
def paper_facts(conn, market: str) -> dict:
    """The paper record by stage and by list. Only numbers the paper tracker stored: nothing recomputed here."""
    from ..research import paper

    rec = paper.record(conn, market)
    if not rec.get("groups"):
        return {"status": "not run", "why": "no paper lists have been stored yet"}

    def st(x: dict | None) -> dict:
        x = x or {}
        return {k: _r(x.get(k)) if isinstance(x.get(k), float) else x.get(k) for k in ("picks", "closed", "open", "avg", "win", "target", "stop", "mtm_avg", "hit", "hit_of", "under_water", "worst_open_dd")
                if x.get(k) is not None}

    by_stage = [{"stage": s["stage"], **st(s)} for s in rec.get("by_stage", [])]
    by_list: dict[str, dict] = {}
    for b in rec.get("batches", []):
        k = f"{b['list_key']}"
        acc = by_list.setdefault(k, {"list": b.get("label") or k, "exit": b.get("exit_policy"), "lists": 0, "picks": 0, "closed": 0})
        acc["lists"] += 1
        acc["picks"] += int((b.get("algo") or {}).get("picks") or 0)
        acc["closed"] += int((b.get("algo") or {}).get("closed") or 0)
    ph = rec.get("p_hold") or {}
    out = {"by_stage": by_stage, "no_stage": rec.get("no_stage"), "by_list": list(by_list.values())[:8],
           "algo": st(rec["groups"].get("algo")), "control": st(rec["groups"].get("control"))}
    if ph:
        out["p_hold"] = {"since": ph.get("since"), "lists": ph.get("lists"), "algo": st(ph.get("algo")), "control": st(ph.get("control")),
                         "benchmark": (ph.get("bench") or None)}
    return out


# ----------------------------------------------------------------------------- the mover model
def mover_model_facts(conn, market: str, n: int = 5) -> dict:
    from ..research import mover_model

    run = mover_model.latest_run(conn, market, mover_model.recipe_of(market, 10))
    if run is None:
        return {"status": "not run", "why": "the mover model has no stored run for this market"}
    walk = run.get("walk") or {}
    best = walk.get("best")
    hold = ((walk.get("models") or {}).get(best) or {}).get("hold") if best else None
    rand = ((walk.get("baselines") or {}).get("random") or {}).get("hold")
    picks = [{"symbol": p.get("symbol"), "chance_pct": _r(100 * float(p["p"]), 1) if p.get("p") is not None else None, "days_to_event": _r(p.get("days_to_event"), 0)}
             for p in (run.get("picks") or [])[:n]]
    gate = run.get("gate") if isinstance(run.get("gate"), dict) else {}
    failed = [c.get("name") for c in gate.get("checks", []) if not c.get("ok")]
    keep = ("weeks", "verdict", "hit_rate", "net_mean")
    return {"as_of": str(run.get("as_of")), "ran": run.get("created_at"), "age_days": _age(run.get("as_of")), "status": run.get("status"),
            "gate": {"passed": gate.get("passed"), "failed_checks": [_clip(x, 80) for x in failed][:4], "reason": _clip(gate.get("reason"), 160)},
            "held_out_from": walk.get("held_out_from"), "base_hit": _r(walk.get("base_hit")), "model": best,
            "held_out_model": {k: _r(v) if isinstance(v, float) else v for k, v in (hold or {}).items() if k in keep},
            "held_out_random": {k: _r(v) if isinstance(v, float) else v for k, v in (rand or {}).items() if k in keep}, "top": picks}


# ----------------------------------------------------------------------------- the prediction test
def prediction_facts(conn, market: str) -> dict:
    from ..web import services

    try:
        t = services.prediction_test(conn, market, horizon=20)
    except services.NoData:
        return {"status": "not run", "why": "the prediction has not been tested for this market yet"}
    s = t.get("summary") or {}
    comps = [c for c in t.get("components", []) if c.get("key") != "total" and c.get("t") is not None]
    help_ = sorted([c for c in comps if c["t"] >= 2], key=lambda c: -c["t"])[:5]
    hurt = sorted([c for c in comps if c["t"] <= -2], key=lambda c: c["t"])[:5]
    f = lambda c: {"factor": c["label"], "ic": _r(c["ic"], 3), "t": _r(c["t"], 1), "positive_days_pct": _r(100 * c["positive_days"], 0)}
    run = t.get("run") or {}
    return {"horizon_sessions": t.get("horizon"), "window": [str(s.get("from")), str(s.get("to"))], "run_date": str(run.get("created"))[:10], "age_days": _age(run.get("created")),
            "hit_rate": _r(s.get("hit_rate")), "hit_band": [_r(x) for x in s.get("hit_band") or []], "rank_ic": _r(s.get("rank_ic"), 3), "ic_band": [_r(x, 3) for x in s.get("ic_band") or []],
            "verdict": _clip(s.get("verdict"), 80), "factors_that_help": [f(c) for c in help_], "factors_that_hurt": [f(c) for c in hurt],
            "note": "A factor 'helps' when its own rank correlation with later moves has t >= 2 over non-overlapping periods, 'hurts' when t <= -2; the rest cannot be told from luck."}


# ----------------------------------------------------------------------------- studies the Verdicts board does not carry
def study_verdicts(conn, market: str) -> list[dict]:
    """Range finder, half-pullback and low break: one row each, from the stored run of that study. 'not run' when there is none."""
    rows = []

    def add(study: str, label: str, run: dict | None, judge) -> None:
        if not run:
            rows.append({"study": study, "label": label, "status": "not run"})
            return
        try:
            verdict, headline = judge(run)
        except Exception:  # noqa: BLE001 - an odd stored shape says so instead of failing the brief
            conn.rollback()
            verdict, headline = None, "stored result could not be read"
        age = _age(run.get("stored_at"))
        rows.append({"study": study, "label": label, "status": "stale" if age is not None and age > STALE_STUDY_DAYS else "ok", "ran": str(run.get("stored_at"))[:10], "age_days": age,
                     "verdict": verdict, "headline": _clip(headline, 220)})

    try:
        from ..research import range_finder

        add("range_finder", "Range finder (buy the floor, sell the ceiling)", range_finder.latest(conn, "study", market),
            lambda r: (_norm((r.get("conclusion") or {}).get("verdict")), (r.get("conclusion") or {}).get("text")))
    except Exception:  # noqa: BLE001
        conn.rollback()
        rows.append({"study": "range_finder", "label": "Range finder", "status": "not run"})
    try:
        from ..research import pullback

        def pb(r: dict):
            chosen = {k: v for k, v in (r.get("chosen") or {}).items() if v}
            return ("confirmed" if chosen else "not_confirmed",
                    (f"{r.get('events')} strong-results events; a pullback rule was chosen for {', '.join(chosen) or 'no exit policy'}"
                     f"{'' if chosen else ': none beat the comparators on both periods'}"))

        add("half_pullback", "Half-pullback entry after strong results", pullback.latest(conn, market, "strong"), pb)
    except Exception:  # noqa: BLE001
        conn.rollback()
        rows.append({"study": "half_pullback", "label": "Half-pullback", "status": "not run"})
    try:
        from ..research import low_break

        def lb(r: dict):
            plan = r.get("plan") or {}
            ok = bool(plan.get("proof_depth") or plan.get("buyback_window"))
            txt = " ".join(str((plan.get(k) or {}).get("reason") or "") for k in ("proof", "buyback"))
            return ("confirmed" if ok else "not_confirmed", txt)

        add("low_break", "Break of a 252-session low", low_break.latest(conn, market), lb)
    except Exception:  # noqa: BLE001
        conn.rollback()
        rows.append({"study": "low_break", "label": "Low break", "status": "not run"})
    return rows


def _norm(v) -> str | None:
    from ..research import verdicts

    return None if v is None else verdicts.norm(v)


# ----------------------------------------------------------------------------- the live numbers behind "How this system works"
def system_numbers(conn, market: str) -> dict:
    """Only the moving numbers; the explanation of every field is static text in config/manager_prompt.md (a cached prefix)."""
    from ..research import lanes, paper, pool_eval

    out: dict = {"note": "Live numbers for the sections of 'How this system works' in your instructions. Results are paper (fake money), after costs."}
    rec = paper.record(conn, market)
    out["paper_by_stage"] = [{"stage": s["stage"], "picks": s.get("picks"), "closed": s.get("closed"), "avg": _r(s.get("avg")), "win": _r(s.get("win")), "stopped": _r(s.get("stop")),
                              "target_hit": _r(s.get("target")), "mtm_avg": _r(s.get("mtm_avg"))} for s in rec.get("by_stage", [])]
    lv = lanes.view(conn, market)
    out["lane_results"] = []
    for ln in lv.get("lanes", []):
        r = ln.get("record") or {}
        pa, ca = r.get("paper") or {}, r.get("control") or {}
        from .brief import lane_name

        out["lane_results"].append({"lane": lane_name(ln.get("label"), ln.get("id") or ln.get("key"), market), "kind": ln.get("kind"), "status": ln.get("status"), "closed": r.get("closed"),
                                    "paper_avg": _r(pa.get("avg")), "control_avg": _r(ca.get("avg")), "diff": _r(r.get("diff"))})
    g = rec.get("groups") or {}
    out["ranking_track_record"] = {"algo": {k: _r(v) if isinstance(v, float) else v for k, v in (g.get("algo") or {}).items() if k in ("picks", "closed", "avg", "win", "target", "stop", "mtm_avg")},
                                   "control": {k: _r(v) if isinstance(v, float) else v for k, v in (g.get("control") or {}).items() if k in ("picks", "closed", "avg", "win", "target", "stop", "mtm_avg")},
                                   "universe_avg": _r((g.get("universe") or {}).get("avg"))}
    out["limit_scorecard"] = limit_scorecard(conn, market)
    try:
        cal = pool_eval.recommended_top(conn, market, n=1, timing=False)
        out["ranking_track_record"]["run_as_of"] = str((cal.get("run") or {}).get("as_of")) if cal.get("run") else None
    except Exception:  # noqa: BLE001
        conn.rollback()
    return out


def limit_scorecard(conn, market: str) -> dict:
    """The manager's limit orders against buying at the open (FACT, from the stored scorecard) and the Entry timing study's verdict for this market."""
    from ..research import verdicts
    from . import accounting as A
    from . import switching

    row = A.account_row(conn, market, "manager")
    out: dict = {"limits": switching.limit_stats(conn, row["id"] if row else None)}
    try:
        for s in verdicts.board(conn, market)["studies"]:
            if s["study"] == "entry_timing":
                out["entry_timing"] = next((r.get("verdict") for r in s["rows"] if r.get("verdict")), "never run" if s.get("never") else "no verdict")
    except Exception:  # noqa: BLE001 - the scorecard is information; the study may not have run
        conn.rollback()
    out.setdefault("entry_timing", "unknown")
    return out


# ----------------------------------------------------------------------------- what get_stock adds for one stock
HOLD_SESSIONS = 20  # the hold the results-inside-the-hold flag is judged against (a typical plan: max_hold_days 20)


def results_ahead(conn, market: str, symbol: str, as_of: dt.date, hold_sessions: int = HOLD_SESSIONS) -> dict:
    """The next CONFIRMED results date (the catalyst lane's rule: IN a board-meeting notice naming one date, US a calendar date that fits the company's own
    quarterly cadence), how many sessions away, and whether it falls inside a hold of `hold_sessions` sessions. An unconfirmed date is reported as such."""
    from ..research import catalyst, events

    ev = events.load_events(conn, market, as_of + dt.timedelta(days=1), as_of + dt.timedelta(days=hold_sessions * 7 // 5 + 10))  # 20 sessions is about 28 calendar days
    ev = ev[(ev["kind"] == "results") & (ev["symbol"] == symbol)] if len(ev) else ev
    if not len(ev):
        return {"status": "no results date stored", "inside_hold": "unknown", "hold_sessions": hold_sessions}
    cfg = catalyst.load_config()
    src = catalyst.SOURCE[market]
    mine = ev[ev["source"] == src]
    dates = sorted({d.date() if hasattr(d, "date") else d for d in (mine["event_date"] if len(mine) else [])})
    confirmed, first = False, None
    if dates:
        first = dates[0]
        if market == "IN":
            confirmed = len(dates) == 1
        else:
            prev = catalyst._prev_release(conn, [symbol], as_of).get(symbol)
            confirmed = catalyst.cadence_ok(prev, first, cfg)
    if first is None:
        first = min({d.date() if hasattr(d, "date") else d for d in ev["event_date"]})
    k, _exit = catalyst.sessions_ahead(conn, market, as_of, first)
    out = {"date": first.isoformat(), "confirmed": bool(confirmed), "sessions_ahead": k, "hold_sessions": hold_sessions,
           "inside_hold": bool(k is not None and k <= hold_sessions) if confirmed and k is not None else "unknown"}
    if not confirmed:
        out["note"] = "a projected date, not confirmed: do not rely on it"
    return out


def buy_zone(conn, market: str, symbol: str, as_of: dt.date) -> dict | None:
    """The range finder's buy zone for a stock on the latest live range list (floor up to the buy level), and where the last close sits against it."""
    from ..research import range_finder

    r = conn.execute("SELECT result FROM range_runs WHERE kind = 'live' AND market = %s AND as_of <= %s AND as_of >= %s ORDER BY created_at DESC LIMIT 1",
                     (market, as_of, as_of - dt.timedelta(days=7))).fetchone()
    row = next((x for x in ((r[0] if r else {}).get("rows") or []) if x.get("symbol") == symbol), None)
    if not row:
        return {"status": "not a range stock in the latest range-finder run" if r else "no range-finder run stored this week"}
    lv = range_finder.levels(row["floor"], row["ceiling"], range_finder.load_config())
    px = row.get("price")
    return {"floor": _r(lv["floor"], 2), "buy_up_to": _r(lv["buy"], 2), "sell_from": _r(lv["sell"], 2), "ceiling": _r(lv["ceiling"], 2), "range_stop": _r(lv["stop"], 2),
            "price": _r(px, 2), "in_buy_zone": bool(px is not None and lv["floor"] <= px <= lv["buy"]), "window_sessions": row.get("window")}


def stock_extras(conn, market: str, symbol: str, pack: dict) -> dict:
    """The research facts get_stock adds on top of the stock's fact pack: results inside the hold, the buy zone and the setups that apply today.
    Each piece that cannot be built says so; none is invented."""
    as_of = dt.date.fromisoformat(str(pack["as_of"])[:10])
    out: dict = {}
    for key, fn in (("next_results", lambda: results_ahead(conn, market, symbol, as_of)), ("buy_zone", lambda: buy_zone(conn, market, symbol, as_of))):
        try:
            out[key] = fn()
        except Exception:
            conn.rollback()
            log.warning("get_stock %s: %s failed", symbol, key, exc_info=True)
            out[key] = {"status": "could not be read"}
    items = {}
    for g in pack.get("groups", []):
        if g.get("id") == "stage":
            items = g.get("items") or {}
    setups: dict = {}
    if items.get("half_pullback_txt"):
        setups["half_pullback"] = {"state": items["half_pullback_txt"], "level": items.get("half_pullback_level_px"), "jump_pct": items.get("half_pullback_jump_pct"),
                                   "sessions_since": items.get("half_pullback_sessions_n")}
    if items.get("low_break_txt"):
        setups["low_break"] = {"text": _clip(items["low_break_txt"], 200), "date": items.get("low_break_date"), "reclaimed": items.get("low_break_reclaimed_flag")}
    nr = out.get("next_results") or {}
    if nr.get("confirmed") and nr.get("sessions_ahead") in (1, 2):
        setups["eve_rally"] = {"applies": True, "sessions_ahead": nr["sessions_ahead"], "note": "results are due in the next 1-2 sessions: the eve-of-results rally study covers buying the session before"}
    out["setups"] = setups or {"status": "none apply today"}
    return out
