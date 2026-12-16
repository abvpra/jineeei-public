"""Champion / challenger for the meta-labeling model.

The old ranking (ensemble percentile) is the champion until the owner approves the meta model (`[meta] approved = true`) AND its verdict was
"passed" in each of the last `[champion] consecutive_weeks` weekly runs. Then it reorders the pool's candidates inside the Recommended list:
only stocks that are already in the list and in the pool are moved, and only among the slots pool candidates already occupy, so it never adds
a stock and never moves a non-pool stock. The sector cap and the buy-day filters run after, on the reordered list, as before.

The old order is kept as a shadow: every night both orders are stored (observe_orders) with the meta scores they came from, and once the
10 sessions have passed the outcomes of both orders' first stocks are stored too. The live head-to-head reads those rows only (nights the new
order was really in force, after the approval date, fresh picks only). If the new order trails the old one by the margin over the minimum
number of live entry days, a revert is PROPOSED on the verdict board and told on Telegram: nothing flips automatically.

A recalibration map the owner approves (`[calibration] approved`) changes only the chance shown beside a stock. It can order the pool
candidates only under its own switch (`order_approved`) and never while the meta champion is in charge."""

from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np

from . import observe, observe_meta, observe_stats, returns

log = logging.getLogger(__name__)
METRICS = ("win", "ret_d10", "worst_drop", "ret10")  # higher is better for all four (a shallower worst drop is a higher number); ret10 = after costs
KINDS = ("returns", "meta")  # the orders that may take over, best first: the 2-week return model's, then the meta model's (hit-rate label)
SWITCH = {"returns": "returns", "meta": "meta"}  # the console approval key of each kind


def _j(o) -> str:
    return json.dumps(o, default=str)


# ----------------------------------------------------------------------------- the gate
def primary_kind(cfg: dict) -> str:
    """The kind the page and the verdict board lead with: the return model's when the meta model's objective is the 2-week return, else the old one."""
    return "returns" if (cfg.get("meta") or {}).get("objective") == "returns" else "meta"


def kind_cfg(cfg: dict, kind: str) -> dict:
    """{approved, approved_on} of a kind: [meta] of config/observe.toml, or the `returns` switch (config/returns.toml [approval], the console row first)."""
    if kind == "returns":
        r = cfg.get("returns") or {}
        return {"approved": bool(r.get("approved")), "approved_on": r.get("approved_on") or None}
    m = cfg["meta"]
    return {"approved": bool(m["approved"]), "approved_on": m.get("approved_on") or None}


JUDGED = ("passed", "failed")
STATUS_LABEL = {"passed": "passed", "failed": "failed", "not_judged": "not judged"}


def verdict_status(raw) -> str:
    """The weekly verdict in three words. Only a model that was really judged on held-out days can have passed or failed; a run that had too few rows, no
    fold that fitted, too few held-out days, or no stored verdict at all is "not_judged" (never "failed": nothing was tested)."""
    return raw if raw in JUDGED else "not_judged"


def weekly_verdicts(conn, market: str, limit: int = 12, kind: str = "meta") -> list[dict]:
    """The verdict of each ISO week (the newest stored one of that week), newest week first. meta = the observation analysis' meta model;
    returns = the pool's 2-week return model (a run whose history was re-judged that night, not one that reused the stored history)."""
    if kind == "returns":
        rows = conn.execute("SELECT created_at, walk->'returns'->>'status' FROM pool_runs WHERE market = %s AND COALESCE(params->>'history_reused', 'false') <> 'true' "
                            "ORDER BY created_at DESC LIMIT 400", (market,)).fetchall()  # fmt: skip
    else:
        rows = conn.execute("SELECT ran_at, result->'meta'->>'status' FROM observe_analysis WHERE market = %s ORDER BY ran_at DESC, id DESC LIMIT 200", (market,)).fetchall()
    seen: dict[tuple[int, int], dict] = {}
    for ran_at, status in rows:
        iso = ran_at.isocalendar()
        key = (iso[0], iso[1])
        if key not in seen:
            seen[key] = {"week": f"{iso[0]}-W{iso[1]:02d}", "week_start": ran_at.date() - dt.timedelta(days=ran_at.weekday()), "status": verdict_status(status), "raw": status or "unknown", "ran_at": ran_at.isoformat(timespec="minutes")}
    return sorted(seen.values(), key=lambda w: w["week_start"], reverse=True)[:limit]


def gate(conn, market: str, cfg: dict | None = None, today: dt.date | None = None, kind: str = "meta") -> dict:
    """Is this kind's model in charge of the order? Open only when approved AND the last `consecutive_weeks` weekly verdicts (consecutive ISO weeks,
    the newest no older than the current or previous week) are all "passed"."""
    cfg = cfg or observe.effective_config(conn)
    today = today or dt.date.today()
    need = int(cfg["champion"]["consecutive_weeks"])
    kc = kind_cfg(cfg, kind)
    approved = kc["approved"]
    name = "the 2-week return model" if kind == "returns" else "the meta model"
    weeks = weekly_verdicts(conn, market, kind=kind)
    last = weeks[:need]
    out = {"kind": kind, "approved": approved, "needed": need, "open": False, "weeks": [{k: v for k, v in w.items() if k != "week_start"} for w in last], "approved_on": kc["approved_on"]}
    if not approved:
        out["why"] = f"Not approved: {name} is off (approve it with `jineeei observe --approve {SWITCH[kind]}`), so the old ranking is in charge."
    elif len(last) < need:
        out["why"] = f"Approved, but only {len(last)} weekly run(s) exist; {need} consecutive weekly passes are needed."
    elif any((last[i]["week_start"] - last[i + 1]["week_start"]).days != 7 for i in range(need - 1)):
        out["why"] = f"Approved, but the last {need} weekly runs are not consecutive weeks."
    elif (today - last[0]["week_start"]).days >= 14:
        out["why"] = "Approved, but the newest weekly run is too old (the tracker has not run lately)."
    elif any(w["status"] != "passed" for w in last):
        out["why"] = f"Approved, but not every one of the last {need} weekly verdicts passed ({', '.join(STATUS_LABEL[w['status']] for w in last)})."
    else:
        out["open"] = True
        out["why"] = f"Approved, and the verdict passed in each of the last {need} weekly runs: {name} orders the pool candidates."
    return out


def gates(conn, market: str, cfg: dict | None = None, today: dt.date | None = None) -> dict:
    cfg = cfg or observe.effective_config(conn)
    return {k: gate(conn, market, cfg, today, kind=k) for k in KINDS}


def active_kind(conn, market: str, cfg: dict | None = None, today: dt.date | None = None) -> str | None:
    """The first kind whose gate is open (returns before meta), or None: the old ranking is in charge."""
    cfg = cfg or observe.effective_config(conn)
    return next((k for k in KINDS if gate(conn, market, cfg, today, kind=k)["open"]), None)


# ----------------------------------------------------------------------------- the reorder (pure)
def reorder_slots(rows: list[dict], scores: dict[str, float]) -> list[dict]:
    """The rows that have a score are re-sorted (best first, ties keep their old order) INTO THE SLOTS those rows already occupy. Rows without a
    score stay where they are, so the set of stocks and every other stock's place are unchanged."""
    idx = [i for i, r in enumerate(rows) if scores.get(r["symbol"]) is not None]
    order = sorted(idx, key=lambda i: (-scores[rows[i]["symbol"]], i))
    out = list(rows)
    for slot, i in zip(idx, order, strict=True):
        out[slot] = rows[i]
    return out


def stored_night(conn, market: str, as_of: dt.date, created_before: dt.datetime | None = None) -> dict | None:
    r = conn.execute("SELECT meta_scores, p_means, has_model, live, created_at, ret_scores, ret_has_model, ret_live FROM observe_orders WHERE market = %s AND as_of = %s", (market, as_of)).fetchone()
    if r is None or (created_before is not None and r[4] >= created_before):
        return None  # a list frozen before the scores were made does not use them
    return {"meta_scores": r[0] or {}, "p_means": r[1] or {}, "has_model": r[2], "live": r[3], "ret_scores": r[5] or {}, "ret_has_model": bool(r[6]), "ret_live": bool(r[7])}


def reorder(conn, market: str, rows: list[dict], as_of: dt.date, created_before: dt.datetime | None = None, force: bool | str | None = None, cfg: dict | None = None) -> tuple[list[dict], str]:
    """The Recommended rows (before the sector cap) in the order in force: the old ranking, or the 2-week return model's (champion), or the meta
    model's (champion), or the recalibrated chance's (own switch); the first open gate wins in that order. `force` True = the challenger's order
    whatever the gate says (the return model's, else the meta model's), "returns" / "meta" = that kind's order whatever the gate says (the shadow),
    False = the old ranking. Returns (rows, order name). Never raises: a problem here leaves the old order."""
    try:
        if force is False or not rows:
            return rows, "ensemble"
        cfg = cfg or observe.effective_config(conn)
        night = stored_night(conn, market, as_of, created_before)
        if night is None:
            return rows, "ensemble"
        if isinstance(force, str):
            kinds = [force]
        elif force is True:
            kinds = list(KINDS)
        else:
            k = active_kind(conn, market, cfg)
            kinds = [k] if k else []
        scores, name = None, "ensemble"
        for k in kinds:
            if k == "returns" and night["ret_has_model"] and night["ret_scores"]:
                scores, name = night["ret_scores"], "returns"
                break
            if k == "meta" and night["has_model"] and night["meta_scores"]:
                scores, name = night["meta_scores"], "meta"
                break
        if scores is None:
            if force is None and cfg["calibration"].get("approved") and cfg["calibration"].get("order_approved") and night["p_means"]:
                fn = chance_fn(conn, market, cfg)
                if fn is None:
                    return rows, "ensemble"
                scores, name = {s: float(fn(p)) for s, p in night["p_means"].items() if p is not None}, "calibrated"
            else:
                return rows, "ensemble"
        new = reorder_slots(rows, scores)
        for k, r in enumerate(new, 1):
            r["rank"] = k
            if r["symbol"] in scores:
                r["order_score"] = scores[r["symbol"]]
        return new, name
    except Exception:
        log.exception("champion reorder failed for %s; the old order stays", market)
        return rows, "ensemble"


# ----------------------------------------------------------------------------- the displayed chance and its approved recalibration
def calibration_map(conn, market: str) -> tuple[np.ndarray, np.ndarray] | None:
    r = conn.execute("SELECT result->'calibration'->'proposal'->'map' FROM observe_analysis WHERE market = %s ORDER BY ran_at DESC, id DESC LIMIT 1", (market,)).fetchone()
    pts = r[0] if r else None
    if not pts:
        return None
    a = np.array(pts, dtype=float)
    return a[:, 0], a[:, 1]


def chance_fn(conn, market: str, cfg: dict | None = None):
    """The approved recalibration as a function p -> calibrated p (interpolated between the stored grid points, flat outside it), or None when it is
    not approved or the latest analysis has no proposal."""
    cfg = cfg or observe.effective_config(conn)
    if not cfg["calibration"].get("approved"):
        return None
    m = calibration_map(conn, market)
    if m is None:
        return None
    xs, ys = m
    return lambda p: float(np.interp(float(p), xs, ys))


def mean_p(p: dict | None, voters: list[str] | None = None) -> float | None:
    vals = [v for k, v in (p or {}).items() if v is not None and (not voters or k in voters)]
    return float(np.mean(vals)) if vals else None


def attach_chance(conn, market: str, rows: list[dict], voters: list[str] | None = None, cfg: dict | None = None) -> None:
    """Sets `chance` = {raw, shown, calibrated} on rows that carry the models' `p`. `shown` differs from `raw` only when the owner approved the map."""
    try:
        fn = chance_fn(conn, market, cfg)
        for r in rows:
            raw = mean_p(r.get("p"), voters)
            if raw is not None:
                r["chance"] = {"raw": raw, "shown": fn(raw) if fn else raw, "calibrated": fn is not None}
    except Exception:
        log.exception("attach_chance failed for %s", market)


# ----------------------------------------------------------------------------- the nightly shadow
def _latest_run(conn, market: str) -> dict | None:
    r = conn.execute("SELECT id, as_of, picks, top, walk FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
    return None if r is None else {"id": r[0], "as_of": r[1], "picks": r[2], "top": r[3], "walk": r[4]}


def return_scores(run: dict, pool_syms: list[str]) -> dict[str, float]:
    """The 2-week return model's score of each pool candidate, as stored on the latest pool run's picks (research/pool_eval.attach_expected)."""
    want = set(pool_syms)
    return {p["symbol"]: float(p["exp"]["score"]) for p in (run.get("picks") or []) if p.get("symbol") in want and (p.get("exp") or {}).get("score") is not None}


def nightly(conn, market: str, cfg: dict | None = None) -> dict:
    """Tonight's scores of the pool candidates of the latest pool run (the 2-week return model's, read from the run, and the meta model's, fitted on
    completed pool candidates), and the old order beside each challenger's. Safe to repeat (the night's row is replaced)."""
    from . import pool_eval

    cfg = cfg or observe.effective_config(conn)
    run = _latest_run(conn, market)
    if run is None:
        return {"stored": False, "why": "no pool run yet"}
    day, n_top = run["as_of"], int(cfg["cohort"]["top_n"])
    full = observe.top_list(run, 10_000)
    pool_syms = sorted(observe._active_entries(conn, market, day, full))
    scorer = None
    df = observe_stats.load_frame(conn, market)
    if len(df):
        scorer = observe_meta.fit_scorer(df, cfg)
    scores: dict[str, float] = {}
    p_means: dict[str, float | None] = {}
    if pool_syms:
        ranks = {s: i + 1 for i, s in enumerate(observe.top_list(run, n_top))}
        built = observe.build_rows(conn, market, day, pool_syms, run=run, ranks=ranks)
        p_means = {s: r["p_mean"] for s, r in built.items()}
        if scorer is not None:
            scores = observe_meta.score_features(scorer, {s: r["features"] for s, r in built.items()})
    ret = return_scores(run, pool_syms)
    gs = gates(conn, market, cfg)
    ret_live = gs["returns"]["open"]
    live = gs["meta"]["open"] and not ret_live  # the return model's order takes precedence while its gate is open
    conn.execute(
        "INSERT INTO observe_orders (market, as_of, has_model, live, meta_scores, p_means, ret_has_model, ret_live, ret_scores) VALUES (%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s::jsonb) "
        "ON CONFLICT (market, as_of) DO UPDATE SET has_model = EXCLUDED.has_model, live = EXCLUDED.live, meta_scores = EXCLUDED.meta_scores, "
        "p_means = EXCLUDED.p_means, ret_has_model = EXCLUDED.ret_has_model, ret_live = EXCLUDED.ret_live, ret_scores = EXCLUDED.ret_scores, "
        "created_at = now(), status = 'open', outcomes = NULL", (market, day, bool(scores), live, _j(scores), _j(p_means), bool(ret), ret_live, _j(ret)))  # fmt: skip
    conn.commit()
    old = pool_eval.recommended_top(conn, market, n_top, timing=False, champion=False)["rows"]
    new = pool_eval.recommended_top(conn, market, n_top, timing=False, champion="meta")["rows"] if scores else old
    rnew = pool_eval.recommended_top(conn, market, n_top, timing=False, champion="returns")["rows"] if ret else old

    def order(rows):
        return _j([{"symbol": r["symbol"], "rank": r["rank"]} for r in rows])

    conn.execute("UPDATE observe_orders SET old_order = %s::jsonb, new_order = %s::jsonb, ret_order = %s::jsonb WHERE market = %s AND as_of = %s", (order(old), order(new), order(rnew), market, day))
    conn.commit()
    names = [r["symbol"] for r in old]
    return {"stored": True, "as_of": str(day), "candidates": len(pool_syms), "scored": len(scores), "ret_scored": len(ret), "live": live, "ret_live": ret_live,
            "differs": names != [r["symbol"] for r in new], "ret_differs": names != [r["symbol"] for r in rnew]}  # fmt: skip


def update_outcomes(conn, market: str, cfg: dict | None = None, today: dt.date | None = None) -> dict:
    """Stores, for each night whose 10 sessions have passed, the path outcome of the first `top_k` stocks of both orders."""
    from . import paper

    paper.float_numeric(conn)
    cfg = cfg or observe.effective_config(conn)
    today = today or dt.date.today()
    k, n_all = int(cfg["champion"]["top_k"]), int(cfg["path"]["sessions"])
    rows = conn.execute("SELECT id, as_of, old_order, new_order, ret_order FROM observe_orders WHERE market = %s AND status = 'open' AND (has_model OR ret_has_model) ORDER BY as_of", (market,)).fetchall()
    if not rows:
        return {"open": 0, "complete": 0}
    picks = {r[0]: sorted({e["symbol"] for o in r[2:5] for e in (o or [])[:k]}) for r in rows}
    rcfg = returns.load_config()
    cost = returns.cost_of(rcfg, market)
    syms = sorted({s for v in picks.values() for s in v})
    by, last = observe.bars_by_symbol(conn, market, syms, min(r[1] for r in rows) + dt.timedelta(days=1), today + dt.timedelta(days=1))
    done = 0
    for rid, day, *_ in rows:
        out, ready = {}, True
        for s in picks[rid]:
            st = observe.path_after(by.get(s), day, cfg)
            if st and st["sessions"] >= n_all:
                r10 = None if st["ret_d10"] is None else float(np.clip(st["ret_d10"], *returns.CLIP)) - cost  # the label: after the round-trip cost
                out[s] = {"win": st["win"], "best_gain": st["best_gain"], "worst_drop": st["worst_drop"], "ret_d10": st["ret_d10"], "ret10": r10}
            elif last and (last - day).days > 30:
                out[s] = None  # never traded again, or stopped: no outcome, never a guess
            else:
                ready = False
                break
        if ready:
            conn.execute("UPDATE observe_orders SET status = 'complete', outcomes = %s::jsonb WHERE id = %s", (_j(out), rid))
            done += 1
    conn.commit()
    return {"open": len(rows), "complete": done}


# ----------------------------------------------------------------------------- the live head-to-head
def _mean(vals: list[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def revert_metric(cfg: dict, kind: str) -> str:
    """What the revert rule reads: the mean basket return after costs (`ret10`) for the return model's order, or when the meta model's objective is
    the 2-week return; `win` (+10% before -5%) otherwise, or when `[champion] revert_metric = "win"`."""
    if kind == "returns" or primary_kind(cfg) == "returns":
        return cfg["champion"].get("revert_metric", "ret10") if cfg["champion"].get("revert_metric", "ret10") in ("ret10", "win") else "ret10"
    return "win"


def head_to_head(conn, market: str, cfg: dict | None = None, kind: str | None = None) -> dict:
    """New order vs old order vs random liquid stocks, on LIVE nights only (the new order was in force), from the approval date on, counting each
    stock once while its window is open (fresh picks only), with the paired bootstrap of new against old. Also the revert rule (a revert is only
    PROPOSED: `jineeei observe --revoke meta` or `--revoke returns`). `kind` = which challenger ("returns" or "meta", default the primary one); the
    basket's return is ret10, after costs, and the rule reads it unless `[champion] revert_metric = "win"`."""
    cfg = cfg or observe.effective_config(conn)
    kind = kind or primary_kind(cfg)
    ch = cfg["champion"]
    k, gap = int(ch["top_k"]), int(cfg["cohort"]["fresh_gap_sessions"])
    since = kind_cfg(cfg, kind)["approved_on"]
    flag, new_col = ("ret_live AND ret_has_model", "ret_order") if kind == "returns" else ("live AND has_model", "new_order")
    q = f"SELECT as_of, old_order, {new_col}, outcomes FROM observe_orders WHERE market = %s AND {flag} AND status = 'complete'"
    args: list = [market]
    if since:
        q += " AND as_of >= %s"
        args.append(dt.date.fromisoformat(str(since)))
    rows = conn.execute(q + " ORDER BY as_of", args).fetchall()
    out = {"kind": kind, "metric": revert_metric(cfg, kind), "top_k": k, "since": since, "live_nights": len(rows), "days": 0, "status": "too_few",
           "why": f"0 live entry days; {ch['min_days']} needed before the revert rule can speak"}  # fmt: skip
    counted: dict[str, dict] = {"old": {}, "new": {}}
    nights = []
    for as_of, old, new, outcomes in rows:
        rec = {}
        for name, order in (("old", old), ("new", new)):
            fresh = []
            for e in (order or [])[:k]:
                s = e["symbol"]
                last = counted[name].get(s)
                if last is None or int(np.busday_count(last, as_of)) >= gap:
                    fresh.append(s)
                    counted[name][s] = as_of
            vals = [outcomes.get(s) for s in fresh if (outcomes or {}).get(s)]
            rec[name] = {m: _mean([v.get(m) for v in vals]) for m in METRICS} if vals else None
        if rec["old"] and rec["new"]:
            nights.append({"day": as_of} | rec)
    out["days"] = len(nights)
    if not nights:
        return out
    for name in ("old", "new"):
        out[name] = {m: _mean([n[name][m] for n in nights]) for m in METRICS}
        out[name]["ret10_median"] = _median([n[name]["ret10"] for n in nights])
    base = conn.execute(
        "SELECT entry_day, avg(win::float), avg(ret_d10), avg(worst_drop), avg(ret10) FROM observation_cohorts WHERE market = %s AND kind = 'baseline' AND status = 'complete' "
        "AND entry_day = ANY(%s) GROUP BY entry_day", (market, [n["day"] for n in nights])).fetchall()  # fmt: skip
    fl = lambda v: float(v) if v is not None else None
    out["baseline"] = {"days": len(base), "win": _mean([fl(r[1]) for r in base]), "ret_d10": _mean([fl(r[2]) for r in base]), "worst_drop": _mean([fl(r[3]) for r in base]),
                       "ret10": _mean([fl(r[4]) for r in base]), "ret10_median": _median([fl(r[4]) for r in base])} if base else None  # fmt: skip
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(nights), size=(int(ch["reps"]), len(nights)))
    out["diff"], out["new_better_share"], out["old_better_share"] = {}, {}, {}
    for m in METRICS:
        d = np.array([(n["new"][m] if n["new"][m] is not None else 0.0) - (n["old"][m] if n["old"][m] is not None else 0.0) for n in nights])
        means = d[idx].mean(axis=1)
        out["diff"][m] = float(d.mean())
        out["new_better_share"][m] = float((means > 0).mean())
        out["old_better_share"][m] = float((means < 0).mean())
    out |= revert_status(out, cfg)
    return out


def _median(vals: list[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return float(np.median(v)) if v else None


def revert_status(h: dict, cfg: dict) -> dict:
    """The revert rule: 'revert_proposed' when, over at least `min_days` live entry days, the new order trails the old by the margin (win rate, or
    the mean basket return after costs: `revert_margin` / `revert_margin_ret`) with `confidence` of the bootstrap draws on the old order's side.
    Never applied: it is a row on the verdict board and a Telegram message."""
    ch = cfg["champion"]
    n, conf = h["days"], float(ch["confidence"])
    kind = h.get("kind") or primary_kind(cfg)
    metric = h.get("metric") or revert_metric(cfg, kind)
    if metric == "ret10" and h["diff"].get("ret10") is not None and (h.get("old") or {}).get("ret10") is None:
        metric = "win"  # nights stored before the return label existed carry no ret10: the old measure reads them
    margin = float(ch.get("revert_margin_ret", 0.005)) if metric == "ret10" else float(ch["revert_margin"])
    what = "mean basket return after costs" if metric == "ret10" else "win rate"
    if n < int(ch["min_days"]):
        return {"status": "too_few", "why": f"{n} live entry days; {ch['min_days']} needed before the revert rule can speak"}
    d, old_side, new_side = h["diff"][metric], h["old_better_share"][metric], h["new_better_share"][metric]
    back = f"To go back, run `jineeei observe --revoke {kind}` (or set approved = false in its config)."
    if d <= -margin and old_side >= conf:
        return {"status": "revert_proposed", "metric": metric, "why": f"The new order trails the old one by {-d:.1%} {what} over {n} live entry days ({old_side:.0%} of bootstrap draws). {back} Not applied."}
    if d >= margin and new_side >= conf:
        return {"status": "ahead", "metric": metric, "why": f"The new order leads the old one by {d:.1%} {what} over {n} live entry days ({new_side:.0%} of bootstrap draws)."}
    return {"status": "level", "metric": metric, "why": f"No clear difference over {n} live entry days ({d:+.1%} {what} for the new order)."}


def report(conn, market: str, cfg: dict | None = None, today: dt.date | None = None) -> dict:
    cfg = cfg or observe.effective_config(conn)
    n = conn.execute("SELECT count(*), count(*) FILTER (WHERE live OR ret_live), count(*) FILTER (WHERE status = 'complete') FROM observe_orders WHERE market = %s", (market,)).fetchone()
    prim = primary_kind(cfg)
    by_kind = {k: head_to_head(conn, market, cfg, kind=k) for k in KINDS}
    return {"primary": prim, "gate": gate(conn, market, cfg, today, kind=prim), "head2head": by_kind[prim], "gates": gates(conn, market, cfg, today), "head2head_by_kind": by_kind,
            "nights": {"stored": n[0], "live": n[1], "complete": n[2]},
            "calibration_shown": {"approved": bool(cfg["calibration"].get("approved")), "order_approved": bool(cfg["calibration"].get("order_approved"))}}  # fmt: skip


def alert_if_needed(conn, market: str, cfg: dict | None = None, h: dict | None = None) -> bool:
    """Telegram, at most once a week, while a revert is proposed. Returns True if a message was sent."""
    from .. import notify

    cfg = cfg or observe.effective_config(conn)
    if not cfg["champion"].get("alert", True):
        return False
    h = h or head_to_head(conn, market, cfg)
    if h.get("status") != "revert_proposed":
        return False
    if conn.execute("SELECT 1 FROM observe_alerts WHERE market = %s AND kind = 'revert' AND sent_at > now() - interval '7 days'", (market,)).fetchone():
        return False
    who = "2-week return model's" if h.get("kind") == "returns" else "meta-model"
    text = f"⚠️ Jineeei {market}: the {who} order is trailing the old Recommended order. {h['why']} (Research > Verdicts, Observation tracker.)"
    sent = bool(notify.send(text))
    if sent:  # a message that did not go out is tried again tomorrow
        conn.execute("INSERT INTO observe_alerts (market, kind, text) VALUES (%s, 'revert', %s)", (market, text))
        conn.commit()
    return sent
