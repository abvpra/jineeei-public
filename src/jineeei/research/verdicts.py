"""Focus plan section 7: the verdict board.

`jineeei verdicts --market IN|US` runs the history studies that decide the lanes, in order: entry timing, the Exit study
(with P_hold), the mover model (10 sessions), the results study (with the US earnings-date check), new listings, then reads the
integrated gate from the latest pool run. Each study runs in its own process (the pattern the nightly steps use), so a kill for
lack of memory loses one study, not the board. Every study leaves rows in `verdict_rows`: one per study and lane, with the
verdict (above / inside / below / too few), the key numbers, and what it changed or would change. Nothing is ever applied: a
proposal stays a proposal until the owner approves it where it lives (lanes.toml, entry.toml, exits.toml, mover_model.toml).

The studies are the existing ones, called as they are; this module only turns their results into rows. It is a weekly or
manual command; the Research > Verdicts page reads the newest good row per lane and warns when it is older than `stale_days`.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import statistics
import subprocess
import sys
import time
import tomllib
from collections import OrderedDict

from .. import notify
from ..config import CONFIG_DIR
from ..db import connect

log = logging.getLogger(__name__)

STUDIES = OrderedDict([
    ("entry_timing", {"label": "Entry timing", "link": "recommended:"}),
    ("exit_study", {"label": "Exit study (with P_hold)", "link": "research:exits"}),
    ("mover_model", {"label": "Mover model, 10 sessions", "link": "recommended:"}),
    ("results_study", {"label": "Results study", "link": "research:results"}),
    ("eve_rally", {"label": "Rally the day before results", "link": "research:results"}),
    ("new_listings", {"label": "New listings", "link": "recommended:"}),
    ("integrated_gate", {"label": "Integrated model gate", "link": "recommended:"}),
    ("observe", {"label": "Observation tracker", "link": "research:observe"}),
    ("world_leadlag", {"label": "World lead-lag (one market predicting another)", "link": "markets:WORLD"}),
    ("news_catalyst", {"label": "News catalysts (gap, tradable variants, day-1 intraday, minute bars)", "link": "research:newscat"}),
])  # fmt: skip
VERDICTS = ("above", "inside", "below", "too_few", "confirmed", "not_confirmed")


def load_config() -> dict:
    with open(CONFIG_DIR / "verdicts.toml", "rb") as f:
        return tomllib.load(f)


def norm(v) -> str:
    """The study's own wording to the board's four: above / inside / below / too_few."""
    s = str(v or "").lower()
    if "above" in s:
        return "above"
    if "below" in s or s == "risk":
        return "below"
    if "inside" in s or "no clear" in s or "no better" in s:
        return "inside"
    return "too_few"


def row(study: str, lane: str, label: str, *, verdict=None, headline="", numbers=None, changed="", status="ok") -> dict:
    if verdict is not None and verdict not in VERDICTS:
        verdict = norm(verdict)
    return {"study": study, "lane": lane, "label": label, "status": status, "verdict": verdict, "headline": headline,
            "numbers": numbers or {}, "changed": changed, "link": STUDIES[study]["link"]}  # fmt: skip


def study_row(study: str, status: str, why: str) -> dict:
    """A study-level row (lane '*'): the study could not judge anything, or failed."""
    return row(study, "*", STUDIES[study]["label"], status=status, headline=why, changed="nothing changed")


def _cell(c: dict | None, keys: tuple[str, ...]) -> dict:
    return {k: (c or {}).get(k) for k in keys}


def returns_numbers(res: dict) -> dict:
    """The numbers of a research/returns.judge result for a verdict row: the top basket's mean and median return after costs, against random stocks,
    the most volatile stocks and the current ranking; rank correlation, decile slope and the 10-90 range's coverage."""
    m, ic, dec, cov = res.get("model") or {}, res.get("ic") or {}, res.get("deciles") or {}, res.get("coverage") or {}
    out = {"status": res.get("status"), "target": res.get("target"), "weeks": m.get("weeks"), "basket_mean": m.get("mean"), "basket_median": m.get("median"),
           "worst10_mean": m.get("worst10_mean"), "ic_mean": ic.get("mean"), "ic_share_pos": ic.get("share_pos"), "decile_slope": dec.get("slope"), "coverage": cov.get("coverage")}  # fmt: skip
    for name in ("random", "volatility", "current"):
        b = res.get(name) or {}
        out[f"{name}_mean"], out[f"{name}_median"] = b.get("mean"), b.get("median")
    return out


def returns_row(study: str, lane: str, label: str, res: dict | None, *, what: str = "it may reorder Recommended only after 3 consecutive weekly passes and your approval (`jineeei observe --approve returns`); not applied") -> dict:
    """One verdict row for a 2-week return model: above = it passed (beat random stocks and the most volatile stocks on the basket mean AND median
    after costs, on held-out weeks), inside = it did not, too_few = no verdict yet."""
    if not res or not res.get("ok"):
        return row(study, lane, label, verdict="too_few", headline=(res or {}).get("reason") or "no return model has been judged yet", changed="nothing changed: the current ranking stays")
    st = res.get("status")
    verdict = {"passed": "above", "failed": "inside"}.get(st, "too_few")
    return row(study, lane, label, verdict=verdict, headline=f"Held-out weeks {(res.get('model') or {}).get('weeks')}: {res.get('why')}", numbers=returns_numbers(res),
               changed=f"the return model passed: {what}" if st == "passed" else "nothing changed: the current ranking stays")  # fmt: skip


# ----------------------------------------------------------------------------- study results to rows
def rows_entry_timing(market: str, r: dict) -> list[dict]:
    if not r.get("ok"):
        return [study_row("entry_timing", "skipped", r.get("reason") or "no result")]
    pr = r["proposal"]
    s_all = next((s for s in r["sets"] if s["set"] == "ALL"), None)
    e0 = (s_all or {}).get("variants", {}).get("E0", {}).get("check", {})
    chk = pr.get("check") or e0
    cand = pr.get("candidate") or "E0"
    changed = (f"would set config/entry.toml to {pr['variant']} (not applied; it needs your approval)"
               if pr.get("ok") and pr.get("variant") not in (None, "E0") else "nothing: today's entry (E0) stays")  # fmt: skip
    nums = {"variant": cand, "trades": chk.get("trades"), "check_avg_trade": chk.get("avg_trade"), "band": chk.get("band"),
            "e0_check_avg_trade": e0.get("avg_trade"), "e0_trades": e0.get("trades"), "window": r.get("check_window")}  # fmt: skip
    return [row("entry_timing", "entry", "Entry: best variant vs the next open (E0)", verdict=norm(chk.get("verdict")),
                headline=pr.get("reason") or "", numbers=nums, changed=changed)]  # fmt: skip


def rows_exit_study(market: str, r: dict, min_trades: int) -> list[dict]:
    if not r.get("ok"):
        return [study_row("exit_study", "skipped", r.get("reason") or "no result")]
    s = r["sets"].get("pooled") or {}
    out: list[dict] = []
    pol = (s.get("policies") or {}).get("v0")
    if pol:
        c, p0 = pol["check"], s["policies"]["p0"]["check"]
        pr = r.get("proposal") or {}
        changed = ("nothing: the exit rules stay as they are" if not pr.get("policy") or pr.get("policy") == "v0"
                   else f"would propose a changed exits.toml [{market}] ({pr.get('label')}); never applied, you copy it over yourself")  # fmt: skip
        out.append(row("exit_study", "exits:v0", "Exit rules v0 (all real picks together)", verdict=pol["verdict"],
                       headline=pr.get("reason") or "", changed=changed,
                       numbers={"n": c.get("n"), "avg": c.get("avg"), "monthly": c.get("monthly"), "hit": c.get("hit"),
                                "p0_avg": p0.get("avg"), "p0_monthly": p0.get("monthly"), "band": (s.get("bands") or {}).get("check")}))  # fmt: skip
    hold = s.get("hold") or {}
    cands = [(k, h) for k, h in hold.items() if h["check"]["hold"].get("n", 0) >= min_trades]
    if hold:
        if not cands:
            out.append(row("exit_study", "exits:p_hold", "P_hold: no stop, sell on a small gain", verdict="too_few", numbers={"min_trades": min_trades},
                           headline=f"No P_hold variant has {min_trades} check-period trades yet.", changed="nothing"))  # fmt: skip
        else:
            k, h = max(cands, key=lambda kh: kh[1]["check"]["hold"]["monthly"])
            c, p0, v0 = h["check"]["hold"], h["check"]["p0"], h["check"]["v0"]
            m0, m1 = p0.get("monthly"), v0.get("monthly")
            verdict = ("above" if c["monthly"] > max(m0, m1) else "below" if c["monthly"] < min(m0, m1) else "inside") if m0 is not None and m1 is not None else "too_few"
            out.append(row("exit_study", "exits:p_hold", "P_hold: no stop, sell on a small gain", verdict=verdict,
                           headline=(f"{h['label']}: {c['monthly']:+.2%} a month of capital tied up against P0 {m0:+.2%} and v0 {m1:+.2%} on the same entries; "
                                     f"{c['still_under']:.0%} still under water at the maximum hold, worst time under water {c['under_worst']} sessions.") if m0 is not None and m1 is not None else h["label"],
                           changed="nothing: the thesis exit mode is your choice per holding. This shows how that style would have done (compared with P0 and v0, not with a luck band)",
                           numbers={"variant": k, "n": c["n"], "avg": c["avg"], "hit": c["hit"], "monthly": c["monthly"], "worst5": c["worst5"],
                                    "under_avg": c["under_avg"], "under_worst": c["under_worst"], "still_under": c["still_under"],
                                    "p0_monthly": m0, "v0_monthly": m1}))  # fmt: skip
    return out or [study_row("exit_study", "skipped", "no policies to judge")]


def rows_mover_model(market: str, res: dict, run: dict | None, approved: bool) -> list[dict]:
    if not res.get("ok") or not run:
        return [study_row("mover_model", "skipped", res.get("reason") or "no run")]
    walk, gate = run.get("walk") or {}, run.get("gate") or {}
    best = walk.get("best") if walk.get("ok") else None
    h = ((walk.get("models") or {}).get(best) or {}).get("hold") or {}
    recipe = (run.get("params") or {}).get("recipe") or res.get("recipe")
    if not best or not h:
        return [row("mover_model", f"model:{recipe}", f"Mover model {recipe}", verdict="too_few", headline=walk.get("reason") or run.get("note") or "no model could be judged",
                    changed="nothing: stays experimental")]  # fmt: skip
    passed = bool(gate.get("passed"))
    ret = [returns_row("mover_model", f"returns:{recipe}", f"Mover model {recipe}: 2-week return", walk.get("returns"), what="it is reported beside the hit-rate model; nothing reorders from it yet (not applied)")] if "returns" in walk else []
    changed = ("already approved" if approved else "the held-out gate passed: you can approve it in config/mover_model.toml (not applied)") if passed else "nothing: stays experimental"
    return [row("mover_model", f"model:{recipe}", f"Mover model {recipe}", verdict=norm(h.get("verdict")), changed=changed,
                headline=f"Best model {best}: held out {h.get('weeks')} weeks, {h.get('verdict')}; the gate {'passed' if passed else 'did not pass'}.",
                numbers={"model": best, "weeks": h.get("weeks"), "hit_rate": h.get("hit_rate"), "lift": h.get("lift"), "net_mean": h.get("net_mean"),
                         "gate_passed": passed, "failed_checks": [c["name"] for c in gate.get("checks", []) if not c.get("ok")]}), *ret]  # fmt: skip


def rows_results_study(market: str, r: dict, check: dict | None) -> list[dict]:
    out: list[dict] = []
    if not r.get("ok"):
        out.append(study_row("results_study", "skipped", r.get("reason") or "no result"))
    else:
        keys = ("n", "avg", "win", "band")

        def add(lane, label, c, what):
            out.append(row("results_study", lane, label, verdict=c.get("verdict"), numbers=_cell(c, keys),
                           headline=f"Check period from {r['split']}: {c.get('n', 0)} filings, average {c['avg']:+.2%}." if c.get("n") else "no filings in the check period",
                           changed=f"nothing changed; {what}"))  # fmt: skip

        for k, v in r["runup"].items():
            add(f"results:{k}", f"Buy {k[5:]} sessions before results", v["check"], "it informs the lane's status, which only you change")
        for h, v in ((r.get("after") or {}).get("drop") or {}).get("drifts", {}).items():
            add(f"results:drop:{h}", f"After a results drop: hold {h[5:]} sessions", v["check"], "it informs the lane's status, which only you change")
        gains = ((r.get("after") or {}).get("gain") or {}).get("drifts", {})
        if gains:
            h = list(gains)[-1]
            add(f"results:gain:{h}", f"After a strong results day: hold {h[5:]} sessions", gains[h]["check"], "it informs the lane's status, which only you change")
    if check is not None:
        out.append(row("results_study", "results:us_date", "US results dates are the earnings release (8-K 2.02), not the 10-Q", verdict=check["verdict"],
                       headline=check["headline"], numbers={k: v for k, v in check.items() if k not in ("verdict", "headline")},
                       changed=("confirmed: the US results-run-up lane may be moved from lead to trusted by you (lanes --set); not applied" if check["verdict"] == "confirmed"
                                else "nothing changed; the US run-up lane stays lead")))  # fmt: skip
    return out


def rows_eve_rally(market: str, r: dict) -> list[dict]:
    """One row: the cell chosen on the fit period (a tradable B3 variant). Above only when it is above the luck band in both periods."""
    if not r.get("ok"):
        c = r.get("counts") or {}
        why = r.get("reason") or "no result"
        if c.get("no_release_time"):
            why += f" ({c['no_release_time']} of {c.get('filings', 0)} filings have no release time)"
        return [study_row("eve_rally", "skipped", why)]
    pr = r["proposal"]
    byk = {x["key"]: x for x in r["cells"]}
    ch = byk.get(pr.get("cell")) if pr.get("cell") else None
    cc = r["cell_counts"]
    if ch is None:
        return [row("eve_rally", "results:eve_rally", "Rally the day before results (B3)", verdict="too_few", headline=pr["reason"],
                    numbers={"events": r["events"], "tested": cc["tested"], "above_both": cc["above_both"]}, changed="nothing changed")]
    c = ch["check"]
    return [row("eve_rally", "results:eve_rally", "Rally the day before results (B3)", verdict=pr["verdict"], headline=pr["reason"],
                numbers={"cell": ch["key"], "n": c["n"], "avg": c.get("avg"), "win": c.get("win"), "band": c.get("band"), "fit_n": ch["fit"]["n"],
                         "fit_avg": ch["fit"].get("avg"), "tested": cc["tested"], "above_both": cc["above_both"],
                         "expected_by_chance": cc["expected_above_one_period"]},
                changed=("would propose lane results:eve_rally (lead); not applied, you set a lane's status" if pr["passed"] else "nothing changed"))]  # fmt: skip


def rows_new_listings(market: str, r: dict) -> list[dict]:
    out = []
    names = {"listing_breakout": "IPO base breakout", "listing_momentum": "IPO momentum"}
    for k, v in (r.get("rules") or {}).items():
        c = v["check"]
        out.append(row("new_listings", f"listing:{k}", names.get(k, k), verdict=v["verdict"], changed="nothing changed; the wildcard keeps its status",
                       headline=f"{v['events']} events; check period {c.get('n', 0)} trades" + (f", average {c['avg']:+.2%}" if c.get("avg") is not None else ""),
                       numbers={"n": c.get("n"), "avg": c.get("avg"), "band": v.get("band"), "events": v["events"]}))  # fmt: skip
    lk = r.get("lockups") or {}
    if lk.get("verdict"):
        out.append(row("new_listings", "listing:lockup", "Around lock-up expiry", verdict=lk["verdict"], changed="nothing changed",
                       headline=f"{lk.get('n', 0)} expiries; average move {lk['avg']:+.2%}, down in {lk['share_down']:.0%}" if lk.get("avg") is not None else "too few expiries",
                       numbers={"n": lk.get("n"), "avg": lk.get("avg"), "share_down": lk.get("share_down")}))  # fmt: skip
    return out or [study_row("new_listings", "skipped", r.get("note") or "no labelled new-listing days yet")]


def rows_integrated(market: str, walk: dict | None) -> list[dict]:
    ret = returns_row("integrated_gate", "returns:pool", "Recommended: 2-week return model", (walk or {}).get("returns")) if walk and "returns" in walk else None
    g = (walk or {}).get("integrated")
    if not g:
        rows = [study_row("integrated_gate", "skipped", "the latest pool run has no integrated challenger (run `jineeei pool` first)")]
        return rows + ([ret] if ret else [])
    h = ((g.get("models") or {}).get("integrated") or {}).get("hold") or {}
    st = g.get("status")
    changed = {"approved": "it is taking the ranking over (approved in config/recommended.toml)",
               "passed": "the gate passed; waiting for your approval in config/recommended.toml [integrated]"}.get(st, "nothing: the current ranking stays")  # fmt: skip
    basket = [c for c in g.get("checks", []) if str(c.get("name", "")).startswith("basket")]
    out = [row("integrated_gate", "model:integrated", "Integrated LightGBM", verdict=norm(h.get("verdict")), changed=changed,
               headline=f"Held out from {g.get('held_out_from')}: {h.get('weeks')} weeks, {h.get('verdict')}; status {st}.",
               numbers={"weeks": h.get("weeks"), "hit_rate": h.get("hit_rate"), "net_mean": h.get("net_mean"), "status": st, "passed": g.get("passed"),
                        "basket_checks_passed": sum(1 for c in basket if c.get("ok")), "basket_checks": len(basket),
                        "failed_checks": [c["name"] for c in g.get("checks", []) if not c.get("ok")]})]  # fmt: skip
    return out + ([ret] if ret else [])


def _champion_row(c: dict | None) -> dict:
    """The champion / challenger row: the gate, the live head-to-head, and (when the new order trails) a revert PROPOSAL that is never applied.
    Leads with the 2-week return model's order when that is the primary kind (the head-to-head reads the basket's ret10 after costs)."""
    g, h = (c or {}).get("gate") or {}, (c or {}).get("head2head") or {}
    kind = h.get("kind") or g.get("kind") or "meta"
    name = "Return model" if kind == "returns" else "Meta"
    lane = "observe:champion"
    st = h.get("status")
    nums = {"kind": kind, "metric": h.get("metric"), "days": h.get("days"), "gate_open": g.get("open"), "status": st}
    for k in ("win", "ret_d10", "worst_drop", "ret10", "ret10_median"):
        if h.get("new") and h.get("old"):
            nums[f"new_{k}"], nums[f"old_{k}"] = h["new"].get(k), h["old"].get(k)
    if h.get("baseline"):
        nums["random_ret10"], nums["random_ret10_median"] = h["baseline"].get("ret10"), h["baseline"].get("ret10_median")
    if not g.get("open") and not h.get("days"):
        return row("observe", lane, f"{name} order vs old order", verdict="too_few", headline=g.get("why") or "No champion data yet.", numbers=nums,
                   changed="nothing changed: the old ranking is in charge")  # fmt: skip
    verdict = {"revert_proposed": "below", "ahead": "above", "level": "inside"}.get(st, "too_few")
    changed = {"revert_proposed": f"would propose going back to the old order (`jineeei observe --revoke {kind}`, or approved = false in its config); not applied (Telegram is told once a week)",
               "ahead": f"nothing: the {name.lower()} order stays in charge", "level": f"nothing: the {name.lower()} order stays in charge"}.get(st, "nothing changed")  # fmt: skip
    return row("observe", lane, f"{name} order vs old order", verdict=verdict, headline=h.get("why") or g.get("why") or "", numbers=nums, changed=changed)


def rows_observe(market: str, a: dict | None) -> list[dict]:
    """The Observation tracker's proposals (research/observe_stats.py), read from its latest stored analysis: score recalibration, the meta
    model, the stage threshold and the per-lane target / stop widths. Every row says "not applied": the owner decides."""
    if not a or not a.get("n_rows"):
        return [study_row("observe", "skipped", "no completed observation rows yet (run `jineeei observe --backfill` first)")]
    out = []
    cal = a.get("calibration") or {}
    st = cal.get("status")
    gain = cal.get("gain")
    out.append(row("observe", "observe:calibration", "Score recalibration",
                   verdict={"proposal": "confirmed", "no_gain": "not_confirmed"}.get(st, "too_few"),
                   headline=(cal.get("proposal") or {}).get("text") or (f"The raw score is as good as the recalibrated one on the newer cohorts (Brier gain {gain:+.4f})." if gain is not None else cal.get("note", "too few rows")),
                   numbers={"n": cal.get("n"), "brier_before": cal.get("brier_before"), "brier_after": cal.get("brier_after"), "method": cal.get("method")},
                   changed="would propose a recalibrated score; not applied" if st == "proposal" else "nothing changed"))  # fmt: skip
    meta = a.get("meta") or {}
    ms = meta.get("status")
    c = meta.get("compare") or {}
    ret_shape = meta.get("objective") == "returns"
    out.append(row("observe", "observe:meta", "Meta model: 2-week return" if ret_shape else "Meta-labeling model", verdict={"passed": "above", "failed": "inside"}.get(ms, "too_few"),
                   headline=(meta.get("proposal") or (f"Held-out days {c.get('days')}: {meta.get('why')}" if meta.get("why") else meta.get("note", "too few rows"))),
                   numbers=returns_numbers(c) | {"days": c.get("days"), "status": ms} if ret_shape and c else {"days": c.get("days"), "win_meta": c.get("win_meta"), "win_current": c.get("win_current"), "win_vol": c.get("win_vol"), "status": ms},
                   changed="it could reorder Recommended only after you approve it (`jineeei observe --approve meta`, or approved = true in config/observe.toml [meta]); not applied" if ms == "passed" else "nothing changed: the current ranking stays"))  # fmt: skip
    out.append(_champion_row(a.get("champion")))
    stg = a.get("stages") or {}
    if stg.get("suggested_late_ret5") is not None:
        out.append(row("observe", "observe:stage", "Late threshold (5-day return)", verdict="confirmed",
                       headline=f"From a 5-day return of {stg['suggested_late_ret5']:+.0%} the win rate stays below the cohort's {stg['base_win_rate']:.0%}; today's late_ret5 is {stg.get('current_late_ret5')}.",
                       numbers={"suggested": stg["suggested_late_ret5"], "current": stg.get("current_late_ret5"), "base_win_rate": stg.get("base_win_rate")},
                       changed="would propose late_ret5 for config/entry.toml; not applied"))  # fmt: skip
    else:
        out.append(row("observe", "observe:stage", "Late threshold (5-day return)", verdict="not_confirmed", headline="No 5-day-return bin is clearly worse than the rest.", changed="nothing changed"))
    for lane, w in sorted(((a.get("widths") or {}).get("lane") or {}).items(), key=lambda kv: -kv[1].get("n", 0)):
        if w.get("thin") or w.get("target") is None:
            continue
        out.append(row("observe", f"observe:widths:{lane}", f"Widths, {lane}", verdict=None,
                       headline=f"{w['n']} paths: target {w['target']:+.1%}" + (f", stop {w['stop']:.1%}" if w.get("stop") is not None else "") + " (suggestion for exits.toml / entry.toml)",
                       numbers={"n": w["n"], "target": w["target"], "stop": w.get("stop"), "best_gain": w.get("best_gain"), "worst_drop": w.get("worst_drop")},
                       changed="a suggestion only; the exit rules keep their widths"))  # fmt: skip
        if len(out) >= 12:
            break
    return out

def rows_news_catalyst(market: str, gap: dict | None, intra: dict | None, minute: dict | None, istudy: dict | None = None) -> list[dict]:
    """News catalysts: the tradable headline variant after the gap, the day-1 open -> close after intraday costs, and the minute-bar rules.
    Every row only proposes: the lanes news:catalyst / news:intraday change status on the owner's word."""
    out: list[dict] = []
    if not gap or not gap.get("ok"):
        out.append(row("news_catalyst", "news:catalyst", "News catalysts: tradable after the gap", verdict="too_few",
                       headline=(gap or {}).get("reason") or "no news-catalyst study has been run yet", changed="nothing changed; the lane stays as the owner set it"))
    else:
        h = gap["headline"]
        c = h.get("check") or {}
        out.append(row("news_catalyst", "news:catalyst", f"News catalysts: {h.get('label')}", verdict=h.get("verdict"), numbers=_cell(c, ("n", "avg", "hit", "worst5", "band")),
                       headline=(f"Check period from {gap['split']}: {c.get('n', 0)} events, average {c['avg']:+.2%} after costs." if c.get("n") else "no events in the check period"),
                       changed="nothing changed; it informs the lane's status, which only you change"))  # fmt: skip
    if not intra or not intra.get("ok"):
        out.append(row("news_catalyst", "news:intraday", "News catalysts: day 1 open -> close", verdict="too_few",
                       headline=(intra or {}).get("reason") or "no day-1 intraday study has been run yet", changed="nothing changed"))
    else:
        h = intra["headline"]
        c = h.get("check") or {}
        out.append(row("news_catalyst", "news:intraday", "News catalysts: day 1 open -> close (daily bars)", verdict=h.get("verdict"), numbers=_cell(c, ("n", "avg", "hit", "worst5", "band")),
                       headline=(f"Check period from {intra['split']}: {c.get('n', 0)} events, open -> close {c['avg']:+.2%} after intraday costs." if c.get("n") else "no events in the check period"),
                       changed="nothing changed; it informs the lane's status, which only you change"))  # fmt: skip
        g = (intra.get("gap_effect") or {}).get("all") or {}
        out.append(row("news_catalyst", "news:intraday:gap", "Does a small gap run more on day 1?", verdict={"small_gap_runs_more": "confirmed", "no_difference": "not_confirmed"}.get(g.get("verdict"), "too_few"),
                       headline=f"Small-gap vs large-gap day-1 run: {g.get('verdict') or 'too_few'} (fit and check agree only if not mixed).",
                       numbers={k: g.get("check", {}).get(k) for k in ("n_small", "n_large", "avg_small", "avg_large", "diff", "corr")}, changed="a reading only"))  # fmt: skip
    if not minute or not minute.get("ok"):
        out.append(row("news_catalyst", "news:intraday:minute", "News catalysts: minute-bar rules", verdict="too_few",
                       headline=(minute or {}).get("reason") or "no minute-bar study has been run yet", changed="nothing changed"))
    else:
        hits = [x for x in minute.get("confirmed", []) if minute["groups"][x["group"]]["rules"][x["rule"]].get("beats_open")]
        out.append(row("news_catalyst", "news:intraday:minute", "News catalysts: minute-bar rules", verdict="above" if hits else "inside",
                       headline=(f"{len(hits)} rule/group pairs above the luck band and above buying the open in both periods" if hits else f"No rule beats buying the open and the luck band in both periods ({minute['events']} days)"),
                       numbers={"events": minute["events"], "confirmed": hits[:10]},
                       changed="nothing changed; it informs the lane's status, which only you change"))  # fmt: skip
    if market == "IN":
        out.append(rows_intraday_study(istudy))
    return out


def rows_intraday_study(r: dict | None) -> dict:
    """Intraday history test (ORB / volume / VWAP on stored minute bars): the variant that did best in the fit months, judged on the later months."""
    if not r or not r.get("ok"):
        return row("news_catalyst", "news:intraday:study", "Intraday: catalysts on minute bars", verdict="too_few",
                   headline=(r or {}).get("reason") or "no intraday study has been run yet (jineeei intraday-study --market IN)", changed="nothing changed")  # fmt: skip
    h = r["headline"]
    j = h.get("judged") or {}
    head = (f"{h['label']} (best in the fit months): judged from {r['judged_from']}, {j.get('n', 0)} trades, average {j['avg']:+.2%} after costs." if j.get("avg") is not None
            else (h.get("reason") or "no variant has enough trades yet"))  # fmt: skip
    return row("news_catalyst", "news:intraday:study", "Intraday: catalysts on minute bars", verdict=h.get("verdict"), headline=head,
               numbers={"variant": h.get("variant"), **_cell(j, ("n", "avg", "hit", "worst_day")), "band": h.get("band")},
               changed="nothing changed; it informs the lane's status, which only you change")  # fmt: skip


# ----------------------------------------------------------------------------- the US earnings-date check
def rows_world_leadlag(
    market: str, r: dict | None, lane_status: str = "experimental"
) -> list[dict]:
    """The world lead-lag study (stored run `jineeei world-study`): one row per target. IN: NIFTY 50 / NIFTY BANK open, open to close, next day,
    next 5 / 21 sessions; US: the S&P 500's next session from the Indian close. above = a model passed the luck band after costs (the gap:
    predictive but not tradable), inside = none did, too_few = fewer independent events than the study needs."""
    study = "world_leadlag"
    if not r or not r.get("ok"):
        return [
            study_row(
                study,
                "ok",
                (r or {}).get("reason")
                or "no run stored yet: `jineeei world-study` (about 5 minutes)",
            )
        ]
    lane = (r.get("config") or {}).get("lane", "market:leadlag")
    out = []
    groups: dict[str, list[tuple[str, dict]]] = {}
    for key, t in r["targets"].items():
        x, tid = key.split(":")
        if (market == "US") != (tid == "us_next"):
            continue
        groups.setdefault(tid, []).append((x, t))
    for tid, items in groups.items():
        models = [
            (x, m) for x, t in items for m in t.get("models", []) if not m.get("baseline_model")
        ]
        label = f"{items[0][1]['label']} ({', '.join(x.upper() for x, _ in items)})"
        if not models:
            out.append(
                row(
                    study,
                    lane,
                    label,
                    verdict="too_few",
                    headline=(items[0][1].get("reason") or "no model could be fitted"),
                    changed="nothing changed",
                )
            )
            continue
        # only a model that passes on a TRADABLE target counts: "predictive" (the opening gap) is information, not an edge
        passing = [(x, m) for x, m in models if m.get("verdict") == "passes"]
        best = max(
            passing or models,
            key=lambda xm: xm[1].get("edge") if xm[1].get("edge") is not None else -9,
        )
        x, m = best
        verdict = (
            "above"
            if passing
            else (
                "too_few" if all(mm.get("verdict") == "too_few" for _, mm in models) else "inside"
            )
        )
        nums = {"index": x, "model": m["model"], "hit": m.get("hit"), "edge_vs_best_baseline": m.get("edge"), "ic": m.get("ic"), "avg_trade_after_costs": m.get("avg_trade"),
                "independent_events": m.get("independent"), "tradable": m.get("tradable"), "models_tried": items[0][1].get("models_tried")}  # fmt: skip
        gap_note = " (predictive but not tradable: not counted)" if any(mm.get("verdict") == "predictive" for _, mm in models) else ""
        what = (f"{x.upper()} {m['model']}: hit {m['hit'] * 100:.1f}%, edge {m['edge'] * 100:+.1f} pp, after costs {((m.get('avg_trade') or 0) * 100):+.2f}% per trade, {m['independent']} independent events"
                if m.get("hit") is not None else m.get("why", ""))  # fmt: skip
        why = m.get("why", "")
        approved = lane_status in ("trusted", "lead")
        out.append(row(study, lane, label, verdict=verdict, headline=f"{what}. {why}{gap_note} Stored run of {str(r.get('stored_at') or r.get('created') or '')[:10]}.", numbers=nums | {"run_at": r.get("stored_at") or r.get("created")},
                       changed=("the Markets page card shows its prediction as experimental; no trade changes" if not approved else "the Markets page card shows its prediction; no trade changes")
                       if passing else "nothing changed"))  # fmt: skip
    return out


def us_date_check(conn, cfg: dict | None = None, today: dt.date | None = None) -> dict:
    """Does the stored US results date come before the 10-Q? For each stored quarter (with the date its 10-Q was available) the
    latest stored results event between the quarter end and the 10-Q date is compared with the 10-Q date. Earnings releases come
    days to weeks before the 10-Q; if the stored dates were the 10-Qs, the gap would be zero."""
    cfg = cfg or load_config()["date_check"]
    today = today or dt.date.today()
    since = today - dt.timedelta(days=365 * int(cfg["since_years"]))
    rows = conn.execute(
        """SELECT q.available_on - e.event_date FROM quarterly_results q
           JOIN LATERAL (SELECT min(event_date) AS event_date FROM event_dates d WHERE d.market = q.market AND d.symbol = q.symbol
                         AND d.kind = 'results' AND d.event_date >= q.period_end AND d.event_date <= q.available_on + 3) e ON TRUE
           WHERE q.market = 'US' AND q.available_on IS NOT NULL AND q.available_on >= %s AND e.event_date IS NOT NULL""", (since,)).fetchall()  # fmt: skip
    gaps = [int(r[0]) for r in rows]
    n = len(gaps)
    out = {"n": n, "since": since.isoformat()}
    if n < int(cfg["min_quarters"]):
        return out | {"verdict": "too_few", "headline": f"Only {n} quarters have both a stored results date and a 10-Q date (needs {cfg['min_quarters']})."}
    earlier = sum(g > 0 for g in gaps) / n
    med = statistics.median(gaps)
    ok = earlier >= float(cfg["min_earlier_share"]) and med >= float(cfg["min_median_gap"])
    return out | {"earlier_share": earlier, "median_gap_days": med, "same_day_share": sum(g == 0 for g in gaps) / n,
                  "verdict": "confirmed" if ok else "not_confirmed",
                  "headline": f"{earlier:.0%} of {n} stored dates come before the 10-Q (median {med:g} days earlier); "
                              + ("they are the earnings release." if ok else "too many look like the 10-Q itself, so the run-up studies may be off.")}  # fmt: skip


# ----------------------------------------------------------------------------- running one study
def run_step(market: str, study: str) -> list[dict]:
    """Runs one study with its own connections and returns its rows (not stored). The studies are called as the CLI calls them."""
    cfg = load_config()
    years = int(cfg["years"])
    if study == "entry_timing":
        from . import data, entry_timing, movers

        conn = data.research_connection()
        try:
            p = movers.Params(target=0.10, stop=0.05, top=5, horizon=20, step=3)
            return rows_entry_timing(market, entry_timing.run(conn, market, years=years, p=p))
        finally:
            conn.close()
    if study == "exit_study":
        from ..config import get_settings
        from . import data, exit_study, paper

        scfg = exit_study.load_config()
        with data.research_connection(get_settings().database_url) as rconn:
            r = exit_study.run(rconn, market, years=years, scfg=scfg)
        if r.get("ok"):
            with connect() as wconn:
                paper.float_numeric(wconn)
                exit_study.save(wconn, r)
        return rows_exit_study(market, r, int(scfg["min_trades"]))
    if study == "mover_model":
        from . import mover_model

        mcfg = mover_model.load_config()
        with connect() as conn:
            res = mover_model.run(conn, market, int(cfg["mover_horizon"]))
            run = mover_model.latest_run(conn, market, res["recipe"]) if res.get("ok") else None
            return rows_mover_model(market, res, run, bool(res.get("ok") and mover_model.approved(mcfg, res["recipe"])))
    if study == "results_study":
        from . import data, results_study

        conn = data.research_connection()
        try:
            r = results_study.run(conn, market, years=years)
        finally:
            conn.close()
        with connect() as conn:
            check = us_date_check(conn, cfg["date_check"]) if market == "US" else None
        return rows_results_study(market, r, check)
    if study == "eve_rally":
        from ..config import get_settings
        from . import data, eve_rally

        with data.research_connection(get_settings().database_url) as rconn:
            r = eve_rally.run(rconn, market, years=years)
        if r.get("ok"):
            with connect() as wconn:
                eve_rally.save(wconn, r)
        return rows_eve_rally(market, r)
    if study == "new_listings":
        from . import data
        from . import new_listings as nl

        conn = data.research_connection()
        try:
            return rows_new_listings(market, nl.study(conn, market))
        finally:
            conn.close()
    if study == "integrated_gate":
        with connect() as conn:
            r = conn.execute("SELECT walk FROM pool_runs WHERE market = %s ORDER BY created_at DESC LIMIT 1", (market,)).fetchone()
        return rows_integrated(market, r[0] if r else None)
    if study == "observe":
        from . import observe_stats

        with connect() as conn:
            return rows_observe(market, observe_stats.latest(conn, market))
    if study == "world_leadlag":
        from . import world_leadlag

        with connect() as conn:
            r = world_leadlag.latest(conn)
            st = world_leadlag.lane_status(conn)
        return rows_world_leadlag(market, r, st)
    if study == "news_catalyst":
        from . import data, intraday_study, news_intraday, news_minute, news_study

        conn = data.research_connection()
        try:
            inp = news_study.load(conn, market, years)
            gap = news_study.run(conn, market, years, inp=inp) if inp.get("ok") else inp
            intra = news_intraday.run(conn, market, years, inp=inp) if inp.get("ok") else inp
        finally:
            conn.close()
        with connect() as wconn:
            if gap.get("ok"):
                news_study.save(wconn, gap)
            if intra.get("ok"):
                news_intraday.save(wconn, intra)
            minute = news_minute.run(wconn, market) if market == "IN" else None
            if minute and minute.get("ok"):
                news_minute.save(wconn, minute)
            istudy = intraday_study.latest(wconn, market) if market == "IN" else None
        return rows_news_catalyst(market, gap, intra, minute, istudy)
    raise ValueError(f"unknown study {study}")


# ----------------------------------------------------------------------------- storing and reading
def _j(o) -> str:
    return json.dumps(o, default=str)


def store(conn, run_id: int | None, market: str, rows: list[dict], seconds: float | None = None) -> int:
    for r in rows:
        conn.execute(
            "INSERT INTO verdict_rows (run_id, market, study, lane, label, status, verdict, headline, numbers, changed, link, seconds) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s)",
            (run_id, market, r["study"], r["lane"], r["label"], r["status"], r["verdict"], r["headline"], _j(r["numbers"]), r["changed"], r["link"], seconds))  # fmt: skip
    conn.commit()
    return len(rows)


def run_and_store(market: str, study: str, run_id: int | None) -> int:
    """One study: run, store its rows. Any failure becomes a 'failed' row; it never raises (the board survives a failing study)."""
    t0 = time.time()
    try:
        rows = run_step(market, study)
    except Exception as e:
        log.exception("verdicts %s %s failed", market, study)
        rows = [study_row(study, "failed", f"{type(e).__name__}: {e}"[:300])]
    with connect() as conn:
        return store(conn, run_id, market, rows, round(time.time() - t0, 1))


def run(market: str, studies: list[str] | None = None, *, own_process: bool | None = None, out=print) -> dict:
    """The board for one market: every study in order, each in its own process (unless JINEEEI_STEP_PROCESSES=0). Returns the run."""
    cfg = load_config()
    studies = studies or list(cfg["steps"])
    if own_process is None:
        own_process = os.environ.get("JINEEEI_STEP_PROCESSES", "1") != "0"
    with connect() as conn:
        run_id = conn.execute("INSERT INTO verdict_runs (market) VALUES (%s) RETURNING id", (market,)).fetchone()[0]
        conn.commit()
    steps = []
    for st in studies:
        t0 = time.time()
        if own_process:
            code = subprocess.run([sys.executable, "-m", "jineeei.cli", "verdicts-step", "--market", market, "--study", st, "--run-id", str(run_id)], check=False).returncode
            if code in (-9, 137) or code:
                with connect() as conn:
                    killed = code in (-9, 137)
                    why = ("killed by the system, almost certainly out of memory" if killed else f"the process exited with code {code}")
                    have = conn.execute("SELECT count(*) FROM verdict_rows WHERE run_id = %s AND study = %s", (run_id, st)).fetchone()[0]
                    if killed or not have:
                        store(conn, run_id, market, [study_row(st, "killed" if killed else "failed", why)], round(time.time() - t0, 1))
                if killed:
                    notify.send(f"❌ Jineeei verdicts {market} {st}: killed by the system, almost certainly out of memory. The other studies still run.")
        else:
            run_and_store(market, st, run_id)
        with connect() as conn:
            rs = conn.execute("SELECT status, count(*) FROM verdict_rows WHERE run_id = %s AND study = %s GROUP BY status", (run_id, st)).fetchall()
        status = "failed" if any(s in ("failed", "killed") for s, _ in rs) and not any(s == "ok" for s, _ in rs) else "ok"
        steps.append({"study": st, "status": status, "seconds": round(time.time() - t0, 1), "rows": sum(n for _, n in rs)})
        out(f"{market} {STUDIES[st]['label']}: {status} in {steps[-1]['seconds']:g}s")
    with connect() as conn:
        rows = rows_of_run(conn, run_id)
        text = text_report(market, rows, steps)
        conn.execute("UPDATE verdict_runs SET finished_at = now(), steps = %s::jsonb, summary = %s WHERE id = %s", (_j(steps), text, run_id))
        conn.commit()
    return {"run_id": run_id, "market": market, "steps": steps, "rows": rows, "summary": text}


COLS = ("study", "lane", "label", "status", "verdict", "headline", "numbers", "changed", "link", "seconds", "ran_at", "run_id", "market")


def rows_of_run(conn, run_id: int) -> list[dict]:
    rs = conn.execute(f"SELECT {', '.join(COLS)} FROM verdict_rows WHERE run_id = %s ORDER BY id", (run_id,)).fetchall()
    return [dict(zip(COLS, r, strict=True)) for r in rs]


def board(conn, market: str, today: dt.date | None = None) -> dict:
    """What the Verdicts page shows: per study (in order), the rows of its newest run that judged something (ok or skipped),
    how old they are, and the last attempt when that failed after the good one. A study that never ran says so."""
    cfg = load_config()
    today = today or dt.date.today()
    rs = conn.execute(f"SELECT {', '.join(COLS)} FROM verdict_rows WHERE market = %s ORDER BY ran_at, id", (market,)).fetchall()
    allrows = [dict(zip(COLS, r, strict=True)) for r in rs]
    out = []
    for study, meta in STUDIES.items():
        mine = [r for r in allrows if r["study"] == study]
        key = lambda r: r["run_id"] if r["run_id"] is not None else r["ran_at"]
        good = [r for r in mine if r["status"] in ("ok", "skipped")]
        newest = key(good[-1]) if good else None
        lanes = [r | {"age_days": (today - r["ran_at"].date()).days, "stale": (today - r["ran_at"].date()).days > int(cfg["stale_days"])}
                 for r in good if key(r) == newest]  # fmt: skip
        last = mine[-1] if mine else None
        attempt = None
        if last and last["status"] in ("failed", "killed"):
            attempt = last | {"age_days": (today - last["ran_at"].date()).days}
        out.append({"study": study, "label": meta["label"], "link": meta["link"], "rows": lanes, "attempt": attempt,
                    "never": not mine, "stale": any(x["stale"] for x in lanes)})  # fmt: skip
    return {"market": market, "stale_days": int(cfg["stale_days"]), "today": today.isoformat(), "studies": out,
            "any_stale": any(s["stale"] or s["never"] or s["attempt"] for s in out)}  # fmt: skip


def text_report(market: str, rows: list[dict], steps: list[dict] | None = None) -> str:
    pc = lambda v: "—" if v is None else f"{v:+.2%}"
    L = [f"Verdicts · {market} · {dt.date.today():%d %b %Y}", ""]
    L.append(f"{'study':26} {'lane':20} {'verdict':14} what it says")
    for r in rows:
        v = r["verdict"] or r["status"]
        avg = (r["numbers"] or {}).get("check_avg_trade", (r["numbers"] or {}).get("avg"))
        L.append(f"{STUDIES[r['study']]['label'][:26]:26} {r['lane'][:20]:20} {v:14} {(r['headline'] or '')[:110]}" + (f"  [{pc(avg)}]" if avg is not None and r["status"] == "ok" else ""))
        if r["changed"] and r["changed"] != "nothing changed":
            L.append(f"{'':26} {'':20} {'':14} -> {r['changed']}")
    bad = [s for s in (steps or []) if s["status"] != "ok"]
    if bad:
        L += ["", "Did not finish: " + ", ".join(STUDIES[s["study"]]["label"] for s in bad)]
    L += ["", "Nothing here is applied. A proposal stays a proposal until you approve it where it lives (lanes, entry.toml, exits.toml, mover_model.toml)."]
    return "\n".join(L)
