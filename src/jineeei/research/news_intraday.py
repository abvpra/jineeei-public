"""News catalysts, intraday part 1: the DAY-1 run on daily bars (full history). Advice / research only.

The owner's cases: GREAVESCOT opened about 271 and ran to about 310 the day after a holiday filing; THOMASCOOK and JWL did the same. Does a catalyst's
day 1 run after a SLOW open, and is it tradable once intraday costs are paid?

For every catalyst event (the same events as the gap study: one per stock, day 1 and type; day 1 = the first session whose open is after the item),
by type x materiality x release timing (pre_open / market_hours / after_close / holiday):
  oc    day-1 open -> close, AFTER intraday costs (buy the open, sell the close, same day; config/costs.toml [groww_intraday])   the tradable number
  oh    open -> high, before costs: the most that was there (not tradable)
  ol    open -> low, before costs: the worst dip on the way
  ch    close vs high: where the day ended (0 = at the high; -3% = closed 3% under it)
  p3 p5 share of days whose open -> close was above +3% / +5% (before costs)
each against random liquid stocks on the same days (luck band, `reps` draws), fit / check (first 60% of the events by publish time choose, the last
40% check), no verdict below 30 events in a cell and period.

Gap question: does a SMALL next-open gap (below `small_gap`) predict a bigger day-1 run than a large gap? Compared as the average open -> close after
costs of small-gap events minus large-gap events, against the same difference when the events' gaps are shuffled (permutation band), and as the rank
correlation between the gap and the day-1 run, against its own shuffled band. Groups: gap below 0, 0-2%, 2-5%, 5% and above, each with its luck band.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd

from . import costs, movers
from . import news_study as ns
from .news_extract import load_config

KEYS = ("oc", "oh", "ol", "ch", "p3", "p5")
KEY_LABEL = {"oc": "open -> close, after intraday costs", "oh": "open -> high (before costs, not tradable)", "ol": "open -> low (before costs)",
             "ch": "close vs high (where it ended)", "p3": "share of days open -> close above +3%", "p5": "share of days open -> close above +5%"}  # fmt: skip


def intraday_cfg(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    return cfg.get("intraday") or {"small_gap": 0.02, "gap_edges": [0.0, 0.02, 0.05], "run_3": 0.03, "run_5": 0.05, "perm": 300}


def cost_of(market: str) -> float:
    """Intraday round-trip cost as a fraction of the position's value (config/costs.toml; the US keeps the movers table when no model matches)."""
    try:
        return costs.intraday_pct(market)
    except Exception:  # noqa: BLE001 - a missing model must not stop a study: the movers table's cost stands in
        return movers.COSTS.get(market, 0.002)


# ----------------------------------------------------------------------------- the day-1 numbers
def day1_arrays(panel: ns.NewsPanel, k: np.ndarray, t1: np.ndarray, cost: float, run3: float = 0.03, run5: float = 0.05) -> dict[str, np.ndarray]:
    """KEYS for rows (stock column, day-1 index). NaN where a price of the day is missing."""
    O0, H, L, C = panel.O[t1, k], panel.H[t1, k], panel.L[t1, k], panel.C[t1, k]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(O0) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (O0 > 0) & (H > 0)
        gross = C / O0 - 1
        out = {"oc": np.clip(gross - cost, -0.95, 3.0), "oh": H / O0 - 1, "ol": L / O0 - 1, "ch": C / H - 1,
               "p3": (gross > run3).astype(float), "p5": (gross > run5).astype(float)}  # fmt: skip
    return {key: np.where(ok, v, np.nan) for key, v in out.items()}


def real_day1(panel: ns.NewsPanel, ev: pd.DataFrame, cost: float, icfg: dict) -> dict[str, np.ndarray]:
    return day1_arrays(panel, ev["k"].to_numpy(), ev["t1"].to_numpy(), cost, icfg["run_3"], icfg["run_5"])


def day1_luck(panel: ns.NewsPanel, ev: pd.DataFrame, cost: float, icfg: dict, rng, reps: int) -> dict[str, np.ndarray]:
    """The same numbers for `reps` random liquid stocks per event on the event's day 1: arrays (events, reps) per key."""
    cols = ns.draw_columns(panel, ev, reps, rng)
    E = len(ev)
    t1 = ev["t1"].to_numpy()
    draws = {key: np.full((E, reps), np.nan, dtype=np.float32) for key in KEYS}
    ok = cols >= 0
    res = day1_arrays(panel, cols[ok].astype(int), np.repeat(t1[:, None], reps, axis=1)[ok], cost, icfg["run_3"], icfg["run_5"])
    for key in KEYS:
        draws[key][ok] = res[key]
    return draws


# ----------------------------------------------------------------------------- the gap question
def gap_groups(edges: list[float]) -> list[tuple[str, float, float]]:
    cuts = [-np.inf, *edges, np.inf]
    out = []
    for a, b in pairwise(cuts):
        if a == -np.inf:
            lab = f"gap below {b * 100:.0f}%"
        elif b == np.inf:
            lab = f"gap {a * 100:.0f}% and above"
        else:
            lab = f"gap {a * 100:.0f}% to {b * 100:.0f}%"
        out.append((lab, a, b))
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return None
    return float(pd.Series(x[ok]).rank().corr(pd.Series(y[ok]).rank()))


def gap_effect(gap: np.ndarray, oc: np.ndarray, small: float, min_n: int, rng, perm: int) -> dict:
    """Small-gap minus large-gap average open -> close after costs, and the rank correlation, each against shuffled gaps."""
    ok = np.isfinite(gap) & np.isfinite(oc)
    g, y = gap[ok], oc[ok]
    is_small = g < small
    n_s, n_l = int(is_small.sum()), int((~is_small).sum())
    out: dict = {"n_small": n_s, "n_large": n_l, "small_gap": small}
    if n_s < min_n or n_l < min_n:
        return out | {"verdict": "too_few"}
    diff = float(y[is_small].mean() - y[~is_small].mean())
    dist = np.empty(perm)
    cdist = np.empty(perm)
    ranks_g = pd.Series(g).rank().to_numpy()
    for i in range(perm):
        p = rng.permutation(len(y))
        yp = y[p]
        dist[i] = yp[is_small].mean() - yp[~is_small].mean()
        cdist[i] = pd.Series(ranks_g).corr(pd.Series(yp).rank())
    corr = _spearman(g, y)
    band = [float(x) for x in np.percentile(dist, [2.5, 50, 97.5])]
    cband = [float(x) for x in np.nanpercentile(cdist, [2.5, 50, 97.5])]
    verdict = "small_gap_runs_more" if diff > band[2] else "large_gap_runs_more" if diff < band[0] else "no_difference"
    return out | {"avg_small": float(y[is_small].mean()), "avg_large": float(y[~is_small].mean()), "diff": diff, "band": band, "corr": corr,
                  "corr_band": cband, "corr_verdict": "negative" if corr is not None and corr < cband[0] else "positive" if corr is not None and corr > cband[2] else "none",
                  "verdict": verdict}  # fmt: skip


# ----------------------------------------------------------------------------- the study
def study(panel: ns.NewsPanel, ev: pd.DataFrame, counts: dict, market: str, cfg: dict | None = None, seed: int = 0, reps: int | None = None) -> dict:
    """The whole daily-bar intraday study on an event table (no database)."""
    cfg = cfg or load_config()
    sc, icfg = cfg["study"], intraday_cfg(cfg)
    min_n = int(sc["min_events"])
    if ev.empty or len(ev) < min_n:
        return {"ok": False, "market": market, "counts": counts,
                "reason": f"only {len(ev)} catalyst events with prices; the study needs {min_n}+ (the reader fills more every night, newest first)"}  # fmt: skip
    cost = cost_of(market)
    rng = np.random.default_rng(seed)
    reps = int(reps or sc["reps"])
    fit, split = ns._split(ev, float(sc["fit_share"]))
    real = real_day1(panel, ev, cost, icfg)
    draws = day1_luck(panel, ev, cost, icfg, rng, reps)
    real["gap"] = ev["gap"].to_numpy(dtype=float)
    masks = ns.cell_masks(ev, min_n)
    cells = []
    for (ct, cb, cg), m in masks.items():
        row = {"type": ct, "bucket": cb, "timing": cg, "events": {"fit": int((m & fit).sum()), "check": int((m & ~fit).sum()), "all": int(m.sum())},
               "gap": ns.gap_stat(real, m), "outcomes": {}}  # fmt: skip
        for key in KEYS:
            row["outcomes"][key] = {"fit": ns.cell_stat(key, real, draws, m & fit, min_n), "check": ns.cell_stat(key, real, draws, m & ~fit, min_n),
                                    "all": ns.cell_stat(key, real, None, m, min_n)}  # fmt: skip
        cells.append(row)
    both = [(c, k) for c in cells for k in KEYS if c["outcomes"][k]["fit"]["n"] >= min_n and c["outcomes"][k]["check"]["n"] >= min_n]
    above = sum(c["outcomes"][k]["fit"]["verdict"] == "above" and c["outcomes"][k]["check"]["verdict"] == "above" for c, k in both)
    below = sum(c["outcomes"][k]["fit"]["verdict"] == "below" and c["outcomes"][k]["check"]["verdict"] == "below" for c, k in both)
    cell_counts = {"cells": len(cells), "keys": len(KEYS), "with_both_periods": len(both), "above_both": int(above), "below_both": int(below),
                   "expected_one_period": round(float(sc["chance_per_cell"]) * len(both), 1)}  # fmt: skip
    # the gap groups and the gap question, for all events and for the headline cell
    hl = ns.headline_mask(ev, sc["headline"])
    gap = ev["gap"].to_numpy(dtype=float)
    groups = {}
    effect = {}
    for name, base in (("all", np.ones(len(ev), bool)), ("headline", hl)):
        rows = []
        for lab, a, b in gap_groups(icfg["gap_edges"]):
            m = base & (gap >= a) & (gap < b)
            rows.append({"group": lab, "events": {"fit": int((m & fit).sum()), "check": int((m & ~fit).sum()), "all": int(m.sum())},
                         "outcomes": {k: {"fit": ns.cell_stat(k, real, draws, m & fit, min_n), "check": ns.cell_stat(k, real, draws, m & ~fit, min_n)}
                                      for k in ("oc", "p3", "p5")}})  # fmt: skip
        groups[name] = rows
        effect[name] = {"fit": gap_effect(gap[base & fit], real["oc"][base & fit], icfg["small_gap"], min_n, rng, int(icfg["perm"])),
                        "check": gap_effect(gap[base & ~fit], real["oc"][base & ~fit], icfg["small_gap"], min_n, rng, int(icfg["perm"]))}  # fmt: skip
        f, c = effect[name]["fit"].get("verdict"), effect[name]["check"].get("verdict")
        effect[name]["verdict"] = f if f == c and f not in (None, "too_few") else ("too_few" if "too_few" in (f, c) else "mixed")
    hm = hl
    head = {"definition": {k: sc["headline"][k] for k in ("types", "buckets", "timing")}, "events": int(hm.sum()),
            "fit": ns.cell_stat("oc", real, draws, hm & fit, min_n), "check": ns.cell_stat("oc", real, draws, hm & ~fit, min_n),
            "all": ns.cell_stat("oc", real, None, hm, min_n)}  # fmt: skip
    f, c = head["fit"]["verdict"], head["check"]["verdict"]
    head["verdict"] = "too_few" if "too_few" in (f, c) else "above" if f == c == "above" else "below" if "below" in (f, c) else "inside"
    return {
        "ok": True, "market": market, "counts": counts, "events": len(ev), "fit_events": int(fit.sum()), "check_events": int((~fit).sum()),
        "split": split.date().isoformat(), "window": [ev["published_at"].min().date().isoformat(), ev["published_at"].max().date().isoformat()],
        "cost": cost, "cost_note": "intraday round trip (buy the open, sell the close) at the owner's Trades budget; config/costs.toml [groww_intraday]",
        "reps": reps, "cells": cells, "cell_counts": cell_counts, "headline": head, "gap_groups": groups, "gap_effect": effect,
        "all": {k: ns.cell_stat(k, real, None, np.ones(len(ev), bool), min_n) for k in KEYS},
        "notes": ["open -> close is the only number after costs that can be traded; open -> high and close vs high describe the day, not a trade",
                  "day 1 = the first session whose open is after the item; an item published during a session has its day 1 at the next open",
                  "circuit-limit locks, partial fills and opening-auction slippage are not modelled"],
    }


# ----------------------------------------------------------------------------- running it
def run(conn, market: str, years: int | None = None, cfg: dict | None = None, inp: dict | None = None) -> dict:
    cfg = cfg or load_config()
    years = years or int(cfg["study"]["years"])
    inp = inp or ns.load(conn, market, years)
    if not inp.get("ok"):
        return inp
    panel = ns.NewsPanel(inp["px"])
    ev, counts = ns.events_from_items(panel, inp["items"])
    r = study(panel, ev, counts, market, cfg)
    import datetime as dt

    return r | {"years": years, "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}


def save(conn, r: dict) -> int:
    return ns.save(conn, r, "intraday")


def latest(conn, market: str) -> dict | None:
    return ns.latest(conn, market, "intraday")


# ----------------------------------------------------------------------------- text
def _pc(v) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _stat(key: str, o: dict) -> str:
    if not o.get("n"):
        return f"{key}: no days"
    band = f", luck band {_pc(o['band'][0])}..{_pc(o['band'][2])}" if o.get("band") else ""
    return f"n {o['n']}, avg {_pc(o['avg'])}, median {_pc(o['median'])}{band} → {o['verdict']}"


def text_report(r: dict) -> str:
    L = [f"News catalysts, day-1 intraday study (daily bars) · {r['market']}"]
    if not r.get("ok"):
        return L[0] + "\n" + (r.get("reason") or "nothing to show")
    L.append(f"{r['events']} events, {r['window'][0]} to {r['window'][1]}; fit {r['fit_events']} / check {r['check_events']} (split {r['split']}); "
             f"intraday cost {r['cost'] * 100:.2f}% round trip; {r['reps']} luck draws")  # fmt: skip
    for key in KEYS:
        L.append(f"  all events, {KEY_LABEL[key]}: {_stat(key, r['all'][key])}")
    h = r["headline"]
    L.append(f"Headline cell ({', '.join(h['definition']['types'])} · {', '.join(h['definition']['buckets'])} · {', '.join(h['definition']['timing'])}): "
             f"{h['events']} events → {h['verdict']}")  # fmt: skip
    L.append(f"  fit:   {_stat('oc', h['fit'])}")
    L.append(f"  check: {_stat('oc', h['check'])}")
    cc = r["cell_counts"]
    L.append(f"Cells: {cc['cells']} x {cc['keys']} numbers; {cc['with_both_periods']} testable in both periods, {cc['above_both']} above the band in both, "
             f"{cc['below_both']} below in both; chance alone gives about {cc['expected_one_period']} above in one period")  # fmt: skip
    for name in ("all", "headline"):
        e = r["gap_effect"][name]
        for period in ("fit", "check"):
            x = e[period]
            if x.get("verdict") in (None, "too_few"):
                L.append(f"Gap question ({name}, {period}): small {x['n_small']} / large {x['n_large']} events: too few")
            else:
                L.append(f"Gap question ({name}, {period}): small-gap (<{x['small_gap'] * 100:.0f}%) avg {_pc(x['avg_small'])} vs large {_pc(x['avg_large'])}, difference "
                         f"{_pc(x['diff'])} (shuffled band {_pc(x['band'][0])}..{_pc(x['band'][2])}) → {x['verdict']}; rank correlation gap vs run "
                         f"{x['corr']:+.2f} (band {x['corr_band'][0]:+.2f}..{x['corr_band'][2]:+.2f})")  # fmt: skip
        L.append(f"  → both periods: {e['verdict']}")
    for cell in r["cells"]:
        o = cell["outcomes"]
        hits = [k for k in KEYS if o[k]["fit"]["verdict"] == "above" and o[k]["check"]["verdict"] == "above"]
        if hits:
            L.append(f"  confirmed: {cell['type']} / {cell['bucket']} / {cell['timing']} ({cell['events']['all']} events): " + "; ".join(KEY_LABEL[k] for k in hits))
    return "\n".join(L)
