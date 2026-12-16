"""Observation tracker: watch every candidate for N sessions with no trade rules.

The paper test shows what ONE exit rule did with a pick. This module records what the price did, whatever anyone would have done:
every stock that enters the whole pool (research/pool.py) or the Recommended top list (research/pool_eval.py) becomes one row of
`observation_cohorts` per entry day, with its entry features frozen as they were at that close (point in time), and then its path over
the next `[path] sessions` sessions after the next open: highest high, lowest low, which came first, the close at day 5 and 10,
touches of +5 / +10 / +15% and -5 / -8%, the worst drop before the best point, and the label `win` (+10% reached on an earlier day
than -5%). Random liquid stocks on the same days are the baseline.

Past cohorts are rebuilt by `backfill()` from the stored pool entries, the stored pool runs and the models' out-of-sample weekly ranks
in signals_daily; they are marked origin = 'history'. The statistics, the calibration and the meta model live in observe_stats.py and
observe_meta.py. Nothing here changes a rule: see config/observe.toml."""

from __future__ import annotations

import datetime as dt
import json
import logging
import random
import tomllib

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import data, lanes, movers, paper, pool, returns, stage

log = logging.getLogger(__name__)
SOURCES = pool.SOURCES
FEATURE_KEYS = ("ensemble_pct", "agree", "voters", "p_mean", "ret5", "vol20", "eval_mark", "days_to_results", "top_rank")


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "observe.toml", "rb") as f:
        return tomllib.load(f)


APPROVAL_KEYS = ("meta", "calibration", "calibration_order", "returns")


def approvals(conn) -> dict:
    """{key: {value, set_at, approved_on, actor, note}} of the newest console approval row per key (`jineeei observe --approve / --revoke`)."""
    out = {}
    for k, v, at, on, actor, note in conn.execute("SELECT DISTINCT ON (key) key, value, set_at, approved_on, actor, note FROM observe_approvals ORDER BY key, id DESC").fetchall():
        out[k] = {"value": bool(v), "set_at": at, "approved_on": on, "actor": actor, "note": note}
    return out


def effective_config(conn, cfg: dict | None = None) -> dict:
    """config/observe.toml with the console approvals laid over it: the newest row per key overrides `[meta] approved`, `[calibration] approved`
    and `[calibration] order_approved`; an approved meta row also sets `[meta] approved_on` to the day it was given. The 2-week return model's
    switch is added as `cfg["returns"]` = {approved, approved_on}: config/returns.toml `[approval]`, or the newest `returns` row. No row = the file
    decides. Nothing is written to any file."""
    cfg = cfg if cfg is not None else load_config()
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    try:
        base = returns.load_config()["approval"]
        cfg["returns"] = {"approved": bool(base.get("approved")), "approved_on": base.get("approved_on") or None}
    except Exception:  # noqa: BLE001 - a missing returns.toml leaves the switch off
        cfg["returns"] = {"approved": False, "approved_on": None}
    try:
        ap = approvals(conn)
    except Exception:  # the migration is not applied yet: the file decides
        log.warning("observe_approvals unreadable; using config/observe.toml", exc_info=True)
        conn.rollback()  # the failed read must not leave the caller's transaction aborted
        return cfg
    if "meta" in ap:
        cfg["meta"]["approved"] = ap["meta"]["value"]
        if ap["meta"]["value"] and ap["meta"]["approved_on"]:
            cfg["meta"]["approved_on"] = ap["meta"]["approved_on"].isoformat()
    if "calibration" in ap:
        cfg["calibration"]["approved"] = ap["calibration"]["value"]
    if "calibration_order" in ap:
        cfg["calibration"]["order_approved"] = ap["calibration_order"]["value"]
    if "returns" in ap:
        cfg["returns"] = {"approved": ap["returns"]["value"], "approved_on": ap["returns"]["approved_on"].isoformat() if ap["returns"]["value"] and ap["returns"]["approved_on"] else None}
    return cfg


def set_approval(conn, key: str, value: bool, *, today: dt.date | None = None, actor: str | None = None, note: str | None = None) -> dict:
    """Records an approval (value True) or a revoke (False). Touches no config file and no pool, order or trade."""
    if key not in APPROVAL_KEYS:
        raise ValueError(f"unknown approval {key!r}; one of {', '.join(APPROVAL_KEYS)}")
    today = today or dt.date.today()
    conn.execute("INSERT INTO observe_approvals (key, value, approved_on, actor, note) VALUES (%s, %s, %s, %s, %s)", (key, bool(value), today if value else None, actor, note))
    conn.commit()
    return approvals(conn)[key]


def _j(o) -> str:
    return json.dumps(o, default=str)


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


# ----------------------------------------------------------------------------- the path (pure)
def path_stats(entry: float, highs, lows, closes, cfg: dict) -> dict:
    """The path statistics of one stock. `entry` = the entry session's (adjusted) open; `highs` / `lows` / `closes` = the adjusted bars
    of the sessions watched so far, session 1 = the entry session. Day-10 figures and `win` need the whole window; the rest is
    given as soon as there is a bar. No bars: an empty dict."""
    p = cfg["path"]
    n_all = int(p["sessions"])
    h = np.asarray(highs, float)[:n_all] / entry - 1
    lo = np.asarray(lows, float)[:n_all] / entry - 1
    c = np.asarray(closes, float)[:n_all] / entry - 1
    n = len(h)
    if n == 0 or not np.isfinite(entry) or entry <= 0:
        return {}
    complete = n >= n_all
    day_best, day_worst = int(np.nanargmax(h)) + 1, int(np.nanargmin(lo)) + 1
    out = {
        "sessions": n, "best_gain": float(h[day_best - 1]), "worst_drop": float(lo[day_worst - 1]), "day_best": day_best, "day_worst": day_worst,
        "first_extreme": "up" if day_best < day_worst else "down" if day_worst < day_best else "same_day",
    }  # fmt: skip
    for k in p["day_marks"]:
        k = int(k)
        key = "ret_d10" if k == n_all else f"ret_d{k}"
        out[key] = float(c[k - 1]) if n >= k and np.isfinite(c[k - 1]) else None
    out.setdefault("ret_d10", float(c[-1]) if complete and np.isfinite(c[-1]) else None)
    for x in p["up"]:
        out[f"touch_up{int(x)}"] = bool((h >= x / 100).any())
    for x in p["down"]:
        out[f"touch_dn{int(x)}"] = bool((lo <= -x / 100).any())
    out["dip_before_best"] = float(min(0.0, np.nanmin(lo[: day_best - 1]))) if day_best > 1 else 0.0
    peak, dd = 1.0, 0.0  # the worst peak-to-trough drop on the way to the best day (that day's low against the earlier peak)
    for t in range(day_best):
        dd = min(dd, (1 + lo[t]) / peak - 1)
        peak = max(peak, 1 + h[t])
    out["dd_before_best"] = float(dd)
    up = np.flatnonzero(h >= p["win_up"] / 100)
    dn = np.flatnonzero(lo <= -p["win_down"] / 100)
    u, d = (int(up[0]) if len(up) else None), (int(dn[0]) if len(dn) else None)
    out["win"] = (1 if u is not None and (d is None or u < d) else 0) if complete else None
    out["path"] = [[round(float(a), 5), round(float(b), 5), round(float(x), 5)] for a, b, x in zip(h, lo, c, strict=True)]
    return out


# ----------------------------------------------------------------------------- reading what was known at the entry close
def top_list(run: dict | None, n: int) -> list[str]:
    """The first `n` symbols of a stored pool run's Recommended list: the chosen pool stocks by ensemble rank, then the whole universe's
    top by ensemble, no repeats. (The page also diversifies by sector; that is a display step, so the same function serves history and live.)"""
    if not run:
        return []
    chosen = sorted((p for p in run["picks"] or [] if p.get("scored") and p.get("chosen")), key=lambda p: (-p["ensemble_pct"], p["symbol"]))
    out: list[str] = []
    for p in [*chosen, *(run["top"] or [])]:
        if p["symbol"] not in out:
            out.append(p["symbol"])
    return out[:n]


def _run_on(conn, market: str, day: dt.date) -> dict | None:
    r = conn.execute("SELECT id, as_of, picks, top, walk FROM pool_runs WHERE market = %s AND as_of = %s ORDER BY created_at DESC LIMIT 1", (market, day)).fetchone()
    return None if r is None else {"id": r[0], "as_of": r[1], "picks": r[2], "top": r[3], "walk": r[4]}


def _run_before(conn, market: str, day: dt.date) -> dict | None:
    r = conn.execute("SELECT as_of FROM pool_runs WHERE market = %s AND as_of < %s ORDER BY as_of DESC, created_at DESC LIMIT 1", (market, day)).fetchone()
    return _run_on(conn, market, r[0]) if r else None


def _day_facts(conn, market: str, day: dt.date, symbols: list[str]) -> dict[str, dict]:
    """features_daily as stored for that close: close, 20-day volatility, days to results, 5-day return."""
    rows = conn.execute("SELECT symbol, close, vol20, days_to_event, ret5 FROM features_daily WHERE market = %s AND as_of = %s AND symbol = ANY(%s)", (market, day, symbols)).fetchall()
    return {s: {"close": _f(c), "vol20": _f(v), "days_to_results": _f(e), "ret5": _f(r)} for s, c, v, e, r in rows}


def _evals(conn, market: str, day: dt.date, symbols: list[str], back: int = 5) -> dict[str, dict]:
    """The Evaluator's newest row made on or before that close (at most `back` days older): verdict, mark, red / amber checks."""
    rows = conn.execute(
        "SELECT DISTINCT ON (symbol) symbol, verdict, mark, checks FROM evaluations WHERE market = %s AND symbol = ANY(%s) "
        "AND as_of <= %s AND as_of >= %s ORDER BY symbol, as_of DESC, created_at DESC", (market, symbols, day, day - dt.timedelta(days=back))).fetchall()  # fmt: skip
    out = {}
    for s, v, m, checks in rows:
        flags = [f"{c['id']}:{c['status']}" for c in checks or [] if c.get("status") in ("red", "amber")]
        out[s] = {"eval_verdict": v, "eval_mark": _f(m), "eval_flags": flags}
    return out


def _active_entries(conn, market: str, day: dt.date, symbols: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Pool entries active at that close (added in the last ACTIVE_DAYS days). Removed entries count: a removal happens later."""
    rows = conn.execute(
        "SELECT symbol, source, detail FROM recommended_pool WHERE market = %s AND symbol = ANY(%s) AND added_on <= %s AND added_on >= %s",
        (market, symbols, day, day - dt.timedelta(days=pool.ACTIVE_DAYS))).fetchall()  # fmt: skip
    out: dict[str, list[tuple[str, str]]] = {}
    for s, src, det in rows:
        out.setdefault(s, []).append((src, det))
    return out


def lane_ids(market: str, entries: list[tuple[str, str]], model_key: str = "model:ensemble") -> list[str]:
    keys = [model_key, *[k for k in (lanes.entry_lane(a, b) for a, b in entries) if k]]
    return list(dict.fromkeys(lanes.lane_id(market, k) for k in keys))


def _model_key(run: dict | None) -> str:
    return "model:integrated" if run and ((run.get("walk") or {}).get("integrated") or {}).get("status") == "approved" else "model:ensemble"


def _numeric_features(row: dict) -> dict:
    """The meta model's inputs: the entry facts that are numbers, plus one 0/1 per source and per stage."""
    f = {k: _f(row.get(k)) for k in FEATURE_KEYS}
    for m, v in (row.get("scores") or {}).items():
        f[f"p_{m}"] = _f((v or {}).get("p"))
    src = {s.split(":")[0] for s in row.get("sources") or []}
    for s in SOURCES:
        f[f"src_{s}"] = 1.0 if s in src else 0.0
    for s in stage.STAGES:
        f[f"stage_{s}"] = 1.0 if row.get("stage") == s else 0.0
    f["n_sources"] = float(len(src))
    return f


def build_rows(conn, market: str, day: dt.date, symbols: list[str], *, run: dict | None, ranks: dict[str, int], signal_scores: dict | None = None,
               sectors: dict[str, str] | None = None) -> dict[str, dict]:  # fmt: skip
    """The entry features of each symbol, from what was stored up to `day`'s close only: its pool entries, that night's model run (or the
    models' weekly signal rows), the Evaluator rows, prices (stage, volatility, results date). Nothing dated after `day` is read."""
    if not symbols:
        return {}
    paper.float_numeric(conn)
    facts = _day_facts(conn, market, day, symbols)
    evs = _evals(conn, market, day, symbols)
    ent = _active_entries(conn, market, day, symbols)
    tm = stage.annotate(conn, market, day, symbols)
    sec = sectors if sectors is not None else movers.sectors_map(conn, market)
    picks = {p["symbol"]: p for p in (run or {}).get("picks") or [] if p.get("scored")}
    tops = {p["symbol"]: p for p in (run or {}).get("top") or []}
    voters = ((run or {}).get("walk") or {}).get("voters") or None
    mk = _model_key(run)
    out = {}
    for s in symbols:
        m = picks.get(s) or tops.get(s) or {}
        pdict = m.get("p") or {}
        pct = m.get("pct") or {}
        names = [v for v in (voters or list(pdict)) if v in pdict]
        scores = {k: {"p": _f(v), "pct": _f(pct.get(k))} for k, v in pdict.items()}
        pm = float(np.mean([pdict[k] for k in names])) if names else None
        ensemble, agree, nvot = _f(m.get("ensemble_pct")), m.get("agree"), m.get("voters")
        if signal_scores and s in signal_scores:
            sg = signal_scores[s]
            scores = {k: {"p": _f(v), "pct": None} for k, v in sg["models"].items()}
            pm = float(np.mean([v for v in sg["models"].values() if _f(v) is not None])) if sg["models"] else None
            ensemble = _f(sg.get("ensemble"))
        fd = facts.get(s, {})
        t = tm.get(s) or {}
        e = evs.get(s) or {}
        row = {
            "symbol": s, "close": fd.get("close"), "sources": [f"{a}:{b}" for a, b in sorted(ent.get(s, []))], "lanes": lane_ids(market, ent.get(s, []), mk),
            "scores": scores, "p_mean": pm, "ensemble_pct": ensemble, "agree": agree, "voters": nvot, "top_rank": ranks.get(s),
            "stage": t.get("stage"), "ret5": _f(t.get("ret5")) if t else fd.get("ret5"), "eval_verdict": e.get("eval_verdict"), "eval_mark": e.get("eval_mark"),
            "eval_flags": e.get("eval_flags", []), "sector": sec.get(s), "vol20": fd.get("vol20"),
            "days_to_results": _f(m.get("days_to_event")) if m.get("days_to_event") is not None else fd.get("days_to_results"),
        }  # fmt: skip
        row["features"] = _numeric_features(row)
        out[s] = row
    return out


INSERT = (
    "INSERT INTO observation_cohorts (market, symbol, entry_day, kind, origin, basis, in_pool, in_top10, close, sources, lanes, scores, p_mean, ensemble_pct, agree, voters, "
    "top_rank, stage, ret5, eval_verdict, eval_mark, eval_flags, sector, vol20, days_to_results, features) VALUES "
    "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s::jsonb) "
    "ON CONFLICT (market, symbol, entry_day, kind) DO UPDATE SET in_pool = observation_cohorts.in_pool OR EXCLUDED.in_pool, "
    "in_top10 = observation_cohorts.in_top10 OR EXCLUDED.in_top10, top_rank = coalesce(observation_cohorts.top_rank, EXCLUDED.top_rank), "
    "basis = CASE WHEN (observation_cohorts.in_pool OR EXCLUDED.in_pool) AND (observation_cohorts.in_top10 OR EXCLUDED.in_top10) THEN 'pool+top10' "
    "WHEN observation_cohorts.in_pool OR EXCLUDED.in_pool THEN 'pool' ELSE observation_cohorts.basis END"
)  # the frozen features are never overwritten: a second run the same night only adds the membership


def _insert(conn, market: str, day: dt.date, kind: str, origin: str, basis: str, r: dict, in_pool: bool, in_top10: bool) -> int:
    cur = conn.execute(INSERT, (market, r["symbol"], day, kind, origin, basis, in_pool, in_top10, r["close"], _j(r["sources"]), _j(r["lanes"]), _j(r["scores"]),
                                r["p_mean"], r["ensemble_pct"], r["agree"], r["voters"], r["top_rank"], r["stage"], r["ret5"], r["eval_verdict"], r["eval_mark"],
                                _j(r["eval_flags"]), r["sector"], r["vol20"], r["days_to_results"], _j(r["features"])))  # fmt: skip
    return cur.rowcount


def _basis(in_pool: bool, in_top10: bool) -> str:
    return "pool+top10" if in_pool and in_top10 else "pool" if in_pool else "top10"


# ----------------------------------------------------------------------------- cohorts
def collect_day(conn, market: str, day: dt.date, cfg: dict, *, origin: str = "live", sectors: dict | None = None) -> int:
    """The cohort rows of one entry day: the stocks the pool took in that day plus the stocks that entered the top list that night.
    Returns the number of rows written."""
    paper.float_numeric(conn)
    n_top = int(cfg["cohort"]["top_n"])
    added = [r[0] for r in conn.execute("SELECT DISTINCT symbol FROM recommended_pool WHERE market = %s AND added_on = %s", (market, day)).fetchall()]
    run = _run_on(conn, market, day)
    top = top_list(run, n_top)
    before = set(top_list(_run_before(conn, market, day), n_top)) if run else set()
    entering = [s for s in top if s not in before]
    symbols = sorted(set(added) | set(entering))
    if not symbols:
        return 0
    rows = build_rows(conn, market, day, symbols, run=run, ranks={s: i + 1 for i, s in enumerate(top)}, sectors=sectors)
    n = 0
    for s, r in rows.items():
        ip, it = s in added, s in entering
        n += _insert(conn, market, day, "cohort", origin, _basis(ip, it), r, ip, it)
    conn.commit()
    return n


def collect_signal_day(conn, market: str, day: dt.date, cfg: dict, *, sectors: dict | None = None) -> int:
    """History only: the top of the models' out-of-sample weekly ranks (signals_daily) that were not in the previous weekly top."""
    c = cfg["cohort"]
    n_top, sig = int(c["top_n"]), c["signal"]

    def top_of(d):
        return conn.execute("SELECT symbol, rank FROM signals_daily WHERE market = %s AND signal = %s AND as_of = %s AND rank <= %s ORDER BY rank", (market, sig, d, n_top)).fetchall()

    cur = top_of(day)
    if not cur:
        return 0
    prev_day = conn.execute("SELECT max(as_of) FROM signals_daily WHERE market = %s AND signal = %s AND as_of < %s", (market, sig, day)).fetchone()[0]
    prev = {s for s, _ in top_of(prev_day)} if prev_day else set()
    entering = [(s, r) for s, r in cur if s not in prev]
    if not entering:
        return 0
    syms = [s for s, _ in entering]
    models = {}
    for name in c["signal_models"]:
        for s, sc in conn.execute("SELECT symbol, score FROM signals_daily WHERE market = %s AND signal = %s AND as_of = %s AND symbol = ANY(%s)", (market, name, day, syms)).fetchall():
            models.setdefault(s, {})[name] = sc
    ens = dict(conn.execute("SELECT symbol, score FROM signals_daily WHERE market = %s AND signal = %s AND as_of = %s AND symbol = ANY(%s)", (market, sig, day, syms)).fetchall())
    sg = {s: {"models": models.get(s, {}), "ensemble": ens.get(s)} for s in syms}
    added = {r[0] for r in conn.execute("SELECT DISTINCT symbol FROM recommended_pool WHERE market = %s AND added_on = %s AND symbol = ANY(%s)", (market, day, syms)).fetchall()}
    rows = build_rows(conn, market, day, syms, run=None, ranks=dict(entering), signal_scores=sg, sectors=sectors)
    n = 0
    for s, r in rows.items():
        n += _insert(conn, market, day, "cohort", "history", "signals", r, s in added, True)
    conn.commit()
    return n


def mark_fresh(conn, market: str, cfg: dict) -> int:
    """A row is fresh when the same stock has no earlier fresh row within `fresh_gap_sessions` sessions (so two windows never overlap).
    Recomputed over the whole table, in order, so a backfill that arrives later fixes the flags."""
    gap = int(cfg["cohort"]["fresh_gap_sessions"])
    rows = conn.execute("SELECT id, symbol, entry_day FROM observation_cohorts WHERE market = %s AND kind = 'cohort' ORDER BY symbol, entry_day", (market,)).fetchall()
    fresh_ids, last = [], {}
    for rid, sym, d in rows:
        prev = last.get(sym)
        if prev is None or int(np.busday_count(prev, d)) >= gap:
            fresh_ids.append(rid)
            last[sym] = d
    conn.execute("UPDATE observation_cohorts SET fresh = (id = ANY(%s)) WHERE market = %s AND kind = 'cohort'", (fresh_ids, market))
    conn.execute("UPDATE observation_cohorts SET fresh = TRUE WHERE market = %s AND kind = 'baseline'", (market,))
    conn.commit()
    return len(fresh_ids)


def add_baseline(conn, market: str, cfg: dict, *, sectors: dict | None = None) -> int:
    """Random liquid stocks on every entry day that has cohort rows and no baseline yet (the same seed gives the same draw)."""
    c = cfg["cohort"]
    per = int(c["baseline_per_day"])
    days = conn.execute(
        "SELECT entry_day, bool_and(origin = 'history') FROM observation_cohorts WHERE market = %s AND kind = 'cohort' AND entry_day NOT IN "
        "(SELECT entry_day FROM observation_cohorts WHERE market = %s AND kind = 'baseline') GROUP BY entry_day ORDER BY entry_day", (market, market)).fetchall()  # fmt: skip
    sec = sectors if sectors is not None else movers.sectors_map(conn, market)
    n = 0
    for day, hist in days:
        liquid = [r[0] for r in conn.execute(
            "SELECT i.symbol FROM universe_snapshots u JOIN instruments i ON i.id = u.instrument_id WHERE u.universe = %s AND u.as_of = %s AND i.market = %s ORDER BY i.symbol",
            (f"{market}_LIQ", day, market)).fetchall()]  # fmt: skip
        taken = {r[0] for r in conn.execute("SELECT symbol FROM observation_cohorts WHERE market = %s AND entry_day = %s", (market, day)).fetchall()}
        pool_ = [s for s in liquid if s not in taken]
        if not pool_:
            continue
        pick = sorted(random.Random(f"{c['baseline_seed']}-{market}-{day}").sample(pool_, min(per, len(pool_))))
        facts = _day_facts(conn, market, day, pick)
        for s in pick:
            fd = facts.get(s, {})
            r = {"symbol": s, "close": fd.get("close"), "sources": [], "lanes": [], "scores": {}, "p_mean": None, "ensemble_pct": None, "agree": None, "voters": None, "top_rank": None,
                 "stage": None, "ret5": fd.get("ret5"), "eval_verdict": None, "eval_mark": None, "eval_flags": [], "sector": sec.get(s), "vol20": fd.get("vol20"),
                 "days_to_results": fd.get("days_to_results")}  # fmt: skip
            r["features"] = _numeric_features(r)
            n += _insert(conn, market, day, "baseline", "history" if hist else "live", "baseline", r, False, False)
    conn.commit()
    return n


# ----------------------------------------------------------------------------- the paths
def bars_by_symbol(conn, market: str, symbols: list[str], start: dt.date, end: dt.date) -> tuple[dict[str, pd.DataFrame], dt.date | None]:
    """Adjusted bars (ao / ah / al / ac = open, high, low, close) per symbol from `start` to `end`, and the last stored session of the market."""
    last = conn.execute("SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s", (market,)).fetchone()[0]
    frames = []
    for i in range(0, len(symbols), 150):
        px = data.prices(market, start, end, symbols=symbols[i : i + 150], conn=conn)
        if not px.empty:
            frames.append(px)
    px = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if px.empty:
        return {}, last
    f = (px["adj_close"] / px["close"]).where(px["close"] > 0)
    px = px.assign(trade_date=pd.to_datetime(px["trade_date"]).dt.date, ao=px["open"] * f, ah=px["high"] * f, al=px["low"] * f, ac=px["adj_close"])
    last = max(last or px["trade_date"].max(), px["trade_date"].max())
    return {s: g.sort_values("trade_date").reset_index(drop=True) for s, g in px.groupby("symbol")}, last


def path_after(g: pd.DataFrame | None, day: dt.date, cfg: dict) -> dict:
    """The path statistics of one stock's bars after `day` (entry = the next session's open); {} when there is no bar."""
    if g is None:
        return {}
    bars = g[g["trade_date"] > day].dropna(subset=["ao", "ah", "al", "ac"]).head(int(cfg["path"]["sessions"]))
    if bars.empty:
        return {}
    return path_stats(float(bars["ao"].iloc[0]), bars["ah"].to_numpy(), bars["al"].to_numpy(), bars["ac"].to_numpy(), cfg) | {"entry_date": bars["trade_date"].iloc[0], "entry_px": float(bars["ao"].iloc[0])}


def _bench_at(bench: pd.Series, d) -> float | None:
    """A close series' value on or before day `d` (None when it has none that early). For close-to-close comparisons only (stock verdict scoring);
    the observation labels use returns.bench_window, which needs the exact dates."""
    if bench is None or not len(bench):
        return None
    i = bench.index.searchsorted(pd.Timestamp(d), side="right") - 1
    return float(bench.iloc[i]) if i >= 0 else None


def row_labels(g: pd.DataFrame | None, day: dt.date, n_all: int, bars: pd.DataFrame | None, cost: float) -> dict | None:
    """ret10 / bench10 / ret10_x of one stock's window (the 2-week return objective, research/returns.py): entry = the next session's adjusted
    open, value = the adjusted close of session `n_all`, the round-trip cost off. `bars` = the benchmark's own daily bars (returns.benchmark_bars):
    its return runs over the SAME two dates (its open on the stock's entry date to its close on the stock's last date) with the SAME cost off; a date
    the benchmark has no row for means no benchmark (never a stale close). The result also carries the dates used. None until the window is complete."""
    if g is None:
        return None
    win = g[g["trade_date"] > day].dropna(subset=["ao", "ah", "al", "ac"]).head(n_all)
    if len(win) < n_all:
        return None
    entry_date, last_day = win["trade_date"].iloc[0], win["trade_date"].iloc[n_all - 1]
    w = returns.bench_window(bars, entry_date, last_day)
    lab = returns.make_labels(float(win["ao"].iloc[0]), float(win["ac"].iloc[n_all - 1]), cost, w["entry"] if w else None, w["exit"] if w else None)
    out = {k: (None if not np.isfinite(v) else float(v)) for k, v in lab.items()}
    out |= {"bench_entry_date": w["entry_date"] if w and out["bench10"] is not None else None, "bench_exit_date": w["exit_date"] if w and out["bench10"] is not None else None,
            "bench_ref": w["ref"] if w and out["bench10"] is not None else None}
    return out


def _benchmark(conn, market: str, start: dt.date, end: dt.date, rcfg: dict | None = None) -> pd.DataFrame:
    """The benchmark's own bars (NIFTY 500 / SPY, config/returns.toml [benchmark]) for the labels; empty when none are stored."""
    try:
        return returns.benchmark_bars(conn, market, start - dt.timedelta(days=15), end + dt.timedelta(days=5), rcfg)
    except Exception:  # no benchmark stored: ret10_x stays empty, ret10 is still labelled
        log.warning("benchmark unreadable for %s; ret10_x will be empty", market, exc_info=True)
        conn.rollback()
        return pd.DataFrame(columns=["open", "close"], dtype=float)


_LABEL_SQL = "ret10 = %s, bench10 = %s, ret10_x = %s, label_version = %s, bench_entry_date = %s, bench_exit_date = %s, bench_ref = %s"


def _label_args(lab: dict, version: int) -> tuple:
    return (lab.get("ret10"), lab.get("bench10"), lab.get("ret10_x"), version, lab.get("bench_entry_date"), lab.get("bench_exit_date"), lab.get("bench_ref"))


def relabel(conn, market: str, cfg: dict, today: dt.date | None = None, rcfg: dict | None = None, force: bool = False) -> dict:
    """ret10 / bench10 / ret10_x for completed rows that need them: rows without a label, and (once, by `label_version`) rows labelled by an older
    recipe, whose benchmark window did not match the stock's. Rows already at the current version are left alone unless `force`. Safe to repeat."""
    paper.float_numeric(conn)
    rcfg = rcfg or returns.load_config()
    ver = int(rcfg["label"].get("version", 1))
    n_all, cost = int(cfg["path"]["sessions"]), returns.cost_of(rcfg, market)
    where = "" if force else " AND (ret10 IS NULL OR ret10_x IS NULL OR label_version IS NULL OR label_version < %s)"
    rows = conn.execute(f"SELECT id, symbol, entry_day FROM observation_cohorts WHERE market = %s AND status = 'complete'{where} ORDER BY entry_day", (market,) if force else (market, ver)).fetchall()
    if not rows:
        return {"todo": 0, "labelled": 0, "version": ver}
    today = today or dt.date.today()
    syms = sorted({r[1] for r in rows})
    by, _last = bars_by_symbol(conn, market, syms, min(r[2] for r in rows) + dt.timedelta(days=1), today + dt.timedelta(days=1))
    bench = _benchmark(conn, market, min(r[2] for r in rows), today, rcfg)
    n = 0
    for rid, sym, day in rows:
        lab = row_labels(by.get(sym), day, n_all, bench, cost)
        if not lab or lab["ret10"] is None:
            continue
        conn.execute(f"UPDATE observation_cohorts SET {_LABEL_SQL} WHERE id = %s", (*_label_args(lab, ver), rid))
        n += 1
    conn.commit()
    return {"todo": len(rows), "labelled": n, "version": ver}


def update_paths(conn, market: str, cfg: dict, today: dt.date | None = None, rcfg: dict | None = None) -> dict:
    """Fills in the path of every open row from the stored bars: the entry session is the first bar after the entry day. A row is
    complete after `sessions` bars; a stock that never traded again, or stopped, is 'no_data' once 30 days have passed."""
    paper.float_numeric(conn)
    n_all = int(cfg["path"]["sessions"])
    rows = conn.execute("SELECT id, symbol, entry_day FROM observation_cohorts WHERE market = %s AND status = 'open' ORDER BY entry_day, symbol", (market,)).fetchall()
    if not rows:
        return {"open": 0, "updated": 0, "complete": 0, "no_data": 0}
    done = upd = nod = 0
    syms = sorted({r[1] for r in rows})
    by, last = bars_by_symbol(conn, market, syms, min(r[2] for r in rows) + dt.timedelta(days=1), (today or dt.date.today()) + dt.timedelta(days=1))
    rcfg = rcfg or returns.load_config()
    cost, ver = returns.cost_of(rcfg, market), int(rcfg["label"].get("version", 1))
    bench = _benchmark(conn, market, min(r[2] for r in rows), today or dt.date.today(), rcfg)
    for rid, sym, day in rows:
        g = by.get(sym)
        bars = g[g["trade_date"] > day].dropna(subset=["ao", "ah", "al", "ac"]).head(n_all) if g is not None else pd.DataFrame()
        if bars.empty:
            if last and (last - day).days > 30:
                conn.execute("UPDATE observation_cohorts SET status = 'no_data', updated_at = now() WHERE id = %s", (rid,))
                nod += 1
            continue
        st = path_stats(float(bars["ao"].iloc[0]), bars["ah"].to_numpy(), bars["al"].to_numpy(), bars["ac"].to_numpy(), cfg)
        if not st:
            continue
        complete = st["sessions"] >= n_all
        if not complete and last and (last - day).days > 30:  # stopped trading with fewer sessions than the window
            conn.execute("UPDATE observation_cohorts SET status = 'no_data', updated_at = now() WHERE id = %s", (rid,))
            nod += 1
            continue
        lab = (row_labels(g, day, n_all, bench, cost) if complete else None) or {}
        conn.execute(
            "UPDATE observation_cohorts SET status = %s, sessions = %s, entry_date = %s, entry_px = %s, best_gain = %s, worst_drop = %s, day_best = %s, day_worst = %s, "
            "first_extreme = %s, ret_d5 = %s, ret_d10 = %s, touch_up5 = %s, touch_up10 = %s, touch_up15 = %s, touch_dn5 = %s, touch_dn8 = %s, dd_before_best = %s, "
            "dip_before_best = %s, win = %s, path = %s::jsonb, " + _LABEL_SQL + ", updated_at = now() WHERE id = %s",
            ("complete" if complete else "open", st["sessions"], bars["trade_date"].iloc[0], float(bars["ao"].iloc[0]), st["best_gain"], st["worst_drop"], st["day_best"],
             st["day_worst"], st["first_extreme"], st.get("ret_d5"), st.get("ret_d10"), st.get("touch_up5"), st.get("touch_up10"), st.get("touch_up15"), st.get("touch_dn5"),
             st.get("touch_dn8"), st["dd_before_best"], st["dip_before_best"], st["win"], _j(st["path"]),
             *_label_args(lab, ver), rid))  # fmt: skip
        upd += 1
        done += complete
    conn.commit()
    return {"open": len(rows), "updated": upd, "complete": done, "no_data": nod}


# ----------------------------------------------------------------------------- backfill and the nightly run
def backfill(conn, market: str, cfg: dict | None = None, today: dt.date | None = None) -> dict:
    """Past cohorts, marked origin = 'history': every stored pool entry day and pool-run day (the run's scores are the ones stored that
    night), then the weekly out-of-sample model ranks of days no run covers. Safe to repeat: rows that exist are left as they are."""
    cfg = cfg or effective_config(conn)
    today = today or dt.date.today()
    since = today - dt.timedelta(days=int(cfg["cohort"]["backfill_days"]))
    sectors = movers.sectors_map(conn, market)
    run_days = [r[0] for r in conn.execute("SELECT DISTINCT as_of FROM pool_runs WHERE market = %s AND as_of >= %s ORDER BY as_of", (market, since)).fetchall()]
    pool_days = [r[0] for r in conn.execute("SELECT DISTINCT added_on FROM recommended_pool WHERE market = %s AND added_on >= %s ORDER BY added_on", (market, since)).fetchall()]
    days = sorted(set(run_days) | set(pool_days))
    n = 0
    for d in days:
        n += collect_day(conn, market, d, cfg, origin="history", sectors=sectors)
    sig_days = [r[0] for r in conn.execute("SELECT DISTINCT as_of FROM signals_daily WHERE market = %s AND signal = %s AND as_of >= %s ORDER BY as_of", (market, cfg["cohort"]["signal"], since)).fetchall()]
    ns = 0
    for d in sig_days:
        if d in set(run_days):  # a stored run covers that night: its own scores win
            continue
        ns += collect_signal_day(conn, market, d, cfg, sectors=sectors)
    return {"days": len(days), "from_runs_and_pool": n, "signal_days": len(sig_days), "from_signals": ns}


def run(conn, market: str, *, do_backfill: bool = False, analyse: bool = True, today: dt.date | None = None, cfg: dict | None = None) -> dict:
    """The nightly step: today's entries, the baseline, every open path, then (unless analyse=False) the analysis. `do_backfill` first
    rebuilds the past."""
    cfg = cfg or effective_config(conn)
    today = today or dt.date.today()
    out: dict = {"market": market}
    if do_backfill:
        out["backfill"] = backfill(conn, market, cfg, today)
    last = conn.execute("SELECT max(as_of) FROM pool_runs WHERE market = %s", (market,)).fetchone()[0]
    since = conn.execute("SELECT max(entry_day) FROM observation_cohorts WHERE market = %s AND kind = 'cohort' AND origin = 'live'", (market,)).fetchone()[0]
    days = []
    if last:  # the new nights since the last recorded one (and the last one again: a second run the same night adds membership only)
        lo = (since - dt.timedelta(days=3)) if since else last
        days = [r[0] for r in conn.execute(
            "SELECT DISTINCT d FROM (SELECT as_of AS d FROM pool_runs WHERE market = %s UNION SELECT added_on FROM recommended_pool WHERE market = %s) x WHERE d >= %s ORDER BY d",
            (market, market, lo)).fetchall()]  # fmt: skip
    sectors = movers.sectors_map(conn, market)
    out["entered"] = sum(collect_day(conn, market, d, cfg, origin="live", sectors=sectors) for d in days)
    out["fresh"] = mark_fresh(conn, market, cfg)
    out["baseline"] = add_baseline(conn, market, cfg, sectors=sectors)
    out["paths"] = update_paths(conn, market, cfg, today)
    out["labels"] = relabel(conn, market, cfg, today)
    out["champion"] = _champion_step(conn, market, cfg, today)
    if analyse:
        from . import observe_stats

        out["analysis"] = observe_stats.run(conn, market, cfg)
        from . import observe_champion

        try:
            out["alert"] = observe_champion.alert_if_needed(conn, market, cfg)
        except Exception:
            log.exception("revert alert failed for %s", market)
    return out


def _champion_step(conn, market: str, cfg: dict, today: dt.date) -> dict:
    """Tonight's meta scores and both orders (the shadow), the outcomes of past nights. A problem here is logged and never stops the tracker."""
    from . import observe_champion

    try:
        night = observe_champion.nightly(conn, market, cfg)
        return night | {"outcomes": observe_champion.update_outcomes(conn, market, cfg, today)}
    except Exception as e:
        conn.rollback()
        log.exception("champion step failed for %s", market)
        return {"error": f"{type(e).__name__}: {e}"}


def counts(conn, market: str) -> dict:
    rows = conn.execute("SELECT kind, status, origin, count(*) FROM observation_cohorts WHERE market = %s GROUP BY 1, 2, 3", (market,)).fetchall()
    return {f"{k}/{s}/{o}": n for k, s, o, n in rows}
