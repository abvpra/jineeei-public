"""Observation statistics: what the watched paths say, by group, and the calibration of the model scores.

Reads the completed rows of `observation_cohorts` (research/observe.py) and builds one result dict that the Observation page, the
verdict board and the proposals read: distributions of the best gain, worst drop and day-10 return by lane, source, stage, Evaluator band,
model-score band, sector and market; "dip before rise" stats; suggested target / stop widths per lane and stage; the random baseline;
the calibration of the predicted chance (fitted on older cohorts, checked on newer ones); stage-threshold suggestions.

Everything here is a suggestion. Nothing writes to a config file."""

from __future__ import annotations

import datetime as dt
import json
import logging
from itertools import pairwise

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
Q = (0.25, 0.5, 0.75)
NUM = ("best_gain", "worst_drop", "ret_d5", "ret_d10", "dd_before_best", "dip_before_best")
BOOLS = ("touch_up5", "touch_up10", "touch_up15", "touch_dn5", "touch_dn8")


def _num(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


# ----------------------------------------------------------------------------- loading
def load_frame(conn, market: str) -> pd.DataFrame:
    """The completed rows, one per (stock, entry day, kind), with the path expanded to Python lists."""
    from . import paper

    paper.float_numeric(conn)
    cols = ["id", "symbol", "entry_day", "kind", "origin", "basis", "in_pool", "in_top10", "fresh", "sources", "lanes", "scores", "p_mean", "ensemble_pct", "agree",
            "voters", "top_rank", "stage", "ret5", "eval_verdict", "eval_mark", "eval_flags", "sector", "vol20", "days_to_results", "features",
            "best_gain", "worst_drop", "day_best", "day_worst", "first_extreme", "ret_d5", "ret_d10", *BOOLS, "dd_before_best", "dip_before_best", "win", "path",
            "ret10", "bench10", "ret10_x"]  # fmt: skip
    rows = conn.execute(f"SELECT {', '.join(cols)} FROM observation_cohorts WHERE market = %s AND status = 'complete' ORDER BY entry_day, symbol", (market,)).fetchall()
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    df["entry_day"] = pd.to_datetime(df["entry_day"])
    for c in ("ret10", "bench10", "ret10_x"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # the market over the same windows is the stock's return minus its return beyond the market (ret10_x = ret10 - bench10): a row labelled by an
    # older recipe that kept only ret10 and ret10_x still has its market figure
    df["bench10"] = df["bench10"].fillna(df["ret10"] - df["ret10_x"])
    return df


# ----------------------------------------------------------------------------- one group's numbers
def summarize(d: pd.DataFrame, min_n: int) -> dict:
    """n, win rate, touch rates and the 25th / 50th / 75th percentiles of the three outcomes. A group under `min_n` is marked thin."""
    n = len(d)
    out = {"n": n, "thin": n < min_n}
    if n == 0:
        return out
    out["win_rate"] = _num(d["win"].astype(float).mean())
    for b in BOOLS:
        out[b] = _num(d[b].astype(float).mean())
    for c in ("best_gain", "worst_drop", "ret_d10"):
        v = d[c].dropna().astype(float)
        out[c] = {f"q{int(q * 100)}": _num(v.quantile(q)) for q in Q} | {"mean": _num(v.mean())} if len(v) else None
    up_first = d["first_extreme"].eq("up").mean()
    out["share_up_first"] = _num(up_first)
    for c in ("ret10", "bench10", "ret10_x"):  # the 2-week return objective: after costs (ret10), the market over the same dates (bench10), and the stock minus the market (ret10_x)
        v = d[c].dropna().astype(float) if c in d else pd.Series(dtype=float)
        out[c] = ({f"q{int(q * 100)}": _num(v.quantile(q)) for q in (0.1, *Q, 0.9)} | {"mean": _num(v.mean()), "n": len(v), "share_pos": _num((v > 0).mean())}) if len(v) else None
    return out


def band(values: pd.Series, edges: list[float], fmt) -> pd.Series:
    """Labels of the band each value falls in ([lo, hi)); NaN stays missing."""
    labels = [f"{fmt(a)}-{fmt(b)}" for a, b in pairwise(edges)]
    return pd.cut(values.astype(float), bins=edges, right=False, labels=labels).astype("object")


def _explode(df: pd.DataFrame, col: str, convert=lambda x: x) -> pd.DataFrame:
    e = df[["id", col]].copy()
    e[col] = e[col].apply(lambda v: sorted({convert(x) for x in v}) or [None] if isinstance(v, list) else [None])
    e = e.explode(col)
    return df.drop(columns=[col]).merge(e, on="id").rename(columns={col: "group"})


def groups(df: pd.DataFrame, dim: str, cfg: dict) -> list[dict]:
    """The summary of each value of one dimension. Lanes and sources are lists: a row counts in each of its lanes / sources."""
    r = cfg["report"]
    mn = int(r["min_n"])
    if dim == "lane":
        d = _explode(df, "lanes")
    elif dim == "source":
        d = _explode(df, "sources", lambda s: s.split(":")[0])
    elif dim == "stage":
        d = df.assign(group=df["stage"])
    elif dim == "eval_band":
        d = df.assign(group=band(df["eval_mark"], r["eval_bands"], lambda x: f"{x:g}"))
    elif dim == "score_band":
        d = df.assign(group=band(df["ensemble_pct"], r["score_bands"], lambda x: f"{x:.2f}"))
    elif dim == "sector":
        d = df.assign(group=df["sector"])
    elif dim == "ret5":
        d = df.assign(group=band(df["ret5"], r["ret5_bins"], lambda x: f"{x:+.0%}"))
    elif dim == "market":
        d = df.assign(group=df["basis"])
    else:
        raise ValueError(dim)
    out = []
    for g, part in d.groupby("group", dropna=False, sort=True):
        out.append({"group": "(none)" if g is None or (isinstance(g, float) and np.isnan(g)) else str(g)} | summarize(part, mn))
    return sorted(out, key=lambda x: (-x["n"], x["group"]))


# ----------------------------------------------------------------------------- dip before rise
def lowest_before_target(path, up_pct: float) -> float | None:
    """The lowest low (vs entry) on the sessions BEFORE the first session whose high reached +up_pct; None when it never did.
    (A session that touches the target and a low on the same day is not counted: the order inside a day is unknown.)"""
    if not path:
        return None
    for i, (h, lo, _c) in enumerate(path):
        if h >= up_pct:
            return float(min([0.0] + [p[1] for p in path[:i]]))
    return None


def dip_stats(df: pd.DataFrame, cfg: dict) -> dict:
    """Among the paths that reached +10%, how many fell 5% or more first, and how deep the dip was (25th / 50th / 75th percentile)."""
    up, dn = cfg["path"]["win_up"] / 100, cfg["path"]["win_down"] / 100
    if df.empty:
        return {"n_winners": 0}
    dips = df["path"].apply(lambda p: lowest_before_target(p, up))
    w = df.assign(dip=dips).dropna(subset=["dip"])
    if w.empty:
        return {"n_winners": 0}
    out = {"n_winners": len(w), "share_dip": _num((w["dip"] <= -dn).mean()), "dip_q": {f"q{int(q * 100)}": _num(w["dip"].quantile(q)) for q in Q}}
    by = []
    for g, part in w.groupby(w["stage"].fillna("(none)")):
        by.append({"group": g, "n": len(part), "share_dip": _num((part["dip"] <= -dn).mean()), "median_dip": _num(part["dip"].median())})
    out["by_stage"] = sorted(by, key=lambda x: -x["n"])
    return out


# ----------------------------------------------------------------------------- suggested widths
def widths(df: pd.DataFrame, cfg: dict) -> dict:
    """Per lane and per stage: a target width (the `target_q` quantile of the best gain) and a stop width (the `stop_q` quantile of the
    dip before the best point among the paths that reached the target), with the 25th / 50th / 75th percentiles beside them."""
    w = cfg["widths"]
    mn = int(w["min_n"])
    tq, sq = float(w["target_q"]), float(w["stop_q"])
    up = cfg["path"]["win_up"] / 100

    def one(part: pd.DataFrame) -> dict:
        n = len(part)
        out = {"n": n, "thin": n < mn}
        if n == 0:
            return out
        bg = part["best_gain"].astype(float)
        dips = part["path"].apply(lambda p: lowest_before_target(p, up)).dropna()
        out["best_gain"] = {f"q{int(q * 100)}": _num(bg.quantile(q)) for q in Q}
        out["worst_drop"] = {f"q{int(q * 100)}": _num(part["worst_drop"].astype(float).quantile(q)) for q in Q}
        out["target"] = _num(bg.quantile(tq))
        out["stop"] = _num(-dips.quantile(1 - sq)) if len(dips) else None  # a deep dip is a negative number: the stop must clear sq of them
        out["n_reached"] = len(dips)
        return out

    res = {"lane": {}, "stage": {}, "all": one(df)}
    d = _explode(df, "lanes")
    for g, part in d.groupby("group", dropna=True):
        res["lane"][str(g)] = one(part)
    for g, part in df.groupby(df["stage"].fillna("(none)")):
        res["stage"][str(g)] = one(part)
    res["lane_stage"] = {}
    for (lane, stg), part in d.assign(stg=d["stage"].fillna("(none)")).groupby(["group", "stg"], dropna=True):
        res["lane_stage"][f"{lane}|{stg}"] = one(part)
    return res


def stage_thresholds(df: pd.DataFrame, cfg: dict, current: dict | None = None) -> dict:
    """Where the 5-day return before entry stops paying: the win rate by `ret5` bin against the whole cohort's. The suggestion for
    `late_ret5` is the lowest bin edge from which every higher bin is below the cohort rate by `margin` (with enough rows)."""
    base = df["win"].astype(float).mean() if len(df) else None
    rows = groups(df, "ret5", cfg)
    out = {"base_win_rate": _num(base), "bins": rows, "current_late_ret5": (current or {}).get("late_ret5"), "suggested_late_ret5": None}
    if base is None:
        return out
    margin = float(cfg["meta"]["margin"])
    edges = cfg["report"]["ret5_bins"]
    lab = [f"{a:+.0%}-{b:+.0%}" for a, b in pairwise(edges)]
    by = {r["group"]: r for r in rows}
    sug = None
    for i in range(len(lab) - 1, -1, -1):  # walk down from the top bin while the bins stay worse than the base rate
        r = by.get(lab[i])
        if r is None or r["thin"] or r.get("win_rate") is None or r["win_rate"] > base - margin:
            break
        sug = edges[i]
    out["suggested_late_ret5"] = sug
    return out


# ----------------------------------------------------------------------------- calibration
def calibration_table(p, y, bins: int) -> list[dict]:
    """Predicted chance (mean p) against the observed win rate, in `bins` equal-count bins of p."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return []
    order = np.argsort(p, kind="stable")
    out = []
    for chunk in np.array_split(order, min(bins, len(p))):
        if len(chunk):
            out.append({"n": len(chunk), "predicted": float(p[chunk].mean()), "observed": float(y[chunk].mean())})
    return out


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def isotonic_fit(p, y):
    """Pool-adjacent-violators: the monotone non-decreasing fit of y on p, as (x, y) knots (block means). Pure numpy: the server has no scikit-learn."""
    order = np.argsort(np.asarray(p, float), kind="stable")
    xs, ys = np.asarray(p, float)[order], np.asarray(y, float)[order]
    blocks: list[list[float]] = []  # [sum_y, sum_x, n]
    for x, v in zip(xs, ys, strict=True):
        blocks.append([float(v), float(x), 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][2] >= blocks[-1][0] / blocks[-1][2]:
            top = blocks.pop()
            blocks[-1] = [blocks[-1][0] + top[0], blocks[-1][1] + top[1], blocks[-1][2] + top[2]]
    return np.array([b[1] / b[2] for b in blocks]), np.array([min(1.0, max(0.0, b[0] / b[2])) for b in blocks])


def platt_fit(z, y, iters: int = 50) -> tuple[float, float]:
    """Logistic regression of y on one feature z (intercept a, slope b) by Newton's method, with a tiny ridge on the slope. Pure numpy."""
    z, y = np.asarray(z, float), np.asarray(y, float)
    a, b = 0.0, 1.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a + b * z)))
        w = np.clip(q * (1 - q), 1e-9, None)
        g = np.array([np.sum(q - y), np.sum((q - y) * z) + 1e-6 * b])
        H = np.array([[np.sum(w), np.sum(w * z)], [np.sum(w * z), np.sum(w * z * z) + 1e-6]])
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)


def fit_calibrator(p, y, method: str):
    """A function p -> calibrated p, fitted on (p, y). Isotonic (monotone, flat outside the data) or Platt (logistic on the logit of p)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if method == "isotonic":
        xs, ys = isotonic_fit(p, y)
        return lambda x: np.interp(np.asarray(x, float), xs, ys)
    if method == "platt":
        eps = 1e-4

        def z(a):
            a = np.clip(np.asarray(a, float), eps, 1 - eps)
            return np.log(a / (1 - a))

        a, b = platt_fit(z(p), y)
        return lambda x: 1 / (1 + np.exp(-(a + b * z(x))))
    raise ValueError(f"unknown calibration method {method}")


def time_split(df: pd.DataFrame, train_share: float, purge_sessions: int) -> tuple[pd.DataFrame, pd.DataFrame, dt.date | None]:
    """Older entry days train, newer ones check. The last `purge_sessions` entry sessions before the split are dropped from the training set:
    their windows run into the check period."""
    days = sorted(df["entry_day"].unique())
    if len(days) < 2:
        return df.iloc[0:0], df.iloc[0:0], None
    cut = days[max(1, int(len(days) * train_share))] if int(len(days) * train_share) < len(days) else days[-1]
    cut_d = pd.Timestamp(cut)
    train = df[df["entry_day"] < cut_d]
    edge = np.busday_offset(cut_d.date(), -purge_sessions, roll="backward")
    train = train[train["entry_day"] < pd.Timestamp(edge)]
    return train, df[df["entry_day"] >= cut_d], cut_d.date()


def label_of(df: pd.DataFrame, which: str) -> pd.Series:
    return df["touch_up10"].astype(float) if which == "touch10" else df["win"].astype(float)


def calibration(df: pd.DataFrame, cfg: dict) -> dict:
    """Is the models' predicted chance honest? Observed against predicted on all rows (the chart), and a recalibration fitted on the older cohorts
    and scored on the newer ones. Proposal only: it is worth proposing when the newer cohorts' Brier score improves by `min_gain`."""
    c = cfg["calibration"]
    d = df[(df["kind"] == "cohort") & df["p_mean"].notna()]
    out = {"method": c["method"], "label": c["label"], "n": len(d), "status": "too_few", "table": [], "proposal": None}
    if len(d) < int(c["min_rows"]):
        out["note"] = f"{len(d)} completed rows with a stored score; {c['min_rows']} needed"
        return out
    y = label_of(d, c["label"])
    out["table"] = calibration_table(d["p_mean"], y, int(c["bins"]))
    out["base_rate"] = _num(y.mean())
    train, test, cut = time_split(d, float(c["train_share"]), int(c["purge_sessions"]))
    if len(train) < int(c["min_rows"]) // 2 or len(test) < int(c["min_rows"]) // 4:
        out["status"] = "too_few"
        out["note"] = "not enough rows on one side of the time split"
        return out
    f = fit_calibrator(train["p_mean"], label_of(train, c["label"]), c["method"])
    yt = label_of(test, c["label"])
    before, after = brier(test["p_mean"], yt), brier(np.clip(f(test["p_mean"]), 0, 1), yt)
    out |= {"split": str(cut), "n_train": len(train), "n_test": len(test), "brier_before": before, "brier_after": after, "gain": before - after}
    out["table_test"] = {"raw": calibration_table(test["p_mean"], yt, int(c["bins"])), "calibrated": calibration_table(f(test["p_mean"]), yt, int(c["bins"]))}
    if before - after >= float(c["min_gain"]):
        grid = np.linspace(float(d["p_mean"].min()), float(d["p_mean"].max()), 41)
        out["status"] = "proposal"
        out["proposal"] = {"method": c["method"], "map": [[float(x), float(v)] for x, v in zip(grid, f(grid), strict=True)],
                           "text": f"Recalibrate the models' score ({c['method']}): the newer cohorts' Brier score {before:.4f} -> {after:.4f}. Not applied."}  # fmt: skip
    else:
        out["status"] = "no_gain"
    return out


# ----------------------------------------------------------------------------- the whole analysis
def partition_counts(df: pd.DataFrame) -> dict:
    """How the completed cohort rows split. Two independent splits, each of which adds up to `cohort`: by origin (history = backfilled, live = recorded the
    night it happened) and by freshness (fresh = no earlier row of the same stock within the gap, repeat = the rest). `matrix` is the origin x freshness grid,
    so any two of the page's rows can be reconciled. Fresh and history are NOT a split of each other: a backfilled row can be fresh."""
    coh = df[df["kind"] == "cohort"] if len(df) else df
    fr, hist = (coh["fresh"].astype(bool), coh["origin"] == "history") if len(coh) else (pd.Series(dtype=bool), pd.Series(dtype=bool))
    m = {f"{o}_{f}": int(((coh["origin"] == o) & (fr == (f == "fresh"))).sum()) if len(coh) else 0 for o in ("history", "live") for f in ("fresh", "repeat")}
    return {"cohort": len(coh), "fresh": int(fr.sum()), "repeat": int((~fr).sum()), "history": int(hist.sum()), "live": int((~hist).sum()), "matrix": m,
            "baseline": int((df["kind"] == "baseline").sum()) if len(df) else 0}  # fmt: skip


def baseline_compare(df: pd.DataFrame, cfg: dict) -> dict:
    """Every group of the summary table, from ONE frame of completed rows (cohort + baseline) so the groups reconcile. `cohort` = the headline set (fresh
    rows only when [report] fresh_only, else every row); `pool` and `top10` are cut from it; `all` = every completed cohort row; `repeats` = the rows a
    fresh-only headline leaves out; `history` / `live` = EVERY completed row of that origin (the backfilled rows only / the nightly rows only), each also
    given as `*_fresh` (its fresh rows). The random liquid stocks (`baseline`) are always whole."""
    mn = int(cfg["report"]["min_n"])
    coh, base = df[df["kind"] == "cohort"], df[df["kind"] == "baseline"]
    head = coh[coh["fresh"].astype(bool)] if cfg["report"]["fresh_only"] and len(coh) else coh
    fresh = coh["fresh"].astype(bool) if len(coh) else pd.Series(dtype=bool)
    out = {"cohort": summarize(head, mn), "baseline": summarize(base, mn), "all": summarize(coh, mn), "repeats": summarize(coh[~fresh] if len(coh) else coh, mn)}
    for name, sub in (("pool", head[head["in_pool"]]), ("top10", head[head["in_top10"]]), ("history", coh[coh["origin"] == "history"]), ("live", coh[coh["origin"] == "live"])):
        out[name] = summarize(sub, mn)
        if name in ("history", "live"):
            out[f"{name}_fresh"] = summarize(sub[sub["fresh"].astype(bool)], mn)
    return out


def analyse(df: pd.DataFrame, cfg: dict, stage_cfg: dict | None = None) -> dict:
    """The full result for one market from a frame of completed rows (pure: the tests call it with hand-made rows)."""
    rep = cfg["report"]
    coh = df[df["kind"] == "cohort"] if len(df) else df
    use = coh[coh["fresh"].astype(bool)] if rep["fresh_only"] and len(coh) else coh
    out = {"n_rows": len(df), "n_cohort": len(coh), "n_fresh": len(use), "fresh_only": bool(rep["fresh_only"]), "partition": partition_counts(df) if len(df) else None}
    if len(use) == 0:
        out["note"] = "no completed cohort rows yet"
        return out
    out["span"] = [str(use["entry_day"].min().date()), str(use["entry_day"].max().date())]
    out["dist"] = {dim: groups(use, dim, cfg) for dim in ("lane", "source", "stage", "eval_band", "score_band", "sector", "market")}
    out["baseline"] = baseline_compare(df, cfg)
    out["dip"] = dip_stats(use, cfg)
    out["widths"] = widths(use, cfg)
    out["stages"] = stage_thresholds(use, cfg, (stage_cfg or {}).get("stage"))
    out["calibration"] = calibration(coh, cfg)
    return out


def run(conn, market: str, cfg: dict) -> dict:
    """Analyse, run the meta model, store the result for the page and the verdict board. Returns a short summary."""
    from . import observe_champion, observe_meta, stage

    df = load_frame(conn, market)
    out = analyse(df, cfg, stage.load_config(market)) if len(df) else {"n_rows": 0, "note": "no completed rows yet"}
    out["meta"] = observe_meta.run(df, cfg) if len(df) else {"status": "too_few", "note": "no completed rows yet"}
    out["market"] = market
    pend = conn.execute("SELECT origin, count(*) FROM observation_cohorts WHERE market = %s AND kind = 'cohort' AND status = 'open' GROUP BY 1", (market,)).fetchall()
    out["pending"] = {o: int(n) for o, n in pend}  # rows still inside their 10 sessions: not in any number above
    try:
        out["champion"] = observe_champion.report(conn, market, cfg)
    except Exception:
        log.exception("champion report failed for %s", market)
        out["champion"] = None
    conn.execute("INSERT INTO observe_analysis (market, n_rows, result) VALUES (%s, %s, %s::jsonb)", (market, out.get("n_rows", 0), json.dumps(out, default=str)))
    conn.commit()
    return {"n_rows": out.get("n_rows", 0), "calibration": (out.get("calibration") or {}).get("status"), "meta": (out.get("meta") or {}).get("status"),
            "champion": ((out.get("champion") or {}).get("head2head") or {}).get("status")}


def latest(conn, market: str) -> dict | None:
    r = conn.execute("SELECT ran_at, result FROM observe_analysis WHERE market = %s ORDER BY ran_at DESC, id DESC LIMIT 1", (market,)).fetchone()
    return None if r is None else (r[1] | {"ran_at": r[0].isoformat(timespec="seconds")})
