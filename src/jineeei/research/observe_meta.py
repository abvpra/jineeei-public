"""The meta model: trained only on pool candidates, from their entry features. Two objectives (`[meta] objective`):
  returns (default, from 13 Nov 2026): regression + quantile models of the 2-week return (research/returns.py; ret10_x or ret10 as set in
            config/returns.toml), ranked by the predicted median (or median per spread); judged by rank correlation, deciles, the 10-90 coverage
            and the top-k basket's return after costs against the current ranking, the volatility baseline and random candidates.
  win       the earlier model: which candidates win (+10% before -5% within the watched sessions), a logistic model judged on win rate.
Walk-forward with a purge gap, so a training row never has a window that reaches into the held-out block.

It may only ever be a PROPOSAL: it has to beat the current ranking (ensemble percentile) and the volatility baseline (most volatile first)
on held-out entry days, by `margin` win rate with `confidence` of the paired bootstrap on its side, and even then nothing reorders the
Recommended list until the owner turns `[meta] approved` on in config/observe.toml AND the verdict has passed in several consecutive weekly
runs (research/observe_champion.py). This module only judges; it never reorders anything itself."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import returns

log = logging.getLogger(__name__)
ONEHOT_PREFIX = ("src_", "stage_")


def objective(cfg: dict) -> str:
    """"returns" (the 2-week return, default) or "win" (the earlier +10% before -5% label)."""
    o = cfg["meta"].get("objective", "returns")
    if o not in ("returns", "win"):
        raise ValueError(f"[meta] objective must be returns or win, not {o!r}")
    return o


def label_of(cfg: dict, rcfg: dict | None = None) -> str:
    """The label column the meta model learns: the configured return target, or `win`."""
    return "win" if objective(cfg) == "win" else returns.target_col(rcfg or returns.load_config())


def candidates(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None) -> pd.DataFrame:
    """The completed pool-candidate rows that carry the label."""
    if not len(df):
        return df
    lab = label_of(cfg, rcfg)
    if lab not in df:
        return df.head(0)
    return df[(df["kind"] == "cohort") & df["in_pool"].astype(bool) & df[lab].notna()]


def feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """The configured numeric features, plus (onehot) every 0/1 source and stage column found in the stored features."""
    m = cfg["meta"]
    keys = list(m["features"])
    if m.get("onehot", True):
        seen = sorted({k for f in df["features"] for k in (f or {}) if k.startswith(ONEHOT_PREFIX)})
        keys += seen
    return keys


def matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Rows x features from the stored `features` JSON (None -> NaN)."""
    return np.array([[(f or {}).get(c) if (f or {}).get(c) is not None else np.nan for c in cols] for f in df["features"]], dtype=float)


def make_model(kind: str):
    if kind == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, verbose=-1, random_state=0)  # fmt: skip
    return Logit()


class Logit:
    """L2-regularised logistic regression on median-filled, standardised inputs (Newton / IRLS). Pure numpy: the server has no scikit-learn.
    `fit(X, y)` and `predict_proba(X)` (columns: chance of 0, chance of 1) follow the usual convention; `coef_` are weights on standardised inputs."""

    def __init__(self, c: float = 0.5, iters: int = 60):
        self.lam, self.iters = 1.0 / c, iters

    def _z(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isnan(X), self.med, X)
        return (X - self.mu) / self.sd

    def fit(self, X: np.ndarray, y: np.ndarray) -> Logit:
        X = np.asarray(X, float)
        with np.errstate(all="ignore"):
            self.med = np.where(np.isnan(X).all(axis=0), 0.0, np.nanmedian(X, axis=0))
        Xf = np.where(np.isnan(X), self.med, X)
        self.mu, sd = Xf.mean(axis=0), Xf.std(axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        Z = (Xf - self.mu) / self.sd
        A = np.hstack([np.ones((len(Z), 1)), Z])
        w = np.zeros(A.shape[1])
        reg = self.lam * np.eye(A.shape[1])
        reg[0, 0] = 0.0  # the intercept is not shrunk
        y = np.asarray(y, float)
        for _ in range(self.iters):
            q = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            r = np.clip(q * (1 - q), 1e-6, None)
            step = np.linalg.solve(A.T @ (A * r[:, None]) + reg, A.T @ (q - y) + reg @ w)
            w = w - step
            if np.abs(step).max() < 1e-8:
                break
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1 / (1 + np.exp(-np.clip(self._z(np.asarray(X, float)) @ self.coef_ + self.intercept_, -30, 30)))
        return np.column_stack([1 - p, p])


def folds(days: list, k: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Time blocks (first day, last day) of the entry days, in order; block 0 is only ever training data. `k` held-out blocks follow it."""
    parts = np.array_split(np.arange(len(days)), k + 1)
    return [(days[p[0]], days[p[-1]]) for p in parts if len(p)]


def purge_edge(test_start: pd.Timestamp, purge_sessions: int) -> pd.Timestamp:
    """Training rows must have entered before this day: `purge_sessions` sessions ahead of the held-out block."""
    return pd.Timestamp(np.busday_offset(test_start.date(), -int(purge_sessions), roll="backward"))


def plan_folds(entry_days, m: dict) -> dict:
    """The walk-forward folds, fitted to the data: expanding window, row-balanced. Each held-out block is predicted by a model trained on every row
    that entered before the purge edge of the block's first day (`purge_sessions` sessions earlier), so the training set only grows.
    The first held-out day is the earliest one with at least `min_train_rows` rows behind its purge edge; the rows from there on are cut into up to
    `folds` consecutive blocks of about equal ROW counts (on day boundaries), none under `min_test_rows`. (The old plan cut the DAYS into equal
    blocks, so on a short history the purge gap left every block under `min_train_rows` and nothing was ever judged.)
    Returns {"folds": [{fold, test_from, test_to, train_before, n_train, n_test, n_purged}], "days", "rows", "first_day", "last_day", "purge_sessions",
    "min_train_rows", "min_test_rows", "max_folds", "reason"}; `reason` says why there are no folds, "" when there are."""
    ed = pd.Series(pd.to_datetime(pd.Series(list(entry_days)))).reset_index(drop=True)
    purge, min_train, min_test, kmax = int(m["purge_sessions"]), int(m["min_train_rows"]), int(m.get("min_test_rows", 40)), int(m["folds"])
    out = {"folds": [], "days": 0, "rows": len(ed), "first_day": None, "last_day": None, "purge_sessions": purge, "min_train_rows": min_train, "min_test_rows": min_test, "max_folds": kmax, "reason": ""}
    if ed.empty:
        out["reason"] = "no completed pool rows with the label yet"
        return out
    counts = ed.value_counts().sort_index()
    days = list(counts.index)
    out |= {"days": len(days), "first_day": str(days[0].date()), "last_day": str(days[-1].date())}

    def behind(d) -> int:
        return int((ed < purge_edge(d, purge)).sum())

    c = counts.to_numpy()
    rows_from = np.cumsum(c[::-1])[::-1]  # rows on or after each day
    t0 = next((i for i, d in enumerate(days) if behind(d) >= min_train and rows_from[i] >= min_test), None)
    if t0 is None:
        late = [i for i in range(len(days)) if rows_from[i] >= min_test]  # the latest first day that still leaves a testable block
        best = behind(days[late[-1]]) if late else 0
        out["reason"] = (f"{len(days)} entry days ({out['first_day']} to {out['last_day']}), {len(ed)} rows: a held-out block needs at least {min_test} rows, and its training rows must have "
                         f"entered {purge} sessions before it; at most {best} rows qualify, {min_train} needed. Fewer purge sessions, a lower min_train_rows in config/observe.toml [meta], or more completed history fixes it.")  # fmt: skip
        return out
    region = c[t0:]
    total = int(region.sum())
    for k in range(max(1, min(kmax, total // min_test)), 0, -1):
        cuts, acc, j = [], 0, 1
        for i, n in enumerate(region):  # close a block as soon as it holds its share of the rows
            acc += int(n)
            if acc >= total * j / k and j < k:
                cuts.append(i)
                j += 1
        edges = [-1, *cuts, len(region) - 1]
        blocks = [(t0 + edges[x] + 1, t0 + edges[x + 1]) for x in range(len(edges) - 1) if edges[x + 1] >= edges[x] + 1]
        if len(blocks) == k and all(int(region[a - t0 : b - t0 + 1].sum()) >= min_test for a, b in blocks):
            break
    for i, (a, b) in enumerate(blocks, 1):
        edge = purge_edge(days[a], purge)
        out["folds"].append({"fold": i, "test_from": str(days[a].date()), "test_to": str(days[b].date()), "train_before": str(edge.date()), "n_train": int((ed < edge).sum()),
                             "n_test": int(((ed >= days[a]) & (ed <= days[b])).sum()), "n_purged": int(((ed >= edge) & (ed < days[a])).sum())})  # fmt: skip
    return out


def legacy_folds(entry_days, m: dict) -> list[dict]:
    """What the old plan did (equal numbers of DAYS per block, block 0 train-only, the purge gap taken off every training set), with each block's sizes
    and whether it would have been skipped: the diagnosis of a page that said "no fold had enough training rows". Used by `observe --audit`."""
    ed = pd.Series(pd.to_datetime(pd.Series(list(entry_days)))).reset_index(drop=True)
    days = sorted(ed.unique())
    out = []
    for i, (a, b) in enumerate(folds([pd.Timestamp(d) for d in days], int(m["folds"]))):
        if i == 0:
            continue
        edge = purge_edge(a, int(m["purge_sessions"]))
        n_train, n_test = int((ed < edge).sum()), int(((ed >= a) & (ed <= b)).sum())
        out.append({"fold": i, "test_from": str(a.date()), "test_to": str(b.date()), "train_before": str(edge.date()), "n_train": n_train, "n_test": n_test,
                    "skipped": n_train < int(m["min_train_rows"]) or n_test == 0})  # fmt: skip
    return out


def walk_forward_win(df: pd.DataFrame, cfg: dict) -> dict:
    """Out-of-fold predictions for the pool candidates. Returns {"pred": DataFrame(id, entry_day, score, fold), "folds": [...], "cols": [...]}.
    Each block is predicted by a model trained only on rows that entered before `purge_edge(block start)`."""
    m = cfg["meta"]
    cand = df[(df["kind"] == "cohort") & df["in_pool"].astype(bool) & df["win"].notna()].sort_values(["entry_day", "symbol"]).reset_index(drop=True)
    cols = feature_columns(cand, cfg) if len(cand) else []
    out = {"pred": pd.DataFrame(columns=["id", "entry_day", "score", "fold"]), "folds": [], "cols": cols, "n": len(cand), "plan": plan_folds(cand["entry_day"], m)}
    if len(cand) < int(m["min_rows"]):
        return out
    X, y = matrix(cand, cols), cand["win"].astype(int).to_numpy()
    preds = []
    for info in out["plan"]["folds"]:
        i, a, b, edge = info["fold"], pd.Timestamp(info["test_from"]), pd.Timestamp(info["test_to"]), pd.Timestamp(info["train_before"])
        tr = (cand["entry_day"] < edge).to_numpy()
        te = ((cand["entry_day"] >= a) & (cand["entry_day"] <= b)).to_numpy()
        info = dict(info)
        if tr.sum() < int(m["min_train_rows"]) or len(set(y[tr])) < 2 or not te.any():
            info["skipped"] = True
            info["why"] = "the training rows hold only one outcome" if tr.sum() >= int(m["min_train_rows"]) else "too few training rows"
            out["folds"].append(info)
            continue
        model = make_model(m.get("model", "logistic")).fit(X[tr], y[tr])
        score = model.predict_proba(X[te])[:, 1]
        preds.append(pd.DataFrame({"id": cand.loc[te, "id"].to_numpy(), "entry_day": cand.loc[te, "entry_day"].to_numpy(), "score": score, "fold": i}))
        out["folds"].append(info)
    if preds:
        out["pred"] = pd.concat(preds, ignore_index=True)
    return out


def _rank_pct(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def compare_win(df: pd.DataFrame, pred: pd.DataFrame, cfg: dict) -> dict:
    """On each held-out entry day with enough candidates, the top `top_k` by (meta score | current ranking | volatility | everything): the mean win
    rate and day-10 return of each picking rule, over days, with a paired bootstrap of meta against each of the others."""
    m = cfg["meta"]
    k, min_rows = int(m["top_k"]), int(m["min_day_rows"])
    d = df.merge(pred[["id", "score"]], on="id")
    rows = []
    for day, g in d.groupby("entry_day"):
        if len(g) < max(min_rows, k + 1):
            continue
        g = g.copy()
        g["win"] = g["win"].astype(float)
        cur = g.assign(r=g["ensemble_pct"].fillna(-1.0), t=g["top_rank"].fillna(1e9)).sort_values(["r", "t", "symbol"], ascending=[False, True, True]).head(k)
        vol = g.assign(v=g["vol20"].fillna(-1.0)).sort_values(["v", "symbol"], ascending=[False, True]).head(k)
        met = g.sort_values(["score", "symbol"], ascending=[False, True]).head(k)
        rows.append({"day": day, "meta": met["win"].mean(), "current": cur["win"].mean(), "vol": vol["win"].mean(), "all": g["win"].mean(),
                     "meta_ret": met["ret_d10"].astype(float).mean(), "current_ret": cur["ret_d10"].astype(float).mean(), "vol_ret": vol["ret_d10"].astype(float).mean(),
                     "n": len(g)})  # fmt: skip
    out = {"days": len(rows), "top_k": k}
    if not rows:
        return out
    t = pd.DataFrame(rows)
    for c in ("meta", "current", "vol", "all"):
        out[f"win_{c}"] = float(t[c].mean())
    for c in ("meta", "current", "vol"):
        out[f"ret_{c}"] = float(t[f"{c}_ret"].mean())
    rng = np.random.default_rng(0)
    reps = int(m["reps"])
    idx = rng.integers(0, len(t), size=(reps, len(t)))
    for other in ("current", "vol"):
        diff = (t["meta"] - t[other]).to_numpy()
        out[f"diff_{other}"] = float(diff.mean())
        out[f"on_side_{other}"] = float((diff[idx].mean(axis=1) > 0).mean())
    return out


def verdict_win(c: dict, cfg: dict) -> tuple[str, str]:
    """('passed' | 'failed' | 'too_few', why). Passed = it beat BOTH the current ranking and the volatility baseline by `margin` win rate and
    `confidence` of the bootstrap draws agree."""
    m = cfg["meta"]
    if c.get("days", 0) < int(m["min_days"]):
        return "too_few", f"{c.get('days', 0)} held-out entry days; {m['min_days']} needed"
    parts, ok = [], True
    for other, name in (("current", "the current ranking"), ("vol", "the volatility baseline")):
        d, side = c[f"diff_{other}"], c[f"on_side_{other}"]
        good = d >= float(m["margin"]) and side >= float(m["confidence"])
        ok = ok and good
        parts.append(f"{d:+.1%} vs {name} ({side:.0%} of draws)")
    return ("passed" if ok else "failed"), "; ".join(parts)


def final_fit_win(df: pd.DataFrame, cfg: dict) -> dict:
    """For the page only: the model fitted on all candidates, its inputs and weights (never used to reorder anything)."""
    cand = df[(df["kind"] == "cohort") & df["in_pool"].astype(bool) & df["win"].notna()]
    cols = feature_columns(cand, cfg)
    if cand["win"].nunique() < 2:
        return {}
    X, y = matrix(cand, cols), cand["win"].astype(int).to_numpy()
    mod = make_model(cfg["meta"].get("model", "logistic")).fit(X, y)
    w = mod.coef_ if isinstance(mod, Logit) else getattr(mod, "feature_importances_", np.zeros(len(cols)))
    top = sorted(zip(cols, w, strict=True), key=lambda x: -abs(x[1]))[:10]
    return {"inputs": cols, "top": [{"feature": c, "weight": float(v)} for c, v in top]}


def fit_scorer_win(df: pd.DataFrame, cfg: dict):
    """The model fitted on every completed pool candidate, for tonight's scores: (model, columns), or None when there are too few rows or one class."""
    cand = df[(df["kind"] == "cohort") & df["in_pool"].astype(bool) & df["win"].notna()] if len(df) else df
    if len(cand) < int(cfg["meta"]["min_rows"]) or cand["win"].nunique() < 2:
        return None
    cols = feature_columns(cand, cfg)
    return make_model(cfg["meta"].get("model", "logistic")).fit(matrix(cand, cols), cand["win"].astype(int).to_numpy()), cols


def score_features_win(scorer, feats: dict[str, dict]) -> dict[str, float]:
    """{symbol: chance of +10% before -5%} for stored-feature dicts; a column a stock lacks is missing (median-filled by the model)."""
    model, cols = scorer
    if not feats:
        return {}
    syms = list(feats)
    X = np.array([[(feats[s] or {}).get(c) if (feats[s] or {}).get(c) is not None else np.nan for c in cols] for s in syms], dtype=float)
    return {s: float(p) for s, p in zip(syms, model.predict_proba(X)[:, 1], strict=True)}


def not_judged_note(n: int, plan: dict, m: dict, label: str, folds: list | None = None) -> str:
    """Why no held-out predictions exist: too few rows, no fold that fits the data, or folds whose training set could not be fitted."""
    if n < int(m["min_rows"]):
        return f"{n} completed pool rows with a {label} label; {m['min_rows']} needed"
    if not plan.get("folds"):
        return f"{n} completed pool rows with a {label} label, but no fold fits them: {plan.get('reason')}"
    bad = "; ".join(f"fold {f['fold']}: {f.get('why')} ({f['n_train']} train / {f['n_test']} test rows)" for f in (folds or []) if f.get("skipped"))
    return f"{n} completed pool rows with a {label} label; {len(plan['folds'])} fold(s) planned but none could be trained: {bad}"


def run_win(df: pd.DataFrame, cfg: dict) -> dict:
    """The meta model's record: walk-forward predictions, the comparison, the verdict. A proposal at most: this function never reorders anything
    (research/observe_champion.py does that, behind the owner's approval and the weekly gate), so `reorders_recommended` here is always False."""
    m = cfg["meta"]
    wf = walk_forward(df, cfg)
    out = {"status": "too_few", "n_candidates": wf["n"], "approved": bool(m["approved"]), "reorders_recommended": False, "folds": wf["folds"],
           "model": m.get("model", "logistic"), "purge_sessions": int(m["purge_sessions"]), "plan": wf["plan"], "judged": False}  # fmt: skip
    if wf["pred"].empty:
        out["note"] = not_judged_note(wf["n"], wf["plan"], m, "win", wf["folds"])
        return out
    c = compare_win(df, wf["pred"], cfg)
    st, why = verdict_win(c, cfg)
    out |= {"status": st, "why": why, "compare": c, "held_out_from": str(wf["pred"]["entry_day"].min().date()), "fit": final_fit_win(df, cfg), "judged": st in ("passed", "failed")}
    if st == "passed":
        out["proposal"] = ("The meta-labeling model beat the current ranking and the volatility baseline on held-out entry days: " + why +
                           ". It can reorder Recommended only after you approve it (`jineeei observe --approve meta`, or approved = true in config/observe.toml [meta]). Not applied.")  # fmt: skip
    return out


# ----------------------------------------------------------------------------- the return objective (regression + quantile models)
def _model_kind(cfg: dict, rcfg: dict) -> str:
    """The cohort table is small (hundreds of rows): the numpy models by default; `[meta] returns_model = "lgbm"` for LightGBM."""
    return cfg["meta"].get("returns_model", "numpy")


def walk_forward_ret(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None) -> dict:
    """Out-of-fold predictions of the 2-week return for the pool candidates: {"pred": DataFrame(id, entry_day, score, q10, q50, q90, fold), "folds", "cols", "n"}.
    Each block is predicted by a model trained only on rows that entered before `purge_edge(block start)`."""
    rcfg = rcfg or returns.load_config()
    m, lab = cfg["meta"], label_of(cfg, rcfg)
    cand = candidates(df, cfg, rcfg)
    cand = cand.sort_values(["entry_day", "symbol"]).reset_index(drop=True) if len(cand) else cand
    cols = feature_columns(cand, cfg) if len(cand) else []
    out = {"pred": pd.DataFrame(columns=["id", "entry_day", "score", "q10", "q50", "q90", "fold"]), "folds": [], "cols": cols, "n": len(cand), "plan": plan_folds(cand["entry_day"], m)}
    if len(cand) < int(m["min_rows"]):
        return out
    X, y = matrix(cand, cols), cand[lab].astype(float).to_numpy()
    lo, hi = returns.lo_hi(rcfg)
    preds = []
    for info in out["plan"]["folds"]:
        i, a, b, edge = info["fold"], pd.Timestamp(info["test_from"]), pd.Timestamp(info["test_to"]), pd.Timestamp(info["train_before"])
        tr = (cand["entry_day"] < edge).to_numpy()
        te = ((cand["entry_day"] >= a) & (cand["entry_day"] <= b)).to_numpy()
        info = dict(info)
        if tr.sum() < int(m["min_train_rows"]) or np.nanstd(y[tr]) < 1e-12 or not te.any():
            info["skipped"] = True
            info["why"] = "the training labels do not vary" if tr.sum() >= int(m["min_train_rows"]) else "too few training rows"
            out["folds"].append(info)
            continue
        model = returns.ReturnModel(rcfg, _model_kind(cfg, rcfg)).fit(X[tr], y[tr])
        q = model.predict(X[te])
        preds.append(pd.DataFrame({"id": cand.loc[te, "id"].to_numpy(), "entry_day": cand.loc[te, "entry_day"].to_numpy(), "score": returns.rank_score(q, rcfg),
                                   "q10": q[lo], "q50": q["q50"], "q90": q[hi], "fold": i}))  # fmt: skip
        out["folds"].append(info)
    if preds:
        out["pred"] = pd.concat(preds, ignore_index=True)
    return out


def compare_ret(df: pd.DataFrame, pred: pd.DataFrame, cfg: dict, rcfg: dict | None = None) -> dict:
    """The held-out predictions judged by research/returns.py: per-day rank correlation, deciles, the 10-90 coverage and the top-`top_k` basket's
    return after costs against random pool candidates, the volatility baseline (highest vol20) and the current ranking (ensemble percentile),
    over the held-out entry days; plus the random liquid stocks of the same days (the cohort's baseline rows) as a reference."""
    rcfg = rcfg or returns.load_config()
    m, lab = cfg["meta"], label_of(cfg, rcfg)
    d = df.merge(pred[["id", "score", "q10", "q50", "q90"]], on="id").rename(columns={"entry_day": "as_of"})
    d["vol_rule"] = d["vol20"].astype(float)
    d["current"] = d["ensemble_pct"].astype(float)
    d["ret10"] = d["ret10"].astype(float)
    d[lab] = d[lab].astype(float)
    jcfg = {**rcfg, "judge": {**rcfg["judge"], "reps": int(m["reps"]), "confidence": float(m["confidence"])}, "walk": {**rcfg["walk"], "min_ic_rows": int(m["min_day_rows"])}}
    res = returns.judge(d, jcfg, ret="ret10", y=lab, k=int(m["top_k"]), step=1, min_weeks=int(m["min_days"]), baselines={"volatility": "vol_rule", "current": "current"},
                        min_rows=max(int(m["min_day_rows"]), int(m["top_k"]) + 1))  # fmt: skip
    days = sorted(d["as_of"].unique())
    base = df[(df["kind"] == "baseline") & df["ret10"].notna() & df["entry_day"].isin(days)]
    res["liquid_baseline"] = None
    if len(base):
        by_day = base.groupby("entry_day")["ret10"].mean()
        res["liquid_baseline"] = {"days": len(by_day), "mean": returns._num(by_day.mean()), "median": returns._num(by_day.median())}
    res["days"] = res["model"]["weeks"]
    return res


def verdict_ret(c: dict, cfg: dict) -> tuple[str, str]:
    """('passed' | 'failed' | 'too_few', why): research/returns.judge's verdict (beats the volatility baseline and random candidates on the basket
    mean AND median, with the bootstrap's confidence)."""
    return c.get("status", "too_few"), c.get("why", "")


def final_fit_ret(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None) -> dict:
    """For the page only: the median model's inputs and the largest weights (on standardised inputs; numpy models only)."""
    rcfg = rcfg or returns.load_config()
    cand = candidates(df, cfg, rcfg)
    if len(cand) < 30:
        return {}
    cols = feature_columns(cand, cfg)
    lab = label_of(cfg, rcfg)
    model = returns.ReturnModel(rcfg, _model_kind(cfg, rcfg)).fit(matrix(cand, cols), cand[lab].astype(float).to_numpy())
    mid = model.q[model.qs.index(0.5)] if 0.5 in model.qs else model.q[len(model.q) // 2]
    w = getattr(mid, "w", None)
    if w is None:
        return {"inputs": cols}
    top = sorted(zip(cols, w[1:], strict=True), key=lambda x: -abs(x[1]))[:10]
    return {"inputs": cols, "top": [{"feature": c, "weight": float(v)} for c, v in top]}


def fit_scorer_ret(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None):
    """The return model fitted on every completed pool candidate: (model, columns, rcfg), or None when there are too few rows."""
    rcfg = rcfg or returns.load_config()
    cand = candidates(df, cfg, rcfg)
    if len(cand) < int(cfg["meta"]["min_rows"]):
        return None
    lab = label_of(cfg, rcfg)
    y = cand[lab].astype(float).to_numpy()
    if np.nanstd(y) < 1e-12:
        return None
    cols = feature_columns(cand, cfg)
    return returns.ReturnModel(rcfg, _model_kind(cfg, rcfg)).fit(matrix(cand, cols), y), cols, rcfg


def score_features_ret(scorer, feats: dict[str, dict]) -> dict[str, float]:
    """{symbol: ranking score} (the predicted median, or median per spread) for stored-feature dicts."""
    model, cols, rcfg = scorer
    if not feats:
        return {}
    syms = list(feats)
    X = np.array([[(feats[s] or {}).get(c) if (feats[s] or {}).get(c) is not None else np.nan for c in cols] for s in syms], dtype=float)
    return {s: float(v) for s, v in zip(syms, returns.rank_score(model.predict(X), rcfg), strict=True)}


def run_ret(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None) -> dict:
    """The return-objective meta model's record: walk-forward predictions, the judgement, the verdict. A proposal at most (never reorders anything)."""
    rcfg = rcfg or returns.load_config()
    m = cfg["meta"]
    wf = walk_forward_ret(df, cfg, rcfg)
    out = {"status": "too_few", "objective": "returns", "target": label_of(cfg, rcfg), "n_candidates": wf["n"], "approved": bool(m["approved"]), "reorders_recommended": False,
           "folds": wf["folds"], "model": f"{_model_kind(cfg, rcfg)} regression + quantiles", "rank_by": rcfg["models"]["rank_by"], "purge_sessions": int(m["purge_sessions"]),
           "plan": wf["plan"], "judged": False}  # fmt: skip
    if wf["pred"].empty:
        out["note"] = not_judged_note(wf["n"], wf["plan"], m, out["target"], wf["folds"])
        return out
    c = compare_ret(df, wf["pred"], cfg, rcfg)
    st, why = verdict_ret(c, cfg)
    out |= {"status": st, "why": why, "compare": c, "days": c["days"], "held_out_from": str(wf["pred"]["entry_day"].min().date()), "fit": final_fit_ret(df, cfg, rcfg),
            "judged": st in ("passed", "failed")}  # fmt: skip
    if st == "passed":
        out["proposal"] = ("The return model beat the volatility baseline and random candidates on the top-basket mean and median return after costs on held-out entry days: " + why +
                           ". It can reorder Recommended only after you approve it (`jineeei observe --approve meta`, or approved = true in config/observe.toml [meta]). Not applied.")  # fmt: skip
    return out


# ----------------------------------------------------------------------------- dispatch on the objective
compare, verdict, final_fit = compare_win, verdict_win, final_fit_win  # the win-label model's pieces keep their original names
def walk_forward(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None) -> dict:
    return walk_forward_win(df, cfg) if objective(cfg) == "win" else walk_forward_ret(df, cfg, rcfg)


def fit_scorer(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None):
    return fit_scorer_win(df, cfg) if objective(cfg) == "win" else fit_scorer_ret(df, cfg, rcfg)


def score_features(scorer, feats: dict[str, dict]) -> dict[str, float]:
    return score_features_ret(scorer, feats) if len(scorer) == 3 else score_features_win(scorer, feats)


def run(df: pd.DataFrame, cfg: dict, rcfg: dict | None = None) -> dict:
    return run_win(df, cfg) if objective(cfg) == "win" else run_ret(df, cfg, rcfg)
