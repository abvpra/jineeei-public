"""The mover model (ML plan 2a-4, hub plan phase C): "Before the rally".

Can a model pick, from what is known at a close, the stocks that go on to touch +10% before -4% (next open, daily
closes) within 10 sessions (5 later)? Recipes `mover_in_10`, `mover_us_10` (then `_5`). Train and judge on the wide
`mover_daily` universe (India IN_MOVER, US US_MOVER), one session a week, on the existing `pool_eval` walk-forward:

  * expanding window, a calendar month at a time, models trained only on sessions whose outcome was already known
    (purge gap = the horizon); the final 6 months are held out: nothing is chosen on them, the gate reads them once;
  * logistic regression and LightGBM (fixed, conservative settings, class weighting, early stopping on the last part
    of the training window);
  * baselines on the same weeks: random, momentum (12-1), volatility only, Marks (liquid stocks only);
  * the weekly top-5 basket judged against the luck band: hit rate, lift on the base rate, average trade after costs;
  * entry days that were locked at the upper circuit cannot be bought and count as no trade (reported);
  * by calendar year and by market state, calibration, and the drivers of every pick (`pred_contrib`).

The gate (`gate`): the model chosen on the earlier months must, on the held-out months, sit above the luck band, pay
after costs and beat momentum, volatility-only and (where it exists) Marks. Passing the gate does not switch anything
on: the lane stays "experimental" in Recommended until the owner sets the recipe true under `[approved]` in
`config/mover_model.toml` (plan 2a-5). Inputs: price and volume build-up, delivery change, results flags, regime. No
news features (too few labelled items after the model's cutoff), no Nowcast flag and no listing columns yet.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
import tomllib

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import data, mover_features, paper, pool_eval, regime, returns, signals
from .movers import COSTS

log = logging.getLogger(__name__)
DROP = {"eligible", "hist_n", "news_n5", "news_pos5", "news_neg5", "price"}
FEATURES = [c for c in mover_features.FEATURE_COLS if c not in DROP] + ["lprice"]
INPUT_COLS = [*FEATURES, *regime.COLS]
WALK_REUSE_DAYS = 7
STEP = pool_eval.STEP
LABEL = {
    "ret1": "Today's return", "ret3": "3-day return", "ret5": "Last week's return", "ret20": "Last month's return",
    "gap": "Today's opening gap", "mom12_1": "12-1 momentum", "near_high": "Close ÷ 52-week high",
    "breakout": "Closed at a 52-week high", "dist20": "Vs the 20-day high", "dist55": "Vs the 55-day high",
    "dist252": "Vs the 252-day high", "days_since_hi": "Sessions since the 52-week high",
    "first_above200": "First close above the 200-day average", "ma200_dist": "Vs the 200-day average",
    "bbw_pct": "Bollinger squeeze (percentile)", "vol5_60": "5-day vs 60-day volatility", "volat": "Volatility",
    "vol_ratio": "Volume vs average (today)", "vol_ratio3": "Volume vs average (3 days)",
    "vol_ratio5": "Volume last week", "turn_ratio": "Turnover vs average", "turn_ratio3": "Turnover (3 days)",
    "deliv_change": "Delivery % change", "turn20": "Traded value (log)", "turn_rank": "Traded value rank",
    "circ20": "Upper circuits in 20 days", "locked_today": "At the upper circuit today", "excess5": "Week vs the market",
    "sector5": "Sector's week", "days_to_event": "Days to results", "days_since_event": "Days since results",
    "event_soon": "Event in 5 sessions", "event_recent": "Event in 3 sessions", "results_ahead": "Results in 5-10 sessions",
    "results_react": "Last results reaction", "results_react_vol": "Volume on the reaction",
    "results_since": "Sessions since results", "since_react": "Vs the reaction-day close", "lprice": "Price (log)",
    **{c: f"Market: {c}" for c in regime.COLS},
}  # fmt: skip


def load_config() -> dict:
    with open(CONFIG_DIR / "mover_model.toml", "rb") as f:
        return tomllib.load(f)


def recipe_of(market: str, horizon: int) -> str:
    return f"mover_{market.lower()}_{horizon}"


def approved(cfg: dict, recipe: str) -> bool:
    return bool(cfg.get("approved", {}).get(recipe, False))


# ----------------------------------------------------------------------------- models


class MoverLgbm(pool_eval.Lgbm):
    """LightGBM with the plan's fixed settings: class weighting, early stopping on the last part of the (time-ordered)
    training window, and probabilities put back on the real base rate so they can be read as chances."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.p = {"objective": "binary", "num_leaves": cfg["leaves"], "learning_rate": cfg["lr"],
                  "min_data_in_leaf": cfg["min_leaf"], "feature_fraction": cfg["feature_fraction"],
                  "bagging_fraction": cfg["bagging_fraction"], "bagging_freq": 1, "lambda_l2": 10.0,
                  "verbose": -1, "num_threads": 4, "seed": 7}  # fmt: skip

    def fit(self, X: np.ndarray, y: np.ndarray):
        import lightgbm as lgb

        pos = max(float(y.sum()), 1.0)
        self.spw = max((len(y) - pos) / pos, 1.0)
        cut = int(len(y) * (1 - self.cfg["valid_share"]))
        params = {**self.p, "scale_pos_weight": self.spw}
        tr = lgb.Dataset(X[:cut], label=y[:cut], free_raw_data=True)
        va = lgb.Dataset(X[cut:], label=y[cut:], reference=tr)
        self.b = lgb.train(params, tr, num_boost_round=self.cfg["rounds"], valid_sets=[va],
                           callbacks=[lgb.early_stopping(self.cfg["early_stop"], verbose=False)])  # fmt: skip
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(self.b.predict(X, num_iteration=self.b.best_iteration or None), 1e-9, 1 - 1e-9)
        odds = p / (1 - p) / self.spw  # undo the class weight
        return odds / (1 + odds)

    def explain(self, X: np.ndarray) -> np.ndarray:
        return self.b.predict(X, num_iteration=self.b.best_iteration or None, pred_contrib=True)[:, :-1]


def factories(cfg: dict) -> dict:
    out = {"logistic": lambda: pool_eval.Logit()}
    if pool_eval.lightgbm_available():
        out["lgbm"] = lambda: MoverLgbm(cfg["lgbm"])
    return out


# ----------------------------------------------------------------------------- the table


PURGE_EXTRA = 1  # the entry is the NEXT open, so a label needs `horizon + 1` later sessions


def load_table(conn, market: str, horizon: int, years: int, step: int = STEP, as_of: dt.date | None = None) -> pd.DataFrame:
    """Eligible `mover_daily` rows (one session in `step`), regime joined, the label as `hit` / `net`, and the
    marks score for the Marks baseline. Entry days that were locked at the upper circuit count as no trade.
    `as_of` rebuilds the table as it stood at that day's close: later sessions are dropped and the rows whose label
    needed prices after it are left unlabelled (purged), so nothing from the future leaks into a past scoring."""
    top = as_of or dt.date.today()
    cut = (top - dt.timedelta(days=365 * years)).isoformat()
    days = data.query("SELECT DISTINCT as_of FROM mover_daily WHERE market = %(m)s AND as_of >= %(s)s AND as_of <= %(t)s ORDER BY 1",
                      {"m": market, "s": cut, "t": top}, conn)["as_of"]
    if days.empty:
        return pd.DataFrame()
    purged = set(days.iloc[-(max(horizon, 10) + PURGE_EXTRA) :]) if as_of else set()
    keep = list(days.iloc[::-step][::-1])  # every step-th session, counting back from the latest
    if as_of and days.iloc[-1] not in keep:
        keep.append(days.iloc[-1])
    cols = ", ".join(["as_of", "symbol", "close", "price", *[c for c in mover_features.FEATURE_COLS if c != "price"],
                      f"touch10_{horizon}", f"trade10_{horizon}", "next_locked"])
    cols = ", ".join(dict.fromkeys(cols.split(", ")))
    df = data.query(f"SELECT {cols} FROM mover_daily WHERE market = %(m)s AND as_of = ANY(%(d)s) AND eligible = 1",
                    {"m": market, "d": keep}, conn)
    if df.empty:
        return df
    df["as_of"] = pd.to_datetime(df["as_of"])
    reg = data.query(f"SELECT as_of, {', '.join(regime.COLS)} FROM regime_daily WHERE market = %(m)s", {"m": market}, conn)
    reg["as_of"] = pd.to_datetime(reg["as_of"])
    df = df.merge(reg, on="as_of", how="left")
    mk = data.query("SELECT as_of, symbol, marks_total FROM features_daily WHERE market = %(m)s AND as_of = ANY(%(d)s)",
                    {"m": market, "d": keep}, conn)
    mk["as_of"] = pd.to_datetime(mk["as_of"])
    df = df.merge(mk, on=["as_of", "symbol"], how="left")
    df["lprice"] = np.log(pd.to_numeric(df["price"], errors="coerce").where(lambda s: s > 0))
    for c in ["close", *INPUT_COLS, "marks_total", f"touch10_{horizon}", f"trade10_{horizon}", "next_locked"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    t, tr = df[f"touch10_{horizon}"], df[f"trade10_{horizon}"]
    cost = COSTS.get(market, 0.002)
    locked = df["next_locked"].fillna(0) == 1
    df["hit"] = np.where(t.notna(), (t == 1).astype(float), np.nan)
    df["net"] = np.where(tr.notna(), tr - cost, np.nan)
    df["locked_entry"] = locked & df["hit"].notna()
    df.loc[df["locked_entry"], ["hit", "net"]] = 0.0  # cannot be bought: cash, not a loss
    if purged:  # point in time: these rows' labels were measured with prices after `as_of`
        gone = df["as_of"].dt.date.isin({pd.Timestamp(d).date() for d in purged})
        df.loc[gone, ["hit", "net", f"touch10_{horizon}", f"trade10_{horizon}"]] = np.nan
        df.loc[gone, "locked_entry"] = False
    return df.drop(columns=["price"])


# ----------------------------------------------------------------------------- judging


def _calibration(test: pd.DataFrame, col: str, bins: int = 10) -> list[dict]:
    d = test.dropna(subset=[col, "hit"])
    if len(d) < bins * 20:
        return []
    q = pd.qcut(d[col], bins, duplicates="drop")
    g = d.groupby(q, observed=True).agg(p=(col, "mean"), hit=("hit", "mean"), n=("hit", "size"))
    return [{"p": float(r.p), "hit": float(r.hit), "n": int(r.n)} for r in g.itertuples()]


def _split(test: pd.DataFrame, months: int) -> tuple[pd.Timestamp | None, pd.DataFrame, pd.DataFrame]:
    """(first held-out day, development rows, held-out rows): the last `months` calendar months of the test frame."""
    ms = sorted({(d.year, d.month) for d in pd.DatetimeIndex(test["as_of"].unique())})
    if len(ms) <= months + 3:
        return None, test, test.head(0)
    y, m = ms[-months]
    cut = pd.Timestamp(y, m, 1)
    return cut, test[test["as_of"] < cut], test[test["as_of"] >= cut]


def _verdicts(df: pd.DataFrame, score: str) -> dict:
    return pool_eval.judge(df, score, pool_eval.TOP_K, step=1) if not df.empty else {"weeks": 0, "verdict": "no weeks"}


def evaluate(table: pd.DataFrame, horizon: int, cfg: dict, facts: dict | None = None) -> tuple[dict, pd.DataFrame]:
    """(the record, the out-of-sample test frame). The record is JSON-safe and holds no secrets from the held-out part:
    the model is chosen on the development months only."""
    facts = facts or factories(cfg)
    gap = int(np.ceil((horizon + 1) / STEP)) + 1  # table rows are a week apart
    test, folds = pool_eval.walk_forward(table, facts, cfg["test_months"], cols=INPUT_COLS, horizon=gap,
                                         min_train_days=cfg["min_train_weeks"], max_rows=cfg["max_train_rows"])  # fmt: skip
    if test.empty:
        return {"ok": False, "reason": "not enough labelled weeks yet: mover_daily needs about a year of labelled sessions "
                "(jineeei mover-features, then jineeei universe --universe IN_MOVER / US_MOVER --from <date>)",
                "folds": folds}, test  # fmt: skip
    names = list(facts)
    test["ensemble"] = pool_eval.ensemble_scores(test, names)
    test["random"] = np.random.default_rng(5).random(len(test))
    cut, dev, hold = _split(test, cfg["held_out_months"])
    scores = {n: n for n in [*names, "ensemble"]}
    base = {"random": "random", "momentum": "mom12_1", "volatility": "volat", "marks": "marks_total"}
    out: dict = {"ok": True, "folds": folds, "horizon": horizon, "held_out_from": None if cut is None else cut.date().isoformat(),
                 "from": test["as_of"].min().date().isoformat(), "to": test["as_of"].max().date().isoformat(),
                 "base_hit": float(test["hit"].mean()), "locked_skipped": int(test["locked_entry"].sum()),
                 "models": {}, "baselines": {}}  # fmt: skip
    for label, col in scores.items():
        out["models"][label] = {"dev": _verdicts(dev, col), "hold": _verdicts(hold, col), "all": _verdicts(test, col)}
    for label, col in base.items():
        if col in test and test[col].notna().any():
            out["baselines"][label] = {"dev": _verdicts(dev, col), "hold": _verdicts(hold, col), "all": _verdicts(test, col)}
    out["best"] = choose_model(out, names)
    best = out["best"]
    if best:
        col = best
        out["by_year"] = {str(y): _verdicts(g, col) for y, g in test.groupby(test["as_of"].dt.year) if g["as_of"].nunique() >= 8}
        if "idx_ma50" in test:
            up = test["idx_ma50"] > 0
            out["by_state"] = {"market above its 50-day average": _verdicts(test[up], col),
                               "market below its 50-day average": _verdicts(test[~up & test["idx_ma50"].notna()], col)}  # fmt: skip
        cal_col = "logistic" if "logistic" in test else best
        out["calibration"] = {"model": cal_col, "bins": _calibration(test, cal_col)}
    out["gate"] = gate(out, cfg)
    return out, test


def choose_model(rec: dict, names: list[str]) -> str | None:
    """The best model on the DEVELOPMENT months only (average trade after costs, needs the minimum weeks)."""
    ok = [(rec["models"][n]["dev"].get("net_mean"), n) for n in [*names, "ensemble"]
          if rec["models"][n]["dev"].get("net_mean") is not None and rec["models"][n]["dev"].get("weeks", 0) >= pool_eval.MIN_WEEKS]  # fmt: skip
    return max(ok)[1] if ok else None


def gate(rec: dict, cfg: dict) -> dict:
    """The held-out tests. Every test is reported; `passed` needs all that apply."""
    best = rec.get("best")
    if not best or not rec.get("held_out_from"):
        return {"passed": False, "checks": [], "reason": "no model could be chosen on the development months, or there are "
                "too few months to hold six out"}  # fmt: skip
    m = rec["models"][best]
    h, d = m["hold"], m["dev"]
    min_weeks = cfg["gate"]["min_weeks_held_out"]
    checks = [
        {"name": f"held-out weeks (needs {min_weeks})", "ok": h.get("weeks", 0) >= min_weeks, "value": h.get("weeks", 0)},
        {"name": "held out: above the luck band", "ok": h.get("verdict") == "above luck", "value": h.get("verdict")},
        {"name": "held out: pays after costs", "ok": bool(h.get("net_mean") is not None and h["net_mean"] > 0), "value": h.get("net_mean")},
        {"name": "development months: not below luck", "ok": d.get("verdict") != "below luck", "value": d.get("verdict")},
    ]
    for label, nice in (("momentum", "momentum"), ("volatility", "volatility only"), ("marks", "Marks")):
        b = rec["baselines"].get(label)
        if not b or b["hold"].get("hit_rate") is None:
            continue
        bh = b["hold"]
        beats = (h.get("hit_rate") is not None and h["hit_rate"] > bh["hit_rate"] and h.get("net_mean") is not None
                 and h["net_mean"] > (bh.get("net_mean") if bh.get("net_mean") is not None else -9))  # fmt: skip
        checks.append({"name": f"held out: beats {nice} (hit rate and trade)", "ok": bool(beats),
                       "value": {"model": h.get("hit_rate"), "baseline": bh["hit_rate"]}})  # fmt: skip
    return {"passed": all(c["ok"] for c in checks), "model": best, "checks": checks}


# ----------------------------------------------------------------------------- today's picks


def _drivers(model, X: np.ndarray, k: int = 5) -> list[list[tuple[str, float]]]:
    try:
        contrib = model.explain(X)
    except Exception:  # noqa: BLE001 - an explanation is optional
        return [[] for _ in range(len(X))]
    return [[(LABEL.get(INPUT_COLS[i], INPUT_COLS[i]), float(row[i])) for i in np.argsort(-np.abs(row))[:k]] for row in contrib]


def score_latest(conn, market: str, table: pd.DataFrame, facts: dict, best: str | None, n: int = 10,
                 as_of: dt.date | None = None) -> tuple[pd.Timestamp | None, list[dict], pd.DataFrame]:  # fmt: skip
    """Trains every model on all labelled rows and scores the latest session's eligible stocks. Returns (as_of, the top
    `n` picks with chance and drivers, the day's scores)."""
    last = data.query("SELECT max(as_of) AS d FROM mover_daily WHERE market = %(m)s AND as_of <= %(t)s",
                      {"m": market, "t": as_of or dt.date.max}, conn)["d"].iloc[0]
    if pd.isna(last):
        return None, [], pd.DataFrame()
    last_ts = pd.Timestamp(last)
    cols = ", ".join(["as_of", "symbol", "close", "price", *[c for c in mover_features.FEATURE_COLS if c != "price"]])
    cols = ", ".join(dict.fromkeys(cols.split(", ")))
    day = data.query(f"SELECT {cols} FROM mover_daily WHERE market = %(m)s AND as_of = %(d)s AND eligible = 1",
                     {"m": market, "d": last}, conn)
    if day.empty:
        return last_ts, [], day
    day["as_of"] = pd.to_datetime(day["as_of"])
    reg = data.query(f"SELECT as_of, {', '.join(regime.COLS)} FROM regime_daily WHERE market = %(m)s AND as_of = %(d)s",
                     {"m": market, "d": last}, conn)
    for c in regime.COLS:
        day[c] = float(reg[c].iloc[0]) if len(reg) and pd.notna(reg[c].iloc[0]) else np.nan
    day["lprice"] = np.log(pd.to_numeric(day["price"], errors="coerce").where(lambda s: s > 0))
    for c in ["close", *INPUT_COLS]:
        day[c] = pd.to_numeric(day[c], errors="coerce").astype("float32")
    lab = table.dropna(subset=["hit"])
    X, y = pool_eval._fit_data(lab, INPUT_COLS, 400_000)
    Xd = day[INPUT_COLS].to_numpy(np.float32)
    fitted = {n_: make().fit(X, y) for n_, make in facts.items()}
    for n_, mdl in fitted.items():
        day[f"p_{n_}"] = mdl.predict(Xd)
        day[f"r_{n_}"] = day[f"p_{n_}"].rank(pct=True)
    day["ensemble"] = day[[f"r_{n_}" for n_ in facts]].mean(axis=1)
    score = best if best in day else "ensemble"
    day["score"] = day[f"p_{score}"] if f"p_{score}" in day else day["ensemble"]  # what ranks the stocks
    # the chance shown: the model's own probability; for the ensemble the mean of the models' probabilities (the ensemble
    # score itself is an average RANK between 0 and 1, which looks like a 96% chance but is only "near the top")
    day["chance"] = day[f"p_{score}"] if f"p_{score}" in day else day[[f"p_{n_}" for n_ in facts]].mean(axis=1)
    explainer = fitted.get("lgbm") or fitted["logistic"]
    top = day.sort_values("score", ascending=False, kind="stable").head(n)
    why = _drivers(explainer, Xd[top.index.to_numpy()])
    picks = []
    for (_, r), w in zip(top.iterrows(), why, strict=True):
        picks.append({"symbol": r["symbol"], "close": None if pd.isna(r["close"]) else float(r["close"]), "p": float(r["chance"]),
                      "pct": float((day["score"] <= r["score"]).mean()),
                      "p_models": {n_: float(r[f"p_{n_}"]) for n_ in facts}, "why": w,
                      "days_to_event": None if pd.isna(r["days_to_event"]) else float(r["days_to_event"])})  # fmt: skip
    return last_ts, picks, day


# ----------------------------------------------------------------------------- the 2-week return objective


def weekly_rcfg(rcfg: dict, cfg: dict, horizon: int) -> dict:
    """The return settings for the mover table, whose rows are one session a week: the purge gap, the first test month, the test months and the
    basket step are counted in table rows (weeks), not sessions."""
    out = json.loads(json.dumps(rcfg))
    gap = int(np.ceil((horizon + 1) / STEP)) + 1
    out["walk"] |= {"purge_sessions": gap, "min_train_days": int(cfg["min_train_weeks"]), "test_months": int(cfg["test_months"])}
    out["judge"] |= {"step": 1}
    out["label"] = out["label"] | {"horizon": int(horizon)}
    return out


def attach_return_labels(conn, table: pd.DataFrame, market: str, rcfg: dict) -> pd.DataFrame:
    """The table with ret10 / ret10_x (point in time, after costs) merged on; rows with no label stay NaN."""
    rl = returns.label_frame(conn, market, table["as_of"].min().date(), table["as_of"].max().date(), rcfg, universe=mover_features.UNIVERSE[market])
    rl = rl[rl["as_of"].isin(table["as_of"].unique())]
    return table.merge(rl[["as_of", "symbol", "ret10", "ret10_x"]], on=["as_of", "symbol"], how="left")


def returns_eval(table: pd.DataFrame, test: pd.DataFrame, rcfg: dict) -> dict:
    """Regression + quantile models of the 10-session return on the mover table, judged like the pool's (returns.evaluate): rank correlation,
    deciles, 10-90 coverage and the weekly top-5 basket after costs against random stocks, the most volatile stocks (`volat`) and the current
    classification ensemble. Never raises."""
    try:
        cur = test[["as_of", "symbol", "ensemble"]] if "ensemble" in test else None

        def decorate(t: pd.DataFrame) -> pd.DataFrame:
            return t if cur is None else t.merge(cur, on=["as_of", "symbol"], how="left")

        base = {"volatility": "volat"} | ({"current": "ensemble"} if cur is not None else {})
        res, _ = returns.evaluate(table, list(INPUT_COLS), rcfg, baselines=base, min_rows=30, decorate=decorate)
        res["ok"] = bool(res.get("ok"))
        return res
    except Exception as e:
        log.exception("mover return models failed")
        return {"ok": False, "status": "error", "reason": f"{type(e).__name__}: {e}"}


def attach_expected(picks: list[dict], day: pd.DataFrame, table: pd.DataFrame, rcfg: dict, top: int = 10) -> list[dict]:
    """Fits the return model on every labelled row and gives each pick its expected 2-week return (mean, 10 / 50 / 90 percentile). Returns the
    `top` stocks by the return ranking (`rank_by`), the model's own list; the picks (still ranked by the hit-rate model) get `exp` too."""
    try:
        model = returns.fit_final(table, list(INPUT_COLS), rcfg)
        if model is None or day.empty:
            return []
        pf = returns.predict_frame(model, day, list(INPUT_COLS), rcfg).set_index("symbol")
        lo, hi = returns.lo_hi(rcfg)

        def exp_of(sym) -> dict | None:
            if sym not in pf.index:
                return None
            r = pf.loc[sym]
            return {"mean": float(r["mean"]), "q10": float(r[lo]), "q50": float(r["q50"]), "q90": float(r[hi]), "score": float(r["score"])}

        for pk in picks:
            pk["exp"] = exp_of(pk["symbol"])
        order = pf.sort_values("score", ascending=False, kind="stable").head(top)
        return [{"symbol": str(sym), "exp": exp_of(sym)} for sym in order.index]
    except Exception:
        log.exception("mover expected returns failed")
        return []


# ----------------------------------------------------------------------------- the run


def _plain(v):
    return pool_eval._plain(v)


def _last_run(conn, market: str, recipe: str, as_of: dt.date | None = None) -> dict | None:
    """The newest stored run; with `as_of`, the newest one made for a session on or before it (a rebuild reuses what was known then)."""
    r = conn.execute("SELECT id, created_at, params, walk FROM mover_model_runs WHERE market = %s AND recipe = %s "
                     "AND (%s::date IS NULL OR as_of <= %s::date) ORDER BY as_of DESC, created_at DESC LIMIT 1",
                     (market, recipe, as_of, as_of)).fetchone()  # fmt: skip
    return None if r is None else {"id": r[0], "created_at": r[1], "params": r[2], "walk": r[3]}


def write_signals(conn, recipe: str, market: str, test: pd.DataFrame, best: str | None, as_of: pd.Timestamp, day: pd.DataFrame) -> int:
    """The model's weekly out-of-sample scores and today's scores into signals_daily, so `jineeei baskets` can score it."""
    n = 0
    col = best or "ensemble"
    if not test.empty and col in test:
        for d, g in test.groupby("as_of"):
            n += signals.write(conn, market, recipe, d.date(), g.set_index("symbol")[col])
    if not day.empty:
        n += signals.write(conn, market, recipe, as_of.date(), day.set_index("symbol")["score"])
    return n


def run(conn, market: str, horizon: int = 10, force_walk: bool = False, now: dt.datetime | None = None,
        as_of: dt.date | None = None) -> dict:  # fmt: skip
    """Judges the recipe on history (at most weekly), scores the latest session and stores the run.

    `as_of` rebuilds a PAST session point in time: the table is cut at that day with its young labels purged, the history is
    the newest one stored on or before that day (re-judged on the purged table only when there is none), and no paper list is
    made (a list written afterwards is not a forecast). A session that already has a run is left alone."""
    paper.float_numeric(conn)
    cfg = load_config()
    recipe = recipe_of(market, horizon)
    if recipe not in cfg["recipes"]:
        return {"ok": False, "reason": f"unknown recipe {recipe}"}
    t0, now = time.time(), now or dt.datetime.now(dt.UTC)
    if as_of is not None:
        have = conn.execute("SELECT id FROM mover_model_runs WHERE market = %s AND recipe = %s AND as_of = %s LIMIT 1",
                            (market, recipe, as_of)).fetchone()  # fmt: skip
        if have:
            return {"ok": True, "id": have[0], "recipe": recipe, "as_of": as_of, "skipped": "already scored"}
    table = load_table(conn, market, horizon, cfg["years"], step=STEP, as_of=as_of)
    if table.empty:
        return {"ok": False, "reason": f"mover_daily is empty for {market}: run `jineeei universe --universe "
                f"{'IN_MOVER' if market == 'IN' else 'US_MOVER'} --from <date>` and `jineeei mover-features --market {market}` first"}  # fmt: skip
    facts = factories(cfg)
    rcfg = weekly_rcfg(returns.load_config(), cfg, horizon)
    try:  # the 2-week return labels; without them the return models are skipped, the hit-rate test is not
        table = attach_return_labels(conn, table, market, rcfg)
    except Exception:
        log.exception("mover return labels failed for %s", market)
    prev = _last_run(conn, market, recipe, as_of)
    params = {"market": market, "recipe": recipe, "horizon": horizon, "target": cfg["target"], "stop": cfg["stop"], "cost": COSTS.get(market), "models": list(facts),
              "rows": len(table), "lightgbm": pool_eval.lightgbm_available(), "top_k": cfg["top_k"],
              "returns": {"target": rcfg["label"]["target"], "kind": returns.model_kind(rcfg), "rank_by": rcfg["models"]["rank_by"],
                          "quantiles": rcfg["models"]["quantiles"], "cost": returns.cost_of(rcfg, market), "purge": rcfg["walk"]["purge_sessions"]}}  # fmt: skip
    reuse = (prev and prev["walk"] and prev["walk"].get("ok") and not force_walk and prev["params"].get("models") == params["models"]
             and prev["params"].get("returns") == params["returns"] and "returns" in prev["walk"]  # an older stored history has no return models
             and (as_of is not None or (now - prev["created_at"]).days < WALK_REUSE_DAYS))  # fmt: skip
    test = pd.DataFrame()
    if reuse:
        rec = prev["walk"]
    else:
        rec, test = evaluate(table, horizon, cfg, facts)
        if rec.get("ok"):
            rec["returns"] = returns_eval(table, test, rcfg)
    best = rec.get("best") if rec.get("ok") else None
    want = as_of
    as_of, picks, day = score_latest(conn, market, table, facts, best, n=max(10, cfg["top_k"]), as_of=want)
    if as_of is None:
        return {"ok": False, "reason": "no scored session yet"}
    if want is not None and as_of.date() != want:
        return {"ok": False, "reason": f"mover_daily has no {market} rows for {want} (newest before it: {as_of.date()}); rebuild mover-features first"}
    params["returns_top"] = attach_expected(picks, day, table, rcfg, top=max(10, cfg["top_k"]))
    params["signals_written"] = write_signals(conn, recipe, market, test, best, as_of, day)
    g = rec.get("gate") if rec.get("ok") else None
    status = "passed_gate" if g and g.get("passed") else "experimental"
    note = None if rec.get("ok") else rec.get("reason")
    if rec.get("ok") and status == "experimental":
        note = "Experimental: it has not yet beaten luck, momentum and volatility-only on the held-out months."
    params["history_reused"] = bool(reuse)
    if want is not None:
        params["rebuilt_as_of"] = want.isoformat()
        note = "Rebuilt point in time after the session: " + (note or "scored with only what was known then.")
    params["seconds"] = round(time.time() - t0, 1)
    row = conn.execute(
        "INSERT INTO mover_model_runs (market, recipe, as_of, params, walk, gate, picks, status, note) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
        (market, recipe, as_of.date(), _dumps(params), _dumps(rec), _dumps(g), _dumps(picks), status, note)).fetchone()  # fmt: skip
    conn.commit()
    shadow = None
    try:
        if want is not None:
            shadow = {"created": False, "reason": "rebuilt after the session: no paper list is made for a past day"}
        else:
            shadow = make_shadow(conn, market, recipe, as_of.date(), picks[: cfg["top_k"]], day, cfg, now=now)
    except Exception as e:  # noqa: BLE001 - a locked list (the market already opened) is not a failure of the run
        conn.rollback()
        shadow = {"created": False, "reason": f"{type(e).__name__}: {e}"}
    evaluated = None
    try:
        evaluated = evaluate_picks(conn, market, picks[: max(10, cfg["top_k"])], as_of.date(), horizon)
    except Exception as e:  # the marks are a courtesy of the run, never a reason to lose it
        conn.rollback()
        log.exception("evaluating the mover picks failed for %s", market)
        evaluated = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    return {"ok": True, "id": row[0], "recipe": recipe, "as_of": as_of.date(), "status": status, "note": note,
            "seconds": params["seconds"], "shadow": shadow, "evaluated": evaluated}  # fmt: skip


def evaluate_picks(conn, market: str, picks: list[dict], as_of: dt.date, horizon: int) -> dict:
    """Evaluator marks for the scored picks, stored fresh every time the model is scored (the page shows the latest stored mark per stock, and
    it was from 17 Nov because only the pool's own run wrote marks). Context "movers"; an empty list stores nothing."""
    from . import evaluator

    symbols = [p["symbol"] for p in picks if p.get("symbol")]
    if not symbols:
        return {"ok": True, "stocks": 0}
    info = {s: {"context": "movers", "sources": ["mover_model"]} for s in symbols}
    rows = evaluator.evaluate(conn, market, symbols, as_of, horizon, info, {})
    n = evaluator.store(conn, market, rows, info, evaluator.load_config()["version"])
    return {"ok": True, "stocks": n, "as_of": as_of.isoformat()}


def _dumps(v) -> str:
    return json.dumps(_plain(v), default=str)


# ----------------------------------------------------------------------------- the paper shadow


def make_shadow(conn, market: str, recipe: str, as_of: dt.date, picks: list[dict], day: pd.DataFrame, cfg: dict,
                now: dt.datetime | None = None) -> dict:  # fmt: skip
    """Every run's top picks are saved as a paper list (with a random control), whatever the lane's status, so the lane
    always has a record made before the outcome was known. Exits are the label's own: +10% / -4% / the horizon."""
    if not picks:
        return {"created": False, "reason": "no picks"}
    horizon = int(recipe.rsplit("_", 1)[1])
    params = {"target": cfg["target"], "stop": cfg["stop"], "horizon": horizon}
    items = [{"symbol": p["symbol"], "rules": [recipe], "ranks": {recipe: i + 1}, "close": p["close"],
              "reasons": {"mover": {"p": p["p"], "why": [[a, b] for a, b in p["why"][:3]]}}} for i, p in enumerate(picks)]  # fmt: skip
    eligible = [str(s) for s in day["symbol"]] if not day.empty else []
    key = f"lane-{recipe}-{paper.list_key(params)}"
    label = f"Before the rally · {recipe} (+{cfg['target']:.0%} / −{cfg['stop']:.0%} / {horizon} sessions)"
    return paper.save_list(conn, market, as_of, key, label, "lane", params, items, eligible, now=now)


# ----------------------------------------------------------------------------- reading it back


def latest_run(conn, market: str, recipe: str) -> dict | None:
    r = conn.execute("SELECT id, created_at, as_of, params, walk, gate, picks, status, note FROM mover_model_runs "
                     "WHERE market = %s AND recipe = %s ORDER BY created_at DESC LIMIT 1", (market, recipe)).fetchone()  # fmt: skip
    if r is None:
        return None
    return {"id": r[0], "created_at": r[1].isoformat(timespec="seconds"), "as_of": r[2], "params": r[3], "walk": r[4] or {},
            "gate": r[5], "picks": r[6] or [], "status": r[7], "note": r[8]}  # fmt: skip


def text_report(run: dict | None, cfg: dict | None = None) -> str:
    if run is None:
        return "Mover model: no run yet."
    cfg = cfg or load_config()
    w, p = run["walk"], run["params"]
    recipe = p.get("recipe") or "mover"
    pct = lambda v: "—" if v is None else f"{v:+.2%}"
    if not w.get("ok"):
        return f"Mover model {recipe}: {w.get('reason') or run.get('note')}"
    head = (f"Mover model {recipe} · +{p['target']:.0%} before -{p['stop']:.0%} within {p['horizon']} sessions, next open · "
            f"scored {run['as_of']} · tested {w['from']}..{w['to']}, held out from {w['held_out_from']}")
    base = (f"Base rate {w['base_hit']:.1%}; top {p['top_k']} per week; break-even is about a 29% hit rate. "
            f"Locked-entry picks skipped (no trade): {w['locked_skipped']}")
    cols = f"{'':14} {'dev hit':>8} {'lift':>5} {'dev trade':>9} | {'held hit':>8} {'lift':>5} {'held trade':>10}  held-out luck band        verdict"
    L = [head, base, "", cols]

    def row(name, v):
        d, h = v["dev"], v["hold"]
        band = (h.get("luck") or {}).get("net")
        bs = f"{band[0]:+.2%}..{band[1]:+.2%}" if band else "—"
        return (f"{name:14} {(d.get('hit_rate') or 0):>8.1%} {(d.get('lift') or 0):>5.1f} {pct(d.get('net_mean')):>9} | "
                f"{(h.get('hit_rate') or 0):>8.1%} {(h.get('lift') or 0):>5.1f} {pct(h.get('net_mean')):>10}  {bs:24} {h.get('verdict')}")  # fmt: skip

    for n, v in w["models"].items():
        L.append(row(n + (" ←" if n == w["best"] else ""), v))
    for n, v in w["baselines"].items():
        L.append(row(n, v))
    L.append("")
    g = run["gate"] or {}
    L.append(f"Gate ({g.get('model')}, chosen on the development months): " + ("PASSED" if g.get("passed") else "not passed"))
    for c in g.get("checks", []):
        L.append(f"  {'✓' if c['ok'] else '✗'} {c['name']}")
    L.extend(["", *returns.text_lines(w.get("returns"), "2-week return model")])
    appr = approved(cfg, recipe)
    L.append(f"Lane: {'approved by you' if appr else 'EXPERIMENTAL'}"
             + ("; passing the gate only means it may be approved (config/mover_model.toml)" if g.get("passed") and not appr else ""))  # fmt: skip
    L.append("")
    L.append(f"Top {min(len(run['picks']), 10)} on {run['as_of']} (chance of touching):")
    for i, pk in enumerate(run["picks"][:10], 1):
        why = ", ".join(f"{a} ({b:+.2f})" for a, b in pk["why"][:3])
        e = pk.get("exp")
        rng = "" if not e else f"   expected 2 weeks {e['q50']:+.1%} ({e['q10']:+.1%} to {e['q90']:+.1%})"
        L.append(f"  #{i} {pk['symbol']:12} {pk['p']:.1%}{rng}   {why}")
    top = (p.get("returns_top") or [])[:5]
    if top:
        L.append("Return model's own top 5 (by predicted median 2-week return): " + ", ".join(
            f"{t['symbol']} {t['exp']['q50']:+.1%}" for t in top if t.get("exp")))
    return "\n".join(L)
