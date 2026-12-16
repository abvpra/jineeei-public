"""ML evaluation of the recommended pool.

Question asked of history: on a start day, if a model picked the 5 stocks it likes most from the
liquid universe, how often did a stock rise `target` (default +10%) at a daily close within
`horizon` (20 sessions, about a month) before falling `stop` (5%)? That is judged the way every study
here is: walk-forward (each month's picks come from a model trained only on days whose outcomes were
already known), costs taken off, and compared with random picks on the same days (the luck band).

Models (all see the same point-in-time features, `features_daily`):
  logistic       a plain regression, the honest baseline for a learner
  lgbm_shallow   LightGBM, small trees
  lgbm_deep      LightGBM, larger trees
  and three rules for comparison: marks, momentum and breakout-on-volume, taken as they are.
The pool is then scored by every model that is installed; the picks are the pool stocks the models
agree on, ranked against the *whole* liquid universe that day, not only against each other.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
import warnings

import numpy as np
import pandas as pd

from . import data, features, movers, new_listings, paper, pool, regime, returns, signals
from .movers import COSTS, MIN_ELIGIBLE

log = logging.getLogger(__name__)
INPUT_COLS = [*features.FEATURE_COLS, *regime.COLS]  # stock features + the market regime that day
TARGET, STOP, HORIZON = paper.PARAMS["target"], paper.PARAMS["stop"], paper.PARAMS["horizon"]
TOP_K = 5  # picks per start day in the history test (the owner takes 3-5 trades a week)
STEP = 5  # sessions between start days (weekly)
MIN_TRAIN_DAYS = 60  # labelled sessions needed before a month can be tested
TEST_MONTHS = 12
MIN_WEEKS = 20  # test weeks before a verdict is shown
MAX_TRAIN_ROWS = 400_000
HISTORY_YEARS = (
    3  # the models train and are tested on the last three years (bounded memory and time)
)
TOP_N = 25  # whole-universe list on the Recommended page
REPS = 300
WALK_REUSE_DAYS = 7
PICKS_MAX, PICKS_MIN = 10, 5
PICK_PCT = 0.8  # the ensemble must put a stock in the top fifth of the universe to be chosen
BASELINES = {
    "marks_rule": "marks_total",
    "momentum_rule": "rule_momentum",
    "breakout_rule": "rule_breakout_volume",
    "volatility_rule": "vol_rule",  # the most volatile stocks (config/recommended.toml [volatility]); added to the test frame by vol_score
}
VOL = "volatility_rule"
FEATURE_LABEL = {**{k: v["label"] for k, v in movers.FEATURES.items()},
                 **{f"mk_{k}": f"Marks: {k}" for k in features.MARK_PARTS}, "marks_total": "Marks total",
                 "days_to_event": "Days to results", "days_since_event": "Days since results",
                 **{c: f"Market: {c}" for c in regime.COLS}}  # fmt: skip


INT = "int_"  # prefix of the integrated challenger's models
STUDY_DROP = {"eligible", "price", "news_n5", "news_pos5", "news_neg5"}  # sparse or not a feature (as in the mover model)


def study_cols() -> list[str]:
    """The study inputs the pool's own features lack: the mover table's columns (breakout and volume detail, the
    results-date and reaction fields behind the catalyst lane, sector strength, history length = a new listing's age)."""
    from . import mover_features

    have = set(INPUT_COLS)
    return [c for c in mover_features.FEATURE_COLS if c not in have and c not in STUDY_DROP]


def integrated_config() -> dict:
    """[integrated] of config/recommended.toml: the LightGBM-on-everything challenger and its switch."""
    import tomllib

    from ..config import CONFIG_DIR

    with open(CONFIG_DIR / "recommended.toml", "rb") as f:
        c = tomllib.load(f).get("integrated", {})
    return {"enabled": True, "approved": False, "held_out_months": 6, "min_weeks_held_out": 20} | c


def _cols(table: pd.DataFrame) -> list[str]:
    """Input columns of a table: the pool's own, plus the study columns when the table carries them all."""
    extra = study_cols()
    return [*INPUT_COLS, *extra] if extra and all(c in table.columns for c in extra) else list(INPUT_COLS)


# ----------------------------------------------------------------------------- labels


def outcomes(
    conn, market: str, start: dt.date, end: dt.date, target=TARGET, stop=STOP, horizon=HORIZON
) -> pd.DataFrame:
    """For every stock and start day: buy the next open, then take profit at +target / stop at
    -stop on daily closes, else leave after `horizon` sessions. hit = reached the target first.
    net = the trade's return after the market's round-trip cost. Rows too close to the end of the
    data have no outcome yet and are left out."""
    px = data.prices(market, start - dt.timedelta(days=5), end + dt.timedelta(days=int(horizon * 1.6) + 10),
                     universe=f"{market}_LIQ", conn=conn)  # fmt: skip
    if px.empty:
        return pd.DataFrame(columns=["as_of", "symbol", "hit", "net", "held"])
    f = (px["adj_close"] / px["close"]).where(px["close"] > 0)
    px = px.assign(ao=px["open"] * f)
    ao = px.pivot_table(
        index="trade_date", columns="symbol", values="ao", aggfunc="last"
    ).sort_index()
    ac = px.pivot_table(
        index="trade_date", columns="symbol", values="adj_close", aggfunc="last"
    ).sort_index()
    dates = pd.DatetimeIndex(ao.index)
    A, C = ao.to_numpy(float), ac.reindex(index=ao.index, columns=ao.columns).to_numpy(float)
    cost = COSTS.get(market, 0.002)
    rows = []
    for t in range(len(dates) - horizon - 1):
        if dates[t] < pd.Timestamp(start) or dates[t] > pd.Timestamp(end):
            continue
        entry = A[t + 1]
        ok = np.isfinite(entry) & (entry > 0)
        if not ok.any():
            continue
        paths = C[t + 1 : t + 1 + horizon][:, ok] / entry[ok] - 1
        good = np.isfinite(paths).any(axis=0)
        if not good.any():
            continue
        gross, held = movers.trade_outcome(paths[:, good], target, stop)
        syms = np.asarray(ao.columns)[ok][good]
        rows.append(pd.DataFrame({"as_of": dates[t], "symbol": syms, "hit": (gross >= target).astype(float),
                                  "net": gross - cost, "held": held}))  # fmt: skip
    return (
        pd.concat(rows, ignore_index=True).dropna(subset=["net"])
        if rows
        else pd.DataFrame(columns=["as_of", "symbol", "hit", "net", "held"])
    )


def feature_table(conn, market: str, start: dt.date | None = None, study: bool = False) -> pd.DataFrame:
    """Stock features plus that day's market regime (regime_daily; empty columns where not stored). `study=True` also
    joins the mover table's columns (`study_cols`) for the integrated challenger; a stock outside it has them empty."""
    cols = ", ".join(["as_of", "symbol", "close", *features.FEATURE_COLS])
    q = (
        f"SELECT {cols} FROM features_daily WHERE market = %(m)s"
        + (" AND as_of >= %(s)s" if start else "")
        + " ORDER BY as_of, symbol"
    )
    df = data.query(q, {"m": market, "s": start}, conn)
    df["as_of"] = pd.to_datetime(df["as_of"])
    reg = data.query(
        f"SELECT as_of, {', '.join(regime.COLS)} FROM regime_daily WHERE market = %(m)s",
        {"m": market},
        conn,
    )
    reg["as_of"] = pd.to_datetime(reg["as_of"])
    df = df.merge(reg, on="as_of", how="left")
    for c in ["close", *INPUT_COLS]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    if study:
        extra = study_cols()
        mv = data.query(f"SELECT as_of, symbol, {', '.join(extra)} FROM mover_daily WHERE market = %(m)s"
                        + (" AND as_of >= %(s)s" if start else ""), {"m": market, "s": start}, conn)
        if not mv.empty:
            mv["as_of"] = pd.to_datetime(mv["as_of"])
            for c in extra:
                mv[c] = pd.to_numeric(mv[c], errors="coerce").astype("float32")
            df = df.merge(mv.drop_duplicates(["as_of", "symbol"]), on=["as_of", "symbol"], how="left")
    return df


def _plain(v):
    """JSON that Postgres accepts: NaN and infinity become null."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, float | np.floating):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _dumps(v) -> str:
    return json.dumps(_plain(v), default=str, allow_nan=False)


# ----------------------------------------------------------------------------- models


class Logit:
    """Ridge-regularised logistic regression (Newton steps), on standardised features."""

    def __init__(self, lam: float = 30.0):
        self.lam = lam

    def _z(self, X: np.ndarray) -> np.ndarray:
        Z = np.where(np.isfinite(X), X, self.med)
        return np.clip((Z - self.med) / self.sd, -5, 5)

    def fit(self, X: np.ndarray, y: np.ndarray):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column with no data at all
            self.med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        Zraw = np.where(np.isfinite(X), X, self.med)
        self.sd = Zraw.std(axis=0)
        self.sd = np.where(self.sd > 1e-9, self.sd, 1.0)
        Z = np.hstack([np.ones((len(X), 1)), self._z(X)])
        w = np.zeros(Z.shape[1])
        reg = np.eye(Z.shape[1]) * self.lam
        reg[0, 0] = 0
        for _ in range(25):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            grad = Z.T @ (p - y) + reg @ w
            hess = (Z * (p * (1 - p))[:, None]).T @ Z + reg
            step = np.linalg.solve(hess + 1e-6 * np.eye(len(w)), grad)
            w -= step
            if np.abs(step).max() < 1e-5:
                break
        self.w = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = np.hstack([np.ones((len(X), 1)), self._z(X)])
        return 1 / (1 + np.exp(-np.clip(Z @ self.w, -30, 30)))

    def explain(self, X: np.ndarray) -> np.ndarray:
        return self._z(X) * self.w[1:]


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


class Lgbm:
    """LightGBM through its native API (no scikit-learn needed)."""

    def __init__(self, leaves: int, rounds: int, lr: float, min_leaf: int):
        self.p = {"objective": "binary", "num_leaves": leaves, "learning_rate": lr, "min_data_in_leaf": min_leaf,
                  "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
                  "verbose": -1, "num_threads": 4, "seed": 7}  # fmt: skip
        self.rounds = rounds

    def fit(self, X: np.ndarray, y: np.ndarray):
        import lightgbm as lgb

        self.b = lgb.train(
            self.p, lgb.Dataset(X, label=y, free_raw_data=True), num_boost_round=self.rounds
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.b.predict(X)

    def explain(self, X: np.ndarray) -> np.ndarray:
        return self.b.predict(X, pred_contrib=True)[:, :-1]


class Cols:
    """A model that sees only the first `n` columns of the matrix (the pool's own inputs), so the base models and the
    integrated ones can share one wider table."""

    def __init__(self, inner, names: list[str]):
        self.inner, self.cols, self.n = inner, names, len(names)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.inner.fit(X[:, : self.n], y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.inner.predict(X[:, : self.n])

    def explain(self, X: np.ndarray) -> np.ndarray:
        return self.inner.explain(X[:, : self.n])


def _named(model, names: list[str]):
    model.cols = names
    return model


def model_factories(study: bool = False) -> dict:
    """The models. With `study`, the three base models are limited to the pool's own inputs and two integrated
    challengers (`int_logistic`, `int_lgbm`) see the study columns too."""
    out = {"logistic": lambda: Logit()}
    if lightgbm_available():
        out["lgbm_shallow"] = lambda: Lgbm(7, 150, 0.05, 300)
        out["lgbm_deep"] = lambda: Lgbm(31, 250, 0.03, 200)
    if not study:
        return out
    allc = [*INPUT_COLS, *study_cols()]
    out = {k: (lambda mk=mk: Cols(mk(), list(INPUT_COLS))) for k, mk in out.items()}
    out[f"{INT}logistic"] = lambda: _named(Logit(), allc)
    if lightgbm_available():
        out[f"{INT}lgbm"] = lambda: _named(Lgbm(7, 150, 0.05, 300), allc)
    return out


# ----------------------------------------------------------------------------- history test


def _start_days(days: pd.DatetimeIndex) -> list[pd.Timestamp]:
    return list(days[::STEP])


def _luck(
    groups: list[tuple[np.ndarray, np.ndarray]], k: int, reps: int = REPS, seed: int = 11
) -> dict:
    """Mean success rate and net return of k random picks on each start day, many times over."""
    rng = np.random.default_rng(seed)
    hs, ns = [], []
    for _ in range(reps):
        h = n = 0.0
        for y, net in groups:
            idx = rng.choice(len(y), size=min(k, len(y)), replace=False)
            h += y[idx].mean()
            n += net[idx].mean()
        hs.append(h / len(groups))
        ns.append(n / len(groups))
    return {"hit": [float(np.percentile(hs, 2.5)), float(np.percentile(hs, 97.5))],
            "net": [float(np.percentile(ns, 2.5)), float(np.percentile(ns, 97.5))]}  # fmt: skip


def judge(df: pd.DataFrame, score: str, k: int = TOP_K, step: int = STEP) -> dict:
    """Top-k picks per weekly start day from column `score` of a labelled frame (every `step`-th session in it:
    a frame that already holds one session a week passes step=1)."""
    all_days = pd.DatetimeIndex(sorted(df["as_of"].unique()))
    days = list(all_days[::step])
    picks, groups = [], []
    for d in days:
        g = df.loc[df["as_of"] == d]
        if len(g) < MIN_ELIGIBLE:
            continue
        s = g[score].fillna(-np.inf)
        top = g.loc[s.nlargest(k).index] if s.notna().any() else g.head(0)
        if len(top) < min(k, 3):
            continue
        picks.append((float(top["hit"].mean()), float(top["net"].mean())))
        groups.append((g["hit"].to_numpy(float), g["net"].to_numpy(float)))
    out = {"weeks": len(picks), "k": k, "hit_rate": None, "net_mean": None, "base_hit": None, "base_net": None,
           "luck": None, "verdict": "no test weeks"}  # fmt: skip
    if not picks:
        return out
    hit, net = float(np.mean([p[0] for p in picks])), float(np.mean([p[1] for p in picks]))
    base_hit = float(np.mean([g[0].mean() for g in groups]))
    base_net = float(np.mean([g[1].mean() for g in groups]))
    out.update(
        hit_rate=hit,
        net_mean=net,
        base_hit=base_hit,
        base_net=base_net,
        lift=hit / base_hit if base_hit else None,
    )
    if len(picks) < MIN_WEEKS:
        out["verdict"] = f"only {len(picks)} test weeks: too few to judge"
        return out
    band = _luck(groups, k)
    out["luck"] = band
    out["verdict"] = ("above luck" if hit > band["hit"][1] and net > band["net"][1]
                      else "below luck" if hit < band["hit"][0] else "inside the luck band")  # fmt: skip
    out["pays_after_costs"] = net > 0
    return out


def _rank_pct(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("as_of")[col].rank(pct=True)


def _fit_data(df: pd.DataFrame, cols: list[str] | None = None, max_rows: int = MAX_TRAIN_ROWS
              ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=3).sort_values("as_of", kind="stable")  # time order kept (early stopping)
    return df[cols or INPUT_COLS].to_numpy(np.float32), df["hit"].to_numpy(float)


def walk_forward(
    table: pd.DataFrame, factories: dict, test_months: int = TEST_MONTHS, *, cols: list[str] | None = None,
    horizon: int | None = None, min_train_days: int = MIN_TRAIN_DAYS, max_rows: int = MAX_TRAIN_ROWS,
    on_fold=None,
) -> tuple[pd.DataFrame, list[dict]]:  # fmt: skip
    """Out-of-sample scores: each calendar month is scored by models trained only on days whose
    outcome was already known on the month's first session. Returns the test frame (with one score
    column per model) and the folds used. `cols`, `horizon` (the purge gap), `min_train_days` and
    `max_rows` default to the pool's; the mover model passes its own."""
    cols = cols or _cols(table)
    gap = HORIZON if horizon is None else horizon
    lab = table.dropna(subset=["hit"])
    days = pd.DatetimeIndex(sorted(lab["as_of"].unique()))
    if len(days) < min_train_days + 20:
        return lab.head(0), []
    months = sorted({(d.year, d.month) for d in days})[-test_months:]
    parts, folds = [], []
    for y, m in months:
        in_month = days[(days.year == y) & (days.month == m)]
        if not len(in_month):
            continue
        first = days.get_loc(in_month[0])
        cutoff = first - gap - 1  # sessions whose outcome was known before this month began
        if cutoff < min_train_days:
            continue
        train = lab.loc[lab["as_of"] <= days[cutoff]]
        test = lab.loc[lab["as_of"].isin(in_month)].copy()
        if train["hit"].nunique() < 2 or test.empty:
            continue
        X, yv = _fit_data(train, cols, max_rows)
        Xt = test[cols].to_numpy(np.float32)
        for name, make in factories.items():
            test[name] = make().fit(X, yv).predict(Xt)
        parts.append(test)
        if on_fold is not None:  # progress for a long run (ml-challengers); never changes a score
            on_fold(len(parts), len(months), f"{y}-{m:02d}")
        folds.append(
            {
                "month": f"{y}-{m:02d}",
                "train_days": int(cutoff + 1),
                "train_rows": len(train),
                "test_rows": len(test),
            }
        )
    return (pd.concat(parts, ignore_index=True) if parts else lab.head(0)), folds


def ensemble_scores(test: pd.DataFrame, names: list[str]) -> pd.Series:
    """Mean of each model's rank within the day: models are on different scales, ranks are not."""
    return pd.concat([_rank_pct(test, n) for n in names], axis=1).mean(axis=1)


def history(table: pd.DataFrame, factories: dict) -> dict:
    return history_with_test(table, factories)[0]


def volatility_config() -> dict:
    """[volatility] of config/recommended.toml: the baseline's columns and the driver-concentration warning's thresholds."""
    import tomllib

    from ..config import CONFIG_DIR

    with open(CONFIG_DIR / "recommended.toml", "rb") as f:
        c = tomllib.load(f).get("volatility", {})
    return {"baseline_cols": list(c.get("baseline_cols", ["volat", "vol20"])),
            "driver_features": list(c.get("driver_features", ["volat", "vol20", "mk_low_vol", "idx_vol20"])),
            "driver_top": int(c.get("driver_top", 5)), "driver_min": int(c.get("driver_min", 4))}  # fmt: skip


def vol_score(df: pd.DataFrame, cols: list[str] | None = None) -> pd.Series | None:
    """The "most volatile" baseline's score: the mean of the within-day rank of each volatility column (volat, vol20). Higher = more
    volatile. None when the frame has none of the columns."""
    cols = [c for c in (cols or volatility_config()["baseline_cols"]) if c in df and df[c].notna().any()]
    if not cols:
        return None
    return pd.concat([_rank_pct(df, c) for c in cols], axis=1).mean(axis=1)


def driver_group(cfg: dict | None = None) -> set[str]:
    """The labels ("What drives it") of the volatility feature group: volat, vol20, Marks low_vol, idx_vol20."""
    cfg = cfg or volatility_config()
    return {FEATURE_LABEL.get(c, c) for c in cfg["driver_features"]}


def driver_warning(rows: list[dict], cfg: dict | None = None) -> dict | None:
    """"Ranking dominated by volatility": when the strongest driver pushing a stock's chance UP is a volatility feature for
    `driver_min` or more of the top `driver_top` stocks of the list. Reads the stored "why" (top drivers of the run that made the
    list), so it is point in time. None when it is not the case or the run stored no drivers."""
    cfg = cfg or volatility_config()
    top = rows[: cfg["driver_top"]]
    group = driver_group(cfg)
    hit = []
    for r in top:
        up = next(((lab, v) for lab, v in (r.get("why") or []) if v > 0), None)
        if up and up[0] in group:
            hit.append({"symbol": r["symbol"], "driver": up[0]})
    if len(hit) < cfg["driver_min"]:
        return None
    return {"group": "volatility", "count": len(hit), "of": len(top), "stocks": hit,
            "text": f"ranking dominated by volatility: for {len(hit)} of the top {len(top)} the strongest push up is a volatility measure",
            "min": cfg["driver_min"]}  # fmt: skip


def wording(verdict: str | None, beats_vol: bool | None) -> str | None:
    """What the "above luck" box says. Above luck alone is not an edge if picking the most volatile stocks did as well: it is
    "above luck and above volatility" only when the method also beat that baseline on hit rate AND average trade after costs."""
    if verdict != "above luck":
        return verdict
    if beats_vol is None:
        return "above luck"
    return "above luck and above volatility" if beats_vol else "above luck, but not better than picking the most volatile stocks"


def vs_volatility(models: dict) -> None:
    """Adds `vs_volatility` and `verdict_text` to every method (not the baselines) of a history record, in place."""
    vol = models.get(VOL)
    for k, m in models.items():
        if k in BASELINES or k == "random" or not isinstance(m, dict) or "verdict" not in m:
            continue
        have = bool(vol and vol.get("hit_rate") is not None and vol.get("net_mean") is not None and m.get("hit_rate") is not None
                    and m.get("net_mean") is not None)  # fmt: skip
        beats = bool(m["hit_rate"] > vol["hit_rate"] and m["net_mean"] > vol["net_mean"]) if have else None
        m["vs_volatility"] = {"beats": beats, "hit_rate": vol and vol.get("hit_rate"), "net_mean": vol and vol.get("net_mean")}
        m["verdict_text"] = wording(m["verdict"], beats)


def _basket_checks(hold: pd.DataFrame, test: pd.DataFrame, rcfg: dict | None = None) -> list[dict]:
    """The 2-week return objective's checks for the integrated challenger, added when the frame carries `ret10` (the label after costs): on the
    held-out weeks its weekly top-5 basket must beat the current ensemble, 12-1 momentum, Marks and the most volatile stocks on BOTH the mean and the
    median basket return, and random liquid stocks too. Frames without `ret10` (older stored tests) add nothing."""
    if "ret10" not in hold or hold["ret10"].notna().sum() < 50 or "ensemble_int" not in hold:
        return []
    rcfg = rcfg or returns.load_config()
    j = rcfg["judge"]
    k, step = int(j["top_k"]), int(j["step"])
    mine = returns.basket_returns(hold, "ensemble_int", "ret10", k, step)
    out = []
    rnd = returns.random_baskets(hold, "ret10", k, list(mine.index), int(j["reps"]), int(j["seed"]))
    if rnd.size and np.isfinite(rnd).any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rm, rmed = float(np.nanmean(np.nanmean(rnd, axis=1))), float(np.nanmean(np.nanmedian(rnd, axis=1)))
        out.append({"name": "held out: basket return after costs beats random liquid stocks (mean and median)", "ok": bool(len(mine) and mine.mean() > rm and mine.median() > rmed),
                    "value": {"integrated": returns._num(mine.mean()), "random": returns._num(rm)}})  # fmt: skip
    for label, col, nice in (("current", "ensemble", "the current ensemble"), ("momentum", "rule_momentum", "12-1 momentum"), ("marks", "marks_total", "Marks"),
                             ("volatility", "vol_rule", "the most volatile stocks")):
        if col not in hold:
            continue
        base = returns.basket_returns(hold, col, "ret10", k, step)
        common = mine.index.intersection(base.index)
        ok = bool(len(common) >= 2 and mine.loc[common].mean() > base.loc[common].mean() and mine.loc[common].median() > base.loc[common].median())
        out.append({"name": f"held out: basket return after costs beats {nice} (mean and median)", "ok": ok,
                    "value": {"integrated": returns._num(mine.loc[common].mean()) if len(common) else None, label: returns._num(base.loc[common].mean()) if len(common) else None}})  # fmt: skip
    return out


def integrated_gate(test: pd.DataFrame, cfg: dict) -> dict:
    """Does the integrated challenger (`ensemble_int`) beat what Recommended uses now? Judged only on the last
    `held_out_months` of the out-of-sample months (the earlier ones are development), against the current ensemble, 12-1
    momentum and Marks, with the same luck band. Every check is reported; `passed` needs all of them; the switch
    (`approved` in config) decides whether a pass takes over."""
    cut = test["as_of"].max() - pd.DateOffset(months=cfg["held_out_months"])
    dev, hold = test[test["as_of"] <= cut], test[test["as_of"] > cut]
    keep = ("weeks", "hit_rate", "net_mean", "verdict", "base_hit", "luck")
    rec = {name: {"dev": {k: v for k, v in judge(dev, col).items() if k in keep},
                  "hold": {k: v for k, v in judge(hold, col).items() if k in keep}}
           for name, col in (("integrated", "ensemble_int"), ("current", "ensemble"), ("momentum", "rule_momentum"),
                             ("marks", "marks_total"), ("volatility", "vol_rule")) if col in test}  # fmt: skip
    h, d = rec["integrated"]["hold"], rec["integrated"]["dev"]
    checks = [{"name": f"held-out weeks (needs {cfg['min_weeks_held_out']})", "ok": h.get("weeks", 0) >= cfg["min_weeks_held_out"], "value": h.get("weeks", 0)},
              {"name": "held out: above the luck band", "ok": h.get("verdict") == "above luck", "value": h.get("verdict")},
              {"name": "held out: pays after costs", "ok": bool(h.get("net_mean") is not None and h["net_mean"] > 0), "value": h.get("net_mean")},
              {"name": "development months: not below luck", "ok": d.get("verdict") != "below luck", "value": d.get("verdict")}]  # fmt: skip
    for label, nice in (("current", "the current ensemble"), ("momentum", "12-1 momentum"), ("marks", "Marks"),
                        ("volatility", "the most volatile stocks")):
        b = rec.get(label, {}).get("hold", {})
        if b.get("hit_rate") is None:
            continue
        beats = bool(h.get("hit_rate") is not None and h["hit_rate"] > b["hit_rate"] and h.get("net_mean") is not None
                     and h["net_mean"] > (b["net_mean"] if b.get("net_mean") is not None else -9))  # fmt: skip
        checks.append({"name": f"held out: beats {nice} (hit rate and trade)", "ok": beats,
                       "value": {"integrated": h.get("hit_rate"), label: b["hit_rate"]}})  # fmt: skip
    checks += _basket_checks(hold, test)
    passed = all(c["ok"] for c in checks)
    return {"passed": passed, "checks": checks, "models": rec, "held_out_from": cut.date().isoformat(), "held_out_months": cfg["held_out_months"],
            "status": ("approved" if cfg["approved"] else "passed") if passed else "experimental"}  # fmt: skip


def returns_history(table: pd.DataFrame, cls_test: pd.DataFrame, rcfg: dict, keep: dict | None = None) -> dict:
    """Walk-forward regression + quantile models of the 10-session return on the feature table (purge gap `[walk] purge_sessions`), judged by
    research/returns.py: rank correlation, deciles, the 10-90 coverage, and the weekly top-5 basket's return after costs against random liquid stocks,
    the most volatile stocks and the current ensemble (the classification ensemble of the same weeks). Never raises: a problem is stored as the reason."""
    try:
        cur = cls_test[["as_of", "symbol", "ensemble"]] if "ensemble" in cls_test else None

        def decorate(t: pd.DataFrame) -> pd.DataFrame:
            if cur is not None:
                t = t.merge(cur, on=["as_of", "symbol"], how="left")
            vs = vol_score(t)
            if vs is not None:
                t["vol_rule"] = vs
            return t

        res, scored = returns.evaluate(table, list(INPUT_COLS), rcfg, baselines={"volatility": "vol_rule", "current": "ensemble"}, decorate=decorate)
        res["ok"] = bool(res.get("ok"))
        if keep is not None:
            keep["test"] = scored
        return res
    except Exception as e:
        log.exception("return models failed")
        return {"ok": False, "status": "error", "reason": f"{type(e).__name__}: {e}"}


def history_with_test(table: pd.DataFrame, factories: dict, icfg: dict | None = None, rcfg: dict | None = None) -> tuple[dict, pd.DataFrame]:
    """The history verdicts, and the out-of-sample scores they were judged on. With integrated models among the
    factories it also judges the challenger; when its gate passes and the switch is on, it becomes `ensemble`."""
    test, folds = walk_forward(table, factories)
    if test.empty:
        return {"ok": False, "reason": "not enough labelled history yet: the feature table needs about 6 months before the "
                                       "first test month (jineeei features --from <date> fills it)", "folds": folds}, test  # fmt: skip
    models = {}
    for name in factories:
        models[name] = judge(test, name)
    vs = vol_score(test)  # the most volatile stocks, judged on the same weeks with the same rule
    if vs is not None:
        test["vol_rule"] = vs
    for label, col in BASELINES.items():
        if col in test:
            models[label] = judge(test, col)
    ml = [n for n in factories if not n.startswith(INT)]
    ints = [n for n in factories if n.startswith(INT)]
    votes = [n for n in ml if models[n].get("verdict") == "above luck"] or ml
    test["ensemble"] = ensemble_scores(test, votes)
    models["ensemble"] = judge(test, "ensemble") | {"voters": votes}
    random_pick = judge(test.assign(rnd=np.random.default_rng(5).random(len(test))), "rnd")
    out = {"ok": True, "models": models, "folds": folds, "random": random_pick, "voters": votes,
           "from": test["as_of"].min().date().isoformat(), "to": test["as_of"].max().date().isoformat()}  # fmt: skip
    if ints:
        icfg = icfg or integrated_config()
        test["ensemble_int"] = ensemble_scores(test, ints)
        models["ensemble_int"] = judge(test, "ensemble_int") | {"voters": ints}
        g = out["integrated"] = integrated_gate(test, icfg)
        if g["status"] == "approved":  # the challenger takes over; the old ensemble stays visible
            models["ensemble_base"] = models["ensemble"]
            models["ensemble"] = models["ensemble_int"]
            test["ensemble_base"], test["ensemble"] = test["ensemble"], test["ensemble_int"]
            out["voters"], out["voters_base"] = ints, votes
    vs_volatility(models)
    if rcfg is not None:  # the 2-week return objective: regression + quantile models on the same table, judged on held-out weeks
        kept: dict = {}
        out["returns"] = returns_history(table, test, rcfg, kept)
        if len(kept.get("test", [])):
            test.attrs["returns_test"] = kept["test"]  # the return model's out-of-sample scores: write_return_signals stores its weekly picks
    return out, test


# ----------------------------------------------------------------------------- scoring the pool


def _top_reasons(model, X: np.ndarray, k: int = 3) -> list[list[tuple[str, float]]]:
    names = getattr(model, "cols", INPUT_COLS)
    try:
        contrib = model.explain(X)
    except Exception:  # noqa: BLE001 - an explanation is optional
        return [[] for _ in range(len(X))]
    out = []
    for row in contrib:
        idx = np.argsort(-np.abs(row))[:k]
        out.append([(names[i], float(row[i])) for i in idx])
    return out


def score_pool(
    table: pd.DataFrame, factories: dict, hist: dict, pool_rows: list[dict], as_of: pd.Timestamp
) -> tuple[list[dict], pd.DataFrame, list[dict]]:
    """Trains every model on all labelled history and scores the pool on the latest feature day.
    Returns the pool rows, the whole day's scores (every liquid stock) and the top stocks of the
    whole universe by the ensemble (pool or not)."""
    lab = table.dropna(subset=["hit"])
    day = table.loc[table["as_of"] == as_of].reset_index(drop=True)
    if lab.empty or day.empty:
        return [], day.head(0), []
    cols = _cols(table)
    X, y = _fit_data(lab, cols)
    Xd = day[cols].to_numpy(np.float32)
    voters = hist.get("voters") if hist.get("ok") else list(factories)
    voters = [v for v in (voters or list(factories)) if v in factories]
    preds, fitted = {}, {}
    for name, make in factories.items():
        fitted[name] = make().fit(X, y)
        preds[name] = fitted[name].predict(Xd)
    taken = (hist.get("integrated") or {}).get("status") == "approved"
    explainer = (fitted.get(f"{INT}lgbm") if taken else None) or fitted.get("lgbm_shallow") or fitted["logistic"]
    day = day.assign(**{f"p_{n}": v for n, v in preds.items()})
    for n in preds:
        day[f"r_{n}"] = day[f"p_{n}"].rank(pct=True)
    day["ens"] = day[[f"r_{n}" for n in voters]].mean(axis=1)
    by_sym = day.set_index("symbol")
    out = []
    for e in pool_rows:
        if e["symbol"] not in by_sym.index:
            out.append({**e, "scored": False})
            continue
        r = by_sym.loc[e["symbol"]]
        top_k = [n for n in voters if r[f"r_{n}"] >= 0.8]
        pos = int(np.flatnonzero(day["symbol"].to_numpy() == e["symbol"])[0])
        why = _top_reasons(explainer, Xd[pos : pos + 1])[0]
        out.append({**e, "scored": True, "close": float(r["close"]) if pd.notna(r["close"]) else None,
                    "ensemble_pct": float(r["ens"]), "agree": len(top_k), "voters": len(voters),
                    "p": {n: float(r[f"p_{n}"]) for n in preds},
                    "pct": {n: float(r[f"r_{n}"]) for n in preds},
                    "days_to_event": None if pd.isna(r["days_to_event"]) else float(r["days_to_event"]),
                    "why": [(FEATURE_LABEL.get(c, c), v) for c, v in why]})  # fmt: skip
    best = day.sort_values("ens", ascending=False, kind="stable").head(TOP_N)
    pos = best.index.to_numpy()
    reasons = _top_reasons(explainer, Xd[pos])
    top = []
    for (_, r), why in zip(best.iterrows(), reasons, strict=True):
        top.append({"symbol": r["symbol"], "close": float(r["close"]) if pd.notna(r["close"]) else None,
                    "ensemble_pct": float(r["ens"]),
                    "agree": sum(r[f"r_{n}"] >= 0.8 for n in voters), "voters": len(voters),
                    "p": {n: float(r[f"p_{n}"]) for n in preds},
                    "days_to_event": None if pd.isna(r["days_to_event"]) else float(r["days_to_event"]),
                    "why": [(FEATURE_LABEL.get(c, c), v) for c, v in why]})  # fmt: skip
    return out, day, top


def attach_expected(table: pd.DataFrame, day: pd.DataFrame, rows: list[dict], top: list[dict], rec: dict | None, rcfg: dict) -> dict:
    """Expected 2-week return of tonight's stocks: the return model fitted on every labelled row predicts the pool stocks and the whole universe's
    top list ({mean, q10, q50, q90, score}: fractions, after costs, minus the benchmark when that is the target). Stored on the picks, so the page,
    Trades and the champion read the same numbers; whether it is trusted is the verdict of `rec` (the held-out weeks), stored beside it.
    Never raises (the old picks are untouched on a problem)."""
    out = {"target": rcfg["label"]["target"], "status": (rec or {}).get("status"), "scored": 0}
    try:
        if not rec or not rec.get("ok") or day.empty:
            return out | {"note": (rec or {}).get("reason") or "no return model yet"}
        cols = list(INPUT_COLS)
        model = returns.fit_final(table, cols, rcfg)
        if model is None:
            return out | {"note": "too few labelled rows to fit"}
        pf = returns.predict_frame(model, day.reset_index(drop=True), cols, rcfg).set_index("symbol")
        for lst in (rows, top):
            for e in lst:
                if e["symbol"] in pf.index:
                    r = pf.loc[e["symbol"]]
                    lo, hi = returns.lo_hi(rcfg)
                    e["exp"] = {"mean": returns._num(r["mean"]), "q10": returns._num(r[lo]), "q50": returns._num(r["q50"]), "q90": returns._num(r[hi]), "score": returns._num(r["score"])}
        return out | {"scored": len(pf), "kind": model.kind}
    except Exception as e:
        log.exception("expected return failed")
        return out | {"note": f"{type(e).__name__}: {e}"}


def choose(scored: list[dict]) -> list[dict]:
    """The pool stocks worth acting on: highest ensemble rank, at least two models agreeing when two
    or more voted, 5 to 10 of them. Stocks that don't pass are kept but not chosen."""
    ok = sorted((s for s in scored if s.get("scored")), key=lambda s: -s["ensemble_pct"])
    need = 2 if ok and ok[0]["voters"] >= 2 else 1
    strong = [s for s in ok if s["ensemble_pct"] >= PICK_PCT and s["agree"] >= need][:PICKS_MAX]
    ids = [s["symbol"] for s in strong]
    weak = set()
    for (
        s
    ) in ok:  # too few strong ones: fill up to the minimum with the best of the rest, flagged weak
        if len(ids) >= PICKS_MIN:
            break
        if s["symbol"] not in ids:
            ids.append(s["symbol"])
            weak.add(s["symbol"])
    return [s | {"chosen": s["symbol"] in ids, "weak": s["symbol"] in weak} for s in ok]


REC_N = 10  # the Recommended page's short list, which the Trades test buys from


def exclude_config() -> dict:
    """[exclude] of config/recommended.toml: the stages kept out of the Recommended list (and so out of Trades and Telegram). On by default."""
    import tomllib

    from ..config import CONFIG_DIR

    with open(CONFIG_DIR / "recommended.toml", "rb") as f:
        c = tomllib.load(f).get("exclude", {})
    return {"enabled": bool(c.get("enabled", True)), "stages": [str(x).lower() for x in c.get("stages", ["late", "falling"])]}


def diversify_config() -> dict:
    """[diversify] of config/recommended.toml: at most `top5_per_sector` of one sector in the top 5 and `top10_per_sector` in the top 10."""
    import tomllib

    from ..config import CONFIG_DIR

    with open(CONFIG_DIR / "recommended.toml", "rb") as f:
        c = tomllib.load(f).get("diversify", {})
    return {"enabled": bool(c.get("enabled", False)), "top5_per_sector": int(c.get("top5_per_sector", 2)),
            "top10_per_sector": int(c.get("top10_per_sector", 3))}  # fmt: skip


def diversify(cands: list[dict], sectors: dict[str, str], cfg: dict, n: int) -> tuple[list[dict], list[dict]]:
    """The ranked candidates (best first) with the sector caps applied place by place: for each place the best stock left whose
    sector is not yet full (2 in the top 5, 3 in the top 10; no cap below 10). A stock skipped for its sector moves down and is marked
    skip_reason = "sector cap" with the rank it had (orig_rank). Stocks without a sector are never capped. If every stock left would
    break the cap, the best one is taken anyway (never a shorter list). Returns (the first `n` rows re-ranked, the stocks that were
    skipped for a sector but did not make the list)."""
    remaining = [dict(c, orig_rank=c["rank"]) for c in cands]
    out: list[dict] = []
    counts: dict[str, int] = {}
    blocked: set[str] = set()
    while remaining and len(out) < n:
        pos = len(out) + 1
        limit = cfg["top5_per_sector"] if pos <= 5 else cfg["top10_per_sector"] if pos <= 10 else None
        pick = None
        for c in remaining:
            s = sectors.get(c["symbol"])
            if limit is None or s is None or counts.get(s, 0) < limit:
                pick = c
                break
            blocked.add(c["symbol"])
        pick = pick or remaining[0]
        remaining.remove(pick)
        s = sectors.get(pick["symbol"])
        if s is not None:
            counts[s] = counts.get(s, 0) + 1
        out.append(pick)
    for k, r in enumerate(out, 1):
        r["rank"] = k
        r["skip_reason"] = "sector cap" if r["symbol"] in blocked else None
    skipped = [{"symbol": c["symbol"], "orig_rank": c["orig_rank"], "sector": sectors.get(c["symbol"]), "reason": "sector cap"}
               for c in remaining if c["symbol"] in blocked]  # fmt: skip
    return out, skipped


def held_map(conn, market: str) -> dict[str, str]:
    """Symbols you hold now: "slot" = an open Trades position, "holding" = an Existing holding (a slot wins when both)."""
    held = {s: "holding" for (s,) in conn.execute("SELECT symbol FROM holdings_existing WHERE market = %s AND active", (market,))}
    for (s,) in conn.execute("SELECT t.symbol FROM trades t JOIN trade_accounts a ON a.id = t.account_id WHERE a.market = %s AND t.status = 'open'", (market,)):
        held[s] = "slot"
    return held


def recommended_top(conn, market: str, n: int = REC_N, created_before: dt.datetime | None = None,
                    timing: bool = True, champion: bool | None = None) -> dict:  # fmt: skip
    """The top `n` of the Recommended stocks page, from the latest stored model run (or the latest one made
    before `created_before`, for a list frozen before a market open): the chosen pool stocks by ensemble
    rank, then the whole universe's top by ensemble, without repeats. The page and the Trades test both call
    this, so they cannot differ. Returns {"run": {id, as_of, created_at} | None, "rows": [...], "order": "ensemble" | "meta" | "calibrated"}.
    `champion`: None = the order in force (the old ranking, or the meta model's once approved and gated, research/observe_champion.py),
    False = always the old ranking, True = the meta model's order whatever the gate says (the nightly shadow). The reorder happens before the
    sector cap and the buy-day filters, which still apply to the reordered list."""
    q = "SELECT id, created_at, as_of, picks, top, walk FROM pool_runs WHERE market = %s"
    args: list = [market]
    if created_before is not None:
        q += " AND created_at < %s"
        args.append(created_before)
    row = conn.execute(q + " ORDER BY created_at DESC LIMIT 1", args).fetchone()
    if row is None:
        return {"run": None, "rows": [], "order": "ensemble", "wildcards": [], "sector_skipped": [], "stage_excluded": [], "driver_warning": None}
    rid, created, as_of, picks, top, walk = row
    chosen = sorted((p for p in picks or [] if p.get("scored") and p.get("chosen")),
                    key=lambda p: (-p["ensemble_pct"], p["symbol"]))  # fmt: skip
    rows: list[dict] = []
    seen: set[str] = set()
    for origin, lst in (("chosen", chosen), ("top", top or [])):
        for p in lst:
            if p["symbol"] in seen:
                continue
            seen.add(p["symbol"])
            rows.append({"rank": len(rows) + 1, "symbol": p["symbol"], "origin": origin, "close": p.get("close"),
                         "ensemble_pct": p.get("ensemble_pct"), "agree": p.get("agree"), "voters": p.get("voters"),
                         "weak": bool(p.get("weak")), "why": p.get("why"), "p": p.get("p"), "exp": p.get("exp")})  # fmt: skip
    from . import observe_champion

    rows, order = observe_champion.reorder(conn, market, rows, as_of, created_before, champion)
    observe_champion.attach_chance(conn, market, rows, (walk or {}).get("voters"))
    from . import stage

    ecfg, tm, excluded = exclude_config(), None, []
    if ecfg["enabled"] and rows:  # Late and Falling picks are measured losers in the paper test (PR C, 24 Nov 2026): out of the list, still in the pool
        tm = stage.annotate(conn, market, as_of, [r["symbol"] for r in rows])
        kept = []
        for r in rows:
            t = tm.get(r["symbol"])
            if t and t["stage"] in ecfg["stages"]:
                excluded.append({"symbol": r["symbol"], "orig_rank": r["rank"], "stage": t["stage"], "label": t["label"], "why": t["why"]})
            else:
                kept.append(r)
        rows = [r | {"rank": k} for k, r in enumerate(kept, 1)]
    sectors = movers.sectors_map(conn, market) if rows else {}
    dcfg = diversify_config()
    skipped: list[dict] = []
    if dcfg["enabled"]:
        rows, skipped = diversify(rows, sectors, dcfg, n)
    else:
        rows = rows[:n]
    held = held_map(conn, market) if rows else {}
    for r in rows:
        r["sector"] = sectors.get(r["symbol"])
        r["held"] = held.get(r["symbol"])
    if rows:  # the lanes behind each row and their status (focus plan section 1): the page, Trades and Telegram read the same
        from . import lanes

        lanes.attach(conn, market, rows, as_of, created_before)
    if timing and rows:  # stage chip and entry hint, from prices up to the run's day only (hub plan, phase A)
        tm = tm if tm is not None else stage.annotate(conn, market, as_of, [r["symbol"] for r in rows])
        for r in rows:
            r["timing"] = tm.get(r["symbol"])
    return {"run": {"id": rid, "as_of": as_of, "created_at": created.isoformat(timespec="seconds")}, "order": order,
            "rows": rows, "sector_skipped": skipped, "stage_excluded": excluded, "driver_warning": driver_warning(rows),
            # the New listings lane's candidates, in order (the wildcard is the first that passes `wildcard_pick`)
            "wildcards": wildcards(conn, market, as_of, created_before) if wildcard_count() > 0 else []}  # fmt: skip


# ----------------------------------------------------------------------------- the New listings wildcard (hub plan phase E)


def wildcard_count() -> int:
    """How many wildcard rows the page and the Trades buy day show (config/trades.toml [buy_day] wildcard_new_listing)."""
    import tomllib

    from ..config import CONFIG_DIR

    with open(CONFIG_DIR / "trades.toml", "rb") as f:
        return int(tomllib.load(f).get("buy_day", {}).get("wildcard_new_listing", 0))


def wildcards(conn, market: str, as_of: dt.date, created_before: dt.datetime | None = None) -> list[dict]:
    """The "New listings" lane's candidates in order: its active pool entries (added within `active_days` of `as_of`),
    listing_breakout before listing_momentum, then best rank, newest first. Only entries that existed at `created_before`."""
    lane = new_listings.load_config()["lane"]
    q = ("SELECT symbol, detail, rank, added_on, note FROM recommended_pool WHERE market = %s AND source = 'new_listing' "
         "AND removed_at IS NULL AND added_on <= %s AND added_on >= %s")  # fmt: skip
    args: list = [market, as_of, as_of - dt.timedelta(days=int(lane["active_days"]))]
    if created_before is not None:
        q += " AND created_at < %s"
        args.append(created_before)
    rows = conn.execute(q + " ORDER BY (detail <> 'listing_breakout'), added_on DESC, rank NULLS LAST, symbol", args).fetchall()
    out, seen = [], set()
    for sym, rule, rk, added, note in rows:
        if sym not in seen:
            seen.add(sym)
            out.append({"symbol": sym, "rule": rule, "rank": rk, "added_on": added, "note": note})
    return out


def lockup_in_hold(conn, market: str, symbol: str, as_of: dt.date) -> dict | None:
    """The first lock-up expiry (estimated or not) from just before `as_of` to the end of the lane's hold, or None."""
    from .evaluator import hold_calendar_days

    end = as_of + dt.timedelta(days=hold_calendar_days(int(new_listings.load_config()["lane"]["hold_sessions"])))
    got = new_listings.upcoming(conn, market, symbol, as_of - dt.timedelta(days=3), end)
    return got[0] if got else None


def wildcard_pick(conn, market: str, as_of: dt.date, cands: list[dict], verdicts: dict, held=frozenset(), n: int | None = None) -> list[dict]:
    """The wildcard row(s): the first lane candidates, in order, that are not red, not held and have no lock-up expiry inside the
    hold. The page and the Trades buy day both call this with their own verdicts, so they choose the same stock."""
    n = wildcard_count() if n is None else n
    out = []
    for c in cands:
        if len(out) >= n:
            break
        v = verdicts.get(c["symbol"])
        verdict = v.get("verdict") if isinstance(v, dict) else v
        if verdict == "red" or c["symbol"] in held:
            continue
        lock = lockup_in_hold(conn, market, c["symbol"], as_of)
        if lock:
            continue
        out.append(c)
    return out


# ----------------------------------------------------------------------------- signals registry


def write_signals(
    conn,
    market: str,
    test: pd.DataFrame,
    latest: pd.DataFrame,
    names: list[str],
    as_of: pd.Timestamp,
) -> int:
    """Puts each model's picks into signals_daily (ml_<model>, ml_ensemble) so `jineeei baskets` scores
    them like any other signal: the last session of every test week (out-of-sample scores only) and
    the latest day (the model trained on everything)."""
    n = 0
    if not test.empty:
        week_end = test.groupby(test["as_of"].dt.to_period("W"))["as_of"].max()
        weekly = test[test["as_of"].isin(week_end.to_numpy())]
        for day, g in weekly.groupby("as_of"):
            for name in [*names, "ensemble"]:
                if name in g:
                    n += signals.write(
                        conn, market, f"ml_{name}", day.date(), g.set_index("symbol")[name]
                    )
    if not latest.empty:
        for name in names:
            if f"p_{name}" in latest:
                n += signals.write(
                    conn,
                    market,
                    f"ml_{name}",
                    as_of.date(),
                    latest.set_index("symbol")[f"p_{name}"],
                )
        n += signals.write(
            conn, market, "ml_ensemble", as_of.date(), latest.set_index("symbol")["ens"]
        )
    return n


# ----------------------------------------------------------------------------- run



def write_return_signals(conn, market: str, scored: pd.DataFrame | None) -> int:
    """The 2-week return model's weekly picks into signals_daily as `ml_returns` (out-of-sample scores only: the last session of every test week), so
    `jineeei baskets` scores them and the Exit study can follow them as their own entry set."""
    if scored is None or scored.empty or "score" not in scored:
        return 0
    week_end = scored.groupby(scored["as_of"].dt.to_period("W"))["as_of"].max()
    n = 0
    for day, g in scored[scored["as_of"].isin(week_end.to_numpy())].groupby("as_of"):
        n += signals.write(conn, market, "ml_returns", day.date(), g.set_index("symbol")["score"])
    return n

def _last_run(conn, market: str, as_of: dt.date | None = None) -> dict | None:
    """The newest stored run; with `as_of`, the newest one made for a session on or before it."""
    r = conn.execute("SELECT id, created_at, params, walk FROM pool_runs WHERE market = %s "
                     "AND (%s::date IS NULL OR as_of <= %s::date) ORDER BY as_of DESC, created_at DESC LIMIT 1",
                     (market, as_of, as_of)).fetchone()  # fmt: skip
    return None if r is None else {"id": r[0], "created_at": r[1], "params": r[2], "walk": r[3]}


def purge_young_labels(table: pd.DataFrame, sessions: int) -> pd.DataFrame:
    """Point in time: leaves the label columns empty on the newest `sessions` sessions of the table, whose outcomes were measured with
    prices after the day being rebuilt."""
    cols = [c for c in ("hit", "net", "held", "ret10", "ret10_x") if c in table]
    if not cols or table.empty:
        return table
    days = sorted(table["as_of"].unique())
    young = set(days[-sessions:])
    table.loc[table["as_of"].isin(young), cols] = np.nan
    return table


def run(conn, market: str, force_walk: bool = False, now: dt.datetime | None = None, as_of: dt.date | None = None) -> dict:
    """Refreshes the pool, tests the models on history (at most weekly), scores the pool and stores the run.

    `as_of` rebuilds a PAST session point in time: only features up to that close, the youngest labels purged, the history of the
    newest run on or before it, and no paper shadow (a list written afterwards is not a forecast)."""
    paper.float_numeric(conn)
    t0 = time.time()
    now = now or dt.datetime.now(dt.UTC)
    if as_of is not None:
        have = conn.execute("SELECT id FROM pool_runs WHERE market = %s AND as_of = %s LIMIT 1", (market, as_of)).fetchone()
        if have:
            return {"ok": True, "id": have[0], "as_of": as_of, "pool": 0, "chosen": 0, "note": None, "seconds": 0.0, "skipped": "already scored"}
    ref = pool.refresh(conn, market, as_of)
    last = ref.get("as_of")
    if last is None:
        return {"ok": False, "reason": ref.get("reason", "no prices")}
    icfg = integrated_config()
    table = feature_table(conn, market, last - dt.timedelta(days=365 * HISTORY_YEARS),
                          study=bool(icfg["enabled"] and lightgbm_available()))  # fmt: skip
    if as_of is not None:
        table = table[table["as_of"] <= pd.Timestamp(as_of)].copy()
    if table.empty:
        return {"ok": False, "reason": "the feature table is empty: run `jineeei features` first"}
    feat_day = pd.Timestamp(table["as_of"].max())
    if as_of is not None and feat_day.date() != as_of:
        return {"ok": False, "reason": f"no {market} features for {as_of} (newest before it: {feat_day.date()}); run `jineeei features` for that day first"}
    labels = outcomes(conn, market, table["as_of"].min().date(), feat_day.date())
    table = table.merge(
        labels, left_on=["as_of", "symbol"], right_on=["as_of", "symbol"], how="left"
    )
    rcfg = returns.load_config()
    try:  # the 2-week return labels (ret10, ret10_x); without them the return models are skipped, the classification test is not
        rl = returns.label_frame(conn, market, table["as_of"].min().date(), feat_day.date(), rcfg)
        table = table.merge(rl[["as_of", "symbol", "ret10", "ret10_x"]], on=["as_of", "symbol"], how="left")
    except Exception:
        log.exception("return labels failed for %s", market)
    if as_of is not None:
        table = purge_young_labels(table, max(HORIZON, 10) + 1)
    factories = model_factories(study=_cols(table) != INPUT_COLS)
    params = {"target": TARGET, "stop": STOP, "horizon": HORIZON, "cost": COSTS.get(market), "top_k": TOP_K,
              "models": list(factories), "lightgbm": lightgbm_available(), "integrated_approved": bool(icfg["approved"]),
              "returns": {"target": rcfg["label"]["target"], "kind": returns.model_kind(rcfg), "rank_by": rcfg["models"]["rank_by"], "quantiles": rcfg["models"]["quantiles"],
                          "cost": returns.cost_of(rcfg, market), "purge": rcfg["walk"]["purge_sessions"]}}  # fmt: skip
    prev = _last_run(conn, market, as_of)
    vol_ok = any(c in table and table[c].notna().any() for c in volatility_config()["baseline_cols"])  # an older stored history lacks the baseline: test again once
    reuse = (prev and prev["walk"] and not force_walk and prev["params"].get("models") == params["models"]
             and (not vol_ok or VOL in (prev["walk"].get("models") or {}))
             and prev["params"].get("integrated_approved") == params["integrated_approved"]
             and prev["params"].get("returns") == params["returns"] and "returns" in prev["walk"]  # an older stored history has no return models: test again once
             and (as_of is not None or (now - prev["created_at"]).days < WALK_REUSE_DAYS))  # fmt: skip
    test = pd.DataFrame()
    if reuse:
        hist = prev["walk"]
    else:
        hist, test = history_with_test(table, factories, icfg, rcfg)
    pool_rows = pool.active(conn, market, last)
    rows, latest, top = score_pool(table, factories, hist, pool_rows, feat_day)
    params["expected_return"] = attach_expected(table, latest, rows, top, hist.get("returns"), rcfg)
    scored = choose(rows)
    params["signals_written"] = write_signals(conn, market, test, latest, [n for n in factories if not n.startswith(INT)], feat_day)
    try:
        params["signals_written"] += write_return_signals(conn, market, test.attrs.get("returns_test"))
    except Exception:
        log.exception("ml_returns signals failed")
        conn.rollback()
    note = None
    if not hist.get("ok"):
        note = hist.get("reason")
    elif not any(
        v.get("verdict") == "above luck" for k, v in hist["models"].items() if k in factories
    ):
        note = "No model beat luck on history yet, so these picks are experimental: treat them as a ranking, not advice."
    params["history_reused"] = bool(reuse)
    if as_of is not None:
        params["rebuilt_as_of"] = as_of.isoformat()
        note = "Rebuilt point in time after the session: " + (note or "scored with only what was known then.")
    params["seconds"] = round(time.time() - t0, 1)
    row = conn.execute(
        "INSERT INTO pool_runs (market, as_of, params, models, picks, walk, note, top) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
        (market, feat_day.date(), _dumps(params), _dumps(hist.get("models", {})),
         _dumps(scored), _dumps(hist), note, _dumps(top))).fetchone()  # fmt: skip
    conn.commit()
    ints, shadow = [n for n in factories if n.startswith(INT)], None
    if ints and not latest.empty and as_of is None:  # the challenger's paper shadow: its own record for the lane review, whatever the gate says
        from . import integrated_shadow

        shadow = integrated_shadow.save(conn, market, feat_day.date(), integrated_shadow.top_symbols(latest, ints))
    return {"ok": True, "id": row[0], "as_of": feat_day.date(), "pool": len(pool_rows), "chosen": sum(1 for s in scored if s.get("chosen")),
            "note": note, "seconds": params["seconds"], "refresh": ref, "integrated_shadow": shadow}  # fmt: skip
