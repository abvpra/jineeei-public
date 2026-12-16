"""The 2-week return objective: labels, models, ranking and judging (13 Nov 2026 change of objective).

Instead of "+10% before -5%" the models predict the 10-session return and are judged by what a basket of their best picks earned:

  Labels (point in time, adjusted prices): ret10 = close(session 10) / open(next session) - 1 - the market's round-trip cost;
  ret10_x = ret10 minus the benchmark's return over the SAME entry date and exit date, after the same round-trip cost (India NIFTY 500, US SPY).
  Models: a mean regression and quantile models (10 / 50 / 90) - LightGBM when installed, else pure-numpy ridge and linear quantile
  regression (the server has no scikit-learn). Walk-forward, training rows end `purge_sessions` before each test month.
  Ranking: the predicted median, or median / (90th - 10th percentile) ("return per risk").
  Judging: per-day rank correlation (Spearman IC: mean, share of days above 0), decile calibration (predicted vs realised mean), coverage of the
  10-90 range, and the weekly top-5 basket's mean / median / worst-10% return after costs against random liquid stocks, the most volatile
  stocks and the current model, with a paired bootstrap over the held-out weeks. A model passes only by beating BOTH baselines
  (random, most volatile) on the basket MEAN and MEDIAN, with the bootstrap's confidence on the mean.

Nothing in this module changes a ranking: config/returns.toml, research/observe_champion.py (approval + weekly gate) decide that."""

from __future__ import annotations

import datetime as dt
import logging
import tomllib
import warnings

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR

log = logging.getLogger(__name__)
CLIP = (-0.9, 2.0)  # a return outside this is a data error (splits missed), as in features.py


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "returns.toml", "rb") as f:
        return tomllib.load(f)


def effective_config(conn, cfg: dict | None = None) -> dict:
    """config/returns.toml with the console approval (`jineeei observe --approve returns`) laid over `[approval]`: the newest row wins over the file."""
    from . import observe

    cfg = cfg if cfg is not None else load_config()
    try:
        row = observe.approvals(conn).get("returns")
    except Exception:  # the migration is not applied yet: the file decides
        log.warning("observe_approvals unreadable; using config/returns.toml", exc_info=True)
        conn.rollback()
        return cfg
    if row is None:
        return cfg
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    cfg["approval"]["approved"] = row["value"]
    if row["value"] and row["approved_on"]:
        cfg["approval"]["approved_on"] = row["approved_on"].isoformat()
    return cfg


def target_col(cfg: dict) -> str:
    t = cfg["label"]["target"]
    if t not in ("ret10", "ret10_x"):
        raise ValueError(f"[label] target must be ret10 or ret10_x, not {t!r}")
    return t


def cost_of(cfg: dict, market: str) -> float:
    return float(cfg["cost"].get(market, 0.002))


def _num(x, nd: int = 5):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


# ----------------------------------------------------------------------------- labels (point in time)
def make_labels(entry_open, close_h, cost: float, bench0=None, bench_h=None, bench_cost: float | None = None) -> dict:
    """The two labels of one stock from the prices of its window. `entry_open` = adjusted open of the entry session, `close_h` = adjusted close of
    session `horizon`; `bench0` = the benchmark's price at that same entry (its open of the same session), `bench_h` = its close on the same last session.
    NaN where an input is missing (no label, never a guess). The round-trip cost is taken off BOTH sides (`bench_cost` defaults to `cost`): ret10 is the
    stock's net return, bench10 the benchmark's net return over the same dates, ret10_x their difference."""
    e, c = float(entry_open), float(close_h)
    ok = np.isfinite(e) and e > 0 and np.isfinite(c) and c > 0
    ret = float(np.clip(c / e - 1, *CLIP)) - cost if ok else np.nan
    b0, bh = (float(bench0) if bench0 is not None else np.nan), (float(bench_h) if bench_h is not None else np.nan)
    bc = cost if bench_cost is None else bench_cost
    bench = bh / b0 - 1 - bc if np.isfinite(b0) and b0 > 0 and np.isfinite(bh) and bh > 0 else np.nan
    return {"ret10": ret, "bench10": bench, "ret10_x": ret - bench if np.isfinite(ret) and np.isfinite(bench) else np.nan}


def benchmark_name(cfg: dict, market: str) -> str:
    return cfg.get("benchmark", {}).get(market, "NIFTY 500" if market == "IN" else "SPY")


def benchmark_bars(conn, market: str, start: dt.date, end: dt.date, cfg: dict | None = None) -> pd.DataFrame:
    """The benchmark's own daily bars: index `date` (Timestamp), columns `open` and `close` (SPY adjusted). India = the NSE index named in
    config/returns.toml [benchmark] (NIFTY 500), US = SPY. Only the days it really has a row for: a missing day is a gap, never filled."""
    from . import data

    cfg = cfg or load_config()
    name = benchmark_name(cfg, market)
    if market == "IN":
        df = data.query("SELECT trade_date, open, close FROM index_daily WHERE market = 'IN' AND index_name = %s AND trade_date BETWEEN %s AND %s ORDER BY 1", (name, start, end), conn)
        if df.empty:
            return pd.DataFrame(columns=["open", "close"], dtype=float)
        o, c = df["open"].astype(float), df["close"].astype(float)
    else:
        df = data.prices("US", start, end, symbols=[name], conn=conn)
        if df.empty:
            return pd.DataFrame(columns=["open", "close"], dtype=float)
        f = (df["adj_close"].astype(float) / df["close"].astype(float)).where(df["close"].astype(float) > 0)
        o, c = df["open"].astype(float) * f, df["adj_close"].astype(float)
    out = pd.DataFrame({"open": o.where(o > 0).to_numpy(), "close": c.where(c > 0).to_numpy()}, index=pd.to_datetime(df["trade_date"]))
    return out[~out.index.duplicated(keep="last")].sort_index()


def bench_window(bars: pd.DataFrame, entry_date, exit_date) -> dict | None:
    """The benchmark's price at the stock's entry and at its last session, on exactly those dates: its open on the entry date (the stock is bought at
    that session's open) and its close on the exit date. If the open is missing, the benchmark's close of its previous session stands in (`ref` says
    so); if a date itself has no row, there is no benchmark for that window (None): a stale 'last known close' is never used."""
    if bars is None or not len(bars):
        return None
    t0, t1 = pd.Timestamp(entry_date), pd.Timestamp(exit_date)
    if t0 not in bars.index or t1 not in bars.index:
        return None
    close = bars.loc[t1, "close"]
    entry, ref, entry_day = bars.loc[t0, "open"], "open", t0
    if not (np.isfinite(entry) and entry > 0):
        i = bars.index.get_loc(t0)
        prev = bars["close"].iloc[i - 1] if i > 0 else np.nan
        if not (np.isfinite(prev) and prev > 0):
            return None
        entry, ref, entry_day = prev, "prev_close", bars.index[i - 1]
    if not (np.isfinite(close) and close > 0):
        return None
    return {"entry": float(entry), "exit": float(close), "ref": ref, "entry_date": entry_day.date(), "exit_date": t1.date()}


def label_frame(conn, market: str, start: dt.date, end: dt.date, cfg: dict | None = None, universe: str | None = None, symbols: list[str] | None = None) -> pd.DataFrame:
    """ret10, bench10 and ret10_x for every liquid stock and decision day in [start, end]: buy the next session's adjusted open, value at the adjusted
    close of session `horizon` (the entry session is session 1). Days too close to the end of the data have no label and are left out. Only prices
    up to the label's own last session are read for it; the features of the decision day never see them."""
    from . import data

    cfg = cfg or load_config()
    h = int(cfg["label"]["horizon"])
    cost = cost_of(cfg, market)
    span = (start - dt.timedelta(days=5), end + dt.timedelta(days=int(h * 1.6) + 10))
    px = data.prices(market, *span, symbols=symbols, conn=conn) if symbols else data.prices(market, *span, universe=universe or f"{market}_LIQ", conn=conn)  # `symbols` = just those stocks (any universe)
    cols = ["as_of", "symbol", "ret10", "bench10", "ret10_x"]
    if px.empty:
        return pd.DataFrame(columns=cols)
    f = (px["adj_close"] / px["close"]).where(px["close"] > 0)
    px = px.assign(ao=px["open"] * f)
    ao = px.pivot_table(index="trade_date", columns="symbol", values="ao", aggfunc="last").sort_index()
    ac = px.pivot_table(index="trade_date", columns="symbol", values="adj_close", aggfunc="last").sort_index().reindex(index=ao.index, columns=ao.columns)
    dates = pd.DatetimeIndex(ao.index)
    A, C = ao.to_numpy(float), ac.to_numpy(float)
    bars = benchmark_bars(conn, market, start - dt.timedelta(days=15), end + dt.timedelta(days=int(h * 1.6) + 10), cfg)
    Bo = bars["open"].reindex(dates).to_numpy(float) if len(bars) else np.full(len(dates), np.nan)  # exactly the panel's dates: a missing day stays NaN
    Bc = bars["close"].reindex(dates).to_numpy(float) if len(bars) else np.full(len(dates), np.nan)
    syms = np.asarray(ao.columns)
    rows = []
    for t in range(len(dates) - h):
        if dates[t] < pd.Timestamp(start) or dates[t] > pd.Timestamp(end):
            continue
        entry, close = A[t + 1], C[t + h]
        ok = np.isfinite(entry) & (entry > 0) & np.isfinite(close) & (close > 0)
        if not ok.any():
            continue
        ret = np.clip(close[ok] / entry[ok] - 1, *CLIP) - cost
        b0 = Bo[t + 1] if np.isfinite(Bo[t + 1]) and Bo[t + 1] > 0 else Bc[t]  # the benchmark's open of the entry session; its previous close only if that open is missing
        b = Bc[t + h] / b0 - 1 - cost if np.isfinite(b0) and b0 > 0 and np.isfinite(Bc[t + h]) and Bc[t + h] > 0 else np.nan  # same window, same cost as the stock
        rows.append(pd.DataFrame({"as_of": dates[t], "symbol": syms[ok], "ret10": ret, "bench10": b, "ret10_x": ret - b}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


# ----------------------------------------------------------------------------- models
class _Prep:
    """Median fill + standardise (the same for every numpy model)."""

    def fit_prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med = np.where(np.isfinite(med), med, 0.0)
        Xf = np.where(np.isfinite(X), X, self.med)
        self.mu, sd = Xf.mean(axis=0), Xf.std(axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        return (Xf - self.mu) / self.sd

    def prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        return np.clip((np.where(np.isfinite(X), X, self.med) - self.mu) / self.sd, -6, 6)


class RidgeReg(_Prep):
    """Ridge regression on standardised inputs (closed form): the mean model of the numpy fallback."""

    def __init__(self, lam: float = 30.0):
        self.lam = lam

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeReg:
        Z = np.hstack([np.ones((len(X), 1)), np.clip(self.fit_prep(X), -6, 6)])
        reg = self.lam * np.eye(Z.shape[1])
        reg[0, 0] = 0.0
        self.w = np.linalg.solve(Z.T @ Z + reg, Z.T @ np.asarray(y, float))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(X), 1)), self.prep(X)]) @ self.w


class QuantReg(_Prep):
    """Linear quantile regression for quantile `tau` (iteratively re-weighted least squares on the pinball loss, ridge-shrunk), pure numpy."""

    def __init__(self, tau: float, lam: float = 30.0, iters: int = 15, eps: float = 0.002):
        self.tau, self.lam, self.iters, self.eps = tau, lam, iters, eps

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantReg:
        y = np.asarray(y, float)
        Z = np.hstack([np.ones((len(X), 1)), np.clip(self.fit_prep(X), -6, 6)])
        reg = self.lam * np.eye(Z.shape[1])
        reg[0, 0] = 0.0
        w = np.zeros(Z.shape[1])
        w[0] = float(np.quantile(y, self.tau))  # start at the unconditional quantile
        for _ in range(self.iters):
            r = y - Z @ w
            wt = np.where(r >= 0, self.tau, 1 - self.tau) / np.maximum(np.abs(r), self.eps)
            new = np.linalg.solve(Z.T @ (Z * wt[:, None]) + reg, Z.T @ (wt * y))
            done = np.abs(new - w).max() < 1e-7
            w = new
            if done:
                break
        self.w = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(X), 1)), self.prep(X)]) @ self.w


class LgbmReg:
    """LightGBM through its native API: objective 'regression' (the mean) or 'quantile' with alpha = tau."""

    def __init__(self, cfg: dict, tau: float | None = None):
        g = cfg["lgbm"]
        self.p = {"objective": "regression" if tau is None else "quantile", "num_leaves": int(g["leaves"]), "learning_rate": float(g["learning_rate"]),
                  "min_data_in_leaf": int(g["min_leaf"]), "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": float(g["l2"]),
                  "verbose": -1, "num_threads": 4, "seed": 7}  # fmt: skip
        if tau is not None:
            self.p["alpha"] = float(tau)
        self.rounds = int(g["rounds"])

    def fit(self, X: np.ndarray, y: np.ndarray) -> LgbmReg:
        import lightgbm as lgb

        self.b = lgb.train(self.p, lgb.Dataset(np.asarray(X, np.float32), label=np.asarray(y, float), free_raw_data=True), num_boost_round=self.rounds)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.b.predict(np.asarray(X, np.float32))


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


def model_kind(cfg: dict) -> str:
    k = cfg["models"]["kind"]
    if k == "lgbm":
        return "lgbm"
    if k == "numpy":
        return "numpy"
    return "lgbm" if lightgbm_available() else "numpy"


class ReturnModel:
    """A mean model and one model per quantile, fitted together. `predict` gives {"mean", "q10", "q50", "q90"} (named by the configured quantiles)
    with the quantiles sorted per row so the range never crosses."""

    def __init__(self, cfg: dict, kind: str | None = None):
        self.cfg, self.kind = cfg, kind or model_kind(cfg)
        self.qs = [float(q) for q in cfg["models"]["quantiles"]]
        self.names = [f"q{round(q * 100)}" for q in self.qs]

    def _mk(self, tau: float | None):
        if self.kind == "lgbm":
            return LgbmReg(self.cfg, tau)
        n = self.cfg["numpy"]
        return RidgeReg(float(n["ridge"])) if tau is None else QuantReg(tau, float(n["ridge"]), int(n["iters"]), float(n["eps"]))

    def fit(self, X: np.ndarray, y: np.ndarray) -> ReturnModel:
        y = np.asarray(y, float)
        w = float(self.cfg["models"].get("winsor", 0.0))
        lo, hi = (np.quantile(y, [w, 1 - w]) if w > 0 and len(y) > 50 else (y.min(), y.max()))
        self.mean = self._mk(None).fit(X, np.clip(y, lo, hi))
        self.q = [self._mk(t).fit(X, y) for t in self.qs]
        return self

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        Q = np.sort(np.column_stack([m.predict(X) for m in self.q]), axis=1)
        return {"mean": self.mean.predict(X), **{n: Q[:, i] for i, n in enumerate(self.names)}}


def max_rows_for(cfg: dict, kind: str | None = None) -> int:
    """Training rows per fold: `[models] max_rows` for LightGBM, the smaller `[numpy] max_rows` for the numpy fallback (its quantile fits are
    iterative)."""
    kind = kind or model_kind(cfg)
    return int(cfg["numpy"].get("max_rows", cfg["models"]["max_rows"])) if kind == "numpy" else int(cfg["models"]["max_rows"])


def rank_score(q: dict[str, np.ndarray], cfg: dict) -> np.ndarray:
    """The ranking score: the predicted median, or the median per unit of spread (90th - 10th percentile, never below `min_spread`)."""
    mid = q["q50"]
    if cfg["models"]["rank_by"] == "per_risk":
        return mid / np.maximum(q[f"q{round(float(cfg['models']['quantiles'][-1]) * 100)}"] - q[f"q{round(float(cfg['models']['quantiles'][0]) * 100)}"],
                                float(cfg["models"]["min_spread"]))  # fmt: skip
    return mid


def lo_hi(cfg: dict) -> tuple[str, str]:
    qs = cfg["models"]["quantiles"]
    return f"q{round(float(qs[0]) * 100)}", f"q{round(float(qs[-1]) * 100)}"


# ----------------------------------------------------------------------------- walk-forward
def walk_forward(table: pd.DataFrame, cols: list[str], cfg: dict, target: str | None = None, *, day_col: str = "as_of", kind: str | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Out-of-sample predictions: each calendar month is scored by a model trained only on days that ended `purge_sessions` sessions before the
    month began (the label looks `horizon` sessions ahead). Returns the test frame (the table's rows plus mean, q10, q50, q90, score) and the folds."""
    w = cfg["walk"]
    target = target or target_col(cfg)
    lab = table.dropna(subset=[target])
    days = pd.DatetimeIndex(sorted(lab[day_col].unique()))
    empty = lab.head(0).assign(**{c: pd.Series(dtype=float) for c in ("mean", *lo_hi(cfg), "q50", "score")})
    if len(days) < int(w["min_train_days"]) + 20:
        return empty, []
    months = sorted({(d.year, d.month) for d in days})[-int(w["test_months"]):]
    max_rows = max_rows_for(cfg, kind)
    parts, folds = [], []
    for y, m in months:
        in_month = days[(days.year == y) & (days.month == m)]
        if not len(in_month):
            continue
        first = days.get_loc(in_month[0])
        cutoff = first - int(w["purge_sessions"]) - 1
        if cutoff < int(w["min_train_days"]):
            continue
        train = lab.loc[lab[day_col] <= days[cutoff]]
        test = lab.loc[lab[day_col].isin(in_month)].copy()
        if len(train) < 200 or test.empty:
            continue
        if len(train) > max_rows:
            train = train.sample(max_rows, random_state=3)
        model = ReturnModel(cfg, kind).fit(train[cols].to_numpy(np.float32), train[target].to_numpy(float))
        pred = model.predict(test[cols].to_numpy(np.float32))
        for k, v in pred.items():
            test[k] = v
        test["score"] = rank_score(pred, cfg)
        parts.append(test)
        folds.append({"month": f"{y}-{m:02d}", "train_days": int(cutoff + 1), "train_rows": len(train), "test_rows": len(test)})
    return (pd.concat(parts, ignore_index=True) if parts else empty), folds


def fit_final(table: pd.DataFrame, cols: list[str], cfg: dict, target: str | None = None, kind: str | None = None) -> ReturnModel | None:
    """The model on every labelled row (for scoring tonight's stocks); None when there is too little to fit."""
    target = target or target_col(cfg)
    lab = table.dropna(subset=[target])
    if len(lab) < 200:
        return None
    max_rows = max_rows_for(cfg, kind)
    if len(lab) > max_rows:
        lab = lab.sample(max_rows, random_state=3)
    return ReturnModel(cfg, kind).fit(lab[cols].to_numpy(np.float32), lab[target].to_numpy(float))


def predict_frame(model: ReturnModel, day: pd.DataFrame, cols: list[str], cfg: dict) -> pd.DataFrame:
    """symbol, mean, q10, q50, q90 and score for the rows of `day`."""
    pred = model.predict(day[cols].to_numpy(np.float32))
    out = pd.DataFrame({"symbol": day["symbol"].to_numpy(), **pred})
    out["score"] = rank_score(pred, cfg)
    return out


# ----------------------------------------------------------------------------- judging: rank correlation, deciles, coverage
def daily_ic(df: pd.DataFrame, score: str, y: str, day_col: str = "as_of", min_rows: int = 10) -> pd.Series:
    """Spearman rank correlation between `score` and the realised `y`, one value per day with at least `min_rows` stocks."""
    out = {}
    for d, g in df.groupby(day_col):
        g = g[[score, y]].dropna()
        if len(g) < min_rows or g[score].nunique() < 2 or g[y].nunique() < 2:
            continue
        out[d] = float(g[score].rank().corr(g[y].rank()))
    return pd.Series(out, dtype=float).sort_index()


def ic_summary(ic: pd.Series) -> dict:
    n = len(ic)
    if n == 0:
        return {"days": 0, "mean": None, "share_pos": None, "t": None}
    sd = float(ic.std(ddof=1)) if n > 1 else 0.0
    return {"days": n, "mean": _num(ic.mean()), "share_pos": _num((ic > 0).mean(), 4), "t": _num(ic.mean() / (sd / np.sqrt(n)), 3) if sd > 0 else None}


def decile_table(df: pd.DataFrame, pred: str, y: str, bins: int = 10) -> dict:
    """Pooled deciles of the prediction: the mean prediction against the mean realised outcome in each, and a slope (1.0 = calibrated)."""
    d = df[[pred, y]].dropna()
    if len(d) < bins * 5 or d[pred].nunique() < bins:
        return {"rows": [], "n": len(d), "slope": None, "mean_abs_gap": None, "monotone": None}
    d = d.assign(b=pd.qcut(d[pred].rank(method="first"), bins, labels=False))
    g = d.groupby("b").agg(n=(y, "size"), predicted=(pred, "mean"), realized=(y, "mean"), realized_median=(y, "median")).reset_index(drop=True)
    x = d[pred].to_numpy(float)
    slope = float(np.polyfit(x, d[y].to_numpy(float), 1)[0]) if x.std() > 1e-12 else None
    gaps = (g["predicted"] - g["realized"]).abs()
    rows = [{"decile": i + 1, "n": int(r.n), "predicted": _num(r.predicted), "realized": _num(r.realized), "realized_median": _num(r.realized_median)} for i, r in g.iterrows()]
    return {"rows": rows, "n": len(d), "slope": _num(slope, 3), "mean_abs_gap": _num(gaps.mean()),
            "monotone": bool(g["realized"].is_monotonic_increasing), "top_minus_bottom": _num(g["realized"].iloc[-1] - g["realized"].iloc[0])}  # fmt: skip


def interval_coverage(df: pd.DataFrame, lo: str, hi: str, y: str, nominal: float = 0.8, tol: float = 0.1) -> dict:
    """The share of realised outcomes inside [lo, hi] (the 10-90 range should hold `nominal`), and the shares below and above it."""
    d = df[[lo, hi, y]].dropna()
    if d.empty:
        return {"n": 0, "coverage": None, "below": None, "above": None, "nominal": nominal, "verdict": None}
    below, above = float((d[y] < d[lo]).mean()), float((d[y] > d[hi]).mean())
    cov = 1 - below - above
    verdict = "too narrow" if cov < nominal - tol else "too wide" if cov > nominal + tol else "about right"
    return {"n": len(d), "coverage": _num(cov, 4), "below": _num(below, 4), "above": _num(above, 4), "nominal": nominal, "verdict": verdict,
            "mean_width": _num((d[hi] - d[lo]).mean())}  # fmt: skip


# ----------------------------------------------------------------------------- judging: weekly baskets and the paired bootstrap
def basket_returns(df: pd.DataFrame, score: str, ret: str, k: int, step: int, day_col: str = "as_of", min_rows: int = 30) -> pd.Series:
    """One value per start day (every `step`-th day): the mean `ret` of the `k` highest `score` (ties by symbol). Days with fewer than `min_rows`
    stocks, or fewer than k scored ones, are skipped."""
    days = sorted(df[day_col].unique())[::step]
    out = {}
    for d in days:
        g = df[df[day_col] == d]
        if len(g) < min_rows:
            continue
        g = g.dropna(subset=[score])
        if len(g) < k:
            continue
        top = g.sort_values([score, "symbol"], ascending=[False, True]).head(k)
        r = top[ret].dropna()
        if len(r) >= min(k, 3):
            out[d] = float(r.mean())
    return pd.Series(out, dtype=float).sort_index()


def random_baskets(df: pd.DataFrame, ret: str, k: int, days: list, reps: int, seed: int, day_col: str = "as_of") -> np.ndarray:
    """reps x len(days): the mean `ret` of k random stocks on each day, drawn with a fixed seed (the same names for the same inputs)."""
    rng = np.random.default_rng(seed)
    out = np.full((reps, len(days)), np.nan)
    by = {d: g[ret].dropna().to_numpy(float) for d, g in df.groupby(day_col)}
    for j, d in enumerate(days):
        v = by.get(d)
        if v is None or len(v) < k:
            continue
        idx = np.array([rng.choice(len(v), size=k, replace=False) for _ in range(reps)])
        out[:, j] = v[idx].mean(axis=1)
    return out


def basket_summary(v: pd.Series | np.ndarray) -> dict:
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"weeks": 0, "mean": None, "median": None, "p10": None, "worst10_mean": None, "share_pos": None}
    cut = max(1, int(np.ceil(len(a) * 0.1)))
    return {"weeks": len(a), "mean": _num(a.mean()), "median": _num(np.median(a)), "p10": _num(np.quantile(a, 0.1)), "worst10_mean": _num(np.sort(a)[:cut].mean()),
            "share_pos": _num((a > 0).mean(), 4)}  # fmt: skip


def paired_bootstrap(diff: np.ndarray, reps: int, seed: int) -> dict:
    """Over the held-out weeks: the share of bootstrap draws where the model's mean basket beats the other's, and the share where it trails."""
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return {"weeks": len(d), "better": None, "worse": None, "mean_diff": _num(d.mean()) if len(d) else None}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(reps, len(d)))].mean(axis=1)
    return {"weeks": len(d), "better": _num((means > 0).mean(), 4), "worse": _num((means < 0).mean(), 4), "mean_diff": _num(d.mean())}


def judge(test: pd.DataFrame, cfg: dict, *, ret: str = "ret10", y: str | None = None, score: str = "score", baselines: dict[str, str] | None = None,
          day_col: str = "as_of", k: int | None = None, step: int | None = None, min_weeks: int | None = None, min_rows: int = 30) -> dict:
    """The full judgement of a scored out-of-sample frame: IC, deciles, coverage, the top-k basket against random liquid stocks, the most volatile
    stocks (`baselines["volatility"]` = a score column) and the current model (`baselines["current"]`), the paired bootstrap, and the verdict.
    `ret` = the basket's return column (after costs); `y` = the predicted target (default the configured one).
    Verdict: passed = beat EVERY baseline in `[judge] required` on both the mean and the median basket return, with `confidence` of the bootstrap on
    the mean, over at least `min_weeks` held-out weeks; otherwise failed (or too_few weeks)."""
    j = cfg["judge"]
    k, step, min_weeks = int(k or j["top_k"]), int(step or j["step"]), int(min_weeks or j["min_weeks"])
    y = y or target_col(cfg)
    baselines = baselines or {}
    lo, hi = lo_hi(cfg)
    out: dict = {"ok": True, "k": k, "step": step, "rows": len(test), "target": y}
    ic = daily_ic(test, score, y, day_col, int(cfg["walk"]["min_ic_rows"]))
    out["ic"] = ic_summary(ic)
    out["deciles"] = decile_table(test, "q50", y, int(j["deciles"])) if "q50" in test else None
    out["coverage"] = interval_coverage(test, lo, hi, y, float(j["coverage_nominal"]), float(j["coverage_tol"])) if lo in test and hi in test else None
    model = basket_returns(test, score, ret, k, step, day_col, min_rows)
    weeks = list(model.index)
    out["model"] = basket_summary(model)
    reps, seed = int(j["reps"]), int(j["seed"])
    rnd = random_baskets(test, ret, k, weeks, reps, seed, day_col)
    rnd_week = np.nanmean(rnd, axis=0) if rnd.size else np.array([])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r_mean, r_med = (float(np.nanmean(np.nanmean(rnd, axis=1))), float(np.nanmean(np.nanmedian(rnd, axis=1)))) if rnd.size and np.isfinite(rnd).any() else (None, None)
    out["random"] = basket_summary(rnd_week) | {"mean": _num(r_mean), "median": _num(r_med)}
    vecs: dict[str, pd.Series] = {"random": pd.Series(rnd_week, index=weeks) if len(weeks) else pd.Series(dtype=float)}
    for name, col in baselines.items():
        if col in test:
            vecs[name] = basket_returns(test, col, ret, k, step, day_col, min_rows)
            out[name] = basket_summary(vecs[name])
    vs = {}
    for name, vec in vecs.items():
        common = model.index.intersection(vec.index)
        if len(common) < 2:
            vs[name] = {"weeks": len(common), "beats": None}
            continue
        m, b = model.loc[common], vec.loc[common]
        mean_m, mean_b = float(m.mean()), float(b.mean())
        med_m, med_b = float(m.median()), float(b.median())
        if name == "random":  # the median of a random basket is taken over simulated baskets, not over the expected value
            mean_b, med_b = (r_mean if r_mean is not None else mean_b), (r_med if r_med is not None else med_b)
        boot = paired_bootstrap((m - b).to_numpy(), reps, seed)
        vs[name] = {"weeks": len(common), "mean_diff": _num(mean_m - mean_b), "median_diff": _num(med_m - med_b), "better": boot["better"], "worse": boot["worse"],
                    "beats_mean": bool(mean_m > mean_b), "beats_median": bool(med_m > med_b), "beats": bool(mean_m > mean_b and med_m > med_b)}  # fmt: skip
    out["vs"] = vs
    required = list(j["required"]) + (["current"] if j.get("require_current") else [])
    conf = float(j["confidence"])
    checks, ok = [], len(weeks) >= min_weeks
    for name in required:
        v = vs.get(name)
        good = bool(v and v.get("beats") and (v.get("better") or 0) >= conf)
        checks.append({"name": f"beats {name} on the basket mean and median (and {conf:.0%} of bootstrap draws on the mean)", "ok": good, "value": v})
        ok = ok and good
    out["checks"] = checks
    if len(weeks) < min_weeks:
        out["status"], out["why"] = "too_few", f"{len(weeks)} held-out weeks; {min_weeks} needed"
    else:
        parts = []
        for name in required:
            v = vs.get(name) or {}
            parts.append(f"{name}: {'beats' if v.get('beats') else 'does not beat'} (mean {_pct(v.get('mean_diff'))}, median {_pct(v.get('median_diff'))}, {_share(v.get('better'))} of draws)")
        out["status"] = "passed" if ok else "failed"
        out["why"] = "; ".join(parts)
    return out


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:+.2%}"


def _share(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def text_lines(res: dict | None, title: str = "2-week return model") -> list[str]:
    """The judgement as plain text lines (for the text reports of the pool, the mover model and the observation)."""
    if not res:
        return []
    if not res.get("ok"):
        return [f"{title}: {res.get('reason') or res.get('why') or res.get('status')}"]
    m, ic, dec, cov = res.get("model") or {}, res.get("ic") or {}, res.get("deciles") or {}, res.get("coverage") or {}
    L = [f"{title} ({res.get('target')}, ranked by {res.get('rank_by')}, {res.get('kind')}) — {str(res.get('status', '')).upper()}: {res.get('why')}"]
    L.append(f"  rank correlation {_num_s(ic.get('mean'))} (positive on {_share(ic.get('share_pos'))} of {ic.get('days')} days) · "
             f"decile slope {_num_s(dec.get('slope'))}, top minus bottom {_pct(dec.get('top_minus_bottom'))} · "
             f"10-90 range holds {_share(cov.get('coverage'))} (nominal {_share(cov.get('nominal'))})")
    L.append(f"  top-{res.get('k')} basket after costs over {m.get('weeks')} weeks: mean {_pct(m.get('mean'))}, median {_pct(m.get('median'))}, "
             f"worst 10% of weeks {_pct(m.get('worst10_mean'))}")
    for name in [n for n in ("random", "volatility", "current") if n in res]:
        b = res[name] or {}
        L.append(f"  {name:10} mean {_pct(b.get('mean'))}, median {_pct(b.get('median'))}")
    return L


def _num_s(x) -> str:
    return "n/a" if x is None else f"{x:+.3f}"


# ----------------------------------------------------------------------------- one-call evaluation of a feature table
def evaluate(table: pd.DataFrame, cols: list[str], cfg: dict, *, baselines: dict[str, str] | None = None, day_col: str = "as_of", min_rows: int = 30,
             decorate=None) -> tuple[dict, pd.DataFrame]:  # fmt: skip
    """Walk-forward then judge. `table` must hold the label columns (ret10, and ret10_x when that is the target), the `cols` inputs and any baseline
    score columns. Returns (result, the scored test frame). A table with no label yet gives {"ok": False, "reason": ...}."""
    target = target_col(cfg)
    if target not in table or table[target].notna().sum() < 500:
        return {"ok": False, "status": "too_few", "reason": f"fewer than 500 rows with a {target} label"}, table.head(0)
    test, folds = walk_forward(table, cols, cfg, target, day_col=day_col)
    if test.empty:
        return {"ok": False, "status": "too_few", "reason": "not enough labelled history for a first test month", "folds": folds}, test
    if decorate is not None:  # adds the baseline score columns (the most volatile stocks, the current model) to the scored frame
        test = decorate(test)
    res = judge(test, cfg, baselines=baselines, day_col=day_col, min_rows=min_rows)
    res |= {"folds": folds, "kind": model_kind(cfg), "rank_by": cfg["models"]["rank_by"], "from": str(test[day_col].min().date()), "to": str(test[day_col].max().date())}
    return res, test
