"""Lead-lag study: does one market predict another? (`jineeei world-study`, stored in world_runs.)

Targets (India: NIFTY 50 and NIFTY BANK) and what each one is:
  gap         today's open against yesterday's close. NOT tradable: the open already contains the gap, there is no price to act at.
  open_close  today's close against today's open. Decided at the open: the first target here a trade can use.
  next_day    the next session, close to close (decided at today's close).
  next5 / next21   the next 5 / 21 sessions, close to close.
  us_next     the S&P 500's next session, decided at the Indian close (the reverse direction).

Every input is a number that had ALREADY happened at the decision instant: a series' latest reading with close time <= decision time
(never one of the same calendar date that closes later; the US session of date d closes at 01:30 / 02:30 IST on d+1). Asia that
morning enters as its OPEN gap when it opened before the decision, and as its close when it had closed. Missing = empty, never zero.

Models per target: one-variable regressions per input, a logistic and a LightGBM direction model; baselines: always up, yesterday's
direction, the gap alone. Scored only on the check period (the last 40% of dates), walk-forward: the models are refitted every
`refit_every` sessions on rows whose target had finished before that block started. Luck band: the check-period predictions against
dates shuffled (300 draws), taking the best of ALL models of the target in each draw, so trying many models does not manufacture a pass.
No verdict below `min_events` independent events. Nothing here changes a trade.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from ..collectors import world as collector
from . import pool_eval
from . import world_markets as wm

TARGETS = {
    "gap": {
        "label": "Opening gap (open vs previous close)",
        "decision": "open",
        "horizon": 1,
        "tradable": False,
    },
    "open_close": {
        "label": "Open to close, same day",
        "decision": "open",
        "horizon": 1,
        "tradable": True,
    },
    "next_day": {
        "label": "Close to close, next session",
        "decision": "close",
        "horizon": 1,
        "tradable": True,
    },
    "next5": {"label": "Next 5 sessions", "decision": "close", "horizon": 5, "tradable": True},
    "next21": {"label": "Next 21 sessions", "decision": "close", "horizon": 21, "tradable": True},
    "us_next": {
        "label": "S&P 500 open to close, from the Indian close",
        "decision": "close",
        "horizon": 1,
        "tradable": True,
    },
}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
MIN_TRADES = 30  # a long / flat rule with fewer trades than this has no return worth judging
NOTES = [
    "The opening gap is NOT tradable at the predicted price: the open already includes the gap, so only open to close and the later targets count for trading.",
    "Close to close from today's close cannot see the US session that follows it (it ends 01:30-02:30 IST tomorrow, inside the target): the overnight lead is tradable only as open to close.",
    "The S&P 500 target is that session's open to close: a decision at the Indian close can trade nothing before the US open, so the overnight gap is not part of it.",
    "Verdicts compare with the best of ALL models of that target shuffled 300 times, so a pass has already paid for trying many variants.",
]


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def load_config() -> dict:
    return collector.load_config()["study"]


# ----------------------------------------------------------------------------- the feature table (everything known at the decision instant)
def _asof(
    t_left: np.ndarray, t_right: np.ndarray, v_right: np.ndarray, tol_days: float
) -> np.ndarray:
    """For each decision instant the value of the latest reading at or before it (empty when older than tol_days or none)."""
    idx = np.searchsorted(t_right, t_left, side="right") - 1
    ok = idx >= 0
    out = np.full(len(t_left), np.nan)
    if ok.any():
        age = (t_left[ok] - t_right[idx[ok]]) / np.timedelta64(1, "D")
        vals = v_right[idx[ok]].astype(float)
        out[ok] = np.where(age <= tol_days, vals, np.nan)
    return out


def _next_weekday(d: dt.date) -> dt.date:
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d


def build(
    frames: dict,
    kinds: dict,
    meta: dict,
    cfg: dict,
    home: str,
    own: str,
    decision: str,
    inputs: list[str],
    gap_inputs: list[str],
) -> dict:
    """Rows = the home market's sessions (+ the next weekday when deciding at the open). Returns {X, D, dates, gap_own, home_f, own_f}."""
    hf = frames[home]
    m = meta[home]
    dates = list(hf.index)
    if decision == "open":
        dates.append(_next_weekday(dates[-1]))
        D = np.array(
            [
                np.datetime64(
                    collector.instant(d, m["open_time"], m["tz"]).replace(tzinfo=None), "ns"
                )
                for d in dates
            ]
        )
    else:
        D = (
            hf["close_at"]
            .dt.tz_convert("UTC")
            .dt.tz_localize(None)
            .to_numpy(dtype="datetime64[ns]")
        )
    tol = float(cfg["stale_days"])
    X = pd.DataFrame(index=pd.Index(dates))
    for k in inputs:
        f = frames.get(k)
        if f is None or f.empty:
            X[f"{k}_ret"] = np.nan
            continue
        r = wm.own_returns(f["close"], kinds[k])
        keep = r.notna().to_numpy()
        tr = (
            f["close_at"]
            .dt.tz_convert("UTC")
            .dt.tz_localize(None)
            .to_numpy(dtype="datetime64[ns]")[keep]
        )
        X[f"{k}_ret"] = _asof(D, tr, r.to_numpy()[keep], tol)
    for k in gap_inputs:
        f = frames.get(k)
        if f is None or f.empty or not meta[k].get("open_time"):
            X[f"{k}_gap"] = np.nan
            continue
        prev = f["close"].shift()
        g = (f["open"] / prev - 1) if not wm.is_diff(kinds[k]) else (f["open"] - prev)
        t_open = np.array(
            [
                np.datetime64(
                    collector.instant(d, meta[k]["open_time"], meta[k]["tz"]).replace(tzinfo=None),
                    "ns",
                )
                for d in f.index
            ]
        )
        keep = g.notna().to_numpy()
        X[f"{k}_gap"] = _asof(D, t_open[keep], g.to_numpy()[keep], tol)
    of = frames[own]
    c = of["close"]
    t_own = (
        of["close_at"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    )
    for n in (1, 5, 20):
        r = c.pct_change(n)
        keep = r.notna().to_numpy()
        X[f"own_ret{n}"] = _asof(D, t_own[keep], r.to_numpy()[keep], tol)
    gap_own = pd.Series(np.nan, index=X.index)
    if own == home:
        gap_own.iloc[: len(hf)] = (hf["open"] / hf["close"].shift() - 1).to_numpy()
    return {
        "X": X,
        "D": D,
        "dates": dates,
        "gap_own": gap_own.to_numpy(),
        "home_f": hf,
        "own_f": of,
    }


def targets_for(tid: str, tb: dict, frames: dict, own: str) -> tuple[np.ndarray, np.ndarray]:
    """(y, end instant of each row's target). Rows whose target is not known yet have y = NaN."""
    n = len(tb["dates"])
    y = np.full(n, np.nan)
    end = np.full(n, np.datetime64("NaT", "ns"))
    hf = tb["home_f"]
    nh = len(hf)
    c = hf["close"].to_numpy(dtype=float)
    o = hf["open"].to_numpy(dtype=float)
    ca = hf["close_at"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    if tid == "gap":
        y[1:nh] = o[1:] / c[:-1] - 1
        end[:nh] = tb["D"][:nh]
    elif tid == "open_close":
        y[:nh] = c / o - 1
        end[:nh] = ca
    elif tid in ("next_day", "next5", "next21"):
        h = TARGETS[tid]["horizon"]
        if nh > h:
            y[: nh - h] = c[h:] / c[:-h] - 1
            end[: nh - h] = ca[h:]
    elif tid == "us_next":
        sf = frames[own]
        sc = sf["close"].to_numpy(dtype=float)
        so = sf["open"].to_numpy(dtype=float)
        st = (
            sf["close_at"]
            .dt.tz_convert("UTC")
            .dt.tz_localize(None)
            .to_numpy(dtype="datetime64[ns]")
        )
        j = np.searchsorted(
            st, tb["D"][:nh], side="right"
        )  # the first S&P close after the Indian close
        ok = (j < len(st)) & (j >= 1)
        ok[ok] &= (st[j[ok]] - tb["D"][:nh][ok]) <= np.timedelta64(36, "h")
        # the first US session that opens after the Indian close, open to close: the only part of that session a decision taken at the Indian close can
        # trade (the US open already contains the overnight gap, which the old close-to-close target counted as if it were tradable)
        y[:nh][ok] = sc[j[ok]] / so[j[ok]] - 1
        end[:nh][ok] = st[j[ok]]
    y[~np.isfinite(y)] = np.nan
    return y, end


# ----------------------------------------------------------------------------- models
def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 60 or np.std(x[ok]) < 1e-12:
        return None
    xm, ym = x[ok].mean(), y[ok].mean()
    b = ((x[ok] - xm) * (y[ok] - ym)).sum() / ((x[ok] - xm) ** 2).sum()
    return float(ym - b * xm), float(b)


def _models(cfg: dict) -> dict:
    out = {"logistic": lambda: pool_eval.Logit()}
    if pool_eval.lightgbm_available():
        lg = cfg["lgbm"]
        out["lgbm"] = lambda: pool_eval.Lgbm(lg["leaves"], lg["rounds"], lg["lr"], lg["min_leaf"])
    return out


def fit(
    tb: dict,
    y: np.ndarray,
    end: np.ndarray,
    train_before: np.datetime64,
    cfg: dict,
    feats: list[str],
) -> dict | None:
    """Fit every model on the labelled rows that finished before `train_before`. Returns the fitted set (None when too few rows):
    {"feats", "ols": {column: (a, b)}, "gap_only": (a, b) | None, "models": {name: fitted model}, "trained_through": last target end used}."""
    X = tb["X"]
    tr = np.isfinite(y) & (end <= train_before)
    if tr.sum() < cfg["min_train"]:
        return None
    out: dict = {"feats": list(feats), "ols": {}, "gap_only": None, "models": {}}
    for c in feats:
        f = _ols(X[c].to_numpy(dtype=float)[tr], y[tr])
        if f:
            out["ols"][c] = f
    out["gap_only"] = _ols(tb["gap_own"][tr], y[tr])
    Xm = X[feats].to_numpy(dtype=float)
    lab = tr & (y != 0)
    yb = (y[lab] > 0).astype(float)
    if 0 < yb.sum() < len(yb):
        for name, mk in _models(cfg).items():
            out["models"][name] = mk().fit(Xm[lab], yb)
    out["trained_through"] = str(pd.Timestamp(end[tr].max()))
    return out


def predict(fitted: dict, tb: dict, rows: np.ndarray) -> dict[str, np.ndarray]:
    """{model: signal} for `rows` (positions of tb); signal > 0 means up. One-variable regressions return the predicted return;
    logistic / LightGBM return P(up) - 0.5."""
    X = tb["X"]
    out: dict[str, np.ndarray] = {}
    for c, (a, b) in fitted["ols"].items():
        if c in X.columns:
            out[f"ols:{c}"] = a + b * X[c].to_numpy(dtype=float)[rows]
    if fitted.get("gap_only"):
        a, b = fitted["gap_only"]
        out["base:gap_only"] = a + b * tb["gap_own"][rows]
    if fitted["models"]:
        Xm = X[fitted["feats"]].to_numpy(dtype=float)
        for name, m in fitted["models"].items():
            out[name] = m.predict(Xm[rows]) - 0.5
    return out


def fit_predict(
    tb: dict,
    y: np.ndarray,
    end: np.ndarray,
    rows: np.ndarray,
    train_before: np.datetime64,
    cfg: dict,
    feats: list[str],
) -> dict[str, np.ndarray]:
    """Fit on the labelled rows that finished before `train_before`, predict `rows` (positions). See fit() and predict()."""
    f = fit(tb, y, end, train_before, cfg, feats)
    return {} if f is None else predict(f, tb, rows)


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank().to_numpy()


def _ic(sig: np.ndarray, y: np.ndarray) -> float | None:
    if len(sig) < 30 or np.std(sig) < 1e-12 or np.std(y) < 1e-12:
        return None
    return _f(np.corrcoef(_rank(sig), _rank(y))[0, 1])


def score(
    sig: np.ndarray,
    y: np.ndarray,
    cost: float,
    own1: np.ndarray,
    gap_sig: np.ndarray | None,
    horizon: int,
    tradable: bool,
) -> dict:
    """The check-period record of one model on the rows it predicted (signal > 0 = up)."""
    ok = np.isfinite(sig) & np.isfinite(y) & (y != 0)
    s, yy = sig[ok], y[ok]
    n = int(ok.sum())
    out: dict = {"events": n, "independent": n // max(1, horizon)}
    if n == 0:
        return out
    up = s > 0
    hit = float(np.mean(up == (yy > 0)))
    base = {"always_up": float(np.mean(yy > 0))}
    o1 = own1[ok]
    m1 = np.isfinite(o1) & (o1 != 0)
    base["yesterday"] = float(np.mean((o1[m1] > 0) == (yy[m1] > 0))) if m1.any() else None
    if gap_sig is not None:
        g = gap_sig[ok]
        mg = np.isfinite(g)
        base["gap_only"] = float(np.mean((g[mg] > 0) == (yy[mg] > 0))) if mg.any() else None
    best_base = max((v for v in base.values() if v is not None), default=None)
    pos = up.astype(float)
    trades = int(pos.sum())
    net = yy - cost
    rets = net[up]
    # calibration: five equal-count groups of the signal
    bins = []
    order = np.argsort(s)
    for part in np.array_split(order, 5):
        if len(part):
            bins.append(
                {
                    "signal": _f(s[part].mean()),
                    "up_rate": _f(np.mean(yy[part] > 0)),
                    "mean_return": _f(yy[part].mean()),
                    "n": len(part),
                }
            )
    is_prob = False  # set by the caller for classifiers
    slope = None
    if np.std(s) > 1e-12:
        slope = _f(np.cov(s, yy)[0, 1] / np.var(s, ddof=1))
    out.update({"hit": hit, "baselines": base, "edge": None if best_base is None else hit - best_base, "ic": _ic(s, yy), "trades": trades,
                "avg_trade": _f(rets.mean()) if trades else None, "avg_trade_gross": _f(yy[up].mean()) if trades else None,
                "hit_long": _f(np.mean(rets > 0)) if trades else None, "avg_per_event": _f((pos * net).sum() / n), "calibration": bins, "slope": slope,
                "is_prob": is_prob, "tradable": tradable})  # fmt: skip
    # halves: the edge over always-up must hold in both halves of the check period
    half = n // 2
    h1 = float(np.mean(up[:half] == (yy[:half] > 0))) if half else None
    h2 = float(np.mean(up[half:] == (yy[half:] > 0))) if n - half else None
    out["halves"] = [h1, h2]
    return out


def luck_band(
    preds: dict[str, tuple[np.ndarray, np.ndarray]], cost: float, draws: int, band: float, seed: int
) -> dict:
    """Shuffled-date bands: per model and best-of-all-models. preds = {model: (signal, y)} on the rows each model predicted."""
    rng = np.random.default_rng(seed)
    stats = {k: {"hit": [], "ic": [], "avg_trade": []} for k in preds}
    for k, (s, y) in preds.items():
        ok = np.isfinite(s) & np.isfinite(y) & (y != 0)
        s, y = s[ok], y[ok]
        n = len(s)
        if n < 30:
            continue
        perms = np.array([rng.permutation(n) for _ in range(draws)])
        Y = y[perms]
        up = s > 0
        stats[k]["hit"] = ((Y > 0) == up[None, :]).mean(axis=1)
        rs = _rank(s) - _rank(s).mean()
        RY = np.array([_rank(r) for r in Y])
        RY = RY - RY.mean(axis=1, keepdims=True)
        den = np.sqrt((rs**2).sum() * (RY**2).sum(axis=1))
        stats[k]["ic"] = np.where(den > 0, (RY @ rs) / np.where(den > 0, den, 1), 0.0)
        if up.sum() >= MIN_TRADES:
            stats[k]["avg_trade"] = ((Y - cost) @ up.astype(float)) / up.sum()
    hi = band * 100
    out: dict = {"per_model": {}, "best_of_k": {}}
    for st in ("hit", "ic", "avg_trade"):
        have = [np.asarray(stats[k][st]) for k in stats if len(stats[k][st])]
        if not have:
            continue
        out["best_of_k"][st] = {
            "upper": _f(np.percentile(np.max(np.vstack(have), axis=0), hi)),
            "median": _f(np.median(np.max(np.vstack(have), axis=0))),
        }
        for k in stats:
            if len(stats[k][st]):
                out["per_model"].setdefault(k, {})[st] = _f(np.percentile(stats[k][st], hi))
    out["models_tried"] = int(sum(1 for k in stats if len(stats[k]["hit"])))
    return out


def judge(rec: dict, band: dict, name: str, min_events: int) -> dict:
    """The verdict of one model: too_few / no edge / predictive (not tradable) / passes."""
    if rec.get("events", 0) == 0 or rec.get("hit") is None:
        return {"verdict": "too_few", "why": "no predictions in the check period"}
    if rec["independent"] < min_events:
        return {
            "verdict": "too_few",
            "why": f"only {rec['independent']} independent events in the check period (needs {min_events})",
        }
    b = band.get("best_of_k", {})
    hit_ok = rec["hit"] > (b.get("hit", {}) or {}).get("upper", 1) and (rec.get("edge") or 0) > 0
    ic_ok = (rec.get("ic") or 0) > (b.get("ic", {}) or {}).get("upper", 1)
    halves = rec.get("halves") or [None, None]
    halves_ok = (
        all(h is not None and h > rec["baselines"]["always_up"] for h in halves)
        if halves[0] is not None
        else False
    )
    if not rec.get("tradable"):
        if hit_ok and ic_ok and halves_ok:
            return {
                "verdict": "predictive",
                "why": "above the luck band and every baseline, but the opening gap is not tradable at the predicted price",
            }
        return {"verdict": "inside", "why": "inside the luck band or not better than a baseline"}
    avg = rec.get("avg_trade")
    ret_ok = (
        avg is not None
        and rec.get("trades", 0) >= MIN_TRADES
        and avg > 0
        and avg > (b.get("avg_trade", {}) or {}).get("upper", 1)
    )
    if hit_ok and ic_ok and ret_ok and halves_ok:
        return {
            "verdict": "passes",
            "why": "above the luck band, every baseline and costs, in both halves of the check period",
        }
    miss = [
        w
        for w, ok in (
            ("hit rate", hit_ok),
            ("rank correlation", ic_ok),
            ("return after costs", ret_ok),
            ("both halves", halves_ok),
        )
        if not ok
    ]
    return {"verdict": "inside", "why": "did not clear: " + ", ".join(miss)}


# ----------------------------------------------------------------------------- one target
def study_target(frames: dict, kinds: dict, meta: dict, cfg: dict, tid: str, home: str, own: str, inputs: list[str], gap_inputs: list[str], cost: float,
                 now: dt.datetime | None = None, keep: bool = False) -> dict:  # fmt: skip
    """One target. keep=True adds the live fitted set under "_fitted" (run() pops it; it is never part of the stored result)."""
    spec = TARGETS[tid]
    tb = build(frames, kinds, meta, cfg, home, own, spec["decision"], inputs, gap_inputs)
    if tid == "gap":
        tb["gap_own"] = np.full(
            len(tb["gap_own"]), np.nan
        )  # the gap IS this target: it cannot also be its own baseline
    y, end = targets_for(tid, tb, frames, own)
    feats = [c for c in tb["X"].columns if tb["X"][c].notna().sum() >= 60]
    n = len(y)
    lab = np.where(np.isfinite(y))[0]
    base_out = {
        "home": home,
        "own": own,
        "tid": tid,
        "label": spec["label"],
        "tradable": spec["tradable"],
        "horizon": spec["horizon"],
        "cost": cost,
        "models": [],
    }
    if len(lab) < cfg["min_train"] + 60:
        return base_out | {"ok": False, "reason": f"only {len(lab)} labelled sessions"}
    cut = tb["dates"][lab[int(len(lab) * cfg["fit_share"])]]
    check = [i for i in range(n) if tb["dates"][i] > cut]
    preds: dict[str, np.ndarray] = {}
    for s in range(0, len(check), cfg["refit_every"]):
        rows = np.array(check[s : s + cfg["refit_every"]])
        got = fit_predict(tb, y, end, rows, tb["D"][rows[0]], cfg, feats)
        for k, v in got.items():
            preds.setdefault(k, np.full(n, np.nan))[rows] = v
    own1 = tb["X"]["own_ret1"].to_numpy(dtype=float)
    gap_sig = preds.get("base:gap_only")
    chk = np.array([i for i in check if np.isfinite(y[i])])
    models, shuffle_in = [], {}
    for k, sig in preds.items():
        rec = score(
            sig[chk],
            y[chk],
            cost,
            own1[chk],
            None if (k == "base:gap_only" or gap_sig is None) else gap_sig[chk],
            spec["horizon"],
            spec["tradable"],
        )
        rec["model"], rec["baseline_model"] = k, k.startswith("base:")
        rec["is_prob"] = k in ("logistic", "lgbm")
        models.append(rec)
        if not k.startswith("base:"):
            shuffle_in[k] = (sig[chk], y[chk])
    band = (
        luck_band(
            shuffle_in, cost, cfg["random_draws"], cfg["band"], cfg["seed"] + sum(map(ord, tid))
        )
        if shuffle_in
        else {"best_of_k": {}, "per_model": {}}
    )
    for rec in models:
        rec["luck"] = band["per_model"].get(rec["model"])
        rec |= (
            judge(rec, band, rec["model"], cfg["min_events"])
            if not rec["baseline_model"]
            else {"verdict": "baseline", "why": "a baseline, not a candidate"}
        )
    # live prediction: fit on everything that had finished before the decision instant, predict the newest row
    live_row = np.array([n - 1])
    fitted = fit(tb, y, end, tb["D"][-1], cfg, feats)
    live = {} if fitted is None else predict(fitted, tb, live_row)
    now = now or dt.datetime.now(dt.UTC)
    last_close = pd.Timestamp(tb["home_f"]["close_at"].iloc[-1])
    stale = (pd.Timestamp(now) - last_close).days > cfg["stale_days"]
    by_name = {m["model"]: m for m in models}
    for k, v in live.items():
        if k in by_name and np.isfinite(v[0]):
            by_name[k]["live"] = {"signal": _f(v[0]), "direction": "up" if v[0] > 0 else "down", "for_date": str(tb["dates"][-1]), "stale": bool(stale),
                                  "asia_gap_missing": bool(spec["decision"] == "open" and any(np.isnan(tb["X"][f"{g}_gap"].iloc[-1]) for g in gap_inputs if f"{g}_gap" in tb["X"]))}  # fmt: skip
    res = base_out | {"ok": True, "cut": str(cut), "check_rows": len(chk), "check_from": str(tb["dates"][chk[0]]) if len(chk) else None,
                      "check_to": str(tb["dates"][chk[-1]]) if len(chk) else None, "models": models, "band": band["best_of_k"], "models_tried": band.get("models_tried"),
                      "features": feats, "live_date": str(tb["dates"][-1]), "live_stale": bool(stale)}  # fmt: skip
    if keep and fitted is not None:
        res["_fitted"] = fitted
    return res


# ----------------------------------------------------------------------------- the monthly / quarterly "inverse" test
def _period_returns(levels: pd.DataFrame, per: str) -> pd.DataFrame:
    d = pd.to_datetime(pd.Index(levels.index))
    key = (d.year * 12 + d.month - 1) if per == "month" else (d.year * 4 + (d.month - 1) // 3)
    last = levels.groupby(np.asarray(key)).tail(1)
    return last.pct_change(fill_method=None)


def _shuffle_corr(a: np.ndarray, b: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    cs = [abs(np.corrcoef(a, rng.permutation(b))[0, 1]) for _ in range(draws)]
    return float(np.percentile(cs, 95)), float(np.median(cs))


def inverse_test(
    frames: dict,
    kinds: dict,
    flows: pd.DataFrame | None,
    cfg: dict,
    a: str = "nifty50",
    b: str = "spx",
) -> dict:
    """1-month and 3-month returns of India vs the US on the Indian clock: do they move together, and does a strong US month predict a weak India month?"""
    lv = wm.aligned_levels(frames, [a, b])
    out: dict = {"a": a, "b": b, "periods": {}}
    for per, name in (("month", "1M"), ("quarter", "3M")):
        r = _period_returns(lv, per).dropna()
        n = len(r)
        res: dict = {"n": n}
        if n < 8:
            out["periods"][name] = res | {"verdict": "too_few", "why": f"only {n} periods stored"}
            continue
        ra, rb = r[a].to_numpy(), r[b].to_numpy()
        c = float(np.corrcoef(ra, rb)[0, 1])
        up, _med = _shuffle_corr(ra, rb, cfg["random_draws"], cfg["seed"])
        res["corr"] = {"value": c, "luck_upper": up, "beyond_luck": bool(abs(c) > up)}
        if n >= 10:
            c_us_in = float(np.corrcoef(rb[:-1], ra[1:])[0, 1])
            c_in_us = float(np.corrcoef(ra[:-1], rb[1:])[0, 1])
            u1, _ = _shuffle_corr(rb[:-1], ra[1:], cfg["random_draws"], cfg["seed"] + 1)
            u2, _ = _shuffle_corr(ra[:-1], rb[1:], cfg["random_draws"], cfg["seed"] + 2)
            res["lead"] = {
                "us_then_india": {"corr": c_us_in, "luck_upper": u1},
                "india_then_us": {"corr": c_in_us, "luck_upper": u2},
            }
            # a strong US period (top third) against a weak one (bottom third): India's NEXT period
            for who, lead, nxt, key in (
                ("us_strong_vs_weak", rb[:-1], ra[1:], "india_next"),
                ("india_strong_vs_weak", ra[:-1], rb[1:], "us_next"),
            ):
                lo, hi_ = np.percentile(lead, [100 / 3, 200 / 3])
                top, bot = nxt[lead >= hi_], nxt[lead <= lo]
                diff = float(top.mean() - bot.mean()) if len(top) and len(bot) else None
                rng = np.random.default_rng(cfg["seed"] + 3)
                null = []
                for _ in range(cfg["random_draws"]):
                    sh = rng.permutation(nxt)
                    null.append(sh[lead >= hi_].mean() - sh[lead <= lo].mean())
                lo_b, hi_b = np.percentile(null, [5, 95])
                res[who] = {"strong_mean": _f(top.mean()) if len(top) else None, "weak_mean": _f(bot.mean()) if len(bot) else None, "difference": _f(diff),
                            "luck": [_f(lo_b), _f(hi_b)], "n_strong": len(top), "n_weak": len(bot), "inverse": bool(diff is not None and diff < lo_b),
                            "positive": bool(diff is not None and diff > hi_b)}  # fmt: skip
            res["events"] = n
        res["verdict"] = "too_few" if n < cfg["min_events"] else "judged"
        res["why"] = (
            f"{n} periods; no verdict below {cfg['min_events']}"
            if n < cfg["min_events"]
            else "enough periods to judge"
        )
        out["periods"][name] = res
    # FII check: the flow in the months that followed a strong / weak US month (only months with stored flow)
    mo = _period_returns(lv, "month").dropna()
    fl = {
        "months_with_flow": 0,
        "note": "FII flow history starts the day the collector first ran, too short to check yet",
    }
    if flows is not None and len(flows) and "FII" in flows:
        fi = flows["FII"].copy()
        fi.index = pd.to_datetime(pd.Index(fi.index))
        m_fii = fi.groupby([fi.index.year, fi.index.month]).sum()
        cnt = fi.groupby([fi.index.year, fi.index.month]).count()
        keys = [(d.year, d.month) for d in pd.to_datetime(pd.Index(mo.index))]
        rows = [
            (mo[b].iloc[i - 1], m_fii.get(keys[i]))
            for i in range(1, len(keys))
            if cnt.get(keys[i], 0) >= 15 and np.isfinite(mo[b].iloc[i - 1])
        ]
        fl["months_with_flow"] = len(rows)
        if len(rows) >= 12:
            v = np.array([r[0] for r in rows])
            f = np.array([r[1] for r in rows])
            lo, hi_ = np.percentile(v, [100 / 3, 200 / 3])
            fl |= {
                "fii_after_strong_us": _f(f[v >= hi_].mean()),
                "fii_after_weak_us": _f(f[v <= lo].mean()),
                "note": "FII net (₹ crore) in the month after a strong / weak US month",
            }
    out["fii_check"] = fl
    return out


# ----------------------------------------------------------------------------- everything
def run(rconn=None, cfg: dict | None = None, now: dt.datetime | None = None, frames: dict | None = None, flows: pd.DataFrame | None = None,
        only: list[str] | None = None, fitted_out: dict | None = None) -> dict:  # fmt: skip
    """The whole study. `frames` / `flows` can be given (tests); otherwise read from the database. `fitted_out`, when given, receives
    {target key: live fitted set} for the targets studied (the nightly scoring stores the passing ones)."""
    full = collector.load_config()
    cfg = cfg or full["study"]
    meta = {s["key"]: s for s in full["series"]}
    kinds = {k: v["kind"] for k, v in meta.items()}
    if frames is None:
        frames = wm.load(rconn)
    if flows is None and rconn is not None:
        from . import regime

        flows = regime.flows(rconn, dt.date(2000, 1, 1), dt.date(2100, 1, 1))
    res: dict = {"ok": False, "targets": {}, "notes": NOTES, "config": {k: cfg[k] for k in ("fit_share", "refit_every", "min_events", "random_draws", "band", "cost_in", "lane")},
                 "created": (now or dt.datetime.now(dt.UTC)).isoformat(timespec="seconds"), "lightgbm": pool_eval.lightgbm_available()}  # fmt: skip
    if wm.HOME not in frames or frames[wm.HOME].empty:
        return res | {"reason": "no NIFTY 50 closes stored yet: run `jineeei world`"}
    res["window"] = [str(frames[wm.HOME].index.min()), str(frames[wm.HOME].index.max())]
    for x in cfg["targets_in"]:
        if x not in frames or frames[x].empty:
            continue
        for tid in ("gap", "open_close", "next_day", "next5", "next21"):
            if only and tid not in only:
                continue
            res["targets"][f"{x}:{tid}"] = _keep(fitted_out, f"{x}:{tid}", study_target(
                frames,
                kinds,
                meta,
                cfg,
                tid,
                x,
                x,
                cfg["inputs_in"],
                cfg["gap_inputs"],
                cfg["cost_in"],
                now,
                keep=fitted_out is not None,
            ))
    if cfg["us_target"] in frames and (not only or "us_next" in only):
        res["targets"][f"{cfg['us_target']}:us_next"] = _keep(fitted_out, f"{cfg['us_target']}:us_next", study_target(
            frames,
            kinds,
            meta,
            cfg,
            "us_next",
            wm.HOME,
            cfg["us_target"],
            cfg["inputs_us"],
            [],
            cfg["cost_us"],
            now,
            keep=fitted_out is not None,
        ))
    res["inverse"] = inverse_test(frames, kinds, flows, cfg) if "spx" in frames else None
    res["ok"] = any(t.get("ok") for t in res["targets"].values())
    res["passing"] = passing(res)
    return res


def _keep(fitted_out: dict | None, key: str, t: dict) -> dict:
    f = t.pop("_fitted", None)
    if fitted_out is not None and f is not None:
        fitted_out[key] = f
    return t


def passing(res: dict) -> list[dict]:
    """Every model that passed, with its check-period record and live prediction (the 'Tomorrow / next week' card reads this)."""
    out = []
    for tkey, t in res["targets"].items():
        for m in t.get("models", []):
            if m.get("verdict") == "passes":
                out.append({"target": tkey, "label": t["label"], "model": m["model"], "live": m.get("live"), "hit": m["hit"], "edge": m["edge"], "ic": m["ic"],
                            "avg_trade": m["avg_trade"], "events": m["events"], "independent": m["independent"], "calibration": m["calibration"], "slope": m["slope"],
                            "is_prob": m["is_prob"], "horizon": t["horizon"], "cost": t["cost"]})  # fmt: skip
    return out


def best_candidates(res: dict, k: int = 5) -> list[dict]:
    """The models with the largest edge over their best baseline, passing or not (so the card can say how close nothing came)."""
    rows = []
    for tkey, t in res["targets"].items():
        if not t.get("tradable"):
            continue  # tradable targets only: the opening gap is shown on the study page, never offered as a candidate
        for m in t.get("models", []):
            if not m.get("baseline_model") and m.get("edge") is not None:
                rows.append({"target": tkey, "label": t["label"], "model": m["model"], "edge": m["edge"], "hit": m["hit"], "verdict": m["verdict"], "why": m["why"],
                             "independent": m["independent"]})  # fmt: skip
    return sorted(rows, key=lambda r: -r["edge"])[:k]


# ----------------------------------------------------------------------------- storing and reading
def save(conn, r: dict) -> int:
    row = conn.execute("INSERT INTO world_runs (window_start, window_end, result) VALUES (%s, %s, %s::jsonb) RETURNING id",
                       ((r.get("window") or [None, None])[0], (r.get("window") or [None, None])[1], json.dumps(r, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return row[0]


def save_models(conn, run_id: int, r: dict, fitted: dict, now: dt.datetime | None = None) -> int:
    """Keep the fitted set of every target with a passing model (only the passing models inside it), replacing the older run's. Returns how many targets."""
    import pickle

    now = now or dt.datetime.now(dt.UTC)
    cfg = r.get("config") or {}
    full = collector.load_config()["study"]
    by_target: dict[str, list[str]] = {}
    for p in r.get("passing", []):
        by_target.setdefault(p["target"], []).append(p["model"])
    fit_date = now.astimezone(IST).date()
    conn.execute("DELETE FROM world_models")
    n = 0
    for tkey, names in by_target.items():
        f = fitted.get(tkey)
        t = r["targets"].get(tkey)
        if f is None or t is None:
            continue
        keep = {
            "feats": f["feats"],
            "ols": {c: v for c, v in f["ols"].items() if f"ols:{c}" in names},
            "gap_only": f["gap_only"] if "base:gap_only" in names else None,
            "models": {k: m for k, m in f["models"].items() if k in names},
            "trained_through": f.get("trained_through"),
        }
        us = t["tid"] == "us_next"
        rec = {"fitted": keep, "tid": t["tid"], "home": t["home"], "own": t["own"], "passing": names,
               "inputs": full["inputs_us"] if us else full["inputs_in"], "gap_inputs": [] if us else full["gap_inputs"],
               "cost": t["cost"], "label": t["label"], "fit_date": str(fit_date), "config": cfg}  # fmt: skip
        conn.execute(
            "INSERT INTO world_models (run_id, target, payload, models, fit_date) VALUES (%s, %s, %s, %s, %s)",
            (run_id, tkey, pickle.dumps(rec), names, fit_date),
        )
        n += 1
    conn.commit()
    return n


def load_models(conn) -> dict[str, dict]:
    """{target key: stored record} of the newest run that stored models (the pickles are written only by save_models, from this database)."""
    import pickle

    rows = conn.execute(
        "SELECT target, payload, run_id FROM world_models WHERE run_id = (SELECT max(run_id) FROM world_models)"
    ).fetchall()
    return {t: pickle.loads(bytes(p)) | {"run_id": rid} for t, p, rid in rows}


def frames_known(frames: dict, now: dt.datetime) -> dict:
    """Only the sessions that had CLOSED by `now`: tonight's scoring never sees a close that happens later (the US session of tonight ends after 01:30 IST)."""
    ts = pd.Timestamp(now)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return {k: f[f["close_at"] <= ts] for k, f in frames.items()}


def pending_inputs(meta: dict, inputs: list[str], now: dt.datetime, decision_at: np.datetime64) -> list[str]:
    """The inputs whose next session closes AFTER `now` but by the decision instant (the US close that comes at 01:30 IST, before tomorrow's Indian open):
    tonight their latest known reading is the one before, which is NOT what the model was fitted on, so the input is treated as missing instead."""
    n0 = np.datetime64(pd.Timestamp(now).tz_convert("UTC").tz_localize(None), "ns")
    day0 = pd.Timestamp(now).date() - dt.timedelta(days=1)
    day1 = pd.Timestamp(decision_at).date() + dt.timedelta(days=1)
    out = []
    for k in inputs:
        m = meta.get(k) or {}
        if not m.get("close_time"):
            continue
        d = day0
        while d <= day1:
            if d.weekday() < 5:
                t = np.datetime64(collector.instant(d, m["close_time"], m["tz"]).replace(tzinfo=None), "ns")
                if n0 < t <= decision_at:
                    out.append(k)
                    break
            d += dt.timedelta(days=1)
    return out


def score_nightly(
    rconn, wconn, now: dt.datetime | None = None, frames: dict | None = None
) -> dict:
    """Score 'Tomorrow / next week' from the stored fitted models with the closes known tonight, store it with its as-of date.
    Returns {"message", "failed", "predictions"}: failed only when a stored model could not be scored."""
    now = now or dt.datetime.now(dt.UTC)
    stored = load_models(wconn)
    if not stored:
        return {"message": "no stored models yet (the weekly world-study stores the passing ones)", "failed": False, "predictions": [], "waiting": []}
    full = collector.load_config()
    cfg = full["study"]
    meta = {s["key"]: s for s in full["series"]}
    kinds = {k: v["kind"] for k, v in meta.items()}
    fr = frames_known(frames if frames is not None else wm.load(rconn), now)
    if wm.HOME not in fr or fr[wm.HOME].empty:
        return {"message": "no NIFTY 50 closes known yet", "failed": True, "predictions": [], "waiting": []}
    preds, errors, waiting, through = [], [], [], None
    for tkey, rec in stored.items():
        try:
            spec = TARGETS[rec["tid"]]
            tb = build(fr, kinds, meta, cfg, rec["home"], rec["own"], spec["decision"], rec["inputs"], rec["gap_inputs"])
            if rec["tid"] == "gap":
                tb["gap_own"] = np.full(len(tb["gap_own"]), np.nan)
            n = len(tb["dates"])
            last = tb["home_f"].index[-1]
            through = str(last)
            wait = pending_inputs(meta, rec["inputs"], now, tb["D"][-1]) if spec["decision"] == "open" else []
            for k in wait:
                tb["X"].iloc[-1, tb["X"].columns.get_loc(f"{k}_ret")] = np.nan
            sig = predict(rec["fitted"], tb, np.array([n - 1]))
            stale = (pd.Timestamp(now) - pd.Timestamp(tb["home_f"]["close_at"].iloc[-1])).days > cfg["stale_days"]
            for name in rec["passing"]:
                v = sig.get(name)
                if v is None or not np.isfinite(v[0]):
                    need = [k for k in wait if name == f"ols:{k}_ret"]
                    if need:  # a one-input model whose input has not closed yet: nothing to score tonight, not an error
                        waiting.append({"target": tkey, "model": name, "waiting_for": need, "fit_date": rec["fit_date"]})
                    else:
                        errors.append(f"{tkey} {name}: no value")
                    continue
                for_date = tb["dates"][-1] if spec["decision"] == "open" else _next_weekday(last)
                preds.append({"target": tkey, "label": rec["label"], "model": name, "signal": _f(v[0]), "direction": "up" if v[0] > 0 else "down", "horizon": spec["horizon"],
                              "for_date": str(for_date), "closes_through": str(last), "stale": bool(stale), "fit_date": rec["fit_date"], "trained_through": rec["fitted"].get("trained_through"),
                              "asia_gap_missing": bool(spec["decision"] == "open" and any(np.isnan(tb["X"][f"{g}_gap"].iloc[-1]) for g in rec["gap_inputs"] if f"{g}_gap" in tb["X"])),
                              "inputs_pending": wait})  # fmt: skip
        except Exception as e:  # noqa: BLE001 - one target's failure must not stop the others
            errors.append(f"{tkey}: {type(e).__name__}: {e}")
    as_of = now.astimezone(IST).date()
    res = {"as_of": str(as_of), "scored_at": now.isoformat(timespec="seconds"), "closes_through": through, "predictions": preds, "waiting": waiting, "errors": errors,
           "run_id": next(iter(stored.values()))["run_id"]}  # fmt: skip
    wconn.execute(
        "INSERT INTO world_scores (as_of, run_id, scored_at, result) VALUES (%s, %s, %s, %s::jsonb) "
        "ON CONFLICT (as_of) DO UPDATE SET run_id = EXCLUDED.run_id, scored_at = EXCLUDED.scored_at, result = EXCLUDED.result",
        (as_of, res["run_id"], now, json.dumps(res, default=str)),
    )
    wconn.commit()
    msg = f"{len(preds)} predictions as of {as_of} (closes through {through}, fit {max((p['fit_date'] for p in preds), default='-')})"
    if waiting:
        msg += f"; {len(waiting)} waiting for a close that has not happened yet"
    if errors:
        msg += f"; {len(errors)} not scored: {errors[0]}"
    return {"message": msg, "failed": bool(errors), "predictions": preds, "waiting": waiting}


def latest_scores(conn) -> dict | None:
    row = conn.execute("SELECT result, scored_at FROM world_scores ORDER BY as_of DESC LIMIT 1").fetchone()
    return None if row is None else row[0] | {"stored_at": row[1].isoformat(timespec="seconds")}


def latest(conn) -> dict | None:
    row = conn.execute(
        "SELECT result, id, created_at FROM world_runs ORDER BY created_at DESC, id DESC LIMIT 1"
    ).fetchone()
    return (
        None
        if row is None
        else row[0] | {"run_id": row[1], "stored_at": row[2].isoformat(timespec="seconds")}
    )


def gate(conn) -> bool:
    """True while the latest stored study has a passing model: only then do the aligned world returns go into regime_daily for the stock models."""
    r = latest(conn)
    return bool(r and r.get("ok") and r.get("passing"))


def lane_status(conn) -> str:
    """The owner's status for the lane `market:leadlag` (config/lanes.toml + the lane log): experimental until approved."""
    from . import lanes

    return (lanes.registry(conn).get(load_config()["lane"]) or {}).get("status", "experimental")


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return "World lead-lag: " + (r.get("reason") or "nothing could be judged")
    lines = [
        f"World lead-lag study, {r['window'][0]}..{r['window'][1]} (check period = last {round((1 - r['config']['fit_share']) * 100)}% of dates, walk-forward)",
        "",
    ]
    for tkey, t in r["targets"].items():
        if not t.get("ok"):
            lines.append(f"{tkey} {t['label']}: {t.get('reason')}")
            continue
        lines.append(f"{tkey}  {t['label']}  (check {t['check_from']}..{t['check_to']}, {t['check_rows']} sessions, {t['models_tried']} models; best-of-all luck bands "
                     f"hit>{(t['band'].get('hit') or {}).get('upper', 0):.3f})")  # fmt: skip
        for m in sorted(
            (m for m in t["models"] if not m["baseline_model"]),
            key=lambda m: -(m.get("edge") or -9),
        )[:4]:
            lines.append(f"    {m['model']:<18} hit {m['hit'] * 100:5.1f}%  edge {(m['edge'] or 0) * 100:+5.1f}pp  IC {m['ic'] if m['ic'] is not None else float('nan'):+.3f}  "
                         f"avg trade {(m['avg_trade'] or 0) * 100:+.2f}%  -> {m['verdict']}: {m['why']}")  # fmt: skip
    for n in r["notes"]:
        lines.append("* " + n)
    inv = r.get("inverse") or {}
    for name, p in (inv.get("periods") or {}).items():
        c = p.get("corr") or {}
        lines.append(
            f"India vs US {name}: n={p.get('n')}, corr {c.get('value', float('nan')):+.2f} (luck up to {c.get('luck_upper', float('nan')):.2f}) -> {p.get('verdict')}: {p.get('why')}"
        )
    return "\n".join(lines)
