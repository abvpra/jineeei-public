"""Market direction and absolute % move (ML brain plan Step 4).

The stock range (outlook.py) says how far a price may move and assumes no drift. This module asks whether the
market's direction over the next 1 / 5 / 20 sessions can be forecast from the regime features (`regime_daily`: index
trend and volatility, VIX, breadth, new highs/lows, dispersion, FII/DII flows) well enough to shift that range, so
"growth / fall in %" becomes absolute.

Walk-forward, point in time: every 21 sessions each model is refitted on the labels already known (the h sessions
before the refit are purged) and predicts the next 21 sessions. Models, all giving P(benchmark up over h sessions):
  base    the training up-frequency (the number to beat)
  trend   the up-frequency in the same state of the 200-day average (above / below)
  logit   ridge logistic regression on the regime features
  lgbm    a small LightGBM (skipped when not installed)
The last 40% of the out-of-sample days are the check period. Judged there:
  direction  AUC against a band from time-shifted labels, and Brier score against `base`; "above" needs both
  range      the 80% interval centred on the model's expected move instead of the training mean, scored with the
             Winkler interval score against `base`, with a band from time-shifting the centres
A model is used only when its check verdict is "above". Otherwise the forecast is "no edge: use the no-drift range".
Overlapping windows make neighbouring days nearly the same event, so the report also gives n / h independent windows.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import logging

import numpy as np
import pandas as pd

from . import data, features, outlook, regime
from .pool_eval import Logit
from .results_study import _auc

log = logging.getLogger(__name__)

HORIZONS = {"1 day": 1, "1 week": 5, "1 month": 20}
FEATURES = ["idx_ret1", *regime.COLS]
MIN_TRAIN = 400
STEP = 21
CHECK_SHARE = 0.4
REPS = 300
MIN_CHECK = 60
ALPHA = 0.2  # 80% interval
MODELS = ["base", "trend", "logit", "lgbm"]


# ------------------------------------------------------------------ data
def dataset(rconn, market: str, start: dt.date | None = None, end: dt.date | None = None) -> pd.DataFrame:
    """Date-indexed frame: the benchmark close and every regime feature (as known at that close)."""
    end = end or dt.date.today()
    start = start or dt.date(2015, 1, 1)
    bench = features.benchmark(rconn, market, start - dt.timedelta(days=400), end)
    reg = data.query(
        "SELECT * FROM regime_daily WHERE market = %s AND as_of BETWEEN %s AND %s ORDER BY as_of",
        (market, start, end), rconn,
    )  # fmt: skip
    if bench.empty or reg.empty:
        return pd.DataFrame()
    reg = reg.set_index(pd.to_datetime(reg["as_of"])).drop(columns=["market", "as_of"], errors="ignore").astype(float)
    df = reg.join(bench.rename("close"), how="inner")
    df["idx_ret1"] = bench.pct_change().reindex(df.index)
    return df


# ------------------------------------------------------------------ models
def _fit_predict(name: str, Xtr, ytr, Xte, ma_tr=None, ma_te=None, seed: int = 0) -> np.ndarray:
    base = float(np.mean(ytr))
    if name == "base":
        return np.full(len(Xte), base)
    if name == "trend":
        out = np.full(len(Xte), base)
        for state in (True, False):
            m = ma_tr > 0 if state else ma_tr <= 0
            if m.sum() >= 30:
                out[(ma_te > 0) == state] = float(np.mean(ytr[m]))
        return out
    if name == "logit":
        return Logit(lam=30.0).fit(Xtr, ytr).predict(Xte)
    if name == "lgbm":
        import lightgbm as lgb  # the native API: the scikit-learn wrapper needs scikit-learn installed

        params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 7, "min_data_in_leaf": 40, "bagging_fraction": 0.8,
                  "bagging_freq": 1, "feature_fraction": 0.8, "lambda_l2": 5.0, "seed": seed, "verbose": -1, "num_threads": 2,
                  "deterministic": True, "force_row_wise": True}  # fmt: skip
        booster = lgb.train(params, lgb.Dataset(np.asarray(Xtr, float), label=ytr), num_boost_round=150)
        return booster.predict(np.asarray(Xte, float))
    raise ValueError(name)


def available_models() -> list[str]:
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return [m for m in MODELS if m != "lgbm"]
    return list(MODELS)


def walk(df: pd.DataFrame, h: int, models: list[str], min_train: int = MIN_TRAIN, step: int = STEP) -> pd.DataFrame:
    """Out-of-sample P(up), expected-move centre and interval for every day from `min_train` on."""
    logp = np.log(df["close"].to_numpy(float))
    z, sig = outlook.standardised(logp, h)
    up = np.where(np.isfinite(z), (z > 0).astype(float), np.nan)
    X = df[FEATURES].to_numpy(float)
    ma = df["idx_ma200"].fillna(0.0).to_numpy(float)
    rows = []
    for t0 in range(min_train, len(df), step):
        known = np.arange(0, t0 - h + 1)  # labels whose outcome was already in by t0
        known = known[np.isfinite(z[known])]
        if len(known) < min_train // 2:
            continue
        te = np.arange(t0, min(t0 + step, len(df)))
        ztr, ytr = z[known], up[known]
        res_q = np.quantile(ztr - ztr.mean(), [ALPHA / 2, 1 - ALPHA / 2])
        mu_up = float(ztr[ytr == 1].mean()) if (ytr == 1).any() else 0.0
        mu_dn = float(ztr[ytr == 0].mean()) if (ytr == 0).any() else 0.0
        part = pd.DataFrame({"i": te, "z": z[te], "up": up[te], "sig": sig[te], "q_lo": res_q[0], "q_hi": res_q[1]})
        for m in models:
            p = _fit_predict(m, X[known], ytr, X[te], ma[known], ma[te])
            part[f"p_{m}"] = p
            part[f"c_{m}"] = p * mu_up + (1 - p) * mu_dn
        rows.append(part)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out.index = df.index[out["i"].to_numpy()]
    return out.drop(columns="i")


# ------------------------------------------------------------------ judging
def winkler(z, lo, hi, alpha: float = ALPHA):
    return (hi - lo) + (2 / alpha) * np.maximum(lo - z, 0) + (2 / alpha) * np.maximum(z - hi, 0)


def _shifted(a: np.ndarray, rng, h: int) -> np.ndarray:
    """The series moved by a random whole number of days (wrapping round). Unlike a shuffle it keeps the way neighbouring
    days overlap (a 20-day outcome is nearly the same event on consecutive days), so the luck band isn't too narrow."""
    n = len(a)
    return np.roll(a, int(rng.integers(max(h, 5), max(n - max(h, 5), max(h, 5) + 1))))


def _brier(y, p):
    return float(np.mean((p - y) ** 2))


def judge(w: pd.DataFrame, models: list[str], h: int, seed: int = 0, reps: int = REPS) -> dict:
    """Check-period metrics per model against `base` and against time-shifted outcomes."""
    rng = np.random.default_rng(seed)
    w = w[np.isfinite(w["z"])]
    n_all = len(w)
    cut = int(n_all * (1 - CHECK_SHARE))
    chk = w.iloc[cut:]
    n = len(chk)
    out: dict = {"n_oos": n_all, "n_check": n, "independent_check": int(n / max(h, 1)),
                 "up_share_check": float(chk["up"].mean()) if n else None,
                 "check_from": str(chk.index[0].date()) if n else None}  # fmt: skip
    if n < MIN_CHECK:
        out["models"] = {}
        out["note"] = f"under {MIN_CHECK} check days"
        return out
    y, z = chk["up"].to_numpy(), chk["z"].to_numpy()
    base_b = _brier(y, chk["p_base"].to_numpy())
    base_w = float(np.mean(winkler(z, chk["c_base"] + chk["q_lo"], chk["c_base"] + chk["q_hi"])))
    res: dict = {}
    for m in models:
        p = chk[f"p_{m}"].to_numpy()
        c = chk[f"c_{m}"].to_numpy()
        auc = _auc(p, y) if m != "base" else 0.5
        band = None
        if m != "base" and auc is not None:
            sims = [a for a in (_auc(p, _shifted(y, rng, h)) for _ in range(reps)) if a is not None]
            band = [float(v) for v in np.percentile(sims, [2.5, 50, 97.5])]
        brier = _brier(y, p)
        skill = 1 - brier / base_b if base_b > 0 else None
        w_m = winkler(z, c + chk["q_lo"].to_numpy(), c + chk["q_hi"].to_numpy())
        wink = float(np.mean(w_m))
        wband = None
        if m != "base":
            ws = []
            for _ in range(reps):
                cs = _shifted(c, rng, h)
                ws.append(float(np.mean(winkler(z, cs + chk["q_lo"].to_numpy(), cs + chk["q_hi"].to_numpy()))))
            wband = [float(v) for v in np.percentile(ws, [2.5, 50, 97.5])]
        cover = float(np.mean((z >= c + chk["q_lo"]) & (z <= c + chk["q_hi"])))
        if m == "base":
            verdict, range_verdict = "base", "base"
        else:
            verdict = ("above" if auc is not None and band and auc > band[2] and skill is not None and skill > 0
                       else "below" if auc is not None and band and auc < band[0] else "inside")  # fmt: skip
            range_verdict = "better" if wband and wink < wband[0] and wink < base_w else (
                "worse" if wband and wink > wband[2] else "inside")  # fmt: skip
        res[m] = {"auc": auc, "auc_band": band, "brier": brier, "brier_skill": skill, "accuracy": float(np.mean((p > 0.5) == (y == 1))),
                  "winkler": wink, "winkler_band": wband, "winkler_base": base_w, "coverage80": cover,
                  "verdict": verdict, "range_verdict": range_verdict,
                  "calibration": _calibration(p, y)}  # fmt: skip
    out["models"] = res
    return out


def _calibration(p: np.ndarray, y: np.ndarray, bins: int = 5) -> list[dict]:
    if len(p) < bins * 10 or np.ptp(p) < 1e-9:
        return []
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[-1] += 1e-9
    out = []
    for lo, hi in itertools.pairwise(edges):
        m = (p >= lo) & (p < hi)
        if m.sum():
            out.append({"p_mean": float(p[m].mean()), "up_rate": float(y[m].mean()), "n": int(m.sum())})
    return out


# ------------------------------------------------------------------ now
def forecast_now(df: pd.DataFrame, h: int, models: list[str], verdicts: dict) -> dict:
    """Fit on every known label and forecast the latest day: P(up), expected move and 80% band, per model."""
    logp = np.log(df["close"].to_numpy(float))
    z, _ = outlook.standardised(logp, h)
    var_now, var_long = outlook._variances(logp)
    vl = var_long[-1] if np.isfinite(var_long[-1]) else var_now[-1]
    sig_now = float(outlook.horizon_sigma(var_now[-1], vl, h))
    known = np.flatnonzero(np.isfinite(z))
    ztr = z[known]
    ytr = (ztr > 0).astype(float)
    q = np.quantile(ztr - ztr.mean(), [ALPHA / 2, 1 - ALPHA / 2])
    mu_up, mu_dn = float(ztr[ytr == 1].mean()), float(ztr[ytr == 0].mean())
    X = df[FEATURES].to_numpy(float)
    ma = df["idx_ma200"].fillna(0.0).to_numpy(float)
    out: dict = {"as_of": str(df.index[-1].date()), "sigma": sig_now, "models": {}}
    for m in models:
        p = float(_fit_predict(m, X[known], ytr, X[-1:], ma[known], ma[-1:])[0])
        c = p * mu_up + (1 - p) * mu_dn
        out["models"][m] = {"p_up": p, "centre_z": c, "expected_move": float(np.exp(sig_now * c) - 1),
                            "lo": float(np.exp(sig_now * (c + q[0])) - 1), "hi": float(np.exp(sig_now * (c + q[1])) - 1),
                            "verdict": verdicts.get(m)}  # fmt: skip
    return out


def pick(models: dict) -> str | None:
    """The model to show: 'above' on direction, best AUC. None means the market view carries no edge."""
    ok = [(v["auc"], m) for m, v in models.items() if v.get("verdict") == "above" and v.get("auc") is not None]
    return max(ok)[1] if ok else None


def run(rconn, market: str, *, end: dt.date | None = None, min_train: int = MIN_TRAIN, step: int = STEP,
        models: list[str] | None = None, reps: int = REPS) -> dict:
    df = dataset(rconn, market, end=end)
    if df.empty or len(df) < min_train + 60:
        return {"ok": False, "market": market,
                "reason": f"needs regime_daily and the benchmark: have {len(df)} sessions, need {min_train + 60}. "
                          f"Run `jineeei features --market {market}` first."}  # fmt: skip
    models = models or available_models()
    out: dict = {"ok": True, "market": market, "as_of": str(df.index[-1].date()), "sessions": len(df),
                 "models_tried": models, "horizons": {}}  # fmt: skip
    for label, h in HORIZONS.items():
        w = walk(df, h, models, min_train, step)
        if w.empty:
            out["horizons"][label] = {"days": h, "ok": False, "reason": "no out-of-sample days"}
            continue
        j = judge(w, models, h, reps=reps)
        verdicts = {m: v["verdict"] for m, v in j.get("models", {}).items()}
        now = forecast_now(df, h, models, verdicts)
        chosen = pick(j.get("models", {}))
        out["horizons"][label] = {"days": h, "ok": True, **j, "now": now, "use": chosen}
    return out


def store(wconn, result: dict) -> None:
    wconn.execute(
        """INSERT INTO market_direction (market, as_of, result) VALUES (%s,%s,%s::jsonb)
           ON CONFLICT (market, as_of) DO UPDATE SET result = EXCLUDED.result, created_at = now()""",
        (result["market"], result["as_of"], json.dumps(result, default=float)),
    )
    wconn.commit()


def latest(conn, market: str) -> dict | None:
    r = conn.execute("SELECT result FROM market_direction WHERE market = %s ORDER BY as_of DESC LIMIT 1", (market,)).fetchone()
    return r[0] if r else None


# ------------------------------------------------------------------ the stock range, shifted
def stock_view(result: dict | None, beta: float | None) -> list[dict]:
    """For the Stock page: the market's expected move (only from a model that beat luck) and the shift it gives a stock
    with this beta, per horizon. The stock's own 'middle' is the no-drift line, so the shift is the whole tilt."""
    if not result or not result.get("ok"):
        return []
    out = []
    for label, h in result["horizons"].items():
        if not h.get("ok") or not h.get("use"):
            continue
        m = h["now"]["models"][h["use"]]
        base = h["now"]["models"]["base"]
        tilt = m["expected_move"] - base["expected_move"]  # what the features add to the unconditional drift
        out.append({"horizon": label, "days": h["days"], "model": h["use"], "p_up": m["p_up"],
                    "market_move": m["expected_move"], "tilt": tilt,
                    "stock_shift": None if beta is None else beta * tilt, "as_of": result["as_of"]})  # fmt: skip
    return out


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return f"market-direction {r.get('market')}: {r.get('reason')}"
    lines = [f"Market direction — {r['market']}, {r['sessions']} sessions to {r['as_of']}, models {', '.join(r['models_tried'])}"]
    for label, h in r["horizons"].items():
        if not h.get("ok"):
            lines.append(f"\n{label}: {h.get('reason')}")
            continue
        lines.append(f"\n{label} ({h['days']} sessions): check period from {h['check_from']}, {h['n_check']} days "
                     f"(≈{h['independent_check']} independent windows), market up {h['up_share_check']:.0%} of them")  # fmt: skip
        lines.append(f"  {'model':<7}{'AUC':>7}{'band':>16}{'Brier skill':>13}{'80% score':>11}{'vs base':>9}{'coverage':>10}  verdict / range")
        for m, v in h.get("models", {}).items():
            band = f"{v['auc_band'][0]:.2f}..{v['auc_band'][2]:.2f}" if v["auc_band"] else ""
            auc = f"{v['auc']:.3f}" if v["auc"] is not None else "—"
            sk = f"{v['brier_skill']:+.3f}" if v["brier_skill"] is not None else "—"
            lines.append(f"  {m:<7}{auc:>7}{band:>16}{sk:>13}{v['winkler']:>11.2f}{v['winkler_base']:>9.2f}"
                         f"{v['coverage80']:>10.0%}  {v['verdict']} / {v['range_verdict']}")  # fmt: skip
        n = h["now"]
        if h["use"]:
            m = n["models"][h["use"]]
            lines.append(f"  now ({n['as_of']}): {h['use']} says P(up) {m['p_up']:.0%}, expected {m['expected_move']:+.2%}, "
                         f"80% band {m['lo']:+.1%} to {m['hi']:+.1%}")  # fmt: skip
        else:
            lines.append("  now: no model beat luck here — no edge; keep the no-drift range")
    return "\n".join(lines)
