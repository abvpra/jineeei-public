"""Range of outcomes: how far a stock's price may plausibly move over the next days.

This is a measured spread, not a prediction of direction. Method (filtered historical
simulation, the standard way risk desks build Value-at-Risk bands without assuming a
bell curve):

1. Volatility now: an EWMA of squared daily log returns (lambda 0.94, RiskMetrics), blended
   over the horizon toward the stock's long-run volatility, because volatility shocks fade.
2. Every past h-day return divided by the volatility forecast made at its start gives a
   standardised move z. Its empirical quantiles keep the stock's real fat tails and skew,
   which a normal distribution understates.
3. Band = today's price x exp(volatility over h days x quantile of z). The band is centred
   on no drift: past trend is not used to tilt it.

Calibration is the precision check. Walking forward through history, each band is built
only from data available on its day, and we count how often the realised price landed
inside. A well-calibrated 80% band holds about 80% of outcomes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAMBDA = 0.94  # EWMA decay (RiskMetrics daily)
PHI = 0.985  # daily persistence of a volatility shock (half-life ~46 sessions)
LONG_RUN = 500  # sessions in the long-run volatility estimate
MIN_Z = 120  # standardised samples needed for empirical quantiles; else a fat-tailed normal
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
HORIZONS = {"1W": 5, "1M": 21, "3M": 63}
# Normal quantiles widened by 15%: a conservative stand-in for short histories.
_NORMAL = {0.05: -1.645, 0.10: -1.2816, 0.25: -0.6745, 0.50: 0.0, 0.75: 0.6745,
           0.90: 1.2816, 0.95: 1.645}  # fmt: skip


def _variances(logp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(EWMA variance, long-run variance) known at the close of each day, for the next day."""
    r = pd.Series(np.diff(logp, prepend=np.nan))
    r2 = r.pow(2)
    ewma = r2.ewm(alpha=1 - LAMBDA, adjust=False, min_periods=20).mean()
    long = r2.rolling(LONG_RUN, min_periods=60).mean()
    return ewma.to_numpy(), long.to_numpy()


def horizon_sigma(var_now, var_long, h: int):
    """Standard deviation of the h-day log return when variance decays geometrically
    from var_now toward var_long."""
    decay = (1 - PHI**h) / (1 - PHI)
    total = var_long * h + (var_now - var_long) * decay
    return np.sqrt(np.maximum(total, 1e-12))


def standardised(logp: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """z[t] = (logp[t+h] - logp[t]) / sigma_h[t], using only information up to day t."""
    var_now, var_long = _variances(logp)
    sig = horizon_sigma(var_now, var_long, h)
    move = np.full(len(logp), np.nan)
    if len(logp) > h:
        move[:-h] = logp[h:] - logp[:-h]
    return move / sig, sig


def _quantiles(z: np.ndarray) -> tuple[dict[float, float], str]:
    z = z[np.isfinite(z)]
    if len(z) < MIN_Z:
        return {q: v * 1.15 for q, v in _NORMAL.items()}, "normal"
    z = z - np.median(z)  # no drift: the band says how far, not which way
    return dict(zip(QUANTILES, np.quantile(z, QUANTILES), strict=True)), "empirical"


def calibrate(logp: np.ndarray, h: int, step: int = 5, min_train: int = 250) -> dict:
    """Walk-forward hit rates of the 50% and 80% bands. Each band uses only z values whose
    outcome was already known on its day (z[s] needs the price at s+h, so s <= t-h)."""
    z, _ = standardised(logp, h)
    hits50 = hits80 = n = 0
    for t in range(min_train + h, len(logp) - h, step):
        train = z[: t - h + 1]
        train = train[np.isfinite(train)]
        if len(train) < MIN_Z or not np.isfinite(z[t]):
            continue
        q10, q25, q75, q90 = np.quantile(train - np.median(train), [0.1, 0.25, 0.75, 0.9])
        hits50 += q25 <= z[t] <= q75
        hits80 += q10 <= z[t] <= q90
        n += 1
    return {
        "n": n,
        "in50": float(hits50 / n) if n else None,
        "in80": float(hits80 / n) if n else None,
    }


def forecast(closes: pd.Series, horizons: dict[str, int] = HORIZONS, calib: bool = True) -> dict:
    """Price bands per horizon from a series of adjusted closes (index = dates)."""
    closes = closes.dropna()
    closes = closes[closes > 0]
    if len(closes) < 60:
        return {"ok": False, "reason": "needs at least 60 trading days of prices"}
    logp = np.log(closes.to_numpy(dtype=float))
    last = float(closes.iloc[-1])
    var_now, var_long = _variances(logp)
    vn = var_now[-1]
    vl = var_long[-1] if np.isfinite(var_long[-1]) else vn
    out = {
        "ok": True,
        "as_of": closes.index[-1],
        "last": last,
        "vol_now": float(np.sqrt(vn * 252)),
        "vol_long": float(np.sqrt(vl * 252)),
        "history_days": len(closes),
        "horizons": [],
    }
    for label, h in horizons.items():
        z, _ = standardised(logp, h)
        qs, method = _quantiles(z)
        sig = float(horizon_sigma(vn, vl, h))
        band = {f"p{round(q * 100):02d}": last * float(np.exp(sig * v)) for q, v in qs.items()}
        row = {
            "label": label,
            "days": h,
            "sigma": sig,
            "method": method,
            "samples": int(np.isfinite(z).sum()),
            "prices": band,
            "moves": {k: v / last - 1 for k, v in band.items()},
        }
        if calib:
            row["calibration"] = calibrate(logp, h)
        out["horizons"].append(row)
    return out


def pooled_calibration(px: pd.DataFrame, h: int, max_stocks: int = 200, seed: int = 0) -> dict:
    """Calibration across many stocks (research-check): share of outcomes inside each band."""
    ids = px.loc[px["in_universe"], "instrument_id"].unique() if "in_universe" in px else []
    rng = np.random.default_rng(seed)
    if len(ids) > max_stocks:
        ids = rng.choice(ids, max_stocks, replace=False)
    tot = {"n": 0, "in50": 0.0, "in80": 0.0, "stocks": 0}
    for _, g in px.loc[px["instrument_id"].isin(ids)].groupby("instrument_id", sort=False):
        s = g["adj_close"].dropna()
        s = s[s > 0]
        if len(s) < 400:
            continue
        c = calibrate(np.log(s.to_numpy(dtype=float)), h, step=10)
        if c["n"]:
            tot["n"] += c["n"]
            tot["in50"] += c["in50"] * c["n"]
            tot["in80"] += c["in80"] * c["n"]
            tot["stocks"] += 1
    if tot["n"]:
        tot["in50"] /= tot["n"]
        tot["in80"] /= tot["n"]
    return tot
