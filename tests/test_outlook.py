"""The outlook bands are calibrated: on data with known fat tails and volatility clustering,
the 80% band holds about 80% of outcomes, built walk-forward from earlier data only."""

import numpy as np
import pandas as pd

from jineeei.research import outlook


def _garch_prices(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    v, r = np.empty(n), np.empty(n)
    v[0] = 2e-4
    for t in range(n):
        if t:
            v[t] = 1e-5 + 0.08 * r[t - 1] ** 2 + 0.9 * v[t - 1]
        r[t] = np.sqrt(v[t]) * rng.standard_t(4) / np.sqrt(2)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2020-01-01", periods=n))


def test_bands_are_calibrated_and_ordered():
    f = outlook.forecast(_garch_prices())
    assert f["ok"]
    for h in f["horizons"]:
        p = h["prices"]
        assert p["p05"] < p["p10"] < p["p25"] < p["p50"] < p["p75"] < p["p90"] < p["p95"]
        assert abs(p["p50"] / f["last"] - 1) < 1e-9  # no drift
    for h in f["horizons"][:2]:
        assert 0.72 <= h["calibration"]["in80"] <= 0.88, h
        assert 0.40 <= h["calibration"]["in50"] <= 0.60, h
    widths = [h["moves"]["p90"] - h["moves"]["p10"] for h in f["horizons"]]
    assert widths == sorted(widths)  # longer horizon, wider band


def test_short_history_falls_back_and_too_short_is_reported():
    s = _garch_prices(200)
    f = outlook.forecast(s, calib=False)
    assert f["horizons"][2]["method"] == "normal"  # 3M: too few standardised samples
    assert outlook.forecast(s.head(30))["ok"] is False


def test_no_lookahead_in_calibration():
    """Changing prices after day t must not change the band used on day t."""
    s = _garch_prices(800)
    logp = np.log(s.to_numpy())
    z1, sig1 = outlook.standardised(logp, 21)
    logp2 = logp.copy()
    logp2[600:] += 0.5
    z2, sig2 = outlook.standardised(logp2, 21)
    assert np.allclose(sig1[:600], sig2[:600], equal_nan=True)
    assert np.allclose(z1[: 600 - 21], z2[: 600 - 21], equal_nan=True)
