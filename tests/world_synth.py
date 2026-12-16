"""Planted world-market data for the tests: every series the study reads, as frames, with a chosen link from the US to India."""

import numpy as np
import pandas as pd

from jineeei.collectors import world

CFG = world.load_config()
META = {s["key"]: s for s in CFG["series"]}
KINDS = {k: v["kind"] for k, v in META.items()}


def frame(key, dates, close, open_=None):
    m = META[key]
    f = pd.DataFrame(
        {"open": close if open_ is None else open_, "close": close}, index=[d.date() for d in dates]
    )
    f["close_at"] = pd.to_datetime(
        [world.instant(d.date(), m["close_time"], m["tz"]) for d in dates], utc=True
    )
    return f


def world_frames(n=1000, mode="none", seed=1, start="2020-01-01"):
    """mode: none = India unrelated to the US; lag = India's gap and day follow the PREVIOUS US session (known at the open);
    same = India follows the US session of the SAME date, which closes after India (cannot be known: a look-ahead trap)."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, periods=n)
    u = rng.normal(0, 0.01, n)
    fr = {}
    for k in ("spx", "ixic", "dji", "rut"):
        r = u if k == "spx" else u * 0.9 + rng.normal(0, 0.004, n)
        fr[k] = frame(k, d, 100 * np.cumprod(1 + r))
    for k, sd in (
        ("vix", 0.05),
        ("indiavix", 0.04),
        ("usdinr", 0.003),
        ("brent", 0.015),
        ("n225", 0.011),
        ("hsi", 0.012),
        ("kospi", 0.011),
    ):
        fr[k] = frame(k, d, 20 * np.cumprod(1 + rng.normal(0, sd, n)))
    fr["us10y"] = frame("us10y", d, 4 + np.cumsum(rng.normal(0, 0.05, n)))
    prev_u = np.r_[0, u[:-1]]
    for k in ("nifty50", "niftybank"):
        gap, intra = rng.normal(0, 0.004, n), rng.normal(0, 0.007, n)
        if mode == "lag":
            gap, intra = gap + 0.5 * prev_u, intra + 1.0 * prev_u
        if mode == "same":
            gap, intra = gap + 0.5 * u, intra + 1.0 * u
        o, c, pc = np.zeros(n), np.zeros(n), 1000.0
        for i in range(n):
            o[i] = pc * (1 + gap[i])
            c[i] = o[i] * (1 + intra[i])
            pc = c[i]
        fr[k] = frame(k, d, c, o)
    return fr
