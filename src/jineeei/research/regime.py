"""Market regime: one row per market per session, the same for every stock that day (ML plan P3).

Stock features say how a stock stands against the others; these say what kind of market it is:
  * index trend: benchmark return over 5/20/60 sessions, distance from its 50/200-session average,
    20-session volatility, drawdown from its 1-year high (India NIFTY 100, US SPY);
  * fear: VIX level, its 5-session change and where it sits in its own last year
    (India VIX from NSE's index files; US Cboe VIX via `jineeei us-vix`); empty when not stored;
  * breadth of the liquid universe that day: share that rose (and its 5-session average), share
    above their 50/200-session average, new 52-week highs minus lows, dispersion of 20-session returns;
  * India: FII / DII net cash buying over 5 and 20 sessions (₹ crore). NSE only serves the latest
    day, so this history starts when the nightly job started collecting it.

Point in time: everything uses closes up to and including that session, and membership of the
liquid universe on that day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

COLS = [
    "idx_ret5", "idx_ret20", "idx_ret60", "idx_ma50", "idx_ma200", "idx_vol20", "idx_dd252",
    "vix", "vix_chg5", "vix_pct252",
    "breadth_up", "breadth_up5", "breadth_ma50", "breadth_ma200", "hi_lo_52", "disp20",
    "fii_net5", "fii_net20", "dii_net5", "dii_net20",
]  # fmt: skip
VIX_NAME = {"IN": "INDIA VIX", "US": "VIX"}


def vix(rconn, market: str, start, end) -> pd.Series:
    """Stored VIX closes by date (India: any index_daily name containing VIX)."""
    cond = "index_name ILIKE '%%VIX%%'" if market == "IN" else "index_name = 'VIX'"
    df = data.query(f"SELECT trade_date, close FROM index_daily WHERE market = %s AND {cond} "
                    "AND trade_date BETWEEN %s AND %s ORDER BY 1", (market, start, end), rconn)  # fmt: skip
    if df.empty:
        return pd.Series(dtype=float)
    s = df.set_index("trade_date")["close"].astype(float)
    return s[~s.index.duplicated(keep="last")]


def flows(rconn, start, end) -> pd.DataFrame:
    """India FII / DII net ₹ crore by date (columns FII, DII), empty frame if none."""
    df = data.query("SELECT trade_date, category, net_cr FROM fii_dii_flows "
                    "WHERE trade_date BETWEEN %s AND %s", (start, end), rconn)  # fmt: skip
    if df.empty:
        return pd.DataFrame(columns=["FII", "DII"])
    return df.pivot_table(index="trade_date", columns="category", values="net_cr", aggfunc="last")


def _pct_of_window(s: pd.Series, n: int = 252, min_periods: int = 60) -> pd.Series:
    """Percentile (0-1) of each value within its own trailing window (inclusive)."""
    a = s.to_numpy(dtype=float)
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        if not np.isfinite(a[i]):
            continue
        w = a[max(0, i - n + 1) : i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= min_periods:
            out[i] = float((w <= a[i]).mean())
    return pd.Series(out, index=s.index)


def frame(close: pd.DataFrame, member: pd.DataFrame, bench: pd.Series,
          vix_s: pd.Series | None = None, flow: pd.DataFrame | None = None) -> pd.DataFrame:  # fmt: skip
    """Regime columns for every date of `close` (dates x instruments, adjusted closes).

    `member` (same shape, bool) is the liquid universe on each day; `bench` the benchmark's closes
    (any dates: it is aligned to the sessions, carrying the last known close forward)."""
    idx = close.index
    out = pd.DataFrame(index=idx, columns=COLS, dtype=float)
    if len(bench):
        b = bench.sort_index()
        b = b.reindex(b.index.union(idx)).ffill().reindex(idx)
        # windows over the benchmark's own sessions would be nicer, but the stock sessions are the
        # market's sessions: the same calendar
        for n in (5, 20, 60):
            out[f"idx_ret{n}"] = b / b.shift(n) - 1
        out["idx_ma50"] = b / b.rolling(50, min_periods=40).mean() - 1
        out["idx_ma200"] = b / b.rolling(200, min_periods=150).mean() - 1
        out["idx_vol20"] = b.pct_change().rolling(20, min_periods=15).std() * np.sqrt(252)
        out["idx_dd252"] = b / b.rolling(252, min_periods=120).max() - 1
    if vix_s is not None and len(vix_s):
        v = vix_s.sort_index()
        v = v.reindex(v.index.union(idx)).ffill(limit=3).reindex(idx)
        out["vix"] = v
        out["vix_chg5"] = v / v.shift(5) - 1
        out["vix_pct252"] = _pct_of_window(v)

    mem = member.reindex(index=idx, columns=close.columns).fillna(False).astype(bool)
    ret = close / close.shift() - 1

    def share(cond: pd.DataFrame, known: pd.DataFrame) -> pd.Series:
        """Share of the day's members (with a known value) for which `cond` holds."""
        ok = known & mem
        return (cond & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)

    out["breadth_up"] = share(ret > 0, ret.notna())
    out["breadth_up5"] = out["breadth_up"].rolling(5, min_periods=3).mean()
    for n in (50, 200):
        ma = close.rolling(n, min_periods=int(n * 0.8)).mean()
        out[f"breadth_ma{n}"] = share(close > ma, ma.notna() & close.notna())
    hi = close.rolling(252, min_periods=200).max()
    lo = close.rolling(252, min_periods=200).min()
    has = hi.notna() & mem
    out["hi_lo_52"] = (((close >= hi) & has).sum(axis=1) - ((close <= lo) & has).sum(axis=1)) / (
        has.sum(axis=1).replace(0, np.nan)
    )
    r20 = (close / close.shift(20) - 1).where(mem)
    out["disp20"] = r20.std(axis=1).where(r20.notna().sum(axis=1) >= 10)

    if flow is not None and len(flow):
        f = flow.sort_index().reindex(idx)  # a session without a published figure stays empty
        for cat, col in (("FII", "fii"), ("DII", "dii")):
            if cat in f.columns:
                s = f[cat].astype(float)
                out[f"{col}_net5"] = s.rolling(5, min_periods=4).sum()
                out[f"{col}_net20"] = s.rolling(20, min_periods=16).sum()
    return out.astype(float)


def store(wconn, market: str, reg: pd.DataFrame) -> int:
    """Upsert regime rows (index = session dates)."""
    from ..db import upsert

    if reg.empty:
        return 0
    vals = reg[COLS].to_numpy(dtype=float).astype(object)
    vals[~np.isfinite(reg[COLS].to_numpy(dtype=float))] = None
    rows = [
        (market, pd.Timestamp(d).date(), *v) for d, v in zip(reg.index, vals.tolist(), strict=True)
    ]
    return upsert(wconn, "regime_daily", ["market", "as_of", *COLS], ["market", "as_of"], rows)


# ----------------------------------------------------------------------------- aligned world returns (India only, gated by the lead-lag study)
WORLD_COLS = [
    "world_spx_ret",
    "world_ixic_ret",
    "world_rut_ret",
    "world_vix_chg",
    "world_asia_ret",
    "world_usdinr_ret",
    "world_us10y_chg",
    "world_brent_ret",
]
_WORLD_SRC = {"world_spx_ret": "spx", "world_ixic_ret": "ixic", "world_rut_ret": "rut", "world_vix_chg": "vix", "world_usdinr_ret": "usdinr",
              "world_us10y_chg": "us10y", "world_brent_ret": "brent"}  # fmt: skip
ASIA = ["n225", "hsi", "kospi"]


def world_features(frames: dict, kinds: dict) -> pd.DataFrame:
    """One row per Indian session: the world's returns that had finished inside that session's window (research/world_markets.aligned_returns).
    Asia is the mean of Nikkei, Hang Seng and KOSPI over the ones that traded. A day a market was shut is empty, not zero."""
    from . import world_markets as wm

    keys = [*dict.fromkeys([*_WORLD_SRC.values(), *ASIA])]
    ar = wm.aligned_returns(frames, kinds, keys)
    out = pd.DataFrame(index=ar.index)
    for col, k in _WORLD_SRC.items():
        out[col] = ar[k]
    out["world_asia_ret"] = (
        ar[ASIA].mean(axis=1, skipna=True) if all(a in ar for a in ASIA) else np.nan
    )
    return out[WORLD_COLS].astype(float)


def store_world(wconn, market: str, reg: pd.DataFrame) -> int:
    """Write the world columns onto existing regime_daily rows (a session without a regime row is left alone)."""
    if reg.empty:
        return 0
    sets = ", ".join(f"{c} = %s" for c in WORLD_COLS)
    n = 0
    with wconn.cursor() as cur:
        for d, row in zip(reg.index, reg[WORLD_COLS].to_numpy(dtype=float), strict=True):
            vals = [None if not np.isfinite(v) else float(v) for v in row]
            cur.execute(
                f"UPDATE regime_daily SET {sets} WHERE market = %s AND as_of = %s",
                (*vals, market, pd.Timestamp(d).date()),
            )
            n += cur.rowcount
    return n


def world_update(rconn, wconn, market: str = "IN") -> int:
    """Fill the aligned world columns for India, but only while the latest lead-lag study has a passing model. Returns rows written."""
    if market != "IN":
        return 0
    from . import world_leadlag
    from . import world_markets as wm

    if not world_leadlag.gate(wconn):
        return 0
    frames = wm.load(rconn)
    if wm.HOME not in frames:
        return 0
    kinds = {k: v["kind"] for k, v in wm.meta().items()}
    return store_world(wconn, market, world_features(frames, kinds))
