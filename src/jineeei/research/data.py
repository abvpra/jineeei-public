"""Research data access: tidy pandas DataFrames straight from the Jineeei database.

    from jineeei.research import data
    px = data.prices("IN", start="2024-01-01", universe="IN_LIQ")
    px.pivot(index="trade_date", columns="symbol", values="adj_close")

Every price frame carries a corporate-action-adjusted daily return (`ret`) and an
adjusted close (`adj_close`), so splits and bonuses don't look like crashes:

  India  factors from the corporate_actions table (NSE announcements: bonus, split,
         consolidation). NSE's own PREV_CLOSE is NOT adjusted on ex-dates.
  US     Alpaca's split- and dividend-adjusted close, stored as adj_close.

Bars dated before an instrument's listing date are dropped (an earlier company that used
the same ticker).

Numbers come back as floats and dates as pandas Timestamps.
"""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd
import psycopg
from psycopg.types.numeric import FloatLoader

from ..db import connect

DateLike = str | dt.date | None


def research_connection(url: str | None = None) -> psycopg.Connection:
    """Read-only connection whose NUMERIC columns load as float (much faster than Decimal).
    Uses RESEARCH_DATABASE_URL (the read-only research_ro role) when set, else DATABASE_URL."""
    conn = connect(url or os.environ.get("RESEARCH_DATABASE_URL") or None)
    conn.adapters.register_loader("numeric", FloatLoader)
    conn.read_only = True
    return conn


def query(sql: str, params: dict | Sequence | None = None, conn=None) -> pd.DataFrame:
    """Runs SQL and returns a DataFrame. Opens (and closes) its own connection if none given."""
    own = conn is None
    conn = conn or research_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [c.name for c in cur.description]
            df = pd.DataFrame(cur.fetchall(), columns=cols)
    finally:
        if own:
            conn.close()
    for c in ("trade_date", "as_of", "holiday_date"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def _dates(market: str, start: DateLike, end: DateLike) -> tuple[dt.date, dt.date]:
    end = pd.Timestamp(end).date() if end else dt.date.today()
    start = pd.Timestamp(start).date() if start else end - dt.timedelta(days=365)
    return start, end


def prices(
    market: str,
    start: DateLike = None,
    end: DateLike = None,
    *,
    symbols: Sequence[str] | None = None,
    universe: str | None = None,
    history_days: int = 0,
    conn=None,
) -> pd.DataFrame:
    """Daily bars, one row per stock per trading day, sorted by symbol and date.

    universe      only stocks that were in this universe (IN_LIQ, US_LIQ, IN_MOVER, NIFTY100, ...) at
                  some point in [start, end]; the `in_universe` column says on which days.
                  Their full price history in the range is returned, not just member days.
    history_days  also load this many calendar days before `start` (for rolling windows such
                  as 52-week highs); `in_universe` is False there.

    Columns: trade_date, instrument_id, symbol, series, open, high, low, close, prev_close,
    volume, turnover, adj_factor, adj_close, ret, [deliv_pct (IN)], [in_universe].
    """
    start, end = _dates(market, start, end)
    load_from = start - dt.timedelta(days=history_days)
    params: dict = {"m": market, "s": load_from, "e": end, "us": start}
    filters = ""
    if symbols:
        filters += " AND i.symbol = ANY(%(syms)s)"
        params["syms"] = list(symbols)
    member_col = ", FALSE AS in_universe"
    member_join = ""
    if universe:
        params["u"] = universe
        if universe.endswith(("_LIQ", "_MOVER")):  # universes with a snapshot every session
            filters += (
                " AND o.instrument_id IN (SELECT DISTINCT instrument_id FROM universe_snapshots "
                "WHERE universe = %(u)s AND as_of BETWEEN %(us)s AND %(e)s)"
            )
            member_join = (
                " LEFT JOIN universe_snapshots u ON u.universe = %(u)s "
                "AND u.instrument_id = o.instrument_id AND u.as_of = o.trade_date"
            )
            member_col = ", (u.instrument_id IS NOT NULL AND o.trade_date >= %(us)s) AS in_universe"
        else:  # dated reference lists (NIFTY100, US_BENCH, ...)
            filters += (
                " AND o.instrument_id IN (SELECT instrument_id FROM universe_members "
                "WHERE universe = %(u)s AND added_on <= %(e)s "
                "AND (removed_on IS NULL OR removed_on >= %(us)s))"
            )
            member_col = ", (o.trade_date >= %(us)s) AS in_universe"
    deliv_col, deliv_join = "", ""
    if market == "IN":
        deliv_col = ", d.deliv_pct"
        deliv_join = (
            " LEFT JOIN nse_delivery_daily d ON d.instrument_id = o.instrument_id "
            "AND d.trade_date = o.trade_date"
        )
    sql = f"""
        SELECT o.trade_date, o.instrument_id, i.symbol, i.series, o.open, o.high, o.low,
               o.close, o.prev_close, o.adj_close AS vendor_adj_close, o.volume, o.turnover, i.listed_on
               {deliv_col} {member_col}
        FROM ohlcv_daily o
        JOIN instruments i ON i.id = o.instrument_id
        {deliv_join} {member_join}
        WHERE i.market = %(m)s AND o.trade_date BETWEEN %(s)s AND %(e)s {filters}
          AND (i.listed_on IS NULL OR o.trade_date >= i.listed_on)
        ORDER BY i.symbol, o.instrument_id, o.trade_date
    """
    df = query(sql, params, conn)
    if df.empty:
        return df.drop(columns=["vendor_adj_close"]).reindex(
            columns=[*df.columns.drop("vendor_adj_close"), "adj_factor", "adj_close", "ret"]
        )
    sessions = query(
        "SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i "
        "ON i.id = o.instrument_id WHERE i.market = %(m)s AND o.trade_date BETWEEN %(s)s "
        "AND %(e)s ORDER BY 1",
        params,
        conn,
    )["trade_date"]
    actions = None
    if market == "IN":
        actions = query(
            "SELECT symbol, ex_date, factor FROM corporate_actions WHERE market = 'IN' "
            "AND factor IS NOT NULL AND ex_date BETWEEN %(s)s AND %(e)s",
            params,
            conn,
        )
    return add_adjustments(df, market, sessions, actions)


# Factors further than this from 1 are checked against the price move before being applied.
BIG_FACTOR = 0.15
# Sessions either side of the announced ex-date in which to look for the actual price move.
EX_WINDOW = 3
# Round ratios that splits, bonuses and consolidations produce, for inferring unannounced ones.
STANDARD_FACTORS = sorted(
    {1 / 2, 1 / 3, 2 / 3, 1 / 4, 3 / 4, 1 / 5, 2 / 5, 3 / 5, 4 / 5, 1 / 6, 5 / 6, 1 / 8, 1 / 10,
     1 / 15, 1 / 20, 1 / 25, 1 / 50, 1 / 100, 2, 3, 4, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100}
)  # fmt: skip


def _subsets(items: list[float]):
    n = len(items)
    for mask in range(1, 2**n):
        yield [items[i] for i in range(n) if mask >> i & 1]


def corporate_factors(
    df: pd.DataFrame, base: np.ndarray, actions: pd.DataFrame | None, infer: bool = True
) -> tuple[np.ndarray, dict]:
    """Per row: the factor by which the previous bar must be scaled to compare with this one.

    `base` is the price series being adjusted (raw close for India, Alpaca's adjusted close
    for the US). Announced actions are trusted only as far as the prices agree:
      * small factors (e.g. a 1:10 bonus, 0.909) are applied on the first bar on/after the
        ex-date — too small to verify against normal daily noise;
      * large ones are applied on whichever bar within ±3 sessions the price actually moved
        by that ratio (announced ex-dates are sometimes a day off), using the subset of
        same-week announcements that explains the move best (split + bonus together);
        if no bar moved, the announcement is skipped — it belonged to another series
        (preference shares share the symbol), was withdrawn, or the date is wrong;
    then, with `infer`, an unexplained move that matches a round split ratio on normal traded
    value is treated as an unannounced split/consolidation (genuine news moves come with
    traded-value spikes; a split leaves the rupee/dollar volume roughly unchanged).
    Returns (factors, info) where info counts what was applied, moved, skipped and inferred."""
    n = len(df)
    f = np.ones(n)
    info: dict = {"applied": 0, "moved": 0, "skipped": [], "inferred": []}
    if n == 0:
        return f, info
    inst = df["instrument_id"].to_numpy()
    dates = df["trade_date"].to_numpy()
    symbols = df["symbol"].to_numpy()
    starts = np.flatnonzero(np.r_[True, inst[1:] != inst[:-1]])
    ends = np.r_[starts[1:], n]
    acts: dict[str, list[tuple[np.datetime64, float]]] = {}
    if actions is not None and len(actions):
        a = actions.dropna(subset=["factor"])
        for sym, ex, fac in zip(
            a["symbol"], pd.to_datetime(a["ex_date"]).to_numpy(), a["factor"].astype(float),
            strict=True,
        ):  # fmt: skip
            acts.setdefault(sym, []).append((ex, fac))
    applied_rows: set[int] = set()

    for s, e in zip(starts, ends, strict=True):
        lst = sorted(acts.get(symbols[s], []))
        clusters: list[list[tuple[np.datetime64, float]]] = []
        for item in lst:  # announcements within a week of each other are one event
            if clusters and (item[0] - clusters[-1][-1][0]) <= np.timedelta64(7, "D"):
                clusters[-1].append(item)
            else:
                clusters.append([item])
        d = dates[s:e]
        for cl in clusters:
            base_row = s + int(np.searchsorted(d, cl[0][0]))
            if base_row >= e:
                continue  # ex-date after the loaded window
            if all(abs(x - 1) < BIG_FACTOR for _, x in cl):
                for ex, x in cl:
                    row = s + int(np.searchsorted(d, ex))
                    if s < row < e:
                        f[row] *= x
                        applied_rows.add(row)
                        info["applied"] += 1
                continue
            best = None
            for row in range(max(s + 1, base_row - EX_WINDOW), min(e, base_row + EX_WINDOW + 1)):
                if not (base[row - 1] > 0 and base[row] > 0):
                    continue
                raw = base[row] / base[row - 1]
                for sub in _subsets([x for _, x in cl]):
                    prod = float(np.prod(sub))
                    score = abs(raw / prod - 1)
                    if best is None or score < best[0]:
                        best = (score, row, prod, len(sub), abs(raw - 1))
            if best and best[0] < 0.35 and best[0] < best[4] - 0.05:
                _, row, prod, k, _ = best
                f[row] *= prod
                applied_rows.add(row)
                info["applied"] += k
                info["moved"] += int(row != base_row)
                if k < len(cl):
                    info["skipped"].append((symbols[s], str(cl[0][0])[:10], len(cl) - k))
            else:
                info["skipped"].append((symbols[s], str(cl[0][0])[:10], len(cl)))

    if infer:
        prev = np.r_[np.nan, base[:-1]]
        prev[starts] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            r = base / (prev * f)
        tv = df["turnover"].to_numpy(dtype=float) if "turnover" in df else np.full(n, np.nan)
        tv = np.where(np.isfinite(tv) & (tv > 0), tv, base * df["volume"].to_numpy(dtype=float))
        tv_avg = (
            pd.Series(tv).groupby(inst).transform(lambda x: x.shift().rolling(20, min_periods=5)
                                                  .mean()).to_numpy()
        )  # fmt: skip
        cand = np.flatnonzero(np.isfinite(r) & ((r < 0.6) | (r > 1.7)))
        done = np.array(sorted(applied_rows), dtype=int)
        for row in cand:
            i = np.searchsorted(done, row)
            near = (i < len(done) and done[i] - row <= EX_WINDOW) or (
                i > 0 and row - done[i - 1] <= EX_WINDOW
            )
            if near:
                continue
            k = min(STANDARD_FACTORS, key=lambda c: abs(r[row] / c - 1))
            tv_ratio = tv[row] / tv_avg[row] if tv_avg[row] and np.isfinite(tv_avg[row]) else np.nan
            if abs(r[row] / k - 1) < 0.10 and np.isfinite(tv_ratio) and 0.15 <= tv_ratio <= 4:
                f[row] *= k
                info["inferred"].append((symbols[row], str(dates[row])[:10], round(k, 4)))
    return f, info


def add_adjustments(
    df: pd.DataFrame, market: str, sessions: pd.Series, actions: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Adds adj_factor, adj_close and ret (see corporate_factors for how factors are chosen).

    India: raw closes adjusted by NSE corporate-action announcements (+ inferred splits).
    US: Alpaca's adjusted close, plus inferred splits Alpaca missed (mostly reverse splits).
    The returned frame's attrs["adjustments"] says what was applied, moved, skipped, inferred.
    `sessions` (every trading date of the market) is kept for callers that need it."""
    df = df.sort_values(["instrument_id", "trade_date"]).reset_index(drop=True)
    g = df.groupby("instrument_id", sort=False)
    if market == "IN":
        base = df["close"].to_numpy(dtype=float)
    else:
        base = df["vendor_adj_close"].fillna(df["close"]).to_numpy(dtype=float)
    factor, info = corporate_factors(df, base, actions if market == "IN" else None)
    fs = pd.Series(factor, index=df.index)
    # Back-adjust: adj_t = base_t * product of factors after t.
    rev_cum = fs[::-1].groupby(df["instrument_id"][::-1]).cumprod()[::-1]
    after_t = (rev_cum / fs).to_numpy(dtype=float)
    adj = base * after_t
    prev_base = pd.Series(base, index=df.index).groupby(df["instrument_id"]).shift()
    df["adj_close"] = adj
    df["adj_factor"] = adj / df["close"]
    df["ret"] = pd.Series(base, index=df.index) / (prev_base * fs) - 1
    df["ret"] = df["ret"].where(g.cumcount() > 0)
    out = df.drop(columns=["vendor_adj_close"]).sort_values(
        ["symbol", "instrument_id", "trade_date"], ignore_index=True
    )
    out.attrs["adjustments"] = info
    return out


def universe(market: str, as_of: DateLike = None, conn=None) -> pd.DataFrame:
    """The liquidity universe (IN_LIQ / US_LIQ) as known at the close of `as_of`."""
    name = f"{market}_LIQ"
    return query(
        """
        SELECT s.as_of, s.rank, i.symbol, i.series, i.name, s.avg_traded_value
        FROM universe_snapshots s JOIN instruments i ON i.id = s.instrument_id
        WHERE s.universe = %(u)s AND s.as_of = (
            SELECT max(as_of) FROM universe_snapshots WHERE universe = %(u)s AND as_of <= %(d)s)
        ORDER BY s.rank
        """,
        {"u": name, "d": pd.Timestamp(as_of).date() if as_of else dt.date.today()},
        conn,
    )


def index_closes(
    names: Sequence[str] = ("NIFTY 100", "NIFTY 50", "NIFTY 500"),
    start: DateLike = None,
    end: DateLike = None,
    conn=None,
) -> pd.DataFrame:
    """NSE index closes, wide: one column per index."""
    start, end = _dates("IN", start, end)
    df = query(
        "SELECT trade_date, index_name, close FROM index_daily WHERE market = 'IN' "
        "AND index_name = ANY(%s) AND trade_date BETWEEN %s AND %s ORDER BY 1",
        ([n.upper() for n in names], start, end),
        conn,
    )
    return df.pivot(index="trade_date", columns="index_name", values="close")


def fii_dii(start: DateLike = None, end: DateLike = None, conn=None) -> pd.DataFrame:
    """FII and DII net cash-market flows, ₹ crore, wide."""
    start, end = _dates("IN", start, end)
    df = query(
        "SELECT trade_date, category, net_cr FROM fii_dii_flows "
        "WHERE trade_date BETWEEN %s AND %s ORDER BY 1",
        (start, end),
        conn,
    )
    return df.pivot(index="trade_date", columns="category", values="net_cr")
