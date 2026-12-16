"""Movers study: can we pick, in advance, the stocks that rise 10%+ within a month?

The owner's idea: every month some liquid stocks rise 10-12%; pick 2-5 of them at (or just
before) the start of the move, exit on the gain, repeat. This module measures, on stored
history, whether any rule finds those stocks better than random picks do.

1. Base rate   share of liquid stocks that touched +target (and -target) within `horizon`
               sessions, per start day. This is the hit rate of a random pick.
2. Fingerprint for each feature known at the start day (momentum, volume, gaps, events,
               52-week high, ...), the hit rate of its top and bottom fifth, measured
               separately on the first 60% of history (fit) and the rest (check). A feature
               that only helps in one half is noise.
3. Rules       each rule ranks the liquid universe on a start day and buys its top `top`
               stocks. Trade: exit at the first close at +target (take profit) or at -stop
               (stop loss), else at the close `horizon` sessions later; round-trip costs
               deducted. The rule with the best fit-period result is the honest pick, and
               its check-period result is the number that counts. Rules are compared on the fit period by
               the lower 95% bound of their average trade, not the average itself.
4. Luck band   on every start day, the same number of random liquid stocks, 300 times. A
               rule only shows an edge if its check-period result is above the band.

Start days are every `step` sessions (default weekly), each holding up to `horizon`
sessions, so baskets overlap; averages are per trade and per basket. Daily closes only:
an intraday touch of the target that closed lower is not counted, and a gap through the stop
is booked at the gapped close (as it would be in practice).

Point in time: features use data up to the start day's close and the trade enters at that
close. Event dates (results, dividends) use the real dates, which companies announce days to
weeks ahead, so "event soon" is slightly optimistic. Sectors use the latest stored sector.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

COSTS = {"IN": 0.0035, "US": 0.0010}  # round trip: India delivery ≈0.3-0.4%; US ≈ slippage
MIN_ELIGIBLE = 30  # liquid stocks needed on a start day
MIN_TRADES = 30  # trades needed in a period before a verdict is shown
REPS = 300


@dataclass
class Params:
    target: float = 0.10  # take profit (also the size of move counted as a "mover")
    stop: float = 0.05  # stop loss; 0 = no stop
    horizon: int = 20  # sessions held at most (20 ≈ one month)
    top: int = 5  # stocks bought per start day
    step: int = 5  # sessions between start days
    fit_share: float = 0.6  # first part of history used to choose, the rest to check
    cost: float | None = None  # round-trip cost; default per market
    exit_before_event: bool = False  # sell at the close before a results filing inside the hold

    def resolved_cost(self, market: str) -> float:
        return COSTS.get(market, 0.002) if self.cost is None else self.cost


# ----------------------------------------------------------------------------- features

FEATURES: dict[str, dict] = {
    "ret5": {"label": "Last week's return", "fmt": "pct"},
    "ret20": {"label": "Last month's return", "fmt": "pct"},
    "mom12_1": {"label": "12-1 month momentum", "fmt": "pct"},
    "near_high": {"label": "Close ÷ 52-week high", "fmt": "ratio"},
    "breakout": {"label": "Closed at a 52-week high", "fmt": "flag"},
    "vol_ratio": {"label": "Volume ÷ 20-day average (today)", "fmt": "x"},
    "vol_ratio5": {"label": "Volume ÷ 60-day average (last week)", "fmt": "x"},
    "gap": {"label": "Today's opening gap", "fmt": "pct"},
    "volat": {"label": "Volatility (60 days, yearly)", "fmt": "pct"},
    "excess5": {"label": "Last week vs the average stock", "fmt": "pct"},
    "sector5": {"label": "Sector's last-week return", "fmt": "pct"},
    "deliv_change": {"label": "Delivery % vs 20-day average", "fmt": "pts"},
    "event_soon": {"label": "Results/dividend in the next 5 sessions", "fmt": "flag"},
    "event_recent": {"label": "Results/dividend in the last 3 sessions", "fmt": "flag"},
    "results_ahead": {"label": "Results due in 5–10 sessions", "fmt": "flag"},
    "results_react": {"label": "Reaction to the last results (≤20 sessions ago)", "fmt": "pct"},
    "results_react_vol": {"label": "Volume on that reaction ÷ 20-day average", "fmt": "x"},
    "results_since": {"label": "Sessions since that reaction", "fmt": "num"},
    "since_react": {"label": "Close vs the reaction-day close", "fmt": "pct"},
}
# New listings (spec claude/jineeei-new-listings-spec.md): stocks too young for the 12-1 and 52-week features. `age` is the
# stock's own bars (+ the sessions before the loaded window when listed_on is known; a stock present at the window's first
# session with no listing date counts as old). Young-stock columns exist only while age < NEW_AGE.
NEW_AGE = 252
SETTLE_SESSIONS = 3  # the first sessions (IPO-day spikes) never set the high since listing
MIN_BASE_AGE = 20
LISTING_BREAKOUT_VOL, LISTING_BASE_LEN, LISTING_BASE_DEPTH = 1.5, 15, 0.35
LISTING_MOM_MIN_AGE, LISTING_NEAR_HIGH = 60, 0.9
LISTING_FEATURES: dict[str, dict] = {
    "age": {"label": "Sessions since listing", "fmt": "num"},
    "new_listing": {"label": "Listed less than a year ago", "fmt": "flag"},
    "near_high_l": {"label": "Close ÷ high since listing", "fmt": "ratio"},
    "breakout_l": {"label": "Closed above the high since listing", "fmt": "flag"},
    "base_len": {"label": "Sessions since the high since listing", "fmt": "num"},
    "base_depth": {"label": "Deepest fall since that high", "fmt": "pct"},
    "mom_l": {"label": "Return since listing day 5", "fmt": "pct"},
    "near_high_any": {"label": "Close ÷ 52-week high (or since listing)", "fmt": "ratio"},
    "mom_any": {"label": "12-1 momentum (or since listing, yearly rate)", "fmt": "pct"},
    "mom12_1_missing": {"label": "12-1 momentum not available", "fmt": "flag"},
    "near_high_missing": {"label": "52-week high not available", "fmt": "flag"},
}
# "52-week breakout after a positive results reaction": closed at a 52-week high on >= BR_VOLUME x volume,
# within BR_SINCE sessions of a results reaction of at least BR_REACT on >= BR_REACT_VOL x volume
BR_VOLUME, BR_REACT, BR_REACT_VOL, BR_SINCE = 2.0, 0.03, 1.5, 10
# short-term reversal rules (buy a dip in an uptrend): a day down at least REV_DROP or REV_Z sigma of the last 60 daily
# moves; or a 2-day RSI under REV_RSI2, or a close REV_DEV10 sigma under its 10-day average. "Uptrend" = above the
# 200-day average, or within 15% of the 52-week high, or 12-1 momentum in the top half of the day's liquid stocks.
REV_DROP, REV_Z, REV_RSI2, REV_DEV10 = 0.05, -2.0, 10.0, -2.0
REV_NEAR_HIGH = 0.85
SHORT_RULES = (
    "reversal_dip",
    "oversold_uptrend",
)  # judged at 3/5/10 sessions (movers --horizons 3,5,10)
REACT_WINDOW = 20  # sessions after a results reaction during which the results_* features are set
CLUSTER_DAYS = 10  # results dates of one stock this close together are the same filing


def wide_frames(px: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Dates x instrument matrices from a data.prices() frame (with in_universe)."""

    def piv(col, agg="last"):
        return px.pivot_table(index="trade_date", columns="instrument_id", values=col,
                              aggfunc=agg).sort_index()  # fmt: skip

    close = piv("adj_close")
    idx, cols = close.index, close.columns
    out = {"close": close}
    for c in ("volume", "open"):
        out[c] = piv(c).reindex(index=idx, columns=cols)
    out["factor"] = piv("adj_factor").reindex(index=idx, columns=cols)
    out["member"] = (
        piv("in_universe", "max").reindex(index=idx, columns=cols).astype("boolean").fillna(False).astype(bool)
    )
    if "deliv_pct" in px.columns and px["deliv_pct"].notna().any():
        out["deliv"] = piv("deliv_pct").reindex(index=idx, columns=cols)
    return out


def event_matrix(
    events: pd.DataFrame | None, index: pd.DatetimeIndex, sym_cols: dict
) -> pd.DataFrame:
    """True on the session of (or first session after) each known event of each stock."""
    cols = sorted({c for ids in sym_cols.values() for c in ids})
    m = pd.DataFrame(False, index=index, columns=cols)
    if events is None or events.empty or not len(index):
        return m
    pos = np.searchsorted(index.values, pd.to_datetime(events["event_date"]).values)
    for sym, p in zip(events["symbol"], pos, strict=True):
        if p < len(index):
            for c in sym_cols.get(sym, ()):
                m.iat[p, m.columns.get_loc(c)] = True
    return m


def results_dates(events: pd.DataFrame | None) -> pd.DataFrame:
    """One row per results filing: symbol, filing_date (Timestamp), source. Dates of one stock
    within CLUSTER_DAYS of each other are one filing (a board-meeting notice and the filing
    itself, or consolidated and standalone); the filing's own date wins over a notice."""
    cols = ["symbol", "filing_date", "source"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)
    ev = events
    if "kind" in ev.columns:
        ev = ev.loc[ev["kind"] == "results"]
    if ev.empty:
        return pd.DataFrame(columns=cols)
    ev = ev.assign(filing_date=pd.to_datetime(ev["event_date"]),
                   source=ev["source"] if "source" in ev.columns else "")  # fmt: skip
    ev = ev.sort_values(["symbol", "filing_date"])
    out = []
    for sym, g in ev.groupby("symbol", sort=False):
        cluster: list = []
        for r in g.itertuples():
            if cluster and (r.filing_date - cluster[0].filing_date).days > CLUSTER_DAYS:
                out.append(_pick(cluster))
                cluster = []
            cluster.append(r)
        if cluster:
            out.append(_pick(cluster))
    return pd.DataFrame(out, columns=cols).sort_values("filing_date").reset_index(drop=True)


def _pick(cluster: list) -> tuple:
    own = [r for r in cluster if r.source != "notice"] or cluster
    r = own[0]
    return (r.symbol, r.filing_date, r.source)


def filing_sessions(index: pd.DatetimeIndex, dates) -> tuple[np.ndarray, np.ndarray]:
    """(pre, t0) session positions for filing dates: `pre` is the last session before the filing
    date (its close cannot contain the news), `t0` the first session after it. The filing time
    is not stored, so the reaction is measured from close(pre) to close(t0): it covers a filing
    during market hours (reaction that day) and one after the close (reaction next day)."""
    d = pd.to_datetime(pd.Series(dates)).to_numpy(dtype="datetime64[ns]")
    v = index.to_numpy(dtype="datetime64[ns]")
    return np.searchsorted(v, d, side="left") - 1, np.searchsorted(v, d, side="right")


def results_features(c: pd.DataFrame, v: pd.DataFrame, res: pd.DataFrame,
                     sym_cols: dict, ext: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Point-in-time features of each stock's latest results reaction (known at t0's close) and
    whether results are due 5-10 sessions ahead (announced dates, like event_soon)."""
    n, cols = len(c.index), c.columns
    pos = {col: k for k, col in enumerate(cols)}
    C, V = c.to_numpy(dtype=float), v.to_numpy(dtype=float)
    react = np.full(C.shape, np.nan)
    rvol, since, srel = react.copy(), react.copy(), react.copy()
    ahead = np.zeros((len(ext), len(cols)))
    pre, t0 = filing_sessions(c.index, res["filing_date"])
    fi = np.searchsorted(ext.to_numpy(dtype="datetime64[ns]"),
                         pd.to_datetime(res["filing_date"]).to_numpy(dtype="datetime64[ns]"))  # fmt: skip
    for sym, p, t, f in zip(res["symbol"], pre, t0, fi, strict=True):
        for col in sym_cols.get(sym, ()):
            k = pos.get(col)
            if k is None:
                continue
            if f < len(ext):
                lo, hi = max(0, f - 10), max(0, f - 5 + 1)
                ahead[lo:hi, k] = 1.0
            if (
                p < 20
                or t >= n
                or not (np.isfinite(C[p, k]) and np.isfinite(C[t, k]) and C[p, k] > 0)
            ):
                continue
            r = C[t, k] / C[p, k] - 1
            base = np.nanmean(V[p - 19 : p + 1, k])
            vr = np.nanmax(V[p + 1 : t + 1, k]) / base if base and base > 0 else np.nan
            end = min(n, t + REACT_WINDOW + 1)
            react[t:end, k] = r
            rvol[t:end, k] = vr
            since[t:end, k] = np.arange(end - t)
            srel[t:end, k] = C[t:end, k] / C[t, k] - 1
    mk = lambda a: pd.DataFrame(a, index=c.index, columns=cols)
    return {"results_ahead": pd.DataFrame(ahead, index=ext, columns=cols).reindex(c.index),
            "results_react": mk(react), "results_react_vol": mk(rvol),
            "results_since": mk(since), "since_react": mk(srel)}  # fmt: skip


def next_filing_pre(index: pd.DatetimeIndex, cols, res: pd.DataFrame,
                    sym_cols: dict) -> np.ndarray:  # fmt: skip
    """dates x instruments: for a trade entered at close t, the session to sell at (the last one
    before the next results filing whose reaction comes after t), else -1."""
    n = len(index)
    out = np.full((n, len(cols)), -1, dtype=int)
    if res is None or res.empty:
        return out
    pos = {col: k for k, col in enumerate(cols)}
    pre, t0 = filing_sessions(index, res["filing_date"])
    by: dict[int, list] = {}
    for sym, p, t in zip(res["symbol"], pre, t0, strict=True):
        for col in sym_cols.get(sym, ()):
            if col in pos:
                by.setdefault(pos[col], []).append((t, p))
    ar = np.arange(n)
    for k, lst in by.items():
        lst.sort()
        ts = np.array([x[0] for x in lst])
        ps = np.array([x[1] for x in lst])
        j = np.searchsorted(ts, ar, side="right")  # first filing whose reaction is after t
        ok = j < len(ts)
        out[ok, k] = np.maximum(ps[np.minimum(j, len(ts) - 1)][ok], ar[ok])
    return out


def listing_dates(px: pd.DataFrame) -> pd.Series | None:
    """instrument_id -> listing date from a data.prices() frame (None when the column isn't there)."""
    if "listed_on" not in px.columns or "instrument_id" not in px.columns:
        return None
    s = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["listed_on"]
    return pd.to_datetime(s)


def listing_features(w: dict[str, pd.DataFrame], f: dict[str, pd.DataFrame], listed: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """Age and the young-stock features (see LISTING_FEATURES). Point in time: every value uses bars up to that close."""
    c = w["close"]
    idx, T, N = c.index, *c.shape
    cl = c.to_numpy(float)
    valid = np.isfinite(cl)
    cnt = valid.cumsum(axis=0).astype(float)
    offset = np.zeros(N)
    if T:
        d0 = pd.Timestamp(idx[0]).to_datetime64().astype("datetime64[D]")
        for j in np.flatnonzero(valid[0]):  # present at the window's first session: how old was it then?
            ld = listed.get(c.columns[j]) if listed is not None else None
            offset[j] = float(np.busday_count(pd.Timestamp(ld).to_datetime64().astype("datetime64[D]"), d0)) if ld is not None and pd.notna(ld) else NEW_AGE
    age = np.where(cnt > 0, cnt + offset[None, :], np.nan)
    age = np.minimum(age, 1000.0)
    hi_l = np.full((T, N), np.nan)
    base_len, base_depth, mom_l = (np.full((T, N), np.nan) for _ in range(3))
    for j in np.flatnonzero(((age < NEW_AGE) & valid).any(axis=0)):
        col, a = cl[:, j], age[:, j]
        peak, peak_t, low, c5 = -np.inf, -1, np.inf, np.nan
        for t in range(T):
            if not valid[t, j]:
                continue
            if a[t] < NEW_AGE:
                if np.isfinite(peak) and peak > 0:
                    hi_l[t, j], base_len[t, j], base_depth[t, j] = peak, t - peak_t, low / peak - 1
                if a[t] == 5:
                    c5 = col[t]
                if np.isfinite(c5) and a[t] > 5:
                    mom_l[t, j] = col[t] / c5 - 1
            if a[t] > SETTLE_SESSIONS:  # the first sessions never set the high
                if col[t] > peak:
                    peak, peak_t, low = col[t], t, col[t]
                else:
                    low = min(low, col[t])
    young = (age < NEW_AGE) & valid
    with np.errstate(invalid="ignore", divide="ignore"):
        near_l = np.where(np.isfinite(hi_l), cl / np.maximum(hi_l, cl), np.nan)
        brk_l = np.where(np.isfinite(hi_l), ((cl > hi_l) & (age >= MIN_BASE_AGE)).astype(float), np.nan)
        ann = np.clip((1 + mom_l) ** (NEW_AGE / np.maximum(age - 5, 1)) - 1, -2.0, 2.0)
    mom, near = f["mom12_1"].to_numpy(float), f["near_high"].to_numpy(float)
    mk = lambda a: pd.DataFrame(a, index=idx, columns=c.columns)
    out = {
        "age": mk(np.where(valid, age, np.nan)),
        "new_listing": mk(np.where(valid, young.astype(float), np.nan)),
        "near_high_l": mk(near_l), "breakout_l": mk(brk_l), "base_len": mk(base_len), "base_depth": mk(base_depth),
        "mom_l": mk(mom_l),
        "near_high_any": mk(np.where(np.isfinite(near), near, near_l)),
        "mom_any": mk(np.where(np.isfinite(mom), mom, ann)),
        "mom12_1_missing": mk(np.where(valid, (~np.isfinite(mom)).astype(float), np.nan)),
        "near_high_missing": mk(np.where(valid, (~np.isfinite(near)).astype(float), np.nan)),
    }
    return out


def features(w: dict[str, pd.DataFrame], events: pd.DataFrame | None = None,
             symbols: pd.Series | None = None, sectors: dict | None = None,
             listed: pd.Series | None = None) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Each feature as a dates x instrument matrix, using data up to that day's close."""
    c, v = w["close"], w["volume"]
    member = w["member"]
    ret = c / c.shift() - 1
    f: dict[str, pd.DataFrame] = {}
    f["ret5"] = c / c.shift(5) - 1
    f["ret20"] = c / c.shift(20) - 1
    f["mom12_1"] = c.shift(21) / c.shift(252) - 1
    hi = c.rolling(252, min_periods=200).max()
    f["near_high"] = c / hi
    f["breakout"] = (
        (c > c.shift().rolling(252, min_periods=200).max()).astype(float).where(hi.notna())
    )
    f["vol_ratio"] = v / v.shift().rolling(20, min_periods=15).mean()
    f["vol_ratio5"] = v.rolling(5).mean() / v.shift(5).rolling(60, min_periods=40).mean()
    f["gap"] = (w["open"] * w["factor"]) / c.shift() - 1
    f["volat"] = ret.rolling(60, min_periods=40).std() * np.sqrt(252)
    r5m = f["ret5"].where(member)
    f["excess5"] = f["ret5"].sub(r5m.mean(axis=1), axis=0)
    # inputs of the short-term reversal rules (read by rule_scores only; they are not Movers columns)
    f["ret1"] = ret
    f["ret_z"] = (
        ret / ret.shift().rolling(60, min_periods=40).std()
    )  # today's move in σ of the last 60 daily moves
    gain, loss = ret.clip(lower=0), (-ret).clip(lower=0)
    ag, al = (
        gain.ewm(alpha=0.5, adjust=False, min_periods=2).mean(),
        loss.ewm(alpha=0.5, adjust=False, min_periods=2).mean(),
    )
    f["rsi2"] = (
        (100 * ag / (ag + al)).where((ag + al) > 0, 50.0).where(ag.notna())
    )  # Wilder 2-day RSI
    m10, s10 = c.rolling(10, min_periods=8).mean(), c.rolling(10, min_periods=8).std()
    f["dev10_z"] = (c - m10) / s10.where(
        s10 > 0
    )  # close vs its 10-day average, in σ of the 10 closes
    f["ma200_dist"] = c / c.rolling(200, min_periods=150).mean() - 1
    f |= listing_features(w, f, listed)
    if sectors and symbols is not None:
        sec = pd.Series({iid: sectors.get(symbols.get(iid)) for iid in c.columns})
        if sec.notna().mean() >= 0.5:
            groups = sec.dropna().groupby(sec.dropna()).groups
            s5 = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
            for ids in groups.values():
                ids = list(ids)
                if len(ids) >= 3:
                    mean = r5m[ids].mean(axis=1).where(r5m[ids].notna().sum(axis=1) >= 3)
                    s5[ids] = np.repeat(mean.to_numpy()[:, None], len(ids), axis=1)
            f["sector5"] = s5
    if "deliv" in w:
        d = w["deliv"]
        f["deliv_change"] = d - d.shift().rolling(20, min_periods=15).mean()
    if events is not None and len(events) and symbols is not None:
        sym_cols: dict[str, list] = {}
        for iid, s in symbols.items():
            sym_cols.setdefault(s, []).append(iid)
        # Extend the calendar a few weeks past the last stored session, so that upcoming
        # (announced) events count for "event soon" on the latest days. Weekdays approximate
        # the coming sessions; holidays only shift the 5-session window by a day.
        ext = c.index.append(pd.bdate_range(c.index[-1] + pd.Timedelta(days=1), periods=15))
        e = event_matrix(events, ext, sym_cols).reindex(columns=c.columns, fill_value=False)
        if e.to_numpy().any():
            ef = e.astype(float)
            # next 5 sessions (t+1..t+5) and last 3 sessions (t-3..t)
            soon = (ef[::-1].rolling(5, min_periods=1).max()[::-1].shift(-1) > 0).astype(float)
            f["event_soon"] = soon.reindex(c.index)
            f["event_recent"] = (
                (ef.rolling(4, min_periods=1).max() > 0).astype(float).reindex(c.index)
            )
        res = results_dates(events)
        if len(res):
            f |= results_features(c, v, res, sym_cols, ext)
    return f


# ----------------------------------------------------------------------------- outcomes


def trade_paths(close: np.ndarray, t: int, horizon: int) -> np.ndarray:
    """Returns (horizon x stocks) of close[t+k]/close[t]-1 for k=1..horizon, carrying the last
    known close forward where a stock stops trading."""
    fut = close[t + 1 : t + 1 + horizon]
    fut = pd.DataFrame(fut).ffill().to_numpy()
    return np.clip(fut / close[t] - 1, -0.95, 3.0)


def trade_outcome(paths: np.ndarray, target: float, stop: float) -> tuple[np.ndarray, np.ndarray]:
    """Per stock: (gross return, sessions held) for take-profit at +target / stop at -stop,
    else exit at the last row. Daily closes only."""
    h, n = paths.shape
    up = paths >= target
    dn = paths <= -stop if stop > 0 else np.zeros_like(up)
    hit = up | dn
    first = np.where(hit.any(axis=0), hit.argmax(axis=0), h - 1)
    last_valid = np.isfinite(paths)
    first = np.where(last_valid[first, np.arange(n)], first, h - 1)
    ret = paths[first, np.arange(n)]
    return ret, first + 1


def trade_outcome_capped(paths: np.ndarray, target: float, stop: float,
                         cap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """trade_outcome, but a stock is sold at the close of row cap-1 at the latest (cap = sessions
    it may be held; 0 = sold at the entry close for no gain or loss)."""
    h, n = paths.shape
    cap = np.clip(cap, 0, h)
    rows = np.arange(h)[:, None]
    live = rows < cap[None, :]
    up = (paths >= target) & live
    dn = ((paths <= -stop) if stop > 0 else np.zeros_like(up)) & live
    hit = up | dn
    last = np.maximum(cap - 1, 0)
    first = np.where(hit.any(axis=0), hit.argmax(axis=0), last)
    first = np.where(np.isfinite(paths[first, np.arange(n)]), first, last)
    ret = np.where(cap > 0, paths[first, np.arange(n)], 0.0)
    return ret, np.where(cap > 0, first + 1, 0)


@dataclass
class Cohort:
    t: int
    date: pd.Timestamp
    ids: np.ndarray  # eligible instrument columns (positions)
    trade: np.ndarray  # net trade return per eligible stock
    held: np.ndarray
    up: np.ndarray  # touched +target at a close within horizon
    down: np.ndarray  # touched -target
    end: np.ndarray  # return at horizon end


def cohorts(w: dict, p: Params, cost: float, start_t: int = 260,
            exit_pre: np.ndarray | None = None) -> list[Cohort]:  # fmt: skip
    """Start-day cohorts. With `exit_pre` (next_filing_pre), a trade is sold at the close before
    a results filing that falls inside its holding period."""
    close = w["close"].to_numpy(dtype=float)
    member = w["member"].to_numpy()
    out = []
    for t in range(start_t, len(close) - p.horizon, p.step):
        ok = member[t] & np.isfinite(close[t]) & (close[t] > 0)
        ids = np.flatnonzero(ok)
        if len(ids) < MIN_ELIGIBLE:
            continue
        paths = trade_paths(close[:, ids], t, p.horizon)
        good = np.isfinite(paths).any(axis=0)
        ids, paths = ids[good], paths[:, good]
        if exit_pre is not None:
            nxt = exit_pre[t, ids]
            cap = np.where((nxt >= t) & (nxt - t < p.horizon), nxt - t, p.horizon)
            gross, held = trade_outcome_capped(paths, p.target, p.stop, cap)
        else:
            gross, held = trade_outcome(paths, p.target, p.stop)
        end = pd.DataFrame(paths).ffill().to_numpy()[-1]
        out.append(Cohort(t, w["close"].index[t], ids, gross - cost, held,
                          np.nanmax(paths, axis=0) >= p.target,
                          np.nanmin(paths, axis=0) <= -p.target, end))  # fmt: skip
    return out


# ----------------------------------------------------------------------------- rules


def _rank(x: np.ndarray) -> np.ndarray:
    """Percentile rank 0..1 among finite values; NaN stays NaN."""
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum():
        out[ok] = pd.Series(x[ok]).rank(pct=True).to_numpy()
    return out


def _get(f, name, t, ids):
    m = f.get(name)
    return m.to_numpy(dtype=float)[t, ids] if m is not None else np.full(len(ids), np.nan)


RULES: dict[str, dict] = {
    "momentum": {"label": "Strongest 12-1 month momentum",
                 "why": "Winners of the past year (skipping the last month) tend to keep winning."},
    "breakout_volume": {"label": "52-week-high breakout on ≥2× volume",
                        "why": "A new yearly high on heavy volume: the start of a move."},
    "breakout_results": {"label": "52-week breakout after a positive results reaction",
                         "why": "A new yearly high on heavy volume within 10 sessions of results the market liked: earnings drift plus breakout."},
    "early_move": {"label": "Early move on volume",
                   "why": "Up 3–12% in the last week, beating the market, on 1.5×+ normal volume."},
    "trend_quality": {"label": "Near the high, calm",
                      "why": "Close to the 52-week high with low volatility: steady uptrends."},
    "pre_event": {"label": "Strong stock just before results/dividend",
                  "why": "Momentum stocks with an event in the next 5 sessions."},
    "post_event": {"label": "Up on volume right after results",
                   "why": "Earnings drift: rose on heavy volume in the 3 sessions after an event."},
    "rebound": {"label": "Beaten down, turning up",
                "why": "25%+ below the yearly high but up last week (like Indian IT in Oct 2026)."},
    "sector_wave": {"label": "Leader of the hottest sector",
                    "why": "Best stocks of the sectors that rose most last week."},
    "high_vol": {"label": "Most volatile stocks",
                 "why": "Big movers move both ways: shows why hit rate alone misleads."},
    "results_runup": {"label": "Strong stock 5–10 sessions before results",
                      "why": "Run-up into results: 12-1 momentum leaders with results due in 5–10 sessions. Pair with “Exit before results”."},
    "post_drop_rebound": {"label": "Rebound after a results drop",
                          "why": "Fell 10%+ on 2×+ volume on results in the last 10 sessions and has closed back above the reaction day."},
    "post_results_weak": {"label": "Avoid: fell on results", "avoid": True,
                          "why": "Down 5%+ on 2×+ volume after results, last 20 sessions. An avoid list: tested as a buy to show whether it loses."},
    "reversal_dip": {"label": "Big down day in an uptrend",
                     "why": "Down 5%+ (or 2σ of its usual moves) today in a stock that is still in an uptrend: short-term mean reversion. A short-horizon rule: judge it at 3, 5 and 10 sessions."},
    "oversold_uptrend": {"label": "Oversold in an uptrend",
                         "why": "2-day RSI under 10, or the close 2σ under its 10-day average, in a stock that is still in an uptrend. A short-horizon rule: judge it at 3, 5 and 10 sessions."},
    "listing_breakout": {"label": "New listing: breakout from the high since listing",
                         "why": "A stock listed 20-252 sessions ago closes above its high since listing (the first 3 sessions ignored) on 1.5×+ volume after a base of 15+ sessions that fell no more than 35%: the classic IPO-base breakout."},
    "listing_momentum": {"label": "New listing: strongest since listing",
                         "why": "Listed 60-252 sessions ago and within 10% of its high since listing: momentum for stocks too young for 12-1."},
    "fingerprint": {"label": "Fingerprint combo (learned on the fit period)",
                    "why": "Sum of the 4 features that best separated winners in the fit period."},
}  # fmt: skip


def rule_scores(
    name: str, f: dict, t: int, ids: np.ndarray, combo: list | None = None
) -> np.ndarray:
    """Higher = buy first; NaN = not eligible for this rule today."""
    g = lambda k: _get(f, k, t, ids)
    nan = np.full(len(ids), np.nan)
    if name == "momentum":
        return g("mom12_1")
    if name == "breakout_volume":
        vr = g("vol_ratio")
        return np.where((g("breakout") == 1) & (vr >= 2), vr, np.nan)
    if name == "breakout_results":
        if "results_react" not in f:
            return nan
        r, rv, since = g("results_react"), g("results_react_vol"), g("results_since")
        ok = ((g("breakout") == 1) & (g("vol_ratio") >= BR_VOLUME) & (r >= BR_REACT) & (rv >= BR_REACT_VOL)
              & (since <= BR_SINCE))  # since == 0 is the reaction day itself  # fmt: skip
        return _rank(np.where(ok, r, np.nan)) + _rank(np.where(ok, g("vol_ratio"), np.nan))
    if name == "early_move":
        r5, ex, v5 = g("ret5"), g("excess5"), g("vol_ratio5")
        return np.where((r5 >= 0.03) & (r5 <= 0.12) & (ex > 0) & (v5 >= 1.5), ex, np.nan)
    if name == "trend_quality":
        return _rank(g("near_high")) + _rank(-g("volat"))
    if name == "pre_event":
        if "event_soon" not in f:
            return nan
        return np.where(g("event_soon") == 1, g("mom12_1"), np.nan)
    if name == "post_event":
        if "event_recent" not in f:
            return nan
        v5, r5 = g("vol_ratio5"), g("ret5")
        return np.where((g("event_recent") == 1) & (r5 > 0) & (v5 >= 1.5), r5, np.nan)
    if name == "rebound":
        nh, r5 = g("near_high"), g("ret5")
        return np.where((nh <= 0.75) & (r5 > 0.02), r5, np.nan)
    if name == "sector_wave":
        if "sector5" not in f:
            return nan
        return _rank(g("sector5")) * 2 + _rank(g("excess5"))
    if name == "high_vol":
        return g("volat")
    if name == "results_runup":
        if "results_ahead" not in f:
            return nan
        return np.where(g("results_ahead") == 1, g("mom12_1"), np.nan)
    if name in ("post_drop_rebound", "post_results_weak"):
        if "results_react" not in f:
            return nan
        r, vr, since = g("results_react"), g("results_react_vol"), g("results_since")
        if name == "post_results_weak":
            return np.where((r <= -0.05) & (vr >= 2), -r, np.nan)
        ok = (r <= -0.10) & (vr >= 2) & (since >= 2) & (since <= 10) & (g("since_react") > 0)
        return np.where(ok, -r, np.nan)
    if name == "listing_breakout":
        if "breakout_l" not in f:
            return nan
        age = g("age")
        ok = ((age >= MIN_BASE_AGE) & (age < NEW_AGE) & (g("breakout_l") == 1) & (g("vol_ratio") >= LISTING_BREAKOUT_VOL)
              & (g("base_len") >= LISTING_BASE_LEN) & (g("base_depth") >= -LISTING_BASE_DEPTH))  # fmt: skip
        return _rank(np.where(ok, g("vol_ratio"), np.nan)) + _rank(np.where(ok, g("base_len"), np.nan))
    if name == "listing_momentum":
        if "near_high_l" not in f:
            return nan
        age = g("age")
        ok = (age >= LISTING_MOM_MIN_AGE) & (age < NEW_AGE) & (g("near_high_l") >= LISTING_NEAR_HIGH)
        return np.where(ok, g("mom_l"), np.nan)
    if name in SHORT_RULES:
        if "ret_z" not in f:
            return nan
        mom = g("mom12_1")
        med = np.nanmedian(mom) if np.isfinite(mom).any() else np.nan
        up = (
            (g("ma200_dist") > 0) | (g("near_high") >= REV_NEAR_HIGH) | (mom >= med)
        )  # NaN compares False
        if name == "reversal_dip":
            z = g("ret_z")
            ok = up & ((g("ret1") <= -REV_DROP) | (z <= REV_Z))
            return np.where(ok, -z, np.nan)  # the deepest dip first
        rsi, dev = g("rsi2"), g("dev10_z")
        ok = up & ((rsi < REV_RSI2) | (dev <= REV_DEV10))
        s = np.nan_to_num(_rank(np.where(ok, -dev, np.nan))) + np.nan_to_num(
            _rank(np.where(ok, -rsi, np.nan))
        )
        return np.where(ok, s, np.nan)
    if name == "fingerprint":
        if not combo:
            return nan
        s = np.zeros(len(ids))
        n = np.zeros(len(ids))
        for feat, sign in combo:
            r = _rank(g(feat) * sign)
            s += np.nan_to_num(r)
            n += np.isfinite(r)
        return np.where(n >= max(1, len(combo) - 1), s / np.maximum(n, 1), np.nan)
    return nan


def picks(scores: np.ndarray, top: int) -> np.ndarray:
    ok = np.flatnonzero(np.isfinite(scores))
    if not len(ok):
        return ok
    return ok[np.argsort(-scores[ok], kind="stable")[:top]]


# ----------------------------------------------------------------------------- statistics


def _period_stats(trades: list[np.ndarray], baskets: list[float], ups: list, downs: list,
                  helds: list, n_cohorts: int) -> dict:  # fmt: skip
    tr = np.concatenate(trades) if trades else np.array([])
    if not len(tr):
        return {"trades": 0, "baskets": 0, "cohorts": n_cohorts}
    up, dn, hd = np.concatenate(ups), np.concatenate(downs), np.concatenate(helds)
    b = np.array(baskets)
    return {
        "trades": len(tr), "baskets": len(b), "cohorts": n_cohorts,
        "avg_trade": float(tr.mean()), "median_trade": float(np.median(tr)),
        "win_rate": float((tr > 0).mean()), "hit_up": float(up.mean()), "hit_down": float(dn.mean()),
        "avg_held": float(hd.mean()), "basket_pos": float((b > 0).mean()),
        "worst_basket": float(b.min()), "best_basket": float(b.max()),
        # lower 95% bound of the per-trade average: how rules are compared on the fit period,
        # so a rule with few lucky trades doesn't beat a rule with many good ones
        "avg_trade_lcb": float(tr.mean() - 1.96 * tr.std(ddof=1) / np.sqrt(len(tr)))
        if len(tr) > 1 else None,
    }  # fmt: skip


def _luck(cs: list[Cohort], counts: list[int], rng, reps: int = REPS) -> dict:
    """Random baskets of the same size on the same start days: per-trade average and +target
    hit rate, 95% bands."""
    sums = np.zeros(reps)
    hits = np.zeros(reps)
    n = 0
    for c, k in zip(cs, counts, strict=True):
        if k <= 0:
            continue
        sel = rng.integers(0, len(c.ids), size=(reps, k))
        sums += c.trade[sel].sum(axis=1)
        hits += c.up[sel].sum(axis=1)
        n += k
    if n == 0:
        return {}
    avg, hit = sums / n, hits / n
    return {"avg_trade": [float(x) for x in np.percentile(avg, [2.5, 50, 97.5])],
            "hit_up": [float(x) for x in np.percentile(hit, [2.5, 50, 97.5])]}  # fmt: skip


def _verdict(stats: dict, band: dict) -> str:
    if stats.get("trades", 0) < MIN_TRADES or not band:
        return "too_few"
    lo, _, hi = band["avg_trade"]
    v = stats["avg_trade"]
    return "above" if v > hi else "below" if v < lo else "inside"


def fingerprint(cs: list[Cohort], f: dict, names: list[str]) -> list[dict]:
    """Per feature: +target hit rate, -target hit rate and average trade of its top and bottom
    fifth on each start day, pooled over the given cohorts."""
    rows = []
    for name in names:
        if name not in f:
            continue
        acc = {"top": [[], [], []], "bot": [[], [], []]}
        flag = FEATURES[name]["fmt"] == "flag"
        for c in cs:
            x = _get(f, name, c.t, c.ids)
            ok = np.isfinite(x)
            if ok.sum() < 20:
                continue
            if flag:
                top, bot = ok & (x == 1), ok & (x == 0)
            else:
                r = _rank(x)
                top, bot = ok & (r > 0.8), ok & (r <= 0.2)
            for key, m in (("top", top), ("bot", bot)):
                acc[key][0].append(c.up[m])
                acc[key][1].append(c.down[m])
                acc[key][2].append(c.trade[m])
        if not acc["top"][0]:
            continue
        out = {"feature": name, "label": FEATURES[name]["label"], "flag": flag}
        for key in ("top", "bot"):
            u, d, tr = (np.concatenate(a) if a else np.array([]) for a in acc[key])
            out[key] = {"n": len(tr), "hit_up": float(u.mean()) if len(u) else None,
                        "hit_down": float(d.mean()) if len(d) else None,
                        "avg_trade": float(tr.mean()) if len(tr) else None}  # fmt: skip
        rows.append(out)
    return rows


def base_rates(cs: list[Cohort]) -> dict:
    up = np.concatenate([c.up for c in cs])
    dn = np.concatenate([c.down for c in cs])
    tr = np.concatenate([c.trade for c in cs])
    end = np.concatenate([c.end for c in cs])
    per = [{"date": c.date.date().isoformat(), "eligible": len(c.ids),
            "hit_up": float(c.up.mean()), "hit_down": float(c.down.mean()),
            "avg_end": float(np.nanmean(c.end))} for c in cs]  # fmt: skip
    return {"stock_starts": len(up), "hit_up": float(up.mean()), "hit_down": float(dn.mean()),
            "avg_trade": float(tr.mean()), "end_10up": float((end >= 0.10).mean()),
            "per_start": per}  # fmt: skip


# ----------------------------------------------------------------------------- the study


def study(px: pd.DataFrame, market: str, p: Params | None = None, events: pd.DataFrame | None = None,
          sectors: dict | None = None, seed: int = 0) -> dict:  # fmt: skip
    p = p or Params()
    cost = p.resolved_cost(market)
    w = wide_frames(px)
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    f = features(w, events, symbols, sectors)
    exit_pre = None
    if p.exit_before_event:
        sym_cols: dict[str, list] = {}
        for iid, sym in symbols.items():
            sym_cols.setdefault(sym, []).append(iid)
        exit_pre = next_filing_pre(w["close"].index, w["close"].columns, results_dates(events),
                                   sym_cols)  # fmt: skip
    cs = cohorts(w, p, cost, exit_pre=exit_pre)
    if len(cs) < 10:
        return {"ok": False, "reason": f"only {len(cs)} start days with a complete "
                f"{p.horizon}-session outcome and ≥{MIN_ELIGIBLE} liquid stocks; needs 10+"}  # fmt: skip
    split = int(len(cs) * p.fit_share)
    # keep a gap of one holding period between the halves so no trade straddles the split
    gap = int(np.ceil(p.horizon / p.step))
    fit, chk = cs[:split], cs[split + gap :]
    if len(chk) < 5:
        fit, chk = cs[: max(1, len(cs) - 5 - gap)], cs[-5:]
    names = [k for k in FEATURES if k in f]
    fp_fit, fp_chk = fingerprint(fit, f, names), fingerprint(chk, f, names)

    # learned combo: features whose top-vs-bottom trade difference was largest on fit
    diffs = []
    for r in fp_fit:
        a, b = r["top"]["avg_trade"], r["bot"]["avg_trade"]
        if a is not None and b is not None and r["top"]["n"] >= 50 and r["bot"]["n"] >= 50:
            diffs.append((abs(a - b), r["feature"], 1.0 if a >= b else -1.0))
    combo = [(feat, sign) for _, feat, sign in sorted(diffs, reverse=True)[:4]]

    rng = np.random.default_rng(seed)
    rules_out = []
    close = w["close"]
    cols = close.columns
    for name, meta in RULES.items():
        per = {"fit": ([], [], [], [], []), "check": ([], [], [], [], [])}
        counts = {"fit": [], "check": []}
        for label, group in (("fit", fit), ("check", chk)):
            tr, bk, up, dn, hd = per[label]
            for c in group:
                sc = rule_scores(name, f, c.t, c.ids, combo)
                sel = picks(sc, p.top)
                counts[label].append(len(sel))
                if len(sel):
                    tr.append(c.trade[sel])
                    up.append(c.up[sel])
                    dn.append(c.down[sel])
                    hd.append(c.held[sel])
                    bk.append(float(c.trade[sel].mean()))
        res = {"rule": name, "label": meta["label"], "why": meta["why"],
               "avoid": bool(meta.get("avoid"))}  # fmt: skip
        for label, group in (("fit", fit), ("check", chk)):
            tr, bk, up, dn, hd = per[label]
            st = _period_stats(tr, bk, up, dn, hd, len(group))
            band = _luck(group, counts[label], rng)
            res[label] = st | {"band": band, "verdict": _verdict(st, band)}
        if name == "fingerprint":
            res["combo"] = [{"feature": k, "label": FEATURES[k]["label"],
                             "direction": "higher" if s > 0 else "lower"} for k, s in combo]  # fmt: skip
        if res["fit"]["trades"] == 0 and res["check"]["trades"] == 0:
            res["unavailable"] = True
        rules_out.append(res)

    ranked = [r for r in rules_out
              if r["fit"].get("trades", 0) >= MIN_TRADES and not r["avoid"]]  # fmt: skip
    best = max(ranked, key=lambda r: r["fit"]["avg_trade_lcb"]) if ranked else None

    # equity curves on non-overlapping baskets (every horizon sessions)
    stride = max(1, int(np.ceil(p.horizon / p.step)))
    curve_c = cs[::stride]
    curves = {"dates": [c.date.date().isoformat() for c in curve_c],
              "universe": [float(np.mean(c.trade)) for c in curve_c]}  # fmt: skip
    if best:
        curves["best"] = []
        for c in curve_c:
            sel = picks(rule_scores(best["rule"], f, c.t, c.ids, combo), p.top)
            curves["best"].append(float(c.trade[sel].mean()) if len(sel) else 0.0)
    curves["split"] = chk[0].date.date().isoformat() if chk else None

    # the last complete window's biggest movers, with what they looked like at the start
    last_c = cs[-1]
    order = np.argsort(-np.nan_to_num(last_c.end, nan=-9))[:15]
    movers = []
    rule_picks = {name: set(picks(rule_scores(name, f, last_c.t, last_c.ids, combo), p.top))
                  for name in RULES}  # fmt: skip
    for k in order:
        iid = cols[last_c.ids[k]]
        row = {"symbol": symbols.get(iid), "end": float(last_c.end[k]),
               "up": bool(last_c.up[k]), "features": {},
               "picked_by": [n for n, s in rule_picks.items() if k in s]}  # fmt: skip
        for name in names:
            r = _rank(_get(f, name, last_c.t, last_c.ids))
            v = _get(f, name, last_c.t, last_c.ids)[k]
            row["features"][name] = {"value": None if not np.isfinite(v) else float(v),
                                     "pct": None if not np.isfinite(r[k]) else float(r[k])}  # fmt: skip
        movers.append(row)

    # today's picks (no outcome yet): research only
    t_now = len(close) - 1
    mem_now = w["member"].to_numpy()[t_now] & np.isfinite(close.to_numpy()[t_now])
    ids_now = np.flatnonzero(mem_now)
    latest = {}
    if len(ids_now) >= MIN_ELIGIBLE:
        for name in RULES:
            sel = picks(rule_scores(name, f, t_now, ids_now, combo), p.top)
            latest[name] = [symbols.get(cols[ids_now[k]]) for k in sel]

    return {
        "ok": True,
        "market": market,
        "params": asdict(p) | {"cost": cost},
        "window": [cs[0].date.date().isoformat(), cs[-1].date.date().isoformat()],
        "fit_window": [fit[0].date.date().isoformat(), fit[-1].date.date().isoformat()],
        "check_window": [chk[0].date.date().isoformat(), chk[-1].date.date().isoformat()],
        "start_days": len(cs),
        "base": base_rates(cs),
        "base_fit": {k: v for k, v in base_rates(fit).items() if k != "per_start"},
        "base_check": {k: v for k, v in base_rates(chk).items() if k != "per_start"},
        "fingerprint": {"fit": fp_fit, "check": fp_chk},
        "rules": rules_out,
        "best": best["rule"] if best else None,
        "curves": curves,
        "movers": {
            "start": last_c.date.date().isoformat(),
            "end": close.index[last_c.t + p.horizon].date().isoformat(),
            "rows": movers,
        },
        "latest": {"date": close.index[t_now].date().isoformat(), "picks": latest},
        "features": {k: FEATURES[k] for k in names},
        "computed": dt.datetime.now().isoformat(timespec="seconds"),
    }


# ----------------------------------------------------------------------------- loading


def sectors_map(conn, market: str) -> dict[str, str]:
    """Latest stored sector per symbol (India: NSE sector; US: SIC-based industry). Fundamentals cover only part of the universe (the quote
    page was fetched for some stocks), so a stock without one falls back to the industry stored on its instrument (the NSE index lists), the
    same chain the Marks peer groups use; with fundamentals alone the "Leader of the hottest sector" rule found under half the universe
    classified and reported "needs sectors" although sectors were stored."""
    from . import data

    df = data.query(
        """SELECT DISTINCT ON (i.symbol) i.symbol, coalesce(f.sector, f.industry, i.industry) AS sector
           FROM instruments i
           LEFT JOIN (SELECT DISTINCT ON (symbol) symbol, sector, industry FROM fundamentals WHERE market = %(m)s
                      ORDER BY symbol, as_of DESC) f ON f.symbol = i.symbol
           WHERE i.market = %(m)s AND coalesce(f.sector, f.industry, i.industry) IS NOT NULL
           ORDER BY i.symbol, i.active DESC""",
        {"m": market}, conn,
    )  # fmt: skip
    return dict(zip(df["symbol"], df["sector"], strict=True))


def inputs(conn, market: str, start: dt.date, end: dt.date) -> tuple:
    """(events, sectors) for the study; either may be empty."""
    from . import events as ev

    try:
        e = ev.load_events(conn, market, start, end + dt.timedelta(days=10))
    except Exception:  # noqa: BLE001 - event tables may be empty on a fresh install
        conn.rollback()
        e = None
    return e, sectors_map(conn, market)


def run(conn, market: str, years: int = 5, p: Params | None = None) -> dict:
    """Loads the liquid universe's prices (plus a year for 52-week features) and runs the study."""
    from . import data

    end = conn.execute(
        "SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.market = %s", (market,)).fetchone()[0]  # fmt: skip
    if end is None:
        return {"ok": False, "reason": f"no {market} prices yet"}
    start = end - dt.timedelta(days=365 * years)
    px = data.prices(market, start, end, universe=f"{market}_LIQ", history_days=400, conn=conn)
    if px.empty:
        return {"ok": False, "reason": f"no {market}_LIQ universe snapshots in this period"}
    events, sectors = inputs(conn, market, start - dt.timedelta(days=400), end)
    return study(px, market, p, events, sectors)


def horizon_scan(conn, market: str, horizons=(3, 5, 10), years: int = 5, p: Params | None = None,
                 rules=SHORT_RULES) -> dict:  # fmt: skip
    """The short-horizon rules judged at several holding periods (the study with a different `horizon` each time).
    The take-profit and stop of `p` apply to every horizon, so pass small ones (e.g. 4% / 4%)."""
    p = p or Params(target=0.04, stop=0.04, top=5, step=3)
    out = {}
    for h in horizons:
        r = run(conn, market, years=years, p=Params(**{**asdict(p), "horizon": h}))
        if not r.get("ok"):
            out[h] = {"ok": False, "reason": r.get("reason")}
            continue
        out[h] = {"ok": True, "base": r["base"], "check_window": r["check_window"],
                  "rules": {x["rule"]: {"label": x["label"], "fit": x["fit"], "check": x["check"]}
                            for x in r["rules"] if x["rule"] in rules}}  # fmt: skip
    return {"market": market, "params": asdict(p), "horizons": out}


def horizon_text(r: dict) -> str:
    pct = lambda v: "—" if v is None else f"{v:+.2%}"
    p = r["params"]
    L = [f"Short-horizon rules · {r['market']} · take profit +{p['target']:.0%}, stop -{p['stop']:.0%}, {p['top']} stocks per start day",
         f"{'Rule':32} {'sessions':>8} {'fit avg':>8} {'chk avg':>8} {'chk +hit':>8} {'trades':>6}  luck band (check)        verdict"]  # fmt: skip
    for h, x in r["horizons"].items():
        if not x.get("ok"):
            L.append(f"{'':32} {h:>8}  {x.get('reason')}")
            continue
        for v in x["rules"].values():
            if v["fit"].get("trades", 0) == 0 and v["check"].get("trades", 0) == 0:
                L.append(f"{v['label'][:32]:32} {h:>8}  (no trades)")
                continue
            ch = v["check"]
            band = ch.get("band", {}).get("avg_trade")
            bs = f"{band[0]:+.2%}..{band[2]:+.2%}" if band else "—"
            L.append(f"{v['label'][:32]:32} {h:>8} {pct(v['fit'].get('avg_trade')):>8} {pct(ch.get('avg_trade')):>8} "
                     f"{(ch.get('hit_up') or 0):>8.1%} {ch.get('trades', 0):>6}  {bs:24} {ch['verdict']}")  # fmt: skip
        L.append(f"{'(random stock)':32} {h:>8} {'':>8} {pct(x['base'].get('avg_trade')):>8}")
    return "\n".join(L)


def needed_per_month(annual: float) -> float:
    return (1 + annual) ** (1 / 12) - 1


def text_report(r: dict, annual_target: float = 1.4) -> str:
    """Plain-text summary for the CLI (and for pasting into a chat)."""
    if not r.get("ok"):
        return f"Movers study: {r.get('reason')}"
    p = r["params"]
    b = r["base"]
    pct = lambda v: "—" if v is None else f"{v:+.2%}"
    L = [
        (
            f"Movers study · {r['market']} · {r['window'][0]} to {r['window'][1]} "
            f"({r['start_days']} start days, every {p['step']} sessions)"
        ),
        (
            f"Trade: take profit +{p['target']:.0%}, stop -{p['stop']:.0%}, max {p['horizon']} "
            f"sessions, {p['top']} stocks per start day, costs {p['cost']:.2%} round trip"
        ),
        "",
        (
            f"Base rate: {b['hit_up']:.1%} of liquid stocks touched +{p['target']:.0%} within "
            f"{p['horizon']} sessions; {b['hit_down']:.1%} touched -{p['target']:.0%}; "
            f"random trade averages {pct(b['avg_trade'])}"
        ),
        f"Needed for the target: ≈{needed_per_month(annual_target):.1%} per month-long trade",
        "",
        (
            f"Fit {r['fit_window'][0]}..{r['fit_window'][1]} · check {r['check_window'][0]}.."
            f"{r['check_window'][1]} (only the check period counts)"
        ),
        (
            f"{'Rule':44} {'fit avg':>8} {'chk avg':>8} {'chk +hit':>8} {'chk -hit':>8} "
            f"{'trades':>6}  luck band (check)        verdict"
        ),
    ]
    for x in r["rules"]:
        if x.get("unavailable"):
            L.append(f"{x['label'][:44]:44} (no data for this rule)")
            continue
        fi, ch = x["fit"], x["check"]
        band = ch.get("band", {}).get("avg_trade")
        bs = f"{band[0]:+.2%}..{band[2]:+.2%}" if band else "—"
        star = " ← best on fit" if x["rule"] == r["best"] else ""
        L.append(
            f"{x['label'][:44]:44} {pct(fi.get('avg_trade')):>8} {pct(ch.get('avg_trade')):>8} "
            f"{(ch.get('hit_up') or 0):>8.1%} {(ch.get('hit_down') or 0):>8.1%} "
            f"{ch.get('trades', 0):>6}  {bs:24} {ch['verdict']}{star}"
        )
    best = next((x for x in r["rules"] if x["rule"] == r["best"]), None)
    L.append("")
    if best:
        ch = best["check"]
        verdict = {
            "above": "above the luck band",
            "inside": "inside the luck band (no edge)",
            "below": "below the luck band",
            "too_few": f"too few trades for a verdict (needs {MIN_TRADES})",
        }[ch["verdict"]]
        L.append(f"Honest number: '{best['label']}' (chosen on fit) averaged "
                 f"{pct(ch.get('avg_trade'))} per trade on the check period — {verdict}.")  # fmt: skip
    L.append("")
    L.append("Fingerprint (top fifth vs bottom fifth: +hit / -hit / avg trade; fit | check)")
    chk = {x["feature"]: x for x in r["fingerprint"]["check"]}
    for x in r["fingerprint"]["fit"]:
        y = chk.get(x["feature"])

        def cell(z):
            if not z or z["top"]["hit_up"] is None:
                return "—"
            t = z["top"]
            return f"{t['hit_up']:.0%}/{t['hit_down']:.0%}/{t['avg_trade']:+.1%}"

        L.append(f"  {x['label'][:42]:42} {cell(x):>18} | {cell(y):>18}")
    return "\n".join(L)
