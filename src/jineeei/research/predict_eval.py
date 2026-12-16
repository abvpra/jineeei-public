"""Is the Prediction working? A walk-forward test of marks against later price moves.

For every session in the test window (default: the last 12 months):

1. Marks, as they would have been computed that day. Same engine and weights as the
   Prediction page, using only data known on the day: results from their filing date,
   shareholding from its filing date, prices up to that close. Differences from the live page:
   * news is left out, because stored news history only starts when collection started;
   * P/E comes from price / the last four quarters' EPS (the quote-page P/E has no history).
2. A predicted movement. Marks are turned into an expected return vs the average liquid stock
   over 1, 5 and 20 sessions, using a slope fitted only on earlier sessions whose outcomes were
   already known that day ("walk-forward"). It predicts which stocks beat the others, not
   whether the whole market goes up.
3. The actual movement and accuracy: hit rate (right direction vs the market), rank
   correlation of marks with actual moves, top-10 and top-vs-bottom-decile returns, error.

The summary compares every number with a luck band: the same test with each stock's marks
swapped with another stock's (a fixed random swap, so the marks keep their day-to-day
persistence). Results inside the band can't be told apart from chance.
"""

from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from . import data, events, marks, news_sentiment

log = logging.getLogger(__name__)

DEFAULT_HORIZONS = (1, 5, 20)
CALIB_SESSIONS = 60  # earlier sessions used to fit marks -> movement
MIN_CALIB = 20  # sessions with known outcomes needed before predicting
MIN_STOCKS = 30  # stocks with an outcome needed to measure a day
NO_HISTORY = ("news",)  # components without stored history: left out of the test
YEARS = 5  # price history behind each day's marks (the comeback record needs 2+)


def eval_weights(market: str, overrides: dict[str, float] | None = None) -> dict[str, float]:
    w = {**marks.weights(market), **(overrides or {})}
    return {k: v for k, v in w.items() if k not in NO_HISTORY and v > 0}


# ------------------------------------------------------------------ point-in-time inputs
class History:
    """Everything needed to score any session in [start, end], loaded once. `inputs(day)`
    returns what `marks.load` would have returned on that day."""

    def __init__(
        self, conn, market: str, start: dt.date, end: dt.date, px: pd.DataFrame | None = None
    ):
        """`px`: the frame `data.prices(market, start, end, universe=..., history_days=5 years)`
        returns, when the caller has loaded it already (the feature builder shares it)."""
        self.market = market
        univ = f"{market}_LIQ"
        snap = data.query(
            """SELECT s.as_of, i.symbol, s.instrument_id, s.rank, i.name, i.industry AS inst_industry
               FROM universe_snapshots s JOIN instruments i ON i.id = s.instrument_id
               WHERE s.universe = %(u)s AND s.as_of BETWEEN %(s)s AND %(e)s""",
            {"u": univ, "s": start - dt.timedelta(days=10), "e": end}, conn)  # fmt: skip
        snap["as_of"] = pd.to_datetime(snap["as_of"])
        self.snap_dates = np.array(sorted(snap["as_of"].unique()), dtype="datetime64[ns]")
        self.snaps = {pd.Timestamp(d): g.drop(columns="as_of") for d, g in snap.groupby("as_of")}
        if px is None:
            px = data.prices(market, start, end, universe=univ,
                             history_days=int(365.25 * YEARS) + 10, conn=conn)  # fmt: skip
        if px.empty:
            self.wide = pd.DataFrame()
            self.deliv = None
        else:
            self.wide = px.pivot_table(index="trade_date", columns="instrument_id",
                                       values="adj_close").sort_index()  # fmt: skip
            self.deliv = (px.pivot_table(index="trade_date", columns="instrument_id", values="deliv_pct")
                          .reindex(self.wide.index) if "deliv_pct" in px else None)  # fmt: skip
        self.wide.index = pd.to_datetime(self.wide.index)
        if self.deliv is not None:
            self.deliv.index = self.wide.index
        q = {"m": market, "e": end}
        self.fund = data.query(
            """SELECT symbol, as_of, pe, sector_pe, eps_ttm, shares_out, sector, industry,
                      basic_industry FROM fundamentals WHERE market = %(m)s AND as_of <= %(e)s""",
            q, conn)  # fmt: skip
        self.res = data.query(
            """SELECT symbol, period_end, consolidated, revenue, net_profit, eps, available_on
               FROM quarterly_results WHERE market = %(m)s AND available_on <= %(e)s""", q, conn)  # fmt: skip
        self.shp = data.query(
            """SELECT symbol, period_end, promoter_pct, fii_pct, dii_pct, mf_pct, filed_on,
                      coalesce(filed_on, period_end + 21) AS known_on
               FROM shareholding WHERE market = %(m)s AND coalesce(filed_on, period_end + 21) <= %(e)s""",
            q, conn)  # fmt: skip
        # stored news (for the good/bad news parts) and event dates (day before results / dividend)
        nw = data.query(
            """SELECT symbol, published_at, headline, summary FROM news_items
               WHERE market = %(m)s AND published_at >= %(s)s::date - %(n)s
                 AND published_at < %(e)s::date + 1 ORDER BY published_at""",
            {"m": market, "s": start, "e": end, "n": marks.NEWS_DAYS + 2}, conn)  # fmt: skip
        self.news = news_sentiment.annotate(nw)
        self._news_t = (pd.to_datetime(nw["published_at"], utc=True).dt.tz_localize(None).to_numpy()
                        if len(nw) else np.array([], dtype="datetime64[ns]"))  # fmt: skip
        self.manual_pe = data.query(
            """SELECT symbol, pe, entered_on FROM manual_pe WHERE market = %(m)s AND entered_on <= %(e)s
               ORDER BY entered_on""", {"m": market, "e": end}, conn)  # fmt: skip
        self.manual_pe["entered_on"] = pd.to_datetime(self.manual_pe["entered_on"])
        self.events = events.load_events(conn, market, start - dt.timedelta(days=int(365.25 * YEARS)),
                                         end + dt.timedelta(days=7))  # fmt: skip
        # when each row became known, as timestamps for fast filtering by day
        self._known = {"fund": pd.to_datetime(self.fund["as_of"]),
                       "res": pd.to_datetime(self.res["available_on"]),
                       "shp": pd.to_datetime(self.shp.pop("known_on"))}  # fmt: skip

    def sessions(self, start: dt.date, end: dt.date) -> list[dt.date]:
        idx = self.wide.index
        return [d.date() for d in idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]]

    def inputs(self, day: dt.date) -> dict:
        ts = pd.Timestamp(day)
        k = np.searchsorted(self.snap_dates, np.datetime64(ts), side="right") - 1
        snap = self.snaps[pd.Timestamp(self.snap_dates[k])].drop_duplicates("symbol") if k >= 0 else pd.DataFrame(
            columns=["symbol", "instrument_id", "rank", "name", "inst_industry"])  # fmt: skip
        lo = ts - pd.DateOffset(years=YEARS)
        ids = [i for i in snap["instrument_id"] if i in self.wide.columns]
        rows = (self.wide.index >= lo) & (self.wide.index <= ts)
        names = dict(zip(snap["instrument_id"], snap["symbol"], strict=True))
        wide = self.wide.loc[rows, ids].dropna(axis=1, how="all").rename(columns=names)
        deliv = None
        if self.deliv is not None:
            deliv = self.deliv.loc[rows, ids].rename(columns=names).reindex(columns=wide.columns)
        syms = set(wide.columns)
        kn = self._known
        fund = self.fund.loc[(kn["fund"] <= ts) & self.fund["symbol"].isin(syms)]
        fund = fund.sort_values("as_of").drop_duplicates("symbol", keep="last")
        res = self.res.loc[(kn["res"] <= ts) & self.res["symbol"].isin(syms)]
        shp = self.shp.loc[(kn["shp"] <= ts) & self.shp["symbol"].isin(syms)]
        nt = self._news_t
        a = np.searchsorted(nt, (ts - pd.Timedelta(days=marks.NEWS_DAYS)).to_datetime64())
        b = np.searchsorted(nt, (ts + pd.Timedelta(days=1)).to_datetime64())
        news = self.news.iloc[a:b]
        ev = self.events.loc[self.events["event_date"] <= ts + pd.Timedelta(days=5)]
        mp = self.manual_pe.loc[self.manual_pe["entered_on"] <= ts]
        mp = mp.drop_duplicates("symbol", keep="last").dropna(subset=["pe"])
        return {"market": self.market, "as_of": day, "snap": snap, "px": pd.DataFrame(),
                "wide": wide, "deliv": deliv, "fund": fund, "res": res,
                "shp": shp, "news": news, "events": ev, "manual_pe": mp,
                "bench": pd.Series(dtype=float)}  # fmt: skip


def score_day(hist: History, day: dt.date, w: dict[str, float]) -> pd.DataFrame:
    """Marks for one past session: symbol, instrument_id, total, rank, coverage, eligible,
    close and the component scores."""
    inp = hist.inputs(day)
    if inp["wide"].empty:
        return pd.DataFrame()
    out = marks.score(inp, w)
    if out.empty:
        return out
    out["close"] = inp["wide"].ffill().iloc[-1].reindex(out["symbol"]).to_numpy()
    return out[
        ["symbol", "instrument_id", "total", "rank", "coverage", "eligible", "close", "scores"]
    ]


# ------------------------------------------------------------------ outcomes and accuracy
def spearman(a: pd.Series, b: pd.Series) -> float | None:
    ok = a.notna() & b.notna()
    if ok.sum() < 3:
        return None
    ra, rb = a[ok].rank(), b[ok].rank()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _slope(x: pd.Series, y: pd.Series) -> float | None:
    """Least-squares slope of excess return on centred marks / 50."""
    ok = x.notna() & y.notna()
    if ok.sum() < MIN_STOCKS:
        return None
    xv = x[ok] - x[ok].mean()
    den = float((xv**2).sum())
    return float((xv * (y[ok] - y[ok].mean())).sum() / den) if den > 0 else None


def outcomes(
    marks_df: pd.DataFrame, wide: pd.DataFrame, horizons, calib: int = CALIB_SESSIONS
) -> pd.DataFrame:
    """Predicted vs actual movement per (as_of, symbol, horizon).

    marks_df: as_of, symbol, instrument_id, total, eligible (one row per stock per session).
    wide: adjusted closes, date x instrument_id, covering at least every scored session and
    the sessions after it. Only eligible stocks (enough data behind their marks) are tested."""
    m = marks_df.loc[marks_df["eligible"]].copy()
    m["as_of"] = pd.to_datetime(m["as_of"])
    dates = wide.index
    pos = {d: i for i, d in enumerate(dates)}
    days = sorted(d for d in m["as_of"].unique() if d in pos)
    by_day = {d: g for d, g in m.groupby("as_of")}
    out = []
    for h in horizons:
        realised: dict[pd.Timestamp, pd.DataFrame] = {}
        for d in days:
            g = by_day[d]
            i = pos[d]
            p0 = wide.iloc[i].reindex(g["instrument_id"]).to_numpy(dtype=float)
            if i + h < len(dates):
                p1 = wide.iloc[i + h].reindex(g["instrument_id"]).to_numpy(dtype=float)
                ret = np.clip(p1 / p0 - 1, -0.9, 2.0)
                target = dates[i + h]
            else:
                ret, target = np.full(len(g), np.nan), pd.NaT
            r = pd.DataFrame({"symbol": g["symbol"].to_numpy(), "total": g["total"].to_numpy(dtype=float),
                              "actual_return": ret}, index=g["instrument_id"].to_numpy())  # fmt: skip
            r["actual_excess"] = r["actual_return"] - r["actual_return"].mean()
            r["target_date"] = None if pd.isna(target) else target.date()
            realised[d] = r
        known_slopes: dict[pd.Timestamp, float | None] = {}
        for d in days:
            r = realised[d]
            i = pos[d]
            # outcomes known by the close of d: sessions whose horizon ended on or before d
            train = [e for e in days if pos[e] + h <= i and pos[e] >= i - h - calib]
            slopes = []
            for e in train:
                if e not in known_slopes:
                    re_ = realised[e]
                    known_slopes[e] = _slope(re_["total"] / 50, re_["actual_excess"])
                if known_slopes[e] is not None:
                    slopes.append(known_slopes[e])
            slope = float(np.mean(slopes)) if len(slopes) >= MIN_CALIB else None
            x = (r["total"] - r["total"].mean()) / 50
            pred = slope * x if slope is not None else pd.Series(np.nan, index=r.index)
            hit = np.where(r["actual_excess"].notna() & pred.notna() & (pred != 0),
                           np.sign(pred) == np.sign(r["actual_excess"]), None)  # fmt: skip
            out.append(pd.DataFrame({
                "as_of": d.date(), "symbol": r["symbol"], "horizon": h, "total": r["total"],
                "predicted_excess": pred, "target_date": r["target_date"],
                "actual_return": r["actual_return"], "actual_excess": r["actual_excess"],
                "hit": hit, "slope": slope}))  # fmt: skip
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def daily_accuracy(oc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (d, h), g in oc.loc[oc["actual_excess"].notna()].groupby(["as_of", "horizon"]):
        if len(g) < MIN_STOCKS:
            continue
        g = g.sort_values("total", ascending=False)
        dec = max(len(g) // 10, 1)
        hits = g["hit"].dropna()
        pe = g["predicted_excess"]
        rows.append({
            "as_of": d, "horizon": int(h), "n": len(g),
            "hit_rate": float(hits.astype(bool).mean()) if len(hits) else None,
            "rank_ic": spearman(g["total"], g["actual_excess"]),
            "slope": g["slope"].iloc[0] if pd.notna(g["slope"].iloc[0]) else None,
            "top10_excess": float(g["actual_excess"].head(10).mean()),
            "top_decile_excess": float(g["actual_excess"].head(dec).mean()),
            "bottom_decile_excess": float(g["actual_excess"].tail(dec).mean()),
            "mae": float((pe - g["actual_excess"]).abs().mean()) if pe.notna().any() else None,
        })  # fmt: skip
        rows[-1]["spread"] = rows[-1]["top_decile_excess"] - rows[-1]["bottom_decile_excess"]
    return pd.DataFrame(rows)


def summarise(
    oc: pd.DataFrame, acc: pd.DataFrame, start: dt.date, reps: int = 200, seed: int = 0
) -> dict:
    """Headline numbers per horizon over [start, ...] with a luck band from swapped marks."""
    rng = np.random.default_rng(seed)
    out = {}
    oc = oc.loc[(oc["as_of"] >= start) & oc["actual_excess"].notna()]
    acc = acc.loc[acc["as_of"] >= start] if len(acc) else acc
    for h, g in oc.groupby("horizon"):
        a = acc.loc[acc["horizon"] == h] if len(acc) else acc
        days = sorted(g["as_of"].unique())
        if len(a) == 0:
            out[str(h)] = {"days": 0, "verdict": "not enough data yet"}
            continue
        hits = g["hit"].dropna().astype(bool)
        naive = (np.sign(g["total"] - g.groupby("as_of")["total"].transform("mean"))
                 == np.sign(g["actual_excess"]))  # fmt: skip
        # luck band: each symbol takes another symbol's marks (fixed swap for all days)
        syms = np.array(sorted(g["symbol"].unique()))
        piv_t = g.pivot_table(index="as_of", columns="symbol", values="total")
        piv_x = g.pivot_table(index="as_of", columns="symbol", values="actual_excess").reindex_like(
            piv_t
        )
        rx = piv_x.rank(axis=1)
        null_ic, null_top, null_hit = [], [], []
        for _ in range(reps):
            perm = rng.permutation(len(syms))
            t = pd.DataFrame(piv_t[syms[perm]].to_numpy(), index=piv_t.index, columns=piv_t.columns)
            t = t.where(piv_x.notna())
            ics = [_corr(t.loc[d], rx.loc[d]) for d in t.index]
            null_ic.append(np.nanmean([v for v in ics if v is not None]) if ics else np.nan)
            top = [piv_x.loc[d][t.loc[d].nlargest(10).index].mean() for d in t.index]
            null_top.append(np.nanmean(top))
            c = t.sub(t.mean(axis=1), axis=0)
            ok = c.notna() & piv_x.notna() & (c != 0)
            null_hit.append(
                float((np.sign(c[ok]) == np.sign(piv_x[ok])).sum().sum() / max(ok.sum().sum(), 1))
            )
        band = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
        ic = float(a["rank_ic"].mean())
        indep = a.iloc[:: int(h)]["rank_ic"].dropna()  # non-overlapping periods
        ic_band = band(null_ic)
        r = {
            "days": len(days), "from": str(days[0]), "to": str(days[-1]),
            "independent_periods": len(indep),
            "hit_rate": float(hits.mean()) if len(hits) else None,
            "naive_hit_rate": float(naive.mean()),
            "hit_band": band(null_hit),
            "rank_ic": ic, "ic_band": ic_band,
            "ic_positive_days": float((a["rank_ic"] > 0).mean()),
            "ic_t_independent": float(indep.mean() / (indep.std(ddof=1) / np.sqrt(len(indep))))
            if len(indep) > 2 and indep.std(ddof=1) > 0 else None,
            "top10_excess": float(a["top10_excess"].mean()), "top10_band": band(null_top),
            "spread": float(a["spread"].mean()), "mae": float(a["mae"].mean()) if a["mae"].notna().any() else None,
            "stocks_per_day": float(a["n"].mean()),
        }  # fmt: skip
        if len(indep) < 3:
            r["verdict"] = "too few independent periods to judge"
        elif ic > ic_band[1]:
            r["verdict"] = "better than luck"
        elif ic < ic_band[0]:
            r["verdict"] = "worse than luck (marks point the wrong way)"
        else:
            r["verdict"] = "inside the luck band: no evidence yet"
        out[str(h)] = r
    return out


def _corr(t: pd.Series, rx: pd.Series) -> float | None:
    ok = t.notna() & rx.notna()
    if ok.sum() < 3:
        return None
    a, b = t[ok].rank(), rx[ok]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------ per-stock scorecard
WORKED_HIT = 0.60  # a stock "worked" if the marks called its direction right at least this often
FAILED_HIT = 0.40  # ... and "failed" if at most this often
MIN_STOCK_DAYS = 10  # sessions with a prediction and an outcome needed to judge a stock
CLEAR_Z = 2.0  # |z| above this is unlikely to be luck
BIG_MOVE = 0.05  # a daily move this size counts as a "big move day"


def _norm_sf(z: float) -> float:
    import math

    return 0.5 * math.erfc(z / math.sqrt(2))


def stock_traits(hist: History, md: pd.DataFrame, start: dt.date, end: dt.date) -> pd.DataFrame:
    """What each stock looked like over the test window, as candidate reasons for the marks
    to miss: volatility, market sensitivity, jumps, size, sector, whether results came out,
    how good its data was and how high each component of its marks was.
    md: prediction_marks rows (symbol, instrument_id, coverage, components) in the window."""
    ids = md.drop_duplicates("symbol").set_index("symbol")["instrument_id"].astype(int)
    wide = hist.wide.loc[
        (hist.wide.index >= pd.Timestamp(start)) & (hist.wide.index <= pd.Timestamp(end))
    ]
    wide = wide.reindex(columns=ids.to_numpy()).ffill()
    rets = wide.pct_change(fill_method=None).iloc[1:]
    mkt = rets.mean(axis=1)
    var = float(mkt.var())
    t = pd.DataFrame(index=ids.index)
    inv = pd.Series(ids.index, index=ids.to_numpy())
    t["vol"] = (rets.std() * np.sqrt(252)).rename(index=inv).reindex(t.index)
    t["beta"] = (rets.apply(lambda c: c.cov(mkt) / var if var > 0 else np.nan)
                 .rename(index=inv).reindex(t.index))  # fmt: skip
    t["big_moves"] = (
        ((rets.abs() > BIG_MOVE).sum()).rename(index=inv).reindex(t.index).astype(float)
    )
    t["window_return"] = (wide.iloc[-1] / wide.iloc[0] - 1).rename(index=inv).reindex(t.index)
    t["coverage"] = md.groupby("symbol")["coverage"].mean().reindex(t.index)
    # size: market value percentile among the tested stocks
    f = hist.fund.sort_values("as_of").drop_duplicates("symbol", keep="last").set_index("symbol")
    last = wide.iloc[-1].rename(index=inv).reindex(t.index)
    mcap = (pd.to_numeric(f["shares_out"], errors="coerce").reindex(t.index) * last).where(
        lambda s: s > 0
    )
    t["size_pct"] = mcap.rank(pct=True) * 100
    last_snap = hist.snaps[max(hist.snaps)] if hist.snaps else pd.DataFrame()
    if len(last_snap):
        ls = last_snap.drop_duplicates("symbol").set_index("symbol")
        t["liq_rank"] = pd.to_numeric(ls["rank"], errors="coerce").reindex(t.index)
        names = ls["name"].reindex(t.index)
    else:
        names = pd.Series(index=t.index, dtype=object)
    sector = f["sector"].reindex(t.index)
    if len(last_snap):
        sector = sector.fillna(ls["inst_industry"].reindex(t.index))
    res_in = hist.res.loc[(pd.to_datetime(hist.res["available_on"]) >= pd.Timestamp(start))
                          & (pd.to_datetime(hist.res["available_on"]) <= pd.Timestamp(end)), "symbol"]  # fmt: skip
    t["results_in_window"] = t.index.isin(set(res_in)).astype(float)
    comps = pd.DataFrame(list(md["components"]), index=md.index).apply(
        pd.to_numeric, errors="coerce"
    )
    cm = comps.groupby(md["symbol"]).mean().reindex(t.index).add_prefix("c_")
    t = t.join(cm)
    t["sector"] = sector
    t["name"] = names
    return t


def stock_scorecard(
    oc: pd.DataFrame, traits: pd.DataFrame, start: dt.date, end: dt.date
) -> pd.DataFrame:
    """One row per (horizon, stock): how often the marks called the direction, how big the
    miss was and the traits. Worked: >= 60% of calls right; failed: <= 40%."""
    g = oc.loc[(oc["as_of"] >= start) & oc["actual_excess"].notna() & oc["predicted_excess"].notna()
               & (oc["predicted_excess"] != 0)].copy()  # fmt: skip
    if g.empty:
        return pd.DataFrame()
    sp, sa = np.sign(g["predicted_excess"]), np.sign(g["actual_excess"])
    g["hit_f"] = (sp == sa).astype(float)
    g["edge_i"] = sp * g["actual_excess"]
    agg = g.groupby(["horizon", "symbol"]).agg(
        n=("hit_f", "size"), hit_rate=("hit_f", "mean"), avg_marks=("total", "mean"),
        avg_predicted=("predicted_excess", "mean"), avg_actual=("actual_excess", "mean"),
        edge=("edge_i", "mean"))  # fmt: skip
    agg = agg.reset_index()
    agg = agg.loc[agg["n"] >= MIN_STOCK_DAYS].copy()
    if agg.empty:
        return agg
    agg["n_eff"] = (agg["n"] / agg["horizon"]).clip(lower=1.0)
    agg["z"] = 2 * (agg["hit_rate"] - 0.5) * np.sqrt(agg["n_eff"])
    agg["status"] = np.where(agg["hit_rate"] >= WORKED_HIT, "worked",
                             np.where(agg["hit_rate"] <= FAILED_HIT, "failed", "mixed"))  # fmt: skip
    agg["clear"] = agg["z"].abs() >= CLEAR_Z
    pa, aa = np.sign(agg["avg_predicted"]), np.sign(agg["avg_actual"])
    miss = np.where(pa == aa, "timing", np.where(pa > 0, "overrated", "underrated"))
    agg["bias"] = np.where(
        agg["status"] == "failed", miss, "ok"
    )  # only failed stocks are explained
    agg["window_start"], agg["window_end"] = start, end
    agg = agg.merge(traits, left_on="symbol", right_index=True, how="left")
    return agg.sort_values(
        ["horizon", "hit_rate", "edge"], ascending=[True, False, False]
    ).reset_index(drop=True)


def luck_expectation(sc: pd.DataFrame) -> dict:
    """How many stocks would land in "worked"/"failed" by luck alone: each stock's calls would
    be right about half the time, give or take 0.5 / sqrt(independent periods)."""
    if sc.empty:
        return {"worked": 0.0, "failed": 0.0, "stocks": 0}
    se = 0.5 / np.sqrt(sc["n_eff"].to_numpy(dtype=float))
    worked = sum(_norm_sf((WORKED_HIT - 0.5 - 1e-9) / s) for s in se)
    failed = sum(_norm_sf((0.5 - FAILED_HIT - 1e-9) / s) for s in se)
    return {"worked": float(worked), "failed": float(failed), "stocks": len(sc)}


# trait -> (what it means, what to try when failed stocks differ on it)
TRAIT_IDEAS = {
    "vol": ("volatility", "The marks ignore how jumpy a stock is. Try volatility-scaled marks or a risk-adjusted momentum."),
    "beta": ("market sensitivity (beta)", "Stocks that swing with the market behave differently. Try a beta or market-regime factor."),
    "big_moves": ("number of 5%+ days", "Jumpy, event-driven stocks. Try an event or gap-risk factor, or hold such stocks out."),
    "window_return": ("move over the window", "The stock's own recent run matters. Try a short-term reversal or trend-strength factor."),
    "size_pct": ("size (market value percentile)", "Small and large stocks are not alike. Try a size factor or separate weights by size."),
    "liq_rank": ("liquidity rank (1 = most traded)", "Less-traded stocks behave differently. Try a liquidity or turnover factor."),
    "coverage": ("data coverage", "Thin data. Raise the 60% coverage bar or add the missing data sources."),
    "results_in_window": ("results published in the window", "Results land inside the window. The marks don't yet capture the surprise vs expectations."),
}  # fmt: skip


def failure_profile(sc: pd.DataFrame, labels: dict[str, str] | None = None) -> dict:
    """Compare failed with worked stocks (one horizon): which traits differ, which sectors fail
    more than their share, plus plain-language pointers toward missing parameters.
    A pointer is a lead to test with `--weights` or a new component, not proof."""
    labels = labels or {}
    w, f = sc.loc[sc["status"] == "worked"], sc.loc[sc["status"] == "failed"]
    out = {
        "worked": len(w),
        "failed": len(f),
        "traits": [],
        "sectors": [],
        "hints": [],
        "enough": False,
    }
    if len(w) < 5 or len(f) < 5:
        return out
    out["enough"] = True
    cols = [c for c in sc.columns if c in TRAIT_IDEAS or c.startswith("c_")]
    for c in cols:
        a, b = (
            pd.to_numeric(w[c], errors="coerce").dropna(),
            pd.to_numeric(f[c], errors="coerce").dropna(),
        )
        if len(a) < 5 or len(b) < 5:
            continue
        both = pd.concat([a, b])
        r = both.rank()
        u = float(r.iloc[: len(a)].sum() - len(a) * (len(a) + 1) / 2)
        mu, sd = len(a) * len(b) / 2, (len(a) * len(b) * (len(a) + len(b) + 1) / 12) ** 0.5
        z = (u - mu) / sd if sd else 0.0  # > 0: worked stocks have higher values
        key = c.removeprefix("c_")
        label = labels.get(key, key) if c.startswith("c_") else TRAIT_IDEAS[c][0]
        mid = (
            (lambda v: float(v.mean()))
            if c == "results_in_window"
            else (lambda v: float(v.median()))
        )
        out["traits"].append({"key": c, "label": label, "worked": mid(a),
                              "failed": mid(b), "z": z, "notable": abs(z) >= CLEAR_Z,
                              "component": c.startswith("c_")})  # fmt: skip
    out["traits"].sort(key=lambda r: -abs(r["z"]))
    total = len(sc)
    p_fail = len(f) / total
    for sec, g in sc.dropna(subset=["sector"]).groupby("sector"):
        if len(g) < 5:
            continue
        nf, nw = int((g["status"] == "failed").sum()), int((g["status"] == "worked").sum())
        exp = len(g) * p_fail
        z = (nf - exp) / max((len(g) * p_fail * (1 - p_fail)) ** 0.5, 1e-9)
        out["sectors"].append({"sector": sec, "stocks": len(g), "worked": nw, "failed": nf,
                               "fail_share": nf / len(g), "z": z, "notable": abs(z) >= CLEAR_Z})  # fmt: skip
    out["sectors"].sort(key=lambda r: -abs(r["z"]))
    for t in out["traits"]:
        if not t["notable"]:
            continue
        hi = "higher" if t["z"] < 0 else "lower"  # z>0: worked higher, so failed lower
        if t["component"]:
            k = t["key"][2:]
            idea = (f"Failed stocks score {hi} on “{t['label']}” than worked ones "
                    f"(median {t['failed']:.0f} vs {t['worked']:.0f}). "
                    + ("That mark may be misleading for them: try a lower weight or a filter."
                       if t["z"] < 0 else "Worked stocks score higher on it: it helps, consider a higher weight."))  # fmt: skip
            out["hints"].append({"key": k, "z": t["z"], "text": idea})
        else:
            label, advice = TRAIT_IDEAS[t["key"]]
            out["hints"].append({"key": t["key"], "z": t["z"],
                                 "text": f"Failed stocks have {hi} {label} than worked ones "
                                         f"(median {t['failed']:.2f} vs {t['worked']:.2f}). {advice}"})  # fmt: skip
    for s in out["sectors"]:
        if s["notable"] and s["z"] > 0:
            out["hints"].append({"key": "sector", "z": s["z"],
                                 "text": f"{s['sector']}: {s['failed']} of {s['stocks']} stocks failed "
                                         f"(overall {p_fail:.0%}). A sector-specific driver may be missing "
                                         "(sector-relative P/E, commodity or rate sensitivity)."})  # fmt: skip
    out["hints"].sort(key=lambda r: -abs(r["z"]))
    return out


def _store_stocks(wconn, model: str, market: str, sc: pd.DataFrame) -> None:
    from ..db import upsert

    wconn.execute("DELETE FROM prediction_stocks WHERE model = %s AND market = %s", (model, market))
    if sc.empty:
        return
    base = {"vol", "beta", "big_moves", "window_return", "coverage", "size_pct", "liq_rank",
            "results_in_window", "sector"}  # fmt: skip
    tcols = [c for c in sc.columns if c in base or c.startswith("c_")]
    rows = []
    for r in sc.to_dict("records"):
        traits = {c: (_f(r[c]) if c != "sector" else (r[c] if isinstance(r[c], str) else None))
                  for c in tcols}  # fmt: skip
        rows.append((model, market, int(r["horizon"]), r["symbol"],
                     r["name"] if isinstance(r.get("name"), str) else None,
                     r["window_start"], r["window_end"], int(r["n"]), _f(r["n_eff"]),
                     _f(r["hit_rate"]), _f(r["z"]), r["status"], bool(r["clear"]),
                     _f(r["avg_marks"]), _f(r["avg_predicted"]), _f(r["avg_actual"]),
                     _f(r["edge"]), r["bias"], json.dumps(traits)))  # fmt: skip
    upsert(wconn, "prediction_stocks",
           ["model", "market", "horizon", "symbol", "name", "window_start", "window_end", "n", "n_eff",
            "hit_rate", "z", "status", "clear", "avg_marks", "avg_predicted", "avg_actual", "edge",
            "bias", "traits"],
           ["model", "market", "horizon", "symbol"], rows)  # fmt: skip


# ------------------------------------------------------------------ the whole run
def run(rconn, wconn, market: str, months: int = 12, horizons=DEFAULT_HORIZONS,
        model: str = "marks", weight_overrides: dict | None = None, end: dt.date | None = None,
        rescore: bool = False, reps: int = 200) -> dict:  # fmt: skip
    """Score every session the test needs (skipping ones already stored for this model with the
    same weights), then recompute outcomes, daily accuracy and the summary, and store them."""
    from ..db import upsert

    horizons = tuple(sorted({int(h) for h in horizons}))
    w = eval_weights(market, weight_overrides)
    # the optional extras are scored and stored every time, even at weight 0, so the Weights
    # panel can try them on this window afterwards
    w_score = {**{k: 0.0 for k in marks.EXTRAS if market in marks.COMPONENTS[k]["markets"]}, **w}
    if end is None:
        end = data.query("SELECT max(o.trade_date) AS d FROM ohlcv_daily o JOIN instruments i "
                         "ON i.id = o.instrument_id WHERE i.market = %s", (market,), rconn)["d"].iloc[0]  # fmt: skip
        end = pd.Timestamp(end).date()
    start = (pd.Timestamp(end) - pd.DateOffset(months=months)).date()
    # sessions before the window: calibration, plus the longest horizon so its outcomes are known
    lead = max(horizons) + CALIB_SESSIONS + 5
    hist = History(rconn, market, start - dt.timedelta(days=int(lead * 1.6) + 10), end)
    if hist.wide.empty:
        return {"ok": False, "reason": f"no {market} prices"}
    all_days = hist.sessions(start - dt.timedelta(days=int(lead * 1.6) + 10), end)
    in_window = [i for i, d in enumerate(all_days) if d >= start]
    if not in_window:
        return {"ok": False, "market": market, "reason": f"no {market} sessions after {start}"}
    first = max(0, in_window[0] - lead)
    days = all_days[first:]

    last = wconn.execute("SELECT weights, params FROM prediction_runs WHERE model = %s AND market = %s "
                         "ORDER BY id DESC LIMIT 1", (model, market)).fetchone()  # fmt: skip
    if last is not None and last[0] != w:
        log.info("weights changed for model %s: rescoring every session", model)
        rescore = True
    if last is not None and "extras" not in (last[1] or {}):
        log.info("stored marks predate the news / event parts: rescoring every session")
        rescore = True
    done = set() if rescore else {r[0] for r in wconn.execute(
        "SELECT DISTINCT as_of FROM prediction_marks WHERE model = %s AND market = %s",
        (model, market))}  # fmt: skip
    todo = [d for d in days if d not in done]
    log.info("predict-eval %s: %d sessions to score (%s..%s), %d already stored",
             market, len(todo), days[0], days[-1], len(days) - len(todo))  # fmt: skip
    for k, d in enumerate(todo):
        sc = score_day(hist, d, w_score)
        wconn.execute("DELETE FROM prediction_marks WHERE model = %s AND market = %s AND as_of = %s",
                      (model, market, d))  # fmt: skip
        if not sc.empty:
            upsert(wconn, "prediction_marks",
                   ["model", "market", "as_of", "symbol", "instrument_id", "total", "rank", "coverage",
                    "close", "components"],
                   ["model", "market", "as_of", "symbol"],
                   [(model, market, d, r.symbol, _int(r.instrument_id), _f(r.total), int(r.rank),
                     _f(r.coverage), _f(r.close), json.dumps(r.scores)) for r in sc.itertuples()])  # fmt: skip
        wconn.commit()
        if k % 10 == 9:
            log.info("predict-eval %s: %d/%d sessions scored", market, k + 1, len(todo))

    md = data.query(
        """SELECT as_of, symbol, instrument_id, total, coverage, components FROM prediction_marks
           WHERE model = %s AND market = %s AND as_of BETWEEN %s AND %s""",
        (model, market, days[0], end), rconn)  # fmt: skip
    md["eligible"] = md["coverage"] >= marks.ELIGIBLE_COVERAGE
    md = md.dropna(subset=["instrument_id", "total"])
    md["instrument_id"] = md["instrument_id"].astype(int)
    oc = outcomes(md, hist.wide, horizons)
    acc = daily_accuracy(oc) if len(oc) else pd.DataFrame()
    summary = summarise(oc, acc, start, reps=reps) if len(acc) else {}

    wconn.execute("DELETE FROM prediction_outcomes WHERE model = %s AND market = %s AND as_of >= %s",
                  (model, market, days[0]))  # fmt: skip
    wconn.execute("DELETE FROM prediction_accuracy WHERE model = %s AND market = %s AND as_of >= %s",
                  (model, market, days[0]))  # fmt: skip
    if len(oc):
        upsert(wconn, "prediction_outcomes",
               ["model", "market", "as_of", "symbol", "horizon", "total", "predicted_excess",
                "target_date", "actual_return", "actual_excess", "hit"],
               ["model", "market", "as_of", "horizon", "symbol"],
               [(model, market, r.as_of, r.symbol, int(r.horizon), _f(r.total), _f(r.predicted_excess),
                 r.target_date, _f(r.actual_return), _f(r.actual_excess),
                 None if r.hit is None else bool(r.hit)) for r in oc.itertuples()])  # fmt: skip
    if len(acc):
        upsert(wconn, "prediction_accuracy",
               ["model", "market", "as_of", "horizon", "n", "hit_rate", "rank_ic", "slope",
                "top10_excess", "top_decile_excess", "bottom_decile_excess", "spread", "mae"],
               ["model", "market", "as_of", "horizon"],
               [(model, market, r.as_of, r.horizon, r.n, _f(r.hit_rate), _f(r.rank_ic), _f(r.slope),
                 _f(r.top10_excess), _f(r.top_decile_excess), _f(r.bottom_decile_excess),
                 _f(r.spread), _f(r.mae)) for r in acc.itertuples()])  # fmt: skip
    win = md.loc[pd.to_datetime(md["as_of"]) >= pd.Timestamp(start)]
    stocks: dict = {}
    if len(oc) and len(win):
        sc = stock_scorecard(oc, stock_traits(hist, win, start, end), start, end)
        _store_stocks(wconn, model, market, sc)
        for h, g in sc.groupby("horizon") if "horizon" in sc else []:
            stocks[str(h)] = {"stocks": len(g), "worked": int((g["status"] == "worked").sum()),
                              "failed": int((g["status"] == "failed").sum()),
                              "luck": luck_expectation(g)}  # fmt: skip
    per_day = win.groupby("as_of")["eligible"].agg(["sum", "count"]) if len(win) else None
    extras = {k: float(win["components"].map(lambda c, k=k: (c or {}).get(k) is not None).mean())
              for k in w_score if k in marks.EXTRAS} if len(win) else {}  # fmt: skip
    params = {"months": months, "calib_sessions": CALIB_SESSIONS, "excluded": list(NO_HISTORY),
              "scored_sessions": len(days), "newly_scored": len(todo),
              "eligible_per_day": float(per_day["sum"].mean()) if per_day is not None else 0.0,
              "scored_per_day": float(per_day["count"].mean()) if per_day is not None else 0.0,
              "mean_coverage": float(win["coverage"].mean()) if len(win) else None,
              "extras": extras, "stocks": stocks}  # fmt: skip
    rid = wconn.execute(
        "INSERT INTO prediction_runs (model, market, start_date, end_date, horizons, weights, "
        "params, summary) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (model, market, start, end, list(horizons), json.dumps(w), json.dumps(params),
         json.dumps(summary, default=str))).fetchone()[0]  # fmt: skip
    wconn.commit()
    return {"ok": True, "run_id": rid, "model": model, "market": market, "start": start, "end": end,
            "weights": w, "summary": summary, "params": params}  # fmt: skip


def _f(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _int(v) -> int | None:
    v = _f(v)
    return int(v) if v is not None else None


def report(res: dict) -> str:
    """Plain-language result for the terminal."""
    if not res.get("ok"):
        return f"{res.get('market', '')}: {res.get('reason')}"
    head = (f"{res['market']} model '{res['model']}', {res['start']}..{res['end']} "
            "(news left out: no stored history)")  # fmt: skip
    p = res.get("params", {})
    stocks = (f"  stocks per day: {p.get('scored_per_day', 0):.0f} scored, "
              f"{p.get('eligible_per_day', 0):.0f} with enough data to test (coverage >= 60%)")  # fmt: skip
    lines = [head, stocks]
    if not res["summary"]:
        lines.append(f"  nothing to measure: no day had {MIN_STOCKS}+ testable stocks with an outcome. "
                     "Usually missing results/shareholding history: run `jineeei fundamentals "
                     "--history 8`, then this again with --rescore.")  # fmt: skip
    for h, s in res["summary"].items():
        if not s.get("days"):
            lines.append(f"  {h:>2} sessions: {s.get('verdict')}")
            continue
        hr = f"{s['hit_rate']:.1%}" if s.get("hit_rate") is not None else "n/a"
        lines.append(
            f"  {h:>2} sessions ahead, {s['days']} days ({s['independent_periods']} independent): "
            f"accuracy {hr} (simple rule {s['naive_hit_rate']:.1%}, luck {s['hit_band'][0]:.1%}..{s['hit_band'][1]:.1%}); "
            f"marks-vs-move correlation {s['rank_ic']:+.3f} (luck {s['ic_band'][0]:+.3f}..{s['ic_band'][1]:+.3f}); "
            f"top 10 {s['top10_excess']:+.2%} vs market; top-bottom decile {s['spread']:+.2%} "
            f"-> {s['verdict']}"
        )  # fmt: skip
    for h, s in (p.get("stocks") or {}).items():
        lines.append(
            f"  {h:>2} sessions, by stock: {s['worked']} worked (>= {WORKED_HIT:.0%} of calls right), "
            f"{s['failed']} failed (<= {FAILED_HIT:.0%}) of {s['stocks']}; luck alone would give about "
            f"{s['luck']['worked']:.0f} and {s['luck']['failed']:.0f}"
        )
    return "\n".join(lines)
