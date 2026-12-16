"""Daily feature table: one row per liquid stock per session, for the ML brain.

`features_daily` holds what was known at that day's close; `labels_daily` holds what happened
next (filled in as the future arrives). Both are keyed (market, as_of, symbol), so a training set
is one join. Nothing here is a model: it only collects what the other modules already compute,
once, so backtests, the walk-forward model and the live predictions all read the same numbers.

Inputs, reused (not rewritten):
  * every Marks component (`marks.score`, percentiles 0-100, news_neg is a 0-100 "badness"), plus the
    total, coverage and rank under the default weights in config/marks.toml;
  * the 14 Movers start-day features (`movers.features`) and each Movers rule's score and rank
    (the learned "fingerprint" combo is left out: it is fitted on a period, not a rule);
  * extras: 1-day return, 20-day volatility, 60-day beta to the benchmark, turnover rank, the market's 5/20-day return
    and the days to / since a results or dividend event.

Point in time: prices up to that close; results, shareholding and news from the date they became
known (`predict_eval.History`); the universe as of that day. Two inputs are slightly optimistic and
are the same in the Marks test and the Movers study: event dates are the real dates (companies
announce them days to weeks ahead) and a stock's sector is the latest stored one.

Labels: forward return over 1, 5 and 20 sessions (close to close, adjusted, clipped to -90%..+200%
like `predict_eval`), and that return minus the median of the liquid stocks that day, and minus the
benchmark's return (India NIFTY 100, US SPY). A stock with no close at the horizon has no label.

Target-touch labels (ML plan P3): buy at the NEXT session's open (adjusted), then watch daily closes
for h = 5, 10, 15 sessions counting the entry day (the paper test's rule). For +5% and +10%: did a
close reach the target before a close at the -4% stop (1), the stop first (-1), or neither (0); that
trade's return before costs; sessions held; and the best / worst close in the window.

Market regime (one row per session, `regime_daily`, see research/regime.py) is built by the same job.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
import warnings

import numpy as np
import pandas as pd

from . import data, marks, movers, predict_eval, regime

log = logging.getLogger(__name__)

HORIZONS = (1, 5, 20)
CLIP = (-0.9, 2.0)
DEFAULT_MONTHS = 12  # first run backfills this far; use --from for more
RELABEL_HISTORY_DAYS = 430  # labels/regime only: 252-session highs and 200-day averages, no marks
RELABEL_SESSIONS = 60  # labels of the last sessions are recomputed every run (future arrives)
EVENT_DAYS = 90  # days_to_event / days_since_event stay empty beyond this

MARK_PARTS = list(marks.COMPONENTS)
MARK_COLS = [f"mk_{k}" for k in MARK_PARTS]
MARK_META = ["marks_total", "marks_coverage", "marks_rank"]
MOVER_COLS = list(movers.FEATURES) + list(movers.LISTING_FEATURES)
RULE_NAMES = [k for k in movers.RULES if k != "fingerprint"]
RULE_COLS = [c for k in RULE_NAMES for c in (f"rule_{k}", f"rule_{k}_rank")]
EXTRA_COLS = ["ret1", "vol20", "beta60", "turn_rank", "mkt_ret5", "mkt_ret20",
              "days_to_event", "days_since_event"]  # fmt: skip
FEATURE_COLS = MARK_COLS + MARK_META + MOVER_COLS + RULE_COLS + EXTRA_COLS
LABEL_COLS = [f"{k}_{h}" for h in HORIZONS for k in ("fwd_ret", "ex_univ", "ex_idx")]
TOUCH_TARGETS = (5, 10)  # percent
TOUCH_STOP = 0.04
TOUCH_H = (5, 10, 15)
TOUCH_COLS = (
    [f"touch{t}_{h}" for t in TOUCH_TARGETS for h in TOUCH_H]
    + [f"trade{t}_{h}" for t in TOUCH_TARGETS for h in TOUCH_H]
    + [f"held{t}_{h}" for t in TOUCH_TARGETS for h in TOUCH_H]
    + [f"runup_{h}" for h in TOUCH_H]
    + [f"drawdn_{h}" for h in TOUCH_H]
)
ALL_LABEL_COLS = LABEL_COLS + TOUCH_COLS
LABEL_INT = {i for i, c in enumerate(ALL_LABEL_COLS) if c.startswith(("touch", "held"))}
FFILL_LIMIT = 3  # a missing close inside the window takes the last one, for up to 3 sessions
INT_COLS = {"marks_rank"} | {c for c in RULE_COLS if c.endswith("_rank")}
KEY = ["market", "as_of", "symbol"]


# ------------------------------------------------------------------ helpers
def _objects(x: np.ndarray, int_cols: set[int] | None = None) -> list[tuple]:
    """Rows as Python tuples with None for NaN (psycopg can't adapt numpy scalars)."""
    obj = x.astype(object)
    obj[~np.isfinite(x)] = None
    rows = obj.tolist()
    if int_cols:
        for r in rows:
            for j in int_cols:
                if r[j] is not None:
                    r[j] = int(r[j])
    return [tuple(r) for r in rows]


def touch(entry: np.ndarray, closes: np.ndarray, known: int) -> dict[str, np.ndarray]:
    """Target-touch labels for k stocks entered on the same session.

    `entry`: (k,) adjusted entry prices (the session's open); `closes`: (H, k) adjusted closes from the
    entry session on (row 0 = entry day); `known`: how many of those sessions have happened. A window
    is labelled only when all its sessions are known; a gap of more than FFILL_LIMIT sessions at its
    end (the stock stopped trading) leaves it empty unless the target or stop was reached first."""
    k = len(entry)
    out = {c: np.full(k, np.nan) for c in TOUCH_COLS}
    ok = np.isfinite(entry) & (entry > 0)
    if not ok.any() or closes.size == 0:
        return out
    path = pd.DataFrame(closes).ffill(limit=FFILL_LIMIT).to_numpy(dtype=float) / entry - 1
    for h in TOUCH_H:
        if known < h or len(path) < h:
            continue
        sub = path[:h]
        end_ok = np.isfinite(sub[h - 1])
        stop_hit = sub <= -TOUCH_STOP
        s_first = np.where(stop_hit.any(axis=0), stop_hit.argmax(axis=0), h)
        with warnings.catch_warnings():  # a stock with no close in the window: NaN, no warning
            warnings.simplefilter("ignore", RuntimeWarning)
            up, dn = np.nanmax(sub, axis=0), np.nanmin(sub, axis=0)
        for t in TOUCH_TARGETS:
            tg = sub >= t / 100
            t_first = np.where(tg.any(axis=0), tg.argmax(axis=0), h)
            res = np.where(t_first < s_first, 1, np.where(s_first < t_first, -1, 0)).astype(float)
            ex = np.minimum(np.minimum(t_first, s_first), h - 1)
            trade = sub[ex, np.arange(k)]
            valid = ok & ((res != 0) | end_ok)
            out[f"touch{t}_{h}"] = np.where(valid, res, np.nan)
            out[f"trade{t}_{h}"] = np.where(valid, trade, np.nan)
            out[f"held{t}_{h}"] = np.where(valid, ex + 1, np.nan)
        valid = ok & end_ok  # best / worst close over the whole window: needs the whole window
        out[f"runup_{h}"] = np.where(valid, up, np.nan)
        out[f"drawdn_{h}"] = np.where(valid, dn, np.nan)
    return out


def members_at(hist: predict_eval.History, ts: pd.Timestamp) -> pd.DataFrame:
    """The liquid universe on a day (symbol, instrument_id), as `History.inputs` sees it."""
    k = np.searchsorted(hist.snap_dates, np.datetime64(ts), side="right") - 1
    if k < 0:
        return pd.DataFrame(columns=["symbol", "instrument_id"])
    snap = hist.snaps[pd.Timestamp(hist.snap_dates[k])].drop_duplicates("symbol")
    return snap[["symbol", "instrument_id"]]


def benchmark(rconn, market: str, start: dt.date, end: dt.date) -> pd.Series:
    """Index closes by date: India NIFTY 100, US SPY (adjusted)."""
    if market == "IN":
        df = data.query("SELECT trade_date, close FROM index_daily WHERE market = 'IN' AND "
                        "index_name = 'NIFTY 100' AND trade_date BETWEEN %s AND %s ORDER BY 1",
                        (start, end), rconn)  # fmt: skip
        col = "close"
    else:
        df = data.prices("US", start, end, symbols=["SPY"], conn=rconn)
        col = "adj_close"
    if df.empty:
        return pd.Series(dtype=float)
    s = df.set_index(pd.to_datetime(df["trade_date"]))[col].astype(float)
    return s[~s.index.duplicated(keep="last")].sort_index()


class _Arr:
    """Lets `movers.rule_scores` read a plain array where it expects a DataFrame."""

    def __init__(self, a: np.ndarray):
        self.a = a

    def to_numpy(self, dtype=None):  # same call shape as DataFrame.to_numpy
        return self.a


# ------------------------------------------------------------------ the panel
class Panel:
    """Prices, point-in-time inputs and daily feature matrices for a span of sessions."""

    def __init__(
        self, rconn, market: str, start: dt.date, end: dt.date, history_days: int | None = None
    ):
        self.market = market
        # the marks need 5 years of prices behind each day; labels and regime rows only ~14 months
        hist = int(365.25 * predict_eval.YEARS) + 10 if history_days is None else history_days
        self.px = data.prices(market, start, end, universe=f"{market}_LIQ", history_days=hist,
                              conn=rconn)  # fmt: skip
        self.ok = not self.px.empty
        if not self.ok:
            return
        self.hist = predict_eval.History(rconn, market, start, end, px=self.px)
        self.wide = self.hist.wide
        self.bench = benchmark(
            rconn, market, start - dt.timedelta(days=400), end
        )  # beta needs 60 sessions before, the regime's 200-day average and 1-year high more
        self.rconn = rconn
        self.ready = False
        self._open = None
        self._w = None

    # -- labels ---------------------------------------------------------------------------
    def labels(self, days: list[pd.Timestamp]) -> pd.DataFrame:
        """Forward returns and excess returns for the given sessions."""
        c = self.wide
        bench = self.bench.reindex(c.index).ffill() if len(self.bench) else None
        rows = []
        for h in HORIZONS:
            fwd = (c.shift(-h) / c - 1).clip(*CLIP)
            br = (bench.shift(-h) / bench - 1) if bench is not None else None
            rows.append((h, fwd, br))
        out = []
        for d in days:
            if d not in c.index:
                continue
            mem = members_at(self.hist, d)
            mem = mem.loc[mem["instrument_id"].isin(c.columns)]
            if mem.empty:
                continue
            ids = mem["instrument_id"].to_numpy()
            rec = {"symbol": mem["symbol"].to_numpy(), "instrument_id": ids.astype(int)}
            for h, fwd, br in rows:
                r = fwd.loc[d, ids].to_numpy(dtype=float)
                med = np.nanmedian(r) if np.isfinite(r).any() else np.nan
                b = float(br.loc[d]) if br is not None and pd.notna(br.loc[d]) else np.nan
                rec[f"fwd_ret_{h}"] = r
                rec[f"ex_univ_{h}"] = r - med
                rec[f"ex_idx_{h}"] = r - b
            t = int(c.index.get_loc(d))
            known = len(c.index) - (t + 1)
            entry = self.opens.iloc[t + 1].reindex(ids).to_numpy(dtype=float) if known else (
                np.full(len(ids), np.nan))  # fmt: skip
            win = c.iloc[t + 1 : t + 1 + max(TOUCH_H)].reindex(columns=ids).to_numpy(dtype=float)
            rec.update(touch(entry, win, known))
            df = pd.DataFrame(rec)
            df.insert(0, "as_of", d.date())
            out.append(df)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    @property
    def opens(self) -> pd.DataFrame:
        """Adjusted opens (open x adjustment factor), aligned with the close matrix."""
        if self._open is None:
            o = self.px.assign(o=self.px["open"] * self.px["adj_factor"]).pivot_table(
                index="trade_date", columns="instrument_id", values="o", aggfunc="last"
            )
            o.index = pd.to_datetime(o.index)
            self._open = o.reindex(index=self.wide.index, columns=self.wide.columns)
        return self._open

    # -- regime ---------------------------------------------------------------------------
    def regime(self, days: list[pd.Timestamp]) -> pd.DataFrame:
        """Market regime rows for the given sessions (research/regime.py)."""
        if self._w is None:
            self._w = movers.wide_frames(self.px)
            for k in self._w:
                self._w[k].index = pd.to_datetime(self._w[k].index)
        w = self._w
        lo = w["close"].index.min()
        hi = w["close"].index.max()
        vix = regime.vix(self.rconn, self.market, lo.date(), hi.date())
        vix.index = pd.to_datetime(vix.index)
        flow = regime.flows(self.rconn, lo.date(), hi.date()) if self.market == "IN" else None
        if flow is not None:
            flow.index = pd.to_datetime(flow.index)
        reg = regime.frame(w["close"], w["member"], self.bench, vix, flow)
        return reg.loc[reg.index.isin(days)]

    # -- features -------------------------------------------------------------------------
    def prepare(self, rconn, with_marks: bool = True) -> None:
        """Compute the whole-span matrices once (rolling features are vectorised)."""
        if self._w is None:
            self._w = movers.wide_frames(self.px)
            for k in self._w:
                self._w[k].index = pd.to_datetime(self._w[k].index)
        w = self._w
        self.dates, self.cols = w["close"].index, w["close"].columns
        symbols = self.px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")[
            "symbol"
        ]
        sectors = movers.sectors_map(rconn, self.market)
        f = movers.features(w, self.hist.events, symbols, sectors, movers.listing_dates(self.px))
        shape = w["close"].shape
        self.mat = {k: v.reindex(index=self.dates, columns=self.cols).to_numpy(dtype=float)
                    for k, v in f.items()}  # fmt: skip
        self.fnp = {k: _Arr(a) for k, a in self.mat.items()}
        self.close = w["close"].to_numpy(dtype=float)

        c, member = w["close"], w["member"]
        ret = c / c.shift() - 1
        # beta against the benchmark index (not the liquid-universe mean: membership is only known from
        # the span's start, so a mean built on it would change with where a run begins)
        bret = (self.bench.reindex(self.dates).ffill().pct_change() if len(self.bench)
                else pd.Series(np.nan, index=self.dates))  # fmt: skip
        turn = (self.px.pivot_table(index="trade_date", columns="instrument_id", values="turnover",
                                    aggfunc="last").sort_index())  # fmt: skip
        turn.index = pd.to_datetime(turn.index)
        turn = turn.reindex(index=self.dates, columns=self.cols)
        ex = {
            "ret1": ret,
            "vol20": ret.rolling(20, min_periods=15).std() * np.sqrt(252),
            "beta60": ret.rolling(60, min_periods=40).cov(bret).div(
                bret.rolling(60, min_periods=40).var(), axis=0),
            "turn_rank": turn.rolling(20, min_periods=15).mean().where(member).rank(axis=1, pct=True),
        }  # fmt: skip
        for k, v in ex.items():
            self.mat[k] = v.reindex(index=self.dates, columns=self.cols).to_numpy(dtype=float)
        r5m = f["ret5"].where(member).mean(axis=1)
        r20m = f["ret20"].where(member).mean(axis=1)
        self.day_scalar = {
            "mkt_ret5": r5m.to_numpy(dtype=float),
            "mkt_ret20": r20m.to_numpy(dtype=float),
        }
        assert self.mat["ret1"].shape == shape

        ev = self.hist.events
        self.ev: dict[str, np.ndarray] = {}
        if ev is not None and len(ev):
            for s, g in ev.groupby("symbol"):
                self.ev[s] = np.sort(
                    pd.to_datetime(g["event_date"]).to_numpy().astype("datetime64[D]")
                )

        self.with_marks = with_marks
        self.w_all = {k: 1.0 for k, v in marks.COMPONENTS.items() if self.market in v["markets"]}
        self.w_default = marks.weights(self.market)
        self.px_news = None
        self.ready = True

    def _news_inputs(self, inp: dict, d: pd.Timestamp) -> None:
        """Give the marks engine the prices and benchmark it needs for the news-reaction part."""
        if inp["news"].empty:
            return
        if self.px_news is None:
            self.px_news = self.px[["trade_date", "symbol", "volume", "ret"]]
        lo = d - pd.Timedelta(days=marks.NEWS_DAYS + 7)
        m = (self.px_news["trade_date"] >= lo) & (self.px_news["trade_date"] <= d)
        inp["px"] = self.px_news.loc[m]
        inp["bench"] = self.bench.loc[(self.bench.index >= lo) & (self.bench.index <= d)]

    def day(self, d: pd.Timestamp) -> pd.DataFrame | None:
        """Feature rows (index = symbol) for one session, or None if there is nothing to score."""
        if d not in self.dates:
            return None
        t = int(self.dates.get_loc(d))
        mem = members_at(self.hist, d)
        pos = self.cols.get_indexer(mem["instrument_id"])
        ok = pos >= 0
        ok[ok] = np.isfinite(self.close[t, pos[ok]]) & (self.close[t, pos[ok]] > 0)
        mem, pos = mem.loc[ok], pos[ok]
        if mem.empty:
            return None
        symbols = mem["symbol"].to_numpy()
        n = len(mem)
        X = pd.DataFrame(np.nan, index=symbols, columns=FEATURE_COLS)

        if self.with_marks:
            inp = self.hist.inputs(d.date())
            if not inp["wide"].empty:
                self._news_inputs(inp, d)
                out = marks.score(inp, self.w_all)
                if not out.empty:
                    sc = pd.DataFrame(list(out["scores"]), index=out["symbol"]).astype(float)
                    sc = sc.reindex(columns=MARK_PARTS)
                    for k in MARK_PARTS:
                        X[f"mk_{k}"] = sc[k].reindex(symbols).to_numpy()
                    dw = {k: v for k, v in self.w_default.items() if k in sc.columns}
                    tot, cov = marks.combine(sc[list(dw)], pd.Series(dw))
                    tot, cov = tot.round(1), cov.round(3)
                    order = pd.DataFrame({"e": cov >= marks.ELIGIBLE_COVERAGE, "t": tot})
                    order = order.sort_values(["e", "t"], ascending=False, na_position="last")
                    rank = pd.Series(np.arange(1, len(order) + 1), index=order.index)
                    X["marks_total"] = tot.reindex(symbols).to_numpy()
                    X["marks_coverage"] = cov.reindex(symbols).to_numpy()
                    X["marks_rank"] = rank.reindex(symbols).to_numpy()

        for k in MOVER_COLS:
            if k in self.mat:
                X[k] = self.mat[k][t, pos]
        for k in ("ret1", "vol20", "beta60", "turn_rank"):
            X[k] = self.mat[k][t, pos]
        X["mkt_ret5"] = self.day_scalar["mkt_ret5"][t]
        X["mkt_ret20"] = self.day_scalar["mkt_ret20"][t]

        # each Movers rule's score and its order (1 = first pick) among the day's liquid stocks
        for name in RULE_NAMES:
            sc_ = movers.rule_scores(name, self.fnp, t, pos)
            if np.isfinite(sc_).any():
                X[f"rule_{name}"] = sc_
                picks = movers.picks(sc_, n)
                rk = np.full(n, np.nan)
                rk[picks] = np.arange(1, len(picks) + 1)
                X[f"rule_{name}_rank"] = rk

        d64 = np.datetime64(d.date(), "D")
        to_ev, since = np.full(n, np.nan), np.full(n, np.nan)
        for j, s in enumerate(symbols):
            a = self.ev.get(s)
            if a is None:
                continue
            i = int(np.searchsorted(a, d64, side="right"))
            if i < len(a):
                v = float((a[i] - d64).astype(int))
                to_ev[j] = v if v <= EVENT_DAYS else np.nan
            if i > 0:
                v = float((d64 - a[i - 1]).astype(int))
                since[j] = v if v <= EVENT_DAYS else np.nan
        X["days_to_event"], X["days_since_event"] = to_ev, since

        X.insert(0, "close", self.close[t, pos])
        X.insert(0, "instrument_id", mem["instrument_id"].to_numpy().astype(int))
        return X


# ------------------------------------------------------------------ storing
def _store_features(wconn, market: str, d: pd.Timestamp, X: pd.DataFrame) -> int:
    from ..db import upsert

    wconn.execute("DELETE FROM features_daily WHERE market = %s AND as_of = %s", (market, d.date()))
    vals = X[["close", *FEATURE_COLS]].to_numpy(dtype=float)
    int_idx = {1 + FEATURE_COLS.index(c) for c in INT_COLS}
    rows = _objects(vals, int_idx)
    head = [(market, d.date(), s, int(i)) for s, i in zip(X.index, X["instrument_id"], strict=True)]
    return upsert(wconn, "features_daily",
                  [*KEY, "instrument_id", "close", *FEATURE_COLS], KEY,
                  [h + r for h, r in zip(head, rows, strict=True)])  # fmt: skip


def _store_labels(wconn, market: str, lab: pd.DataFrame) -> int:
    from ..db import upsert

    n = 0
    for d, g in lab.groupby("as_of"):
        wconn.execute("DELETE FROM labels_daily WHERE market = %s AND as_of = %s", (market, d))
        vals = g.reindex(columns=ALL_LABEL_COLS).to_numpy(dtype=float)
        head = [
            (market, d, s, int(i)) for s, i in zip(g["symbol"], g["instrument_id"], strict=True)
        ]
        n += upsert(wconn, "labels_daily", [*KEY, "instrument_id", *ALL_LABEL_COLS], KEY,
                    [h + r for h, r in zip(head, _objects(vals, LABEL_INT), strict=True)])  # fmt: skip
    return n


# ------------------------------------------------------------------ the job
def plan(rconn, wconn, market: str, start: dt.date | None, end: dt.date | None,
         rebuild: bool, months: int = DEFAULT_MONTHS) -> dict:  # fmt: skip
    """Which sessions to build and which to (re)label."""
    if end is None:
        end = data.query("SELECT max(o.trade_date) AS d FROM ohlcv_daily o JOIN instruments i "
                         "ON i.id = o.instrument_id WHERE i.market = %s", (market,), rconn)["d"].iloc[0]  # fmt: skip
        if pd.isna(end):
            return {"ok": False, "reason": f"no {market} prices yet"}
        end = pd.Timestamp(end).date()
    last = wconn.execute(
        "SELECT max(as_of) FROM features_daily WHERE market = %s", (market,)
    ).fetchone()[0]
    after_last = False
    if start is None:
        if last is not None:
            start, after_last = last, True
        else:
            start = (pd.Timestamp(end) - pd.DateOffset(months=months)).date()
    lo = min(start, end - dt.timedelta(days=int(RELABEL_SESSIONS * 1.6) + 10))
    sess = data.query("SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i ON "
                      "i.id = o.instrument_id WHERE i.market = %(m)s AND o.trade_date BETWEEN %(s)s "
                      "AND %(e)s ORDER BY 1", {"m": market, "s": lo, "e": end}, rconn)["trade_date"]  # fmt: skip
    sess = list(pd.to_datetime(sess))
    if not sess:
        return {"ok": False, "reason": f"no {market} sessions between {lo} and {end}"}
    stored = {pd.Timestamp(r[0]) for r in wconn.execute(
        "SELECT DISTINCT as_of FROM features_daily WHERE market = %s AND as_of BETWEEN %s AND %s",
        (market, start, end))}  # fmt: skip
    build = [d for d in sess if d.date() >= start and (rebuild or d not in stored)
             and not (after_last and d.date() == start)]  # fmt: skip
    # stored days whose labels predate the target-touch columns (filled once, then never again)
    stale = {pd.Timestamp(r[0]) for r in wconn.execute(
        "SELECT l.as_of FROM labels_daily l WHERE l.market = %s AND l.as_of < %s GROUP BY 1 "
        "HAVING bool_and(l.runup_5 IS NULL)", (market, sess[max(0, len(sess) - RELABEL_SESSIONS)].date()))}  # fmt: skip
    label = sorted(set(sess[-RELABEL_SESSIONS:]) | set(build) | stale)
    # feature days without a regime row (and every day being built or rebuilt)
    no_regime = {pd.Timestamp(r[0]) for r in wconn.execute(
        "SELECT DISTINCT f.as_of FROM features_daily f WHERE f.market = %s AND NOT EXISTS ("
        "SELECT 1 FROM regime_daily r WHERE r.market = f.market AND r.as_of = f.as_of)", (market,))}  # fmt: skip
    regime_days = sorted(no_regime | set(build))
    return {"ok": True, "end": end, "sessions": sess, "build": build, "label": label,
            "regime": regime_days}  # fmt: skip


def run(rconn, wconn, market: str, start: dt.date | None = None, end: dt.date | None = None,
        rebuild: bool = False, with_marks: bool = True, months: int = DEFAULT_MONTHS) -> dict:  # fmt: skip
    """Build any missing feature rows, then (re)compute labels for them and for the last sessions."""
    t0 = time.time()
    p = plan(rconn, wconn, market, start, end, rebuild, months)
    if not p["ok"]:
        return {**p, "market": market}
    build, label, reg_days = p["build"], p["label"], p["regime"]
    first = min([label[0], *build[:1], *reg_days[:1]])
    panel = Panel(rconn, market, first.date(), p["end"],
                  history_days=None if build else RELABEL_HISTORY_DAYS)  # fmt: skip
    if not panel.ok:
        return {
            "ok": False,
            "market": market,
            "reason": f"no {market}_LIQ universe in {first.date()}..{p['end']}",
        }
    rows = 0
    if build:
        panel.prepare(rconn, with_marks)
        for k, d in enumerate(build):
            X = panel.day(d)
            if X is not None:
                rows += _store_features(wconn, market, d, X)
            wconn.commit()
            if k % 10 == 9:
                log.info("features %s: %d/%d sessions built", market, k + 1, len(build))
    lab = panel.labels(label)
    lrows = _store_labels(wconn, market, lab) if len(lab) else 0
    wconn.commit()
    reg_rows = 0
    if reg_days:
        reg_rows = regime.store(wconn, market, panel.regime(reg_days))
        wconn.commit()
        try:  # aligned world returns, India only and only while the lead-lag study has a passing model (a no-op otherwise)
            regime.world_update(rconn, wconn, market)
        except Exception:
            wconn.rollback()
            log.exception("world regime columns skipped")
        wconn.commit()
    return {"ok": True, "market": market, "end": p["end"], "built": len(build), "rows": rows,
            "regime_rows": reg_rows,
            "first_built": build[0].date() if build else None,
            "last_built": build[-1].date() if build else None,
            "labelled_days": len(label), "label_rows": lrows,
            "with_marks": with_marks, "seconds": round(time.time() - t0, 1)}  # fmt: skip


def report(res: dict) -> str:
    if not res.get("ok"):
        return f"features {res.get('market', '')}: {res.get('reason', 'failed')}"
    built = (f"{res['built']} sessions built ({res['first_built']}..{res['last_built']}, "
             f"{res['rows']:,} rows)" if res["built"] else "nothing new to build")  # fmt: skip
    return (
        f"features {res['market']}: {built}; labels for {res['labelled_days']} sessions "
        f"({res['label_rows']:,} rows); regime {res.get('regime_rows', 0)} sessions; {res['seconds']}s"
        + ("" if res["with_marks"] else " [marks columns left empty]")
    )


def coverage(wconn, market: str) -> pd.DataFrame:
    """Share of rows with a value per column (to spot a part that never fills)."""
    sel = ", ".join(f"avg(({c} IS NOT NULL)::int) AS {c}" for c in FEATURE_COLS)
    row = wconn.execute(
        f"SELECT count(*), {sel} FROM features_daily WHERE market = %s", (market,)
    ).fetchone()
    return pd.Series(dict(zip(["rows", *FEATURE_COLS], row, strict=True)))
