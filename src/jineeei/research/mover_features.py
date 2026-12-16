"""Mover features and labels (ML brain plan Steps 2a-2 and 2a-3): the table the mover model trains on.

`mover_daily` holds one row per stock per session of the mover universe (India `IN_MOVER`: every NSE EQ stock above
₹2 crore a day; US `US_MOVER`: every stock above $20 million a day): what was known at that day's close, plus the labels that arrive later. It is separate
from `features_daily` because that table's Marks and ranks are relative to the 500-stock `IN_LIQ` universe.

Feature groups (every one uses data up to that day's close only):
  already moved   ret1, ret3, ret5, ret20, gap (today's open vs yesterday's close)
  trend/breakout  12-1 momentum, close vs 252-day high, close vs the prior 20 / 55 / 252-day closing high (dist*),
                  sessions since the last 252-day closing high, first close above the 200-day average in 60 sessions
  squeeze         Bollinger width (4 x 20-day std / mean) as a percentile of its own last 252 sessions,
                  5-day vs 60-day volatility
  volume          volume and turnover against their prior-20-day average (today, and the largest of the last 3),
                  delivery % against its 20-day average (India)
  size / circuit  log 20-day turnover, its rank among the day's universe, unadjusted price, upper-circuit closes in the
                  last 20 sessions and whether today closed at the upper circuit (India: +4.5% and closed at the high)
  context         5-day return vs the universe, sector 5-day return
  events          days to / since the next / last results or dividend date (90 days at most), results due in 5-10
                  sessions, the latest results reaction and its volume, sessions since it
  news            keyword reader: items, good and bad items in the last 5 sessions (an item counts from its own date)
  tradability     sessions of history (counted over the loaded 430 days, so 250+ is the rule), `eligible` = in the
                  universe, 250+ sessions, not closed at the upper circuit

Labels: the paper test's trade (buy the NEXT open, +10% / -4% on daily closes, within 5 and 10 sessions: touch10_5,
touch10_10, the trade's return), best / worst close in 5 sessions, `big2/3/5` (a close at least +10% above the signal
close within 2 / 3 / 5 sessions: the owner's "gains 10% in a few sessions"), and the entry day's gap and whether it
opened and closed at the upper circuit (a stock that can't be bought).

Caveat shared with `features_daily`: event dates are the real ones, which companies announce days to weeks ahead.
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

from . import big_movers, data, features, movers, news_sentiment

log = logging.getLogger(__name__)

UNIVERSE = {"IN": "IN_MOVER", "US": "US_MOVER"}  # US_MOVER replaced US_LIQ on 2026-10-31 (US_LIQ held 9% of US movers)
MIN_HISTORY = 250
HISTORY_DAYS = 430  # calendar days of prices before a chunk: 252-day highs and the 200-day average need ~290 sessions
LABEL_AHEAD_DAYS = 40
RELABEL_SESSIONS = 60
CHUNK_SESSIONS = 250
EVENT_DAYS = 90
LOCK_RET = 0.045
LOCK_TOL = 0.0005

FEATURE_COLS = [
    "price", "ret1", "ret3", "ret5", "ret20", "gap",
    "mom12_1", "near_high", "breakout", "dist20", "dist55", "dist252", "days_since_hi", "first_above200", "ma200_dist",
    "bbw_pct", "vol5_60", "volat",
    "vol_ratio", "vol_ratio3", "vol_ratio5", "turn_ratio", "turn_ratio3", "deliv_change",
    "turn20", "turn_rank", "circ20", "locked_today",
    "excess5", "sector5",
    "days_to_event", "days_since_event", "event_soon", "event_recent",
    "results_ahead", "results_react", "results_react_vol", "results_since", "since_react",
    "news_n5", "news_pos5", "news_neg5",
    "hist_n", "eligible",
]  # fmt: skip
LABEL_COLS = ["touch10_5", "touch10_10", "trade10_5", "trade10_10", "runup_5", "drawdn_5",
              "big2", "big3", "big5", "next_gap", "next_locked"]  # fmt: skip
INT_COLS = {"hist_n", "eligible", "touch10_5", "touch10_10", "big2", "big3", "big5", "next_locked"}
ALL_COLS = FEATURE_COLS + LABEL_COLS
KEY = ["market", "as_of", "symbol"]


# ------------------------------------------------------------------ helpers
def rolling_pct(a: np.ndarray, window: int = 252, minp: int = 120, chunk: int = 64) -> np.ndarray:
    """Each value's percentile (share of the last `window` values, itself included, that are <= it)."""
    from numpy.lib.stride_tricks import sliding_window_view

    T, N = a.shape
    out = np.full((T, N), np.nan)
    for j0 in range(0, N, chunk):
        blk = a[:, j0 : j0 + chunk]
        pad = np.vstack([np.full((window - 1, blk.shape[1]), np.nan), blk])
        win = sliding_window_view(pad, window, axis=0)  # (T, n, window)
        valid = np.isfinite(win).sum(axis=-1)
        less = (win <= win[:, :, -1:]).sum(axis=-1)
        res = less / np.maximum(valid, 1)
        res[(valid < minp) | ~np.isfinite(blk)] = np.nan
        out[:, j0 : j0 + blk.shape[1]] = res
    return out


def _since_last(flag: np.ndarray) -> np.ndarray:
    """Sessions since `flag` was last true (0 on a true row); NaN before the first."""
    T = flag.shape[0]
    pos = np.arange(T)[:, None] * np.ones((1, flag.shape[1]))
    last = pd.DataFrame(np.where(flag, pos, np.nan)).ffill().to_numpy()
    return pos - last


def _event_days(events: pd.DataFrame | None, index: pd.DatetimeIndex, sym_cols: dict, ncols: int) -> tuple:
    """(days to the next event, days since the last) per session and column, calendar days, 90 at most."""
    to_, since = np.full((len(index), ncols), np.nan), np.full((len(index), ncols), np.nan)
    if events is None or not len(events):
        return to_, since
    d = index.to_numpy("datetime64[D]")
    for sym, g in events.groupby("symbol"):
        cols = sym_cols.get(sym)
        if not cols:
            continue
        ev = np.unique(pd.to_datetime(g["event_date"]).to_numpy("datetime64[D]"))
        nxt = np.searchsorted(ev, d, side="left")
        prv = np.searchsorted(ev, d, side="right") - 1
        a = np.where(nxt < len(ev), (ev[np.minimum(nxt, len(ev) - 1)] - d).astype(float), np.nan)
        b = np.where(prv >= 0, (d - ev[np.maximum(prv, 0)]).astype(float), np.nan)
        a[a > EVENT_DAYS] = np.nan
        b[b > EVENT_DAYS] = np.nan
        for k in cols:
            to_[:, k], since[:, k] = a, b
    return to_, since


def _news_counts(news: pd.DataFrame | None, index: pd.DatetimeIndex, sym_cols: dict, ncols: int, market: str) -> dict:
    """Items, good and bad items per session and column over the last 5 sessions."""
    out = {k: np.full((len(index), ncols), np.nan) for k in ("news_n5", "news_pos5", "news_neg5")}
    if news is None or not len(news):
        return out
    news = news_sentiment.annotate(news)
    tz = "Asia/Kolkata" if market == "IN" else "America/New_York"
    day = pd.to_datetime(news["published_at"], utc=True).dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    pos = np.searchsorted(index.to_numpy("datetime64[ns]"), day.to_numpy("datetime64[ns]"))  # the session on or after
    n = np.zeros((len(index), ncols))
    p, q = n.copy(), n.copy()
    for sym, ps, s in zip(news["symbol"], pos, news["sent"], strict=True):
        if ps >= len(index):
            continue
        for k in sym_cols.get(sym, ()):
            n[ps, k] += 1
            p[ps, k] += s > 0
            q[ps, k] += s < 0
    for name, m in (("news_n5", n), ("news_pos5", p), ("news_neg5", q)):
        out[name] = pd.DataFrame(m).rolling(5, min_periods=1).sum().to_numpy()
    return out


# ------------------------------------------------------------------ the matrices
def compute(px: pd.DataFrame, market: str, events=None, sectors=None, news=None) -> dict:
    """Every feature and label as a dates x instruments matrix. Returns {'index', 'cols', 'member', 'm': {name: array}}."""
    w = movers.wide_frames(px)
    for k in w:
        w[k].index = pd.to_datetime(w[k].index)
    c, member = w["close"], w["member"]
    idx, cols = c.index, c.columns
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    f = movers.features(w, events, symbols, sectors, movers.listing_dates(px))

    def piv(col):
        p = px.pivot_table(index="trade_date", columns="instrument_id", values=col, aggfunc="last").sort_index()
        p.index = pd.to_datetime(p.index)
        return p.reindex(index=idx, columns=cols)

    raw_close, raw_high, turn = piv("close"), piv("high"), piv("turnover")
    fac = w["factor"]
    ret = c / c.shift() - 1
    m: dict[str, np.ndarray] = {}
    nan = np.full(c.shape, np.nan)

    def put(name, frame):
        m[name] = (frame.reindex(index=idx, columns=cols) if hasattr(frame, "reindex") else frame).to_numpy(float)

    for k in ("ret1", "ret5", "ret20", "gap", "mom12_1", "near_high", "breakout", "ma200_dist", "volat", "vol_ratio",
              "vol_ratio5", "excess5"):
        put(k, f[k])
    for k in ("deliv_change", "sector5", "event_soon", "event_recent", "results_ahead", "results_react",
              "results_react_vol", "results_since", "since_react"):
        m[k] = f[k].reindex(index=idx, columns=cols).to_numpy(float) if k in f else nan.copy()
    put("price", raw_close)
    put("ret3", c / c.shift(3) - 1)
    prior = lambda n, mp: c.shift().rolling(n, min_periods=mp).max()
    put("dist20", c / prior(20, 15) - 1)
    put("dist55", c / prior(55, 40) - 1)
    put("dist252", c / prior(252, 200) - 1)
    hi252 = c.rolling(252, min_periods=200).max()
    is_hi = (c >= hi252).to_numpy() & hi252.notna().to_numpy()
    since_hi = _since_last(is_hi)
    since_hi[hi252.isna().to_numpy()] = np.nan
    m["days_since_hi"] = since_hi
    ma200 = c.rolling(200, min_periods=150).mean()
    above = (c > ma200).astype(float).where(ma200.notna())
    put("first_above200", (above.eq(1) & above.shift().rolling(60, min_periods=30).max().eq(0)).astype(float).where(ma200.notna()))
    ma20, sd20 = c.rolling(20, min_periods=15).mean(), c.rolling(20, min_periods=15).std()
    m["bbw_pct"] = rolling_pct((4 * sd20 / ma20).to_numpy(float))
    put("vol5_60", ret.rolling(5, min_periods=4).std() / ret.rolling(60, min_periods=40).std())
    tr = turn / turn.shift().rolling(20, min_periods=15).mean()
    put("turn_ratio", tr)
    put("turn_ratio3", tr.rolling(3, min_periods=1).max())
    put("vol_ratio3", f["vol_ratio"].rolling(3, min_periods=1).max())
    t20 = turn.rolling(20, min_periods=15).mean()
    put("turn20", np.log(t20.where(t20 > 0)))
    put("turn_rank", t20.where(member).rank(axis=1, pct=True))
    if market == "IN":
        circ = ((ret >= LOCK_RET) & (raw_close >= raw_high * (1 - LOCK_TOL))).astype(float).where(ret.notna())
    else:
        circ = ret * 0.0
    put("locked_today", circ)
    put("circ20", circ.rolling(20, min_periods=10).sum())
    sym_cols: dict[str, list[int]] = {}
    for k, iid in enumerate(cols):
        sym_cols.setdefault(symbols.get(iid), []).append(k)
    m["days_to_event"], m["days_since_event"] = _event_days(events, idx, sym_cols, len(cols))
    m |= _news_counts(news, idx, sym_cols, len(cols), market)
    valid = c.notna()
    hist = valid.cumsum().where(valid)
    put("hist_n", hist)
    m["eligible"] = (member.to_numpy(bool) & (hist.to_numpy() >= MIN_HISTORY) & ~(m["locked_today"] > 0)).astype(float)
    m["eligible"][~valid.to_numpy()] = np.nan

    # ---- labels
    cf = c.ffill(limit=features.FFILL_LIMIT).to_numpy(float)
    o = (w["open"] * fac).to_numpy(float)
    h = (raw_high * fac).to_numpy(float)
    T, N = cf.shape
    for k in LABEL_COLS:
        m[k] = np.full((T, N), np.nan)
    ret_best = {k: big_movers.best_close(cf, k) for k in (2, 3, 5)}
    for k, r in ret_best.items():
        m[f"big{k}"] = np.where(np.isfinite(r), (r >= 0.10).astype(float), np.nan)
    o1, h1, c1 = big_movers._ahead(o, 1), big_movers._ahead(h, 1), big_movers._ahead(cf, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap1 = o1 / cf - 1
        at_hi = (o1 >= h1 * (1 - LOCK_TOL)) & (c1 >= h1 * (1 - LOCK_TOL))
    m["next_gap"] = gap1
    m["next_locked"] = np.where(np.isfinite(gap1), (at_hi & (gap1 >= LOCK_RET)).astype(float), np.nan) if market == "IN" else np.where(np.isfinite(gap1), 0.0, np.nan)
    mem = member.to_numpy(bool) & np.isfinite(cf)
    hmax = max(features.TOUCH_H)
    for t in np.flatnonzero(mem.any(axis=1)):
        if t + 1 >= T:
            continue
        ids = np.flatnonzero(mem[t])
        lab = features.touch(o[t + 1, ids], cf[t + 1 : t + 1 + hmax, ids], T - (t + 1))
        for k in ("touch10_5", "touch10_10", "trade10_5", "trade10_10"):
            m[k][t, ids] = lab[k]
        m["runup_5"][t, ids] = lab["runup_5"]
        m["drawdn_5"][t, ids] = lab["drawdn_5"]
    return {"index": idx, "cols": cols, "symbols": symbols, "member": member.to_numpy(bool), "close": c.to_numpy(float), "m": m}


def frame_for(res: dict, days) -> pd.DataFrame:
    """Rows (members with a close) of the given sessions: symbol, instrument_id, as_of, close and every column."""
    idx, cols = res["index"], res["cols"]
    sel = np.isin(idx, pd.DatetimeIndex(days))
    rows = np.argwhere(res["member"] & np.isfinite(res["close"]) & sel[:, None])
    t, j = rows[:, 0], rows[:, 1]
    out = {"as_of": idx[t], "instrument_id": cols[j].to_numpy(), "symbol": res["symbols"].reindex(cols[j]).to_numpy(),
           "close": res["close"][t, j]}  # fmt: skip
    for k in ALL_COLS:
        out[k] = res["m"][k][t, j]
    return pd.DataFrame(out)


# ------------------------------------------------------------------ the job
def _store(wconn, market: str, df: pd.DataFrame) -> int:
    from ..db import upsert

    n = 0
    int_idx = {1 + ALL_COLS.index(c) for c in INT_COLS}
    for d, g in df.groupby("as_of"):
        wconn.execute("DELETE FROM mover_daily WHERE market = %s AND as_of = %s", (market, d.date()))
        vals = g[["close", *ALL_COLS]].to_numpy(dtype=float)
        rows = features._objects(vals, int_idx)
        head = [(market, d.date(), s, int(i)) for s, i in zip(g["symbol"], g["instrument_id"], strict=True)]
        n += upsert(wconn, "mover_daily", [*KEY, "instrument_id", "close", *ALL_COLS], KEY,
                    [h + r for h, r in zip(head, rows, strict=True)])  # fmt: skip
    return n


def _sessions(rconn, name: str, lo: dt.date, hi: dt.date) -> list[pd.Timestamp]:
    s = data.query("SELECT DISTINCT as_of FROM universe_snapshots WHERE universe = %(u)s AND as_of BETWEEN %(s)s AND %(e)s ORDER BY 1",
                   {"u": name, "s": lo, "e": hi}, rconn)["as_of"]  # fmt: skip
    return list(pd.to_datetime(s))


def plan(rconn, wconn, market: str, start: dt.date | None, end: dt.date | None, rebuild: bool, months: int = 12) -> dict:
    name = UNIVERSE[market]
    if end is None:
        end = data.query("SELECT max(as_of) AS d FROM universe_snapshots WHERE universe = %s", (name,), rconn)["d"].iloc[0]
        if pd.isna(end):
            return {"ok": False, "reason": f"no {name} snapshots yet: run `jineeei universe" + (f" --universe {name}" if name != f"{market}_LIQ" else "") + " --from <date>` first"}
        end = pd.Timestamp(end).date()
    last = wconn.execute("SELECT max(as_of) FROM mover_daily WHERE market = %s", (market,)).fetchone()[0]
    if start is None:
        start = last if last is not None else (pd.Timestamp(end) - pd.DateOffset(months=months)).date()
    lo = min(start, end - dt.timedelta(days=int(RELABEL_SESSIONS * 1.6) + 10))
    sess = _sessions(rconn, name, lo, end)
    if not sess:
        return {"ok": False, "reason": f"no {name} sessions between {lo} and {end}"}
    stored = {pd.Timestamp(r[0]) for r in wconn.execute(
        "SELECT DISTINCT as_of FROM mover_daily WHERE market = %s AND as_of BETWEEN %s AND %s", (market, start, end))}  # fmt: skip
    build = [d for d in sess if d.date() >= start and (rebuild or d not in stored)]
    label = sorted(set(sess[-RELABEL_SESSIONS:]) | set(build))
    return {"ok": True, "universe": name, "end": end, "sessions": sess, "build": build, "label": label}


def run(rconn, wconn, market: str, start: dt.date | None = None, end: dt.date | None = None, rebuild: bool = False) -> dict:
    if end is None:  # the universe snapshots must reach the newest price day, or the newest session is never scored
        try:
            from .. import universes

            n = universes.extend(wconn, market, UNIVERSE[market])
            if n:
                log.info("mover_features: extended %s by %d snapshot rows", UNIVERSE[market], n)
        except Exception:
            log.exception("mover_features: extending %s failed", UNIVERSE[market])
    p = plan(rconn, wconn, market, start, end, rebuild)
    if not p["ok"]:
        return p
    days = p["label"]
    rows = 0
    for i in range(0, len(days), CHUNK_SESSIONS):
        chunk = days[i : i + CHUNK_SESSIONS]
        c0, c1 = chunk[0].date(), chunk[-1].date()
        px = data.prices(market, c0, c1 + dt.timedelta(days=LABEL_AHEAD_DAYS), universe=p["universe"],
                         history_days=HISTORY_DAYS, conn=rconn)  # fmt: skip
        if px.empty:
            continue
        events, sectors = movers.inputs(rconn, market, c0 - dt.timedelta(days=HISTORY_DAYS), c1)
        news = data.query("SELECT symbol, published_at, headline, summary FROM news_items WHERE market = %(m)s "
                          "AND published_at >= %(s)s AND published_at < %(e)s",
                          {"m": market, "s": c0 - dt.timedelta(days=10), "e": c1 + dt.timedelta(days=2)}, rconn)  # fmt: skip
        res = compute(px, market, events, sectors, news)
        df = frame_for(res, chunk)
        rows += _store(wconn, market, df)
        wconn.commit()
        log.info("mover_daily %s %s..%s: %d rows", market, c0, c1, len(df))
    return {"ok": True, "market": market, "universe": p["universe"], "built": len(p["build"]), "labelled": len(days), "rows": rows,
            "from": days[0].date(), "to": days[-1].date()}  # fmt: skip


def behind(wconn, market: str) -> tuple[dt.date, dt.date] | None:
    """(newest mover_daily session, newest price day) when the table is short of the prices, else None."""
    mine = wconn.execute("SELECT max(as_of) FROM mover_daily WHERE market = %s", (market,)).fetchone()[0]
    px = wconn.execute("SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
                       "WHERE i.market = %s", (market,)).fetchone()[0]
    if px is None or (mine is not None and mine >= px):
        return None
    return (mine or px, px)


def report(res: dict) -> str:
    if not res.get("ok"):
        return f"mover-features: {res.get('reason')}"
    return (f"mover-features {res['market']} ({res['universe']}): {res['built']} new session(s), {res['labelled']} written "
            f"({res['from']}..{res['to']}), {res['rows']:,} rows")
