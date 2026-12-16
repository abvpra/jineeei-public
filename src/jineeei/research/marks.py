"""Marks: a 0-100 score per stock built from several components, for the Prediction page.

Each component is a percentile (0 = worst in the liquid universe, 100 = best), so they are
comparable and one extreme value can't dominate. The total is the weighted average of the
components a stock has data for; `coverage` says how much of the weight that was.

Components (weights in config/marks.toml):
  valuation  P/E vs industry peers, lower is better; loss-making = 0       (owner's #1)
  fii        change in foreign-institution holding % last quarter (India) (owner's #2)
  dii        change in domestic-institution holding % (India)             (owner's #3)
  results    latest quarter's revenue and profit growth vs last quarter,
             the same quarter last year, and peers                       (owner's #4)
  comeback   how fully and quickly past 20%+ falls were recovered         (owner's #5)
  momentum   12-month return skipping the last month                      (research)
  quality    net profit margin over four quarters, vs peers              (research)
  near_high  price vs its 52-week high                                    (research)
  low_vol    lower 1-year volatility scores higher                        (research)
  delivery   delivery % rising vs its 6-month average (India)             (research)
  news       the market's reaction to the last three weeks' news         (owner's #7)

Everything uses only information available on the scoring date, so the same code scores
history for validation.
"""

from __future__ import annotations

import datetime as dt
import math
import tomllib

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import data, events, news_sentiment
from .growth import profit_growth

COMPONENTS: dict[str, dict] = {
    "valuation": {"label": "P/E vs peers", "markets": ("IN", "US"), "source": "you"},
    "fii": {"label": "FII buying", "markets": ("IN",), "source": "you"},
    "dii": {"label": "DII buying", "markets": ("IN",), "source": "you"},
    "results": {"label": "Quarterly results", "markets": ("IN", "US"), "source": "you"},
    "comeback": {"label": "Comeback record", "markets": ("IN", "US"), "source": "you"},
    "momentum": {"label": "Momentum 12-1", "markets": ("IN", "US"), "source": "research"},
    "quality": {"label": "Profitability", "markets": ("IN", "US"), "source": "research"},
    "near_high": {"label": "Near 52w high", "markets": ("IN", "US"), "source": "research"},
    "low_vol": {"label": "Low volatility", "markets": ("IN", "US"), "source": "research"},
    "delivery": {"label": "Delivery trend", "markets": ("IN",), "source": "research"},
    "news": {"label": "News reaction", "markets": ("IN", "US"), "source": "you"},
    # optional = only some stocks have data on a given day, so it never counts against coverage
    # deduct   = scored 0-100 "badness"; takes marks away instead of adding to the average
    "news_pos": {
        "label": "Positive news",
        "markets": ("IN", "US"),
        "source": "you",
        "optional": True,
    },
    "news_neg": {
        "label": "Negative news (deducts)",
        "markets": ("IN", "US"),
        "source": "you",
        "deduct": True,
    },
    "pre_event": {
        "label": "Day before an event",
        "markets": ("IN", "US"),
        "source": "you",
        "optional": True,
    },
    # banks only: net interest income growth against loan growth, the gross NPA trend and how much of the income is
    # not interest. Judged among banks; price-to-book needs the book value, which isn't stored yet.
    "bank": {"label": "Bank quality (banks only)", "markets": ("IN", "US"), "source": "you", "optional": True},
}
DEDUCT = tuple(k for k, v in COMPONENTS.items() if v.get("deduct"))
OPTIONAL = tuple(k for k, v in COMPONENTS.items() if v.get("optional"))
EXTRAS = ("news_pos", "news_neg", "pre_event")  # scored and stored by the test even at weight 0
PRICE_ONLY = ("comeback", "momentum", "near_high", "low_vol", "delivery")
MIN_PEERS = 5
MIN_FALL = 0.20  # a "downfall" for the comeback record
STALE_DAYS = 200  # results / shareholding older than this aren't "recent"
NEWS_DAYS = 21
ELIGIBLE_COVERAGE = 0.6


def weights(market: str) -> dict[str, float]:
    with open(CONFIG_DIR / "marks.toml", "rb") as f:
        cfg = tomllib.load(f)
    w = {**cfg.get("weights", {}), **cfg.get(f"weights_{market}", {})}
    return {
        k: float(v) for k, v in w.items() if k in COMPONENTS and market in COMPONENTS[k]["markets"]
    }


# ------------------------------------------------------------------ helpers
def pct(s: pd.Series) -> pd.Series:
    """Percentile 0-100 (lowest value 0, highest 100, ties averaged); NaN stays NaN."""
    s = s.astype(float)
    n = s.notna().sum()
    if n <= 1:
        return s.where(s.isna(), 50.0)
    return (s.rank(method="average") - 1) / (n - 1) * 100


def peer_pct(values: pd.Series, groups: pd.Series) -> pd.Series:
    """Percentile within the peer group when it has enough members, else in the universe."""
    out = pct(values)
    for idx in values.groupby(groups).groups.values():
        sub = values.loc[idx]
        if sub.notna().sum() >= MIN_PEERS:
            out.loc[idx] = pct(sub)
    return out


def growth(new, old) -> float | None:
    if new is None or old is None or not np.isfinite(new) or not np.isfinite(old) or old == 0:
        return None
    return float(np.clip((new - old) / abs(old), -1.0, 2.0))


def episodes(p: np.ndarray, min_fall: float = MIN_FALL) -> list[dict]:
    """Falls of at least min_fall from a running peak: where the fall crossed the threshold,
    the trough, and when (if) the old peak was regained. Depends only on the past."""
    out, peak, peak_i, cur = [], p[0], 0, None
    for i in range(1, len(p)):
        v = p[i]
        if v >= peak:
            if cur is not None:
                cur["recover_i"] = i
                out.append(cur)
                cur = None
            peak, peak_i = v, i
        elif cur is None and v <= peak * (1 - min_fall):
            cur = {"peak_i": peak_i, "peak": peak, "cross_i": i, "trough_i": i, "trough": v,
                   "recover_i": None}  # fmt: skip
        elif cur is not None and v < cur["trough"]:
            cur["trough_i"], cur["trough"] = i, v
    if cur is not None:
        out.append(cur)
    return out


def prepare(a: np.ndarray) -> tuple[np.ndarray, int, list[dict]]:
    """(forward-filled prices, first valid index, episodes) for a series that may start
    with NaN (not listed yet) and have gaps (suspensions)."""
    ok = np.isfinite(a)
    if not ok.any():
        return a, len(a), []
    first = int(np.argmax(ok))
    filled = pd.Series(a).ffill().to_numpy()
    eps = episodes(filled[first:])
    for e in eps:
        for k in ("peak_i", "cross_i", "trough_i", "recover_i"):
            if e[k] is not None:
                e[k] += first
    return filled, first, eps


def comeback_at(
    p: np.ndarray, eps: list[dict], t: int, first: int = 0
) -> tuple[float | None, list[dict]]:
    """Comeback value at index t (0-1) and the episodes as known at t.
    Each fall scores regained share x speed (full speed if recovered within a year);
    deeper falls count more. No 20% fall in 2+ years of history scores 0.9."""
    if t - first < 500:
        return None, []
    seen = []
    for e in eps:
        if e["cross_i"] > t:
            break
        rec = e["recover_i"] is not None and e["recover_i"] <= t
        ti = (
            e["trough_i"]
            if e["trough_i"] <= t
            else e["cross_i"] + int(np.argmin(p[e["cross_i"] : t + 1]))
        )
        trough = p[ti]
        fall = 1 - trough / e["peak"]
        regained = 1.0 if rec else max(0.0, min(1.0, (p[t] - trough) / (e["peak"] - trough)))
        days = (e["recover_i"] - ti) if rec else None
        speed = min(1.0, 252 / max(days, 1)) if rec else 0.5
        seen.append({"peak_i": e["peak_i"], "trough_i": ti, "recover_i": e["recover_i"] if rec else None,
                     "fall": fall, "regained": regained, "days": days,
                     "score": regained * (0.5 + 0.5 * speed)})  # fmt: skip
    if not seen:
        return 0.9, []
    w = np.array([s["fall"] for s in seen])
    return float(np.dot(w, [s["score"] for s in seen]) / w.sum()), seen


# ------------------------------------------------------------------ price features
def price_features(wide: pd.DataFrame, t: int, deliv: pd.DataFrame | None = None) -> pd.DataFrame:
    """Momentum, 52-week-high proximity, volatility and delivery trend at row t."""
    c = wide.iloc[: t + 1]
    last = c.iloc[-1]
    f = pd.DataFrame(index=wide.columns)
    f["close"] = last
    f["ret_1m"] = last / c.iloc[-22] - 1 if len(c) > 22 else np.nan
    f["momentum"] = c.iloc[-22] / c.iloc[-253] - 1 if len(c) > 253 else np.nan
    f["near_high"] = last / c.iloc[-252:].max() if len(c) > 200 else np.nan
    r = c.iloc[-253:].ffill().pct_change(fill_method=None)  # the old default (pad) spelled out: same numbers, no FutureWarning per call
    vol = r.std() * math.sqrt(252)
    f["vol_1y"] = vol.where(r.count() >= 150)
    if deliv is not None and len(deliv):
        d = deliv.iloc[: t + 1]
        f["deliv_trend"] = d.iloc[-20:].mean() - d.iloc[-120:].mean()
    return f


# ------------------------------------------------------------------ scoring today
def load(conn, market: str, as_of: dt.date | None = None, years: int = 5) -> dict:
    """Everything the score needs, as known on as_of."""
    if as_of is None:
        as_of = data.query("SELECT max(o.trade_date) AS d FROM ohlcv_daily o JOIN instruments i "
                           "ON i.id = o.instrument_id WHERE i.market = %s", (market,), conn)["d"].iloc[0]  # fmt: skip
        as_of = pd.Timestamp(as_of).date()
    snap = data.query(
        """SELECT i.symbol, s.instrument_id, s.rank, i.name, i.industry AS inst_industry
           FROM universe_snapshots s JOIN instruments i ON i.id = s.instrument_id
           WHERE s.universe = %(u)s AND s.as_of = (SELECT max(as_of) FROM universe_snapshots
                 WHERE universe = %(u)s AND as_of <= %(d)s)""",
        {"u": f"{market}_LIQ", "d": as_of}, conn)  # fmt: skip
    syms = list(snap["symbol"])
    px = data.prices(market, as_of - dt.timedelta(days=int(365.25 * years)), as_of, symbols=syms,
                     conn=conn) if syms else pd.DataFrame()  # fmt: skip
    if len(px):
        px = px.loc[px["instrument_id"].isin(set(snap["instrument_id"]))]
    q = {"m": market, "d": as_of, "syms": syms}
    fund = data.query(
        """SELECT DISTINCT ON (symbol) symbol, as_of, pe, sector_pe, eps_ttm, shares_out, sector,
                  industry, basic_industry FROM fundamentals
           WHERE market = %(m)s AND symbol = ANY(%(syms)s) AND as_of <= %(d)s
           ORDER BY symbol, as_of DESC""", q, conn)  # fmt: skip
    res = data.query(
        """SELECT symbol, period_end, consolidated, revenue, net_profit, eps, available_on, other_income,
                  interest_earned, interest_expended, advances, gnpa_pct
           FROM quarterly_results WHERE market = %(m)s AND symbol = ANY(%(syms)s)
             AND available_on <= %(d)s ORDER BY symbol, period_end DESC""", q, conn)  # fmt: skip
    shp = data.query(
        """SELECT symbol, period_end, promoter_pct, fii_pct, dii_pct, mf_pct, filed_on
           FROM shareholding WHERE market = %(m)s AND symbol = ANY(%(syms)s)
             AND coalesce(filed_on, period_end + 21) <= %(d)s ORDER BY symbol, period_end DESC""",
        q, conn)  # fmt: skip
    news = data.query(
        """SELECT symbol, published_at, headline, summary, url, source, kind FROM news_items
           WHERE market = %(m)s AND symbol = ANY(%(syms)s)
             AND published_at >= %(d)s::date - %(n)s AND published_at < %(d)s::date + 1
           ORDER BY published_at DESC""", {**q, "n": NEWS_DAYS}, conn)  # fmt: skip
    if market == "IN":
        bench = data.query("SELECT trade_date, close FROM index_daily WHERE market = 'IN' AND "
                           "index_name = 'NIFTY 100' AND trade_date BETWEEN %s AND %s",
                           (as_of - dt.timedelta(days=60), as_of), conn)  # fmt: skip
        bench = bench.set_index("trade_date")["close"] if len(bench) else pd.Series(dtype=float)
    else:
        b = data.prices("US", as_of - dt.timedelta(days=60), as_of, symbols=["SPY"], conn=conn)
        bench = b.set_index("trade_date")["adj_close"] if len(b) else pd.Series(dtype=float)
    manual = manual_pe_frame(conn, market, as_of, syms)
    ev = events.load_events(conn, market, as_of - dt.timedelta(days=int(365.25 * years)),
                            as_of + dt.timedelta(days=7))  # fmt: skip
    return {"market": market, "as_of": as_of, "snap": snap, "px": px, "fund": fund, "res": res,
            "shp": shp, "news": news, "bench": bench, "events": ev, "manual_pe": manual}  # fmt: skip


def manual_pe_frame(conn, market: str, as_of: dt.date, syms: list[str]) -> pd.DataFrame:
    """P/E values typed in by hand (latest entry on or before `as_of`; removed entries drop out)."""
    df = data.query(
        """SELECT DISTINCT ON (symbol) symbol, pe, entered_on FROM manual_pe
           WHERE market = %(m)s AND symbol = ANY(%(syms)s) AND entered_on <= %(d)s
           ORDER BY symbol, entered_on DESC""", {"m": market, "d": as_of, "syms": syms}, conn)  # fmt: skip
    return df.dropna(subset=["pe"]).reset_index(drop=True)


def _groups(fund: pd.DataFrame, symbols: pd.Index, market: str,
            fallback: pd.Series | None = None) -> pd.Series:  # fmt: skip
    """Peer group per symbol: the narrowest classification with enough members.
    `fallback` (the instrument's industry from NSE index lists) fills gaps."""
    f = fund.set_index("symbol").reindex(symbols) if len(fund) else pd.DataFrame(index=symbols)
    for c in ("basic_industry", "industry", "sector"):
        if c not in f:
            f[c] = None
    if fallback is not None:
        fb = fallback.reindex(symbols)
        f["industry"] = f["industry"].where(f["industry"].notna(), fb)
    levels = ["basic_industry", "industry", "sector"] if market == "IN" else ["industry", "sector"]
    out = pd.Series("whole market", index=symbols, dtype=object)
    for lvl in reversed(levels):
        g = f[lvl]
        sizes = g.map(g.value_counts())
        out = out.where(~(g.notna() & (sizes >= MIN_PEERS)), g)
    return out


def peer_level(conn, market: str, symbol: str, as_of: dt.date | None = None, min_members: int = 3) -> tuple[str, str] | None:
    """(column, label) of the classification a stock's same-sector peers are taken from, or None when nothing is stored. US: the SIC industry
    (the 4-digit SIC, e.g. "Services-Prepackaged Software") when at least `min_members` stocks share it, else the 2-digit SIC sector ("SIC 73",
    which lumps MongoDB with Microsoft, Alphabet and Meta). India: the sector, else the industry."""
    row = conn.execute(
        "SELECT sector, industry FROM fundamentals WHERE market = %s AND symbol = %s AND (%s::date IS NULL OR as_of <= %s) ORDER BY as_of DESC LIMIT 1",
        (market, symbol, as_of, as_of)).fetchone()  # fmt: skip
    if not row:
        return None
    sector, industry = row
    if market == "US" and industry:
        n = conn.execute(
            "SELECT count(*) FROM (SELECT DISTINCT ON (symbol) symbol, industry FROM fundamentals WHERE market = 'US' AND (%s::date IS NULL OR as_of <= %s) "
            "ORDER BY symbol, as_of DESC) x WHERE industry = %s", (as_of, as_of, industry)).fetchone()[0]
        if n >= min_members:
            return "industry", industry
    if sector:
        return "sector", sector
    return ("industry", industry) if industry else None


def ttm_eps_from_results(res: pd.DataFrame, symbols: pd.Index) -> pd.Series:
    """Trailing EPS = sum of the last four reported quarters' EPS (one consistent series)."""
    out = {}
    for sym, g in res.groupby("symbol"):
        g = g.sort_values("period_end", ascending=False)
        g = (
            g.loc[g["consolidated"] == g["consolidated"].iloc[0]]
            .drop_duplicates("period_end")
            .head(4)
        )
        if len(g) == 4 and g["eps"].notna().all():
            span = (
                pd.Timestamp(g["period_end"].iloc[0]) - pd.Timestamp(g["period_end"].iloc[3])
            ).days
            if 250 <= span <= 300:  # four consecutive quarters
                out[sym] = float(g["eps"].sum())
    return pd.Series(out, dtype=float).reindex(symbols)


def annualised_eps_from_results(res: pd.DataFrame, symbols: pd.Index, as_of: dt.date) -> pd.Series:
    """Last resort when there are not four quarters: the average EPS of the latest 1-3 reported
    quarters (within the last ~10 months) x 4. Rough (seasonal businesses), so only used when
    nothing better exists; it keeps a stock from getting no P/E mark at all."""
    out = {}
    for sym, g in res.groupby("symbol"):
        g = g.sort_values("period_end", ascending=False)
        g = g.loc[g["consolidated"] == g["consolidated"].iloc[0]].drop_duplicates("period_end")
        g = g.loc[pd.to_datetime(g["period_end"]) >= pd.Timestamp(as_of) - pd.Timedelta(days=300)]
        e = g["eps"].dropna().head(3)
        if len(e):
            out[sym] = float(e.mean()) * 4
    return pd.Series(out, dtype=float).reindex(symbols)


def _results_frame(res: pd.DataFrame, symbols: pd.Index, as_of: dt.date) -> pd.DataFrame:
    rows = {}
    for sym, g in res.groupby("symbol"):
        # one consistent series: consolidated if the latest quarter has it
        g = g.sort_values("period_end", ascending=False)
        g = g.loc[g["consolidated"] == g["consolidated"].iloc[0]].drop_duplicates("period_end")
        latest = g.iloc[0]
        ends = pd.to_datetime(g["period_end"])
        if (as_of - ends.iloc[0].date()).days > STALE_DAYS:
            continue

        def back(months, g=g, ends=ends):
            target = ends.iloc[0] - pd.DateOffset(months=months)
            m = g.loc[(ends - target).abs() <= pd.Timedelta(days=20)]
            return m.iloc[0] if len(m) else None

        prev, yoy = back(3), back(12)
        def npg(old, latest=latest):  # profit growth by the one shared n/m rule (research/growth.py): None where a ratio means nothing; the reason is kept
            if old is None:
                return None, None
            g = profit_growth(latest["net_profit"], old["net_profit"], latest["revenue"], old["revenue"])
            return (None if g["value"] is None else float(np.clip(g["value"], -1.0, 2.0))), g["why"]

        (np_qoq, np_qoq_why), (np_yoy, np_yoy_why) = npg(prev), npg(yoy)
        r = {"period_end": ends.iloc[0].date(), "revenue": latest["revenue"],
             "net_profit": latest["net_profit"],
             "rev_qoq": growth(latest["revenue"], prev["revenue"]) if prev is not None else None,
             "np_qoq": np_qoq, "np_qoq_why": np_qoq_why,
             "rev_yoy": growth(latest["revenue"], yoy["revenue"]) if yoy is not None else None,
             "np_yoy": np_yoy, "np_yoy_why": np_yoy_why}  # fmt: skip
        gs = [v for k, v in r.items() if k.endswith(("_qoq", "_yoy")) and v is not None]
        r["growth"] = float(np.mean(gs)) if gs else None
        last4 = g.head(4)
        if len(last4) == 4 and last4["revenue"].notna().all() and last4["revenue"].sum() > 0:
            r["margin"] = float(np.clip(last4["net_profit"].sum() / last4["revenue"].sum(), -1, 1))
            r["profit_quarters"] = int((last4["net_profit"] > 0).sum())
        rows[sym] = r
    return pd.DataFrame.from_dict(rows, orient="index").reindex(symbols)


def _bank_frame(res: pd.DataFrame, symbols: pd.Index, as_of: dt.date) -> pd.DataFrame:
    """Per bank (a stock whose results carry interest earned): net interest income growth y/y, loan growth y/y,
    the change in the gross NPA ratio y/y and other income's share of operating income. Latest quarter only."""
    cols = ["nii_g", "adv_g", "core_gap", "gnpa_chg", "other_share"]
    if res is None or res.empty or "interest_earned" not in res.columns:
        return pd.DataFrame(columns=cols, index=symbols)
    rows = {}
    for sym, g in res.loc[res["interest_earned"].notna()].groupby("symbol"):
        g = g.sort_values("period_end", ascending=False)
        g = g.loc[g["consolidated"] == g["consolidated"].iloc[0]].drop_duplicates("period_end")
        ends = pd.to_datetime(g["period_end"])
        if (as_of - ends.iloc[0].date()).days > STALE_DAYS:
            continue
        ya = g.loc[(ends - (ends.iloc[0] - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=20)]
        last = g.iloc[0]

        def nii(r):
            if pd.isna(r["interest_expended"]):
                return float(r["interest_earned"])  # interest expended isn't stored: interest earned stands in
            return float(r["interest_earned"] - r["interest_expended"])

        r = {}
        if len(ya):
            y = ya.iloc[0]
            r["nii_g"] = growth(nii(last), nii(y))
            r["adv_g"] = growth(last["advances"], y["advances"]) if pd.notna(last["advances"]) and pd.notna(y["advances"]) else None
            if r["nii_g"] is not None and r["adv_g"] is not None:
                r["core_gap"] = r["nii_g"] - r["adv_g"]
            if pd.notna(last["gnpa_pct"]) and pd.notna(y["gnpa_pct"]):
                r["gnpa_chg"] = float(last["gnpa_pct"] - y["gnpa_pct"])
        if pd.notna(last["other_income"]) and nii(last) + float(last["other_income"]) > 0:
            r["other_share"] = float(last["other_income"]) / (nii(last) + float(last["other_income"]))
        if r:
            rows[sym] = r
    return pd.DataFrame.from_dict(rows, orient="index").reindex(index=symbols, columns=cols)


def _bank_score(bank: pd.DataFrame) -> pd.Series:
    """0-100 among the banks: the average percentile of (net interest income growth less loan growth, or its growth alone
    when loans aren't stored), fewer NPAs than a year ago, and a smaller share of income from outside lending."""
    parts = []
    core = bank["core_gap"].where(bank["core_gap"].notna(), bank["nii_g"])
    parts.append(pct(core))
    parts.append(pct(-bank["gnpa_chg"].astype(float)))
    parts.append(pct(-bank["other_share"].astype(float)))
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True).where(bank.notna().any(axis=1))


def _holdings_frame(shp: pd.DataFrame, symbols: pd.Index, as_of: dt.date) -> pd.DataFrame:
    rows = {}
    for sym, g in shp.groupby("symbol"):
        g = g.sort_values("period_end", ascending=False)
        if (as_of - pd.Timestamp(g["period_end"].iloc[0]).date()).days > STALE_DAYS:
            continue
        r = {"period_end": pd.Timestamp(g["period_end"].iloc[0]).date(),
             "promoter_pct": g["promoter_pct"].iloc[0]}  # fmt: skip
        for col in ("fii_pct", "dii_pct", "mf_pct"):
            v = g.dropna(subset=[col])
            if len(v) and pd.Timestamp(v["period_end"].iloc[0]).date() == r["period_end"]:
                r[col] = float(v[col].iloc[0])
                r[col.replace("_pct", "_chg")] = (
                    float(v[col].iloc[0] - v[col].iloc[1]) if len(v) > 1 else None
                )
        rows[sym] = r
    return pd.DataFrame.from_dict(rows, orient="index").reindex(symbols)


def _news_frame(news: pd.DataFrame, px: pd.DataFrame, bench: pd.Series, market: str,
                symbols: pd.Index) -> pd.DataFrame:  # fmt: skip
    """Volume-weighted excess return on the sessions that reacted to each stock's news."""
    if news.empty or px.empty:
        return pd.DataFrame(index=symbols, columns=["news_count", "news_reaction"])
    close_t = dt.time(15, 30) if market == "IN" else dt.time(16, 0)
    tz = "Asia/Kolkata" if market == "IN" else "America/New_York"
    br = bench.pct_change()
    rows = {}
    for sym, g in news.groupby("symbol"):
        s = px.loc[px["symbol"] == sym].set_index("trade_date")
        if s.empty:
            continue
        vr = s["volume"] / s["volume"].shift().rolling(20, min_periods=10).mean()
        days = set()
        for t in pd.to_datetime(g["published_at"], utc=True).dt.tz_convert(tz):
            d = pd.Timestamp(t.date()) + (
                pd.Timedelta(days=1) if t.time() >= close_t else pd.Timedelta(0)
            )
            i = s.index.searchsorted(d)
            if i < len(s):
                days.add(s.index[i])
        ex, w = [], []
        for d in days:
            e = s.at[d, "ret"] - (br.get(d, 0) if pd.notna(br.get(d, np.nan)) else 0)
            if pd.notna(e):
                ex.append(e)
                w.append(min(3.0, float(vr.get(d, 1) or 1)) if pd.notna(vr.get(d, np.nan)) else 1.0)
        rows[sym] = {
            "news_count": len(g),
            "news_reaction": float(np.average(ex, weights=w)) if ex else None,
        }
    return pd.DataFrame.from_dict(rows, orient="index").reindex(symbols)


def combine(sc: pd.DataFrame, wv: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Total marks and coverage from component scores (rows: stocks) and weights.

    Total = weighted average of the components a stock has data for, minus the deductions: a
    deduct component scored d (0-100) takes d/100 x its weight share of the total weight off.
    Coverage = share of the required components' weight that has data (optional parts such as
    "day before an event" exist for few stocks on any day and don't count against it)."""
    ded = [k for k in sc.columns if k in DEDUCT]
    pos = [k for k in sc.columns if k not in DEDUCT]
    have = sc[pos].notna()
    wp = wv[pos]
    base = (sc[pos].fillna(0) * wp).sum(axis=1) / (have * wp).sum(axis=1).replace(0, np.nan)
    if ded and wp.sum() > 0:
        penalty = (sc[ded].fillna(0) * wv[ded]).sum(axis=1) / wp.sum()
        base = (base - penalty).clip(lower=0, upper=100)
    req = [k for k in pos if k not in OPTIONAL and wv[k] > 0] or [k for k in pos if wv[k] > 0]
    coverage = (
        (have[req] * wv[req]).sum(axis=1) / wv[req].sum() if req else pd.Series(0.0, index=sc.index)
    )
    return base, coverage


def score(inp: dict, w: dict[str, float] | None = None) -> pd.DataFrame:
    """One row per liquid stock: total marks, rank, coverage and every component."""
    market, as_of, px = inp["market"], inp["as_of"], inp["px"]
    w = w or weights(market)
    # inp may carry the price grid already pivoted (date x symbol), as the evaluator does
    wide, deliv = inp.get("wide"), inp.get("deliv")
    if wide is None:
        if px.empty:
            return pd.DataFrame()
        wide = px.pivot_table(index="trade_date", columns="symbol", values="adj_close").sort_index()
        deliv = (px.pivot_table(index="trade_date", columns="symbol", values="deliv_pct").reindex(wide.index)
                 if "deliv_pct" in px else None)  # fmt: skip
    if wide.empty:
        return pd.DataFrame()
    syms = wide.columns
    f = price_features(wide, len(wide) - 1, deliv)
    snap_ind = inp["snap"].drop_duplicates("symbol").set_index("symbol")["inst_industry"]
    groups = _groups(inp["fund"], syms, market, snap_ind)
    fund = inp["fund"].set_index("symbol").reindex(syms)
    res = _results_frame(inp["res"], syms, as_of)
    hold = _holdings_frame(inp["shp"], syms, as_of) if market == "IN" else pd.DataFrame(index=syms)
    news = _news_frame(inp["news"], px, inp["bench"], market, syms)
    npts = news_sentiment.points(inp["news"], as_of, syms, market)
    evf = events.pre_event(inp.get("events"), wide, as_of, syms)

    # P/E today from trailing EPS and today's price; losses get no valuation marks
    # Trailing EPS from the company's last four filed quarters when we have them (current as
    # soon as a result is filed, and the quote page then only needs a monthly refresh); else
    # the EPS implied by the quote page's P/E.
    eps = ttm_eps_from_results(inp["res"], syms)
    eps = eps.where(eps.notna(), fund["eps_ttm"].astype(float))
    pe_given = fund["pe"].astype(float)
    # still nothing (no four quarters, no quote-page P/E): estimate from the quarters we have
    est = eps.isna() & pe_given.isna()
    eps = eps.where(~est, annualised_eps_from_results(inp["res"], syms, as_of))
    pe_now = f["close"] / eps.where(eps > 0)
    pe_now = pe_now.where(eps.notna() | pe_given.isna(), pe_given)
    pe_est = est & eps.notna()
    loss = eps.notna() & (eps <= 0)
    # a typed-in P/E fills in only where the stock has none of its own (and isn't loss-making)
    man = inp.get("manual_pe")
    manual = pd.Series(False, index=syms)
    if man is not None and len(man):
        mp = man.drop_duplicates("symbol").set_index("symbol")["pe"].astype(float).reindex(syms)
        manual = pe_now.isna() & ~loss & mp.notna()
        pe_now = pe_now.where(~manual, mp)
    val = peer_pct(1 / pe_now, groups)
    val[loss] = 0.0

    comps = {"valuation": val}
    if market == "IN":
        comps["fii"] = pct(hold.get("fii_chg", pd.Series(index=syms, dtype=float)).astype(float))
        comps["dii"] = pct(hold.get("dii_chg", pd.Series(index=syms, dtype=float)).astype(float))
        comps["delivery"] = pct(f.get("deliv_trend", pd.Series(index=syms, dtype=float)))
    gr = res.get("growth", pd.Series(index=syms, dtype=float)).astype(float)
    comps["results"] = 0.5 * pct(gr) + 0.5 * peer_pct(gr, groups)
    mg = res.get("margin", pd.Series(index=syms, dtype=float)).astype(float)
    comps["quality"] = 0.5 * pct(mg) + 0.5 * peer_pct(mg, groups)
    comps["momentum"] = pct(f["momentum"])
    comps["near_high"] = pct(f["near_high"])
    comps["low_vol"] = pct(-f["vol_1y"])
    cb, eps_by = {}, {}
    for s in syms:
        p = wide[s].dropna().to_numpy()
        if len(p) < 60:
            continue
        v, seen = comeback_at(p, episodes(p), len(p) - 1)
        dates = wide[s].dropna().index
        cb[s] = v
        eps_by[s] = [{**e, "peak_date": dates[e["peak_i"]].date().isoformat(),
                      "trough_date": dates[e["trough_i"]].date().isoformat(),
                      "recover_date": dates[e["recover_i"]].date().isoformat() if e["recover_i"] is not None else None}
                     for e in seen]  # fmt: skip
    cbv = pd.Series(cb, dtype=float).reindex(syms)
    comps["comeback"] = pct(cbv)
    comps["news"] = pct(news["news_reaction"].astype(float))
    comps["news_pos"] = pct(news_sentiment.goodness_points(npts["news_pos_pts"]))
    comps["news_neg"] = news_sentiment.badness(npts["news_neg_pts"], len(inp["news"]) > 0)
    comps["pre_event"] = pct(evf["pre_event_avg"])
    bank = _bank_frame(inp["res"], syms, as_of)
    comps["bank"] = _bank_score(bank)

    comps = {k: v for k, v in comps.items() if k in w}
    sc = pd.DataFrame(comps).reindex(syms)
    wv = pd.Series(w)[sc.columns].astype(float)
    total, coverage = combine(sc, wv)
    out = pd.DataFrame({"symbol": syms, "total": total.round(1), "coverage": coverage.round(3)})
    out["eligible"] = out["coverage"] >= ELIGIBLE_COVERAGE
    out = out.sort_values(["eligible", "total"], ascending=False, na_position="last")
    out["rank"] = np.arange(1, len(out) + 1)
    out = out.set_index("symbol")
    snap = inp["snap"].drop_duplicates("symbol").set_index("symbol")
    details = {}
    for s in out.index:
        d = {"close": f.at[s, "close"], "ret_1m": f.at[s, "ret_1m"], "peer_group": groups.get(s),
             "pe": pe_now.get(s), "pe_estimated": bool(pe_est.get(s, False)),
             "pe_manual": bool(manual.get(s, False)), "loss_making": bool(loss.get(s, False)),
             "momentum": f.at[s, "momentum"], "near_high": f.at[s, "near_high"],
             "vol_1y": f.at[s, "vol_1y"], "comeback": cbv.get(s), "episodes": eps_by.get(s, [])}  # fmt: skip
        if "deliv_trend" in f:
            d["deliv_trend"] = f.at[s, "deliv_trend"]
        for frame_ in (res, hold, news, npts, evf, bank):
            if s in frame_.index:
                d.update({k: v for k, v in frame_.loc[s].items()})
        details[s] = d
    out["instrument_id"] = snap["instrument_id"].reindex(out.index)
    out["name"] = snap["name"].reindex(out.index)
    out["scores"] = [{k: (None if pd.isna(sc.at[s, k]) else round(float(sc.at[s, k]), 1)) for k in sc.columns}
                     for s in out.index]  # fmt: skip
    out["detail"] = [details[s] for s in out.index]
    out.attrs.update({"market": market, "as_of": as_of, "weights": w})
    return out.reset_index()


def peer_table(inp: dict, ranked: pd.DataFrame, symbol: str) -> list[dict]:
    """The stock's peer group with P/E, growth and marks, for the Stock page."""
    row = ranked.loc[ranked["symbol"] == symbol]
    if row.empty:
        return []
    grp = row["detail"].iloc[0]["peer_group"]
    peers = ranked.loc[ranked["detail"].map(lambda d: d.get("peer_group") == grp)]
    return [{"symbol": r.symbol, "name": r.name, "total": r.total, "rank": int(r.rank),
             "pe": r.detail.get("pe"), "growth": r.detail.get("growth"), "margin": r.detail.get("margin"),
             "ret_1m": r.detail.get("ret_1m")} for r in peers.head(30).itertuples()]  # fmt: skip


# ------------------------------------------------------------------ validation
def backtest(px: pd.DataFrame, w: dict[str, float], horizon: int = 21, top: int = 10,
             reps: int = 300, seed: int = 0) -> dict:  # fmt: skip
    """Monthly walk-forward test of the price-based components (the ones with history):
    each month, score the liquid universe with data up to that day, hold the top 10 for
    `horizon` sessions, and compare with the universe and with random picks."""
    wp = {k: v for k, v in w.items() if k in PRICE_ONLY and v > 0}
    if not wp or px.empty:
        return {"ok": False, "reason": "no price-based components with weight"}
    wide = px.pivot_table(
        index="trade_date", columns="instrument_id", values="adj_close"
    ).sort_index()
    member = px.pivot_table(index="trade_date", columns="instrument_id", values="in_universe",
                            aggfunc="max").reindex(wide.index).fillna(False).astype(bool)  # fmt: skip
    deliv = (px.pivot_table(index="trade_date", columns="instrument_id", values="deliv_pct").reindex(wide.index)
             if "deliv_pct" in px and "delivery" in wp else None)  # fmt: skip
    prepared = {c: prepare(wide[c].to_numpy(dtype=float)) for c in wide.columns}
    start = 300
    dates, top_ex, dec_ex, rand = [], [], [], []
    rng = np.random.default_rng(seed)
    for t in range(start, len(wide) - horizon, horizon):
        elig = member.iloc[t] & wide.iloc[t].notna() & wide.iloc[t + horizon].notna()
        ids = elig[elig].index
        if len(ids) < top * 3:
            continue
        f = price_features(wide[ids], t, deliv[ids] if deliv is not None else None)
        comps = {"momentum": pct(f["momentum"]), "near_high": pct(f["near_high"]),
                 "low_vol": pct(-f["vol_1y"])}  # fmt: skip
        if deliv is not None:
            comps["delivery"] = pct(f["deliv_trend"])
        if "comeback" in wp:
            comps["comeback"] = pct(pd.Series(
                {c: comeback_at(prepared[c][0], prepared[c][2], t, prepared[c][1])[0] for c in ids},
                dtype=float))  # fmt: skip
        sc = pd.DataFrame({k: v for k, v in comps.items() if k in wp})
        wv = pd.Series(wp)[sc.columns]
        total = (sc.fillna(0) * wv).sum(axis=1) / (sc.notna() * wv).sum(axis=1).replace(0, np.nan)
        fwd = (wide.iloc[t + horizon][ids] / wide.iloc[t][ids] - 1).clip(-0.9, 2.0)
        ex = fwd - fwd.mean()
        best = total.dropna().sort_values(ascending=False)
        if len(best) < top:
            continue
        dates.append(wide.index[t])
        top_ex.append(float(ex[best.index[:top]].mean()))
        dec_ex.append(float(ex[best.index[: max(top, len(best) // 10)]].mean()))
        rand.append(
            [float(ex.iloc[rng.choice(len(ex), top, replace=False)].mean()) for _ in range(reps)]
        )
    if len(dates) < 12:
        return {"ok": False, "reason": f"only {len(dates)} monthly test dates; needs 12+"}
    rand = np.array(rand)  # dates x reps
    band = np.percentile(rand.mean(axis=0), [2.5, 97.5])
    avg = float(np.mean(top_ex))
    years = (
        pd.Series(top_ex, index=pd.DatetimeIndex(dates))
        .groupby(lambda d: d.year)
        .agg(["mean", "count"])
    )
    return {
        "ok": True, "months": len(dates), "from": dates[0].date().isoformat(), "to": dates[-1].date().isoformat(),
        "components": list(wp), "horizon": horizon, "top": top,
        "top_excess": avg, "decile_excess": float(np.mean(dec_ex)),
        "hit_rate": float(np.mean(np.array(top_ex) > 0)), "band": [float(band[0]), float(band[1])],
        "verdict": "outside" if not band[0] <= avg <= band[1] else "inside",
        "by_year": [{"year": int(y), "excess": float(r["mean"]), "months": int(r["count"])} for y, r in years.iterrows()],
        "series": [[d.date().isoformat(), x] for d, x in zip(dates, top_ex, strict=True)],
    }  # fmt: skip
