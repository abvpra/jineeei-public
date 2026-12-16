"""World markets maths for the Markets page: chart views, correlations (same date vs aligned), rolling correlation, decoupling.

A close is an INSTANT (stored with the series: local date + close time in its zone). Everything that pairs two markets is done
on instants, never on calendar dates alone:

  * "same date"  pairs an Indian day with the other market's session of the SAME calendar date. A US session closes at 01:30 IST
    (US summer time) or 02:30 IST (winter) the next morning, after India has closed, so this pairs India with a day it cannot have reacted to.
  * "aligned"    puts every return on the Indian session whose window it falls into: the window of Indian day d runs from the close
    of day d-1 (15:30 IST) to the close of day d. The US session of d-1 closes at 01:30 / 02:30 IST on d, inside that window, so it lands
    on d; Nikkei's close of day d (12:00 IST) lands on d too; the US session of day d lands on d+1. A day a market did not trade
    is EMPTY, never a zero return (a holiday stays a gap; a return across a holiday spans both days).

Frames: {series key: DataFrame indexed by session date with columns open, close, close_at (UTC)}.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..collectors import world as collector
from . import data


def iso(d) -> str:
    """A date as YYYY-MM-DD whatever it is (date, Timestamp, numpy datetime): the page parses exactly this."""
    return pd.Timestamp(d).date().isoformat()


RANGE_DAYS = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "3Y": 1096, "5Y": 1827, "10Y": 3653}
HOME = "nifty50"  # the Indian calendar every "aligned" number is laid on
SAME_NOTE = (
    "Same date pairs each Indian day with the other market's session of the same calendar date. The US closes at 01:30 IST the next "
    "morning in US summer time and 02:30 IST in winter, after India has shut, so the same-date pairing sets India against a US day it "
    "could not have reacted to. Aligned pairs each Indian day with the sessions that had already finished when India traded: the previous "
    "US session, that morning's Asia. A day a market was shut is left empty, never counted as a zero return."
)


# ----------------------------------------------------------------------------- loading
def meta() -> dict[str, dict]:
    return {s["key"]: s for s in collector.load_config()["series"]}


def load(
    rconn, keys: list[str] | None = None, start: dt.date | None = None
) -> dict[str, pd.DataFrame]:
    sql = "SELECT series, trade_date, open, close, close_at, source FROM world_daily"
    where, params = [], []
    if keys:
        where.append("series = ANY(%s)")
        params.append(list(keys))
    if start:
        where.append("trade_date >= %s")
        params.append(start)
    df = data.query(
        sql + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY series, trade_date",
        params or None,
        rconn,
    )
    out: dict[str, pd.DataFrame] = {}
    for k, g in df.groupby("series"):
        g = g.drop(columns="series").set_index("trade_date")
        g["close_at"] = pd.to_datetime(g["close_at"], utc=True)
        g[["open", "close"]] = g[["open", "close"]].astype(float)
        out[k] = g[~g.index.duplicated(keep="last")].sort_index()
    return out


def is_diff(kind: str) -> bool:
    return kind == "yield"


def own_returns(close: pd.Series, kind: str) -> pd.Series:
    """Change between a series' own consecutive readings: % for levels, percentage points for yields. The first is empty."""
    return close.diff() if is_diff(kind) else close.pct_change()


def _period_key(idx, freq: str) -> pd.Series:
    d = pd.to_datetime(pd.Index(idx))
    if freq == "daily":
        return pd.Series(d, index=idx)
    if freq == "weekly":
        iso = d.isocalendar()
        return pd.Series(
            [f"{y}-{w:02d}" for y, w in zip(iso["year"], iso["week"], strict=True)], index=idx
        )
    return pd.Series([f"{y}-{m:02d}" for y, m in zip(d.year, d.month, strict=True)], index=idx)


# ----------------------------------------------------------------------------- the Indian calendar and alignment
def home_closes(frames: dict, home: str = HOME) -> pd.Series:
    """Instants of every Indian session close (index = session date)."""
    if home not in frames or frames[home].empty:
        raise ValueError(f"{home} has no stored closes yet")
    return frames[home]["close_at"]


def aligned_returns(frames: dict, kinds: dict, keys: list[str], home: str = HOME) -> pd.DataFrame:
    """One row per Indian session, one column per series: the return that FINISHED inside that session's window (see module doc).

    Returns across consecutive readings of the series are compounded (or, for yields, summed) when several fall in one window; a window
    with none is NaN. Readings after the last Indian close are not on any Indian day yet and are left out."""
    hc = home_closes(frames, home)
    edges = hc.to_numpy(dtype="datetime64[ns]")
    out = pd.DataFrame(index=hc.index, columns=list(keys), dtype=float)
    for k in keys:
        f = frames.get(k)
        if f is None or f.empty:
            continue
        r = own_returns(f["close"], kinds[k]).dropna()
        if r.empty:
            continue
        t = f.loc[r.index, "close_at"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(edges, t, side="left")  # first Indian close at or after this reading
        ok = pos < len(edges)
        g = pd.Series(r.to_numpy()[ok], index=hc.index[pos[ok]])
        out[k] = (
            g.groupby(level=0).apply(lambda x: float(np.prod(1 + x) - 1))
            if not is_diff(kinds[k])
            else g.groupby(level=0).sum()
        ).reindex(hc.index)
    return out


def aligned_levels(frames: dict, keys: list[str], home: str = HOME) -> pd.DataFrame:
    """Each series' last level that had happened by the close of every Indian session (forward-filled across its own holidays)."""
    hc = home_closes(frames, home)
    left = pd.DataFrame({"t": hc.to_numpy(), "date": hc.index}).sort_values("t")
    out = pd.DataFrame(index=hc.index, columns=list(keys), dtype=float)
    for k in keys:
        f = frames.get(k)
        if f is None or f.empty:
            continue
        right = pd.DataFrame(
            {"t": f["close_at"].to_numpy(), "v": f["close"].to_numpy()}
        ).sort_values("t")
        m = pd.merge_asof(left, right, on="t", direction="backward")
        out[k] = pd.Series(m["v"].to_numpy(), index=pd.Index(m["date"]))
    return out


def _levels_to_returns(levels: pd.DataFrame, kinds: dict, freq: str) -> pd.DataFrame:
    """Daily levels -> returns over each week / month (the level on the period's last row), or per row for daily."""
    if freq == "daily":
        lv = levels
    else:
        pk = _period_key(levels.index, freq)
        last = levels.groupby(pk.to_numpy()).tail(1)
        lv = last.copy()
    out = pd.DataFrame(index=lv.index)
    for c in lv.columns:
        s = lv[c]
        out[c] = s.diff() if is_diff(kinds[c]) else s.pct_change(fill_method=None)
    return out


def aligned_period_returns(frames: dict, kinds: dict, keys: list[str], freq: str) -> pd.DataFrame:
    if freq == "daily":
        return aligned_returns(frames, kinds, keys)
    return _levels_to_returns(aligned_levels(frames, keys), kinds, freq)


def pair_same_date(frames: dict, kinds: dict, a: str, b: str, freq: str) -> pd.DataFrame:
    """Returns of a and b over the SAME dates only (both shut on a date: the date is dropped, both changes then span it)."""
    fa, fb = frames.get(a), frames.get(b)
    if fa is None or fb is None or fa.empty or fb.empty:
        return pd.DataFrame(columns=[a, b], dtype=float)
    lv = {}
    for k, f in ((a, fa), (b, fb)):
        s = f["close"]
        pk = _period_key(s.index, freq)
        lv[k] = (
            s.groupby(pk.to_numpy()).tail(1).set_axis(pk.groupby(pk.to_numpy()).tail(1).to_numpy())
        )
    j = pd.concat([lv[a].rename(a), lv[b].rename(b)], axis=1, join="inner").sort_index()
    out = pd.DataFrame(index=j.index)
    for k in (a, b):
        out[k] = j[k].diff() if is_diff(kinds[k]) else j[k].pct_change()
    # the date label of weekly / monthly rows is the period; keep a real date for the window cut
    last_date = {}
    for k, f in ((a, fa), (b, fb)):
        pk = _period_key(f.index, freq)
        last_date[k] = (
            pd.Series(pd.to_datetime(pd.Index(f.index)), index=pk.to_numpy()).groupby(level=0).max()
        )
    out["date"] = [max(last_date[a].get(i, pd.NaT), last_date[b].get(i, pd.NaT)) for i in out.index]
    return out


def _window_start(end: dt.date, window: str) -> dt.date:
    return end - dt.timedelta(days=RANGE_DAYS[window])


def _corr(x: pd.Series, y: pd.Series, min_n: int) -> tuple[float | None, int]:
    ok = x.notna() & y.notna()
    n = int(ok.sum())
    if n < min_n or x[ok].std() == 0 or y[ok].std() == 0:
        return None, n
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), n


def correlation_matrix(
    frames: dict,
    kinds: dict,
    keys: list[str],
    window: str = "1Y",
    freq: str = "daily",
    min_n: int | None = None,
) -> dict:
    """Both matrices for the chosen series, window and frequency: same date and aligned (+ their difference)."""
    keys = [k for k in keys if k in frames and not frames[k].empty]
    ends = [frames[k].index.max() for k in keys]
    if not keys or HOME not in frames:
        return {"keys": keys, "same": [], "aligned": [], "note": SAME_NOTE}
    end = max(ends)
    start = _window_start(end, window)
    min_n = min_n or {"daily": 30, "weekly": 12, "monthly": 6}[freq]
    ar = aligned_period_returns(frames, kinds, keys, freq)
    ar = ar[ar.index >= start]
    n = len(keys)
    same = [[None] * n for _ in range(n)]
    ali = [[None] * n for _ in range(n)]
    cnt_s = [[0] * n for _ in range(n)]
    cnt_a = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                same[i][j] = ali[i][j] = 1.0
                continue
            if j < i:
                same[i][j], cnt_s[i][j] = same[j][i], cnt_s[j][i]
                ali[i][j], cnt_a[i][j] = ali[j][i], cnt_a[j][i]
                continue
            p = pair_same_date(frames, kinds, keys[i], keys[j], freq)
            p = p[p["date"] >= pd.Timestamp(start)] if len(p) else p
            same[i][j], cnt_s[i][j] = _corr(p[keys[i]], p[keys[j]], min_n) if len(p) else (None, 0)
            ali[i][j], cnt_a[i][j] = _corr(ar[keys[i]], ar[keys[j]], min_n)
    return {"keys": keys, "freq": freq, "window": window, "start": iso(start), "end": iso(end), "same": same, "aligned": ali,
            "n_same": cnt_s, "n_aligned": cnt_a, "note": SAME_NOTE}  # fmt: skip


def _runs(dates: list, flag: np.ndarray) -> list[list[str]]:
    out, start = [], None
    for i, f in enumerate(flag):
        if f and start is None:
            start = i
        if (not f or i == len(flag) - 1) and start is not None:
            end = i if f else i - 1
            out.append([str(dates[start]), str(dates[end])])
            start = None
    return out


def rolling_correlation(frames: dict, kinds: dict, a: str, b: str, window: int = 60, min_periods: int = 40, span: str = "3Y", basis: str = "aligned",
                        us_drawdown: float = 0.10) -> dict:  # fmt: skip
    """Rolling correlation of two series over `window` readings with the regime it was measured in: VIX in its highest third
    (over everything stored) and S&P 500 more than `us_drawdown` below its previous high."""
    if basis == "aligned":
        r = aligned_returns(frames, kinds, [a, b])
    else:
        r = pair_same_date(frames, kinds, a, b, "daily").drop(columns="date")
        r.index = pd.to_datetime(pd.Index(r.index))
        r.index = r.index.date
    rc = r[a].rolling(window, min_periods=min_periods).corr(r[b])
    end = rc.dropna().index.max() if rc.notna().any() else None
    if end is None:
        return {
            "a": a,
            "b": b,
            "basis": basis,
            "dates": [],
            "corr": [],
            "shade": {"vix": [], "drawdown": []},
            "window": window,
        }
    start = _window_start(end, span)
    rc = rc[rc.index >= start]
    dates = [iso(d) for d in rc.index]
    shade = {"vix": [], "drawdown": []}
    stats: dict = {}
    lv = (
        aligned_levels(frames, ["vix", "spx"])
        if "vix" in frames or "spx" in frames
        else pd.DataFrame()
    )
    flags = {}
    if "vix" in lv and lv["vix"].notna().any():
        vix_hist = frames["vix"]["close"]
        cut = float(vix_hist.quantile(2 / 3))
        flags["vix"] = (lv["vix"].reindex(rc.index) >= cut).to_numpy()
        stats["vix_cut"] = cut
    if "spx" in frames and not frames["spx"].empty:
        sp = frames["spx"]["close"]
        dd = sp / sp.cummax() - 1
        ddl = pd.merge_asof(pd.DataFrame({"t": frames[HOME]["close_at"].reindex(rc.index).to_numpy(), "d": rc.index}).sort_values("t"),
                            pd.DataFrame({"t": frames["spx"]["close_at"].to_numpy(), "dd": dd.to_numpy()}).sort_values("t"), on="t", direction="backward")  # fmt: skip
        flags["drawdown"] = ddl["dd"].to_numpy() < -us_drawdown
    for k, f in flags.items():
        shade[k] = _runs(dates, f)
        v = rc.to_numpy()
        ok = np.isfinite(v)
        stats[f"{k}_mean_in"] = float(np.nanmean(v[ok & f])) if (ok & f).any() else None
        stats[f"{k}_mean_out"] = float(np.nanmean(v[ok & ~f])) if (ok & ~f).any() else None
    cur = rc.dropna()
    return {"a": a, "b": b, "basis": basis, "window": window, "dates": dates, "corr": [None if not np.isfinite(v) else float(v) for v in rc.to_numpy()],
            "shade": shade, "stats": stats, "latest": None if cur.empty else {"date": iso(cur.index[-1]), "corr": float(cur.iloc[-1])}}  # fmt: skip


# ----------------------------------------------------------------------------- decoupling
def decoupling(frames: dict, kinds: dict, flows: pd.DataFrame | None, a: str = "nifty50", b: str = "spx", months: tuple[int, ...] = (1, 3),
               min_move: float = 0.01, min_coverage: float = 0.8) -> dict:  # fmt: skip
    """Calendar months (1M) and quarters (3M), laid on the Indian clock, in which a and b moved in opposite directions (each by at least
    `min_move`), with the FII / DII net flow in the window and how much of the window has a stored flow figure."""
    lv = aligned_levels(frames, [a, b])
    if lv.empty or lv[a].isna().all() or lv[b].isna().all():
        return {"a": a, "b": b, "windows": {}, "note": "no data"}
    idx = pd.to_datetime(pd.Index(lv.index))
    if flows is not None and len(flows):  # the database gives a datetime index, tests a date one: compare like with like
        flows = flows.copy()
        flows.index = pd.to_datetime(pd.Index(flows.index))
    out: dict = {}
    for m in months:
        grp = (idx.year * 12 + (idx.month - 1)) // m
        last = lv.groupby(grp).tail(1)
        rows = []
        prev = None
        for d, r in last.iterrows():
            if (
                prev is not None
                and np.isfinite(r[a])
                and np.isfinite(r[b])
                and np.isfinite(prev[1][a])
                and np.isfinite(prev[1][b])
            ):
                ra, rb = r[a] / prev[1][a] - 1, r[b] / prev[1][b] - 1
                rows.append({"start": iso(prev[0]), "end": iso(d), "ret_a": float(ra), "ret_b": float(rb), "sessions": int(((lv.index > prev[0]) & (lv.index <= d)).sum()),
                             "opposite": bool(np.sign(ra) != np.sign(rb) and min(abs(ra), abs(rb)) >= min_move)})  # fmt: skip
            prev = (d, r)
        for w in rows:
            w["fii_net_cr"] = w["dii_net_cr"] = None
            w["flow_coverage"] = 0.0
            if flows is not None and len(flows):
                fl = flows[(flows.index > pd.Timestamp(w["start"])) & (flows.index <= pd.Timestamp(w["end"]))]
                cov = float(fl.notna().any(axis=1).sum() / w["sessions"]) if w["sessions"] else 0.0
                w["flow_coverage"] = cov
                if cov >= min_coverage:
                    for col, k in (("FII", "fii_net_cr"), ("DII", "dii_net_cr")):
                        if col in fl:
                            w[k] = float(fl[col].sum())
        opp = [w for w in rows if w["opposite"]]
        cov_opp = [w for w in opp if w["fii_net_cr"] is not None]
        cov_rest = [w for w in rows if not w["opposite"] and w["fii_net_cr"] is not None]
        out[f"{m}M"] = {"windows": len(rows), "opposite": len(opp), "share": (len(opp) / len(rows)) if rows else None, "rows": list(reversed(opp)),
                        "fii_mean_opposite": float(np.mean([w["fii_net_cr"] for w in cov_opp])) if cov_opp else None,
                        "fii_mean_other": float(np.mean([w["fii_net_cr"] for w in cov_rest])) if cov_rest else None,
                        "flow_windows": len(cov_opp) + len(cov_rest)}  # fmt: skip
    return {"a": a, "b": b, "min_move": min_move, "windows": out,
            "note": "FII / DII history exists only from the first day the collector ran (NSE publishes the latest day only), so most older windows show no flow."}  # fmt: skip


# ----------------------------------------------------------------------------- chart
def chart(frames: dict, kinds: dict, keys: list[str], rng: str = "1Y", view: str = "rebased", num: str | None = None, den: str | None = None,
          log: bool = False, ratio_rebase: bool = False, stale_days: int = 5) -> dict:  # fmt: skip
    """Series for the Markets chart. `values` are what is drawn; `raw` and `chg` (change on the day against the series' own previous
    reading) go in the tooltip. A date a series has no reading for stays None (a gap) in every view."""
    names = list(dict.fromkeys(keys if view != "ratio" else [num, den]))
    names = [k for k in names if k and k in frames and not frames[k].empty]
    if not names:
        return {"view": view, "dates": [], "series": [], "range": rng}
    end = max(frames[k].index.max() for k in names)
    start = end - dt.timedelta(days=RANGE_DAYS[rng])
    dates = sorted({d for k in names for d in frames[k].index if start <= d <= end})
    series = []
    raw: dict[str, pd.Series] = {}
    chg: dict[str, pd.Series] = {}
    for k in names:
        c = frames[k]["close"]
        ch = own_returns(c, kinds[k])
        raw[k] = c.reindex(dates)
        chg[k] = ch.reindex(dates)
    note = None
    if view == "ratio":
        if not (num and den and num in raw and den in raw):
            return {
                "view": view,
                "dates": [],
                "series": [],
                "range": rng,
                "note": "Pick two series.",
            }
        both = raw[num].notna() & raw[den].notna()
        ratio = (raw[num] / raw[den]).where(both)
        if ratio_rebase:
            first = ratio.dropna()
            ratio = ratio / first.iloc[0] * 100 if len(first) else ratio
        rj = pd.concat(
            [frames[num]["close"].rename("n"), frames[den]["close"].rename("d")],
            axis=1,
            join="inner",
        )
        rr = (rj["n"] / rj["d"]).pct_change().reindex(dates)
        series.append({"key": f"{num}/{den}", "name": f"{name_of(num)} / {name_of(den)}", "values": _l(ratio), "raw": _l((raw[num] / raw[den]).where(both)),
                       "chg": _l(rr.where(both)), "kind": "ratio"})  # fmt: skip
        series[0]["tip"] = [
            {"name": name_of(k), "raw": _l(raw[k]), "chg": _l(chg[k])} for k in (num, den)
        ]
        base_date = None
    else:
        common = [d for d in dates if all(np.isfinite(raw[k].get(d, np.nan)) for k in names)]
        base_date = common[0] if common else None
        for k in names:
            r = raw[k]
            b = (
                r.get(base_date)
                if base_date is not None
                else (r.dropna().iloc[0] if r.notna().any() else np.nan)
            )
            if view == "rebased":
                v = r / b * 100
            else:  # pct
                v = (r - b) if is_diff(kinds[k]) else (r / b - 1) * 100
            last = frames[k].index.max()
            series.append({"key": k, "name": name_of(k), "values": _l(v), "raw": _l(r), "chg": _l(chg[k]), "kind": kinds[k],
                           "unit": "pp" if (view == "pct" and is_diff(kinds[k])) else ("%" if view == "pct" else "index"),
                           "last": str(last), "stale": (end - last).days > stale_days})  # fmt: skip
    if log and view == "pct":
        log, note = False, "A log scale needs positive values: use Rebased or Ratio."
    return {"view": view, "range": rng, "dates": [iso(d) for d in dates], "series": series, "log": bool(log), "base_date": iso(base_date) if base_date is not None else None,
            "start": iso(dates[0]) if dates else None, "end": iso(end), "note": note}  # fmt: skip


_NAMES: dict[str, str] = {}


def name_of(k: str) -> str:
    if not _NAMES:
        _NAMES.update({s["key"]: s["name"] for s in collector.load_config()["series"]})
    return _NAMES.get(k, k)


def _l(s: pd.Series) -> list:
    return [None if not np.isfinite(v) else float(v) for v in s.to_numpy(dtype=float)]
