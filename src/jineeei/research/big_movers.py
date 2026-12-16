"""Big-movers study (ML brain plan, Step 2a-1): how big is the "stocks that gain 10% in a few sessions" problem and
how much of it could a model ever catch?

A **big move** is seen from a *signal day* t: a close in the next 3 sessions (t+1..t+3) is at least +10% above the
signal day's close (the owner's "10%+ within 2-3 sessions"; 2 and 5 sessions are reported too). A move lights up
several consecutive signal days; it counts once (an *episode*), at the last of them: the session just before the
move starts, which is what the entry day's gap / circuit test needs.

The trade we could actually make is the paper test's: buy at the NEXT session's open, then daily closes, +10% target,
-4% stop (`features.touch`, the same labels as `labels_daily.touch10_5 / touch10_10`). A pure gap is therefore a big
move we can't catch: the open already holds it.

Kinds, for each episode (first match wins):
  circuit-locked  India: the entry day opened at its high, closed at its high and gapped up at least 4.5% -
                  a stock sitting on the upper circuit, so the next open can't be bought
  gap             the entry day's open is 5%+ above the signal close (news, usually; the signal-day close
                  gave no warning)
  gradual         everything else: the move built over the sessions

Reported (JSON `~/reports/big-movers-{IN,US}.json` and printed tables):
  1. base rate per stock-day of the liquid universe (IN_LIQ / US_LIQ): next-open entry touching +10% before -4% within
     5 and 10 sessions (`labels_daily`), a close 10% above the signal close within 2 / 3 / 5 sessions; by year and by
     regime (index above / below its 200-day average, VIX percentile third); per week
  2. the kinds: share, how a next-open entry did, news / filing near the signal day
  3. coverage: episodes inside the liquid universe vs outside it (when prices outside are stored), turnover bands
  4. what preceded the movers: each `features_daily` / `regime_daily` column, signal-day percentile of movers vs the
     other liquid stocks of the same days (a lead list for the model, not rules)
  5. the verdict: catchable share = gradual episodes inside a tradable universe that weren't circuit-locked
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import data, features

KINDS = ("circuit-locked", "gap", "gradual")
BANDS = {
    "IN": [(0, 0.5e7, "< 0.5 cr"), (0.5e7, 2e7, "0.5-2 cr"), (2e7, 5e7, "2-5 cr"), (5e7, 20e7, "5-20 cr"),
           (20e7, 100e7, "20-100 cr"), (100e7, np.inf, "> 100 cr")],
    "US": [(0, 1e6, "< $1M"), (1e6, 5e6, "$1-5M"), (5e6, 20e6, "$5-20M"), (20e6, 100e6, "$20-100M"),
           (100e6, 500e6, "$100-500M"), (500e6, np.inf, "> $500M")],
}  # fmt: skip
MIN_EPISODES = 30


@dataclass
class Params:
    target: float = 0.10
    stop: float = 0.04
    window: int = 3  # the main "within N sessions of the signal close"
    gap_min: float = 0.05
    lock_min: float = 0.045
    lock_tol: float = 0.0005  # open / close within this of the day's high
    news_sessions: int = 2
    min_turnover: float = 2e7  # IN_MOVER line (rupees); the wider "tradable" test for outside stocks
    min_history: int = 250
    top_features: int = 15


@dataclass
class Inputs:
    """Dates x instrument matrices (adjusted prices; raw traded value) and what to join on them."""

    market: str
    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    turnover: pd.DataFrame
    member: pd.DataFrame  # bool: in the liquid universe that day
    labels: pd.DataFrame | None = None  # labels_daily rows of the members (instrument_id, as_of, touch10_5, ...)
    features: pd.DataFrame | None = None  # features_daily rows of the members (instrument_id, as_of, ...)
    regime: pd.DataFrame | None = None  # regime_daily, indexed by as_of
    news: pd.DataFrame | None = None  # instrument_id, date (news and filing items)
    first: pd.Timestamp | None = None  # signal days from / to
    last: pd.Timestamp | None = None
    outside_stored: bool = True  # prices of stocks that were never in the liquid universe are stored
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ small array helpers
def _ahead(a: np.ndarray, j: int) -> np.ndarray:
    """a[t + j] on row t (NaN past the end)."""
    out = np.full(a.shape, np.nan)
    if j < len(a):
        out[: len(a) - j] = a[j:]
    return out


def _behind(a: np.ndarray, j: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    if j < len(a):
        out[j:] = a[: len(a) - j]
    return out


def _per1000(x) -> str:
    return f"{x:.1f}" if x is not None else "-"


def best_close(c: np.ndarray, k: int) -> np.ndarray:
    """Best close in the next k sessions relative to today's close; NaN while the window isn't complete."""
    mx = np.full(c.shape, np.nan)
    for j in range(1, k + 1):
        mx = np.fmax(mx, _ahead(c, j))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mx / c - 1
    if k:
        out[max(len(c) - k, 0) :] = np.nan
    return out


def _f(x):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, 5)


def _rate(x) -> float | None:
    x = pd.Series(x).dropna()
    return _f((x == 1).mean()) if len(x) else None


def _share(x) -> float | None:
    x = pd.Series(x).dropna()
    return _f(x.astype(float).mean()) if len(x) else None


# ------------------------------------------------------------------ the study
def _touch_arrays(inp: Inputs, need: np.ndarray, p: Params) -> dict[str, np.ndarray]:
    """Next-open +10% / -4% trade labels from prices for the (day, stock) cells in `need`, by `features.touch`."""
    c = inp.close.ffill(limit=features.FFILL_LIMIT).to_numpy(float)
    o = inp.open.to_numpy(float)
    T, N = c.shape
    out = {k: np.full((T, N), np.nan) for k in ("touch10_5", "touch10_10", "trade10_5", "trade10_10")}
    hmax = max(features.TOUCH_H)
    for t in np.flatnonzero(need.any(axis=1)):
        if t + 1 >= T:
            continue
        ids = np.flatnonzero(need[t])
        lab = features.touch(o[t + 1, ids], c[t + 1 : t + 1 + hmax, ids], T - (t + 1))
        for k, arr in out.items():
            arr[t, ids] = lab[k]
    return out


def _news_matrix(inp: Inputs, sessions: int) -> np.ndarray | None:
    if inp.news is None or inp.news.empty:
        return None
    idx = inp.close.index
    cols = {c: j for j, c in enumerate(inp.close.columns)}
    m = np.zeros(inp.close.shape, bool)
    d = pd.to_datetime(inp.news["date"]).to_numpy("datetime64[ns]")
    pos = np.searchsorted(idx.to_numpy("datetime64[ns]"), d)  # the session on or after the item
    for i, ps in zip(inp.news["instrument_id"].to_numpy(), pos, strict=True):
        j = cols.get(i)
        if j is not None and ps < len(idx):
            m[ps, j] = True
    out = m.copy()
    for s in range(1, sessions + 1):  # within +-sessions of the signal day
        out[:-s] |= m[s:]
        out[s:] |= m[:-s]
    return out


def _band(v: float, bands) -> str:
    for lo, hi, name in bands:
        if lo <= v < hi:
            return name
    return bands[-1][2]


def study(inp: Inputs, p: Params | None = None) -> dict:
    p = p or Params()
    mkt = inp.market
    close, idx, cols = inp.close, inp.close.index, inp.close.columns
    inp = Inputs(**{**inp.__dict__, **{k: getattr(inp, k).reindex(index=idx, columns=cols)
                                        for k in ("open", "high", "turnover")}})  # fmt: skip
    T, N = close.shape
    c = close.ffill(limit=features.FFILL_LIMIT).to_numpy(float)
    o, h = inp.open.to_numpy(float), inp.high.to_numpy(float)
    member = inp.member.reindex(index=idx, columns=cols).fillna(False).to_numpy(bool)
    valid_close = np.isfinite(close.to_numpy(float))
    sig = np.ones(T, bool)  # signal days inside the asked range
    if inp.first is not None:
        sig &= idx >= inp.first
    if inp.last is not None:
        sig &= idx <= inp.last
    sigm = sig[:, None]

    ret = {k: best_close(c, k) for k in (2, 3, 5)}
    big = {k: np.where(np.isfinite(r), r >= p.target, np.nan) for k, r in ret.items()}  # 1 / 0 / NaN
    bw = big[p.window] if p.window in big else np.where(np.isfinite(best_close(c, p.window)), best_close(c, p.window) >= p.target, np.nan)
    M = bw == 1
    nxt = _ahead(bw, 1)  # the next signal day: NaN while its window isn't complete
    E = M & (nxt == 0) & sigm & valid_close  # an episode is counted once, at the last signal day of its run

    # the entry day t+1
    open1, high1, close1 = _ahead(o, 1), _ahead(h, 1), _ahead(c, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = open1 / c - 1
        day1 = close1 / c - 1
        at_hi = (open1 >= high1 * (1 - p.lock_tol)) & (close1 >= high1 * (1 - p.lock_tol))
        ret5_before = c / _behind(c, 5) - 1
    locked = (gap >= p.lock_min) & at_hi if mkt == "IN" else np.zeros_like(E)
    kind = np.where(locked, 0, np.where(gap >= p.gap_min, 1, 2))

    need = (member & sigm & valid_close) | E
    tp = _touch_arrays(inp, need, p)

    turn20 = inp.turnover.rolling(20, min_periods=10).mean().to_numpy(float)
    hist_n = np.cumsum(valid_close, axis=0)
    news = _news_matrix(inp, p.news_sessions)

    # ---------------------------------------------------------------- 1. base rate (liquid stock-days)
    rows = np.argwhere(member & sigm & valid_close)
    tt, jj = rows[:, 0], rows[:, 1]
    md = pd.DataFrame({
        "as_of": idx[tt], "instrument_id": cols[jj].to_numpy(),
        "touch10_5": tp["touch10_5"][tt, jj], "touch10_10": tp["touch10_10"][tt, jj],
        "big2": big[2][tt, jj], "big3": big[3][tt, jj], "big5": big[5][tt, jj], "episode": E[tt, jj],
    })  # fmt: skip
    agree = None
    if inp.labels is not None and len(inp.labels):
        lab = inp.labels[["instrument_id", "as_of", "touch10_5", "touch10_10"]].copy()
        lab["as_of"] = pd.to_datetime(lab["as_of"])
        m = md.merge(lab, on=["instrument_id", "as_of"], how="left", suffixes=("", "_lab"))
        both = m["touch10_5"].notna() & m["touch10_5_lab"].notna()
        agree = _f((m.loc[both, "touch10_5"] == m.loc[both, "touch10_5_lab"]).mean()) if both.any() else None
        for k in ("touch10_5", "touch10_10"):  # the stored labels are the base rate where they exist
            md[k] = m[f"{k}_lab"].where(m[f"{k}_lab"].notna(), md[k]).to_numpy()
    md["year"] = md["as_of"].dt.year
    reg = None
    if inp.regime is not None and len(inp.regime):
        reg = inp.regime.copy()
        reg.index = pd.to_datetime(reg.index)
        trend = np.where(reg["idx_ma200"].isna(), "n/a", np.where(reg["idx_ma200"] > 0, "above 200d", "below 200d"))
        vp = reg["vix_pct252"]
        vix = np.where(vp.isna(), "n/a", np.where(vp < 1 / 3, "VIX low", np.where(vp < 2 / 3, "VIX mid", "VIX high")))
        md["trend"] = pd.Series(trend, index=reg.index).reindex(md["as_of"]).to_numpy()
        md["vix"] = pd.Series(vix, index=reg.index).reindex(md["as_of"]).to_numpy()

    def rates(g: pd.DataFrame) -> dict:
        return {"stock_days": len(g), "touch10_5": _rate(g["touch10_5"]), "touch10_10": _rate(g["touch10_10"]),
                "within2": _share(g["big2"]), "within3": _share(g["big3"]), "within5": _share(g["big5"]),
                "episodes": int(g["episode"].sum())}  # fmt: skip

    base = {"all": rates(md), "label_agreement": agree,
            "by_year": {int(y): rates(g) for y, g in md.groupby("year")}}  # fmt: skip
    if "trend" in md:
        base["by_trend"] = {k: rates(g) for k, g in md.groupby("trend")}
        base["by_vix"] = {k: rates(g) for k, g in md.groupby("vix")}
    wk = md.assign(week=md["as_of"].dt.to_period("W")).groupby("week")
    share_w = wk["touch10_5"].apply(lambda s: (s.dropna() == 1).mean() if s.notna().any() else np.nan).dropna()
    epi_w = wk["episode"].sum()
    base["per_week"] = {"weeks": len(share_w), "touch10_5_share_mean": _f(share_w.mean()),
                        "touch10_5_share_median": _f(share_w.median()), "touch10_5_share_p10": _f(share_w.quantile(0.1)),
                        "touch10_5_share_p90": _f(share_w.quantile(0.9)),
                        "episodes_per_week_mean": _f(epi_w.mean()), "episodes_per_week_min": _f(epi_w.min()),
                        "episodes_per_week_max": _f(epi_w.max())} if len(share_w) else {"weeks": 0}  # fmt: skip

    # ---------------------------------------------------------------- 2. the kinds
    er = np.argwhere(E)
    et, ej = er[:, 0], er[:, 1]
    ep = pd.DataFrame({
        "as_of": idx[et], "instrument_id": cols[ej].to_numpy(), "kind": np.array(KINDS)[kind[et, ej]],
        "inside": member[et, ej], "gap": gap[et, ej], "day1": day1[et, ej], "ret5_before": ret5_before[et, ej],
        "best": ret[p.window][et, ej] if p.window in ret else np.nan,
        "touch10_5": tp["touch10_5"][et, ej], "touch10_10": tp["touch10_10"][et, ej],
        "trade10_5": tp["trade10_5"][et, ej], "trade10_10": tp["trade10_10"][et, ej],
        "turn": turn20[et, ej], "hist": hist_n[et, ej],
        "news": news[et, ej] if news is not None else np.nan,
    })  # fmt: skip
    ep["tradable"] = ep["inside"] | ((ep["turn"] >= p.min_turnover) & (ep["hist"] >= p.min_history))
    n_ep = len(ep)
    kinds = []
    for k in KINDS:
        g = ep.loc[ep["kind"] == k]
        kinds.append({
            "kind": k, "episodes": len(g), "share": _f(len(g) / n_ep) if n_ep else None,
            "inside_share": _share(g["inside"]), "median_gap": _f(g["gap"].median()),
            "median_best_close": _f(g["best"].median()),
            "next_open_touch10_5": _rate(g["touch10_5"]), "next_open_touch10_10": _rate(g["touch10_10"]),
            "avg_trade10_5": _f(g["trade10_5"].mean()), "avg_trade10_10": _f(g["trade10_10"].mean()),
            "news_near": _share(g["news"]) if news is not None else None,
            "no_warning_share": _share(g["ret5_before"] < 0.05) if k == "gap" else None,
        })  # fmt: skip
    baseline_news = _share(news[member & sigm & valid_close]) if news is not None else None

    # ---------------------------------------------------------------- 3. coverage
    inside = ep.loc[ep["inside"]]
    outside = ep.loc[~ep["inside"]]
    days_in = int((member & sigm & valid_close).sum())
    days_out = int((~member & sigm & valid_close & np.isfinite(best_close(c, p.window))).sum())
    bands = BANDS[mkt]
    tb = ep.assign(band=[_band(v, bands) if np.isfinite(v) else "n/a" for v in ep["turn"]])
    cover = {
        "outside_prices_stored": bool(inp.outside_stored), "inside": len(inside), "outside": len(outside),
        "inside_share": _f(len(inside) / n_ep) if n_ep else None,
        "per_1000_stock_days_inside": _f(1000 * len(inside) / days_in) if days_in else None,
        "per_1000_stock_days_outside": _f(1000 * len(outside) / days_out) if days_out and inp.outside_stored else None,
        "outside_above_min_turnover": int(((outside["turn"] >= p.min_turnover) & (outside["hist"] >= p.min_history)).sum()),
        "min_turnover": p.min_turnover,
        "bands": [{"band": b[2], "episodes": int((tb["band"] == b[2]).sum()),
                   "inside": int(((tb["band"] == b[2]) & tb["inside"]).sum())} for b in bands],
    }  # fmt: skip

    # ---------------------------------------------------------------- 4. what preceded the movers
    pre = _preceded(inp, md_episodes=ep, M=M, member=member, sigm=sigm, valid=valid_close, p=p, reg=reg)
    near_event = _event_share(inp, ep)

    # ---------------------------------------------------------------- 5. verdict
    grad = ep["kind"] == "gradual"
    cat_in = int((grad & ep["inside"]).sum())
    cat_wide = int((grad & ep["tradable"]).sum())
    cap = int((grad & ep["inside"] & (ep["touch10_5"] == 1)).sum())
    verdict = {
        "episodes": n_ep, "catchable_inside": cat_in, "catchable_wider": cat_wide, "capturable_next_open": cap,
        "catchable_share": _f(cat_in / n_ep) if n_ep else None,
        "catchable_share_wider": _f(cat_wide / n_ep) if n_ep else None,
        "capturable_share": _f(cap / n_ep) if n_ep else None,
        "catchable_share_of_inside": _f(cat_in / len(inside)) if len(inside) else None,
    }
    verdict["text"] = _verdict_text(verdict, kinds, cover, mkt)
    notes = list(inp.notes)
    if n_ep < MIN_EPISODES:
        notes.append(f"Only {n_ep} episodes: too few for the shares to mean much.")
    return {
        "ok": True, "market": mkt, "from": str(idx[sig][0].date()) if sig.any() else None,
        "to": str(idx[sig][-1].date()) if sig.any() else None, "params": asdict(p),
        "stocks": int(N), "sessions": int(sig.sum()), "base_rate": base, "kinds": kinds,
        "kinds_baseline_news": baseline_news, "coverage": cover, "preceded": pre, "near_event": near_event,
        "verdict": verdict, "notes": notes,
    }  # fmt: skip


def _event_share(inp: Inputs, ep: pd.DataFrame) -> dict | None:
    """Share of liquid-universe episodes with a results / dividend date within 2 days either side, vs all liquid stock-days."""
    f = inp.features
    if f is None or f.empty or "days_to_event" not in f or "days_since_event" not in f:
        return None
    f = f.assign(as_of=pd.to_datetime(f["as_of"]))
    near = (f["days_to_event"] <= 2) | (f["days_since_event"] <= 2)
    known = f["days_to_event"].notna() | f["days_since_event"].notna()
    key = f.assign(near=near, known=known)[["instrument_id", "as_of", "near"]]
    e = ep.loc[ep["inside"], ["instrument_id", "as_of"]].merge(key, on=["instrument_id", "as_of"], how="left")
    return {"episodes_near": _share(e["near"].dropna()), "baseline_near": _share(near[known]), "n": int(e["near"].notna().sum())}


def _preceded(inp, md_episodes, M, member, sigm, valid, p, reg) -> dict | None:
    """Percentile on the signal day of every feature: episodes vs the liquid stocks that weren't about to move."""
    f = inp.features
    out: dict = {}
    if f is not None and len(f):
        f = f.copy()
        f["as_of"] = pd.to_datetime(f["as_of"])
        cols = [c for c in f.columns if c not in ("as_of", "instrument_id", "symbol", "market", "close")
                and pd.api.types.is_numeric_dtype(f[c])]  # fmt: skip
        pct = f.groupby("as_of")[cols].rank(pct=True)
        ids = md_episodes.loc[md_episodes["inside"], ["instrument_id", "as_of"]].assign(mover=True)
        flag = f[["instrument_id", "as_of"]].merge(ids, on=["instrument_id", "as_of"], how="left")["mover"].fillna(False).to_numpy(bool)
        # others: liquid stocks whose forward window is known and wasn't a big move
        col_ix = {c: j for j, c in enumerate(inp.close.columns)}
        row_ix = {d: i for i, d in enumerate(inp.close.index)}
        ri = f["as_of"].map(row_ix).to_numpy(float)
        ci = f["instrument_id"].map(col_ix).to_numpy(float)
        ok = np.isfinite(ri) & np.isfinite(ci)
        calm = np.zeros(len(f), bool)
        calm[ok] = (~M[ri[ok].astype(int), ci[ok].astype(int)]) & sigm[ri[ok].astype(int), 0] & valid[ri[ok].astype(int), ci[ok].astype(int)]
        calm &= ~flag
        rows = []
        for c in cols:
            a, b = pct.loc[flag, c].dropna(), pct.loc[calm, c].dropna()
            if len(a) < max(10, 0.5 * flag.sum()) or len(b) < 50:
                continue
            ta, tb = float((a >= 0.9).mean()), float((b >= 0.9).mean())
            rows.append({"feature": c, "group": "feature", "movers_median_pct": _f(a.median()), "others_median_pct": _f(b.median()),
                         "movers_top_decile": _f(ta), "others_top_decile": _f(tb), "lift": _f(ta / tb) if tb > 0 else None,
                         "n_movers": len(a)})  # fmt: skip
        out["features"] = _top(rows, p.top_features)
    if reg is not None and len(reg):
        e = md_episodes.loc[md_episodes["inside"]]
        w = pd.Series(member[:, :].sum(axis=1), index=inp.close.index).where(sigm[:, 0], 0)  # liquid stock-days per day
        rows = []
        for c in [c for c in reg.columns if pd.api.types.is_numeric_dtype(reg[c])]:
            s = reg[c].reindex(inp.close.index)
            rk = s.rank(pct=True)
            ea = rk.reindex(e["as_of"]).dropna()
            ww = w[s.notna() & w.gt(0)]
            if len(ea) < 10 or ww.sum() == 0:
                continue
            base_top = float(ww[rk.reindex(ww.index) >= 0.9].sum() / ww.sum())
            ta = float((ea >= 0.9).mean())
            med_o = float(_wmedian(rk.reindex(ww.index).to_numpy(), ww.to_numpy()))
            rows.append({"feature": c, "group": "regime", "movers_median_pct": _f(ea.median()), "others_median_pct": _f(med_o),
                         "movers_top_decile": _f(ta), "others_top_decile": _f(base_top),
                         "lift": _f(ta / base_top) if base_top > 0 else None, "n_movers": len(ea)})  # fmt: skip
        out["regime"] = _top(rows, p.top_features)
    return out or None


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return float("nan")
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


def _top(rows: list[dict], n: int) -> list[dict]:
    rows = [r for r in rows if r["lift"] is not None]
    rows.sort(key=lambda r: -abs(np.log(max(r["lift"], 1e-3))))
    return rows[:n]


def _verdict_text(v: dict, kinds: list[dict], cover: dict, mkt: str) -> str:
    if not v["episodes"]:
        return "No big-move episodes in the range."
    k = {x["kind"]: x for x in kinds}
    s = (f"Of {v['episodes']} big-move episodes, {k['gradual']['share']:.0%} built gradually, {k['gap']['share']:.0%} were "
         f"gaps at the open" + (f" and {k['circuit-locked']['share']:.0%} circuit-locked" if mkt == "IN" else "") + ". ")  # fmt: skip
    cs = v["catchable_share"] or 0.0
    s += f"Catchable (gradual, inside the liquid universe, not locked): {cs:.0%}"
    if v["catchable_share_wider"] is not None and cover.get("outside_prices_stored"):
        s += f"; {v['catchable_share_wider']:.0%} counting liquid-enough stocks outside it"
    s += ". "
    if cs < 0.15:
        s += "That is small: the model's ceiling is low."
    elif cs < 0.35:
        s += "A moderate ceiling: a model can find some of them, not most."
    else:
        s += "A reasonable ceiling: most big moves leave time to enter."
    return s


# ------------------------------------------------------------------ loading
def load(rconn, market: str, start: dt.date | None = None, end: dt.date | None = None) -> Inputs:
    """Everything the study needs from the database. The range defaults to the stored labels (or 3 years)."""
    lo, hi = data.query(
        "SELECT min(as_of), max(as_of) FROM labels_daily WHERE market = %s AND touch10_5 IS NOT NULL", (market,), rconn
    ).iloc[0]
    if end is None:
        end = hi if pd.notna(hi) else dt.date.today()
    if start is None:
        start = lo if pd.notna(lo) else end - dt.timedelta(days=3 * 365)
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    px = data.prices(market, start, end + dt.timedelta(days=40), history_days=60, conn=rconn)
    notes: list[str] = []
    if px.empty:
        raise RuntimeError(f"no stored prices for {market} between {start} and {end}")
    if market == "IN":
        px = px.loc[px["series"].isin(["EQ", ""])]
    px = px.assign(ao=px["open"] * px["adj_factor"], ah=px["high"] * px["adj_factor"])

    def piv(col):
        w = px.pivot_table(index="trade_date", columns="instrument_id", values=col, aggfunc="last").sort_index()
        w.index = pd.to_datetime(w.index)
        return w

    close = piv("adj_close")
    snap = data.query(
        "SELECT as_of, instrument_id FROM universe_snapshots WHERE universe = %(u)s AND as_of BETWEEN %(s)s AND %(e)s",
        {"u": f"{market}_LIQ", "s": start - dt.timedelta(days=10), "e": end + dt.timedelta(days=40)}, rconn)  # fmt: skip
    snap["as_of"] = pd.to_datetime(snap["as_of"])
    member = (snap.assign(v=True).pivot_table(index="as_of", columns="instrument_id", values="v", aggfunc="max")
              .reindex(index=close.index, columns=close.columns).fillna(False).astype(bool))  # fmt: skip
    ever = set(snap["instrument_id"])
    outside = close.columns.difference(list(ever))
    outside_stored = len(outside) > 0
    if not outside_stored:
        notes.append(f"Prices of stocks outside {market}_LIQ aren't stored: only the liquid universe's big moves are counted.")
    lab = data.query(
        "SELECT instrument_id, as_of, touch10_5, touch10_10 FROM labels_daily WHERE market = %(m)s AND as_of BETWEEN %(s)s AND %(e)s",
        {"m": market, "s": start, "e": end}, rconn)  # fmt: skip
    cols = ["days_to_event", "days_since_event", *[c for c in features.FEATURE_COLS if c not in ("days_to_event", "days_since_event")]]
    feat = data.query(
        f"SELECT instrument_id, as_of, {', '.join(cols)} FROM features_daily WHERE market = %(m)s AND as_of BETWEEN %(s)s AND %(e)s",
        {"m": market, "s": start, "e": end}, rconn)  # fmt: skip
    reg = data.query("SELECT * FROM regime_daily WHERE market = %(m)s AND as_of BETWEEN %(s)s AND %(e)s",
                     {"m": market, "s": start, "e": end}, rconn)  # fmt: skip
    reg = reg.drop(columns=["market"]).set_index("as_of") if len(reg) else None
    nw = data.query(
        "SELECT symbol, (published_at AT TIME ZONE %(tz)s)::date AS date FROM news_items WHERE market = %(m)s "
        "AND published_at >= %(s)s AND published_at < %(e)s",
        {"m": market, "tz": "Asia/Kolkata" if market == "IN" else "America/New_York", "s": start - dt.timedelta(days=5),
         "e": end + dt.timedelta(days=5)}, rconn)  # fmt: skip
    if len(nw):
        sym = px.drop_duplicates("instrument_id").set_index("symbol")["instrument_id"]
        sym = sym[~sym.index.duplicated()]
        nw["instrument_id"] = nw["symbol"].map(sym)
        nw = nw.dropna(subset=["instrument_id"]).astype({"instrument_id": int})
    else:
        nw = None
        notes.append("No news or filing items stored in the range.")
    return Inputs(
        market, close, piv("ao"), piv("ah"), piv("turnover"), member, lab, feat, reg, nw,
        pd.Timestamp(start), pd.Timestamp(end), outside_stored, notes,
    )  # fmt: skip


def run(rconn, market: str, start: dt.date | None = None, end: dt.date | None = None, p: Params | None = None) -> dict:
    return study(load(rconn, market, start, end), p)


# ------------------------------------------------------------------ report
def _pc(x, d=0) -> str:
    return "-" if x is None else f"{100 * x:.{d}f}%"


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return f"Big movers: {r.get('reason', 'no result')}"
    m, b = r["market"], r["base_rate"]
    a = b["all"]
    L = [f"BIG MOVERS {m}  {r['from']} to {r['to']}  ({r['sessions']} sessions, {r['stocks']} stocks with prices)",
         (f"A big move: a close >= +{r['params']['target']:.0%} above the signal close within {r['params']['window']} sessions; "
          f"trade = next open, +{r['params']['target']:.0%} / -{r['params']['stop']:.0%}."), "",
         f"1. BASE RATE (liquid universe, {a['stock_days']:,} stock-days; label agreement {_pc(b['label_agreement'])})"]  # fmt: skip
    hdr = f"  {'':<14}{'stock-days':>11}{'touch 5':>9}{'touch 10':>9}{'2 sess':>8}{'3 sess':>8}{'5 sess':>8}{'episodes':>9}"
    L.append(hdr)

    def row(name, g):
        return (f"  {name:<14}{g['stock_days']:>11,}{_pc(g['touch10_5'], 1):>9}{_pc(g['touch10_10'], 1):>9}"
                f"{_pc(g['within2'], 1):>8}{_pc(g['within3'], 1):>8}{_pc(g['within5'], 1):>8}{g['episodes']:>9,}")  # fmt: skip

    L.append(row("all", a))
    for y, g in b["by_year"].items():
        L.append(row(str(y), g))
    for k in ("by_trend", "by_vix"):
        for name, g in (b.get(k) or {}).items():
            L.append(row(name, g))
    w = b.get("per_week") or {}
    if w.get("weeks"):
        L.append(f"  per week: {_pc(w['touch10_5_share_mean'], 1)} of stock-days touch +10% within 5 sessions (median {_pc(w['touch10_5_share_median'], 1)}, "
                 f"10th-90th {_pc(w['touch10_5_share_p10'], 1)}-{_pc(w['touch10_5_share_p90'], 1)}); "
                 f"{w['episodes_per_week_mean']:.1f} episodes a week ({w['episodes_per_week_min']:.0f}-{w['episodes_per_week_max']:.0f}).")  # fmt: skip
    L += ["", "2. KINDS OF MOVE (every stock with prices)",
          f"  {'kind':<15}{'episodes':>9}{'share':>7}{'inside':>8}{'gap':>7}{'touch 5':>9}{'avg trade':>10}{'news':>7}"]  # fmt: skip
    for k in r["kinds"]:
        L.append(f"  {k['kind']:<15}{k['episodes']:>9,}{_pc(k['share']):>7}{_pc(k['inside_share']):>8}{_pc(k['median_gap'], 1):>7}"
                 f"{_pc(k['next_open_touch10_5']):>9}{_pc(k['avg_trade10_5'], 1):>10}{_pc(k['news_near']):>7}")  # fmt: skip
    if r.get("kinds_baseline_news") is not None:
        L.append(f"  news or a filing within ±{r['params']['news_sessions']} sessions: {_pc(r['kinds_baseline_news'])} of liquid stock-days.")
    gap = next((k for k in r["kinds"] if k["kind"] == "gap"), None)
    if gap and gap["no_warning_share"] is not None:
        L.append(f"  gaps whose signal-day close gave no warning (5-session return under +5%): {_pc(gap['no_warning_share'])}.")
    c = r["coverage"]
    L += ["", "3. COVERAGE",
          f"  inside the liquid universe {c['inside']:,} ({_pc(c['inside_share'])}), outside {c['outside']:,}"
          + ("" if c["outside_prices_stored"] else " (outside prices not stored: not counted)"),
          f"  episodes per 1,000 stock-days: inside {_per1000(c['per_1000_stock_days_inside'])}, outside {_per1000(c['per_1000_stock_days_outside'])}",
          f"  outside, liquid enough (>= {c['min_turnover']:,.0f} a day, {r['params']['min_history']}+ sessions): {c['outside_above_min_turnover']:,}",
          f"  {'20-day turnover':<16}{'episodes':>9}{'inside':>8}"]
    for x in c["bands"]:
        L.append(f"  {x['band']:<16}{x['episodes']:>9,}{x['inside']:>8,}")
    ne = r.get("near_event")
    if ne:
        L.append(f"  results / dividend date within 2 days: {_pc(ne['episodes_near'])} of liquid episodes vs {_pc(ne['baseline_near'])} of all liquid stock-days.")
    pre = r.get("preceded") or {}
    for key, title in (("features", "features"), ("regime", "regime")):
        rows = pre.get(key)
        if not rows:
            continue
        L += ["", f"4. WHAT PRECEDED THE MOVERS: {title} (lead list, not rules; percentile among the day's liquid stocks)",
              f"  {'':<26}{'movers':>8}{'others':>8}{'top10% m':>9}{'top10% o':>9}{'lift':>6}"]  # fmt: skip
        for x in rows:
            L.append(f"  {x['feature']:<26}{_pc(x['movers_median_pct']):>8}{_pc(x['others_median_pct']):>8}"
                     f"{_pc(x['movers_top_decile']):>9}{_pc(x['others_top_decile']):>9}{x['lift']:>6.2f}")  # fmt: skip
    v = r["verdict"]
    L += ["", "5. VERDICT", f"  {v['text']}",
          (f"  catchable inside the liquid universe {v['catchable_inside']:,}; wider {v['catchable_wider']:,}; "
           f"also touching +10% from the next open {v['capturable_next_open']:,}.")]
    L += [f"  note: {n}" for n in r.get("notes", [])]
    return "\n".join(L)
