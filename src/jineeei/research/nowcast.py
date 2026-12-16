"""Results nowcast: guess a quarter's results from the business updates filed before them.

Some companies publish numbers weeks before results: monthly sales / turnover (SSWL files on the
1st of each month; auto makers too), banks' provisional deposits and advances. Read into
`business_updates` by `collectors/business_updates.py`. This module turns them into a signal and
tests it on history.

The nowcast of quarter q for a stock, on the day its k-th monthly update (k = 1..3) is filed:
  growth   the months known so far against the same months a year earlier (the filing states the
           year-ago figure or the % change), so it needs no seasonality model: with all three
           months known it is the quarter's growth; with one or two it is the growth so far
  est      growth applied to last year's reported quarter revenue: the revenue the quarter is
           heading for (compared with the reported figure in the accuracy table)
  accel    growth minus the revenue growth of the latest quarter reported before that day
Signal "strong nowcast": growth >= 25%, accel >= 0, the last reported quarters' net margin not
falling, last quarter's profit positive, liquid the day before (all point in time: only what was
filed before the decision is used).

Trade (daily closes, costs as in the Movers study):
  entry  A  close of the first session that prices the update: filed before 15:15 India time on a
            session, that session; otherwise the next one.   B  one session later
  exits  R1 the close before the results filing (no results gap risk)
         R2 the close of the first session after it (through the results)
         R3 10 or 20 sessions after that (results and drift)
The results date is the real filing date (`strong_results.quarter_table`); quarters without one
are left out of the exits. Everything is compared with random liquid stocks over the same windows
(luck band, 300 times), events split 60/40 by date (fit / check), no verdict below 30 events.

Questions answered: accuracy of the nowcast against reported revenue (per company, with a trust
gate), whether the market prices the update on the day it is filed, the drift to results (R1),
and the key one: can the nowcast guess the *direction of the results-day gap* (the share of
positive reactions and the average, strong versus weak versus all).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..collectors import business_updates as bu
from . import data, movers
from . import results_study as rs
from . import strong_results as sr

MIN_EVENTS = rs.MIN_EVENTS
CUTOFF = dt.time(15, 15)  # an update filed before this on a session day is priced by that day's close
TRUST_ERROR = 0.05  # median |nowcast - reported| a company must stay within to be trusted
MARGIN_TOL = 0.0025  # net margin may dip this much (0.25 points) and still count as "not falling"
CURRENT_DAYS = 35  # a quarter's updates this recent (and results not out) are "now"
PRIORITY = [("revenue", "net"), ("revenue", "total"), ("revenue", "gross"), ("units", "total"),
            ("advances", "total"), ("deposits", "total")]  # fmt: skip
CONDITIONS = {
    "growth": "Nowcast growth (the signal itself)",
    "accel": "Acceleration (growth minus last reported quarter's)",
    "prerun20": "Run-up over the 20 sessions before the update",
    "size_rank": "Size (traded value rank)",
    "margin_delta": "Net margin change over the last 2 reported quarters",
}


@dataclass
class NParams:
    growth: float = 0.25
    need_accel: bool = True
    need_margin: bool = True
    min_conf: float = bu.MIN_CONFIDENCE
    fit_share: float = 0.6
    weak_share: float = 0.2  # the bottom fifth of nowcast growth
    cost: float | None = None

    def resolved(self, market: str) -> NParams:
        p = NParams(**asdict(self))
        p.cost = movers.COSTS.get(market, 0.002) if p.cost is None else p.cost
        return p


# ----------------------------------------------------------------------------- loading


def load_updates(conn, market: str, min_conf: float = bu.MIN_CONFIDENCE) -> pd.DataFrame:
    """Usable business-update rows (confident enough, or confirmed by hand), filing times in India time."""
    u = data.query(
        """SELECT symbol, kind, period_start, period_end, metric, segment, value, unit, prior_value,
                  yoy_pct, filed_at, confidence, reviewed, source_url FROM business_updates
           WHERE market = %(m)s AND (reviewed OR confidence >= %(c)s)""",
        {"m": market, "c": min_conf}, conn)  # fmt: skip
    if u.empty:
        return u
    u["period_end"] = pd.to_datetime(u["period_end"])
    f = pd.to_datetime(u["filed_at"], utc=True).dt.tz_convert("Asia/Kolkata")
    u["filed"] = f.dt.tz_localize(None)
    return u.drop(columns=["filed_at"])


def row_growth(u: pd.DataFrame) -> pd.DataFrame:
    """Per row: growth as a fraction (stated %, else value / prior - 1) and the year-ago figure."""
    u = u.copy()
    g = u["yoy_pct"] / 100.0
    calc = u["value"] / u["prior_value"] - 1
    u["g"] = g.where(g.notna(), calc.where(np.isfinite(calc)))
    prior = u["prior_value"].where(u["prior_value"].notna(), u["value"] / (1 + u["g"]))
    u["prior"] = prior.where(np.isfinite(prior))
    return u


def _quarter_end(d: pd.Timestamp) -> pd.Timestamp:
    m = ((d.month - 1) // 3 + 1) * 3
    return pd.Timestamp(dt.date(d.year, m, 1)) + pd.offsets.MonthEnd(0)


def pick_series(u: pd.DataFrame) -> pd.DataFrame:
    """One consistent metric per stock (the one with most rows; net turnover before gross, revenue
    before units before bank metrics) and the rows of it that carry a growth."""
    u = row_growth(u)
    u = u.loc[u["g"].notna()]
    if u.empty:
        return u
    cnt = u.groupby(["symbol", "metric", "segment"]).size().rename("n").reset_index()
    cnt["prio"] = [PRIORITY.index((m, s)) if (m, s) in PRIORITY else 99
                   for m, s in zip(cnt["metric"], cnt["segment"], strict=True)]  # fmt: skip
    best = cnt.sort_values(["symbol", "n", "prio"], ascending=[True, False, True]).drop_duplicates("symbol")
    return u.merge(best[["symbol", "metric", "segment"]], on=["symbol", "metric", "segment"])


def progress(sel: pd.DataFrame) -> pd.DataFrame:
    """One row per stock, quarter and filing: months known, growth so far, decision time.
    Monthly updates build up month by month; a quarterly update is a complete quarter at once."""
    cols = ["symbol", "quarter_end", "kind", "k", "filed", "growth", "value_sum", "prior_sum", "metric", "months"]
    if sel is None or sel.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for (sym, kind), g in sel.groupby(["symbol", "kind"]):
        g = g.assign(q=[_quarter_end(d) for d in g["period_end"]])
        for q, gq in g.groupby("q"):
            if kind == "quarterly":
                r = gq.sort_values("filed").iloc[-1]
                rows.append((sym, q, kind, 3, r["filed"], float(r["g"]), r["value"], r["prior"], r["metric"],
                             [(r["period_end"], r["value"], r["g"])]))  # fmt: skip
                continue
            gq = gq.sort_values(["filed", "period_end"])
            known: dict[pd.Timestamp, pd.Series] = {}
            for filed, step in gq.groupby("filed", sort=True):
                for _, r in step.iterrows():
                    known[r["period_end"]] = r
                rs_ = list(known.values())
                v = np.array([r["value"] for r in rs_], dtype=float)
                pr = np.array([r["prior"] for r in rs_], dtype=float)
                gr = np.array([r["g"] for r in rs_], dtype=float)
                ok = np.isfinite(v) & np.isfinite(pr) & (pr > 0)
                growth = float(v[ok].sum() / pr[ok].sum() - 1) if ok.all() else float(np.nanmean(gr))
                rows.append((sym, q, kind, len(known), filed, growth, float(v[ok].sum()) if ok.any() else np.nan,
                             float(pr[ok].sum()) if ok.any() else np.nan, rs_[0]["metric"],
                             [(r["period_end"], r["value"], r["g"]) for r in sorted(rs_, key=lambda x: x["period_end"])]))  # fmt: skip
    out = pd.DataFrame(rows, columns=cols)
    # a company filing monthly and quarterly for one quarter: keep the monthly (earlier) path
    return out.sort_values(["symbol", "quarter_end", "filed"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- point-in-time context


def _context(prog: pd.DataFrame, qt: pd.DataFrame) -> pd.DataFrame:
    """For each progress row: the latest reported quarters' revenue growth, margins and profit as known
    before the decision, the quarter's own results filing date and last year's reported revenue."""
    out = prog.copy()
    for c in ("prev_rev_yoy", "m0", "m1", "m2", "prev_profit", "res_date", "ly_revenue", "reported_rev", "reported_rev_yoy"):
        out[c] = np.nan
    out["res_date"] = pd.NaT
    if qt is None or qt.empty or out.empty:
        out["margin_ok"], out["margin_delta"], out["accel"] = False, np.nan, np.nan
        return out
    by = {s: g.sort_values("period_end").reset_index(drop=True) for s, g in qt.groupby("symbol")}
    for i, r in out.iterrows():
        g = by.get(r["symbol"])
        if g is None:
            continue
        known = g.loc[g["date_real"] & (g["filing_date"] <= r["filed"].normalize())]
        if len(known):
            last = known.iloc[-1]
            out.at[i, "prev_rev_yoy"] = last["rev_yoy"]
            out.at[i, "prev_profit"] = last["P0"]
            marg = (known["P0"] / known["R0"]).replace([np.inf, -np.inf], np.nan).dropna().tail(3).to_numpy()
            for j, name in enumerate(("m0", "m1", "m2")):
                if len(marg) > j:
                    out.at[i, name] = marg[-1 - j]
        own = g.loc[(g["period_end"] - r["quarter_end"]).abs() <= pd.Timedelta(days=sr.MATCH_DAYS)]
        if len(own):
            o = own.iloc[0]
            if o["date_real"]:
                out.at[i, "res_date"] = o["filing_date"]
            out.at[i, "reported_rev"] = o["R0"]
            out.at[i, "reported_rev_yoy"] = o["rev_yoy"]
            ly = g.loc[(g["period_end"] - (r["quarter_end"] - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=sr.MATCH_DAYS)]
            if len(ly):
                out.at[i, "ly_revenue"] = ly.iloc[0]["R0"]
    out["accel"] = out["growth"] - out["prev_rev_yoy"]
    out["margin_delta"] = out["m0"] - out["m2"].where(out["m2"].notna(), out["m1"])
    two = out["m0"].notna() & out["m1"].notna()
    d1 = out["m0"] >= out["m1"] - MARGIN_TOL
    d2 = (out["m1"] >= out["m2"] - MARGIN_TOL) | out["m2"].isna()
    out["margin_ok"] = two & d1 & d2
    out["est_revenue"] = out["ly_revenue"] * (1 + out["growth"])
    return out


def signal(ev: pd.DataFrame, p: NParams, k: int | None = 3) -> pd.Series:
    """The strong-nowcast rule (with `k` months known; None = any)."""
    ok = (ev["growth"] >= p.growth) & (ev["prev_profit"] > 0)
    if k is not None:
        ok &= ev["k"] == k
    if p.need_accel:
        ok &= ev["accel"] >= 0
    if p.need_margin:
        ok &= ev["margin_ok"]
    if "member" in ev:
        ok &= ev["member"].astype(bool)
    return ok.fillna(False).astype(bool)


# ----------------------------------------------------------------------------- accuracy


def accuracy(ctx: pd.DataFrame) -> dict:
    """Nowcast of completed quarters against reported revenue, per company and overall."""
    done = ctx.loc[(ctx["k"] == 3) & ctx["reported_rev"].notna()].copy()
    if done.empty:
        return {"quarters": 0, "companies": [], "overall": None, "trusted": [], "gate": TRUST_ERROR}
    rev = done["metric"] == "revenue"
    done["level_err"] = np.where(rev, done["value_sum"] * 1e7 / done["reported_rev"] - 1, np.nan)
    done["growth_err"] = done["growth"] - done["reported_rev_yoy"]
    rows = []
    for sym, g in done.groupby("symbol"):
        le, ge = g["level_err"].abs().dropna(), g["growth_err"].abs().dropna()
        use = le if len(le) else ge  # revenue: level; units / bank metrics: growth
        med = float(use.median()) if len(use) else np.nan
        rows.append({"symbol": sym, "quarters": len(g), "metric": g["metric"].iloc[0],
                     "level_err": float(le.median()) if len(le) else None,
                     "growth_err": float(ge.median()) if len(ge) else None,
                     "trusted": bool(len(use) >= 2 and med <= TRUST_ERROR)})  # fmt: skip
    rows.sort(key=lambda r: (-r["quarters"], r["symbol"]))
    allv = done["level_err"].abs().dropna()
    allg = done["growth_err"].abs().dropna()
    return {"quarters": len(done), "companies": rows,
            "overall": {"level_err": float(allv.median()) if len(allv) else None,
                        "growth_err": float(allg.median()) if len(allg) else None},
            "trusted": [r["symbol"] for r in rows if r["trusted"]], "gate": TRUST_ERROR}  # fmt: skip


# ----------------------------------------------------------------------------- the event table


def entry_session(index: pd.DatetimeIndex, filed: pd.Timestamp) -> int:
    """Session whose close first prices a filing made at `filed` (India time)."""
    d = filed.normalize()
    i = int(index.searchsorted(d, side="left"))
    on_session = i < len(index) and index[i] == d
    if on_session and filed.time() < CUTOFF:
        return i
    return i + 1 if on_session else i


def build_events(panel: rs.Panel, ctx: pd.DataFrame, qt: pd.DataFrame, p: NParams, valuation=None,
                 sectors=None) -> pd.DataFrame:  # fmt: skip
    """One row per update filing with prices around it, the nowcast context and every exit's return."""
    if ctx is None or ctx.empty:
        return pd.DataFrame()
    f = ctx.assign(filing_date=ctx["filed"].dt.normalize())
    f = f.drop(columns=["months"])
    ev = rs.event_table(panel, f, rs.RParams(runups=(5,), drifts=(5,)), qt, valuation, sectors)
    if ev.empty:
        return ev
    n, _C = panel.n, panel.C
    ent = np.array([entry_session(panel.index, t) for t in ev["filed"]])
    k = ev["col"].to_numpy(dtype=int)
    ev["entry"] = ent
    ev["entry_date"] = [panel.index[i] if i < n else pd.NaT for i in ent]
    ev["react_u"] = [panel.ret(kk, e - 1, e) if 0 < e < n else np.nan for kk, e in zip(k, ent, strict=True)]
    def vol_ratio(e: int, kk: int) -> float:
        if not 20 <= e < n:
            return np.nan
        base = np.nanmean(panel.V[e - 20 : e, kk])
        return float(panel.V[e, kk] / base) if base and base > 0 else np.nan

    ev["react_u_vol"] = [vol_ratio(e, kk) for kk, e in zip(k, ent, strict=True)]
    has = ev["res_date"].notna()
    pre_r = np.full(len(ev), -1)
    t0_r = np.full(len(ev), -1)
    if has.any():
        a, b = movers.filing_sessions(panel.index, ev.loc[has, "res_date"])
        pre_r[has.to_numpy()], t0_r[has.to_numpy()] = a, b
    ev["pre_r"], ev["t0_r"] = pre_r, t0_r
    for v, shift in (("", 0), ("_b", 1)):
        e2 = ent + shift
        ev[f"entry{v}"] = e2
        ev[f"r1{v}"] = [panel.ret(kk, e, a) if a > e >= 0 else np.nan for kk, e, a in zip(k, e2, pre_r, strict=True)]
        ev[f"r2{v}"] = [panel.ret(kk, e, t) if t > e >= 0 and t < n else np.nan for kk, e, t in zip(k, e2, t0_r, strict=True)]
    for h in (10, 20):
        ev[f"r3_{h}"] = [panel.ret(kk, e, t + h) if t > e >= 0 and t + h < n else np.nan
                         for kk, e, t in zip(k, ent, t0_r, strict=True)]  # fmt: skip
    ev["react_r"] = [panel.ret(kk, a, t) if 0 <= a < t < n else np.nan for kk, a, t in zip(k, pre_r, t0_r, strict=True)]
    for c in ("r1", "r2"):
        ev[f"{c}_ex"] = [
            ev.at[i, c] - panel.median(int(ev.at[i, "entry"]), int(ev.at[i, "pre_r"] if c == "r1" else ev.at[i, "t0_r"]))
            if np.isfinite(ev.at[i, c]) else np.nan for i in ev.index]  # fmt: skip
    ev["signal"] = signal(ev, p)
    ev["signal_k2"] = signal(ev, p, k=2)
    return ev


# ----------------------------------------------------------------------------- the study


def _sector_class(s) -> str:
    t = str(s or "").lower()
    if "component" in t or "ancillar" in t:
        return "Auto ancillaries"
    if "auto" in t:
        return "Autos"
    if any(x in t for x in ("bank", "financ", "nbfc", "lending")):
        return "Banks & finance"
    return "Others"


def _windows() -> dict[str, tuple]:
    return {
        "react_u": ((("entry", -1), ("entry", 0)), False),  # the update-day reaction (no cost)
        "r1": ((("entry", 0), ("pre_r", 0)), True),
        "r2": ((("entry", 0), ("t0_r", 0)), True),
        "r3_10": ((("entry", 0), ("t0_r", 10)), True),
        "r3_20": ((("entry", 0), ("t0_r", 20)), True),
        "react_r": ((("pre_r", 0), ("t0_r", 0)), False),  # the results-day gap (no cost)
        "r1_b": ((("entry_b", 0), ("pre_r", 0)), True),
        "r2_b": ((("entry_b", 0), ("t0_r", 0)), True),
    }


def _set_stats(panel, sub: pd.DataFrame, fit: np.ndarray, cost: float, rng, names) -> dict:
    out = {}
    for name in names:
        b_off, trade = _windows()[name]
        c = cost if trade else 0.0
        if name not in sub or sub[name].notna().sum() == 0:
            out[name] = None
            continue
        out[name] = rs.measure(panel, sub, name, b_off, c, rng, fit) | {"by_year": rs.by_year(sub, name, c), "cost": c}
    return out


def study(panel: rs.Panel, ev: pd.DataFrame, acc: dict, market: str, p: NParams | None = None, seed: int = 0) -> dict:
    p = (p or NParams()).resolved(market)
    cost = p.cost
    if ev.empty:
        return {"ok": False, "reason": "no business updates with prices around them yet", "accuracy": acc}
    ev = ev.loc[ev["member"] & (ev["entry"] < panel.n) & (ev["entry"] >= 21)].reset_index(drop=True)
    full = ev.loc[ev["k"] == 3].reset_index(drop=True)
    if len(full) < MIN_EVENTS:
        return {"ok": False, "accuracy": acc, "events_total": len(ev), "events_complete": len(full),
                "reason": f"only {len(full)} complete quarters of business updates with prices around them; "
                          f"needs {MIN_EVENTS}+. Keep reading announcements (`jineeei business-updates`, "
                          f"`jineeei news-backfill`) and try again"}  # fmt: skip
    rng = np.random.default_rng(seed)
    split = full["entry_date"].sort_values().iloc[int(len(full) * p.fit_share)]
    fit = (full["entry_date"] < split).to_numpy()
    edge = float(np.nanquantile(full.loc[fit, "growth"], p.weak_share)) if fit.sum() >= 10 else np.nan
    trusted = set(acc.get("trusted") or [])
    sets = {
        "strong": full["signal"].to_numpy(),
        "strong_trusted": (full["signal"] & full["symbol"].isin(trusted)).to_numpy(),
        "strong_any": ((full["growth"] >= p.growth) & full["member"]).to_numpy(),
        "weak": (full["growth"] <= edge).to_numpy() if np.isfinite(edge) else np.zeros(len(full), bool),
        "all": np.ones(len(full), bool),
    }
    names = ["react_u", "r1", "r2", "r3_10", "r3_20", "react_r", "r1_b", "r2_b"]
    out_sets = {}
    for key, m in sets.items():
        sub = full.loc[m].reset_index(drop=True)
        out_sets[key] = {"events": int(m.sum()), "with_results_date": int(sub["res_date"].notna().sum()) if len(sub) else 0,
                         "windows": _set_stats(panel, sub, fit[m], cost, rng, names) if len(sub) else {}}  # fmt: skip
    # k = 2: the rule with only two months known (an earlier entry)
    k2 = ev.loc[ev["k"] == 2].reset_index(drop=True)
    k2s = k2.loc[k2["signal_k2"]].reset_index(drop=True)
    fit2 = (k2s["entry_date"] < split).to_numpy() if len(k2s) else np.zeros(0, bool)
    out_sets["strong_k2"] = {"events": len(k2s), "with_results_date": int(k2s["res_date"].notna().sum()) if len(k2s) else 0,
                             "windows": _set_stats(panel, k2s, fit2, cost, rng, ["react_u", "r1", "r2", "react_r"]) if len(k2s) else {}}  # fmt: skip
    # the key question: the results-day gap by nowcast strength
    gap = {}
    for key in ("strong", "weak", "all"):
        w = (out_sets[key]["windows"] or {}).get("react_r")
        if w:
            gap[key] = {lab: {"n": w[lab].get("n", 0), "avg": w[lab].get("avg"), "positive": w[lab].get("win"),
                              "band": w[lab].get("band"), "verdict": w[lab]["verdict"]} for lab in ("all", "fit", "check")}  # fmt: skip
    full["sector_class"] = full["sector"].map(_sector_class)
    cond_cols = {"r1": cost, "react_r": 0.0, "r2": cost}
    conditions = []
    for feat, label in CONDITIONS.items():
        if feat not in full or full[feat].notna().sum() < 50:
            conditions.append({"feature": feat, "label": label, "missing": True})
            continue
        fb = rs.fifths(full, fit, feat, cond_cols)
        conditions.append({"feature": feat, "label": label, **(fb or {"missing": True})})
    strong = full.loc[sets["strong"]]
    groups = {}
    for gname, col in (("sector", "sector_class"), ("year", "year")):
        rows = []
        for key, g in strong.groupby(col):
            rows.append({"group": str(key), "events": len(g),
                         "r1": rs.summary(g["r1"].dropna().to_numpy(dtype=float) - cost),
                         "react_r": rs.summary(g["react_r"].dropna().to_numpy(dtype=float))})  # fmt: skip
        groups[gname] = rows
    by_k = []
    for kk in (1, 2, 3):
        g = ev.loc[(ev["k"] == kk) & signal(ev, p, k=kk)]
        by_k.append({"k": kk, "events": len(g), "r1": rs.summary(g["r1"].dropna().to_numpy(dtype=float) - cost)})
    latest = full.sort_values("entry_date", ascending=False).head(25)
    latest_rows = [{"symbol": r.symbol, "quarter_end": r.quarter_end.date().isoformat(), "filed": r.filed.date().isoformat(),
                    "growth": r.growth, "accel": r.accel, "signal": bool(r.signal), "react_u": r.react_u,
                    "r1": r.r1, "react_r": r.react_r} for r in latest.itertuples()]  # fmt: skip
    return {
        "ok": True, "market": market, "params": asdict(p) | {"cost": cost},
        "events": len(full), "events_all_k": len(ev), "split": split.date().isoformat(),
        "window": [full["entry_date"].min().date().isoformat(), full["entry_date"].max().date().isoformat()],
        "fit_events": int(fit.sum()), "check_events": int((~fit).sum()),
        "weak_edge": None if not np.isfinite(edge) else edge, "sets": out_sets, "gap": gap,
        "conditions": conditions, "groups": groups, "by_k": by_k, "accuracy": acc, "latest": latest_rows,
        "companies": int(full["symbol"].nunique()), "min_events": MIN_EVENTS,
        "computed": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip


# ----------------------------------------------------------------------------- running


def coverage(conn, market: str) -> dict:
    return bu.status(conn, market) if market == "IN" else {"files": {}, "rows": 0, "companies": 0}


def filers(upd: pd.DataFrame) -> list[dict]:
    """Who files what, and how regularly (months covered, first and last period)."""
    if upd is None or upd.empty:
        return []
    out = []
    for (sym, kind), g in upd.groupby(["symbol", "kind"]):
        months = g["period_end"].dt.to_period("M").nunique() if kind == "monthly" else g["period_end"].dt.to_period("Q").nunique()
        span = ((g["period_end"].max().to_period("M") - g["period_end"].min().to_period("M")).n + 1) if kind == "monthly" else months
        out.append({"symbol": sym, "kind": kind, "periods": int(months), "first": g["period_end"].min().date().isoformat(),
                    "last": g["period_end"].max().date().isoformat(), "regular": float(months / span) if span else None,
                    "metrics": sorted(set(g["metric"]))})  # fmt: skip
    return sorted(out, key=lambda r: (-r["periods"], r["symbol"]))


def load(conn, market: str, years: int = 5, p: NParams | None = None) -> dict:
    inp = sr.load(conn, market, years)
    if not inp.get("ok"):
        return inp
    p = (p or NParams()).resolved(market)
    upd = load_updates(conn, market, p.min_conf)
    inp["updates"] = upd
    inp["coverage"] = coverage(conn, market)
    return inp


def prepare(inp: dict, p: NParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(progress with context, series rows) from the loaded updates."""
    sel = pick_series(inp["updates"]) if len(inp.get("updates", [])) else pd.DataFrame()
    prog = progress(sel)
    return _context(prog, inp["quarters"]), sel


def run(conn, market: str, years: int = 5, p: NParams | None = None, inp: dict | None = None) -> dict:
    p = (p or NParams()).resolved(market)
    inp = inp or load(conn, market, years, p)
    if not inp.get("ok"):
        return inp
    cov = inp.get("coverage")
    if inp["updates"].empty:
        return {"ok": False, "coverage": cov, "reason": "no business updates read yet. Run `jineeei business-updates` "
                "(it reads the announcement PDFs a few at a time) after `jineeei news`"}  # fmt: skip
    panel = rs.Panel(inp["px"])
    ctx, _ = prepare(inp, p)
    acc = accuracy(ctx)
    ev = build_events(panel, ctx, inp["quarters"], p, inp["valuation"], inp["sectors"])
    r = study(panel, ev, acc, market, p)
    r["coverage"] = cov
    r["filers"] = filers(inp["updates"])[:60]
    r["current"] = current_from(panel, ctx, inp["quarters"], p, inp.get("news"), inp["filings"], inp["end"], market)
    return r | {"years": years}


# ----------------------------------------------------------------------------- now


def _past_reactions(panel: rs.Panel, qt: pd.DataFrame, sym: str, k: int, before: pd.Timestamp) -> list[float]:
    g = qt.loc[(qt["symbol"] == sym) & qt["date_real"] & (qt["filing_date"] < before)].sort_values("filing_date").tail(4)
    if g.empty:
        return []
    pre, t0 = movers.filing_sessions(panel.index, g["filing_date"])
    return [panel.ret(k, int(a), int(t)) for a, t in zip(pre, t0, strict=True) if a >= 0 and t < panel.n]


def current_from(panel: rs.Panel, ctx: pd.DataFrame, qt: pd.DataFrame, p: NParams, news, filings, as_of: dt.date,
                 market: str, days: int = CURRENT_DAYS, min_k: int = 2) -> list[dict]:  # fmt: skip
    """Stocks whose latest quarter's updates (>= `min_k` months) pass the rule now, with results not out yet."""
    if ctx is None or ctx.empty:
        return []
    p = p.resolved(market) if p.cost is None else p
    day = pd.Timestamp(as_of)
    c = ctx.loc[ctx["filed"] <= day + pd.Timedelta(days=1)]
    c = c.sort_values(["symbol", "quarter_end", "filed"]).groupby(["symbol", "quarter_end"], as_index=False).tail(1)
    c = c.sort_values(["symbol", "quarter_end"]).groupby("symbol", as_index=False).tail(1)
    c = c.loc[(c["filed"] >= day - pd.Timedelta(days=days)) & (c["k"] >= min_k)
              & (c["res_date"].isna() | (c["res_date"] > day))]  # fmt: skip
    rows = []
    nxt = {}
    if filings is not None and len(filings):
        fut = filings.loc[filings["filing_date"] > day]
        nxt = fut.groupby("symbol")["filing_date"].min().to_dict()
    for _, r in c.iterrows():
        cols = panel.sym_cols.get(r["symbol"])
        if not cols:
            continue
        last = panel.n - 1
        k = rs._member_col(cols, panel.M, panel.C, last)
        if k is None or not panel.M[last, k]:
            continue
        row = r.to_dict()
        row["member"] = True
        passes = bool(signal(pd.DataFrame([row]), p, k=int(r["k"])).iloc[0])
        if not passes:
            continue
        e = entry_session(panel.index, r["filed"])
        past = _past_reactions(panel, qt, r["symbol"], k, r["filed"])
        row |= {"entry_session": panel.index[e].date().isoformat() if e < panel.n else None,
                "react_u": panel.ret(k, e - 1, e) if 0 < e < panel.n else None,
                "prerun20": panel.ret(k, last - 20, last), "close": float(panel.C[last, k]),
                "past_react": float(np.mean(past)) if past else None,
                "flag_falls": bool(past and (np.mean(past) <= -0.03 or sum(x <= -0.08 for x in past) >= 2)),
                "next_results": nxt.get(r["symbol"]),
                "complete": int(r["k"]) == 3}  # fmt: skip
        rows.append(row)
    if not rows:
        return []
    cur = pd.DataFrame(rows)
    cur["filing_date"] = cur["filed"].dt.normalize()
    cur["flag_dilution"] = sr.dilution_flags(cur, news)
    cur = cur.sort_values("growth", ascending=False)
    return [_row(r, market) for _, r in cur.iterrows()]


def _row(r, market: str) -> dict:
    f = lambda x: None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)
    return {"symbol": r["symbol"], "quarter_end": pd.Timestamp(r["quarter_end"]).date().isoformat(), "k": int(r["k"]),
            "complete": bool(r["complete"]), "filed": pd.Timestamp(r["filed"]).isoformat(), "growth": f(r["growth"]),
            "accel": f(r["accel"]), "prev_rev_yoy": f(r["prev_rev_yoy"]), "margin_ok": bool(r["margin_ok"]),
            "m0": f(r["m0"]), "m1": f(r["m1"]), "est_revenue": f(r.get("est_revenue")), "metric": r["metric"],
            "months": [{"month": pd.Timestamp(d).strftime("%b %Y"), "value": f(v), "yoy": f(g)} for d, v, g in r["months"]],
            "entry_session": r.get("entry_session"), "react_u": f(r.get("react_u")), "prerun20": f(r.get("prerun20")),
            "close": f(r.get("close")), "past_react": f(r.get("past_react")), "flag_falls": bool(r.get("flag_falls")),
            "flag_dilution": bool(r.get("flag_dilution")), "next_results": (pd.Timestamp(r["next_results"]).date().isoformat()
                                                                              if r.get("next_results") is not None and pd.notna(r.get("next_results")) else None),
            "signal_date": (pd.Timestamp(r["entry_session"]).date() if r.get("entry_session") else pd.Timestamp(r["filed"]).date()).isoformat()}  # fmt: skip


def current(conn, market: str, p: NParams | None = None, days: int = CURRENT_DAYS) -> list[dict]:
    """The stocks that pass the rule now, loading only what that needs (about 14 months of prices)."""
    end = rs.last_session(conn, market)
    if end is None:
        return []
    p = (p or NParams()).resolved(market)
    upd = load_updates(conn, market, p.min_conf)
    if upd.empty:
        return []
    px = data.prices(market, end - dt.timedelta(days=days + 420), end, universe=f"{market}_LIQ", history_days=40, conn=conn)
    if px.empty:
        return []
    events, _ = movers.inputs(conn, market, end - dt.timedelta(days=700), end)
    qt = sr.quarter_table(sr.load_quarters(conn, market), events, market)
    ctx = _context(progress(pick_series(upd)), qt)
    filings = movers.results_dates(events) if events is not None else None
    return current_from(rs.Panel(px), ctx, qt, p, sr.load_dilution_news(conn, market), filings, end, market, days)


def pool_note(r: dict) -> str:
    pc = lambda v: "—" if v is None else f"{v:+.0%}"
    months = ", ".join(f"{m['month'][:3]} {pc(m['yoy'])}" for m in r["months"])
    flags = [name for name, key in (("pending dilution", "flag_dilution"), ("falls after results", "flag_falls")) if r.get(key)]
    parts = [f"Nowcast {pc(r['growth'])} y/y ({r['k']}/3 months: {months})", f"accel {pc(r['accel'])}"]
    if r.get("react_u") is not None:
        parts.append(f"update-day {r['react_u']:+.1%}")
    if r.get("next_results"):
        parts.append(f"results {r['next_results']}")
    if flags:
        parts.append("flags: " + ", ".join(flags))
    return " · ".join(parts)[:200]


def text_report(r: dict) -> str:
    cov = r.get("coverage") or {}
    head = (f"Business updates stored: {cov.get('rows', 0)} numbers from {cov.get('companies', 0)} companies "
            f"({cov.get('earliest')} to {cov.get('latest')}); review queue {cov.get('review_queue', 0)}; "
            f"waiting to be read {cov.get('waiting_to_read', 0)}")  # fmt: skip
    if not r.get("ok"):
        return f"Nowcast: {r.get('reason')}\n{head}"
    pc = lambda v: "—" if v is None else f"{v:+.2%}"
    p = r["params"]
    band = lambda b: f"{b[0]:+.2%}..{b[2]:+.2%}" if b else "—"

    def line(label, w):
        if not w:
            return f"  {label:34} —"
        ch = w["check"]
        return (f"  {label:34} all {pc(w['all'].get('avg')):>8} ({w['all'].get('n', 0):>4})  check {pc(ch.get('avg')):>8} "
                f"({ch.get('n', 0):>4})  band {band(ch.get('band')):19} {ch['verdict']}")  # fmt: skip

    L = [(f"Results nowcast · {r['market']} · {r['window'][0]} to {r['window'][1]} · {r['events']} complete quarters "
         f"of {r['companies']} companies (fit before {r['split']}: {r['fit_events']}, check: {r['check_events']}) · costs {p['cost']:.2%}"),
         head,
         f"Rule: nowcast growth ≥ {p['growth']:.0%}, acceleration ≥ 0: {p['need_accel']}, margin not falling: {p['need_margin']}", ""]  # fmt: skip
    acc = r["accuracy"]
    if acc.get("overall"):
        o = acc["overall"]
        L += [(f"Accuracy vs reported revenue: {acc['quarters']} quarters, median error {pc(o['level_err'])} in level, "
              f"{pc(o['growth_err'])} in growth; trusted companies (≤{acc['gate']:.0%}): {len(acc['trusted'])} of {len(acc['companies'])}"), ""]  # fmt: skip
    names = {"strong": "Strong nowcast", "strong_trusted": "Strong, trusted companies", "strong_any": "Growth only (no other tests)",
             "strong_k2": "Strong with 2 months known", "weak": "Weak nowcast (bottom fifth)", "all": "All companies with an update"}  # fmt: skip
    wins = {"react_u": "update-day reaction", "r1": "R1 buy → sell before results", "r2": "R2 through results",
            "r3_10": "R3 +10 sessions after", "r3_20": "R3 +20 sessions after", "react_r": "results-day gap"}  # fmt: skip
    for key, s in r["sets"].items():
        L.append(f"{names[key]}: {s['events']} events ({s['with_results_date']} with a results date)")
        for w, lab in wins.items():
            if s["windows"].get(w):
                L.append(line(lab, s["windows"][w]))
        L.append("")
    L.append("Can the nowcast guess the results-day gap? (share positive / average, check half)")
    for key, g in r["gap"].items():
        c = g["check"]
        L.append(f"  {names[key]:30} n {c['n']:>4}  positive {('—' if c['positive'] is None else format(c['positive'], '.0%')):>5}  avg {pc(c['avg'])}  {c['verdict']}")
    cur = r.get("current") or []
    L += ["", f"Strong nowcast now ({len(cur)}):"] + [f"  {x['symbol']:14} {pool_note(x)}" for x in cur[:20]]
    return "\n".join(L)

