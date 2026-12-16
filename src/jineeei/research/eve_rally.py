"""Rally the day before results: does a stock that rallies on volume the day before its quarterly results, and has
good other factors, gain after the results come out?

Spec: claude/jineeei-eve-rally-spec.md. A study only: it reads history and changes no lane and no entry.

Timing (the critical part). Each results event gets T0 and T-1 from the time the release became public, not from its date:
  released before the open or on a closed day -> T0 = the first session after the release, T-1 = the session before it
  released during market hours on day F       -> T0 = F,   T-1 = F-1
  released after the close on F               -> T0 = F+1, T-1 = F
T-1 is the last full session before the results were public, so its close cannot contain the reaction. The release time is the
NSE announcement time (news_items) for India and the SEC 8-K / 6-K acceptance time (event_dates.released_at) for the US. An event
without a release time is dropped and counted: a date alone can put the reaction inside T-1 and fake a strong result.

Signal ("eve rally"): T-1 return minus the market's that day (the median liquid stock) of at least X, on T-1 volume of at least V
times its 20-session average (before T-1). Factors, as of the T-1 close: (a) the Evaluator is not red, (b) above the 200-day
average, (c) 12-1 momentum in the top half, (d) the previous quarter's profit grew y/y, (e) no pending dilution (Evaluator D1).
Tested together (combined), one at a time, and not at all (none).

Outcomes (each judged against a luck band: the same number of random liquid stocks over the same sessions, 300 draws):
  react     close T-1 -> close T0 (a measurement, no cost)       drift h   close T0 -> close T0+h, cost deducted
  B1        buy the T-1 close, sell the T0 close                 B2 h      buy the T-1 close, sell the close of T0+h
  B3 0 / h  buy the T0 open, sell the T0 close / the close of T0+h; only for releases before the open or after the close
            (the news is out before the buy: tradable today). B1 and B2 need a T-1 close price while the news is not out
            yet, so they are not tradable yet (live use needs near-close prices).

Validation: events split by T0 date, the first 60% fit and the rest check. The thresholds (X, V, the filter) are chosen on the fit
period only; the chosen cell's check result against its own luck band is the honest number. A cell needs 30 events in a period
for a verdict. The number of cells tested is reported and some "above" cells are expected by chance; only cells above in both
periods count as leads, and only a B3 cell can lead to a proposal.
"""

from __future__ import annotations

import datetime as dt
import json
import tomllib
from collections import OrderedDict
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import movers
from . import results_study as rs

TIMINGS = ("pre_open", "market_hours", "after_close")
AFTER_NEWS = ("pre_open", "after_close")  # the buy at the T0 open comes after the release
FILTERS = OrderedDict([
    ("none", "no factor filter"),
    ("combined", "all five factors"),
    ("ev", "(a) Evaluator not red"),
    ("200", "(b) above the 200-day average"),
    ("mom", "(c) 12-1 momentum in the top half"),
    ("profit", "(d) last quarter's profit up y/y"),
    ("dil", "(e) no pending dilution"),
])  # fmt: skip
FLAG_COL = {"ev": "f_ev", "200": "f_200", "mom": "f_mom", "profit": "f_profit", "dil": "f_dil"}


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "eve_rally.toml", "rb") as f:
        return tomllib.load(f)


def outcomes(drifts) -> OrderedDict[str, dict]:
    """The outcome windows: key -> label, trade (cost deducted), tradable (B3 only), after_news (only releases before the open or
    after the close), the window as (start price, start session, end session, end offset) on the event's sessions."""
    o: OrderedDict[str, dict] = OrderedDict()
    o["react"] = {"label": "T0 reaction: T-1 close to T0 close", "col": "react", "trade": False, "tradable": False, "after_news": False, "win": ("c", "pre", "t0", 0)}
    for h in drifts:
        o[f"drift{h}"] = {"label": f"Drift: T0 close to T0+{h} close", "col": f"drift{h}", "trade": True, "tradable": False, "after_news": False, "win": ("c", "t0", "t0", h)}
    o["B1"] = {"label": "B1: buy T-1 close, sell T0 close (not tradable yet)", "col": "react", "trade": True, "tradable": False, "after_news": False, "win": ("c", "pre", "t0", 0)}
    for h in drifts:
        o[f"B2_{h}"] = {"label": f"B2: buy T-1 close, sell T0+{h} close (not tradable yet)", "col": f"b2_{h}", "trade": True, "tradable": False, "after_news": False, "win": ("c", "pre", "t0", h)}
    o["B3_0"] = {"label": "B3: buy T0 open, sell T0 close", "col": "b3_0", "trade": True, "tradable": True, "after_news": True, "win": ("o", "t0", "t0", 0)}
    for h in drifts:
        o[f"B3_{h}"] = {"label": f"B3: buy T0 open, sell T0+{h} close", "col": f"b3_{h}", "trade": True, "tradable": True, "after_news": True, "win": ("o", "t0", "t0", h)}
    return o


# ----------------------------------------------------------------------------- release time -> T0 / T-1
def _hm(s: str) -> dt.time:
    h, m = s.split(":")
    return dt.time(int(h), int(m))


def locate(index: pd.DatetimeIndex, released_at, sess: dict) -> tuple[int, str] | None:
    """(T0 position in `index`, timing) of a release made at `released_at` (tz-aware), or None when there is no session after it.
    T-1 is the session before T0. A release on a closed day (weekend, holiday) counts as pre-open: the news is out before the
    next open."""
    local = pd.Timestamp(released_at).tz_convert(ZoneInfo(sess["tz"]))
    day = pd.Timestamp(local.date())
    pos = int(index.searchsorted(day))  # first session on or after that date
    on_session = pos < len(index) and index[pos] == day
    t = local.time()
    if on_session and t >= _hm(sess["close"]):
        t0, timing = pos + 1, "after_close"
    elif on_session:
        t0, timing = pos, "pre_open" if t < _hm(sess["open"]) else "market_hours"
    else:
        t0, timing = pos, "pre_open"
    return (t0, timing) if t0 < len(index) else None


def release_times_india(conn, filings: pd.DataFrame, cfg: dict) -> pd.Series:
    """released_at (IST) of each filing: the earliest NSE announcement that is the results release itself (its category / headline
    names results, an outcome of the board meeting or an integrated filing, and not an intimation, a newspaper copy, a call...)
    within `match_days` of the stored filing date. NaT where none is stored."""
    c = cfg["india"]
    out = pd.Series(pd.NaT, index=filings.index, dtype="datetime64[ns, UTC]")
    if filings.empty:
        return out
    lo = pd.Timestamp(filings["filing_date"].min()) - pd.Timedelta(days=c["match_days"] + 1)
    hi = pd.Timestamp(filings["filing_date"].max()) + pd.Timedelta(days=c["match_days"] + 2)
    rows = conn.execute(
        "SELECT symbol, published_at, headline FROM news_items WHERE market = 'IN' AND kind = 'filing' "
        "AND published_at >= %s AND published_at < %s", (lo.to_pydatetime(), hi.to_pydatetime())).fetchall()  # fmt: skip
    inc, exc = [w.lower() for w in c["include"]], [w.lower() for w in c["exclude"]]
    by: dict[str, list] = {}
    for sym, at, head in rows:
        h = (head or "").lower()
        if any(w in h for w in inc) and not any(w in h for w in exc):
            by.setdefault(sym, []).append(pd.Timestamp(at))
    ist = ZoneInfo("Asia/Kolkata")
    for i, r in filings.iterrows():
        cands = by.get(r["symbol"])
        if not cands:
            continue
        f = pd.Timestamp(r["filing_date"]).date()
        near = [t for t in cands if abs((t.tz_convert(ist).date() - f).days) <= c["match_days"]]
        if near:
            out.at[i] = min(near).tz_convert("UTC")
    return out


def release_times_us(conn, filings: pd.DataFrame) -> pd.Series:
    """released_at (UTC) of each filing: the SEC acceptance time stored with its 8-K / 6-K results date (`jineeei us-events`)."""
    out = pd.Series(pd.NaT, index=filings.index, dtype="datetime64[ns, UTC]")
    if filings.empty:
        return out
    got = {(s, pd.Timestamp(d)): pd.Timestamp(t) for s, d, t in conn.execute(
        "SELECT symbol, event_date, released_at FROM event_dates WHERE market = 'US' AND kind = 'results' AND released_at IS NOT NULL")}  # fmt: skip
    for i, r in filings.iterrows():
        t = got.get((r["symbol"], pd.Timestamp(r["filing_date"])))
        if t is not None:
            out.at[i] = t.tz_convert("UTC")
    return out


def timed_filings(conn, market: str, filings: pd.DataFrame, index: pd.DatetimeIndex, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """The filings with their stored release time, T-1 / T0 sessions and timing (see `time_filings`)."""
    fl = filings.reset_index(drop=True)
    at = release_times_india(conn, fl, cfg) if market == "IN" else release_times_us(conn, fl)
    return time_filings(fl, at, index, cfg["sessions"][market])


def time_filings(fl: pd.DataFrame, at: pd.Series, index: pd.DatetimeIndex, sess: dict) -> tuple[pd.DataFrame, dict]:
    """`fl` (symbol, filing_date, ...) with `at`, each one's release time (NaT = none stored): adds `released_at`, `t0_i`, `pre_i`
    (T-1) and `timing`. Events without a release time are dropped, and counted. Filings after the last stored session are not
    events yet (no T0): neither dropped nor counted."""
    fl = fl.reset_index(drop=True)
    at = pd.Series(at.to_numpy(), index=fl.index)
    last = index[-1] if len(index) else None
    past = (pd.to_datetime(fl["filing_date"]) <= last).to_numpy() if last is not None else np.zeros(len(fl), bool)
    keep, t0s, tims = [], [], []
    for i in fl.index:
        if pd.isna(at.iloc[i]):
            continue
        loc = locate(index, at.iloc[i], sess)
        if loc is not None:
            keep.append(i)
            t0s.append(loc[0])
            tims.append(loc[1])
    out = fl.loc[keep].copy()
    out["released_at"] = at.loc[keep].to_numpy()
    out["t0_i"] = np.asarray(t0s, dtype=int)
    out["pre_i"] = out["t0_i"] - 1
    out["timing"] = tims
    n = len(out)
    counts = {"filings": int(past.sum()), "no_release_time": int((past & at.isna().to_numpy()).sum()), "with_release_time": n,
              "timing": {k: int(sum(1 for t in tims if t == k)) for k in TIMINGS},
              "timing_share": {k: (float(sum(1 for t in tims if t == k) / n) if n else None) for k in TIMINGS}}  # fmt: skip
    return out.reset_index(drop=True), counts


# ----------------------------------------------------------------------------- prices
class EvePanel(rs.Panel):
    """The results-study panel plus buys at an open (B3) and a luck-band pool for them."""

    def __init__(self, px: pd.DataFrame):
        super().__init__(px)
        self._open_pool: dict[tuple[int, int], np.ndarray] = {}

    def open_pool(self, a: int, b: int) -> np.ndarray:
        """close(b) / open(a) - 1 of every liquid stock at a: the luck-band pool of a buy at the open of session a."""
        key = (a, b)
        if key not in self._open_pool:
            ok = self.M[a] & np.isfinite(self.A[a]) & (self.A[a] > 0) & np.isfinite(self.C[a])
            ids = np.flatnonzero(ok)
            if len(ids):
                fut = pd.DataFrame(self.C[a : b + 1, ids]).ffill().to_numpy()[-1]
                r = np.clip(fut / self.A[a, ids] - 1, -0.95, 3.0)
                self._open_pool[key] = r[np.isfinite(r)]
            else:
                self._open_pool[key] = np.array([])
        return self._open_pool[key]

    def ret_open(self, k: int, a: int, b: int) -> float:
        """close(b) / open(a) - 1 for one stock (its last close carried forward if it stopped trading)."""
        if a < 0 or b >= self.n or not (np.isfinite(self.A[a, k]) and self.A[a, k] > 0):
            return np.nan
        seg = self.C[a : b + 1, k]
        last = seg[np.isfinite(seg)]
        return float(np.clip(last[-1] / self.A[a, k] - 1, -0.95, 3.0)) if len(last) else np.nan


# ----------------------------------------------------------------------------- the event table
def event_frame(panel: EvePanel, timed: pd.DataFrame, cfg: dict, quarters=None, valuation=None, sectors=None, cashflow=None) -> pd.DataFrame:
    """One row per event (timed filings that have prices around them): the results-study columns (run-ups, drifts, conditions, all
    as of T-1) plus the eve signal, the factors that need no database (b, c, d), the B1/B2/B3 returns. The Evaluator factors (a, e)
    are added by `add_evaluator_flags`. Nothing at or after T0 enters the signal or a factor."""
    p = rs.RParams(drifts=tuple(cfg["drifts"]))
    ev = rs.event_table(panel, timed, p, quarters, valuation, sectors, cashflow)
    if ev.empty:
        return ev
    ev = ev.loc[ev["member"]].reset_index(drop=True)
    if ev.empty:
        return ev
    C, V = panel.C, panel.V
    mom = panel.F["mom12_1"]
    rank = pd.DataFrame(np.where(panel.M, mom, np.nan)).rank(axis=1, pct=True).to_numpy()
    cols = {k: [] for k in ("eve_ret", "eve_ex", "eve_volr", "mom_rank")}
    b2 = {h: [] for h in cfg["drifts"]}
    b3 = {h: [] for h in (0, *cfg["drifts"])}
    for r in ev.itertuples():
        a, t, k = int(r.pre), int(r.t0), int(r.col)
        prev = C[a - 1, k]
        cols["eve_ret"].append(float(C[a, k] / prev - 1) if np.isfinite(prev) and prev > 0 and np.isfinite(C[a, k]) else np.nan)
        cols["eve_ex"].append(cols["eve_ret"][-1] - panel.median(a - 1, a))
        base = np.nanmean(V[a - 20 : a, k]) if a >= 20 else np.nan
        cols["eve_volr"].append(float(V[a, k] / base) if base and np.isfinite(base) and base > 0 else np.nan)
        cols["mom_rank"].append(float(rank[a, k]))
        for h in cfg["drifts"]:
            b2[h].append(panel.ret(k, a, t + h))
        for h, col in b3.items():
            col.append(panel.ret_open(k, t, t + h))
    for name, v in cols.items():
        ev[name] = v
    for h in cfg["drifts"]:
        ev[f"b2_{h}"] = b2[h]
    for h, v in b3.items():
        ev[f"b3_{h}"] = v
    ev["f_200"] = ev["ma200_dist"] > 0
    ev["f_mom"] = ev["mom_rank"] >= 1 - cfg["momentum_top"]
    ev["f_profit"] = ev["prev_growth"] > 0
    ev["f_ev"] = True  # until add_evaluator_flags (a stock the Evaluator could not judge is not "not red": it is set False there)
    ev["f_dil"] = True
    ev["ev_status"] = "not evaluated"
    return ev


def add_evaluator_flags(conn, market: str, ev: pd.DataFrame, cfg: dict) -> dict:
    """Factors (a) and (e) from the Evaluator as of each event's T-1 close: the stored evaluation of that day when there is one,
    else a fresh one as of that day (point in time: the Evaluator reads stored data up to that day). Only events that pass the
    loosest signal are evaluated. An event the Evaluator could not judge fails both factors (and is counted)."""
    from . import evaluator

    xs, vs = min(cfg["thresholds"]), min(cfg["volume_multiples"])
    todo = ev.index[(ev["eve_ex"] >= xs) & (ev["eve_volr"] >= vs)]
    ev["f_ev"], ev["f_dil"], ev["ev_status"] = False, False, "not evaluated"
    out = {"candidates": len(todo), "stored": 0, "recomputed": 0, "not_evaluated": 0, "dates_recomputed": 0}
    if not len(todo):
        return out
    pre_date = ev.loc[todo, "pre_date"].dt.date
    stored: dict[tuple[str, dt.date], tuple] = {}
    for sym, d, verdict, checks in conn.execute(
        "SELECT DISTINCT ON (symbol, as_of) symbol, as_of, verdict, checks FROM evaluations "
        "WHERE market = %s AND symbol = ANY(%s) AND as_of = ANY(%s) ORDER BY symbol, as_of, created_at DESC",
        (market, sorted(set(ev.loc[todo, "symbol"])), sorted(set(pre_date)))):  # fmt: skip
        stored[(sym, d)] = (verdict, checks)

    def apply(i, verdict, checks, how):
        d1 = next((c for c in (checks or []) if c.get("id") == "D1"), None)
        ev.at[i, "f_ev"] = verdict is not None and verdict != "red"
        ev.at[i, "f_dil"] = verdict is not None and not (d1 and d1.get("status") in ("amber", "red"))
        ev.at[i, "ev_status"] = "red" if verdict == "red" else "evaluated" if verdict else "not evaluated"
        out[how] += 1

    missing: dict[dt.date, list] = {}
    for i in todo:
        key = (ev.at[i, "symbol"], ev.at[i, "pre_date"].date())
        if key in stored:
            apply(i, *stored[key], "stored")
        else:
            missing.setdefault(key[1], []).append(i)
    if cfg["evaluator"]["recompute"]:
        for d in sorted(missing)[-int(cfg["evaluator"]["max_dates"]):]:
            idx = missing[d]
            res = {r["symbol"]: r for r in evaluator.evaluate(conn, market, sorted({ev.at[i, "symbol"] for i in idx}), as_of=d)}
            out["dates_recomputed"] += 1
            for i in idx:
                r = res.get(ev.at[i, "symbol"])
                if r is not None and r.get("verdict") is not None:
                    apply(i, r["verdict"], r.get("checks"), "recomputed")
    out["not_evaluated"] = int(len(todo) - out["stored"] - out["recomputed"])
    return out


# ----------------------------------------------------------------------------- one cell
def _verdict(n: int, avg: float | None, band: list | None, min_n: int) -> str:
    if n < min_n or avg is None or not band:
        return "too_few"
    return "above" if avg > band[2] else "below" if avg < band[0] else "inside"


def _band(panel: EvePanel, wins: list[tuple], cost: float, rng, reps: int) -> list[float] | None:
    """95% band (and median) of the average of random liquid stocks over the same windows: window (start kind, a, b)."""
    if not wins:
        return None
    sums, n = np.zeros(reps), 0
    for kind, a, b in wins:
        pool = panel.open_pool(a, b) if kind == "o" else panel.window_pool(a, b)
        if not len(pool):
            continue
        sums += pool[rng.integers(0, len(pool), size=reps)]
        n += 1
    if not n:
        return None
    return [float(x) for x in np.percentile(sums / n - cost, [2.5, 50, 97.5])]


def _values(sub: pd.DataFrame, spec: dict, cost: float) -> tuple[np.ndarray, list[tuple]]:
    """Net returns of the outcome for the events in `sub`, and each one's window (start price, start session, end session), both
    without the events that cannot be followed (not enough later data)."""
    x = sub[spec["col"]].to_numpy(dtype=float)
    ok = np.isfinite(x)
    kind, a_name, b_name, off = spec["win"]
    wins = [(kind, int(a), int(b) + off) for a, b in zip(sub[a_name].to_numpy()[ok], sub[b_name].to_numpy()[ok], strict=True)]
    return x[ok] - cost, wins


def cell_stats(panel: EvePanel, sub: pd.DataFrame, spec: dict, cost: float, rng, cfg: dict) -> dict:
    x, wins = _values(sub, spec, cost if spec["trade"] else 0.0)
    n = len(x)
    out: dict = {"n": n}
    if n:
        out |= {"avg": float(x.mean()), "median": float(np.median(x)), "win": float((x > 0).mean()),
                "ge5": float((x >= 0.05).mean()), "le5": float((x <= -0.05).mean())}  # fmt: skip
    band = _band(panel, wins, cost if spec["trade"] else 0.0, rng, int(cfg["reps"])) if n >= cfg["min_events"] else None
    return out | {"band": band, "verdict": _verdict(n, out.get("avg"), band, int(cfg["min_events"]))}


def _split(ev: pd.DataFrame, share: float) -> tuple[np.ndarray, pd.Timestamp]:
    split = ev["t0_date"].sort_values().iloc[int(len(ev) * share)]
    return (ev["t0_date"] < split).to_numpy(), split


def _key(x: float, v: float, f: str, o: str) -> str:
    return f"x{round(x * 100):g}_v{v:g}_{f}_{o}"


# ----------------------------------------------------------------------------- the study
def study(panel: EvePanel, ev: pd.DataFrame, market: str, cfg: dict, counts: dict | None = None, seed: int = 0) -> dict:
    """The whole study on an event table (no database): timing report, the grid of cells, controls, the chosen cell, breakdowns and
    the incremental check against the 10-session run-up."""
    cost = movers.COSTS.get(market, 0.002)
    min_n = int(cfg["min_events"])
    if ev.empty or len(ev) < min_n:
        return {"ok": False, "market": market, "counts": counts,
                "reason": f"only {len(ev)} results events with a release time and prices around them; needs {min_n}+ "
                          "(India: `jineeei news --days 90` stores the announcements; US: run `jineeei us-events` again to store the acceptance times)"}  # fmt: skip
    rng = np.random.default_rng(seed)
    fit, split = _split(ev, float(cfg["fit_share"]))
    outs = outcomes(cfg["drifts"])
    after = ev["timing"].isin(AFTER_NEWS).to_numpy()
    flags = {"none": np.ones(len(ev), bool)} | {k: ev[c].to_numpy(dtype=bool) for k, c in FLAG_COL.items()}
    flags["combined"] = np.logical_and.reduce([flags[k] for k in FLAG_COL])
    flags = {k: flags[k] for k in FILTERS}
    exs, vol = ev["eve_ex"].to_numpy(dtype=float), ev["eve_volr"].to_numpy(dtype=float)

    def stats(mask: np.ndarray, key: str, periods=("fit", "check")) -> dict:
        spec = outs[key]
        m = mask & after if spec["after_news"] else mask
        res = {}
        for name in periods:
            pm = {"fit": m & fit, "check": m & ~fit, "all": m}[name]
            res[name] = cell_stats(panel, ev.loc[pm], spec, cost, rng, cfg)
        return res

    cells, thin = [], 0
    for x in cfg["thresholds"]:
        for v in cfg["volume_multiples"]:
            rally = (exs >= x) & (vol >= v)
            for fk, fm in flags.items():
                base = rally & fm
                for ok_, spec in outs.items():
                    st = stats(base, ok_)
                    if st["fit"]["n"] + st["check"]["n"] < min_n:
                        thin += 1
                        continue
                    cells.append({"key": _key(x, v, fk, ok_), "x": x, "v": v, "filter": fk, "outcome": ok_, "tradable": spec["tradable"],
                                  "label": f"X {x:.0%}, V {v:g}x, {FILTERS[fk]}: {spec['label']}", **st})  # fmt: skip
    n_cells = len(cfg["thresholds"]) * len(cfg["volume_multiples"]) * len(FILTERS) * len(outs)
    both = [c for c in cells if c["fit"]["n"] >= min_n and c["check"]["n"] >= min_n]
    leads = [c for c in both if c["fit"]["verdict"] == "above" and c["check"]["verdict"] == "above"]
    tradable = [c for c in both if c["tradable"]]
    chosen = max(tradable, key=lambda c: c["fit"]["avg"]) if tradable else None
    best_any = max(both, key=lambda c: c["fit"]["avg"]) if both else None
    ref = chosen or best_any
    cells.sort(key=lambda c: -(c["fit"].get("avg") if c["fit"].get("avg") is not None else -9))
    cell_counts = {"tested": n_cells, "thin": thin, "with_both_periods": len(both), "above_check": sum(c["check"]["verdict"] == "above" for c in both),
                   "above_both": len(leads), "expected_above_one_period": round(float(cfg["chance_per_cell"]) * len(both), 1)}  # fmt: skip

    x0, v0 = min(cfg["thresholds"]), min(cfg["volume_multiples"])
    controls = []

    def control(label: str, mask: np.ndarray, kind: str) -> None:
        row = {"label": label, "kind": kind, "events": int(mask.sum())}
        for ok_ in ("react", *[f"drift{h}" for h in cfg["drifts"]]):
            row[ok_] = stats(mask, ok_, ("all", "fit", "check"))
        controls.append(row)

    control("All results events", np.ones(len(ev), bool), "all")
    control(f"Eve flat (|T-1 excess| under {cfg['flat']:.0%})", np.abs(exs) < cfg["flat"], "flat")
    for x in cfg["thresholds"]:
        control(f"Eve fall (T-1 excess of -{x:.0%} or lower, on {v0:g}x volume)", (exs <= -x) & (vol >= v0), "fall")
    control(f"Eve rally, no factor filter (X {x0:.0%}, V {v0:g}x)", (exs >= x0) & (vol >= v0), "rally")

    out = {
        "ok": True, "market": market, "counts": counts, "events": len(ev), "fit_events": int(fit.sum()), "check_events": int((~fit).sum()),
        "split": split.date().isoformat(), "window": [ev["t0_date"].min().date().isoformat(), ev["t0_date"].max().date().isoformat()],
        "timing": {k: {"events": int((ev["timing"] == k).sum()), "share": float((ev["timing"] == k).mean())} for k in TIMINGS},
        "signal_events": [{"x": x, "v": v, "events": int(((exs >= x) & (vol >= v)).sum()),
                           "combined": int((((exs >= x) & (vol >= v)) & flags["combined"]).sum())} for x in cfg["thresholds"] for v in cfg["volume_multiples"]],
        "cells": cells, "cell_counts": cell_counts, "leads": [c["key"] for c in leads], "chosen": chosen["key"] if chosen else None,
        "reference": ref["key"] if ref else None, "controls": controls, "cost": cost,
        "evaluator_status": {k: int(v) for k, v in ev["ev_status"].value_counts().items()} if "ev_status" in ev else {},
    }
    if ref:
        m = _cell_mask(ev, ref, flags, exs, vol)
        out["breakdown"] = breakdowns(panel, ev, m, ref, outs, cost, cfg)
        out["incremental"] = incremental(ev, fit, m, ref, cfg, rng)
        out["reference_all"] = stats(m, ref["outcome"], ("all",))["all"]
    out["proposal"] = proposal(chosen, cell_counts)
    return out


def _cell_mask(ev, c: dict, flags, exs, vol) -> np.ndarray:
    return (exs >= c["x"]) & (vol >= c["v"]) & flags[c["filter"]]


def proposal(chosen: dict | None, counts: dict) -> dict:
    """A lane is only proposed when the cell chosen on the fit period (a tradable B3 variant) is above its luck band in both periods."""
    if chosen is None:
        return {"lane": "results:eve_rally", "passed": False, "cell": None,
                "reason": "No tradable (B3) cell has 30 events in both the fit and the check period: nothing to judge yet."}
    f, c = chosen["fit"], chosen["check"]
    passed = f["verdict"] == "above" and c["verdict"] == "above"
    bs = lambda b: "no band" if not b else f"band {b[0]:+.2%}..{b[2]:+.2%}"
    what = (f"{chosen['label']}: fit {f['avg']:+.2%} on {f['n']} events ({bs(f['band'])}, {f['verdict']}), "
            f"check {c['avg']:+.2%} on {c['n']} ({bs(c['band'])}, {c['verdict']}), after costs.")  # fmt: skip
    return {"lane": "results:eve_rally", "passed": bool(passed), "cell": chosen["key"],
            "reason": what + (" Above the band in both periods on a tradable variant: you could add a lane (lead). Live use needs near-close prices"
                              " for the signal (the Groww / Alpaca feed)." if passed else
                              f" Not above the band in both periods; {counts['tested']} cells were tested, so some 'above' cells are expected by chance."),
            "verdict": "above" if passed else ("inside" if c["verdict"] == "above" else c["verdict"])}  # fmt: skip


def _agg(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    return {"n": len(x)} | ({"avg": float(x.mean()), "win": float((x > 0).mean())} if len(x) else {})


def breakdowns(panel, ev, mask, ref: dict, outs, cost: float, cfg: dict) -> dict:
    """The reference cell's events by year, size, sector and release timing (n, average, share positive; no band: read them as
    patterns). `thin` marks a group under the minimum."""
    spec = outs[ref["outcome"]]
    m = mask & ev["timing"].isin(AFTER_NEWS).to_numpy() if spec["after_news"] else mask
    sub = ev.loc[m]
    ok = np.isfinite(sub[spec["col"]].to_numpy(dtype=float))
    x, _ = _values(sub, spec, cost if spec["trade"] else 0.0)
    sub = sub.loc[ok].assign(_x=x)
    min_n = int(cfg["min_events"])

    def groups(by) -> list[dict]:
        return [{"group": str(g), **_agg(d["_x"].to_numpy()), "thin": len(d) < min_n} for g, d in sub.groupby(by, sort=True)] if len(sub) else []

    size = pd.cut(sub["size_rank"], [-0.01, 1 / 3, 2 / 3, 1.01], labels=["small", "mid", "large"])
    sec = sub["sector"].fillna("unknown")
    top = sec.value_counts().head(int(cfg["breakdown"]["sectors"])).index
    return {"cell": ref["key"], "events": len(sub), "by_year": groups(sub["year"]), "by_size": groups(size),
            "by_sector": groups(sec.where(sec.isin(top), "other")), "by_timing": groups(sub["timing"])}  # fmt: skip


def incremental(ev: pd.DataFrame, fit: np.ndarray, rally: np.ndarray, ref: dict, cfg: dict, rng) -> dict:
    """Does the eve rally add anything beyond the existing 10-session run-up lane? (1) The results of all events by fifth of the
    10-session run-up (edges from the fit events), with the eve-rally events and the others side by side. (2) A logistic model of
    P(T0 > 0) fitted on the fit events: run-up and the other point-in-time inputs without, and with, the eve-rally inputs; AUC on
    the check events against a shuffled-label band."""
    from .pool_eval import Logit

    min_n = int(cfg["min_events"])
    outs = ["react", f"drift{max(cfg['drifts'])}"]
    x = ev["runup10"].to_numpy(dtype=float)
    out: dict = {"cell": ref["key"], "outcomes": outs, "fifths": None, "model": None}
    fx = x[fit & np.isfinite(x)]
    if len(fx) >= rs.FIFTHS * 6:
        edges = np.quantile(fx, np.linspace(0, 1, rs.FIFTHS + 1)[1:-1])
        q = np.where(np.isfinite(x), np.searchsorted(edges, x, side="right"), -1)
        rows = []
        for b in range(rs.FIFTHS):
            row = {"fifth": b + 1, "range": [None if b == 0 else float(edges[b - 1]), None if b == rs.FIFTHS - 1 else float(edges[b])]}
            for per, pm in (("fit", fit), ("check", ~fit)):
                for o in outs:
                    v = ev[o].to_numpy(dtype=float)
                    for grp, gm in (("rally", rally), ("others", ~rally)):
                        sel = (q == b) & pm & gm & np.isfinite(v)
                        row[f"{per}_{grp}_{o}"] = {"n": int(sel.sum()), "avg": float(v[sel].mean()) if sel.any() else None}
            rows.append(row)
        out["fifths"] = rows
        out["thin_note"] = f"a fifth with fewer than {min_n} eve-rally events in a period is not a verdict"
    y = (ev["react"] > 0).to_numpy(dtype=float)
    base_cols = [c for c in ("runup10", "prerun20", "ma200_dist", "mom12_1", "size_rank", "past_react") if ev[c].notna().sum() >= 50]
    eve = ev.assign(eve_vol_log=np.log1p(ev["eve_volr"].clip(lower=0))).copy()
    eve_cols = ["eve_ex", "eve_vol_log"]
    tr, te = fit & np.isfinite(y), ~fit & np.isfinite(y)
    if len(base_cols) >= 2 and tr.sum() >= 100 and te.sum() >= min_n and len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2:
        res = {}
        for name, cols in (("without", base_cols), ("with", base_cols + eve_cols)):
            X = eve[cols].to_numpy(dtype=float)
            p = Logit().fit(X[tr], y[tr]).predict(X[te])
            res[name] = {"inputs": cols, "auc": rs._auc(p, y[te]), "band": rs._shuffle_band(p, y[te], rng, int(cfg["reps"]))}
        w, wo = res["with"], res["without"]
        res["check_n"], res["fit_n"] = int(te.sum()), int(tr.sum())
        res["verdict_with"] = rs._band_verdict(w["auc"], w["band"], int(te.sum()))
        res["adds"] = bool(res["verdict_with"] == "above" and w["auc"] > wo["auc"])
        out["model"] = res
    return out


# ----------------------------------------------------------------------------- India: a neutral volume pattern
def volume_pattern_india(conn, ev: pd.DataFrame, ref: dict | None, cfg: dict) -> dict | None:
    """India only. Among eve-rally events, the share on abnormal volume with no news or filing stored for the stock that day, next to
    abnormal-volume days without a rally and all events. A description of a pattern in stored data; it says nothing about any
    company (the stored news is not complete)."""
    x0, v0 = (ref["x"], ref["v"]) if ref else (min(cfg["thresholds"]), min(cfg["volume_multiples"]))
    vol = ev["eve_volr"] >= v0
    groups = {"rally": ev.loc[(ev["eve_ex"] >= x0) & vol], "volume_no_rally": ev.loc[vol & (ev["eve_ex"] < x0)], "all": ev}
    syms = sorted(set(ev["symbol"]))
    if not syms:
        return None
    lo, hi = ev["pre_date"].min().to_pydatetime(), ev["pre_date"].max().to_pydatetime() + dt.timedelta(days=1)
    have = {(s, d) for s, d in conn.execute(
        "SELECT DISTINCT symbol, (published_at AT TIME ZONE 'Asia/Kolkata')::date FROM news_items WHERE market = 'IN' "
        "AND symbol = ANY(%s) AND published_at >= %s AND published_at < %s", (syms, lo, hi + dt.timedelta(days=1)))}  # fmt: skip
    out = {"x": x0, "v": v0, "groups": {}}
    for name, g in groups.items():
        none = sum((r.symbol, r.pre_date.date()) not in have for r in g.itertuples())
        out["groups"][name] = {"events": len(g), "no_news": int(none), "share_no_news": float(none / len(g)) if len(g) else None}
    out["note"] = ("A pattern in the stored data, not a statement about any company: the stored news and filings are not complete, "
                   "and a rally on volume with nothing stored can have many causes.")  # fmt: skip
    return out


# ----------------------------------------------------------------------------- running it
def run(conn, market: str, years: int | None = None, cfg: dict | None = None, inp: dict | None = None) -> dict:
    """Loads prices, filings, quarters and release times, builds the event table, adds the Evaluator factors and runs the study."""
    cfg = cfg or load_config()
    years = years or int(cfg["years"])
    inp = inp or rs.load(conn, market, years)
    if not inp.get("ok"):
        return inp
    panel = EvePanel(inp["px"])
    timed, counts = timed_filings(conn, market, inp["filings"], panel.index, cfg)
    ev = event_frame(panel, timed, cfg, inp["quarters"], inp["valuation"], inp["sectors"], inp.get("cashflow"))
    counts["with_prices"] = len(ev)
    counts["no_prices"] = int(len(timed) - len(ev))
    if ev.empty:
        return study(panel, ev, market, cfg, counts)
    counts["evaluator"] = add_evaluator_flags(conn, market, ev, cfg)
    r = study(panel, ev, market, cfg, counts)
    if r.get("ok") and market == "IN":
        ref = next((c for c in r["cells"] if c["key"] == r["reference"]), None)
        r["volume_pattern"] = volume_pattern_india(conn, ev, ref, cfg)
    return r | {"years": years, "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}


def save(conn, r: dict) -> int:
    row = conn.execute(
        "INSERT INTO eve_rally_runs (market, window_start, window_end, result) VALUES (%s, %s, %s, %s::jsonb) RETURNING id",
        (r["market"], r["window"][0], r["window"][1], json.dumps(r, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return row[0]


def latest(conn, market: str) -> dict | None:
    row = conn.execute("SELECT result, id, created_at FROM eve_rally_runs WHERE market = %s ORDER BY created_at DESC, id DESC LIMIT 1", (market,)).fetchone()
    return None if row is None else row[0] | {"run_id": row[1], "stored_at": row[2].isoformat(timespec="seconds")}


# ----------------------------------------------------------------------------- text
def text_report(r: dict) -> str:
    if not r.get("ok"):
        c = r.get("counts") or {}
        extra = f" ({c.get('no_release_time', 0)} of {c.get('filings', 0)} filings have no release time)" if c else ""
        return f"Eve rally · {r.get('market', '')}: {r.get('reason')}{extra}"
    pc = lambda v: "—" if v is None else f"{v:+.2%}"
    c = r["counts"] or {}
    cc = r["cell_counts"]
    L = [f"Rally the day before results · {r['market']} · T0 {r['window'][0]} to {r['window'][1]} · {r['events']} events (fit before {r['split']}: {r['fit_events']}, check: {r['check_events']}) · costs {r['cost']:.2%}",
         f"Release time: {c.get('with_release_time', 0)} of {c.get('filings', 0)} filings have one; {c.get('no_release_time', 0)} dropped (no time stored), {c.get('no_prices', 0)} more had no prices around them. "
         + ", ".join(f"{k.replace('_', ' ')} {v['share']:.0%}" for k, v in r["timing"].items()) + ".",
         (f"Cells: {cc['tested']} tested ({cc['with_both_periods']} with 30+ events in both periods); {cc['above_check']} above the band in the check period, "
          f"{cc['above_both']} in both. About {cc['expected_above_one_period']:g} above in one period are expected by chance.")]  # fmt: skip
    ev_s = r.get("evaluator_status") or {}
    if ev_s:
        L.append("Evaluator as of T-1: " + ", ".join(f"{k} {v}" for k, v in ev_s.items()) + ".")
    L += ["", "Controls (T0 reaction and drift; the band is random liquid stocks over the same sessions):"]
    for row in r["controls"]:
        L.append(f"  {row['label']} - {row['events']} events")
        for k, v in row.items():
            if isinstance(v, dict) and "check" in v:
                ch = v["check"]
                b = ch.get("band")
                L.append(f"     {k:8} all {pc(v['all'].get('avg')):>8} ({v['all']['n']:>5}) check {pc(ch.get('avg')):>8} ({ch['n']:>4}) band {(f'{b[0]:+.2%}..{b[2]:+.2%}' if b else '—'):20} {ch['verdict']}")
    ch_key = r.get("chosen")
    byk = {x["key"]: x for x in r["cells"]}
    L += ["", "Chosen on the fit period (a tradable B3 cell; the check result is the honest number):"]
    if ch_key:
        x = byk[ch_key]
        L.append(f"  {x['label']}")
        for per in ("fit", "check"):
            p = x[per]
            b = p.get("band")
            L.append(f"    {per:5} n {p['n']:>4}  avg {pc(p.get('avg')):>8}  won {p.get('win', 0):.0%}  band {(f'{b[0]:+.2%}..{b[2]:+.2%}' if b else '—')}  {p['verdict']}")
    else:
        L.append("  none: no tradable cell has 30+ events in both periods.")
    L += ["", "Best 12 cells by the fit period (n >= 30 in both):", f"  {'cell':74} {'fit avg':>8} {'fit n':>5} {'chk avg':>8} {'chk n':>5}  check"]
    shown = [x for x in r["cells"] if x["fit"]["n"] >= 30 and x["check"]["n"] >= 30][:12]
    for x in shown:
        L.append(f"  {x['label'][:74]:74} {pc(x['fit'].get('avg')):>8} {x['fit']['n']:>5} {pc(x['check'].get('avg')):>8} {x['check']['n']:>5}  {x['check']['verdict']}{' *' if x['key'] in r['leads'] else ''}")
    L.append("  (* above the band in both periods)")
    inc = r.get("incremental") or {}
    if inc.get("model"):
        m = inc["model"]
        L += ["", f"Incremental: P(T0 > 0), fit {m['fit_n']} / check {m['check_n']} events",
              f"  without the eve inputs AUC {m['without']['auc']:.3f} (shuffled {m['without']['band'][0]:.3f}..{m['without']['band'][2]:.3f})",
              f"  with the eve inputs    AUC {m['with']['auc']:.3f} (shuffled {m['with']['band'][0]:.3f}..{m['with']['band'][2]:.3f}) {m['verdict_with']}; adds: {'yes' if m['adds'] else 'no'}"]
    vp = r.get("volume_pattern")
    if vp:
        L += ["", f"India, volume pattern (X {vp['x']:.0%}, V {vp['v']:g}x): " + "; ".join(
            f"{k.replace('_', ' ')} {g['no_news']}/{g['events']} with no stored news or filing that day ({g['share_no_news']:.0%})" for k, g in vp["groups"].items() if g["share_no_news"] is not None), "  " + vp["note"]]
    L += ["", "Proposal (never applied; you set a lane's status):", f"  {r['proposal']['reason']}"]
    return "\n".join(L)
