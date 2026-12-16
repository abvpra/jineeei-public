"""52-week-low break: what follows a close below the stock's yearly low?

The owner's case: HDFCBANK (bought at its yearly low, ~712) and MARUTI (~11,780) both closed about 6% below those lows
(27 Oct / 23 Oct 2026) and then rallied back. Was that a shakeout or a breakdown, and what should a holder have done?

Event (point in time): the first close below the lowest close of the 252 sessions before that day (the "old low"), for a stock in
the liquid universe that day. After an event the same stock cannot have another for `cooldown` sessions. Nothing after the break
close is used to define the event, its depth or its group.

Groups: size (top `top_n` liquid stocks by 20-session average traded value on the break day, or the rest, or all) and depth below
the old low in units of the stock's normal weekly move (daily standard deviation of the 60 sessions before the break x sqrt(5)),
"at least" 0 / 0.5 / 1 / 1.5 / 2.

Outcomes, all measured from the break close (per unit of the position's value at that close, costs deducted for trades):
  reclaim 5 / 10 / 20   share of breaks with a close back above the old low within that many sessions
  (a) sell at the break close      shown as the result against holding (sell minus hold); the cash result is just the sale cost
  (b) hold                         close at +h sessions / break close - 1 (no trade, no cost)
  (c) buy back on the reclaim      sell at the break close, buy back on the first close above the old low within `buyback_window`
                                   sessions (stay in cash if none), value at +h sessions
  (d) add a third at the break     (b) plus `add_fraction` of the position bought at the break close
  h = 20 and 60 sessions. For each: average, median, the 5th percentile and the mean of the worst 5% ("worst 5%").

Luck band: for every event a random day of the same stock (liquid, with 60 sessions of later data) gets the same outcome, with the
old low placed at the same distance above that day's close as in the event. The mean of those draws over the cell's events, 200
times, gives the 95% band. Fit / check: the first 60% of the events by date choose, the rest check; a cell needs 30 events in a
period for a verdict. Plan defaults (proof-line depth, buy-back window) are proposals: they change nothing until the owner runs
`jineeei low-break-approve`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import tomllib
from collections import OrderedDict

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import movers

GROUPS = OrderedDict([("all", "all liquid stocks"), ("top", "top {n} by traded value"), ("rest", "the rest")])
PLAN_FILE = "low_break_plan.toml"


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "low_break.toml", "rb") as f:
        cfg = tomllib.load(f)
    cfg["buyback_window"] = min(int(cfg["buyback_window"]), min(cfg["horizons"]))
    return cfg


def outcome_keys(cfg: dict) -> list[str]:
    ks = [f"reclaim{w}" for w in cfg["reclaim_windows"]]
    for h in cfg["horizons"]:
        ks += [f"sell{h}", f"hold{h}", f"buy{h}", f"add{h}"]
    return ks


def label(key: str) -> str:
    if key.startswith("reclaim"):
        return f"back above the old low within {key[7:]} sessions"
    kind, h = key.rstrip("0123456789"), key.lstrip("abcdefghijklmnopqrstuvwxyz")
    return {"sell": f"(a) sell at the break close, against holding, {h} sessions", "hold": f"(b) hold {h} sessions",
            "buy": f"(c) buy back on the reclaim close, {h} sessions", "add": f"(d) add a third at the break, {h} sessions"}[kind]


# ----------------------------------------------------------------------------- prices
class LowPanel:
    """Wide matrices of split-adjusted closes, the liquid mask and the size rank (by traded value)."""

    def __init__(self, px: pd.DataFrame, cfg: dict):
        w = movers.wide_frames(px)
        self.index = pd.DatetimeIndex(w["close"].index)
        self.cols = w["close"].columns
        self.symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
        self.C = w["close"].to_numpy(dtype=float)
        self.M = w["member"].to_numpy().astype(bool)
        self.Cf = pd.DataFrame(self.C).ffill().to_numpy()  # the last close carried forward (a stock that stopped trading)
        raw = self.C / w["factor"].fillna(1.0).to_numpy(dtype=float)  # unadjusted close: traded value must not move with a split
        sw = int(cfg["size_window"])
        tv = pd.DataFrame(raw * w["volume"].to_numpy(dtype=float)).rolling(sw, min_periods=max(sw // 2, 1)).mean()
        tv = tv.where(self.M)
        self.size_rank = tv.rank(axis=1, ascending=False, method="first").to_numpy(dtype=float)
        pos = {iid: k for k, iid in enumerate(self.cols)}
        self.sym_cols: dict[str, list[int]] = {}
        for iid, s in self.symbols.items():
            if iid in pos:
                self.sym_cols.setdefault(s, []).append(pos[iid])
        self._mkt: dict[tuple[int, int], float] = {}

    @property
    def n(self) -> int:
        return len(self.index)

    def market_ret(self, a: int, b: int) -> float:
        """Median close(b)/close(a) - 1 of the liquid stocks at a (what an average liquid stock did over the same sessions)."""
        if (a, b) not in self._mkt:
            ok = self.M[a] & np.isfinite(self.C[a]) & (self.C[a] > 0)
            r = np.clip(self.Cf[b, ok] / self.C[a, ok] - 1, -0.95, 3.0) if ok.any() else np.array([])
            r = r[np.isfinite(r)]
            self._mkt[(a, b)] = float(np.median(r)) if len(r) else np.nan
        return self._mkt[(a, b)]


# ----------------------------------------------------------------------------- the events
def break_frame(C: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    """For every stock and session: the old low (lowest close of the 252 sessions BEFORE it), the normal weekly move (from the 60
    sessions before it) and whether the close is below the old low. Only earlier sessions feed a value (point in time)."""
    df = pd.DataFrame(C)
    low = df.shift(1).rolling(int(cfg["low_window"]), min_periods=int(cfg["min_history"])).min().to_numpy()
    vw = int(cfg["vol_window"])
    sd = df.pct_change(fill_method=None).shift(1).rolling(vw, min_periods=max(vw * 2 // 3, 2)).std().to_numpy()
    weekly = sd * math.sqrt(float(cfg["week"]))
    with np.errstate(invalid="ignore"):
        brk = np.isfinite(C) & np.isfinite(low) & (low > 0) & (C < low) & np.isfinite(weekly) & (weekly > 0)
    return {"low": low, "weekly": weekly, "brk": brk}


def events(panel: LowPanel, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """One row per break of a liquid stock (first one, then `cooldown` quiet sessions): stock column k, session t, old low,
    close, depth (fraction and in weekly moves), size rank. `counts` says what was dropped."""
    bf = break_frame(panel.C, cfg)
    raw = bf["brk"] & panel.M
    cd = int(cfg["cooldown"])
    rows, n_raw = [], int(raw.sum())
    for k in np.flatnonzero(raw.any(axis=0)):
        last = -10**9
        for t in np.flatnonzero(raw[:, k]):
            if t - last > cd:
                rows.append((k, int(t)))
                last = t
    ev = pd.DataFrame(rows, columns=["k", "t"])
    counts = {"liquid_break_days": n_raw, "events": len(ev), "dropped_by_cooldown": n_raw - len(ev)}
    if ev.empty:
        return ev, counts
    k, t = ev["k"].to_numpy(), ev["t"].to_numpy()
    ev["date"] = panel.index[t]
    ev["symbol"] = panel.symbols.reindex(panel.cols[k]).to_numpy()
    ev["close"] = panel.C[t, k]
    ev["low"] = bf["low"][t, k]
    ev["depth"] = (ev["low"] - ev["close"]) / ev["low"]
    ev["units"] = ev["depth"] / bf["weekly"][t, k]
    ev["rank"] = panel.size_rank[t, k]
    ev["top"] = ev["rank"] <= int(cfg["top_n"])
    ev["gap"] = ev["low"] / ev["close"]  # old low / break close: how far above the close the low sits
    return ev, counts


# ----------------------------------------------------------------------------- outcomes
def outcome_arrays(panel: LowPanel, k: np.ndarray, t: np.ndarray, gap: np.ndarray, cfg: dict, cost: float) -> dict[str, np.ndarray]:
    """The outcomes for rows (stock column, session, old low / close). NaN where the later sessions are not all there yet."""
    C, Cf, n = panel.C, panel.Cf, panel.n
    c0 = C[t, k]
    low = c0 * gap
    leg = cost / 2
    bw = int(cfg["buyback_window"])
    maxw = max([*cfg["reclaim_windows"], bw])
    idx = t[:, None] + np.arange(1, maxw + 1)[None, :]
    vals = C[np.minimum(idx, n - 1), k[:, None]]
    with np.errstate(invalid="ignore"):
        above = (idx < n) & (vals > low[:, None])
    first = np.where(above.any(axis=1), above.argmax(axis=1) + 1, 0)  # session offset of the first close above the old low
    out: dict[str, np.ndarray] = {}
    for w in cfg["reclaim_windows"]:
        r = above[:, :w].any(axis=1).astype(float)
        r[t + w >= n] = np.nan
        out[f"reclaim{w}"] = r
    got = (first > 0) & (first <= bw)
    c_r = C[np.minimum(t + np.maximum(first, 1), n - 1), k]
    f = float(cfg["add_fraction"])
    for h in cfg["horizons"]:
        end = Cf[np.minimum(t + h, n - 1), k]
        with np.errstate(invalid="ignore", divide="ignore"):
            hold = np.clip(end / c0 - 1, -0.95, 3.0)
            buy = np.where(got, (1 - leg) * (1 - leg) * end / c_r - 1, -leg)
        add = hold * (1 + f) - f * leg
        sell = -leg - hold
        late = t + h >= n
        for name, arr in (("sell", sell), ("hold", hold), ("buy", buy), ("add", add)):
            arr = arr.astype(float)
            arr[late] = np.nan
            out[f"{name}{h}"] = arr
    return out


def real_outcomes(panel: LowPanel, ev: pd.DataFrame, cfg: dict, cost: float) -> dict[str, np.ndarray]:
    k, t = ev["k"].to_numpy(), ev["t"].to_numpy()
    out = outcome_arrays(panel, k, t, ev["gap"].to_numpy(), cfg, cost)
    for h in cfg["horizons"]:  # what an average liquid stock did over the same sessions (to read (b) as excess)
        out[f"mkt{h}"] = np.array([panel.market_ret(int(a), int(a) + h) if a + h < panel.n else np.nan for a in t])
    return out


def luck_draws(panel: LowPanel, ev: pd.DataFrame, cfg: dict, cost: float, rng, reps: int) -> dict[str, np.ndarray]:
    """For each event, `reps` random days of the same stock (liquid, with the longest horizon of later data), the outcomes there with
    the old low the same distance above that day's close: arrays of shape (events, reps)."""
    bf = break_frame(panel.C, cfg)
    last_day = panel.n - 1 - max(cfg["horizons"])
    ok = panel.M & np.isfinite(panel.C) & np.isfinite(bf["low"])
    ok[last_day + 1 :] = False
    E = len(ev)
    days = np.full((E, reps), -1, dtype=np.int32)
    ks = ev["k"].to_numpy()
    for kk in np.unique(ks):
        cand = np.flatnonzero(ok[:, kk])
        if len(cand):
            ii = np.flatnonzero(ks == kk)
            days[ii] = cand[rng.integers(0, len(cand), size=(len(ii), reps))]
    keys = [k for k in outcome_keys(cfg)]
    draws = {key: np.full((E, reps), np.nan, dtype=np.float32) for key in keys}
    gap = ev["gap"].to_numpy()
    step = max(1, 250_000 // max(E, 1))
    for a in range(0, reps, step):
        b = min(reps, a + step)
        d = days[:, a:b]
        valid = d >= 0
        kk = np.repeat(ks[:, None], b - a, axis=1)[valid]
        res = outcome_arrays(panel, kk, d[valid].astype(int), np.repeat(gap[:, None], b - a, axis=1)[valid], cfg, cost)
        for key in keys:
            blk = np.full(d.shape, np.nan, dtype=np.float32)
            blk[valid] = res[key]
            draws[key][:, a:b] = blk
    return draws


# ----------------------------------------------------------------------------- cells
def verdict(n: int, avg: float | None, band: list | None, min_n: int) -> str:
    if n < min_n or avg is None or not band:
        return "too_few"
    return "above" if avg > band[2] else "below" if avg < band[0] else "inside"


def _band(draws: np.ndarray, rows: np.ndarray) -> list[float] | None:
    sub = draws[rows]
    sub = sub[np.isfinite(sub).any(axis=1)] if len(sub) else sub
    if not len(sub):
        return None
    m = np.nanmean(sub, axis=0)
    m = m[np.isfinite(m)]
    return [float(x) for x in np.percentile(m, [2.5, 50, 97.5])] if len(m) else None


def cell_stat(key: str, real: np.ndarray, draws: dict | None, mask: np.ndarray, cfg: dict) -> dict:
    x = real[key][mask]
    x = x[np.isfinite(x)]
    out: dict = {"n": len(x)}
    if len(x):
        out["avg"] = float(x.mean())
        if not key.startswith("reclaim"):
            p5 = float(np.percentile(x, 5))
            out |= {"median": float(np.median(x)), "win": float((x > 0).mean()), "p5": p5, "worst5": float(x[x <= p5].mean())}
            if key.startswith("hold"):
                h = key[4:]
                m = real[f"mkt{h}"][mask]
                y = real[key][mask]
                ok = np.isfinite(y) & np.isfinite(m)
                if ok.any():
                    out["mkt_avg"] = float(m[ok].mean())
                    out["excess_avg"] = float((y[ok] - m[ok]).mean())
    band = None
    if draws is not None and len(x) >= int(cfg["min_events"]):
        rows = np.flatnonzero(mask & np.isfinite(real[key]))
        band = _band(draws[key], rows)
    out["band"] = band
    out["verdict"] = verdict(len(x), out.get("avg"), band, int(cfg["min_events"]))
    return out


def _split(ev: pd.DataFrame, share: float) -> tuple[np.ndarray, pd.Timestamp]:
    split = ev["date"].sort_values().iloc[int(len(ev) * share)]
    return (ev["date"] < split).to_numpy(), split


def _dkey(x: float) -> str:
    return f"{x:g}"


def study(panel: LowPanel, ev: pd.DataFrame, counts: dict, market: str, cfg: dict, seed: int = 0) -> dict:
    """The whole study on an event table (no database)."""
    cost = movers.COSTS.get(market, 0.002)
    min_n = int(cfg["min_events"])
    if ev.empty or len(ev) < min_n:
        return {"ok": False, "market": market, "counts": counts,
                "reason": f"only {len(ev)} breaks of a 252-session low in the liquid universe; needs {min_n}+ (more price history would help)"}  # fmt: skip
    rng = np.random.default_rng(seed)
    fit, split = _split(ev, float(cfg["fit_share"]))
    real = real_outcomes(panel, ev, cfg, cost)
    draws = luck_draws(panel, ev, cfg, cost, rng, int(cfg["reps"]))
    units = ev["units"].to_numpy(dtype=float)
    gmask = {"all": np.ones(len(ev), bool), "top": ev["top"].to_numpy(bool), "rest": ~ev["top"].to_numpy(bool)}
    keys = outcome_keys(cfg)
    rows = []
    for g, gm in gmask.items():
        for x in cfg["depths"]:
            m = gm & (units >= x)
            row = {"group": g, "depth": x, "events": {"fit": int((m & fit).sum()), "check": int((m & ~fit).sum()), "all": int(m.sum())},
                   "outcomes": {}}  # fmt: skip
            for key in keys:
                row["outcomes"][key] = {"fit": cell_stat(key, real, draws, m & fit, cfg), "check": cell_stat(key, real, draws, m & ~fit, cfg),
                                        "all": cell_stat(key, real, None, m, cfg)}  # fmt: skip
            rows.append(row)
    tested = [(r, k) for r in rows for k in keys if r["events"]["fit"] >= min_n and r["events"]["check"] >= min_n]
    both = [(r, k) for r, k in tested if r["outcomes"][k]["fit"]["n"] >= min_n and r["outcomes"][k]["check"]["n"] >= min_n]
    above_both = sum(r["outcomes"][k]["fit"]["verdict"] == "above" and r["outcomes"][k]["check"]["verdict"] == "above" for r, k in both)
    below_both = sum(r["outcomes"][k]["fit"]["verdict"] == "below" and r["outcomes"][k]["check"]["verdict"] == "below" for r, k in both)
    cell_counts = {"tested": len(rows) * len(keys), "with_both_periods": len(both), "above_both": int(above_both), "below_both": int(below_both),
                   "expected_one_period": round(float(cfg["chance_per_cell"]) * len(both), 1)}  # fmt: skip
    day_counts = ev["date"].value_counts()
    prop = {g: proposal_for(rows, g, cfg) for g in GROUPS}
    return {
        "ok": True, "market": market, "counts": counts, "events": len(ev), "fit_events": int(fit.sum()), "check_events": int((~fit).sum()),
        "split": split.date().isoformat(), "window": [ev["date"].min().date().isoformat(), ev["date"].max().date().isoformat()],
        "cost": cost, "top_n": int(cfg["top_n"]), "buyback_window": int(cfg["buyback_window"]), "rows": rows, "cell_counts": cell_counts,
        "clustering": {"busiest_10_days_share": float(day_counts.head(10).sum() / len(ev)), "busiest_day": day_counts.index[0].date().isoformat(),
                       "busiest_day_events": int(day_counts.iloc[0])},
        "units": {"median_depth_pct": float(ev["depth"].median()), "median_units": float(np.nanmedian(units))},
        "proposal": prop, "plan": prop[cfg["proposal"]["size_group"]], "cases": case_lines(panel, ev, cfg, market),
        "weekly_move_note": "a normal weekly move = daily standard deviation of the 60 sessions before the break x sqrt(5)",
    }


# ----------------------------------------------------------------------------- the plan defaults
def _row(rows: list[dict], group: str, depth: float) -> dict | None:
    return next((r for r in rows if r["group"] == group and abs(r["depth"] - depth) < 1e-9), None)


def proposal_for(rows: list[dict], group: str, cfg: dict) -> dict:
    """Holding-plan defaults for a size group, chosen on the fit period; the check period must agree for a default to pass.
    Proof-line depth: the shallowest depth (weekly moves) where holding 20 sessions is below the luck band (a break that deep has
    been followed by a loss, so it is a real breakdown). Buy-back window: the shortest reclaim window whose share of breaks (at the
    buy-back depth) is above the luck band and at least `min_reclaim_share`."""
    p, mn = cfg["proposal"], int(cfg["min_events"])
    out: dict = {"group": group, "proof_depth": None, "buyback_window": None, "proof": {}, "buyback": {}}
    key = p["proof_outcome"]
    cand = None
    for x in sorted(d for d in cfg["depths"] if d > 0):
        r = _row(rows, group, x)
        o = r["outcomes"][key] if r else None
        if o and o["fit"]["n"] >= mn and o["fit"]["verdict"] == "below":
            cand = (x, o)
            break
    if cand is None:
        out["proof"] = {"passed": False, "reason": f"No depth has {mn}+ events in the fit period with holding below the luck band: no depth is proven to be a real breakdown."}
    else:
        x, o = cand
        ok = o["check"]["n"] >= mn and o["check"]["verdict"] == "below"
        out["proof"] = {"passed": ok, "depth": x, "fit": o["fit"], "check": o["check"],
                        "reason": f"At least {x:g} weekly moves below the old low: {key} fit {o['fit']['avg']:+.2%} on {o['fit']['n']} breaks (below the band); "
                                  f"check {o['check'].get('avg', float('nan')):+.2%} on {o['check']['n']} ({o['check']['verdict']})."}  # fmt: skip
        if ok:
            out["proof_depth"] = x
    bd = float(p["buyback_depth"])
    r = _row(rows, group, bd)
    cand = None
    for w in cfg["reclaim_windows"]:
        o = r["outcomes"][f"reclaim{w}"] if r else None
        if o and o["fit"]["n"] >= mn and o["fit"]["verdict"] == "above" and o["fit"]["avg"] >= float(p["min_reclaim_share"]):
            cand = (w, o)
            break
    if cand is None:
        out["buyback"] = {"passed": False, "depth": bd, "reason": f"At least {bd:g} weekly moves below: no window has {mn}+ breaks in the fit period with "
                          f"{float(p['min_reclaim_share']):.0%}+ back above the old low and above the luck band: no buy-back window proven."}  # fmt: skip
    else:
        w, o = cand
        ok = o["check"]["n"] >= mn and o["check"]["verdict"] == "above" and o["check"]["avg"] >= float(p["min_reclaim_share"])
        out["buyback"] = {"passed": ok, "depth": bd, "window": w, "fit": o["fit"], "check": o["check"],
                          "reason": f"At least {bd:g} weekly moves below: back above the old low within {w} sessions in {o['fit']['avg']:.0%} of {o['fit']['n']} "
                                    f"breaks (fit, above the band); check {o['check'].get('avg', float('nan')):.0%} on {o['check']['n']} ({o['check']['verdict']})."}  # fmt: skip
        if ok:
            out["buyback_window"] = w
    return out


def case_lines(panel: LowPanel, ev: pd.DataFrame, cfg: dict, market: str) -> list[dict]:
    """The owner's cases (config [cases.<market>]): the stock's break nearest before the stated date, if the data has it."""
    out = []
    for c in (cfg.get("cases") or {}).get(market, []):
        row = {"symbol": c["symbol"], "date": str(c["date"]), "found": False}
        cols = panel.sym_cols.get(c["symbol"], [])
        if cols and not ev.empty:
            d = pd.Timestamp(str(c["date"]))
            sub = ev[ev["k"].isin(cols) & (ev["date"] <= d + dt.timedelta(days=3)) & (ev["date"] >= d - dt.timedelta(days=21))]
            if len(sub):
                e = sub.iloc[-1]
                k, t = int(e["k"]), int(e["t"])
                after = panel.C[t + 1 :, k]
                hit = np.flatnonzero(np.isfinite(after) & (after > e["low"]))
                row |= {"found": True, "break_date": e["date"].date().isoformat(), "old_low": float(e["low"]), "close": float(e["close"]),
                        "depth_pct": float(e["depth"]), "units": float(e["units"]), "reclaimed_after": int(hit[0]) + 1 if len(hit) else None,
                        "sessions_since": int(panel.n - 1 - t)}  # fmt: skip
        out.append(row)
    return out


# ----------------------------------------------------------------------------- running it
def load(conn, market: str, years: int) -> dict:
    from . import data
    from . import results_study as rs

    end = rs.last_session(conn, market)
    if end is None:
        return {"ok": False, "reason": f"no {market} prices yet"}
    start = end - dt.timedelta(days=int(365.25 * years))
    px = data.prices(market, start, end, universe=f"{market}_LIQ", history_days=400, conn=conn)
    if px.empty:
        return {"ok": False, "reason": f"no {market}_LIQ universe snapshots in this period"}
    return {"ok": True, "px": px, "end": end}


def run(conn, market: str, years: int | None = None, cfg: dict | None = None, inp: dict | None = None) -> dict:
    cfg = cfg or load_config()
    years = years or int(cfg["years"])
    inp = inp or load(conn, market, years)
    if not inp.get("ok"):
        return inp
    panel = LowPanel(inp["px"], cfg)
    ev, counts = events(panel, cfg)
    r = study(panel, ev, counts, market, cfg)
    return r | {"years": years, "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}


def save(conn, r: dict) -> int:
    row = conn.execute(
        "INSERT INTO low_break_runs (market, window_start, window_end, result) VALUES (%s, %s, %s, %s::jsonb) RETURNING id",
        (r["market"], r["window"][0], r["window"][1], json.dumps(r, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return row[0]


def latest(conn, market: str) -> dict | None:
    row = conn.execute("SELECT result, id, created_at FROM low_break_runs WHERE market = %s ORDER BY created_at DESC, id DESC LIMIT 1", (market,)).fetchone()
    return None if row is None else row[0] | {"run_id": row[1], "stored_at": row[2].isoformat(timespec="seconds")}


# ----------------------------------------------------------------------------- the plan file (owner's approval)
def plan_path():
    return CONFIG_DIR / PLAN_FILE


def plan_text(results: dict[str, dict], old: dict | None = None) -> str:
    """config/low_break_plan.toml with approved = false: the proof-line depth and buy-back window per market. A market that failed to
    pass keeps no value (the plan then says nothing for it). Markets not in `results` keep what the old file had."""
    old = old or {}
    L = ["# Holding-plan defaults from the 52-week-low break study (`jineeei low-break --write-config`).",
         "# Nothing reads this until approved = true (`jineeei low-break-approve`). A new proposal resets approved to false.",
         "approved = false", ""]  # fmt: skip
    for m in ("IN", "US"):
        r = results.get(m)
        if r and r.get("ok"):
            plan = r["plan"]
            vals = {"proof_depth": plan.get("proof_depth"), "buyback_window": plan.get("buyback_window"), "study": (r.get("computed") or "")[:10],
                    "group": plan["group"], "events": r["events"]}  # fmt: skip
            note = [plan["proof"].get("reason", ""), plan["buyback"].get("reason", "")]
        elif isinstance(old.get(m), dict):
            vals, note = old[m], []
        else:
            continue
        L.append(f"[{m}]")
        for k, v in vals.items():
            if v is None:
                continue
            L.append(f"{k} = {json.dumps(v)}")
        for s in note:
            if s:
                L.append("# " + s.replace("\n", " "))
        L.append("")
    return "\n".join(L)


def load_plan(market: str) -> dict | None:
    """{proof_depth, buyback_window, ...} when the plan file is approved and has a value for the market, else None."""
    f = plan_path()
    if not f.exists():
        return None
    try:
        d = tomllib.loads(f.read_text())
    except (tomllib.TOMLDecodeError, OSError):
        return None
    m = d.get(market)
    if not d.get("approved") or not isinstance(m, dict) or (m.get("proof_depth") is None and m.get("buyback_window") is None):
        return None
    return m


def set_approved(on: bool) -> str:
    import re

    f = plan_path()
    if not f.exists():
        return f"{f} does not exist yet: run `jineeei low-break --market all --write-config` first."
    want = "true" if on else "false"
    t = f.read_text()
    m = re.search(r"^approved = (true|false)[ \t]*$", t, re.MULTILINE)  # the setting line only, not the comments
    if m is None:
        return f"{f} has no approved = line: write a new proposal with `jineeei low-break --write-config`."
    if m.group(1) == want:
        return f"{f} already says approved = {want}."
    f.write_text(t[: m.start()] + f"approved = {want}" + t[m.end() :])
    return f"{f}: approved = {want}." + (" Restart the web service (jineeei-web) so the pages pick it up." if on else "")


def holding_line(conn, market: str, symbol: str, D: dt.date, plan: dict, cfg: dict | None = None) -> dict | None:
    """Information for one holding (never advice): a break of its 252-session low within the buy-back window, with the plan's proof
    line and window. None when there is no recent break or too little price history."""
    from . import data

    cfg = cfg or load_config()
    px = data.prices(market, D - dt.timedelta(days=int(cfg["low_window"] * 1.6) + 60), D, symbols=[symbol], conn=conn)
    if px.empty:
        return None
    px = px.sort_values("trade_date")
    C = pd.to_numeric(px["adj_close"], errors="coerce").to_numpy(dtype=float).reshape(-1, 1)
    dates = pd.DatetimeIndex(px["trade_date"])
    bf = break_frame(C, cfg)
    brk = np.flatnonzero(bf["brk"][:, 0])
    if not len(brk):
        return None
    cd, evs, last = int(cfg["cooldown"]), [], -10**9
    for t in brk:
        if t - last > cd:
            evs.append(int(t))
            last = int(t)
    t = evs[-1]
    n = len(C)
    window = int(plan.get("buyback_window") or cfg["buyback_window"])
    since = n - 1 - t
    low, close = float(bf["low"][t, 0]), float(C[t, 0])
    units = (low - close) / low / float(bf["weekly"][t, 0])
    now = float(C[-1, 0])
    if since > max(window, 5) and now > low:
        return None  # an old break that was reclaimed long ago
    depth_pct = (low - close) / low
    pd_ = plan.get("proof_depth")
    bits = [f"closed {depth_pct:.1%} ({units:.1f} weekly moves) below its 252-session low of {low:,.2f} on {dates[t]:%d %b}"]
    bits.append("back above it" if now > low else f"still {1 - now / low:.1%} below it")
    if pd_ is not None:
        bits.append(f"plan proof line {pd_:g} weekly moves: " + ("past it" if units >= float(pd_) else "not past it"))
    if plan.get("buyback_window"):
        bits.append(f"plan buy-back window {int(plan['buyback_window'])} sessions: " + (f"session {since} of {int(plan['buyback_window'])}" if since <= int(plan["buyback_window"]) else "over"))
    return {"break_date": dates[t].date().isoformat(), "units": units, "depth": depth_pct, "old_low": low, "sessions_since": since,
            "reclaimed": bool(now > low), "text": "; ".join(bits) + ". Information only: it never raises a sell."}  # fmt: skip


# ----------------------------------------------------------------------------- text
def _pc(v) -> str:
    return "—" if v is None else f"{v:+.2%}"


def _stat_line(key: str, o: dict) -> str:
    def one(p):
        if not p.get("n"):
            return f"{'—':>8} (   0)"
        v = f"{p['avg']:.0%}" if key.startswith("reclaim") else _pc(p["avg"])
        return f"{v:>8} ({p['n']:>4})"

    ch = o["check"]
    b = ch.get("band")
    bs = "—" if not b else (f"{b[0]:.0%}..{b[2]:.0%}" if key.startswith("reclaim") else f"{b[0]:+.2%}..{b[2]:+.2%}")
    tail = "" if key.startswith("reclaim") or not ch.get("n") else f"  worst 5%: p5 {_pc(ch['p5'])}, mean {_pc(ch['worst5'])}"
    return f"    {label(key)[:62]:62} fit {one(o['fit'])}  check {one(ch)}  band {bs:17} {ch['verdict']}{tail}"


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return f"52-week-low break · {r.get('market', '')}: {r.get('reason')}"
    c, cc = r["counts"], r["cell_counts"]
    L = [
        (f"52-week-low break · {r['market']} · {r['window'][0]} to {r['window'][1]} · {r['events']} breaks (fit before {r['split']}: {r['fit_events']}, "
         f"check: {r['check_events']}) · costs {r['cost']:.2%} round trip"),
        (f"A break = the first close below the lowest close of the 252 sessions before it, liquid stock. {c['liquid_break_days']} liquid break days, "
         f"{c['dropped_by_cooldown']} dropped as part of an earlier break (cooldown). Median depth {r['units']['median_depth_pct']:.1%} = "
         f"{r['units']['median_units']:.1f} normal weekly moves."),
        (f"Clustering: the 10 busiest days hold {r['clustering']['busiest_10_days_share']:.0%} of the breaks (busiest {r['clustering']['busiest_day']}: "
         f"{r['clustering']['busiest_day_events']}); read (b) against the market's own move (excess below)."),
        (f"Cells: {cc['tested']} outcome cells, {cc['with_both_periods']} with 30+ events in both periods; above the band in both periods {cc['above_both']}, "
         f"below in both {cc['below_both']}; about {cc['expected_one_period']:g} would be above in one period by chance."),
    ]
    for cs in r.get("cases") or []:
        if cs["found"]:
            L.append(f"Case {cs['symbol']}: break {cs['break_date']}, close {cs['close']:,.2f} vs old low {cs['old_low']:,.2f} ({cs['depth_pct']:.1%} below, "
                     f"{cs['units']:.1f} weekly moves); " + (f"back above it after {cs['reclaimed_after']} sessions" if cs["reclaimed_after"] else f"not back above it in {cs['sessions_since']} sessions"))
        else:
            L.append(f"Case {cs['symbol']} ({cs['date']}): no break found in the stored data near that date.")
    for g, name in GROUPS.items():
        L += ["", f"== {name.format(n=r['top_n'])} =="]
        for row in (x for x in r["rows"] if x["group"] == g):
            e = row["events"]
            L.append(f"  Depth at least {row['depth']:g} weekly moves: {e['all']} breaks (fit {e['fit']}, check {e['check']})")
            if e["fit"] == 0 and e["check"] == 0:
                continue
            for key, o in row["outcomes"].items():
                L.append(_stat_line(key, o))
            for h in sorted({int(k[4:]) for k in row["outcomes"] if k.startswith("hold")}):
                ho = row["outcomes"][f"hold{h}"]["check"]
                if ho.get("excess_avg") is not None:
                    L.append(f"    hold {h}: the average liquid stock did {_pc(ho['mkt_avg'])} over the same sessions, so excess {_pc(ho['excess_avg'])} (check)")
    L += ["", "Holding-plan defaults (proposal; nothing changes until `jineeei low-break-approve`):"]
    for g in ("all", "top", "rest"):
        p = r["proposal"][g]
        L.append(f"  {g:4} proof-line depth: {p['proof_depth'] if p['proof_depth'] is not None else 'none proven'}; buy-back window: "
                 f"{p['buyback_window'] if p['buyback_window'] is not None else 'none proven'} sessions")
    pl = r["plan"]
    L += [f"  Plan source ({pl['group']}): {pl['proof']['reason']}", f"  {pl['buyback']['reason']}"]
    return "\n".join(L)
