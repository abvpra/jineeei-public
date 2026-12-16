"""Entry variant: "buy the half pullback after a strong results jump".

Owner's observation (10 Nov 2026), checked by hand on DASH, XEL, VRT and SOFI (Oct-Nov 2026): after a strong results jump the
price often gives back half of it within two weeks (3 of 4 filled; VRT by close, SOFI and DASH intraday only), but VRT then fell
to -18% from the fill. This module measures the idea on history.

The rule. A strong-results event has a positive reaction R = close(T0) / close(T-1) - 1 (T0 = the first session that surely contains
the news, T-1 the session before it: the same definitions as results_study.py). Place a limit buy at

    limit = close(T0) - f x (close(T0) - close(T-1)),   f = 0.38 / 0.5 / 0.62,

valid for 5 / 10 / 15 sessions after T0. It is filled at the limit, or at the open if the stock gaps below it (the intraday low
decides whether the limit was touched); never filled = skipped. The limit is set from T0's close only (point in time).

Exits, per market, run by the real exit engine (exits.py with the market's own numbers and the account's cost model, advice filled
at the next open, as live): `v0` (the engine) and `p_hold` (hold until profit). On top of both a "story failed" stop: the first
close below close(T-1) means the whole jump was given back and the position is sold at the next open.

Compared on the same events: buying at the T0 close (E1), at the next open (E2), the strong-results E3 (the close of T0+1 when the
reaction held: >= 0 on >= 1.5x volume), the Entry-timing E3 (close of T0+3) and E4 (next open, skipped when the 5-day return into T0 is
above 12%), and random liquid stocks that also rose that day, bought and exited the same way (luck band). 60/40 fit/check by date
(a gap of 60 days between them); the cell (f, window) is chosen on the fit only, its check result is the honest number.
Reported: the fill rate; what the skipped events would have made at the next open; how often the pullback became a full reversal
(a close at or below close(T-1) within 20 sessions of the fill), how often the jump was recovered, and how often the position was
15% under its fill at some close.

The date check. Only the filing date is stored, so T0 can be wrong (DASH: 5 Nov looks like the real reaction, not the 29 Oct
filing). An event is flagged when the biggest-volume session within +-5 sessions of T0 is not T0. The study shows the result for the
flagged and the unflagged events, and the headline cell again with each flagged event re-dated to its volume peak.

Nothing here changes a live rule: it measures and reports.
"""

from __future__ import annotations

import datetime as dt
from collections import OrderedDict

import numpy as np
import pandas as pd

from . import costs, exit_study, exits
from . import results_study as rs

LEVELS = (0.38, 0.5, 0.62)  # f: the share of the jump given back
WINDOWS = (5, 10, 15)  # sessions the limit stays valid
DEFAULT = (0.5, 10)  # the owner's reading: the half pullback, ten sessions
POLICIES = ("v0", "p_hold")
PEAK_SESSIONS = 5  # the date check looks this far either side of T0
HOLD_CAP = 100  # sessions a trade is followed; one still open is sold at that close
REV_DAYS = 20  # a "full reversal" / recovery is looked for this long after the fill
DEEP = -0.15  # "15% under the fill at some close"
CONFIRM_VOL = 1.5  # the strong-results E3 needs the reaction to hold on this volume
E4_CUT = 0.12  # the Entry-timing E4: skip when the 5-day return into T0 is above this
LUCK_POOL = 4  # random stocks per event (same day, also up) behind the luck band
MIN_TRADES = 30  # no verdict, and no choice, below this many trades in a period
FIT_SHARE = 0.6
GAP_DAYS = 60
REPS = 300
MAX_EVENTS = 6000  # a cap on the events replayed bar by bar (a sample spread over all dates); 0 = no cap

COMPARATORS = OrderedDict([
    ("close_t0", "E1 · buy the T0 close"),
    ("open_t1", "E2 · buy the next open"),
    ("confirm", "E3 · close of T0+1 when the reaction held"),
    ("delay3", "Entry-timing E3 · close of T0+3"),
    ("e4", "Entry-timing E4 · next open unless the 5-day return is over 12%"),
])  # fmt: skip


# ----------------------------------------------------------------------------- events


def prepare(panel: rs.Panel, ev: pd.DataFrame, redate: bool = False) -> pd.DataFrame:
    """The study's event frame: sessions, closes, the reaction and the date check. With `redate`, an event whose biggest-volume
    session within +-5 of T0 is another day is moved to that day (T0 = the peak, T-1 = the session before it)."""
    k = ev["col"].to_numpy(dtype=int)
    t = ev["t0"].to_numpy(dtype=int).copy()
    a = ev["pre"].to_numpy(dtype=int).copy()
    n, V, C = panel.n, panel.V, panel.C
    peak = np.full(len(ev), -1)
    for j in range(len(ev)):
        lo, hi = max(0, t[j] - PEAK_SESSIONS), min(n, t[j] + PEAK_SESSIONS + 1)
        v = V[lo:hi, k[j]]
        if np.isfinite(v).any():
            peak[j] = lo + int(np.nanargmax(v))
    off = np.where(peak >= 0, peak - t, 0)
    flagged = off != 0
    if redate:
        t = np.where(flagged, peak, t)
        a = np.where(flagged, peak - 1, a)
    ok = (a >= 20) & (t < n) & (t >= 1)
    cp = np.where(ok, C[np.clip(a, 0, n - 1), k], np.nan)
    c0 = np.where(ok, C[np.clip(t, 0, n - 1), k], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        react = c0 / cp - 1
    base = ev.reset_index(drop=True).drop(columns=[c for c in ("pre", "t0", "react", "t0_date", "pre_date") if c in ev.columns])
    d = base.assign(k=k, a=a, t=t, cp=cp, c0=c0, react=react, peak_i=peak, peak_off=off, flagged=flagged,
                    t0_date=pd.DatetimeIndex(panel.index[np.clip(t, 0, n - 1)]),
                    peak_date=[panel.index[p] if p >= 0 else pd.NaT for p in peak])  # fmt: skip
    d["src"] = np.arange(len(ev))  # the row of the event in `ev`
    d["iid"] = panel.cols[k].to_numpy(dtype=int)
    d["symbol"] = [str(panel.symbols.get(int(i), "?")) for i in d["iid"]]
    d["ret5"] = np.where(ok & (t >= 5), c0 / C[np.clip(t - 5, 0, n - 1), k] - 1, np.nan)
    return d.loc[ok & np.isfinite(react) & (react > 0)].reset_index(drop=True)


def limit_fills(panel: rs.Panel, d: pd.DataFrame, f: float, nmax: int = max(WINDOWS)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sessions after T0 of the fill, 0 = none; fill price; limit) of the limit at close(T0) - f x (close(T0) - close(T-1)).
    Filled at the limit, or at the open if the open is already below it; the intraday low says whether it was touched."""
    k, t = d["k"].to_numpy(dtype=int), d["t"].to_numpy(dtype=int)
    lim = d["c0"].to_numpy(dtype=float) - f * (d["c0"].to_numpy(dtype=float) - d["cp"].to_numpy(dtype=float))
    off = np.zeros(len(d), dtype=int)
    price = np.full(len(d), np.nan)
    L, A, n = panel.L, panel.A, panel.n
    for j in range(len(d)):
        lo_i, hi_i = t[j] + 1, min(n, t[j] + 1 + nmax)
        if hi_i <= lo_i:
            continue
        with np.errstate(invalid="ignore"):
            hit = np.flatnonzero(L[lo_i:hi_i, k[j]] <= lim[j])
        if len(hit):
            i = int(hit[0])
            o = A[lo_i + i, k[j]]
            off[j] = i + 1
            price[j] = min(o, lim[j]) if np.isfinite(o) and o > 0 else lim[j]
    return off, price, lim


# ----------------------------------------------------------------------------- one trade through the exit engine


class Sim:
    """Trades followed bar by bar by the exit engine of the market, with the account's costs and the story-failed stop."""

    def __init__(self, px: pd.DataFrame, market: str, filings: pd.DataFrame | None = None, scfg: dict | None = None):
        self.market = market
        self.cfg = {p: exits.load_config(market=market, as_policy=p) for p in POLICIES}
        ccfg = costs.load_config()
        self.cost = costs.cost_fn(ccfg, costs.model_for(market, None, ccfg))
        self.capital = float((scfg or exit_study.load_config())["capital"][market])
        self.bars = exit_study.Bars(px, self.cfg["v0"], None)
        self.results: dict[str, list[pd.Timestamp]] = {}
        if filings is not None and len(filings):
            for sym, fd in zip(filings["symbol"], filings["filing_date"], strict=True):
                self.results.setdefault(str(sym), []).append(pd.Timestamp(fd))
        self.symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
        self._cache: dict = {}

    def trade(self, iid: int, sig_date, price: float | None, policy: str, story: float | None) -> dict | None:
        """Bought after the close of `sig_date` at `price` (None = the next open), managed by `policy`; `story` = the close below
        which the story has failed (sold at the next open). None: cannot be bought or no bars; {"state": "open"}: not finished yet."""
        key = (iid, pd.Timestamp(sig_date), None if price is None else round(float(price), 6), policy, None if story is None else round(float(story), 6))
        if key not in self._cache:
            self._cache[key] = self._run(iid, pd.Timestamp(sig_date), price, policy, story)
        return self._cache[key]

    def _run(self, iid: int, sig_date: pd.Timestamp, price: float | None, policy: str, story: float | None) -> dict | None:
        ind = self.bars.ind(iid)
        if ind is None:
            return None
        s = int(ind.index.searchsorted(sig_date))
        if s >= len(ind) or ind.index[s] != sig_date:
            return None
        n, cl, op = len(ind), ind["close"].to_numpy(), ind["open"].to_numpy()
        if s + 1 >= n:
            return {"state": "open"}
        end = s + 2 + HOLD_CAP
        stop_at = None
        if story is not None:
            hits = np.flatnonzero(cl[s + 1 : min(n, end)] < story)
            if len(hits):
                stop_at = s + 1 + int(hits[0])
        if stop_at is not None and stop_at + 1 >= n:
            return {"state": "open"}  # the story failed on the last bar: the sale is not filled yet
        view = ind.iloc[: stop_at + 2] if stop_at is not None else ind.iloc[: min(n, end)]
        sym = str(self.symbols.get(iid))
        res, idx = self.results.get(sym) or self.bars.results.get(sym, []), view.index

        def ctx(ts):
            i = idx.searchsorted(ts)
            return {"results_dates": res, "next_sessions": list(idx[i + 1 : i + 4])}

        r = exits.replay(view, s, self.cfg[policy], market=self.market, capital=self.capital, ctx_fn=ctx, cost_fn=self.cost,
                         entry_price=price)  # fmt: skip
        if r is None:
            return None
        qty0, entry, start = r["qty"], r["entry"], r["entry_i"]
        basis = qty0 * entry + self.cost("buy", qty0, entry, False)
        if r["closed"]:
            ret, gross, rule, exit_i = r["ret"], r["ret_gross"], (r["fills"][-1].get("rule") or "exit"), r["exit_i"]
        elif stop_at is not None:
            px = float(op[stop_at + 1])
            oq = r["open_qty"]
            sold = sum(x["qty"] * x["price"] for x in r["fills"] if x["side"] == "sell") + oq * px
            fee_in = self.cost("buy", qty0, entry, False)
            new_day = not (r["fills"][-1]["side"] == "sell" and r["fills"][-1]["i"] == stop_at + 1)
            proceeds = sold - (r["fees"] - fee_in) - self.cost("sell", oq, px, new_day)
            ret, gross, rule, exit_i = proceeds / basis - 1, sold / (qty0 * entry) - 1, "story", stop_at + 1
        elif s + 2 + HOLD_CAP <= n:  # the whole cap was followed: sold at that close
            px = float(r["last_close"])
            ret = ((1 + r["ret"]) * basis - self.cost("sell", r["open_qty"], px, True)) / basis - 1
            gross, rule, exit_i = r["ret_gross"], "time_cap", len(view) - 1
        else:
            return {"state": "open"}
        seg = cl[start : exit_i + 1]
        return {"state": "done", "ret": float(ret), "gross": float(gross), "days": int(exit_i - start + 1), "rule": rule,
                "best": float(np.nanmax(seg) / entry - 1) if len(seg) else 0.0,
                "mae": float(np.nanmin(seg) / entry - 1) if len(seg) else 0.0, "entry": float(entry)}  # fmt: skip


# ----------------------------------------------------------------------------- the trades of every variant


def pullback_trades(panel: rs.Panel, sim: Sim, d: pd.DataFrame, f: float, off: np.ndarray, price: np.ndarray, story: bool = True) -> dict:
    """{policy: [result or None per event]} for the limit trades of f (events with no fill: None)."""
    idx = panel.index
    out = {p: [None] * len(d) for p in POLICIES}
    for j in np.flatnonzero(off > 0):
        fi = int(d["t"].iat[j]) + int(off[j])
        for p in POLICIES:
            out[p][j] = sim.trade(int(d["iid"].iat[j]), idx[fi - 1], float(price[j]), p, float(d["cp"].iat[j]) if story else None)
    return out


def comparator_trades(panel: rs.Panel, sim: Sim, d: pd.DataFrame, story: bool = True, only: tuple | None = None) -> dict:
    """{comparator: {policy: [result or None per event]}}: the other ways of buying the same events."""
    idx, n, C = panel.index, panel.n, panel.C
    want = set(only or COMPARATORS)
    out = {c: {p: [None] * len(d) for p in POLICIES} for c in COMPARATORS}
    for j in range(len(d)):
        t, k, iid = int(d["t"].iat[j]), int(d["k"].iat[j]), int(d["iid"].iat[j])
        sl = float(d["cp"].iat[j]) if story else None
        held = (d["react"].iat[j] >= 0) and (d["react_vol"].iat[j] >= CONFIRM_VOL if "react_vol" in d.columns else False)
        for p in POLICIES:
            if "close_t0" in want:
                out["close_t0"][p][j] = sim.trade(iid, idx[t], float(C[t, k]), p, sl)
            if want & {"open_t1", "e4"}:
                out["open_t1"][p][j] = sim.trade(iid, idx[t], None, p, sl)
            if "confirm" in want and t + 1 < n and held and np.isfinite(C[t + 1, k]):
                out["confirm"][p][j] = sim.trade(iid, idx[t + 1], float(C[t + 1, k]), p, sl)
            if "delay3" in want and t + 3 < n and np.isfinite(C[t + 3, k]):
                out["delay3"][p][j] = sim.trade(iid, idx[t + 3], float(C[t + 3, k]), p, sl)
        if "e4" in want and not (np.isfinite(d["ret5"].iat[j]) and d["ret5"].iat[j] > E4_CUT):
            for p in POLICIES:
                out["e4"][p][j] = out["open_t1"][p][j]
    return out


# ----------------------------------------------------------------------------- numbers


def _done(rows: list, idx=None) -> list[dict]:
    sel = range(len(rows)) if idx is None else idx
    return [rows[i] for i in sel if rows[i] is not None and rows[i].get("state") == "done"]


def stats(rows: list[dict]) -> dict:
    """exit_study.stats plus how deep the trades went under their entry."""
    if not rows:
        return {"n": 0}
    st = exit_study.stats(rows)
    mae = np.array([r["mae"] for r in rows], dtype=float)
    ret = np.array([r["ret"] for r in rows], dtype=float)
    st |= {"worst": float(ret.min()), "deep": float((mae <= DEEP).mean()), "mae_avg": float(mae.mean()),
           "story_exit": float(np.mean([r["rule"] == "story" for r in rows]))}  # fmt: skip
    return st


def _verdict(st: dict, band: list | None) -> str:
    if st.get("n", 0) < MIN_TRADES or not band:
        return "too_few"
    return "above" if st["avg"] > band[2] else "below" if st["avg"] < band[0] else "inside"


def _split(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    dates = np.sort(d["t0_date"].unique())
    if len(dates) < 4:
        return np.ones(len(d), bool), np.zeros(len(d), bool)
    cut = pd.Timestamp(dates[min(len(dates) - 1, max(0, int(len(dates) * FIT_SHARE) - 1))])
    fit = (d["t0_date"] <= cut).to_numpy()
    chk = (d["t0_date"] > cut + pd.Timedelta(days=GAP_DAYS)).to_numpy()
    return fit, chk


def _band(pools: list[list[float]], rng, reps: int = REPS) -> list[float] | None:
    pools = [p for p in pools if len(p)]
    if not pools:
        return None
    means = np.empty(reps)
    for r in range(reps):
        means[r] = np.mean([p[int(rng.integers(0, len(p)))] for p in pools])
    return [float(x) for x in np.percentile(means, [2.5, 50, 97.5])]


def _rev(panel: rs.Panel, d: pd.DataFrame, off: np.ndarray, price: np.ndarray, sel: np.ndarray) -> dict:
    """After the fill: did the price give back the whole jump (a close at or below close(T-1)), recover it (a close at or above
    close(T0)), or sit 15% under the fill at a close, within 20 sessions? Only fills with 20 sessions of data after them."""
    C, n = panel.C, panel.n
    rev = rec = deep = tot = 0
    for j in np.flatnonzero(sel & (off > 0)):
        fi = int(d["t"].iat[j]) + int(off[j])
        if fi + REV_DAYS >= n:
            continue
        seg = C[fi : fi + REV_DAYS + 1, int(d["k"].iat[j])]
        seg = seg[np.isfinite(seg)]
        if not len(seg):
            continue
        tot += 1
        rev += bool((seg <= d["cp"].iat[j]).any())
        rec += bool((seg >= d["c0"].iat[j]).any())
        deep += bool((seg / price[j] - 1 <= DEEP).any())
    return {"n": tot, "reversal": rev / tot if tot else None, "recovered": rec / tot if tot else None,
            "deep": deep / tot if tot else None}  # fmt: skip


def _num(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.Timestamp):
        return o.date().isoformat()
    return _num(o)


# ----------------------------------------------------------------------------- the study


def _sample(d: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    if not cap or len(d) <= cap:
        return d
    keep = np.sort(np.random.default_rng(seed).choice(len(d), size=cap, replace=False))
    return d.iloc[keep].reset_index(drop=True)


def _randoms(panel: rs.Panel, d: pd.DataFrame, rng) -> pd.DataFrame:
    """Per event, up to LUCK_POOL random liquid stocks that also rose over the same two closes (same T-1 and T0 sessions)."""
    rows = []
    C, M = panel.C, panel.M
    for j in range(len(d)):
        a, t, k0 = int(d["a"].iat[j]), int(d["t"].iat[j]), int(d["k"].iat[j])
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = M[a] & np.isfinite(C[a]) & (C[a] > 0) & np.isfinite(C[t]) & (C[t] > C[a])
        ok[k0] = False
        ids = np.flatnonzero(ok)
        if not len(ids):
            continue
        for k in rng.choice(ids, size=min(LUCK_POOL, len(ids)), replace=False):
            rows.append({"ev": j, "k": int(k), "a": a, "t": t, "cp": float(C[a, k]), "c0": float(C[t, k])})
    r = pd.DataFrame(rows, columns=["ev", "k", "a", "t", "cp", "c0"])
    r["iid"] = panel.cols[r["k"].to_numpy(dtype=int)].to_numpy(dtype=int) if len(r) else []
    return r


def _cells(d: pd.DataFrame, fills: dict, trades: dict, comp: dict, panel: rs.Panel, fit: np.ndarray, chk: np.ndarray) -> dict:
    """Stats of every (f, window) cell for every policy, in all / fit / check."""
    n_obs = panel.n - 1 - d["t"].to_numpy(dtype=int)
    out: dict = {}
    for f in LEVELS:
        off = fills[f][0]
        for w in WINDOWS:
            filled = (off > 0) & (off <= w)
            pending = (off == 0) & (n_obs < w)  # the window is not over yet: neither filled nor skipped
            elig = ~pending
            cell: dict = {"f": f, "window": w}
            for pol in POLICIES:
                rows_all = trades[f][pol]
                parts = {}
                for name, pm in (("all", np.ones(len(d), bool)), ("fit", fit), ("check", chk)):
                    sel = filled & pm
                    mine = [i for i in np.flatnonzero(sel) if rows_all[i] is not None and rows_all[i].get("state") == "done"]
                    skipped = elig & pm & ~filled
                    miss = [i for i in np.flatnonzero(skipped) if comp["open_t1"][pol][i] and comp["open_t1"][pol][i].get("state") == "done"]
                    part = {
                        "events": int((elig & pm).sum()), "filled": int(sel.sum()), "skipped": int(skipped.sum()),
                        "fill_rate": float(sel.sum() / (elig & pm).sum()) if (elig & pm).sum() else None,
                        "trades": stats([rows_all[i] for i in mine]),
                        "same_events": {c: stats(_done(comp[c][pol], mine)) for c in COMPARATORS},
                        "missed": stats([comp["open_t1"][pol][i] for i in miss]),
                    }
                    parts[name] = part
                cell[pol] = parts
            out[(f, w)] = cell
    return out


def study(panel: rs.Panel, ev: pd.DataFrame, market: str, sim: Sim | None = None, *, label: str = "strong results",
          seed: int = 0, max_events: int | None = None, with_luck: bool = True, with_redate: bool = True) -> dict:
    """The half-pullback study on the results events `ev` (an event table with col / pre / t0 / react_vol). Only events with a
    positive reaction count. Returns a plain dict; `ok` False when there is not enough to say anything."""
    if ev is None or ev.empty:
        return {"ok": False, "reason": f"no {label} events with prices around them"}
    d_all = prepare(panel, ev)
    d = _sample(d_all, MAX_EVENTS if max_events is None else max_events, seed)
    if len(d) < MIN_TRADES:
        return {"ok": False, "reason": f"only {len(d)} {label} events with a positive reaction; needs {MIN_TRADES}+"}
    sim = sim or Sim(panel.px, market)
    rng = np.random.default_rng(seed)
    fit, chk = _split(d)
    fills = {f: limit_fills(panel, d, f) for f in LEVELS}
    trades = {f: pullback_trades(panel, sim, d, f, fills[f][0], fills[f][1]) for f in LEVELS}
    comp = comparator_trades(panel, sim, d)
    cells = _cells(d, fills, trades, comp, panel, fit, chk)

    # the cell is chosen on the fit only (per policy); the check numbers are the honest ones
    chosen = {}
    for pol in POLICIES:
        ok = [(c["f"], c["window"]) for c in cells.values() if c[pol]["fit"]["trades"].get("n", 0) >= MIN_TRADES]
        pick = max(ok, key=lambda x: cells[x][pol]["fit"]["trades"]["monthly"]) if ok else None
        chosen[pol] = pick
    # luck band: random liquid stocks that also rose over the same two closes, limit and exits the same way
    luck_cells: dict = {}
    if with_luck:
        rnd = _randoms(panel, d, rng)
        need = {DEFAULT} | {c for c in chosen.values() if c}
        rf: dict = {}
        for f in {c[0] for c in need}:
            dr = rnd.assign(react=0.0)
            off_r, price_r, _ = limit_fills(panel, dr, f)
            tr = pullback_trades(panel, sim, dr, f, off_r, price_r)
            rf[f] = (off_r, tr)
        evs = rnd["ev"].to_numpy(dtype=int)
        for f, w in need:
            off_r, tr = rf[f]
            for pol in POLICIES:
                for part, pm in (("all", np.ones(len(d), bool)), ("fit", fit), ("check", chk)):
                    pools: dict[int, list] = {}
                    for i in np.flatnonzero((off_r > 0) & (off_r <= w)):
                        row = tr[pol][i]
                        if row and row.get("state") == "done" and pm[evs[i]]:
                            pools.setdefault(int(evs[i]), []).append(row["ret"])
                    luck_cells[(f, w, pol, part)] = _band(list(pools.values()), rng)
    for (f, w), cell in cells.items():
        for pol in POLICIES:
            for part in ("all", "fit", "check"):
                band = luck_cells.get((f, w, pol, part))
                if band is not None:
                    cell[pol][part]["band"] = band
                    cell[pol][part]["verdict"] = _verdict(cell[pol][part]["trades"], band)

    # after the fill: reversal / recovery (price only, same for both policies)
    f0, w0 = DEFAULT
    rev = {name: _rev(panel, d, fills[f0][0] * (fills[f0][0] <= w0), fills[f0][1], pm) for name, pm in
           (("all", np.ones(len(d), bool)), ("fit", fit), ("check", chk))}
    rev_by = {f"{f}": _rev(panel, d, fills[f][0] * (fills[f][0] <= 10), fills[f][1], np.ones(len(d), bool)) for f in LEVELS}

    # the date check
    flag = d["flagged"].to_numpy()
    f0, w0 = DEFAULT
    date_check = {
        "events": len(d), "flagged": int(flag.sum()), "share": float(flag.mean()),
        "by_group": {name: _headline(panel, d, fills, trades, comp, pm) for name, pm in
                     (("date ok", ~flag), ("volume peak elsewhere", flag))},
        "examples": [{"symbol": r.symbol, "t0": r.t0_date.date().isoformat(), "peak": r.peak_date.date().isoformat(),
                      "offset": int(r.peak_off), "react": float(r.react)}
                     for r in d.loc[flag].sort_values("t0_date", ascending=False).head(20).itertuples()],
    }  # fmt: skip
    if with_redate and flag.any():
        sub = ev.reset_index(drop=True).iloc[d.loc[flag, "src"].to_numpy()]
        d2 = prepare(panel, sub, redate=True)
        d2 = d2.loc[d2["flagged"]].reset_index(drop=True)
        if len(d2) >= 5:
            o2, p2, _ = limit_fills(panel, d2, f0)
            t2 = pullback_trades(panel, sim, d2, f0, o2, p2)
            c2 = comparator_trades(panel, sim, d2, only=("open_t1",))
            n_obs = panel.n - 1 - d2["t"].to_numpy(dtype=int)
            filled = (o2 > 0) & (o2 <= w0)
            date_check["redated"] = {"events": len(d2), "fill_rate": float(filled.sum() / max(1, ((o2 > 0) | (n_obs >= w0)).sum())),
                                     **{pol: {"trades": stats(_done(t2[pol], np.flatnonzero(filled))),
                                              "open_t1": stats(_done(c2["open_t1"][pol], np.flatnonzero(filled)))} for pol in POLICIES}}  # fmt: skip

    # the latest events, with the default limit: the owner's DASH / XEL / VRT / SOFI view
    recent = []
    off0, price0, lim0 = fills[f0]
    for j in d.sort_values("t0_date", ascending=False).head(25).index:
        fi = int(d["t"].iat[j]) + int(off0[j]) if off0[j] else None
        last = float(panel.C[-1, int(d["k"].iat[j])])
        recent.append({"symbol": d["symbol"].iat[j], "t0": d["t0_date"].iat[j].date().isoformat(), "react": float(d["react"].iat[j]),
                       "limit": float(lim0[j]), "filled_on": panel.index[fi].date().isoformat() if fi is not None and fi < panel.n else None,
                       "fill": None if not off0[j] else float(price0[j]),
                       "vs_fill": None if not off0[j] or not np.isfinite(last) else last / float(price0[j]) - 1,
                       "flagged": bool(d["flagged"].iat[j]), "peak": d["peak_date"].iat[j].date().isoformat() if d["flagged"].iat[j] else None})  # fmt: skip

    # sensitivity: the default cell without the story-failed stop
    nostory = {}
    if with_luck:
        offs, prs, _ = fills[f0]
        tr_ns = pullback_trades(panel, sim, d, f0, offs, prs, story=False)
        filled = (offs > 0) & (offs <= w0)
        for pol in POLICIES:
            for part, pm in (("fit", fit), ("check", chk)):
                nostory.setdefault(pol, {})[part] = stats(_done(tr_ns[pol], np.flatnonzero(filled & pm)))

    return _clean({
        "ok": True, "market": market, "label": label, "events": len(d), "events_available": len(d_all),
        "window": [d["t0_date"].min().date().isoformat(), d["t0_date"].max().date().isoformat()],
        "split": {"fit": int(fit.sum()), "check": int(chk.sum()), "gap_days": GAP_DAYS},
        "levels": LEVELS, "windows": WINDOWS, "default": list(DEFAULT), "policies": list(POLICIES),
        "comparators": dict(COMPARATORS), "chosen": {p: list(c) if c else None for p, c in chosen.items()},
        "cells": [cells[(f, w)] for f in LEVELS for w in WINDOWS],
        "after_fill": {"default": rev, "by_f": rev_by}, "date_check": date_check, "recent": recent, "no_story": nostory,
        "params": {"min_trades": MIN_TRADES, "hold_cap": HOLD_CAP, "rev_days": REV_DAYS, "deep": DEEP, "luck_pool": LUCK_POOL,
                   "reps": REPS, "peak_sessions": PEAK_SESSIONS, "max_events": MAX_EVENTS},
        "notes": [
            ("Exits are the market's own exit engine (v0 and p_hold, config/exits.toml) with the account's costs, advice filled at the next "
             "open; Evaluator red / news exits are not modelled (no verdict history for past days)."),
            "A close below close(T-1) (the story failed) sells at the next open under both policies, and for every way of buying below.",
            "Skipped = never filled within the window; 'missed' is what those events made when bought at the next open.",
            "The luck band: random liquid stocks that also rose over the same two closes, same limit rule and exits.",
        ],
        "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    })


def _headline(panel: rs.Panel, d: pd.DataFrame, fills: dict, trades: dict, comp: dict, pm: np.ndarray) -> dict:
    """The default cell on a subset of events (used for the date-check groups)."""
    f, w = DEFAULT
    off = fills[f][0]
    filled = (off > 0) & (off <= w)
    n_obs = panel.n - 1 - d["t"].to_numpy(dtype=int)
    elig = ~((off == 0) & (n_obs < w))
    out = {"events": int((elig & pm).sum()), "filled": int((filled & pm).sum())}
    for pol in POLICIES:
        mine = [i for i in np.flatnonzero(filled & pm) if trades[f][pol][i] and trades[f][pol][i].get("state") == "done"]
        out[pol] = {"trades": stats([trades[f][pol][i] for i in mine]), "open_t1": stats(_done(comp["open_t1"][pol], mine))}
    return out


# ----------------------------------------------------------------------------- the owner's inputs


def events_strong(panel: rs.Panel, ev: pd.DataFrame, rp: rs.RParams | None = None) -> pd.DataFrame:
    """A strong results jump for the results study and Entry timing: a reaction of at least +5% on at least twice the usual volume
    (the study's "gain" class). Strong-results events pass `ev[ev.good]` instead."""
    rp = rp or rs.RParams()
    if ev is None or ev.empty:
        return pd.DataFrame()
    m = (ev["react"] >= rp.gain) & (ev["react_vol"] >= rp.vol) & ev["member"]
    return ev.loc[m].reset_index(drop=True)


def run_events(panel: rs.Panel, market: str, filings: pd.DataFrame, ev: pd.DataFrame, *, label: str, **kw) -> dict:
    """Builds the exit-engine simulator from the panel's prices and the filings, then runs the study."""
    sim = Sim(panel.px, market, filings)
    return study(panel, ev, market, sim, label=label, **kw)


SOURCES = {
    "strong": "Strong results (profit +30% q/q and y/y) with a positive reaction",
    "results": "Strong results jump (reaction +5% or more on 2x volume)",
}


def run(conn, market: str, source: str = "strong", years: int = 5, inp: dict | None = None, **kw) -> dict:
    """The study on the stored history of `market`. `source`: "strong" (the Strong-results rule's good quarters) or "results" (any filing
    whose reaction was a strong jump, the results study's "gain" class; the Entry-timing page reads this one). `inp`: strong_results.load()."""
    from . import strong_results as sr

    if source not in SOURCES:
        raise ValueError(f"source must be one of {sorted(SOURCES)}")
    inp = inp or sr.load(conn, market, years)
    if not inp.get("ok"):
        return inp
    panel = inp.get("panel") or rs.Panel(inp["px"])
    if source == "strong":
        p = sr.SParams().resolved(market)
        ev = sr.build_events(panel, inp["quarters"], p, inp.get("news"), inp["filings"], inp["valuation"], inp["sectors"])
        ev = ev.loc[ev["good"] & ev["member"]].reset_index(drop=True) if len(ev) else ev
    else:
        ev = rs.event_table(panel, inp["filings"], None, inp["quarters"], inp["valuation"], inp["sectors"], inp.get("cashflow"))
        ev = events_strong(panel, ev)
    r = run_events(panel, market, inp["filings"], ev, label=SOURCES[source], **kw)
    return r | {"source": source, "years": years}


# ----------------------------------------------------------------------------- storage


def save(conn, r: dict) -> int:
    import json

    row = conn.execute(
        "INSERT INTO pullback_runs (market, source, window_start, window_end, result) VALUES (%s, %s, %s, %s, %s::jsonb) RETURNING id",
        (r["market"], r["source"], r["window"][0], r["window"][1], json.dumps(r, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return row[0]


def latest(conn, market: str, source: str) -> dict | None:
    row = conn.execute("SELECT result, id, created_at FROM pullback_runs WHERE market = %s AND source = %s "
                       "ORDER BY created_at DESC, id DESC LIMIT 1", (market, source)).fetchone()  # fmt: skip
    return None if row is None else row[0] | {"run_id": row[1], "stored_at": row[2].isoformat(timespec="seconds")}


# ----------------------------------------------------------------------------- text report


def _p(v) -> str:
    return "—" if v is None else f"{v:+.2%}"


def _s(st: dict) -> str:
    if not st or not st.get("n"):
        return "no trades"
    return f"{st['n']} trades, avg {_p(st['avg'])}, win {st['hit']:.0%}, worst 5% {_p(st['worst5'])}, held {st['days']:.0f} sessions"


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return f"Half pullback after a strong results jump: {r.get('reason')}"
    out = [(f"Half pullback after a strong results jump · {r['market']} · {r['label']} · {r['events']} events with a positive reaction, "
           f"{r['window'][0]} to {r['window'][1]} (fit {r['split']['fit']}, check {r['split']['check']})"),
           "Limit at close(T0) - f x (close(T0) - close(T-1)); filled at the limit or the open if it gaps below; exits v0 / p_hold + story-failed stop."]
    for c in r["cells"]:
        row = [f"f={c['f']:.2f} {c['window']:>2} sessions:"]
        for pol in r["policies"]:
            a = c[pol]["all"]
            row.append(f"{pol} {a['filled']}/{a['events']} filled ({_p(a['fill_rate']).lstrip('+')}) {_p(a['trades'].get('avg'))}"
                       f" vs next open on the same events {_p(a['same_events']['open_t1'].get('avg'))}")
        out.append("  " + " | ".join(row))
    for pol in r["policies"]:
        ch = r["chosen"].get(pol)
        if not ch:
            out.append(f"{pol}: no cell has {r['params']['min_trades']} fit trades yet, so none is chosen.")
            continue
        cell = next(c for c in r["cells"] if (c["f"], c["window"]) == tuple(ch))
        chk = cell[pol]["check"]
        out.append(f"{pol}: chosen on the fit f={ch[0]}, {ch[1]} sessions; check: {_s(chk['trades'])}; fill rate {_p(chk['fill_rate']).lstrip('+')}; "
                   f"luck band {chk.get('band')} -> {chk.get('verdict', '—')}")
        out.append(f"     skipped events at the next open: {_s(chk['missed'])}")
        for k, lab in r["comparators"].items():
            out.append(f"     same events, {lab}: {_s(chk['same_events'][k])}")
    ad = r["after_fill"]["default"]["all"]
    out.append(f"After the default fill ({ad['n']} fills with {r['params']['rev_days']} sessions of data): full reversal {_p(ad['reversal']).lstrip('+')}, "
               f"jump recovered {_p(ad['recovered']).lstrip('+')}, 15% under the fill at a close {_p(ad['deep']).lstrip('+')}")
    dc = r["date_check"]
    out.append(f"Date check: {dc['flagged']} of {dc['events']} events ({dc['share']:.0%}) have their biggest-volume session within ±{r['params']['peak_sessions']} sessions on another day than T0.")
    for g, v in dc["by_group"].items():
        out.append(f"   {g}: {v['filled']}/{v['events']} filled; v0 {_s(v['v0']['trades'])}; p_hold {_s(v['p_hold']['trades'])}")
    if dc.get("redated"):
        rd = dc["redated"]
        out.append(f"   re-dated to the volume peak ({rd['events']} events): v0 {_s(rd['v0']['trades'])} (next open {_s(rd['v0']['open_t1'])})")
    return "\n".join(out)
