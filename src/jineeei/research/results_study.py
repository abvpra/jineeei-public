"""Results studies: what share prices do around quarterly results.

Three owner patterns live here: a run-up into results ("buy 5-10 sessions before"), "sell the
news" (the reaction after a big run-up), and what follows a sharp reaction (J&K Bank fell 16%
the day after decent-looking results; the Movers lead "up on volume after results").

Timing. Only the filing *date* is stored, not the time. For each results filing:
  pre   the last session before the filing date. Its close cannot contain the news.
  t0    the first session after the filing date: the first close that surely does. The
        reaction is close(pre) -> close(t0), so it covers a filing during market hours (the
        market reacts that day) and one after the close (it reacts the next day).
Run-ups end at pre's close; drift starts at t0's close. Nothing uses data after the decision.

Windows (each a buy-and-sell on daily closes, round-trip cost deducted where it's a trade):
  run-up k     close(pre - k) -> close(pre), k = 5, 10
  reaction     close(pre) -> close(t0)
  drift h      close(t0) -> close(t0 + h), h = 5, 10, 20, split by the reaction:
               gain (>= +5% on >= 2x volume), weak (<= -5% on >= 2x volume),
               drop (<= -10%, any volume) and the rest

Every result is compared with a luck band: the same number of random liquid stocks over the
same days, 300 times. Events are split by date: the first 60% (fit) and the rest (check).
Below MIN_EVENTS events no verdict is shown.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import data, movers

MIN_EVENTS = 30
REPS = 300
FIFTHS = 5


@dataclass
class RParams:
    runups: tuple[int, ...] = (5, 10)
    drifts: tuple[int, ...] = (5, 10, 20)
    gain: float = 0.05  # reaction >= +gain on >= vol x volume
    weak: float = 0.05  # reaction <= -weak on >= vol x volume
    drop: float = 0.10  # reaction <= -drop, any volume (the J&K case)
    vol: float = 2.0
    fit_share: float = 0.6
    cost: float | None = None

    def resolved_cost(self, market: str) -> float:
        return movers.COSTS.get(market, 0.002) if self.cost is None else self.cost


CONDITIONS = {
    "mom12_1": "12-1 month momentum",
    "ret20": "Last month's return",
    "prerun20": "Run-up over the 20 sessions before",
    "near_high": "Close ÷ 52-week high",
    "volat": "Volatility (60 days)",
    "size_rank": "Size (traded value rank)",
    "past_react": "Own average reaction, last 4 results",
    "prev_growth": "Profit growth y/y of the previous quarter",
    "valuation": "P/E vs peers (Marks, higher = cheaper)",
}
AFTER_ONLY = {"this_growth": "Profit growth y/y of the reported quarter"}  # known only at t0


# ----------------------------------------------------------------------------- the event table


def _member_col(cols_for_sym: list, member: np.ndarray, close: np.ndarray, p: int) -> int | None:
    """The instrument column of a symbol on session p (a reused ticker can have several)."""
    best = None
    for k in cols_for_sym:
        if np.isfinite(close[p, k]):
            if member[p, k]:
                return k
            best = k if best is None else best
    return best


class Panel:
    """Wide price matrices and point-in-time stock features for an event study."""

    def __init__(self, px: pd.DataFrame):
        self.px = px  # kept for the entry studies that replay trades bar by bar (pullback.py)
        self.w = movers.wide_frames(px)
        self.index = pd.DatetimeIndex(self.w["close"].index)
        self.cols = self.w["close"].columns
        self.symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")[
            "symbol"
        ]
        self.C = self.w["close"].to_numpy(dtype=float)
        self.V = self.w["volume"].to_numpy(dtype=float)
        self.A = (self.w["open"] * self.w["factor"]).to_numpy(dtype=float)  # adjusted open
        self.M = self.w["member"].to_numpy()
        f = movers.features(self.w, None, self.symbols, None)
        self.F = {
            k: f[k].to_numpy(dtype=float)
            for k in ("mom12_1", "ret20", "near_high", "volat", "ma200_dist")
        }
        tv = (self.w["close"] * self.w["volume"]).rolling(20, min_periods=10).mean()
        self.F["size_rank"] = (
            tv.where(self.w["member"]).rank(axis=1, pct=True).to_numpy(dtype=float)
        )
        pos = {iid: k for k, iid in enumerate(self.cols)}
        self.sym_cols: dict[str, list[int]] = {}
        for iid, s in self.symbols.items():
            if iid in pos:
                self.sym_cols.setdefault(s, []).append(pos[iid])
        self._med: dict[tuple[int, int], float] = {}
        self._pool: dict[tuple[int, int], np.ndarray] = {}

    @property
    def n(self) -> int:
        return len(self.index)

    @property
    def L(self) -> np.ndarray:
        """Adjusted intraday lows (sessions x stocks); where a low is missing, the lower of the adjusted open and close."""
        if getattr(self, "_L", None) is None:
            fac = self.w["factor"].fillna(1.0)
            base = np.fmin(self.A, np.nan_to_num(self.C, nan=np.inf))
            base = np.where(np.isfinite(base), base, np.nan)
            if "low" in self.px.columns and self.px["low"].notna().any():
                lraw = self.px.pivot_table(index="trade_date", columns="instrument_id", values="low", aggfunc="last").sort_index()
                lf = (lraw.reindex(index=self.w["close"].index, columns=self.cols) * fac).where(lambda x: x > 0).to_numpy(dtype=float)
                self._L = np.where(np.isfinite(lf), lf, base)
            else:
                self._L = base
        return self._L

    def window_pool(self, a: int, b: int) -> np.ndarray:
        """Returns close(b)/close(a)-1 of every liquid stock at a (the luck-band draw pool)."""
        key = (a, b)
        if key not in self._pool:
            ok = self.M[a] & np.isfinite(self.C[a]) & (self.C[a] > 0)
            ids = np.flatnonzero(ok)
            fut = (
                pd.DataFrame(self.C[a : b + 1, ids]).ffill().to_numpy()[-1]
                if len(ids)
                else np.array([])
            )
            r = np.clip(fut / self.C[a, ids] - 1, -0.95, 3.0) if len(ids) else fut
            self._pool[key] = r[np.isfinite(r)]
        return self._pool[key]

    def median(self, a: int, b: int) -> float:
        if (a, b) not in self._med:
            p = self.window_pool(a, b)
            self._med[(a, b)] = float(np.median(p)) if len(p) else np.nan
        return self._med[(a, b)]

    def ret(self, k: int, a: int, b: int) -> float:
        """close(b)/close(a)-1 for one stock, carrying its last close forward if it stopped."""
        if a < 0 or b >= self.n or not (np.isfinite(self.C[a, k]) and self.C[a, k] > 0):
            return np.nan
        seg = self.C[a : b + 1, k]
        last = seg[np.isfinite(seg)]
        return float(np.clip(last[-1] / self.C[a, k] - 1, -0.95, 3.0)) if len(last) else np.nan


def event_table(panel: Panel, filings: pd.DataFrame, p: RParams | None = None,
                quarters: pd.DataFrame | None = None, valuation: pd.DataFrame | None = None,
                sectors: dict | None = None, cashflow: pd.DataFrame | None = None) -> pd.DataFrame:  # fmt: skip
    """One row per results filing with its sessions, windows and point-in-time conditions.
    `filings`: symbol, filing_date (+ any extra columns, carried through)."""
    p = p or RParams()
    if filings is None or filings.empty:
        return pd.DataFrame()
    fl = filings.sort_values("filing_date").reset_index(drop=True)
    pre, t0 = movers.filing_sessions(panel.index, fl["filing_date"])
    if {"pre_i", "t0_i"} <= set(fl.columns):  # sessions already fixed from the release time (the eve-rally study)
        pre, t0 = fl["pre_i"].to_numpy(dtype=int), fl["t0_i"].to_numpy(dtype=int)
    hmax = max(p.drifts)
    rows = []
    react_hist: dict[str, list[float]] = {}
    raw_hist: dict[
        str, list[float]
    ] = {}  # raw (not market-adjusted) reactions of the stock's earlier results
    growth_hist = _growth_lookup(quarters)
    cash_at = _cashflow_lookup(cashflow)
    for i, r in enumerate(fl.itertuples(index=False)):
        a, t = int(pre[i]), int(t0[i])
        cols = panel.sym_cols.get(r.symbol)
        if not cols or a < 20 or t >= panel.n:
            continue
        k = _member_col(cols, panel.M, panel.C, a)
        if k is None:
            continue
        C, V = panel.C, panel.V
        if not (np.isfinite(C[t, k]) and C[a, k] > 0):
            continue
        base = np.nanmean(V[a - 19 : a + 1, k])
        vr = float(np.nanmax(V[a + 1 : t + 1, k]) / base) if base and base > 0 else np.nan
        react = float(C[t, k] / C[a, k] - 1)
        past = react_hist.get(r.symbol, [])[-4:]
        row = {**r._asdict(), "col": k, "pre": a, "t0": t,
               "pre_date": panel.index[a], "t0_date": panel.index[t],
               "member": bool(panel.M[a, k]), "react": react, "react_vol": vr,
               "react_ex": react - panel.median(a, t),
               "prerun20": panel.ret(k, a - 20, a),
               "past_react": float(np.mean(past)) if past else np.nan,
               "past_worst": float(np.min(past)) if past else np.nan,
               "past_drops": int(sum(x <= -0.08 for x in past)),
               "past_n": len(past),
               "last_react1": react_hist[r.symbol][-1] if react_hist.get(r.symbol) else np.nan,
               "last_react2": react_hist[r.symbol][-2] if len(react_hist.get(r.symbol, [])) > 1 else np.nan,
               "past_abs": float(np.mean(np.abs(raw_hist[r.symbol][-4:]))) if raw_hist.get(r.symbol) else np.nan,
               "sessions_after": panel.n - 1 - t}  # fmt: skip
        react_hist.setdefault(r.symbol, []).append(row["react_ex"])
        raw_hist.setdefault(r.symbol, []).append(react)
        for name, m in panel.F.items():
            row[name] = float(m[a, k])
        for kk in p.runups:
            row[f"runup{kk}"] = panel.ret(k, a - kk, a)
            row[f"runup{kk}_ex"] = (
                row[f"runup{kk}"] - panel.median(a - kk, a) if a - kk >= 0 else np.nan
            )
        for h in p.drifts:
            if t + h < panel.n:
                row[f"drift{h}"] = panel.ret(k, t, t + h)
                row[f"drift{h}_ex"] = row[f"drift{h}"] - panel.median(t, t + h)
            else:
                row[f"drift{h}"] = row[f"drift{h}_ex"] = np.nan
        row["complete"] = t + hmax < panel.n
        g = growth_hist(r.symbol, r.filing_date)
        row["prev_growth"], row["this_growth"] = g
        row["fcf_trend"], row["capex_vs_ocf"] = cash_at(r.symbol, panel.index[a])
        row["valuation"] = _val_at(valuation, r.symbol, panel.index[a])
        sec = (sectors or {}).get(r.symbol)
        row["sector"] = sec
        row["bank"] = bool(
            sec and any(x in str(sec).lower() for x in ("bank", "financ", "nbfc", "lending"))
        )
        rows.append(row)
    ev = pd.DataFrame(rows)
    if len(ev):
        ev["year"] = ev["t0_date"].dt.year
    return ev


def _growth_lookup(quarters: pd.DataFrame | None):
    """f(symbol, filing_date) -> (profit growth y/y of the latest quarter filed before, of the
    quarter filed at this date). Uses each stock's own consistent series."""
    if quarters is None or quarters.empty or "np_yoy" not in quarters.columns:
        return lambda s, d: (np.nan, np.nan)
    by = {
        s: g.sort_values("filing_date")
        for s, g in quarters.dropna(subset=["filing_date"]).groupby("symbol")
    }

    def f(sym, d):
        g = by.get(sym)
        if g is None:
            return (np.nan, np.nan)
        d = pd.Timestamp(d)
        before = g.loc[g["filing_date"] < d - pd.Timedelta(days=movers.CLUSTER_DAYS)]
        now = g.loc[(g["filing_date"] - d).abs() <= pd.Timedelta(days=movers.CLUSTER_DAYS)]
        prev = float(before["np_yoy"].iloc[-1]) if len(before) else np.nan
        this = float(now["np_yoy"].iloc[-1]) if len(now) else np.nan
        return (prev, this)

    return f


def _cashflow_lookup(cash: pd.DataFrame | None):
    """f(symbol, day) -> (fcf_trend, capex_vs_ocf) from the quarters filed before `day` (the close before the report).
    fcf_trend: change in free cash flow, latest quarter vs the one before, over the average size of the two (-2..+2).
    capex_vs_ocf: y/y growth of capex minus y/y growth of operating cash flow (each clipped to +-3).
    NaN without a stored quarter, or without the quarter a year earlier for the second."""
    nan = (np.nan, np.nan)
    if cash is None or cash.empty or "available_on" not in cash.columns:
        return lambda s, d: nan
    c = cash.dropna(subset=["available_on"]).copy()
    c["period_end"] = pd.to_datetime(c["period_end"])
    c["available_on"] = pd.to_datetime(c["available_on"])
    by = {s: g.sort_values("period_end") for s, g in c.groupby("symbol")}

    def growth(now: float, ago: float) -> float:
        if not (np.isfinite(now) and np.isfinite(ago)) or ago == 0:
            return np.nan
        return float(np.clip((now - ago) / abs(ago), -3, 3))

    def f(sym, day):
        g = by.get(sym)
        if g is None:
            return nan
        g = g.loc[g["available_on"] < pd.Timestamp(day)]
        if len(g) < 2:
            return nan
        last, prev = g.iloc[-1], g.iloc[-2]
        den = (abs(last["fcf"]) + abs(prev["fcf"])) / 2 if np.isfinite(last["fcf"]) and np.isfinite(prev["fcf"]) else np.nan
        trend = float((last["fcf"] - prev["fcf"]) / den) if den and np.isfinite(den) and den > 0 else np.nan
        ago = g.loc[(g["period_end"] - last["period_end"]).abs().sub(pd.Timedelta(days=365)).abs() <= pd.Timedelta(days=20)]
        if ago.empty:
            return (trend, np.nan)
        y = ago.iloc[-1]
        gc, go = growth(float(last["capex"]), float(y["capex"])), growth(float(last["ocf"]), float(y["ocf"]))
        return (trend, gc - go if np.isfinite(gc) and np.isfinite(go) else np.nan)

    return f


def _val_at(valuation: pd.DataFrame | None, sym: str, day: pd.Timestamp) -> float:
    if valuation is None or valuation.empty or sym not in valuation.columns:
        return np.nan
    s = valuation[sym]
    s = s.loc[s.index <= day].dropna()
    return float(s.iloc[-1]) if len(s) and (day - s.index[-1]).days <= 10 else np.nan


# ----------------------------------------------------------------------------- statistics


def luck_band(panel: Panel, windows: list[tuple[int, int]], cost: float, rng,
              reps: int = REPS) -> list[float] | None:  # fmt: skip
    """95% band (and median) of the average return of random liquid stocks over the same windows."""
    if not windows:
        return None
    sums = np.zeros(reps)
    n = 0
    for a, b in windows:
        pool = panel.window_pool(a, b)
        if not len(pool):
            continue
        sums += pool[rng.integers(0, len(pool), size=reps)]
        n += 1
    if n == 0:
        return None
    avg = sums / n - cost
    return [float(x) for x in np.percentile(avg, [2.5, 50, 97.5])]


def summary(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "avg": float(x.mean()), "median": float(np.median(x)),
            "win": float((x > 0).mean()), "worst": float(x.min()), "best": float(x.max()),
            "lcb": float(x.mean() - 1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None}  # fmt: skip


def verdict(st: dict, band: list | None) -> str:
    if st.get("n", 0) < MIN_EVENTS or not band:
        return "too_few"
    return "above" if st["avg"] > band[2] else "below" if st["avg"] < band[0] else "inside"


def measure(
    panel: Panel, ev: pd.DataFrame, col: str, b_off: tuple, cost: float, rng, fit_mask: np.ndarray
) -> dict:
    """Stats of one window over a set of events: all, fit and check, each with its luck band.
    `b_off` = (start column, offset), (end column, offset) giving the window sessions."""
    out = {}
    for label, m in (("all", np.ones(len(ev), bool)), ("fit", fit_mask), ("check", ~fit_mask)):
        sub = ev.loc[m & ev[col].notna()]
        x = sub[col].to_numpy(dtype=float) - cost
        st = summary(x)
        if len(sub):
            ex = sub[f"{col}_ex"].to_numpy(dtype=float) if f"{col}_ex" in sub else None
            if ex is not None:
                st["avg_ex"] = float(np.nanmean(ex))
        wins = [(int(getattr(r, b_off[0][0])) + b_off[0][1], int(getattr(r, b_off[1][0])) + b_off[1][1])
                for r in sub.itertuples()]  # fmt: skip
        band = luck_band(panel, wins, cost, rng)
        out[label] = st | {"band": band, "verdict": verdict(st, band)}
    return out


def _window(name: str) -> tuple:
    """((start column, offset), (end column, offset)) of a window, and whether it is a trade."""
    if name == "react":
        return (("pre", 0), ("t0", 0)), False
    if name.startswith("runup"):
        k = int(name[5:])
        return (("pre", -k), ("pre", 0)), True
    h = int(name[5:])  # drift<h>
    return (("t0", 0), ("t0", h)), True


def by_year(ev: pd.DataFrame, col: str, cost: float) -> list[dict]:
    out = []
    for y, g in ev.dropna(subset=[col]).groupby("year"):
        st = summary(g[col].to_numpy(dtype=float) - cost)
        out.append({"year": int(y), **st})
    return out


def fifths(
    ev: pd.DataFrame, fit_mask: np.ndarray, feature: str, cols: dict[str, float]
) -> dict | None:
    """Average of each column (net of its cost) by fifth of `feature`. The fifth edges come from
    the fit events and are applied unchanged to the check events."""
    x = ev[feature].to_numpy(dtype=float)
    fx = x[fit_mask & np.isfinite(x)]
    if len(fx) < FIFTHS * 6:
        return None
    edges = np.quantile(fx, np.linspace(0, 1, FIFTHS + 1)[1:-1])
    q = np.where(np.isfinite(x), np.searchsorted(edges, x, side="right"), -1)
    rows = []
    for b in range(FIFTHS):
        row = {"fifth": b + 1, "range": [None if b == 0 else float(edges[b - 1]),
                                         None if b == FIFTHS - 1 else float(edges[b])]}  # fmt: skip
        for label, m in (("fit", fit_mask), ("check", ~fit_mask)):
            sel = (q == b) & m
            row[label] = {"n": int(sel.sum())}
            for c, cost in cols.items():
                v = ev.loc[sel, c].to_numpy(dtype=float)
                v = v[np.isfinite(v)]
                row[label][c] = float(v.mean() - cost) if len(v) else None
        rows.append(row)
    # does the top fifth beat the bottom fifth in both halves (on the first column)?
    c0 = next(iter(cols))
    same = None
    t, b = rows[-1], rows[0]
    if all(r[h].get(c0) is not None for r in (t, b) for h in ("fit", "check")):
        same = bool(
            np.sign(t["fit"][c0] - b["fit"][c0]) == np.sign(t["check"][c0] - b["check"][c0])
        )
    return {"feature": feature, "rows": rows, "same_sign": same}


# ----------------------------------------------------------------------------- results-day direction

# Inputs known at the close before the report (point in time). The cash-flow ones need the quarterly
# cash-flow tables (Evaluator "cash burn"); they stay empty until those are stored.
DIRECTION_INPUTS = {
    "prerun20": "Run-up over the 20 sessions before",
    "ma200_dist": "Close vs the 200-day average",
    "last_react1": "Reaction to the last results",
    "last_react2": "Reaction to the results before that",
    "past_react": "Average reaction, last 4 results",
    "mom12_1": "12-1 month momentum",
    "size_rank": "Size (traded value rank)",
    "fcf_trend": "Free cash flow: latest quarter vs the one before",
    "capex_vs_ocf": "Capex growth minus operating cash flow growth (y/y)",
}
BIG_MULT = 2.0  # a "big" move is more than this many times the stock's usual results move


def _auc(score: np.ndarray, y: np.ndarray) -> float | None:
    """Share of (positive, negative) pairs the score orders correctly (ties count half)."""
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return None
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _shuffle_band(score: np.ndarray, y: np.ndarray, rng, reps: int = REPS) -> list[float]:
    """95% band (and median) of the AUC when the labels are shuffled: what no skill looks like."""
    a = [_auc(score, rng.permutation(y)) for _ in range(reps)]
    return [float(x) for x in np.percentile([x for x in a if x is not None], [2.5, 50, 97.5])]


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _band_verdict(value: float | None, band: list | None, n: int) -> str:
    if value is None or not band or n < MIN_EVENTS:
        return "too_few"
    return "above" if value > band[2] else "below" if value < band[0] else "inside"


def direction(ev: pd.DataFrame, fit: np.ndarray, seed: int = 0) -> dict:
    """Can the sign of the results-day move (T0) be guessed from what is known the day before?
    `neg`: T0 < 0. `big`: |T0| > BIG_MULT x the stock's average |T0| over its last 4 results.
    Reports the base rates, each input by fifth (edges from the fit events, applied to the check events, with
    the top-minus-bottom gap judged against shuffled labels), and a logistic model fitted on the fit events
    and scored on the check events (AUC against shuffled labels). No verdict below MIN_EVENTS events."""
    from .pool_eval import Logit

    rng = np.random.default_rng(seed)
    d = ev.copy()
    d["neg"] = (d["react"] < 0).astype(float)
    d["big"] = np.where(
        d["past_abs"] > 0, (d["react"].abs() > BIG_MULT * d["past_abs"]).astype(float), np.nan
    )
    targets = {"neg": "T0 is negative", "big": f"|T0| > {BIG_MULT:g}x the usual results move"}

    def base(m):
        sub = d.loc[m]
        big = sub["big"].dropna()
        return {"n": len(sub), "share_neg": float(sub["neg"].mean()) if len(sub) else None,
                "avg": float(sub["react"].mean()) if len(sub) else None,
                "share_big": float(big.mean()) if len(big) else None, "n_big": len(big)}  # fmt: skip

    out = {"definition": targets, "big_mult": BIG_MULT,
           "base": {"all": base(np.ones(len(d), bool)), "fit": base(fit), "check": base(~fit)}}  # fmt: skip

    inputs = []
    for feat, label in DIRECTION_INPUTS.items():
        if feat not in d or d[feat].notna().sum() < 50:
            inputs.append({"feature": feat, "label": label, "missing": True})
            continue
        fb = fifths(d, fit, feat, {"react": 0.0, "neg": 0.0, "big": 0.0})
        if fb is None:
            inputs.append({"feature": feat, "label": label, "missing": True})
            continue
        for r in fb["rows"]:  # a cell with fewer than MIN_EVENTS events gets no verdict
            r["thin"] = bool(min(r["fit"]["n"], r["check"]["n"]) < MIN_EVENTS)
        x = d[feat].to_numpy(dtype=float)
        edges = [r["range"][1] for r in fb["rows"][:-1]]
        q = np.where(np.isfinite(x), np.searchsorted(edges, x, side="right"), -1)
        chk = ~fit
        top, bot = chk & (q == FIFTHS - 1), chk & (q == 0)
        gap = None
        if top.sum() >= MIN_EVENTS and bot.sum() >= MIN_EVENTS:
            y = d["neg"].to_numpy(dtype=float)
            gap = float(y[top].mean() - y[bot].mean())
            sel = np.flatnonzero(top | bot)
            lab, isTop = y[sel], top[sel]
            sims = []
            for _ in range(REPS):
                z = rng.permutation(lab)
                sims.append(z[isTop].mean() - z[~isTop].mean())
            band = [float(v) for v in np.percentile(sims, [2.5, 50, 97.5])]
            inputs.append({"feature": feat, "label": label, **fb, "gap_neg_check": gap, "gap_band": band,
                           "verdict": _band_verdict(gap, band, int(min(top.sum(), bot.sum())))})  # fmt: skip
        else:
            inputs.append({"feature": feat, "label": label, **fb, "gap_neg_check": None, "gap_band": None,
                           "verdict": "too_few"})  # fmt: skip
    out["inputs"] = inputs

    cols = [i["feature"] for i in inputs if not i.get("missing")]
    models = {}
    for key, label in targets.items():
        y = d[key].to_numpy(dtype=float)
        ok = np.isfinite(y)
        tr, te = fit & ok, ~fit & ok
        res = {"label": label, "fit_n": int(tr.sum()), "check_n": int(te.sum()), "inputs": cols}
        if (
            len(cols) < 2
            or tr.sum() < 100
            or te.sum() < MIN_EVENTS
            or len(np.unique(y[tr])) < 2
            or len(np.unique(y[te])) < 2
        ):
            models[key] = res | {"verdict": "too_few"}
            continue
        X = d[cols].to_numpy(dtype=float)
        m = Logit().fit(X[tr], y[tr])
        p = m.predict(X[te])
        base_rate = float(y[tr].mean())
        auc = _auc(p, y[te])
        band = _shuffle_band(p, y[te], rng)
        thirds = np.quantile(p, [1 / 3, 2 / 3])
        grp = np.searchsorted(thirds, p, side="right")
        by_p = [{"group": ["low", "middle", "high"][g], "n": int((grp == g).sum()), "predicted": float(p[grp == g].mean()),
                 "actual": float(y[te][grp == g].mean())} for g in range(3) if (grp == g).any()]  # fmt: skip
        drivers = sorted(
            zip(cols, (m.w[1:] * 1.0).tolist(), strict=True), key=lambda kv: -abs(kv[1])
        )
        models[key] = res | {"auc": auc, "auc_band": band, "base_rate": base_rate, "check_rate": float(y[te].mean()),
                             "logloss": _logloss(y[te], p), "logloss_base": _logloss(y[te], np.full(len(p), base_rate)), "by_prob": by_p,
                             "drivers": [{"feature": f, "weight": w} for f, w in drivers[:5]],
                             "verdict": _band_verdict(auc, band, int(te.sum()))}  # fmt: skip
    out["models"] = models
    pend = [k for k in ("fcf_trend", "capex_vs_ocf") if k not in d or d[k].notna().sum() < 50]
    out["pending_inputs"] = pend
    return out


# ----------------------------------------------------------------------------- the study


def study(panel: Panel, ev: pd.DataFrame, market: str, p: RParams | None = None,
          seed: int = 0) -> dict:  # fmt: skip
    p = p or RParams()
    cost = p.resolved_cost(market)
    if ev.empty:
        return {"ok": False, "reason": "no results filings with prices around them (check the "
                "Fundamentals job and event dates)"}  # fmt: skip
    ev = ev.loc[ev["member"]].reset_index(drop=True)
    if len(ev) < MIN_EVENTS:
        return {"ok": False, "reason": f"only {len(ev)} results filings of liquid stocks with prices "
                f"around them; needs {MIN_EVENTS}+"}  # fmt: skip
    rng = np.random.default_rng(seed)
    split_date = ev["t0_date"].sort_values().iloc[int(len(ev) * p.fit_share)]
    fit = (ev["t0_date"] < split_date).to_numpy()

    def win(name: str, sub: pd.DataFrame, msk: np.ndarray) -> dict:
        b_off, trade = _window(name)
        c = cost if trade else 0.0
        return measure(panel, sub, name, b_off, c, rng, msk) | {
            "by_year": by_year(sub, name, c),
            "cost": c,
        }

    big = ev["react_vol"] >= p.vol
    buckets = {
        "gain": (ev["react"] >= p.gain) & big,
        "weak": (ev["react"] <= -p.weak) & big,
        "drop": ev["react"] <= -p.drop,
    }
    buckets["middle"] = ~(buckets["gain"] | buckets["weak"] | buckets["drop"])
    buckets["all"] = pd.Series(True, index=ev.index)

    runup = {f"runup{k}": win(f"runup{k}", ev, fit) for k in p.runups}
    react_all = win("react", ev, fit)
    # sell the news: the reaction of the stocks that ran up most before results (top fifth)
    pr = ev["prerun20"].to_numpy(dtype=float)
    edge = (
        np.nanquantile(pr[fit & np.isfinite(pr)], 0.8)
        if np.isfinite(pr[fit]).sum() >= 30
        else np.nan
    )
    hot = (ev["prerun20"] >= edge).to_numpy() if np.isfinite(edge) else np.zeros(len(ev), bool)
    sell_news = {"edge": None if not np.isfinite(edge) else float(edge),
                 "hot": win("react", ev.loc[hot].reset_index(drop=True), fit[hot]) if hot.sum() else None,
                 "rest": win("react", ev.loc[~hot].reset_index(drop=True), fit[~hot])}  # fmt: skip
    after = {}
    for name, m in buckets.items():
        m = m.to_numpy()
        sub = ev.loc[m].reset_index(drop=True)
        after[name] = {"events": int(m.sum()),
                       "drifts": {f"drift{h}": win(f"drift{h}", sub, fit[m]) for h in p.drifts}}  # fmt: skip

    cond_cols_before = {f"runup{max(p.runups)}": cost, "react": 0.0}
    cond_cols_after = {f"drift{max(p.drifts)}": cost}
    conditions = []
    for feat, label in CONDITIONS.items():
        if feat not in ev or ev[feat].notna().sum() < 50:
            conditions.append({"feature": feat, "label": label, "missing": True})
            continue
        fb = fifths(ev, fit, feat, cond_cols_before | cond_cols_after)
        conditions.append({"feature": feat, "label": label, **(fb or {"missing": True})})
    for feat, label in AFTER_ONLY.items():
        if feat in ev and ev[feat].notna().sum() >= 50:
            fb = fifths(ev, fit, feat, cond_cols_after | {"react": 0.0})
            conditions.append(
                {"feature": feat, "label": label, "after_only": True, **(fb or {"missing": True})}
            )
        else:
            conditions.append(
                {"feature": feat, "label": label, "after_only": True, "missing": True}
            )

    latest = ev.sort_values("t0_date", ascending=False).head(25)
    latest_rows = [{"symbol": r.symbol, "filing_date": r.filing_date.date().isoformat(),
                    "t0": r.t0_date.date().isoformat(), "react": r.react, "react_vol": r.react_vol,
                    "prerun20": r.prerun20, "drift5": r.drift5 if "drift5" in ev else None,
                    "drift20": getattr(r, f"drift{max(p.drifts)}"),
                    "bucket": next((k for k, m in buckets.items() if k != "all" and m.iloc[r.Index]), "middle"),
                    "past_react": r.past_react} for r in latest.itertuples()]  # fmt: skip
    counts = ev.groupby("year").size()
    return {
        "ok": True, "market": market, "params": asdict(p) | {"cost": cost},
        "events": len(ev), "complete": int(ev["complete"].sum()),
        "window": [ev["t0_date"].min().date().isoformat(), ev["t0_date"].max().date().isoformat()],
        "split": split_date.date().isoformat(),
        "fit_events": int(fit.sum()), "check_events": int((~fit).sum()),
        "per_year": [{"year": int(y), "events": int(c)} for y, c in counts.items()],
        "sources": {str(k): int(v) for k, v in ev["source"].value_counts().items()} if "source" in ev else {},
        "react_dist": _hist(ev["react"].to_numpy(dtype=float)),
        "runup": runup, "react": react_all, "sell_news": sell_news, "after": after,
        "buckets": {k: int(v.sum()) for k, v in buckets.items()},
        "conditions": conditions, "latest": latest_rows,
        "direction": direction(ev, fit, seed),
        "min_events": MIN_EVENTS,
        "computed": dt.datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip


def pullback_study(panel: Panel, ev: pd.DataFrame, filings: pd.DataFrame, market: str, p: RParams | None = None, **kw) -> dict:
    """"Buy the half pullback after a strong results jump" (research/pullback.py) on the "gain" class of this study (a reaction of at
    least +5% on at least twice the usual volume): a limit below T0's close, exits v0 / p_hold plus a story-failed stop."""
    from . import pullback

    return pullback.run_events(panel, market, filings, pullback.events_strong(panel, ev, p), label=pullback.SOURCES["results"], **kw)


def _hist(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    edges = np.array([-1, -0.2, -0.15, -0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1, 0.15, 0.2, 3])
    c, _ = np.histogram(np.clip(x, -0.99, 2.99), bins=edges)
    return {"edges": [float(e) for e in edges], "counts": [int(v) for v in c]}


# ----------------------------------------------------------------------------- loading


def last_session(conn, market: str) -> dt.date | None:
    return conn.execute(
        "SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.market = %s", (market,)).fetchone()[0]  # fmt: skip


def load_valuation(conn, market: str, start: dt.date) -> pd.DataFrame:
    """Marks' P/E-vs-peers score per day and stock (from the feature table), if built."""
    try:
        v = data.query(
            "SELECT as_of, symbol, mk_valuation FROM features_daily WHERE market = %(m)s "
            "AND as_of >= %(s)s AND mk_valuation IS NOT NULL", {"m": market, "s": start}, conn)  # fmt: skip
    except Exception:  # noqa: BLE001 - feature table not built on a fresh install
        conn.rollback()
        return pd.DataFrame()
    if v.empty:
        return v
    return v.pivot_table(index="as_of", columns="symbol", values="mk_valuation").sort_index()


def load_cashflow(conn, market: str) -> pd.DataFrame:
    """Quarterly operating cash flow, capex and free cash flow with the date each became public (US from the SEC facts)."""
    try:
        c = data.query("SELECT symbol, period_end, ocf, capex, fcf, available_on FROM quarterly_cashflow WHERE market = %(m)s",
                       {"m": market}, conn)  # fmt: skip
    except Exception:  # noqa: BLE001 - table not created on an older database
        conn.rollback()
        return pd.DataFrame()
    for col in ("ocf", "capex", "fcf"):
        c[col] = pd.to_numeric(c[col], errors="coerce")
    return c


def load(conn, market: str, years: int = 5) -> dict:
    """Prices of the liquid universe (plus history for 52-week features), results filings,
    quarterly growth, valuation and sectors."""
    from . import strong_results as sr

    end = last_session(conn, market)
    if end is None:
        return {"ok": False, "reason": f"no {market} prices yet"}
    start = end - dt.timedelta(days=int(365.25 * years))
    px = data.prices(market, start, end, universe=f"{market}_LIQ", history_days=400, conn=conn)
    if px.empty:
        return {"ok": False, "reason": f"no {market}_LIQ universe snapshots in this period"}
    events, sectors = movers.inputs(conn, market, start - dt.timedelta(days=400), end)
    filings = movers.results_dates(events)
    q = sr.quarter_table(sr.load_quarters(conn, market), events, market)
    return {"ok": True, "cashflow": load_cashflow(conn, market), "end": end, "start": start, "px": px, "events": events, "filings": filings,
            "quarters": q, "sectors": sectors, "valuation": load_valuation(conn, market, start)}  # fmt: skip


def run(
    conn, market: str, years: int = 5, p: RParams | None = None, inp: dict | None = None
) -> dict:
    inp = inp or load(conn, market, years)
    if not inp.get("ok"):
        return inp
    panel = Panel(inp["px"])
    ev = event_table(panel, inp["filings"], p, inp["quarters"], inp["valuation"], inp["sectors"], inp.get("cashflow"))
    r = study(panel, ev, market, p)
    return r | {"years": years}


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return f"Results study: {r.get('reason')}"
    pc = lambda v: "—" if v is None else f"{v:+.2%}"

    def line(label, x):
        ch = x["check"]
        b = ch.get("band")
        bs = f"{b[0]:+.2%}..{b[2]:+.2%}" if b else "—"
        return (f"  {label:34} all {pc(x['all'].get('avg')):>8} ({x['all'].get('n', 0):>5})  "
                f"check {pc(ch.get('avg')):>8} ({ch.get('n', 0):>4})  band {bs:20} {ch['verdict']}")  # fmt: skip

    L = [(f"Results study · {r['market']} · {r['window'][0]} to {r['window'][1]} · {r['events']} filings "
          f"(fit before {r['split']}: {r['fit_events']}, check: {r['check_events']}) · costs {r['params']['cost']:.2%}"),
         "", "Run-up (buy k sessions before the filing, sell the close before it):"]  # fmt: skip
    for k, x in r["runup"].items():
        L.append(line(k, x))
    L += [
        "",
        "Reaction (close before the filing -> first close after it, no cost):",
        line("all filings", r["react"]),
    ]
    sn = r["sell_news"]
    if sn.get("hot"):
        L.append(line(f"after a 20-session run-up >= {pc(sn['edge'])}", sn["hot"]))
    L += ["", "After the reaction (buy the first close after the filing):"]
    names = {"gain": "up >= +5% on >= 2x volume", "weak": "down <= -5% on >= 2x volume",
             "drop": "down <= -10% (J&K case)", "middle": "everything else", "all": "all filings"}  # fmt: skip
    for k, x in r["after"].items():
        L.append(f" {names[k]} — {x['events']} filings")
        for h, y in x["drifts"].items():
            L.append(line(h, y))
    dr = r.get("direction")
    if dr:
        L += ["", "Results-day direction (guessed from what is known the day before):"]
        b = dr["base"]
        for part in ("all", "fit", "check"):
            x = b[part]
            sn = "—" if x["share_neg"] is None else f"{x['share_neg']:.1%}"
            sb = "—" if x["share_big"] is None else f"{x['share_big']:.1%}"
            L.append(
                f"  {part:6} {x['n']:>5} filings · T0 negative {sn} · average T0 {pc(x['avg'])} · big move {sb}"
            )
        for i in dr["inputs"]:
            if i.get("missing"):
                L.append(f"  {i['label'][:46]:46} not available")
                continue
            g, bd = i.get("gap_neg_check"), i.get("gap_band")
            gs = (
                "too few"
                if g is None
                else f"top-bottom fifth {g:+.1%} negative (luck {bd[0]:+.1%}..{bd[2]:+.1%})"
            )
            L.append(f"  {i['label'][:46]:46} {gs}  {i['verdict']}")
        for k, m in dr["models"].items():
            if m["verdict"] == "too_few" and "auc" not in m:
                L.append(
                    f"  model: {m['label']} — too few events (fit {m['fit_n']}, check {m['check_n']})"
                )
            else:
                L.append(
                    f"  model: {m['label']} — AUC {m['auc']:.3f} (shuffled {m['auc_band'][0]:.3f}..{m['auc_band'][2]:.3f}) {m['verdict']}"
                )
    return "\n".join(L)
