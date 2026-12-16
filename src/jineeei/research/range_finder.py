"""Range finder: stocks that swing between a floor and a ceiling (the MongoDB case: buy near 330, sell near 390, three round trips
in three months while holding the stock was worth about -2%).

Three parts, one config (config/range_finder.toml):

  score   per stock and day, over 60 / 90 / 120 sessions: the range's width, visits to its bottom and top zones (a long stay in a
          zone is one visit), trendlessness (return, ADX, crossings of the 50-day average), mean reversion (5- and 10-day return
          autocorrelation, variance ratio), daily volatility and a quality filter. All gates must pass; the score ranks.
  live    the stocks that pass today, with floor, ceiling, where the price sits in the range, results date and Evaluator mark.
  study   does a high score today predict range behaviour over the next 1-3 months? Buy in the floor zone, sell in the ceiling
          zone, sell on a range break or after a maximum hold, against holding the same stocks, against random stocks of the same
          volatility (the luck band), fit 60% / check 40%.

Point in time: the score on a close uses closes up to it; a signal on a close is traded at the next close (`exec_delay`); the quality
filter reads quarters that were public on that date.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import tomllib

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import data, events, movers, paper, swing

log = logging.getLogger(__name__)

SETTINGS = ("range_method", "pct_lo", "pct_hi", "zigzag_pct", "width_min", "width_max", "vr_max", "gap_filter", "gap_sigma", "gap_results", "intraday_touches", "trend_method", "trend_max", "trend_ends_n")
COSTS = swing.COSTS  # round trip: India 0.35%, US 0.10%; each trade pays half
CHEAP = ("width", "vol", "trend", "adx", "reversion", "crossings")
ZONES = {"near_floor": "near floor", "middle": "middle", "near_ceiling": "near ceiling"}


def load_config(path=None) -> dict:
    with open(path or CONFIG_DIR / "range_finder.toml", "rb") as f:
        return tomllib.load(f)


# ----------------------------------------------------------------------------- the panel
def _adx(h: pd.DataFrame, lo: pd.DataFrame, c: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder's ADX on adjusted highs, lows and closes (dates x stocks)."""
    pc = c.shift(1)
    up, dn = h.diff(), -lo.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = np.maximum(np.maximum(h - lo, (h - pc).abs()), (lo - pc).abs())
    kw = {"alpha": 1 / n, "adjust": False, "min_periods": n}
    atr = tr.ewm(**kw).mean()
    pdi, mdi = 100 * pdm.ewm(**kw).mean() / atr, 100 * mdm.ewm(**kw).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(**kw).mean()


class RangePanel:
    """Adjusted closes (dates x stocks) with liquid-universe membership, the adjusted day highs / lows, ADX(14), the crossings of the moving
    average and (once `set_results` is called) the sessions on which a stock's results moved it."""

    def __init__(self, px: pd.DataFrame, ma: int = 50):
        w = movers.wide_frames(px)
        close = w["close"]
        self.index = pd.DatetimeIndex(close.index)
        self.cols = close.columns
        self.sym = (px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"].reindex(self.cols).to_numpy())
        self.C = close.to_numpy(dtype=float)
        self.M = w["member"].to_numpy()
        fac = w["factor"]
        if {"high", "low"} <= set(px.columns):

            def piv(col):
                return px.pivot_table(index="trade_date", columns="instrument_id", values=col, aggfunc="last").reindex(index=close.index, columns=self.cols)

            hi, lo = piv("high") * fac, piv("low") * fac
            hi, lo = hi.fillna(close), lo.fillna(close)
        else:  # no intraday range stored: the close stands in (a flatter ADX, and intraday touches equal close touches)
            hi = lo = close
        self.HI, self.LO = hi.to_numpy(dtype=float), lo.to_numpy(dtype=float)
        if (
            "open" in px.columns
        ):  # the adjusted open: a limit order fills at the open when the day gaps through it
            op = px.pivot_table(
                index="trade_date", columns="instrument_id", values="open", aggfunc="last"
            ).reindex(index=close.index, columns=self.cols)
            self.OP = (op * fac).fillna(close).to_numpy(dtype=float)
        else:
            self.OP = close.to_numpy(dtype=float)
        self.HAS_RANGE = {"high", "low"} <= set(px.columns)
        self.ADX = _adx(hi, lo, close).to_numpy(dtype=float)
        ma_ = close.rolling(ma, min_periods=ma).mean().to_numpy(dtype=float)
        s = np.sign(self.C - ma_)
        s[~np.isfinite(s)] = 0.0
        flip = np.zeros(s.shape, dtype=np.int32)
        flip[1:] = (s[1:] * s[:-1] < 0).astype(np.int32)
        self.cs = np.cumsum(flip, axis=0, dtype=np.int32)  # crossings in a window = cs[t] - cs[t - W + 1]
        self.ma = ma
        self.RES = np.zeros(self.C.shape, dtype=bool)  # True on the sessions a results filing moved the stock (the filing session and the next)

    @property
    def n(self) -> int:
        return len(self.index)

    def sessions_needed(self, cfg: dict) -> int:
        return max(cfg["score"]["windows"]) + self.ma

    def set_results(self, res: pd.DataFrame | None) -> int:
        """Marks the results sessions from a frame with symbol and filing_date (movers.results_dates). The filing may have come in the
        session or after its close, so the session of the filing and the next one both count. Returns the number of marked stock-sessions."""
        self.RES[:] = False
        if res is None or len(res) == 0:
            return 0
        col = {str(s): j for j, s in enumerate(self.sym)}
        dates = self.index.values
        for sym, d in zip(res["symbol"], pd.to_datetime(res["filing_date"]), strict=True):
            j = col.get(str(sym))
            if j is None:
                continue
            q = int(np.searchsorted(dates, np.datetime64(d.to_datetime64()), side="left"))
            if q < self.n:
                self.RES[q, j] = True
                if q + 1 < self.n:
                    self.RES[q + 1, j] = True
        return int(self.RES.sum())


# ----------------------------------------------------------------------------- quality (point in time)
class Quality:
    """Not loss-making, or with cash: trailing-4-quarter net profit >= 0 or operating cash flow > 0, from quarters public on the date."""

    def __init__(self, quarters: pd.DataFrame | None, cashflow: pd.DataFrame | None, cfg: dict):
        self.cfg = cfg["quality"]
        self.p = self._tables(quarters, "net_profit", prefer=True)
        self.c = self._tables(cashflow, "ocf", prefer=False)
        self._memo: dict = {}

    @staticmethod
    def _tables(df: pd.DataFrame | None, col: str, prefer: bool) -> dict:
        out: dict = {}
        if df is None or df.empty or col not in df:
            return out
        df = df.copy()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=[col])
        for sym, g in df.groupby("symbol"):
            if prefer and "consolidated" in g and g["consolidated"].any():
                g = g[g["consolidated"]]
            g = g.drop_duplicates("period_end", keep="last")
            avail = pd.to_datetime(g["available_on"]).fillna(pd.to_datetime(g["period_end"]) + pd.Timedelta(days=60))
            out[sym] = (avail.to_numpy("datetime64[ns]"), pd.to_datetime(g["period_end"]).to_numpy("datetime64[ns]"), g[col].to_numpy(float))
        return out

    @staticmethod
    def _ttm(tab: tuple | None, d: np.datetime64) -> float | None:
        if tab is None:
            return None
        avail, pe, val = tab
        m = avail <= d
        if m.sum() < 4:
            return None
        order = np.argsort(pe[m])[-4:]
        sel = pe[m][order]
        if (sel[-1] - sel[0]) / np.timedelta64(1, "D") > 330:  # four consecutive quarters span about 9 months
            return None
        return float(val[m][order].sum())

    def check(self, symbol: str, date: pd.Timestamp) -> dict:
        key = (symbol, date)
        if key not in self._memo:
            d = np.datetime64(date.to_datetime64())
            profit, ocf = self._ttm(self.p.get(symbol), d), self._ttm(self.c.get(symbol), d)
            if not self.cfg["require_profit_or_cash"]:
                ok = True
            elif profit is None and ocf is None:
                ok = bool(self.cfg["unknown_passes"])
            else:
                ok = bool((profit is not None and profit >= 0) or (ocf is not None and ocf > 0))
            self._memo[key] = {"ok": ok, "profit_ttm": profit, "ocf_ttm": ocf}
        return self._memo[key]


# ----------------------------------------------------------------------------- one date, all stocks
def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a - a.mean(0), b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(0) / den, np.nan)


def excluded_moves(r1: np.ndarray, res: np.ndarray, s: dict) -> np.ndarray:
    """Daily moves left out of the volatility and the variance ratio: the moves on results sessions and single-day moves beyond `gap_sigma`
    robust standard deviations (the window's median absolute deviation x 1.4826, so the gaps do not inflate their own yardstick)."""
    ex = np.zeros(r1.shape, bool)
    if not s.get("gap_filter", False):
        return ex
    if s.get("gap_results", True):
        ex |= res
    med = np.median(r1, axis=0)
    sigma = np.median(np.abs(r1 - med), axis=0) * 1.4826
    with np.errstate(invalid="ignore"):
        ex |= (np.abs(r1 - med) > s["gap_sigma"] * sigma) & (sigma > 0)
    return ex


def _vol_vr(r1: np.ndarray, z: np.ndarray, ex: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Daily volatility and the q-day variance ratio from the moves that are not excluded (a q-day return is used only if none of its
    daily moves is excluded)."""
    keep = ~ex
    nk = keep.sum(0)
    w = keep.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (r1 * w).sum(0) / nk
        v1 = (((r1 - mu) ** 2) * w).sum(0) / (nk - 1)
        rq = z[q:] / z[:-q] - 1
        cs = np.vstack([np.zeros((1, ex.shape[1])), np.cumsum(ex, axis=0)])
        okq = (cs[q:] - cs[:-q]) == 0
        wq = okq.astype(float)
        nq = okq.sum(0)
        mq = (rq * wq).sum(0) / nq
        vq = (((rq - mq) ** 2) * wq).sum(0) / (nq - 1)
        vr = vq / (q * v1)
    return np.sqrt(v1), vr


def window_stats(p: RangePanel, t: int, W: int, cfg: dict) -> dict:
    """Statistics of every stock over the W closes ending at index t (a complete window is required): the lowest / highest close, the
    volatility and variance ratio with and without the gap days left out, the return autocorrelation and the crossings."""
    s = cfg["score"]
    seg = p.C[t - W + 1 : t + 1]
    ok = np.isfinite(seg).all(0) & (seg > 0).all(0)
    z = np.where(ok, seg, 1.0)
    r1 = z[1:] / z[:-1] - 1
    q = int(s["vr_q"])
    ex = excluded_moves(r1, p.RES[t - W + 2 : t + 1] & ok, s)
    vol, vr = _vol_vr(r1, z, ex, q)
    vol_raw, vr_raw = _vol_vr(r1, z, np.zeros_like(ex), q) if ex.any() else (vol, vr)
    r5, r10 = z[5:] / z[:-5] - 1, z[10:] / z[:-10] - 1
    tr = trend_measures(p, t, W, z, ok, s)
    return {"ok": ok, "seg": seg, "z": z, "trend": tr[s.get("trend_method", "endpoint")], "trend_all": tr, "raw_lo": z.min(0), "raw_hi": z.max(0), "vol": vol, "vr": vr, "vol_raw": vol_raw, "vr_raw": vr_raw,
            "ex": ex, "gap_n": ex.sum(0), "ac5": _corr(r5[5:], r5[:-5]), "ac10": _corr(r10[10:], r10[:-10]),
            "cross": (p.cs[t] - p.cs[t - W + 1]).astype(float)}  # fmt: skip


TREND_METHODS = ("endpoint", "slope", "ends")
TREND_LABEL = {"endpoint": "endpoint", "slope": "slope", "ends": "ends"}


def trend_label(method: str, W: int, s: dict) -> str:
    return {"endpoint": f"|Return over {int(s['trend_window'])} sessions| (endpoint)",
            "slope": "|Trend over the window| (regression slope of log close)",
            "ends": f"|Trend over the window| (last {int(s.get('trend_ends_n', 10))} closes vs first {int(s.get('trend_ends_n', 10))})"}[method]


def trend_measures(p: RangePanel, t: int, W: int, z: np.ndarray, ok: np.ndarray, s: dict) -> dict[str, np.ndarray]:
    """Three readings of "how much did the stock trend", as a share (a change over the window):
      endpoint  the return over `trend_window` sessions (the old gate: it depends on one day, the close that many sessions ago);
      slope     the least-squares slope of log close over the window's W closes, as the change it implies over the window;
      ends      the average of the last `trend_ends_n` closes over the average of the first `trend_ends_n` of the window, minus 1.
    slope and ends use every close of the window (ends: 2n of them), so one odd day at either end cannot decide."""
    tw = int(s["trend_window"])
    with np.errstate(invalid="ignore", divide="ignore"):
        endpoint = p.C[t] / p.C[t - tw] - 1
        x = np.arange(W, dtype=float)
        x -= x.mean()
        y = np.log(z)
        slope = (x[:, None] * (y - y.mean(0))).sum(0) / (x @ x)
        k = max(1, min(int(s.get("trend_ends_n", 10)), W // 2))
        ends = z[-k:].mean(0) / z[:k].mean(0) - 1
    return {"endpoint": endpoint, "slope": np.where(ok, np.expm1(slope * (W - 1)), np.nan), "ends": np.where(ok, ends, np.nan)}


# ----------------------------------------------------------------------------- round trips (how the owner trades a range)
SPLIT_RATIOS = (2, 3, 4, 5, 10, 20)


def trip_scan(
    O: np.ndarray,
    Hi: np.ndarray,
    Lo: np.ndarray,
    buy: np.ndarray,
    sell: np.ndarray,
    side: float,
    min_gain: float = 0.0,
    record: bool = False,
) -> dict:
    """Round trips of one fixed range on the days of a window (rows = days, columns = stocks): a BUY fills on the first day whose low
    reaches the buy limit (floor x (1 + tol)); the SELL fills on a LATER day whose high reaches the sell limit (ceiling x (1 - tol));
    then the next buy, and so on, strictly alternating. A limit fills at its price, or at the open when the day gaps through it.
    Each trade pays `side`. Returns per stock: `n` completed trips, `good` (those with a gain of at least `min_gain` after costs),
    `gain_sum`, `days_sum` (sessions from the buy day to the sell day), `open` (bought, not yet sold at the end), `open_i`, `open_px`,
    and (with `record`) `trips`: per stock a list of {buy_i, sell_i, buy_px, sell_px, gain}."""
    T, n = Hi.shape
    pos, bpx, bi = np.zeros(n, bool), np.zeros(n), np.zeros(n, int)
    cnt, good, gsum, dsum = np.zeros(n, int), np.zeros(n, int), np.zeros(n), np.zeros(n)
    ev: list[list[dict]] = [[] for _ in range(n)] if record else []
    with np.errstate(invalid="ignore", divide="ignore"):
        for d in range(T):
            o, h, l = O[d], Hi[d], Lo[d]
            live_ = np.isfinite(h) & np.isfinite(l)
            sold = pos & live_ & (h >= sell)
            spx = np.where(np.isfinite(o) & (o >= sell), o, sell)
            gain = spx / np.where(bpx > 0, bpx, np.nan) * (1 - side) ** 2 - 1
            cnt += sold
            good += sold & (gain >= min_gain)
            gsum += np.where(sold, gain, 0.0)
            dsum += np.where(sold, d - bi, 0)
            if record:
                for j in np.flatnonzero(sold):
                    ev[j].append(
                        {
                            "buy_i": int(bi[j]),
                            "sell_i": d,
                            "buy_px": float(bpx[j]),
                            "sell_px": float(spx[j]),
                            "gain": float(gain[j]),
                        }
                    )
            pos &= ~sold
            bought = ~pos & ~sold & live_ & (l <= buy)
            bpx = np.where(bought, np.where(np.isfinite(o) & (o <= buy), o, buy), bpx)
            bi = np.where(bought, d, bi)
            pos |= bought
    out = {
        "n": cnt,
        "good": good,
        "gain_sum": gsum,
        "days_sum": dsum,
        "open": pos,
        "open_i": np.where(pos, bi, -1),
        "open_px": np.where(pos, bpx, np.nan),
    }
    if record:
        out["trips"] = ev
    return out


def split_suspect(p: RangePanel, t: int, W: int) -> np.ndarray:
    """Stocks whose window holds a split-like jump that the adjustment missed: a one-day close move that is 1/k or k (k = 2, 3, 4, 5, 10, 20)
    within 4%, or a day whose adjusted high / low cannot contain its adjusted close (the raw high / low not adjusted with the close)."""
    sl = slice(t - W, t + 1)
    c = p.C[sl]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = c[1:] / c[:-1]
        bad = np.zeros(c.shape[1], bool)
        for k in SPLIT_RATIOS:
            bad |= (np.abs(r * k - 1) < 0.04).any(0) | (np.abs(r / k - 1) < 0.04).any(0)
        if p.HAS_RANGE:
            hi, lo, cc = p.HI[t - W + 1 : t + 1], p.LO[t - W + 1 : t + 1], p.C[t - W + 1 : t + 1]
            bad |= ((hi < cc * 0.995) | (lo > cc * 1.005)).any(0)
    return bad


def trips_for_window(
    p: RangePanel,
    t: int,
    W: int,
    lo: np.ndarray,
    hi: np.ndarray,
    cfg: dict,
    side: float,
    columns: np.ndarray | None = None,
    record: bool = False,
) -> dict:
    """Round trips inside the window ending at t, with the window's own (point in time) floor and ceiling. Stocks with no range, or whose
    buy and sell limits would cross, have none. Intraday lows / highs when `[trips] intraday` (the day's close stands in otherwise)."""
    tc = cfg["trips"]
    n = p.C.shape[1]
    cols = np.arange(n) if columns is None else np.asarray(columns, int)
    sl = slice(t - W + 1, t + 1)
    intraday = bool(tc.get("intraday", True)) and p.HAS_RANGE
    Hi = (p.HI if intraday else p.C)[sl][:, cols]
    Lo = (p.LO if intraday else p.C)[sl][:, cols]
    O = p.OP[sl][:, cols] if intraday else p.C[sl][:, cols]
    tol = float(tc["tol"])
    with np.errstate(invalid="ignore"):
        buy, sell = lo[cols] * (1 + tol), hi[cols] * (1 - tol)
    valid = np.isfinite(buy) & np.isfinite(sell) & (sell > buy)
    r = trip_scan(
        O,
        Hi,
        Lo,
        np.where(valid, buy, np.inf * -1),
        np.where(valid, sell, np.inf),
        side,
        float(tc["min_gain"]),
        record,
    )
    for k in ("n", "good"):
        r[k] = np.where(valid, r[k], 0)
    r["open"] = r["open"] & valid
    full = {k: np.zeros(n, int) for k in ("n", "good")} | {
        "gain_sum": np.zeros(n),
        "days_sum": np.zeros(n),
        "open": np.zeros(n, bool),
        "open_i": np.full(n, -1),
        "open_px": np.full(n, np.nan),
        "buy": np.full(n, np.nan),
        "sell": np.full(n, np.nan),
    }
    for k in ("n", "good", "gain_sum", "days_sum", "open", "open_i", "open_px"):
        full[k][cols] = r[k]
    full["buy"][cols], full["sell"][cols] = buy, sell
    if record:
        full["trips"] = {int(j): r["trips"][i] for i, j in enumerate(cols)}
    return full


def trip_stats(tr: dict, W: int, cfg: dict) -> dict:
    """Per stock: completed trips per month, average gain after costs, sessions per trip and the trip score (percent per month of the money
    in the trade: trips per month x average trip gain), 0-100 against `[trips] score_full`."""
    tc = cfg["trips"]
    n = tr["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(n > 0, tr["gain_sum"] / n, 0.0)
        days = np.where(n > 0, tr["days_sum"] / n, np.nan)
    per_month = n / (W / 21.0)
    pm = per_month * avg
    score = 100 * np.clip(pm / float(tc["score_full"]), 0, 1)
    return {
        "per_month": per_month,
        "avg_gain": avg,
        "days_per_trip": days,
        "pm": pm,
        "score": score,
    }


def zigzag_levels(
    x: np.ndarray, th: float, min_swings: int = 2
) -> tuple[float, float, int, int] | None:
    """(floor, ceiling, swing lows, swing highs): the median of the confirmed swing lows and swing highs of a close series, where a swing
    is confirmed by a reversal of `th` from the extreme. The last, unconfirmed extreme is not used. None if there are too few swings."""
    lows: list[float] = []
    highs: list[float] = []
    hi_i = lo_i = 0
    mode = 0  # 0 unknown, 1 looking for the top of an up-move, -1 looking for the bottom of a down-move
    for i in range(1, len(x)):
        v = x[i]
        if mode == 0:
            if v > x[hi_i]:
                hi_i = i
            if v < x[lo_i]:
                lo_i = i
            if v <= x[hi_i] * (1 - th) and hi_i >= lo_i:
                highs.append(x[hi_i])
                mode, lo_i = -1, i
            elif v >= x[lo_i] * (1 + th) and lo_i >= hi_i:
                lows.append(x[lo_i])
                mode, hi_i = 1, i
        elif mode == 1:
            if v > x[hi_i]:
                hi_i = i
            elif v <= x[hi_i] * (1 - th):
                highs.append(x[hi_i])
                mode, lo_i = -1, i
        else:
            if v < x[lo_i]:
                lo_i = i
            elif v >= x[lo_i] * (1 + th):
                lows.append(x[lo_i])
                mode, hi_i = 1, i
    if len(lows) < min_swings or len(highs) < min_swings:
        return None
    return float(np.median(lows)), float(np.median(highs)), len(lows), len(highs)


def range_levels(st: dict, cfg: dict, want: np.ndarray) -> dict:
    """The floor and ceiling of every stock in `want` (the others stay NaN where the method needs per-stock work) by the configured method:
    lowest / highest close, percentiles of the closes, or the median swing low / high."""
    s = cfg["score"]
    method = s.get("range_method", "minmax")
    n = len(st["raw_lo"])
    nl, nh = np.zeros(n, int), np.zeros(n, int)
    if method == "percentile":
        lo, hi = np.percentile(st["z"], [100 * s["pct_lo"], 100 * s["pct_hi"]], axis=0)
    elif method == "zigzag":
        lo, hi = np.full(n, np.nan), np.full(n, np.nan)
        for j in np.flatnonzero(want & st["ok"]):
            r = zigzag_levels(st["z"][:, j], float(s["zigzag_pct"]), int(s["zigzag_min_swings"]))
            if r is not None:
                lo[j], hi[j], nl[j], nh[j] = r
    else:
        lo, hi = st["raw_lo"].copy(), st["raw_hi"].copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        width = np.where(np.isfinite(lo) & (lo > 0), hi / lo - 1, np.nan)
    return {"lo": lo, "hi": hi, "width": width, "nl": nl, "nh": nh, "method": method}


def range_from(method: str, W: int, s: dict, raw_lo: float, raw_hi: float, nl: int = 0, nh: int = 0) -> str:
    """Where a stock's floor and ceiling came from, in words (shown next to the levels)."""
    if method == "percentile":
        return f"{s['pct_lo']:.0%}-{s['pct_hi']:.0%} percentile of {W} closes (lowest {raw_lo:,.2f}, highest {raw_hi:,.2f})"
    if method == "zigzag":
        return f"median of {nl} swing lows / {nh} swing highs (reversal {s['zigzag_pct']:.0%}) in {W} sessions (lowest {raw_lo:,.2f}, highest {raw_hi:,.2f})"
    return f"lowest / highest close of {W} sessions"


def visit_starts(mask: np.ndarray, gap: int) -> np.ndarray:
    """Session positions where a visit to a zone starts. A stay inside the zone is one visit; two visits are separate only when
    the price was outside the zone for at least `gap` sessions between them."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return idx
    return idx[np.r_[True, np.diff(idx) > gap]]


def touches(seg: np.ndarray, lo: float, hi: float, zone: float, gap: int, seg_lo: np.ndarray | None = None, seg_hi: np.ndarray | None = None) -> dict:
    """Visits to the bottom and top zones of a range. With the day lows / highs (`seg_lo`, `seg_hi`) a visit also counts when the day
    reached the zone but the close did not."""
    r = hi - lo
    b = visit_starts((seg if seg_lo is None else np.minimum(seg, seg_lo)) <= lo + zone * r, gap)
    t = visit_starts((seg if seg_hi is None else np.maximum(seg, seg_hi)) >= hi - zone * r, gap)
    seq = sorted([(int(i), "b") for i in b] + [(int(i), "t") for i in t])
    swings = sum(1 for k in range(1, len(seq)) if seq[k][1] != seq[k - 1][1])
    return {"bottom": len(b), "top": len(t), "swings": swings}


def _tri(x: np.ndarray, centre: float, half: float) -> np.ndarray:
    return np.clip(1 - np.abs(x - centre) / half, 0, 1)


def components(st: dict, trend: np.ndarray, adx: np.ndarray, tb: np.ndarray, tt: np.ndarray, W: int, cfg: dict) -> dict:
    s = cfg["score"]
    scale = W / s["trend_window"]
    vb, vz = s.get("vr_best", 0.6), s.get("vr_zero", 1.3)
    with np.errstate(invalid="ignore"):
        return {"touches": np.clip(np.minimum(tb, tt) / 4, 0, 1), "crossings": np.clip(st["cross"] / (6 * scale), 0, 1),
                "reversion": np.clip(-(st["ac5"] + st["ac10"]) / 2 / 0.3, 0, 1), "vr": np.clip((vz - st["vr"]) / (vz - vb), 0, 1),
                "trendless": (np.clip(1 - np.abs(trend) / s["trend_max"], 0, 1) + np.clip(1 - adx / s["adx_max"], 0, 1)) / 2,
                "width": _tri(st["width"], (s["width_min"] + s["width_max"]) / 2, (s["width_max"] - s["width_min"]) / 2),
                "vol": _tri(st["vol"], (s["vol_min"] + s["vol_max"]) / 2, (s["vol_max"] - s["vol_min"]) / 2)}  # fmt: skip


def score_of(comp: dict, cfg: dict) -> np.ndarray:
    w = cfg["weights"]
    tot = sum(w.values())
    return 100 * sum(w[k] * np.nan_to_num(comp[k]) for k in w) / tot


def levels(lo, hi, cfg: dict) -> dict:
    """The floor / ceiling zones and the two break levels of a range."""
    z, lv = cfg["score"]["zone"], cfg["levels"]
    r = hi - lo
    return {"floor": lo, "ceiling": hi, "buy": lo + z * r, "sell": hi - z * r, "stop": lo * (1 - lv["stop_pct"]), "up": hi * (1 + lv["break_up_pct"])}


def evaluate_window(p: RangePanel, t: int, W: int, cfg: dict, quality: Quality | None, member: np.ndarray, adx: np.ndarray,
                    diag: tuple = (), pool_w: bool = False) -> dict:
    """Gates and score of every stock over one window. The gates run cheapest first and are cumulative (`g`), so the expensive range work
    (zigzag, touches, quality) is done only for stocks that got that far; stocks in `diag` get every number computed whatever they failed
    (for `why`)."""
    s = cfg["score"]
    n = p.C.shape[1]
    tw = int(s["trend_window"])
    st = window_stats(p, t, W, cfg)
    g = {"members": member & st["ok"]}
    g["vol"] = g["members"] & (st["vol"] >= s["vol_min"]) & (st["vol"] <= s["vol_max"])
    trend = st["trend"]  # by `trend_method`, of this window
    g["trend"] = g["vol"] & (np.abs(trend) < s["trend_max"])
    g["adx"] = g["trend"] & (adx < s["adx_max"])
    d = np.zeros(n, bool)
    d[list(diag)] = True
    pool_band = g["members"] & (st["vol"] >= s["vol_min"]) & (st["vol"] <= s["vol_max"]) if pool_w else np.zeros(n, bool)
    want = ((g["adx"] | pool_band) & (st["raw_hi"] / st["raw_lo"] - 1 >= s["width_min"])) | d  # a trimmed range is never wider than min/max
    lv = range_levels(st, cfg, want)
    g["width"] = g["adx"] & (lv["width"] >= s["width_min"]) & (lv["width"] <= s["width_max"])
    tc = cfg.get("trips", {})
    on = bool(tc.get("enabled", False))
    rep_ = (
        set(tc.get("replaces", ["touches"])) if on else set()
    )  # gates the round trips take over (shown, but not required)
    g["reversion"] = g["width"] & ((st["vr"] < s["vr_max"]) | ("reversion" in rep_))
    g["crossings"] = g["reversion"] & (
        (st["cross"] >= math.ceil(s["crossings_min"] * W / tw)) | ("crossings" in rep_)
    )
    fun = {k: int(v.sum()) for k, v in g.items()}
    cand = np.flatnonzero(g["crossings"] | d)
    passed = np.zeros(n, bool)
    tr = None
    if on:
        side = COSTS.get(cfg.get("_market"), 0.0035) / 2
        tr = trips_for_window(
            p, t, W, lv["lo"], lv["hi"], cfg, side, columns=cand, record=bool(diag)
        )
        sus = split_suspect(p, t, W) if tc.get("split_guard", True) else np.zeros(n, bool)
        ts = trip_stats(tr, W, cfg)
        tr_ok = (tr["good"] >= int(tc["min_trips"])) & ~sus
        tr |= {"stats": ts, "ok": tr_ok, "split_suspect": sus}
    tb, tt, sw = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    qual = np.zeros(n, bool)
    for j in cand:
        qual[j] = True if quality is None else quality.check(str(p.sym[j]), p.index[t])["ok"]
    fun["quality"] = int((qual & g["crossings"]).sum())
    intraday = bool(s.get("intraday_touches", False))
    for j in cand:
        if not (np.isfinite(lv["lo"][j]) and lv["hi"][j] > lv["lo"][j]):
            continue
        sl = slice(t - W + 1, t + 1)
        tc_ = touches(st["seg"][:, j], lv["lo"][j], lv["hi"][j], s["zone"], int(s["visit_gap"]),
                      p.LO[sl, j] if intraday else None, p.HI[sl, j] if intraday else None)  # fmt: skip
        tb[j], tt[j], sw[j] = tc_["bottom"], tc_["top"], tc_["swings"]
        t_ok = (
            tc_["bottom"] >= s["touches_min"] and tc_["top"] >= s["touches_min"]
        ) or "touches" in rep_
        passed[j] = bool(g["crossings"][j] and qual[j] and t_ok)
    fun["touches"] = int(passed.sum())
    if on:
        passed &= tr["ok"]
        fun["trips"] = int(passed.sum())
    comp = components(
        st | {"width": lv["width"]}, trend, adx, tb.astype(float), tt.astype(float), W, cfg
    )
    old = score_of(comp, cfg)
    score = old
    if on:  # trips per month x average trip gain (0-100); the old score breaks ties
        score = np.minimum(100.0, tr["stats"]["score"] + float(tc.get("tiebreak", 1.0)) * old / 100)
    return {"st": st, "lv": lv, "g": g, "funnel": fun, "trend": trend, "passed": passed, "tb": tb, "tt": tt, "sw": sw, "qual": qual, "comp": comp,
            "trips": tr, "old_score": old, "score": score, "pool": pool_band & (lv["width"] >= s["width_min"]) & (lv["width"] <= s["width_max"])
            if cfg["study"].get("pool_width_band", True) else pool_band}  # fmt: skip


def screen(p: RangePanel, t: int, cfg: dict, quality: Quality | None = None) -> dict:
    """The gates and the score of every stock at index t. Returns per-stock arrays (`passed`, `score`, `W`, `lo`, `hi`, ...) plus the
    pool of stocks in the volatility band (for the study's controls) and the funnel (how many survive each gate, per window)."""
    s = cfg["score"]
    wins = list(s["windows"])
    pool_w = 90 if 90 in wins else wins[len(wins) // 2]
    n = p.C.shape[1]
    adx = p.ADX[t]
    member = p.M[t] & np.isfinite(p.C[t])
    best = np.full(n, -1.0)
    nan = lambda: np.full(n, np.nan)
    out = {"W": np.zeros(n, int), "score": nan(), "passed": np.zeros(n, bool), "lo": nan(), "hi": nan(), "raw_lo": nan(), "raw_hi": nan(),
           "tb": np.zeros(n, int), "tt": np.zeros(n, int), "swings": np.zeros(n, int), "nl": np.zeros(n, int), "nh": np.zeros(n, int),
           "width": nan(), "vol": nan(), "vol_raw": nan(), "gap_n": np.zeros(n, int), "trend": nan(), "adx": adx, "ac": nan(), "vr": nan(),
           "cross": nan(), "quality": np.zeros(n, bool), "pool": np.zeros(n, bool),
           "old_score": nan(), "trips_n": np.zeros(n, int), "trips_good": np.zeros(n, int), "trips_gain": nan(), "trips_days": nan(), "trips_pm": nan(),
           "trips_open": np.zeros(n, bool), "split_suspect": np.zeros(n, bool), "pool_lo": nan(), "pool_hi": nan(), "funnel": {},
           "method": s.get("range_method", "minmax")}  # fmt: skip
    for W in wins:
        ev = evaluate_window(p, t, W, cfg, quality, member, adx, pool_w=(W == pool_w))
        st, lv = ev["st"], ev["lv"]
        if W == pool_w:
            out["pool"], out["pool_lo"], out["pool_hi"] = ev["pool"], lv["lo"], lv["hi"]
        out["funnel"][W] = ev["funnel"]
        if W == pool_w:
            pool_trend = ev["trend"]
        upd = ev["passed"] & (ev["score"] > best)
        best = np.where(upd, ev["score"], best)
        extra = (("old_score", ev["old_score"]),)
        if ev["trips"] is not None:
            ts = ev["trips"]["stats"]
            extra += (("trips_n", ev["trips"]["n"]), ("trips_good", ev["trips"]["good"]), ("trips_gain", ts["avg_gain"]),
                     ("trips_days", ts["days_per_trip"]), ("trips_pm", ts["pm"]), ("trips_open", ev["trips"]["open"]), ("split_suspect", ev["trips"]["split_suspect"]))  # fmt: skip
        for k, v in (*extra, ("W", W), ("score", ev["score"]), ("lo", lv["lo"]), ("hi", lv["hi"]), ("raw_lo", st["raw_lo"]), ("raw_hi", st["raw_hi"]),
                     ("tb", ev["tb"]), ("tt", ev["tt"]), ("swings", ev["sw"]), ("nl", lv["nl"]), ("nh", lv["nh"]), ("width", lv["width"]),
                     ("vol", st["vol"]), ("vol_raw", st["vol_raw"]), ("gap_n", st["gap_n"]), ("ac", (st["ac5"] + st["ac10"]) / 2),
                     ("vr", st["vr"]), ("cross", st["cross"]), ("quality", ev["qual"]), ("trend", ev["trend"])):  # fmt: skip
            out[k] = np.where(upd, v, out[k])
        out["passed"] |= ev["passed"]
    out["trend"] = np.where(out["passed"], out["trend"], pool_trend)  # a stock that never passed shows its trend over the middle window
    out["pool"] = out["pool"] & ~out["passed"] & np.isfinite(out["pool_lo"]) & (out["pool_hi"] > out["pool_lo"])
    return out


# ----------------------------------------------------------------------------- the live list
def _days_in_range(p: RangePanel, t: int, j: int, lo: float, hi: float, cfg: dict) -> int:
    lv = cfg["levels"]
    lo_, hi_ = lo * (1 - lv["days_in_range_tol"]), hi * (1 + lv["days_in_range_tol"])
    cap = int(min(lv["days_in_range_cap"], t))
    col = p.C[t - cap : t + 1, j]
    outside = np.flatnonzero(~((col >= lo_) & (col <= hi_)))
    return int(cap - outside[-1]) if len(outside) else cap + 1


def zone_of(position: float, zone: float) -> str:
    return "near_floor" if position <= zone * 100 else "near_ceiling" if position >= 100 - zone * 100 else "middle"


def gap_list(p: RangePanel, t: int, j: int, W: int, cfg: dict, limit: int = 8) -> list[dict]:
    """The moves of one stock in its window that the volatility and the variance ratio leave out (results days, moves beyond gap_sigma)."""
    z = p.C[t - W + 1 : t + 1, j][:, None]
    r1 = z[1:] / z[:-1] - 1
    res = p.RES[t - W + 2 : t + 1, j][:, None]
    ex = excluded_moves(r1, res, cfg["score"])[:, 0]
    dates = p.index[t - W + 2 : t + 1]
    out = [{"date": dates[i].date().isoformat(), "move": float(r1[i, 0]), "kind": "results" if res[i, 0] else "gap"} for i in np.flatnonzero(ex)]
    return sorted(out, key=lambda x: -abs(x["move"]))[:limit]


def with_market(cfg: dict, market: str | None) -> dict:
    """A copy of the config that knows the market (the trip costs are the market's)."""
    return {**cfg, "_market": market}


def trip_detail(p: RangePanel, t: int, j: int, W: int, lo: float, hi: float, cfg: dict) -> dict:
    """The round trips of one stock inside its window with the given floor / ceiling: counts, average gain after costs, sessions per trip and
    the dates, plus the open trip (bought in the buy zone, not yet sold) marked at the last close."""
    tc = cfg["trips"]
    side = COSTS.get(cfg.get("_market"), 0.0035) / 2
    lo_a, hi_a = np.full(p.C.shape[1], np.nan), np.full(p.C.shape[1], np.nan)
    lo_a[j], hi_a[j] = lo, hi
    r = trips_for_window(p, t, W, lo_a, hi_a, cfg, side, columns=np.array([j]), record=True)
    base = t - W + 1
    dates = lambda i: p.index[base + i].date().isoformat()
    trips = [
        {
            "buy": dates(x["buy_i"]),
            "sell": dates(x["sell_i"]),
            "buy_px": x["buy_px"],
            "sell_px": x["sell_px"],
            "gain": x["gain"],
            "sessions": x["sell_i"] - x["buy_i"],
        }
        for x in r["trips"][int(j)]
    ]
    n = len(trips)
    open_ = None
    if bool(r["open"][j]):
        bpx = float(r["open_px"][j])
        last = float(p.C[t, j])
        open_ = {
            "buy": dates(int(r["open_i"][j])),
            "buy_px": bpx,
            "mark": last,
            "gain": last / bpx * (1 - side) ** 2 - 1,
            "sessions": W - 1 - int(r["open_i"][j]),
        }
    return {
        "buy_limit": float(r["buy"][j]),
        "sell_limit": float(r["sell"][j]),
        "tol": float(tc["tol"]),
        "completed": n,
        "good": int(r["good"][j]),
        "min_gain": float(tc["min_gain"]),
        "avg_gain": float(np.mean([x["gain"] for x in trips])) if n else None,
        "days_per_trip": float(np.mean([x["sessions"] for x in trips])) if n else None,
        "per_month": n / (W / 21.0),
        "trips": trips,
        "open": open_,
        "intraday": bool(tc.get("intraday", True)) and p.HAS_RANGE,
    }


def build_rows(
    p: RangePanel, t: int, scr: dict, cfg: dict, names: dict | None = None
) -> list[dict]:
    rows = []
    s = cfg["score"]
    for j in np.flatnonzero(scr["passed"]):
        lo, hi, price, W = float(scr["lo"][j]), float(scr["hi"][j]), float(p.C[t, j]), int(scr["W"][j])
        lv = levels(lo, hi, cfg)
        pos = (price - lo) / (hi - lo) * 100
        gaps = gap_list(p, t, j, W, cfg)
        rows.append({"symbol": str(p.sym[j]), "name": (names or {}).get(str(p.sym[j])), "score": float(scr["score"][j]), "window": W,
                     "price": price, "position": pos, "zone": zone_of(pos, s["zone"]), **{k: float(v) for k, v in lv.items()},
                     "method": scr["method"], "raw_floor": float(scr["raw_lo"][j]), "raw_ceiling": float(scr["raw_hi"][j]),
                     "range_from": range_from(scr["method"], W, s, float(scr["raw_lo"][j]), float(scr["raw_hi"][j]), int(scr["nl"][j]), int(scr["nh"][j])),
                     "touches_bottom": int(scr["tb"][j]), "touches_top": int(scr["tt"][j]), "swings": int(scr["swings"][j]),
                     "days_in_range": _days_in_range(p, t, j, lo, hi, cfg), "width": float(scr["width"][j]), "vol": float(scr["vol"][j]),
                     "vol_with_gaps": float(scr["vol_raw"][j]), "gap_days": int(scr["gap_n"][j]), "gaps": gaps,
                     "adx": float(scr["adx"][j]), "trend": float(scr["trend"][j]), "crossings": int(scr["cross"][j]),
                     "autocorr": float(scr["ac"][j]), "variance_ratio": float(scr["vr"][j]), "old_score": float(scr["old_score"][j])}
                    | ({"trips": trip_detail(p, t, j, W, lo, hi, cfg)} if cfg.get("trips", {}).get("enabled") else {}))  # fmt: skip
    rows.sort(key=lambda r: -r["score"])
    return rows


def load_panel(conn, market: str, end: dt.date, sessions_back: int | None = None, years: int | None = None, cfg: dict | None = None) -> RangePanel | None:
    cfg = cfg or load_config()
    paper.float_numeric(conn)
    if years is not None:
        start = end - dt.timedelta(days=int(365.25 * years) + 260)
    else:
        start = end - dt.timedelta(days=int(((sessions_back or 0) or 260) * 1.5))
    px = data.prices(market, start, end, universe=f"{market}_LIQ", conn=conn)
    return RangePanel(px, int(cfg["score"]["ma"])) if len(px) else None


def red_checks(e: dict | None) -> list[dict]:
    """The Evaluator checks that made a verdict red: id, name and the evidence line of each."""
    return [{"id": c.get("id"), "name": c.get("name"), "evidence": c.get("evidence")} for c in (e or {}).get("checks") or [] if c.get("status") == "red"]


def live(conn, market: str, as_of: dt.date | None = None, cfg: dict | None = None, panel: RangePanel | None = None) -> dict:
    """Today's range stocks of the liquid universe: ranked by score with floor, ceiling, position, touches, days in range, next results
    date and Evaluator mark (a red Evaluator verdict removes a stock)."""
    cfg = with_market(cfg or load_config(), market)
    end = as_of or paper.last_session(conn, market)
    if end is None:
        return {"ok": False, "market": market, "reason": f"no {market} prices yet"}
    p = panel or load_panel(conn, market, end, sessions_back=0, cfg=cfg)
    if p is None or p.n < p.sessions_needed(cfg) + 5:
        return {"ok": False, "market": market, "reason": f"needs about {p.sessions_needed(cfg) + 5 if p else 175} sessions of liquid-universe prices"}
    t = p.n - 1
    _mark_results(conn, market, p)
    quality = Quality(_quarters(conn, market), _cashflow(conn, market), cfg)
    scr = screen(p, t, cfg, quality)
    names = dict(conn.execute("SELECT symbol, name FROM instruments WHERE market = %s", (market,)).fetchall())
    rows = build_rows(p, t, scr, cfg, names)
    evaluated, excluded = 0, []
    if cfg["quality"]["evaluator_not_red"] and rows:
        from . import evaluator

        top = rows[: int(cfg["list"]["evaluator_top"])]
        got = {r["symbol"]: r for r in evaluator.evaluate(conn, market, [r["symbol"] for r in top], p.index[t].date())}
        evaluated = len(top)
        for r in top:
            e = got.get(r["symbol"]) or {}
            r["evaluator"] = {"verdict": e.get("verdict"), "mark": e.get("mark"), "red": red_checks(e)}
        excluded = [{k: r[k] for k in ("symbol", "name", "score", "window", "price", "floor", "ceiling", "position", "zone", "evaluator")}
                    for r in top if (r["evaluator"] or {}).get("verdict") == "red"]
        rows = [r for r in top if (r["evaluator"] or {}).get("verdict") != "red"]
    rows = rows[: int(cfg["list"]["top_n"])]
    nxt = _next_results(conn, market, p.index[t].date(), [r["symbol"] for r in rows])
    watch = {w["symbol"] for w in swing.list_watch(conn, market)}
    for r in rows:
        r["next_results"] = nxt.get(r["symbol"])
        r["watching"] = r["symbol"] in watch
        r.setdefault("evaluator", None)
    return {"ok": True, "market": market, "as_of": p.index[t].date().isoformat(), "rows": rows, "excluded_red": excluded, "universe": int(scr["pool"].sum()),
            "members": int((p.M[t] & np.isfinite(p.C[t])).sum()), "funnel": {str(k): v for k, v in scr["funnel"].items()},
            "passed": int(scr["passed"].sum()), "evaluated": evaluated, "method": cfg["score"]["range_method"], "results_days": int(p.RES.any(1).sum()),
            "cfg": {k: cfg["score"][k] for k in cfg["score"]} | {"stop_pct": cfg["levels"]["stop_pct"]},
            "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}  # fmt: skip


def _mark_results(conn, market: str, p: RangePanel) -> None:
    """Results sessions of the panel's stocks from the stored results dates (nothing is marked when none are stored)."""
    if p.RES.any():
        return
    try:
        ev = events.load_events(conn, market, p.index[0].date() - dt.timedelta(days=5), p.index[-1].date() + dt.timedelta(days=1))
    except Exception:  # noqa: BLE001 - event tables may be empty on a fresh install
        conn.rollback()
        return
    p.set_results(movers.results_dates(ev))


def _quarters(conn, market: str) -> pd.DataFrame:
    from . import strong_results as sr

    try:
        return sr.load_quarters(conn, market)
    except Exception:  # noqa: BLE001 - table missing on a fresh database
        conn.rollback()
        return pd.DataFrame()


def _cashflow(conn, market: str) -> pd.DataFrame:
    from . import results_study as rs

    return rs.load_cashflow(conn, market)


def _next_results(conn, market: str, as_of: dt.date, symbols: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not symbols:
        return out
    try:
        ev = events.load_events(conn, market, as_of, as_of + dt.timedelta(days=100))
    except Exception:  # noqa: BLE001
        conn.rollback()
        return out
    if len(ev) == 0:
        return out
    ev = ev[(ev["kind"] == "results") & ev["symbol"].isin(symbols)]
    for sym, g in ev.groupby("symbol"):
        d = pd.Timestamp(g["event_date"].min()).date()
        out[sym] = {"date": d.isoformat(), "sessions": int(np.busday_count(as_of, d))}
    return out


# ----------------------------------------------------------------------------- why is (not) a stock on the list?
GATES = (
    "members",
    "vol",
    "trend",
    "adx",
    "width",
    "reversion",
    "crossings",
    "quality",
    "touches",
    "trips",
)


def _gate_rows(p: RangePanel, t: int, j: int, W: int, ev: dict, adx: np.ndarray, cfg: dict, member: np.ndarray, qual: dict) -> list[dict]:
    """Every gate's value against its threshold for one stock and window, whether or not an earlier gate failed."""
    s, st, lv = cfg["score"], ev["st"], ev["lv"]
    tw = int(s["trend_window"])
    need_cross = math.ceil(s["crossings_min"] * W / tw)
    method = s.get("trend_method", "endpoint")
    trend = ev["trend"]
    alls = ev["st"]["trend_all"]
    also = "; ".join(f"{TREND_LABEL[m]} {alls[m][j]:+.1%}" for m in TREND_METHODS if np.isfinite(alls[m][j]))
    f = lambda v, d=3: None if v is None or not np.isfinite(v) else round(float(v), d)
    rows = [
        {"key": "members", "label": "In the liquid universe, with a full window", "value": bool(member[j] and st["ok"][j]), "threshold": "yes", "ok": bool(member[j] and st["ok"][j])},
        {"key": "vol", "label": "Daily volatility" + (" (results days and big gaps left out)" if s.get("gap_filter") else ""), "value": f(st["vol"][j]),
         "threshold": f"{s['vol_min']:.1%} to {s['vol_max']:.1%}", "ok": bool(s["vol_min"] <= st["vol"][j] <= s["vol_max"]), "also": f"with every day: {st['vol_raw'][j]:.1%}"},
        {"key": "trend", "label": trend_label(method, W, s), "value": f(abs(trend[j])), "threshold": f"under {s['trend_max']:.0%}", "ok": bool(abs(trend[j]) < s["trend_max"]),
         "also": "signed: " + also},
        {"key": "adx", "label": "ADX(14)", "value": f(adx[j], 1), "threshold": f"under {s['adx_max']}", "ok": bool(adx[j] < s["adx_max"])},
        {"key": "width", "label": f"Range width ({lv['method']} range)", "value": f(lv["width"][j]), "threshold": f"{s['width_min']:.0%} to {s['width_max']:.0%}",
         "ok": bool(s["width_min"] <= lv["width"][j] <= s["width_max"]), "also": f"lowest to highest close: {st['raw_hi'][j] / st['raw_lo'][j] - 1:.0%}"},
        {"key": "reversion", "label": f"Variance ratio ({int(s['vr_q'])}-day)" + (" (gaps left out)" if s.get("gap_filter") else ""), "value": f(st["vr"][j], 2),
         "threshold": f"under {s['vr_max']}", "ok": bool(st["vr"][j] < s["vr_max"]), "also": f"with every day: {st['vr_raw'][j]:.2f}"},
        {"key": "crossings", "label": f"Crossings of the {p.ma}-day average", "value": int(st["cross"][j]), "threshold": f"at least {need_cross}", "ok": bool(st["cross"][j] >= need_cross)},
        {"key": "quality", "label": "Not loss-making, or has cash flow", "value": "profit TTM " + ("n/a" if qual["profit_ttm"] is None else f"{qual['profit_ttm']:,.0f}")
         + ", operating cash flow TTM " + ("n/a" if qual["ocf_ttm"] is None else f"{qual['ocf_ttm']:,.0f}"), "threshold": "profit >= 0 or cash flow > 0", "ok": bool(qual["ok"])},
        {"key": "touches", "label": "Visits to the bottom zone / top zone" + (" (day lows / highs count)" if s.get("intraday_touches") else ""),
         "value": f"{int(ev['tb'][j])} / {int(ev['tt'][j])}", "threshold": f"at least {int(s['touches_min'])} each", "ok": bool(ev["tb"][j] >= s["touches_min"] and ev["tt"][j] >= s["touches_min"])},
    ]  # fmt: skip
    tcf = cfg.get("trips", {})
    if tcf.get("enabled"):
        tr = ev["trips"]
        sus = bool(tr["split_suspect"][j])
        rows.append({"key": "trips", "label": f"Completed round trips (buy low <= floor +{tcf['tol']:.0%}, then sell high >= ceiling -{tcf['tol']:.0%})",
                     "value": f"{int(tr['n'][j])} completed, {int(tr['good'][j])} with a gain >= {tcf['min_gain']:.0%}" + (", 1 open" if bool(tr["open"][j]) else "")
                     + (", SPLIT-LIKE JUMP in the window" if sus else ""),
                     "threshold": f"at least {int(tcf['min_trips'])} with a gain >= {tcf['min_gain']:.0%} after costs",
                     "ok": bool(tr["good"][j] >= int(tcf["min_trips"]) and not sus)})  # fmt: skip
        for r in rows:  # a gate the trips take over is shown but not required
            if r["key"] in set(tcf.get("replaces", ["touches"])):
                r["replaced"] = True
                r["label"] += " (replaced by round trips: not required)"
    return rows


def why(conn, market: str, symbol: str, as_of: dt.date | None = None, cfg: dict | None = None, panel: RangePanel | None = None) -> dict:
    """Why a stock is, or is not, on the Range finder list: for each window every gate's value against its threshold, the levels it would
    use (and where they came from), the moves left out, the Evaluator, and the first thing to change."""
    cfg = with_market(cfg or load_config(), market)
    symbol = symbol.strip().upper()
    end = as_of or paper.last_session(conn, market)
    if end is None:
        return {"ok": False, "market": market, "symbol": symbol, "reason": f"no {market} prices yet"}
    if not conn.execute("SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)).fetchone():
        return {"ok": False, "market": market, "symbol": symbol, "reason": f"{symbol} is not a stock we have prices for in {market}"}
    p = panel or load_panel(conn, market, end, sessions_back=0, cfg=cfg)
    liquid = p is not None and symbol in set(map(str, p.sym))
    if not liquid:  # not in the liquid universe: its gates are still shown, on its own prices
        start = end - dt.timedelta(days=390)
        paper.float_numeric(conn)
        px = data.prices(market, start, end, symbols=[symbol], conn=conn)
        if len(px) == 0:
            return {"ok": False, "market": market, "symbol": symbol, "reason": f"no prices for {symbol} in the last year"}
        px = px.assign(in_universe=False)
        p = RangePanel(px, int(cfg["score"]["ma"]))
    if p.n < p.sessions_needed(cfg) + 5:
        return {"ok": False, "market": market, "symbol": symbol, "reason": f"needs about {p.sessions_needed(cfg) + 5} sessions of prices; {symbol} has {p.n}"}
    t = p.n - 1
    j = [str(x) for x in p.sym].index(symbol)
    _mark_results(conn, market, p)
    quality = Quality(_quarters(conn, market), _cashflow(conn, market), cfg)
    s = cfg["score"]
    adx = p.ADX[t]
    member = p.M[t] & np.isfinite(p.C[t])
    qual = quality.check(symbol, p.index[t])
    out_w, price = {}, float(p.C[t, j])
    for W in s["windows"]:
        ev = evaluate_window(p, t, W, cfg, quality, member, adx, diag=(j,))
        gates = _gate_rows(p, t, j, W, ev, adx, cfg, member, qual)
        lo, hi = float(ev["lv"]["lo"][j]), float(ev["lv"]["hi"][j])
        have = bool(np.isfinite(lo) and hi > lo)
        lvl = None
        if have:
            lvl = {k: float(v) for k, v in levels(lo, hi, cfg).items()} | {
                "method": ev["lv"]["method"], "position": (price - lo) / (hi - lo) * 100, "zone": zone_of((price - lo) / (hi - lo) * 100, s["zone"]),
                "raw_floor": float(ev["st"]["raw_lo"][j]), "raw_ceiling": float(ev["st"]["raw_hi"][j]),
                "from": range_from(ev["lv"]["method"], W, s, float(ev["st"]["raw_lo"][j]), float(ev["st"]["raw_hi"][j]), int(ev["lv"]["nl"][j]), int(ev["lv"]["nh"][j]))}  # fmt: skip
        failed = [g["key"] for g in gates if not g["ok"] and not g.get("replaced")]
        td = (
            trip_detail(p, t, j, W, lo, hi, cfg)
            if have and cfg.get("trips", {}).get("enabled")
            else None
        )
        out_w[W] = {"gates": gates, "failed": failed, "passes": not failed, "trips": td, "score": float(ev["score"][j]) if not failed else None, "levels": lvl,
                    "gaps": gap_list(p, t, j, W, cfg), "gap_days": int(ev["st"]["gap_n"][j])}  # fmt: skip
    best = min(out_w, key=lambda w: (len(out_w[w]["failed"]), -(out_w[w]["score"] or 0)))
    scr = screen(p, t, cfg, quality)
    listed = bool(scr["passed"][j])
    rank = int((scr["score"][np.flatnonzero(scr["passed"])] > scr["score"][j]).sum()) + 1 if listed else None
    ev_ = None
    try:
        from . import evaluator

        e = evaluator.evaluate(conn, market, [symbol], p.index[t].date())
        ev_ = {"verdict": e[0].get("verdict"), "mark": e[0].get("mark"), "red": red_checks(e[0])} if e else None
    except Exception:  # noqa: BLE001 - the Evaluator is extra context here
        conn.rollback()
    red = bool(ev_ and ev_["verdict"] == "red" and cfg["quality"]["evaluator_not_red"])
    nm = conn.execute("SELECT name FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)).fetchone()
    bw = out_w[best]
    if listed and not red:
        summary = f"{symbol} passes every gate (best window {int(scr['W'][j])} sessions, score {scr['score'][j]:.0f}, rank {rank} of {int(scr['passed'].sum())}) and is on the list."
    elif listed:
        names = "; ".join(f"{c['id']} {c['name']}" for c in ev_["red"]) or "no check named"
        summary = f"{symbol} passes every gate (score {scr['score'][j]:.0f}) but the Evaluator is red ({names}), so the live list drops it."
    else:
        miss = ", ".join(bw["failed"])
        summary = f"{symbol} is not on the list. Closest window: {best} sessions; failing: {miss}."
        if not liquid:
            summary += " It is also outside the liquid universe on this date, which the list requires."
    return {"ok": True, "market": market, "symbol": symbol, "name": nm[0] if nm else None, "as_of": p.index[t].date().isoformat(), "price": price,
            "liquid": liquid, "listed": listed, "rank": rank, "score": float(scr["score"][j]) if listed else None, "best_window": int(best),
            "windows": {str(w): v for w, v in out_w.items()}, "evaluator": ev_, "summary": summary, "method": s["range_method"],
            "watching": any(w["symbol"] == symbol for w in swing.list_watch(conn, market))}  # fmt: skip


def acceptance(conn, cfg: dict | None = None, panel: RangePanel | None = None) -> dict:
    """The hand-checked cases of [trips.acceptance] against the data: the `listed` stocks must be on the list (every gate, round trips
    included) and the `below_gate` stocks must fail the round-trip gate in every window. Prints nothing; the command shows it."""
    cfg = cfg or load_config()
    ac = cfg["trips"].get("acceptance", {})
    market = ac.get("market", "US")
    as_of = dt.date.fromisoformat(ac["as_of"]) if ac.get("as_of") else None
    rows = []
    for sym in ac.get("listed", []):
        r = why(conn, market, sym, as_of=as_of, cfg=cfg, panel=panel)
        if not r.get("ok"):
            rows.append({"symbol": sym, "expect": "listed", "ok": False, "detail": r.get("reason")})
            continue
        best = r["windows"][str(r["best_window"])]
        rows.append({"symbol": sym, "expect": "listed", "ok": bool(r["listed"]), "detail": "on the list" if r["listed"] else "not listed: failing " + ", ".join(best["failed"]),
                     "trips": (best.get("trips") or {}).get("completed")})  # fmt: skip
    for sym in ac.get("below_gate", []):
        r = why(conn, market, sym, as_of=as_of, cfg=cfg, panel=panel)
        if not r.get("ok"):
            rows.append(
                {
                    "symbol": sym,
                    "expect": "below the trip gate",
                    "ok": False,
                    "detail": r.get("reason"),
                }
            )
            continue
        passing = [
            w
            for w, d in r["windows"].items()
            if (g := next((x for x in d["gates"] if x["key"] == "trips"), None)) and g["ok"]
        ]
        trips = max(((d.get("trips") or {}).get("completed") or 0) for d in r["windows"].values())
        rows.append({"symbol": sym, "expect": "below the trip gate", "ok": not passing, "trips": trips,
                     "detail": "fails the trip gate in every window" if not passing else "passes the trip gate in the " + ", ".join(passing) + " session window(s)"})  # fmt: skip
    return {
        "ok": all(x["ok"] for x in rows),
        "market": market,
        "as_of": as_of.isoformat() if as_of else None,
        "rows": rows,
    }


def text_acceptance(r: dict) -> str:
    L = [
        f"Range finder acceptance · {r['market']} · close of {r['as_of'] or 'latest'}: "
        + ("ALL AS EXPECTED" if r["ok"] else "NOT AS EXPECTED")
    ]
    for x in r["rows"]:
        L.append(
            f"  {'ok  ' if x['ok'] else 'MISS'} {x['symbol']:8} expected {x['expect']:20} {x['detail']}"
            + (f"  ({x['trips']} completed trips)" if x.get("trips") is not None else "")
        )
    return "\n".join(L)


def trip_lines(td: dict) -> list[str]:
    """The round trips of one window as text: the limits, the counts, and every trip with its dates."""
    src = "day lows / highs" if td["intraday"] else "closes"
    L = [
        f"  round trips ({src}): buy when low <= {td['buy_limit']:,.2f} (floor +{td['tol']:.0%}), sell when high >= {td['sell_limit']:,.2f} (ceiling -{td['tol']:.0%})"
    ]
    if td["completed"]:
        L.append(f"    {td['completed']} completed ({td['good']} with a gain >= {td['min_gain']:.0%}), average {td['avg_gain']:+.1%} after costs, "
                 f"{td['days_per_trip']:.0f} sessions a trip, {td['per_month']:.2f} a month")  # fmt: skip
    else:
        L.append("    none completed")
    for x in td["trips"]:
        L.append(
            f"    {x['buy']} bought {x['buy_px']:,.2f} -> {x['sell']} sold {x['sell_px']:,.2f}  {x['gain']:+.1%}  ({x['sessions']} sessions)"
        )
    o = td.get("open")
    if o:
        L.append(
            f"    open: bought {o['buy']} at {o['buy_px']:,.2f}, now {o['mark']:,.2f} ({o['gain']:+.1%}), {o['sessions']} sessions held"
        )
    return L


def text_why(r: dict) -> str:
    if not r.get("ok"):
        return f"Range finder why · {r.get('market', '')} {r.get('symbol', '')}: {r.get('reason')}"
    L = [f"Range finder · why {r['symbol']} ({r['market']}, close of {r['as_of']}, price {r['price']:,.2f}, {r['method']} range)", r["summary"]]
    if r.get("evaluator"):
        L.append(f"Evaluator: {r['evaluator']['verdict']} {r['evaluator']['mark']}")
        for c in r["evaluator"].get("red") or []:
            L.append(f"  RED {c['id']} {c['name']}: {c['evidence']}")
    for w, d in r["windows"].items():
        L += ["", f"{w} sessions" + ("  <- closest" if int(w) == r["best_window"] else "") + ("  (passes)" if d["passes"] else "")]
        for g in d["gates"]:
            val = g["value"] if isinstance(g["value"], str) else ("yes" if g["value"] is True else "no" if g["value"] is False else g["value"])
            L.append(f"  {'ok  ' if g['ok'] else 'FAIL'} {g['label'][:62]:62} {val!s:>40}  (needs {g['threshold']})" + (f"  [{g['also']}]" if g.get("also") else ""))
        lv = d["levels"]
        if lv:
            L.append(f"  levels: floor {lv['floor']:,.2f}  buy zone <= {lv['buy']:,.2f}  sell zone >= {lv['sell']:,.2f}  ceiling {lv['ceiling']:,.2f}  stop {lv['stop']:,.2f}"
                     f"  | now at {lv['position']:.0f}% ({lv['zone'].replace('_', ' ')})")  # fmt: skip
            L.append(f"  range from: {lv['from']}")
        else:
            L.append("  levels: no range by this method (too few swings, or no full window)")
        td = d.get("trips")
        if td:
            L += trip_lines(td)
        if d["gaps"]:
            L.append("  moves left out of volatility / variance ratio: " + ", ".join(f"{g['date']} {g['move']:+.1%} ({g['kind']})" for g in d["gaps"]) + f"  [{d['gap_days']} days]")
    return "\n".join(L)


# ----------------------------------------------------------------------------- the rule on history (vectorised over stock-dates)
def simulate_batch(P: np.ndarray, buy, sell, stop, up, side: float, delay: int, max_hold: int) -> dict:
    """The range rule on E paths of H+1 closes (column 0 = the signal close): buy when a close is at or below `buy` (the floor zone), sell
    when it is at or above `sell` (the ceiling zone), sell when it is at or below `stop` (the range broke down, no more buys), stop
    buying when it reaches `up` (broke up), sell after `max_hold` sessions. A signal on close i is traded at close i+delay; the end
    sells what is held. Each trade pays `side`. Returns per-path arrays."""
    E, L = P.shape
    H = L - 1
    buy, sell, stop, up = (np.asarray(x, float) for x in (buy, sell, stop, up))
    cap, sh = np.ones(E), np.zeros(E)
    pos, active = np.zeros(E, bool), np.ones(E, bool)
    basis, bought_i = np.ones(E), np.zeros(E, int)
    trips, trip_sum, wins, stop_sum, stop_n, invested = (np.zeros(E) for _ in range(6))
    dn_hit, up_hit = np.zeros(E, bool), np.zeros(E, bool)
    for i in range(H - delay + 1):
        c, x = P[:, i], P[:, i + delay]
        live_ = np.isfinite(c) & np.isfinite(x)
        held = pos & live_
        is_stop = held & (c <= stop)
        is_sell = held & ~is_stop & (c >= sell)
        is_time = held & ~is_stop & ~is_sell & (i + delay - bought_i >= max_hold)
        ex = is_stop | is_sell | is_time
        out_ = ~pos & active & live_
        proceeds = sh * np.where(live_, x, 0.0) * (1 - side)
        tr = np.where(ex, proceeds / basis - 1, 0.0)
        cap = np.where(ex, proceeds, cap)
        trips += ex
        trip_sum += tr
        wins += ex & (tr > 0)
        stop_sum += np.where(is_stop, tr, 0.0)
        stop_n += is_stop
        sh = np.where(ex, 0.0, sh)
        pos = pos & ~ex
        dn_hit |= is_stop | (out_ & (c <= stop))
        up_hit |= out_ & (c >= up)
        active &= ~(is_stop | (out_ & ((c <= stop) | (c >= up))))
        buy_now = out_ & active & (c <= buy)
        basis = np.where(buy_now, cap, basis)
        sh = np.where(buy_now, cap * (1 - side) / np.where(live_, x, 1.0), sh)
        bought_i = np.where(buy_now, i + delay, bought_i)
        pos = pos | buy_now
        invested += pos
    last = P[:, H]
    end_val = np.where(pos, sh * np.where(np.isfinite(last), last, 0.0) * (1 - side), cap)
    first = P[:, delay]
    with np.errstate(invalid="ignore", divide="ignore"):
        hold = last / first * (1 - side) ** 2 - 1
    return {"ret": end_val - 1, "hold": hold, "edge": end_val - 1 - hold, "trips": trips, "trip_sum": trip_sum, "trip_wins": wins,
            "stop_sum": stop_sum, "stop_n": stop_n, "invested": invested / max(H - delay + 1, 1), "dn_hit": dn_hit, "up_hit": up_hit}  # fmt: skip


def simulate_trips(
    Po: np.ndarray,
    Ph: np.ndarray,
    Pl: np.ndarray,
    Pc: np.ndarray,
    buy_lim,
    sell_lim,
    stop,
    up,
    side: float,
) -> dict:
    """The round-trip rule forward, on E paths of H+1 days (column 0 = the signal day) with the range fixed at the signal (point in time):
    a limit buy fills on the first later day whose low reaches `buy_lim` (floor x (1 + tol)), the limit sell on a LATER day whose high
    reaches `sell_lim` (ceiling x (1 - tol)); a limit fills at its price or at the open when the day gaps through it. A close at or
    below `stop` (the range broke down) sells at that close and ends the buying; a close at or above `up` (broke up) ends the buying.
    What is still held at the end is valued at the last close. Each trade pays `side`. Same outputs as simulate_batch; `hold` buys at the
    open of day 1 and sells at the last close."""
    E, L = Pc.shape
    H = L - 1
    buy_lim, sell_lim, stop, up = (np.asarray(x, float) for x in (buy_lim, sell_lim, stop, up))
    cap, sh = np.ones(E), np.zeros(E)
    pos, active = np.zeros(E, bool), np.isfinite(Pc[:, 0])
    bpx = np.ones(E)
    trips, trip_sum, wins, stop_sum, stop_n, invested = (np.zeros(E) for _ in range(6))
    dn_hit, up_hit = np.zeros(E, bool), np.zeros(E, bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(1, H + 1):
            o, h, l, c = Po[:, i], Ph[:, i], Pl[:, i], Pc[:, i]
            live_ = np.isfinite(c)
            sold = pos & live_ & (h >= sell_lim)
            spx = np.where(o >= sell_lim, o, sell_lim)
            broke = pos & live_ & ~sold & (c <= stop)
            ex = sold | broke
            px = np.where(sold, spx, c)
            proceeds = sh * np.where(ex, px, 0.0) * (1 - side)
            tr = np.where(ex, px / bpx * (1 - side) ** 2 - 1, 0.0)
            cap = np.where(ex, proceeds, cap)
            trips += ex
            trip_sum += tr
            wins += ex & (tr > 0)
            stop_sum += np.where(broke, tr, 0.0)
            stop_n += broke
            sh = np.where(ex, 0.0, sh)
            pos = pos & ~ex
            out_ = ~pos & active & live_
            dn_hit |= broke | (out_ & (c <= stop))
            up_hit |= out_ & (c >= up)
            active &= ~(broke | (out_ & ((c <= stop) | (c >= up))))
            bought = out_ & active & ~sold & (l <= buy_lim)
            fill = np.where(o <= buy_lim, o, buy_lim)
            sh = np.where(bought, cap * (1 - side) / np.where(bought, fill, 1.0), sh)
            bpx = np.where(bought, fill, bpx)
            pos = pos | bought
            invested += pos
        last = Pc[:, H]
        end_val = np.where(pos, sh * np.where(np.isfinite(last), last, 0.0) * (1 - side), cap)
        first = Po[:, 1]
        hold = last / first * (1 - side) ** 2 - 1
    return {"ret": end_val - 1, "hold": hold, "edge": end_val - 1 - hold, "trips": trips, "trip_sum": trip_sum, "trip_wins": wins,
            "stop_sum": stop_sum, "stop_n": stop_n, "invested": invested / max(H, 1), "dn_hit": dn_hit, "up_hit": up_hit}  # fmt: skip


def path_behaviour(P: np.ndarray, buy, sell, stop, up) -> dict:
    """What the price did against the range, independent of any trading: first break (down / up / none), and whether it visited both zones."""
    with np.errstate(invalid="ignore"):
        dn, hi = P <= np.asarray(stop)[:, None], P >= np.asarray(up)[:, None]
    big = P.shape[1] + 1
    first_dn = np.where(dn.any(1), dn.argmax(1), big)
    first_up = np.where(hi.any(1), hi.argmax(1), big)
    brk = np.where(first_dn < first_up, "down", np.where(first_up < first_dn, "up", "none"))
    with np.errstate(invalid="ignore"):
        both = (P <= np.asarray(buy)[:, None]).any(1) & (P >= np.asarray(sell)[:, None]).any(1)
    return {"break": brk, "break_i": np.minimum(first_dn, first_up), "both_zones": both}


# ----------------------------------------------------------------------------- the study
def _paths(p: RangePanel, rows: np.ndarray, cols: np.ndarray, H: int) -> np.ndarray:
    idx = rows[:, None] + np.arange(H + 1)[None, :]
    P = p.C[idx, cols[:, None]]
    ok = np.isfinite(P[:, 0])
    P = np.array(pd.DataFrame(P.T).ffill().to_numpy().T, dtype=float)  # a stock that stopped trading keeps its last close (a writable copy: pandas 3 returns read-only arrays)
    P[~ok] = np.nan
    return P


def _paths4(p: RangePanel, rows: np.ndarray, cols: np.ndarray, H: int) -> tuple[np.ndarray, ...]:
    """Open, high, low and close of each stock-date over the next H sessions (column 0 = the signal day). A stock that stopped trading keeps
    its last close for all four."""
    idx = rows[:, None] + np.arange(H + 1)[None, :]
    c = _paths(p, rows, cols, H)
    out = []
    for arr in (p.OP, p.HI, p.LO):
        x = arr[idx, cols[:, None]]
        x = np.where(np.isfinite(x), x, c)
        out.append(np.where(np.isfinite(c), x, np.nan))
    return (*out, c)


def _agg(x: np.ndarray, mask: np.ndarray) -> dict:
    v = x[mask & np.isfinite(x)]
    return {"n": len(v), "avg": float(v.mean()) if len(v) else None}


def _verdict(n: int, avg, band, min_n: int) -> str:
    if n < min_n or avg is None or band is None:
        return "too_few"
    return "above" if avg > band[2] and avg > 0 else "below" if avg < band[0] else "inside"


def _draw_band(rng, pool_by_row: dict, need_by_row: dict, reps: int, series: dict[str, np.ndarray]) -> dict[str, list[float]] | None:
    """Mean of each series over `need` random pool stock-dates per sample date (the same number the cell has), `reps` times."""
    rows = [r for r, k in need_by_row.items() if k > 0 and len(pool_by_row.get(r, ())) > 0]
    if not rows:
        return None
    tot = sum(need_by_row[r] for r in rows)
    sums = {k: np.zeros(reps) for k in series}
    for r in rows:
        pool = pool_by_row[r]
        pick = pool[rng.integers(0, len(pool), size=(reps, need_by_row[r]))]
        for k, arr in series.items():
            with np.errstate(invalid="ignore"):
                sums[k] += np.nansum(arr[pick], axis=1)
    return {k: [float(v) for v in np.percentile(s / tot, [2.5, 50, 97.5])] for k, s in sums.items()}


def sample_rows(p: RangePanel, cfg: dict) -> np.ndarray:
    st = cfg["study"]
    first = p.sessions_needed(cfg) + 1
    last = p.n - 1 - max(st["horizons"]) - int(st["exec_delay"])
    return np.arange(first, last + 1, int(st["stride"])) if last >= first else np.array([], int)


def study(p: RangePanel, market: str, cfg: dict | None = None, quality: Quality | None = None, results: pd.DataFrame | None = None,
          seed: int = 0, detail: bool = True) -> dict:
    """Does a high range score today predict range behaviour over the next 1-3 months? (`detail=False` skips the breakdowns of the
    reference cell: used for the variants, which only need the cells.)"""
    cfg = with_market(cfg or load_config(), market)
    if results is not None and len(results) and not p.RES.any():
        p.set_results(results)  # results days are left out of the volatility and the variance ratio (when the gap filter is on)
    st = cfg["study"]
    min_n = int(st["min_episodes"])
    side = COSTS[market] / 2
    delay, max_hold = int(st["exec_delay"]), int(st["max_hold"])
    rows = sample_rows(p, cfg)
    if len(rows) < 12:
        return {"ok": False, "market": market, "reason": f"needs 12 sample dates ({st['stride']} sessions apart, {max(st['horizons'])} sessions of follow-up); have {len(rows)}. More price history is needed"}  # fmt: skip
    rng = np.random.default_rng(seed)
    sel_r, sel_j, pool_r, pool_j = [], [], [], []
    sel_cols: dict[str, list] = {k: [] for k in ("score", "lo", "hi", "vol")}
    pool_cols: dict[str, list] = {k: [] for k in ("lo", "hi")}
    mid = int(cfg["score"]["windows"][len(cfg["score"]["windows"]) // 2])
    funnel = {
        k: 0
        for k in (
            "members",
            "width",
            "vol",
            "trend",
            "adx",
            "reversion",
            "crossings",
            "quality",
            "touches",
            "trips",
        )
    }
    for t in rows:
        s = screen(p, t, cfg, quality)
        for k in funnel:
            funnel[k] += s["funnel"][mid].get(k, 0)
        j = np.flatnonzero(s["passed"])
        sel_r += [t] * len(j)
        sel_j += list(j)
        for k in sel_cols:
            sel_cols[k] += list(s[k][j])
        jp = np.flatnonzero(s["pool"])
        pool_r += [t] * len(jp)
        pool_j += list(jp)
        pool_cols["lo"] += list(s["pool_lo"][jp])
        pool_cols["hi"] += list(s["pool_hi"][jp])
    sel_r, sel_j, pool_r, pool_j = (np.array(x, int) for x in (sel_r, sel_j, pool_r, pool_j))
    sel = {k: np.array(v, float) for k, v in sel_cols.items()}
    pool = {k: np.array(v, float) for k, v in pool_cols.items()}
    dates = p.index[rows]
    split_i = int(len(rows) * float(st["fit_share"]))
    split = dates[split_i]
    out: dict = {"ok": True, "market": market, "window": [dates[0].date().isoformat(), dates[-1].date().isoformat()], "sample_dates": len(rows),
                 "split": split.date().isoformat(), "fit_dates": split_i, "check_dates": len(rows) - split_i, "cost": COSTS[market],
                 "selected": len(sel_r), "pool": len(pool_r), "funnel": funnel, "exec_delay": delay, "max_hold": max_hold, "stop_pct": cfg["levels"]["stop_pct"]}  # fmt: skip
    if len(sel_r) < min_n:
        return out | {"ok": False, "reason": f"only {len(sel_r)} stock-dates pass the range gates over {len(rows)} sample dates; needs {min_n}+ (loosen config/range_finder.toml [score] or add history)"}  # fmt: skip
    lv_sel = levels(sel["lo"], sel["hi"], cfg)
    lv_pool = levels(pool["lo"], pool["hi"], cfg)
    res_by_sym: dict = {}
    if results is not None and len(results):
        res_by_sym = {s: g["filing_date"].sort_values().to_numpy("datetime64[ns]") for s, g in results.groupby("symbol")}
    pool_idx = {int(r): np.flatnonzero(pool_r == r) for r in rows}  # the control pool of each sample date
    sel_idx = {int(r): np.flatnonzero(sel_r == r) for r in rows}
    cells, sims = [], {}
    tcfg = cfg.get("trips", {})
    trip_rule = bool(tcfg.get("enabled", False) and tcfg.get("study", True))
    tol = float(tcfg.get("tol", 0.03))
    out["rule"] = "round_trips" if trip_rule else "closes"
    for H in st["horizons"]:
        Ps, Pp = _paths(p, sel_r, sel_j, H), _paths(p, pool_r, pool_j, H)
        if trip_rule:  # the rule the owner trades: limit fills from the day's low / high, the range fixed at the signal
            sim_s = simulate_trips(
                *_paths4(p, sel_r, sel_j, H),
                lv_sel["floor"] * (1 + tol),
                lv_sel["ceiling"] * (1 - tol),
                lv_sel["stop"],
                lv_sel["up"],
                side,
            )
            sim_p = simulate_trips(
                *_paths4(p, pool_r, pool_j, H),
                lv_pool["floor"] * (1 + tol),
                lv_pool["ceiling"] * (1 - tol),
                lv_pool["stop"],
                lv_pool["up"],
                side,
            )
        else:
            sim_s = simulate_batch(
                Ps,
                lv_sel["buy"],
                lv_sel["sell"],
                lv_sel["stop"],
                lv_sel["up"],
                side,
                delay,
                max_hold,
            )
            sim_p = simulate_batch(
                Pp,
                lv_pool["buy"],
                lv_pool["sell"],
                lv_pool["stop"],
                lv_pool["up"],
                side,
                delay,
                max_hold,
            )
        beh_s = path_behaviour(Ps, lv_sel["buy"], lv_sel["sell"], lv_sel["stop"], lv_sel["up"])
        beh_p = path_behaviour(Pp, lv_pool["buy"], lv_pool["sell"], lv_pool["stop"], lv_pool["up"])
        sims[H] = {"sel": sim_s, "pool": sim_p, "beh_sel": beh_s, "beh_pool": beh_p, "P": Ps}
        sims[H]["held_pool"] = (beh_p["break"] == "none").astype(float)
        sims[H]["held_sel"] = (beh_s["break"] == "none").astype(float)
    fit_row = {int(r): (dates[k] < split) for k, r in enumerate(rows)}
    sel_fit = np.array([fit_row[int(r)] for r in sel_r])
    # the pool's luck band for a cell: random vol-matched stock-dates, the same number per sample date as the cell has
    n_cells = len(st["horizons"]) * len(st["cutoffs"])
    for H in st["horizons"]:
        S = sims[H]
        for cut in st["cutoffs"]:
            cell = {"key": f"h{H}_s{cut}", "horizon": H, "cutoff": cut}
            hit = sel["score"] >= cut
            for name, per_s in (("fit", sel_fit), ("check", ~sel_fit)):
                m = hit & per_s
                n = int(m.sum())
                need = {int(r): int(m[sel_idx[int(r)]].sum()) for r in rows if (fit_row[int(r)] == (name == "fit"))}
                pbr = {r: pool_idx[r] for r in need if need[r]}
                band = _draw_band(rng, pbr, need, int(st["reps"]), {"edge": S["pool"]["edge"], "held": S["held_pool"]}) if n >= min_n else None
                a_edge, a_ret, a_hold = _agg(S["sel"]["edge"], m), _agg(S["sel"]["ret"], m), _agg(S["sel"]["hold"], m)
                held = float(S["held_sel"][m].mean()) if n else None
                both = float(S["beh_sel"]["both_zones"][m].mean()) if n else None
                cell[name] = {"n": n, "strategy": a_ret["avg"], "hold": a_hold["avg"], "edge": a_edge["avg"], "band": band["edge"] if band else None,
                              "held": held, "held_band": band["held"] if band else None, "both_zones": both,
                              "trips": float(S["sel"]["trips"][m].mean()) if n else None, "invested": float(S["sel"]["invested"][m].mean()) if n else None,
                              "verdict": _verdict(n, a_edge["avg"], band["edge"] if band else None, min_n)}  # fmt: skip
            cells.append(cell)
    both_ok = [c for c in cells if c["fit"]["n"] >= min_n and c["check"]["n"] >= min_n]
    leads = [c["key"] for c in both_ok if c["fit"]["verdict"] == "above" and c["check"]["verdict"] == "above"]
    chosen = max(both_ok, key=lambda c: c["fit"]["edge"]) if both_ok else None
    out["cells"] = cells
    out["cell_counts"] = {"tested": n_cells, "with_both_periods": len(both_ok), "above_check": sum(c["check"]["verdict"] == "above" for c in both_ok),
                          "above_both": len(leads), "expected_above_one_period": round(float(st["chance_per_cell"]) * len(both_ok), 1)}  # fmt: skip
    out["leads"], out["chosen"] = leads, chosen["key"] if chosen else None
    ref = chosen or (max(cells, key=lambda c: (c["fit"]["n"] >= min_n, c["fit"]["edge"] or -9)) if cells else None)
    out["reference"] = ref["key"] if ref else None
    out["settings"] = {k: cfg["score"].get(k) for k in SETTINGS} | {
        "trips": {
            k: cfg.get("trips", {}).get(k)
            for k in ("enabled", "tol", "min_trips", "min_gain", "intraday", "replaces")
        }
    }
    if ref and detail:
        out |= _detail(p, ref, sims[ref["horizon"]], sel, sel_r, sel_j, sel_fit, lv_sel, res_by_sym, cfg, rng, side)
    out["conclusion"] = _conclusion(out, chosen, min_n)
    return out


def _detail(p, ref, S, sel, sel_r, sel_j, sel_fit, lv_sel, res_by_sym, cfg, rng, side) -> dict:
    """How often ranges break (up / down) and what a break cost, results-day gaps inside ranges, the score in fifths, and the controls
    (holding, random same-volatility stocks, same volatility and width but failing the other gates) for the reference cell."""
    st = cfg["study"]
    cut = ref["cutoff"]
    m = sel["score"] >= cut
    ss, sp = S["sel"], S["pool"]
    n = int(m.sum())
    brk = S["beh_sel"]["break"]
    bp = S["beh_pool"]["break"]
    share = lambda b, mask, k: float((b[mask] == k).mean()) if mask.sum() else None
    dn = m & (brk == "down")
    pool_all = np.ones(len(bp), bool)
    sim_dn = m & ss["dn_hit"]
    out: dict = {"breaks": {
        "n": n, "down": share(brk, m, "down"), "up": share(brk, m, "up"), "none": share(brk, m, "none"),
        "pool_down": share(bp, pool_all, "down"), "pool_up": share(bp, pool_all, "up"), "pool_none": share(bp, pool_all, "none"),
        "stop_trades": int(ss["stop_n"][m].sum()), "stop_trade_avg": float(ss["stop_sum"][m].sum() / ss["stop_n"][m].sum()) if ss["stop_n"][m].sum() else None,
        "broke_down_strategy": float(ss["ret"][dn].mean()) if dn.sum() else None, "broke_down_hold": float(ss["hold"][dn].mean()) if dn.sum() else None,
        "broke_down_traded": float(sim_dn.sum() / dn.sum()) if dn.sum() else None}}  # fmt: skip
    # results-day gaps inside the ranges
    gaps, has, broke_at = np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)
    idx = np.flatnonzero(m)
    H = ref["horizon"]
    for k, e in enumerate(idx):
        sym, t0 = str(p.sym[sel_j[e]]), int(sel_r[e])
        arr = res_by_sym.get(sym)
        if arr is None:
            continue
        d0, d1 = p.index[t0].to_datetime64(), p.index[min(t0 + H, p.n - 1)].to_datetime64()
        inside = arr[(arr > d0) & (arr <= d1)]
        if not len(inside):
            continue
        q = int(np.searchsorted(p.index.values, inside[0]))
        c = p.C[:, sel_j[e]]
        r = [abs(c[x] / c[x - 1] - 1) for x in (q, q + 1) if 0 < x < p.n and np.isfinite(c[x]) and np.isfinite(c[x - 1])]
        if r:
            has[k], gaps[k] = True, max(r)
            bi = S["beh_sel"]["break_i"][e]
            broke_at[k] = brk[e] == "down" and 0 <= bi + t0 - q <= 1
    edge = ss["edge"][m]
    out["results"] = {"with_results": int(has.sum()), "share": float(has.mean()) if n else None, "avg_gap": float(np.nanmean(gaps)) if has.any() else None,
                      "avg_daily_move": float(np.nanmean(sel["vol"][m])) if n else None,
                      "edge_with": float(np.nanmean(edge[has])) if has.any() else None, "edge_without": float(np.nanmean(edge[~has])) if (~has).any() else None,
                      "breaks_at_results": int(broke_at.sum()), "breaks_down": int(dn.sum()), "n_without": int((~has).sum())}  # fmt: skip
    # controls on the reference cell's horizon, all sample dates
    chk = m & ~sel_fit
    if chk.sum() >= int(st["min_episodes"]):
        sb = shuffle_band(S["P"], lv_sel, chk, side, int(st["exec_delay"]), int(st["max_hold"]), min(int(st["reps"]), 200), rng)
        edge = float(np.nanmean(ss["edge"][chk]))
        out["shuffle"] = {"n": int(chk.sum()), "edge": edge, "band": sb, "verdict": _verdict(int(chk.sum()), edge, sb, int(st["min_episodes"]))}
    out["controls"] = {
        "selected": {"n": n, "strategy": float(ss["ret"][m].mean()) if n else None, "hold": float(ss["hold"][m].mean()) if n else None,
                     "edge": float(ss["edge"][m].mean()) if n else None, "held": float(S["held_sel"][m].mean()) if n else None},
        "vol_matched": {"n": len(sp["ret"]), "strategy": float(np.nanmean(sp["ret"])), "hold": float(np.nanmean(sp["hold"])), "edge": float(np.nanmean(sp["edge"])),
                        "held": float(S["held_pool"].mean())}}  # fmt: skip
    # fifths of the score among all the stocks that pass the gates (edges from the fit period)
    if st["fifths"] and len(sel["score"]) >= 50:
        fits = sel["score"][sel_fit]
        edges = np.quantile(fits, np.linspace(0, 1, 6)[1:-1]) if len(fits) >= 25 else None
        if edges is not None:
            q = np.searchsorted(edges, sel["score"], side="right")
            fifths = []
            for b in range(5):
                row = {"fifth": b + 1, "range": [None if b == 0 else float(edges[b - 1]), None if b == 4 else float(edges[b])]}
                for name, per in (("fit", sel_fit), ("check", ~sel_fit)):
                    mm = (q == b) & per
                    row[name] = {"n": int(mm.sum()), "edge": float(ss["edge"][mm].mean()) if mm.sum() else None,
                                 "held": float(S["held_sel"][mm].mean()) if mm.sum() else None,
                                 "down": float((brk[mm] == "down").mean()) if mm.sum() else None}  # fmt: skip
                fifths.append(row)
            out["fifths"] = fifths
    return out


def shuffle_band(P: np.ndarray, lv: dict, mask: np.ndarray, side: float, delay: int, max_hold: int, reps: int, rng) -> list[float] | None:
    """The Swing desk's luck band for a set of paths: each path's daily returns shuffled (same stock, same total return, no range
    structure), the same levels and rule, the average edge over holding on `reps` such worlds: 2.5 / 50 / 97.5 percentiles."""
    if not mask.any():
        return None
    Q = P[mask]
    r = Q[:, 1:] / Q[:, :-1] - 1
    r = np.where(np.isfinite(r), r, 0.0)
    lvm = {k: np.asarray(v)[mask] for k, v in lv.items()}
    out = []
    for _ in range(reps):
        S = np.concatenate([Q[:, :1], Q[:, :1] * np.cumprod(1 + rng.permuted(r, axis=1), axis=1)], axis=1)
        sim = simulate_batch(S, lvm["buy"], lvm["sell"], lvm["stop"], lvm["up"], side, delay, max_hold)
        out.append(np.nanmean(sim["edge"]))
    return [float(x) for x in np.percentile(out, [2.5, 50, 97.5])]


def _conclusion(r: dict, chosen: dict | None, min_n: int) -> dict:
    cc = r["cell_counts"]
    if chosen is None:
        return {"verdict": "too_few", "text": f"No cell has {min_n}+ stock-dates in both the fit and the check period: nothing to judge yet."}
    f, c = chosen["fit"], chosen["check"]
    pc = lambda v: "n/a" if v is None else f"{v:+.1%}"
    band = lambda b: "no band" if not b else f"band {b[0]:+.1%} to {b[2]:+.1%}"
    both = f["verdict"] == "above" and c["verdict"] == "above"
    text = (f"Chosen on the first 60% ({chosen['horizon']} sessions ahead, score {chosen['cutoff']}+): edge over holding {pc(f['edge'])} on {f['n']} stock-dates "
            f"({band(f['band'])}, {f['verdict']}); check period {pc(c['edge'])} on {c['n']} ({band(c['band'])}, {c['verdict']}), after costs. "
            + ("Above the luck band in both periods: a high range score did predict range behaviour that pays. " if both else
               f"Not above the band in both periods; {cc['tested']} cells were tested and about {cc['expected_above_one_period']:g} would be above in one period by luck alone."))  # fmt: skip
    return {"verdict": "above" if both else ("inside" if c["verdict"] == "above" else c["verdict"]), "text": text}


def _merge(cfg: dict, over: dict) -> dict:
    """The config with a variant's changes: plain keys go to [score], `trips.<key>` to [trips]."""
    c = json.loads(json.dumps(cfg))
    for k, v in over.items():
        sec, _, key = k.partition(".") if k.startswith("trips.") else ("score", "", k)
        c[sec][key] = v
    return c


def _same(cfg: dict, over: dict) -> bool:
    for k, v in over.items():
        sec, key = ("trips", k[6:]) if k.startswith("trips.") else ("score", k)
        if cfg.get(sec, {}).get(key) != v:
            return False
    return True


def _variant_row(name: str, label: str, overrides: dict, r: dict) -> dict:
    row = {"name": name, "label": label, "overrides": overrides, "ok": bool(r.get("ok")), "reason": r.get("reason"), "selected": r.get("selected"),
           "pool": r.get("pool"), "chosen": r.get("chosen")}  # fmt: skip
    if r.get("ok"):
        cc = r["cell_counts"]
        ch = next((c for c in r["cells"] if c["key"] == r["chosen"]), None)
        row |= {"tested": cc["tested"], "above_check": cc["above_check"], "above_both": cc["above_both"], "verdict": r["conclusion"]["verdict"]}
        if ch:
            row |= {"horizon": ch["horizon"], "cutoff": ch["cutoff"], "fit": {k: ch["fit"][k] for k in ("n", "edge", "band", "verdict")},
                    "check": {k: ch["check"][k] for k in ("n", "edge", "band", "verdict", "held")}}  # fmt: skip
    return row


def study_with_variants(p: RangePanel, market: str, cfg: dict, quality: Quality | None, results: pd.DataFrame | None, seed: int = 0) -> dict:
    """The study with the configured settings (with all its breakdowns), and a compact study for each variant in [study] variants: the
    same history, the same luck bands and fit/check split, one setting changed at a time (a variant equal to the settings is skipped)."""
    main = study(p, market, cfg, quality, results, seed)
    names = list(cfg["study"].get("variants", []))
    rows = [_variant_row("current", "The settings in config/range_finder.toml", {}, main)]
    for name in names:
        v = cfg["study"].get("variant", {}).get(name)
        if not v:
            continue
        over = v.get("score", {}) | {f"trips.{k}": val for k, val in v.get("trips", {}).items()}
        if _same(cfg, over):
            continue
        rows.append(_variant_row(name, v.get("label", name), over, study(p, market, _merge(cfg, over), quality, results, seed, detail=False)))
    return main | {"variants": rows} if main.get("ok") else main | {"variants": rows[:1]}


def run_study(conn, market: str, years: int | None = None, cfg: dict | None = None, variants: bool = True) -> dict:
    cfg = cfg or load_config()
    end = paper.last_session(conn, market)
    if end is None:
        return {"ok": False, "market": market, "reason": f"no {market} prices yet"}
    years = years or int(cfg["years"])
    p = load_panel(conn, market, end, years=years, cfg=cfg)
    if p is None:
        return {"ok": False, "market": market, "reason": f"no {market}_LIQ universe snapshots in this period"}
    inputs, _ = movers.inputs(conn, market, end - dt.timedelta(days=int(365.25 * years) + 400), end)
    res = movers.results_dates(inputs)
    p.set_results(res)
    quality = Quality(_quarters(conn, market), _cashflow(conn, market), cfg)
    r = study_with_variants(p, market, cfg, quality, res) if variants else study(p, market, cfg, quality, res)
    return r | {"years": years, "as_of": end.isoformat(), "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "evaluator_note": "The Evaluator's verdict is not recomputed for every past stock-day; history applies liquidity and the profit-or-cash test."}  # fmt: skip


# ----------------------------------------------------------------------------- storing, the watchlist, Telegram
def save(conn, kind: str, r: dict) -> int:
    row = conn.execute("INSERT INTO range_runs (kind, market, as_of, result) VALUES (%s,%s,%s,%s::jsonb) RETURNING id",
                       (kind, r["market"], r.get("as_of") or r["window"][1], json.dumps(r, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return row[0]


def latest(conn, kind: str, market: str) -> dict | None:
    row = conn.execute("SELECT result, id, created_at FROM range_runs WHERE kind = %s AND market = %s ORDER BY created_at DESC, id DESC LIMIT 1",
                       (kind, market)).fetchone()  # fmt: skip
    return None if row is None else row[0] | {"run_id": row[1], "stored_at": row[2].isoformat(timespec="seconds")}


def add_to_watchlist(conn, market: str, symbol: str, cfg: dict | None = None, stop_pct: float | None = None) -> dict:
    """One click from the live list: sell = the ceiling zone, re-buy = the floor zone, range-break stop = a close `stop_pct` below the floor.
    The stock starts as 'out' (not held): the desk tells you when it is in the floor zone."""
    cfg = cfg or load_config()
    run = latest(conn, "live", market)
    row = next((r for r in (run or {}).get("rows", []) if r["symbol"] == symbol.upper()), None)
    if row is None:
        raise LookupError(f"{symbol.upper()} is not on the latest {market} range list")
    lv = levels(row["floor"], row["ceiling"], cfg)
    stop = row["floor"] * (1 - (stop_pct if stop_pct is not None else cfg["levels"]["stop_pct"]))
    return swing.add_watch(conn, market, row["symbol"], mode="range", state="out", ref_price=row["price"], range_floor=row["floor"],
                           range_ceiling=row["ceiling"], sell_level=lv["sell"], rebuy_level=lv["buy"], stop_level=stop,
                           break_up_level=lv["up"], range_window=row["window"], note=f"range {row['floor']:g}-{row['ceiling']:g}")  # fmt: skip


def near_floor_message(market: str, run: dict, cfg: dict | None = None, watching: set | None = None) -> str | None:
    cfg = cfg or load_config()
    rows = [r for r in run.get("rows", []) if r["zone"] == "near_floor"][: int(cfg["telegram"]["near_floor_n"])]
    if not rows:
        return None
    px = lambda v: f"{v:,.2f}"
    lines = [f"Range finder {market}, near the floor ({run['as_of']}):"]
    for r in rows:
        nr = f", results {r['next_results']['date'][5:]}" if r.get("next_results") else ""
        mk = f", Evaluator {r['evaluator']['mark']:.0f}" if (r.get("evaluator") or {}).get("mark") is not None else ""
        eye = " (watching)" if (watching and r["symbol"] in watching) or r.get("watching") else ""
        lines.append(f"{r['symbol']} {px(r['price'])}{eye}: {r['position']:.0f}% of {px(r['floor'])}-{px(r['ceiling'])}, buy zone up to {px(r['buy'])}, score {r['score']:.0f}{mk}{nr}")
    return "\n".join(lines)


def nightly(conn, market: str, notify_fn=None, cfg: dict | None = None) -> dict:
    """After the nightly run: today's list is stored and the near-floor stocks go to Telegram."""
    cfg = cfg or load_config()
    r = live(conn, market, cfg=cfg)
    if not r.get("ok"):
        return {"market": market, "ok": False, "reason": r.get("reason")}
    save(conn, "live", r)
    msg = near_floor_message(market, r, cfg)
    if msg and notify_fn:
        notify_fn(msg)
    return {"market": market, "ok": True, "listed": len(r["rows"]), "near_floor": sum(x["zone"] == "near_floor" for x in r["rows"]), "message": bool(msg)}


# ----------------------------------------------------------------------------- text
def text_report(r: dict, kind: str = "live") -> str:
    if not r.get("ok"):
        return f"Range finder {kind} · {r.get('market', '')}: {r.get('reason')}"
    pc = lambda v: "—" if v is None else f"{v:+.1%}"
    sh = lambda v: "—" if v is None else f"{v:.0%}"
    if kind == "live":
        L = [f"Range finder · {r['market']} · {r['as_of']} · {len(r['rows'])} stocks (of {r['members']} liquid; {r['passed']} pass the gates) · {r.get('method', 'minmax')} range",
             "Gates per window (cumulative): " + "; ".join(f"{w}d " + " > ".join(f"{k} {v}" for k, v in f.items()) for w, f in r["funnel"].items()),
             f"  {'symbol':10} {'score':>5} {'old':>4} {'win':>4} {'price':>10} {'floor':>9} {'ceiling':>9} {'pos':>5} {'zone':13} {'trips':>6} {'gain':>6} {'days':>5} {'open':>4} {'results':>8} {'eval':>5}"]  # fmt: skip
        for x in r["rows"]:
            nr = x["next_results"]["date"][5:] if x.get("next_results") else "-"
            ev = (
                f"{x['evaluator']['mark']:.0f}"
                if (x.get("evaluator") or {}).get("mark") is not None
                else "-"
            )
            tdd = x.get("trips") or {}
            gain = f"{tdd['avg_gain']:+.0%}" if tdd.get("avg_gain") is not None else "-"
            dpt = f"{tdd['days_per_trip']:.0f}" if tdd.get("days_per_trip") is not None else "-"
            L.append(f"  {x['symbol']:10} {x['score']:5.0f} {x.get('old_score', x['score']):4.0f} {x['window']:4} {x['price']:10,.2f} {x['floor']:9,.2f} {x['ceiling']:9,.2f} {x['position']:4.0f}% "
                     f"{ZONES[x['zone']]:13} {tdd.get('completed', '-'):>6} {gain:>6} {dpt:>5} {('yes' if tdd.get('open') else '-'):>4} {nr:>8} {ev:>5}")  # fmt: skip
        if r.get("excluded_red"):
            L += ["", f"Excluded: Evaluator red ({len(r['excluded_red'])}) - pass the range gates, left off the list:"]
            for x in r["excluded_red"]:
                reds = "; ".join(f"{c['id']} {c['name']}" for c in (x.get("evaluator") or {}).get("red") or []) or "red check not named"
                L.append(f"  {x['symbol']:10} {x['score']:5.0f} {x['price']:10,.2f}  {reds}")
        return "\n".join(L)
    cc = r["cell_counts"]
    L = [
        (
            f"Range finder study · {r['market']} · {r['window'][0]} to {r['window'][1]} · {r['sample_dates']} sample dates "
            f"(fit before {r['split']}: {r['fit_dates']}, check: {r['check_dates']}) · {r['selected']} stock-dates pass the gates, "
            f"{r['pool']} in the control pool · costs {r['cost']:.2%}, trades at the next close"
        ),
        (
            f"Cells: {cc['tested']} tested ({cc['with_both_periods']} with 30+ in both periods); {cc['above_check']} above the band in the "
            f"check period, {cc['above_both']} in both; about {cc['expected_above_one_period']:g} above in one period are expected by chance."
        ),
        "",
        r["conclusion"]["text"],
        "",
        f"  {'cell':18} {'fit edge':>9} {'n':>5} {'check edge':>10} {'n':>5} {'band':>18} {'verdict':>8} {'held':>6}",
    ]
    for c in r["cells"]:
        b = c["check"]["band"]
        held = "—" if c["check"]["held"] is None else f"{c['check']['held']:.0%}"
        label = f"h{c['horizon']}d score>={c['cutoff']}"
        rng_ = f"{b[0]:+.1%}..{b[2]:+.1%}" if b else "—"
        L.append(f"  {label:18} {pc(c['fit']['edge']):>9} {c['fit']['n']:>5} {pc(c['check']['edge']):>10} {c['check']['n']:>5} {rng_:>18} "
                 f"{c['check']['verdict']:>8} {held:>6}" + (" *" if c["key"] in r["leads"] else ""))
    br = r.get("breaks")
    if br:
        L.append("")
        L.append(
            f"Reference cell {r['reference']}: ranges that broke within the horizon: down {sh(br['down'])}, up {sh(br['up'])}, "
            f"held {sh(br['none'])} (control stocks: down {sh(br['pool_down'])}, up {sh(br['pool_up'])}). Stopped trades averaged "
            f"{pc(br['stop_trade_avg'])} ({br['stop_trades']} stops); episodes that broke down ended {pc(br['broke_down_strategy'])} "
            f"against {pc(br['broke_down_hold'])} for holding."
        )
    rs_ = r.get("results")
    if rs_:
        L.append(f"Results inside the horizon: {rs_['with_results']} of {br['n'] if br else '?'} ({sh(rs_['share'])}); average move over the results days {pc(rs_['avg_gap'])} against a daily volatility of {sh(rs_['avg_daily_move'])}; "
                 f"edge with results {pc(rs_['edge_with'])}, without {pc(rs_['edge_without'])}; {rs_['breaks_at_results']} of {rs_['breaks_down']} breaks down came within 2 sessions of results.")  # fmt: skip
    sf = r.get("shuffle")
    if sf:
        L.append(f"Luck band (the same stocks' daily moves shuffled, as the Swing desk does), check period of the reference cell: edge {pc(sf['edge'])} on {sf['n']} stock-dates, "
                 f"band {pc(sf['band'][0])} to {pc(sf['band'][2])}: {sf['verdict']}.")
    ct = r.get("controls")
    if ct:
        L.append(f"Controls (horizon of the reference cell): selected {pc(ct['selected']['strategy'])} vs holding {pc(ct['selected']['hold'])}; random same-volatility stocks "
                 f"{pc(ct['vol_matched']['strategy'])} vs holding {pc(ct['vol_matched']['hold'])}.")  # fmt: skip
    stg = r.get("settings")
    if stg:
        L.append(
            f"Settings: {stg['range_method']} range, width {stg['width_min']:.0%}-{stg['width_max']:.0%}, variance ratio < {stg['vr_max']}, "
            f"gap filter {'on (' + str(stg['gap_sigma']) + ' sigma, results days)' if stg['gap_filter'] else 'off'}, touches from {'day lows / highs' if stg['intraday_touches'] else 'closes'}, "
            f"trend by {stg.get('trend_method', 'endpoint')} (under {stg.get('trend_max', 0.10):.0%})."
        )
        tp = stg.get("trips") or {}
        if tp.get("enabled"):
            L.append(f"Round trips: buy when the low is within {tp['tol']:.0%} above the floor, sell on a later day when the high is within {tp['tol']:.0%} below the ceiling; "
                     f"gate {tp['min_trips']}+ completed trips with a gain of {tp['min_gain']:.0%}+ after costs; the study trades "
                     f"{'this rule' if r.get('rule') == 'round_trips' else 'the close rule'} forward from the signal, with the range fixed then.")  # fmt: skip
    vs = r.get("variants") or []
    if len(vs) > 1:
        L += ["", "Variants (same history, luck bands and fit/check split; one setting changed at a time):",
              f"  {'variant':14} {'stock-dates':>11} {'chosen cell':>13} {'fit edge':>9} {'n':>5} {'check edge':>10} {'n':>5} {'band':>16} {'verdict':>8} {'above both':>10}"]  # fmt: skip
        for v in vs:
            if not v["ok"] or "check" not in v:
                L.append(f"  {v['name']:14} {'—':>11}  {v.get('reason') or 'no cell had enough stock-dates in both periods'}")
                continue
            b = v["check"]["band"]
            L.append(f"  {v['name']:14} {v['selected']:>11} {'h' + str(v['horizon']) + ' s' + str(v['cutoff']):>13} {pc(v['fit']['edge']):>9} {v['fit']['n']:>5} {pc(v['check']['edge']):>10} "
                     f"{v['check']['n']:>5} {(f'{b[0]:+.1%}..{b[2]:+.1%}' if b else '—'):>16} {v['check']['verdict']:>8} {v['above_both']:>7}/{v['tested']}")  # fmt: skip
        L.append("  " + "; ".join(f"{v['name']}: {v['label']}" for v in vs[1:]))
    return "\n".join(L)
