"""Entry timing study: do picks dip right after we buy, and would a different entry have done better?

Owner's observation (31 Oct 2026): "my system identifies stocks after they moved in a week; when I buy, they fall in the
next 2-4 sessions, mostly more than 5%; the system sells them, and after that some rise, some don't". Spec:
claude/jineeei-entry-timing-spec.md. This module measures it on years of history and compares seven ways of entering the
same signals (exits stay the paper rule: +target / -stop / horizon, on daily closes):

  E0    next open (today's rule)
  E1_d  limit buy at the signal close x (1 - d), valid 5 sessions; filled at the limit, or at the open if it gaps below;
        skipped if never filled (d = 2 / 3 / 5%)
  E2    the first close below the previous close within 5 sessions (buy at that close), else skipped
  E3    the close of T+3 (a fixed delay)
  E4_X  E0, but skipped when the 5-day return is above X (8 / 12 / 15%); E4_rsi: skipped when the 2-day RSI is above 90
  E5    E0, but the stop is ignored for the first 3 sessions
  E6    E0 only when the market closed above its 20-day average on the signal day, otherwise no buy
  E7_f_w  "the half pullback after a strong results jump" (owner, 10 Nov 2026; research/pullback.py has the full bar-by-bar study):
        only for a stock whose results reaction (close(T-1) -> close(T0)) was at least +5% on at least twice the usual volume, on T0
        itself (the signal day): limit buy at close(T0) - f x (close(T0) - close(T-1)), f = 0.38 / 0.5 / 0.62, valid w = 5 / 10 / 15
        sessions, filled at the limit or at the open if it gaps below; skipped if never filled; a close below close(T-1) ("the story
        failed") ends the trade at that close. The signal set "results_jump" is every such stock on the start days.

Every signal set (all Movers rules, the stored Recommended ranking, and "ALL" = the union of the lead rules) is judged
on a fit period (first 60% of the start days) and a check period (the rest, after a gap of one holding period); a
variant is chosen on the fit only; no verdict under 30 trades; the luck band is random liquid stocks that traded under
the same variant on the same days. The best cell of a grid is optimistic: a proposal needs the check period to agree.
The study only proposes (`proposal`, `config_text`): config/entry.toml is applied only when the owner sets
`approved = true`. Point in time: signals use closes up to the signal day; the limit is set from that close.
"""

from __future__ import annotations

import datetime as dt
from collections import OrderedDict

import numpy as np
import pandas as pd

from . import movers, pullback
from .movers import MIN_ELIGIBLE, MIN_TRADES, REPS, Params

PATH_DAYS = 10  # path table: T+1 .. T+10
MAE_DAYS = 5  # adverse excursion window
FILL_DAYS = 5  # a limit order / a dip entry is open for this many sessions
PB_DAYS = max(pullback.WINDOWS)  # the longest half-pullback limit stays open this many sessions
JUMP_GAIN = 0.05  # a "strong results jump": reaction of at least +5% ...
JUMP_VOL = 2.0  # ... on at least twice the usual volume (results_study's "gain" class)
GRACE_DAYS = 3  # E5: stop ignored for the first sessions
DELAY_DAYS = 3  # E3: buy at the close of T+3
REC_DAY = 20  # recovery is read at T+20
MAE_LEVELS = (0.03, 0.05, 0.08)
LIMITS = (0.02, 0.03, 0.05)
RET5_CUTS = (0.08, 0.12, 0.15)
RSI_CUT = 90.0
LATE_RSI_MIN_RET5 = 0.08  # the guard of the RSI rule; also config/recommended.toml [stage]
FIT_SHARE = 0.6
LEAD_EXCLUDE = {"fingerprint"} | set(movers.SHORT_RULES)  # not part of the "ALL" union (own horizons / learned)

VARIANTS: OrderedDict[str, dict] = OrderedDict()
VARIANTS["E0"] = {"label": "Next open (today's rule)", "kind": "open"}
for _d in LIMITS:
    VARIANTS[f"E1_{round(_d * 100)}"] = {"label": f"Limit {_d:.0%} below the signal close, 5 sessions",
                                          "kind": "limit", "param": _d}  # fmt: skip
VARIANTS["E2"] = {"label": "First down close within 5 sessions", "kind": "dip"}
VARIANTS["E3"] = {"label": "Close of T+3", "kind": "delay"}
for _x in RET5_CUTS:
    VARIANTS[f"E4_{round(_x * 100)}"] = {"label": f"Next open, skip if 5-day return over {_x:.0%}",
                                          "kind": "filter", "param": _x}  # fmt: skip
VARIANTS["E4_rsi"] = {"label": f"Next open, skip if 2-day RSI over {RSI_CUT:.0f}", "kind": "filter_rsi"}
VARIANTS["E5"] = {"label": "Next open, stop ignored for 3 sessions", "kind": "grace"}
VARIANTS["E6"] = {"label": "Next open, only if the market is above its 20-day average", "kind": "market"}
for _f in pullback.LEVELS:
    for _w in pullback.WINDOWS:
        VARIANTS[f"E7_{round(_f * 100)}_{_w}"] = {
            "label": f"Half pullback after a strong results jump: limit {_f:.0%} of the jump back, {_w} sessions",
            "kind": "pullback", "param": [_f, _w]}  # fmt: skip


# ----------------------------------------------------------------------------- one start day


def look_rows(p: Params) -> int:
    """Rows after the signal row that the slowest variant needs (a dip entry on T+5 exits from T+6 for `horizon` rows)."""
    return max(FILL_DAYS, PB_DAYS) + 1 + p.horizon - 1


def exit_walk(cl: np.ndarray, x0: np.ndarray, pe: np.ndarray, ok: np.ndarray, p: Params,
              grace: int = 0, story: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Gross trade return per stock. `cl`: (rows x stocks) closes, row 0 = the signal close; `x0`: the first row whose
    close may trigger an exit; `pe`: entry price. Take profit at +target, stop at -stop (not for the first `grace` rows),
    otherwise the close of the last of `horizon` rows. `story`: a close below this price (per stock) also ends the trade, at that close.
    NaN where `ok` is false."""
    n = cl.shape[1]
    rows = np.minimum(x0[None, :] + np.arange(p.horizon)[:, None], cl.shape[0] - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.clip(cl[rows, np.arange(n)[None, :]] / pe[None, :] - 1, -0.95, 3.0)
    up = r >= p.target
    dn = (r <= -p.stop) if p.stop > 0 else np.zeros_like(up)
    if grace:
        dn[:grace] = False
    if story is not None:
        with np.errstate(invalid="ignore"):
            dn = dn | (cl[rows, np.arange(n)[None, :]] < story[None, :])
    hit = up | dn
    first = np.where(hit.any(axis=0), hit.argmax(axis=0), p.horizon - 1)
    ret = r[first, np.arange(n)]
    return np.where(ok, ret, np.nan), np.where(ok, first + 1, 0)


def variants_for_day(cl: np.ndarray, op: np.ndarray, lo: np.ndarray, ret5: np.ndarray, rsi2: np.ndarray,
                     market_ok: bool, p: Params, cost: float, jump: np.ndarray | None = None,
                     prev: np.ndarray | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """After-cost trade return of every stock under every entry variant (NaN = no trade), for one start day.
    `cl`, `op`, `lo`: (rows x stocks), row 0 = the signal day. The limit is set from `cl[0]` only.
    `jump`: True where the signal day is T0 of a strong results jump; `prev`: close(T-1) of every stock (the E7 variants need both)."""
    n = cl.shape[1]
    c0 = cl[0]
    idx = np.arange(n)
    good = np.isfinite(c0) & (c0 > 0)
    out: dict[str, np.ndarray] = {}

    def done(gross: np.ndarray) -> np.ndarray:
        return gross - cost

    pe0 = op[1]
    ok0 = good & np.isfinite(pe0) & (pe0 > 0)
    one = np.ones(n, dtype=int)
    out["E0"] = done(exit_walk(cl, one, pe0, ok0, p)[0])
    for code, v in VARIANTS.items():
        k = v["kind"]
        if k == "open":
            continue
        if k == "limit":
            lim = c0 * (1 - v["param"])
            hit = lo[1 : FILL_DAYS + 1] <= lim[None, :]
            any_ = hit.any(axis=0)
            row = np.where(any_, hit.argmax(axis=0) + 1, 1)
            pe = np.minimum(op[row, idx], lim)  # gap below the limit: filled at the open
            out[code] = done(exit_walk(cl, row, pe, good & any_ & np.isfinite(pe), p)[0])
        elif k == "dip":
            down = cl[1 : FILL_DAYS + 1] < cl[0:FILL_DAYS]
            any_ = down.any(axis=0)
            row = np.where(any_, down.argmax(axis=0) + 1, 1)
            pe = cl[row, idx]
            out[code] = done(exit_walk(cl, row + 1, pe, good & any_ & np.isfinite(pe), p)[0])
        elif k == "delay":
            pe = cl[DELAY_DAYS]
            out[code] = done(exit_walk(cl, np.full(n, DELAY_DAYS + 1), pe, good & np.isfinite(pe), p)[0])
        elif k == "filter":
            keep = ok0 & np.isfinite(ret5) & (ret5 <= v["param"])
            out[code] = np.where(keep, out["E0"], np.nan)
        elif k == "filter_rsi":
            keep = ok0 & np.isfinite(rsi2) & (rsi2 <= RSI_CUT)
            out[code] = np.where(keep, out["E0"], np.nan)
        elif k == "grace":
            out[code] = done(exit_walk(cl, one, pe0, ok0, p, grace=GRACE_DAYS)[0])
        elif k == "market":
            out[code] = out["E0"] if market_ok else np.full(n, np.nan)
        elif k == "pullback":
            f, w = v["param"]
            if jump is None or prev is None:
                out[code] = np.full(n, np.nan)
                continue
            with np.errstate(invalid="ignore"):
                lim = c0 - f * (c0 - prev)
                hit = lo[1 : w + 1] <= lim[None, :]
            any_ = hit.any(axis=0) & jump & np.isfinite(prev) & (prev > 0) & (c0 > prev)
            row = np.where(any_, hit.argmax(axis=0) + 1, 1)
            pe = np.minimum(op[row, idx], lim)  # gap below the limit: filled at the open
            out[code] = done(exit_walk(cl, row, pe, good & any_ & np.isfinite(pe), p,
                                       story=np.where(np.isfinite(prev), prev, -np.inf))[0])  # fmt: skip
    return {c: out[c] for c in VARIANTS}


def day_profile(cl: np.ndarray, op: np.ndarray, p: Params) -> dict[str, np.ndarray]:
    """The path after the signal and the dip after the E0 entry, per stock, for one start day.
    path[k-1] = close(T+k) / signal close - 1 (k = 1..10); mae5 = lowest close of T+1..T+5 vs the E0 entry;
    stop5 = the stop would have been hit within 5 sessions; rec20 = close of T+20 vs the E0 entry."""
    with np.errstate(divide="ignore", invalid="ignore"):
        path = cl[1 : PATH_DAYS + 1] / cl[0][None, :] - 1
        m = cl[1 : MAE_DAYS + 1] / op[1][None, :] - 1
        rec = cl[REC_DAY] / op[1] - 1
    mae = np.nanmin(m, axis=0)
    stop = (m <= -p.stop).any(axis=0) if p.stop > 0 else np.zeros(cl.shape[1], dtype=bool)
    return {"path": path, "mae5": mae, "stop5": stop, "rec20": rec}


# ----------------------------------------------------------------------------- the panel of all signals


def strong_jumps(w: dict, symbols: pd.Series, events) -> tuple[np.ndarray, np.ndarray] | None:
    """(flags, close(T-1)), both sessions x stocks: the flag is True on T0 of a strong results jump - the reaction close(T-1) ->
    close(T0) of at least +5% on at least twice the usual volume (T-1 = the last session before the filing date, T0 = the first after
    it; the same definitions as results_study.event_table) - and the second matrix holds close(T-1) there (NaN elsewhere).
    None without results dates."""
    res = movers.results_dates(events)
    if res.empty:
        return None
    close = w["close"]
    C, V = close.to_numpy(float), w["volume"].to_numpy(float)
    pos = {iid: k for k, iid in enumerate(close.columns)}
    sym_cols: dict[str, list[int]] = {}
    for iid, sym in symbols.items():
        if iid in pos:
            sym_cols.setdefault(sym, []).append(pos[iid])
    pre, t0 = movers.filing_sessions(close.index, res["filing_date"])
    out = np.zeros(C.shape, dtype=bool)
    prev = np.full(C.shape, np.nan)
    for sym, a, t in zip(res["symbol"], pre, t0, strict=True):
        if a < 20 or t >= len(C):
            continue
        for k in sym_cols.get(sym, ()):
            if not (np.isfinite(C[t, k]) and np.isfinite(C[a, k]) and C[a, k] > 0):
                continue
            base = np.nanmean(V[a - 19 : a + 1, k])
            vr = float(np.nanmax(V[a + 1 : t + 1, k]) / base) if base and base > 0 else np.nan
            if C[t, k] / C[a, k] - 1 >= JUMP_GAIN and vr >= JUMP_VOL:
                out[t, k] = True
                prev[t, k] = C[a, k]
    return out, prev


def _fifth(x: np.ndarray) -> np.ndarray:
    r = movers._rank(x)
    return np.where(np.isfinite(r), np.minimum((np.nan_to_num(r) * 5).astype(int), 4), -1)


def market_states(close: pd.DataFrame, member: pd.DataFrame, bench: pd.Series | None,
                  vix: pd.Series | None) -> pd.DataFrame:  # fmt: skip
    """Per session: is the market above its 20- / 50-day average (index close, else an equal-weight stand-in built
    from the liquid stocks), and the VIX third within its last year (0 low, 1 mid, 2 high; -1 unknown)."""
    idx = close.index
    if bench is not None and len(bench) >= 60:
        b = bench.reindex(idx).ffill()
    else:
        r = (close / close.shift() - 1).where(member).mean(axis=1).fillna(0.0)
        b = (1 + r).cumprod()
    out = pd.DataFrame(index=idx)
    out["above20"] = (b > b.rolling(20, min_periods=15).mean()).where(b.rolling(20, min_periods=15).mean().notna())
    out["above50"] = (b > b.rolling(50, min_periods=40).mean()).where(b.rolling(50, min_periods=40).mean().notna())
    out["vix3"] = -1
    if vix is not None and len(vix) >= 80:
        from .regime import _pct_of_window

        v = pd.Series(vix.to_numpy(dtype=float), index=pd.to_datetime(vix.index)).reindex(idx).ffill()
        pct = _pct_of_window(v).to_numpy()
        out["vix3"] = np.where(np.isfinite(pct), np.minimum((np.nan_to_num(pct) * 3).astype(int), 2), -1)
    return out


class Panel:
    """Every eligible stock on every start day with its outcome under each variant, plus which signal sets picked it."""

    def __init__(self):
        self.cols: dict[str, list] = {}
        self.cohort_len: list[int] = []
        self.dates: list[pd.Timestamp] = []
        self.sets: dict[str, list] = {}
        self.n = 0

    def add(self, date, cols: dict[str, np.ndarray], sets: dict[str, np.ndarray]) -> None:
        k = len(next(iter(cols.values())))
        for name, v in cols.items():
            self.cols.setdefault(name, []).append(np.asarray(v))
        for name, m in sets.items():  # the same set names every day
            self.sets.setdefault(name, []).append(m)
        self.cohort_len.append(k)
        self.dates.append(date)
        self.n += k

    def finish(self) -> dict:
        arrays = {k: np.concatenate(v) for k, v in self.cols.items()}
        for k, v in arrays.items():  # half the memory: percent returns do not need 15 digits
            if v.dtype == np.float64:
                arrays[k] = v.astype(np.float32)
        sets = {k: np.concatenate(v) for k, v in self.sets.items()}
        return {"a": arrays, "sets": sets, "len": np.array(self.cohort_len), "dates": self.dates}


def build_panel(px: pd.DataFrame, market: str, p: Params, events=None, sectors=None, *,
                extra: dict[str, dict] | None = None, bench: pd.Series | None = None,
                vix: pd.Series | None = None, start_t: int = 260) -> tuple[dict, dict]:  # fmt: skip
    """(panel, context). `extra`: {name: {session date: [instrument ids]}} - ranked lists stored elsewhere (point in time)."""
    w = movers.wide_frames(px)
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    f = movers.features(w, events, symbols, sectors)
    close = w["close"]
    cf = close.ffill()
    fac = w["factor"].fillna(1.0)
    of = (w["open"] * fac).where(lambda x: x > 0).fillna(cf)
    if "low" in px.columns and px["low"].notna().any():
        lraw = px.pivot_table(index="trade_date", columns="instrument_id", values="low", aggfunc="last").sort_index()
        lf = (lraw.reindex(index=close.index, columns=close.columns) * fac).where(lambda x: x > 0)
        lf = lf.fillna(np.minimum(of, cf))
    else:
        lf = np.minimum(of, cf)
    cf_a, of_a, lf_a = cf.to_numpy(float), of.to_numpy(float), lf.to_numpy(float)
    member = w["member"].to_numpy()
    cl_all = close.to_numpy(float)
    cols = close.columns
    ms = market_states(close, w["member"], bench, vix)
    a20, a50, v3 = ms["above20"].to_numpy(), ms["above50"].to_numpy(), ms["vix3"].to_numpy()
    cost = p.resolved_cost(market)
    look = look_rows(p)
    T = len(close)
    rule_names = [r for r in movers.RULES if r != "fingerprint"]
    extra = extra or {}
    panel = Panel()
    ret5_m, rsi_m = f["ret5"].to_numpy(float), f["rsi2"].to_numpy(float)
    jumps = strong_jumps(w, symbols, events)
    jump_m, prev_m = jumps if jumps is not None else (None, None)
    for t in range(start_t, T - look - 1, p.step):
        ids = np.flatnonzero(member[t] & np.isfinite(cl_all[t]) & (cl_all[t] > 0))
        if len(ids) < MIN_ELIGIBLE:
            continue
        cl, op, lo = cf_a[t : t + look + 1, ids], of_a[t : t + look + 1, ids], lf_a[t : t + look + 1, ids]
        ret5, rsi2 = ret5_m[t, ids], rsi_m[t, ids]
        mkt_ok = bool(a20[t]) if np.isfinite(a20[t]) else True
        jump = jump_m[t, ids] if jump_m is not None else np.zeros(len(ids), dtype=bool)
        col = variants_for_day(cl, op, lo, ret5, rsi2, mkt_ok, p, cost, jump=jump, prev=prev_m[t, ids] if prev_m is not None else None)
        prof = day_profile(cl, op, p)
        cohort = {f"v_{c}": v for c, v in col.items()}
        for k in range(PATH_DAYS):
            cohort[f"p{k + 1}"] = prof["path"][k]
        cohort |= {"mae5": prof["mae5"], "stop5": prof["stop5"], "rec20": prof["rec20"], "ret5": ret5, "rsi2": rsi2,
                   "fifth_ret5": _fifth(ret5), "fifth_rsi": _fifth(rsi2),
                   "above20": np.full(len(ids), -1 if not np.isfinite(a20[t]) else int(bool(a20[t]))),
                   "above50": np.full(len(ids), -1 if not np.isfinite(a50[t]) else int(bool(a50[t]))),
                   "vix3": np.full(len(ids), int(v3[t]))}  # fmt: skip
        sets = {}
        for name in rule_names:
            sc = movers.rule_scores(name, f, t, ids, None)
            m = np.zeros(len(ids), dtype=bool)
            m[movers.picks(sc, p.top)] = True
            sets[name] = m
        lead = np.zeros(len(ids), dtype=bool)
        for name in rule_names:
            if not movers.RULES[name].get("avoid") and name not in LEAD_EXCLUDE:
                lead |= sets[name]
        sets["ALL"] = lead
        sets["results_jump"] = jump.copy()
        date = close.index[t]
        pos = {int(cols[j]): k for k, j in enumerate(ids)}
        for name, by_day in extra.items():
            m = np.zeros(len(ids), dtype=bool)
            for iid in by_day.get(date.normalize(), []):
                if int(iid) in pos:
                    m[pos[int(iid)]] = True
            sets[name] = m
        panel.add(date, cohort, sets)
    return panel.finish(), {"market": market, "symbols": symbols, "cost": cost}


# ----------------------------------------------------------------------------- statistics


def _periods(n_days: int, p: Params) -> np.ndarray:
    """Period of each start day: 0 fit, 1 check, -1 dropped (a gap of one holding period between the two)."""
    split = int(n_days * FIT_SHARE)
    gap = int(np.ceil(look_rows(p) / p.step))
    per = np.full(n_days, -1)
    per[:split] = 0
    per[split + gap :] = 1
    if (per == 1).sum() < 5:
        per[:] = -1
        per[: max(1, n_days - 5 - gap)] = 0
        per[-5:] = 1
    return per


def _cell(vals: np.ndarray, picked: np.ndarray, coh: np.ndarray, rows: np.ndarray, pools: list[np.ndarray],
          e0: np.ndarray, rng, n_days: int) -> dict:  # fmt: skip
    """Stats of one signal set under one variant in one period. `rows`: bool mask of the period's rows."""
    sel = picked & rows
    tradedm = sel & np.isfinite(vals)
    tr = vals[tradedm]
    st: dict = {"picks": int(sel.sum()), "trades": len(tr)}
    if st["picks"]:
        st["fill_rate"] = float(len(tr) / st["picks"])
    skipped = sel & ~np.isfinite(vals)
    st["skipped"] = int(skipped.sum())
    me = e0[skipped]
    me = me[np.isfinite(me)]
    st["missed_avg"] = float(me.mean()) if len(me) else None  # E0 result of the picks this variant did not buy
    if not len(tr):
        return st | {"band": {}, "verdict": "too_few"}
    e0s = e0[tradedm]
    e0s = e0s[np.isfinite(e0s)]
    st |= {"avg_trade": float(tr.mean()), "median_trade": float(np.median(tr)), "win_rate": float((tr > 0).mean()),
           "worst5": float(np.percentile(tr, 5)),
           "e0_same_avg": float(e0s.mean()) if len(e0s) else None,
           "avg_lcb": float(tr.mean() - 1.96 * tr.std(ddof=1) / np.sqrt(len(tr))) if len(tr) > 1 else None}  # fmt: skip
    st["gain_vs_e0"] = None if st["e0_same_avg"] is None else st["avg_trade"] - st["e0_same_avg"]
    counts = np.bincount(coh[tradedm], minlength=n_days)
    sums = np.zeros(REPS)
    n = 0
    for d in np.flatnonzero(counts):
        pool = pools[d]
        if not len(pool):
            continue
        k = int(counts[d])
        sums += pool[rng.integers(0, len(pool), size=(REPS, k))].sum(axis=1)
        n += k
    band = {}
    if n:
        avg = sums / n
        band = {"avg_trade": [float(x) for x in np.percentile(avg, [2.5, 50, 97.5])]}
    return st | {"band": band, "verdict": movers._verdict(st, band)}


def _profile(a: dict, mask: np.ndarray, ctrl_mean: dict[str, np.ndarray], full: bool = True) -> dict:
    """Path, dip and recovery tables of the rows in `mask` (see the spec: sections 2.1-2.3)."""
    n = int(mask.sum())
    out: dict = {"n": n}
    if not n:
        return out
    path = np.stack([a[f"p{k + 1}"][mask] for k in range(PATH_DAYS)])  # (10 x n)
    cm = np.stack([ctrl_mean[f"p{k + 1}"][mask] for k in range(PATH_DAYS)])
    out["path_avg"] = [float(np.nanmean(r)) for r in path]
    out["path_median"] = [float(np.nanmedian(r)) for r in path]
    out["path_excess"] = [float(np.nanmean(r - c)) for r, c in zip(path, cm, strict=True)]
    mae = a["mae5"][mask]
    fin = mae[np.isfinite(mae)]
    out["mae_avg"] = float(fin.mean()) if len(fin) else None
    out["mae_touch"] = {f"{lv:.0%}": float((fin <= -lv).mean()) if len(fin) else None for lv in MAE_LEVELS}
    stopped = mask & a["stop5"]
    rec = a["rec20"][stopped]
    rec = rec[np.isfinite(rec)]
    out["stopped"] = len(rec)
    out["stopped_share"] = float(len(rec) / n)
    out["recover_share"] = float((rec > 0).mean()) if len(rec) else None  # above the entry at T+20
    out["recover_avg"] = float(rec.mean()) if len(rec) else None
    if full:
        e0 = a["v_E0"][mask]
        e0 = e0[np.isfinite(e0)]
        out["e0_avg"] = float(e0.mean()) if len(e0) else None
    return out


def _control_means(a: dict, coh: np.ndarray, n_days: int) -> dict[str, np.ndarray]:
    """Per row, the average of the same column over every liquid stock on the same start day (the random control)."""
    out = {}
    for k in range(PATH_DAYS):
        x = a[f"p{k + 1}"]
        ok = np.isfinite(x)
        s = np.bincount(coh, weights=np.where(ok, x, 0.0), minlength=n_days)
        c = np.maximum(np.bincount(coh, weights=ok.astype(float), minlength=n_days), 1)
        out[f"p{k + 1}"] = (s / c)[coh]
    return out


SLICES = {
    "fifth_ret5": ("Last week's return (fifth of the day's liquid stocks)", [0, 1, 2, 3, 4]),
    "fifth_rsi": ("2-day RSI (fifth of the day's liquid stocks)", [0, 1, 2, 3, 4]),
    "above20": ("Market vs its 20-day average", [1, 0]),
    "above50": ("Market vs its 50-day average", [1, 0]),
    "vix3": ("Fear (VIX third of its last year)", [0, 1, 2]),
}
SLICE_NAMES = {
    "fifth_ret5": ["lowest fifth", "2nd", "3rd", "4th", "highest fifth"],
    "fifth_rsi": ["lowest fifth", "2nd", "3rd", "4th", "highest fifth"],
    "above20": ["above", "below"],
    "above50": ["above", "below"],
    "vix3": ["calm", "middle", "fearful"],
}


def analyse(panel: dict, market: str, p: Params, seed: int = 0) -> dict:
    a, sets, lens, dates = panel["a"], panel["sets"], panel["len"], panel["dates"]
    n_days = len(lens)
    coh = np.repeat(np.arange(n_days), lens)
    per_day = _periods(n_days, p)
    per = per_day[coh]
    rng = np.random.default_rng(seed)
    ctrl = _control_means(a, coh, n_days)
    e0 = a["v_E0"]
    starts = np.concatenate([[0], np.cumsum(lens)])
    out_sets = []
    ranked_pools: dict[str, list[np.ndarray]] = {}
    for code in VARIANTS:
        v = a[f"v_{code}"]
        ranked_pools[code] = [v[starts[d] : starts[d + 1]][np.isfinite(v[starts[d] : starts[d + 1]])]
                              for d in range(n_days)]  # fmt: skip
    names = list(sets)
    for name in names:
        meta = movers.RULES.get(name, {})
        label = meta.get("label") or {"ALL": "All lead rules together (a stock picked by several counts once)",
                                      "recommended": "Recommended ranking (stored signals)",
                                      "results_jump": "Strong results jump (+5% on 2x volume), on the day it showed"}.get(name, name)
        res = {"set": name, "label": label, "avoid": bool(meta.get("avoid")), "variants": {}, "profile": {}}
        for label_p, code_p in (("fit", 0), ("check", 1)):
            rows = per == code_p
            picked = sets[name]
            res["profile"][label_p] = {
                "picks": _profile(a, picked & rows, ctrl),
                "control": _profile(a, rows, ctrl),
            }
        for code in VARIANTS:
            cells = {}
            for label_p, code_p in (("fit", 0), ("check", 1)):
                cells[label_p] = _cell(a[f"v_{code}"], sets[name], coh, per == code_p, ranked_pools[code], e0, rng, n_days)
            res["variants"][code] = cells
        if all(res["variants"]["E0"][x]["picks"] == 0 for x in ("fit", "check")):
            res["unavailable"] = True
        out_sets.append(res)
    # tables by the size of the move before the signal and by market state (the "ALL" set and every liquid stock)
    by = {}
    for key, (title, values) in SLICES.items():
        rows_out = []
        for val, nm in zip(values, SLICE_NAMES[key], strict=True):
            row = {"value": nm, "fit": {}, "check": {}}
            for label_p, code_p in (("fit", 0), ("check", 1)):
                m = (per == code_p) & (a[key] == val)
                row[label_p] = {"all": _profile(a, m, ctrl), "picks": _profile(a, m & sets["ALL"], ctrl)}
            rows_out.append(row)
        by[key] = {"title": title, "rows": rows_out}
    fit_days, chk_days = np.flatnonzero(per_day == 0), np.flatnonzero(per_day == 1)

    def win(d):
        return [dates[d[0]].date().isoformat(), dates[d[-1]].date().isoformat()] if len(d) else None

    proposal = propose(out_sets)
    return {"ok": True, "market": market, "params": {"target": p.target, "stop": p.stop, "horizon": p.horizon,
            "top": p.top, "step": p.step, "cost": p.resolved_cost(market)},
            "start_days": n_days, "window": [dates[0].date().isoformat(), dates[-1].date().isoformat()],
            "fit_window": win(fit_days), "check_window": win(chk_days),
            "variants": {c: {"label": v["label"], "kind": v["kind"], "param": v.get("param")} for c, v in VARIANTS.items()},
            "sets": out_sets, "by": by, "proposal": proposal, "min_trades": MIN_TRADES,
            "computed": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip


# ----------------------------------------------------------------------------- the proposal


def propose(sets: list[dict], on: str = "ALL") -> dict:
    """Pick a variant on the fit period only, then see whether the check period agrees. Never applied automatically."""
    s = next((x for x in sets if x["set"] == on), None)
    if s is None or s.get("unavailable"):
        return {"variant": "E0", "ok": False, "reason": "no picks to judge"}
    e0 = s["variants"]["E0"]
    cands = []
    for code, cells in s["variants"].items():
        if code == "E0":
            continue
        fit = cells["fit"]
        if fit.get("trades", 0) < MIN_TRADES or fit.get("avg_lcb") is None:
            continue
        if fit["avg_trade"] <= e0["fit"].get("avg_trade", -9):
            continue
        cands.append((fit["avg_lcb"], code))
    if not cands:
        return {"variant": "E0", "ok": False, "set": on,
                "reason": "no variant beats today's rule (E0) on the fit period with 30+ trades"}  # fmt: skip
    code = max(cands)[1]
    chk, e0c = s["variants"][code]["check"], e0["check"]
    enough = chk.get("trades", 0) >= MIN_TRADES
    beats = enough and chk["avg_trade"] > e0c.get("avg_trade", 9)
    above = enough and chk["verdict"] == "above"
    if not enough:
        why = f"chosen on fit, but the check period has {chk.get('trades', 0)} trades (needs {MIN_TRADES}): no verdict"
    elif not beats:
        why = "chosen on fit, but it does not beat E0 on the check period: keep E0"
    elif above:
        why = "beats E0 on the check period and sits above the luck band"
    else:
        why = "beats E0 on the check period but is not above the luck band: weak evidence"
    return {"variant": code if beats else "E0", "candidate": code, "ok": bool(beats), "above_luck": bool(above),
            "set": on, "reason": why, "fit": s["variants"][code]["fit"], "check": chk, "e0_check": e0c}  # fmt: skip


def config_text(results: dict[str, dict], today: dt.date | None = None) -> str:
    """A proposed config/entry.toml (approved = false). Variants map onto the hub's settings where they can:
    E1_d -> the "wait" hint's limit distance, E4_X -> the Late threshold on the 5-day return; the rest is advice only."""
    today = today or dt.date.today()
    L = ["# Proposed by `jineeei entry-timing` on " + today.isoformat() + ". NOT applied: set approved = true to apply the",
         "# [stage] and [hint] values below (stage.load_config reads them per market). Nothing is switched automatically.",
         "approved = false", f'version = "{today.isoformat()}"', ""]  # fmt: skip
    for m, r in results.items():
        pr = r.get("proposal") or {}
        L.append(f"# {m}: {pr.get('reason', 'no result')}")
        if not pr.get("ok"):
            L.append(f'[{m}]\nvariant = "E0"\n')
            continue
        code = pr["variant"]
        v = VARIANTS[code]
        L.append(f'[{m}]\nvariant = "{code}"   # {v["label"]}')
        if v["kind"] == "limit":
            L.append(f"[{m}.hint]\nlimit_below = {v['param']}\nrunning = \"wait\"")
        elif v["kind"] == "filter":
            L.append(f"[{m}.stage]\nlate_ret5 = {v['param']}")
        elif v["kind"] == "filter_rsi":
            # the Late rule (owner-approved 31 Oct 2026): a 2-day RSI over the cut is Late once the 5-day return is at least 8%
            # (a single breakout day always lifts the RSI; that is Early, not Late)
            L.append(f"[{m}.stage]\nlate_rsi2 = {RSI_CUT:.0f}\nlate_rsi_min_ret5 = {LATE_RSI_MIN_RET5}")
        else:
            L.append("# (advice only: no Recommended setting maps onto this variant yet)")
        L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------- the v0 exit engine run (optional, slower)


def v0_run(conn, px: pd.DataFrame, market: str, panel: dict, p: Params, events=None, sample: int = 300,
           seed: int = 0) -> dict:  # fmt: skip
    """The "ALL" picks and random liquid stocks of the same days, entered E0 / E1_3 / E3 and managed by the v0 exit
    engine (exits.py, with costs). Sampled, because the engine replays bar by bar."""
    from . import costs, exit_study, exits

    xcfg, ccfg = exits.load_config(market=market), costs.load_config()
    cost = costs.cost_fn(ccfg, costs.model_for(market, None, ccfg))
    capital = float(exit_study.load_config()["capital"][market])
    bars = exit_study.Bars(px, xcfg, events)
    w = movers.wide_frames(px)
    cols = w["close"].columns
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    dates = panel["dates"]
    lens = panel["len"]
    sets = panel["sets"]
    n_days = len(lens)
    per_day = _periods(n_days, p)
    starts = np.concatenate([[0], np.cumsum(lens)])
    rng = np.random.default_rng(seed)
    # the instrument ids of each panel row: rebuild the eligible lists the same way as build_panel
    member = w["member"].to_numpy()
    close = w["close"].to_numpy(float)
    ids_by_day = []
    for date in dates:
        t = w["close"].index.get_loc(date)
        ids_by_day.append(np.flatnonzero(member[t] & np.isfinite(close[t]) & (close[t] > 0)))
    out: dict = {}
    for label_p, code_p in (("fit", 0), ("check", 1)):
        picks, ctrl = [], []
        for d in np.flatnonzero(per_day == code_p):
            pk = np.flatnonzero(sets["ALL"][starts[d] : starts[d + 1]])
            for k in pk:
                picks.append((d, k))
            ctrl.extend((d, int(k)) for k in rng.choice(len(ids_by_day[d]), size=min(len(pk), len(ids_by_day[d])), replace=False))
        for nm, lst in (("picks", picks), ("control", ctrl)):
            if len(lst) > sample:
                lst = [lst[i] for i in sorted(rng.choice(len(lst), size=sample, replace=False))]
            res = {c: [] for c in ("E0", "E1_3", "E3")}
            for d, k in lst:
                iid = int(cols[ids_by_day[d][k]])
                ind = bars.ind(iid)
                if ind is None:
                    continue
                s = int(ind.index.searchsorted(dates[d]))
                if s >= len(ind) or ind.index[s] != dates[d]:
                    continue
                for code, acc in res.items():
                    r = _v0_one(ind, s, code, xcfg, cost, capital, market, str(symbols.get(iid)), bars.results)
                    if r is not None:
                        acc.append(r)
            out.setdefault(label_p, {})[nm] = {c: _v0_stats(v) for c, v in res.items()}
    return out


def _v0_one(ind: pd.DataFrame, s: int, code: str, xcfg: dict, cost, capital: float, market: str,
            symbol: str, results: dict):  # fmt: skip
    from . import exits

    hold = 100
    c0 = float(ind["close"].to_numpy()[s])
    if s + 2 + hold > len(ind):
        view = ind
    else:
        view = ind.iloc[: s + 2 + hold]
    si, entry = s, None
    if code == "E1_3":
        lim = c0 * (1 - 0.03)
        for k in range(1, FILL_DAYS + 1):
            if s + k >= len(view):
                return None
            if float(view["low"].to_numpy()[s + k]) <= lim:
                si, entry = s + k - 1, min(float(view["open"].to_numpy()[s + k]), lim)
                break
        else:
            return None
    elif code == "E3":
        if s + DELAY_DAYS + 1 >= len(view):
            return None
        si, entry = s + DELAY_DAYS, float(view["close"].to_numpy()[s + DELAY_DAYS])
    res_dates = results.get(symbol, [])
    idx = view.index

    def ctx(ts):
        i = idx.searchsorted(ts)
        return {"results_dates": res_dates, "next_sessions": list(idx[i + 1 : i + 4])}

    r = exits.replay(view, si, xcfg, market=market, capital=capital, ctx_fn=ctx, cost_fn=cost, entry_price=entry)
    if r is None:
        return None
    return float(r["ret"])  # a position still open at the cap is marked at the last close


def _v0_stats(v: list[float]) -> dict:
    if not v:
        return {"trades": 0}
    x = np.array(v)
    return {"trades": len(x), "avg_trade": float(x.mean()), "median_trade": float(np.median(x)),
            "win_rate": float((x > 0).mean())}  # fmt: skip


# ----------------------------------------------------------------------------- loading and reports


def stored_signals(conn, market: str, first: dt.date, last: dt.date, symbol_ids: dict[str, int],
                   top: int = 5) -> dict[str, dict]:  # fmt: skip
    """The stored Recommended ranking(s) from signals_daily as {name: {session: [instrument ids]}} (top `top` per day)."""
    from . import exit_study

    out: dict[str, dict] = {}
    names = exit_study.load_config().get("signals", [])
    merged: dict = {}
    for sig in names:
        for as_of, sym in conn.execute(
            "SELECT as_of, symbol FROM signals_daily WHERE market = %s AND signal = %s AND rank <= %s "
            "AND as_of BETWEEN %s AND %s", (market, sig, top, first, last)):  # fmt: skip
            iid = symbol_ids.get(sym)
            if iid is not None:
                merged.setdefault(pd.Timestamp(as_of).normalize(), []).append(iid)
    if merged:
        out["recommended"] = merged
    return out


def study(px: pd.DataFrame, market: str, p: Params | None = None, events=None, sectors=None, *,
          extra: dict | None = None, bench=None, vix=None, seed: int = 0, start_t: int = 260) -> dict:  # fmt: skip
    p = p or Params(target=0.10, stop=0.05, horizon=20, top=5, step=3)
    panel, ctx = build_panel(px, market, p, events, sectors, extra=extra, bench=bench, vix=vix, start_t=start_t)
    if len(panel["len"]) < 20:
        return {"ok": False, "reason": f"only {len(panel['len'])} start days with {look_rows(p) + 1} sessions ahead and "
                f"≥{MIN_ELIGIBLE} liquid stocks; needs 20+"}  # fmt: skip
    r = analyse(panel, market, p, seed)
    r["_panel"] = panel
    r["_ctx"] = ctx
    return r


def run(conn, market: str, years: int = 5, p: Params | None = None, v0: bool = False, sample: int = 300) -> dict:
    from . import data, features, regime

    end = conn.execute(
        "SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id "
        "WHERE i.market = %s", (market,)).fetchone()[0]  # fmt: skip
    if end is None:
        return {"ok": False, "reason": f"no {market} prices yet"}
    start = end - dt.timedelta(days=365 * years)
    px = data.prices(market, start, end, universe=f"{market}_LIQ", history_days=400, conn=conn)
    if px.empty:
        return {"ok": False, "reason": f"no {market}_LIQ universe snapshots in this period"}
    events, sectors = movers.inputs(conn, market, start - dt.timedelta(days=400), end)
    try:
        bench = features.benchmark(conn, market, start - dt.timedelta(days=400), end)
    except Exception:  # noqa: BLE001 - the index may not be stored yet; a stand-in is built from the stocks
        conn.rollback()
        bench = None
    try:
        vix = regime.vix(conn, market, start - dt.timedelta(days=400), end)
    except Exception:  # noqa: BLE001
        conn.rollback()
        vix = None
    ids = px.drop_duplicates("symbol", keep="last").set_index("symbol")["instrument_id"].astype(int).to_dict()
    extra = stored_signals(conn, market, start, end, ids, (p.top if p else 5))
    r = study(px, market, p, events, sectors, extra=extra, bench=bench, vix=vix)
    if r.get("ok") and v0:
        r["v0"] = v0_run(conn, px, market, r["_panel"], p or Params(top=5, step=3), events, sample)
    r.pop("_panel", None)
    r.pop("_ctx", None)
    return r


def text_report(r: dict, sets: tuple[str, ...] = ("ALL", "recommended")) -> str:
    if not r.get("ok"):
        return f"Entry timing: {r.get('reason')}"
    pct = lambda v: "—" if v is None else f"{v:+.2%}"
    p = r["params"]
    head = (f"Entry timing study · {r['market']} · {r['window'][0]} to {r['window'][1]} ({r['start_days']} start days, "
            f"every {p['step']} sessions)")
    rule = (f"Exit: take profit +{p['target']:.0%}, stop -{p['stop']:.0%}, max {p['horizon']} sessions, costs {p['cost']:.2%} "
            f"round trip. Fit {r['fit_window'][0]}..{r['fit_window'][1]}; check {r['check_window'][0]}..{r['check_window'][1]} "
            "(only the check period counts). Variants are chosen on fit only.")
    L = [head, rule, ""]
    for s in r["sets"]:
        if s["set"] not in sets or s.get("unavailable"):
            continue
        L.append(f"{s['label']}")
        pr = s["profile"]["check"]["picks"]
        ct = s["profile"]["check"]["control"]
        if pr.get("n"):
            L.append(f"  after the signal (check period, {pr['n']} picks): avg return T+1..T+5 "
                     + " ".join(f"{x:+.1%}" for x in pr["path_avg"][:5]) + " | vs the average stock "
                     + " ".join(f"{x:+.1%}" for x in pr["path_excess"][:5]))  # fmt: skip
            t = pr["mae_touch"]
            L.append(f"  touched -3% / -5% / -8% within 5 sessions of the buy: {t['3%']:.0%} / {t['5%']:.0%} / {t['8%']:.0%}"
                     f" (every liquid stock: {ct['mae_touch']['3%']:.0%} / {ct['mae_touch']['5%']:.0%} / {ct['mae_touch']['8%']:.0%})")
            if pr.get("recover_share") is not None:
                L.append(f"  stopped out within 5 sessions: {pr['stopped']} picks; {pr['recover_share']:.0%} of them were above "
                         f"the buy price again at T+20 (average {pct(pr['recover_avg'])})")  # fmt: skip
        L.append(f"  {'Entry':52} {'fit avg':>8} {'chk avg':>8} {'vs E0':>7} {'win':>5} {'worst5%':>8} {'trades':>6} "
                 f"{'filled':>6}  luck band (check)        verdict   missed")
        for code, cells in s["variants"].items():
            fi, ch = cells["fit"], cells["check"]
            band = ch.get("band", {}).get("avg_trade")
            bs = f"{band[0]:+.2%}..{band[2]:+.2%}" if band else "—"
            L.append(f"  {code + ' ' + r['variants'][code]['label'][:48]:52} {pct(fi.get('avg_trade')):>8} {pct(ch.get('avg_trade')):>8} "
                     f"{pct(ch.get('gain_vs_e0')):>7} {(ch.get('win_rate') or 0):>5.0%} {pct(ch.get('worst5')):>8} "
                     f"{ch.get('trades', 0):>6} {(ch.get('fill_rate') or 0):>6.0%}  {bs:24} {ch['verdict']:8}  {pct(ch.get('missed_avg'))}")  # fmt: skip
        L.append("")
    pr = r["proposal"]
    L.append(f"Proposal ({pr.get('set', 'ALL')}): {pr['variant']} — {pr['reason']}")
    L.append("The best cell of a grid is optimistic; a proposal needs the check period to agree. Nothing is switched on "
             "until config/entry.toml says approved = true.")
    if r.get("v0"):
        L.append("")
        L.append("With the v0 exit engine (sampled; after costs): variant, picks vs random stocks, fit | check")
        for code in ("E0", "E1_3", "E3"):
            row = []
            for per in ("fit", "check"):
                a, b = r["v0"][per]["picks"][code], r["v0"][per]["control"][code]
                row.append(f"{pct(a.get('avg_trade'))} ({a['trades']}) vs {pct(b.get('avg_trade'))} ({b['trades']})")
            L.append(f"  {code:5} " + " | ".join(row))
    return "\n".join(L)
