"""My Book history tests for buckets 1-3 (bucket 4 is tracked only). Point in time, fit / check, luck band.

Everything uses the same rule functions as the live screens (`mybook_rules`), evaluated on data known that day only:
  quarters are public by `available_on`; the 52-week range, beta, sector and momentum come from the price panel up to that day; an event on day t is entered
  at the close of t+1 (the screen sees the close of t), held for `horizons` sessions, and charged the round-trip cost of the market.

  Bucket 1  quality on sale: the price screen (>= 20% under the 52-week high or within 10% of the low, the fall explained by market and sector, beta in range),
            profitable (TTM), liquid, latest quarter not weaker and no business thesis break. Compared: one buy, the add ladder (first buy + adds at -8 / -15 / -25%
            from the first buy, volatility-scaled, one unit each, return on the money actually put in), the index, and random liquid stocks bought the same day.
  Bucket 2  leaders in a panic: 12-1 momentum in the top decile and a 1-month fall of -20% or worse, last results strong, no idiosyncratic crash (company news
            proxy). The event is the bounce signal (first session off the lower circuit, or a close above the previous high) within `signal_window` sessions of the
            panic. Compared: entering on the bounce signal, entering on the first panic day, the index, random stocks.
  Bucket 3  FD compounders: every `compounder_rebalance` sessions the screen (growth consistency, volatility, profitable, liquid) picks the top `compounder_top`,
            held `compounder_hold` sessions, against the index and random liquid stocks. The cohorts are the quarters: how many it won.

What history cannot see (said in the result): Evaluator risk reds and news flags (C1-C5) were not stored day by day, so "no company news" is proxied by prices and
results; ROE, debt and dividends are not point in time; the stored liquid universe can carry survivorship, so a good result is optimistic, a bad one is not.
The first `fit_share` of the events by date choose, the rest check; no verdict below `min_events`; the luck band is the 2.5 - 97.5% range of the mean return of
random stocks bought the same days (`random_draws` times)."""

from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from jineeei.research import mybook as M
from jineeei.research import mybook_rules as R

HORIZON_NOTE = "Entered at the close after the signal; costs are the market's round trip."
LIMITS = [
    "Evaluator risk reds and the C1-C5 news checks were not stored day by day: 'no company news' is proxied by prices (no crash against the market in the last month) and results.",
    "ROE, debt and dividends are not point in time and are left out of these tests; the live screen still uses them when they are typed in.",
    "The stored liquid universe can carry survivorship: a good result here is optimistic, a bad result is not.",
]


# ----------------------------------------------------------------------------- point-in-time fundamentals
def fund_flags(qrows: dict[str, list[tuple]], dates: pd.DatetimeIndex, cfg: dict, min_date: dt.date | None = None) -> dict[str, pd.DataFrame]:
    """Per date and stock, from the quarters public that day: profitable (TTM > 0), ok (latest quarter not weaker), strong (latest revenue and profit up the
    configured amount), broken (business thesis break), consistent (growth consistency pass) and cscore (share of quarters up)."""
    cols = list(qrows)
    keys = ("profitable", "ok", "strong", "broken", "consistent", "cscore")
    out = {k: pd.DataFrame(np.nan if k == "cscore" else False, index=dates, columns=cols, dtype=float if k == "cscore" else bool) for k in keys}
    g = float(cfg["panic_leader"]["results_growth_min"])
    need = int(cfg["theme"]["break_quarters"]) if False else int(cfg["compounder"].get("break_quarters", 2))
    dv = dates.to_numpy()
    for sym, rows in qrows.items():
        avs = sorted({r[4] for r in rows if min_date is None or r[4] >= min_date - dt.timedelta(days=1)} | ({min_date} if min_date else set()))
        vals = []
        for a in avs:
            q = R.quarters_public(rows, a)
            ttm = R.ttm_profit(q)
            res = R.results_strength(q, g)
            gc = R.growth_consistency(q, cfg)
            vals.append((a, bool(ttm is not None and ttm > 0), R.thesis_check(q, None, cfg)["ok"] is True, res[0] == "pass",
                         bool(R.thesis_break(R.negative_quarters(q), need)["break"]), gc[0] == "pass", gc[2].get("share_up", np.nan)))  # fmt: skip
        if not vals:
            continue
        av = np.array([np.datetime64(v[0]) for v in vals])
        pos = np.searchsorted(av, dv, side="right") - 1  # last avail date <= the day
        have = pos >= 0
        for j, k in enumerate(keys, start=1):
            arr = np.array([v[j] for v in vals], dtype=float if k == "cscore" else bool)
            col = np.where(have, arr[np.clip(pos, 0, None)], np.nan if k == "cscore" else False)
            out[k][sym] = col
    return out


def qrows_for(conn, market: str) -> dict[str, list[tuple]]:
    from jineeei.research import paper

    paper.float_numeric(conn)
    out: dict[str, list[tuple]] = {}
    for sym, pe, cons, rev, npf, av in conn.execute("SELECT symbol, period_end, consolidated, revenue, net_profit, available_on FROM quarterly_results "
                                                   "WHERE market = %s AND net_profit IS NOT NULL ORDER BY symbol, period_end", (market,)):  # fmt: skip
        out.setdefault(sym, []).append((pe, cons, rev, npf, av or pe + dt.timedelta(days=60)))
    return out


# ----------------------------------------------------------------------------- outcomes
def ladder_returns(seg: np.ndarray, vol_month: np.ndarray, cfg: dict) -> np.ndarray:
    """Return of the add ladder on each column of `seg` (rows = sessions from the first buy, close prices): one unit at the first buy and one at the first close at
    or under each level (-8 / -15 / -25% x volatility scale from the first buy), valued at the last close, over the money actually put in. No cost here."""
    lad = cfg["quality_sale"]["ladder"]
    first = seg[0]
    scale = np.clip(np.where(np.isfinite(vol_month) & (vol_month > 0), vol_month / float(lad["vol_ref"]), 1.0), float(lad["vol_min_scale"]), float(lad["vol_max_scale"]))
    units, spent = np.ones_like(first), first.copy()
    for p in lad["levels"][: int(lad["max_adds"])]:
        level = first * (1 + float(p) * scale)
        hit = seg[1:] <= level[None, :]
        any_hit = hit.any(axis=0)
        j = hit.argmax(axis=0) + 1
        price = seg[j, np.arange(seg.shape[1])]
        units = units + any_hit
        spent = spent + np.where(any_hit, price, 0.0)
    return seg[-1] * units / spent - 1


def _paths(close: np.ndarray, e: int, h: int, cols) -> np.ndarray:
    return close[e : e + h + 1][:, cols]


def single_return(close: np.ndarray, e: int, h: int, cols) -> np.ndarray:
    return close[e + h, cols] / close[e, cols] - 1


# ----------------------------------------------------------------------------- statistics
def _band(draws: np.ndarray, rows: np.ndarray) -> list[float] | None:
    sub = draws[rows]
    if not len(sub):
        return None
    m = np.nanmean(sub, axis=0)
    m = m[np.isfinite(m)]
    return [float(x) for x in np.percentile(m, [2.5, 50, 97.5])] if len(m) else None


def stat(y: np.ndarray, idx_ret: np.ndarray, draws: np.ndarray | None, mask: np.ndarray, min_n: int) -> dict:
    ok = mask & np.isfinite(y)
    x = y[ok]
    out: dict = {"n": len(x)}
    if len(x):
        p5 = float(np.percentile(x, 5))
        ex = x - idx_ret[ok]
        out |= {"avg": float(x.mean()), "median": float(np.median(x)), "win": float((x > 0).mean()), "p5": p5, "worst5": float(x[x <= p5].mean()),
                "index_avg": float(np.nanmean(idx_ret[ok])), "excess": float(np.nanmean(ex)), "beat_index": float((ex > 0).mean())}  # fmt: skip
    band = _band(draws, np.flatnonzero(ok)) if draws is not None and len(x) >= min_n else None
    out["band"] = band
    out["verdict"] = "too_few" if len(x) < min_n or band is None else "above" if out["avg"] > band[2] else "below" if out["avg"] < band[0] else "inside"
    return out


def _split(dates: np.ndarray, share: float) -> tuple[np.ndarray, str | None]:
    if not len(dates):
        return np.zeros(0, bool), None
    s = np.sort(dates)[min(int(len(dates) * share), len(dates) - 1)]
    return dates < s, pd.Timestamp(s).date().isoformat()


def _block(y, idx_ret, draws, dates, cfg_s) -> dict:
    fit, split = _split(dates, float(cfg_s["fit_share"]))
    m = int(cfg_s["min_events"])
    return {"fit": stat(y, idx_ret, draws, fit, m), "check": stat(y, idx_ret, draws, ~fit, m), "all": stat(y, idx_ret, draws, np.ones(len(y), bool), m), "split": split}


# ----------------------------------------------------------------------------- the prepared panel
def prep(pnl: dict, qrows: dict[str, list[tuple]], cfg: dict) -> dict:
    close = pnl["close"]
    ind = R.indicators(close, pnl["high"], pnl["low"], pnl["turnover"], pnl["idx"], pnl["sector"], cfg)
    flags = fund_flags({s: qrows[s] for s in close.columns if s in qrows}, close.index, cfg, close.index[0].date() if len(close) else None)
    flags = {k: v.reindex(columns=close.columns, fill_value=(np.nan if k == "cscore" else False)) for k, v in flags.items()}
    market = "IN" if str(pnl.get("market", "IN")) == "IN" else "US"
    liquid = ind["turn20"] >= float(cfg["liquidity"][f"min_turnover_{market}"])
    return {"close": close, "high": pnl["high"], "low": pnl["low"], "idx": pnl["idx"].reindex(close.index).ffill(), "ind": ind, "flags": flags, "liquid": liquid, "market": market}


def _pick_events(mask: pd.DataFrame, rank: pd.DataFrame, per_day: int, cooldown: int, start: int, last: int) -> list[tuple[int, int]]:
    """(day index, stock index) events: the strongest `per_day` by `rank` (smaller first) on each day, a stock again only after `cooldown` sessions."""
    m = mask.to_numpy()
    r = rank.to_numpy()
    n_days, n_st = m.shape
    ready = np.full(n_st, -10**9)
    out = []
    for t in range(start, min(last, n_days)):
        c = np.flatnonzero(m[t] & (t - ready >= cooldown))
        if not len(c):
            continue
        c = c[np.argsort(r[t, c])][:per_day]
        for j in c:
            out.append((t, int(j)))
            ready[j] = t
    return out


def _random_cols(P: dict, t: int, e: int, h: int, reps: int, rng) -> np.ndarray | None:
    C = P["close"].to_numpy()
    ok = P["liquid"].to_numpy()[t] & np.isfinite(C[e]) & np.isfinite(C[e + h])
    el = np.flatnonzero(ok)
    return rng.choice(el, size=reps) if len(el) >= 5 else None


# ----------------------------------------------------------------------------- bucket 1
def quality_events(P: dict, cfg: dict) -> list[tuple[int, int]]:
    q, ind, F = cfg["quality_sale"], P["ind"], P["flags"]
    close = P["close"]
    ret21, exp21 = ind["ret21"], ind["expected21"]
    price_ok = (close <= ind["hi52"] * (1 - float(q["below_high"]))) | (close <= ind["lo52"] * (1 + float(q["near_low"])))
    explained = (ind["idio21"] >= -float(q["max_idio_fall"])) | ((exp21 / ret21) >= float(q["explained_min"])) | (ret21 >= 0)
    beta_ok = (ind["beta"] >= float(q["min_beta"])) & (ind["beta"] <= float(q["max_beta"]))
    mask = price_ok & explained & beta_ok & P["liquid"] & F["profitable"] & F["ok"] & ~F["broken"]
    depth = close / ind["hi52"] - 1  # deepest under the high first
    s = cfg["study"]
    return _pick_events(mask.fillna(False), depth, int(s["max_events_per_day"]), int(s["cooldown"]), 252, len(close) - 2)


def study_quality(P: dict, cfg: dict, rng) -> dict:
    s = cfg["study"]
    cost = float(s[f"cost_{P['market']}"])
    ev = quality_events(P, cfg)
    C, I = P["close"].to_numpy(), P["idx"].to_numpy()
    vm = P["ind"]["vol_month"].to_numpy()
    reps = int(s["random_draws"])
    n = len(C)
    out: dict = {"events": len(ev), "horizons": {}}
    if len(ev) < int(s["min_events"]):
        return out | {"ok": False, "reason": f"{len(ev)} events; needs {s['min_events']}+ (more history or a larger universe would help)"}
    dates = np.array([P["close"].index[t].to_datetime64() for t, _ in ev])
    for h in map(int, s["horizons"]):
        y1, y2, yi = (np.full(len(ev), np.nan) for _ in range(3))
        d1, d2 = np.full((len(ev), reps), np.nan), np.full((len(ev), reps), np.nan)
        for k, (t, j) in enumerate(ev):
            e = t + 1
            if e + h >= n or not np.isfinite(C[e, j]) or not np.isfinite(C[e + h, j]):
                continue
            seg = _paths(C, e, h, [j])
            if np.isfinite(seg).all():
                y1[k] = single_return(C, e, h, j) - cost
                y2[k] = ladder_returns(seg, vm[t, [j]], cfg)[0] - cost
            yi[k] = I[e + h] / I[e] - 1
            cols = _random_cols(P, t, e, h, reps, rng)
            if cols is not None:
                rs = _paths(C, e, h, cols)
                good = np.isfinite(rs).all(axis=0)
                d1[k] = np.where(good, rs[-1] / rs[0] - 1 - cost, np.nan)
                d2[k] = np.where(good, ladder_returns(np.where(good[None, :], rs, 1.0), vm[t, cols], cfg) - cost, np.nan)
        out["horizons"][str(h)] = {"single": _block(y1, yi, d1, dates, s), "ladder": _block(y2, yi, d2, dates, s),
                                    "ladder_minus_single": float(np.nanmean(y2 - y1)) if np.isfinite(y2 - y1).any() else None,
                                    "ladder_deeper_than_first": float(np.nanmean(y2 < y1)) if np.isfinite(y2).any() else None}  # fmt: skip
    out["ok"] = True
    out["window"] = [pd.Timestamp(dates.min()).date().isoformat(), pd.Timestamp(dates.max()).date().isoformat()]
    return out


# ----------------------------------------------------------------------------- bucket 2
def panic_episodes(P: dict, cfg: dict) -> list[tuple[int, int, int | None, str | None]]:
    """(panic day, stock, bounce-signal day or None, kind): the first panic day of an episode and the first bounce signal within `signal_window` sessions."""
    p = cfg["panic_leader"]
    ind, F, close = P["ind"], P["flags"], P["close"]
    C, H, L = close.to_numpy(), P["high"].to_numpy(), P["low"].to_numpy()
    idx = P["idx"]
    rel3 = close / close.shift(3) - 1 - (idx / idx.shift(3) - 1).to_numpy()[:, None]
    shock = rel3.rolling(21, min_periods=5).min() <= float(p["company_news_fall"])
    mask = (ind["mom_rank"] >= float(p["momentum_pct"])) & (ind["ret21"] <= float(p["min_fall"])) & P["liquid"] & F["strong"] & ~shock
    m = mask.fillna(False).to_numpy()
    w, s = int(p["signal_window"]), cfg["study"]
    n_days, n_st = m.shape
    last_end = np.full(n_st, -10**9)
    out = []
    for t in range(252, n_days - 2):
        for j in np.flatnonzero(m[t] & (t - last_end >= int(s["cooldown"]) + w)):
            sig, kind = None, None
            for u in range(t, min(t + w + 1, n_days - 1)):
                r = R.panic_signal(C[:, j], H[:, j], L[:, j], P["market"], u, int(p["lock_lookback"]))
                if r["signal"]:
                    sig, kind = u, r["kind"]
                    break
            out.append((t, int(j), sig, kind))
            last_end[j] = t + w
    return out


def study_panic(P: dict, cfg: dict, rng) -> dict:
    s = cfg["study"]
    cost = float(s[f"cost_{P['market']}"])
    ep = panic_episodes(P, cfg)
    C, I = P["close"].to_numpy(), P["idx"].to_numpy()
    n, reps = len(C), int(s["random_draws"])
    sig = [x for x in ep if x[2] is not None]
    out: dict = {"episodes": len(ep), "with_signal": len(sig), "events": len(sig), "horizons": {}}
    if len(sig) < int(s["min_events"]):
        return out | {"ok": False, "reason": f"{len(ep)} panic episodes, {len(sig)} with a bounce signal; needs {s['min_events']}+ (more history or a larger universe would help)"}
    dates = np.array([P["close"].index[u].to_datetime64() for _, _, u, _ in sig])
    kinds = {}
    for _, _, _, k in sig:
        kinds[k] = kinds.get(k, 0) + 1
    out["signal_kinds"] = kinds
    for h in map(int, s["horizons"]):
        ya, yb, yi = (np.full(len(sig), np.nan) for _ in range(3))
        da, db = np.full((len(sig), reps), np.nan), np.full((len(sig), reps), np.nan)
        for k, (t, j, u, _) in enumerate(sig):
            for e0, y, d in ((u + 1, ya, da), (t + 1, yb, db)):
                if e0 + h >= n or not np.isfinite(C[e0, j]) or not np.isfinite(C[e0 + h, j]):
                    continue
                y[k] = single_return(C, e0, h, j) - cost
                cols = _random_cols(P, e0 - 1, e0, h, reps, rng)
                if cols is not None:
                    d[k] = single_return(C, e0, h, cols) - cost
                if y is ya:
                    yi[k] = I[e0 + h] / I[e0] - 1
        out["horizons"][str(h)] = {"on_signal": _block(ya, yi, da, dates, s), "on_panic_day": _block(yb, np.where(np.isfinite(yb), yi, np.nan), db, dates, s)}
    out["ok"] = True
    out["window"] = [pd.Timestamp(dates.min()).date().isoformat(), pd.Timestamp(dates.max()).date().isoformat()]
    return out


# ----------------------------------------------------------------------------- bucket 3
def study_compounder(P: dict, cfg: dict, rng) -> dict:
    s, cp = cfg["study"], cfg["compounder"]
    cost = float(s[f"cost_{P['market']}"])
    C, I = P["close"].to_numpy(), P["idx"].to_numpy()
    F, ind = P["flags"], P["ind"]
    n, reps, hold, top = len(C), int(s["random_draws"]), int(s["compounder_hold"]), int(s["compounder_top"])
    ok = (F["consistent"] & F["profitable"] & ~F["broken"] & P["liquid"] & (ind["vol_year"] <= float(cp["max_vol"]))).fillna(False).to_numpy()
    score, vol = F["cscore"].to_numpy(), ind["vol_year"].to_numpy()
    rows, cohorts = [], []
    for t in range(252, n - hold - 1, int(s["compounder_rebalance"])):
        c = np.flatnonzero(ok[t])
        if len(c) < 3:
            continue
        order = np.lexsort((vol[t, c], -np.nan_to_num(score[t, c])))
        pick = c[order][:top]
        e = t + 1
        good = pick[np.isfinite(C[e, pick]) & np.isfinite(C[e + hold, pick])]
        if not len(good):
            continue
        yr = C[e + hold, good] / C[e, good] - 1 - cost
        yi = I[e + hold] / I[e] - 1
        rc = _random_cols(P, t, e, hold, reps * len(good), rng)
        rdraw = (C[e + hold, rc] / C[e, rc] - 1 - cost).reshape(reps, len(good)) if rc is not None else None
        cohorts.append({"date": P["close"].index[t].date().isoformat(), "n": len(good), "ret": float(yr.mean()), "index": float(yi),
                        "random": float(rdraw.mean()) if rdraw is not None else None, "beat_index": bool(yr.mean() > yi)})  # fmt: skip
        for k, v in enumerate(yr):
            rows.append((t, v, yi, rdraw[:, k] if rdraw is not None else np.full(reps, np.nan)))
    out: dict = {"events": len(rows), "cohorts": cohorts, "hold": hold, "top": top, "horizons": {}}
    if len(rows) < int(s["min_events"]):
        return out | {"ok": False, "reason": f"{len(rows)} compounder positions in {len(cohorts)} quarterly screens; needs {s['min_events']}+ (more price history would help)"}
    dates = np.array([P["close"].index[r[0]].to_datetime64() for r in rows])
    y, yi = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    d = np.array([r[3] for r in rows])
    out["horizons"][str(hold)] = {"hold": _block(y, yi, d, dates, s)}
    out["cohort_summary"] = {"n": len(cohorts), "beat_index": int(sum(c["beat_index"] for c in cohorts)), "beat_random": int(sum(1 for c in cohorts if c["random"] is not None and c["ret"] > c["random"])),
                             "avg_ret": float(np.mean([c["ret"] for c in cohorts])), "avg_index": float(np.mean([c["index"] for c in cohorts]))}  # fmt: skip
    out["ok"] = True
    out["window"] = [pd.Timestamp(dates.min()).date().isoformat(), pd.Timestamp(dates.max()).date().isoformat()]
    return out


# ----------------------------------------------------------------------------- everything
def study(pnl: dict, qrows: dict[str, list[tuple]], market: str, cfg: dict | None = None) -> dict:
    """The whole history test on a price panel and quarter rows (no database)."""
    cfg = cfg or M.load_config()
    pnl = dict(pnl) | {"market": market}
    out: dict = {"ok": True, "market": market, "limits": LIMITS, "note": HORIZON_NOTE, "buckets": {}}
    if pnl["close"].empty or len(pnl["close"]) < 300:
        return out | {"ok": False, "reason": f"only {len(pnl['close'])} sessions of prices; the tests need 300+ (252 for the yearly range, then room to hold)"}
    P = prep(pnl, qrows, cfg)
    rng = np.random.default_rng(int(cfg["study"]["seed"]))
    out["window"] = [P["close"].index[252].date().isoformat(), P["close"].index[-1].date().isoformat()]
    out["stocks"] = int(P["close"].shape[1])
    out["buckets"]["quality_sale"] = study_quality(P, cfg, rng)
    out["buckets"]["panic_leader"] = study_panic(P, cfg, rng)
    out["buckets"]["compounder"] = study_compounder(P, cfg, rng)
    out["buckets"]["luck"] = {"ok": False, "tracked_only": True,
                              "reason": "Tracked only: the stored history holds the stocks that survived, so a history test of penny / luck holdings would overstate them. Their caps and filters are checked live."}  # fmt: skip
    return out


def run(conn, market: str, as_of: dt.date | None = None, store: bool = True) -> dict:
    cfg = M.load_config()
    from jineeei.research import paper

    as_of = as_of or paper.last_session(conn, market)
    pnl = M.panel(conn, market, as_of, days=int(cfg["study"]["start_back_years"]) * 366 + 400)
    r = study(pnl, qrows_for(conn, market), market, cfg)
    r["as_of"] = as_of.isoformat()
    if store:
        conn.execute("INSERT INTO mybook_runs (market, kind, as_of, result) VALUES (%s, 'study', %s, %s)", (market, as_of, json.dumps(r, default=_j)))
        conn.commit()
    return r


def latest(conn, market: str) -> dict | None:
    row = conn.execute("SELECT id, as_of, result, created_at FROM mybook_runs WHERE market = %s AND kind = 'study' ORDER BY id DESC LIMIT 1", (market,)).fetchone()
    return None if not row else {"id": row[0], "as_of": str(row[1]), "created_at": str(row[3]), **row[2]}


def _j(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return r.get("reason", "No result.")
    lines = [f"My Book history test {r['market']} {r.get('window', ['?', '?'])[0]} to {r['window'][1]} ({r.get('stocks', '?')} stocks)"]
    for k, b in r["buckets"].items():
        if not b.get("ok"):
            lines.append(f"  {R.LABEL.get(k, k)}: {b.get('reason', '')}")
            continue
        for h, blocks in b["horizons"].items():
            for name, blk in blocks.items():
                if not isinstance(blk, dict) or "all" not in blk:
                    continue
                a, c = blk["fit"], blk["check"]
                lines.append(f"  {R.LABEL.get(k, k)} {h} {name}: n={blk['all']['n']} avg {blk['all'].get('avg', float('nan')):+.1%}, vs index {blk['all'].get('excess', float('nan')):+.1%}; "
                             f"fit {a['verdict']}, check {c['verdict']}")  # fmt: skip
    return "\n".join(lines)
