"""Intraday history test on Tomorrow's catalysts (research only: no orders, no trading, no network).

Stock-days: every stored catalyst card (news_catalyst_runs kind='card', one per day) with the picks chosen by catalyst_intraday.select_picks, plus
control stocks drawn as catalyst_intraday.draw_control draws them, for every day since `start` that has stored 1-minute bars (bars_1m).
Every variant is long only, exits at 15:15 (config/catalyst_intraday.toml [trade]: half at +2%, the rest at +5% or 15:15) and pays the costs.

  OPEN               buy the open
  ORB5 / 10 / 15     the first 1-minute CLOSE above the high of the first 5 / 10 / 15 minutes; bought at the open of the next minute; stop at the range low
  ORB5v / 10v / 15v  the same, only when that period's volume is >= 2x the average of the same minutes over the stock's previous 20 sessions
                     (skipped when fewer than 10 of them have bars)
  VWAP               after 09:30, the first close back above VWAP once a bar has touched it (low <= VWAP); bought at the next open; stop 0.5% under VWAP
  A / B / C          the paper test's variants, for reference (catalyst_intraday.simulate)
An entry needs its signal before the C variant's cut-off (13:00).

Results per variant, picks and control apart: trades, no-trades, average / median per trade after costs, hit rate, average win / loss, worst day.
Luck band: the same variant on random liquid stocks of the same days (as many per day as there were picks); 2.5 / 50 / 97.5 percentiles of the mean.
Walk forward: `fit` months (start .. fit_end) and `judged` months (judged_from ..). A verdict per variant needs `min_trades` picks' trades in the
judged months. Costs at 3 position sizes and with risk-based sizing (quantity = risk per trade / (entry - stop), capped at a share of the account).
Nothing here changes a status: the verdict row proposes, the owner decides.
"""

from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass, field

import numpy as np

from . import catalyst_intraday as ci
from . import costs, news_study
from . import news_minute as nm

MARKET = ci.MARKET
KIND = "intraday_study"
ORB = {"ORB5": 5, "ORB10": 10, "ORB15": 15}
VARIANTS = ("OPEN", "ORB5", "ORB10", "ORB15", "ORB5v", "ORB10v", "ORB15v", "VWAP", "A", "B", "C")
LABELS = {"OPEN": "Buy the open", "ORB5": "Breakout of the first 5 min", "ORB10": "Breakout of the first 10 min", "ORB15": "Breakout of the first 15 min",
          "ORB5v": "Breakout 5 min, on 2x volume", "ORB10v": "Breakout 10 min, on 2x volume", "ORB15v": "Breakout 15 min, on 2x volume",
          "VWAP": "Back above VWAP after a touch", "A": "A: open, stop -1% (paper test)", "B": "B: open, stop -2% (paper test)",
          "C": "C: break of the first 15 min (paper test)"}  # fmt: skip
SETTINGS = {
    "start": "2026-04-01", "fit_end": "2026-08-31", "judged_from": "2026-09-01",
    "sizes": [5000.0, 25000.0, 50000.0],   # rupees per position; the first is the paper test's (config/catalyst_intraday.toml budget)
    "account": 100000.0, "risk_pct": 0.005, "cap_pct": 0.20,   # risk-based sizing: qty = account x risk_pct / (entry - stop), at most cap_pct of the account
    "volume_mult": 2.0, "volume_sessions": 20, "volume_min_sessions": 10,
    "vwap_stop": 0.005, "pool": 25, "reps": 1000, "min_trades": 30, "seed": 20260401,
}
SIZINGS = ("5000", "25000", "50000", "risk")


@dataclass
class StockDay:
    day: dt.date
    symbol: str
    group: str                     # picks | control | pool
    path: ci.Path | None           # None = no complete minute bars
    vol: np.ndarray | None = None  # volume of each bar of the path
    base: dict = field(default_factory=dict)   # {5: [volume of the first 5 minutes of each previous session], 10: ..., 15: ...}


def _sizing_keys(s: dict) -> list[str]:
    return [str(int(x)) for x in s["sizes"]] + ["risk"]


# ============================================================================= entries (pure functions of one stock-day)
def vol_ok(day_volume: float, prev: list[float], s: dict) -> bool:
    """The first N minutes' volume against the average of the same minutes over the previous sessions that have bars."""
    prev = [x for x in prev if x is not None]
    if len(prev) < int(s["volume_min_sessions"]):
        return False
    avg = float(np.mean(prev))
    return avg > 0 and day_volume >= float(s["volume_mult"]) * avg


def orb_entry(sd: StockDay, n: int, volume: bool, cfg: dict, s: dict) -> tuple[int, float, float] | str:
    """(index of the entry bar, entry price, stop) or the reason for no trade. Signal: the first close above the first `n` minutes' high; the buy is
    the next minute's open (the close is known only when the minute has ended). Stop = the range low."""
    p = sd.path
    inside = p.m < n
    if not inside.any() or int(p.m[inside].max()) < n - 3:
        return f"first {n} minutes not complete"
    rh, rl = float(p.h[inside].max()), float(p.lo[inside].min())
    if volume and (sd.vol is None or not vol_ok(float(np.nansum(sd.vol[inside])), sd.base.get(n) or [], s)):
        return "volume under 2x its usual"
    last = ci._hm(cfg["variants"]["C"]["no_break_after"])
    ex = ci._hm(cfg["trade"]["exit_time"])
    for i in np.flatnonzero((p.m >= n) & (p.m <= last) & (p.c > rh)):
        j = int(i) + 1
        if j >= len(p) or p.m[j] >= ex:
            break
        if p.o[j] <= rl:
            return "no valid stop"
        return j, float(p.o[j]), rl
    return f"no close above the first {n} minutes' high by {cfg['variants']['C']['no_break_after']}"


def vwap_series(p: ci.Path, vol: np.ndarray | None) -> np.ndarray:
    """Cumulative VWAP of the typical price (high + low + close) / 3 over the day so far; the plain average when no volume traded."""
    tp = (p.h + p.lo + p.c) / 3
    v = np.nan_to_num(np.asarray(vol, float)) if vol is not None else np.zeros(len(p))
    cv = np.cumsum(v)
    return np.where(cv > 0, np.cumsum(tp * v) / np.where(cv > 0, cv, 1), np.cumsum(tp) / np.arange(1, len(p) + 1))


def vwap_entry(sd: StockDay, cfg: dict, s: dict) -> tuple[int, float, float] | str:
    """After 09:30: a bar whose low reaches VWAP is the touch; the first close above VWAP from that bar on is the signal; buy the next open; stop 0.5% under VWAP."""
    p = sd.path
    vw = vwap_series(p, sd.vol)
    last = ci._hm(cfg["variants"]["C"]["no_break_after"])
    ex = ci._hm(cfg["trade"]["exit_time"])
    touched = False
    for i in np.flatnonzero((p.m >= 15) & (p.m <= last)):
        touched = touched or bool(p.lo[i] <= vw[i])
        if touched and p.c[i] > vw[i]:
            j = int(i) + 1
            if j >= len(p) or p.m[j] >= ex:
                break
            stop = float(vw[i]) * (1 - float(s["vwap_stop"]))
            if p.o[j] <= stop:
                return "no valid stop"
            return j, float(p.o[j]), stop
    return "no close back above VWAP after a touch"


# ============================================================================= sizing and one trade
def qty_for(sizing: str, entry: float, stop: float | None, s: dict) -> int:
    """Whole shares: a fixed rupee size (entry price divides it), or risk-based: the risk per trade over (entry - stop), capped at a share of the account."""
    if entry <= 0:
        return 0
    if sizing != "risk":
        return int(float(sizing) // entry)
    cap = int(float(s["account"]) * float(s["cap_pct"]) // entry)
    if stop is None or entry - stop <= 0:
        return cap
    return min(int(float(s["account"]) * float(s["risk_pct"]) // (entry - stop)), cap)


def _short(r: dict) -> dict:
    return {"ret": r["ret"], "net": r["net"], "fees": r["fees"], "qty": r["qty"], "stopped": bool(r["stopped"]), "entry_m": int(r["entry_m"])}


def trade(sd: StockDay, variant: str, sizing: str, cfg: dict, ccfg: dict, s: dict) -> dict | str | None:
    """One stock-day of one variant at one sizing: a result {ret, net, ...}, a no-trade reason (str), or None without minute bars."""
    p = sd.path
    if p is None or not len(p):
        return None
    if variant in ("A", "B", "C", "OPEN"):
        return _reference(p, variant, sizing, cfg, ccfg, s)
    plan = vwap_entry(sd, cfg, s) if variant == "VWAP" else orb_entry(sd, ORB[variant.rstrip("v")], variant.endswith("v"), cfg, s)
    if isinstance(plan, str):
        return plan
    j, entry, stop = plan
    qty = qty_for(sizing, entry, stop, s)
    if qty < 1:
        return "position too small for one share"
    legs, flags = ci._walk(p, j, entry, qty, stop, cfg)
    r = ci._finish(p, entry, int(p.m[j]), qty, legs, flags, cfg, ccfg)
    return _short(r | {"entry_m": int(p.m[j])})


def _reference(p: ci.Path, variant: str, sizing: str, cfg: dict, ccfg: dict, s: dict) -> dict | str:
    """The paper test's own simulate(), with the rupee size of this sizing as its budget (risk-based: first run to find the entry, then the quantity)."""
    c = copy.deepcopy(cfg)
    budget = float(sizing) if sizing != "risk" else float(s["account"]) * float(s["cap_pct"])
    c["trade"]["budget"] = budget
    r = ci.simulate(p, variant, c, ccfg)
    if r["status"] != "traded":
        return r["no_trade_reason"] or "no trade"
    if sizing == "risk" and variant != "OPEN":
        stop = (r["entry"] * (1 - float(cfg["variants"][variant]["stop"])) if variant in ("A", "B")
                else float(p.range_low) * (1 - float(cfg["variants"]["C"].get("stop_buffer", 0.0))))  # fmt: skip
        q = qty_for("risk", r["entry"], stop, s)
        if q < 1:
            return "position too small for one share"
        c["trade"]["budget"] = (q + 0.5) * r["entry"]
        r = ci.simulate(p, variant, c, ccfg)
    r = r | {"entry_m": int(round((r["entry_at"] - ci._at(p.day, 0)).total_seconds() / 60))}
    return _short(r)


# ============================================================================= statistics
def stats(rows: list[dict]) -> dict:
    """rows: [{day, ret, net} or {day, none: reason}]: the trades and the no-trades of one cell."""
    t = [r for r in rows if r.get("ret") is not None]
    out = {"n": len(t), "no_trades": len(rows) - len(t)}
    if not t:
        return out
    x = np.array([r["ret"] for r in t], float)
    w, lo = x[x > 0], x[x <= 0]
    by_day: dict = {}
    for r in t:
        by_day.setdefault(r["day"], []).append(r["ret"])
    out |= {"avg": float(x.mean()), "median": float(np.median(x)), "hit": float((x > 0).mean()), "avg_win": float(w.mean()) if len(w) else None,
            "avg_loss": float(lo.mean()) if len(lo) else None, "worst_day": float(min(np.mean(v) for v in by_day.values())),
            "avg_rupees": float(np.mean([r["net"] for r in t])), "avg_fees": float(np.mean([r["fees"] for r in t]))}  # fmt: skip
    return out


def luck_band(pool_by_day: dict, k_by_day: dict, days: set, reps: int, seed: int) -> list[float] | None:
    """The same variant on random liquid stocks of the same days: per draw, k stocks a day (k = the picks' stock-days that day), the mean over the
    trades they took. Returns the 2.5 / 50 / 97.5 percentiles of the means. pool_by_day: {day: array of returns, NaN = no trade}."""
    rng = np.random.default_rng(seed)
    tot, cnt = np.zeros(reps), np.zeros(reps)
    for d in sorted(days):
        pool, k = pool_by_day.get(d), k_by_day.get(d, 0)
        if pool is None or not len(pool) or not k:
            continue
        v = pool[rng.integers(0, len(pool), size=(reps, k))]
        fin = np.isfinite(v)
        tot += np.where(fin, v, 0.0).sum(axis=1)
        cnt += fin.sum(axis=1)
    ok = cnt > 0
    return [float(q) for q in np.percentile(tot[ok] / cnt[ok], [2.5, 50, 97.5])] if ok.any() else None


def period_of(day: dt.date, s: dict) -> str | None:
    d = day.isoformat() if hasattr(day, "isoformat") else str(day)
    if d < s["start"]:
        return None
    return "fit" if d <= s["fit_end"] else "judged"


def analyse(sds: list[StockDay], cfg: dict | None = None, ccfg: dict | None = None, s: dict | None = None) -> dict:
    """The whole study on prepared stock-days (no database): every variant x sizing x group, the luck bands and the verdicts."""
    cfg, ccfg, s = cfg or ci.load_config(), ccfg or costs.load_config(), {**SETTINGS, **(s or {})}
    keys = _sizing_keys(s)
    primary = keys[0]
    cells: dict = {}   # (variant, sizing, group, period) -> rows
    pool: dict = {}    # (variant, day) -> [primary return of each random liquid stock, NaN = no trade]
    kday: dict = {}    # day -> number of picks' stock-days with bars
    for sd in sds:
        if sd.path is None or period_of(sd.day, s) is None:
            continue
        per = period_of(sd.day, s)
        if sd.group == "picks":
            kday[sd.day] = kday.get(sd.day, 0) + 1
        for v in VARIANTS:
            for sz in keys:
                if sd.group == "pool" and sz != primary:
                    continue
                r = trade(sd, v, sz, cfg, ccfg, s)
                if sd.group in ("picks", "control"):
                    row = {"day": sd.day, **r} if isinstance(r, dict) else {"day": sd.day, "none": r}
                    cells.setdefault((v, sz, sd.group, per), []).append(row)
                if sz == primary and sd.group in ("control", "pool"):   # the control stocks are random liquid stocks too
                    pool.setdefault((v, sd.day), []).append(r["ret"] if isinstance(r, dict) else np.nan)
    out: dict = {}
    for v in VARIANTS:
        o: dict = {"label": LABELS[v], "sizing": {}, "luck": {}, "verdict": {}}
        for sz in keys:
            o["sizing"][sz] = {g: {p: stats(cells.get((v, sz, g, p), [])) for p in ("fit", "judged")} for g in ("picks", "control")}
        for p in ("fit", "judged"):
            days = {d for d in kday if period_of(d, s) == p}
            pd_ = {d: np.array(pool[(v, d)], float) for d in days if (v, d) in pool}
            o["luck"][p] = luck_band(pd_, kday, days, int(s["reps"]), int(s["seed"]))
            st = o["sizing"][primary]["picks"][p]
            o["verdict"][p] = news_study.verdict(st["n"], st.get("avg"), o["luck"][p], int(s["min_trades"]))
        out[v] = o
    return {"variants": out, "headline": headline(out, s)}


def headline(out: dict, s: dict) -> dict:
    """Walk forward: the variant with the best average in the fit months (at least min_trades trades there) is judged on the later months."""
    cand = [(o["sizing"][SIZINGS[0]]["picks"]["fit"]["avg"], v) for v, o in out.items()
            if o["sizing"][SIZINGS[0]]["picks"]["fit"]["n"] >= int(s["min_trades"]) and o["sizing"][SIZINGS[0]]["picks"]["fit"].get("avg") is not None]  # fmt: skip
    if not cand:
        return {"variant": None, "label": None, "verdict": "too_few", "judged": {}, "reason": "no variant has 30+ trades in the fit months yet"}
    v = max(cand)[1]
    j = out[v]["sizing"][SIZINGS[0]]["picks"]["judged"]
    return {"variant": v, "label": LABELS[v], "verdict": out[v]["verdict"]["judged"], "judged": j, "band": out[v]["luck"]["judged"],
            "reason": None if j["n"] >= int(s["min_trades"]) else f"{j['n']} judged trades, {int(s['min_trades'])} needed"}  # fmt: skip


# ============================================================================= the database (collect, run, store)
def card_days(conn, start: dt.date) -> list[tuple[dt.date, dict]]:
    """One stored card per day, the newest of the day."""
    rows = conn.execute("SELECT DISTINCT ON (window_end) window_end, result FROM news_catalyst_runs WHERE kind = 'card' AND market = %s AND window_end >= %s "
                        "ORDER BY window_end, created_at DESC, id DESC", (MARKET, start)).fetchall()  # fmt: skip
    return [(d, c) for d, c in rows]


def _base_volumes(conn, symbol: str, day: dt.date, s: dict) -> dict:
    """{N: volume of the first N minutes of each of the previous sessions with bars (up to volume_sessions)} for N in 5, 10, 15."""
    n = int(s["volume_sessions"])
    rows = conn.execute("""WITH d AS (SELECT DISTINCT (ts AT TIME ZONE 'Asia/Kolkata')::date AS d FROM bars_1m WHERE market = %s AND symbol = %s
                              AND (ts AT TIME ZONE 'Asia/Kolkata')::date < %s ORDER BY d DESC LIMIT %s)
                           SELECT (b.ts AT TIME ZONE 'Asia/Kolkata')::date AS d,
                                  sum(b.volume) FILTER (WHERE m < 5), sum(b.volume) FILTER (WHERE m < 10), sum(b.volume) FILTER (WHERE m < 15)
                           FROM (SELECT ts, volume, extract(hour FROM ts AT TIME ZONE 'Asia/Kolkata') * 60 + extract(minute FROM ts AT TIME ZONE 'Asia/Kolkata') - 555 AS m
                                 FROM bars_1m WHERE market = %s AND symbol = %s AND (ts AT TIME ZONE 'Asia/Kolkata')::date IN (SELECT d FROM d)) b
                           WHERE m >= 0 AND m < 15 GROUP BY 1""", (MARKET, symbol, day, n, MARKET, symbol)).fetchall()  # fmt: skip
    return {5: [float(r[1]) for r in rows if r[1] is not None], 10: [float(r[2]) for r in rows if r[2] is not None],
            15: [float(r[3]) for r in rows if r[3] is not None]}  # fmt: skip


def stock_day(conn, symbol: str, day: dt.date, group: str, cfg: dict, s: dict) -> StockDay:
    from . import news_watch

    b = news_watch.bars_day(conn, symbol, day)
    p = ci.path_from_bars(day, b, cfg) if b is not None else None
    if p is None:
        return StockDay(day, symbol, group, None)
    return StockDay(day, symbol, group, p, np.asarray(b.v, float)[:len(p)], _base_volumes(conn, symbol, day, s))


def collect(conn, cfg: dict, s: dict) -> tuple[list[StockDay], list[dict]]:
    """Every stock-day since `start`: the picks, the control and the random liquid pool of each card day (bars or not: the coverage counts them)."""
    out: list[StockDay] = []
    cover: dict = {}
    cc = copy.deepcopy(cfg)
    cc["list"]["control_n"] = int(cfg["list"]["control_n"]) + int(s["pool"])
    n_control = int(cfg["list"]["control_n"])
    for day, card in card_days(conn, dt.date.fromisoformat(s["start"])):
        picks, _ = ci.select_picks(card, cfg)
        drawn = ci.draw_control(conn, day, card, picks, cc, as_of=day)
        sds = [stock_day(conn, r["symbol"], day, "picks", cfg, s) for r in picks]
        ctl = [stock_day(conn, r["symbol"], day, "control", cfg, s) for r in drawn]
        have = [x for x in ctl if x.path is not None]
        control = ctl[:n_control]
        extra = [StockDay(x.day, x.symbol, "pool", x.path, x.vol, x.base) for x in have[n_control:]]
        month = day.strftime("%Y-%m")
        c = cover.setdefault(month, {"month": month, "days": 0, "picks": 0, "picks_bars": 0, "control": 0, "control_bars": 0})
        c["days"] += 1
        c["picks"] += len(sds)
        c["picks_bars"] += sum(x.path is not None for x in sds)
        c["control"] += len(control)
        c["control_bars"] += sum(x.path is not None for x in control)
        out += sds + control + extra
    return out, [cover[k] for k in sorted(cover)]


def run(conn, market: str = MARKET, years=None, cfg: dict | None = None, s: dict | None = None) -> dict:
    s = {**SETTINGS, **(s or {})}
    if market != MARKET:
        return {"ok": False, "market": market, "reason": "The intraday study is India only (minute bars of the catalyst stocks)."}
    cfg = cfg or ci.load_config()
    sds, cover = collect(conn, cfg, s)
    with_bars = [x for x in sds if x.path is not None and x.group == "picks"]
    if len({x.day for x in with_bars}) < 1:
        return {"ok": False, "market": market, "coverage": cover,
                "reason": "No catalyst-card day has stored 1-minute bars yet (the cards are frozen every morning; bars come from Groww)."}  # fmt: skip
    r = analyse(sds, cfg, s=s)
    days = sorted({x.day for x in with_bars})
    return {"ok": True, "market": market, "window": [days[0], days[-1]], "start": s["start"], "fit_end": s["fit_end"], "judged_from": s["judged_from"],
            "min_trades": int(s["min_trades"]), "sizes": [int(x) for x in s["sizes"]], "sizings": list(_sizing_keys(s)), "reps": int(s["reps"]),
            "risk": {"account": s["account"], "risk_pct": s["risk_pct"], "cap_pct": s["cap_pct"]}, "volume": {"mult": s["volume_mult"], "sessions": s["volume_sessions"]},
            "coverage": cover, "picks_days": len(days), "order": list(VARIANTS), "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **r}  # fmt: skip


def save(conn, r: dict) -> int:
    return news_study.save(conn, r, KIND)


def latest(conn, market: str = MARKET) -> dict | None:
    return news_study.latest(conn, market, KIND)


# ============================================================================= text
def _pc(v) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def text_report(r: dict) -> str:
    L = [f"Intraday study on Tomorrow's catalysts · {r['market']}"]
    if not r.get("ok"):
        return L[0] + "\n" + (r.get("reason") or "nothing to show")
    L.append(f"{r['picks_days']} days with picks and bars, {r['window'][0]} to {r['window'][1]}; fit {r['start']}..{r['fit_end']}, judged from {r['judged_from']}; "
             f"{r['reps']} luck draws; verdict needs {r['min_trades']} trades")  # fmt: skip
    for c in r["coverage"]:
        L.append(f"  {c['month']}: {c['days']} days, picks with bars {c['picks_bars']}/{c['picks']}, control {c['control_bars']}/{c['control']}")
    h = r["headline"]
    L.append(f"Walk forward: best in the fit months: {h.get('label') or '—'} → judged {h['verdict']}" + (f" ({h['reason']})" if h.get("reason") else ""))
    for v in r["order"]:
        o = r["variants"][v]
        for p in ("fit", "judged"):
            st = o["sizing"][SIZINGS[0]]["picks"][p]
            ct = o["sizing"][SIZINGS[0]]["control"][p]
            b = o["luck"][p]
            L.append(f"  {v:6} {p:6} picks n {st['n']} (no trade {st['no_trades']}) avg {_pc(st.get('avg'))} hit {f"{st['hit'] * 100:.0f}%" if st.get('hit') is not None else '—'}"
                     f" | control n {ct['n']} avg {_pc(ct.get('avg'))} | luck {_pc(b[0]) + '..' + _pc(b[2]) if b else '—'} → {o['verdict'][p]}")  # fmt: skip
    return "\n".join(L)

