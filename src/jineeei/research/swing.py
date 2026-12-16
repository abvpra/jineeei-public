"""Swing desk: stocks traded "sell after a rise, re-buy after a dip" (the MongoDB way).

Rule per stock: while holding, sell at a close that is up X% on the day (`mode='day'`) or X% above the last buy
(`mode='run'`); while out, buy back at a close Y% below the sell, or after `max_out` sessions anyway (so the strategy
can't stay out of a runaway stock for ever). An optional stop and a maximum holding time sell too. Each trade pays
half the round-trip cost (India 0.35%, US 0.10%).

The question that matters is whether it beats just holding the same stock. A rising stock usually punishes constant
selling, so the study always shows buy-and-hold next to it:
  fit / check   the first 60% of the history picks X, Y and the mode from a small grid; only the last 40% counts
  luck band     the check period's daily returns shuffled (same stock, same total return, no mean reversion): the
                strategy's edge over holding on 200 such paths. The real edge counts only beyond that band.
"""

from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from . import data, events, movers, paper

log = logging.getLogger(__name__)

COSTS = movers.COSTS  # round trip
GRID_UP = (0.03, 0.05, 0.07, 0.10)
GRID_DOWN = (0.03, 0.05, 0.07)
MODES = ("day", "run", "range")
GRID_MODES = ("day", "run")  # the rules the study can replay on a close series; a range stock is judged by the Range finder study
RANGE_COLS = ("range_floor", "range_ceiling", "sell_level", "rebuy_level", "stop_level", "break_up_level", "range_window")
ACTS = ("sell", "buy", "stop", "time", "break_down", "break_up")
FIT_SHARE = 0.6
MIN_CHECK = 120  # sessions
MIN_CYCLES = 3
REPS = 200
WARN_SESSIONS = 5  # results this close warn
DEFAULTS = {"sell_up": 0.07, "rebuy_down": 0.05, "mode": "day", "max_hold": None, "stop": None, "max_out": 30}


# ------------------------------------------------------------------ the rule on history
def simulate(c: np.ndarray, sell_up: float, rebuy_down: float, mode: str = "day", max_hold: int | None = None,
             stop: float | None = None, max_out: int = 30, cost_side: float = 0.0) -> dict:
    """Runs the rule over a close series (starts holding, bought at the first close)."""
    n = len(c)
    eq = 1.0 - cost_side
    curve = np.full(n, eq)
    in_pos, entry, entry_i = True, c[0], 0
    sell_px, sell_i = 0.0, 0
    cycles: list[float] = []
    trades: list[dict] = []
    held = 0
    for i in range(1, n):
        if in_pos:
            eq *= c[i] / c[i - 1]
            held += 1
            run = c[i] / entry - 1
            day = c[i] / c[i - 1] - 1
            why = None
            if stop is not None and run <= -stop:
                why = "stop"
            elif (mode == "day" and day >= sell_up) or (mode == "run" and run >= sell_up):
                why = "rise"
            elif max_hold is not None and i - entry_i >= max_hold:
                why = "time"
            if why:
                eq *= 1 - cost_side
                in_pos, sell_px, sell_i = False, c[i], i
                trades.append({"i": i, "side": "sell", "price": float(c[i]), "why": why})
        elif c[i] <= sell_px * (1 - rebuy_down) or i - sell_i >= max_out:
            eq *= 1 - cost_side
            in_pos, entry, entry_i = True, c[i], i
            cycles.append(float(sell_px / c[i] - 1))
            trades.append({"i": i, "side": "buy", "price": float(c[i]), "why": "dip" if c[i] <= sell_px * (1 - rebuy_down) else "waited"})
        curve[i] = eq
    if in_pos:
        eq *= 1 - cost_side
    peak = np.maximum.accumulate(curve)
    return {"ret": float(eq - 1), "cycles": cycles, "trades": trades, "invested": held / max(n - 1, 1),
            "max_dd": float((curve / peak - 1).min()), "sells": sum(t["side"] == "sell" for t in trades)}


def hold_return(c: np.ndarray, cost_side: float) -> dict:
    curve = c / c[0] * (1 - cost_side)
    peak = np.maximum.accumulate(curve)
    return {"ret": float(c[-1] / c[0] * (1 - cost_side) ** 2 - 1), "max_dd": float((curve / peak - 1).min())}


def _edge(c: np.ndarray, p: dict, side: float) -> float:
    return simulate(c, **p, cost_side=side)["ret"] - hold_return(c, side)["ret"]


def _params(d: dict) -> dict:
    p = {k: d.get(k, DEFAULTS[k]) for k in ("sell_up", "rebuy_down", "mode", "max_hold", "stop", "max_out")}
    if p["mode"] == "range":
        p |= {k: d.get(k) for k in RANGE_COLS}
    return p


def summarise(c: np.ndarray, p: dict, side: float) -> dict:
    s, h = simulate(c, **p, cost_side=side), hold_return(c, side)
    cyc = s["cycles"]
    return {"strategy": s["ret"], "hold": h["ret"], "edge": s["ret"] - h["ret"], "cycles": len(cyc),
            "avg_cycle": float(np.mean(cyc)) if cyc else None,
            "cycle_hit": float(np.mean([x > 0 for x in cyc])) if cyc else None,
            "invested": s["invested"], "max_dd": s["max_dd"], "hold_max_dd": h["max_dd"], "days": len(c)}  # fmt: skip


def luck_band(c: np.ndarray, p: dict, side: float, reps: int = REPS, seed: int = 0) -> list[float]:
    """Edge over holding on shuffled paths of the same daily returns: [2.5%, 50%, 97.5%]."""
    rng = np.random.default_rng(seed)
    r = c[1:] / c[:-1] - 1
    out = []
    for _ in range(reps):
        path = np.concatenate([[c[0]], c[0] * np.cumprod(1 + rng.permutation(r))])
        out.append(_edge(path, p, side))
    return [float(v) for v in np.percentile(out, [2.5, 50, 97.5])]


def verdict(edge: float, band: list[float], cycles: int) -> str:
    if cycles < MIN_CYCLES:
        return "too_few"
    return "beats_holding" if edge > band[2] and edge > 0 else "worse_than_luck" if edge < band[0] else "inside"


# ------------------------------------------------------------------ the study
def profile(close: pd.Series, up: float, down: float) -> dict:
    """What this stock's own history says: move sizes and what followed a big up day and a dip in an uptrend."""
    c = close.dropna()
    r1 = c.pct_change()
    r5 = c.pct_change(5)
    fwd = {h: c.shift(-h) / c - 1 for h in (1, 3, 5, 10)}
    ma200 = c.rolling(200, min_periods=120).mean()

    def after(mask: pd.Series) -> dict:
        out = {"n": int(mask.sum())}
        for h, f in fwd.items():
            v = f[mask].dropna()
            out[f"d{h}"] = {"avg": float(v.mean()) if len(v) else None, "up": float((v > 0).mean()) if len(v) else None}
        return out

    up_day = r1 >= up
    first_dip = (c <= c.rolling(10).max() * (1 - down)) & (c > ma200)
    first_dip = first_dip & ~first_dip.shift(fill_value=False)  # the first day of each dip
    base = {h: {"avg": float(f.dropna().mean()), "up": float((f.dropna() > 0).mean())} for h, f in fwd.items()}
    return {"days": len(c), "daily_std": float(r1.std()), "p5": float(r1.quantile(0.05)), "p95": float(r1.quantile(0.95)),
            "five_day_std": float(r5.std()), "share_up_day": float(up_day.mean()), "share_dip": float((r5 <= -down).mean()),
            "after_up_day": after(up_day), "after_dip": after(first_dip),
            "base": {f"d{h}": v for h, v in base.items()}}  # fmt: skip


def study(close: pd.Series, market: str, owner: dict | None = None, reps: int = REPS, seed: int = 0) -> dict:
    """Profile, the owner's rule (or the default) over the whole history and the check period, and the rule learned on
    the fit period and judged on the check period, each against holding and against shuffled paths."""
    c = close.dropna()
    c = c[c > 0]
    side = COSTS[market] / 2
    own = _params(owner or {})
    out: dict = {"market": market, "days": len(c), "from": str(c.index[0].date()) if len(c) else None,
                 "to": str(c.index[-1].date()) if len(c) else None, "owner_params": own}  # fmt: skip
    if len(c) < MIN_CHECK / (1 - FIT_SHARE) * 0.9:
        out["ok"] = False
        out["reason"] = f"needs about {int(MIN_CHECK / (1 - FIT_SHARE))} sessions of history, have {len(c)}"
        return out
    out["ok"] = True
    out["profile"] = profile(c, own["sell_up"], own["rebuy_down"])
    arr = c.to_numpy(float)
    cut = int(len(arr) * FIT_SHARE)
    fit, chk = arr[:cut], arr[cut - 1 :]  # the check window starts at the last fit close
    out["split"] = {"fit_from": str(c.index[0].date()), "check_from": str(c.index[cut].date()), "fit_days": len(fit), "check_days": len(chk)}

    def judged(p: dict, window: np.ndarray) -> dict:
        s = summarise(window, p, side)
        band = luck_band(window, p, side, reps, seed)
        return {"params": p, **s, "band": band, "verdict": verdict(s["edge"], band, s["cycles"])}

    out["owner"] = {"all": summarise(arr, own, side), "check": judged(own, chk)}
    grid = []
    for mode in GRID_MODES:
        for u in GRID_UP:
            for d in GRID_DOWN:
                p = {**own, "sell_up": u, "rebuy_down": d, "mode": mode}
                s = summarise(fit, p, side)
                grid.append({"params": p, "edge": s["edge"], "cycles": s["cycles"], "strategy": s["strategy"]})
    ok = [g for g in grid if g["cycles"] >= MIN_CYCLES]
    out["grid"] = {"tried": len(grid), "best_fit": None}
    if ok:
        best = max(ok, key=lambda g: g["edge"])
        out["grid"]["best_fit"] = {"params": best["params"], "fit_edge": best["edge"], "fit_cycles": best["cycles"]}
        out["learned"] = {"fit_edge": best["edge"], "check": judged(best["params"], chk)}
    else:
        out["learned"] = None
    out["hold"] = {"all": hold_return(arr, side)["ret"], "check": hold_return(chk, side)["ret"]}
    return out


# ------------------------------------------------------------------ watchlist and daily zones
def _close(conn, market: str, symbol: str, end: dt.date | None = None, days: int = 365 * 12) -> pd.Series:
    end = end or dt.date.today()
    paper.float_numeric(conn)  # prices() does arithmetic on the columns: they must load as floats
    px = data.prices(market, end - dt.timedelta(days=days), end, symbols=[symbol], conn=conn)
    if px.empty:
        return pd.Series(dtype=float)
    s = px.drop_duplicates("trade_date", keep="last").set_index(pd.to_datetime(px.drop_duplicates("trade_date", keep="last")["trade_date"]))["adj_close"]
    return s.astype(float).sort_index()


def add_watch(conn, market: str, symbol: str, **kw) -> dict:
    """Adds (or updates) a watchlist stock. An unknown holding state starts as 'holding' at the latest close."""
    symbol = symbol.strip().upper()
    ok = conn.execute("SELECT 1 FROM instruments WHERE market = %s AND symbol = %s", (market, symbol)).fetchone()
    if not ok:
        raise LookupError(f"{symbol} is not a stock we have prices for in this market")
    cols = {"sell_up", "rebuy_down", "mode", "max_hold", "stop", "max_out", "state", "ref_price", "state_since", "note", "active", *RANGE_COLS}
    vals = {k: v for k, v in kw.items() if k in cols and (v is not None or k in ("max_hold", "stop"))}
    if ("sell_up" in vals and not 0 < vals["sell_up"] <= 1) or ("rebuy_down" in vals and not 0 < vals["rebuy_down"] < 1):
        raise ValueError("sell_up and rebuy_down are fractions, e.g. 0.07")
    if vals.get("mode", "day") not in MODES or vals.get("state", "holding") not in ("holding", "out"):
        raise ValueError("mode is day, run or range; state is holding or out")
    if vals.get("mode") == "range":
        _check_range(vals)
    row = conn.execute("SELECT id, state FROM swing_watch WHERE market = %s AND symbol = %s", (market, symbol)).fetchone()
    if row is None:
        px = _close(conn, market, symbol, days=30)
        vals.setdefault("ref_price", float(px.iloc[-1]) if len(px) else None)
        vals.setdefault("state_since", px.index[-1].date() if len(px) else dt.date.today())
        names = ["market", "symbol", *vals]
        conn.execute(f"INSERT INTO swing_watch ({', '.join(names)}) VALUES ({', '.join(['%s'] * len(names))})",
                     [market, symbol, *vals.values()])
    elif vals:
        if "state" in vals and vals["state"] != row[1]:  # the clock restarts only when holding / out changes
            vals.setdefault("state_since", dt.date.today())
        conn.execute(f"UPDATE swing_watch SET {', '.join(f'{k} = %s' for k in vals)} WHERE id = %s", [*vals.values(), row[0]])
    conn.commit()
    return get_watch(conn, market, symbol)


def _check_range(v: dict) -> None:
    """A range stock needs its three levels, in order: the range-break stop under the floor zone under the ceiling zone."""
    if any(v.get(k) is None for k in ("sell_level", "rebuy_level", "stop_level")):
        raise ValueError("a range stock needs sell_level, rebuy_level and stop_level")
    if not 0 < v["stop_level"] < v["rebuy_level"] < v["sell_level"]:
        raise ValueError("levels must be stop < re-buy < sell, all above zero")
    if v.get("break_up_level") is not None and v["break_up_level"] <= v["sell_level"]:
        raise ValueError("break_up_level must be above the sell level")


def get_watch(conn, market: str, symbol: str) -> dict:
    cur = conn.execute("SELECT * FROM swing_watch WHERE market = %s AND symbol = %s", (market, symbol.upper()))
    r = cur.fetchone()
    return dict(zip([d.name for d in cur.description], r, strict=True)) if r else {}


def list_watch(conn, market: str | None = None, active_only: bool = True) -> list[dict]:
    q = "SELECT * FROM swing_watch WHERE TRUE"
    params: list = []
    if market:
        q += " AND market = %s"
        params.append(market)
    if active_only:
        q += " AND active"
    cur = conn.execute(q + " ORDER BY market, symbol", params)
    names = [d.name for d in cur.description]
    return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]


def zone(w: dict, close: pd.Series) -> dict:
    """Today's signal for one watchlist stock from its state, reference price and the latest closes."""
    c = close.dropna()
    price, prev = float(c.iloc[-1]), float(c.iloc[-2]) if len(c) > 1 else float(c.iloc[-1])
    ref = float(w["ref_price"]) if w.get("ref_price") else price
    p = _params(w)
    out = {"market": w["market"], "symbol": w["symbol"], "as_of": c.index[-1].date(), "state": w["state"], "price": price,
           "ref_price": ref, "params": p, "warnings": []}  # fmt: skip
    if p["mode"] == "range":
        return out | _range_zone(w, p, c, price)
    if w["state"] == "holding":
        day, run = price / prev - 1, price / ref - 1
        trig = prev * (1 + p["sell_up"]) if p["mode"] == "day" else ref * (1 + p["sell_up"])
        out["trigger_price"] = trig
        since = w.get("state_since")
        held = int((c.index > pd.Timestamp(since)).sum()) if since else 0
        if p["stop"] is not None and run <= -p["stop"]:
            out |= {"signal": "stop", "reason": f"down {-run:.1%} from the last buy at {ref:g}: the stop of {p['stop']:.0%} is hit"}
        elif (p["mode"] == "day" and day >= p["sell_up"]) or (p["mode"] == "run" and run >= p["sell_up"]):
            out |= {"signal": "sell", "reason": f"sell zone: up {day:.1%} today" if p["mode"] == "day" else f"sell zone: up {run:.1%} from the last buy at {ref:g}"}
        elif p["max_hold"] is not None and held >= p["max_hold"]:
            out |= {"signal": "time", "reason": f"held {held} sessions (limit {p['max_hold']})"}
        else:
            out |= {"signal": "hold", "reason": f"sells at {trig:,.2f} ({'a +' + format(p['sell_up'], '.0%') + ' day' if p['mode'] == 'day' else '+' + format(p['sell_up'], '.0%') + ' from the buy'})"}
    else:
        trig = ref * (1 - p["rebuy_down"])
        out["trigger_price"] = trig
        waited = int((c.index > pd.Timestamp(w["state_since"])).sum()) if w.get("state_since") else 0
        if price <= trig:
            out |= {"signal": "buy", "reason": f"buy zone: {1 - price / ref:.1%} below the sell at {ref:g}"}
        elif waited >= p["max_out"]:
            out |= {"signal": "buy", "reason": f"out for {waited} sessions (limit {p['max_out']}): re-buy rather than miss the move"}
        else:
            out |= {"signal": "wait", "reason": f"buys at {trig:,.2f} ({p['rebuy_down']:.0%} below the sell at {ref:g}); {price / ref - 1:+.1%} now"}
    return out


def _range_zone(w: dict, p: dict, c: pd.Series, price: float) -> dict:
    """Range mode, on price levels: holding sells in the ceiling zone and sells on a range break (a close at or under the stop level);
    out buys in the floor zone, and a break either way is reported instead of a buy."""
    sell, buy, stop, up = p["sell_level"], p["rebuy_level"], p["stop_level"], p.get("break_up_level")
    where = f"{p['range_floor']:g}-{p['range_ceiling']:g}" if p.get("range_floor") and p.get("range_ceiling") else "the range"
    if w["state"] == "holding":
        since = w.get("state_since")
        held = int((c.index > pd.Timestamp(since)).sum()) if since else 0
        if price <= stop:
            return {"signal": "stop", "trigger_price": stop, "reason": f"range broke down: {price:g} is at or under the stop {stop:g} (floor {p.get('range_floor') or 0:g})"}
        if price >= sell:
            return {"signal": "sell", "trigger_price": sell, "reason": f"ceiling zone: {price:g} is at or over {sell:g} ({where})"}
        if p["max_hold"] is not None and held >= p["max_hold"]:
            return {"signal": "time", "trigger_price": sell, "reason": f"held {held} sessions (limit {p['max_hold']}) without reaching {sell:g}"}
        return {"signal": "hold", "trigger_price": sell, "reason": f"sells at {sell:,.2f} or on a close under {stop:,.2f} ({where})"}
    if price <= stop:
        return {"signal": "break_down", "trigger_price": stop, "reason": f"range broke down: {price:g} is under the stop {stop:g}; no re-buy until you re-check it"}
    if up is not None and price >= up:
        return {"signal": "break_up", "trigger_price": up, "reason": f"range broke up: {price:g} is over {up:g}; the ceiling no longer holds"}
    if price <= buy:
        return {"signal": "buy", "trigger_price": buy, "reason": f"floor zone: {price:g} is at or under {buy:g} ({where}); stop {stop:g}"}
    return {"signal": "wait", "trigger_price": buy, "reason": f"buys at {buy:,.2f} or lower ({where}); {price:g} now, {(price - buy) / buy:+.1%} from the buy zone"}


def warnings_for(conn, market: str, symbol: str, as_of: dt.date, signal: str) -> list[str]:
    """Results soon (any signal); for a buy, the Evaluator's red / amber checks (falling knife, dilution, ...)."""
    out: list[str] = []
    try:
        ev = events.load_events(conn, market, as_of, as_of + dt.timedelta(days=10))
        ev = ev[(ev["symbol"] == symbol) & (ev["kind"] == "results")] if len(ev) else ev
        if len(ev):
            d = pd.Timestamp(ev["event_date"].min()).date()
            sessions = int(np.busday_count(as_of, d))
            if sessions <= WARN_SESSIONS:
                out.append(f"results on {d:%d %b} ({sessions} sessions): the move can gap either way")
    except Exception:  # noqa: BLE001 - a warning source failing must not hide the signal
        conn.rollback()
    if signal == "buy":
        try:
            from . import evaluator

            r = evaluator.evaluate(conn, market, [symbol], as_of)
            for ch in (r[0]["checks"] if r else []):
                if ch["status"] in ("red", "amber"):
                    out.append(f"Evaluator {ch['status']}: {ch['name']}")
        except Exception:  # noqa: BLE001
            conn.rollback()
    return out


def run_signals(conn, market: str, as_of: dt.date | None = None, notify_fn=None) -> dict:
    """Computes and saves today's zones for the watchlist (once per stock and day; the first save stands)."""
    saved, signals = 0, []
    for w in list_watch(conn, market):
        c = _close(conn, market, w["symbol"], as_of, days=60)
        if len(c) < 2:
            continue
        z = zone(w, c)
        z["warnings"] = warnings_for(conn, market, w["symbol"], z["as_of"], z["signal"])
        cur = conn.execute(
            """INSERT INTO swing_signals (market, symbol, as_of, signal, state, price, ref_price, trigger_price, reason, warnings, params)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb) ON CONFLICT (market, symbol, as_of) DO NOTHING""",
            (market, w["symbol"], z["as_of"], z["signal"], z["state"], z["price"], z["ref_price"], z["trigger_price"], z["reason"],
             json.dumps(z["warnings"]), json.dumps(z["params"])),
        )  # fmt: skip
        saved += cur.rowcount
        z["new"] = _changed(conn, market, w["symbol"], z)
        signals.append(z)
    conn.commit()
    act = [z for z in signals if z["signal"] in ACTS and z.get("new", True)]
    if act and notify_fn:
        notify_fn(message(market, act))
    return {"market": market, "watching": len(signals), "saved": saved, "actions": len(act), "signals": signals}


def _changed(conn, market: str, symbol: str, z: dict) -> bool:
    """A break alert goes out once: not again while the previous saved signal for the stock was the same break."""
    if z["signal"] not in ("break_down", "break_up"):
        return True
    prev = conn.execute("SELECT signal FROM swing_signals WHERE market = %s AND symbol = %s AND as_of < %s ORDER BY as_of DESC LIMIT 1",
                        (market, symbol, z["as_of"])).fetchone()  # fmt: skip
    return prev is None or prev[0] != z["signal"]


def message(market: str, acts: list[dict]) -> str:
    from . import resolver

    lines = [f"Swing desk {market}:"]
    for z in acts:
        d = z.get("decision") or resolver.resolve_swing({"signal": z, "ref_price": z.get("ref_price"), **(z.get("params") or {})})
        lines.append(f"• {z['symbol']} — {d['line']}")
        lines.append(f"   {d['why']}")
    return "\n".join(lines)


def record(conn, market: str | None = None, limit: int = 200) -> list[dict]:
    """Saved signals with what followed (1 / 3 / 5 sessions): a sell zone should be followed by a fall, a buy zone by a rise."""
    q = "SELECT market, symbol, as_of, signal, price, reason, warnings FROM swing_signals WHERE signal IN ('sell','buy','stop','time')"
    params: list = []
    if market:
        q += " AND market = %s"
        params.append(market)
    rows = conn.execute(q + " ORDER BY as_of DESC, symbol LIMIT %s", [*params, limit]).fetchall()
    out = []
    cache: dict = {}
    for m, s, d, sig, price, why, warn in rows:
        key = (m, s)
        if key not in cache:
            cache[key] = _close(conn, m, s, days=120)
        c = cache[key]
        after = c[c.index > pd.Timestamp(d)]
        row = {"market": m, "symbol": s, "as_of": d.isoformat(), "signal": sig, "price": price, "reason": why, "warnings": warn}
        for h in (1, 3, 5):
            row[f"d{h}"] = float(after.iloc[h - 1] / price - 1) if len(after) >= h and price else None
        out.append(row)
    return out
