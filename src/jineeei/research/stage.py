"""How late is this stock? The stage chip (Early / Running / Late) and the entry hint of the Recommended stocks.

Owner's problem (28-30 Oct 2026): picks were bought after a 15-20% run and fell 4-7% in 2-4 sessions. The stage is
read from prices up to the signal close only (point in time), so a frozen list shows what was known then.

  Early    a fresh up-move: a breakout or move day in the last `early_sessions` sessions, a 5-day return of at least
           `early_min_ret5` (0: never a stock that is down on the week) and under `running_ret5`
  Base     no move yet (not late, not started)
  Running  5-day return from `running_ret5` up to `late_ret5`
  Late     5-day return over `late_ret5`, 10-day over `late_ret10`, 2-day RSI over `late_rsi2` (once the 5-day return
           is at least `late_rsi_min_ret5`: a single breakout day always lifts it), or an upper-circuit
           close in the last `late_circuit_sessions` sessions
  Falling  5-day return at or under `falling_ret5`, or 10-day at or under `falling_ret10` (6 Nov 2026: ONTO, AMAT,
           NBIS, SNDK, AXTI were "Early" after a move day while down 14-29% in 5 days)
  Rebound  a stock that is falling (now, or at the previous close) with an up day of at least `rebound_day_ret`, or
           a close back above its `rebound_ma_days`-day average

Thresholds and the hint wording come from config/recommended.toml; an approved config/entry.toml (the Entry timing
study's proposal, phase B) overrides its [stage] and [hint] tables. The stage never changes a rank.
"""

from __future__ import annotations

import datetime as dt
import tomllib

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR

STAGES = ("early", "base", "running", "late", "rebound", "falling")
LABELS = {"early": "Early", "base": "Base", "running": "Running", "late": "Late", "rebound": "Rebound", "falling": "Falling"}
TICK = {"IN": 0.05, "US": 0.01}
HISTORY_DAYS = 70  # calendar days of prices loaded (about 45 sessions)


def load_config(market: str | None = None) -> dict:
    """config/recommended.toml, overlaid with an approved config/entry.toml: its top-level [stage] / [hint] and, for
    `market`, its [IN.stage] / [US.hint] ... tables (the Entry timing study proposes one set per market)."""
    with open(CONFIG_DIR / "recommended.toml", "rb") as f:
        cfg = tomllib.load(f)
    over = CONFIG_DIR / "entry.toml"
    if over.exists():
        with open(over, "rb") as f:
            e = tomllib.load(f)
        if e.get("approved"):
            mk = e.get(market, {}) if market else {}
            for k in ("stage", "hint"):
                cfg[k] = cfg[k] | e.get(k, {}) | (mk.get(k, {}) if isinstance(mk, dict) else {})
            cfg["version"] = f"{cfg['version']}+entry{e.get('version', '')}"
            variant = str(mk.get("variant", "E0")) if isinstance(mk, dict) else "E0"
            cfg["entry_variant"] = variant  # the approved rule, named in the Falling hint (E3 / E7 are advice only)
            if variant.startswith("E1"):  # a limit variant is the approved entry plan; the others are advice only
                cfg["entry_plan"] = {"variant": variant, "limit_below": cfg["hint"]["limit_below"],
                                     "valid_sessions": int(cfg["hint"]["limit_valid_sessions"]), "version": str(e.get("version", ""))}  # fmt: skip
    return cfg


def _rsi2(c: np.ndarray) -> float | None:
    """Wilder 2-day RSI of the last close (the same formula as the Movers features)."""
    if len(c) < 4:
        return None
    r = pd.Series(np.diff(c))
    ag = r.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean().iloc[-1]
    al = (-r).clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean().iloc[-1]
    if not np.isfinite(ag) or not np.isfinite(al):
        return None
    return float(100 * ag / (ag + al)) if ag + al > 0 else 50.0


def metrics(g: pd.DataFrame, market: str, cfg: dict) -> dict | None:
    """Run-up numbers of one stock from its daily bars (sorted by date, last row = the signal close).
    Needs `adj_close`, `close`, `high`. None when there is too little history."""
    s = cfg["stage"]
    g = g.dropna(subset=["adj_close", "close"])
    c = g["adj_close"].to_numpy(dtype=float)
    if len(c) < 12:
        return None
    ret = lambda k: float(c[-1] / c[-1 - k] - 1) if len(c) > k and c[-1 - k] > 0 else None
    ret1 = np.diff(c) / c[:-1]
    n_b = int(s["breakout_days"])
    bo = [i for i in range(max(n_b, 1), len(c)) if c[i] > np.max(c[i - n_b:i])]
    since_bo = int(len(c) - 1 - bo[-1]) if bo else None
    mv = np.flatnonzero(ret1 >= s["move_day_ret"])
    since_mv = int(len(c) - 2 - mv[-1]) if len(mv) else None
    trig = [x for x in (since_bo, since_mv) if x is not None]
    circuit = False
    if market == "IN":
        h, cl = g["high"].to_numpy(dtype=float), g["close"].to_numpy(dtype=float)
        n = int(s["late_circuit_sessions"])
        for i in range(max(len(cl) - n, 1), len(cl)):
            if cl[i - 1] > 0 and cl[i] / cl[i - 1] - 1 >= s["circuit_ret"] and cl[i] >= h[i] * 0.9995:
                circuit = True
    ma20 = float(np.mean(c[-20:])) if len(c) >= 20 else None
    k = int(s["rebound_ma_days"])
    prev = lambda n: float(c[-2] / c[-2 - n] - 1) if len(c) > n + 1 and c[-2 - n] > 0 else None  # the same return at the previous close
    return {"ret5": ret(5), "ret10": ret(10), "ret1": float(ret1[-1]), "ret5_prev": prev(5), "ret10_prev": prev(10),
            "above_ma5": float(c[-1] / np.mean(c[-k:]) - 1), "above_ma20": (float(c[-1] / ma20 - 1) if ma20 else None),
            "since_breakout": since_bo, "since_move": since_mv, "since_trigger": min(trig) if trig else None,
            "rsi2": _rsi2(c), "circuit": circuit, "close": float(g["close"].iloc[-1])}  # fmt: skip


def classify(m: dict, cfg: dict) -> tuple[str, list[str]]:
    """(stage, why) from `metrics`."""
    s = cfg["stage"]
    fall = lambda r5, r10: ((r5 is not None and r5 <= s["falling_ret5"]) or (r10 is not None and r10 <= s["falling_ret10"]))
    falling_now = fall(m["ret5"], m["ret10"])
    in_fall = falling_now or fall(m.get("ret5_prev"), m.get("ret10_prev"))
    why = []
    if m["ret5"] is not None and m["ret5"] > s["late_ret5"]:
        why.append(f"5-day return {m['ret5']:+.0%}")
    if m["ret10"] is not None and m["ret10"] > s["late_ret10"]:
        why.append(f"10-day return {m['ret10']:+.0%}")
    if (m["rsi2"] is not None and m["rsi2"] > s["late_rsi2"] and m["ret5"] is not None
            and m["ret5"] >= s["late_rsi_min_ret5"]):
        why.append(f"2-day RSI {m['rsi2']:.0f}")
    if m["circuit"] and not in_fall:  # a bounce to the day's high out of a fall is a rebound, not a stock that has already run
        why.append(f"upper-circuit close in the last {s['late_circuit_sessions']} sessions")
    if why:
        return "late", why
    if in_fall:
        up_day = m.get("ret1") is not None and m["ret1"] >= s["rebound_day_ret"]
        back = m.get("above_ma5") is not None and m["above_ma5"] > 0
        if up_day or back:
            return "rebound", [("an up day of " + f"{m['ret1']:+.1%}") if up_day else f"close back above its {s['rebound_ma_days']}-day average",
                               "after a fall" if not falling_now else f"still {m['ret5']:+.0%} over 5 days"]
        if falling_now:
            pc = lambda v: "n/a" if v is None else f"{v:+.0%}"
            return "falling", [f"5-day return {pc(m['ret5'])}, 10-day {pc(m['ret10'])}"]
    if m["ret5"] is not None and m["ret5"] >= s["running_ret5"]:
        return "running", [f"5-day return {m['ret5']:+.0%}"]
    if m["since_trigger"] is not None and m["since_trigger"] < s["early_sessions"] and m["ret5"] is not None and m["ret5"] >= s["early_min_ret5"]:
        kind = "breakout" if m["since_breakout"] == m["since_trigger"] else "move day"
        return "early", [f"{kind} {'today' if m['since_trigger'] == 0 else 'yesterday'}"
                         + (f", 5-day return {m['ret5']:+.0%}" if m["ret5"] is not None else "")]
    if m["since_trigger"] is not None and m["since_trigger"] < s["early_sessions"]:
        return "base", ["a move day or breakout, but down on the week: not a fresh up-move"]
    return "base", ["no move yet"]


def _price(x: float, market: str) -> float:
    t = TICK[market]
    return round(round(x / t) * t, 2)


def hint(stage: str, close: float | None, market: str, cfg: dict) -> dict:
    """What to do at the next open, from the last close only: buy at the open, wait for a limit, or skip."""
    h = cfg["hint"]
    # an approved limit plan (entry.toml) replaces "buy at the open" for every stock that is not skipped
    first = "wait" if cfg.get("entry_plan") else "buy_open"
    action = {"early": first, "base": first, "running": h["running"], "late": h["late"], "falling": h["falling"],
              "rebound": h["rebound"]}.get(stage, first)  # fmt: skip
    if action == "knife":  # a falling stock: no buy and no limit (a limit just below a falling price is filled at once)
        rule = {"E3": "E3: the close of T+3", "E7": "E7: the half pullback"}.get(str(cfg.get("entry_variant", ""))[:2])
        return {"action": "knife", "limit": None, "valid_sessions": None,
                "text": "Wait: falling knife" + (f" (approved entry rule {rule})" if rule else "")}  # fmt: skip
    if action == "wait" and close:
        lim = _price(close * (1 - h["limit_below"]), market)
        n = int(h["limit_valid_sessions"])
        return {"action": "wait", "limit": lim, "valid_sessions": n,
                "text": f"Wait: limit {lim:,.2f} ({h['limit_below']:.1%} below the last close), valid {n} sessions"}  # fmt: skip
    if action == "skip":
        return {"action": "skip", "limit": None, "valid_sessions": None, "text": "Skip: it has already run"}
    return {"action": "buy_open", "limit": None, "valid_sessions": None, "text": "Buy at the open"}


def one(g: pd.DataFrame, market: str, cfg: dict) -> dict | None:
    m = metrics(g, market, cfg)
    if m is None:
        return None
    st, why = classify(m, cfg)
    return m | {"stage": st, "label": LABELS[st], "why": why, "hint": hint(st, m["close"], market, cfg)}


def annotate(conn, market: str, as_of: dt.date, symbols: list[str], cfg: dict | None = None) -> dict[str, dict]:
    """{symbol: timing} for the symbols at `as_of`'s close; symbols with too little history are left out."""
    from . import data, paper

    symbols = sorted(set(symbols))
    if not symbols:
        return {}
    cfg = cfg or load_config(market)
    paper.float_numeric(conn)
    px = data.prices(market, as_of - dt.timedelta(days=HISTORY_DAYS), as_of, symbols=symbols, conn=conn)
    if px.empty:
        return {}
    out = {}
    for sym, g in px.sort_values(["symbol", "trade_date"]).groupby("symbol"):
        r = one(g.reset_index(drop=True), market, cfg)
        if r is not None:
            out[sym] = r | {"as_of": as_of.isoformat(), "config": cfg["version"]}
    return out


def compact(t: dict | None) -> dict | None:
    """The part stored with a pick (paper reasons, Trades candidates) so the record can split by stage later."""
    if not t:
        return None
    return {"stage": t["stage"], "ret5": t["ret5"], "ret10": t["ret10"], "rsi2": t["rsi2"], "action": t["hint"]["action"],
            "config": t.get("config")}  # fmt: skip


def line(t: dict | None) -> str:
    """One line for Telegram: 'LATE (5-day return +17%): Skip: it has already run'."""
    if not t:
        return ""
    return f"{t['label'].upper()} ({'; '.join(t['why'])}): {t['hint']['text']}"
