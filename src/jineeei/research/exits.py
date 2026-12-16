"""Exit engine (v0): the nightly sell / hold advice for a position, from daily bars.

Spec: claude/jineeei-trades-spec.md section 7. Every number lives in config/exits.toml (`version`),
and every advice carries the version it was made with. Pure functions on bars, shared by the Trades
page, the plan shadow, existing holdings and the Exit study: nothing here touches the database.

Point in time: `evaluate(ind, i, ...)` reads rows 0..i only (the indicators are causal), so the advice
for the evening of day i never sees later days. The advice is executed at the *next* open.

Day count: the session of the entry is day 1 (a position bought at the open of session S has its
first close on day 1). A holding added "today" at today's close starts on the next session.
"""

from __future__ import annotations

import datetime as dt
import math
import tomllib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR

SOFT_RULES = {
    "t1",
    "exhaustion",
    "dead_money",
    "max_hold",
    "thesis_profit",
}  # a tax hold may delay these, never the others
HARD_RULES = {"red", "stop", "results", "trail", "weak_quarters"}
RULE_NAMES = {
    "red": "Evaluator red / news shock",
    "stop": "Stop",
    "results": "Results coming",
    "trail": "Trailing stop",
    "exhaustion": "Exhaustion",
    "t1": "First target",
    "t1_trail": "First target (small position: trail)",
    "dead_money": "Dead money",
    "max_hold": "Max hold",
    "weak_quarters": "Results worse, quarters in a row",
    "results_supported": "Results coming (supported)",
    "tax_hold": "Hold for long-term tax",
    "thesis_red": "Thesis: Evaluator red / news shock",
    "thesis_incident": "Thesis: incident you noted",
    "thesis_quarters": "Thesis: results worse, quarters in a row",
    "thesis_profit": "Thesis: back in profit",
    "thesis_review": "Thesis: review date",
}


MARKETS = ("IN", "US")
POLICIES = ("v0", "p0", "p_hold")
SESSIONS_PER_MONTH = 21


def _merge(base: dict, over: dict) -> dict:
    """`over` laid on `base`: tables merge key by key, any other value replaces."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def apply_policy(cfg: dict) -> dict:
    """`policy = "p0"`: the fixed +target / -stop / horizon rule, expressed in the engine's own settings (so the nightly
    advice, the Trades page, the shadows and the replay all run it): a flat stop and target, all of the position sold at the
    target, a time cap, and every other rule off. `[p0]` red_exit / results_exit say whether those two stay on.

    `policy = "p_hold"` (hold until profit): no price stop (and no disaster level). All of the position is sold on the first
    close at or over entry x (1 + gain), or over the v0 first target when that is lower; otherwise after the maximum hold
    (`months`). The guard stays on: Evaluator red / news shock (`red_exit`) and two weak quarters in a row (`weak_quarters_exit`,
    needs the quarters in the advice context). Results days are held through unless `results_exit`."""
    if cfg.get("policy") == "p_hold":
        h = cfg["p_hold"]
        lv, r = cfg["levels"], cfg["rules"]
        lv["no_stop"] = True
        lv["t1_gain"] = float(h["gain"])
        lv["t1_use_v0"] = bool(h.get("use_v0_target", True))
        r.update(
            red_exit=bool(h.get("red_exit", True)), stop_exit=False, results_exit=bool(h.get("results_exit", False)),
            trail_exit=False, exhaustion_exit=False, t1_exit=True, t1_sell=1.0, breakeven=False, dead_money_exit=False,
            max_hold_exit=True, max_hold_sessions=int(h["months"]) * int(h.get("sessions_per_month", SESSIONS_PER_MONTH)),
            weak_quarters_exit=bool(h.get("weak_quarters_exit", True)),
        )  # fmt: skip
        return cfg
    p = cfg["p0"]
    lv, r = cfg["levels"], cfg["rules"]
    lv["stop_min"] = lv["stop_max"] = float(p["stop"])
    lv["t1_min"] = lv["t1_max"] = float(p["target"])
    r.update(
        red_exit=bool(p.get("red_exit", False)), stop_exit=True, results_exit=bool(p.get("results_exit", False)),
        trail_exit=False, exhaustion_exit=False, t1_exit=True, t1_sell=1.0, breakeven=False, dead_money_exit=False,
        max_hold_exit=True, max_hold_sessions=int(p["horizon"]),
    )  # fmt: skip
    return cfg


def risk_check_ids(cfg: dict | None = None) -> set[str]:
    """Evaluator checks that may turn the exit advice red (config/exits.toml [red] risk_checks): risks of owning the stock."""
    cfg = cfg or load_config()
    return set(cfg.get("red", {}).get("risk_checks") or [])


def split_checks(checks: list[dict] | None, cfg: dict | None = None) -> dict:
    """Splits an Evaluator result's checks for the exit advice: `risk_red` (red checks that are risks of owning the stock; they can
    advise a sale) and `entry_info` (red or amber checks about the entry, such as G1 'source tested' or E2-E4; shown as information
    on the card, never a sale)."""
    ids = risk_check_ids(cfg)
    checks = checks or []
    return {"risk_red": [c for c in checks if c.get("status") == "red" and c.get("id") in ids],
            "entry_info": [c for c in checks if c.get("status") in ("red", "amber") and c.get("id") not in ids]}  # fmt: skip


def risk_verdict(ev: dict | None, cfg: dict | None = None) -> str | None:
    """The Evaluator verdict as the exit advice reads it: red only for a risk check. An evaluation without stored checks keeps its
    own verdict."""
    if not ev:
        return None
    v, checks = ev.get("verdict"), ev.get("checks") or []
    if v != "red" or not checks:
        return v
    return "red" if split_checks(checks, cfg)["risk_red"] else "amber"


def load_config(path=None, market: str | None = None, *, policy: bool = True, as_policy: str | None = None) -> dict:
    """The exit rules. The shared sections are the defaults; a `[IN]` / `[US]` table (with sub-tables such as `[IN.rules]`)
    overrides them for that market, and so does a market `version`. `market=None` reads the shared defaults only.
    The result has `policy` ("v0" engine, "p0" fixed rule or "p_hold" hold until profit) and `market`; `policy=False` leaves a
    "p0" / "p_hold" market on its v0 numbers (the Exit study compares them with it). `as_policy` runs the market's numbers under
    another policy (the p_hold shadow replays a v0 market as p_hold)."""
    with open(path or CONFIG_DIR / "exits.toml", "rb") as f:
        raw = tomllib.load(f)
    tables = {m: raw.pop(m, {}) for m in MARKETS}
    cfg = _merge(raw, tables.get(market) or {}) if market else raw
    cfg["market"] = market
    cfg["policy"] = as_policy or cfg.get("policy", "v0")
    if cfg["policy"] not in POLICIES:
        raise ValueError(f"exits.toml: policy must be one of {POLICIES}, not {cfg['policy']!r}")
    if policy and cfg["policy"] != "v0":
        apply_policy(cfg)
    return cfg


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# ----------------------------------------------------------------------------- indicators
def indicators(bars: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """`bars`: index = session dates (ascending), columns open, high, low, close, volume.
    Adds atr, atr_pct, m (one normal month), rsi, vol_ratio, close_pos. All use data up to each row only."""
    c = cfg["indicators"]
    d = bars[["open", "high", "low", "close", "volume"]].astype(float).copy()
    prev = d["close"].shift(1)
    tr = pd.concat(
        [d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1
    ).max(axis=1)
    tr.iloc[0] = d["high"].iloc[0] - d["low"].iloc[0]
    d["atr"] = tr.rolling(c["atr_days"], min_periods=c["atr_days"]).mean()
    d["atr_pct"] = d["atr"] / d["close"]
    ret = d["close"].pct_change()
    d["m"] = ret.rolling(
        c["month_lookback"], min_periods=max(20, c["month_lookback"] // 2)
    ).std() * math.sqrt(c["month_days"])
    delta = d["close"].diff()
    up = (
        delta.clip(lower=0)
        .ewm(alpha=1 / c["rsi_days"], adjust=False, min_periods=c["rsi_days"])
        .mean()
    )
    dn = (
        (-delta.clip(upper=0))
        .ewm(alpha=1 / c["rsi_days"], adjust=False, min_periods=c["rsi_days"])
        .mean()
    )
    d["rsi"] = np.where(
        dn > 0, 100 - 100 / (1 + up / dn.where(dn > 0)), np.where(up > 0, 100.0, np.nan)
    )
    avg_vol = d["volume"].rolling(c["volume_days"], min_periods=c["volume_days"]).mean().shift(1)
    d["vol_ratio"] = d["volume"] / avg_vol
    rng = d["high"] - d["low"]
    d["close_pos"] = np.where(rng > 0, (d["close"] - d["low"]) / rng.where(rng > 0), 0.5)
    return d


def make_levels(ind: pd.DataFrame, i: int, entry: float, cfg: dict) -> dict:
    """Levels frozen at entry, from the indicators of row `i` (the last close before the entry, or
    the close of the day a holding was added)."""
    lv = cfg["levels"]
    atr_pct, m = float(ind["atr_pct"].iloc[i]), float(ind["m"].iloc[i])
    stop_pct = (
        clamp(lv["stop_atr_mult"] * atr_pct, lv["stop_min"], lv["stop_max"])
        if math.isfinite(atr_pct)
        else lv["stop_max"]
    )
    t1_pct = clamp(m, lv["t1_min"], lv["t1_max"]) if math.isfinite(m) else lv["t1_min"]
    if lv.get("t1_gain") is not None:  # p_hold: the sell level is entry x (1 + gain), or the v0 first target when that is lower
        t1_pct = min(t1_pct, float(lv["t1_gain"])) if lv.get("t1_use_v0", True) else float(lv["t1_gain"])
    no_stop = bool(lv.get("no_stop"))  # p_hold: no price stop, so no stop level and no disaster level
    return {
        "stop": None if no_stop else round(entry * (1 - stop_pct), 4),
        "t1": round(entry * (1 + t1_pct), 4),
        "disaster": None if no_stop else round(entry * (1 - lv["disaster"]), 4),
        "stop_pct": None if no_stop else stop_pct,
        "t1_pct": t1_pct,
        "atr_pct": atr_pct if math.isfinite(atr_pct) else None,
        "m": m if math.isfinite(m) else None,
        "entry": entry,
    }


@dataclass
class Position:
    """What the engine needs to know about one open position."""

    entry: float  # average buy price (for a holding: the close on the day it was added)
    start_i: int  # indicator row of day 1 of the hold
    qty: float  # quantity open now
    levels: dict  # from make_levels (frozen)
    market: str = "IN"
    t1_advised: bool = False  # the first-target sell was already advised
    exhaustion_advised: bool = False
    meta: dict = field(default_factory=dict)


def _trail_series(ind: pd.DataFrame, start_i: int, i: int, mult: float) -> np.ndarray:
    close = ind["close"].to_numpy()[start_i : i + 1]
    atr = ind["atr"].to_numpy()[start_i : i + 1]
    raw = np.maximum.accumulate(close) - mult * atr
    out = np.full(len(raw), np.nan)
    best = -np.inf
    for k, v in enumerate(raw):
        if np.isfinite(v):
            best = max(best, v)  # the trail only moves up
            out[k] = best
    return out


def state(ind: pd.DataFrame, i: int, pos: Position, cfg: dict) -> dict:
    """The ladder on the evening of row `i`: effective stop, T1, trail, disaster, best close, day number."""
    r, lv = cfg["rules"], pos.levels
    closes = ind["close"].to_numpy()[pos.start_i : i + 1]
    t1_hit = bool(len(closes) and (closes >= lv["t1"]).any())
    stop = lv["stop"]
    if stop is not None and r["breakeven"] and t1_hit:
        stop = max(stop, pos.entry)
    trail = None
    if t1_hit and len(closes):
        t = _trail_series(ind, pos.start_i, i, r["trail_atr_mult"])[-1]
        trail = float(t) if np.isfinite(t) else None
    return {
        "stop": None if stop is None else float(stop), "t1": lv["t1"], "trail": trail, "disaster": lv["disaster"], "entry": pos.entry,
        "t1_hit": t1_hit, "best_close": float(closes.max()) if len(closes) else None,
        "day": i - pos.start_i + 1, "close": float(ind["close"].iloc[i]),
    }  # fmt: skip


def split_qty(
    frac: float, qty: float, price: float, market: str, cfg: dict
) -> tuple[float, float, str | None]:
    """How much to sell for a wish of `frac` of what is left: (qty, effective fraction, note).
    A partial sell is allowed only when the position is big enough, otherwise it becomes a full sell."""
    if frac >= 1 or qty <= 0:
        return qty, 1.0, None
    p, value = cfg["partial"], qty * price
    if market == "IN":
        ok = value >= p["in_min_value"] and qty >= p["in_min_qty"]
        sell = math.floor(qty * frac)
        if not ok or sell < 1 or sell >= qty:
            return qty, 1.0, "too small to split: costs"
        return float(sell), sell / qty, None
    if value < p["us_min_value"]:
        return qty, 1.0, "too small to split: costs"
    sell = round(qty * frac, 4)
    if sell <= 0 or sell >= qty:
        return qty, 1.0, "too small to split: costs"
    return sell, sell / qty, None


def _next_sessions(d: pd.Timestamp, n: int, ctx: dict) -> list[pd.Timestamp]:
    got = ctx.get("next_sessions")
    if got:
        return [pd.Timestamp(x).normalize() for x in got][:n]
    return list(pd.bdate_range(d + pd.Timedelta(days=1), periods=n))


def _money(v: float, market: str) -> str:
    return f"₹{v:,.2f}" if market == "IN" else f"${v:,.2f}"


def evaluate(ind: pd.DataFrame, i: int, pos: Position, ctx: dict | None, cfg: dict) -> dict | None:
    """Advice for the evening of row `i`, or None. The first rule that fires wins (priority order of the spec).

    ctx (all optional): verdict ('red'/'amber'/'green'), news_shock (bool), reason (text for a red),
    results_dates (dates of announced results), results_supported (bool: H1/H2 support),
    next_sessions (the next session dates; defaults to weekdays)."""
    ctx = ctx or {}
    r = cfg["rules"]
    st = state(ind, i, pos, cfg)
    close, entry, qty, mk = st["close"], pos.entry, pos.qty, pos.market
    if qty <= 0:
        return None
    day = pd.Timestamp(ind.index[i]).normalize()
    notes: list[str] = []

    def sell(rule: str, frac: float, why: str) -> dict:
        q, eff, note = split_qty(frac, qty, close, mk, cfg)
        text = why + (f" ({note})" if note else "")
        if notes:
            text += " " + " ".join(notes)
        pct = "100%" if eff >= 1 else f"{eff * 100:.0f}%"
        return {
            "rule": rule, "name": RULE_NAMES[rule], "action": "sell", "frac": eff, "qty": q, "close": close,
            "reason": text, "headline": f"Sell {pct}: {q:g} at the next open", "soft": rule in SOFT_RULES,
            "state": st, "version": cfg["version"], "policy": cfg.get("policy", "v0"), "day": day.date().isoformat(),
            "partial_note": note,
        }  # fmt: skip

    # 1. Evaluator red or news shock
    if r["red_exit"] and (ctx.get("verdict") == "red" or ctx.get("news_shock")):
        what = "news shock (C1)" if ctx.get("news_shock") else "Evaluator verdict red"
        return sell(
            "red", 1.0, f"{what}: {ctx.get('reason') or 'a serious warning on this stock'}."
        )
    # 1b. p_hold guard: results worse two quarters in a row (the thesis behind the hold is gone)
    if r.get("weak_quarters_exit") and ctx.get("weak_quarters"):
        return sell("weak_quarters", 1.0, f"Results worse two quarters in a row: {ctx.get('weak_reason') or 'revenue and profit both down on a year earlier'}.")
    # 2. stop
    if r["stop_exit"] and st["stop"] is not None and close <= st["stop"]:
        be = st["t1_hit"] and r["breakeven"] and st["stop"] >= entry
        return sell("stop", 1.0, f"Closed at {_money(close, mk)}, "
                    f"{'back at the breakeven stop' if be else 'under the stop'} {_money(st['stop'], mk)}.")  # fmt: skip
    # 3. results soon (a supported stock holds, with a warning, unless a lower rule sells)
    held_notice = None
    if r["results_exit"]:
        soon = _next_sessions(day, r["results_sessions"], ctx)
        due = sorted(
            d
            for d in (pd.Timestamp(x).normalize() for x in ctx.get("results_dates") or [])
            if d in soon
        )
        if due:
            when = due[0].date().isoformat()
            if ctx.get("results_supported") and r["results_support_hold"]:
                held_notice = f"Results on {when}: held because Strong results / Strong nowcast supports it. Risk: a miss can gap the price."
                notes.append(f"(Results on {when}, held as supported.)")
            else:
                return sell(
                    "results",
                    1.0,
                    f"Results expected on {when}: a gap either way is a coin flip; sell before.",
                )
    # 4. trailing stop (after T1)
    if r["trail_exit"] and st["t1_hit"] and st["trail"] is not None and close <= st["trail"]:
        return sell("trail", 1.0, f"Closed at {_money(close, mk)}, under the trailing stop {_money(st['trail'], mk)} "
                    f"(highest close {_money(st['best_close'], mk)}).")  # fmt: skip
    # 5. exhaustion
    if (
        r["exhaustion_exit"]
        and not pos.exhaustion_advised
        and close >= entry * (1 + r["exhaustion_gain"])
    ):
        row = ind.iloc[i]
        vol_blow = (
            np.isfinite(row["vol_ratio"])
            and row["vol_ratio"] >= r["exhaustion_volume"]
            and row["close_pos"] <= r["exhaustion_close_pos"]
        )
        hot = np.isfinite(row["rsi"]) and row["rsi"] > r["exhaustion_rsi"]
        if vol_blow or hot:
            why = (f"Heavy volume ({row['vol_ratio']:.1f}x) and a weak close" if vol_blow
                   else f"RSI {row['rsi']:.0f} is overheated")  # fmt: skip
            return sell(
                "exhaustion",
                r["exhaustion_sell"],
                f"Up {(close / entry - 1) * 100:.0f}% since buying and {why}: take some off.",
            )
    # 6. first target
    if r["t1_exit"] and not pos.t1_advised and st["t1_hit"] and close >= pos.levels["t1"]:
        _, _, small = split_qty(r["t1_sell"], qty, close, mk, cfg)
        if small and cfg["partial"].get("small_t1", "trail") == "trail":
            # too small to split without the costs eating the gain: keep all of it, stop at the buy price, trail as for the second half
            stop_bit = f" The stop is now your buy price {_money(max(entry, st['stop'] or entry), mk)}." if r["breakeven"] else ""
            trail_bit = f" The trailing stop ({_money(st['trail'], mk)}) follows the highest close and only rises." if st["trail"] is not None else ""
            return {
                "rule": "t1_trail", "name": RULE_NAMES["t1_trail"], "action": "hold", "frac": 0.0, "qty": 0.0, "close": close,
                "reason": f"Closed at {_money(close, mk)}, past the first target {_money(pos.levels['t1'], mk)}. The position is too small to split "
                          f"without costs eating the gain, so keep all of it.{stop_bit}{trail_bit}",
                "headline": "Past the first target: keep all, stop at your buy price, trail the rest", "soft": False, "warning": False,
                "state": st, "version": cfg["version"], "policy": cfg.get("policy", "v0"), "day": day.date().isoformat(), "partial_note": small,
            }  # fmt: skip
        be = " The stop then moves up to your buy price." if r["breakeven"] else ""
        return sell(
            "t1",
            r["t1_sell"],
            f"Closed at {_money(close, mk)}, past the first target {_money(pos.levels['t1'], mk)}.{be}",
        )
    # 7. dead money
    if (
        r["dead_money_exit"]
        and st["day"] >= r["dead_money_sessions"]
        and not st["t1_hit"]
        and close < entry * (1 + r["dead_money_gain"])
    ):
        return sell("dead_money", 1.0, f"Day {st['day']} and still under +{r['dead_money_gain'] * 100:.0f}% (now "
                    f"{(close / entry - 1) * 100:+.1f}%): the money is tied up for nothing.")  # fmt: skip
    # 8. max hold
    if r["max_hold_exit"] and st["day"] >= r["max_hold_sessions"] and not st["t1_hit"]:
        return sell(
            "max_hold",
            1.0,
            f"Day {st['day']}: the longest this plan holds a stock that never reached its sell level."
            if cfg.get("policy") == "p_hold" else f"Day {st['day']}: the longest this plan holds a stock that never reached its first target.",
        )
    if held_notice:
        return {
            "rule": "results_supported", "name": RULE_NAMES["results_supported"], "action": "hold", "frac": 0.0, "qty": 0.0,
            "close": close, "reason": held_notice, "headline": "Hold through results (supported)", "soft": False,
            "warning": True, "state": st, "version": cfg["version"], "policy": cfg.get("policy", "v0"), "day": day.date().isoformat(), "partial_note": None,
        }  # fmt: skip
    return None


def mark_advised(pos: Position, advice: dict | None) -> None:
    """Remember which once-per-trade advice has been given."""
    if advice and advice.get("rule") == "t1_trail":  # a hold advice: the small position keeps running, once
        pos.t1_advised = True
    elif advice and advice.get("action") == "sell":
        if advice["rule"] == "t1":
            pos.t1_advised = True
        elif advice["rule"] == "exhaustion":
            pos.exhaustion_advised = True


# ----------------------------------------------------------------------------- existing holdings
def holding_position(
    ind: pd.DataFrame, added_i: int, qty: float, cfg: dict, market: str = "IN"
) -> Position:
    """An existing holding is planned *from the day it was added*, as if bought at that day's close:
    levels and the hold count start there, not at the average price (which is shown only as context)."""
    entry = float(ind["close"].iloc[added_i])
    return Position(entry=entry, start_i=added_i + 1, qty=qty, levels=make_levels(ind, added_i, entry, cfg),
                    market=market, meta={"basis": "close"})  # fmt: skip


def add_years(d: dt.date, years: int = 1) -> dt.date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 February
        return d.replace(year=d.year + years, day=28)


def tax_adjust(advice: dict | None, *, buy_date: dt.date | None, avg_price: float, today: dt.date, cfg: dict,
               market: str = "IN") -> dict | None:  # fmt: skip
    """India only. A *soft* sell of a short-term holding in profit, a few days short of long-term status,
    becomes "hold until <date>; saves about X tax". Hard sells (stop, red, news, results, trail) are never delayed."""
    t = cfg["tax"]
    if not (
        t["enabled"]
        and market == "IN"
        and advice
        and advice["action"] == "sell"
        and advice["rule"] in SOFT_RULES
        and buy_date
    ):
        return advice
    lt_date = buy_date + dt.timedelta(days=t["long_term_days"])
    days_left = (lt_date - today).days
    gain = (advice["close"] - avg_price) * advice["qty"]
    if days_left <= 0 or days_left > t["hold_window_days"] or gain <= 0:
        return advice
    saving = gain * t["short_rate"] - max(0.0, gain - t["exemption_available"]) * t["long_rate"]
    saving = max(0.0, saving)
    return advice | {
        "rule": "tax_hold", "name": RULE_NAMES["tax_hold"], "action": "hold", "frac": 0.0, "hold_until": lt_date.isoformat(),
        "headline": f"Hold until {lt_date.isoformat()} ({days_left} days)", "tax_saving": round(saving, 2),
        "soft_reason": advice["reason"], "soft_rule": advice["rule"],
        "reason": f"Hold until {lt_date.isoformat()} ({days_left} days): saves about ₹{saving:,.0f} tax. "
                  f"The plan said: {advice['reason']}",
    }  # fmt: skip


# ----------------------------------------------------------------------------- replay (plan shadow, Exit study)
def qty_for(capital: float, price: float, market: str) -> float:
    if not price or price <= 0:
        return 0.0
    return float(math.floor(capital / price)) if market == "IN" else round(capital / price, 4)


def replay(ind: pd.DataFrame, signal_i: int, cfg: dict, *, market: str = "IN", capital: float = 5000.0,
           ctx_fn=None, cost_fn=None, entry_price: float | None = None) -> dict | None:  # fmt: skip
    """Follow the engine exactly on past bars, as if the advice were done every time at the next open.

    Signal on the close of row `signal_i`; bought at the next open (or `entry_price`). Each evening runs
    `evaluate`; a sell is filled at the following open. `cost_fn(side, qty, price, new_sell_day)` returns
    the fee of a fill (None = free). A position still open at the last bar is marked at that close.
    Returns None when the stock can't be bought (no next bar, or one share costs more than `capital`)."""
    n = len(ind)
    if signal_i + 1 >= n:
        return None
    opens, closes = ind["open"].to_numpy(), ind["close"].to_numpy()
    entry = float(entry_price if entry_price is not None else opens[signal_i + 1])
    qty0 = qty_for(capital, entry, market)
    if qty0 <= 0 or not math.isfinite(entry):
        return None
    pos = Position(
        entry=entry,
        start_i=signal_i + 1,
        qty=qty0,
        levels=make_levels(ind, signal_i, entry, cfg),
        market=market,
    )
    fills = [{"i": signal_i + 1, "side": "buy", "qty": qty0, "price": entry}]
    fee_in = cost_fn("buy", qty0, entry, False) if cost_fn else 0.0
    fees = [fee_in]
    events: list[dict] = []
    best = entry
    last_sell_i = None
    pending = None
    for i in range(pos.start_i, n):
        best = max(best, closes[i])
        adv = evaluate(ind, i, pos, ctx_fn(ind.index[i]) if ctx_fn else None, cfg)
        if adv is None:
            continue
        events.append(
            {
                "i": i,
                "rule": adv["rule"],
                "action": adv["action"],
                "frac": adv["frac"],
                "qty": adv["qty"],
            }
        )
        mark_advised(pos, adv)
        if adv["action"] != "sell":
            continue
        if i + 1 >= n:
            pending = adv  # advised on the last bar: not executed yet
            break
        px = float(opens[i + 1])
        fills.append(
            {"i": i + 1, "side": "sell", "qty": adv["qty"], "price": px, "rule": adv["rule"]}
        )
        fees.append(cost_fn("sell", adv["qty"], px, last_sell_i != i + 1) if cost_fn else 0.0)
        last_sell_i = i + 1
        pos.qty = round(pos.qty - adv["qty"], 6)
        if pos.qty <= 1e-9:
            pos.qty = 0.0
            break
    closed = pos.qty <= 0
    sold = sum(f["qty"] * f["price"] for f in fills if f["side"] == "sell")
    mark_value = 0.0 if closed else pos.qty * float(closes[-1])
    cost_basis = qty0 * entry + fees[0]
    proceeds = sold + mark_value - sum(fees[1:])
    exit_i = fills[-1]["i"] if closed else n - 1
    return {
        "entry": entry, "qty": qty0, "entry_i": signal_i + 1, "exit_i": exit_i, "closed": closed,
        "days": exit_i - (signal_i + 1) + 1, "fills": fills, "fees": float(sum(fees)), "events": events,
        "ret_gross": (sold + mark_value) / (qty0 * entry) - 1, "ret": proceeds / cost_basis - 1,
        "best_close": float(best), "open_qty": pos.qty, "pending": pending, "levels": pos.levels,
        "last_close": float(closes[-1]),
    }  # fmt: skip
