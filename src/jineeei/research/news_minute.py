"""News catalysts, intraday part 2: minute-bar RULES on a catalyst stock's day 1 (IN; advice / research only).

Bars come from `bars_1m` (Groww): the day-1 watchlist's bars as `groww-bars` runs, and `sync_day1_bars` (`jineeei news-minute-sync`) fetches
every catalyst stock's day-1 candles over the history Groww allows (from 2020), plus a random liquid control on the same days. Rules, all long, one trade per stock and day, IST session 09:15 - 15:30:

  open        buy the first bar's open, sell at 15:15 (the close of the 15:14 bar). The comparison for every other rule.
  orb15/30    opening-range breakout: the range is the high and low of the first 15 / 30 minutes. NO signal before the range is complete: only
              bars after it can trigger. Entry when a bar trades above the range high, at max(range high, that bar's open). Stop at the range
              low. Exit at the stop, at +X% (X = 2 / 3 / 5%) or at 15:15 ("time" = no target). When a bar touches both the stop and the target
              the stop counts first (the worse case); a bar that opens through a level fills at its open.
  vwap        VWAP hold: after `vwap_after` minutes, the first bar that CLOSES above the day's running VWAP and above the day's open is the signal;
              buy the NEXT bar's open; sell at the open after a bar closes below the VWAP, else at 15:15.

All returns are after the intraday round trip (`costs.intraday_pct`). Per rule: trades (a day without a trigger is no trade), average after costs,
median, hit rate, worst 5%, and the PAIRED difference to buying the open on the same days with a bootstrap interval. Luck band: the same rule on
random other stocks' bars the same day (control pool: at least `min_pool` other stocks with a full day of bars; fewer = no band, no verdict).
Fit / check by publish time (60/40); no verdict below `min_events` catalyst days with bars.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict

import numpy as np
import pandas as pd

from . import news_study as ns
from .news_extract import load_config
from .news_intraday import cost_of

try:
    from zoneinfo import ZoneInfo

    IST = ZoneInfo("Asia/Kolkata")
except Exception:  # noqa: BLE001
    IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OPEN_MIN = 9 * 60 + 15  # minutes after midnight
CLOSE_MIN = 15 * 60 + 30


def minute_cfg(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    return cfg.get("minute") or {"ranges": [15, 30], "targets": [0.02, 0.03, 0.05], "exit_time": "15:15", "vwap_after": 15, "min_events": 30,
                                 "min_pool": 5, "boot": 1000, "bar_minutes": 1}  # fmt: skip


def exit_minute(mc: dict) -> int:
    h, m = (int(x) for x in str(mc["exit_time"]).split(":"))
    return h * 60 + m - OPEN_MIN


def rule_names(mc: dict) -> list[str]:
    out = ["open"]
    for r in mc["ranges"]:
        out += [f"orb{r}_time"] + [f"orb{r}_{round(t * 100)}" for t in mc["targets"]]
    return [*out, "vwap"]


def rule_label(name: str) -> str:
    if name == "open":
        return "buy the open, sell at 15:15 (comparison)"
    if name == "vwap":
        return "VWAP hold: buy after a close above VWAP and the open, sell on a close below VWAP or at 15:15"
    head, _, tail = name.partition("_")
    r = head.removeprefix("orb")
    return f"opening range {r} min break, stop at the range low, " + ("exit at 15:15" if tail == "time" else f"exit at +{tail}% or 15:15")


# ----------------------------------------------------------------------------- one day of bars
class Day:
    """One stock-day: minute offsets (start of each bar, from 09:15), OHLC, volume. Bars of `bar` minutes (1-minute bars are aggregated for 5)."""

    def __init__(self, m, o, h, low, c, v, bar: int = 1):
        self.m, self.o, self.h, self.l, self.c, self.v, self.bar = m, o, h, low, c, v, bar

    def __len__(self):
        return len(self.m)


def to_day(df: pd.DataFrame, bar: int = 1) -> Day | None:
    """From rows (ts, open, high, low, close, volume) of one stock and one IST day. Bars outside 09:15-15:30 are dropped."""
    if df.empty:
        return None
    ts = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(IST)
    m = (ts.dt.hour * 60 + ts.dt.minute - OPEN_MIN).to_numpy()
    keep = (m >= 0) & (m < CLOSE_MIN - OPEN_MIN)
    d = df.loc[keep].assign(m=m[keep]).sort_values("m").drop_duplicates("m", keep="last")
    if d.empty:
        return None
    if bar > 1:
        d["g"] = (d["m"] // bar) * bar
        vol = d["volume"].fillna(0)
        d = (d.assign(volume=vol).groupby("g").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                                                  volume=("volume", "sum")).reset_index().rename(columns={"g": "m"}))  # fmt: skip
    vol = d["volume"].astype(float).to_numpy() if "volume" in d else np.zeros(len(d))
    return Day(d["m"].to_numpy(), d["open"].to_numpy(float), d["high"].to_numpy(float), d["low"].to_numpy(float), d["close"].to_numpy(float),
               np.nan_to_num(vol), bar)  # fmt: skip


def usable(day: Day | None, mc: dict) -> bool:
    """A full enough day: starts at the open and covers up to the exit."""
    if day is None or len(day) == 0:
        return False
    ex = exit_minute(mc)
    full = ex / day.bar
    in_window = (day.m + day.bar <= ex).sum()
    return bool(day.m[0] < day.bar * 2 and in_window >= 0.8 * full and (day.m + day.bar <= ex).any())


def last_index(day: Day, ex: int) -> int:
    return int(np.flatnonzero(day.m + day.bar <= ex)[-1])


# ----------------------------------------------------------------------------- the rules (gross returns; None = no trade)
def run_open(day: Day, ex: int) -> float | None:
    L = last_index(day, ex)
    return float(day.c[L] / day.o[0] - 1) if day.o[0] > 0 else None


def run_orb(day: Day, ex: int, rng_min: int, target: float | None) -> dict | None:
    """Opening-range breakout. Returns {ret, entry, stop, exit, reason, idx} or None. The range uses only bars that END within `rng_min` minutes."""
    L = last_index(day, ex)
    in_range = day.m + day.bar <= rng_min
    if not in_range.any():
        return None
    n = int(in_range.sum())
    rh, rl = float(day.h[:n].max()), float(day.l[:n].min())
    if n > L:
        return None
    sig = np.flatnonzero(day.h[n : L + 1] > rh)
    if not len(sig):
        return None
    j = n + int(sig[0])
    entry = max(rh, float(day.o[j]))
    stop = rl
    if not stop < entry:
        return None
    tgt = entry * (1 + target) if target else None
    # the entry bar: the stop counts first when the bar also reaches it
    if day.l[j] <= stop:
        return {"ret": stop / entry - 1, "entry": entry, "stop": stop, "exit": stop, "reason": "stop", "idx": j, "range_high": rh, "range_low": rl}
    if tgt is not None and day.h[j] >= tgt:
        return {"ret": tgt / entry - 1, "entry": entry, "stop": stop, "exit": tgt, "reason": "target", "idx": j, "range_high": rh, "range_low": rl}
    for k in range(j + 1, L + 1):
        if day.o[k] <= stop:
            px, why = float(day.o[k]), "stop"
        elif day.l[k] <= stop:
            px, why = stop, "stop"
        elif tgt is not None and day.o[k] >= tgt:
            px, why = float(day.o[k]), "target"
        elif tgt is not None and day.h[k] >= tgt:
            px, why = tgt, "target"
        else:
            continue
        return {"ret": px / entry - 1, "entry": entry, "stop": stop, "exit": px, "reason": why, "idx": k, "range_high": rh, "range_low": rl}
    return {"ret": float(day.c[L]) / entry - 1, "entry": entry, "stop": stop, "exit": float(day.c[L]), "reason": "time", "idx": L,
            "range_high": rh, "range_low": rl}  # fmt: skip


def vwap_series(day: Day) -> np.ndarray:
    typ = (day.h + day.l + day.c) / 3
    w = day.v if day.v.sum() > 0 else np.ones(len(day))
    cw = np.cumsum(w)
    return np.cumsum(typ * w) / np.where(cw > 0, cw, 1)


def run_vwap(day: Day, ex: int, after: int) -> dict | None:
    L = last_index(day, ex)
    vw = vwap_series(day)
    first = np.flatnonzero((day.m + day.bar >= after) & (day.c > vw) & (day.c > day.o[0]))
    first = first[first < L]  # the entry is the NEXT bar's open, which must exist inside the window
    if not len(first):
        return None
    j = int(first[0]) + 1
    entry = float(day.o[j])
    for k in range(j, L + 1):
        if day.c[k] < vw[k]:
            if k + 1 <= L:
                return {"ret": float(day.o[k + 1]) / entry - 1, "entry": entry, "exit": float(day.o[k + 1]), "reason": "fade", "idx": k + 1}
            break
    return {"ret": float(day.c[L]) / entry - 1, "entry": entry, "exit": float(day.c[L]), "reason": "time", "idx": L}


def run_rule(day: Day, name: str, mc: dict) -> float | None:
    ex = exit_minute(mc)
    if name == "open":
        return run_open(day, ex)
    if name == "vwap":
        r = run_vwap(day, ex, int(mc["vwap_after"]))
    else:
        head, _, tail = name.partition("_")
        r = run_orb(day, ex, int(head.removeprefix("orb")), None if tail == "time" else int(tail) / 100)
    return None if r is None else float(r["ret"])


def all_rules(day: Day, names: list[str], mc: dict, cost: float) -> dict[str, float]:
    """{rule: return after costs} for the rules that traded on this day."""
    out = {}
    for nm in names:
        r = run_rule(day, nm, mc)
        if r is not None and np.isfinite(r):
            out[nm] = float(np.clip(r - cost, -0.95, 3.0))
    return out


# ----------------------------------------------------------------------------- loading
def load_days(conn, market: str, days: list[dt.date], bar: int = 1) -> dict[dt.date, dict[str, Day]]:
    """{day: {symbol: Day}} for every stock with bars on those IST days."""
    out: dict[dt.date, dict[str, Day]] = defaultdict(dict)
    if not days:
        return out
    rows = conn.execute(
        """SELECT symbol, ts, open, high, low, close, volume, (ts AT TIME ZONE 'Asia/Kolkata')::date AS d FROM bars_1m
           WHERE market = %s AND (ts AT TIME ZONE 'Asia/Kolkata')::date = ANY(%s) ORDER BY symbol, ts""", (market, sorted(set(days)))).fetchall()  # fmt: skip
    if not rows:
        return out
    df = pd.DataFrame(rows, columns=["symbol", "ts", "open", "high", "low", "close", "volume", "d"])
    for (sym, d), g in df.groupby(["symbol", "d"], sort=False):
        day = to_day(g, bar)
        if day is not None:
            out[d][sym] = day
    return out


def catalyst_days(conn, market: str, model: str | None = None) -> pd.DataFrame:
    """One row per (symbol, day 1, type): published_at, type, bucket, timing. Same events as the gap study before the price filter."""
    cfg = load_config()
    model = model or cfg["extract"]["model"]
    rows = conn.execute(
        """SELECT symbol, published_at, first_session, type, bucket, release_timing, amount FROM news_catalyst_items
           WHERE market = %s AND model = %s AND first_session IS NOT NULL AND direction IS DISTINCT FROM -1 ORDER BY published_at""",
        (market, model)).fetchall()  # fmt: skip
    df = pd.DataFrame(rows, columns=["symbol", "published_at", "day", "type", "bucket", "timing", "amount"])
    if df.empty:
        return df
    df["bucket"] = df["bucket"].fillna("unsized")
    df["_a"] = pd.to_numeric(df["amount"], errors="coerce").fillna(-1.0)
    df["_b"] = df["bucket"].map(lambda b: ns.RANK.get(b, -1))
    df = df.sort_values(["_b", "_a"], ascending=False).drop_duplicates(["symbol", "day", "type"]).drop(columns=["_a", "_b", "amount"])
    df["day"] = pd.to_datetime(df["day"]).dt.date
    return df.sort_values("published_at").reset_index(drop=True)


# ----------------------------------------------------------------------------- statistics
def _stat(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    p5 = float(np.percentile(x, 5))
    return {"n": len(x), "avg": float(x.mean()), "median": float(np.median(x)), "hit": float((x > 0).mean()), "worst5": float(x[x <= p5].mean())}


def _boot(d: np.ndarray, rng, reps: int) -> list[float] | None:
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return None
    means = d[rng.integers(0, len(d), size=(reps, len(d)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def rule_stat(real: np.ndarray, base: np.ndarray, ctrl: np.ndarray | None, mask: np.ndarray, min_n: int, rng, boot: int) -> dict:
    """real/base: (events,) rule return and buy-the-open return of the same day (NaN = no trade / no bars); ctrl: (events, reps) control means input."""
    x = real[mask]
    ok = np.isfinite(x)
    out = _stat(x)
    out["days"] = int(np.isfinite(base[mask]).sum())
    out["trigger"] = float(ok.sum() / out["days"]) if out["days"] else None
    paired = (real - base)[mask]
    paired = paired[np.isfinite(paired)]
    out["paired_avg"] = float(paired.mean()) if len(paired) else None
    out["paired_ci"] = _boot(paired, rng, boot)
    band = None
    if ctrl is not None and ok.sum() >= min_n:
        sub = ctrl[mask]
        m = np.nanmean(np.where(np.isfinite(sub), sub, np.nan), axis=0)
        m = m[np.isfinite(m)]
        band = [float(v) for v in np.percentile(m, [2.5, 50, 97.5])] if len(m) >= 20 else None
    out["band"] = band
    out["verdict"] = ns.verdict(int(ok.sum()), out.get("avg"), band, min_n)
    return out


def control_draws(days_by_event: list, rules: list[str], pool_by_day: dict, mc: dict, cost: float, rng, reps: int) -> dict[str, np.ndarray]:
    """For each rule an (events, reps) array: the rule's return for a random OTHER stock the same day (NaN where it did not trade or the pool is too thin)."""
    E = len(days_by_event)
    out = {r: np.full((E, reps), np.nan, dtype=np.float32) for r in rules}
    cache: dict[tuple, dict] = {}
    for i, (d, sym) in enumerate(days_by_event):
        pool = [s for s in pool_by_day.get(d, {}) if s != sym]
        if len(pool) < int(mc["min_pool"]):
            continue
        pick = rng.integers(0, len(pool), size=reps)
        for j, p in enumerate(pick):
            key = (d, pool[p])
            if key not in cache:
                cache[key] = all_rules(pool_by_day[d][pool[p]], rules, mc, cost)
            res = cache[key]
            for r in rules:
                if r in res:
                    out[r][i, j] = res[r]
    return out


# ----------------------------------------------------------------------------- the study
def study(ev: pd.DataFrame, days: dict, market: str, cfg: dict | None = None, seed: int = 0, reps: int = 300, pool_cap: int = 40) -> dict:
    """ev: catalyst days (symbol, day, published_at, type, bucket, timing). days: {day: {symbol: Day}} (catalyst stocks and every other stock)."""
    cfg = cfg or load_config()
    mc = minute_cfg(cfg)
    min_n = int(mc["min_events"])
    rng = np.random.default_rng(seed)
    cost = cost_of(market)
    names = rule_names(mc)
    has = ev[[bool(days.get(r.day, {}).get(r.symbol) is not None and usable(days[r.day][r.symbol], mc)) for r in ev.itertuples()]].reset_index(drop=True) if len(ev) else ev  # fmt: skip
    counts = {"catalyst_days": len(ev), "with_minute_bars": len(has), "days_with_bars": len({r.day for r in has.itertuples()}) if len(has) else 0}
    if len(has) < min_n:
        return {"ok": False, "market": market, "counts": counts,
                "reason": f"only {len(has)} catalyst days have minute bars; the study needs {min_n}+ (`jineeei groww-bars` stores them for the day-1 watchlist; "
                          f"`jineeei news-minute-sync` fetches every past day 1 from Groww's history)"}  # fmt: skip
    E = len(has)
    real = {r: np.full(E, np.nan) for r in names}
    for i, row in enumerate(has.itertuples()):
        for nm, v in all_rules(days[row.day][row.symbol], names, mc, cost).items():
            real[nm][i] = v
    base = real["open"].copy()
    # control pool: other stocks with a usable day (capped per day for speed, drawn once)
    pool_by_day: dict = {}
    for d in set(has["day"]):
        syms = [s for s, dy in days.get(d, {}).items() if usable(dy, mc)]
        rng.shuffle(syms)
        pool_by_day[d] = {s: days[d][s] for s in syms[: pool_cap + 1]}
    ctrl = control_draws([(r.day, r.symbol) for r in has.itertuples()], names, pool_by_day, mc, cost, rng, reps)
    ctrl_base = ctrl["open"]
    has_band = bool(np.isfinite(ctrl_base).any())
    fit, split = ns._split(has, float(cfg["study"]["fit_share"]))
    groups = {"all": np.ones(E, bool)}
    for tm in ns.TIMINGS:
        m = (has["timing"] == tm).to_numpy()
        if m.sum() >= min_n:
            groups[tm] = m
    hl = ns.headline_mask(has.rename(columns={}), cfg["study"]["headline"]) if len(has) else np.zeros(E, bool)
    if hl.sum() >= min_n:
        groups["headline"] = hl
    boot = int(mc["boot"])
    table = {}
    for g, gm in groups.items():
        table[g] = {"events": {"fit": int((gm & fit).sum()), "check": int((gm & ~fit).sum()), "all": int(gm.sum())}, "rules": {}}
        for nm in names:
            c = ctrl[nm] if has_band else None
            table[g]["rules"][nm] = {"fit": rule_stat(real[nm], base, c, gm & fit, min_n, rng, boot),
                                     "check": rule_stat(real[nm], base, c, gm & ~fit, min_n, rng, boot)}  # fmt: skip
        for nm in names:
            r = table[g]["rules"][nm]
            f, c = r["fit"]["verdict"], r["check"]["verdict"]
            r["verdict"] = "too_few" if "too_few" in (f, c) else "above" if f == c == "above" else "below" if "below" in (f, c) else "inside"
            r["beats_open"] = bool(
                nm != "open" and all(r[p].get("paired_ci") and r[p]["paired_ci"][0] > 0 for p in ("fit", "check")))  # fmt: skip
    confirmed = [(g, nm) for g in table for nm in names if table[g]["rules"][nm]["verdict"] == "above"]
    return {"ok": True, "market": market, "counts": counts, "events": E, "fit_events": int(fit.sum()), "check_events": int((~fit).sum()), "split": split.date().isoformat(),
            "window": [has["published_at"].min().date().isoformat(), has["published_at"].max().date().isoformat()], "cost": cost, "reps": reps,
            "control_band": has_band, "rules": names, "labels": {n: rule_label(n) for n in names}, "groups": table,
            "confirmed": [{"group": g, "rule": nm} for g, nm in confirmed],
            "notes": ["a day with no trigger is no trade; averages are over the trades taken, the trigger share is shown",
                      "a bar that touches both the stop and the target counts as stopped; fills at a level the bar opened through use the open",
                      "bars come from Groww's 1-minute candles: every catalyst day 1 (news-minute-sync) and the stocks the watchlist followed",
                      ("the control pool is the other stocks with bars the same day: other catalyst stocks and a random liquid control fetched "
                       "for the same days; with fewer than min_pool there is no luck band and no verdict")]}  # fmt: skip


def run(conn, market: str = "IN", cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    mc = minute_cfg(cfg)
    ev = catalyst_days(conn, market)
    if ev.empty:
        return {"ok": False, "market": market, "counts": {"catalyst_days": 0}, "reason": "no catalyst items stored yet"}
    days = load_days(conn, market, sorted(set(ev["day"])), int(mc["bar_minutes"]))
    r = study(ev, days, market, cfg, reps=int(cfg["study"]["reps"]))
    return r | {"computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}


def save(conn, r: dict) -> int:
    return ns.save(conn, r, "minute")


def latest(conn, market: str) -> dict | None:
    return ns.latest(conn, market, "minute")


# ----------------------------------------------------------------------------- fetching a catalyst stock's day-1 candles
def sync_day1_bars(conn, *, now: dt.datetime | None = None, client=None, cfg: dict | None = None, max_requests: int | None = None) -> dict:
    """Minute bars of every catalyst stock's day 1 (IN) and a random liquid control on the same days, over the history Groww allows (from
    2020); only what is missing. Needs groww.live. See jineeei.groww.history."""
    from ..groww import history

    return history.run(conn, now=now, client=client, cfg=cfg, max_requests=max_requests)


# ----------------------------------------------------------------------------- text
def _pc(v) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def text_report(r: dict) -> str:
    L = [f"News catalysts, minute-bar rules · {r['market']}"]
    if not r.get("ok"):
        return L[0] + "\n" + (r.get("reason") or "nothing to show")
    c = r["counts"]
    L.append(f"{r['events']} catalyst days with minute bars (of {c['catalyst_days']}), {r['window'][0]} to {r['window'][1]}; fit {r['fit_events']} / check "
             f"{r['check_events']}; intraday cost {r['cost'] * 100:.2f}% round trip; luck band {'on' if r['control_band'] else 'off (control pool too thin)'}")  # fmt: skip
    for g, t in r["groups"].items():
        L.append(f"[{g}] {t['events']['all']} days (fit {t['events']['fit']}, check {t['events']['check']})")
        for nm in r["rules"]:
            x = t["rules"][nm]
            ck = x["check"]
            if not ck.get("n"):
                L.append(f"  {nm}: no trades in the check period")
                continue
            band = f", band {_pc(ck['band'][0])}..{_pc(ck['band'][2])}" if ck.get("band") else ""
            ci = f", vs open {_pc(ck['paired_avg'])} [{_pc(ck['paired_ci'][0])}..{_pc(ck['paired_ci'][1])}]" if ck.get("paired_ci") else ""
            L.append(f"  {nm}: check n {ck['n']} (trigger {0 if ck['trigger'] is None else ck['trigger'] * 100:.0f}%), avg {_pc(ck['avg'])}, hit {ck['hit'] * 100:.0f}%, "
                     f"worst 5% {_pc(ck['worst5'])}{band}{ci} → {x['verdict']}{' · beats the open in both periods' if x.get('beats_open') else ''}")  # fmt: skip
    return "\n".join(L)
