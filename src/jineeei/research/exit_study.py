"""Exit study (spec section 8): same entries, different exits, so only the exit changes.

Entry sets: every Movers rule's picks on the study start days; the Recommended ranking (ml_ensemble walk-forward
ranks in signals_daily); the paper-test lists; random liquid stocks on the same days (baseline). Every entry is
bought at the next open and followed by each exit policy on daily closes with advice filled at the next open, as
live. Costs are the account's cost model per fill (the Groww depository charge is paid per sell day), for a position
of `capital`, so partial exits pay their real cost.

Policies: P0 fixed +10% / -5% / 20 sessions; P1 the v0 engine; one-at-a-time variants of the v0 numbers.
P_hold (focus plan section 6, the owner's "hold until profit" style): no stop; sell at the next open after the first close at
or over entry x (1 + x) for x = 2 / 5 / 10%, or over the v0 first target if that is lower, or after a maximum hold of 3 / 6 / 12
months. It is judged on the same entries as P0 and P1 (those with enough later data for its maximum hold), with the numbers
this style needs: return per month of capital tied up, how long a trade sat under its buy price, and how many were still under
water when the maximum hold came.
Not modelled: the Evaluator red / news-shock exit (no verdict history exists for past days); results dates come from
the stored events.

The honest numbers are on the check period (last 40% of the dates). A policy is chosen on the fit period only. The luck
band is what exits at random days produce on the same entries. No verdict below `min_trades` trades.
The output includes a proposed exits.toml; it is never applied automatically."""

from __future__ import annotations

import copy
import datetime as dt
import math
import re
import tomllib
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import costs, exits, movers, paper

CONFIG_PATH = exits.CONFIG_DIR / "exit_study.toml"
SESSIONS_PER_MONTH = 21
SETS = OrderedDict([
    ("movers", "Movers rules' picks"),
    ("recommended", "Recommended ranking (ml_ensemble)"),
    ("paper", "Paper-test lists"),
    ("returns", "2-week return model's picks (ml_returns)"),
    ("random", "Random liquid stocks (baseline)"),
    ("pooled", "All real picks together"),
])  # fmt: skip


def load_config(path=None) -> dict:
    with open(path or CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


# ----------------------------------------------------------------------------- policies
def _set(cfg: dict, section: str, key: str, value) -> dict:
    cfg[section][key] = value
    return cfg


def policies(base: dict, scfg: dict) -> OrderedDict[str, dict]:
    """P0, the v0 engine and its one-at-a-time variants. Each: label, kind, cfg (engine) and overrides (the toml edits)."""
    out: OrderedDict[str, dict] = OrderedDict()
    p0 = scfg["p0"]
    out["p0"] = {
        "label": f"P0 fixed +{p0['target']:.0%} / −{p0['stop']:.0%} / {p0['horizon']} sessions",
        "kind": "fixed",
        "overrides": [("", "policy", "p0")],  # a market adopts P0 with `policy = "p0"` in its own [IN] / [US] table
    }
    out["v0"] = {
        "label": f"P1 v0 engine (version {base['version']})",
        "kind": "engine",
        "cfg": base,
        "overrides": [],
    }

    h = scfg.get("h10") or {}
    if h.get("enabled", True):  # the 2-week objective's own exit: buy the next open, sell at the close of session N (10), no stop, no target
        n = int(h.get("sessions", 10))
        out["h10"] = {"label": f"Hold {n} sessions, sell at the close", "kind": "hold_n", "sessions": n, "overrides": []}

    def variant(key: str, label: str, edits: list[tuple[str, str, object]]) -> None:
        c = copy.deepcopy(base)
        for sec, k, v in edits:
            c[sec][k] = v
        out[key] = {"label": label, "kind": "engine", "cfg": c, "overrides": edits}

    cur = base["rules"]["trail_atr_mult"]
    for m in scfg["variants"]["trail_atr_mult"]:
        if m != cur:
            variant(f"trail_{m:g}", f"Trail {m:g}× ATR", [("rules", "trail_atr_mult", m)])
    lv = base["levels"]
    for lo, hi in scfg["variants"]["t1_clamp"]:
        if (lo, hi) != (lv["t1_min"], lv["t1_max"]):
            variant(
                f"t1_{lo:g}_{hi:g}",
                f"First target {lo:.0%}–{hi:.0%}",
                [("levels", "t1_min", lo), ("levels", "t1_max", hi)],
            )
    for s in scfg["variants"]["partial"]:
        if s == 0:
            variant(
                "partial_0",
                "No partial at the first target (let it run)",
                [("rules", "t1_exit", False)],
            )
        elif s != base["rules"]["t1_sell"]:
            variant(
                f"partial_{round(s * 100)}",
                f"Sell {s:.0%} at the first target",
                [("rules", "t1_sell", s)],
            )
    if base.get("partial", {}).get("small_t1", "trail") == "trail":  # a position too small to split at the first target
        variant("small_sell", "Small positions sell all at the first target (old rule)", [("partial", "small_t1", "sell")])
    else:
        variant("small_trail", "Small positions keep all and trail at the first target", [("partial", "small_t1", "trail")])
    if base["rules"]["breakeven"]:
        variant(
            "no_breakeven",
            "No breakeven stop after the first target",
            [("rules", "breakeven", False)],
        )
    dead_on = base["rules"]["dead_money_exit"]
    for n in scfg["variants"]["dead_money"]:
        if n == 0:
            if dead_on:  # already off for this market: nothing to test
                variant("dead_off", "No dead-money exit", [("rules", "dead_money_exit", False)])
        elif not dead_on:  # the market runs without it: "after n sessions" means switching it back on
            variant(f"dead_{n}", f"Dead money after {n} sessions (switched on)",
                    [("rules", "dead_money_exit", True), ("rules", "dead_money_sessions", n)])  # fmt: skip
        elif n != base["rules"]["dead_money_sessions"]:
            variant(
                f"dead_{n}", f"Dead money after {n} sessions", [("rules", "dead_money_sessions", n)]
            )
    if base["rules"]["exhaustion_exit"]:
        variant("no_exhaustion", "No exhaustion exit", [("rules", "exhaustion_exit", False)])
    if base["rules"]["results_exit"]:
        variant("no_results_exit", "Hold through results", [("rules", "results_exit", False)])
    for n in scfg["variants"]["max_hold"]:
        if n != base["rules"]["max_hold_sessions"]:
            variant(f"hold_{n}", f"Max hold {n} sessions", [("rules", "max_hold_sessions", n)])
    return out


def hold_policies(scfg: dict) -> OrderedDict[str, dict]:
    """P_hold variants: {key: {label, gain, months, sessions}} from [p_hold] (empty when the section is missing)."""
    ph = scfg.get("p_hold")
    out: OrderedDict[str, dict] = OrderedDict()
    if not ph:
        return out
    for g in ph["gains"]:
        for m in ph["months"]:
            out[f"phold_{g * 100:g}_{m}m"] = {
                "label": f"P_hold +{g:.0%} (or first target), max {m} months", "gain": float(g), "months": int(m),
                "sessions": int(m) * SESSIONS_PER_MONTH, "use_t1": bool(ph.get("use_v0_target", True)),
            }  # fmt: skip
    return out


def _toml_value(v) -> str:
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, str):
        return f'"{v}"'
    val = f"{v:g}" if isinstance(v, float) else str(v)
    return val + ".0" if isinstance(v, float) and "." not in val and "e" not in val else val


def render_toml(text: str, version: int, edits: list[tuple[str, str, object]], note: str, market: str | None = None) -> str:
    """The exits file with `edits` applied, `version` bumped and a header saying it is only a proposal.
    Without `market` the shared defaults are edited (and the shared `version` bumped). With `market` the edits go into that
    market's own tables (`("rules", "x", v)` -> `[IN.rules] x`, `("", "policy", "p0")` -> `[IN] policy`) and its `version`
    is set there: an existing line is changed in place, a missing key or table is added."""
    if market:
        want = {((f"{market}.{s}" if s else market), k): v for s, k, v in [*edits, ("", "version", version)]}
    else:
        want = {(s, k): v for s, k, v in edits}
    section, out, done = "", [note], set()
    for line in text.splitlines():
        m = re.match(r"^\s*\[([^\]]+)\]", line)
        if m:
            section = m.group(1).strip()
        mk = re.match(r"^(\s*)([A-Za-z0-9_]+)(\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", line)
        if mk and not line.lstrip().startswith("#"):
            key = mk.group(2)
            if (section, key) in want:
                done.add((section, key))
                line = f"{mk.group(1)}{key}{mk.group(3)}{_toml_value(want[(section, key)])}{mk.group(5)}"
            elif not market and not section and key == "version":
                line = f"{mk.group(1)}version{mk.group(3)}{version}{mk.group(5)}"
        out.append(line)
    if market:
        missing: dict[str, list[str]] = {}
        for (sec, key), v in want.items():
            if (sec, key) not in done:
                missing.setdefault(sec, []).append(f"{key} = {_toml_value(v)}")
        final: list[str] = []
        for line in out:
            final.append(line)
            m = re.match(r"^\s*\[([^\]]+)\]", line)
            if m and m.group(1).strip() in missing:
                final += missing.pop(m.group(1).strip())
        for sec, lines in missing.items():  # a table the market did not have yet
            final += ["", f"[{sec}]", *lines]
        out = final
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- entries and bars
@dataclass
class Entry:
    iid: int
    symbol: str
    date: pd.Timestamp  # the signal day (close); bought at the next open
    sets: set = field(default_factory=set)


class Bars:
    """Adjusted daily bars and engine indicators per instrument, built on demand from a data.prices() frame."""

    def __init__(self, px: pd.DataFrame, xcfg: dict, events: pd.DataFrame | None):
        self.groups = px.groupby("instrument_id")
        self.xcfg = xcfg
        self._ind: dict[int, pd.DataFrame | None] = {}
        rd = movers.results_dates(events)
        self.results: dict[str, list[pd.Timestamp]] = {}
        for _, r in rd.iterrows():
            self.results.setdefault(r["symbol"], []).append(pd.Timestamp(r["filing_date"]))

    def ind(self, iid: int) -> pd.DataFrame | None:
        if iid not in self._ind:
            try:
                g = self.groups.get_group(iid)
            except KeyError:
                self._ind[iid] = None
                return None
            g = (
                g.dropna(subset=["close", "adj_close"])
                .drop_duplicates("trade_date", keep="last")
                .sort_values("trade_date")
            )
            g = g[g["close"] > 0]
            if len(g) < 80:
                self._ind[iid] = None
                return None
            f = (g["adj_close"] / g["close"]).to_numpy()
            b = pd.DataFrame(
                {"open": g["open"].fillna(g["close"]).to_numpy() * f, "high": g["high"].fillna(g["close"]).to_numpy() * f,
                 "low": g["low"].fillna(g["close"]).to_numpy() * f, "close": g["adj_close"].to_numpy(),
                 "volume": g["volume"].fillna(0).to_numpy() / f},
                index=pd.DatetimeIndex(pd.to_datetime(g["trade_date"]).dt.normalize()),
            )  # fmt: skip
            self._ind[iid] = exits.indicators(b, self.xcfg)
        return self._ind[iid]


def gather(
    conn, market: str, px: pd.DataFrame, w: dict, f: dict, scfg: dict, seed: int
) -> dict[str, dict]:
    """{(iid, date): Entry} per entry set, from the Movers start days."""
    rng = np.random.default_rng(seed)
    cols = w["close"].columns
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    by_symbol: dict[str, int] = {}
    for iid, sym in symbols.items():
        by_symbol[sym] = iid
    p = movers.Params(top=scfg["top"], step=scfg["step"], horizon=scfg["cohort_horizon"])
    cs = movers.cohorts(w, p, movers.COSTS.get(market, 0.002))
    found: dict[str, dict] = {k: {} for k in ("movers", "recommended", "paper", "returns", "random")}

    def add(setname: str, iid: int, sym: str, date: pd.Timestamp) -> None:
        found[setname][(iid, date)] = Entry(iid, sym, date)

    for c in cs:
        date = c.date.normalize()
        for name, meta in movers.RULES.items():
            if meta.get("avoid"):
                continue
            try:
                sc = movers.rule_scores(name, f, c.t, c.ids, [])
            except (KeyError, ValueError):
                continue
            for k in movers.picks(sc, scfg["top"]):
                iid = int(cols[c.ids[k]])
                add("movers", iid, symbols.get(iid, "?"), date)
        for k in rng.choice(len(c.ids), size=min(scfg["top"], len(c.ids)), replace=False):
            iid = int(cols[c.ids[k]])
            add("random", iid, symbols.get(iid, "?"), date)
    first, last = w["close"].index[0], w["close"].index[-1]
    for sig in scfg["signals"]:
        for as_of, sym in conn.execute(
            "SELECT as_of, symbol FROM signals_daily WHERE market = %s AND signal = %s AND rank <= %s AND as_of BETWEEN %s AND %s",
            (market, sig, scfg["top"], first.date(), last.date())):  # fmt: skip
            if sym in by_symbol:
                add("recommended", by_symbol[sym], sym, pd.Timestamp(as_of))
    for sig in scfg.get("returns_signals", ["ml_returns"]):  # the 2-week return model's weekly top picks (out-of-sample scores, pool_eval.write_signals)
        for as_of, sym in conn.execute(
            "SELECT as_of, symbol FROM signals_daily WHERE market = %s AND signal = %s AND rank <= %s AND as_of BETWEEN %s AND %s",
            (market, sig, scfg["top"], first.date(), last.date())):  # fmt: skip
            if sym in by_symbol:
                add("returns", by_symbol[sym], sym, pd.Timestamp(as_of))
    for sd, sym in conn.execute(
        "SELECT DISTINCT signal_date, symbol FROM paper_picks WHERE market = %s AND kind = 'algo' AND signal_date BETWEEN %s AND %s",
        (market, first.date(), last.date())):  # fmt: skip
        if sym in by_symbol:
            add("paper", by_symbol[sym], sym, pd.Timestamp(sd))
    cap = scfg["entries_per_set"]
    for name, d in found.items():
        if len(d) > cap:
            keys = sorted(d)
            keep = rng.choice(len(keys), size=cap, replace=False)
            found[name] = {keys[i]: d[keys[i]] for i in sorted(keep)}
    return found


# ----------------------------------------------------------------------------- one entry, one policy
def _fixed(
    ind: pd.DataFrame, s: int, p0: dict, hold_cap: int, cost, capital: float, market: str
) -> dict | None:
    """P0: the signal on a close at +target / -stop / horizon, filled at the next open."""
    o, c = ind["open"].to_numpy(), ind["close"].to_numpy()
    if s + 1 + hold_cap >= len(o):
        return None
    entry = float(o[s + 1])
    qty = exits.qty_for(capital, entry, market)
    if qty <= 0:
        return None
    fee_in = cost("buy", qty, entry, False)
    basis = qty * entry + fee_in
    best, rule, j = entry, "horizon", None
    for i in range(s + 1, s + 1 + p0["horizon"]):
        best = max(best, float(c[i]))
        if c[i] >= entry * (1 + p0["target"]):
            rule, j = "target", i
            break
        if p0["stop"] and c[i] <= entry * (1 - p0["stop"]):
            rule, j = "stop", i
            break
    if j is None:
        j = s + p0["horizon"]
    px = float(o[j + 1])
    proceeds = qty * px - cost("sell", qty, px, True)
    return {
        "ret": proceeds / basis - 1,
        "gross": px / entry - 1,
        "days": j + 1 - (s + 1) + 1,
        "best": best / entry - 1,
        "rule": rule,
    }


def _hold_n(ind: pd.DataFrame, s: int, n: int, hold_cap: int, cost, capital: float, market: str) -> dict | None:
    """Hold `n` sessions: bought at the open after the signal row `s` (session 1), sold at the close of session `n`; no stop, no target. The same
    entry, quantity and fees as the other policies; the number the 2-week return label measures, with the study's own cost model."""
    o, c = ind["open"].to_numpy(), ind["close"].to_numpy()
    j = s + n
    if j >= len(c) or s + 1 + hold_cap >= len(o):
        return None
    entry = float(o[s + 1])
    qty = exits.qty_for(capital, entry, market)
    if qty <= 0:
        return None
    basis = qty * entry + cost("buy", qty, entry, False)
    px = float(c[j])
    proceeds = qty * px - cost("sell", qty, px, True)
    return {"ret": proceeds / basis - 1, "gross": px / entry - 1, "days": n, "best": float(np.max(c[s + 1 : j + 1])) / entry - 1, "rule": "hold"}


def _hold(ind: pd.DataFrame, s: int, hp: dict, xcfg: dict, cost, capital: float, market: str) -> dict | None:
    """P_hold on one entry: bought at the open after the signal row `s`; no stop. The first close at or over
    entry x (1 + gain), or over the v0 first target when that is lower, is sold at the next open; otherwise the position is
    sold at the open after the last close of the maximum hold. Also counts the sessions the close sat under the buy price."""
    o, c = ind["open"].to_numpy(), ind["close"].to_numpy()
    last = s + hp["sessions"]
    if last + 1 >= len(o):
        return None  # not enough later data to follow this maximum hold
    entry = float(o[s + 1])
    qty = exits.qty_for(capital, entry, market)
    if qty <= 0:
        return None
    thr, rule = entry * (1 + hp["gain"]), "gain"
    if hp["use_t1"]:
        t1 = float(exits.make_levels(ind, s, entry, xcfg)["t1"])
        if t1 < thr:
            thr, rule = t1, "v0_target"
    basis = qty * entry + cost("buy", qty, entry, False)
    j, under, best = last, 0, entry
    for i in range(s + 1, last + 1):
        best = max(best, float(c[i]))
        if c[i] < entry:
            under += 1
        if c[i] >= thr:
            j = i
            break
    else:
        rule = "time_cap"
    px = float(o[j + 1])
    proceeds = qty * px - cost("sell", qty, px, True)
    return {"ret": proceeds / basis - 1, "gross": px / entry - 1, "days": j - s + 1, "best": best / entry - 1, "rule": rule,
            "under": under, "still_under": rule == "time_cap" and float(c[last]) < entry}  # fmt: skip


def hold_stats(rows: list[dict]) -> dict:
    """The P_hold numbers: average trade, win rate, return per month of capital tied up (total return over total
    time held, not an average of ratios), time under water, worst 5%, and the share still under water at the cap."""
    n = len(rows)
    if not n:
        return {"n": 0}
    ret = np.array([r["ret"] for r in rows])
    days = np.array([r["days"] for r in rows], dtype=float)
    under = np.array([r["under"] for r in rows], dtype=float)
    return {
        "n": n, "avg": float(ret.mean()), "median": float(np.median(ret)), "hit": float((ret > 0).mean()), "worst5": float(np.percentile(ret, 5)),
        "days": float(days.mean()), "monthly": float(ret.sum() / days.sum() * SESSIONS_PER_MONTH),
        "under_avg": float(under.mean()), "under_worst": int(under.max()), "under_share": float(under.sum() / days.sum()),
        "still_under": float(np.mean([r["still_under"] for r in rows])),
        "time_cap": float(np.mean([r["rule"] == "time_cap" for r in rows])),
    }  # fmt: skip


def _engine(
    bars: Bars,
    e: Entry,
    ind: pd.DataFrame,
    s: int,
    cfg: dict,
    hold_cap: int,
    cost,
    capital: float,
    market: str,
) -> dict | None:
    end = s + 2 + hold_cap  # rows kept: the signal day, the entry day and hold_cap sessions
    if end > len(ind):
        return None
    view = ind.iloc[:end]
    res_dates = bars.results.get(e.symbol, [])
    idx = view.index

    def ctx(ts):
        i = idx.searchsorted(ts)
        return {"results_dates": res_dates, "next_sessions": list(idx[i + 1 : i + 4])}

    r = exits.replay(
        view, s, cfg, market=market, capital=capital, ctx_fn=ctx, cost_fn=cost, entry_price=None
    )
    if r is None:
        return None
    ret, rule = r["ret"], (r["fills"][-1].get("rule") if len(r["fills"]) > 1 else None)
    if not r["closed"]:  # still open at the cap: sold at the last close
        rule = "time_cap"
        fee_in = cost("buy", r["qty"], r["entry"], False)
        basis = r["qty"] * r["entry"] + fee_in
        ret = ((1 + ret) * basis - cost("sell", r["open_qty"], r["last_close"], True)) / basis - 1
    return {
        "ret": ret,
        "gross": r["ret_gross"],
        "days": r["days"],
        "best": r["best_close"] / r["entry"] - 1,
        "rule": rule or "none",
    }


def _random_exits(
    ind: pd.DataFrame, s: int, cost, capital: float, market: str, k_max: int
) -> np.ndarray | None:
    """After-cost return of exiting at the open k sessions after the entry open, k = 1..k_max."""
    o = ind["open"].to_numpy()
    if s + 1 + k_max >= len(o):
        return None
    entry = float(o[s + 1])
    qty = exits.qty_for(capital, entry, market)
    if qty <= 0:
        return None
    basis = qty * entry + cost("buy", qty, entry, False)
    return np.array(
        [
            (qty * float(o[s + 1 + k]) - cost("sell", qty, float(o[s + 1 + k]), True)) / basis - 1
            for k in range(1, k_max + 1)
        ]
    )


# ----------------------------------------------------------------------------- numbers
def stats(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    ret = np.array([r["ret"] for r in rows])
    days = np.array([r["days"] for r in rows], dtype=float)
    best = np.array([r["best"] for r in rows])
    gross = np.array([r["gross"] for r in rows])
    pos = best > 0
    return {
        "n": n, "avg": float(ret.mean()), "median": float(np.median(ret)), "hit": float((ret > 0).mean()), "worst5": float(np.percentile(ret, 5)),
        "days": float(days.mean()), "monthly": float(ret.mean() / days.mean() * SESSIONS_PER_MONTH),
        "capture": float(ret[pos].sum() / best[pos].sum()) if pos.any() and best[pos].sum() > 0 else None,
        "giveback": float((best - gross).mean()),
    }  # fmt: skip


def _band(r_mat: np.ndarray, draws: int, rng: np.random.Generator) -> list[float] | None:
    if not len(r_mat):
        return None
    n, k = r_mat.shape
    means = [float(r_mat[np.arange(n), rng.integers(0, k, size=n)].mean()) for _ in range(draws)]
    return [float(np.percentile(means, q)) for q in (5, 50, 95)]


def _verdict(n: int, avg: float | None, band: list[float] | None, min_n: int) -> str:
    if n < min_n or avg is None or band is None:
        return "too_few"
    return "above" if avg > band[2] else "below" if avg < band[0] else "inside"


def _split(entries: list[Entry], fit_share: float, gap_days: int) -> tuple[set, set]:
    dates = sorted({e.date for e in entries})
    if len(dates) < 4:
        return set(range(len(entries))), set()
    cut = dates[min(len(dates) - 1, int(len(dates) * fit_share) - 1)]
    fit = {i for i, e in enumerate(entries) if e.date <= cut}
    chk = {i for i, e in enumerate(entries) if e.date > cut + pd.Timedelta(days=gap_days)}
    return fit, chk


# ----------------------------------------------------------------------------- the study
def study(conn, market: str, px: pd.DataFrame, events: pd.DataFrame | None, sectors: dict | None, *, scfg: dict | None = None,
          xcfg: dict | None = None, ccfg: dict | None = None, seed: int = 0) -> dict:  # fmt: skip
    scfg = scfg or load_config()
    xcfg = xcfg or exits.load_config(market=market, policy=False)  # the market's own v0 numbers, whatever policy it runs
    live = exits.load_config(market=market)
    ccfg = ccfg or costs.load_config()
    cost = costs.cost_fn(ccfg, costs.model_for(market, None, ccfg))
    capital = float(scfg["capital"][market])
    w = movers.wide_frames(px)
    symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
    f = movers.features(w, events, symbols, sectors)
    found = gather(conn, market, px, w, f, scfg, seed)
    if not found["movers"]:
        return {
            "ok": False,
            "reason": "no Movers start days with enough liquid stocks (needs a longer price history)",
        }
    bars = Bars(px, xcfg, events)
    pol = policies(xcfg, scfg)
    hpol = hold_policies(scfg)
    hold_res: dict[tuple, dict[str, dict | None]] = {}
    hold_cap, k_max = int(scfg["hold_cap"]), int(scfg["random_exit_max"])
    rng = np.random.default_rng(seed + 1)

    # every unique entry once
    uniq: dict[tuple, Entry] = {}
    for name in ("movers", "recommended", "paper", "returns", "random"):
        for k, e in found[name].items():
            uniq.setdefault(k, Entry(e.iid, e.symbol, e.date)).sets.add(name)
            if name not in ("random", "returns"):  # the return model's picks are read on their own: pooling them would move the live proposal
                uniq[k].sets.add("pooled")
    dropped = 0
    res: dict[tuple, dict[str, dict | None]] = {}
    rnd: dict[tuple, np.ndarray | None] = {}
    for k, e in uniq.items():
        ind = bars.ind(e.iid)
        if ind is None or e.date not in ind.index:
            dropped += 1
            continue
        s = int(ind.index.get_loc(e.date))
        if s + 2 + hold_cap > len(ind):
            dropped += 1  # too recent to follow for the whole cap: leaving it out of every policy keeps them comparable
            continue
        out: dict[str, dict | None] = {}
        for pk, p in pol.items():
            if p["kind"] == "fixed":
                out[pk] = _fixed(ind, s, scfg["p0"], hold_cap, cost, capital, market)
            elif p["kind"] == "hold_n":
                out[pk] = _hold_n(ind, s, p["sessions"], hold_cap, cost, capital, market)
            else:
                out[pk] = _engine(bars, e, ind, s, p["cfg"], hold_cap, cost, capital, market)
        if any(v is None for v in out.values()):
            dropped += 1  # one share costs more than the position, or too little history
            continue
        res[k] = out
        if hpol:
            hold_res[k] = {hk: _hold(ind, s, hp, xcfg, cost, capital, market) for hk, hp in hpol.items()}
        rnd[k] = _random_exits(ind, s, cost, capital, market, k_max)

    sets_out: dict[str, dict] = {}
    for sname, label in SETS.items():
        keys = [k for k in res if sname in uniq[k].sets and rnd.get(k) is not None]
        ents = [uniq[k] for k in keys]
        if not ents:
            sets_out[sname] = {"label": label, "n_entries": 0}
            continue
        fit_i, chk_i = _split(ents, scfg["fit_share"], scfg["gap_days"])
        r_mat = np.array([rnd[k] for k in keys])
        bands = {"fit": _band(r_mat[sorted(fit_i)], scfg["random_draws"], rng) if fit_i else None,
                 "check": _band(r_mat[sorted(chk_i)], scfg["random_draws"], rng) if chk_i else None}  # fmt: skip
        pol_out = {}
        for pk in pol:
            rows = [res[k][pk] for k in keys]
            fit_rows, chk_rows = [rows[i] for i in sorted(fit_i)], [rows[i] for i in sorted(chk_i)]
            st_chk = stats(chk_rows)
            by_rule: dict[str, list] = {}
            for r in rows:
                by_rule.setdefault(r["rule"], []).append(r["ret"])
            by_year: dict[str, list] = {}
            for e, r in zip(ents, rows, strict=True):
                by_year.setdefault(str(e.date.year), []).append(r["ret"])
            pol_out[pk] = {
                "all": stats(rows), "fit": stats(fit_rows), "check": st_chk,
                "verdict": _verdict(st_chk.get("n", 0), st_chk.get("avg"), bands["check"], scfg["min_trades"]),
                "by_rule": {k: {"n": len(v), "avg": float(np.mean(v))} for k, v in sorted(by_rule.items())},
                "by_year": {k: {"n": len(v), "avg": float(np.mean(v))} for k, v in sorted(by_year.items())},
            }  # fmt: skip
        hold_out = {}
        for hk, hp in hpol.items():
            ok = [i for i, k in enumerate(keys) if hold_res[k][hk] is not None]
            sel = {"all": ok, "fit": [i for i in ok if i in fit_i], "check": [i for i in ok if i in chk_i]}
            hold_out[hk] = {"label": hp["label"], "gain": hp["gain"], "months": hp["months"]} | {
                part: {"hold": hold_stats([hold_res[keys[i]][hk] for i in idx]), "p0": stats([res[keys[i]]["p0"] for i in idx]),
                       "v0": stats([res[keys[i]]["v0"] for i in idx])} | ({"h10": stats([res[keys[i]]["h10"] for i in idx])} if "h10" in pol else {}) for part, idx in sel.items()
            }  # fmt: skip
        eligible = [
            pk for pk in pol if pk != "p0" and pol[pk]["kind"] == "engine" and pol_out[pk]["fit"].get("n", 0) >= scfg["min_trades"]  # h10 is read beside the others, never proposed as an exits.toml change
        ]
        best = max(eligible, key=lambda pk: pol_out[pk]["fit"]["monthly"]) if eligible else None
        sets_out[sname] = {
            "label": label, "n_entries": len(ents), "fit_n": len(fit_i), "check_n": len(chk_i), "bands": bands,
            "fit_window": [min(e.date for e in ents).date().isoformat(), max(ents[i].date for i in fit_i).date().isoformat()] if fit_i else None,
            "check_window": [min(ents[i].date for i in chk_i).date().isoformat(), max(ents[i].date for i in chk_i).date().isoformat()] if chk_i else None,
            "policies": pol_out, "best_on_fit": best, "hold": hold_out,
        }  # fmt: skip
    pooled = sets_out.get("pooled", {})
    proposal = propose(pooled, pol, xcfg, scfg, market=market, live_policy=live["policy"])
    keys_all = list(res)
    return {
        "ok": True, "market": market, "exit_version": xcfg["version"], "exit_policy": live["policy"], "capital": capital, "cost_model": costs.model_for(market, None, ccfg),
        "window": [min(e.date for e in uniq.values()).date().isoformat(), max(e.date for e in uniq.values()).date().isoformat()],
        "entries": {k: sets_out[k].get("n_entries", 0) for k in SETS}, "entries_dropped": dropped, "entries_followed": len(keys_all),
        "policies": [{"key": k, "label": p["label"], "kind": p["kind"], "overrides": [list(o) for o in p["overrides"]]} for k, p in pol.items()],
        "sets": sets_out, "proposal": proposal, "small_position": small_position(pooled, xcfg),
        "hold_policies": [{"key": k, "label": p["label"], "gain": p["gain"], "months": p["months"]} for k, p in hpol.items()],
        "params": {k: scfg[k] for k in ("top", "step", "hold_cap", "fit_share", "gap_days", "min_trades", "random_draws", "random_exit_max", "p0")},
        "notes": ["Evaluator red / news-shock exits are not modelled (no verdict history for past days).",
                  (f"Entries within {hold_cap} sessions of the end of the data are left out so every policy follows the same trades; "
                   "a trade still open after that many sessions is sold at that close."),
                  "Random liquid stocks are the baseline: an exit policy that only helps on them is not helping picks.",
                  ("P_hold has no stop and no Evaluator or news exit, and is judged on the entries with enough later data for its own maximum hold "
                   "(P0 and P1 on those same entries). The luck band is for exits within 40 sessions and does not apply to it: read it against P0 and P1 on the same entries.")],
    }  # fmt: skip


def small_position(pooled: dict, xcfg: dict) -> dict | None:
    """Which way of handling a position too small to split at the first target did better on the same entries: keep all and trail, or
    sell all. Judged by the return per month of capital tied up (as the proposal does), fit and check, with the average and the worst
    5% of trades shown. None when the pooled set has no such variant (an older run)."""
    live = xcfg.get("partial", {}).get("small_t1", "trail")
    pp = (pooled or {}).get("policies") or {}
    trail_k, sell_k = ("v0", "small_sell") if live == "trail" else ("small_trail", "v0")
    if trail_k not in pp or sell_k not in pp:
        return None
    pick = lambda p: {k: {x: p[k].get(x) for x in ("n", "avg", "median", "hit", "worst5", "days", "monthly")} for k in ("fit", "check")}
    out = {"live": live, "trail": pick(pp[trail_k]), "sell": pick(pp[sell_k])}
    won = {}
    for per in ("fit", "check"):
        a, b = out["trail"][per].get("monthly"), out["sell"][per].get("monthly")
        won[per] = None if a is None or b is None or out["trail"][per].get("n", 0) == 0 else ("trail" if a > b else "sell" if b > a else "tie")
    out["winner"] = won
    out["agree"] = won["fit"] is not None and won["fit"] == won["check"]
    c = out["trail"]["check"], out["sell"]["check"]
    pc = lambda v: "n/a" if v is None else f"{v:+.2%}"
    out["text"] = (f"Position too small to split at the first target: keep all and trail {pc(c[0].get('monthly'))} a month "
                   f"(average {pc(c[0].get('avg'))}, worst 5% {pc(c[0].get('worst5'))}) against sell all {pc(c[1].get('monthly'))} a month "
                   f"(average {pc(c[1].get('avg'))}, worst 5% {pc(c[1].get('worst5'))}) on the check period; "
                   + (f"{won['check']} won there" + (", and on the fit period too." if out["agree"] else f"; the fit period says {won['fit']}.") if won["check"] and won["check"] != "tie"
                      else "no winner.") + f" The engine runs: {'keep all and trail' if live == 'trail' else 'sell all'}.")  # fmt: skip
    return out


def propose(pooled: dict, pol: dict, xcfg: dict, scfg: dict, *, market: str | None = None, live_policy: str = "v0") -> dict:
    """The policy that did best on the fit period (turnover-adjusted monthly return), its check numbers and the exits.toml
    text with that one change, written into the market's own [IN] / [US] table (`market`). The text also bumps that
    market's `version`. Nothing is applied. `live_policy`: what the market runs now ("v0" engine or "p0" fixed rule)."""
    best = pooled.get("best_on_fit")
    if not best:
        return {
            "policy": None,
            "reason": f"Fewer than {scfg['min_trades']} trades on the fit period: no proposal.",
        }
    pp = pooled["policies"]
    v0, win = pp["v0"], pp[best]
    out = {"policy": best, "label": pol[best]["label"], "fit": win["fit"], "check": win["check"], "v0_fit": v0["fit"], "v0_check": v0["check"],
           "verdict": win["verdict"], "toml": None, "market": market, "live_policy": live_policy}  # fmt: skip
    if best == "v0":
        out["reason"] = "v0 did best on the fit period among its variants. Keep v0."
        return out
    confirmed = win["check"].get("n", 0) >= scfg["min_trades"] and (
        win["check"].get("monthly") or -9
    ) > (v0["check"].get("monthly") or 9)
    out["confirmed"] = bool(confirmed)
    out["reason"] = (f"{pol[best]['label']} did best on the fit period ({win['fit']['monthly']:+.2%} a month against v0's {v0['fit']['monthly']:+.2%}). "
                     + ("The check period agrees." if confirmed else "The check period does not confirm it (or has too few trades): treat it as a hint, not a result.")
                     + " Only this one number changes; combinations were not tested.")  # fmt: skip
    base_text = (exits.CONFIG_DIR / "exits.toml").read_text()
    where = f" [{market}]" if market else ""
    note = (f"# PROPOSED by the Exit study ({dt.date.today():%Y-%m-%d}). NOT active: review it, then copy it over config/exits.toml yourself.\n"
            f"# Change from{where} v{xcfg['version']}: {pol[best]['label']}. Chosen on the fit period; check-period verdict: {win['verdict']}.")  # fmt: skip
    out["toml"] = render_toml(
        base_text, xcfg["version"] + 1, [tuple(o) for o in pol[best]["overrides"]], note, market=market
    )
    return out


def run(conn, market: str, years: int | None = None, *, scfg: dict | None = None) -> dict:
    """Loads the liquid universe's prices (plus history for the indicators) and runs the study."""
    from . import data

    paper.float_numeric(conn)
    scfg = scfg or load_config()
    years = years or int(scfg["years"])
    end = conn.execute(
        "SELECT max(o.trade_date) FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s", (market,)).fetchone()[0]  # fmt: skip
    if end is None:
        return {"ok": False, "reason": f"no {market} prices yet"}
    start = end - dt.timedelta(days=365 * years)
    px = data.prices(market, start, end, universe=f"{market}_LIQ", history_days=400, conn=conn)
    if px.empty:
        return {"ok": False, "reason": f"no {market}_LIQ universe snapshots in this period"}
    events, sectors = movers.inputs(conn, market, start - dt.timedelta(days=400), end)
    r = study(conn, market, px, events, sectors, scfg=scfg)
    return (
        r | {"years": years, "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
        if r.get("ok")
        else r
    )


# ----------------------------------------------------------------------------- storage and report
def save(conn, r: dict) -> int:
    import json

    row = conn.execute(
        "INSERT INTO exit_study_runs (market, exit_version, window_start, window_end, result) VALUES (%s, %s, %s, %s, %s::jsonb) RETURNING id",
        (
            r["market"],
            r["exit_version"],
            r["window"][0],
            r["window"][1],
            json.dumps(r, default=_jsonable),
        ),
    ).fetchone()
    conn.commit()
    return row[0]


def latest(conn, market: str) -> dict | None:
    row = conn.execute(
        "SELECT result, id, created_at FROM exit_study_runs WHERE market = %s ORDER BY created_at DESC, id DESC LIMIT 1",
        (market,),
    ).fetchone()
    if row is None:
        return None
    return row[0] | {"run_id": row[1], "stored_at": row[2].isoformat(timespec="seconds")}


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (dt.date, dt.datetime, pd.Timestamp)):
        return o.isoformat()
    raise TypeError(f"not serialisable: {type(o)}")


def hold_lines(hold: dict, min_n: int) -> list[str]:
    """The P_hold block of one entry set (check period): the numbers of the hold-until-profit style next to P0 and P1 on the same entries."""
    pc = lambda v: "—" if v is None else f"{v:+.2%}"
    L = ["", "  P_hold (no stop), check period, same entries as the P0 / P1 columns",
         f"  {'Variant':44} {'n':>5} {'avg':>8} {'won':>5} {'/month':>8} {'worst5%':>8} {'under avg':>9} {'under max':>9} {'still under':>11} {'P0 /mo':>8} {'P1 /mo':>8} {'H10 /mo':>8}"]  # fmt: skip
    for h in hold.values():
        c = h["check"]["hold"]
        if c.get("n", 0) == 0:
            L.append(f"  {h['label'][:44]:44} (no check trades)")
            continue
        few = f"  (<{min_n}: no verdict)" if c["n"] < min_n else ""
        L.append(f"  {h['label'][:44]:44} {c['n']:>5} {pc(c['avg']):>8} {c['hit']:>5.0%} {pc(c['monthly']):>8} {pc(c['worst5']):>8} "
                 f"{c['under_avg']:>8.0f}d {c['under_worst']:>8}d {c['still_under']:>11.0%} {pc(h['check']['p0'].get('monthly')):>8} "
                 f"{pc(h['check']['v0'].get('monthly')):>8} {pc((h['check'].get('h10') or {}).get('monthly')):>8}{few}")  # fmt: skip
    return L


def text_report(r: dict) -> str:
    if not r.get("ok"):
        return f"Exit study: {r.get('reason')}"
    pc = lambda v: "—" if v is None else f"{v:+.2%}"
    L = [f"Exit study · {r['market']} · {r['window'][0]} to {r['window'][1]} · exit rules v{r['exit_version']} · position {r['capital']:,.0f} · costs {r['cost_model']}",
         f"Entries followed: {r['entries_followed']} ({r['entries_dropped']} left out). " + ", ".join(f"{SETS[k]}: {v}" for k, v in r["entries"].items()), ""]  # fmt: skip
    mn = r["params"]["min_trades"]
    for sname in ("pooled", "movers", "recommended", "paper", "returns", "random"):
        s = r["sets"].get(sname)
        if not s or not s.get("n_entries"):
            continue
        band = s["bands"].get("check")
        L.append(f"== {s['label']} · {s['n_entries']} entries · fit {s['fit_n']} / check {s['check_n']}"
                 + (f" · random-exit luck band on check {pc(band[0])}..{pc(band[2])}" if band else ""))  # fmt: skip
        L.append(
            f"{'Policy':46} {'fit/mo':>8} {'chk avg':>8} {'median':>8} {'won':>5} {'worst5%':>8} {'days':>5} {'chk/mo':>8} {'capt':>6} {'giveb':>6} {'n':>5}  verdict"
        )
        for pk, p in s["policies"].items():
            c, fi = p["check"], p["fit"]
            lab = next(x["label"] for x in r["policies"] if x["key"] == pk)
            mark = " ← best on fit" if pk == s["best_on_fit"] else ""
            if c.get("n", 0) == 0:
                L.append(f"{lab[:46]:46} (no check trades)")
                continue
            L.append(f"{lab[:46]:46} {pc(fi.get('monthly')):>8} {pc(c['avg']):>8} {pc(c['median']):>8} {c['hit']:>5.0%} {pc(c['worst5']):>8} {c['days']:>5.1f} "
                     f"{pc(c['monthly']):>8} {'—' if c['capture'] is None else format(c['capture'], '.0%'):>6} {pc(c['giveback']):>6} {c['n']:>5}  "
                     f"{p['verdict'] if p['verdict'] != 'too_few' else f'no verdict (<{mn})'}{mark}")  # fmt: skip
        if s.get("hold"):
            L += hold_lines(s["hold"], mn)
        L.append("")
    if r.get("small_position"):
        L += ["Small positions (the 5,000 position of this study is too small to split at the first target in India):", "  " + r["small_position"]["text"], ""]
    pr = r["proposal"]
    L.append("Proposal (never applied automatically):")
    L.append(f"  {pr.get('reason')}")
    if pr.get("toml"):
        L += [
            "",
            f"----- proposed config/exits.toml ([{r['market']}] v{r['exit_version'] + 1}) -----",
            pr["toml"],
        ]
    L += ["", *[f"Note: {n}" for n in r["notes"]]]
    return "\n".join(L)
