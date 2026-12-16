"""News-catalyst study: what is tradable AFTER the gap? (advice / research only)

Events: every stored catalyst (news_catalyst_items) of a stock with prices, one per (stock, day 1, type). Day 1 = the first session whose OPEN
comes after the item was published, so an item published after the close never enters that day (point in time, nothing is read from after the
publish stamp). `ref` = the session of the last close before publication.

  gap          open(day 1) / close(ref) - 1. NOT tradable: by the open the price already holds it. Reported, never traded.
  o1 o5 o20    buy the day-1 open, hold 1 / 5 / 20 sessions (1 = sell the day-1 close)
  c5 c20       buy the day-1 close, hold 5 / 20 sessions
  *_skipX      the same, but no trade when the gap is above X (5% / 10%); the trade count falls, so the average is over the trades taken
All returns are after the market's round-trip cost (movers.COSTS), per unit of the trade's value.

Per type x materiality x release timing (and every coarser cell): hit rate, average after costs, median, worst 5% (mean of the worst 5% of trades),
n. Luck band: for every event `reps` random liquid stocks on the same days get the same trade (the stock's own gap decides its skip); the 2.5 /
50 / 97.5 percentiles of the cell means over the draws are the band. Fit / check: the first 60% of the events by publish time choose, the last
40% check; a cell needs 30 events in a period for a verdict. Nothing here changes a status: the verdict row proposes, the owner decides.
"""

from __future__ import annotations

import datetime as dt
import json
from itertools import product

import numpy as np
import pandas as pd

from . import movers
from .news_extract import TYPES, load_config
from .news_materiality import BUCKETS, RANK

BUCKET_ORDER = (*BUCKETS, "unsized")
TIMINGS = ("pre_open", "market_hours", "after_close", "holiday")


def variant_keys(sc: dict) -> list[str]:
    ks = [f"o{h}" for h in sc["horizons_open"]] + [f"c{h}" for h in sc["horizons_close"]]
    sk = [f"{k}_skip{round(x * 100)}" for x in sc["skip_gap"] for k in ks if k[1:] not in ("1",)]
    return ks + sk


def label(key: str) -> str:
    base, _, skip = key.partition("_skip")
    kind, h = base[0], base[1:]
    s = (f"buy the day-1 open, hold {h} session{'s' if h != '1' else ''}" if kind == "o" else f"buy the day-1 close, hold {h} sessions")
    return s + (f", skip if the gap is above {skip}%" if skip else "")


# ----------------------------------------------------------------------------- prices
class NewsPanel:
    """Wide matrices of split-adjusted opens and closes, the liquid mask and the symbol -> column map."""

    def __init__(self, px: pd.DataFrame):
        w = movers.wide_frames(px)
        self.index = pd.DatetimeIndex(w["close"].index)
        self.cols = w["close"].columns
        self.symbols = px.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")["symbol"]
        self.C = w["close"].to_numpy(dtype=float)
        self.O = w["open"].to_numpy(dtype=float) * w["factor"].fillna(1.0).to_numpy(dtype=float)  # adj_close = close x factor, so adj open = open x factor
        fac = w["factor"].fillna(1.0).to_numpy(dtype=float)
        for name, col in (("H", "high"), ("L", "low")):  # adjusted high / low of the day (the day-1 intraday study)
            if col in px.columns:
                wide = px.pivot_table(index="trade_date", columns="instrument_id", values=col, aggfunc="last").sort_index()
                setattr(self, name, wide.reindex(index=w["close"].index, columns=self.cols).to_numpy(dtype=float) * fac)
            else:
                setattr(self, name, np.full_like(self.C, np.nan))
        self.M = w["member"].to_numpy().astype(bool)
        self.Cf = pd.DataFrame(self.C).ffill().to_numpy()
        pos = {iid: k for k, iid in enumerate(self.cols)}
        self.sym_cols: dict[str, list[int]] = {}
        for iid, s in self.symbols.items():
            if iid in pos:
                self.sym_cols.setdefault(s, []).append(pos[iid])
        self.day_pos = {d.date(): i for i, d in enumerate(self.index)}

    @property
    def n(self) -> int:
        return len(self.index)


# ----------------------------------------------------------------------------- events
def events_from_items(panel: NewsPanel, items: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per (stock, day 1, type). Items whose stock has no prices, or whose day 1 / ref session is not a trading day of the stock, are counted
    and left out. Columns: k, t1 (day-1 index), tr (ref index), published_at, symbol, type, bucket, timing, amount, gap."""
    counts = {"items": len(items), "no_prices": 0, "no_session": 0, "no_price_that_day": 0, "duplicates": 0, "events": 0}
    rows = []
    for it in items.itertuples(index=False):
        cols = panel.sym_cols.get(it.symbol)
        if not cols:
            counts["no_prices"] += 1
            continue
        t1, tr = panel.day_pos.get(pd.Timestamp(it.first_session).date()), panel.day_pos.get(pd.Timestamp(it.ref_session).date())
        if t1 is None or tr is None or tr >= t1:
            counts["no_session"] += 1
            continue
        k = next((c for c in cols if np.isfinite(panel.O[t1, c]) and np.isfinite(panel.Cf[tr, c])), None)
        if k is None:
            counts["no_price_that_day"] += 1
            continue
        rows.append((k, t1, tr, it.published_at, it.symbol, it.type, it.bucket or "unsized", it.release_timing,
                     None if it.amount is None or it.amount != it.amount else float(it.amount)))  # fmt: skip
    ev = pd.DataFrame(rows, columns=["k", "t1", "tr", "published_at", "symbol", "type", "bucket", "timing", "amount"])
    if ev.empty:
        return ev, counts
    ev["_b"] = ev["bucket"].map(lambda b: RANK.get(b, -1))
    ev["_a"] = ev["amount"].fillna(-1.0)
    ev = ev.sort_values(["_b", "_a"], ascending=False).drop_duplicates(["k", "t1", "type"]).drop(columns=["_b", "_a"])
    counts["duplicates"] = len(rows) - len(ev)
    ev = ev.sort_values("published_at").reset_index(drop=True)
    counts["events"] = len(ev)
    ev["gap"] = panel.O[ev["t1"].to_numpy(), ev["k"].to_numpy()] / panel.Cf[ev["tr"].to_numpy(), ev["k"].to_numpy()] - 1
    return ev, counts


# ----------------------------------------------------------------------------- outcomes
def outcome_arrays(panel: NewsPanel, k: np.ndarray, t1: np.ndarray, tr: np.ndarray, sc: dict, cost: float) -> dict[str, np.ndarray]:
    """The gap and every trade variant for rows (stock column, day-1 index, ref index). NaN where a later session is not there yet, a price is
    missing, or the trade is skipped by its gap rule."""
    n = panel.n
    O0, C1, Cr = panel.O[t1, k], panel.C[t1, k], panel.Cf[tr, k]
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = O0 / Cr - 1
        out: dict[str, np.ndarray] = {"gap": gap}
        base: dict[str, np.ndarray] = {}
        for h in sc["horizons_open"]:
            idx = t1 + h - 1
            r = np.clip(panel.Cf[np.minimum(idx, n - 1), k] / O0 - 1 - cost, -0.95, 3.0)
            r[idx >= n] = np.nan
            base[f"o{h}"] = r
        for h in sc["horizons_close"]:
            idx = t1 + h
            r = np.clip(panel.Cf[np.minimum(idx, n - 1), k] / C1 - 1 - cost, -0.95, 3.0)
            r[idx >= n] = np.nan
            base[f"c{h}"] = r
    for key, r in base.items():
        r = r.astype(float)
        r[~np.isfinite(gap)] = np.nan
        out[key] = r
        if key[1:] != "1":
            for x in sc["skip_gap"]:
                out[f"{key}_skip{round(x * 100)}"] = np.where(gap > x, np.nan, r)
    return out


def real_outcomes(panel: NewsPanel, ev: pd.DataFrame, sc: dict, cost: float) -> dict[str, np.ndarray]:
    return outcome_arrays(panel, ev["k"].to_numpy(), ev["t1"].to_numpy(), ev["tr"].to_numpy(), sc, cost)


def draw_columns(panel: NewsPanel, ev: pd.DataFrame, reps: int, rng) -> np.ndarray:
    """(events, reps) stock columns: random liquid stocks (members the day before day 1, so known before the open) with prices that day. The
    event's own stock is never drawn. -1 where no stock qualifies."""
    E = len(ev)
    t1, tr, own = ev["t1"].to_numpy(), ev["tr"].to_numpy(), ev["k"].to_numpy()
    cols = np.full((E, reps), -1, dtype=np.int32)
    for i in range(E):
        pool = np.flatnonzero(panel.M[tr[i]] & np.isfinite(panel.O[t1[i]]) & np.isfinite(panel.Cf[tr[i]]))
        pool = pool[pool != own[i]]
        if len(pool):
            cols[i] = pool[rng.integers(0, len(pool), size=reps)]
    return cols


def luck_draws(panel: NewsPanel, ev: pd.DataFrame, sc: dict, cost: float, rng, reps: int, cols: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """For each event, `reps` random liquid stocks get the same trade on the same days: arrays of shape (events, reps) per variant."""
    keys = variant_keys(sc)
    E = len(ev)
    t1, tr = ev["t1"].to_numpy(), ev["tr"].to_numpy()
    cols = draw_columns(panel, ev, reps, rng) if cols is None else cols
    draws = {key: np.full((E, reps), np.nan, dtype=np.float32) for key in keys}
    step = max(1, 250_000 // max(E, 1))
    for a in range(0, reps, step):
        b = min(reps, a + step)
        c = cols[:, a:b]
        ok = c >= 0
        res = outcome_arrays(panel, c[ok].astype(int), np.repeat(t1[:, None], b - a, axis=1)[ok], np.repeat(tr[:, None], b - a, axis=1)[ok], sc, cost)
        for key in keys:
            blk = np.full(c.shape, np.nan, dtype=np.float32)
            blk[ok] = res[key]
            draws[key][:, a:b] = blk
    return draws


# ----------------------------------------------------------------------------- cells
def verdict(n: int, avg: float | None, band: list | None, min_n: int) -> str:
    if n < min_n or avg is None or not band:
        return "too_few"
    return "above" if avg > band[2] else "below" if avg < band[0] else "inside"


def _band(draws: np.ndarray, rows: np.ndarray) -> list[float] | None:
    sub = draws[rows]
    sub = sub[np.isfinite(sub).any(axis=1)] if len(sub) else sub
    if not len(sub):
        return None
    m = np.nanmean(sub, axis=0)
    m = m[np.isfinite(m)]
    return [float(x) for x in np.percentile(m, [2.5, 50, 97.5])] if len(m) else None


def cell_stat(key: str, real: dict, draws: dict | None, mask: np.ndarray, min_n: int) -> dict:
    x = real[key][mask]
    x = x[np.isfinite(x)]
    out: dict = {"n": len(x)}
    if len(x):
        p5 = float(np.percentile(x, 5))
        out |= {"avg": float(x.mean()), "median": float(np.median(x)), "hit": float((x > 0).mean()), "p5": p5, "worst5": float(x[x <= p5].mean())}
    band = None
    if draws is not None and len(x) >= min_n:
        band = _band(draws[key], np.flatnonzero(mask & np.isfinite(real[key])))
    out["band"] = band
    out["verdict"] = verdict(len(x), out.get("avg"), band, min_n)
    return out


def gap_stat(real: dict, mask: np.ndarray) -> dict:
    g = real["gap"][mask]
    g = g[np.isfinite(g)]
    if not len(g):
        return {"n": 0}
    return {"n": len(g), "avg": float(g.mean()), "median": float(np.median(g)), "up": float((g > 0).mean()), "above5": float((g > 0.05).mean()),
            "above10": float((g > 0.10).mean())}  # fmt: skip


def _split(ev: pd.DataFrame, share: float) -> tuple[np.ndarray, pd.Timestamp]:
    split = ev["published_at"].sort_values().iloc[min(int(len(ev) * share), len(ev) - 1)]
    return (ev["published_at"] < split).to_numpy(), split


def cell_masks(ev: pd.DataFrame, min_n: int) -> dict[tuple, np.ndarray]:
    """{(type, bucket, timing): mask}, '*' = any, for every cell that holds at least `min_n` events."""
    t, b, g = ev["type"].to_numpy(), ev["bucket"].to_numpy(), ev["timing"].to_numpy()
    ts = ["*", *[x for x in TYPES if (t == x).any()]]
    bs = ["*", *[x for x in BUCKET_ORDER if (b == x).any()]]
    gs = ["*", *[x for x in TIMINGS if (g == x).any()]]
    out = {}
    for ct, cb, cg in product(ts, bs, gs):
        m = np.ones(len(ev), bool)
        if ct != "*":
            m &= t == ct
        if cb != "*":
            m &= b == cb
        if cg != "*":
            m &= g == cg
        if m.sum() >= min_n:
            out[(ct, cb, cg)] = m
    return out


def headline_mask(ev: pd.DataFrame, hl: dict) -> np.ndarray:
    return (ev["type"].isin(hl["types"]) & ev["bucket"].isin(hl["buckets"]) & ev["timing"].isin(hl["timing"])).to_numpy()


def study(panel: NewsPanel, ev: pd.DataFrame, counts: dict, market: str, cfg: dict | None = None, seed: int = 0, reps: int | None = None) -> dict:
    """The whole study on an event table (no database)."""
    cfg = cfg or load_config()
    sc = cfg["study"]
    min_n = int(sc["min_events"])
    if ev.empty or len(ev) < min_n:
        return {"ok": False, "market": market, "counts": counts,
                "reason": f"only {len(ev)} catalyst events with prices; the study needs {min_n}+ (the reader fills more every night, newest first)"}  # fmt: skip
    cost = movers.COSTS.get(market, 0.002)
    rng = np.random.default_rng(seed)
    fit, split = _split(ev, float(sc["fit_share"]))
    real = real_outcomes(panel, ev, sc, cost)
    draws = luck_draws(panel, ev, sc, cost, rng, int(reps or sc["reps"]))
    keys = variant_keys(sc)
    masks = cell_masks(ev, min_n)
    cells = []
    for (ct, cb, cg), m in masks.items():
        row = {"type": ct, "bucket": cb, "timing": cg, "events": {"fit": int((m & fit).sum()), "check": int((m & ~fit).sum()), "all": int(m.sum())},
               "gap": gap_stat(real, m), "outcomes": {}}  # fmt: skip
        for key in keys:
            row["outcomes"][key] = {"fit": cell_stat(key, real, draws, m & fit, min_n), "check": cell_stat(key, real, draws, m & ~fit, min_n),
                                    "all": cell_stat(key, real, None, m, min_n)}  # fmt: skip
        cells.append(row)
    both = [(c, k) for c in cells for k in keys if c["outcomes"][k]["fit"]["n"] >= min_n and c["outcomes"][k]["check"]["n"] >= min_n]
    above = sum(c["outcomes"][k]["fit"]["verdict"] == "above" and c["outcomes"][k]["check"]["verdict"] == "above" for c, k in both)
    below = sum(c["outcomes"][k]["fit"]["verdict"] == "below" and c["outcomes"][k]["check"]["verdict"] == "below" for c, k in both)
    cell_counts = {"cells": len(cells), "variants": len(keys), "with_both_periods": len(both), "above_both": int(above), "below_both": int(below),
                   "expected_one_period": round(float(sc["chance_per_cell"]) * len(both), 1)}  # fmt: skip
    hl = sc["headline"]
    hm = headline_mask(ev, hl)
    hk = hl["variant"]
    head = {"definition": {k: hl[k] for k in ("types", "buckets", "timing", "variant")}, "label": label(hk), "events": int(hm.sum()),
            "fit": cell_stat(hk, real, draws, hm & fit, min_n), "check": cell_stat(hk, real, draws, hm & ~fit, min_n),
            "all": cell_stat(hk, real, None, hm, min_n), "gap": gap_stat(real, hm)}  # fmt: skip
    f, c = head["fit"]["verdict"], head["check"]["verdict"]
    head["verdict"] = ("too_few" if "too_few" in (f, c) else "above" if f == c == "above" else "below" if "below" in (f, c) else "inside")
    day_counts = ev["published_at"].dt.date.value_counts()
    by_type = {t: int((ev["type"] == t).sum()) for t in TYPES if (ev["type"] == t).any()}
    by_cell = ev.groupby(["type", "bucket", "timing"]).size().reset_index(name="n").to_dict("records")
    return {
        "ok": True, "market": market, "counts": counts, "events": len(ev), "fit_events": int(fit.sum()), "check_events": int((~fit).sum()),
        "split": split.date().isoformat(), "window": [ev["published_at"].min().date().isoformat(), ev["published_at"].max().date().isoformat()],
        "cost": cost, "reps": int(reps or sc["reps"]), "by_type": by_type, "event_counts": by_cell, "cells": cells, "cell_counts": cell_counts,
        "headline": head, "gap_all": gap_stat(real, np.ones(len(ev), bool)),
        "clustering": {"busiest_10_days_share": float(day_counts.head(10).sum() / len(ev)), "busiest_day": str(day_counts.index[0]),
                       "busiest_day_events": int(day_counts.iloc[0])},
        "notes": ["the gap is not tradable: a trade starts at the day-1 open, which already holds it",
                  "returns are after the round-trip cost; circuit-limit locks and partial fills are not modelled",
                  "an item published during market hours has its day 1 at the NEXT open; the part of the move already made is in the gap"],
    }


# ----------------------------------------------------------------------------- the stock's own past reactions (the card)
def gross_reactions(panel: NewsPanel, k: int, t1s: list[int], trs: list[int]) -> dict:
    """Median gap, day-1 open->close and the 5-session drift (day-1 open to the close of the 5th session), before costs, over a stock's past
    events (indices into the panel). n = events with all three."""
    g, d1, d5 = [], [], []
    n = panel.n
    for t1, tr in zip(t1s, trs, strict=True):
        o, c1, cr = panel.O[t1, k], panel.C[t1, k], panel.Cf[tr, k]
        if not (np.isfinite(o) and np.isfinite(c1) and np.isfinite(cr)) or t1 + 4 >= n:
            continue
        g.append(o / cr - 1)
        d1.append(c1 / o - 1)
        d5.append(panel.Cf[t1 + 4, k] / o - 1)
    if not g:
        return {"n": 0}
    return {"n": len(g), "median_gap": float(np.median(g)), "median_day1": float(np.median(d1)), "median_drift5": float(np.median(d5))}


# ----------------------------------------------------------------------------- running it
def load_items(conn, market: str, since: dt.date, model: str | None = None) -> pd.DataFrame:
    cfg = load_config()
    model = model or cfg["extract"]["model"]
    rows = conn.execute(
        """SELECT symbol, published_at, first_session, ref_session, type, bucket, release_timing, amount FROM news_catalyst_items
           WHERE market = %s AND model = %s AND published_at >= %s AND first_session IS NOT NULL AND ref_session IS NOT NULL
           ORDER BY published_at""", (market, model, since)).fetchall()  # fmt: skip
    return pd.DataFrame(rows, columns=["symbol", "published_at", "first_session", "ref_session", "type", "bucket", "release_timing", "amount"])


def load(conn, market: str, years: int) -> dict:
    from . import data
    from . import results_study as rs

    end = rs.last_session(conn, market)
    if end is None:
        return {"ok": False, "reason": f"no {market} prices yet"}
    start = end - dt.timedelta(days=int(365.25 * years))
    items = load_items(conn, market, start)
    if items.empty:
        return {"ok": False, "reason": "no catalyst items stored yet (`jineeei news-extract` reads them, newest first)"}
    px = data.prices(market, start, end, universe=f"{market}_LIQ", history_days=10, conn=conn)
    extra = sorted(set(items["symbol"]) - set(px["symbol"].unique())) if not px.empty else sorted(set(items["symbol"]))
    if extra:
        more = data.prices(market, start, end, symbols=extra, history_days=10, conn=conn)
        if not more.empty:
            more["in_universe"] = False
            px = pd.concat([px, more], ignore_index=True) if not px.empty else more
    if px.empty:
        return {"ok": False, "reason": f"no {market} prices in this period"}
    return {"ok": True, "px": px, "items": items, "end": end}


def run(conn, market: str, years: int | None = None, cfg: dict | None = None, inp: dict | None = None) -> dict:
    cfg = cfg or load_config()
    years = years or int(cfg["study"]["years"])
    inp = inp or load(conn, market, years)
    if not inp.get("ok"):
        return inp
    panel = NewsPanel(inp["px"])
    ev, counts = events_from_items(panel, inp["items"])
    r = study(panel, ev, counts, market, cfg)
    return r | {"years": years, "computed": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}


def save(conn, r: dict, kind: str = "study") -> int:
    row = conn.execute(
        "INSERT INTO news_catalyst_runs (kind, market, window_start, window_end, result) VALUES (%s, %s, %s, %s, %s::jsonb) RETURNING id",
        (kind, r["market"], r["window"][0], r["window"][1], json.dumps(r, default=str))).fetchone()  # fmt: skip
    conn.commit()
    return row[0]


def latest(conn, market: str, kind: str = "study") -> dict | None:
    row = conn.execute("SELECT result, id, created_at FROM news_catalyst_runs WHERE kind = %s AND market = %s ORDER BY created_at DESC, id DESC LIMIT 1",
                       (kind, market)).fetchone()
    return None if row is None else row[0] | {"run_id": row[1], "stored_at": row[2].isoformat(timespec="seconds")}


# ----------------------------------------------------------------------------- text
def _pc(v) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _stat_line(key: str, o: dict) -> str:
    if not o.get("n"):
        return f"    {label(key)}: no trades"
    band = f", luck band {_pc(o['band'][0])}..{_pc(o['band'][2])}" if o.get("band") else ""
    return (f"    {label(key)}: n {o['n']}, hit {o['hit'] * 100:.0f}%, avg {_pc(o['avg'])}, median {_pc(o['median'])}, "
            f"worst 5% {_pc(o['worst5'])}{band} → {o['verdict']}")  # fmt: skip


def text_report(r: dict) -> str:
    L = [f"News catalysts study · {r['market']}"]
    if not r.get("ok"):
        return L[0] + "\n" + (r.get("reason") or "nothing to show")
    c = r["counts"]
    L.append(f"{r['events']} events ({c['items']} items; {c['no_prices']} without prices, {c['no_session'] + c['no_price_that_day']} without a usable day 1, "
             f"{c['duplicates']} duplicates), {r['window'][0]} to {r['window'][1]}; fit {r['fit_events']} / check {r['check_events']} (split {r['split']}); "
             f"cost {r['cost'] * 100:.2f}% round trip; {r['reps']} luck draws")  # fmt: skip
    g = r["gap_all"]
    L.append(f"Next-open gap (NOT tradable), all events: average {_pc(g['avg'])}, median {_pc(g['median'])}, {g['above5'] * 100:.0f}% above 5%, "
             f"{g['above10'] * 100:.0f}% above 10%")  # fmt: skip
    h = r["headline"]
    d = h["definition"]
    L.append(f"Headline cell (fixed in advance): {', '.join(d['types'])} · {', '.join(d['buckets'])} · {', '.join(d['timing'])} · {h['label']}: "
             f"{h['events']} events → {h['verdict']}")  # fmt: skip
    L.append(_stat_line(d["variant"], h["fit"]).replace("    ", "  fit:   ", 1))
    L.append(_stat_line(d["variant"], h["check"]).replace("    ", "  check: ", 1))
    cc = r["cell_counts"]
    L.append(f"Cells: {cc['cells']} with 30+ events x {cc['variants']} variants; {cc['with_both_periods']} testable in both periods, "
             f"{cc['above_both']} above the band in both, {cc['below_both']} below in both; chance alone gives about {cc['expected_one_period']} above in one period")  # fmt: skip
    for cell in r["cells"]:
        o = cell["outcomes"]
        hits = [k for k in o if o[k]["fit"]["verdict"] == "above" and o[k]["check"]["verdict"] == "above"]
        if hits:
            L.append(f"  confirmed: {cell['type']} / {cell['bucket']} / {cell['timing']} ({cell['events']['all']} events): " + "; ".join(label(k) for k in hits[:4]))
    return "\n".join(L)
