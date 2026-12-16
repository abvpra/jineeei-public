"""New listings (spec claude/jineeei-new-listings-spec.md): lock-up estimates, the study of the two rules, and the
helpers the Evaluator and the pool use.

Lock-ups are estimates from typical rules (config/new_listings.toml), stored as estimated rows in `lockups`; they apply to
`listing_kind` ipo and unknown (the owner can set it) and never to adr_listing or direct listings.
"""

from __future__ import annotations

import datetime as dt
import logging
import tomllib

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR
from . import data, features, movers

log = logging.getLogger(__name__)

KINDS = ("ipo", "adr_listing", "direct", "unknown")
LOCKUP_NAMES = {
    "us_180": "IPO lock-up (180 days)", "in_anchor_30": "anchor investors (first half)", "in_anchor_90": "anchor investors (rest)",
    "in_pre_ipo_6m": "pre-IPO shareholders (6 months)", "in_promoter_18m": "promoters (18 months)",
}  # fmt: skip
START = {"US": dt.date(2016, 1, 1), "IN": dt.date(2021, 1, 1)}
AGE_BUCKETS = [(20, 60), (60, 120), (120, 252)]
MIN_EVENTS = 30
NEW_AGE = 252  # sessions: younger than a year counts as a new listing
REPS = 300
FIT_SHARE = 0.6


def load_config() -> dict:
    with open(CONFIG_DIR / "new_listings.toml", "rb") as f:
        return tomllib.load(f)


# ------------------------------------------------------------------ lock-ups
def lockup_dates(market: str, listed_on: dt.date, cfg: dict | None = None) -> list[tuple[dt.date, str, float | None]]:
    """(unlock date, kind, share of equity if known) estimated from the listing date."""
    cfg = cfg or load_config()
    if market == "US":
        return [(listed_on + dt.timedelta(days=d), "us_180", None) for d in cfg["us"]["lockup_days"]]
    c = cfg["in"]
    ts = pd.Timestamp(listed_on)
    return [
        (listed_on + dt.timedelta(days=c["anchor_30"]), "in_anchor_30", None),
        (listed_on + dt.timedelta(days=c["anchor_90"]), "in_anchor_90", None),
        ((ts + pd.DateOffset(months=c["pre_ipo_months"])).date(), "in_pre_ipo_6m", None),
        ((ts + pd.DateOffset(months=c["promoter_months"])).date(), "in_promoter_18m", None),
    ]


def refresh_lockups(conn, market: str | None = None, cfg: dict | None = None) -> dict:
    """Rewrites the estimated rows for every ipo / unknown stock listed since the market's start of history."""
    cfg = cfg or load_config()
    out = {}
    for m in ([market] if market else ["US", "IN"]):
        rows = conn.execute(
            "SELECT symbol, listed_on FROM instruments WHERE market = %s AND listed_on >= %s AND listing_kind IN ('ipo', 'unknown')",
            (m, START[m]),
        ).fetchall()
        conn.execute("DELETE FROM lockups WHERE market = %s AND estimated", (m,))
        n = 0
        with conn.cursor() as cur:
            for sym, listed in rows:
                for d, kind, share in lockup_dates(m, listed, cfg):
                    cur.execute("INSERT INTO lockups (market, symbol, unlock_date, kind, share_pct, source, estimated) VALUES (%s,%s,%s,%s,%s,'rule',TRUE) "
                                "ON CONFLICT DO NOTHING", (m, sym, d, kind, share))
                    n += 1
        out[m] = {"stocks": len(rows), "dates": n}
    conn.commit()
    return out


def set_kind(conn, market: str, symbol: str, kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    n = conn.execute("UPDATE instruments SET listing_kind = %s, listing_kind_set = TRUE WHERE market = %s AND symbol = %s",
                     (kind, market, symbol.upper())).rowcount  # the owner's choice: the classifier never changes it
    if not n:
        raise LookupError(f"{symbol} is not a stock we have in this market")
    if kind in ("adr_listing", "direct"):
        conn.execute("DELETE FROM lockups WHERE market = %s AND symbol = %s AND estimated", (market, symbol.upper()))
    conn.commit()


def stitch_when_issued(conn, market: str = "US") -> list[dict]:
    """A when-issued ticker (the real one plus a trailing V, SKHYV -> SKHY) trades on the first day or two of a listing, then
    stops. Its bars belong to the real instrument, so they are moved there (dates the real one already has are kept as they
    are), and the when-issued line is switched off. Only when the real ticker's first bar comes within 5 days after the
    when-issued one's last bar, so a stock that merely ends in V is left alone."""
    out = []
    pairs = conn.execute(
        """SELECT w.id, w.symbol, b.id, b.symbol FROM instruments w
           JOIN instruments b ON b.market = w.market AND b.symbol = left(w.symbol, -1) AND b.id <> w.id
           WHERE w.market = %s AND w.symbol ~ '^[A-Z]{2,5}V$' AND w.active
             AND EXISTS (SELECT 1 FROM ohlcv_daily o WHERE o.instrument_id = w.id)""", (market,)).fetchall()  # fmt: skip
    for wid, wsym, bid, bsym in pairs:
        w_first, w_last = conn.execute("SELECT min(trade_date), max(trade_date) FROM ohlcv_daily WHERE instrument_id = %s", (wid,)).fetchone()
        b_first = conn.execute("SELECT min(trade_date) FROM ohlcv_daily WHERE instrument_id = %s", (bid,)).fetchone()[0]
        if b_first is None or not 0 <= (b_first - w_last).days <= 5:  # the real ticker starts right after the when-issued one stops
            continue
        moved = conn.execute(
            "UPDATE ohlcv_daily w SET instrument_id = %s WHERE w.instrument_id = %s AND NOT EXISTS "
            "(SELECT 1 FROM ohlcv_daily b WHERE b.instrument_id = %s AND b.trade_date = w.trade_date)", (bid, wid, bid)).rowcount  # fmt: skip
        conn.execute("DELETE FROM ohlcv_daily WHERE instrument_id = %s", (wid,))  # same-day duplicates: the real ticker wins
        conn.execute("UPDATE instruments SET active = FALSE, delisted_on = %s WHERE id = %s", (w_last, wid))
        conn.execute("UPDATE instruments SET listed_on = LEAST(COALESCE(listed_on, %s), %s) WHERE id = %s", (w_first, w_first, bid))
        out.append({"from": wsym, "to": bsym, "bars_moved": moved, "first_day": w_first})
    conn.commit()
    return out


def upcoming(conn, market: str, symbol: str, start: dt.date, end: dt.date) -> list[dict]:
    rows = conn.execute(
        "SELECT unlock_date, kind, share_pct, estimated FROM lockups WHERE market = %s AND symbol = %s AND unlock_date BETWEEN %s AND %s ORDER BY 1",
        (market, symbol, start, end),
    ).fetchall()
    return [{"date": d, "kind": k, "what": LOCKUP_NAMES.get(k, k), "share_pct": s, "estimated": e} for d, k, s, e in rows]


# ------------------------------------------------------------------ the study
def _events(df: pd.DataFrame, col: str) -> pd.Series:
    """Fire days of a rule, one per run (a stock firing again within 5 sessions is the same event)."""
    fired = df[col].notna()
    d = df.assign(f=fired).sort_values(["symbol", "as_of"])
    prev = d.groupby("symbol")["f"].shift(fill_value=False)
    prev2 = d.groupby("symbol")["f"].shift(2, fill_value=False)
    first = d["f"] & ~prev & ~prev2
    return first.reindex(df.index).fillna(False)


def _stats(x: pd.DataFrame, cost: float) -> dict:
    if not len(x):
        return {"n": 0, "touch": None, "avg": None, "worst5": None}
    tr = x["trade10_10"].astype(float) - cost
    return {"n": len(x), "touch": float((x["touch10_10"] == 1).mean()), "avg": float(tr.mean()),
            "worst5": float(np.percentile(tr, 5)) if len(tr) >= 20 else None}  # fmt: skip


def _luck(pool: pd.DataFrame, n: int, cost: float, rng, reps: int = REPS) -> list[float] | None:
    if n < MIN_EVENTS or len(pool) < n:
        return None
    tr = pool["trade10_10"].astype(float).to_numpy() - cost
    sims = [rng.choice(tr, n, replace=False).mean() for _ in range(reps)]
    return [float(v) for v in np.percentile(sims, [2.5, 50, 97.5])]


def study(rconn, market: str, reps: int = REPS, seed: int = 0) -> dict:
    """The two rules against random days of equally young stocks (same dates' pool), by age and listing kind, with
    fit / check, then the average move around lock-up expiries."""
    cost = movers.COSTS[market]
    df = data.query(
        """SELECT f.as_of, f.symbol, f.age, f.rule_listing_breakout, f.rule_listing_momentum, l.touch10_10, l.trade10_10,
                  coalesce(i.listing_kind, 'unknown') AS listing_kind
           FROM features_daily f
           JOIN labels_daily l ON l.market = f.market AND l.as_of = f.as_of AND l.symbol = f.symbol
           LEFT JOIN instruments i ON i.market = f.market AND i.symbol = f.symbol
           WHERE f.market = %s AND f.new_listing = 1 AND f.age >= 20 AND l.trade10_10 IS NOT NULL
           ORDER BY f.as_of""",
        (market,), rconn,
    )
    out: dict = {"market": market, "rows": len(df), "cost": cost, "rules": {}}
    if df.empty:
        out["note"] = (f"No labelled new-listing days yet. Run `jineeei features --market {market} --rebuild --from <date>` "
                       "after the update (the young-stock columns are new), then run this again.")  # fmt: skip
        out["lockups"] = lockup_study(rconn, market)
        return out
    df["as_of"] = pd.to_datetime(df["as_of"])
    cut = df["as_of"].quantile(FIT_SHARE)
    rng = np.random.default_rng(seed)
    out["split"] = str(pd.Timestamp(cut).date())
    out["base"] = _stats(df, cost)
    for rule in ("rule_listing_breakout", "rule_listing_momentum"):
        ev = df[_events(df, rule)]
        fit, chk = ev[ev["as_of"] <= cut], ev[ev["as_of"] > cut]
        pool_chk = df[df["as_of"] > cut]
        s_chk = _stats(chk, cost)
        band = _luck(pool_chk, len(chk), cost, rng, reps)
        verdict = "too_few" if band is None else ("above" if s_chk["avg"] > band[2] else "below" if s_chk["avg"] < band[0] else "inside")
        by_age = []
        for lo, hi in AGE_BUCKETS:
            sub = ev[(ev["age"] >= lo) & (ev["age"] < hi)]
            by_age.append({"age": f"{lo}-{hi}", **_stats(sub, cost)})
        by_kind = [{"kind": k, **_stats(g, cost)} for k, g in ev.groupby("listing_kind")]
        out["rules"][rule.replace("rule_", "")] = {"events": len(ev), "fit": _stats(fit, cost), "check": s_chk, "band": band,
                                                   "verdict": verdict, "by_age": by_age, "by_kind": by_kind}  # fmt: skip
    out["lockups"] = lockup_study(rconn, market)
    return out


def lockup_study(rconn, market: str, before: int = 5, after: int = 10) -> dict:
    """Average return (minus the benchmark's) from `before` sessions before to `after` sessions after each past estimated
    lock-up date: is the expiry a risk worth a flag?"""
    lk = data.query("SELECT symbol, unlock_date, kind FROM lockups WHERE market = %s AND unlock_date < current_date - 20", (market,), rconn)
    if lk.empty:
        return {"n": 0, "note": "no past lock-up dates stored (run `jineeei new-listings --lockups`)"}
    start = pd.Timestamp(lk["unlock_date"].min()).date() - dt.timedelta(days=15)
    end = dt.date.today()
    px = data.prices(market, start, end, symbols=sorted(lk["symbol"].unique()), conn=rconn)
    if px.empty:
        return {"n": 0, "note": "no prices for the stocks with lock-up dates"}
    close = px.pivot_table(index="trade_date", columns="symbol", values="adj_close", aggfunc="last").sort_index()
    close.index = pd.to_datetime(close.index)
    bench = features.benchmark(rconn, market, start, end)
    bench = bench.reindex(close.index).ffill()
    rows = []
    for r in lk.itertuples():
        if r.symbol not in close.columns:
            continue
        i = int(np.searchsorted(close.index.to_numpy("datetime64[ns]"), pd.Timestamp(r.unlock_date).to_datetime64()))
        if i - before < 0 or i + after >= len(close):
            continue
        s = close[r.symbol]
        a, b = s.iloc[i - before], s.iloc[i + after]
        if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
            continue
        rel = b / a - 1
        if len(bench) and np.isfinite(bench.iloc[i - before]) and np.isfinite(bench.iloc[i + after]):
            rel -= bench.iloc[i + after] / bench.iloc[i - before] - 1
        rows.append({"kind": r.kind, "rel": float(rel)})
    if not rows:
        return {"n": 0, "note": "no lock-up date has prices around it yet"}
    d = pd.DataFrame(rows)
    return {"n": len(d), "avg": float(d["rel"].mean()), "share_down": float((d["rel"] < 0).mean()),
            "by_kind": [{"kind": k, "n": len(g), "avg": float(g["rel"].mean())} for k, g in d.groupby("kind")],
            "window": f"{before} sessions before to {after} after, minus the benchmark",
            "verdict": "too_few" if len(d) < MIN_EVENTS else ("risk" if d["rel"].mean() < -0.02 else "no clear effect")}  # fmt: skip


def text_report(r: dict) -> str:
    lines = [f"New listings — {r['market']}: {r['rows']} labelled days of stocks 20-252 sessions old (costs {r['cost']:.2%} round trip)"]
    if r.get("note"):
        lines.append(r["note"])
    if r.get("base"):
        b = r["base"]
        lines.append(f"  all young-stock days: touch +10% in 10 sessions {b['touch']:.0%}, average trade after costs {b['avg']:+.2%} (split {r['split']})")
    for name, x in r["rules"].items():
        c = x["check"]
        band = f"{x['band'][0]:+.2%}..{x['band'][2]:+.2%}" if x["band"] else "—"
        avg = f"{c['avg']:+.2%}" if c["avg"] is not None else "—"
        lines.append(f"\n{name}: {x['events']} events; check period n={c['n']} avg {avg}, luck band {band} -> {x['verdict']}")
        lines.append("  by age: " + "; ".join(f"{a['age']}: n={a['n']}" + (f" avg {a['avg']:+.2%}" if a["avg"] is not None else "") for a in x["by_age"]))
        lines.append("  by kind: " + "; ".join(f"{k['kind']}: n={k['n']}" + (f" avg {k['avg']:+.2%}" if k["avg"] is not None else "") for k in x["by_kind"]))
    lk = r.get("lockups") or {}
    if lk.get("n"):
        lines.append(f"\nLock-up expiry ({lk['window']}): n={lk['n']}, average {lk['avg']:+.2%}, down in {lk['share_down']:.0%} -> {lk['verdict']}")
    elif lk.get("note"):
        lines.append(f"\nLock-ups: {lk['note']}")
    return "\n".join(lines)
