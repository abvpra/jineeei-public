"""Synthetic prices and catalyst items for the news-catalyst study tests."""

import numpy as np
import pandas as pd

from jineeei.research import news_study as ns

IST = "Asia/Kolkata"


def build(n_stocks=120, days=500, events=200, seed=3, day1_run=0.0, drift_after=0.0, gap=0.01, big_gap_share=0.0, big_gap=0.06, big_gap_run=0.0):
    """Daily bars for n_stocks, and `events` planted catalyst events (one per stock and time, at least 60 sessions apart per stock).
    A planted event: open on day T = previous close x (1 + gap); day-1 open -> close = `day1_run`; days T+1..T+4 drift `drift_after` open -> close.
    With `big_gap_share`, that share of events gets `big_gap` as its gap and `big_gap_run` as day-1 run instead (the small-gap / large-gap question).
    Returns (px, items): px has open/high/low/close/adj columns, items the news_catalyst_items columns the study reads."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days)
    O = np.zeros((days, n_stocks))
    C = np.zeros((days, n_stocks))
    prev = np.full(n_stocks, 100.0)
    plan = {}
    placed = {}
    tries = 0
    while len(plan) < events and tries < events * 50:
        tries += 1
        k = int(rng.integers(0, n_stocks))
        T = int(rng.integers(70, days - 30))
        if all(abs(T - t) > 60 for t in placed.get(k, [])):
            placed.setdefault(k, []).append(T)
            big = rng.random() < big_gap_share
            plan[(T, k)] = (big_gap if big else gap, big_gap_run if big else day1_run)
    for t in range(days):
        g = rng.normal(0, 0.004, n_stocks)
        r = rng.normal(0, 0.012, n_stocks)
        for (T, k), (gp, run) in plan.items():
            if t == T:
                g[k], r[k] = gp, run + rng.normal(0, 0.012)
            elif T < t <= T + 4:
                r[k] += drift_after
        O[t] = prev * (1 + g)
        C[t] = O[t] * (1 + r)
        prev = C[t]
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.004, O.shape)))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.004, O.shape)))
    rows = []
    for k in range(n_stocks):
        for t, d in enumerate(dates):
            rows.append((d, k, f"S{k:03d}", O[t, k], H[t, k], L[t, k], C[t, k], 1e6, True, C[t, k], 1.0))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "high", "low", "close", "volume", "in_universe", "adj_close", "adj_factor"])
    items = []
    for (T, k), (gp, run) in sorted(plan.items()):
        pub = pd.Timestamp(dates[T - 1]).tz_localize(IST) + pd.Timedelta(hours=16, minutes=30)  # after the close of the session before
        items.append((f"S{k:03d}", pub.to_pydatetime(), dates[T].date(), dates[T - 1].date(), "order_win", "large", "after_close", 500.0))
    items = pd.DataFrame(items, columns=["symbol", "published_at", "first_session", "ref_session", "type", "bucket", "release_timing", "amount"])
    return px, items.sort_values("published_at").reset_index(drop=True), plan


def panel_events(**kw):
    px, items, plan = build(**kw)
    panel = ns.NewsPanel(px)
    ev, counts = ns.events_from_items(panel, items)
    return px, items, plan, panel, ev, counts
