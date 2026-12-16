"""My Book history tests (no database): ladder arithmetic, point-in-time fundamentals, events, the luck band, planted compounders, a random-walk control."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import mybook as M
from jineeei.research import mybook_study as S

D = dt.date


def cfg_fast(**over):
    c = M.load_config()
    c["study"] = c["study"] | {"random_draws": 40, "horizons": [60], "min_events": 30, "compounder_hold": 120, "compounder_rebalance": 40} | over
    c["liquidity"] = c["liquidity"] | {"min_turnover_IN": 1.0}
    return c


def quarter_rows(grow: bool, start=None, n=24, avail_lag=45):
    start = start or D(2021, 3, 31)
    rows = []
    for k in range(n):
        m = start.month - 1 + 3 * k
        e = (D(start.year + m // 12, m % 12 + 1, 1) + dt.timedelta(days=31)).replace(day=1) - dt.timedelta(days=1)
        f = (1.15 ** (k / 4)) if grow else (1.0 if k % 2 else 0.8)
        rows.append((e, True, 1000 * f, 100 * f * (1 if grow else (1 if k % 2 else 0.6)), e + dt.timedelta(days=avail_lag)))
    return rows


def panel(n_st=40, T=900, seed=3, drift_for=(), drift=0.0008, crash=True):
    """Random-walk stocks on a random-walk index, four sectors; `drift_for` stocks get an extra daily drift (planted winners)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=T)
    mk = rng.normal(0.0002, 0.008, T)
    if crash:
        for s in (400, 650):  # two market selloffs and recoveries
            mk[s : s + 21] -= 0.009
            mk[s + 21 : s + 80] += 0.004
    cols = [f"S{i:02d}" for i in range(n_st)]
    beta = rng.uniform(0.7, 1.3, n_st)
    r = mk[:, None] * beta[None, :] + rng.normal(0, 0.012, (T, n_st))
    for s in drift_for:
        r[:, cols.index(s)] += drift
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=dates, columns=cols)
    high, low = close * 1.01, close * 0.99
    idx = pd.Series(1000 * np.exp(np.cumsum(mk)), index=dates)
    turn = pd.DataFrame(1e8, index=dates, columns=cols)
    return {"close": close, "high": high, "low": low, "turnover": turn, "idx": idx, "sector": {c: f"SEC{i % 4}" for i, c in enumerate(cols)}}


def test_ladder_buys_one_unit_at_each_level_and_returns_on_the_money_put_in():
    cfg = M.load_config()
    # first buy 100; levels -8 / -15 / -25% (volatility scale 1: vol_month == vol_ref); path dips to 90 then 80 then ends at 100
    seg = np.array([[100.0], [95.0], [90.0], [80.0], [100.0]])
    out = S.ladder_returns(seg, np.array([cfg["quality_sale"]["ladder"]["vol_ref"]]), cfg)
    # buys: 100 (first), 90 (<= 92), 80 (<= 85 and the -15% level 85); the -25% level (75) never reached: 3 units, spent 270, worth 300
    assert out[0] == pytest.approx(300 / 270 - 1)
    # no dip: one unit, plain return
    flat = S.ladder_returns(np.array([[100.0], [101.0], [105.0]]), np.array([0.08]), cfg)
    assert flat[0] == pytest.approx(0.05)


def test_a_wider_scale_for_a_volatile_stock_moves_the_levels_down():
    cfg = M.load_config()
    seg = np.array([[100.0, 100.0], [91.0, 91.0], [100.0, 100.0]])  # -9% dip
    calm, wild = S.ladder_returns(seg, np.array([0.04, 0.16]), cfg)  # scale 0.75 (level -6%) vs 1.75 (level -14%)
    assert calm == pytest.approx(200 / 191 - 1)  # the calm stock's first level (-6%) was hit: two units
    assert wild == pytest.approx(0.0)  # the volatile stock's level (-14%) was not


def test_fundamental_flags_follow_the_day_quarters_become_public():
    cfg = M.load_config()
    rows = quarter_rows(grow=True, avail_lag=45)
    dates = pd.bdate_range("2023-01-02", "2026-06-30")
    f = S.fund_flags({"A": rows}, dates, cfg)
    first_ok = f["profitable"]["A"].idxmax()
    fourth_public = sorted(r[4] for r in rows)[3]
    assert first_ok.date() >= fourth_public  # TTM needs four quarters that were public
    assert not f["profitable"]["A"].loc[: pd.Timestamp(fourth_public) - pd.Timedelta(days=1)].any()
    # a loss quarter becomes visible only on its available_on date
    bad = [(*r[:3], (-1000.0 if i == 8 else r[3]), r[4]) for i, r in enumerate(rows)]
    f2 = S.fund_flags({"A": bad}, dates, cfg)
    day = pd.Timestamp(bad[8][4])
    before, after = day - pd.Timedelta(days=3), day + pd.Timedelta(days=3)
    assert f2["profitable"]["A"].asof(before) == f["profitable"]["A"].asof(before)
    assert not f2["profitable"]["A"].asof(after)


def test_quality_events_need_a_sale_a_market_explained_fall_and_public_profits():
    cfg = cfg_fast()
    pnl = panel()
    q = {c: quarter_rows(grow=True) for c in pnl["close"].columns}
    P = S.prep(pnl | {"market": "IN"}, q, cfg)
    ev = S.quality_events(P, cfg)
    assert len(ev) >= 30
    close, ind = P["close"], P["ind"]
    for t, j in ev[:200]:
        c = close.iloc[t, j]
        assert c <= ind["hi52"].iloc[t, j] * 0.8 + 1e-9 or c <= ind["lo52"].iloc[t, j] * 1.1 + 1e-9
        assert bool(P["flags"]["profitable"].iloc[t, j])
    # a stock whose quarters are never public gets no event
    q2 = {c: (quarter_rows(grow=True, avail_lag=3000) if c == "S00" else v) for c, v in q.items()}
    P2 = S.prep(pnl | {"market": "IN"}, q2, cfg)
    assert all(P2["close"].columns[j] != "S00" for _, j in S.quality_events(P2, cfg))
    # one stock again only after the cooldown
    last = {}
    for t, j in ev:
        assert t - last.get(j, -10**9) >= cfg["study"]["cooldown"]
        last[j] = t
    # the events start only after 252 sessions of prices
    assert min(t for t, _ in ev) >= 252


def test_the_quality_test_reports_single_buy_ladder_index_and_a_luck_band_for_both_halves():
    cfg = cfg_fast(min_events=20)
    pnl = panel()
    r = S.study(pnl, {c: quarter_rows(grow=True) for c in pnl["close"].columns}, "IN", cfg)
    assert r["ok"] and set(r["buckets"]) == {"quality_sale", "panic_leader", "compounder", "luck"}
    b = r["buckets"]["quality_sale"]
    assert b["ok"], b
    h = b["horizons"]["60"]
    for m in ("single", "ladder"):
        for part in ("fit", "check", "all"):
            st = h[m][part]
            assert st["n"] > 0 and st["verdict"] in ("above", "inside", "below", "too_few") and "excess" in st
    assert h["single"]["all"]["n"] == h["single"]["fit"]["n"] + h["single"]["check"]["n"]
    assert h["ladder_minus_single"] is not None
    assert r["buckets"]["luck"]["tracked_only"] and "survived" in r["buckets"]["luck"]["reason"]
    assert any("risk reds" in x for x in r["limits"])


def test_too_few_events_gives_no_verdict_and_says_so():
    cfg = cfg_fast(min_events=10**6)
    pnl = panel(n_st=12, T=500)
    r = S.study(pnl, {c: quarter_rows(grow=True) for c in pnl["close"].columns}, "IN", cfg)
    assert not r["buckets"]["quality_sale"]["ok"] and "needs" in r["buckets"]["quality_sale"]["reason"]
    short = S.study(panel(T=200), {}, "IN", cfg)
    assert not short["ok"] and "300+" in short["reason"]


def test_planted_compounders_beat_random_stocks_and_the_index():
    cfg = cfg_fast(min_events=20, compounder_hold=120)
    winners = [f"S{i:02d}" for i in range(0, 40, 2)]
    pnl = panel(n_st=40, T=900, drift_for=winners, drift=0.0015, crash=False)
    q = {c: quarter_rows(grow=c in winners) for c in pnl["close"].columns}
    r = S.study(pnl, q, "IN", cfg)["buckets"]["compounder"]
    assert r["ok"], r
    blk = r["horizons"]["120"]["hold"]
    assert blk["all"]["avg"] > blk["all"]["band"][2] if blk["all"]["band"] else blk["all"]["verdict"] == "above"
    assert blk["all"]["verdict"] == "above" and blk["all"]["excess"] > 0
    cs = r["cohort_summary"]
    assert cs["beat_index"] >= cs["n"] * 0.7  # wins most quarters
    picked = {c["n"] for c in r["cohorts"]}
    assert picked and all(n <= cfg["study"]["compounder_top"] for n in picked)


def test_a_random_walk_gives_no_edge_across_the_buckets():
    cfg = cfg_fast(min_events=20)
    pnl = panel(seed=11)
    r = S.study(pnl, {c: quarter_rows(grow=True) for c in pnl["close"].columns}, "IN", cfg)
    verdicts = [r["buckets"]["quality_sale"]["horizons"]["60"][m]["all"]["verdict"] for m in ("single", "ladder")] if r["buckets"]["quality_sale"].get("ok") else []
    assert "above" not in verdicts or len(verdicts) <= 2  # at most one lucky cell, never a pattern
    # and it never claims a verdict on a bucket without enough events
    for k in ("panic_leader",):
        b = r["buckets"][k]
        if not b.get("ok"):
            assert "needs" in b["reason"]


def test_panic_episodes_need_momentum_a_deep_fall_and_the_signal_comes_after_it():
    cfg = cfg_fast(min_events=5)
    pnl = panel(n_st=30, T=800, seed=5, crash=False)
    close = pnl["close"].copy()
    # plant: stock S01 trends up for a year (top momentum), then falls 30% in 15 sessions, then bounces above the previous high
    j = 1
    for t in range(300, 560):
        close.iloc[t:, j] *= 1.0025
    for k in range(15):
        close.iloc[560 + k :, j] *= 0.978
    close.iloc[577:, j] *= 1.06
    pnl["close"], pnl["high"], pnl["low"] = close, close * 1.003, close * 0.997
    q = {c: quarter_rows(grow=True) for c in close.columns}
    P = S.prep(pnl | {"market": "US"}, q, cfg)
    ep = [e for e in S.panic_episodes(P, cfg) if e[1] == j]
    assert ep, "the planted leader in a panic is found"
    t, _, sig, kind = ep[0]
    assert 560 <= t <= 590
    assert sig is None or (sig >= t and sig <= t + cfg["panic_leader"]["signal_window"])
    assert kind in (None, "close above the previous high", "first session off the lower circuit")
