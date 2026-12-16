"""New listings: age and the young-stock features are point in time, the IPO-day spike is ignored, and the two rules
fire only in their age windows."""

import numpy as np
import pandas as pd
import pytest

from jineeei.research import movers

T = 330
IDX = pd.bdate_range("2025-01-02", periods=T)


def build(seed=1, listed_at=60, breakout_at=None):
    """A: old stock. B: lists at `listed_at`, pops 40% in its first 3 sessions, bases ~flat, breaks out on `breakout_at`
    on double volume. C: lists the same day and drifts down."""
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(np.nan, index=IDX, columns=["A", "B", "C"])
    vol = close.copy()
    close["A"] = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, T))
    vol["A"] = 1e6
    b = np.full(T, np.nan)
    price = 100.0
    for t in range(listed_at, T):
        age = t - listed_at + 1
        if age <= 3:
            price *= 1.12  # IPO pop
        elif breakout_at is not None and t == breakout_at:
            price = 125.0  # clears the settled base high near 120 (the pop's ~140 must NOT count)
        else:
            price = 120 - 0.15 * age + rng.normal(0, 0.3)  # a base: the settled high comes early, then a slow sag
        b[t] = price
    close["B"] = b
    vol["B"] = np.where(np.isfinite(b), 1e6, np.nan)
    if breakout_at is not None:
        vol.iloc[breakout_at, 1] = 2.5e6
    c = np.full(T, np.nan)
    c[listed_at:] = 100 * np.cumprod(1 + rng.normal(-0.002, 0.01, T - listed_at))
    close["C"] = c
    vol["C"] = np.where(np.isfinite(c), 1e6, np.nan)
    w = {"close": close, "volume": vol, "open": close.copy(), "factor": close * 0 + 1, "member": close.notna()}
    return w


def feats(w, listed=None):
    return movers.features(w, None, None, None, listed)


def test_age_counts_own_bars_from_the_first_bar():
    f = feats(build())
    age = f["age"]
    assert np.isnan(age["B"].iloc[59]) and age["B"].iloc[60] == 1 and age["B"].iloc[100] == 41
    assert age["A"].iloc[0] >= movers.NEW_AGE  # present at the start with no listing date: treated as old
    assert f["new_listing"]["B"].iloc[100] == 1 and f["new_listing"]["A"].iloc[300] == 0


def test_a_known_listing_date_gives_the_true_age_of_a_stock_present_at_the_start():
    w = build()
    listed = pd.Series({"A": pd.Timestamp(IDX[0]) - pd.offsets.BDay(30)})
    f = feats(w, listed)
    assert 30 <= f["age"]["A"].iloc[0] <= 32 and f["new_listing"]["A"].iloc[0] == 1 and f["new_listing"]["A"].iloc[300] == 0
    assert np.isfinite(f["near_high_l"]["A"].iloc[100])


def test_the_ipo_day_spike_never_sets_the_high_since_listing():
    w = build()
    f = feats(w)
    b = w["close"]["B"]
    t = 60 + 20  # age 21
    settled_high = b.iloc[60 + 3 : t].max()  # bars of age 4.. up to yesterday
    pop_high = b.iloc[60:63].max()
    assert pop_high > settled_high * 1.1
    assert f["near_high_l"]["B"].iloc[t] == pytest.approx(b.iloc[t] / max(settled_high, b.iloc[t]))
    assert np.isnan(f["near_high_l"]["B"].iloc[60 + 3])  # no settled bar yet: no high
    assert f["base_len"]["B"].iloc[t] == t - (b.iloc[60 + 3 : t].to_numpy().argmax() + 60 + 3)
    assert f["base_depth"]["B"].iloc[t] <= 0 and f["mom_l"]["B"].iloc[60 + 4] is not None


def test_mom_l_is_the_return_since_listing_day_5_and_any_columns_fall_back():
    w = build()
    f = feats(w)
    b = w["close"]["B"]
    assert f["mom_l"]["B"].iloc[60 + 5] == pytest.approx(b.iloc[60 + 5] / b.iloc[60 + 4] - 1)  # day 6 vs day 5
    assert np.isnan(f["mom_l"]["B"].iloc[60 + 4])  # day 5 itself: nothing yet
    young, old = 60 + 100, 300
    assert f["mom12_1_missing"]["B"].iloc[young] == 1 and np.isfinite(f["mom_any"]["B"].iloc[young])
    assert f["near_high_missing"]["B"].iloc[young] == 1 and f["near_high_any"]["B"].iloc[young] == f["near_high_l"]["B"].iloc[young]
    assert f["mom12_1_missing"]["A"].iloc[old] == 0
    assert f["near_high_any"]["A"].iloc[old] == pytest.approx(f["near_high"]["A"].iloc[old])
    assert abs(f["mom_any"]["B"].iloc[young]) <= 2.0  # yearly rate is capped


def test_the_features_are_point_in_time():
    a = feats(build())
    w2 = build()
    w2["close"].iloc[200:, :] *= 3
    b = feats(w2)
    for k in ("age", "near_high_l", "base_len", "base_depth", "mom_l", "breakout_l", "near_high_any"):
        pd.testing.assert_frame_equal(a[k].iloc[:200], b[k].iloc[:200], check_exact=False)


def test_listing_breakout_fires_only_on_the_breakout_day_inside_its_age_window():
    day = 60 + 45
    w = build(breakout_at=day)
    f = feats(w)
    ids = np.arange(3)
    names = {n: i for i, n in enumerate(w["close"].columns)}
    sc = movers.rule_scores("listing_breakout", f, day, ids)
    assert np.isfinite(sc[names["B"]]) and np.isnan(sc[names["A"]]) and np.isnan(sc[names["C"]])
    assert f["breakout_l"]["B"].iloc[day] == 1
    for t in (day - 1, day + 1, day + 3):  # not on other days
        assert np.isnan(movers.rule_scores("listing_breakout", f, t, ids)[names["B"]])
    # too young: the same shape at age 15 is not eligible
    w2 = build(breakout_at=60 + 14)
    f2 = feats(w2)
    assert np.isnan(movers.rule_scores("listing_breakout", f2, 60 + 14, ids)[1])
    # too old: once age passes the cap nothing fires (the feature columns are blank there)
    assert np.isnan(f["near_high_l"]["B"].iloc[60 + movers.NEW_AGE + 5]) if 60 + movers.NEW_AGE + 5 < T else True


def test_listing_momentum_needs_age_60_and_a_close_near_the_high_since_listing():
    w = build()
    f = feats(w)
    ids = np.arange(3)
    young = movers.rule_scores("listing_momentum", f, 60 + 30, ids)
    assert np.isnan(young).all()  # age 31: too young
    older = movers.rule_scores("listing_momentum", f, 60 + 100, ids)
    assert np.isnan(older[0])  # the old stock is not a new listing
    nh = f["near_high_l"]["B"].iloc[60 + 100]
    assert (np.isfinite(older[1])) == (nh >= movers.LISTING_NEAR_HIGH)
    if np.isfinite(older[1]):
        assert older[1] == pytest.approx(f["mom_l"]["B"].iloc[60 + 100])


def test_the_rules_are_registered_and_have_columns():
    from jineeei.research import features

    assert "listing_breakout" in movers.RULES and "listing_momentum" in movers.RULES
    assert "rule_listing_breakout_rank" in features.RULE_COLS and "age" in features.MOVER_COLS
    assert "age" not in movers.FEATURES  # the fingerprint study keeps its old feature set


# ------------------------------------------------------------------ lock-ups, kinds and the study (database)
import datetime as dt

from jineeei.research import new_listings as nl


def test_lockup_dates_follow_the_typical_rules():
    cfg = nl.load_config()
    us = nl.lockup_dates("US", dt.date(2026, 7, 10), cfg)
    assert us == [(dt.date(2027, 1, 6), "us_180", None)]
    inn = {k: d for d, k, _ in nl.lockup_dates("IN", dt.date(2026, 1, 15), cfg)}
    assert inn == {"in_anchor_30": dt.date(2026, 2, 14), "in_anchor_90": dt.date(2026, 4, 15),
                   "in_pre_ipo_6m": dt.date(2026, 7, 15), "in_promoter_18m": dt.date(2027, 7, 15)}  # fmt: skip


def test_refresh_applies_to_ipo_and_unknown_and_set_kind_removes_estimates(conn):
    for sym, listed, kind in (("NEWCO", "2026-03-02", "unknown"), ("ADRCO", "2026-07-10", "adr_listing"), ("OLDCO", "2014-05-01", "unknown")):
        conn.execute("INSERT INTO instruments (market, symbol, currency, listed_on, listing_kind) VALUES ('US', %s, 'USD', %s, %s)", (sym, listed, kind))
    conn.commit()
    r = nl.refresh_lockups(conn, "US")
    assert r["US"] == {"stocks": 1, "dates": 1}  # ADR listing and the pre-2016 stock get none
    assert [x["what"] for x in nl.upcoming(conn, "US", "NEWCO", dt.date(2026, 8, 1), dt.date(2026, 10, 1))] == ["IPO lock-up (180 days)"]
    assert nl.upcoming(conn, "US", "NEWCO", dt.date(2026, 8, 1), dt.date(2026, 10, 1))[0]["estimated"] is True
    nl.set_kind(conn, "US", "newco", "adr_listing")
    assert conn.execute("SELECT count(*) FROM lockups").fetchone()[0] == 0
    nl.refresh_lockups(conn, "US")
    assert conn.execute("SELECT count(*) FROM lockups").fetchone()[0] == 0  # stays out
    with pytest.raises(ValueError):
        nl.set_kind(conn, "US", "NEWCO", "spac")
    with pytest.raises(LookupError):
        nl.set_kind(conn, "US", "NOPE", "ipo")


def put_features(conn, rows):
    for market, d, sym, age, brk, mom, touch, trade, kind in rows:
        conn.execute("INSERT INTO features_daily (market, as_of, symbol, instrument_id, age, new_listing, rule_listing_breakout, rule_listing_momentum) "
                     "VALUES (%s,%s,%s,1,%s,1,%s,%s)", (market, d, sym, age, brk, mom))  # fmt: skip
        conn.execute("INSERT INTO labels_daily (market, as_of, symbol, instrument_id, touch10_10, trade10_10) VALUES (%s,%s,%s,1,%s,%s)",
                     (market, d, sym, touch, trade))  # fmt: skip


def test_study_finds_a_planted_edge_above_the_luck_band_and_noise_inside(conn):
    from jineeei.research import data

    rng = np.random.default_rng(5)
    days = pd.bdate_range("2025-01-02", periods=200)
    rows = []
    for k in range(60):  # 60 young stocks
        sym = f"N{k:02d}"
        conn.execute("INSERT INTO instruments (market, symbol, currency, listing_kind) VALUES ('US', %s, 'USD', 'ipo')", (sym,))
        for i, d in enumerate(days):
            fire = (k * 7 + i) % 40 == 0 and i > 30  # breakout fires now and then
            trade = float(rng.normal(0.10, 0.05)) if fire else float(rng.normal(-0.002, 0.05))  # planted: breakouts work
            rows.append(("US", d.date(), sym, 20 + (i * 3) % 200, 1.0 if fire else None, None, 1 if trade > 0.1 else 0, trade, "ipo"))
    put_features(conn, rows)
    conn.commit()
    with data.research_connection(conn.test_url) as rc:
        r = nl.study(rc, "US", reps=100)
    b = r["rules"]["listing_breakout"]
    assert b["events"] > 60 and b["check"]["n"] >= 30 and b["verdict"] == "above" and b["check"]["avg"] > 0.05
    assert r["rules"]["listing_momentum"]["verdict"] == "too_few" and r["rules"]["listing_momentum"]["events"] == 0
    assert {a["age"] for a in b["by_age"]} == {"20-60", "60-120", "120-252"} and b["by_kind"][0]["kind"] == "ipo"
    assert "listing_breakout" in nl.text_report(r)


def test_study_says_what_to_run_when_nothing_is_labelled_yet(conn):
    from jineeei.research import data

    with data.research_connection(conn.test_url) as rc:
        r = nl.study(rc, "IN")
    assert r["rows"] == 0 and "features --market IN --rebuild" in r["note"]
