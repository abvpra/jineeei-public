"""Mover universe (IN_MOVER) and the mover_daily table: features are point in time, labels equal the stored touch
labels, and each planted pattern shows up in its feature."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei import universes
from jineeei.db import connect
from jineeei.research import data, features
from jineeei.research import mover_features as mf

# ------------------------------------------------------------------ pure pieces


def test_rolling_pct_is_the_share_of_the_window_at_or_below():
    a = np.array([[3.0], [1.0], [2.0], [5.0], [4.0]])
    out = mf.rolling_pct(a, window=4, minp=2)
    assert np.isnan(out[0, 0])  # one value is not enough
    assert out[1, 0] == pytest.approx(0.5)  # 1 within [3, 1]
    assert out[3, 0] == pytest.approx(1.0)  # 5 is the top of the last four
    assert out[4, 0] == pytest.approx(3 / 4)  # 4 vs [1, 2, 5, 4]


def test_since_last_counts_sessions_and_is_empty_before_the_first():
    f = np.array([[0], [0], [1], [0], [0], [1], [0]], bool)
    out = mf._since_last(f)[:, 0]
    assert np.isnan(out[:2]).all() and list(out[2:]) == [0, 1, 2, 0, 1]


def test_event_days_to_and_since_capped():
    idx = pd.bdate_range("2026-01-05", periods=10)
    ev = pd.DataFrame({"symbol": ["A"], "event_date": [pd.Timestamp("2026-01-12")]})
    to_, since = mf._event_days(ev, idx, {"A": [0]}, 2)
    assert to_[0, 0] == 7 and to_[5, 0] == 0 and since[5, 0] == 0 and since[9, 0] == 4
    assert np.isnan(to_[6, 0]) and np.isnan(since[0, 0]) and np.isnan(to_[:, 1]).all()


# ------------------------------------------------------------------ planted patterns on a hand-made panel
T, N = 520, 6


def panel(seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=T)
    ret = rng.normal(0.0003, 0.012, (T, N))
    close = 100 * np.cumprod(1 + ret, axis=0)
    rows = []
    for j in range(N):
        for t in range(T):
            c = close[t, j]
            o = close[t - 1, j] if t else c
            rows.append((idx[t], 100 + j, f"S{j}", o, max(o, c) * 1.002, min(o, c) * 0.998, c, c, 1.0,
                         1e6 * (1 + rng.random() * 0.2), c * 1e6, True))  # fmt: skip
    cols = ["trade_date", "instrument_id", "symbol", "open", "high", "low", "close", "adj_close", "adj_factor",
            "volume", "turnover", "in_universe"]  # fmt: skip
    return pd.DataFrame(rows, columns=cols), idx


def at(px, j, t, **kw):
    m = (px["instrument_id"] == 100 + j) & (px["trade_date"] == px["trade_date"].unique()[t])
    for k, v in kw.items():
        px.loc[m, k] = v


def test_planted_volume_squeeze_breakout_and_circuit_show_in_their_features():
    px, _ = panel()
    # stock 0: volume x6 for three days at t=450..452; stock 1: dead-flat last 30 sessions then a breakout day;
    # stock 2: an upper-circuit close (+5%, close = high) at t=480
    for t in (450, 451, 452):
        at(px, 0, t, volume=6e6, turnover=6e8)
    m1 = px["instrument_id"] == 101
    base = float(px.loc[m1, "close"].iloc[470])
    for t in range(470, 500):
        at(px, 1, t, close=base * (1 + 0.0005 * ((-1) ** t)), adj_close=base * (1 + 0.0005 * ((-1) ** t)))
    prev = float(px.loc[(px["instrument_id"] == 102), "close"].iloc[479])
    at(px, 2, 480, close=prev * 1.05, adj_close=prev * 1.05, high=prev * 1.05, open=prev * 1.05)
    res = mf.compute(px, "IN")
    cols = list(res["cols"])
    f = {k: v[:, cols.index(100)] for k, v in res["m"].items() if k in mf.FEATURE_COLS}
    assert f["vol_ratio3"][452] > 4 and f["turn_ratio3"][452] > 4 and f["vol_ratio3"][440] < 2
    sq = res["m"]["bbw_pct"][:, cols.index(101)]
    assert sq[499] < 0.1  # a squeeze: the narrowest bands of its year
    lk = res["m"]["locked_today"][:, cols.index(102)]
    assert lk[480] == 1 and lk[479] == 0
    assert res["m"]["eligible"][480, cols.index(102)] == 0 and res["m"]["eligible"][479, cols.index(102)] == 1
    assert res["m"]["next_locked"][479, cols.index(102)] == 1  # the next day opens at the circuit: can't be bought
    assert res["m"]["circ20"][490, cols.index(102)] == 1
    assert res["m"]["hist_n"][300, 0] >= mf.MIN_HISTORY and res["m"]["eligible"][100, 0] == 0  # too young


def test_us_has_no_circuit_flags():
    px, _ = panel()
    res = mf.compute(px, "US")
    assert np.nansum(res["m"]["locked_today"]) == 0 and np.nansum(res["m"]["next_locked"]) == 0


def test_features_use_only_data_up_to_the_day():
    px, idx = panel()
    full = mf.compute(px, "IN")
    cut = 400
    part = mf.compute(px.loc[px["trade_date"] <= idx[cut]], "IN")
    for k in mf.FEATURE_COLS:
        a, b = full["m"][k][cut], part["m"][k][cut]
        assert np.allclose(a, b, equal_nan=True), k
    assert np.isnan(part["m"]["big5"][cut]).all() and np.isfinite(full["m"]["big5"][cut]).any()  # labels need the future


def test_big_labels_follow_the_closes():
    px, _ = panel()
    c = px.loc[px["instrument_id"] == 103, "close"].to_numpy()
    base = c[300]
    for k, g in enumerate((1.04, 1.10, 1.14)):  # +14% by the third session after t=300
        at(px, 3, 301 + k, close=base * g, adj_close=base * g)
    res = mf.compute(px, "IN")
    j = list(res["cols"]).index(103)
    assert res["m"]["big3"][300, j] == 1 and res["m"]["big2"][300, j] == 1  # +10% on session 2 (rounded up by 1.10)
    assert res["m"]["big3"][200, j] == 0


# ------------------------------------------------------------------ the database job
@pytest.fixture
def mdb(conn):
    from synthetic import populate

    populate(conn, n_in=40, n_us=8, start=dt.date(2024, 6, 3))
    return conn


def test_in_mover_universe_is_wider_and_respects_the_floor(mdb):
    start, end = dt.date(2026, 8, 3), dt.date(2026, 10, 2)
    n_all = universes.build(mdb, "IN", start, end, "IN_MOVER", min_adv=0.0)
    n_liq = mdb.execute("SELECT count(*) FROM universe_snapshots WHERE universe = 'IN_LIQ' AND as_of BETWEEN %s AND %s", (start, end)).fetchone()[0]
    assert n_all >= n_liq > 0
    mid = float(mdb.execute("SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY avg_traded_value) FROM universe_snapshots "
                            "WHERE universe = 'IN_MOVER'").fetchone()[0])  # fmt: skip
    n_half = universes.build(mdb, "IN", start, end, "IN_MOVER", min_adv=mid)
    assert 0 < n_half < n_all
    assert mdb.execute("SELECT min(avg_traded_value) FROM universe_snapshots WHERE universe = 'IN_MOVER'").fetchone()[0] >= mid
    with data.research_connection(mdb.test_url) as rc:
        px = data.prices("IN", start, end, universe="IN_MOVER", conn=rc)
    assert px["in_universe"].any() and not px.empty


def test_job_stores_rows_equal_to_the_stored_touch_labels(mdb):
    start, end = dt.date(2026, 7, 1), dt.date(2026, 10, 2)
    universes.build(mdb, "IN", start - dt.timedelta(days=60), dt.date(2026, 10, 16), "IN_MOVER", min_adv=0.0)
    with data.research_connection(mdb.test_url) as rc, connect(mdb.test_url) as wc:
        features.run(rc, wc, "IN", with_marks=False, start=start)
        res = mf.run(rc, wc, "IN", start=start, end=end)
        again = mf.run(rc, wc, "IN", start=start, end=end)
    assert res["ok"] and res["rows"] > 0 and again["built"] == 0  # a second run finds nothing new
    md = data.query("SELECT * FROM mover_daily WHERE market = 'IN'", None, mdb)
    assert set(mf.ALL_COLS) <= set(md.columns) and md["eligible"].notna().any()
    lab = data.query("SELECT as_of, symbol, touch10_5, touch10_10, trade10_5 FROM labels_daily WHERE market = 'IN'", None, mdb)
    j = md.merge(lab, on=["as_of", "symbol"], suffixes=("", "_lab"))
    j = j.loc[j["touch10_5_lab"].notna()]
    assert len(j) > 100
    assert (j["touch10_5"].fillna(-9) == j["touch10_5_lab"]).all() and (j["touch10_10"].fillna(-9) == j["touch10_10_lab"]).all()
    assert np.allclose(j["trade10_5"].astype(float).fillna(0), j["trade10_5_lab"].astype(float).fillna(0), atol=1e-5)
    assert mf.report(res).startswith("mover-features IN")


def test_job_without_the_universe_says_what_to_run(mdb):
    with data.research_connection(mdb.test_url) as rc, connect(mdb.test_url) as wc:
        res = mf.run(rc, wc, "IN")
    assert not res["ok"] and "universe --universe IN_MOVER" in res["reason"]


def test_us_mover_universe_is_point_in_time_and_respects_the_floor(mdb):
    start, end = dt.date(2026, 8, 3), dt.date(2026, 10, 2)
    n_all = universes.build(mdb, "US", start, end, "US_MOVER", min_adv=0.0)
    assert n_all > 0 and universes.get("US", "US_MOVER").min_adv == 2e7 and universes.get("US", "US_MOVER").name == "US_MOVER"
    mid = float(mdb.execute("SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY avg_traded_value) FROM universe_snapshots "
                            "WHERE universe = 'US_MOVER'").fetchone()[0])  # fmt: skip
    n_half = universes.build(mdb, "US", start, end, "US_MOVER", min_adv=mid)
    assert 0 < n_half < n_all
    day = dt.date(2026, 9, 15)
    before = {r[0] for r in mdb.execute("SELECT instrument_id FROM universe_snapshots WHERE universe = 'US_MOVER' AND as_of = %s", (day,))}
    # throw the future away and rebuild that one day: the same stocks, so the membership never looked ahead
    mdb.execute("DELETE FROM ohlcv_daily o USING instruments i WHERE i.id = o.instrument_id AND i.market = 'US' AND o.trade_date > %s", (day,))
    universes.build(mdb, "US", day, day, "US_MOVER", min_adv=mid)
    after = {r[0] for r in mdb.execute("SELECT instrument_id FROM universe_snapshots WHERE universe = 'US_MOVER' AND as_of = %s", (day,))}
    assert before == after and before
    with data.research_connection(mdb.test_url) as rc:
        px = data.prices("US", start, day, universe="US_MOVER", conn=rc)
    assert px["in_universe"].any()


def test_us_job_without_the_universe_says_what_to_run(mdb):
    with data.research_connection(mdb.test_url) as rc, connect(mdb.test_url) as wc:
        res = mf.run(rc, wc, "US")
    assert not res["ok"] and "universe --universe US_MOVER" in res["reason"]
