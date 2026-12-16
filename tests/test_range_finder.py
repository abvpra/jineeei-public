"""Range finder: planted ranging and trending paths (scores, gates), touches counted once per visit, the range-break stop, no look-ahead,
the study (a planted effect against random walks, fit/check, cell counts, too few), the Swing desk's range mode (levels, signals, the
break alert once), the live list, Telegram, the command, the API and the migration. Synthetic data."""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from jineeei import cli
from jineeei.research import evaluator, swing
from jineeei.research import range_finder as rf
from jineeei.web.server import create_app

CFG = rf.load_config()
CFG["trips"]["enabled"] = (
    False  # these tests are about the gates and the score as they were; the round trips have their own tests below
)
H = {"X-Jineeei-Action": "1"}


# ------------------------------------------------------------------ planted data
def build(n_range=120, n_trend=40, n_walk=160, days=900, seed=1, k=0.08, sig=0.03, symbols=None):
    """Prices (the shape data.prices() returns) for mean-reverting stocks (an Ornstein-Uhlenbeck path on the log price: a range),
    trending stocks (drift 0.4% a day) and random walks, all about 3% daily volatility."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=days)
    kinds = ["R"] * n_range + ["T"] * n_trend + ["W"] * n_walk
    rows = []
    for i, kind in enumerate(kinds):
        if kind == "R":
            x = np.zeros(days)
            for t in range(1, days):
                x[t] = x[t - 1] * (1 - k) + sig * rng.normal()
            close = 100 * np.exp(x)
        else:
            close = 100 * np.exp(np.cumsum(rng.normal(0.004 if kind == "T" else 0.0, sig, days)))
        hi, lo = close * (1 + np.abs(rng.normal(0, 0.008, days))), close * (1 - np.abs(rng.normal(0, 0.008, days)))
        sym = symbols[i] if symbols else f"{kind}{i:03d}"
        for j, d in enumerate(dates):
            rows.append((d, i, sym, close[j], hi[j], lo[j], close[j], 1.0, 1e6, True))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "close", "high", "low", "adj_close", "adj_factor", "volume", "in_universe"])
    px["open"] = px["close"]
    return px, kinds


@pytest.fixture(scope="module")
def planted():
    px, kinds = build()
    return rf.RangePanel(px), np.array(kinds)


def passes(p, kinds, kind, t=None):
    s = rf.screen(p, p.n - 1 if t is None else t, CFG, None)
    return s, int((s["passed"] & (kinds == kind)).sum()), int((kinds == kind).sum())


# ------------------------------------------------------------------ the score
def test_planted_ranges_pass_the_gates_and_trends_do_not(planted):
    p, kinds = planted
    share = {k: [] for k in "RTW"}
    for t in range(500, 880, 40):  # one date is noisy: the share over nine
        s = rf.screen(p, t, CFG, None)
        for k, v in share.items():
            v.append((s["passed"] & (kinds == k)).sum() / (kinds == k).sum())
    r, tr, wk = (float(np.mean(share[k])) for k in "RTW")
    assert r >= 0.3  # mean-reverting paths are found
    assert tr <= 0.1  # a steady trend is not a range (trend, ADX)
    assert r > 2 * wk  # random walks pass far less often
    j = np.flatnonzero(s["passed"])
    assert (s["score"][j] > 0).all() and (s["score"][j] <= 100).all()
    assert set(s["W"][j]) <= {60, 90, 120}
    assert (s["tb"][j] >= 2).all() and (s["tt"][j] >= 2).all()  # at least two visits to each zone
    w = (s["hi"][j] / s["lo"][j] - 1)
    assert ((w >= CFG["score"]["width_min"]) & (w <= CFG["score"]["width_max"])).all()
    assert (np.abs(s["trend"][j]) < CFG["score"]["trend_max"]).all()
    assert (s["adx"][j] < CFG["score"]["adx_max"]).all()
    assert (s["vr"][j] < CFG["score"]["vr_max"]).all()


def test_each_gate_removes_what_it_should():
    """A planted sawtooth passes; the same shape too narrow, too wide, too quiet or trending does not."""
    rng = np.random.default_rng(5)

    def one(amp, drift=0.0, noise=0.02, days=300):
        x = np.zeros(days)
        for t in range(1, days):
            x[t] = x[t - 1] * (1 - 0.08) + noise * rng.normal() * amp / 0.15
        c = 100 * np.exp(x + drift * np.arange(days))
        dates = pd.bdate_range("2023-01-02", periods=days)
        px = pd.DataFrame({"trade_date": dates, "instrument_id": 0, "symbol": "X", "close": c, "high": c * 1.005, "low": c * 0.995,
                           "adj_close": c, "adj_factor": 1.0, "volume": 1e6, "in_universe": True, "open": c})  # fmt: skip
        return rf.RangePanel(px)

    p = one(0.15, noise=0.03)
    st = rf.window_stats(p, p.n - 1, 90, CFG)
    assert CFG["score"]["vol_min"] <= st["vol"][0] <= CFG["score"]["vol_max"]
    quiet = rf.window_stats(one(0.15, noise=0.004), 299, 90, CFG)
    assert quiet["vol"][0] < CFG["score"]["vol_min"]  # too quiet for the volatility gate
    trending = one(0.15, drift=0.01, noise=0.03)
    s = rf.screen(trending, trending.n - 1, CFG, None)
    assert not s["passed"][0] and abs(s["trend"][0]) > CFG["score"]["trend_max"]
    narrow = one(0.15, noise=0.004)
    assert not rf.screen(narrow, narrow.n - 1, CFG, None)["passed"][0]


def test_the_score_rises_with_touches_and_reversion():
    st = {"ac5": np.array([-0.3, 0.3]), "ac10": np.array([-0.3, 0.3]), "vr": np.array([0.6, 1.0]), "cross": np.array([8.0, 8.0]),
          "width": np.array([0.3, 0.3]), "vol": np.array([0.035, 0.035])}  # fmt: skip
    comp = rf.components(st, np.zeros(2), np.full(2, 15.0), np.array([4.0, 4.0]), np.array([4.0, 4.0]), 90, CFG)
    sc = rf.score_of(comp, CFG)
    assert sc[0] > sc[1] and 0 <= sc[1] and sc[0] <= 100
    few = rf.components(st, np.zeros(2), np.full(2, 15.0), np.array([2.0, 2.0]), np.array([2.0, 2.0]), 90, CFG)
    assert rf.score_of(few, CFG)[0] < sc[0]


# ------------------------------------------------------------------ touches: once per visit
def test_a_long_stay_in_a_zone_is_one_visit_and_a_one_day_pop_is_merged():
    lo, hi, z, gap = 100.0, 140.0, 0.15, 3  # bottom zone <= 106, top zone >= 134
    stay = np.array([120, 110, 105, 104, 103, 102, 104, 105, 115, 125, 136, 137, 138, 137, 125, 115], float)
    t = rf.touches(stay, lo, hi, z, gap)
    assert t["bottom"] == 1 and t["top"] == 1 and t["swings"] == 1  # eight days in the zones, one visit each
    pop = np.array([100, 101, 110, 102, 115, 125, 139], float)  # out of the zone for one day only
    assert rf.touches(pop, lo, hi, z, gap)["bottom"] == 1
    apart = np.array([100, 115, 115, 115, 115, 101, 120, 139], float)  # four days away: a new visit
    assert rf.touches(apart, lo, hi, z, gap)["bottom"] == 2
    cyc = np.array([100, 120, 139, 120, 101, 120, 139, 120, 100, 120, 140], float)
    t = rf.touches(cyc, lo, hi, z, gap)
    assert (t["bottom"], t["top"], t["swings"]) == (3, 3, 5)


def test_visit_starts():
    m = np.array([0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1], bool)
    assert list(rf.visit_starts(m, 3)) == [1, 9]
    assert list(rf.visit_starts(m, 1)) == [1, 4, 9]
    assert len(rf.visit_starts(np.zeros(5, bool), 3)) == 0


# ------------------------------------------------------------------ the zones, levels and the break stop
def test_levels_and_zone_chips():
    lv = rf.levels(330.0, 390.0, CFG)
    z, st = CFG["score"]["zone"], CFG["levels"]["stop_pct"]
    assert lv["buy"] == pytest.approx(330 + z * 60) and lv["sell"] == pytest.approx(390 - z * 60)
    assert lv["stop"] == pytest.approx(330 * (1 - st)) and lv["up"] > 390
    assert [rf.zone_of(x, z) for x in (0, 10, 50, 90, 100)] == ["near_floor", "near_floor", "middle", "near_ceiling", "near_ceiling"]


def test_the_rule_buys_the_floor_sells_the_ceiling_and_pays_costs():
    # buy <= 90, sell >= 120, stop <= 80: bought at the close after the signal, sold at the close after the signal
    P = np.array([[100, 95, 89, 95, 110, 121, 125, 100, 99, 98]], float)
    r = rf.simulate_batch(P, [90], [120], [80], [150], 0.0, 1, 30)
    assert r["ret"][0] == pytest.approx(125 / 95 - 1) and r["trips"][0] == 1 and r["hold"][0] == pytest.approx(98 / 95 - 1)
    assert r["edge"][0] == pytest.approx(r["ret"][0] - r["hold"][0])
    side = 0.001
    c = rf.simulate_batch(P, [90], [120], [80], [150], side, 1, 30)
    assert c["ret"][0] == pytest.approx((125 / 95) * (1 - side) ** 2 - 1)
    assert c["hold"][0] == pytest.approx(98 / 95 * (1 - side) ** 2 - 1)


def test_the_range_break_stop_sells_and_stops_buying():
    P = np.array([[100, 91, 89, 79, 78, 70, 85, 88, 89, 100]], float)  # bought at 79 (after the 89 signal), 79 <= stop: sold at 78
    r = rf.simulate_batch(P, [90], [120], [80], [150], 0.0, 1, 30)
    assert r["ret"][0] == pytest.approx(78 / 79 - 1) and r["stop_n"][0] == 1 and r["dn_hit"][0]
    assert r["trips"][0] == 1  # 85, 88, 89 are in the floor zone again: no re-buy after the break
    below = np.array([[100, 95, 79, 70, 85, 88, 89, 100]], float)  # broke down before any buy: never buys
    r = rf.simulate_batch(below, [90], [120], [80], [150], 0.0, 1, 30)
    assert r["ret"][0] == pytest.approx(0.0) and r["trips"][0] == 0 and r["dn_hit"][0]
    up = np.array([[100, 160, 90, 85, 88, 100]], float)  # broke up first: the ceiling failed, no buys later
    r = rf.simulate_batch(up, [90], [120], [80], [150], 0.0, 1, 30)
    assert r["ret"][0] == pytest.approx(0.0) and r["up_hit"][0] and not r["dn_hit"][0]


def scalar_rule(path, buy, sell, stop, up, side, delay, max_hold):
    """The same rule written plainly, one path at a time (the check on the vectorised simulator)."""
    H = len(path) - 1
    cash, shares, held, active, bought = 1.0, 0.0, False, True, 0
    for i in range(H - delay + 1):
        c, x = path[i], path[i + delay]
        if held:
            if c <= stop or c >= sell or i + delay - bought >= max_hold:
                cash, held = shares * x * (1 - side), False
                active = active and not c <= stop
        elif active:
            if c <= stop or c >= up:
                active = False
            elif c <= buy:
                shares, held, bought = cash * (1 - side) / x, True, i + delay
    return (shares * path[H] * (1 - side) if held else cash) - 1


def test_the_batch_simulator_matches_a_plain_one_path_version():
    rng = np.random.default_rng(3)
    P = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (400, 64)), axis=1))
    P[:, 0] = 100
    lv = {"buy": 100 * rng.uniform(0.85, 0.97, 400), "sell": 100 * rng.uniform(1.05, 1.25, 400), "stop": 100 * rng.uniform(0.7, 0.84, 400),
          "up": 100 * rng.uniform(1.3, 1.5, 400)}  # fmt: skip
    for side, delay, hold in ((0.0, 1, 30), (0.001, 1, 10), (0.0035 / 2, 2, 25)):
        b = rf.simulate_batch(P, lv["buy"], lv["sell"], lv["stop"], lv["up"], side, delay, hold)
        ref = [scalar_rule(P[k], lv["buy"][k], lv["sell"][k], lv["stop"][k], lv["up"][k], side, delay, hold) for k in range(400)]
        np.testing.assert_allclose(b["ret"], ref, atol=1e-9)
    assert (b["trips"] > 0).sum() > 100  # the paths do trade


def test_the_maximum_hold_sells_and_the_open_trade_is_closed_at_the_end():
    P = np.array([[100, 89, 95, 96, 97, 98, 99, 100, 101]], float)
    r = rf.simulate_batch(P, [90], [120], [80], [150], 0.0, 1, 3)  # bought at 95 (i=1 signal, i=2 fill), 3 sessions later sold
    assert r["trips"][0] == 1 and r["ret"][0] == pytest.approx(98 / 95 - 1)  # the time exit at the close after the third session
    end = rf.simulate_batch(np.array([[100, 89, 95, 96, 97]], float), [90], [120], [80], [150], 0.0, 1, 30)
    assert end["trips"][0] == 0 and end["ret"][0] == pytest.approx(97 / 95 - 1)  # still held at the end: valued at the last close


def test_path_behaviour_counts_the_first_break():
    P = np.array([[100, 95, 79, 160], [100, 160, 79, 70], [100, 101, 102, 103]], float)
    b = rf.path_behaviour(P, [90, 90, 90], [120, 120, 120], [80, 80, 80], [150, 150, 150])
    assert list(b["break"]) == ["down", "up", "none"]


# ------------------------------------------------------------------ no look-ahead
def test_nothing_after_the_date_changes_the_score_or_the_levels(planted):
    p, _ = planted
    t = 700
    base = rf.screen(p, t, CFG, None)
    px, _ = build()
    px = px.copy()
    after = px["trade_date"] > p.index[t]
    rng = np.random.default_rng(9)
    for col in ("close", "adj_close", "high", "low", "open"):
        px.loc[after, col] = px.loc[after, col] * rng.uniform(0.3, 3.0, after.sum())
    q = rf.RangePanel(px)
    again = rf.screen(q, t, CFG, None)
    for k in ("passed", "score", "W", "lo", "hi", "tb", "tt", "swings", "adx", "trend", "pool"):
        np.testing.assert_array_equal(np.nan_to_num(base[k]), np.nan_to_num(again[k]), err_msg=k)


def test_the_quality_filter_reads_only_quarters_that_were_public():
    def q(profits, avail0):
        ends = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])
        return pd.DataFrame({"symbol": "A", "period_end": ends, "consolidated": True, "net_profit": profits,
                             "available_on": ends + pd.Timedelta(days=avail0)})  # fmt: skip

    d = pd.Timestamp("2026-02-15")
    assert rf.Quality(q([5, 6, 7, 8], 40), None, CFG).check("A", d)["ok"]  # profit
    assert not rf.Quality(q([-5, -6, -7, -8], 40), None, CFG).check("A", d)["ok"]  # loss-making and no cash flow data
    cash = pd.DataFrame({"symbol": "A", "period_end": pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]),
                         "ocf": [5, 5, 5, 5], "available_on": pd.to_datetime(["2025-05-10", "2025-08-10", "2025-11-10", "2026-02-10"])})  # fmt: skip
    assert rf.Quality(q([-5, -6, -7, -8], 40), cash, CFG).check("A", d)["ok"]  # loss-making but with cash
    assert not rf.Quality(q([5, 6, 7, 8], 40), None, CFG).check("A", pd.Timestamp("2025-12-01"))["ok"]  # only 3 quarters public by then: unknown fails
    late = q([5, 6, 7, 8], 400)  # the last results came out long after: not public at the date
    assert rf.Quality(late, None, CFG).check("A", d)["profit_ttm"] is None
    assert not rf.Quality(None, None, CFG).check("Z", d)["ok"]  # no data: unknown stocks fail unless the config lets them through
    loose = json.loads(json.dumps(CFG)) | {}
    loose["quality"]["unknown_passes"] = True
    assert rf.Quality(None, None, loose).check("Z", d)["ok"]


# ------------------------------------------------------------------ the study
def small_cfg(**kw):
    c = json.loads(json.dumps(CFG))
    c["study"].update({"stride": 21, "reps": 100} | kw)
    return c


def test_the_study_finds_a_planted_range_effect_and_not_one_in_random_walks(planted):
    p, _ = planted
    r = rf.study(p, "US", small_cfg(), None, None)
    assert r["ok"] and r["selected"] > 500 and r["pool"] > r["selected"]
    assert r["fit_dates"] + r["check_dates"] == r["sample_dates"]
    cc = r["cell_counts"]
    assert cc["tested"] == len(CFG["study"]["horizons"]) * len(CFG["study"]["cutoffs"]) == len(r["cells"])
    assert cc["above_both"] >= 3  # the planted ranges pay more than the same-volatility random stocks
    assert r["conclusion"]["verdict"] == "above"
    for c in r["cells"]:
        for part in ("fit", "check"):
            assert c[part]["verdict"] in ("above", "inside", "below", "too_few")
    sf = r["shuffle"]  # the Swing desk's luck band: the same stocks' daily moves shuffled
    assert sf["n"] >= 30 and sf["band"][0] < sf["band"][1] < sf["band"][2] and sf["edge"] > sf["band"][1]
    assert sf["verdict"] in ("above", "inside", "below")
    br = r["breaks"]
    assert br["down"] + br["up"] + br["none"] == pytest.approx(1.0)
    assert br["stop_trades"] > 0 and br["stop_trade_avg"] < 0  # a break stop costs money
    assert "no verdict" not in r["conclusion"]["text"]

    px, _kinds = build(n_range=0, n_trend=30, n_walk=120, seed=4)
    rw = rf.study(rf.RangePanel(px), "US", small_cfg(), None, None)
    if rw["ok"]:
        assert rw["cell_counts"]["above_both"] <= 1 and rw["conclusion"]["verdict"] != "above"


def test_the_chosen_cell_comes_from_the_fit_period_only(planted):
    p, _ = planted
    r = rf.study(p, "US", small_cfg(), None, None)
    ok = [c for c in r["cells"] if c["fit"]["n"] >= 30 and c["check"]["n"] >= 30]
    best = max(ok, key=lambda c: c["fit"]["edge"])
    assert r["chosen"] == best["key"]
    split = pd.Timestamp(r["split"])
    assert split > p.index[0] and split < p.index[-1]
    assert r["window"][0] < r["split"] < r["window"][1]


def test_too_few_episodes_get_no_verdict():
    px, _ = build(n_range=3, n_trend=0, n_walk=6, seed=2)
    r = rf.study(rf.RangePanel(px), "US", small_cfg(min_episodes=500), None, None)  # nine stocks cannot give 500 stock-dates
    assert not r["ok"] and "needs 500+" in r["reason"]
    r = rf.study(rf.RangePanel(px), "US", small_cfg(min_episodes=40), None, None)
    assert r["ok"] or "needs 40+" in r["reason"]
    assert all(c["fit"]["verdict"] == "too_few" for c in r.get("cells", []) if c["fit"]["n"] < 40)
    short, _ = build(days=200)
    s = rf.study(rf.RangePanel(short), "US", small_cfg(), None, None)
    assert not s["ok"] and "sample dates" in s["reason"]


def test_results_days_inside_ranges_are_counted(planted):
    p, _ = planted
    res = pd.DataFrame([(s, d) for s in p.sym[:60] for d in p.index[100::63]], columns=["symbol", "filing_date"])
    r = rf.study(p, "US", small_cfg(), None, res)
    rs = r["results"]
    assert rs["with_results"] > 0 and 0 < rs["share"] <= 1 and rs["avg_gap"] > 0
    assert rs["breaks_down"] >= rs["breaks_at_results"]
    none = rf.study(p, "US", small_cfg(), None, None)["results"]
    assert none["with_results"] == 0


def test_fifths_of_the_score_are_reported(planted):
    p, _ = planted
    r = rf.study(p, "US", small_cfg(), None, None)
    assert len(r["fifths"]) == 5 and [f["fifth"] for f in r["fifths"]] == [1, 2, 3, 4, 5]
    assert sum(f["fit"]["n"] + f["check"]["n"] for f in r["fifths"]) == r["selected"]


def test_paths_are_writable_under_copy_on_write_and_keep_the_last_close(planted):
    p, _ = planted
    pd.set_option("mode.copy_on_write", True)  # pandas 3 behaviour: to_numpy() gives read-only arrays
    try:
        C = p.C.copy()
        C[300:, 0] = np.nan  # stock 0 stops trading at row 300
        q = rf.RangePanel.__new__(rf.RangePanel)
        q.C = C
        P = rf._paths(q, np.array([290, 100]), np.array([0, 0]), 40)
        assert P.flags.writeable and np.isfinite(P[0]).all() and (P[0, 11:] == C[299, 0]).all() and np.isfinite(P[1]).all()
        P2 = rf._paths(q, np.array([320]), np.array([0]), 10)
        assert np.isnan(P2).all()  # no price at the start: no path
    finally:
        pd.set_option("mode.copy_on_write", False)


def test_the_text_report_reads(planted):
    p, _ = planted
    r = rf.study(p, "US", small_cfg(), None, None)
    t = rf.text_report(r, "study")
    assert "Range finder study" in t and "Reference cell" in t and "luck" in t
    assert "failed" in rf.text_report({"ok": False, "market": "US", "reason": "failed"}, "study")


# ------------------------------------------------------------------ the Swing desk's range mode
def watch(**kw):
    return {"market": "US", "symbol": "MDB", "state": "out", "ref_price": 350.0, "state_since": dt.date(2026, 10, 1), "sell_up": 0.07,
            "rebuy_down": 0.05, "mode": "range", "max_hold": None, "stop": None, "max_out": 30, "range_floor": 330.0, "range_ceiling": 390.0,
            "sell_level": 381.0, "rebuy_level": 339.0, "stop_level": 313.5, "break_up_level": 409.5, "range_window": 90} | kw  # fmt: skip


def px(vals):
    return pd.Series(vals, index=pd.bdate_range(end="2026-10-29", periods=len(vals)))


def test_zone_out_buys_the_floor_waits_and_reports_breaks():
    assert swing.zone(watch(), px([360, 345, 338]))["signal"] == "buy"
    z = swing.zone(watch(), px([360, 355, 350]))
    assert z["signal"] == "wait" and z["trigger_price"] == 339.0
    assert swing.zone(watch(), px([330, 320, 313]))["signal"] == "break_down"
    assert swing.zone(watch(), px([390, 400, 410]))["signal"] == "break_up"


def test_zone_holding_sells_the_ceiling_and_stops_on_a_break():
    h = watch(state="holding", ref_price=335.0)
    assert swing.zone(h, px([370, 378, 382]))["signal"] == "sell"
    z = swing.zone(h, px([345, 350, 355]))
    assert z["signal"] == "hold" and z["trigger_price"] == 381.0
    assert swing.zone(h, px([330, 320, 313]))["signal"] == "stop"
    assert swing.zone(watch(state="holding", max_hold=3), px([345, 350, 355]))["signal"] == "time"
    assert "range" in swing.zone(h, px([330, 320, 313]))["reason"]


def test_range_watch_needs_ordered_levels():
    with pytest.raises(ValueError):
        swing._check_range({"sell_level": 380, "rebuy_level": 339})
    with pytest.raises(ValueError):
        swing._check_range({"sell_level": 380, "rebuy_level": 339, "stop_level": 340})
    with pytest.raises(ValueError):
        swing._check_range({"sell_level": 380, "rebuy_level": 339, "stop_level": 310, "break_up_level": 370})
    swing._check_range({"sell_level": 380, "rebuy_level": 339, "stop_level": 310, "break_up_level": 400})


@pytest.fixture
def market(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=3, start=dt.date(2025, 1, 6))
    return conn


def levels_around(conn, sym, below):
    c = swing._close(conn, "IN", sym, days=60)
    top = float(c.max())
    return top * 1.5 if not below else top * 0.4, c


def test_a_watched_range_break_alerts_once(market):
    conn = market
    sym = conn.execute("SELECT symbol FROM instruments WHERE market='IN' ORDER BY symbol LIMIT 1 OFFSET 1").fetchone()[0]
    c = swing._close(conn, "IN", sym, days=60)
    top = float(c.max())
    with pytest.raises(ValueError):
        swing.add_watch(conn, "IN", sym, mode="range", state="out")  # no levels
    w = swing.add_watch(conn, "IN", sym, mode="range", state="out", ref_price=top, range_floor=top * 1.1, range_ceiling=top * 1.6,
                        sell_level=top * 1.5, rebuy_level=top * 1.2, stop_level=top * 1.15, break_up_level=top * 1.7, range_window=90)  # fmt: skip
    assert w["mode"] == "range" and w["stop_level"] == pytest.approx(top * 1.15, rel=1e-5) and w["range_window"] == 90
    d2, d1 = c.index[-1].date(), c.index[-2].date()
    sent = []
    r1 = swing.run_signals(conn, "IN", as_of=d1, notify_fn=sent.append)
    assert r1["signals"][0]["signal"] == "break_down" and len(sent) == 1 and "range broke down" in sent[0] and sym in sent[0]
    swing.run_signals(conn, "IN", as_of=d2, notify_fn=sent.append)
    assert len(sent) == 1  # still broken the next day: not repeated
    n = conn.execute("SELECT count(*) FROM swing_signals WHERE signal = 'break_down'").fetchone()[0]
    assert n == 2  # but both days are saved


def test_a_floor_zone_buy_is_an_action_with_the_evaluator_warning(market, monkeypatch):
    conn = market
    sym = conn.execute("SELECT symbol FROM instruments WHERE market='IN' ORDER BY symbol LIMIT 1 OFFSET 2").fetchone()[0]
    c = swing._close(conn, "IN", sym, days=60)
    price = float(c.iloc[-1])
    swing.add_watch(conn, "IN", sym, mode="range", state="out", ref_price=price, range_floor=price * 0.7, range_ceiling=price * 1.4,
                    sell_level=price * 1.3, rebuy_level=price * 1.05, stop_level=price * 0.6, break_up_level=price * 1.5, range_window=90)  # fmt: skip
    monkeypatch.setattr(evaluator, "evaluate", lambda conn, m, s, d: [{"verdict": "amber", "mark": 55, "checks": [{"status": "amber", "name": "dilution"}]}])
    sent = []
    r = swing.run_signals(conn, "IN", notify_fn=sent.append)
    z = r["signals"][0]
    assert z["signal"] == "buy" and "floor zone" in z["reason"] and any("dilution" in x for x in z["warnings"])
    assert sent and "BUY" in sent[0]


# ------------------------------------------------------------------ the live list, Telegram, the watchlist
def live_panel(symbols):
    px, kinds = build(n_range=10, n_trend=2, n_walk=8, days=500, seed=6, symbols=symbols)
    return rf.RangePanel(px), np.array(kinds)


def loose_cfg():
    c = json.loads(json.dumps(CFG))
    c["quality"]["unknown_passes"] = True
    return c


@pytest.fixture
def listed(market, monkeypatch):
    """A live run on a planted panel whose stocks carry names the database knows."""
    conn = market
    syms = [r[0] for r in conn.execute("SELECT symbol FROM instruments WHERE market='IN' ORDER BY symbol LIMIT 20").fetchall()]
    p, _kinds = live_panel(syms)
    monkeypatch.setattr(rf, "load_panel", lambda *a, **k: p)
    monkeypatch.setattr(evaluator, "evaluate", lambda conn, m, s, d: [{"symbol": x, "verdict": "red" if x == s[0] else "green", "mark": 70.0,
                                                                                    "checks": [{"id": "C1", "name": "Going-concern doubt", "status": "red", "evidence": "auditor flag"},
                                                                                               {"id": "B2", "name": "Margins", "status": "amber", "evidence": "thin"}] if x == s[0] else []} for x in s])
    cfg = loose_cfg()
    r = rf.live(conn, "IN", as_of=p.index[-1].date(), cfg=cfg)
    return conn, r, cfg, p


def test_the_live_list_ranks_and_shows_the_floor_ceiling_and_position(listed):
    _conn, r, _cfg, _p = listed
    assert r["ok"] and r["market"] == "IN" and r["rows"]
    rows = r["rows"]
    assert [x["score"] for x in rows] == sorted((x["score"] for x in rows), reverse=True)
    for x in rows:
        assert x["floor"] < x["buy"] < x["sell"] < x["ceiling"] and x["stop"] < x["floor"]
        assert 0 <= x["position"] <= 100 or x["price"] > x["ceiling"] or x["price"] < x["floor"]
        assert x["zone"] in ("near_floor", "middle", "near_ceiling")
        assert x["touches_bottom"] >= 2 and x["touches_top"] >= 2 and x["days_in_range"] >= 0
        assert x["evaluator"]["verdict"] != "red"
        assert x["position"] == pytest.approx((x["price"] - x["floor"]) / (x["ceiling"] - x["floor"]) * 100)
    assert r["passed"] >= len(rows) and r["members"] == 20 and set(r["funnel"]) == {"60", "90", "120"}


def test_a_red_evaluator_verdict_removes_the_stock(listed):
    _conn, r, cfg, p = listed
    ranked = rf.screen(p, p.n - 1, cfg, None)
    first = [str(p.sym[j]) for j in np.argsort(-np.nan_to_num(ranked["score"], nan=-1)) if ranked["passed"][j]]
    assert first and first[0] not in [x["symbol"] for x in r["rows"]]  # the evaluator stub marks the top-ranked symbol red


def test_the_near_floor_message_lists_only_stocks_near_the_floor(listed):
    _conn, r, cfg, _p = listed
    rows = [x | {"zone": "near_floor", "position": 5.0} for x in r["rows"][:2]] + [x | {"zone": "middle"} for x in r["rows"][2:3]]
    msg = rf.near_floor_message("IN", r | {"rows": rows}, cfg)
    assert msg.startswith("Range finder IN, near the floor") and rows[0]["symbol"] in msg and rows[1]["symbol"] in msg
    assert rows[2]["symbol"] not in msg and "buy zone up to" in msg
    assert rf.near_floor_message("IN", r | {"rows": [x | {"zone": "middle"} for x in r["rows"]]}, cfg) is None


def test_adding_from_the_list_sets_sell_rebuy_and_the_break_stop(listed):
    conn, r, cfg, _p = listed
    rf.save(conn, "live", r)
    row = r["rows"][0]
    w = rf.add_to_watchlist(conn, "IN", row["symbol"], cfg)
    assert w["mode"] == "range" and w["state"] == "out"
    assert w["sell_level"] == pytest.approx(row["sell"], rel=1e-4) and w["rebuy_level"] == pytest.approx(row["buy"], rel=1e-4)
    assert w["stop_level"] == pytest.approx(row["floor"] * (1 - cfg["levels"]["stop_pct"]), rel=1e-4)
    assert w["range_floor"] == pytest.approx(row["floor"], rel=1e-4) and w["range_window"] == row["window"]
    w2 = rf.add_to_watchlist(conn, "IN", row["symbol"], cfg, stop_pct=0.10)
    assert w2["id"] == w["id"] and w2["stop_level"] == pytest.approx(row["floor"] * 0.9, rel=1e-4)
    with pytest.raises(LookupError):
        rf.add_to_watchlist(conn, "IN", "NOTLISTED", cfg)


def test_the_nightly_step_stores_the_list_and_sends_the_near_floor_message(listed, monkeypatch):
    conn, r, cfg, _p = listed
    sent = []
    out = rf.nightly(conn, "IN", notify_fn=sent.append, cfg=cfg)
    assert out["ok"] and out["listed"] == len(r["rows"])
    stored = rf.latest(conn, "live", "IN")
    assert stored["rows"][0]["symbol"] == r["rows"][0]["symbol"] and stored["run_id"]
    assert bool(sent) == (out["near_floor"] > 0) and out["message"] == bool(sent)
    monkeypatch.setattr(rf, "load_panel", lambda *a, **k: None)
    assert rf.nightly(conn, "IN", notify_fn=sent.append, cfg=cfg)["ok"] is False


# ------------------------------------------------------------------ the command and the API
def test_the_command_prints_and_stores_live_and_study_runs(listed, monkeypatch, capsys):
    conn, r, _cfg, p = listed
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setattr(rf, "live", lambda c, m, **k: r)
    assert cli.main(["range-finder", "--market", "IN"]) == 0
    out = capsys.readouterr().out
    assert "Range finder" in out and "Stored as run" in out
    assert rf.latest(conn, "live", "IN")["rows"]
    assert cli.main(["range-finder", "--market", "IN", "--no-store"]) == 0
    assert "Stored as run" not in capsys.readouterr().out
    sent = []
    monkeypatch.setattr(cli.notify, "send", sent.append)
    assert cli.main(["range-finder", "--market", "IN", "--no-store", "--notify"]) == 0
    study = rf.study(p, "IN", small_cfg(), None, None)
    monkeypatch.setattr(rf, "run_study", lambda c, m, years=None, **k: study | {"market": m, "as_of": "2026-10-30", "years": 5})
    assert cli.main(["range-finder", "--market", "IN", "--study"]) == 0
    assert "Range finder study" in capsys.readouterr().out
    assert rf.latest(conn, "study", "IN")["market"] == "IN"


def test_the_api_serves_the_list_the_study_and_the_one_click_add(listed, monkeypatch):
    conn, r, _cfg, p = listed
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    c = TestClient(create_app())
    miss = c.get("/api/range-finder/IN")
    assert miss.status_code == 409 and "jineeei range-finder --market IN" in json.dumps(miss.json())
    assert c.get("/api/range-finder/IN/study").status_code == 409
    assert c.get("/api/range-finder/XX").status_code == 404
    rf.save(conn, "live", r)
    rf.save(conn, "study", rf.study(p, "IN", small_cfg(), None, None) | {"as_of": "2026-10-30"})
    got = c.get("/api/range-finder/IN").json()
    assert got["rows"][0]["symbol"] == r["rows"][0]["symbol"] and got["rows"][0]["zone"] in ("near_floor", "middle", "near_ceiling")
    assert c.get("/api/range-finder/IN/study").json()["cell_counts"]["tested"] == 12
    body = {"market": "IN", "symbol": got["rows"][0]["symbol"]}
    assert c.post("/api/range-finder/add", json=body).status_code in (400, 403)
    w = c.post("/api/range-finder/add", json=body, headers=H).json()
    assert w["mode"] == "range" and w["sell_level"] > w["rebuy_level"] > w["stop_level"]
    assert c.post("/api/range-finder/add", json=body | {"symbol": "NOPE"}, headers=H).status_code == 404
    page = c.get("/api/swing").json()["watch"]
    assert page[0]["mode"] == "range" and page[0]["rebuy_level"] and page[0]["signal"]["signal"] in ("buy", "wait", "break_down", "break_up")
    api_body = {"market": "IN", "symbol": body["symbol"], "mode": "range", "sell_level": 100, "rebuy_level": 90, "stop_level": 95}
    assert c.post("/api/swing/watch", json=api_body, headers=H).status_code == 422  # levels out of order


def test_the_migration_adds_the_range_columns_and_the_run_table(conn):
    cols = {r[0] for r in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'swing_watch'").fetchall()}
    assert set(swing.RANGE_COLS) <= cols
    conn.execute("INSERT INTO range_runs (kind, market, as_of, result) VALUES ('live', 'IN', '2026-11-02', '{}'::jsonb)")
    with pytest.raises(Exception):  # noqa: B017 - a check constraint
        conn.execute("INSERT INTO range_runs (kind, market, as_of, result) VALUES ('other', 'IN', '2026-11-02', '{}'::jsonb)")
    conn.rollback()


# ------------------------------------------------------------------ v2: percentile / zigzag levels, gap filter, intraday touches, why, variants
def mdb_close(n=120, seed=1, noise=0.03, phi=0.5):
    """A replica of the MongoDB case: a range of about 330-400 with an Aug spike close of 472, a -13.5% results gap (spike -> 408), a flush
    to 300 and a -18.5% results gap (405 -> 330). The spike close, both gaps and the flush are exact."""
    way = {0: 290, 20: 320, 30: 345, 38: 430, 39: 472, 40: 408, 48: 370, 55: 332, 56: 300, 57: 334, 62: 345, 72: 398, 80: 372, 88: 405, 94: 405,
           95: 330, 100: 350, 106: 392, 110: 385, 114: 332, 117: 358, 119: 372}  # fmt: skip
    k = sorted(way)
    base = np.interp(np.arange(n), k, [way[i] for i in k])
    rng = np.random.default_rng(seed)
    u = np.zeros(n)
    for i in range(1, n):
        u[i] = phi * u[i - 1] + noise * rng.normal()
    c = base * np.exp(u)
    for i, v in ((39, 472.0), (40, 472 * 0.865), (94, 405.0), (95, 405 * 0.815), (56, 300.0)):
        c[i] = v
    return c


def mdb_panel(fillers=40, days=400):
    rng = np.random.default_rng(101)
    dates = pd.bdate_range(end="2026-11-02", periods=days)
    m = mdb_close()
    pre = m[0] * np.exp(-np.cumsum(rng.normal(0, 0.012, days - len(m)))[::-1])
    series = {"MDB": np.concatenate([pre, m])} | {f"F{i:03d}": 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.03, days))) for i in range(fillers)}
    rows = []
    for i, (sym, c) in enumerate(series.items()):
        hi, lo = c * (1 + np.abs(rng.normal(0, 0.01, days))), c * (1 - np.abs(rng.normal(0, 0.01, days)))
        rows += [(d, i, sym, c[j], hi[j], lo[j], c[j], 1.0, 1e6, True) for j, d in enumerate(dates)]
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "close", "high", "low", "adj_close", "adj_factor", "volume", "in_universe"])
    px["open"] = px["close"]
    return rf.RangePanel(px), dates


def cfg_with(**over):
    c = json.loads(json.dumps(CFG))
    c["score"].update(over)
    return c


ORIGINAL = {"range_method": "minmax", "width_min": 0.20, "vr_max": 1.0, "gap_filter": False, "intraday_touches": False}


def test_a_replica_of_mdb_is_listed_with_a_floor_near_330_and_a_ceiling_near_400_and_not_under_the_original_gates():
    p, _dates = mdb_panel()
    j, t = list(p.sym).index("MDB"), p.n - 1
    s = rf.screen(p, t, CFG, None)
    assert s["passed"][j]
    assert 325 <= s["lo"][j] <= 345 and 385 <= s["hi"][j] <= 415  # the ranges the stock traded, not the 472 spike
    assert s["raw_hi"][j] > 440  # the spike is in the window but does not set the ceiling
    assert s["gap_n"][j] >= 2  # the two results gaps are listed, not counted in the volatility
    assert not rf.screen(p, t, cfg_with(**ORIGINAL), None)["passed"][j]  # min/max range: the spike sets the ceiling, the gaps push the ratio up
    z = rf.screen(p, t, cfg_with(range_method="zigzag"), None)
    assert z["passed"][j] and 300 <= z["lo"][j] <= 345 and 385 <= z["hi"][j] <= 420  # the flush to 300 is a swing low there


def test_a_trend_still_fails_with_the_trimmed_range_and_the_looser_gates(planted):
    p, kinds = planted
    for c in (CFG, cfg_with(range_method="zigzag"), cfg_with(vr_max=1.15, gap_filter=True, intraday_touches=True)):
        n = [(rf.screen(p, t, c, None)["passed"] & (kinds == "T")).sum() / (kinds == "T").sum() for t in range(500, 880, 40)]
        assert float(np.mean(n)) <= 0.1


def test_a_trimmed_range_is_never_wider_than_the_lowest_to_highest_close(planted):
    p, _kinds = planted
    t = p.n - 1
    st = rf.window_stats(p, t, 90, CFG)
    want = np.ones(len(st["raw_lo"]), bool)
    for m in ("percentile", "zigzag"):
        lv = rf.range_levels(st, cfg_with(range_method=m), want)
        ok = np.isfinite(lv["lo"])
        assert ok.any()
        assert (lv["lo"][ok] >= st["raw_lo"][ok] - 1e-9).all() and (lv["hi"][ok] <= st["raw_hi"][ok] + 1e-9).all() and (lv["hi"][ok] > lv["lo"][ok]).all()
    lv = rf.range_levels(st, cfg_with(range_method="minmax"), want)
    assert np.allclose(lv["lo"], st["raw_lo"]) and np.allclose(lv["hi"], st["raw_hi"])


def test_the_percentile_ignores_one_spike_and_the_zigzag_takes_the_median_swing():
    x = np.r_[np.full(10, 100.0), 150.0, np.full(10, 101.0), 140.0, np.full(9, 100.0)]  # a range of 100-101, two one-day spikes
    st = {"z": x[:, None], "raw_lo": np.array([x.min()]), "raw_hi": np.array([x.max()]), "ok": np.array([True])}
    pc = rf.range_levels(st, cfg_with(range_method="percentile"), np.array([True]))
    assert pc["hi"][0] < 110 and pc["lo"][0] == pytest.approx(100.0)
    zz = np.array([100, 110, 120, 108, 98, 108, 121, 107, 99, 109, 119, 100, 102], float)  # swings 120 / 98 / 121 / 99 / 119 (10% reversal)
    lo, hi, nl, nh = rf.zigzag_levels(zz, 0.10, 2)
    assert (nl, nh) == (2, 3) and lo == pytest.approx(98.5) and hi == 120  # the last, unconfirmed low (100) is not used
    assert rf.zigzag_levels(np.linspace(100, 130, 40), 0.10, 2) is None  # a straight line has no swings


def test_gap_days_are_left_out_of_the_volatility_and_the_ratio_and_listed():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.02, (89, 2))
    r[30, 0], r[60, 0] = -0.135, -0.185  # a stock with two gap days (and one without)
    res = np.zeros_like(r, bool)
    res[60, 0] = True  # the second is a results day
    s = CFG["score"]
    ex = rf.excluded_moves(r, res, s)
    assert ex[30, 0] and ex[60, 0] and ex[:, 1].sum() <= 1 and ex[:, 0].sum() <= 4  # the 3-sigma gap and the results day
    off = rf.excluded_moves(r, res, {**s, "gap_filter": False})
    assert not off.any()
    z = np.vstack([np.ones((1, 2)) * 100, 100 * np.cumprod(1 + r, axis=0)])
    vol, _vr = rf._vol_vr(r, z, ex, 5)
    vol_raw, _ = rf._vol_vr(r, z, np.zeros_like(ex), 5)
    assert vol[0] < 0.8 * vol_raw[0] and vol[1] == pytest.approx(vol_raw[1], rel=0.1)  # the gaps inflate the raw figure only
    only_results = rf.excluded_moves(r, res, {**s, "gap_sigma": 1000.0})
    assert only_results[60, 0] and only_results.sum() == 1


def test_results_days_in_the_panel_mark_the_filing_session_and_the_next():
    p, dates = mdb_panel(fillers=1, days=300)
    n = p.set_results(pd.DataFrame({"symbol": ["MDB"], "filing_date": [dates[200]]}))
    assert n == 2 and p.RES[200, 0] and p.RES[201, 0] and p.RES.sum() == 2


def test_intraday_highs_and_lows_count_a_visit_the_close_missed_once_per_visit():
    lo, hi, z, gap = 100.0, 140.0, 0.15, 3
    close = np.array([120, 118, 116, 120, 122, 120, 118, 121, 123, 120], float)
    lows = close.copy()
    highs = close.copy()
    lows[2:4] = 101.0  # two days with a low in the bottom zone, the close above it: one visit
    highs[7:9] = 139.0
    assert rf.touches(close, lo, hi, z, gap)["bottom"] == 0
    t = rf.touches(close, lo, hi, z, gap, lows, highs)
    assert (t["bottom"], t["top"]) == (1, 1)
    lows[8] = 100.5  # five days later: a second visit
    assert rf.touches(close, lo, hi, z, gap, lows, highs)["bottom"] == 2


def test_the_variance_ratio_is_a_score_part_and_a_looser_gate():
    st = {"vr": np.array([0.5, 0.9, 1.3, 1.6]), "ac5": np.zeros(4), "ac10": np.zeros(4), "cross": np.zeros(4), "width": np.full(4, 0.3), "vol": np.full(4, 0.03)}
    comp = rf.components(st, np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), 90, CFG)
    assert list(comp["vr"]) == pytest.approx([1.0, 1 - (0.9 - 0.6) / 0.7, 0.0, 0.0])
    assert CFG["score"]["vr_max"] == 1.15 and CFG["weights"]["vr"] > 0
    assert np.isfinite(rf.score_of(comp, CFG)).all()


def _why_conn(listed):
    conn, _r, cfg, p = listed
    return conn, cfg, p


def test_why_shows_each_gate_against_its_threshold_per_window(listed):
    conn, cfg, p = _why_conn(listed)
    sym = str(p.sym[0])
    r = rf.why(conn, "IN", sym, cfg=cfg, panel=p)
    assert r["ok"] and r["symbol"] == sym and set(r["windows"]) == {"60", "90", "120"}
    keys = [g["key"] for g in r["windows"]["90"]["gates"]]
    assert keys == ["members", "vol", "trend", "adx", "width", "reversion", "crossings", "quality", "touches"]
    for w in r["windows"].values():
        assert w["passes"] == (not w["failed"]) and all("threshold" in g and "ok" in g for g in w["gates"])
        assert w["levels"] is None or w["levels"]["ceiling"] > w["levels"]["floor"]
    assert r["listed"] == (r["windows"][str(r["best_window"])]["passes"] or r["listed"])  # the closest window is a passing one if it is listed
    assert r["summary"] and r["method"] == cfg["score"]["range_method"]
    scr = rf.screen(p, p.n - 1, cfg, rf.Quality(rf._quarters(conn, "IN"), rf._cashflow(conn, "IN"), cfg))
    assert r["listed"] == bool(scr["passed"][0])
    assert "why" in rf.text_why(r).lower() and sym in rf.text_why(r)
    bad = rf.why(conn, "IN", "NOSUCH", cfg=cfg, panel=p)
    assert not bad["ok"] and "not a stock" in bad["reason"] and "NOSUCH" in rf.text_why(bad)


def test_why_names_the_failing_gate(listed):
    conn, _cfg, p = _why_conn(listed)
    sym = str(p.sym[0])
    c = cfg_with(vol_min=0.2, vol_max=0.3)
    c["quality"]["unknown_passes"] = True
    r = rf.why(conn, "IN", sym, cfg=c, panel=p)
    assert not r["listed"] and all("vol" in w["failed"] for w in r["windows"].values())
    g = r["windows"]["90"]["gates"][1]
    assert g["key"] == "vol" and not g["ok"] and "20.0% to 30.0%" in g["threshold"] and "with every day" in g["also"]
    assert "failing" in r["summary"] and "vol" in r["summary"]


def test_the_why_command_and_endpoint(listed, monkeypatch, capsys):
    conn, _r, _cfg, p = listed
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    sym = str(p.sym[0])
    monkeypatch.setattr(rf, "load_panel", lambda *a, **k: p)
    assert cli.main(["range-finder", "--why", sym, "--market", "IN"]) == 0
    out = capsys.readouterr().out
    assert sym in out and "sessions" in out and "needs" in out
    assert cli.main(["range-finder", "--why", "NOSUCHSTOCK"]) == 1  # not found: a failing exit
    assert "not a stock we have prices for" in capsys.readouterr().out
    c = TestClient(create_app())
    got = c.get(f"/api/range-finder/IN/why?symbol={sym}")
    assert got.status_code == 200 and got.json()["ok"] and got.json()["windows"]["120"]["gates"]
    assert c.get("/api/range-finder/IN/why?symbol=bad%20symbol").status_code == 422
    assert c.get("/api/range-finder/XX/why?symbol=ABC").status_code == 404


def test_the_study_compares_the_variants_and_reports_the_settings(planted):
    p, _kinds = planted
    cfg = small_cfg()
    cfg["study"]["variants"] = ["original", "zigzag", "intraday", "percentile"]  # "percentile" equals the settings: skipped
    r = rf.study_with_variants(p, "IN", cfg, None, None)
    assert r["ok"] and r["settings"]["range_method"] == "percentile"
    names = [v["name"] for v in r["variants"]]
    assert names == ["current", "original", "zigzag", "intraday"]
    cur = r["variants"][0]
    assert cur["selected"] == r["selected"] and cur["tested"] == r["cell_counts"]["tested"]
    assert all(v["overrides"] or v["name"] == "current" for v in r["variants"])
    assert "Variants" in rf.text_report(r, "study") and "Settings" in rf.text_report(r, "study")
    plain = rf.study(p, "IN", cfg, None, None)
    assert plain["cell_counts"] == r["cell_counts"]  # the main study is the same with or without the variants


# ------------------------------------------------------------------ the trend gate per window, and the Evaluator-red fold
def ranging(amp=0.065, period=36, noise=0.02, days=300, seed=11, phase=-np.pi / 2):
    """A deterministic swing (a sine of the log price) with a little noise; the phase puts the close 90 sessions ago at a trough, so the
    endpoint return is high while the range itself is flat. The last close and the one 90 sessions earlier carry no noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    x = amp * np.sin(2 * np.pi * (t - (days - 1 - 90)) / period + phase) + noise * rng.normal(size=days)
    x[days - 1] = amp * np.sin(2 * np.pi * 90 / period + phase)
    x[days - 1 - 90] = amp * np.sin(phase)
    c = 100 * np.exp(x)
    dates = pd.bdate_range("2023-01-02", periods=days)
    px = pd.DataFrame({"trade_date": dates, "instrument_id": 0, "symbol": "X", "close": c, "high": c * 1.005, "low": c * 0.995,
                       "adj_close": c, "adj_factor": 1.0, "volume": 1e6, "in_universe": True, "open": c})  # fmt: skip
    return rf.RangePanel(px)


def with_trend(method, **kw):
    c = json.loads(json.dumps(CFG))
    c["score"]["trend_method"] = method
    c["score"].update(kw)
    return c


def test_the_default_trend_method_is_still_the_endpoint_and_the_study_compares_all_three():
    assert CFG["score"]["trend_method"] == "endpoint" and CFG["score"]["trend_ends_n"] == 10
    for name, method in (("trend_endpoint", "endpoint"), ("trend_slope", "slope"), ("trend_ends", "ends")):
        assert name in CFG["study"]["variants"] and CFG["study"]["variant"][name]["score"] == {"trend_method": method}
    assert CFG["study"]["variant"]["original"]["score"]["trend_method"] == "endpoint"


def test_an_endpoint_artifact_fails_the_old_gate_and_passes_the_per_window_measures():
    p = ranging()
    t = p.n - 1
    st = rf.window_stats(p, t, 90, CFG)
    tr = st["trend_all"]
    assert tr["endpoint"][0] > CFG["score"]["trend_max"]  # 90 sessions ago was the low: the old gate calls it a trend
    assert abs(tr["slope"][0]) < CFG["score"]["trend_max"] and abs(tr["ends"][0]) < CFG["score"]["trend_max"]
    got = {}
    for m in rf.TREND_METHODS:
        cfg = with_trend(m)
        ev = rf.evaluate_window(p, t, 90, cfg, None, p.M[t] & np.isfinite(p.C[t]), p.ADX[t])
        got[m] = bool(ev["g"]["trend"][0])
        assert ev["trend"][0] == pytest.approx(tr[m][0])
    assert got == {"endpoint": False, "slope": True, "ends": True}


def test_the_trend_is_read_over_each_window_not_one_endpoint():
    p = ranging()
    t = p.n - 1
    s60, s120 = (rf.window_stats(p, t, w, with_trend("slope")) for w in (60, 120))
    assert s60["trend"][0] != s120["trend"][0]
    assert s60["trend"][0] == pytest.approx(s60["trend_all"]["slope"][0])
    assert rf.window_stats(p, t, 60, with_trend("endpoint"))["trend"][0] == pytest.approx(rf.window_stats(p, t, 120, CFG)["trend"][0])  # the old one: the same for all


def test_the_slope_and_the_ends_measure_a_steady_climb_and_a_flat_line():
    days = 200
    dates = pd.bdate_range("2023-01-02", periods=days)
    for drift, expect in ((0.0, 0.0), (0.004, np.expm1(0.004 * 89))):
        c = 100 * np.exp(drift * np.arange(days))
        px = pd.DataFrame({"trade_date": dates, "instrument_id": 0, "symbol": "X", "close": c, "high": c, "low": c, "adj_close": c, "adj_factor": 1.0,
                           "volume": 1e6, "in_universe": True, "open": c})  # fmt: skip
        st = rf.window_stats(rf.RangePanel(px), days - 1, 90, CFG)
        assert st["trend_all"]["slope"][0] == pytest.approx(expect, abs=1e-9)
        assert st["trend_all"]["endpoint"][0] == pytest.approx(np.expm1(drift * 90), abs=1e-9)
        if drift:
            assert st["trend_all"]["ends"][0] == pytest.approx(np.expm1(drift * 80), rel=0.01)  # centres of the last 10 and first 10 are 80 apart
        else:
            assert st["trend_all"]["ends"][0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("method", rf.TREND_METHODS)
def test_trending_paths_still_fail_under_every_method(planted, method):
    p, kinds = planted
    cfg = with_trend(method)
    share = []
    for t in range(500, 880, 40):
        s = rf.screen(p, t, cfg, None)
        share.append(((s["passed"] & (kinds == "T")).sum() / (kinds == "T").sum(), (s["passed"] & (kinds == "R")).sum() / (kinds == "R").sum()))
        j = np.flatnonzero(s["passed"])
        assert (np.abs(s["trend"][j]) < cfg["score"]["trend_max"]).all()
    tr, rg = (float(np.mean(x)) for x in zip(*share, strict=True))
    # a drifting random walk is sometimes flat over a window by chance (measured: endpoint 9%, slope 12%, ends 15% of them pass); ranging paths pass 3-5x as often
    assert tr <= 0.2 and tr < rg / 3
    rng = np.random.default_rng(3)
    days = 300
    c = 100 * np.exp(0.01 * np.arange(days) + 0.03 * rng.normal(size=days))  # a clear climb with the volatility the gates want
    dates = pd.bdate_range("2023-01-02", periods=days)
    px = pd.DataFrame({"trade_date": dates, "instrument_id": 0, "symbol": "X", "close": c, "high": c * 1.005, "low": c * 0.995, "adj_close": c, "adj_factor": 1.0,
                       "volume": 1e6, "in_universe": True, "open": c})  # fmt: skip
    q = rf.RangePanel(px)
    s = rf.screen(q, days - 1, cfg, None)
    assert not s["passed"][0]
    ev = rf.evaluate_window(q, days - 1, 90, cfg, None, q.M[days - 1] & np.isfinite(q.C[days - 1]), q.ADX[days - 1])
    assert not ev["g"]["trend"][0] and abs(ev["trend"][0]) > cfg["score"]["trend_max"]


def test_the_trend_method_is_a_study_setting_and_a_variant():
    p = ranging()
    st = rf.window_stats(p, p.n - 1, 90, with_trend("ends", trend_ends_n=5))
    assert st["trend"][0] == pytest.approx(p.C[p.n - 5 :, 0].mean() / p.C[p.n - 90 : p.n - 85, 0].mean() - 1)
    assert "trend_method" in rf.SETTINGS and "trend_max" in rf.SETTINGS
    r = {"ok": True, "market": "IN", "settings": {k: CFG["score"].get(k) for k in rf.SETTINGS}, "variants": []}
    assert r["settings"]["trend_method"] == "endpoint"


def test_why_shows_the_trend_by_the_configured_method_and_all_three(listed):
    conn, cfg, p = _why_conn(listed)
    sym = str(p.sym[0])
    for m in ("endpoint", "slope"):
        c = json.loads(json.dumps(cfg))
        c["score"]["trend_method"] = m
        r = rf.why(conn, "IN", sym, cfg=c, panel=p)
        g = r["windows"]["90"]["gates"][2]
        assert g["key"] == "trend" and ("endpoint" in g["label"] if m == "endpoint" else "slope" in g["label"])
        assert all(x in g["also"] for x in ("endpoint", "slope", "ends"))


def test_red_stocks_are_listed_in_a_fold_with_the_red_check_named(listed):
    _conn, r, _cfg, _p = listed
    assert len(r["excluded_red"]) == 1
    x = r["excluded_red"][0]
    assert x["symbol"] not in [y["symbol"] for y in r["rows"]]  # still off the list
    assert x["evaluator"]["verdict"] == "red" and x["floor"] < x["ceiling"] and x["score"] > 0
    assert x["evaluator"]["red"] == [{"id": "C1", "name": "Going-concern doubt", "evidence": "auditor flag"}]  # only the red check, not the amber one
    out = rf.text_report(r, "live")
    assert "Excluded: Evaluator red (1)" in out and x["symbol"] in out and "C1 Going-concern doubt" in out
    assert all(y["evaluator"]["verdict"] != "red" for y in r["rows"])


def test_the_fold_is_empty_when_the_evaluator_check_is_off(listed, monkeypatch):
    conn, _r, cfg, p = listed
    c = json.loads(json.dumps(cfg))
    c["quality"]["evaluator_not_red"] = False
    r = rf.live(conn, "IN", as_of=p.index[-1].date(), cfg=c, panel=p)
    assert r["excluded_red"] == [] and "Excluded" not in rf.text_report(r, "live")


def test_why_prints_the_red_checks(listed, capsys):
    conn, r, cfg, p = listed
    sym = r["excluded_red"][0]["symbol"]
    w = rf.why(conn, "IN", sym, cfg=cfg, panel=p)
    assert w["evaluator"]["verdict"] == "red" and [c["id"] for c in w["evaluator"]["red"]] == ["C1"]
    assert "C1 Going-concern doubt" in w["summary"] if w["listed"] else True
    out = rf.text_why(w)
    assert "RED C1 Going-concern doubt: auditor flag" in out and "B2" not in out


def test_the_page_and_the_api_carry_the_fold(listed, monkeypatch):
    conn, r, _cfg, _p = listed
    rf.save(conn, "live", r)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    got = TestClient(create_app()).get("/api/range-finder/IN").json()
    assert got["excluded_red"][0]["evaluator"]["red"][0]["id"] == "C1"
    js = (Path(rf.__file__).parents[1] / "web" / "static" / "app.js").read_text()
    assert "Excluded: Evaluator red" in js and "rfRedFold(d, m)" in js


# ------------------------------------------------------------------ round trips (how the owner trades a range)
TCFG = rf.load_config()  # the real [trips]: tol 3%, 2+ trips with 15%+ after costs, intraday fills
SIDE = rf.COSTS["US"] / 2


def scan(rows, buy=103.0, sell=135.8, side=0.0, min_gain=0.0, record=True):
    """rows: (open, high, low) per day for one stock."""
    a = np.array(rows, float)
    return rf.trip_scan(
        a[:, [0]], a[:, [1]], a[:, [2]], np.array([buy]), np.array([sell]), side, min_gain, record
    )


def test_trips_alternate_buy_zone_then_sell_zone_and_count_only_completed_ones():
    r = scan(
        [
            (110, 112, 102),  # d0 low reaches the buy limit: bought at 103
            (110, 111, 101),  # d1 still holding, another touch of the buy zone: not a second buy
            (120, 137, 118),  # d2 high reaches the sell limit: sold at 135.8 (trip 1)
            (130, 138, 125),  # d3 another touch of the sell zone: nothing to sell
            (110, 112, 100),  # d4 buy again (trip 2 opens)
            (120, 140, 118),  # d5 sell (trip 2)
            (120, 125, 101),  # d6 buy again: still open at the end
        ]
    )
    assert int(r["n"][0]) == 2 and bool(r["open"][0]) and int(r["open_i"][0]) == 6
    assert [(t["buy_i"], t["sell_i"]) for t in r["trips"][0]] == [(0, 2), (4, 5)]
    assert r["trips"][0][0]["gain"] == pytest.approx(135.8 / 103 - 1)
    assert int(r["days_sum"][0]) == 2 + 1


def test_a_sell_needs_a_later_day_than_its_buy_and_a_buy_needs_a_sell_first():
    r = scan([(100, 140, 100)])  # one day touches both zones: bought, not sold on the same day
    assert int(r["n"][0]) == 0 and bool(r["open"][0])
    r = scan([(110, 120, 110), (110, 138, 110)])  # a sell zone touch with nothing bought is no trip
    assert int(r["n"][0]) == 0 and not bool(r["open"][0])
    r = scan(
        [(110, 112, 102), (110, 140, 100)]
    )  # the next day sells; that day's low does not buy again
    assert int(r["n"][0]) == 1 and not bool(r["open"][0])


def test_a_limit_fills_at_the_open_when_the_day_gaps_through_it_and_costs_come_off():
    r = scan(
        [(98, 99, 97), (142, 144, 141)], side=0.001
    )  # gap down through the buy limit, gap up through the sell limit
    t = r["trips"][0][0]
    assert t["buy_px"] == 98 and t["sell_px"] == 142
    assert t["gain"] == pytest.approx(142 / 98 * (1 - 0.001) ** 2 - 1)
    assert float(r["gain_sum"][0]) == pytest.approx(t["gain"])


def test_the_trip_gain_gate_counts_only_trips_with_enough_gain():
    rows = [
        (110, 112, 102),
        (108, 137, 105),
    ] * 3  # the sell day opens below the limit, so it fills at the limit (not at a gap-up open)
    assert int(scan(rows, sell=135.8, min_gain=0.15)["good"][0]) == 3  # 135.8 / 103 = +31.8%
    assert (
        int(scan(rows, sell=110.0, min_gain=0.15)["good"][0]) == 0
    )  # sells at +6.8%: completed trips, none with 15%
    assert int(scan(rows, sell=110.0, min_gain=0.15)["n"][0]) == 3


def triangle(lo=100.0, hi=140.0, period=30, days=130, start=0):
    t = np.arange(days) + start
    ph = (t % period) / period
    return lo + (hi - lo) * np.where(ph < 0.5, ph * 2, 2 - ph * 2)


def make_panel(close, hi_pad=1.004, lo_pad=0.996, open_=None, sym="X"):
    days = len(close)
    dates = pd.bdate_range("2026-01-05", periods=days)
    c = np.asarray(close, float)
    px = pd.DataFrame({"trade_date": dates, "instrument_id": 0, "symbol": sym, "close": c, "high": c * hi_pad, "low": c * lo_pad, "adj_close": c,
                       "adj_factor": 1.0, "volume": 1e6, "in_universe": True, "open": c if open_ is None else open_})  # fmt: skip
    return rf.RangePanel(px)


def open_cfg(**trips):
    """Every gate but the round trips wide open, so a stock passes or fails on its trips alone."""
    c = json.loads(json.dumps(TCFG))
    c["score"] |= {"vol_min": 0.0, "vol_max": 1.0, "trend_max": 10.0, "adx_max": 100, "vr_max": 100, "crossings_min": 0, "width_min": 0.05, "width_max": 2.0,
                   "touches_min": 0, "range_method": "minmax", "windows": [90]}  # fmt: skip
    c["trips"] |= trips
    return c


def gate_of(p, cfg, t=None):
    t = p.n - 1 if t is None else t
    ev = rf.evaluate_window(
        p, t, 90, rf.with_market(cfg, "US"), None, p.M[t] & np.isfinite(p.C[t]), p.ADX[t]
    )
    return ev


def test_a_ranging_stock_with_two_trips_of_15_percent_passes_and_the_score_is_trips_per_month_times_gain():
    p = make_panel(triangle())
    ev = gate_of(p, open_cfg())
    assert bool(ev["passed"][0])
    n, good = int(ev["trips"]["n"][0]), int(ev["trips"]["good"][0])
    assert n >= 2 and good == n
    ts = ev["trips"]["stats"]
    assert ts["per_month"][0] == pytest.approx(n / (90 / 21))
    assert ts["pm"][0] == pytest.approx(ts["per_month"][0] * ts["avg_gain"][0])
    assert ts["score"][0] == pytest.approx(
        min(100.0, 100 * ts["pm"][0] / TCFG["trips"]["score_full"])
    )
    assert ev["score"][0] == pytest.approx(
        min(100.0, ts["score"][0] + TCFG["trips"]["tiebreak"] * ev["old_score"][0] / 100)
    )
    assert ev["funnel"]["trips"] == 1


def test_one_trip_a_narrow_range_or_an_open_trip_does_not_pass_the_gate():
    one = gate_of(
        make_panel(triangle(period=90, days=130)), open_cfg()
    )  # a single swing in the window
    assert int(one["trips"]["n"][0]) <= 1 and not bool(one["passed"][0])
    narrow = gate_of(
        make_panel(triangle(lo=100, hi=116)), open_cfg()
    )  # 116 x 0.97 / (100 x 1.03) is +9%: trips complete, none reaches 15%
    assert (
        int(narrow["trips"]["n"][0]) >= 2
        and int(narrow["trips"]["good"][0]) == 0
        and not bool(narrow["passed"][0])
    )
    # the last swing is still open: only completed trips count
    c = triangle(period=30, days=130)
    c[-8:] = np.linspace(c[-9], 101, 8)
    p = make_panel(c)
    ev = gate_of(p, open_cfg())
    assert bool(ev["trips"]["open"][0])
    td = rf.trip_detail(
        p,
        p.n - 1,
        0,
        90,
        float(ev["lv"]["lo"][0]),
        float(ev["lv"]["hi"][0]),
        rf.with_market(TCFG, "US"),
    )
    assert td["open"] and td["open"]["buy"] and td["completed"] == int(ev["trips"]["n"][0])
    assert {"buy", "sell", "buy_px", "sell_px", "gain", "sessions"} <= set(td["trips"][0]) and td[
        "avg_gain"
    ] > 0.15


def test_more_trips_rank_above_fewer_and_the_old_score_breaks_ties():
    fast = gate_of(
        make_panel(triangle(period=20)), open_cfg(score_full=20.0)
    )  # a large full-score level, so neither is clipped to 100
    slow = gate_of(make_panel(triangle(period=40)), open_cfg(score_full=20.0))
    assert fast["score"][0] > slow["score"][0] and int(fast["trips"]["n"][0]) > int(
        slow["trips"]["n"][0]
    )
    a = rf.trip_stats({"n": np.array([2]), "gain_sum": np.array([0.4]), "days_sum": np.array([20])}, 84, TCFG)
    assert (
        a["per_month"][0] == pytest.approx(0.5)
        and a["avg_gain"][0] == pytest.approx(0.2)
        and a["pm"][0] == pytest.approx(0.1)
        and a["score"][0] == pytest.approx(100.0)
    )


def test_trips_fill_from_the_days_low_and_high_not_only_the_close():
    c = triangle(lo=105.0, hi=135.0)  # the closes never reach 100 x 1.03 / 140 x 0.97 ...
    p = make_panel(c, hi_pad=1.08, lo_pad=0.93)  # ... but the day's high and low do
    cfg = open_cfg()
    lv = {"lo": np.array([100.0]), "hi": np.array([140.0])}
    intr = rf.trips_for_window(p, p.n - 1, 90, lv["lo"], lv["hi"], cfg, 0.0)
    closes = rf.trips_for_window(p, p.n - 1, 90, lv["lo"], lv["hi"], open_cfg(intraday=False), 0.0)
    assert int(intr["n"][0]) >= 2 and int(closes["n"][0]) == 0


def test_the_live_list_ranks_by_trips_and_keeps_the_old_score_as_a_column(listed):
    conn, _r, _cfg, p = listed
    c = json.loads(json.dumps(TCFG))
    c["quality"]["unknown_passes"] = True
    c["trips"] |= {"min_trips": 1, "min_gain": 0.05}
    r = rf.live(conn, "IN", as_of=p.index[-1].date(), cfg=c, panel=p)
    assert r["ok"] and r["rows"]
    for x in r["rows"]:
        assert (
            x["old_score"] is not None
            and x["trips"]["completed"] >= 1
            and {"avg_gain", "days_per_trip", "per_month", "trips", "open"} <= set(x["trips"])
        )
    assert [x["score"] for x in r["rows"]] == sorted((x["score"] for x in r["rows"]), reverse=True)
    text = rf.text_report(r, "live")
    assert "trips" in text and "old" in text


def adjusted_panel(split_on=60, days=130, factor_ok=True):
    """A ranging US stock with a 2:1 split: raw closes halve on the split day; the vendor's adjusted close does not, and the factor
    (adjusted / raw) scales the raw open / high / low. With factor_ok False the adjustment is missing (adj_close = raw)."""
    base = triangle(lo=100.0, hi=135.0, period=30, days=days)
    raw = np.where(np.arange(days) >= split_on, base / 2, base)
    adj = base if factor_ok else raw
    fac = adj / raw
    dates = pd.bdate_range("2026-07-01", periods=days)
    px = pd.DataFrame({"trade_date": dates, "instrument_id": 0, "symbol": "APH", "close": raw, "high": raw * 1.01, "low": raw * 0.99, "open": raw,
                       "adj_close": adj, "adj_factor": fac, "volume": 1e6, "in_universe": True})  # fmt: skip
    return rf.RangePanel(px)


def test_split_adjusted_windows_have_no_fake_jump_and_an_unadjusted_split_is_never_ranked():
    ok = adjusted_panel()
    t = ok.n - 1
    for arr in (ok.C, ok.OP, ok.HI, ok.LO):
        step = arr[1:] / arr[:-1]
        assert step.min() > 0.6 and step.max() < 1.6  # no 50% (or 2x) jump anywhere in the window
    assert not bool(rf.split_suspect(ok, t, 90)[0])
    bad = adjusted_panel(factor_ok=False)
    assert float((bad.C[1:] / bad.C[:-1]).min()) < 0.55  # the raw halving shows
    assert bool(rf.split_suspect(bad, t, 90)[0])
    cfg = open_cfg()
    assert bool(gate_of(ok, cfg)["passed"][0]) and not bool(gate_of(bad, cfg)["passed"][0])
    # a high / low that was not adjusted with the close is also caught (the close alone looks fine)
    fine = adjusted_panel()
    fine.HI[60:] /= (
        2  # the raw high carried across the split without the factor: it cannot contain the adjusted close
    )
    assert bool(rf.split_suspect(fine, t, 90)[0])


def test_the_real_adjustment_pipeline_leaves_a_us_split_without_a_jump():
    from jineeei.research import data

    days = 80
    base = triangle(lo=100.0, hi=135.0, period=30, days=days)
    raw = np.where(np.arange(days) >= 50, base / 2, base)
    dates = pd.bdate_range("2026-06-01", periods=days)
    df = pd.DataFrame({"trade_date": dates, "instrument_id": 0, "symbol": "APH", "series": "", "open": raw, "high": raw * 1.01, "low": raw * 0.99, "close": raw,
                       "prev_close": np.nan, "vendor_adj_close": base, "volume": 1e6, "turnover": raw * 1e6, "listed_on": None, "in_universe": True})  # fmt: skip
    out = data.add_adjustments(df, "US", pd.Series(dates), None)
    for col in ("close", "high", "low", "open"):
        adj = out[col] * out["adj_factor"]
        assert (adj.iloc[1:].to_numpy() / adj.iloc[:-1].to_numpy()).min() > 0.6, col
    p = rf.RangePanel(out)
    assert not bool(rf.split_suspect(p, p.n - 1, 60)[0])


def test_the_study_trades_the_round_trip_rule_forward_with_the_range_fixed_at_the_signal():
    # one path: dips to the buy limit on day 2, reaches the sell limit on day 5, dips again on day 8 and is still held at the end
    O = np.array([[100, 110, 110, 118, 120, 125, 120, 118, 118, 118, 118]], float)
    Hh = np.array([[100, 112, 112, 120, 125, 138, 122, 119, 119, 119, 119]], float)
    Ll = np.array([[100, 108, 102, 116, 119, 124, 118, 117, 101, 117, 117]], float)
    C = np.array([[100, 110, 108, 118, 122, 136, 120, 118, 110, 118, 112]], float)
    lo, hi, tol = 100.0, 140.0, 0.03
    s = rf.simulate_trips(
        O, Hh, Ll, C, [lo * (1 + tol)], [hi * (1 - tol)], [lo * 0.95], [hi * 1.05], 0.0
    )
    assert float(s["trips"][0]) == 1 and float(s["trip_wins"][0]) == 1
    first = (hi * (1 - tol)) / (lo * (1 + tol))
    assert float(s["trip_sum"][0]) == pytest.approx(first - 1)
    second_open = 112 / 103  # bought on day 8 at the limit 103, valued at the last close 112
    assert float(s["ret"][0]) == pytest.approx(first * second_open - 1)
    assert float(s["hold"][0]) == pytest.approx(
        112 / 110 - 1
    )  # holding: bought at the day-1 open, valued at the last close
    assert not bool(s["dn_hit"][0]) and not bool(s["up_hit"][0])
    # a close below the stop sells at that close and ends the buying
    C2 = C.copy()
    C2[0, 9] = 94.0
    s2 = rf.simulate_trips(O, Hh, Ll, C2, [103.0], [135.8], [95.0], [147.0], 0.0)
    assert (
        bool(s2["dn_hit"][0])
        and float(s2["stop_n"][0]) == 1
        and float(s2["stop_sum"][0]) == pytest.approx(94.0 / 103 - 1)
    )


def test_the_study_uses_the_round_trip_rule_and_reports_how_often_the_range_broke(planted):
    p, _ = planted
    cfg = small_cfg()
    cfg["trips"] = {**TCFG["trips"], "min_trips": 1, "min_gain": 0.05}
    cfg["quality"]["unknown_passes"] = True
    r = rf.study(p, "US", rf.with_market(cfg, "US"), None, None)
    assert r["ok"] and r["rule"] == "round_trips"
    assert r["breaks"]["n"] > 0 and {"down", "up", "none"} <= set(r["breaks"])
    assert r["cells"] and all("trips" in c["fit"] for c in r["cells"])
    assert "Round trips" in rf.text_report(r, "study")
    old = rf.study(p, "US", small_cfg(), None, None)
    assert old["rule"] == "closes"


def test_the_trip_variant_is_in_the_study_comparison(planted):
    p, _ = planted
    cfg = small_cfg()
    cfg["trips"] = {**TCFG["trips"], "min_trips": 1, "min_gain": 0.05}
    cfg["quality"]["unknown_passes"] = True
    cfg["study"]["variants"] = ["no_trips"]
    cfg["study"]["variant"] = TCFG["study"]["variant"]
    r = rf.study_with_variants(p, "US", cfg, None, None)
    assert [v["name"] for v in r["variants"]] == ["current", "no_trips"]
    assert r["variants"][1]["overrides"] == {"trips.enabled": False}


def test_the_acceptance_check_reports_listed_and_below_gate_cases(listed):
    conn, _r, _cfg, p = listed
    c = json.loads(json.dumps(TCFG))
    c["quality"]["unknown_passes"] = True
    c["trips"] |= {"min_trips": 1, "min_gain": 0.05}
    symbols = [str(x) for x in p.sym]
    r0 = rf.live(conn, "IN", as_of=p.index[-1].date(), cfg=c, panel=p)
    on = r0["rows"][0]["symbol"]
    off = next(s for s in symbols if s not in {x["symbol"] for x in r0["rows"]} and s != on)
    c["trips"]["acceptance"] = {
        "market": "IN",
        "as_of": p.index[-1].date().isoformat(),
        "listed": [on],
        "below_gate": [off],
    }
    a = rf.acceptance(conn, c, panel=p)
    assert [x["symbol"] for x in a["rows"]] == [on, off]
    assert a["rows"][0]["ok"] and "on the list" in a["rows"][0]["detail"]
    text = rf.text_acceptance(a)
    assert on in text and off in text and "expected" in text
    c["trips"]["acceptance"]["listed"] = [off]
    bad = rf.acceptance(conn, c, panel=p)
    assert not bad["ok"] and "MISS" in rf.text_acceptance(bad)


def test_why_shows_the_round_trips_with_their_dates(listed):
    conn, _r, _cfg, p = listed
    c = json.loads(json.dumps(TCFG))
    c["quality"]["unknown_passes"] = True
    c["trips"] |= {"min_trips": 1, "min_gain": 0.05}
    sym = rf.live(conn, "IN", as_of=p.index[-1].date(), cfg=c, panel=p)["rows"][0]["symbol"]
    w = rf.why(conn, "IN", sym, cfg=c, panel=p)
    keys = [g["key"] for g in w["windows"]["90"]["gates"]]
    assert keys[-1] == "trips" and "touches" in keys
    tg = next(g for g in w["windows"]["90"]["gates"] if g["key"] == "touches")
    assert tg["replaced"] and "replaced by round trips" in tg["label"]
    td = w["windows"][str(w["best_window"])]["trips"]
    assert td["completed"] >= 1 and td["trips"][0]["buy"] < td["trips"][0]["sell"]
    out = rf.text_why(w)
    assert "round trips" in out and td["trips"][0]["buy"] in out and "sold" in out
