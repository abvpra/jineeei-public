"""The intraday history test on Tomorrow's catalysts: ORB / volume-filtered ORB / VWAP entries on planted minute bars, costs by position size,
risk-based quantity, the walk-forward split, the 30-trade rule, and no network. Research only: nothing here can place an order."""

import datetime as dt
import socket

import numpy as np
import pytest

from jineeei.research import catalyst_intraday as ci
from jineeei.research import costs, news_study
from jineeei.research import intraday_study as its
from jineeei.research import news_minute as nm

DAY = dt.date(2026, 10, 7)
CFG = ci.load_config()
CCFG = costs.load_config()
S = dict(its.SETTINGS)


def bars(over: dict[int, tuple], base: float = 100.0, n: int = 375, vol: float = 1000.0) -> nm.Day:
    """A flat day (every minute = base) with the listed minutes replaced by (open, high, low, close)."""
    o, h, lo, c = (np.full(n, base) for _ in range(4))
    for k, (a, b, d, e) in over.items():
        o[k], h[k], lo[k], c[k] = a, b, d, e
    return nm.Day(np.arange(n), o, h, lo, c, np.full(n, vol), 1)


def sd(over, base=100.0, vol=1000.0, prev=None, day=DAY, group="picks") -> its.StockDay:
    d = bars(over, base, vol=vol)
    p = ci.path_from_bars(day, d, CFG)
    assert p is not None
    pv = [5000.0] * 20 if prev is None else prev
    return its.StockDay(day, "AAA", group, p, d.v, {5: pv, 10: [2 * x for x in pv], 15: [3 * x for x in pv]})


def opening_range(n: int) -> dict:
    """The first n minutes: high 101, low 99."""
    return {k: (100, 101, 99, 100) for k in range(n)}


# ----------------------------------------------------------------------------- ORB entries
@pytest.mark.parametrize("n", [5, 10, 15])
def test_each_orb_enters_the_minute_after_the_first_close_above_the_range_high_and_stops_at_the_range_low(n):
    over = opening_range(n) | {n + 1: (100, 102.5, 100, 102), n + 2: (102, 102, 102, 102)}   # the close of minute n+1 is the signal
    x = sd(over)
    j, entry, stop = its.orb_entry(x, n, False, CFG, S)
    assert (j, entry, stop) == (n + 2, 102.0, 99.0)                       # bought at the next minute's open; stop = the range low
    # a close at the high itself is not a break: moving the signal to exactly 101 moves nothing
    quiet = sd(opening_range(n) | {n + 1: (100, 101, 100, 101)})
    assert its.orb_entry(quiet, n, False, CFG, S).startswith("no close above")
    # the stop: the next bar trades through the range low, so the position ends at that bar's low, a loss
    hit = sd(over | {n + 4: (102, 102, 98.4, 98.6)})
    r = its.trade(hit, f"ORB{n}", "5000", CFG, CCFG, S)
    assert r["entry_m"] == n + 2 and r["stopped"] and r["ret"] < 0 and r["net"] < 0
    # no stop-out: the day ends at 15:15 flat at 100 (a small loss from the entry at 102 and the costs)
    r2 = its.trade(sd(over), f"ORB{n}", "5000", CFG, CCFG, S)
    assert not r2["stopped"] and r2["ret"] < 0


def test_a_gap_open_through_the_range_low_is_not_a_trade():
    over = opening_range(5) | {6: (100, 102.5, 100, 102), 7: (98, 98, 98, 98)}   # the next open is already below the stop
    assert its.orb_entry(sd(over), 5, False, CFG, S) == "no valid stop"


def test_the_volume_filter_skips_a_quiet_day_and_needs_ten_sessions():
    over = opening_range(5) | {6: (100, 102.5, 100, 102), 7: (102, 102, 102, 102)}
    quiet = sd(over, vol=1000.0)                 # 5 minutes x 1000 = 5000 = the usual 5000: not 2x
    busy = sd(over, vol=2500.0)                  # 12500 >= 2 x 5000
    assert its.orb_entry(quiet, 5, True, CFG, S) == "volume under 2x its usual"
    assert its.orb_entry(busy, 5, True, CFG, S)[0] == 7
    assert its.orb_entry(quiet, 5, False, CFG, S)[0] == 7                      # without the filter the quiet day trades
    few = sd(over, vol=2500.0, prev=[5000.0] * 9)
    assert its.orb_entry(few, 5, True, CFG, S) == "volume under 2x its usual"  # 9 sessions with bars: skipped
    assert its.trade(quiet, "ORB5v", "5000", CFG, CCFG, S) == "volume under 2x its usual"
    assert isinstance(its.trade(busy, "ORB5v", "5000", CFG, CCFG, S), dict)


# ----------------------------------------------------------------------------- VWAP
def test_vwap_enters_after_a_touch_when_a_close_is_back_above_and_stops_half_a_percent_under_vwap():
    over = {20: (100, 100, 98, 98.5), 21: (98.5, 98.5, 98.5, 98.5), 22: (98.5, 98.5, 98.5, 98.5), 23: (98.5, 98.5, 98.5, 98.5),
            24: (98.5, 98.5, 98.5, 98.5), 25: (98.5, 100.6, 98.5, 100.5), 26: (100.5, 100.5, 100.5, 100.5)}  # fmt: skip
    x = sd(over)
    j, entry, stop = its.vwap_entry(x, CFG, S)
    vw = its.vwap_series(x.path, x.vol)
    assert j == 26 and entry == 100.5                       # signal on the close of minute 25, bought at minute 26's open
    assert stop == pytest.approx(vw[25] * 0.995)
    assert vw[24] > 98.5 > stop - 3                         # the price sat under VWAP before the signal
    assert its.vwap_entry(sd({}), CFG, S) == "no close back above VWAP after a touch"   # a flat day never closes above VWAP
    assert isinstance(its.trade(x, "VWAP", "25000", CFG, CCFG, S), dict)


# ----------------------------------------------------------------------------- costs and sizing
def test_costs_differ_by_position_size():
    x = sd({})
    pct = {}
    for sz in ("5000", "25000", "50000"):
        r = its.trade(x, "OPEN", sz, CFG, CCFG, S)
        pct[sz] = r["fees"] / (r["qty"] * 100.0)
        assert r["qty"] == int(float(sz) // 100)
    assert pct["5000"] > pct["25000"] >= pct["50000"]       # the minimum brokerage weighs most on the small position
    assert its.trade(sd({}, base=6000.0), "OPEN", "5000", CFG, CCFG, S) == "price above the budget per stock"


def test_risk_based_quantity_is_risk_over_the_stop_distance_capped_at_a_fifth_of_the_account():
    assert its.qty_for("risk", 100.0, 95.0, S) == 100        # 500 / 5
    assert its.qty_for("risk", 100.0, 99.0, S) == 200        # 500 / 1 = 500 shares, capped at 20,000 / 100
    assert its.qty_for("risk", 100.0, None, S) == 200        # no stop (OPEN): the cap
    assert its.qty_for("5000", 100.0, 99.0, S) == 50
    over = opening_range(5) | {6: (100, 102.5, 100, 102), 7: (102, 102, 102, 102)}
    r = its.trade(sd(over), "ORB5", "risk", CFG, CCFG, S)    # entry 102, stop 99: 500 / 3 = 166, cap 20,000 / 102 = 196
    assert r["qty"] == 166
    ref = its.trade(sd({}), "A", "risk", CFG, CCFG, S)       # A: stop 1% under 100: 500 / 1 = 500, cap 200
    assert ref["qty"] == 200


def test_the_reference_variants_are_the_paper_tests_own():
    x = sd({})
    for v in ("A", "B", "C", "OPEN"):
        mine = its.trade(x, v, "5000", CFG, CCFG, S)
        theirs = ci.simulate(x.path, v, CFG, CCFG)
        if theirs["status"] != "traded":
            assert mine == theirs["no_trade_reason"]
        else:
            assert mine["net"] == theirs["net"] and mine["qty"] == theirs["qty"]


# ----------------------------------------------------------------------------- walk forward, verdict, no network
def test_the_walk_forward_split():
    assert its.period_of(dt.date(2026, 3, 31), S) is None
    assert its.period_of(dt.date(2026, 4, 1), S) == "fit"
    assert its.period_of(dt.date(2026, 8, 31), S) == "fit"
    assert its.period_of(dt.date(2026, 9, 1), S) == "judged"


def planted(first: dt.date, days: int, picks_per_day: int = 1) -> list[its.StockDay]:
    out = []
    for k in range(days):
        d = first + dt.timedelta(days=k)
        out += [sd({}, day=d, group="picks") for _ in range(picks_per_day)]
        out += [sd({}, day=d, group="control") for _ in range(2)] + [sd({}, day=d, group="pool") for _ in range(3)]
    return out


def test_a_verdict_needs_thirty_trades_in_the_judged_months(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("the study must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    s = {**S, "reps": 50}
    few = its.analyse(planted(dt.date(2026, 10, 1), 29), CFG, CCFG, s)["variants"]["OPEN"]
    assert few["sizing"]["5000"]["picks"]["judged"]["n"] == 29 and few["verdict"]["judged"] == "too_few"
    r = its.analyse(planted(dt.date(2026, 10, 1), 30), CFG, CCFG, s)
    o = r["variants"]["OPEN"]
    assert o["sizing"]["5000"]["picks"]["judged"]["n"] == 30 and o["verdict"]["judged"] in ("above", "inside", "below")
    assert o["verdict"]["fit"] == "too_few" and o["sizing"]["5000"]["picks"]["fit"]["n"] == 0     # nothing in the fit months
    assert r["headline"]["verdict"] == "too_few"                                                  # nothing to choose from in the fit months
    assert news_study.verdict(29, 0.01, [-0.01, 0, 0.005], 30) == "too_few"
    assert news_study.verdict(30, 0.01, [-0.01, 0, 0.005], 30) == "above"


def test_fit_months_choose_and_the_judged_months_check():
    s = {**S, "reps": 50, "min_trades": 3}
    sds = planted(dt.date(2026, 6, 1), 4) + planted(dt.date(2026, 10, 1), 4)
    r = its.analyse(sds, CFG, CCFG, s)
    h = r["headline"]
    assert h["variant"] in its.VARIANTS and h["judged"]["n"] == 4
    assert r["variants"]["OPEN"]["sizing"]["5000"]["picks"]["fit"]["n"] == 4
    assert set(r["variants"]["OPEN"]["sizing"]) == {"5000", "25000", "50000", "risk"}
    st = its.stats([{"day": DAY, "ret": 0.02, "net": 100.0, "fees": 5.0}, {"day": DAY, "ret": -0.01, "net": -50.0, "fees": 5.0}, {"day": DAY, "none": "x"}])
    assert st["n"] == 2 and st["no_trades"] == 1 and st["hit"] == 0.5 and st["avg_win"] == 0.02 and st["avg_loss"] == -0.01
    assert st["worst_day"] == pytest.approx(0.005)
