"""World markets maths: time-zone alignment (no same-day look-ahead), holiday gaps, rebasing, ratios, correlations on planted series."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.collectors import world
from jineeei.research import world_markets as wm

KINDS = {
    "nifty50": "price",
    "niftybank": "price",
    "spx": "price",
    "vix": "vol",
    "usdinr": "fx",
    "us10y": "yield",
    "n225": "price",
}
CLOCK = {"nifty50": ("Asia/Kolkata", "15:30"), "niftybank": ("Asia/Kolkata", "15:30"), "spx": ("America/New_York", "16:00"),
         "vix": ("America/New_York", "16:15"), "usdinr": ("America/New_York", "17:00"), "us10y": ("America/New_York", "15:30"),
         "n225": ("Asia/Tokyo", "15:30")}  # fmt: skip


def frame(key, dates, closes):
    tz, t = CLOCK[key]
    f = pd.DataFrame(
        {"open": closes, "close": closes},
        index=[d.date() if hasattr(d, "date") else d for d in dates],
    )
    f["close_at"] = pd.to_datetime([world.instant(d, t, tz) for d in f.index], utc=True)
    return f


def walk(rets, start=100.0):
    return start * np.cumprod(1 + np.asarray(rets))


def days(n, start="2024-01-01"):
    return list(pd.bdate_range(start, periods=n))


# ----------------------------------------------------------------------------- the clock
def test_us_close_in_ist_follows_daylight_saving():
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    summer = world.instant(dt.date(2026, 6, 10), "16:00", "America/New_York").astimezone(ist)
    winter = world.instant(dt.date(2026, 12, 10), "16:00", "America/New_York").astimezone(ist)
    assert (summer.day, summer.hour, summer.minute) == (
        11,
        1,
        30,
    )  # 01:30 IST the next morning in US summer time
    assert (winter.day, winter.hour, winter.minute) == (11, 2, 30)  # 02:30 IST in winter
    nse = world.instant(dt.date(2026, 6, 10), "15:30", "Asia/Kolkata")
    assert nse < summer and nse.date() == dt.date(
        2026, 6, 10
    )  # India's close comes BEFORE the US session of the same date closes


# ----------------------------------------------------------------------------- alignment
def planted(n=600, lag_beta=0.8, seed=3):
    rng = np.random.default_rng(seed)
    d = days(n)
    u = rng.normal(0, 0.01, n)  # the US return of each date
    r_in = np.zeros(n)
    r_in[1:] = lag_beta * u[:-1] + rng.normal(
        0, 0.003, n - 1
    )  # India reacts to the PREVIOUS US session
    return d, u, r_in, {"nifty50": frame("nifty50", d, walk(r_in)), "spx": frame("spx", d, walk(u))}


def test_india_day_pairs_with_the_previous_us_session():
    d, u, r_in, fr = planted()
    ar = wm.aligned_returns(fr, KINDS, ["nifty50", "spx"])
    # the US session of date t lands on the Indian day AFTER it (t+1), the Indian day keeps its own return
    assert ar.loc[d[10].date(), "nifty50"] == pytest.approx(r_in[10], rel=1e-6)
    assert ar.loc[d[10].date(), "spx"] == pytest.approx(u[9], rel=1e-6)
    m = wm.correlation_matrix(fr, KINDS, ["nifty50", "spx"], "3Y", "daily")
    aligned, same = m["aligned"][0][1], m["same"][0][1]
    assert aligned > 0.9  # the planted next-day link is found when the clock is right
    assert abs(same) < 0.15  # and hidden when the dates are paired naively
    assert "01:30 IST" in m["note"] and "02:30 IST" in m["note"]


def test_a_friday_us_close_lands_on_monday_in_india():
    d, u, _, fr = planted(60)
    ar = wm.aligned_returns(fr, KINDS, ["nifty50", "spx"])
    fri = next(x for x in d if x.weekday() == 4 and x > d[5])
    mon = fri + pd.Timedelta(days=3)
    assert ar.loc[mon.date(), "spx"] == pytest.approx(
        u[d.index(fri)], rel=1e-6
    )  # Friday's US close is Saturday 02:30 IST: Monday's window


def test_a_holiday_is_a_gap_not_a_zero_return():
    d, _u, _, fr = planted(60)
    hol = d[30]  # a US holiday: no session
    fr["spx"] = fr["spx"].drop(hol.date())
    ar = wm.aligned_returns(fr, KINDS, ["nifty50", "spx"])
    assert np.isnan(
        ar.loc[d[31].date(), "spx"]
    )  # India d31 has no US session before it: empty, not 0.0
    # the return after the holiday spans both days and lands on d32 as one compounded move
    lv = fr["spx"]["close"]
    assert ar.loc[d[32].date(), "spx"] == pytest.approx(
        lv.loc[d[31].date()] / lv.loc[d[29].date()] - 1, rel=1e-6
    )
    assert (ar["spx"].dropna() != 0).all()


def test_an_indian_holiday_compounds_the_us_sessions_into_the_next_indian_day():
    d, u, _, fr = planted(60)
    hol = d[30]
    fr["nifty50"] = fr["nifty50"].drop(hol.date())
    ar = wm.aligned_returns(fr, KINDS, ["nifty50", "spx"])
    assert hol.date() not in ar.index
    # India d31's window now holds the US sessions of d29 and d30
    assert ar.loc[d[31].date(), "spx"] == pytest.approx((1 + u[29]) * (1 + u[30]) - 1, rel=1e-6)


def test_asia_closes_inside_the_same_indian_day():
    d = days(80)
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.01, 80)
    fr = {
        "nifty50": frame("nifty50", d, walk(rng.normal(0, 0.01, 80))),
        "n225": frame("n225", d, walk(a)),
    }
    ar = wm.aligned_returns(fr, KINDS, ["n225"])
    assert ar.loc[d[20].date(), "n225"] == pytest.approx(
        a[20], rel=1e-6
    )  # Tokyo's 15:30 JST close is 12:00 IST: before India's close


def test_yield_changes_are_in_points_and_sum():
    d = days(40)
    y = 4.0 + np.cumsum(np.full(40, 0.02))
    fr = {"nifty50": frame("nifty50", d, walk(np.zeros(40))), "us10y": frame("us10y", d, y)}
    ar = wm.aligned_returns(fr, KINDS, ["us10y"])
    assert ar["us10y"].dropna().iloc[3] == pytest.approx(0.02)


# ----------------------------------------------------------------------------- correlations
def test_correlation_on_planted_series_plus_minus_one():
    d = days(300)
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.01, 300)
    fr = {
        "nifty50": frame("nifty50", d, walk(r)),
        "niftybank": frame("niftybank", d, walk(r)),
        "nifty": None,
    }
    fr["usdinr"] = frame("usdinr", d, walk(-r))
    del fr["nifty"]
    m = wm.correlation_matrix(fr, KINDS, ["nifty50", "niftybank"], "3Y", "daily")
    assert m["same"][0][1] == pytest.approx(1.0) and m["aligned"][0][1] == pytest.approx(1.0)
    # an Indian index against USD/INR moving the opposite way, same instants of the day only differ by clock: same dates give -1
    m2 = wm.correlation_matrix(fr, KINDS, ["nifty50", "usdinr"], "3Y", "daily")
    assert m2["same"][0][1] == pytest.approx(-1.0)
    wk = wm.correlation_matrix(fr, KINDS, ["nifty50", "niftybank"], "3Y", "weekly")
    assert wk["aligned"][0][1] == pytest.approx(1.0) and wk["same"][0][1] == pytest.approx(1.0)
    mo = wm.correlation_matrix(fr, KINDS, ["nifty50", "niftybank"], "3Y", "monthly")
    assert mo["same"][0][1] == pytest.approx(1.0)


def test_too_few_observations_gives_no_number():
    d = days(20)
    r = np.random.default_rng(2).normal(0, 0.01, 20)
    fr = {"nifty50": frame("nifty50", d, walk(r)), "niftybank": frame("niftybank", d, walk(r))}
    m = wm.correlation_matrix(fr, KINDS, ["nifty50", "niftybank"], "3M", "daily")
    assert m["same"][0][1] is None and m["aligned"][0][1] is None


def test_rolling_correlation_and_regime_shading():
    n = 500
    d = days(n)
    rng = np.random.default_rng(9)
    u = rng.normal(0, 0.01, n)
    r_in = np.zeros(n)
    r_in[1:] = u[:-1]  # exactly the previous US session
    vix = np.where(np.arange(n) >= 400, 35.0, 15.0)
    spx = walk(u) * np.where(
        np.arange(n) >= 300, 0.8, 1.0
    )  # a 20% drop from day 300 on: a drawdown above 10%
    fr = {
        "nifty50": frame("nifty50", d, walk(r_in)),
        "spx": frame("spx", d, spx),
        "vix": frame("vix", d, vix),
    }
    out = wm.rolling_correlation(fr, KINDS, "nifty50", "spx", 60, 40, "10Y", "aligned")
    assert out["latest"]["corr"] > 0.98 and len(out["dates"]) == len(out["corr"])
    assert (
        out["shade"]["vix"] and out["shade"]["vix"][-1][1] == out["dates"][-1]
    )  # the top third of the VIX is the last stretch
    assert out["shade"]["drawdown"]  # the S&P is more than 10% under its high
    same = wm.rolling_correlation(fr, KINDS, "nifty50", "spx", 60, 40, "10Y", "same")
    assert abs(same["latest"]["corr"]) < 0.4


# ----------------------------------------------------------------------------- chart views
def chart_frames():
    d = days(300)
    nifty = np.linspace(100, 200, 300)
    spx = np.linspace(50, 75, 300)
    fx = np.linspace(80, 88, 300)
    fr = {"nifty50": frame("nifty50", d, nifty), "spx": frame("spx", d, spx), "usdinr": frame("usdinr", d, fx),
          "us10y": frame("us10y", d, np.linspace(4, 5, 300))}  # fmt: skip
    return d, fr


def test_rebased_starts_at_100_and_holidays_stay_gaps():
    d, fr = chart_frames()
    fr["spx"] = fr["spx"].drop(d[250].date())  # US holiday
    c = wm.chart(fr, KINDS, ["nifty50", "spx"], "1Y", "rebased")
    nifty, spx = c["series"]
    assert nifty["values"][0] == pytest.approx(100.0) and spx["values"][0] == pytest.approx(100.0)
    i = c["dates"].index(str(d[250].date()))
    assert (
        spx["values"][i] is None and nifty["values"][i] is not None
    )  # a gap, not a zero or a carried-forward value
    assert spx["chg"][i] is None and spx["chg"][i + 1] == pytest.approx(
        spx["raw"][i + 1] / spx["raw"][i - 1] - 1
    )  # the next change spans the holiday
    assert nifty["chg"][i] is not None and nifty["raw"][i] == pytest.approx(
        frame_close(fr, "nifty50", d[250])
    )


def frame_close(fr, k, d):
    return float(fr[k].loc[d.date(), "close"])


def test_pct_view_and_yield_in_points():
    _, fr = chart_frames()
    c = wm.chart(fr, KINDS, ["nifty50", "us10y"], "1Y", "pct")
    nifty, y = c["series"]
    assert nifty["values"][0] == pytest.approx(0.0)
    assert nifty["values"][-1] == pytest.approx((200 / nifty["raw"][0] - 1) * 100)
    assert y["unit"] == "pp" and y["values"][-1] == pytest.approx(
        5.0 - y["raw"][0]
    )  # a yield moves in percentage points
    assert (
        wm.chart(fr, KINDS, ["nifty50"], "1Y", "pct", log=True)["log"] is False
    )  # a log scale needs positive values
    assert wm.chart(fr, KINDS, ["nifty50"], "1Y", "rebased", log=True)["log"] is True


def test_ratio_and_nifty_in_dollars():
    d, fr = chart_frames()
    fr["usdinr"] = fr["usdinr"].drop(d[100].date())
    c = wm.chart(fr, KINDS, [], "1Y", "ratio", num="nifty50", den="usdinr")
    s = c["series"][0]
    i = c["dates"].index(str(d[200].date()))
    assert s["values"][i] == pytest.approx(
        frame_close(fr, "nifty50", d[200]) / frame_close(fr, "usdinr", d[200])
    )  # NIFTY in USD
    j = c["dates"].index(str(d[100].date()))
    assert s["values"][j] is None  # no USD/INR reading that day: no ratio, not a stale one
    assert [t["name"] for t in s["tip"]] == ["NIFTY 50", "USD/INR"]
    rb = wm.chart(fr, KINDS, [], "1Y", "ratio", num="nifty50", den="spx", ratio_rebase=True)[
        "series"
    ][0]["values"]
    assert next(v for v in rb if v is not None) == pytest.approx(100.0)


def test_ranges_cut_the_window():
    d, fr = chart_frames()
    c1 = wm.chart(fr, KINDS, ["nifty50"], "1M", "rebased")
    assert len(c1["dates"]) < 25 and c1["end"] == str(d[-1].date())
    c3 = wm.chart(fr, KINDS, ["nifty50"], "3M", "rebased")
    assert len(c3["dates"]) > len(c1["dates"])


# ----------------------------------------------------------------------------- decoupling
def test_decoupling_finds_opposite_months_and_reads_flows():
    d = pd.bdate_range("2024-01-01", "2024-06-28")
    n = len(d)
    nifty = np.ones(n)
    spx = np.ones(n)
    # a monthly pattern: Jan both up, Feb India up / US down, Mar both down, Apr India down / US up (steps on the first day of the month)
    steps = {
        1: (1.02, 1.02),
        2: (1.03, 0.97),
        3: (0.97, 0.97),
        4: (0.96, 1.04),
        5: (1.0, 1.0),
        6: (1.0, 1.0),
    }
    for i, x in enumerate(d):
        if i == 0 or d[i - 1].month != x.month:
            nifty[i], spx[i] = steps[x.month]
    fr = {
        "nifty50": frame("nifty50", list(d), 100 * np.cumprod(nifty)),
        "spx": frame("spx", list(d), 100 * np.cumprod(spx)),
    }
    flows = pd.DataFrame(
        {"FII": -100.0, "DII": 50.0}, index=[x.date() for x in d if x.month in (2, 3)]
    )  # stored only for Feb and Mar
    out = wm.decoupling(fr, KINDS, flows, months=(1,), min_move=0.01, min_coverage=0.8)["windows"][
        "1M"
    ]
    got = {w["end"][:7]: w for w in out["rows"]}
    assert set(got) == {
        "2024-02",
        "2024-04",
    }  # Jan and Mar moved together; May and Jun did not move enough
    assert got["2024-02"]["fii_net_cr"] < 0 and got["2024-02"]["flow_coverage"] > 0.9
    assert got["2024-04"]["fii_net_cr"] is None  # no stored flow in April: not zero
    assert out["fii_mean_opposite"] < 0 and out["flow_windows"] >= 2
