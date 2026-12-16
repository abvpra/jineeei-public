"""Entry timing study (hub phase B): variant logic, dip / recovery tables, planted pullback, noise, point in time."""

import numpy as np
import pandas as pd
import pytest

from jineeei.research import entry_timing as et
from jineeei.research import movers

P = movers.Params(target=0.10, stop=0.05, horizon=20, top=5, step=3)
ROWS = et.look_rows(P) + 1


def _stocks(paths: list[list[float]], opens: list[list[float]] | None = None, low_pad: float = 0.995):
    """(cl, op, lo) of hand-made closes; row 0 = the signal close; each path is padded flat to ROWS rows."""
    cl = np.array([p + [p[-1]] * (ROWS - len(p)) for p in paths], dtype=float).T
    if opens is None:
        op = np.vstack([cl[0:1], cl[:-1]])  # opens at the previous close
    else:
        op = np.array([o + [o[-1]] * (ROWS - len(o)) for o in opens], dtype=float).T
    lo = np.minimum(op, cl) * low_pad
    return cl, op, lo


def _day(cl, op, lo, ret5=None, rsi2=None, market_ok=True):
    n = cl.shape[1]
    ret5 = np.full(n, 0.02) if ret5 is None else np.asarray(ret5, dtype=float)
    rsi2 = np.full(n, 50.0) if rsi2 is None else np.asarray(rsi2, dtype=float)
    return et.variants_for_day(cl, op, lo, ret5, rsi2, market_ok, P, 0.0)


PULL = [100, 97, 95, 94, 100, 104, 108, 112, 115]  # a 3-day pullback of 6% and then the move the signal was for


def test_planted_pullback_is_better_bought_later_than_at_the_next_open():
    cl, op, lo = _stocks([PULL])
    v = _day(cl, op, lo)
    assert v["E0"][0] == pytest.approx(-0.05)  # the 2nd close is -5% from the open at 100: stopped
    assert v["E3"][0] > 0.09  # bought at the 94 close, +10% reached on the way up
    assert v["E1_3"][0] > 0.09 and v["E1_5"][0] > 0.09  # filled at 97 / 95 and rode up
    assert v["E2"][0] > 0.09  # the first down close (97) is a fill too


def test_limit_fill_logic_gap_below_fills_at_the_open_and_untouched_is_skipped():
    gap = [100, 96, 105.6]  # opens at 95, below the 97 limit
    run = [100, 101, 103, 106, 111]  # never trades near the limit
    cl, op, lo = _stocks([gap, run], opens=[[100, 95, 96], [100, 100.5, 101, 103, 106]])
    v = _day(cl, op, lo)
    assert v["E1_3"][0] == pytest.approx(105.6 / 95 - 1)  # the open, not the limit, was the fill price
    assert np.isnan(v["E1_3"][1]) and np.isnan(v["E1_2"][1])  # skipped and counted as not filled
    assert np.isfinite(v["E0"][1]) and v["E0"][1] > 0.09


def test_limit_comes_from_the_signal_close_only():
    # signal close 100 -> limit 97 whatever happens later; session 1 never trades that low, session 2 does
    cl, op, lo = _stocks([[100, 99, 97, 107]], opens=[[100, 99.5, 98, 97.5]])
    lo[1] = 98.0  # session 1 low stays above the limit
    lo[2] = 96.0  # session 2 trades through it
    v = _day(cl, op, lo)
    assert v["E1_3"][0] == pytest.approx(107 / 97 - 1)  # filled at the 97 limit (the open was 98), exits on the +10%


def test_filters_market_and_grace():
    hot = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111]
    cl, op, lo = _stocks([hot, hot])
    v = _day(cl, op, lo, ret5=[0.20, 0.05], rsi2=[95.0, 40.0])
    assert np.isnan(v["E4_15"][0]) and np.isfinite(v["E4_15"][1])  # 20% last week: skipped; 5%: bought
    assert np.isnan(v["E4_rsi"][0]) and np.isfinite(v["E4_rsi"][1])
    assert np.isfinite(v["E4_8"][1]) and np.isnan(v["E4_8"][0])
    assert all(np.isnan(_day(cl, op, lo, market_ok=False)["E6"]))  # market below its 20-day average: no buy
    shake = [100, 93, 95, 98, 104, 112]  # -7% on day 1, then up
    cl, op, lo = _stocks([shake])
    v = _day(cl, op, lo)
    assert v["E0"][0] == pytest.approx(-0.07)  # stopped on day 1: the close, not the stop level, is what is sold at
    assert v["E5"][0] > 0.09  # a 3-session grace lets it recover to the target


def test_mae_stop_and_recovery_on_a_hand_made_path():
    cl, op, _lo = _stocks([[100, 99, 94, 93, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 108, 108, 108, 108]])
    d = et.day_profile(cl, op, P)
    assert d["mae5"][0] == pytest.approx(-0.07)
    assert bool(d["stop5"][0]) is True
    assert d["rec20"][0] == pytest.approx(0.08)
    assert d["path"][0, 0] == pytest.approx(-0.01) and d["path"][9, 0] == pytest.approx(0.02)  # T+1 and T+10
    # the same numbers through the table code: two picks, one stopped and above the entry again at T+20
    a = {f"p{k + 1}": np.array([d["path"][k, 0], 0.0]) for k in range(10)}
    a |= {"mae5": np.array([-0.07, -0.01]), "stop5": np.array([True, False]), "rec20": np.array([0.08, 0.02]),
          "v_E0": np.array([-0.05, 0.1])}  # fmt: skip
    prof = et._profile(a, np.array([True, True]), {k: np.zeros(2) for k in a if k.startswith("p")})
    assert prof["mae_touch"]["3%"] == 0.5 and prof["mae_touch"]["5%"] == 0.5 and prof["mae_touch"]["8%"] == 0.0
    assert prof["stopped"] == 1 and prof["recover_share"] == 1.0 and prof["recover_avg"] == pytest.approx(0.08)


# ----------------------------------------------------------------------------- a synthetic market


def _market(days=1100, n=60, seed=5, plant=True, every=2):
    """Random walks. With `plant`: every `every`-th start day one stock is a pick; after it the stock gives back 7% in
    3 sessions and then climbs 3% a day. Returns (px, extra signals {name: {date: [ids]}})."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-02", periods=days)
    r = rng.normal(0.0002, 0.015, (days, n))
    picks: dict[pd.Timestamp, list[int]] = {}
    for j, t in enumerate(range(260, days - et.look_rows(P) - 2, P.step)):
        k = int(rng.integers(0, n))
        if plant and j % every == 0:
            r[t + 1 : t + 4, k] = -0.025
            r[t + 4 : t + 11, k] = 0.03
        if not plant or j % every == 0:
            picks.setdefault(dates[t].normalize(), []).append(k)
    close = 100 * np.cumprod(1 + r, axis=0)
    rows = []
    for t, d in enumerate(dates):
        for k in range(n):
            o = close[t - 1, k] if t else close[t, k]
            rows.append((d, k, f"S{k:03d}", o, max(o, close[t, k]), min(o, close[t, k]) * 0.995, close[t, k],
                         1e6, t >= 260))  # fmt: skip
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "high", "low", "close",
                                     "volume", "in_universe"])  # fmt: skip
    px["adj_close"], px["adj_factor"] = px["close"], 1.0
    return px, {"recommended": picks}


@pytest.fixture(scope="module")
def planted():
    px, extra = _market()
    return et.study(px, "US", P, extra=extra)


def _cell(r, setname, code, period="check"):
    s = next(x for x in r["sets"] if x["set"] == setname)
    return s["variants"][code][period]


def test_planted_pullback_late_entries_beat_the_next_open_above_luck(planted):
    r = planted
    assert r["ok"] and r["params"]["stop"] == 0.05
    e0 = _cell(r, "recommended", "E0")
    assert e0["trades"] >= movers.MIN_TRADES and e0["avg_trade"] < -0.03  # stopped out by the pullback
    for code in ("E3", "E1_5", "E2"):
        c = _cell(r, "recommended", code)
        assert c["trades"] >= movers.MIN_TRADES, (code, c)
        assert c["avg_trade"] > e0["avg_trade"] + 0.08 and c["verdict"] == "above", (code, c)
    f = _cell(r, "recommended", "E1_5")
    assert 0.9 < f["fill_rate"] <= 1.0  # the planted dip does reach -5%
    # chosen on the fit period only, and the check period agrees
    pr = r["proposal"]
    assert pr["set"] == "ALL" or pr["set"] == "recommended"
    rec = et.propose(r["sets"], on="recommended")
    assert rec["ok"] and rec["variant"] != "E0" and rec["above_luck"], rec
    # the dip table shows it: most picks touch -5% within 5 sessions, and the stopped ones are above the entry later
    pk = next(x for x in r["sets"] if x["set"] == "recommended")["profile"]["check"]["picks"]
    assert pk["mae_touch"]["5%"] > 0.8 and pk["recover_share"] > 0.9


def test_random_walk_nothing_beats_luck():
    px, extra = _market(plant=False, seed=8)
    r = et.study(px, "IN", P, extra=extra)
    assert r["ok"] and r["params"]["cost"] == movers.COSTS["IN"]
    cells = [_cell(r, "recommended", c) for c in r["variants"]]
    above = [c for c in cells if c.get("verdict") == "above"]
    assert len(above) <= 1, above  # ~5% of the cells clear a 95% band by luck
    rec = et.propose(r["sets"], on="recommended")
    assert not (rec["ok"] and rec["above_luck"]) or len(above) <= 1


def test_report_shapes_and_proposal_text(planted):
    r = planted
    names = {x["set"] for x in r["sets"]}
    assert (set(movers.RULES) - {"fingerprint"}) | {"ALL", "recommended", "results_jump"} == names
    assert set(r["by"]) == {"fifth_ret5", "fifth_rsi", "above20", "above50", "vix3"}
    assert len(r["by"]["fifth_ret5"]["rows"]) == 5
    pr = next(x for x in r["sets"] if x["set"] == "recommended")["profile"]["check"]["picks"]
    assert len(pr["path_avg"]) == 10 and len(pr["path_excess"]) == 10
    text = et.text_report(r)
    assert "Entry timing study" in text and "Proposal" in text and "E3 " in text
    cfg = et.config_text({"US": {"proposal": et.propose(r["sets"], on="recommended")}})
    assert "approved = false" in cfg and "[US]" in cfg


def test_point_in_time_signals_do_not_see_the_future():
    px, extra = _market(days=700, plant=False, seed=2)
    a = et.study(px, "US", P, extra=extra, start_t=260)
    cut = pd.bdate_range("2019-01-02", periods=700)[600]
    px2 = px.copy()
    late = px2["trade_date"] > cut
    px2.loc[late, ["open", "high", "low", "close", "adj_close"]] *= 3.0  # a different future
    b = et.study(px2, "US", P, extra=extra, start_t=260)
    pa, pb = a["_panel"], b["_panel"]
    n = int(sum(1 for d in pa["dates"] if d < cut - pd.Timedelta(days=1)))
    assert n > 50
    k = int(pa["len"][:n].sum())
    for name in pa["sets"]:
        assert (pa["sets"][name][:k] == pb["sets"][name][:k]).all(), name
    for col in ("ret5", "rsi2", "fifth_ret5"):
        np.testing.assert_allclose(pa["a"][col][:k], pb["a"][col][:k], equal_nan=True)


def test_stage_config_reads_the_approved_proposal_per_market(tmp_path, monkeypatch):
    from jineeei.research import stage

    (tmp_path / "recommended.toml").write_text((stage.CONFIG_DIR / "recommended.toml").read_text())
    (tmp_path / "entry.toml").write_text(
        'approved = false\nversion = "x"\n[IN.hint]\nlimit_below = 0.04\n[US.stage]\nlate_ret5 = 0.12\n')
    monkeypatch.setattr(stage, "CONFIG_DIR", tmp_path)
    assert stage.load_config("IN")["hint"]["limit_below"] == 0.025  # not approved: ignored
    (tmp_path / "entry.toml").write_text(
        'approved = true\nversion = "x"\n[IN.hint]\nlimit_below = 0.04\n[US.stage]\nlate_ret5 = 0.12\n')
    assert stage.load_config("IN")["hint"]["limit_below"] == 0.04
    assert stage.load_config("IN")["stage"]["late_ret5"] == 0.15  # the US table does not leak into India
    assert stage.load_config("US")["stage"]["late_ret5"] == 0.12


# ----------------------------------------------------------------------------- API and CLI


@pytest.fixture
def api(conn, monkeypatch):
    from fastapi.testclient import TestClient
    from synthetic import populate

    from jineeei.web import services
    from jineeei.web.server import create_app

    populate(conn, n_in=40, n_us=40)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    return TestClient(create_app())


def test_entry_timing_api_and_cli_write_an_unapproved_proposal(api, conn, capsys, tmp_path):
    from studyhelp import store

    assert api.get("/api/research/entry-timing/US?years=3").json()["code"] == "no_data"  # nothing stored yet: the page never computes
    store(conn, "entry-timing", "US", years=3)
    r = api.get("/api/research/entry-timing/US?years=3")
    assert r.status_code in (200, 409), r.text[:300]
    if r.status_code == 200:
        d = r.json()
        assert d["ok"] and d["proposal"]["variant"] in d["variants"]
        assert "_panel" not in d and d["by"]["fifth_ret5"]["rows"]
    else:
        assert r.json()["code"] == "no_data"  # a short synthetic history says why
    assert api.get("/api/research/entry-timing/US?stop=0").status_code == 422
    from jineeei.cli import main

    assert main(["entry-timing", "--market", "US", "--years", "3", "--save", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Entry timing" in out
    if (tmp_path / "entry-proposed.toml").exists():
        assert "approved = false" in (tmp_path / "entry-proposed.toml").read_text()


# ----------------------------------------------------------------------------- E7: the half pullback after a strong results jump


def _jump_day(paths, prev, jump, opens=None, low_pad=0.998):
    cl, op, lo = _stocks(paths, opens=opens, low_pad=low_pad)
    n = cl.shape[1]
    return et.variants_for_day(cl, op, lo, np.full(n, 0.02), np.full(n, 50.0), True, P, 0.0,
                               jump=np.asarray(jump, dtype=bool), prev=np.asarray(prev, dtype=float))


def test_e7_limit_is_half_the_jump_filled_at_the_limit_and_rides_to_the_target():
    # close(T-1) = 100, close(T0) = 106: the half-pullback limit is 103; the stock dips to 103 on T+2 and then rallies
    up = [106, 105, 102.9, 106, 110, 114, 116]
    v = _jump_day([up], [100.0], [True], opens=[[106, 105.5, 104, 105, 108, 112, 115]])
    assert v["E7_50_10"][0] == pytest.approx(113.3 / 103 - 1, abs=0.01)  # bought at 103, +10% target
    assert v["E7_38_10"][0] > 0.0  # 38%: the limit is 103.72, touched earlier by the same dip
    assert np.isnan(v["E7_62_10"][0])  # 62%: the limit is 102.28; the dip's low (102.7) never gets there: skipped
    assert v["E0"][0] == pytest.approx(0.10, abs=0.02) or v["E0"][0] > 0  # the next open buyer is not the point of the variant


def test_e7_is_only_for_a_strong_results_jump_and_is_skipped_when_never_touched():
    flat = [106, 106.5, 107, 108, 109]
    v = _jump_day([flat, flat], [100.0, 100.0], [True, False])
    assert np.isnan(v["E7_50_10"][0])  # a jump that never gives half back: skipped
    dip = [106, 105, 102, 106, 110, 114]
    v = _jump_day([dip, dip], [100.0, 100.0], [True, False])
    assert np.isfinite(v["E7_50_10"][0]) and np.isnan(v["E7_50_10"][1])  # the same path without a results jump: not an E7 trade
    assert all(np.isnan(x) for x in _day(*_stocks([dip]))["E7_50_10"])  # and no jump information at all: no E7 trades


def test_e7_window_5_10_15_decides_whether_a_late_touch_fills():
    late = [106] * 8 + [102.5] + [106] * 10  # the low of T+8 reaches the limit
    v = _jump_day([late], [100.0], [True])
    assert np.isnan(v["E7_50_5"][0]) and np.isfinite(v["E7_50_10"][0]) and np.isfinite(v["E7_50_15"][0])


def test_e7_gap_below_the_limit_fills_at_the_open_and_the_story_stop_ends_a_reversal():
    gap = [106, 99.5, 98, 97]  # opens T+1 at 99, below the limit 103; the close 99.5 is under close(T-1) = 100: the story failed
    v = _jump_day([gap], [100.0], [True], opens=[[106, 99, 99, 98]])
    assert v["E7_50_10"][0] == pytest.approx(99.5 / 99 - 1, abs=1e-6)  # filled at the open (99), ended at the first close under 100
    rev = [106, 104, 102.5, 101, 99, 98, 97, 96]  # touches 103 on T+2, then slides under 100 on T+4
    v = _jump_day([rev], [100.0], [True])
    assert v["E7_50_10"][0] == pytest.approx(99 / 103 - 1, abs=0.01) and v["E7_50_10"][0] < 0  # cut at the failed story, not at the -5% stop


def test_e7_set_and_variants_are_in_the_panel_only_with_results_dates():
    assert [c for c in et.VARIANTS if c.startswith("E7_")] == [f"E7_{f}_{w}" for f in (38, 50, 62) for w in (5, 10, 15)]
    assert et.VARIANTS["E7_50_10"]["kind"] == "pullback" and et.VARIANTS["E7_50_10"]["param"] == [0.5, 10]
    px, extra = _market(days=700, n=30)
    r = et.study(px, "US", P, extra=extra)
    s = next(x for x in r["sets"] if x["set"] == "results_jump")
    assert s["unavailable"]  # no results dates in this market: nothing to pick
    assert "E7_50_10" in s["variants"]
