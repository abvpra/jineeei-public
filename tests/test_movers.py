"""Movers study: trade arithmetic, a planted edge that must be found, and no edge in noise."""

import numpy as np
import pandas as pd
import pytest

from jineeei.research import movers


def test_trade_outcome_take_profit_stop_and_timeout():
    # columns: hits +10% on day 3; hits -5% on day 2; never hits, ends +4%; gaps through stop
    paths = np.array([
        [0.02, -0.01, 0.01, -0.02],
        [0.05, -0.06, 0.02, -0.12],
        [0.11, -0.02, 0.03, -0.20],
        [0.20, 0.30, 0.04, 0.00],
    ])  # fmt: skip
    ret, held = movers.trade_outcome(paths, 0.10, 0.05)
    np.testing.assert_allclose(ret, [0.11, -0.06, 0.04, -0.12])
    assert list(held) == [3, 2, 4, 2]
    ret, held = movers.trade_outcome(paths, 0.10, 0.0)  # no stop
    np.testing.assert_allclose(ret, [0.11, 0.30, 0.04, 0.00])


def test_trade_paths_carry_last_close_after_delisting():
    close = np.array([[100.0], [105.0], [np.nan], [np.nan]])
    p = movers.trade_paths(close, 0, 3)
    np.testing.assert_allclose(p[:, 0], [0.05, 0.05, 0.05])


def _market(n=80, days=760, seed=3, planted=True):
    """Random walks; with `planted`, some stocks now and then spike on 4x volume and then
    drift up ~1.5%/day for 10 sessions: an edge that "early move on volume" can catch."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days)
    rows = []
    for k in range(n):
        r = rng.normal(0.0003, 0.018, days)
        vol = rng.uniform(0.8, 1.2, days) * 1e6
        if planted:
            for s in rng.choice(np.arange(270, days - 30), size=10, replace=False):
                r[s] = 0.045
                vol[s] *= 4
                r[s + 1 : s + 11] = rng.normal(0.015, 0.004, 10)
        close = 100 * np.cumprod(1 + r)
        for t, d in enumerate(dates):
            rows.append((d, k, f"S{k:03d}", close[t] / (1 + r[t] / 2), close[t], vol[t], t >= 260))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "close",
                                     "volume", "in_universe"])  # fmt: skip
    px["adj_close"] = px["close"]
    px["adj_factor"] = 1.0
    return px


@pytest.fixture(scope="module")
def planted():
    return movers.study(_market(), "US")


def test_planted_edge_is_found_out_of_sample(planted):
    r = planted
    assert r["ok"]
    rule = next(x for x in r["rules"] if x["rule"] == "early_move")
    chk = rule["check"]
    assert chk["trades"] >= movers.MIN_TRADES
    assert chk["verdict"] == "above", chk
    assert chk["hit_up"] > r["base_check"]["hit_up"] + 0.2
    # the honest pick (best on the fit half) is the planted rule or one that rides it
    best = next(x for x in r["rules"] if x["rule"] == r["best"])
    assert best["rule"] in {"early_move", "breakout_volume", "fingerprint"}
    assert best["check"]["avg_trade"] > best["check"]["band"]["avg_trade"][2]
    # the fingerprint sees last week's volume as a separator, in both halves
    for half in ("fit", "check"):
        fp = {x["feature"]: x for x in r["fingerprint"][half]}
        assert fp["vol_ratio5"]["top"]["hit_up"] > fp["vol_ratio5"]["bot"]["hit_up"] + 0.1


def test_report_shapes(planted):
    r = planted
    assert r["base"]["per_start"] and 0 < r["base"]["hit_up"] < 1
    assert len(r["curves"]["dates"]) == len(r["curves"]["universe"]) == len(r["curves"]["best"])
    assert r["movers"]["rows"] and "features" in r["movers"]["rows"][0]
    assert set(r["latest"]["picks"]) == set(movers.RULES)
    unavailable = {x["rule"] for x in r["rules"] if x.get("unavailable")}
    assert {"pre_event", "post_event", "sector_wave"} <= unavailable  # no events or sectors given
    text = movers.text_report(r)
    assert "Honest number" in text and "Early move on volume" in text


def test_no_edge_in_noise():
    r = movers.study(_market(planted=False, n=60, days=700, seed=9), "IN")
    above = [x["rule"] for x in r["rules"] if x["check"].get("verdict") == "above"]
    assert len(above) <= 1, above  # ~5% of rules may clear a 95% band by luck
    assert r["params"]["cost"] == movers.COSTS["IN"]


def test_events_and_sectors_feed_their_rules():
    px = _market(n=60, days=700, seed=5, planted=False)
    dates = px["trade_date"].drop_duplicates().sort_values().to_numpy()
    syms = sorted(px["symbol"].unique())
    ev = pd.DataFrame([(s, pd.Timestamp(dates[d]), "results", "test")
                       for s in syms for d in range(280, 700, 60)],
                      columns=["symbol", "event_date", "kind", "source"])  # fmt: skip
    sectors = {s: ["A", "B", "C"][i % 3] for i, s in enumerate(syms)}
    r = movers.study(px, "IN", events=ev, sectors=sectors)
    avail = {x["rule"] for x in r["rules"] if not x.get("unavailable")}
    assert {"pre_event", "sector_wave"} <= avail
    assert {"event_soon", "event_recent", "sector5"} <= set(r["features"])


def test_upcoming_events_count_on_the_latest_day():
    """An announced results date after the last stored session must make 'event soon' true
    on the last day, so today's 'before results' picks can see it."""
    px = _market(n=40, days=600, seed=8, planted=False)
    last = px["trade_date"].max()
    ev = pd.DataFrame([("S003", last + pd.offsets.BDay(2), "results", "notice"),
                       ("S007", last + pd.offsets.BDay(9), "results", "notice")],
                      columns=["symbol", "event_date", "kind", "source"])  # fmt: skip
    w = movers.wide_frames(px)
    sym = px.drop_duplicates("instrument_id").set_index("instrument_id")["symbol"]
    f = movers.features(w, ev, sym)
    assert f["event_soon"].iloc[-1][3] == 1  # in 2 sessions: within the next 5
    assert f["event_soon"].iloc[-1][7] == 0  # in 9 sessions: not yet
    assert f["event_soon"].iloc[-1].sum() == 1


# ----------------------------------------------------------------------------- API and CLI


@pytest.fixture
def api(conn, monkeypatch):
    from fastapi.testclient import TestClient
    from synthetic import populate, populate_fundamentals

    from jineeei.web import services
    from jineeei.web.server import create_app

    populate(conn, n_in=40, n_us=40)
    populate_fundamentals(conn)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    return TestClient(create_app())


def test_movers_api_and_cli(api, conn, capsys):
    from studyhelp import store

    for m in ("IN", "US"):
        store(conn, "movers", m, years=3, target=0.08, stop=0.04, top=3)
        r = api.get(f"/api/research/movers/{m}?years=3&target=0.08&stop=0.04&top=3")
        assert r.status_code == 200, r.text[:300]
        d = r.json()
        assert d["ok"] and d["market"] == m and d["params"]["top"] == 3
        assert d["needed"]["monthly"][0] == pytest.approx(movers.needed_per_month(1.4))
        assert {x["rule"] for x in d["rules"]} == set(movers.RULES)
        assert "sector5" in d["features"]  # sectors from the fundamentals table
    assert api.get("/api/research/movers/IN?target=5").status_code == 422
    from jineeei.cli import main

    assert main(["movers", "--market", "US", "--years", "3"]) == 0
    assert "Honest number" in capsys.readouterr().out


def test_movers_api_small_universe_says_why(conn, monkeypatch):
    from fastapi.testclient import TestClient
    from synthetic import populate

    from jineeei.web import services
    from jineeei.web.server import create_app

    populate(conn, n_in=12, n_us=12)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    from studyhelp import store

    store(conn, "movers", "US", years=3)
    r = TestClient(create_app()).get("/api/research/movers/US?years=3")
    assert r.status_code == 409 and r.json()["code"] == "no_data"
    assert "start days" in r.json()["error"]


def test_breakout_results_rule_picks_only_the_tested_setup():
    """Breakout on >= 2x volume within 10 sessions of a results reaction >= +3% on >= 1.5x volume."""
    names = ["good", "same_day", "neg_react", "no_breakout", "thin_vol", "stale", "weak_react"]
    data = {
        "breakout": [1, 1, 1, 0, 1, 1, 1],
        "vol_ratio": [3.0, 2.5, 3.0, 3.0, 1.2, 3.0, 3.0],
        "results_react": [0.06, 0.05, -0.04, 0.06, 0.06, 0.06, 0.01],
        "results_react_vol": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        "results_since": [4, 0, 4, 4, 4, 15, 4],
    }
    f = {k: pd.DataFrame([v]) for k, v in data.items()}
    ids = np.arange(len(names))
    s = movers.rule_scores("breakout_results", f, 0, ids)
    picked = {names[i] for i in ids if np.isfinite(s[i])}
    assert picked == {"good", "same_day"}  # the reaction day itself (since == 0) counts
    assert s[0] > 0 and s[1] > 0
    # without results data the rule is simply unavailable, never an error
    f2 = {k: v for k, v in f.items() if not k.startswith("results")}
    assert np.isnan(movers.rule_scores("breakout_results", f2, 0, ids)).all()


def test_breakout_results_is_a_registered_rule_with_feature_column():
    assert "breakout_results" in movers.RULES
    from jineeei.research import features

    assert "rule_breakout_results" in features.RULE_COLS or any(
        "breakout_results" in c for c in features.RULE_COLS
    )


def _rev_frame(rows: dict) -> dict:
    return {k: pd.DataFrame([v]) for k, v in rows.items()}


def test_reversal_dip_needs_a_big_down_day_in_an_uptrend():
    names = ["good", "z_only", "no_dip", "downtrend", "small_dip", "no_history"]
    f = _rev_frame(
        {
            "ret1": [-0.07, -0.03, 0.01, -0.08, -0.02, -0.07],
            "ret_z": [-3.0, -2.5, 0.3, -3.5, -1.0, np.nan],
            "ma200_dist": [0.10, 0.05, 0.10, -0.20, 0.10, 0.10],
            "near_high": [0.95, 0.92, 0.95, 0.50, 0.95, 0.95],
            "mom12_1": [0.30, 0.20, 0.30, -0.40, 0.30, 0.30],
        }
    )
    ids = np.arange(len(names))
    s = movers.rule_scores("reversal_dip", f, 0, ids)
    assert {names[i] for i in ids if np.isfinite(s[i])} == {
        "good",
        "z_only",
    }  # -2.5σ counts even if only -3%
    assert s[0] > s[1]  # the deeper dip first
    assert np.isnan(
        movers.rule_scores("reversal_dip", {"ret1": f["ret1"]}, 0, ids)
    ).all()  # no inputs: unavailable


def test_oversold_uptrend_uses_rsi_or_distance_from_the_ten_day_average():
    names = ["rsi", "dev", "both", "neither", "downtrend"]
    f = _rev_frame(
        {
            "rsi2": [5.0, 40.0, 3.0, 50.0, 4.0],
            "dev10_z": [-1.0, -2.4, -2.2, 0.2, -2.5],
            "ma200_dist": [0.05, 0.05, 0.05, 0.05, -0.30],
            "near_high": [0.9, 0.9, 0.9, 0.9, 0.4],
            "mom12_1": [0.2, 0.2, 0.2, 0.2, -0.3],
            "ret_z": [-1.0] * 5,
        }
    )
    ids = np.arange(len(names))
    s = movers.rule_scores("oversold_uptrend", f, 0, ids)
    assert {names[i] for i in ids if np.isfinite(s[i])} == {"rsi", "dev", "both"}
    assert s[2] == max(s[:3])  # oversold on both measures ranks first


def test_reversal_features_are_point_in_time_and_the_rules_are_registered():
    w = movers.wide_frames(_market(n=40, days=400, seed=4, planted=False))
    f = movers.features(w)
    c = w["close"]
    # RSI(2) is 0 after two falling days and 100 after two rising ones; nothing looks ahead
    i = 300
    r1, r2 = c.iloc[i] / c.iloc[i - 1] - 1, c.iloc[i - 1] / c.iloc[i - 2] - 1
    both_down = (r1 < 0) & (r2 < 0)
    assert (f["rsi2"].iloc[i][both_down] < 50).all()
    cut = movers.features({k: v.iloc[: i + 1] for k, v in w.items()})
    for k in ("ret_z", "rsi2", "dev10_z", "ma200_dist"):
        np.testing.assert_allclose(
            cut[k].iloc[i].to_numpy(), f[k].iloc[i].to_numpy(), equal_nan=True
        )
    from jineeei.research import features as feat

    for r in movers.SHORT_RULES:
        assert r in movers.RULES and f"rule_{r}" in feat.RULE_COLS


def _reverting_market(n=70, days=760, seed=11, planted=True):
    """Uptrending stocks that now and then drop 7% in a day and bounce 5% over the next 3 sessions."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days)
    rows = []
    for k in range(n):
        r = rng.normal(0.0008, 0.010, days)
        if planted:
            for s in rng.choice(
                np.arange(272, days - 12, 15), size=8, replace=False
            ):  # on start days (260 + 3k)
                r[s] = -0.07
                r[s + 1 : s + 4] = 0.017
        close = 100 * np.cumprod(1 + r)
        for t, d in enumerate(dates):
            rows.append((d, k, f"S{k:03d}", close[t] / (1 + r[t] / 2), close[t], 1e6, t >= 260))
    px = pd.DataFrame(
        rows,
        columns=["trade_date", "instrument_id", "symbol", "open", "close", "volume", "in_universe"],
    )
    px["adj_close"] = px["close"]
    px["adj_factor"] = 1.0
    return px


def test_reversal_rules_beat_luck_on_planted_mean_reversion_and_not_on_a_random_walk():
    p = movers.Params(target=0.04, stop=0.04, horizon=3, top=5, step=3)
    planted = movers.study(_reverting_market(), "US", p)
    got = {x["rule"]: x for x in planted["rules"]}
    dip = got["reversal_dip"]["check"]
    assert dip["trades"] >= movers.MIN_TRADES and dip["verdict"] == "above", dip
    noise = movers.study(_reverting_market(planted=False, seed=12), "US", p)
    for x in noise["rules"]:
        if x["rule"] in movers.SHORT_RULES:
            assert x["check"].get("verdict") != "above", x["rule"]


def test_horizon_scan_runs_the_short_rules_at_each_holding_period(conn, monkeypatch):
    monkeypatch.setattr(
        movers,
        "run",
        lambda c, m, years=5, p=None: movers.study(_reverting_market(n=60, days=700), m, p),
    )
    r = movers.horizon_scan(conn, "US", (3, 5), p=movers.Params(target=0.04, stop=0.04, step=3))
    assert set(r["horizons"]) == {3, 5} and all(x["ok"] for x in r["horizons"].values())
    assert set(r["horizons"][3]["rules"]) == set(movers.SHORT_RULES)
    text = movers.horizon_text(r)
    assert "Big down day in an uptrend" in text and "Oversold in an uptrend" in text


def test_sectors_fall_back_to_the_instrument_industry_so_the_hottest_sector_rule_has_classes(conn):
    """Fundamentals covered under half the universe, so "Leader of the hottest sector" said "needs sectors"; the instrument's industry fills in."""
    from jineeei.research import movers

    for sym, industry in (("SA", "Auto Components"), ("SB", "Auto Components"), ("SC", "Auto Components"), ("SD", "Banks"), ("SE", None)):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type, industry) VALUES ('IN', %s, 'EQ', 'INR', 'Stock', %s)", (sym, industry))
    conn.execute("INSERT INTO fundamentals (market, symbol, as_of, sector, source) VALUES ('IN', 'SD', '2026-10-01', 'Financial Services', 't')")
    conn.execute("INSERT INTO fundamentals (market, symbol, as_of, sector, source) VALUES ('IN', 'SE', '2026-10-01', 'Oil Gas', 't')")
    conn.commit()
    m = movers.sectors_map(conn, "IN")
    assert m["SA"] == m["SB"] == m["SC"] == "Auto Components"  # no fundamentals row: the instrument's industry
    assert m["SD"] == "Financial Services" and m["SE"] == "Oil Gas"  # a stored sector wins over the index-list industry
