# ruff: noqa: F811, RUF059
"""52-week-low break: the event (first close below the prior 252-session low close, point in time, split-safe), depth in weekly moves,
size split, the outcomes (reclaim shares, sell / hold / buy back / add a third) on planted false and real breakdowns, the luck band,
fit / check, no verdict under 30 events, the plan proposal and its approval. Synthetic data."""

import numpy as np
import pandas as pd
import pytest

from jineeei.research import low_break as lb

CFG = lb.load_config()
DAYS = 700


def path(rng, T, depth, kind, vol=0.004):
    """A close path of DAYS sessions: a flat floor, a rise, a slow fall to just above the old low at T-1, a close `depth` below the
    old low at T, then either a reclaim (kind 'false': back above the old low at T+2, +8% by T+20) or a slide (kind 'real': -0.4%
    a day for 20 sessions, then flat)."""
    base = np.concatenate([np.full(T - 230, 120.0), np.linspace(120, 100.2, 30), np.full(40, 100.2), np.linspace(100.2, 135, 100),
                           np.linspace(135, 103.5, 60)])
    c = base * (1 + rng.normal(0, vol, len(base)))
    c[T - 200 : T - 160] = 100.2 * (1 + np.abs(rng.normal(0, 0.002, 40)) + 0.002)  # the floor: the lowest closes of the year
    low = c[T - 252 : T].min()
    c[T - 1] = low * 1.012
    out = np.empty(DAYS)
    out[:T] = c[:T]
    out[T] = low * (1 - depth)
    for j in range(1, DAYS - T):
        if kind == "false":
            out[T + j] = low * 1.02 * (1 + 0.08 * min(j - 2, 18) / 18) if j >= 2 else out[T] * (1 + 0.012 * j)
        else:
            out[T + j] = out[T] * (1 - 0.004 * j) if j <= 20 else out[T] * 0.92 * (1.002 + 0.0002 * (j - 20))  # then a slow rise, above the low
    return out, low


def build(n_false=60, n_real=60, depth_false=0.004, depth_real=0.08, seed=1, no_event=0, tv=None):
    """Prices of `n` stocks (liquid all the time): false breaks of `depth_false`, real breaks of `depth_real`."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=DAYS)
    rows, lows = [], {}
    specs = [("false", depth_false)] * n_false + [("real", depth_real)] * n_real
    for k, (kind, depth) in enumerate(specs):
        T = int(rng.integers(275, 330))
        c, low = path(rng, T, depth, kind)
        lows[k] = (T, low)
        vol = np.full(DAYS, (tv[k] if tv else 1e6))
        for i, d in enumerate(dates):
            rows.append((d, k, f"S{k:03d}", c[i], c[i], vol[i], True))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "close", "volume", "in_universe"])
    px["adj_close"], px["adj_factor"] = px["close"], 1.0
    return px, lows


def prep(cfg=CFG, **kw):
    px, lows = build(**kw)
    panel = lb.LowPanel(px, cfg)
    ev, counts = lb.events(panel, cfg)
    return px, lows, panel, ev, counts


def test_one_event_per_planted_break_at_the_right_session():
    px, lows, panel, ev, counts = prep(n_false=5, n_real=5)
    assert len(ev) == 10 and counts["dropped_by_cooldown"] >= 0
    for _, e in ev.iterrows():
        T, low = lows[e["k"]]
        assert e["t"] == T
        assert e["low"] == pytest.approx(low)
        assert e["gap"] == pytest.approx(e["low"] / e["close"])


def test_depth_is_in_weekly_moves_of_the_days_before():
    px, lows, panel, ev, _ = prep(n_false=3, n_real=3)
    C = panel.C
    for _, e in ev.iterrows():
        k, t = int(e["k"]), int(e["t"])
        r = pd.Series(C[:, k]).pct_change().iloc[t - 60 : t].std()  # the 60 sessions before the break day
        assert e["units"] == pytest.approx((e["low"] - e["close"]) / e["low"] / (r * np.sqrt(5)), rel=1e-6)
        assert e["depth"] == pytest.approx((e["low"] - e["close"]) / e["low"])


def test_point_in_time_future_prices_do_not_change_the_event():
    px, lows, panel, ev, _ = prep(n_false=4, n_real=4)
    px2 = px.copy()
    cut = px2["trade_date"] > px2["trade_date"].unique()[330]
    px2.loc[cut, ["close", "open", "adj_close"]] *= 0.3  # rewrite everything after the last break
    ev2, _ = lb.events(lb.LowPanel(px2, CFG), CFG)
    keep = ev["t"] <= 330
    a = ev[keep].reset_index(drop=True)
    b = ev2[ev2["t"] <= 330].reset_index(drop=True)
    assert list(a["t"]) == list(b["t"])
    assert np.allclose(a["low"], b["low"]) and np.allclose(a["units"], b["units"])


def test_the_old_low_is_the_252_session_window_before_the_day():
    """A close equal to the old low is not a break; a lower close is; a low older than 252 sessions no longer counts."""
    dates = pd.bdate_range("2022-01-03", periods=400)
    rng = np.random.default_rng(0)
    c = 100 + 0.002 * np.arange(400) + rng.uniform(0, 0.05, 400)  # drifts up with a little noise: no break of its own
    c[10] = 80.0  # an old low: it is out of the window by session 300 (the window then is sessions 48..299)
    c[300] = 90.0  # below every close in the window, though above the aged-out 80: a break
    c[320] = 91.0  # above the new low: not a break
    c[340] = 90.0  # equal to the window's lowest close: not a break
    c[360] = 89.0  # below it: a break
    px = pd.DataFrame({"trade_date": dates, "instrument_id": 1, "symbol": "X", "open": c, "close": c, "volume": 1e6, "in_universe": True, "adj_close": c, "adj_factor": 1.0})
    cfg = CFG | {"cooldown": 5}
    ev, _ = lb.events(lb.LowPanel(px, cfg), cfg)
    assert list(ev["t"]) == [300, 360]


def test_a_split_does_not_make_a_break():
    px, lows = build(n_false=0, n_real=1)
    px = px[px["instrument_id"] == 0].copy()
    d = px["trade_date"].unique()[380]
    after = px["trade_date"] >= d
    px.loc[after, "close"] = px.loc[after, "close"] / 2  # unadjusted close halves on a 2:1 split ...
    px["adj_factor"] = np.where(after, 1.0, 0.5)  # ... and the adjusted series (close x factor) stays continuous
    px["adj_close"] = px["close"] * px["adj_factor"]
    px.loc[after, "adj_close"] = px.loc[after, "close"] * 2 * 0.5
    ev, _ = lb.events(lb.LowPanel(px, CFG), CFG)
    assert not (ev["t"] > 380).any()


def test_cooldown_keeps_one_event_while_the_stock_keeps_making_lows():
    px, lows, panel, ev, counts = prep(n_false=0, n_real=6)
    assert ev.groupby("k").size().max() == 1
    assert counts["liquid_break_days"] >= counts["events"]


def test_size_split_is_by_traded_value_rank():
    tv = [1e9 if k < 3 else 1e5 for k in range(12)]
    cfg = CFG | {"top_n": 3}
    px, lows, panel, ev, _ = prep(cfg=cfg, n_false=6, n_real=6, tv=tv)
    assert set(ev.loc[ev["top"], "k"]) <= {0, 1, 2}
    assert ev["top"].sum() == 3


def test_planted_false_and_real_breaks_outcomes():
    px, lows, panel, ev, counts = prep(n_false=60, n_real=60)
    real = lb.real_outcomes(panel, ev, CFG, 0.0035)
    false_ev = (ev["k"] < 60).to_numpy()
    r5, r20 = real["reclaim5"], real["reclaim20"]
    assert np.nanmean(r5[false_ev]) == 1.0 and np.nanmean(r5[~false_ev]) == 0.0
    assert np.nanmean(r20[~false_ev]) == 0.0
    h20 = real["hold20"]
    assert np.nanmean(h20[false_ev]) > 0.08 and np.nanmean(h20[~false_ev]) == pytest.approx(-0.08, abs=0.01)
    leg = 0.0035 / 2
    # (a): the sale against holding; (c): the buy back is made on false breaks, cash on real ones; (d): hold x 4/3 less the add cost
    assert np.allclose(real["sell20"], -leg - h20, equal_nan=True)
    assert np.allclose(real["buy20"][~false_ev], -leg)
    assert np.nanmean(real["buy20"][false_ev]) > 0
    assert np.allclose(real["add20"], h20 * (1 + CFG["add_fraction"]) - CFG["add_fraction"] * leg, equal_nan=True)
    # 60 sessions: stocks whose break is too recent to follow for 60 sessions are left out, never filled in
    assert np.isnan(real["hold60"]).sum() == np.isnan(real["sell60"]).sum()


def test_worst_five_percent_on_a_hand_made_cell():
    px, lows, panel, ev, _ = prep(n_false=0, n_real=40)
    real = lb.real_outcomes(panel, ev, CFG, 0.0035)
    st = lb.cell_stat("hold20", real, None, np.ones(len(ev), bool), CFG)
    x = np.sort(real["hold20"][np.isfinite(real["hold20"])])
    assert st["p5"] == pytest.approx(np.percentile(x, 5))
    assert st["worst5"] == pytest.approx(x[x <= st["p5"]].mean())
    assert st["worst5"] <= st["p5"] <= st["avg"]


def test_study_verdicts_fit_check_and_luck_band():
    px, lows, panel, ev, counts = prep(n_false=100, n_real=100)
    r = lb.study(panel, ev, counts, "IN", CFG | {"reps": 60})
    assert r["ok"] and r["fit_events"] + r["check_events"] == r["events"]
    row = next(x for x in r["rows"] if x["group"] == "all" and x["depth"] == 0.0)
    o = row["outcomes"]["reclaim5"]
    assert o["fit"]["n"] >= 30 and o["check"]["n"] >= 30
    assert o["fit"]["avg"] == pytest.approx(0.5, abs=0.05)  # half the planted breaks are false
    assert o["fit"]["verdict"] == "above" and o["check"]["verdict"] == "above"  # random days of these stocks never rise that far
    assert o["check"]["band"][0] <= o["check"]["band"][2]
    deep = next(x for x in r["rows"] if x["group"] == "all" and x["depth"] == 1.0)
    h = deep["outcomes"]["hold20"]
    assert h["fit"]["verdict"] == "below" and h["check"]["verdict"] == "below"
    assert r["cell_counts"]["with_both_periods"] > 0


def test_no_verdict_below_30_events():
    px, lows, panel, ev, counts = prep(n_false=12, n_real=12)
    assert len(ev) >= 24
    r = lb.study(panel, ev, counts, "IN", CFG | {"min_events": 20, "reps": 30})
    assert r["ok"]
    r2 = lb.study(panel, ev, counts, "IN", CFG | {"reps": 30})  # min 30 events: the same 24 give none
    assert r2["ok"] is False and "needs 30" in r2["reason"]
    px, lows, panel, ev, counts = prep(n_false=40, n_real=40)
    r3 = lb.study(panel, ev, counts, "IN", CFG | {"reps": 30})
    top = next(x for x in r3["rows"] if x["group"] == "top" and x["depth"] == 2.0)  # at most a few events here
    for o in top["outcomes"].values():
        for per in ("fit", "check"):
            if o[per]["n"] < 30:
                assert o[per]["verdict"] == "too_few" and o[per]["band"] is None


def test_random_data_gives_no_lead():
    """Breaks in pure random walks: reclaim shares and holds sit inside the luck band (a handful of chance 'above' cells is allowed)."""
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2020-01-01", periods=1100)
    rows = []
    for k in range(120):
        c = 100 * np.cumprod(1 + rng.normal(0, 0.015, 1100))
        for i, d in enumerate(dates):
            rows.append((d, k, f"R{k:03d}", c[i], c[i], 1e6, True))
    px = pd.DataFrame(rows, columns=["trade_date", "instrument_id", "symbol", "open", "close", "volume", "in_universe"])
    px["adj_close"], px["adj_factor"] = px["close"], 1.0
    panel = lb.LowPanel(px, CFG)
    ev, counts = lb.events(panel, CFG)
    r = lb.study(panel, ev, counts, "IN", CFG | {"reps": 60})
    assert r["ok"]
    cc = r["cell_counts"]
    assert cc["above_both"] + cc["below_both"] <= max(3, cc["with_both_periods"] // 6)


def test_proposal_finds_proof_line_and_buyback_window():
    cfg = CFG | {"reps": 60, "proposal": CFG["proposal"] | {"buyback_depth": 0.0}}
    px, lows, panel, ev, counts = prep(cfg=cfg, n_false=150, n_real=100)
    r = lb.study(panel, ev, counts, "IN", cfg)
    plan = r["plan"]
    assert plan["proof_depth"] == 0.5 and plan["proof"]["passed"]  # the shallow breaks (0.3 weekly moves) never reach a depth; the deep ones are real
    assert plan["buyback_window"] == 5 and plan["buyback"]["passed"]
    assert r["proposal"]["all"] == plan


def test_proposal_says_none_proven_on_noise():
    cfg = CFG | {"reps": 60}
    px, lows, panel, ev, counts = prep(cfg=cfg, n_false=60, n_real=0)
    r = lb.study(panel, ev, counts, "IN", cfg)
    assert r["plan"]["proof_depth"] is None and "No depth" in r["plan"]["proof"]["reason"]


def test_plan_file_is_off_until_approved(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "CONFIG_DIR", tmp_path)
    assert lb.load_plan("IN") is None
    res = {"IN": {"ok": True, "events": 500, "computed": "2026-11-10T01:00:00", "plan": {"group": "all", "proof_depth": 1.5, "buyback_window": 10,
           "proof": {"reason": "p"}, "buyback": {"reason": "b"}}}}  # fmt: skip
    (tmp_path / lb.PLAN_FILE).write_text(lb.plan_text(res))
    assert "approved = false" in (tmp_path / lb.PLAN_FILE).read_text()
    assert lb.load_plan("IN") is None  # proposed, not approved
    assert "approved = true" in lb.set_approved(True)
    assert lb.load_plan("IN") == {"proof_depth": 1.5, "buyback_window": 10, "study": "2026-11-10", "group": "all", "events": 500}
    assert lb.load_plan("US") is None
    # a new proposal for US keeps IN's values but switches approval off again
    res2 = {"US": {"ok": True, "events": 300, "computed": "2026-11-11T01:00:00", "plan": {"group": "all", "proof_depth": None, "buyback_window": 5,
            "proof": {"reason": ""}, "buyback": {"reason": ""}}}}  # fmt: skip
    import tomllib

    old = tomllib.loads((tmp_path / lb.PLAN_FILE).read_text())
    (tmp_path / lb.PLAN_FILE).write_text(lb.plan_text(res2, old))
    assert lb.load_plan("IN") is None
    lb.set_approved(True)
    assert lb.load_plan("IN")["proof_depth"] == 1.5 and lb.load_plan("US") == {"buyback_window": 5, "study": "2026-11-11", "group": "all", "events": 300}
    assert "approved = false" in lb.set_approved(False) and lb.load_plan("IN") is None
    assert "already says approved = false" in lb.set_approved(False)


def test_case_lines_find_the_owners_break():
    px, lows, panel, ev, _ = prep(n_false=2, n_real=1)
    T, low = lows[0]
    cfg = CFG | {"cases": {"IN": [{"symbol": "S000", "date": str(panel.index[T].date())}, {"symbol": "NOPE", "date": "2026-10-27"}]}}
    cs = lb.case_lines(panel, ev, cfg, "IN")
    assert cs[0]["found"] and cs[0]["break_date"] == str(panel.index[T].date()) and cs[0]["reclaimed_after"] == 1  # the planted rebound passes the old low on the next close
    assert not cs[1]["found"]


def test_text_report_runs():
    px, lows, panel, ev, counts = prep(n_false=50, n_real=50)
    r = lb.study(panel, ev, counts, "IN", CFG | {"reps": 30})
    t = lb.text_report(r)
    assert "52-week-low break" in t and "Holding-plan defaults" in t and "worst 5%" in t


# ----------------------------------------------------------------------------- the command, the page, the Holding plan
import json

from fastapi.testclient import TestClient
from test_holdings_thesis import hold
from test_trades import (  # noqa: F401  (fixtures)
    CLOSE,
    SYMS,
    acct,
    close_of,
    fixed_clock,
    loose_sizing,
    mkt,
    no_diversify,
)

from jineeei import cli
from jineeei.research import trade_advice
from jineeei.web import services
from jineeei.web.server import create_app


def fake_run(market="IN"):
    px, lows, panel, ev, counts = prep(n_false=50, n_real=50)
    r = lb.study(panel, ev, counts, market, CFG | {"reps": 30})
    return r | {"computed": "2026-11-10T01:00:00+00:00", "years": 8}


def test_the_command_stores_the_run_writes_a_plan_proposal_and_the_page_reads_it(conn, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setattr(lb, "CONFIG_DIR", tmp_path)
    r = fake_run()
    monkeypatch.setattr(lb, "run", lambda c, m, years=None, **k: r | {"market": m})
    assert cli.main(["low-break", "--market", "IN", "--save", str(tmp_path), "--write-config"]) == 0
    out = capsys.readouterr().out
    assert "Stored as run" in out and (tmp_path / "low-break-IN.json").exists() and "approved = false" in out
    assert conn.execute("SELECT count(*) FROM low_break_runs WHERE market = 'IN'").fetchone()[0] == 1
    assert lb.load_plan("IN") is None  # written, not approved
    assert cli.main(["low-break-approve"]) == 0 and "approved = true" in capsys.readouterr().out
    assert cli.main(["low-break", "--market", "US", "--no-store"]) == 0
    assert conn.execute("SELECT count(*) FROM low_break_runs WHERE market = 'US'").fetchone()[0] == 0
    services.CACHE.clear()
    api = TestClient(create_app())
    d = api.get("/api/research/low-break/IN")
    assert d.status_code == 200 and d.json()["events"] == r["events"] and d.json()["stored_at"] and d.json()["rows"]
    json.dumps(d.json())
    miss = api.get("/api/research/low-break/US")
    assert miss.status_code == 409 and "low-break --market US" in json.dumps(miss.json())
    assert api.get("/static/app.js").text.count("/api/research/low-break/") == 1
    assert cli.main(["low-break-approve", "--off"]) == 0 and lb.load_plan("IN") is None


def test_the_study_is_a_tracked_job():
    from jineeei import schedule_health
    from jineeei.web import jobs

    assert "low-break" in cli._JOBS and jobs.JOBS["low-break"]["argv"] == ["low-break"]
    assert schedule_health.load_config()["studies"]["low-break"]["job"] == "low-break"


def _break_last_close(conn, sym, drop=0.06):
    """Plants a break on the last stored session: the close drops `drop` under the lowest close of the year before it."""
    iid = conn.execute("SELECT id FROM instruments WHERE market = 'IN' AND symbol = %s", (sym,)).fetchone()[0]
    last = conn.execute("SELECT max(trade_date) FROM ohlcv_daily WHERE instrument_id = %s", (iid,)).fetchone()[0]
    low = conn.execute("SELECT min(close) FROM ohlcv_daily WHERE instrument_id = %s AND trade_date < %s", (iid, last)).fetchone()[0]
    conn.execute("UPDATE ohlcv_daily SET close = %s, low = LEAST(low, %s) WHERE instrument_id = %s AND trade_date = %s",
                 (low * (1 - drop), low * (1 - drop), iid, last))  # fmt: skip
    conn.commit()
    return last, low


def test_the_holding_plan_shows_the_break_as_information_only_and_only_when_approved(acct, mkt, monkeypatch):
    sym = SYMS[4]
    h = hold(mkt, sym, factor=1.0)
    last, low = _break_last_close(mkt, sym)
    def exit_rows():
        c = next(x for x in trade_advice.position_cards(mkt, "IN")["holdings"] if x["id"] == h["id"])
        return {x["id"]: x for x in c["exit_plan"]}

    assert "lowbreak" not in exit_rows()  # no approved plan: nothing shown
    monkeypatch.setattr(lb, "load_plan", lambda m: {"proof_depth": 1.0, "buyback_window": 10})
    row = exit_rows()["lowbreak"]
    assert row["status"] == "info" and "252-session low" in row["evidence"] and "Information only" in row["evidence"]
    assert "proof line 1 weekly moves" in row["evidence"] and "buy-back window 10 sessions" in row["evidence"]
    assert trade_advice.run_advice(mkt, "IN")["created"] == [] or all(c["symbol"] != sym for c in trade_advice.run_advice(mkt, "IN")["created"])  # never a sale
    monkeypatch.setattr(lb, "holding_line", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert "lowbreak" not in exit_rows()  # a failure never breaks the card


def test_holding_line_is_quiet_without_a_recent_break_and_when_reclaimed_long_ago(acct, mkt):
    plan = {"proof_depth": 1.0, "buyback_window": 10}
    lb.holding_line(mkt, "IN", SYMS[3], CLOSE, plan)  # a random synthetic path: whatever it says, it must not raise
    last, low = _break_last_close(mkt, SYMS[2], drop=0.06)
    r = lb.holding_line(mkt, "IN", SYMS[2], last, plan)
    assert r and r["depth"] == pytest.approx(0.06, abs=1e-6) and r["sessions_since"] == 0 and not r["reclaimed"]
    assert r["units"] > 0 and r["old_low"] == pytest.approx(low)
