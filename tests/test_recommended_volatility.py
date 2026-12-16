# ruff: noqa: F811
"""Recommended stocks, fixes 2 and 3 (2 Nov 2026): a "most volatile stocks" baseline judged on the same weeks and rule as every
model; the "above luck" wording; the baseline in the integrated gate and the lane review; and the warning when the ranking is
dominated by volatility (page and Telegram)."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_trades import (  # noqa: F401  (fixtures)
    CLOSE,
    RUN_AT,
    SYMS,
    acct,
    fixed_clock,
    mkt,
    put_eval,
)

from jineeei.research import lane_review, pool_eval, trade_messages, trades
from jineeei.web import services
from jineeei.web.server import create_app

D = dt.date


def table(edge="volat", n_days=330, n_sym=40, seed=6):
    """Noise columns; the outcome depends on `edge` (a column), so a model can only learn that one."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=n_days)
    n = n_days * n_sym
    cols = list(pool_eval.INPUT_COLS)
    t = pd.DataFrame(rng.normal(size=(n, len(cols))).astype("float32") * 0.1, columns=cols)
    t.insert(0, "as_of", np.repeat(days, n_sym))
    t.insert(1, "symbol", np.tile([f"S{i}" for i in range(n_sym)], n_days))
    t.insert(2, "close", np.float32(100))
    z = t[edge].to_numpy()
    t["hit"] = (rng.random(n) < 1 / (1 + np.exp(-(3.0 * z / 0.1 - 2.5)))).astype(float)
    t["net"] = np.where(t["hit"] > 0, 0.095, -0.02)
    t["held"] = 10
    return t


def history(t):
    return pool_eval.history_with_test(t, pool_eval.model_factories(study=False), pool_eval.integrated_config() | {"approved": False})[0]


# ----------------------------------------------------------------------------- the baseline
def test_the_volatility_baseline_is_judged_on_the_same_weeks_with_the_same_rule():
    h = history(table())
    m = h["models"]
    vol, ens = m["volatility_rule"], m["ensemble"]
    assert vol["weeks"] == ens["weeks"] == m["momentum_rule"]["weeks"] and vol["k"] == ens["k"] == pool_eval.TOP_K
    assert vol["base_hit"] == pytest.approx(ens["base_hit"])  # the same weekly groups of stocks
    assert vol["verdict"] == "above luck"  # the planted edge is volatility itself: picking the volatile stocks works
    for name in ("logistic", "ensemble"):
        assert "vs_volatility" in m[name] and "verdict_text" in m[name]
    assert "vs_volatility" not in m["volatility_rule"] and "vs_volatility" not in m["marks_rule"]


def test_the_score_is_the_mean_rank_of_volat_and_vol20_and_is_missing_without_them():
    t = pd.DataFrame({"as_of": [1, 1, 1], "volat": [0.1, 0.3, 0.2], "vol20": [0.2, 0.1, 0.3]})
    assert list(pool_eval.vol_score(t)) == pytest.approx([(1 / 3 + 2 / 3) / 2, (1.0 + 1 / 3) / 2, (2 / 3 + 1.0) / 2])
    assert pool_eval.vol_score(t[["as_of"]]) is None
    assert pool_eval.vol_score(t, ["volat"]).idxmax() == 1


def test_the_baseline_is_a_baseline_not_a_method():
    assert pool_eval.BASELINES["volatility_rule"] == "vol_rule"
    assert pool_eval.volatility_config() == {"baseline_cols": ["volat", "vol20"], "driver_features": ["volat", "vol20", "mk_low_vol", "idx_vol20"],
                                             "driver_top": 5, "driver_min": 4}  # fmt: skip


# ----------------------------------------------------------------------------- the wording of the box
def test_above_luck_needs_hit_rate_and_trade_above_volatility_to_say_so():
    vol = {"hit_rate": 0.20, "net_mean": 0.010, "weeks": 40}
    good = {"verdict": "above luck", "hit_rate": 0.25, "net_mean": 0.015}
    worse_trade = {"verdict": "above luck", "hit_rate": 0.25, "net_mean": 0.005}  # better hit rate, lower average trade
    worse_hit = {"verdict": "above luck", "hit_rate": 0.18, "net_mean": 0.015}
    inside = {"verdict": "inside the luck band", "hit_rate": 0.30, "net_mean": 0.02}
    models = {"volatility_rule": vol, "a": dict(good), "b": dict(worse_trade), "c": dict(worse_hit), "d": dict(inside), "random": {"verdict": "inside the luck band"}}
    pool_eval.vs_volatility(models)
    assert models["a"]["verdict_text"] == "above luck and above volatility" and models["a"]["vs_volatility"]["beats"] is True
    for k in ("b", "c"):
        assert models[k]["verdict_text"] == "above luck, but not better than picking the most volatile stocks" and models[k]["vs_volatility"]["beats"] is False
    assert models["d"]["verdict_text"] == "inside the luck band"  # only "above luck" is reworded
    assert "verdict_text" not in models["random"] and "verdict_text" not in models["volatility_rule"]


def test_without_a_baseline_the_wording_stays_plain():
    models = {"a": {"verdict": "above luck", "hit_rate": 0.3, "net_mean": 0.02}}
    pool_eval.vs_volatility(models)
    assert models["a"]["verdict_text"] == "above luck" and models["a"]["vs_volatility"]["beats"] is None


def test_a_real_run_words_both_outcomes_consistently():
    h = history(table(edge="volat"))
    for name in ("logistic", "ensemble"):
        m = h["models"][name]
        beats = m["hit_rate"] > h["models"]["volatility_rule"]["hit_rate"] and m["net_mean"] > h["models"]["volatility_rule"]["net_mean"]
        assert m["vs_volatility"]["beats"] is beats
        assert m["verdict_text"] == pool_eval.wording(m["verdict"], beats)


# ----------------------------------------------------------------------------- the integrated gate
def gate_frame(vol_hits):
    """400 sessions of 30 stocks, 3 hits a day. The challenger's top 5 holds 2 of them; the volatility score's top 5 holds `vol_hits`."""
    days = pd.bdate_range("2025-01-06", periods=400)
    rng = np.random.default_rng(3)
    rows = []
    for d in days:
        hit = np.zeros(30)
        hit[:3] = 1
        s_int = rng.random(30) * 0.5
        s_int[:2] = 1.0
        s_vol = rng.random(30) * 0.5
        s_vol[:vol_hits] = 1.0
        rows.append(pd.DataFrame({"as_of": d, "symbol": [f"S{i}" for i in range(30)], "hit": hit, "net": np.where(hit > 0, 0.095, -0.02),
                                  "ensemble_int": s_int, "ensemble": rng.random(30), "rule_momentum": rng.random(30), "marks_total": rng.random(30),
                                  "vol_rule": s_vol}))
    return pd.concat(rows, ignore_index=True)


def test_the_gate_has_a_volatility_check_and_it_fails_when_volatility_did_better():
    cfg = pool_eval.integrated_config() | {"approved": True, "held_out_months": 12, "min_weeks_held_out": 5}
    worse = pool_eval.integrated_gate(gate_frame(vol_hits=3), cfg)
    chk = {c["name"]: c for c in worse["checks"]}
    vol = chk["held out: beats the most volatile stocks (hit rate and trade)"]
    assert vol["ok"] is False and chk["held out: beats the current ensemble (hit rate and trade)"]["ok"] is True
    assert worse["passed"] is False and "volatility" in worse["models"]
    better = pool_eval.integrated_gate(gate_frame(vol_hits=0), cfg)
    assert {c["name"]: c for c in better["checks"]}["held out: beats the most volatile stocks (hit rate and trade)"]["ok"] is True


def test_no_volatility_column_means_no_extra_check():
    f = gate_frame(vol_hits=0).drop(columns="vol_rule")
    g = pool_eval.integrated_gate(f, pool_eval.integrated_config() | {"held_out_months": 12, "min_weeks_held_out": 5})
    assert not any("volatile" in c["name"] for c in g["checks"])


# ----------------------------------------------------------------------------- the lane review
LANE = {"status": "lead", "evidence": {"luck_band": [-0.002, 0.004]}}
REC = {"closed": 60, "paper": {"n": 40, "avg": 0.020}, "control": {"n": 40, "avg": 0.001}, "trades": {"n": 0, "avg": None}}
RCFG = {"every_closed": 30, "min_each": 20, "use_volatility_baseline": True}


def test_a_lead_is_not_proposed_for_trusted_unless_it_beats_the_most_volatile_stocks():
    assert lane_review.judge(LANE, REC, RCFG)["proposed"] == "trusted"  # no baseline on file: as before
    low = lane_review.judge(LANE, REC, RCFG, {"avg": 0.010})
    assert low["proposed"] == "trusted" and "above the most volatile stocks" in low["summary"] and low["numbers"]["volatility_avg"] == 0.010
    high = lane_review.judge(LANE, REC, RCFG, {"avg": 0.030})
    assert high["proposed"] is None and "not above picking the most volatile stocks" in high["summary"]
    off = lane_review.judge(LANE, REC, RCFG | {"use_volatility_baseline": False}, {"avg": 0.030})
    assert off["proposed"] == "trusted"
    failed = lane_review.judge(LANE, REC | {"paper": {"n": 40, "avg": -0.02}}, RCFG, {"avg": 0.03})
    assert failed["proposed"] == "failed"  # the baseline only makes promotion harder


def test_the_baseline_is_read_from_the_latest_pool_run(mkt):
    assert lane_review.volatility_baseline(mkt, "IN") is None
    for at, avg in ((D(2026, 10, 1), 0.001), (D(2026, 10, 8), 0.006)):
        mkt.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, created_at) VALUES ('IN',%s,'{}',%s::jsonb,'[]'::jsonb,%s)",
                    (at, json.dumps({"volatility_rule": {"net_mean": avg, "hit_rate": 0.2, "weeks": 40}}),
                     dt.datetime.combine(at, dt.time(14), tzinfo=dt.UTC)))  # fmt: skip
    mkt.commit()
    assert lane_review.volatility_baseline(mkt, "IN") == {"avg": 0.006, "hit_rate": 0.2, "weeks": 40}
    assert lane_review.settings()["use_volatility_baseline"] is True


# ----------------------------------------------------------------------------- fix 3: the driver warning
VOLAT, V20, LOWV, IDX, MOM = "Volatility (60 days, yearly)", "vol20", "Marks: low_vol", "Market: idx_vol20", "12-1 momentum"


def why(*items):
    return [[lab, v] for lab, v in items]


def rows_with(drivers):
    return [{"symbol": f"S{k}", "rank": k + 1, "why": d} for k, d in enumerate(drivers)]


def test_four_of_the_top_five_driven_by_volatility_raise_the_warning():
    rows = rows_with([why((VOLAT, 0.5), (MOM, 0.1)), why((V20, 0.4)), why((LOWV, 0.3)), why((IDX, 0.2)), why((MOM, 0.6), (VOLAT, 0.2))])
    w = pool_eval.driver_warning(rows)
    assert w["count"] == 4 and w["of"] == 5 and w["text"].startswith("ranking dominated by volatility")
    assert [x["symbol"] for x in w["stocks"]] == ["S0", "S1", "S2", "S3"]


def test_three_is_not_enough_and_only_the_strongest_push_up_counts():
    three = rows_with([why((VOLAT, 0.5)), why((V20, 0.4)), why((LOWV, 0.3)), why((MOM, 0.5)), why((MOM, 0.6))])
    assert pool_eval.driver_warning(three) is None
    pushed_down = rows_with([why((VOLAT, -0.9), (MOM, 0.2))] * 5)  # volatility pushes DOWN: the strongest push up is momentum
    assert pool_eval.driver_warning(pushed_down) is None
    assert pool_eval.driver_warning(rows_with([None] * 5)) is None and pool_eval.driver_warning([]) is None  # a run that stored no drivers
    only_top5 = rows_with([why((MOM, 1))] * 5 + [why((VOLAT, 1))] * 5)
    assert pool_eval.driver_warning(only_top5) is None  # the sixth to tenth do not count


def test_the_thresholds_are_in_config():
    rows = rows_with([why((VOLAT, 0.5))] * 3 + [why((MOM, 0.5))] * 2)
    assert pool_eval.driver_warning(rows) is None
    w = pool_eval.driver_warning(rows, pool_eval.volatility_config() | {"driver_min": 3})
    assert w and w["count"] == 3
    assert pool_eval.driver_warning(rows, pool_eval.volatility_config() | {"driver_min": 3, "driver_features": ["vol20"]}) is None


def put_run_with_drivers(conn, driver, at=None):
    """A model run (made a minute after the fixture's) whose top five all have `driver` as the strongest push up."""
    at = at or RUN_AT + dt.timedelta(minutes=1)
    pw = why((driver, 0.5), (MOM, 0.1))
    picks = [{"symbol": s, "scored": True, "chosen": True, "ensemble_pct": 0.99 - 0.01 * k, "agree": 3, "voters": 3, "close": 100.0, "why": pw}
             for k, s in enumerate(SYMS[:3])]  # fmt: skip
    top = [{"symbol": s, "ensemble_pct": 0.9 - 0.01 * k, "agree": 2, "voters": 3, "close": 100.0, "why": pw} for k, s in enumerate(SYMS[3:])]
    conn.execute("INSERT INTO pool_runs (market, as_of, params, models, picks, top, created_at) VALUES ('IN',%s,'{}','{}',%s::jsonb,%s::jsonb,%s)",
                 (CLOSE, json.dumps(picks), json.dumps(top), at))  # fmt: skip
    for s in SYMS:
        put_eval(conn, s, at=at)
    conn.commit()


def test_recommended_top_carries_the_warning_only_for_a_volatility_driven_list(acct, mkt):
    assert pool_eval.recommended_top(mkt, "IN", 10, timing=False)["driver_warning"] is None  # the fixture's run stored no drivers
    put_run_with_drivers(mkt, MOM)
    assert pool_eval.recommended_top(mkt, "IN", 10, timing=False)["driver_warning"] is None  # driven by momentum
    put_run_with_drivers(mkt, VOLAT, at=RUN_AT + dt.timedelta(minutes=2))
    w = pool_eval.recommended_top(mkt, "IN", 10, timing=False)["driver_warning"]
    assert w and w["count"] == 5 and w["of"] == 5
    early = pool_eval.recommended_top(mkt, "IN", 10, created_before=RUN_AT + dt.timedelta(minutes=2), timing=False)
    assert early["driver_warning"] is None  # a list frozen before that run does not see it (point in time)


def test_the_telegram_buy_day_message_and_the_page_carry_the_warning(acct, mkt, monkeypatch):
    before_open = dt.datetime(2026, 10, 17, 6, 30, tzinfo=dt.UTC)
    plain = trades.build_buy_day(mkt, "IN", D(2026, 10, 19), now=before_open)
    assert "ominated by volatility" not in trade_messages.buy_day_text(mkt, "IN", plain)
    put_run_with_drivers(mkt, V20)
    day = trades.build_buy_day(mkt, "IN", D(2026, 10, 19), now=before_open)  # a rebuild before the lock
    assert day["run_info"]["driver_warning"]["count"] == 5
    text = trade_messages.buy_day_text(mkt, "IN", day)
    assert "⚠ Ranking dominated by volatility" in text and "top 5" in text
    monkeypatch.setenv("RESEARCH_DATABASE_URL", mkt.test_url)
    monkeypatch.setenv("DATABASE_URL", mkt.test_url)
    services.CACHE.clear()
    j = TestClient(create_app()).get("/api/pool/IN").json()
    assert j["driver_warning"]["group"] == "volatility" and j["driver_warning"]["count"] == 5
