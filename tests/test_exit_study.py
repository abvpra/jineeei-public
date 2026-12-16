"""Exit study: policies, the toml proposal, trends vs noise, per-sell costs, fit/check split, no verdict below 30 trades,
and a run on the synthetic market. Synthetic data."""

import copy
import datetime as dt
import tomllib
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from jineeei.research import costs, exit_study, exits

D = dt.date


def path_bars(closes, start="2025-01-01", noise=0.004, seed=1):
    """Daily bars from a close path (small intraday range), indexed by business days."""
    rng = np.random.default_rng(seed)
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, len(c)))
    hi = np.maximum(o, c) * (1 + noise)
    lo = np.minimum(o, c) * (1 - noise)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1e6},
                        index=pd.bdate_range(start, periods=len(c)))  # fmt: skip


def prep(closes, **kw):
    x = exits.load_config()
    return exits.indicators(path_bars(closes, **kw), x), x


def cost_fn():
    cfg = costs.load_config()
    return costs.cost_fn(cfg, "groww_delivery")


class NoBars:
    results: ClassVar[dict] = {}


def run_engine(ind, cfg, s=100, hold_cap=100):
    e = exit_study.Entry(0, "X", ind.index[s])
    return exit_study._engine(NoBars, e, ind, s, cfg, hold_cap, cost_fn(), 20000.0, "IN")


def test_policy_list_has_p0_v0_and_the_spec_variants():
    pol = exit_study.policies(exits.load_config(), exit_study.load_config())
    keys = list(pol)
    assert keys[:2] == ["p0", "v0"]
    for k in ("trail_2", "trail_3", "t1_0.06_0.12", "t1_0.1_0.2", "partial_33", "partial_0", "no_breakeven", "dead_7", "dead_15",
              "dead_off", "no_exhaustion", "no_results_exit", "hold_20", "hold_60"):  # fmt: skip
        assert k in pol, k
    assert (
        "trail_2.5" not in pol and "hold_40" not in pol
    )  # v0's own numbers are not repeated as variants
    assert (
        pol["trail_3"]["cfg"]["rules"]["trail_atr_mult"] == 3.0
        and pol["v0"]["cfg"]["rules"]["trail_atr_mult"] == 2.5
    )
    assert pol["partial_0"]["cfg"]["rules"]["t1_exit"] is False


def test_proposed_toml_changes_only_the_edited_numbers_and_bumps_the_version():
    base = (exits.CONFIG_DIR / "exits.toml").read_text()
    out = exit_study.render_toml(
        base,
        2,
        [
            ("rules", "trail_atr_mult", 3.0),
            ("rules", "breakeven", False),
            ("levels", "t1_max", 0.2),
        ],
        "# PROPOSED",
    )
    new, old = tomllib.loads(out), tomllib.loads(base)
    assert out.startswith("# PROPOSED") and new["version"] == 2 and old["version"] == 1
    assert (
        new["rules"]["trail_atr_mult"] == 3.0
        and new["rules"]["breakeven"] is False
        and new["levels"]["t1_max"] == 0.2
    )
    for sec in old:
        if isinstance(old[sec], dict):
            for k, v in old[sec].items():
                if (sec, k) not in {
                    ("rules", "trail_atr_mult"),
                    ("rules", "breakeven"),
                    ("levels", "t1_max"),
                }:
                    assert new[sec][k] == v, (sec, k)
    assert "after T1: close at or under the trail" in out


def test_a_long_trend_is_captured_better_by_the_engine_than_by_a_fixed_target():
    n = 260
    closes = np.r_[
        np.linspace(100, 100, 100), 100 * np.exp(np.linspace(0, 0.9, 120)), np.full(40, 245.0)
    ]  # +146% over 120 sessions
    closes = closes[:n] * (1 + 0.004 * np.sin(np.arange(n)))
    ind, x = prep(closes)
    eng = run_engine(ind, x)
    p0 = exit_study._fixed(ind, 100, exit_study.load_config()["p0"], 100, cost_fn(), 20000.0, "IN")
    assert p0["rule"] == "target" and p0["gross"] == pytest.approx(0.10, abs=0.03)
    assert eng["ret"] > p0["ret"] + 0.15  # the engine kept riding the trend after the partial
    assert 0 < eng["best"] and eng["days"] > p0["days"]


def test_per_sell_costs_are_applied_and_a_partial_pays_a_second_depository_charge():
    closes = np.r_[np.full(100, 100.0), 100 * np.exp(np.linspace(0, 0.5, 80)), np.full(80, 164.0)]
    ind, x = prep(closes)
    fees = []
    base = cost_fn()

    def spy(side, qty, price, new=True):
        f = base(side, qty, price, new)
        fees.append((side, f))
        return f

    r = exits.replay(ind.iloc[:200], 100, x, market="IN", capital=20000.0, cost_fn=spy)
    sells = [f for s, f in fees if s == "sell"]
    assert len(sells) >= 2 and all(
        f > 0 for f in sells
    )  # T1 partial, then the rest: each sell day pays its own charges
    assert r["fees"] == pytest.approx(sum(f for _, f in fees))
    assert r["ret"] < r["ret_gross"]
    eng = run_engine(ind, x)
    assert eng["ret"] < eng["gross"]


def test_closed_trade_ret_matches_a_hand_calculation():
    closes = np.r_[np.full(100, 100.0), np.linspace(100, 70, 40), np.full(100, 70.0)]
    ind, x = prep(closes)
    eng = run_engine(ind, x)
    assert (
        eng["rule"] == "stop" and eng["ret"] < -0.04
    )  # the stop sold it at the next open, after the fall below the stop and the fees
    assert eng["gross"] > eng["ret"] - 0.001  # fees only ever lower the return


def test_exits_beat_luck_only_when_there_is_an_edge():
    """Entries on pure noise: the engine's average sits inside the random-exit luck band."""
    rng = np.random.default_rng(7)
    cfg, cost = exits.load_config(), cost_fn()
    rows, mats = [], []
    for k in range(150):
        closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 260)))
        ind = exits.indicators(path_bars(closes, seed=k), cfg)
        e = exit_study.Entry(k, "X", ind.index[100])
        r = exit_study._engine(NoBars, e, ind, 100, cfg, 100, cost, 20000.0, "IN")
        m = exit_study._random_exits(ind, 100, cost, 20000.0, "IN", 40)
        if r and m is not None:
            rows.append(r)
            mats.append(m)
    band = exit_study._band(np.array(mats), 300, np.random.default_rng(3))
    avg = float(np.mean([r["ret"] for r in rows]))
    assert exit_study._verdict(len(rows), avg, band, 30) == "inside"
    assert exit_study._verdict(29, avg, band, 30) == "too_few"
    assert exit_study._verdict(300, band[2] + 0.01, band, 30) == "above"


def test_fit_and_check_do_not_overlap_and_the_proposal_uses_fit_only():
    ents = [
        exit_study.Entry(i, "X", pd.Timestamp("2024-01-01") + pd.Timedelta(days=7 * i))
        for i in range(100)
    ]
    fit, chk = exit_study._split(ents, 0.6, 60)
    assert (
        fit
        and chk
        and max(ents[i].date for i in fit) + pd.Timedelta(days=60) < min(ents[i].date for i in chk)
    )
    assert len(fit) == 60

    def pol(fit_m, chk_m):
        return {
            "fit": {"n": 40, "monthly": fit_m, "avg": fit_m},
            "check": {"n": 40, "monthly": chk_m, "avg": chk_m},
            "verdict": "inside",
        }

    pooled = {
        "n_entries": 100,
        "best_on_fit": "trail_3",
        "policies": {"v0": pol(0.01, 0.01), "trail_3": pol(0.02, 0.005), "p0": pol(0.5, 0.5)},
    }
    xcfg, scfg = exits.load_config(), exit_study.load_config()
    pols = exit_study.policies(xcfg, scfg)
    pr = exit_study.propose(pooled, pols, xcfg, scfg)
    assert (
        pr["policy"] == "trail_3"
        and pr["confirmed"] is False
        and "does not confirm" in pr["reason"]
    )
    assert (
        tomllib.loads(pr["toml"])["rules"]["trail_atr_mult"] == 3.0
        and tomllib.loads(pr["toml"])["version"] == 2
    )
    pooled["best_on_fit"] = "v0"
    assert exit_study.propose(pooled, pols, xcfg, scfg)["toml"] is None
    pooled["best_on_fit"] = None
    assert exit_study.propose(pooled, pols, xcfg, scfg)["policy"] is None


def test_stats_capture_and_giveback():
    rows = [
        {"ret": 0.10, "gross": 0.11, "days": 10, "best": 0.20},
        {"ret": -0.05, "gross": -0.04, "days": 20, "best": 0.02},
    ]
    s = exit_study.stats(rows)
    assert s["n"] == 2 and s["avg"] == pytest.approx(0.025) and s["hit"] == 0.5
    assert s["capture"] == pytest.approx((0.10 - 0.05) / 0.22) and s["giveback"] == pytest.approx(
        ((0.20 - 0.11) + (0.02 + 0.04)) / 2
    )
    assert s["monthly"] == pytest.approx(0.025 / 15 * 21)


def test_study_on_the_synthetic_market_and_storage(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    scfg = copy.deepcopy(exit_study.load_config())
    scfg.update(entries_per_set=400, hold_cap=40, min_trades=5, random_draws=50)
    r = exit_study.run(conn, "IN", years=2, scfg=scfg)
    assert r["ok"], r
    assert r["entries"]["movers"] > 0 and r["entries"]["random"] > 0 and r["entries_followed"] > 0
    pooled = r["sets"]["pooled"]
    assert (
        set(pooled["policies"]) >= {"p0", "v0", "trail_3"}
        and pooled["fit_n"] > 0
        and pooled["check_n"] > 0
    )
    for p in pooled["policies"].values():
        assert p["verdict"] in ("above", "inside", "below", "too_few")
    assert "Exit study" in exit_study.text_report(
        r
    ) and "never applied automatically" in exit_study.text_report(r)
    # the same entries are followed by every policy, so the trade counts match
    ns = {p["all"]["n"] for p in pooled["policies"].values()}
    assert len(ns) == 1
    rid = exit_study.save(conn, r)
    got = exit_study.latest(conn, "IN")
    assert (
        got["run_id"] == rid
        and got["market"] == "IN"
        and got["entries_followed"] == r["entries_followed"]
    )
    assert exit_study.latest(conn, "US") is None


def test_default_config_gives_no_verdict_below_30_trades(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    scfg = copy.deepcopy(exit_study.load_config())
    scfg.update(entries_per_set=300, hold_cap=40, random_draws=30)
    assert scfg["min_trades"] == 30
    r = exit_study.run(conn, "IN", years=2, scfg=scfg)
    assert r["ok"]
    seen_small = False
    for s in r["sets"].values():
        for p in (s.get("policies") or {}).values():
            small = p["check"].get("n", 0) < 30
            seen_small |= small
            assert (p["verdict"] == "too_few") == small
    assert seen_small  # the small sets (paper lists, recommended) really are under the bar
    pr = r["proposal"]
    assert pr["policy"] != "p0"
