"""The Exit study's policy for the 2-week objective: hold 10 sessions, sell at the close of session 10. Same entry as the others, the study's own
fees, never proposed as an exits.toml change, read next to v0 / P_hold on the return model's own picks (an entry set that is never pooled)."""

import copy
import datetime as dt

import numpy as np
import pandas as pd
import pytest
from test_exit_study import cost_fn, path_bars, prep  # noqa: F401

from jineeei.research import exit_study, exits, signals

D = dt.date


def test_the_hold_policy_buys_the_next_open_and_sells_the_close_of_session_ten():
    closes = np.r_[np.full(100, 100.0), 100 + np.arange(1, 61) * 0.5]
    ind, _ = prep(closes)
    s = 100
    r = exit_study._hold_n(ind, s, 10, 40, cost_fn(), 20000.0, "IN")
    o, c = ind["open"].to_numpy(), ind["close"].to_numpy()
    entry, px = float(o[s + 1]), float(c[s + 10])  # entry session = session 1; the close of session 10 is row s + 10
    qty = exits.qty_for(20000.0, entry, "IN")
    cost = cost_fn()
    want = (qty * px - cost("sell", qty, px, True)) / (qty * entry + cost("buy", qty, entry, False)) - 1
    assert r["ret"] == pytest.approx(want) and r["gross"] == pytest.approx(px / entry - 1) and r["days"] == 10 and r["rule"] == "hold"
    assert r["best"] == pytest.approx(float(np.max(c[s + 1 : s + 11])) / entry - 1)
    assert r["ret"] < r["gross"]  # fees come off


def test_a_stop_or_a_target_never_ends_this_hold_early():
    drop = np.r_[np.full(101, 100.0), np.full(3, 80.0), np.full(60, 120.0)]  # bought at 100, a -20% close right after, then +20%
    ind, _ = prep(drop)
    r = exit_study._hold_n(ind, 100, 10, 40, cost_fn(), 20000.0, "IN")
    assert r["gross"] == pytest.approx(float(ind["close"].iloc[110]) / float(ind["open"].iloc[101]) - 1) and r["days"] == 10
    p0 = exit_study._fixed(ind, 100, exit_study.load_config()["p0"], 40, cost_fn(), 20000.0, "IN")
    assert p0["rule"] == "stop" and r["gross"] != pytest.approx(p0["gross"])  # the fixed rule stopped out; this one sat through it


def test_not_enough_later_data_leaves_the_entry_out():
    ind, _ = prep(np.full(120, 100.0))
    assert exit_study._hold_n(ind, 105, 10, 40, cost_fn(), 20000.0, "IN") is None  # session 10 is past the data
    assert exit_study._hold_n(ind, 100, 10, 40, cost_fn(), 20000.0, "IN") is None  # the study's hold cap (40) is not covered
    assert exit_study._hold_n(ind, 50, 10, 40, cost_fn(), 20000.0, "IN") is not None


def test_the_policy_is_listed_between_p0_and_v0_and_can_be_switched_off():
    pol = exit_study.policies(exits.load_config(), exit_study.load_config())
    assert list(pol)[:3] == ["p0", "v0", "h10"] and pol["h10"]["kind"] == "hold_n" and pol["h10"]["sessions"] == 10 and pol["h10"]["overrides"] == []
    off = exit_study.load_config() | {"h10": {"enabled": False}}
    assert "h10" not in exit_study.policies(exits.load_config(), off)
    five = exit_study.load_config() | {"h10": {"sessions": 5}}
    assert exit_study.policies(exits.load_config(), five)["h10"]["label"] == "Hold 5 sessions, sell at the close"


def test_it_is_never_proposed_as_an_exits_toml_change():
    xcfg, scfg = exits.load_config(), exit_study.load_config()
    pols = exit_study.policies(xcfg, scfg)

    def pol(m):
        return {"fit": {"n": 40, "monthly": m, "avg": m}, "check": {"n": 40, "monthly": m, "avg": m}, "verdict": "inside"}

    pooled = {"n_entries": 100, "best_on_fit": "v0", "policies": {"v0": pol(0.01), "h10": pol(0.5), "p0": pol(0.0)}}
    assert exit_study.propose(pooled, pols, xcfg, scfg)["toml"] is None  # v0 stays the best of the engine variants


def planted_signals(conn, market="IN", every=5):
    """The return model's weekly picks as pool_eval.write_signals stores them, over the synthetic market's dates."""
    days = conn.execute("SELECT DISTINCT o.trade_date FROM ohlcv_daily o JOIN instruments i ON i.id = o.instrument_id WHERE i.market = %s ORDER BY 1", (market,)).fetchall()
    days = [d[0] for d in days][120:-60:every]
    syms = [r[0] for r in conn.execute("SELECT symbol FROM instruments WHERE market = %s AND series = 'EQ' ORDER BY symbol LIMIT 30", (market,)).fetchall()]
    rng = np.random.default_rng(3)
    for d in days:
        signals.write(conn, market, "ml_returns", d, pd.Series(rng.random(len(syms)), index=syms))
    return len(days)


def test_the_return_models_picks_are_their_own_entry_set_and_h10_is_read_beside_v0(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    scfg = copy.deepcopy(exit_study.load_config())
    scfg.update(entries_per_set=400, hold_cap=40, min_trades=5, random_draws=50)
    base = exit_study.run(conn, "IN", years=2, scfg=scfg)
    assert base["ok"] and base["sets"]["returns"]["n_entries"] == 0  # no ml_returns signals yet: an empty set, nothing else changes
    n_days = planted_signals(conn)
    r = exit_study.run(conn, "IN", years=2, scfg=scfg)
    s = r["sets"]["returns"]
    assert r["ok"] and s["n_entries"] > 0 and r["entries"]["returns"] == s["n_entries"] and {"h10", "v0", "p0"} <= set(s["policies"])
    assert r["sets"]["pooled"]["n_entries"] == base["sets"]["pooled"]["n_entries"]  # never pooled with the other real picks: the live proposal is unchanged
    assert r["proposal"]["policy"] == base["proposal"]["policy"] and s["best_on_fit"] != "h10"
    for part in ("all", "fit", "check"):
        assert s["policies"]["h10"][part].get("n", 0) == s["policies"]["v0"][part].get("n", 0)  # the same entries for every policy
    h = next(iter(s["hold"].values()))
    assert "h10" in h["check"] and h["check"]["h10"].get("n", 0) == h["check"]["v0"].get("n", 0)  # P_hold's entries: h10, P0 and v0 on those same trades
    assert n_days > 5 and s["policies"]["h10"]["verdict"] in ("above", "inside", "below", "too_few")
    txt = exit_study.text_report(r)
    assert "2-week return model's picks" in txt, txt[:1500]
    assert "Hold 10 sessions, sell at the close" in txt and "H10 /mo" in txt, txt[:3000]


def test_the_pool_writes_the_return_models_weekly_picks_as_a_signal(conn):
    from jineeei.research import pool_eval

    days = pd.bdate_range("2025-03-03", periods=20)
    frame = pd.DataFrame({"as_of": np.repeat(days, 6), "symbol": np.tile([f"S{i}" for i in range(6)], 20), "score": np.random.default_rng(1).random(120)})
    n = pool_eval.write_return_signals(conn, "IN", frame)
    stored = conn.execute("SELECT as_of, count(*) FROM signals_daily WHERE market = 'IN' AND signal = 'ml_returns' GROUP BY as_of ORDER BY as_of").fetchall()
    assert n == 24 and [d for d, _ in stored] == [D(2025, 3, 7), D(2025, 3, 14), D(2025, 3, 21), D(2025, 3, 28)]  # the last session of each week
    assert pool_eval.write_return_signals(conn, "IN", None) == 0 and pool_eval.write_return_signals(conn, "IN", frame.head(0)) == 0
