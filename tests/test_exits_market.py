# ruff: noqa: F811
"""Exit rules per market: [IN] / [US] tables over the shared defaults (engine, Trades advice, shadows, Exit study read the
market's values), the version stored with each advice, the P0 policy a market can switch to, and the Exit study's
per-market proposal. Pure functions plus a few synthetic-database tests."""

import copy
import datetime as dt
import json
import tomllib
from pathlib import Path

import pytest
from test_exits import HIST, bars
from test_trades import (  # noqa: F401  (fixtures)
    acct,
    at,
    close_of,
    fixed_clock,
    force_levels,
    hold,
    loose_sizing,
    mkt,
    no_diversify,
)

from jineeei.research import costs, exit_study, exits, trade_advice, trade_record

D = dt.date
FILE = Path(__file__).parent / "data" / "exits_baseline.toml"  # the config before the 24 Nov 2026 p_hold switch


def write_cfg(tmp_path, extra="", text=None):
    """A copy of the baseline exits.toml (optionally with `extra` appended) in a temp dir, for monkeypatching exits.CONFIG_DIR."""
    (tmp_path / "exits.toml").write_text((text if text is not None else FILE.read_text()) + extra)
    return tmp_path


def engine(cfg, path, market="IN", qty=50.0, ctx=None, entry=100.0):
    """The advices of the evenings of `path`, applying the engine like the app does."""
    ind = exits.indicators(bars(path), cfg)
    pos = exits.Position(entry=entry, start_i=HIST, qty=qty, levels=exits.make_levels(ind, HIST - 1, entry, cfg), market=market)
    out = []
    for i in range(HIST, len(ind)):
        a = exits.evaluate(ind, i, pos, ctx(i - HIST) if callable(ctx) else ctx, cfg)
        out.append(a)
        exits.mark_advised(pos, a)
        if a and a["action"] == "sell":
            pos.qty = max(0.0, pos.qty - a["qty"])
    return out, ind


# ----------------------------------------------------------------------------- reading the file
def test_shared_defaults_and_the_two_market_tables():
    shared, im, us = exits.load_config(), exits.load_config(market="IN"), exits.load_config(market="US")
    assert shared["rules"]["dead_money_exit"] is True and shared["market"] is None
    assert im["rules"]["dead_money_exit"] is False and im["market"] == "IN"  # the Exit study, 2 Nov 2026
    assert us["rules"]["dead_money_exit"] is True and us["policy"] == "v0"  # US stays on v0 for now
    for c in (shared, im, us):
        assert "IN" not in c and "US" not in c  # the market tables are folded in, not left behind
        assert c["version"] == 1


def test_in_differs_from_the_shared_defaults_only_in_dead_money():
    shared, im = exits.load_config(), exits.load_config(market="IN")
    changed = [(sec, k) for sec in shared if isinstance(shared[sec], dict) for k in shared[sec] if im[sec][k] != shared[sec][k]]
    assert changed == [("rules", "dead_money_exit")]
    us = exits.load_config(market="US") | {"market": None}
    assert us["p_hold"].pop("shadow") is False and shared["p_hold"]["shadow"] is True  # the one difference: no p_hold shadow for the US
    assert us | {"p_hold": shared["p_hold"]} == shared  # US = the shared defaults


def test_a_market_table_merges_key_by_key_and_can_carry_its_own_version(tmp_path):
    f = tmp_path / "x.toml"
    f.write_text(FILE.read_text() + '\n[US.rules]\nt1_sell = 0.25\n\n[US.levels]\nstop_max = 0.07\n')
    us, im = exits.load_config(f, "US"), exits.load_config(f, "IN")
    assert us["rules"]["t1_sell"] == 0.25 and us["levels"]["stop_max"] == 0.07
    assert us["rules"]["trail_atr_mult"] == 2.5 and us["levels"]["stop_min"] == 0.05  # the rest of the section is the default's
    assert im["rules"]["t1_sell"] == 0.5 and im["levels"]["stop_max"] == 0.08  # the other market is untouched
    assert exits.load_config(f, "XX")["rules"]["dead_money_exit"] is True  # an unknown market reads the shared defaults
    f.write_text(FILE.read_text().replace("[US]\nversion = 1", "[US]\nversion = 4"))
    assert exits.load_config(f, "US")["version"] == 4 and exits.load_config(f, "IN")["version"] == 1


def test_an_unknown_policy_is_refused(tmp_path):
    f = tmp_path / "x.toml"
    f.write_text(FILE.read_text().replace("[US]\nversion = 1", '[US]\nversion = 1\npolicy = "p9"'))
    with pytest.raises(ValueError, match="policy"):
        exits.load_config(f, "US")


# ----------------------------------------------------------------------------- the engine reads the market's rules
def test_the_same_flat_stock_is_dead_money_in_us_but_not_in_india():
    path = [100.0] * 30  # nothing happens
    us, _ = engine(exits.load_config(market="US"), path, market="US")
    im, _ = engine(exits.load_config(market="IN"), path)
    first = next(a for a in us if a)
    assert first["rule"] == "dead_money" and first["day"] == bars(path).index[HIST + 9].date().isoformat()  # session 10
    assert all(a is None or a["rule"] != "dead_money" for a in im)
    assert not any(im)  # no dead-money exit, and 30 sessions is under the 40-session cap: India just holds


def test_advice_carries_the_markets_version_and_policy():
    a = next(x for x in engine(exits.load_config(market="IN"), [100.0] * 5 + [80.0] * 3)[0] if x)
    assert a["rule"] == "stop" and a["version"] == 1 and a["policy"] == "v0"


# ----------------------------------------------------------------------------- the P0 policy
def p0_cfg(**p0):
    cfg = copy.deepcopy(exits.load_config(market="US"))
    cfg["policy"] = "p0"
    cfg["p0"] |= p0
    return exits.apply_policy(cfg)


def test_p0_is_the_fixed_rule_written_in_the_engines_own_settings():
    cfg = p0_cfg()
    ind = exits.indicators(bars([100.0]), cfg)
    lv = exits.make_levels(ind, HIST - 1, 100.0, cfg)
    assert lv["stop_pct"] == pytest.approx(0.05) and lv["t1_pct"] == pytest.approx(0.10)  # flat, whatever the ATR says
    r = cfg["rules"]
    assert (r["t1_sell"], r["breakeven"], r["trail_exit"], r["exhaustion_exit"], r["dead_money_exit"]) == (1.0, False, False, False, False)
    assert (r["red_exit"], r["results_exit"], r["max_hold_exit"], r["max_hold_sessions"]) == (False, False, True, 20)


def test_p0_sells_everything_at_the_target_at_the_stop_and_at_the_cap():
    up, _ = engine(p0_cfg(), [100.0] * 3 + [104.0, 109.0, 111.0] + [112.0] * 3)
    a = next(x for x in up if x)
    assert a["rule"] == "t1" and a["frac"] == 1.0 and a["qty"] == 50.0 and a["policy"] == "p0"  # the whole position, at +10%
    down, _ = engine(p0_cfg(), [100.0] * 3 + [97.0, 96.0, 94.0] + [93.0] * 3)
    assert next(x for x in down if x)["rule"] == "stop"
    flat, _ = engine(p0_cfg(), [100.0] * 30)
    firsts = [(i, a["rule"]) for i, a in enumerate(flat) if a]
    assert firsts[0] == (19, "max_hold")  # the close of session 20; no dead-money exit on the way


def test_p0_ignores_red_and_results_unless_the_owner_keeps_them():
    ctx = {"verdict": "red", "results_dates": [bars([100.0] * 10).index[HIST + 3]]}
    assert not any(a for a in engine(p0_cfg(), [100.0] * 10, ctx=ctx)[0])
    kept = engine(p0_cfg(red_exit=True), [100.0] * 10, ctx={"verdict": "red"})[0]
    assert next(a for a in kept if a)["rule"] == "red"


def test_loading_a_p0_market_applies_it_and_policy_false_keeps_the_v0_numbers(tmp_path):
    f = tmp_path / "x.toml"
    f.write_text(FILE.read_text().replace("[US]\nversion = 1", '[US]\nversion = 2\npolicy = "p0"'))
    us, raw = exits.load_config(f, "US"), exits.load_config(f, "US", policy=False)
    assert us["policy"] == raw["policy"] == "p0" and us["version"] == 2
    assert us["rules"]["t1_sell"] == 1.0 and raw["rules"]["t1_sell"] == 0.5  # what the Exit study compares P0 with
    assert exits.load_config(f, "IN")["policy"] == "v0"  # one market switching does not move the other


def test_the_engine_p0_matches_the_exit_studys_fixed_rule():
    """The live P0 and the study's P0 are the same rule: same entry, same exit, same return after costs."""
    cost = costs.cost_fn(costs.load_config(), "groww_delivery")
    cfg, p0 = p0_cfg(), exit_study.load_config()["p0"]
    paths = {"target": [100.0] * 3 + [104.0, 108.0, 111.0] + [112.0] * 30, "stop": [100.0] * 3 + [97.0, 94.0] + [93.0] * 30,
             "horizon": [100.0, 101.0, 100.0, 99.0] * 10}  # fmt: skip
    for name, path in paths.items():
        ind = exits.indicators(bars(path), cfg)
        s = HIST - 1
        want = exit_study._fixed(ind, s, p0, 25, cost, 20000.0, "IN")
        got = exits.replay(ind, s, cfg, market="IN", capital=20000.0, cost_fn=cost)
        assert want["rule"] == name
        assert got["closed"] and got["ret"] == pytest.approx(want["ret"], abs=1e-9), name
        assert got["days"] == want["days"], name


def test_the_p0_numbers_in_exits_toml_are_the_studys():
    assert exits.load_config()["p0"]["target"] == exit_study.load_config()["p0"]["target"]
    assert exits.load_config()["p0"]["stop"] == exit_study.load_config()["p0"]["stop"]
    assert exits.load_config()["p0"]["horizon"] == exit_study.load_config()["p0"]["horizon"]


# ----------------------------------------------------------------------------- the Exit study, per market
def test_the_study_starts_from_the_markets_own_numbers():
    scfg = exit_study.load_config()
    im = exit_study.policies(exits.load_config(market="IN", policy=False), scfg)
    us = exit_study.policies(exits.load_config(market="US", policy=False), scfg)
    assert "dead_off" in us and "dead_off" not in im  # India already runs without it: not a variant to test
    assert "dead_7" in im and "dead_7" in us
    assert im["dead_7"]["overrides"] == [("rules", "dead_money_exit", True), ("rules", "dead_money_sessions", 7)]  # switching it back on
    assert im["dead_7"]["cfg"]["rules"]["dead_money_exit"] is True
    assert us["dead_7"]["overrides"] == [("rules", "dead_money_sessions", 7)]
    assert im["v0"]["cfg"]["rules"]["dead_money_exit"] is False and us["v0"]["cfg"]["rules"]["dead_money_exit"] is True
    assert us["p0"]["overrides"] == [("", "policy", "p0")]  # adopting P0 = one setting of the market


def test_a_proposal_edits_only_that_markets_table_and_version(tmp_path):
    text = FILE.read_text()
    out = exit_study.render_toml(text, 2, [("rules", "trail_atr_mult", 3.0), ("", "policy", "p0")], "# PROPOSED", market="US")
    f = tmp_path / "x.toml"
    f.write_text(out)
    us, im, shared = exits.load_config(f, "US", policy=False), exits.load_config(f, "IN"), exits.load_config(f)
    assert out.startswith("# PROPOSED")
    assert us["version"] == 2 and us["policy"] == "p0" and us["rules"]["trail_atr_mult"] == 3.0
    assert im == exits.load_config(market="IN") and shared == exits.load_config()  # India and the shared defaults: unchanged
    raw = tomllib.loads(out)
    assert raw["US"]["rules"] == {"trail_atr_mult": 3.0} and raw["IN"] == {"version": 1, "rules": {"dead_money_exit": False}, "p_hold": {"gain": 0.1, "months": 3, "shadow": True}}


def test_a_proposal_changes_an_existing_market_line_in_place():
    out = exit_study.render_toml(FILE.read_text(), 2, [("rules", "dead_money_exit", True), ("rules", "dead_money_sessions", 7)], "#", market="IN")
    raw = tomllib.loads(out)
    assert raw["IN"]["version"] == 2 and raw["IN"]["rules"] == {"dead_money_exit": True, "dead_money_sessions": 7}
    assert [ln for ln in out.splitlines() if ln.strip() == "[IN.rules]"] == ["[IN.rules]"] and raw["version"] == 1 and raw["US"] == {"version": 1, "p_hold": {"shadow": False}}


def test_propose_names_the_market_and_bumps_its_version(tmp_path):
    def pol(m, f):
        return {"fit": {"monthly": m, "n": 80}, "check": {"monthly": m, "n": 80}, "verdict": "above", "all": {"n": 80}}

    pooled = {"best_on_fit": "p0", "policies": {"v0": pol(0.01, 0), "p0": pol(0.02, 0)}}
    scfg = exit_study.load_config()
    xcfg = exits.load_config(market="US", policy=False)
    pr = exit_study.propose(pooled, exit_study.policies(xcfg, scfg), xcfg, scfg, market="US")
    assert pr["policy"] == "p0" and pr["market"] == "US" and pr["confirmed"] is True and "[US]" in pr["toml"].splitlines()[1]
    f = tmp_path / "x.toml"
    f.write_text(pr["toml"])
    assert exits.load_config(f, "US")["policy"] == "p0" and exits.load_config(f, "US")["version"] == 2
    assert exits.load_config(f, "IN") == exits.load_config(market="IN")


def test_the_study_runs_on_the_markets_numbers_and_reports_its_policy(conn):
    from synthetic import populate

    populate(conn, n_in=45, n_us=8, start=D(2025, 1, 6))
    scfg = copy.deepcopy(exit_study.load_config())
    scfg.update(entries_per_set=300, hold_cap=40, min_trades=5, random_draws=30)
    r = exit_study.run(conn, "IN", years=2, scfg=scfg)
    assert r["ok"] and r["exit_version"] == 1 and r["exit_policy"] == "v0"
    keys = {p["key"] for p in r["policies"]}
    assert "dead_off" not in keys and "dead_7" in keys  # India's base has no dead-money exit
    assert r["proposal"]["market"] == "IN"
    assert "[IN] v2" in exit_study.text_report(r) or not r["proposal"].get("toml")


# ----------------------------------------------------------------------------- Trades read the market's file
def test_nightly_advice_is_made_with_the_markets_version_and_old_advice_keeps_its_own(acct, mkt, monkeypatch, tmp_path):
    monkeypatch.setattr(exits, "CONFIG_DIR", tmp_path)
    write_cfg(tmp_path, text=FILE.read_text().replace("[IN]\nversion = 1", "[IN]\nversion = 7"))
    t = hold(mkt, "IN005", qty=20, origin="system")
    assert t["exit_plan_version"] == 7  # a new trade is made under the market's version
    force_levels(mkt, t["id"], stop=close_of(mkt, "IN005") * 1.2)  # the close is under the stop
    res = trade_advice.run_advice(mkt, "IN")
    assert [c["rule"] for c in res["created"]] == ["stop"]
    adv = trade_advice.pending_advice(mkt, "IN")
    assert len(adv) == 1 and adv[0]["exit_plan_version"] == 7 and adv[0]["extra"].get("policy") == "v0"
    # India moves on to version 8 (the US keeps 1): what was stored stays as it was made
    write_cfg(tmp_path, text=FILE.read_text().replace("[IN]\nversion = 1", "[IN]\nversion = 8"))
    assert trade_advice.run_advice(mkt, "IN")["created"] == []
    assert [a["exit_plan_version"] for a in trade_advice.pending_advice(mkt, "IN")] == [7]
    assert mkt.execute("SELECT exit_plan_version FROM trades WHERE id = %s", (t["id"],)).fetchone()[0] == 7
    t2 = hold(mkt, "IN006", qty=20, origin="system")
    assert t2["exit_plan_version"] == 8
    assert trade_record.record(mkt, "IN")["exit_version"] == 8
    assert exits.load_config(market="US")["version"] == 1


def test_advice_reads_the_markets_rules_not_the_shared_ones(acct, mkt, monkeypatch, tmp_path):
    monkeypatch.setattr(exits, "CONFIG_DIR", tmp_path)
    write_cfg(tmp_path, extra="\n[IN.rules]\nstop_exit = false\n", text=FILE.read_text().replace("[IN.rules]\ndead_money_exit = false\n", ""))
    t = hold(mkt, "IN005", qty=20, origin="system")
    force_levels(mkt, t["id"], stop=close_of(mkt, "IN005") * 1.2)
    assert trade_advice.run_advice(mkt, "IN")["created"] == []  # India's table switched the stop rule off
    write_cfg(tmp_path)  # without that override the same close is a stop
    assert [c["rule"] for c in trade_advice.run_advice(mkt, "IN")["created"]] == ["stop"]


def test_a_p0_market_gets_p0_levels_on_new_trades(acct, mkt, monkeypatch, tmp_path):
    monkeypatch.setattr(exits, "CONFIG_DIR", tmp_path)
    text = FILE.read_text().replace("[IN]\nversion = 1", '[IN]\nversion = 2\npolicy = "p0"')
    write_cfg(tmp_path, text=text)
    t = hold(mkt, "IN005", qty=20, origin="system")
    lv = json.loads(json.dumps(t["levels"]))
    assert lv["stop"] == pytest.approx(round(t["entry_avg"] * 0.95, 4)) and lv["t1"] == pytest.approx(round(t["entry_avg"] * 1.10, 4))
    assert t["exit_plan_version"] == 2
