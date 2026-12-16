"""The mover model (hub plan phase C): beats volatility on planted data, stays inside the luck band on noise, the held-out
gate, locked entries, the stored run and its paper shadow, and the lane staying experimental."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import mover_features as mf
from jineeei.research import mover_model as mm
from jineeei.research import pool_eval

CFG = mm.load_config()
CFG["lgbm"] = CFG["lgbm"] | {"rounds": 80, "min_leaf": 50}  # a small planted table


def _table(weeks=200, n=250, kind="squeeze", seed=3, locked=0.0):
    """One session a week. `volat` is random noise on its own. kind="squeeze": a stock touches the target when it is in a
    tight squeeze (low bbw_pct) on heavy volume - nothing to do with volatility; "volat": volatility drives it; "noise":
    nothing does."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-07", periods=weeks, freq="W-FRI")
    rows = []
    for t, d in enumerate(dates):
        x = {c: rng.normal(0, 1, n) for c in mm.INPUT_COLS}
        x["bbw_pct"] = rng.random(n)
        x["volat"] = rng.uniform(0.2, 1.2, n)
        x["vol_ratio3"] = np.exp(rng.normal(0, 0.5, n))
        if kind == "squeeze":
            p = 0.04 + 0.5 * ((x["bbw_pct"] < 0.2) & (x["vol_ratio3"] > 1.3))
        elif kind == "volat":
            p = 0.04 + 0.45 * (x["volat"] > 1.0)
        else:
            p = np.full(n, 0.12)
        hit = (rng.random(n) < p).astype(float)
        net = np.where(hit == 1, 0.10, rng.normal(-0.012, 0.02, n)) - 0.0035
        f = pd.DataFrame(x)
        f.insert(0, "as_of", d)
        f.insert(1, "symbol", [f"S{k:03d}" for k in range(n)])
        f["close"] = 100.0
        f["hit"], f["net"] = hit, net
        f["locked_entry"] = rng.random(n) < locked
        rows.append(f)
    df = pd.concat(rows, ignore_index=True)
    df.loc[df["locked_entry"], ["hit", "net"]] = 0.0
    df["marks_total"] = np.nan
    return df


@pytest.fixture(scope="module")
def planted():
    return mm.evaluate(_table(), 10, CFG)


def test_model_beats_volatility_only_on_a_planted_squeeze(planted):
    rec, test = planted
    assert rec["ok"] and not test.empty and rec["best"] in {"logistic", "lgbm", "ensemble"}
    hold = rec["models"][rec["best"]]["hold"]
    vol = rec["baselines"]["volatility"]["hold"]
    assert hold["weeks"] >= 20 and hold["verdict"] == "above luck"
    assert hold["hit_rate"] > vol["hit_rate"] + 0.1 and hold["net_mean"] > vol["net_mean"]
    assert vol["verdict"] != "above luck"  # volatility alone has nothing to find here
    assert rec["gate"]["passed"], rec["gate"]
    assert rec["held_out_from"] and pd.Timestamp(rec["held_out_from"]) > pd.Timestamp(rec["from"])


def test_noise_stays_inside_the_luck_band_and_fails_the_gate():
    rec, _ = mm.evaluate(_table(kind="noise", seed=9), 10, CFG)
    assert rec["ok"]
    for name in ("logistic", "lgbm", "ensemble"):
        if name in rec["models"]:
            assert rec["models"][name]["hold"]["verdict"] != "above luck"
    assert not rec["gate"]["passed"]


def test_when_volatility_is_the_whole_story_the_gate_does_not_pass():
    rec, _ = mm.evaluate(_table(kind="volat", seed=4), 10, CFG)
    assert rec["ok"]
    g = rec["gate"]
    vol_check = next(c for c in g["checks"] if "volatility" in c["name"])
    assert not vol_check["ok"] or not g["passed"]  # a plain top-volatility pick does as well: no pass


def test_model_is_chosen_on_the_development_months_not_the_held_out_ones(planted):
    rec, _ = planted
    names = ["logistic", "lgbm", "ensemble"]
    dev = {n: rec["models"][n]["dev"]["net_mean"] for n in names if n in rec["models"]}
    assert rec["best"] == max(dev, key=dev.get)


def test_locked_entries_count_as_no_trade_and_are_reported():
    rec, test = mm.evaluate(_table(locked=0.2, seed=6), 10, CFG)
    assert rec["locked_skipped"] > 0 and rec["locked_skipped"] == int(test["locked_entry"].sum())
    assert (test.loc[test["locked_entry"], "net"] == 0).all() and (test.loc[test["locked_entry"], "hit"] == 0).all()


def test_walk_forward_trains_only_on_sessions_whose_outcome_was_known():
    t = _table(weeks=120, n=60, seed=2)
    _test, folds = pool_eval.walk_forward(t, {"logistic": lambda: pool_eval.Logit()}, 12, cols=mm.INPUT_COLS, horizon=3,
                                         min_train_days=40, max_rows=100_000)  # fmt: skip
    days = pd.DatetimeIndex(sorted(t["as_of"].unique()))
    assert folds
    for f in folds:
        first = days[days.to_period("M").astype(str) == f["month"]][0]
        i = days.get_loc(first)
        assert f["train_days"] == i - 3  # cutoff = first - gap - 1, so the training days are 0..cutoff
        assert f["train_days"] + 3 <= i


def test_calibrated_chances_of_the_logistic_model(planted):
    rec, _ = planted
    bins = rec["calibration"]["bins"]
    assert len(bins) >= 5 and bins[-1]["hit"] > bins[0]["hit"]
    assert all(abs(b["p"] - b["hit"]) < 0.2 for b in bins)


# ----------------------------------------------------------------------------- the stored run, the shadow, the lane


@pytest.fixture
def stored(conn, monkeypatch):
    """A planted mover_daily table in the database (one session a week), as `mover-features` would have written it."""
    monkeypatch.setattr(mm, "STEP", 1)
    t = _table(weeks=160, n=80, seed=5)
    # the planted label as the stored columns: touch / trade for the 10-session recipe
    t["touch10_10"] = np.where(t["hit"] == 1, 1.0, -1.0)
    t["trade10_10"] = t["net"] + 0.0035
    for c in mf.ALL_COLS:
        if c not in t:
            t[c] = np.nan
    t["price"] = 100.0
    t["eligible"] = 1.0
    t["hist_n"] = 400.0
    t["next_locked"] = 0.0
    t["instrument_id"] = t["symbol"].str[1:].astype(int) + 1
    last = t["as_of"].max()
    t.loc[t["as_of"] > last - pd.Timedelta(weeks=3), ["touch10_10", "trade10_10"]] = np.nan  # the future is not known yet
    # real instruments for the paper shadow
    for s in t["symbol"].unique():
        conn.execute("INSERT INTO instruments (market, symbol, series, currency, asset_type) VALUES ('IN', %s, 'EQ', 'INR', 'Stock') "
                     "ON CONFLICT DO NOTHING", (s,))  # fmt: skip
    conn.commit()
    ids = dict(conn.execute("SELECT symbol, id FROM instruments WHERE market = 'IN'").fetchall())
    t["instrument_id"] = t["symbol"].map(ids).astype(int)
    mf._store(conn, "IN", t.rename(columns={"close": "close"})[["as_of", "symbol", "instrument_id", "close", *mf.ALL_COLS]])
    conn.commit()
    return t, last


def test_run_stores_the_record_picks_and_an_experimental_status(stored, conn):
    _t, last = stored
    now = dt.datetime.combine(last.date(), dt.time(12), tzinfo=dt.UTC)
    r = mm.run(conn, "IN", 10, now=now)
    assert r["ok"], r
    row = conn.execute("SELECT recipe, status, picks, gate, walk FROM mover_model_runs WHERE market = 'IN'").fetchone()
    assert row[0] == "mover_in_10" and row[1] in ("experimental", "passed_gate")
    assert len(row[2]) >= 5 and {"symbol", "p", "why"} <= set(row[2][0]) and row[2][0]["pct"] >= row[2][4]["pct"]
    assert row[3] is not None and row[4]["ok"]
    # approval is a config switch the study never flips (the owner switched the four recipes on, 31 Oct 2026)
    assert mm.approved(CFG, "mover_in_10") is True
    # signals for `jineeei baskets`
    n = conn.execute("SELECT count(*) FROM signals_daily WHERE market = 'IN' AND signal = 'mover_in_10'").fetchone()[0]
    assert n > 0


def test_every_run_makes_a_paper_shadow_with_a_random_control(stored, conn):
    _t, last = stored
    now = dt.datetime.combine(last.date(), dt.time(12), tzinfo=dt.UTC)
    r = mm.run(conn, "IN", 10, now=now)
    assert r["ok"]
    assert r["shadow"].get("created") is True or r["shadow"].get("added", 0) > 0, r["shadow"]
    b = conn.execute("SELECT list_key, label, target, stop, horizon, source FROM paper_batches WHERE market = 'IN' "
                     "AND list_key LIKE 'lane-mover_in_10%'").fetchone()  # fmt: skip
    assert b and abs(b[2] - 0.10) < 1e-6 and abs(b[3] - 0.04) < 1e-6 and b[4] == 10 and b[5] == "lane"
    kinds = dict(conn.execute("SELECT kind, count(*) FROM paper_picks WHERE market = 'IN' AND list_key = %s GROUP BY kind", (b[0],)).fetchall())
    assert kinds.get("algo") == 5 and kinds.get("control") == 5
    # a second run on the same day adds nothing new and does not fail
    again = mm.run(conn, "IN", 10, now=now)
    assert again["ok"]


def test_lane_stays_out_of_the_top_ten_and_is_labelled_experimental(stored, conn):
    from jineeei.web import services

    _t, last = stored
    now = dt.datetime.combine(last.date(), dt.time(12), tzinfo=dt.UTC)
    before = pool_eval.recommended_top(conn, "IN")
    assert services.lanes_view(conn, "IN")[0]["status"] == "not_run"
    r = mm.run(conn, "IN", 10, now=now)
    assert r["ok"]
    assert pool_eval.recommended_top(conn, "IN") == before  # the page, Trades and Telegram read this: the lane is not in it
    lane = services.lanes_view(conn, "IN")[0]
    assert lane["key"] == "rally" and lane["title"] == "Before the rally"
    assert lane["approved"] is True and lane["status"] in ("experimental", "approved")  # the switch is on, the gate decides
    assert len(lane["picks"]) == CFG["top_k"] and lane["shadow"]["lists"] >= 1 and lane["gate"]["checks"]
    assert {"p", "why", "timing", "evaluation"} <= set(lane["picks"][0])
    # only the owner's switch in config can make it "approved", and then only if the gate passed
    assert mm.approved(CFG | {"approved": {"mover_in_10": True}}, "mover_in_10") is True


def test_ensemble_chance_is_a_probability_not_the_average_rank(stored, conn):
    """With the ensemble as the best model the stocks are ranked by its average rank (0..1, near 1 at the top), but the
    chance shown must be the models' mean probability: a 96% 'chance of +10%' was only a rank (owner's screenshot, 31 Oct)."""
    _t, _last = stored
    table = mm.load_table(conn, "IN", 10, 4, step=1)
    facts = mm.factories(CFG)
    _as_of, picks, day = mm.score_latest(conn, "IN", table, facts, "ensemble", n=5)
    assert picks and all(0 < p["p"] < 0.9 for p in picks)
    base = float(table["hit"].mean())
    assert picks[0]["p"] < 0.5 + base  # a real chance on a planted edge, never the rank near 1
    assert abs(picks[0]["p"] - np.mean(list(picks[0]["p_models"].values()))) < 1e-9
    assert picks[0]["pct"] >= 0.9  # still near the top of the day's universe
    assert day["ensemble"].max() > 0.9  # which is what the old number was


def test_every_scoring_stores_the_evaluator_marks_of_its_picks(stored, conn, monkeypatch):
    """The page shows the latest stored mark per stock; only the pool's own run wrote marks, so the movers' were from 17 Nov."""
    from jineeei.research import evaluator

    seen = {}

    def fake(conn_, market, symbols, as_of=None, hold=None, pool_info=None, run=None):
        seen.update(symbols=list(symbols), as_of=as_of, hold=hold, ctx={s: i["context"] for s, i in pool_info.items()})
        return [{"symbol": s, "as_of": as_of, "hold": hold, "verdict": "amber", "mark": 55.0, "n_red": 0, "n_amber": 1, "n_support": 0, "n_unknown": 0, "checks": []}
                for s in symbols]  # fmt: skip

    monkeypatch.setattr(evaluator, "evaluate", fake)
    _t, last = stored
    r = mm.run(conn, "IN", 10, now=dt.datetime.combine(last.date(), dt.time(12), tzinfo=dt.UTC))
    assert r["ok"] and r["evaluated"]["ok"] and r["evaluated"]["stocks"] == len(seen["symbols"]) >= 5
    assert seen["hold"] == 10 and set(seen["ctx"].values()) == {"movers"} and isinstance(seen["as_of"], dt.date)
    got = conn.execute("SELECT count(*), min(context), min(as_of) FROM evaluations WHERE market = 'IN' AND context = 'movers'").fetchone()
    assert got[0] == len(seen["symbols"]) and got[1] == "movers"
    assert mm.evaluate_picks(conn, "IN", [], last.date(), 10) == {"ok": True, "stocks": 0}


def test_a_failing_evaluation_never_loses_the_run(stored, conn, monkeypatch):
    from jineeei.research import evaluator

    monkeypatch.setattr(evaluator, "evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    _t, last = stored
    r = mm.run(conn, "IN", 10, now=dt.datetime.combine(last.date(), dt.time(12), tzinfo=dt.UTC))
    assert r["ok"] and r["evaluated"]["ok"] is False and "boom" in r["evaluated"]["reason"]
    assert conn.execute("SELECT count(*) FROM mover_model_runs WHERE market = 'IN'").fetchone()[0] == 1


def test_process_runs_the_daily_movers_step_after_the_pool(monkeypatch):
    import inspect

    from jineeei import cli

    src = inspect.getsource(cli._process)
    assert src.index("_pool_nightly(m)") < src.index("_movers_nightly(m)") < src.index('"trades"')
    ran = []
    monkeypatch.setattr(cli, "_own_process", lambda name, fn, args, argv: ran.append((name, argv)) or 0)
    assert cli._movers_nightly("US") == 0
    assert [n for n, _ in ran] == ["mover-features US", "mover-model US"]
    assert ran[1][1] == ["mover-model", "--market", "US", "--horizon", "10,5"]
