"""Exit engine v0: each rule on planted price paths, priority order, partial sizing, holdings, tax hold,
point in time, and the replay used by the plan shadow and the Exit study. Pure functions: no database."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import exits

CFG = exits.load_config()
HIST = 70  # quiet sessions before the entry so ATR and the monthly range are known


def bars(path, vols=None, ranges=None, hist=HIST, base=100.0):
    """A quiet history around `base`, then `path` (closes). Open = previous close; high/low are +-1% unless
    `ranges[k] = (high, low)` is given for path day k. Volume 1e6 unless `vols[k]` says otherwise."""
    rng = np.random.default_rng(1)
    h = base * (1 + 0.004 * np.sin(np.arange(hist)) + rng.normal(0, 0.0005, hist))
    closes = np.concatenate([h, np.asarray(path, float)])
    opens = np.concatenate([[closes[0]], closes[:-1]])
    high, low = closes * 1.01, closes * 0.99
    vol = np.full(len(closes), 1e6)
    for k, (hi, lo) in (ranges or {}).items():
        high[hist + k], low[hist + k] = hi, lo
    for k, v in (vols or {}).items():
        vol[hist + k] = v
    idx = pd.bdate_range("2026-01-05", periods=len(closes))
    return pd.DataFrame(
        {"open": opens, "high": high, "low": low, "close": closes, "volume": vol}, index=idx
    )


def run(path, market="IN", qty=50.0, ctx=None, entry=100.0, cfg=None, **kw):
    """Walk the evenings of `path`, applying the engine like the app does. Returns the list of advices."""
    cfg = cfg or CFG
    ind = exits.indicators(bars(path, **kw), cfg)
    sig = HIST - 1
    pos = exits.Position(
        entry=entry,
        start_i=HIST,
        qty=qty,
        levels=exits.make_levels(ind, sig, entry, cfg),
        market=market,
    )
    out = []
    for i in range(HIST, len(ind)):
        c = ctx(i - HIST) if callable(ctx) else ctx
        a = exits.evaluate(ind, i, pos, c, cfg)
        out.append(a)
        exits.mark_advised(pos, a)
        if a and a["action"] == "sell":
            pos.qty = max(0.0, pos.qty - a["qty"])
    return out, ind, pos


def test_config_is_versioned_and_levels_follow_the_spec():
    assert CFG["version"] == 1
    ind = exits.indicators(bars([100.0]), CFG)
    lv = exits.make_levels(ind, HIST - 1, 100.0, CFG)
    # +-1% high/low gives a ~2% ATR, so 2 x atr% is under the 5% floor; a quiet month is under the 8% floor
    assert lv["stop"] == pytest.approx(95.0)
    assert lv["t1"] == pytest.approx(108.0)
    assert lv["disaster"] == pytest.approx(90.0)
    wild = bars([100.0], ranges={})
    wild[["high", "low"]] = wild[["close"]].to_numpy() * [
        1.06,
        0.94,
    ]  # 12% range: stop clamps at 8%
    lv = exits.make_levels(exits.indicators(wild, CFG), HIST - 1, 100.0, CFG)
    assert lv["stop"] == pytest.approx(92.0)


def test_stop_sells_everything():
    out, _, _ = run([99, 98, 96, 94.5])
    assert [a for a in out[:3] if a] == []
    assert out[3]["rule"] == "stop" and out[3]["frac"] == 1 and out[3]["qty"] == 50
    assert out[3]["version"] == 1 and "under the stop" in out[3]["reason"]


def test_first_target_sells_half_then_the_stop_moves_to_breakeven():
    out, ind, _pos = run([102, 105, 108.5, 104.5, 99.8])
    t1 = out[2]
    assert t1["rule"] == "t1" and t1["qty"] == 25 and t1["frac"] == 0.5
    assert t1["state"]["t1_hit"]
    assert out[3] is None  # 104.5 is over the breakeven stop (100) and the trail (~103): hold
    assert out[4]["rule"] == "stop" and "breakeven" in out[4]["reason"] and out[4]["qty"] == 25
    st = exits.state(
        ind,
        HIST + 3,
        exits.Position(100.0, HIST, 25, exits.make_levels(ind, HIST - 1, 100.0, CFG)),
        CFG,
    )
    assert st["stop"] == 100.0 and st["trail"] is not None


def test_trail_only_rises_and_sells_the_rest_after_t1():
    path = [102, 108.5, 111, 113, 114, 112, 107, 106]
    ind = exits.indicators(bars(path), CFG)
    series = exits._trail_series(ind, HIST, len(ind) - 1, 2.5)
    assert np.all(
        np.diff(series[~np.isnan(series)]) >= -1e-12
    )  # never moves down although the price does
    out, _, _ = run(path)
    assert out[1]["rule"] == "t1"
    fired = [a for a in out if a and a["rule"] == "trail"]
    assert fired and fired[0]["frac"] == 1 and fired[0]["qty"] == 25
    assert "trailing stop" in fired[0]["reason"]
    no_t1 = run([100.5, 100.8, 101, 100.9, 100.2, 99.9], ctx=None)[0]
    assert not any(a and a["rule"] == "trail" for a in no_t1)  # no trail before T1


def test_exhaustion_fires_once_and_beats_the_first_target():
    # a +16% blow-off day: 4x volume, closing in the bottom third of its range
    path = [101, 116]
    out, _, _ = run(path, vols={1: 4e6}, ranges={1: (121.0, 115.5)})
    assert out[1]["rule"] == "exhaustion" and out[1]["frac"] == 0.5 and out[1]["qty"] == 25
    # a second identical day does not fire exhaustion again (the first target takes its turn)
    out, _, _ = run(
        [101, 116, 117], vols={1: 4e6, 2: 4e6}, ranges={1: (121.0, 115.5), 2: (122.0, 116.5)}, qty=1000.0  # big enough to split at T1
    )
    assert [a["rule"] for a in out[1:]] == ["exhaustion", "t1"]
    # under +15% the same volume does nothing special
    out, _, _ = run([101, 112], vols={1: 4e6}, ranges={1: (115.0, 111.5)})
    assert out[1]["rule"] == "t1"
    # RSI route: a long relentless climb to +15% with ordinary volume
    climb = list(np.linspace(100.5, 116, 14))
    out, _, _ = run(climb)
    assert any(a and a["rule"] == "exhaustion" for a in out)


def test_dead_money_after_ten_sessions():
    out, _, _ = run([101] * 10)
    assert [a for a in out[:9] if a] == []
    assert out[9]["rule"] == "dead_money" and out[9]["frac"] == 1 and "Day 10" in out[9]["reason"]
    out, _, _ = run([104] * 12)  # +4% is not dead money
    assert not any(a and a["rule"] == "dead_money" for a in out)


def test_max_hold_only_when_the_first_target_was_never_hit():
    out, _, _ = run([105] * 41)
    assert out[38] is None
    assert out[39]["rule"] == "max_hold" and out[39]["state"]["day"] == 40
    # T1 was hit at some point: the trail rules instead of the clock
    path = [105] * 3 + [108.5] + [109] * 40
    out, _, _ = run(path)
    assert not any(a and a["rule"] == "max_hold" for a in out)


def results_ctx(day, supported=False):
    # results are announced for the session of path day `day`
    d = pd.Timestamp("2026-01-05") + pd.offsets.BDay(HIST + day)
    return lambda k: {"results_dates": [d], "results_supported": supported}


def test_results_soon_sells_unless_supported():
    out, _, _ = run([101, 101.5, 102, 102.5], ctx=results_ctx(3))
    assert out[0] is None  # three sessions away: not yet
    assert out[1]["rule"] == "results" and out[1]["qty"] == 50  # D+2
    sup, _, _ = run([101, 101.5], ctx=results_ctx(2, supported=True))
    assert (
        sup[0]["action"] == "hold" and sup[0]["rule"] == "results_supported" and sup[0]["warning"]
    )
    # a supported stock still obeys the stop
    stopped, _, _ = run([101, 94], ctx=results_ctx(2, supported=True))
    assert stopped[1]["rule"] == "stop"
    far, _, _ = run([101, 101.5], ctx=results_ctx(4))
    assert far == [None, None]


def test_priority_order_red_then_stop_then_results_then_trail_then_the_rest():
    both = lambda k: {"verdict": "red", "reason": "going concern doubt"}
    out, _, _ = run([94], ctx=both)  # red AND under the stop: red wins
    assert out[0]["rule"] == "red" and "going concern" in out[0]["reason"]
    shock = run([101], ctx=lambda k: {"news_shock": True})[0]
    assert shock[0]["rule"] == "red" and "news shock" in shock[0]["reason"]
    out, _, _ = run([94], ctx=results_ctx(1))  # stop AND results: stop wins
    assert out[0]["rule"] == "stop"
    # results beat the dead-money clock on day 10
    out, _, _ = run([101] * 10, ctx=results_ctx(11))
    assert out[9]["rule"] == "results"
    # one advice per stock per evening
    out, _, _ = run([94], ctx=lambda k: {"verdict": "red", "news_shock": True})
    assert out[0]["rule"] == "red"


def test_partial_sells_become_full_when_too_small():
    # India: needs value >= 5,000 and 2+ shares
    assert exits.split_qty(0.5, 50, 110, "IN", CFG)[:2] == (25.0, 0.5)
    q, f, note = exits.split_qty(0.5, 1, 6000, "IN", CFG)
    assert (q, f) == (1, 1.0) and "too small" in note
    q, f, note = exits.split_qty(0.5, 30, 100, "IN", CFG)  # value 3,000
    assert (q, f) == (30, 1.0) and note
    assert exits.split_qty(0.5, 51, 110, "IN", CFG)[0] == 25.0  # floor(qty / 2)
    # US: fractional, needs value >= $10
    q, f, note = exits.split_qty(0.5, 0.0731, 110, "US", CFG)  # $8.04
    assert (q, f) == (0.0731, 1.0) and note
    q, f, _ = exits.split_qty(0.5, 0.5, 110, "US", CFG)
    assert q == 0.25 and f == 0.5
    # inside the engine, with small_t1 = "sell" (the old rule): a small T1 hit sells everything and says why
    sell_cfg = {**CFG, "partial": {**CFG["partial"], "small_t1": "sell"}}
    out, _, _ = run([105, 108.5], qty=30, cfg=sell_cfg)
    assert (
        out[1]["rule"] == "t1" and out[1]["frac"] == 1 and "too small to split" in out[1]["reason"]
    )


def test_existing_holding_is_planned_from_the_day_it_was_added():
    # the stock tripled long ago (average price 40); added to the app at ~100
    ind = exits.indicators(bars([100.0, 100.5, 100.2, 99.0]), CFG)
    added = HIST  # the close of path day 0
    pos = exits.holding_position(ind, added, 100, CFG)
    assert pos.entry == pytest.approx(100.0) and pos.start_i == added + 1
    assert pos.levels["stop"] == pytest.approx(95.0, rel=0.01) and pos.levels["t1"] > 107
    # +150% vs the average price does NOT raise "first target" advice
    assert [exits.evaluate(ind, i, pos, None, CFG) for i in range(added + 1, len(ind))] == [
        None,
        None,
        None,
    ]
    # day 1 of the hold is the session after it was added
    assert exits.state(ind, added + 1, pos, CFG)["day"] == 1


def test_tax_hold_only_delays_soft_sells_near_long_term():
    soft = {
        "rule": "t1",
        "action": "sell",
        "qty": 100.0,
        "close": 150.0,
        "reason": "past the first target",
        "frac": 0.5,
    }
    today = dt.date(2026, 10, 28)
    buy = today - dt.timedelta(days=345)  # long-term in 20 days
    r = exits.tax_adjust(soft, buy_date=buy, avg_price=100.0, today=today, cfg=CFG)
    assert r["action"] == "hold" and r["rule"] == "tax_hold" and r["soft_rule"] == "t1"
    assert r["hold_until"] == (buy + dt.timedelta(days=365)).isoformat()
    # gain 5,000: tax 20% = 1,000 vs 12.5% = 625 (no exemption assumed) -> saves 375
    assert r["tax_saving"] == pytest.approx(375.0) and "past the first target" in r["reason"]
    for rule in ("stop", "red", "results", "trail"):
        hard = soft | {"rule": rule}
        assert (
            exits.tax_adjust(hard, buy_date=buy, avg_price=100.0, today=today, cfg=CFG) is hard
        )  # never delayed
    far = today - dt.timedelta(days=200)  # 165 days to go: outside the 30-day window
    assert exits.tax_adjust(soft, buy_date=far, avg_price=100.0, today=today, cfg=CFG) is soft
    old = today - dt.timedelta(days=400)  # already long-term
    assert exits.tax_adjust(soft, buy_date=old, avg_price=100.0, today=today, cfg=CFG) is soft
    assert (
        exits.tax_adjust(soft, buy_date=buy, avg_price=160.0, today=today, cfg=CFG) is soft
    )  # at a loss
    assert (
        exits.tax_adjust(soft, buy_date=None, avg_price=100.0, today=today, cfg=CFG) is soft
    )  # buy date unknown
    assert (
        exits.tax_adjust(soft, buy_date=buy, avg_price=100.0, today=today, cfg=CFG, market="US")
        is soft
    )


def test_advice_never_reads_the_future():
    path = [101, 103, 106, 108.5, 112, 109, 104, 96, 90]
    full = exits.indicators(bars(path), CFG)
    for k in range(len(path)):
        cut = exits.indicators(bars(path[: k + 1]), CFG)
        lv = exits.make_levels(full, HIST - 1, 100.0, CFG)
        pos = exits.Position(100.0, HIST, 50, lv)
        a = exits.evaluate(full, HIST + k, pos, None, CFG)
        b = exits.evaluate(cut, HIST + k, pos, None, CFG)
        assert (a or {}).get("rule") == (b or {}).get("rule")
        assert (a or {}).get("qty") == (b or {}).get("qty")


def test_replay_executes_at_the_next_open_with_costs():
    path = [101, 108.5, 111, 113, 114, 112, 107, 106]
    ind = exits.indicators(bars(path), CFG)
    fees = []

    def cost(side, qty, price, new_day):
        f = 10.0 + (5.0 if new_day and side == "sell" else 0.0)
        fees.append((side, f))
        return f

    r = exits.replay(ind, HIST - 1, CFG, market="IN", capital=5000.0, cost_fn=cost)
    assert r["entry"] == ind["open"].iloc[HIST] and r["qty"] == 50
    first = r["fills"][1]
    assert first["side"] == "sell" and first["rule"] == "t1" and first["qty"] == 25
    assert first["price"] == ind["open"].iloc[first["i"]]  # filled at the open after the advice
    assert r["events"][0]["i"] == first["i"] - 1
    assert r["closed"] and r["fills"][-1]["rule"] == "trail"
    assert r["fees"] == pytest.approx(sum(f for _, f in fees)) and r["ret"] < r["ret_gross"]
    assert ("sell", 15.0) in fees  # the per-sell-day charge is paid on each sell day
    assert r["best_close"] == pytest.approx(114.0)
    # no next bar, or a share that costs more than the capital: nothing to replay
    assert exits.replay(ind, len(ind) - 1, CFG) is None
    assert exits.replay(ind, HIST - 1, CFG, capital=50.0) is None


def test_replay_marks_an_open_position_at_the_last_close():
    ind = exits.indicators(bars([101, 102, 103]), CFG)
    r = exits.replay(ind, HIST - 1, CFG, capital=5000.0)
    assert not r["closed"] and r["open_qty"] == 50 and r["days"] == 3
    assert r["ret_gross"] == pytest.approx(103 / ind["open"].iloc[HIST] - 1, abs=1e-9)
