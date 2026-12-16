"""Stage chip and entry hint: Early / Base / Running / Late / Falling / Rebound on planted paths, the hint comes from the last close only,
and the stage is point in time."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jineeei.research import stage

CFG = stage.load_config()
IDX = pd.bdate_range("2026-08-03", periods=45)


def bars(rets, start=100.0, high_mult=1.0):
    """Daily bars from a list of returns for the last len(rets) days after 30 flat-ish sessions."""
    base = [start * (1 + 0.001 * (-1) ** i) for i in range(45 - len(rets))]
    c = list(base)
    for r in rets:
        c.append(c[-1] * (1 + r))
    c = np.array(c)
    return pd.DataFrame({"trade_date": IDX, "adj_close": c, "close": c, "high": c * high_mult})


def kind(rets, market="IN", **kw):
    return stage.one(bars(rets, **kw), market, CFG)


def test_flat_stock_is_base_and_buy_at_the_open():
    t = kind([0.0] * 10)
    assert t["stage"] == "base" and t["hint"]["action"] == "buy_open"


def test_a_breakout_today_with_a_small_week_is_early():
    t = kind([0.0] * 9 + [0.035])  # a move day and a breakout above the prior 20 closes
    assert t["stage"] == "early" and t["since_trigger"] == 0 and t["hint"]["text"] == "Buy at the open"
    assert kind([0.0] * 8 + [0.035, 0.0])["stage"] == "early"  # yesterday still counts
    assert kind([0.0] * 7 + [0.035, 0.0, 0.0])["stage"] == "base"  # three sessions ago does not


def test_running_is_a_five_day_gain_between_the_thresholds_and_waits_for_a_limit():
    t = kind([0.0] * 5 + [0.06, 0.03, 0.03, -0.02, 0.0])  # +10% over 5 sessions, cooling: RSI(2) not extreme
    assert t["stage"] == "running" and 0.08 < t["ret5"] < 0.15, t
    h = t["hint"]
    assert h["action"] == "wait" and h["limit"] == pytest.approx(round(round(t["close"] * 0.975 / 0.05) * 0.05, 2))
    assert h["valid_sessions"] == 5 and "limit" in h["text"]


def test_late_on_a_big_week():
    t = kind([0.0] * 5 + [0.035] * 5)  # +18.8% in 5 sessions
    assert t["stage"] == "late" and any("5-day return" in w for w in t["why"]) and t["hint"]["action"] == "skip"


def test_late_on_ten_day_return_alone():
    t = kind([0.06] * 4 + [0.0] * 6)  # +26% 10 days ago, flat since: the 5-day return is 0
    assert t["ret10"] > 0.25 and abs(t["ret5"]) < 1e-9 and t["stage"] == "late" and any("10-day" in w for w in t["why"])
    assert kind([0.03] * 4 + [0.0] * 6)["stage"] != "late"  # +12.6% over 10 days is not late


def test_late_on_a_two_day_rsi_spike_once_the_week_is_up():
    steady = kind([0.0] * 5 + [0.02] * 5)  # +10.4% in 5 sessions and RSI(2) ~ 100: overbought
    assert steady["rsi2"] > 90 and steady["stage"] == "late" and any("RSI" in w for w in steady["why"])
    one_day = kind([0.0] * 9 + [0.035])  # a breakout day lifts RSI(2) too, but the week is small: Early
    assert one_day["rsi2"] > 90 and one_day["stage"] == "early"


def test_upper_circuit_close_is_late_in_india_only():
    rets = [0.0] * 9 + [0.05]
    assert kind(rets, "IN")["stage"] == "late" and any("circuit" in w for w in kind(rets, "IN")["why"])
    us = kind(rets, "US")
    assert not us["circuit"] and "circuit" not in " ".join(us["why"])


def test_too_little_history_gives_no_stage():
    assert stage.one(bars([0.0] * 3).tail(8), "IN", CFG) is None


def test_hint_policy_comes_from_config():
    cfg = {**CFG, "hint": {**CFG["hint"], "late": "wait", "running": "skip"}}
    assert stage.hint("late", 200.0, "US", cfg)["limit"] == 195.0 and stage.hint("running", 200.0, "US", cfg)["action"] == "skip"


def test_compact_and_line():
    t = kind([0.0] * 5 + [0.035] * 5)
    c = stage.compact(t)
    assert c["stage"] == "late" and c["action"] == "skip" and "reasons" not in c
    assert stage.line(t).startswith("LATE (") and "Skip" in stage.line(t) and stage.line(None) == ""


# ------------------------------------------------------------------ Falling and Rebound (10 Nov 2026)
DOWN_WEEK = [0.0] * 5 + [-0.08, -0.08, -0.06, 0.035, -0.07]  # a +3.5% day yesterday inside a -26% week (ONTO / AMAT / NBIS ...)
BOUNCE = [0.0] * 5 + [-0.28, 68 / 72 - 1, 66 / 68 - 1, 65 / 66 - 1, 68 / 65 - 1]  # falling; today +4.6% and above its 5-day average


def test_a_move_day_inside_a_falling_week_is_falling_not_early():
    t = kind(DOWN_WEEK)
    assert t["since_move"] == 1 and t["ret5"] < -0.14  # the old rule called this Early: a move day within 2 sessions
    assert t["stage"] == "falling" and t["label"] == "Falling" and "5-day return" in t["why"][0]
    assert t["hint"]["action"] == "knife" and t["hint"]["text"] == "Wait: falling knife" and t["hint"]["limit"] is None


def test_early_needs_a_five_day_return_of_at_least_zero():
    down = [0.0] * 5 + [-0.03, -0.02, -0.01, 0.035, -0.01]  # a move day yesterday, -1.2% on the week, not falling
    t = kind(down)
    assert t["since_move"] == 1 and -0.08 < t["ret5"] < 0 and t["stage"] == "base" and "not a fresh up-move" in t["why"][0]
    assert kind([0.0] * 9 + [0.035])["stage"] == "early"  # a fresh breakout is still Early
    loose = {**CFG, "stage": {**CFG["stage"], "early_min_ret5": -0.05}}  # the floor is config
    assert stage.one(bars(down), "IN", loose)["stage"] == "early"


def test_falling_by_the_five_day_or_the_ten_day_return_with_thresholds_in_config():
    assert kind([0.0] * 5 + [-0.015] * 5)["stage"] == "base"  # -7.3% in 5 sessions: not yet
    assert kind([0.0] * 5 + [-0.02] * 5)["stage"] == "falling"  # -9.6%
    t = kind([-0.05] * 3 + [-0.002] * 7)  # -16% over 10 sessions, almost flat for the last week
    assert t["ret5"] > -0.08 and t["ret10"] <= -0.12 and t["stage"] == "falling" and "10-day" in t["why"][0]
    tight = {**CFG, "stage": {**CFG["stage"], "falling_ret5": -0.05}}
    assert stage.one(bars([0.0] * 5 + [-0.015] * 5), "IN", tight)["stage"] == "falling"
    wide = {**CFG, "stage": {**CFG["stage"], "falling_ret5": -0.5, "falling_ret10": -0.5}}
    assert stage.one(bars(DOWN_WEEK), "IN", wide)["stage"] != "falling"


def test_rebound_is_a_falling_stock_with_an_up_day_or_a_close_back_above_its_average():
    big_day = kind([0.0] * 5 + [-0.06, -0.06, -0.06, -0.04, 0.055])  # still -16% on the week, today +5.5% to the day's high (an upper circuit in India)
    assert big_day["ret5"] < -0.08 and big_day["stage"] == "rebound" and "an up day of +5.5%" in big_day["why"][0]
    back = kind(BOUNCE)
    assert back["ret1"] < 0.05 and back["above_ma5"] > 0 and back["stage"] == "rebound" and "5-day average" in back["why"][0]
    still = kind([0.0] * 5 + [-0.05, -0.05, -0.05, -0.05, -0.01])  # down every day: no bounce yet
    assert still["stage"] == "falling"
    # the up-day size and the average length are config
    cfg = {**CFG, "stage": {**CFG["stage"], "rebound_day_ret": 0.08}}
    assert stage.one(bars([0.0] * 5 + [-0.06, -0.06, -0.06, -0.04, 0.055]), "IN", cfg)["stage"] == "falling"  # +5.5% is no longer an up day, still under its 5-day average
    short = {**CFG, "stage": {**CFG["stage"], "rebound_day_ret": 0.08, "rebound_ma_days": 2}}  # but above its 2-day average
    assert stage.one(bars([0.0] * 5 + [-0.06, -0.06, -0.06, -0.04, 0.055]), "IN", short)["stage"] == "rebound"


def test_a_stock_that_was_falling_at_the_previous_close_and_bounces_is_a_rebound():
    m = {"ret5": 0.01, "ret10": -0.02, "ret1": 0.06, "ret5_prev": -0.12, "ret10_prev": -0.10, "above_ma5": 0.03, "rsi2": 50.0, "circuit": False,
         "since_trigger": 0, "since_breakout": None, "since_move": 0}
    assert stage.classify(m, CFG)[0] == "rebound"
    assert stage.classify(m | {"ret1": 0.01, "above_ma5": -0.01}, CFG)[0] == "early"  # no bounce, and no longer falling: the old logic
    assert stage.classify(m | {"ret5_prev": -0.02}, CFG)[0] == "early"  # it was not falling before either


def test_a_falling_stock_is_never_late_running_or_early_and_a_big_week_is_never_falling():
    for rets in (DOWN_WEEK, BOUNCE, [0.0] * 5 + [-0.02] * 5):
        assert kind(rets)["stage"] in ("falling", "rebound")
    assert kind([0.0] * 5 + [0.035] * 5)["stage"] == "late" and kind([0.0] * 5 + [0.06, 0.03, 0.03, -0.02, 0.0])["stage"] == "running"


def test_the_falling_and_rebound_hints_come_from_config():
    assert stage.hint("rebound", 200.0, "US", CFG)["action"] == "wait" and stage.hint("rebound", 200.0, "US", CFG)["limit"] == 195.0
    for act, expect in (("skip", "skip"), ("buy_open", "buy_open"), ("wait", "wait"), ("knife", "knife")):
        cfg = {**CFG, "hint": {**CFG["hint"], "falling": act}}
        assert stage.hint("falling", 200.0, "US", cfg)["action"] == expect
    # the approved entry rule is named when there is one (E3 and E7 are advice only: no limit is set)
    for variant, word in (("E3", "E3: the close of T+3"), ("E7_50_10", "E7: the half pullback")):
        h = stage.hint("falling", 200.0, "US", {**CFG, "entry_variant": variant})
        assert h["action"] == "knife" and h["limit"] is None and h["text"] == f"Wait: falling knife (approved entry rule {word})"
    assert stage.hint("falling", 200.0, "US", {**CFG, "entry_variant": "E0"})["text"] == "Wait: falling knife"


def test_an_approved_entry_file_names_its_rule_in_the_falling_hint(tmp_path, monkeypatch):
    (tmp_path / "recommended.toml").write_text((stage.CONFIG_DIR / "recommended.toml").read_text())
    (tmp_path / "entry.toml").write_text('approved = true\nversion = "x"\n[IN]\nvariant = "E3"\n')
    monkeypatch.setattr(stage, "CONFIG_DIR", tmp_path)
    cfg = stage.load_config("IN")
    assert cfg["entry_variant"] == "E3" and "entry_plan" not in cfg  # E3 is not a limit plan
    assert "E3" in stage.hint("falling", 100.0, "IN", cfg)["text"]
    assert stage.load_config("US")["entry_variant"] == "E0"


def test_compact_keeps_the_new_stage_and_the_line_says_it():
    t = kind(DOWN_WEEK)
    assert stage.compact(t)["stage"] == "falling" and stage.compact(t)["action"] == "knife"
    assert stage.line(t).startswith("FALLING (") and "falling knife" in stage.line(t)
    assert set(stage.STAGES) == set(stage.LABELS) and {"falling", "rebound"} <= set(stage.STAGES)


# ------------------------------------------------------------------ from the database, point in time
def test_annotate_uses_prices_up_to_the_day_only(conn):
    from jineeei.db import InstrumentCache

    rets_flat = [0.0] * 10
    path = bars(rets_flat)["close"].to_numpy()
    path = np.r_[path, path[-1] * np.cumprod([1.04] * 5)]  # a +21% run in the 5 sessions AFTER the signal day
    days = list(pd.bdate_range("2026-08-03", periods=len(path)))
    iid = InstrumentCache(conn).get("US", "ZZZ", "", currency="USD", asset_type="Stock")
    for d, c in zip(days, path, strict=True):
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, adj_close, volume, turnover, source) "
                     "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'t')", (d.date(), iid, c, c, c, c, c, 1000, c * 1000))  # fmt: skip
    conn.commit()
    signal = days[44].date()
    got = stage.annotate(conn, "US", signal, ["ZZZ", "NOPE"])
    assert set(got) == {"ZZZ"} and got["ZZZ"]["stage"] == "base" and got["ZZZ"]["as_of"] == signal.isoformat()
    later = stage.annotate(conn, "US", days[-1].date(), ["ZZZ"])
    assert later["ZZZ"]["stage"] == "late"  # the same stock after the run
    assert stage.annotate(conn, "US", dt.date(2026, 8, 3), []) == {}
