"""Champion / challenger for the meta model: the gate (approved AND 3 consecutive weekly passes), the shadow (both orders stored every night),
the reorder (pool candidates only, same stocks, sector cap and buy-day filters after), the live head-to-head (live nights only), the revert
proposal (never applied) and the approved recalibration (display only unless approved separately)."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest
from test_observe import (  # noqa: F401
    CFG,
    cfg_with,
    cohort,
    digest,
    put_pool,
    put_run,
    sessions_of,
)
from test_trades import mkt  # noqa: F401

from jineeei import notify
from jineeei.config import CONFIG_DIR
from jineeei.research import observe, observe_stats, pool_eval, verdicts
from jineeei.research import observe_champion as oc

D = dt.date
APPROVED = cfg_with(meta={"approved": True})
TODAY = D(2026, 11, 13)  # a Friday, ISO week 46


def put_analysis(conn, ran_at: dt.datetime, status: str, market="IN", extra=None):
    conn.execute("INSERT INTO observe_analysis (market, ran_at, n_rows, result) VALUES (%s,%s,1,%s::jsonb)", (market, ran_at, json.dumps({"meta": {"status": status}} | (extra or {}))))
    conn.commit()


def weekly(conn, statuses, today=TODAY, market="IN"):
    """One analysis per week, newest last in the list = the current week."""
    for k, st in enumerate(reversed(statuses)):
        put_analysis(conn, dt.datetime.combine(today - dt.timedelta(weeks=k), dt.time(18, 0), tzinfo=dt.UTC), st, market)


# ----------------------------------------------------------------------------- the gate
def test_the_gate_needs_the_approval_and_three_consecutive_weekly_passes(mkt):  # noqa: F811
    weekly(mkt, ["passed"] * 5)
    assert oc.gate(mkt, "IN", CFG, TODAY)["open"] is False and "Not approved" in oc.gate(mkt, "IN", CFG, TODAY)["why"]  # passes alone are not enough
    g = oc.gate(mkt, "IN", APPROVED, TODAY)
    assert g["open"] is True and len(g["weeks"]) == 3 and all(w["status"] == "passed" for w in g["weeks"])


def test_two_passing_weeks_are_not_enough(mkt):  # noqa: F811
    weekly(mkt, ["passed", "passed"])
    g = oc.gate(mkt, "IN", APPROVED, TODAY)
    assert g["open"] is False and "only 2" in g["why"]


def test_a_failed_or_missing_week_closes_the_gate(mkt):  # noqa: F811
    weekly(mkt, ["passed", "failed", "passed", "passed"])  # the middle of the last three failed
    assert oc.gate(mkt, "IN", APPROVED, TODAY)["open"] is False
    weekly(mkt, ["passed", "passed", "passed", "too_few"], market="US")  # the newest verdict is not a pass
    assert oc.gate(mkt, "US", APPROVED, TODAY)["open"] is False


def test_weeks_must_be_consecutive_and_recent(mkt):  # noqa: F811
    for k in (0, 1, 3):  # week 2 is missing
        put_analysis(mkt, dt.datetime.combine(TODAY - dt.timedelta(weeks=k), dt.time(18, 0), tzinfo=dt.UTC), "passed")
    assert "not consecutive" in oc.gate(mkt, "IN", APPROVED, TODAY)["why"]
    weekly(mkt, ["passed"] * 3, market="US", today=TODAY - dt.timedelta(weeks=3))  # three good weeks, but the tracker stopped a month ago
    assert "too old" in oc.gate(mkt, "US", APPROVED, TODAY)["why"] and oc.gate(mkt, "US", APPROVED, TODAY)["open"] is False


def test_the_latest_run_of_a_week_is_that_weeks_verdict_and_the_number_of_weeks_is_a_setting(mkt):  # noqa: F811
    monday = TODAY - dt.timedelta(days=TODAY.weekday())
    put_analysis(mkt, dt.datetime.combine(monday, dt.time(9, 0), tzinfo=dt.UTC), "failed")
    put_analysis(mkt, dt.datetime.combine(monday + dt.timedelta(days=3), dt.time(9, 0), tzinfo=dt.UTC), "passed")  # later the same week: this one counts
    weekly(mkt, ["passed", "passed"], today=TODAY - dt.timedelta(weeks=1))
    assert oc.gate(mkt, "IN", APPROVED, TODAY)["open"] is True
    two = cfg_with(meta={"approved": True}, champion={"consecutive_weeks": 4})
    assert oc.gate(mkt, "IN", two, TODAY)["open"] is False and CFG["champion"]["consecutive_weeks"] == 3


# ----------------------------------------------------------------------------- the reorder
def rows_of(*syms):
    return [{"symbol": s, "rank": i + 1} for i, s in enumerate(syms)]


def test_reorder_moves_only_scored_rows_inside_their_own_slots():
    rows = rows_of("A", "X", "B", "Y", "C")  # A, B, C are pool candidates; X, Y are not
    out = oc.reorder_slots(rows, {"A": 0.1, "B": 0.5, "C": 0.3, "Z": 0.99})  # Z is not in the list: never added
    assert [r["symbol"] for r in out] == ["B", "X", "C", "Y", "A"] and sorted(r["symbol"] for r in out) == sorted(r["symbol"] for r in rows)
    assert [r["symbol"] for r in oc.reorder_slots(rows, {})] == ["A", "X", "B", "Y", "C"]
    assert [r["symbol"] for r in oc.reorder_slots(rows, {"A": 0.2, "B": 0.2, "C": 0.2})] == ["A", "X", "B", "Y", "C"]  # ties keep the old order


def put_night(conn, day, scores, p_means=None, has_model=True, live=False, created=None, old=None, new=None):
    conn.execute(
        "INSERT INTO observe_orders (market, as_of, has_model, live, meta_scores, p_means, old_order, new_order, created_at) VALUES ('IN',%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,%s)",
        (day, has_model, live, json.dumps(scores), json.dumps(p_means or {}), json.dumps(old or []), json.dumps(new or []), created or dt.datetime.combine(day, dt.time(15, 0), tzinfo=dt.UTC)))  # fmt: skip
    conn.commit()


@pytest.fixture
def listed(mkt, monkeypatch):  # noqa: F811
    """A model run: IN001-IN003 are chosen pool stocks (active pool entries), IN004-IN006 come from the whole-universe top."""
    s = sessions_of(mkt)
    day = s[-12]
    put_run(mkt, day, chosen=["IN001", "IN002", "IN003"], top=["IN004", "IN005", "IN006"], at=dt.datetime.combine(day, dt.time(14, 0), tzinfo=dt.UTC))
    for sym in ("IN001", "IN002", "IN003"):
        put_pool(mkt, sym, day)
    mkt.commit()
    monkeypatch.setattr(pool_eval, "diversify_config", lambda: {"enabled": False, "top5_per_sector": 2, "top10_per_sector": 3})
    return mkt, day


def open_gate(conn, monkeypatch):
    weekly(conn, ["passed"] * 3, today=dt.date.today())
    monkeypatch.setattr(observe, "load_config", lambda path=None: APPROVED)


def symbols(conn, **kw):
    r = pool_eval.recommended_top(conn, "IN", 10, timing=False, **kw)
    return [x["symbol"] for x in r["rows"]], r


def test_the_old_order_stays_until_the_gate_opens_and_then_only_pool_candidates_move(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {"IN001": 0.10, "IN002": 0.30, "IN003": 0.60, "IN011": 0.99})  # IN011 is not in the list
    old, r = symbols(conn)
    assert old == ["IN001", "IN002", "IN003", "IN004", "IN005", "IN006"] and r["order"] == "ensemble"  # not approved: nothing changes
    open_gate(conn, monkeypatch)
    new, r = symbols(conn)
    assert new == ["IN003", "IN002", "IN001", "IN004", "IN005", "IN006"] and r["order"] == "meta"  # pool candidates reordered, the others stay put
    assert sorted(new) == sorted(old) and "IN011" not in new  # the same stocks: it never adds one
    assert [x["rank"] for x in r["rows"]] == [1, 2, 3, 4, 5, 6] and r["rows"][0]["order_score"] == 0.60
    assert symbols(conn, champion=False)[0] == old  # the shadow of the old ranking is always available
    monkeypatch.setattr(observe, "load_config", lambda path=None: CFG)
    assert symbols(conn)[0] == old and symbols(conn, champion=True)[0] == new  # the shadow of the new one too, whatever the gate says


def test_a_list_frozen_before_the_scores_were_made_does_not_use_them(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {"IN001": 0.1, "IN002": 0.3, "IN003": 0.6}, created=dt.datetime.combine(day + dt.timedelta(days=1), dt.time(2, 0), tzinfo=dt.UTC))
    open_gate(conn, monkeypatch)
    early = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(1, 0), tzinfo=dt.UTC)
    assert symbols(conn, created_before=early)[0][:3] == ["IN001", "IN002", "IN003"]
    assert symbols(conn)[0][:3] == ["IN003", "IN002", "IN001"]


def test_a_night_without_a_model_keeps_the_old_order(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {}, has_model=False)
    open_gate(conn, monkeypatch)
    assert symbols(conn)[0][:3] == ["IN001", "IN002", "IN003"]


def test_the_sector_cap_still_applies_to_the_reordered_list(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {"IN001": 0.10, "IN002": 0.30, "IN003": 0.60})
    open_gate(conn, monkeypatch)
    monkeypatch.setattr(pool_eval, "diversify_config", lambda: {"enabled": True, "top5_per_sector": 1, "top10_per_sector": 3})
    monkeypatch.setattr(pool_eval.movers, "sectors_map", lambda c, m: {"IN001": "Banks", "IN003": "Banks", "IN002": "Tech", "IN004": "Oil", "IN005": "Oil", "IN006": "Auto"})
    got, r = symbols(conn)
    assert got[0] == "IN003" and got.index("IN001") > got.index("IN002")  # IN003 leads; its sector-mate IN001 is pushed down by the cap, not by the meta model
    assert next(x for x in r["rows"] if x["symbol"] == "IN001")["skip_reason"] == "sector cap"


def test_a_failure_in_the_reorder_leaves_the_old_order(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {"IN001": 0.1, "IN002": 0.3, "IN003": 0.6})
    open_gate(conn, monkeypatch)
    monkeypatch.setattr(oc, "reorder_slots", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert symbols(conn)[0][:3] == ["IN001", "IN002", "IN003"]


# ----------------------------------------------------------------------------- the nightly shadow
def put_done(conn, symbol, day, win, ret5, in_pool=True):
    row = {"symbol": symbol, "close": 100.0, "sources": ["algo:x"], "lanes": [], "scores": {}, "p_mean": 0.3, "ensemble_pct": 0.9, "agree": 3, "voters": 3, "top_rank": None,
           "stage": None, "ret5": ret5, "eval_verdict": None, "eval_mark": None, "eval_flags": [], "sector": None, "vol20": 0.03, "days_to_results": None,
           "features": {"ret5": ret5, "ensemble_pct": 0.9, "vol20": 0.03, "src_algo": 1.0}}  # fmt: skip
    observe._insert(conn, "IN", day, "cohort", "history", "pool", row, in_pool, False)
    conn.execute("UPDATE observation_cohorts SET status = 'complete', win = %s WHERE market = 'IN' AND symbol = %s AND entry_day = %s", (win, symbol, day))
    conn.commit()


def seed_history(conn, n=60):
    rng = np.random.default_rng(4)
    s = sessions_of(conn)
    for k in range(n):
        for j in range(4):
            ret5 = float(rng.normal(0.02, 0.08))
            put_done(conn, f"IN{20 + j:03d}", s[-200 + k * 2], int(rng.random() < (0.7 if ret5 < 0 else 0.15)), ret5)


def test_every_night_stores_both_orders_and_the_meta_scores(listed, monkeypatch):
    conn, day = listed
    seed_history(conn)
    cfg = cfg_with(meta={"min_rows": 50})
    r = oc.nightly(conn, "IN", cfg)
    assert r["stored"] and r["scored"] == 3 and r["candidates"] == 3 and r["live"] is False  # shadow: the gate is closed
    row = conn.execute("SELECT has_model, live, meta_scores, p_means, old_order, new_order, status FROM observe_orders WHERE market = 'IN' AND as_of = %s", (day,)).fetchone()
    assert row[0] is True and row[1] is False and set(row[2]) == {"IN001", "IN002", "IN003"} and all(0 < v < 1 for v in row[2].values())  # pool candidates only
    assert [e["symbol"] for e in row[4]] == ["IN001", "IN002", "IN003", "IN004", "IN005", "IN006"]  # the old order
    assert sorted(e["symbol"] for e in row[5]) == sorted(e["symbol"] for e in row[4]) and row[6] == "open"  # the same stocks in the meta order
    assert [e["symbol"] for e in row[5]] == [s for s, _ in sorted(((x, row[2].get(x, -1)) for x in ("IN001", "IN002", "IN003")), key=lambda t: -t[1])] + ["IN004", "IN005", "IN006"]
    assert oc.nightly(conn, "IN", cfg)["stored"] and conn.execute("SELECT count(*) FROM observe_orders").fetchone()[0] == 1  # a second run replaces the night's row
    assert pool_eval.recommended_top(conn, "IN", 10, timing=False)["order"] == "ensemble"  # and stored scores alone change nothing


def test_the_night_is_live_only_when_the_gate_is_open(listed, monkeypatch):
    conn, _ = listed
    seed_history(conn)
    open_gate(conn, monkeypatch)
    cfg = cfg_with(meta={"min_rows": 50, "approved": True})
    r = oc.nightly(conn, "IN", cfg)
    assert r["live"] is True and conn.execute("SELECT live FROM observe_orders").fetchone()[0] is True
    assert pool_eval.recommended_top(conn, "IN", 10, timing=False)["order"] == "meta"


def test_without_enough_history_both_orders_are_the_old_one(listed):
    conn, _ = listed
    r = oc.nightly(conn, "IN", CFG)  # no completed pool rows at all
    assert r["stored"] and r["scored"] == 0 and r["differs"] is False
    row = conn.execute("SELECT has_model, meta_scores, old_order, new_order FROM observe_orders").fetchone()
    assert row[0] is False and row[1] == {} and row[2] == row[3] and len(row[2]) == 6


def test_outcomes_of_both_orders_are_stored_once_ten_sessions_have_passed(mkt):  # noqa: F811
    s = sessions_of(mkt)
    old, new = rows_of("IN005", "IN006", "IN007"), rows_of("IN007", "IN006", "IN005")
    put_night(mkt, s[-30], {"IN005": 0.1}, old=old, new=new, live=True)
    put_night(mkt, s[-4], {"IN005": 0.1}, old=old, new=new, live=True)
    r = oc.update_outcomes(mkt, "IN", CFG, today=s[-1])
    assert r == {"open": 2, "complete": 1}
    done = mkt.execute("SELECT status, outcomes FROM observe_orders WHERE as_of = %s", (s[-30],)).fetchone()
    assert done[0] == "complete" and set(done[1]) == {"IN005", "IN006", "IN007"} and all(set(v) == {"win", "best_gain", "worst_drop", "ret_d10", "ret10"} for v in done[1].values())
    assert mkt.execute("SELECT status, outcomes FROM observe_orders WHERE as_of = %s", (s[-4],)).fetchone() == ("open", None)  # still running
    assert oc.update_outcomes(mkt, "IN", CFG, today=s[-1]) == {"open": 1, "complete": 0}


# ----------------------------------------------------------------------------- the live head-to-head
def put_pair(conn, day, n, new_win, old_win, live=True, k=5):
    """One night whose old and new orders hold different stocks (all fresh): outcomes with the given win shares."""
    old = [f"O{n}{i}" for i in range(k)]
    new = [f"N{n}{i}" for i in range(k)]
    out = {s: {"win": int(i < round(old_win * k)), "best_gain": 0.05, "worst_drop": -0.04, "ret_d10": 0.01} for i, s in enumerate(old)}
    out |= {s: {"win": int(i < round(new_win * k)), "best_gain": 0.08, "worst_drop": -0.03, "ret_d10": 0.03} for i, s in enumerate(new)}
    conn.execute(
        "INSERT INTO observe_orders (market, as_of, has_model, live, old_order, new_order, status, outcomes) VALUES ('IN',%s,TRUE,%s,%s::jsonb,%s::jsonb,'complete',%s::jsonb)",
        (day, live, json.dumps(rows_of(*old)), json.dumps(rows_of(*new)), json.dumps(out)))  # fmt: skip


def nights(start, n):
    return [d for d in (start + dt.timedelta(days=i) for i in range(n * 2)) if d.weekday() < 5][:n]


def test_the_head_to_head_counts_live_nights_after_the_approval_date_only(mkt):  # noqa: F811
    days = nights(D(2026, 8, 3), 40)
    for d in days[:10]:
        put_pair(mkt, d, d.toordinal(), new_win=1.0, old_win=0.0, live=False)  # shadow nights: the new order was not in force
    for d in days[10:40]:
        put_pair(mkt, d, d.toordinal(), new_win=0.6, old_win=0.4, live=True)
    mkt.commit()
    h = oc.head_to_head(mkt, "IN", cfg_with(meta={"approved_on": ""}))
    assert h["days"] == 30 and h["live_nights"] == 30  # the ten shadow nights are not counted, however good they looked
    assert h["new"]["win"] == pytest.approx(0.6) and h["old"]["win"] == pytest.approx(0.4) and h["diff"]["win"] == pytest.approx(0.2)
    assert h["new_better_share"]["win"] > 0.99 and h["status"] == "ahead"
    later = oc.head_to_head(mkt, "IN", cfg_with(meta={"approved_on": str(days[25])}))
    assert later["days"] == 15 and later["since"] == str(days[25]) and later["status"] == "too_few"  # before the approval date does not count


def test_each_stock_is_counted_once_while_its_window_is_open(mkt):  # noqa: F811
    days = nights(D(2026, 8, 3), 25)
    for i, d in enumerate(days):  # the same five stocks lead both orders every night: one fresh pick set per 10 sessions
        out = {f"S{j}": {"win": 1, "best_gain": 0.1, "worst_drop": -0.01, "ret_d10": 0.05} for j in range(5)}
        mkt.execute("INSERT INTO observe_orders (market, as_of, has_model, live, old_order, new_order, status, outcomes) VALUES ('IN',%s,TRUE,TRUE,%s::jsonb,%s::jsonb,'complete',%s::jsonb)",
                    (d, json.dumps(rows_of(*out)), json.dumps(rows_of(*out)), json.dumps(out)))  # fmt: skip
    mkt.commit()
    h = oc.head_to_head(mkt, "IN", CFG)
    assert h["live_nights"] == 25 and h["days"] == 3  # nights 1, 11 and 21 are the only ones with a fresh pick


def test_the_baseline_is_random_stocks_on_the_same_nights(mkt):  # noqa: F811
    days = nights(D(2026, 8, 3), 22)
    for d in days:
        put_pair(mkt, d, d.toordinal(), 0.6, 0.4)
        for k in range(3):
            row = {"symbol": f"B{k}", "close": 1.0, "sources": [], "lanes": [], "scores": {}, "p_mean": None, "ensemble_pct": None, "agree": None, "voters": None, "top_rank": None,
                   "stage": None, "ret5": None, "eval_verdict": None, "eval_mark": None, "eval_flags": [], "sector": None, "vol20": None, "days_to_results": None, "features": {}}  # fmt: skip
            observe._insert(mkt, "IN", d, "baseline", "live", "baseline", row, False, False)
            mkt.execute("UPDATE observation_cohorts SET status = 'complete', win = %s, ret_d10 = 0.0, worst_drop = -0.06 WHERE symbol = %s AND entry_day = %s AND kind = 'baseline'", (int(k == 0), f"B{k}", d))
    mkt.commit()
    h = oc.head_to_head(mkt, "IN", CFG)
    assert h["baseline"]["days"] == 22 and h["baseline"]["win"] == pytest.approx(1 / 3) and h["baseline"]["worst_drop"] == pytest.approx(-0.06)


# ----------------------------------------------------------------------------- revert: proposed, never applied
def trailing(conn, n=25):
    for d in nights(D(2026, 8, 3), n):
        put_pair(conn, d, d.toordinal(), new_win=0.2, old_win=0.6)
    conn.commit()


def test_a_revert_is_proposed_only_after_enough_live_days_and_only_when_the_new_order_trails_by_the_margin(mkt):  # noqa: F811
    trailing(mkt, 12)
    short = oc.head_to_head(mkt, "IN", CFG)
    assert short["days"] == 12 and short["status"] == "too_few"  # trails badly, but 12 days is not 20
    for d in nights(D(2026, 9, 21), 12):
        put_pair(mkt, d, d.toordinal(), new_win=0.2, old_win=0.6)
    mkt.commit()
    h = oc.head_to_head(mkt, "IN", CFG)
    assert h["days"] == 24 and h["status"] == "revert_proposed" and h["old_better_share"]["win"] >= CFG["champion"]["confidence"] and "Not applied" in h["why"]
    assert oc.revert_status({"days": 30, "diff": {"win": -0.01}, "old_better_share": {"win": 0.95}, "new_better_share": {"win": 0.05}}, CFG)["status"] == "level"  # trails, but under the margin
    assert oc.revert_status({"days": 30, "diff": {"win": -0.05}, "old_better_share": {"win": 0.6}, "new_better_share": {"win": 0.4}}, CFG)["status"] == "level"  # not confident


def test_a_proposed_revert_changes_nothing_by_itself(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {"IN001": 0.1, "IN002": 0.3, "IN003": 0.6})
    open_gate(conn, monkeypatch)
    trailing(conn, 25)
    before_cfg = digest(CONFIG_DIR)
    sent = []
    monkeypatch.setattr(notify, "send", lambda text: sent.append(text) or True)
    h = oc.head_to_head(conn, "IN", APPROVED)
    assert h["status"] == "revert_proposed"
    assert oc.alert_if_needed(conn, "IN", APPROVED, h) is True and len(sent) == 1 and "Not applied" in sent[0] and "trailing" in sent[0]
    assert symbols(conn)[0][:3] == ["IN003", "IN002", "IN001"]  # the meta order is STILL in force: only the owner turns it off
    assert oc.gate(conn, "IN", APPROVED)["open"] is True and digest(CONFIG_DIR) == before_cfg  # no config file written
    assert observe.load_config()["meta"]["approved"] is True and CFG["meta"]["approved"] is False
    rows = verdicts.rows_observe("IN", {"n_rows": 5, "calibration": {}, "meta": {}, "champion": {"gate": oc.gate(conn, "IN", APPROVED), "head2head": h}, "stages": {}, "widths": {}})
    ch = next(r for r in rows if r["lane"] == "observe:champion")
    assert ch["verdict"] == "below" and "not applied" in ch["changed"] and "approved = false" in ch["changed"] and "Not applied" in ch["headline"]


def test_the_telegram_alert_goes_out_once_a_week_and_can_be_switched_off(mkt, monkeypatch):  # noqa: F811
    trailing(mkt, 25)
    sent = []
    monkeypatch.setattr(notify, "send", lambda text: sent.append(text) or True)
    assert oc.alert_if_needed(mkt, "IN", CFG) is True and oc.alert_if_needed(mkt, "IN", CFG) is False and len(sent) == 1  # not again the next night
    mkt.execute("UPDATE observe_alerts SET sent_at = now() - interval '8 days'")
    assert oc.alert_if_needed(mkt, "IN", CFG) is True and len(sent) == 2
    assert oc.alert_if_needed(mkt, "IN", cfg_with(champion={"alert": False})) is False and len(sent) == 2
    monkeypatch.setattr(notify, "send", lambda text: False)  # Telegram down: nothing recorded, tried again tomorrow
    mkt.execute("DELETE FROM observe_alerts")
    assert oc.alert_if_needed(mkt, "IN", CFG) is False and mkt.execute("SELECT count(*) FROM observe_alerts").fetchone()[0] == 0


def test_no_alert_and_a_quiet_verdict_row_when_the_new_order_is_fine(mkt, monkeypatch):  # noqa: F811
    for d in nights(D(2026, 8, 3), 25):
        put_pair(mkt, d, d.toordinal(), 0.6, 0.6)
    mkt.commit()
    sent = []
    monkeypatch.setattr(notify, "send", lambda text: sent.append(text) or True)
    h = oc.head_to_head(mkt, "IN", CFG)
    assert h["status"] == "level" and oc.alert_if_needed(mkt, "IN", CFG, h) is False and not sent
    assert verdicts._champion_row({"gate": {"open": True}, "head2head": h})["verdict"] == "inside"
    assert verdicts._champion_row(None)["verdict"] == "too_few"


# ----------------------------------------------------------------------------- the approved recalibration: display only
MAP = {"calibration": {"status": "proposal", "proposal": {"map": [[0.0, 0.0], [1.0, 0.5]]}}}


def test_an_approved_recalibration_changes_the_shown_chance_and_never_the_order(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {}, p_means={"IN001": 0.10, "IN002": 0.30, "IN003": 0.60}, has_model=False)
    put_analysis(conn, dt.datetime.now(dt.UTC), "failed", extra=MAP)
    base, r0 = symbols(conn)
    assert base[:3] == ["IN001", "IN002", "IN003"] and "chance" in r0["rows"][0]
    raw = r0["rows"][0]["chance"]
    assert raw["shown"] == raw["raw"] and raw["calibrated"] is False  # not approved: the models' own number
    monkeypatch.setattr(observe, "load_config", lambda path=None: cfg_with(calibration={"approved": True}))
    got, r1 = symbols(conn)
    assert got == base and r1["order"] == "ensemble"  # approved alone: the order is exactly as before
    c = r1["rows"][0]["chance"]
    assert c["calibrated"] is True and c["shown"] == pytest.approx(c["raw"] * 0.5) and c["raw"] == raw["raw"]  # only the displayed number changed
    assert oc.chance_fn(conn, "IN", cfg_with(calibration={"approved": False})) is None


def test_the_recalibrated_chance_orders_the_pool_only_under_its_own_switch(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {}, p_means={"IN001": 0.10, "IN002": 0.30, "IN003": 0.60}, has_model=False)
    put_analysis(conn, dt.datetime.now(dt.UTC), "failed", extra=MAP)
    monkeypatch.setattr(observe, "load_config", lambda path=None: cfg_with(calibration={"approved": True, "order_approved": True}))
    got, r = symbols(conn)
    assert r["order"] == "calibrated" and got == ["IN003", "IN002", "IN001", "IN004", "IN005", "IN006"]
    assert symbols(conn, champion=False)[0][:3] == ["IN001", "IN002", "IN003"]
    monkeypatch.setattr(observe, "load_config", lambda path=None: cfg_with(calibration={"approved": False, "order_approved": True}))
    assert symbols(conn)[1]["order"] == "ensemble"  # the order switch alone does nothing either


def test_the_meta_champion_outranks_the_calibrated_order(listed, monkeypatch):
    conn, day = listed
    put_night(conn, day, {"IN001": 0.9, "IN002": 0.5, "IN003": 0.1}, p_means={"IN001": 0.10, "IN002": 0.30, "IN003": 0.60})
    put_analysis(conn, dt.datetime.now(dt.UTC), "failed", extra=MAP)
    weekly(conn, ["passed"] * 3, today=dt.date.today())
    monkeypatch.setattr(observe, "load_config", lambda path=None: cfg_with(meta={"approved": True}, calibration={"approved": True, "order_approved": True}))
    got, r = symbols(conn)
    assert r["order"] == "meta" and got[:3] == ["IN001", "IN002", "IN003"]


def test_the_analysis_stores_the_champion_report_and_the_page_shows_it(listed):
    conn, _ = listed
    s = sessions_of(conn)
    seed_history(conn)
    r = observe.run(conn, "IN", analyse=True, today=s[-1], cfg=cfg_with(meta={"min_rows": 50}))
    assert r["champion"]["stored"] is True and "outcomes" in r["champion"]
    a = observe_stats.latest(conn, "IN")
    assert a["champion"]["gate"]["open"] is False and a["champion"]["head2head"]["status"] == "too_few" and a["champion"]["nights"]["stored"] == 1
    from pathlib import Path

    js = (Path(__file__).parent.parent / "src/jineeei/web/static/app.js").read_text()
    assert "Champion / challenger" in js and "Chance of +10%" in js and "meta model (approved)" in js


# ----------------------------------------------------------------------------- console approvals (jineeei observe --approve / --revoke / --status)
class _Borrow:
    """The test connection as `with paper.float_numeric(connect()) as conn`, never closed."""

    def __init__(self, conn):
        self.conn, self.adapters = conn, conn.adapters

    def __enter__(self):
        return self.conn

    def __exit__(self, *exc):
        return False


def console(mkt, monkeypatch, *argv, tty=False):  # noqa: F811
    from jineeei import cli

    monkeypatch.setattr(cli, "connect", lambda: _Borrow(mkt))
    monkeypatch.setattr("sys.stdin", type("S", (), {"isatty": lambda self: tty, "readline": lambda self: ""})())
    return cli.cmd_observe(cli.build_parser().parse_args(["observe", *argv]))


def test_the_parser_has_status_approve_revoke_and_yes():
    from jineeei import cli

    p = cli.build_parser()
    ns = p.parse_args(["observe", "--approve", "meta", "--yes"])
    assert ns.fn is cli.cmd_observe and ns.approve == "meta" and ns.revoke is None and ns.yes is True and ns.status is False
    assert p.parse_args(["observe", "--revoke", "calibration_order"]).revoke == "calibration_order"
    assert p.parse_args(["observe", "--status"]).status is True and p.parse_args(["observe"]).approve is None
    with pytest.raises(SystemExit):
        p.parse_args(["observe", "--approve", "meta", "--revoke", "meta"])
    with pytest.raises(SystemExit):
        p.parse_args(["observe", "--approve", "everything"])


def test_an_approval_overlays_the_file_and_sets_the_approval_date(mkt):  # noqa: F811
    base = observe.load_config()
    assert observe.effective_config(mkt)["meta"]["approved"] is False  # no row: the file decides
    observe.set_approval(mkt, "meta", True, today=D(2026, 11, 13), actor="me")
    cfg = observe.effective_config(mkt)
    assert cfg["meta"]["approved"] is True and cfg["meta"]["approved_on"] == "2026-11-13"
    assert cfg["calibration"]["approved"] is False and cfg["calibration"]["order_approved"] is False  # the other switches are untouched
    assert base["meta"]["approved"] is False and observe.load_config()["meta"]["approved"] is False  # the loaded file dict is not modified


def test_a_revoke_switches_it_off_and_the_newest_row_wins(mkt):  # noqa: F811
    observe.set_approval(mkt, "meta", True, today=D(2026, 11, 13))
    observe.set_approval(mkt, "meta", False)
    assert observe.effective_config(mkt)["meta"]["approved"] is False
    observe.set_approval(mkt, "meta", True, today=D(2026, 11, 20))
    assert observe.effective_config(mkt)["meta"]["approved_on"] == "2026-11-20"
    assert mkt.execute("SELECT count(*) FROM observe_approvals WHERE key = 'meta'").fetchone()[0] == 3  # the history is kept
    with pytest.raises(ValueError):
        observe.set_approval(mkt, "nonsense", True)


def test_the_console_row_beats_the_file_both_ways(mkt):  # noqa: F811
    on_in_file = cfg_with(meta={"approved": True, "approved_on": "2026-01-01"}, calibration={"approved": True})
    observe.set_approval(mkt, "meta", False)
    observe.set_approval(mkt, "calibration", False)
    eff = observe.effective_config(mkt, on_in_file)
    assert eff["meta"]["approved"] is False and eff["calibration"]["approved"] is False
    assert on_in_file["meta"]["approved"] is True  # the passed dict is left alone


def test_the_calibration_switches_map_onto_the_config_keys(mkt):  # noqa: F811
    observe.set_approval(mkt, "calibration", True)
    observe.set_approval(mkt, "calibration_order", True)
    c = observe.effective_config(mkt)["calibration"]
    assert c["approved"] is True and c["order_approved"] is True and observe.effective_config(mkt)["meta"]["approved"] is False


def test_approving_alone_still_needs_three_weekly_passes_and_the_gate_reads_the_console(mkt):  # noqa: F811
    weekly(mkt, ["passed", "passed"])
    assert oc.gate(mkt, "IN", None, TODAY)["open"] is False and "Not approved" in oc.gate(mkt, "IN", None, TODAY)["why"]
    observe.set_approval(mkt, "meta", True, today=TODAY)
    g = oc.gate(mkt, "IN", None, TODAY)
    assert g["open"] is False and "only 2" in g["why"] and g["approved"] is True and g["approved_on"] == "2026-11-13"  # approved, not yet in charge
    weekly(mkt, ["passed"] * 3)
    assert oc.gate(mkt, "IN", None, TODAY)["open"] is True
    observe.set_approval(mkt, "meta", False)
    assert oc.gate(mkt, "IN", None, TODAY)["open"] is False  # a revoke closes it at once, no restart


def test_the_command_asks_for_the_typed_word_and_changes_nothing_without_it(mkt, monkeypatch, capsys):  # noqa: F811
    assert console(mkt, monkeypatch, "--approve", "meta") == 1  # no terminal to confirm on
    assert "Not changed" in capsys.readouterr().out and mkt.execute("SELECT count(*) FROM observe_approvals").fetchone()[0] == 0
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert console(mkt, monkeypatch, "--approve", "meta", tty=True) == 1  # not the word
    assert mkt.execute("SELECT count(*) FROM observe_approvals").fetchone()[0] == 0
    monkeypatch.setattr("builtins.input", lambda prompt="": "APPROVE")
    assert console(mkt, monkeypatch, "--approve", "meta", tty=True) == 0
    out = capsys.readouterr().out
    assert "Approved 'meta'" in out and "no restart needed" in out and observe.effective_config(mkt)["meta"]["approved"] is True


def test_the_command_with_yes_approves_and_revokes_and_touches_no_file(mkt, monkeypatch, capsys):  # noqa: F811
    toml = CONFIG_DIR / "observe.toml"
    before = toml.read_bytes()
    weekly(mkt, ["passed", "failed"])
    assert console(mkt, monkeypatch, "--approve", "meta", "--yes", "--note", "after the 3 weeks") == 0
    out = capsys.readouterr().out
    assert "Approved 'meta' on " in out and "old ranking in force" in out  # approving does not put it in charge
    row = mkt.execute("SELECT value, approved_on, note FROM observe_approvals").fetchone()
    assert row[0] is True and row[1] == dt.date.today() and row[2] == "after the 3 weeks"
    assert console(mkt, monkeypatch, "--revoke", "meta", "--yes") == 0
    assert "Revoked 'meta'" in capsys.readouterr().out and observe.effective_config(mkt)["meta"]["approved"] is False
    assert toml.read_bytes() == before  # the config file is never written


def test_status_prints_the_switches_gate_and_weekly_verdicts_and_changes_nothing(mkt, monkeypatch, capsys):  # noqa: F811
    weekly(mkt, ["passed", "passed", "failed"])
    observe.set_approval(mkt, "calibration", True, actor="me")
    assert console(mkt, monkeypatch, "--status") == 0
    out = capsys.readouterr().out
    assert "meta: off (config/observe.toml)" in out and "calibration: APPROVED (console" in out and "calibration_order: off" in out
    assert "IN: old ranking in force" in out and "US: old ranking in force" in out and "weekly verdicts (newest first): " in out and "failed" in out
    assert mkt.execute("SELECT count(*) FROM observe_approvals").fetchone()[0] == 1


def test_calibration_order_warns_when_calibration_is_off(mkt, monkeypatch, capsys):  # noqa: F811
    assert console(mkt, monkeypatch, "--approve", "calibration_order", "--yes") == 0
    assert "does nothing until `--approve calibration`" in capsys.readouterr().out


def test_the_nightly_run_uses_the_console_approval(mkt):  # noqa: F811
    observe.set_approval(mkt, "meta", True, today=D(2026, 11, 13))
    weekly(mkt, ["passed"] * 3)
    assert oc.gate(mkt, "IN", None, TODAY)["open"] is True
    assert oc.report(mkt, "IN", None, TODAY)["gates"]["meta"]["open"] is True  # the Observation page's report reads the same overlay


def test_the_user_facing_texts_name_the_console_command():
    import inspect

    assert "jineeei observe --revoke meta" in inspect.getsource(oc.head_to_head) + inspect.getsource(verdicts)
    assert "jineeei observe --approve meta" in inspect.getsource(verdicts) + inspect.getsource(oc.gate)
    assert "jineeei observe --approve meta" in (CONFIG_DIR.parent / "src/jineeei/web/static/app.js").read_text()


# ----------------------------------------------------------------------------- "not judged" is not "failed"
def test_a_model_that_could_not_be_judged_is_not_judged_never_failed(mkt):  # noqa: F811
    weekly(mkt, ["passed", "too_few", "failed", "unknown"])
    ws = oc.weekly_verdicts(mkt, "IN")
    assert [w["status"] for w in ws] == ["not_judged", "failed", "not_judged", "passed"]  # newest first; only passed / failed are real judgements
    assert [w["raw"] for w in ws][:3] == ["unknown", "failed", "too_few"]  # the stored value is kept next to it
    assert oc.verdict_status(None) == "not_judged" and oc.verdict_status("passed") == "passed" and oc.verdict_status("failed") == "failed"


def test_the_gate_text_says_not_judged(mkt):  # noqa: F811
    weekly(mkt, ["passed", "too_few", "passed"])
    g = oc.gate(mkt, "IN", APPROVED, TODAY)
    assert g["open"] is False and "not judged" in g["why"] and "failed" not in g["why"]
    assert [w["status"] for w in g["weeks"]] == ["passed", "not_judged", "passed"]
    weekly(mkt, ["failed", "passed", "passed"], market="US")
    assert "failed" in oc.gate(mkt, "US", APPROVED, TODAY)["why"]  # a real fail still says failed
