"""Paper test under p_hold exits: only winners close, so the closed average is biased. Per list and in the summary the record also gives
the hit count and median days to hit, every traded pick marked to market, open picks under water and the worst open drawdown,
algo and control side by side, and the p_hold lists since the switch against the benchmark."""

import datetime as dt

import pandas as pd
import pytest

from jineeei.research import data, paper, returns

FIXED = dt.datetime(2026, 10, 17, 6, 30, tzinfo=dt.UTC)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(paper, "now_utc", lambda: FIXED)


@pytest.fixture
def mkt(conn):
    from synthetic import populate, populate_fundamentals

    populate(conn, n_in=40, n_us=40)
    populate_fundamentals(conn)
    return paper.float_numeric(conn)


def _frame(rows):
    return pd.DataFrame(rows, columns=["status", "exit_reason", "ret_net", "days_held", "max_down"])


def _list_of_ten():
    # 4 hit the target (3, 5, 7, 9 sessions), 4 are open (two under water), one never filled, one waits
    rows = [("closed", "target", 0.10, d, -0.01) for d in (3, 5, 7, 9)]
    rows += [("open", None, 0.02, 12, -0.04), ("open", None, -0.03, 12, -0.05), ("open", None, -0.10, 12, -0.12),
             ("open", None, 0.01, 12, -0.02)]  # fmt: skip
    rows += [("no_fill", None, None, None, None), ("pending", None, None, None, None)]
    return _frame(rows)


def test_marked_metrics_of_a_biased_list():
    s = paper._stats(_list_of_ten())
    assert s["avg"] == pytest.approx(0.10) and s["target"] == 1.0  # the closed average only sees the winners
    assert (s["hit"], s["hit_of"]) == (4, 9)  # the never-filled pick is not a trade; the waiting one still can be
    assert s["hit_days"] == pytest.approx(6.0)  # median of 3, 5, 7, 9
    assert s["mtm_avg"] == pytest.approx((0.4 + 0.02 - 0.03 - 0.10 + 0.01) / 8)  # winners at their result, open ones at the mark
    assert s["mtm_avg"] < s["avg"] / 2
    assert s["under_water"] == 2
    assert s["worst_open_dd"] == pytest.approx(-0.12) and s["worst_open_mark"] == pytest.approx(-0.10)


def test_marked_metrics_empty_and_partial_frames():
    s = paper._stats(_frame([("pending", None, None, None, None)]))
    assert s["hit"] == 0 and s["hit_days"] is None and s["mtm_avg"] is None
    assert s["under_water"] == 0 and s["worst_open_dd"] is None
    only_open = paper._stats(_frame([("open", None, 0.03, 4, -0.01)]))
    assert only_open["hit_days"] is None and only_open["mtm_avg"] == pytest.approx(0.03) and only_open["under_water"] == 0
    # the owner's own exits and the lane record pass frames without days_held / max_down
    thin = paper._stats(pd.DataFrame({"status": ["closed", "open"], "ret_net": [0.1, -0.02], "exit_reason": ["target", None]}))
    assert thin["hit"] == 1 and thin["hit_days"] is None and thin["under_water"] == 1 and thin["worst_open_dd"] is None
    assert paper._stats(pd.DataFrame({"status": [], "ret_net": [], "exit_reason": []}))["mtm_avg"] is None


def _plant(conn, sig, key, policy, picks, entry=None):
    entry = entry or sig + dt.timedelta(days=3)
    conn.execute(
        "INSERT INTO paper_batches (market, signal_date, entry_date, lock_at, target, stop, horizon, cost, rules, list_key, label, "
        "source, exit_policy) VALUES ('IN', %s, %s, %s, 0.10, 0, 60, 0.002, '{}', %s, %s, 'weekly', %s)",
        (sig, entry, dt.datetime.combine(entry, dt.time(3, 45), dt.UTC), key, key, policy))  # fmt: skip
    for kind, sym, status, reason, ret, days, down in picks:
        conn.execute(
            "INSERT INTO paper_picks (market, signal_date, list_key, symbol, kind, status, entry_date, exit_reason, ret_net, days_held, "
            "max_down) VALUES ('IN', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (sig, key, sym, kind, status, entry, reason, ret, days, down))  # fmt: skip
    conn.commit()


ALGO = [("algo", "A1", "closed", "target", 0.10, 4, -0.01), ("algo", "A2", "closed", "target", 0.10, 8, -0.02),
        ("algo", "A3", "open", None, -0.06, 20, -0.09), ("algo", "A4", "open", None, 0.03, 20, -0.03)]  # fmt: skip
CTRL = [("control", "C1", "closed", "target", 0.10, 10, -0.01), ("control", "C2", "open", None, -0.02, 20, -0.04),
        ("control", "C3", "open", None, -0.08, 20, -0.15), ("control", "C4", "open", None, 0.00, 20, -0.02)]  # fmt: skip


def test_record_per_list_and_p_hold_summary_against_the_benchmark(mkt):
    conn = mkt
    _plant(conn, dt.date(2026, 9, 4), "old-fixed", "fixed", ALGO + CTRL)  # before the switch and a fixed list: not in the summary
    _plant(conn, dt.date(2026, 9, 11), "hold-a", "p_hold", ALGO + CTRL)
    _plant(conn, dt.date(2026, 9, 18), "hold-b", "p_hold", ALGO[:3] + CTRL[:2])
    _plant(conn, dt.date(2026, 9, 25), "hold-c", "p_hold", [("algo", "A9", "pending", None, None, None, None)])  # nothing traded yet
    rec = paper.record(conn, "IN")
    by_key = {b["list_key"]: b for b in rec["batches"]}
    a, c = by_key["hold-a"]["algo"], by_key["hold-a"]["control"]
    assert (a["hit"], a["hit_of"], a["hit_days"]) == (2, 4, 6.0) and (c["hit"], c["hit_of"], c["hit_days"]) == (1, 4, 10.0)
    assert a["mtm_avg"] == pytest.approx((0.10 + 0.10 - 0.06 + 0.03) / 4) and a["avg"] == pytest.approx(0.10)
    assert c["mtm_avg"] == pytest.approx((0.10 - 0.02 - 0.08 + 0.0) / 4)
    assert (a["under_water"], a["worst_open_dd"]) == (1, pytest.approx(-0.09))
    assert (c["under_water"], c["worst_open_dd"]) == (2, pytest.approx(-0.15))  # C2 and C3 are below their buy price, C4 is flat
    h = rec["p_hold"]
    assert h["since"] == "2026-11-24" and h["lists"] == 0 and h["bench"] is None  # the planted lists pre-date the switch


def test_summary_counts_only_p_hold_lists_since_the_switch(mkt):
    conn = mkt
    _plant(conn, dt.date(2026, 9, 4), "old-fixed", "fixed", ALGO + CTRL)
    _plant(conn, dt.date(2026, 9, 11), "hold-a", "p_hold", ALGO + CTRL)
    _plant(conn, dt.date(2026, 9, 18), "hold-b", "p_hold", ALGO[:3] + CTRL[:2])
    _plant(conn, dt.date(2026, 9, 25), "hold-c", "p_hold", [("algo", "A9", "pending", None, None, None, None)])
    batches = data.query("SELECT * FROM paper_batches WHERE market = 'IN'", {}, conn)
    batches["lst"] = batches["signal_date"].astype(str) + "|" + batches["list_key"]
    picks = data.query("SELECT * FROM paper_picks WHERE market = 'IN'", {}, conn)
    picks["lst"] = picks["signal_date"].astype(str) + "|" + picks["list_key"]
    algo, ctrl = picks[picks["kind"] == "algo"], picks[picks["kind"] == "control"]
    s = paper.p_hold_summary(conn, "IN", batches, algo, ctrl, since=dt.date(2026, 9, 10))
    assert s["lists"] == 3 and s["since"] == "2026-09-10"  # hold-a, hold-b, hold-c; not the fixed list
    assert s["algo"]["picks"] == 4 + 3 + 1 and s["algo"]["hit"] == 2 + 2 + 0
    assert s["control"]["picks"] == 4 + 2
    # pooled marked average over the traded picks of the p_hold lists
    traded = [0.10, 0.10, -0.06, 0.03, 0.10, 0.10, -0.06]
    assert s["algo"]["mtm_avg"] == pytest.approx(sum(traded) / len(traded))
    # the benchmark: its open on each list's entry day to its last close, minus the list's cost, over the lists that have a window
    b = s["bench"]
    assert b["name"] == returns.benchmark_name(returns.load_config(), "IN") and 1 <= b["lists"] <= 3
    bars = returns.benchmark_bars(conn, "IN", dt.date(2026, 9, 1), FIXED.date())
    expect = []
    for sig in (dt.date(2026, 9, 11), dt.date(2026, 9, 18), dt.date(2026, 9, 25)):
        w = returns.bench_window(bars, sig + dt.timedelta(days=3), bars.index.max())
        if w:
            expect.append(w["exit"] / w["entry"] - 1 - 0.002)
    assert expect and b["avg"] == pytest.approx(sum(expect) / len(expect))
    assert b["algo_excess"] is not None and b["control_excess"] is not None
    assert b["last"] == str(bars.index.max().date())


def test_summary_without_p_hold_lists_is_empty_not_an_error(mkt):
    conn = mkt
    _plant(conn, dt.date(2026, 9, 4), "old-fixed", "fixed", ALGO + CTRL)
    rec = paper.record(conn, "IN")
    assert rec["p_hold"]["lists"] == 0 and rec["p_hold"]["bench"] is None
    assert rec["batches"][0]["algo"]["mtm_avg"] is not None  # a fixed list gets the same per-list numbers
