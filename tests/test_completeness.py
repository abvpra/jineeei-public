"""Data completeness (the Data page headline): expected vs present per item against the market calendar, lost vs missing FII/DII days,
Fill missing queueing the right job for the right days, the morning line, and the on-time run share."""

import datetime as dt

import pytest
from fastapi.testclient import TestClient

from jineeei import completeness, jobqueue
from jineeei import schedule_health as sh
from jineeei.web import services
from jineeei.web.server import create_app

CFG = sh.load_config()
NOW = dt.datetime(2026, 11, 20, 9, 0, tzinfo=dt.UTC)  # Fri 14:30 IST: the newest published India session is Thu 19 Nov
D = dt.date.fromisoformat
H = {"x-jineeei-action": "1", "origin": "http://localhost:8080"}


def d(s):
    return dt.date.fromisoformat(s)


@pytest.fixture
def india(conn):
    """6 India stocks; NSE holiday Tue 10 Nov (so the 14 sessions are Fri 30 Oct .. Thu 19 Nov without it); prices on every session except Thu 5 Nov
    (nothing) and Thu 12 Nov (2 of 6 stocks: a partial day)."""
    conn.execute("INSERT INTO market_holidays (market, holiday_date, description) VALUES ('IN', '2026-11-10', 'test holiday')")
    for i in range(6):
        conn.execute("INSERT INTO instruments (market, symbol, series, currency) VALUES ('IN', %s, 'EQ', 'INR')", (f"S{i}",))
    ids = [r[0] for r in conn.execute("SELECT id FROM instruments WHERE market = 'IN' ORDER BY id").fetchall()]
    w = completeness.windows(conn, NOW, CFG)["IN"]
    assert w["sessions"][0] == d("2026-10-30") and w["sessions"][-1] == d("2026-11-19") and len(w["sessions"]) == 14
    assert d("2026-11-10") not in w["sessions"]  # the holiday is not a session
    for day in w["sessions"]:
        if day == d("2026-11-05"):
            continue
        for iid in ids[: 2 if day == d("2026-11-12") else 6]:
            conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, source) VALUES (%s, %s, 10, 11, 9, 10, 'test')", (day, iid))
    conn.commit()
    return w


def item(res, m, key):
    return next(i for i in res["markets"][m]["items"] if i["key"] == key)


def test_prices_count_complete_days_only_and_holidays_are_not_expected(conn, india):
    res = completeness.evaluate(conn, NOW, CFG)
    p = item(res, "IN", "prices")
    assert p["expected"] == 14 and p["present"] == 12  # 5 Nov has nothing, 12 Nov is partial: neither is "a complete day"
    assert p["missing"] == ["2026-11-05", "2026-11-12"] and p["text"] == "12 / 14 sessions (86%)"
    assert "2026-11-10" not in p["missing"]
    assert p["fill"]["kind"] == "dated" and p["fill"]["name"] == "nse-eod" and p["fill"]["dates"] == ["2026-11-05", "2026-11-12"]


def test_fii_dii_days_nse_no_longer_serves_are_lost_not_missing(conn, india):
    for day in india["sessions"]:
        if day in (d("2026-11-04"), d("2026-11-19")):  # an old day that was never stored, and the newest day not stored yet
            continue
        for cat in ("FII", "DII"):
            conn.execute("INSERT INTO fii_dii_flows (trade_date, category, buy_cr, sell_cr, net_cr, source) VALUES (%s, %s, 1, 1, 0, 'test')", (day, cat))
    conn.commit()
    f = item(completeness.evaluate(conn, NOW, CFG), "IN", "fii_dii")
    assert f["expected"] == 14 and f["present"] == 12
    assert f["lost"] == ["2026-11-04"] and f["missing"] == ["2026-11-19"]  # only the newest day can still be fetched
    assert f["fill"]["name"] == "nse-fiidii" and f["fill"]["dates"] == ["2026-11-19"]
    assert "lost" in f["note"]


def test_fii_dii_that_is_all_lost_has_no_fill_button(conn, india):
    first = india["sessions"][0]
    for day in india["sessions"]:
        if day not in (first, india["sessions"][3]):
            for cat in ("FII", "DII"):
                conn.execute("INSERT INTO fii_dii_flows (trade_date, category, buy_cr, sell_cr, net_cr, source) VALUES (%s, %s, 1, 1, 0, 'test')", (day, cat))
    conn.commit()
    f = item(completeness.evaluate(conn, NOW, CFG), "IN", "fii_dii")
    assert f["missing"] == [] and f["lost"] and f["fill"] is None
    with pytest.raises(ValueError):
        completeness.fill_plan(conn, "IN", "fii_dii", NOW, CFG)


def test_an_item_is_only_expected_from_its_first_stored_day(conn, india):
    hid = conn.execute("INSERT INTO holdings_existing (market, broker, symbol, qty, avg_price, added_on, ref_close, levels) "
                       "VALUES ('IN', 'test', 'S0', 1, 10, '2026-11-01', 10, '{}'::jsonb) RETURNING id").fetchone()[0]
    conn.execute("INSERT INTO exit_advice (holding_id, market, advice_date, rule, action, headline, reason, levels, exit_plan_version) "
                 "VALUES (%s, 'IN', '2026-11-16', 'r', 'hold', 'h', 'r', '{}'::jsonb, 1)", (hid,))  # Trades advice started on Mon 16 Nov
    conn.commit()
    res = completeness.evaluate(conn, NOW, CFG)
    t = item(res, "IN", "trades")
    assert t["expected"] <= 4 and t["present"] == 1  # 16-19 Nov only (fewer when the process job of the last day is not due yet), not 14
    assert not [i for i in res["markets"]["IN"]["items"] if i["key"] in ("rally", "observe")]  # never stored: left out, not 0%


def test_headline_is_the_equal_weight_mean_and_names_the_worst_item(conn, india):
    res = completeness.evaluate(conn, NOW, CFG)
    m = res["markets"]["IN"]
    scored = [i for i in m["items"] if i["expected"]]
    mean = sum(i["present"] / i["expected"] for i in scored) / len(scored)
    assert m["pct"] == round(100 * mean, 1) and m["shown"] == min(99, round(100 * mean))  # never "100%" while something is missing
    worst = min(scored, key=lambda i: i["present"] / i["expected"])
    assert m["worst"]["key"] == worst["key"]
    assert m["headline"] == f"India data {m['shown']}% complete"
    assert res["headline"].startswith(m["headline"] + " · US data ") and res["headline"].endswith("(last 14 sessions)")


def test_a_market_with_nothing_missing_reads_100(conn):
    conn.execute("INSERT INTO instruments (market, symbol, series, currency) VALUES ('US', 'AAA', '', 'USD')")
    iid = conn.execute("SELECT id FROM instruments WHERE symbol = 'AAA'").fetchone()[0]
    w = completeness.windows(conn, NOW, CFG)["US"]
    for day in w["sessions"]:
        conn.execute("INSERT INTO ohlcv_daily (trade_date, instrument_id, open, high, low, close, source) VALUES (%s, %s, 10, 11, 9, 10, 'test')", (day, iid))
        conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, source, kind) VALUES (%s, 'US', 'AAA', %s, 'h', 's', 'news')",
                     (f"n{day}", dt.datetime.combine(day, dt.time(15), dt.UTC)))
    conn.commit()
    # only prices and news are measurable here: marks, features, pool and the Evaluator are core items with nothing stored (0%), so the market is below 100
    res = completeness.evaluate(conn, NOW, CFG)
    us = res["markets"]["US"]
    assert item(res, "US", "prices")["pct"] == 100.0 and item(res, "US", "news")["pct"] == 100.0
    assert us["shown"] < 100 and us["worst"]["pct"] == 0.0


def test_news_days_are_counted_in_the_markets_own_day(conn, india):
    for day in india["sessions"]:
        if day != d("2026-11-18"):
            conn.execute("INSERT INTO news_items (id, market, symbol, published_at, headline, source, kind) VALUES (%s, 'IN', 'S0', %s, 'h', 's', 'news')",
                         (f"n{day}", dt.datetime.combine(day, dt.time(4, 0), dt.UTC)))  # 09:30 IST
    conn.commit()
    n = item(completeness.evaluate(conn, NOW, CFG), "IN", "news")
    assert n["expected"] == 14 and n["present"] == 13 and n["missing"] == ["2026-11-18"]
    assert n["fill"]["name"] == "news" and n["fill"]["dates"] == ["2026-11-18"]


def test_coverage_items_count_the_share_of_the_liquid_universe(conn, india):
    for iid, in conn.execute("SELECT id FROM instruments WHERE market = 'IN'").fetchall():
        conn.execute("INSERT INTO universe_snapshots (universe, as_of, instrument_id, rank, avg_traded_value) VALUES ('IN_LIQ', '2026-11-18', %s, %s, 1)", (iid, iid))
    for sym in ("S0", "S1", "S2"):
        conn.execute("INSERT INTO quarterly_results (market, symbol, period_end, source) VALUES ('IN', %s, '2026-09-30', 'test')", (sym,))
    conn.commit()
    f = item(completeness.evaluate(conn, NOW, CFG), "IN", "fundamentals")
    assert f["kind"] == "coverage" and f["expected"] == 6 and f["present"] == 3 and f["missing_count"] == 3
    assert f["text"] == "3 / 6 stocks (50%)" and set(f["missing"]) == {"S3", "S4", "S5"}
    sh_ = item(completeness.evaluate(conn, NOW, CFG), "IN", "shareholding")
    assert sh_["present"] == 0 and sh_["expected"] == 6


# ------------------------------------------------------------------ Fill missing
def test_fill_missing_queues_the_dated_job_for_exactly_the_missing_days(conn, india):
    plan = completeness.fill_plan(conn, "IN", "prices", NOW, CFG)
    assert plan["name"] == "fill:nse-eod" and plan["params"] == {"market": "IN", "dates": ["2026-11-05", "2026-11-12"]}
    row = jobqueue.enqueue(conn, plan["name"], plan["params"])
    assert row["status"] == "queued" and "Fill missing nse-eod (2 days)" == row["label"]
    assert jobqueue.argv_for(plan["name"], plan["params"]) == ["nse-eod", "--from", "2026-11-05", "--to", "2026-11-12", "--force"]
    again = jobqueue.enqueue(conn, plan["name"], plan["params"])
    assert again["id"] == row["id"]  # the same fill is not queued twice


def test_fill_missing_for_marks_and_pool_queues_a_point_in_time_rebuild(conn, india):
    plan = completeness.fill_plan(conn, "IN", "marks", NOW, CFG)  # nothing stored: every day is missing
    assert plan["name"] == "fill:marks" and plan["params"]["market"] == "IN" and plan["params"]["dates"]
    argv = jobqueue.argv_for(plan["name"], plan["params"])
    assert argv[:5] == ["rebuild", "--market", "IN", "--items", "marks"] and argv[5] == "--dates"
    pool = completeness.fill_plan(conn, "IN", "pool", NOW, CFG)
    assert jobqueue.argv_for(pool["name"], pool["params"])[4] == "pool,evaluator"  # the Evaluator needs the pool run of the same day


def test_dated_fill_argv_for_each_kind_and_bad_input_is_refused():
    p = {"market": "US", "dates": ["2026-11-17", "2026-11-12"]}
    assert completeness.fill_argv("us-eod", p) == ["us-eod", "--from", "2026-11-12", "--to", "2026-11-17", "--force"]
    assert completeness.fill_argv("features", p) == ["features", "--market", "US", "--from", "2026-11-12", "--to", "2026-11-17"]
    assert completeness.fill_argv("us-events", p) == ["us-events", "--from", "2026-11-12", "--to", "2026-11-17"]
    assert completeness.fill_argv("news", p)[:4] == ["news", "--market", "US", "--days"]
    with pytest.raises(KeyError):
        completeness.fill_argv("rm -rf", p)
    for bad in ({"market": "XX", "dates": ["2026-11-12"]}, {"market": "IN", "dates": []}, {"market": "IN", "dates": ["nope"]},
                {"market": "IN", "dates": [(d("2026-01-01") + dt.timedelta(n)).isoformat() for n in range(61)]},
                {"market": "IN", "dates": ["2099-01-01"]}):
        with pytest.raises(ValueError):
            completeness.fill_argv("nse-eod", bad)
    with pytest.raises(KeyError):
        jobqueue.argv_for("fill:nse-eod", {"market": "IN", "dates": ["nope"]})  # the queue's contract: KeyError for anything that may not run


def test_fill_endpoint_recomputes_the_days_itself(conn, india, monkeypatch):
    monkeypatch.setenv("RESEARCH_DATABASE_URL", conn.test_url)
    monkeypatch.setenv("DATABASE_URL", conn.test_url)
    services.CACHE.clear()
    real = completeness.fill_plan
    monkeypatch.setattr(completeness, "fill_plan", lambda conn, m, i, now=None, cfg=None: real(conn, m, i, NOW, cfg))
    api = TestClient(create_app())
    r = api.post("/api/completeness/fill", json={"market": "IN", "item": "prices", "dates": ["2020-01-01"]}, headers=H)  # a date sent by the browser is ignored
    assert r.status_code == 200, r.text
    assert r.json()["dates"] == ["2026-11-05", "2026-11-12"] and r.json()["queued"]["name"] == "fill:nse-eod"
    assert api.post("/api/completeness/fill", json={"market": "IN", "item": "nope"}, headers=H).status_code == 404
    assert api.post("/api/completeness/fill", json={"market": "IN", "item": "index"}, headers=H).status_code in (200, 409)
    assert api.post("/api/completeness/fill", json={"market": "IN", "item": "prices"}).status_code == 403  # no action header: refused like every write


# ------------------------------------------------------------------ the schedule-health payload, the morning line, the run percentage
def test_evaluate_carries_completeness_and_the_on_time_run_share(conn, india):
    res = sh.evaluate(conn, NOW, CFG)
    assert res["completeness"]["markets"]["IN"]["items"]
    p = res["progress"]
    assert "on_time_pct" in p and (p["due"] == 0 or p["on_time_pct"] <= p["pct"])  # late and recovered runs are completed but not on time


def test_progress_on_time_counts_only_runs_that_were_ok_in_time():
    jobs = {"j": {"runs": [{"status": s, "at": "2026-11-18T12:00:00+00:00"} for s in ("ok", "ok", "late", "recovered", "failed", "pending", "not_expected")]}}
    p = sh.progress(jobs, dt.datetime(2026, 11, 19, tzinfo=dt.UTC))
    assert p["due"] == 5 and p["completed"] == 3 and p["pct"] == 60.0 and p["on_time_pct"] == 40.0


def test_morning_line_uses_the_completeness_number(monkeypatch):
    res = {"problems": [], "freshness": [], "studies": [],
           "completeness": {"headline": "India data 98% complete · US data 100% complete (last 14 sessions)",
                            "markets": {"IN": {"name": "India", "worst": {"label": "FII / DII flows"}}, "US": {"name": "US", "worst": None}}}}  # fmt: skip
    monkeypatch.setattr(sh, "evaluate", lambda conn, now=None, cfg=None: res)
    assert sh.morning_line(None) == "India data 98% complete · US data 100% complete (last 14 sessions); weakest: FII / DII flows India"
    res["problems"] = [{}]
    assert sh.morning_line(None).endswith(" · 1 open run problem: see Data > Schedule health")


def test_a_failing_completeness_query_does_not_take_schedule_health_down(conn, monkeypatch):
    monkeypatch.setattr(completeness, "evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    res = sh.evaluate(conn, NOW, CFG)
    assert res["completeness"] is None and res["jobs"]
    assert conn.execute("SELECT 1").fetchone()[0] == 1
